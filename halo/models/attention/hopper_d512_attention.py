"""Hopper (SM90a) native 3-WG TMA+WGMMA varlen causal FlashAttention for 512-wide Gemma 4 ``k_eq_v`` heads.

Operates on ``w_k``-absorbed inputs whose ``Q`` and ``V`` use channel involution ``[64:128] <-> [256:320]`` and ``K``
carries only the 128 rotated channels, reading unpermuted ``dO`` directly on backward with zero intermediate copy and
sync-free GPU LPT-scheduled packed documents.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import torch
from torch.utils import cpp_extension

from halo.env import env_flag
from halo.hardware import is_hopper_gpu

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

HOPPER_D512_HEAD_DIM = 512
HOPPER_D512_ROT_DIM = 128
_GPU_LPT_MAX_BLOCKS = 2048

_wgmma_ext = None
_wgmma_ext_failed = False
_bwd_streams: dict[int, torch.cuda.Stream] = {}

_WGMMA_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
template <uint64_t LBO = 8>
__device__ __forceinline__ uint64_t desc128(const void* p) {
    uint32_t a = smem_u32(p);
    return (uint64_t)((a >> 4) & 0x3FFF) | (LBO << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void math_sync() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int R> __device__ __forceinline__ void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(R) : "memory"); }
template <int R> __device__ __forceinline__ void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(R) : "memory"); }
__device__ __forceinline__ void mbar_init(uint64_t* mb, int cnt) { asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(smem_u32(mb)), "r"(cnt)); }
__device__ __forceinline__ void mbar_arrive(uint64_t* mb) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(smem_u32(mb))); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* mb, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n" :: "r"(smem_u32(mb)), "r"(bytes)); }
__device__ __forceinline__ void mbar_wait(uint64_t* mb, int phase) {
    uint32_t a = smem_u32(mb);
    asm volatile("{\n.reg .pred P1;\nL_W:\nmbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n@!P1 bra L_W;\n}\n" :: "r"(a), "r"(phase) : "memory");
}
__device__ __forceinline__ void tma_4d(void* dst, const CUtensorMap* tm, uint64_t* mb, int c0, int c1, int c2, int c3) {
    asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5, %6}], [%2];\n"
        :: "r"(smem_u32(dst)), "l"(tm), "r"(smem_u32(mb)), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
__device__ __forceinline__ uint32_t pbf2(float a, float b) { __nv_bfloat162 v = __floats2bfloat162_rn(a, b); return *reinterpret_cast<const uint32_t*>(&v); }
__device__ __forceinline__ void st_swiz64(__nv_bfloat16* s, int r, int c, uint32_t v) {
    *reinterpret_cast<uint32_t*>(s + r * 64 + (((c >> 3) ^ (r & 7)) * 8 + (c & 7))) = v;
}

#define _W16(x) "+f"(x[0]),"+f"(x[1]),"+f"(x[2]),"+f"(x[3]),"+f"(x[4]),"+f"(x[5]),"+f"(x[6]),"+f"(x[7]), \
                "+f"(x[8]),"+f"(x[9]),"+f"(x[10]),"+f"(x[11]),"+f"(x[12]),"+f"(x[13]),"+f"(x[14]),"+f"(x[15])
#define _W32(x) "+f"(x[0]),"+f"(x[1]),"+f"(x[2]),"+f"(x[3]),"+f"(x[4]),"+f"(x[5]),"+f"(x[6]),"+f"(x[7]), \
                "+f"(x[8]),"+f"(x[9]),"+f"(x[10]),"+f"(x[11]),"+f"(x[12]),"+f"(x[13]),"+f"(x[14]),"+f"(x[15]), \
                "+f"(x[16]),"+f"(x[17]),"+f"(x[18]),"+f"(x[19]),"+f"(x[20]),"+f"(x[21]),"+f"(x[22]),"+f"(x[23]), \
                "+f"(x[24]),"+f"(x[25]),"+f"(x[26]),"+f"(x[27]),"+f"(x[28]),"+f"(x[29]),"+f"(x[30]),"+f"(x[31])

__device__ __forceinline__ void mma_ss_64x64(float d[32], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n" : _W32(d) : "l"(a), "l"(b));
}
__device__ __forceinline__ void mma_ss_64x64_tb(float d[32], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 1;\n" : _W32(d) : "l"(a), "l"(b));
}
__device__ __forceinline__ void mma_ss_64x32(float d[16], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;\n" : _W16(d) : "l"(a), "l"(b));
}
__device__ __forceinline__ void mma_ss_64x128_tb(float d0[32], float d1[32], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 1;\n" : _W32(d0), _W32(d1) : "l"(a), "l"(b));
}
__device__ __forceinline__ void mma_ss_64x192_tb(float d0[32], float d1[32], float d2[32], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, 1, 1, 1, 0, 1;\n" : _W32(d0), _W32(d1), _W32(d2) : "l"(a), "l"(b));
}
__device__ __forceinline__ void mma_rs_64x64(float d[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n" : _W32(d) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
}
__device__ __forceinline__ void mma_rs_64x192(float d0[32], float d1[32], float d2[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, "
        "{%96,%97,%98,%99}, %100, 1, 1, 1, 1;\n" : _W32(d0), _W32(d1), _W32(d2) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
}
template <int SA, int SB, bool KEQV_B>
__device__ __forceinline__ void mma_ss_8x4(float acc[16], const __nv_bfloat16* sA, const __nv_bfloat16* sB) {
    wg_fence();
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        int tb = KEQV_B ? (t < 2 ? t : t + 2) : t;
        uint64_t dA = desc128<8>(sA + t * SA), dB = desc128<8>(sB + tb * SB);
        #pragma unroll
        for (int k = 0; k < 4; ++k) mma_ss_64x32(acc, dA + 2 * k, dB + 2 * k);
    }
    wg_commit(); wg_wait<0>();
}
template <bool BF16>
__device__ __forceinline__ void st_tile(float a[32], void* base, int64_t r0, int64_t r1, bool m0, bool m1, int off, int lane, float sc0, float sc1) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c = off + j * 8 + (lane & 3) * 2;
        if constexpr (BF16) {
            auto* p = reinterpret_cast<__nv_bfloat16*>(base);
            if (m0) *reinterpret_cast<__nv_bfloat162*>(p + r0 + c) = __floats2bfloat162_rn(a[4*j+0] * sc0, a[4*j+1] * sc0);
            if (m1) *reinterpret_cast<__nv_bfloat162*>(p + r1 + c) = __floats2bfloat162_rn(a[4*j+2] * sc1, a[4*j+3] * sc1);
        } else {
            auto* p = reinterpret_cast<float*>(base);
            if (m0) *reinterpret_cast<float2*>(p + r0 + c) = make_float2(a[4*j+0], a[4*j+1]);
            if (m1) *reinterpret_cast<float2*>(p + r1 + c) = make_float2(a[4*j+2], a[4*j+3]);
        }
    }
}

static CUtensorMap make_tma_4d(const void* ptr, int T, int H, int tiles, int64_t st, int64_t sh, int box_rows) {
    CUtensorMap tm{};
    uint64_t gdim[4] = {64, (uint64_t)T, (uint64_t)tiles, (uint64_t)H};
    uint64_t gstr[3] = {(uint64_t)(st * 2), 128ULL, (uint64_t)(sh * 2)};
    uint32_t bdim[4] = {64, (uint32_t)box_rows, 1, 1};
    uint32_t estr[4] = {1, 1, 1, 1};
    CUresult err = cuTensorMapEncodeTiled(
        &tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, const_cast<void*>(ptr), gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    TORCH_CHECK(err == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)err);
    return tm;
}

__global__ void build_lpt_gpu_kernel(
    const int32_t* __restrict__ cu, int num_docs, int max_blks,
    int32_t* __restrict__ qd, int32_t* __restrict__ ql, int32_t* __restrict__ kd, int32_t* __restrict__ kl
) {
    extern __shared__ uint64_t skeys[];
    int tid = threadIdx.x;
    __shared__ int s_total;
    __shared__ int32_t s_doc[2048], s_off[2048], s_dl[2048];
    if (tid == 0) {
        int tot = 0;
        for (int d = 0; d < num_docs; ++d) {
            int dl = cu[d + 1] - cu[d];
            for (int off = 0; off < dl; off += 64) { s_doc[tot] = d; s_off[tot] = off; s_dl[tot] = dl; ++tot; }
        }
        s_total = tot;
    }
    __syncthreads();
    int tot = s_total, p2 = 1;
    while (p2 < tot) p2 <<= 1;

    auto sort_write = [&](bool is_key, int32_t* out_d, int32_t* out_l) {
        for (int i = tid; i < p2; i += 256) {
            if (i < tot) {
                int w = is_key ? (s_dl[i] - s_off[i]) : min(s_dl[i], s_off[i] + 64);
                skeys[i] = ((uint64_t)(0x7FFFFFFFu - (uint32_t)w) << 32) | (uint32_t)i;
            } else {
                skeys[i] = 0xFFFFFFFFFFFFFFFFULL;
            }
        }
        __syncthreads();
        for (int k = 2; k <= p2; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < p2; i += 256) {
                    int ixj = i ^ j;
                    if (ixj > i) {
                        bool asc = ((i & k) == 0);
                        uint64_t a = skeys[i], b = skeys[ixj];
                        if ((a > b) == asc) { skeys[i] = b; skeys[ixj] = a; }
                    }
                }
                __syncthreads();
            }
        }
        for (int i = tid; i < tot; i += 256) { int src = (int)(skeys[i] & 0xFFFFFFFFu); out_d[i] = s_doc[src]; out_l[i] = s_off[src]; }
        for (int i = tot + tid; i < max_blks; i += 256) { out_d[i] = -1; out_l[i] = 0; }
        __syncthreads();
    };
    sort_write(false, qd, ql);
    sort_write(true, kd, kl);
}

__global__ void d512_preproc_d_kernel(const __nv_bfloat16* __restrict__ O, const __nv_bfloat16* __restrict__ dO, float* __restrict__ D, int T, int Hq, int64_t sdot, int64_t sdoh) {
    int t = blockIdx.x * 4 + (threadIdx.x >> 5), hq = blockIdx.y, lane = threadIdx.x & 31;
    if (t >= T) return;
    const __nv_bfloat16 *op = O + ((int64_t)t * Hq + hq) * 512, *dp = dO + (int64_t)t * sdot + (int64_t)hq * sdoh;
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int c = k * 64 + lane * 2;
        float2 ov = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(op + c)), dv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dp + c));
        s += ov.x * dv.x + ov.y * dv.y;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffff, s, off);
    if (lane == 0) D[(int64_t)hq * T + t] = s;
}

__global__ void d512_reduce_splits_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n4, int splits) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    const float4* sp = reinterpret_cast<const float4*>(src);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < splits; ++s) {
        float4 v = sp[(int64_t)s * n4 + idx];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    __nv_bfloat162 a = __floats2bfloat162_rn(acc.x, acc.y), b = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 out{*reinterpret_cast<uint32_t*>(&a), *reinterpret_cast<uint32_t*>(&b)};
    reinterpret_cast<uint2*>(dst)[idx] = out;
}

// 3-WG Warp-Specialized TMA + 50/50 Split-WG Softmax + 2x m64n128 SS FWD (0 spills, 0 warnings).
__global__ __launch_bounds__(384, 1) void d512_keqv_fwd_kernel(
    const __grid_constant__ CUtensorMap tmQ, const __grid_constant__ CUtensorMap tmK, const __grid_constant__ CUtensorMap tmV,
    __nv_bfloat16* __restrict__ O, float* __restrict__ LSE,
    const int32_t* __restrict__ cu, const int32_t* __restrict__ qd, const int32_t* __restrict__ ql,
    int T, int Hq, int group, float scale
) {
    constexpr float LOG2E = 1.4426950408889634f, LN2 = 0.6931471805599453f;
    int blk = blockIdx.x, hq = blockIdx.y, doc = qd[blk];
    if (doc < 0) return;
    int hk = hq / group, q0 = ql[blk], ds = cu[doc], dl = cu[doc + 1] - ds;
    int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;

    extern __shared__ __align__(1024) uint8_t smem[];
    auto *sQ = reinterpret_cast<__nv_bfloat16*>(smem), *sK0 = sQ + 8 * 4096, *sK1 = sK0 + 8 * 4096, *sVrot = sK1 + 8 * 4096;
    auto *sTmpF = reinterpret_cast<float*>(sVrot + 2 * 4096);
    auto *sP = reinterpret_cast<__nv_bfloat16*>(sTmpF);
    float *sA = reinterpret_cast<float*>(sP + 4096);
    auto *mb = reinterpret_cast<uint64_t*>(sTmpF + 4096);
    uint64_t *mb_q = mb + 0, *mb_kf = mb + 1, *mb_ke = mb + 3, *mb_vf = mb + 5, *mb_ve = mb + 6;

    if (tid == 0) {
        mbar_init(mb_q, 1); mbar_init(mb_kf + 0, 1); mbar_init(mb_kf + 1, 1);
        mbar_init(mb_ke + 0, 2); mbar_init(mb_ke + 1, 2); mbar_init(mb_vf, 1); mbar_init(mb_ve, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    int kv_end = min(dl, q0 + 64), n_iters = (kv_end + 63) >> 6;
    if (wg == 2) {
        reg_dec<40>();
        if (lt == 0) {
            mbar_expect_tx(mb_q, 64 * 1024);
            #pragma unroll
            for (int t = 0; t < 8; ++t) tma_4d(sQ + t * 4096, &tmQ, mb_q, 0, ds + q0, t, hq);
            int ke_ph[2] = {0, 0}, ve_ph = 0;
            if (n_iters > 0) {
                mbar_expect_tx(mb_kf + 0, 64 * 1024);
                tma_4d(sK0 + 0 * 4096, &tmK, mb_kf + 0, 0, ds, 0, hk);
                tma_4d(sK0 + 1 * 4096, &tmK, mb_kf + 0, 0, ds, 1, hk);
                #pragma unroll
                for (int t = 2; t < 8; ++t) tma_4d(sK0 + t * 4096, &tmV, mb_kf + 0, 0, ds, t, hk);
            }
            for (int it = 0; it < n_iters; ++it) {
                int n0 = it * 64;
                if (it > 0) { mbar_wait(mb_ve, ve_ph); ve_ph ^= 1; }
                mbar_expect_tx(mb_vf, 16 * 1024);
                tma_4d(sVrot + 0 * 4096, &tmV, mb_vf, 0, ds + n0, 0, hk);
                tma_4d(sVrot + 1 * 4096, &tmV, mb_vf, 0, ds + n0, 1, hk);
                int nx = it + 1;
                if (nx < n_iters) {
                    int nst = nx & 1, nn0 = nx * 64;
                    if (nx >= 2) { mbar_wait(mb_ke + nst, ke_ph[nst]); ke_ph[nst] ^= 1; }
                    auto *dst = nst ? sK1 : sK0;
                    mbar_expect_tx(mb_kf + nst, 64 * 1024);
                    tma_4d(dst + 0 * 4096, &tmK, mb_kf + nst, 0, ds + nn0, 0, hk);
                    tma_4d(dst + 1 * 4096, &tmK, mb_kf + nst, 0, ds + nn0, 1, hk);
                    #pragma unroll
                    for (int t = 2; t < 8; ++t) tma_4d(dst + t * 4096, &tmV, mb_kf + nst, 0, ds + nn0, t, hk);
                }
            }
        }
        return;
    }

    reg_inc<232>();
    int warp = lt >> 5, lane = lt & 31, r0 = warp * 16 + (lane >> 2), r1 = r0 + 8, gm0 = q0 + r0, gm1 = q0 + r1;
    int my_r = (wg == 0) ? r0 : r1, my_gm = q0 + my_r;

    mbar_wait(mb_q, 0);
    float a0[32] = {0}, a1[32] = {0}, a2[32] = {0}, a3[32] = {0}, m_my = -1e30f, l_my = 0.0f, sl2 = scale * LOG2E;
    int kf_ph[2] = {0, 0}, vf_ph = 0;

    for (int it = 0; it < n_iters; ++it) {
        int st = it & 1, n0 = it * 64;
        auto *sKc = st ? sK1 : sK0;
        mbar_wait(mb_kf + st, kf_ph[st]); kf_ph[st] ^= 1;

        float s[32] = {0};
        wg_fence();
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint64_t dA = desc128<8>(sQ + (wg * 4 + t) * 4096), dB = desc128<8>(sKc + (wg * 4 + t) * 4096);
            #pragma unroll
            for (int k = 0; k < 4; ++k) mma_ss_64x64(s, dA + 2 * k, dB + 2 * k);
        }
        wg_commit(); wg_wait<0>();

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int b = (wg == 0 ? 0 : 2048) + (lt << 4) + 2 * j;
            if (wg == 0) { sTmpF[b] = s[4*j+2]; sTmpF[b+1] = s[4*j+3]; }
            else         { sTmpF[b] = s[4*j+0]; sTmpF[b+1] = s[4*j+1]; }
        }
        math_sync();

        bool ca = (n0 + 64 > q0);
        float rm = m_my;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int b = (wg == 0 ? 2048 : 0) + (lt << 4) + 2 * j, gn0 = n0 + j * 8 + (lane & 3) * 2, gn1 = gn0 + 1;
            float v0 = ((wg == 0 ? s[4*j+0] : s[4*j+2]) + sTmpF[b]) * sl2;
            float v1 = ((wg == 0 ? s[4*j+1] : s[4*j+3]) + sTmpF[b+1]) * sl2;
            if (ca) { if (gn0 > my_gm || gn0 >= dl) v0 = -1e30f; if (gn1 > my_gm || gn1 >= dl) v1 = -1e30f; }
            s[2*j+0] = v0; s[2*j+1] = v1; rm = fmaxf(rm, fmaxf(v0, v1));
        }
        rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 1)); rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 2));
        float al = exp2f(m_my - rm); m_my = rm;
        float sl = 0.0f; uint32_t pv[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float p0 = exp2f(s[2*j+0] - m_my), p1 = exp2f(s[2*j+1] - m_my);
            sl += p0 + p1; pv[j] = pbf2(p0, p1);
        }
        sl += __shfl_xor_sync(0xffffffff, sl, 1); sl += __shfl_xor_sync(0xffffffff, sl, 2);
        l_my = l_my * al + sl;

        math_sync();
        #pragma unroll
        for (int j = 0; j < 8; ++j) st_swiz64(sP, my_r, j * 8 + (lane & 3) * 2, pv[j]);
        if ((lane & 3) == 0) sA[my_r] = al;
        math_sync();

        float al0 = sA[r0], al1 = sA[r1];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            a0[4*j+0]*=al0; a0[4*j+1]*=al0; a0[4*j+2]*=al1; a0[4*j+3]*=al1;
            a1[4*j+0]*=al0; a1[4*j+1]*=al0; a1[4*j+2]*=al1; a1[4*j+3]*=al1;
            a2[4*j+0]*=al0; a2[4*j+1]*=al0; a2[4*j+2]*=al1; a2[4*j+3]*=al1;
            a3[4*j+0]*=al0; a3[4*j+1]*=al0; a3[4*j+2]*=al1; a3[4*j+3]*=al1;
        }

        uint64_t dP = desc128<8>(sP);
        if (wg == 0) {
            mbar_wait(mb_vf, vf_ph); vf_ph ^= 1;
            uint64_t dB0 = desc128<512>(sVrot), dB1 = desc128<512>(sKc + 2 * 4096);
            wg_fence();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                mma_ss_64x128_tb(a0, a1, dP + 2 * k, dB0 + 128 * k);
                mma_ss_64x128_tb(a2, a3, dP + 2 * k, dB1 + 128 * k);
            }
            wg_commit(); wg_wait<0>();
            if (lt == 0) { mbar_arrive(mb_ke + st); mbar_arrive(mb_ve); }
        } else {
            uint64_t dB0 = desc128<512>(sKc + 4 * 4096), dB1 = desc128<512>(sKc + 6 * 4096);
            wg_fence();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                mma_ss_64x128_tb(a0, a1, dP + 2 * k, dB0 + 128 * k);
                mma_ss_64x128_tb(a2, a3, dP + 2 * k, dB1 + 128 * k);
            }
            wg_commit(); wg_wait<0>();
            if (lt == 0) mbar_arrive(mb_ke + st);
        }
    }

    if ((lane & 3) == 0) {
        sA[my_r] = 1.0f / l_my;
        if (my_gm < dl) LSE[(int64_t)hq * T + ds + my_gm] = m_my * LN2 + logf(l_my);
    }
    math_sync();
    float il0 = sA[r0], il1 = sA[r1];
    int64_t row0 = ((int64_t)(ds + gm0) * Hq + hq) * 512, row1 = ((int64_t)(ds + gm1) * Hq + hq) * 512;
    if (wg == 0) {
        st_tile<true>(a0, O, row0, row1, gm0 < dl, gm1 < dl, 0, lane, il0, il1);
        st_tile<true>(a1, O, row0, row1, gm0 < dl, gm1 < dl, 256, lane, il0, il1);
        st_tile<true>(a2, O, row0, row1, gm0 < dl, gm1 < dl, 128, lane, il0, il1);
        st_tile<true>(a3, O, row0, row1, gm0 < dl, gm1 < dl, 192, lane, il0, il1);
    } else {
        st_tile<true>(a0, O, row0, row1, gm0 < dl, gm1 < dl, 64, lane, il0, il1);
        st_tile<true>(a1, O, row0, row1, gm0 < dl, gm1 < dl, 320, lane, il0, il1);
        st_tile<true>(a2, O, row0, row1, gm0 < dl, gm1 < dl, 384, lane, il0, il1);
        st_tile<true>(a3, O, row0, row1, gm0 < dl, gm1 < dl, 448, lane, il0, il1);
    }
}

// 3-WG Warp-Specialized (WG2 TMA producer, WG0/WG1 math) + BN=32 ST2 + mma_rs_64x64/192 BWD_DQ (0 spills).
__global__ __launch_bounds__(384, 1) void d512_keqv_bwd_dq_kernel(
    const __grid_constant__ CUtensorMap tmQ, const __grid_constant__ CUtensorMap tmDO,
    const __grid_constant__ CUtensorMap tmK32, const __grid_constant__ CUtensorMap tmV32,
    __nv_bfloat16* __restrict__ dQ, const float* __restrict__ LSE, const float* __restrict__ Dp,
    const int32_t* __restrict__ cu, const int32_t* __restrict__ qd, const int32_t* __restrict__ ql,
    int T, int Hq, int group, float scale
) {
    constexpr float LOG2E = 1.4426950408889634f;
    int blk = blockIdx.x, hq = blockIdx.y, doc = qd[blk];
    if (doc < 0) return;
    int hk = hq / group, q0 = ql[blk], ds = cu[doc], dl = cu[doc + 1] - ds;
    int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;

    extern __shared__ __align__(1024) uint8_t smem[];
    auto *sQ = reinterpret_cast<__nv_bfloat16*>(smem), *sDO = sQ + 8 * 4096;
    auto *sKV0 = sDO + 8 * 4096, *sKV1 = sKV0 + 10 * 2048;
    auto *sTmpF = reinterpret_cast<float*>(sKV1 + 10 * 2048);
    auto *sDS = reinterpret_cast<uint32_t*>(sTmpF + 2048);
    auto *mb = reinterpret_cast<uint64_t*>(sDS + 1024);
    uint64_t *mb_q = mb + 0, *mb_kvf = mb + 1, *mb_kve = mb + 3;

    if (tid == 0) {
        mbar_init(mb_q, 1); mbar_init(mb_kvf + 0, 1); mbar_init(mb_kvf + 1, 1);
        mbar_init(mb_kve + 0, 2); mbar_init(mb_kve + 1, 2);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    int kv_end = min(dl, q0 + 64), n_iters = (kv_end + 31) >> 5;
    if (wg == 2) {
        reg_dec<40>();
        if (lt == 0) {
            mbar_expect_tx(mb_q, 128 * 1024);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                tma_4d(sQ + t * 4096, &tmQ, mb_q, 0, ds + q0, t, hq);
                tma_4d(sDO + t * 4096, &tmDO, mb_q, 0, ds + q0, (t == 1 ? 4 : (t == 4 ? 1 : t)), hq);
            }
            int kve_ph[2] = {0, 0};
            for (int it = 0; it < n_iters; ++it) {
                int st = it & 1, n0 = it * 32;
                if (it >= 2) { mbar_wait(mb_kve + st, kve_ph[st]); kve_ph[st] ^= 1; }
                auto *dst = st ? sKV1 : sKV0;
                uint64_t *m = mb_kvf + st;
                mbar_expect_tx(m, 40 * 1024);
                tma_4d(dst + 0 * 2048, &tmK32, m, 0, ds + n0, 0, hk);
                tma_4d(dst + 1 * 2048, &tmK32, m, 0, ds + n0, 1, hk);
                #pragma unroll
                for (int t = 0; t < 8; ++t) tma_4d(dst + (2 + t) * 2048, &tmV32, m, 0, ds + n0, t, hk);
            }
        }
        return;
    }

    reg_inc<232>();
    int warp = lt >> 5, lane = lt & 31, r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    int gm0 = q0 + r0, gm1 = q0 + r1, my_gm = (wg == 0) ? gm0 : gm1;
    float my_lse = (my_gm < dl) ? LSE[(int64_t)hq * T + ds + my_gm] * LOG2E : 0.0f;
    float Di0 = (gm0 < dl) ? Dp[(int64_t)hq * T + ds + gm0] : 0.0f;
    float Di1 = (gm1 < dl) ? Dp[(int64_t)hq * T + ds + gm1] : 0.0f;
    float dq0[32] = {0}, dq1[32] = {0}, dq2[32] = {0}, dq3[32] = {0}, sl2 = scale * LOG2E;
    int kvf_ph[2] = {0, 0};

    mbar_wait(mb_q, 0);
    for (int it = 0; it < n_iters; ++it) {
        int st = it & 1, n0 = it * 32;
        auto *sKc = st ? sKV1 : sKV0;
        mbar_wait(mb_kvf + st, kvf_ph[st]); kvf_ph[st] ^= 1;

        float acc[16] = {0};
        if (wg == 0) {
            mma_ss_8x4<4096, 2048, true>(acc, sQ, sKc);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                sTmpF[(lt << 3) + 2*j + 0] = acc[4*j + 2];
                sTmpF[(lt << 3) + 2*j + 1] = acc[4*j + 3];
            }
        } else {
            mma_ss_8x4<4096, 2048, false>(acc, sDO, sKc + 2 * 2048);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                sTmpF[1024 + (lt << 3) + 2*j + 0] = acc[4*j + 0] - Di0;
                sTmpF[1024 + (lt << 3) + 2*j + 1] = acc[4*j + 1] - Di0;
            }
        }
        math_sync();

        bool ca = (n0 + 32 > q0);
        uint32_t my_ds[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int gn0 = n0 + j * 8 + (lane & 3) * 2, gn1 = gn0 + 1;
            int b = (wg == 0 ? 1024 : 0) + (lt << 3) + 2*j;
            float s0 = (wg == 0) ? acc[4*j + 0] : sTmpF[b + 0], s1 = (wg == 0) ? acc[4*j + 1] : sTmpF[b + 1];
            float dp0 = (wg == 0) ? sTmpF[b + 0] : (acc[4*j + 2] - Di1), dp1 = (wg == 0) ? sTmpF[b + 1] : (acc[4*j + 3] - Di1);
            float p0 = exp2f(s0 * sl2 - my_lse), p1 = exp2f(s1 * sl2 - my_lse);
            if (ca) { if (gn0 > my_gm || gn0 >= dl) p0 = 0.0f; if (gn1 > my_gm || gn1 >= dl) p1 = 0.0f; }
            my_ds[j] = pbf2(p0 * dp0, p1 * dp1);
            sDS[wg * 512 + (lt << 2) + j] = my_ds[j];
        }
        math_sync();

        uint32_t dsr[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t oth = sDS[(wg ^ 1) * 512 + (lt << 2) + j];
            dsr[2 * j + 0] = (wg == 0) ? my_ds[j] : oth;
            dsr[2 * j + 1] = (wg == 0) ? oth : my_ds[j];
        }
        uint64_t b0 = desc128<8>(sKc + wg * 2048), b3 = desc128<256>(sKc + (wg == 0 ? 4 : 7) * 2048);
        wg_fence();
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            uint32_t a0 = dsr[4*k+0], a1 = dsr[4*k+1], a2 = dsr[4*k+2], a3 = dsr[4*k+3];
            mma_rs_64x64(dq0, a0, a1, a2, a3, b0 + 128 * k);
            mma_rs_64x192(dq1, dq2, dq3, a0, a1, a2, a3, b3 + 128 * k);
        }
        wg_commit(); wg_wait<0>();
        if (lt == 0) mbar_arrive(mb_kve + st);
    }
    int off_k = wg * 64, base_v = (wg == 0 ? 128 : 320);
    int64_t row0 = ((int64_t)(ds + gm0) * Hq + hq) * 512, row1 = ((int64_t)(ds + gm1) * Hq + hq) * 512;
    st_tile<true>(dq0, dQ, row0, row1, gm0 < dl, gm1 < dl, off_k, lane, scale, scale);
    st_tile<true>(dq1, dQ, row0, row1, gm0 < dl, gm1 < dl, base_v + 0, lane, scale, scale);
    st_tile<true>(dq2, dQ, row0, row1, gm0 < dl, gm1 < dl, base_v + 64, lane, scale, scale);
    st_tile<true>(dq3, dQ, row0, row1, gm0 < dl, gm1 < dl, base_v + 128, lane, scale, scale);
}

// 3-WG Warp-Specialized BM=64 TMA + m64n64/m64n192 SS BWD_DKV (50/50 balanced, 0 spills, 0 warnings).
template <bool OUT_BF16>
__global__ __launch_bounds__(384, 1) void d512_keqv_bwd_dkv_kernel(
    const __grid_constant__ CUtensorMap tmQ, const __grid_constant__ CUtensorMap tmK,
    const __grid_constant__ CUtensorMap tmV, const __grid_constant__ CUtensorMap tmDO,
    void* __restrict__ dKo, void* __restrict__ dVo,
    const float* __restrict__ LSE, const float* __restrict__ Dp,
    const int32_t* __restrict__ cu, const int32_t* __restrict__ kd, const int32_t* __restrict__ kl,
    int T, int Hk, int group, int splits, int hpc, float scale
) {
    constexpr float LOG2E = 1.4426950408889634f;
    int blk = blockIdx.x, hs = blockIdx.y, doc = kd[blk];
    if (doc < 0) return;
    int hk = hs / splits, sub = hs % splits, hq0 = hk * group + sub * hpc;
    int k0 = kl[blk], ds = cu[doc], dl = cu[doc + 1] - ds;
    int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;

    extern __shared__ __align__(1024) uint8_t smem[];
    auto *sKV = reinterpret_cast<__nv_bfloat16*>(smem), *sQ = sKV + 10 * 4096, *sDO = sQ + 8 * 4096;
    auto *sTmpF = reinterpret_cast<float*>(sDO + 8 * 4096);
    auto *sP = reinterpret_cast<__nv_bfloat16*>(sTmpF), *sDS = sP + 4096;
    float *sL0 = sTmpF + 4096, *sD0 = sL0 + 64, *sL1 = sD0 + 64, *sD1 = sL1 + 64;
    auto *mb = reinterpret_cast<uint64_t*>(sD1 + 64);
    uint64_t *mb_kv = mb + 0, *mb_qf = mb + 1, *mb_qe = mb + 2, *mb_dof = mb + 3, *mb_doe = mb + 4;

    if (tid == 0) {
        mbar_init(mb_kv, 1); mbar_init(mb_qf, 1); mbar_init(mb_qe, 2); mbar_init(mb_dof, 1); mbar_init(mb_doe, 2);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    int n_iters = (dl - k0 + 63) >> 6;
    if (wg == 2) {
        reg_dec<40>();
        if (lt == 0) {
            mbar_expect_tx(mb_kv, 80 * 1024);
            tma_4d(sKV + 0 * 4096, &tmK, mb_kv, 0, ds + k0, 0, hk);
            tma_4d(sKV + 1 * 4096, &tmK, mb_kv, 0, ds + k0, 1, hk);
            #pragma unroll
            for (int t = 0; t < 8; ++t) tma_4d(sKV + (2 + t) * 4096, &tmV, mb_kv, 0, ds + k0, t, hk);
            int qe_ph = 0, doe_ph = 0;
            bool first_q = true, first_do = true;
            for (int g = 0; g < hpc; ++g) {
                int hq = hq0 + g;
                for (int it = 0; it < n_iters; ++it) {
                    int m0 = k0 + it * 64;
                    if (!first_do) { mbar_wait(mb_doe, doe_ph); doe_ph ^= 1; }
                    first_do = false;
                    mbar_expect_tx(mb_dof, 64 * 1024);
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) tma_4d(sDO + t * 4096, &tmDO, mb_dof, 0, ds + m0, (t == 1 ? 4 : (t == 4 ? 1 : t)), hq);
                    if (!first_q) { mbar_wait(mb_qe, qe_ph); qe_ph ^= 1; }
                    first_q = false;
                    mbar_expect_tx(mb_qf, 64 * 1024);
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) tma_4d(sQ + t * 4096, &tmQ, mb_qf, 0, ds + m0, t, hq);
                }
            }
        }
        return;
    }

    reg_inc<232>();
    int warp = lt >> 5, lane = lt & 31, r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    int my_r = (wg == 0) ? r0 : r1, my_gn = k0 + my_r;

    mbar_wait(mb_kv, 0);
    float dk0[32] = {0}, dv0[32] = {0}, dv1[32] = {0}, dv2[32] = {0}, dv3[32] = {0}, sl2 = scale * LOG2E;
    int qf_ph = 0, dof_ph = 0, step_idx = 0;

    for (int g = 0; g < hpc; ++g) {
        int hq = hq0 + g;
        const float *lh = LSE + (int64_t)hq * T + ds, *dh = Dp + (int64_t)hq * T + ds;
        for (int it = 0; it < n_iters; ++it) {
            int m0 = k0 + it * 64, sb = step_idx & 1;
            float *sL = sb ? sL1 : sL0, *sD = sb ? sD1 : sD0;
            if (wg == 0 && lt < 64) { int gm = m0 + lt; sL[lt] = gm < dl ? lh[gm] * LOG2E : 0.0f; }
            if (wg == 1 && lt < 64) { int gm = m0 + lt; sD[lt] = gm < dl ? dh[gm] : 0.0f; }

            float acc[32] = {0};
            if (wg == 0) {
                mbar_wait(mb_qf, qf_ph); qf_ph ^= 1;
                wg_fence();
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    int tk = (t < 2 ? t : t + 2);
                    uint64_t dA = desc128<8>(sKV + tk * 4096), dB = desc128<8>(sQ + t * 4096);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) mma_ss_64x64(acc, dA + 2 * k, dB + 2 * k);
                }
                wg_commit(); wg_wait<0>();
                mbar_wait(mb_dof, dof_ph); dof_ph ^= 1;
            } else {
                mbar_wait(mb_dof, dof_ph); dof_ph ^= 1;
                wg_fence();
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    uint64_t dA = desc128<8>(sKV + (2 + t) * 4096), dB = desc128<8>(sDO + t * 4096);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) mma_ss_64x64(acc, dA + 2 * k, dB + 2 * k);
                }
                wg_commit(); wg_wait<0>();
                mbar_wait(mb_qf, qf_ph); qf_ph ^= 1;
            }

            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c0 = j * 8 + (lane & 3) * 2, b = (wg == 0 ? 0 : 2048) + (lt << 4) + 2 * j;
                if (wg == 0) { sTmpF[b] = acc[4*j+2]; sTmpF[b+1] = acc[4*j+3]; }
                else         { sTmpF[b] = acc[4*j+0] - sD[c0]; sTmpF[b+1] = acc[4*j+1] - sD[c0+1]; }
            }
            math_sync();

            bool ed = (m0 < k0 + 64) || (m0 + 64 > dl);
            uint32_t pv[8], dsv[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c0 = j * 8 + (lane & 3) * 2, gm0 = m0 + c0, gm1 = gm0 + 1, b = (wg == 0 ? 2048 : 0) + (lt << 4) + 2 * j;
                float s0 = (wg == 0) ? acc[4*j+0] : sTmpF[b], s1 = (wg == 0) ? acc[4*j+1] : sTmpF[b+1];
                float dp0 = (wg == 0) ? sTmpF[b] : (acc[4*j+2] - sD[c0]), dp1 = (wg == 0) ? sTmpF[b+1] : (acc[4*j+3] - sD[c0+1]);
                float p0 = exp2f(s0 * sl2 - sL[c0]), p1 = exp2f(s1 * sl2 - sL[c0+1]);
                if (ed) { if (my_gn > gm0 || gm0 >= dl) p0 = 0.0f; if (my_gn > gm1 || gm1 >= dl) p1 = 0.0f; }
                pv[j] = pbf2(p0, p1);
                dsv[j] = pbf2(p0 == 0.0f ? 0.0f : p0 * dp0 * scale, p1 == 0.0f ? 0.0f : p1 * dp1 * scale);
            }
            math_sync();
            #pragma unroll
            for (int j = 0; j < 8; ++j) { int c0 = j * 8 + (lane & 3) * 2; st_swiz64(sP, my_r, c0, pv[j]); st_swiz64(sDS, my_r, c0, dsv[j]); }
            math_sync();

            uint64_t dP = desc128<8>(sP), dDS = desc128<8>(sDS);
            int base_v = (wg == 0) ? 2 : 5;
            uint64_t b_do0 = desc128<512>(sDO + wg * 4096), b_do3 = desc128<512>(sDO + base_v * 4096);
            wg_fence();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                mma_ss_64x64_tb(dv0, dP + 2 * k, b_do0 + 128 * k);
                mma_ss_64x192_tb(dv1, dv2, dv3, dP + 2 * k, b_do3 + 128 * k);
            }
            wg_commit(); wg_wait<0>();
            if (lt == 0) mbar_arrive(mb_doe);

            uint64_t b_q0 = desc128<512>(sQ + wg * 4096), b_q3 = desc128<512>(sQ + base_v * 4096);
            wg_fence();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                mma_ss_64x64_tb(dk0, dDS + 2 * k, b_q0 + 128 * k);
                mma_ss_64x192_tb(dv1, dv2, dv3, dDS + 2 * k, b_q3 + 128 * k);
            }
            wg_commit(); wg_wait<0>();
            if (lt == 0) mbar_arrive(mb_qe);
            ++step_idx;
        }
    }

    int gn0 = k0 + r0, gn1 = k0 + r1, off_k = wg * 64, base_v = (wg == 0 ? 128 : 320);
    int64_t sl0 = ((int64_t)sub * T + ds + gn0) * Hk + hk, sl1 = ((int64_t)sub * T + ds + gn1) * Hk + hk;
    st_tile<OUT_BF16>(dk0, dKo, sl0 * 128, sl1 * 128, gn0 < dl, gn1 < dl, off_k, lane, 1.0f, 1.0f);
    st_tile<OUT_BF16>(dv0, dVo, sl0 * 512, sl1 * 512, gn0 < dl, gn1 < dl, off_k, lane, 1.0f, 1.0f);
    st_tile<OUT_BF16>(dv1, dVo, sl0 * 512, sl1 * 512, gn0 < dl, gn1 < dl, base_v + 0, lane, 1.0f, 1.0f);
    st_tile<OUT_BF16>(dv2, dVo, sl0 * 512, sl1 * 512, gn0 < dl, gn1 < dl, base_v + 64, lane, 1.0f, 1.0f);
    st_tile<OUT_BF16>(dv3, dVo, sl0 * 512, sl1 * 512, gn0 < dl, gn1 < dl, base_v + 128, lane, 1.0f, 1.0f);
}

constexpr int _FWD_SM = 26 * 8192 + 16384 + 1024;
constexpr int _DQ_SM  = 224 * 1024;
constexpr int _DKV_SM = 26 * 8192 + 16384 + 2048;
#define _BF(x) reinterpret_cast<const __nv_bfloat16*>((x).data_ptr())
#define _I32(x) (x).data_ptr<int32_t>()
#define _STRM at::cuda::getCurrentCUDAStream().stream()

void init_smem() {
    cudaFuncSetAttribute(d512_keqv_fwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, _FWD_SM);
    cudaFuncSetAttribute(d512_keqv_bwd_dq_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, _DQ_SM);
    cudaFuncSetAttribute(d512_keqv_bwd_dkv_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, _DKV_SM);
    cudaFuncSetAttribute(d512_keqv_bwd_dkv_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, _DKV_SM);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void build_lpt_gpu(torch::Tensor cu, int max_blks, torch::Tensor qd, torch::Tensor ql, torch::Tensor kd, torch::Tensor kl) {
    int p2 = 1;
    while (p2 < max_blks) p2 <<= 1;
    build_lpt_gpu_kernel<<<1, 256, p2 * sizeof(uint64_t), _STRM>>>(_I32(cu), cu.size(0) - 1, max_blks, _I32(qd), _I32(ql), _I32(kd), _I32(kl));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void fwd_keqv(torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor O, torch::Tensor LSE, torch::Tensor cu, torch::Tensor qd, torch::Tensor ql, double scale) {
    int T = Q.size(0), Hq = Q.size(1), Hk = K.size(1);
    auto tmQ = make_tma_4d(Q.data_ptr(), T, Hq, 8, Q.stride(0), Q.stride(1), 64);
    auto tmK = make_tma_4d(K.data_ptr(), T, Hk, 2, K.stride(0), K.stride(1), 64);
    auto tmV = make_tma_4d(V.data_ptr(), T, Hk, 8, V.stride(0), V.stride(1), 64);
    d512_keqv_fwd_kernel<<<dim3(qd.size(0), Hq), 384, _FWD_SM, _STRM>>>(tmQ, tmK, tmV, reinterpret_cast<__nv_bfloat16*>(O.data_ptr()), LSE.data_ptr<float>(), _I32(cu), _I32(qd), _I32(ql), T, Hq, Hq / Hk, (float)scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void preproc_d(torch::Tensor O, torch::Tensor dO, torch::Tensor D) {
    d512_preproc_d_kernel<<<dim3((O.size(0) + 3) / 4, O.size(1)), 128, 0, _STRM>>>(_BF(O), _BF(dO), D.data_ptr<float>(), O.size(0), O.size(1), dO.stride(0), dO.stride(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void bwd_dq_keqv(torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor dO, torch::Tensor dQ, torch::Tensor LSE, torch::Tensor Dp, torch::Tensor cu, torch::Tensor qd, torch::Tensor ql, double scale) {
    int T = Q.size(0), Hq = Q.size(1), Hk = K.size(1);
    auto tmQ = make_tma_4d(Q.data_ptr(), T, Hq, 8, Q.stride(0), Q.stride(1), 64);
    auto tmDO = make_tma_4d(dO.data_ptr(), T, Hq, 8, dO.stride(0), dO.stride(1), 64);
    auto tmK32 = make_tma_4d(K.data_ptr(), T, Hk, 2, K.stride(0), K.stride(1), 32);
    auto tmV32 = make_tma_4d(V.data_ptr(), T, Hk, 8, V.stride(0), V.stride(1), 32);
    d512_keqv_bwd_dq_kernel<<<dim3(qd.size(0), Hq), 384, _DQ_SM, _STRM>>>(tmQ, tmDO, tmK32, tmV32, reinterpret_cast<__nv_bfloat16*>(dQ.data_ptr()), LSE.data_ptr<float>(), Dp.data_ptr<float>(), _I32(cu), _I32(qd), _I32(ql), T, Hq, Hq / Hk, (float)scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void bwd_dkv_keqv(torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor dO, torch::Tensor dK, torch::Tensor dV, torch::Tensor LSE, torch::Tensor Dp, torch::Tensor cu, torch::Tensor kd, torch::Tensor kl, int splits, double scale) {
    int T = Q.size(0), Hq = Q.size(1), Hk = K.size(1), group = Hq / Hk;
    auto tmQ = make_tma_4d(Q.data_ptr(), T, Hq, 8, Q.stride(0), Q.stride(1), 64);
    auto tmK = make_tma_4d(K.data_ptr(), T, Hk, 2, K.stride(0), K.stride(1), 64);
    auto tmV = make_tma_4d(V.data_ptr(), T, Hk, 8, V.stride(0), V.stride(1), 64);
    auto tmDO = make_tma_4d(dO.data_ptr(), T, Hq, 8, dO.stride(0), dO.stride(1), 64);
    if (splits == 1) d512_keqv_bwd_dkv_kernel<true><<<dim3(kd.size(0), Hk * splits), 384, _DKV_SM, _STRM>>>(tmQ, tmK, tmV, tmDO, dK.data_ptr(), dV.data_ptr(), LSE.data_ptr<float>(), Dp.data_ptr<float>(), _I32(cu), _I32(kd), _I32(kl), T, Hk, group, splits, group / splits, (float)scale);
    else             d512_keqv_bwd_dkv_kernel<false><<<dim3(kd.size(0), Hk * splits), 384, _DKV_SM, _STRM>>>(tmQ, tmK, tmV, tmDO, dK.data_ptr(), dV.data_ptr(), LSE.data_ptr<float>(), Dp.data_ptr<float>(), _I32(cu), _I32(kd), _I32(kl), T, Hk, group, splits, group / splits, (float)scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void reduce_splits(torch::Tensor PK, torch::Tensor PV, torch::Tensor OK, torch::Tensor OV) {
    int sp = PK.size(0);
    int64_t nk4 = OK.numel() / 4, nv4 = OV.numel() / 4;
    d512_reduce_splits_kernel<<<(nk4 + 255) / 256, 256, 0, _STRM>>>(PK.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(OK.data_ptr()), nk4, sp);
    d512_reduce_splits_kernel<<<(nv4 + 255) / 256, 256, 0, _STRM>>>(PV.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(OV.data_ptr()), nv4, sp);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_smem", &init_smem); m.def("build_lpt_gpu", &build_lpt_gpu); m.def("fwd_keqv", &fwd_keqv);
    m.def("preproc_d", &preproc_d); m.def("bwd_dq_keqv", &bwd_dq_keqv); m.def("bwd_dkv_keqv", &bwd_dkv_keqv);
    m.def("reduce_splits", &reduce_splits);
}
"""


def _get_wgmma_ext():
    global _wgmma_ext, _wgmma_ext_failed
    if not env_flag("HALO_GEMMA4_KERNELS", True):
        return None
    if _wgmma_ext is not None:
        return _wgmma_ext
    if _wgmma_ext_failed or not is_hopper_gpu():
        _wgmma_ext_failed = True
        return None
    try:
        build_dir = Path(tempfile.gettempdir()) / "halo_hopper_d512_wgmma_v6"
        build_dir.mkdir(parents=True, exist_ok=True)
        prev = os.environ.get("TORCH_CUDA_ARCH_LIST")
        with open(build_dir / ".build.lock", "w") as lf:
            if fcntl is not None:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
                ext = cpp_extension.load_inline(
                    name="halo_hopper_d512_wgmma_v6",
                    cpp_sources="",
                    cuda_sources=_WGMMA_CUDA_SRC,
                    build_directory=str(build_dir),
                    extra_cuda_cflags=["-O3", "--use_fast_math", "--expt-relaxed-constexpr"],
                    extra_ldflags=["-lcuda"],
                    verbose=False,
                )
                ext.init_smem()
                _wgmma_ext = ext
            finally:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None) if prev is None else os.environ.__setitem__(
                    "TORCH_CUDA_ARCH_LIST", prev
                )
                if fcntl is not None:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        return _wgmma_ext
    except Exception:
        _wgmma_ext_failed = True
        return None


def _cached_lpt_table(
    cu: torch.Tensor, *, is_key: bool, cache, total: int | None = None, ext=None
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (is_key, 64)
    if cache is not None and key in cache:
        return cache[key]
    num_docs = cu.numel() - 1
    if ext is not None and total is not None and total > 0 and num_docs > 0 and cu.is_cuda:
        max_blks = min(total, (total + 63 * num_docs) // 64)
        if max_blks <= _GPU_LPT_MAX_BLOCKS:
            qd, ql, kd, kl = (torch.empty(max_blks, device=cu.device, dtype=torch.int32) for _ in range(4))
            ext.build_lpt_gpu(cu.contiguous(), max_blks, qd, ql, kd, kl)
            if cache is not None:
                cache[(False, 64)] = (qd, ql)
                cache[(True, 64)] = (kd, kl)
            return (kd, kl) if is_key else (qd, ql)
    blocks = sorted(
        (
            ((dl - off) if is_key else min(dl, off + 64), doc, off)
            for doc, dl in enumerate((cu[1:] - cu[:-1]).tolist())
            for off in range(0, dl, 64)
        ),
        key=lambda x: -x[0],
    )
    table = tuple(torch.tensor([b[i] for b in blocks], device=cu.device, dtype=torch.int32) for i in (1, 2))
    if cache is not None:
        cache[key] = table
    return table


def _tma_ok(t: torch.Tensor) -> bool:
    return (
        t.stride(-1) == 1
        and t.stride(0) >= 8
        and t.stride(1) >= 8
        and t.stride(0) % 8 == 0
        and t.stride(1) % 8 == 0
        and t.data_ptr() % 16 == 0
    )


def _to_tf3(t: torch.Tensor) -> torch.Tensor:
    b, h, s, d = t.shape
    tf = t.transpose(1, 2)
    if b == 1:
        v = tf.squeeze(0)
        return v if _tma_ok(v) else v.contiguous()
    v = tf.view(b * s, h, d) if tf.is_contiguous() else tf.contiguous().view(b * s, h, d)
    return v if _tma_ok(v) else v.contiguous()


class _HopperD512KeqvAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, cu_seqlens, scale: float, lpt_cache) -> torch.Tensor:
        b, h, s, d = query.shape
        q3, k3, v3 = _to_tf3(query), _to_tf3(key), _to_tf3(value)
        total, out3 = q3.shape[0], torch.empty((q3.shape[0], h, d), device=query.device, dtype=torch.bfloat16)
        if total == 0:
            ctx.save_for_backward(q3, k3, v3, out3, out3, cu_seqlens)
            ctx.meta = (b, h, key.shape[1], s, scale, lpt_cache, None)
            return out3.view(b, s, h, d)
        ext = _get_wgmma_ext()
        lse = torch.empty((h, total), device=query.device, dtype=torch.float32)
        qd, ql = _cached_lpt_table(cu_seqlens, is_key=False, cache=lpt_cache, total=total, ext=ext)
        ext.fwd_keqv(q3, k3, v3, out3, lse, cu_seqlens, qd, ql, scale)
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(q3, k3, v3, out3, lse, cu_seqlens)
            ctx.meta = (b, h, key.shape[1], s, scale, lpt_cache, ext)
        return out3.view(b, s, h, d)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        q3, k3, v3, out3, lse, cu = ctx.saved_tensors
        b, h, hk, s, scale, lpt_cache, ext = ctx.meta
        need_q, need_k, need_v = ctx.needs_input_grad[:3]
        total = q3.shape[0]
        if total == 0:
            return (
                torch.empty((b, h, s, 512), device=q3.device, dtype=q3.dtype) if need_q else None,
                torch.empty((b, hk, s, 128), device=k3.device, dtype=k3.dtype) if need_k else None,
                torch.empty((b, hk, s, 512), device=v3.device, dtype=v3.dtype) if need_v else None,
                None,
                None,
                None,
            )
        do3 = grad_output.reshape(total, h, 512)
        if not _tma_ok(do3):
            do3 = do3.contiguous()
        delta = torch.empty((h, total), device=q3.device, dtype=torch.float32)
        ext.preproc_d(out3, do3, delta)
        gq = gk = gv = None
        need_kv = need_k or need_v
        qd_ql = _cached_lpt_table(cu, is_key=False, cache=lpt_cache, total=total, ext=ext) if need_q else None
        kd_kl = _cached_lpt_table(cu, is_key=True, cache=lpt_cache, total=total, ext=ext) if need_kv else None
        dev = q3.device
        overlap = need_q and need_kv and not torch.cuda.is_current_stream_capturing()
        aux_stream = None
        dq3 = None
        if overlap:
            cur_stream = torch.cuda.current_stream(dev)
            aux_stream = _bwd_streams.get(dev.index)
            if aux_stream is None:
                aux_stream = torch.cuda.Stream(device=dev)
                _bwd_streams[dev.index] = aux_stream
            aux_stream.wait_stream(cur_stream)
            with torch.cuda.stream(aux_stream):
                dq3 = torch.empty((total, h, 512), device=dev, dtype=torch.bfloat16)
                ext.bwd_dq_keqv(q3, k3, v3, do3, dq3, lse, delta, cu, qd_ql[0], qd_ql[1], scale)
            for t in (q3, k3, v3, do3, lse, delta, cu, qd_ql[0], qd_ql[1], dq3):
                t.record_stream(aux_stream)
        elif need_q:
            dq3 = torch.empty((total, h, 512), device=dev, dtype=torch.bfloat16)
            ext.bwd_dq_keqv(q3, k3, v3, do3, dq3, lse, delta, cu, qd_ql[0], qd_ql[1], scale)
        if need_kv:
            grp = h // hk
            sp = 4 if grp % 4 == 0 else (2 if grp % 2 == 0 else 1)
            bdt = torch.bfloat16 if sp == 1 else torch.float32
            dk_b = torch.empty((sp, total, hk, 128), device=k3.device, dtype=bdt)
            dv_b = torch.empty((sp, total, hk, 512), device=v3.device, dtype=bdt)
            ext.bwd_dkv_keqv(q3, k3, v3, do3, dk_b, dv_b, lse, delta, cu, kd_kl[0], kd_kl[1], sp, scale)
            if sp == 1:
                dk3, dv3 = dk_b[0], dv_b[0]
            else:
                dk3 = torch.empty((total, hk, 128), device=k3.device, dtype=torch.bfloat16)
                dv3 = torch.empty((total, hk, 512), device=v3.device, dtype=torch.bfloat16)
                ext.reduce_splits(dk_b, dv_b, dk3, dv3)
            gk = dk3.view(b, s, hk, 128).transpose(1, 2) if need_k else None
            gv = dv3.view(b, s, hk, 512).transpose(1, 2) if need_v else None
        if overlap:
            cur_stream.wait_stream(aux_stream)
            dq3.record_stream(cur_stream)
        if dq3 is not None:
            gq = dq3.view(b, s, h, 512).transpose(1, 2)
        return gq, gk, gv, None, None, None


def supports_hopper_d512_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *, keqv_perm: bool = False
) -> bool:
    return (
        keqv_perm
        and is_hopper_gpu()
        and env_flag("HALO_GEMMA4_KERNELS", True)
        and not _wgmma_ext_failed
        and query.is_cuda
        and query.dtype == key.dtype == value.dtype == torch.bfloat16
        and query.shape[-1] == value.shape[-1] == HOPPER_D512_HEAD_DIM
        and key.shape[-1] == HOPPER_D512_ROT_DIM
        and key.shape[1] == value.shape[1]
        and query.shape[1] % key.shape[1] == 0
        and not torch.are_deterministic_algorithms_enabled()
        and _get_wgmma_ext() is not None
    )


def hopper_d512_varlen_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scaling: float,
    *,
    lpt_cache=None,
    keqv_perm: bool = True,
) -> torch.Tensor:
    with torch.autocast(query.device.type, enabled=False):
        return _HopperD512KeqvAttention.apply(query, key, value, cu_seqlens, float(scaling), lpt_cache)


def warm_hopper_d512_attention(
    heads: int, kv_heads: int, *, scaling: float, device: torch.device, keqv_perm: bool = True
) -> None:
    if not keqv_perm or _get_wgmma_ext() is None:
        return
    cu = torch.tensor([0, 128, 193], device=device, dtype=torch.int32)
    q = torch.zeros((1, heads, 193, 512), device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.zeros((1, kv_heads, 193, 128), device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.zeros((1, kv_heads, 193, 512), device=device, dtype=torch.bfloat16, requires_grad=True)
    hopper_d512_varlen_causal_attention(q, k, v, cu, scaling).sum().backward()
