"""Hopper (SM90a) native 2-warp-group WGMMA varlen causal FlashAttention for 512-wide Gemma 4 ``k_eq_v`` heads.

Operates on ``w_k``-absorbed inputs whose ``Q`` and ``V`` use channel involution ``[64:128] <-> [256:320]`` and ``K``
carries only the 128 rotated channels, reading unpermuted ``dO`` directly on backward with zero intermediate copy and
LPT-scheduled packed documents.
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

_wgmma_ext = None
_wgmma_ext_failed = False

_WGMMA_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint64_t desc128(const void* p) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    return (uint64_t)((a >> 4) & 0x3FFF) | ((uint64_t)8 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg0_sync()  { asm volatile("bar.sync 1, 128;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cp16(void* s, const void* g, bool p) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(s));
    if (p) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(g));
    else   asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(a), "l"(g));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint32_t pbf2(float a, float b) { __nv_bfloat162 v = __floats2bfloat162_rn(a, b); return *reinterpret_cast<const uint32_t*>(&v); }

#define _W32 "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]), \
             "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]), \
             "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]), \
             "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
#define _W16 "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]), \
             "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])

__device__ __forceinline__ void mma_ss_64x64(float d[32], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n" : _W32 : "l"(a), "l"(b));
}
__device__ __forceinline__ void mma_ss_64x32(float d[16], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;\n" : _W16 : "l"(a), "l"(b));
}
__device__ __forceinline__ void mma_rs_64x64(float d[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n" : _W32 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
}
template <int SA, int SB, bool KEQV_A, bool KEQV_B>
__device__ __forceinline__ void mma_ss_8x4(float acc[16], const __nv_bfloat16* sA, const __nv_bfloat16* sB) {
    wg_fence();
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        int ta = KEQV_A ? (t < 2 ? t : t + 2) : t, tb = KEQV_B ? (t < 2 ? t : t + 2) : t;
        uint64_t dA = desc128(sA + ta * SA), dB = desc128(sB + tb * SB);
        #pragma unroll
        for (int k = 0; k < 4; ++k) mma_ss_64x32(acc, dA + 2 * k, dB + 2 * k);
    }
    wg_commit(); wg_wait<0>();
}
template <int K>
__device__ __forceinline__ void mma_rs_4(float a0[32], float a1[32], float a2[32], float a3[32], const uint32_t* reg, uint64_t b0, uint64_t b1, uint64_t b2, uint64_t b3) {
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        uint32_t r0 = reg[4*k+0], r1 = reg[4*k+1], r2 = reg[4*k+2], r3 = reg[4*k+3];
        mma_rs_64x64(a0, r0, r1, r2, r3, b0 + 128*k); mma_rs_64x64(a1, r0, r1, r2, r3, b1 + 128*k);
        mma_rs_64x64(a2, r0, r1, r2, r3, b2 + 128*k); mma_rs_64x64(a3, r0, r1, r2, r3, b3 + 128*k);
    }
}
__device__ __forceinline__ void ld64(__nv_bfloat16* d, const __nv_bfloat16* s, int64_t rs, int r0, int mr, int c0, int tid) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int i = tid + it * 256, r = i >> 3, c = i & 7, gr = r0 + r;
        cp16(d + r * 64 + (c ^ (r & 7)) * 8, s + (int64_t)gr * rs + c0 + c * 8, gr < mr);
    }
}
__device__ __forceinline__ void ld32(__nv_bfloat16* d, const __nv_bfloat16* s, int64_t rs, int r0, int mr, int c0, int tid) {
    int r = tid >> 3, c = tid & 7, gr = r0 + r;
    cp16(d + r * 64 + (c ^ (r & 7)) * 8, s + (int64_t)gr * rs + c0 + c * 8, gr < mr);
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

__global__ void d512_reduce_splits_kernel(const float* __restrict__ PK, const float* __restrict__ PV, __nv_bfloat16* __restrict__ OK, __nv_bfloat16* __restrict__ OV, int T, int Hk, int splits) {
    int t = blockIdx.x, hk = blockIdx.y, tid = threadIdx.x;
    int64_t out_slot = (int64_t)t * Hk + hk;
    float2 av = make_float2(0.0f, 0.0f), ak = make_float2(0.0f, 0.0f);
    for (int s = 0; s < splits; ++s) {
        int64_t sl = ((int64_t)s * T + t) * Hk + hk;
        float2 v = *reinterpret_cast<const float2*>(PV + sl * 512 + tid * 2); av.x += v.x; av.y += v.y;
        if (tid < 64) { float2 k = *reinterpret_cast<const float2*>(PK + sl * 128 + tid * 2); ak.x += k.x; ak.y += k.y; }
    }
    *reinterpret_cast<__nv_bfloat162*>(OV + out_slot * 512 + tid * 2) = __floats2bfloat162_rn(av.x, av.y);
    if (tid < 64) *reinterpret_cast<__nv_bfloat162*>(OK + out_slot * 128 + tid * 2) = __floats2bfloat162_rn(ak.x, ak.y);
}

__global__ __launch_bounds__(256, 1) void d512_keqv_fwd_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O, float* __restrict__ LSE, const int32_t* __restrict__ cu, const int32_t* __restrict__ qd, const int32_t* __restrict__ ql,
    int T, int Hq, int group, int64_t sqt, int64_t sqh, int64_t skt, int64_t skh, int64_t svt, int64_t svh, float scale
) {
    constexpr float LOG2E = 1.4426950408889634f, LN2 = 0.6931471805599453f;
    int blk = blockIdx.x, hq = blockIdx.y, hk = hq / group, doc = qd[blk], q0 = ql[blk], ds = cu[doc], dl = cu[doc + 1] - ds;
    int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127, warp = lt >> 5, lane = lt & 31, r0 = warp * 16 + (lane >> 2), r1 = r0 + 8, gm0 = q0 + r0, gm1 = q0 + r1;

    extern __shared__ __align__(1024) uint8_t smem[];
    auto *sQ = reinterpret_cast<__nv_bfloat16*>(smem), *sK0 = sQ + 8*4096, *sK1 = sK0 + 8*4096, *sV0 = sK1 + 8*4096;
    auto *sTmpF = reinterpret_cast<float*>(sV0 + 2*4096); auto *sP = reinterpret_cast<uint32_t*>(sTmpF); float *sA = sTmpF + 2048;

    const __nv_bfloat16 *qh = Q + (int64_t)ds*sqt + (int64_t)hq*sqh, *kh = K + (int64_t)ds*skt + (int64_t)hk*skh, *vh = V + (int64_t)ds*svt + (int64_t)hk*svh;
    auto load_k = [&](__nv_bfloat16* dst, int n0) {
        ld64(dst, kh, skt, n0, dl, 0, tid); ld64(dst + 4096, kh, skt, n0, dl, 64, tid);
        #pragma unroll
        for (int t = 2; t < 8; ++t) ld64(dst + t * 4096, vh, svt, n0, dl, t * 64, tid);
    };
    #pragma unroll
    for (int t = 0; t < 8; ++t) ld64(sQ + t * 4096, qh, sqt, q0, dl, t * 64, tid);
    load_k(sK0, 0); cp_commit();

    float a0[32] = {0}, a1[32] = {0}, a2[32] = {0}, a3[32] = {0}, m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f, sl2 = scale * LOG2E;
    int kv_end = min(dl, q0 + 64), st = 0;
    for (int n0 = 0; n0 < kv_end; n0 += 64) {
        auto *sKc = st ? sK1 : sK0, *sKn = st ? sK0 : sK1;
        cp_wait<0>(); __syncthreads();
        ld64(sV0, vh, svt, n0, dl, 0, tid); ld64(sV0 + 4096, vh, svt, n0, dl, 64, tid); cp_commit();

        float s[32] = {0};
        wg_fence();
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint64_t dA = desc128(sQ + (wg * 4 + t) * 4096), dB = desc128(sKc + (wg * 4 + t) * 4096);
            #pragma unroll
            for (int k = 0; k < 4; ++k) mma_ss_64x64(s, dA + 2 * k, dB + 2 * k);
        }
        wg_commit(); wg_wait<0>();
        if (wg == 1) {
            #pragma unroll
            for (int i = 0; i < 32; ++i) sTmpF[(lt << 5) + i] = s[i];
        }
        __syncthreads();

        uint32_t pr[16]; float al0 = 1.0f, al1 = 1.0f;
        if (wg == 0) {
            bool ca = (n0 + 64 > q0); float rm0 = m0, rm1 = m1;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int b = (lt << 5) + 4 * j, gn0 = n0 + j * 8 + (lane & 3) * 2, gn1 = gn0 + 1;
                float v00 = (s[4*j+0] + sTmpF[b+0]) * sl2, v01 = (s[4*j+1] + sTmpF[b+1]) * sl2, v10 = (s[4*j+2] + sTmpF[b+2]) * sl2, v11 = (s[4*j+3] + sTmpF[b+3]) * sl2;
                if (ca) { if (gn0 > gm0 || gn0 >= dl) v00 = -1e30f; if (gn1 > gm0 || gn1 >= dl) v01 = -1e30f; if (gn0 > gm1 || gn0 >= dl) v10 = -1e30f; if (gn1 > gm1 || gn1 >= dl) v11 = -1e30f; }
                s[4*j+0] = v00; s[4*j+1] = v01; s[4*j+2] = v10; s[4*j+3] = v11;
                rm0 = fmaxf(rm0, fmaxf(v00, v01)); rm1 = fmaxf(rm1, fmaxf(v10, v11));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1)); rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1)); rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
            al0 = exp2f(m0 - rm0); al1 = exp2f(m1 - rm1); m0 = rm0; m1 = rm1;
            float sl0 = 0.0f, sl1 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float pv[8];
                #pragma unroll
                for (int sj = 0; sj < 2; ++sj) {
                    int j = 2 * k + sj;
                    float p00 = exp2f(s[4*j+0] - m0), p01 = exp2f(s[4*j+1] - m0), p10 = exp2f(s[4*j+2] - m1), p11 = exp2f(s[4*j+3] - m1);
                    sl0 += p00 + p01; sl1 += p10 + p11; pv[4*sj+0] = p00; pv[4*sj+1] = p01; pv[4*sj+2] = p10; pv[4*sj+3] = p11;
                }
                pr[4*k+0] = pbf2(pv[0], pv[1]); pr[4*k+1] = pbf2(pv[2], pv[3]); pr[4*k+2] = pbf2(pv[4], pv[5]); pr[4*k+3] = pbf2(pv[6], pv[7]);
            }
            sl0 += __shfl_xor_sync(0xffffffff, sl0, 1); sl0 += __shfl_xor_sync(0xffffffff, sl0, 2);
            sl1 += __shfl_xor_sync(0xffffffff, sl1, 1); sl1 += __shfl_xor_sync(0xffffffff, sl1, 2);
            l0 = l0 * al0 + sl0; l1 = l1 * al1 + sl1;
            wg0_sync();
            #pragma unroll
            for (int i = 0; i < 16; ++i) sP[(lt << 4) + i] = pr[i];
            if ((lane & 3) == 0) { sA[r0] = al0; sA[r1] = al1; }
        }
        cp_wait<0>(); __syncthreads();
        if (n0 + 64 < kv_end) { load_k(sKn, n0 + 64); cp_commit(); }
        if (wg == 1) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) pr[i] = sP[(lt << 4) + i];
            al0 = sA[r0]; al1 = sA[r1];
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            a0[4*j+0]*=al0; a0[4*j+1]*=al0; a0[4*j+2]*=al1; a0[4*j+3]*=al1; a1[4*j+0]*=al0; a1[4*j+1]*=al0; a1[4*j+2]*=al1; a1[4*j+3]*=al1;
            a2[4*j+0]*=al0; a2[4*j+1]*=al0; a2[4*j+2]*=al1; a2[4*j+3]*=al1; a3[4*j+0]*=al0; a3[4*j+1]*=al0; a3[4*j+2]*=al1; a3[4*j+3]*=al1;
        }
        wg_fence();
        mma_rs_4<4>(a0, a1, a2, a3, pr, desc128(sV0 + wg*4096), desc128(sKc + (2+wg)*4096), desc128(sKc + (4+wg)*4096), desc128(sKc + (6+wg)*4096));
        wg_commit(); wg_wait<0>(); st ^= 1;
    }
    if (wg == 0 && (lane & 3) == 0) {
        sA[r0] = 1.0f / l0; sA[r1] = 1.0f / l1;
        if (gm0 < dl) LSE[(int64_t)hq * T + ds + gm0] = m0 * LN2 + logf(l0);
        if (gm1 < dl) LSE[(int64_t)hq * T + ds + gm1] = m1 * LN2 + logf(l1);
    }
    __syncthreads();
    float il0 = sA[r0], il1 = sA[r1]; int64_t row0 = ((int64_t)(ds + gm0) * Hq + hq) * 512, row1 = ((int64_t)(ds + gm1) * Hq + hq) * 512;
    st_tile<true>(a0, O, row0, row1, gm0 < dl, gm1 < dl, wg ? 256 : 0, lane, il0, il1);
    st_tile<true>(a1, O, row0, row1, gm0 < dl, gm1 < dl, wg ? 192 : 128, lane, il0, il1);
    st_tile<true>(a2, O, row0, row1, gm0 < dl, gm1 < dl, wg ? 320 : 64, lane, il0, il1);
    st_tile<true>(a3, O, row0, row1, gm0 < dl, gm1 < dl, wg ? 448 : 384, lane, il0, il1);
}

__global__ __launch_bounds__(256, 1) void d512_keqv_bwd_dq_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dO, __nv_bfloat16* __restrict__ dQ, const float* __restrict__ LSE, const float* __restrict__ Dp,
    const int32_t* __restrict__ cu, const int32_t* __restrict__ qd, const int32_t* __restrict__ ql,
    int T, int Hq, int group, int64_t sqt, int64_t sqh, int64_t skt, int64_t skh, int64_t svt, int64_t svh, int64_t sdot, int64_t sdoh, float scale
) {
    constexpr float LOG2E = 1.4426950408889634f;
    int blk = blockIdx.x, hq = blockIdx.y, hk = hq / group, doc = qd[blk], q0 = ql[blk], ds = cu[doc], dl = cu[doc + 1] - ds;
    int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127, warp = lt >> 5, lane = lt & 31, r0 = warp * 16 + (lane >> 2), r1 = r0 + 8, gm0 = q0 + r0, gm1 = q0 + r1;

    extern __shared__ __align__(1024) uint8_t smem[];
    auto *sQ = reinterpret_cast<__nv_bfloat16*>(smem), *sDO = sQ + 8*4096, *sKV0 = sDO + 8*4096, *sKV1 = sKV0 + 10*2048;
    auto *sTmpF = reinterpret_cast<float*>(sKV1 + 10*2048); auto *sDS = reinterpret_cast<uint32_t*>(sTmpF);
    const __nv_bfloat16 *qb = Q + (int64_t)ds*sqt + (int64_t)hq*sqh, *dob = dO + (int64_t)ds*sdot + (int64_t)hq*sdoh;
    const __nv_bfloat16 *kh = K + (int64_t)ds*skt + (int64_t)hk*skh, *vh = V + (int64_t)ds*svt + (int64_t)hk*svh;
    auto load_kv = [&](__nv_bfloat16* d, int n0) {
        ld32(d, kh, skt, n0, dl, 0, tid); ld32(d + 2048, kh, skt, n0, dl, 64, tid);
        #pragma unroll
        for (int t = 0; t < 8; ++t) ld32(d + (2 + t) * 2048, vh, svt, n0, dl, t * 64, tid);
    };
    #pragma unroll
    for (int t = 0; t < 8; ++t) { ld64(sQ + t*4096, qb, sqt, q0, dl, t*64, tid); ld64(sDO + t*4096, dob, sdot, q0, dl, (t==1?4:(t==4?1:t))*64, tid); }
    load_kv(sKV0, 0); cp_commit();

    float lse0 = gm0 < dl ? LSE[(int64_t)hq*T + ds + gm0] * LOG2E : 0.0f, lse1 = gm1 < dl ? LSE[(int64_t)hq*T + ds + gm1] * LOG2E : 0.0f;
    float Di0 = gm0 < dl ? Dp[(int64_t)hq*T + ds + gm0] : 0.0f, Di1 = gm1 < dl ? Dp[(int64_t)hq*T + ds + gm1] : 0.0f;
    float dq0[32] = {0}, dq1[32] = {0}, dq2[32] = {0}, dq3[32] = {0}, sl2 = scale * LOG2E;
    int kv_end = min(dl, q0 + 64), st = 0;
    for (int n0 = 0; n0 < kv_end; n0 += 32) {
        auto *sKc = st ? sKV1 : sKV0, *sKn = st ? sKV0 : sKV1;
        cp_wait<0>(); __syncthreads();
        if (n0 + 32 < kv_end) { load_kv(sKn, n0 + 32); cp_commit(); }

        float acc[16] = {0};
        if (wg == 0) mma_ss_8x4<4096, 2048, false, true>(acc, sQ, sKc);
        else {
            mma_ss_8x4<4096, 2048, false, false>(acc, sDO, sKc + 2 * 2048);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int b = (lt << 4) + 4 * j;
                sTmpF[b+0] = acc[4*j+0] - Di0; sTmpF[b+1] = acc[4*j+1] - Di0; sTmpF[b+2] = acc[4*j+2] - Di1; sTmpF[b+3] = acc[4*j+3] - Di1;
            }
        }
        __syncthreads();

        uint32_t dsr[8];
        if (wg == 0) {
            bool ca = (n0 + 32 > q0);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                float v[8];
                #pragma unroll
                for (int sj = 0; sj < 2; ++sj) {
                    int j = 2 * k + sj, gn0 = n0 + j * 8 + (lane & 3) * 2, gn1 = gn0 + 1, b = (lt << 4) + 4 * j;
                    float p00 = exp2f(acc[4*j+0]*sl2 - lse0), p01 = exp2f(acc[4*j+1]*sl2 - lse0), p10 = exp2f(acc[4*j+2]*sl2 - lse1), p11 = exp2f(acc[4*j+3]*sl2 - lse1);
                    if (ca) { if (gn0 > gm0 || gn0 >= dl) p00 = 0.0f; if (gn1 > gm0 || gn1 >= dl) p01 = 0.0f; if (gn0 > gm1 || gn0 >= dl) p10 = 0.0f; if (gn1 > gm1 || gn1 >= dl) p11 = 0.0f; }
                    v[4*sj+0] = p00*sTmpF[b+0]; v[4*sj+1] = p01*sTmpF[b+1]; v[4*sj+2] = p10*sTmpF[b+2]; v[4*sj+3] = p11*sTmpF[b+3];
                }
                dsr[4*k+0] = pbf2(v[0], v[1]); dsr[4*k+1] = pbf2(v[2], v[3]); dsr[4*k+2] = pbf2(v[4], v[5]); dsr[4*k+3] = pbf2(v[6], v[7]);
            }
            wg0_sync();
            #pragma unroll
            for (int i = 0; i < 8; ++i) sDS[(lt << 3) + i] = dsr[i];
        }
        __syncthreads();
        if (wg == 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) dsr[i] = sDS[(lt << 3) + i];
        }
        wg_fence();
        mma_rs_4<2>(dq0, dq1, dq2, dq3, dsr, desc128(sKc + wg*2048), desc128(sKc + (4+wg)*2048), desc128(sKc + (6+wg)*2048), desc128(sKc + (8+wg)*2048));
        wg_commit(); wg_wait<0>(); st ^= 1;
    }
    int cw = wg * 64; int64_t row0 = ((int64_t)(ds + gm0) * Hq + hq) * 512, row1 = ((int64_t)(ds + gm1) * Hq + hq) * 512;
    st_tile<true>(dq0, dQ, row0, row1, gm0 < dl, gm1 < dl, cw, lane, scale, scale);
    st_tile<true>(dq1, dQ, row0, row1, gm0 < dl, gm1 < dl, 128 + cw, lane, scale, scale);
    st_tile<true>(dq2, dQ, row0, row1, gm0 < dl, gm1 < dl, 256 + cw, lane, scale, scale);
    st_tile<true>(dq3, dQ, row0, row1, gm0 < dl, gm1 < dl, 384 + cw, lane, scale, scale);
}

template <bool OUT_BF16>
__global__ __launch_bounds__(256, 1) void d512_keqv_bwd_dkv_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dO, void* __restrict__ dKo, void* __restrict__ dVo,
    const float* __restrict__ LSE, const float* __restrict__ Dp, const int32_t* __restrict__ cu, const int32_t* __restrict__ kd, const int32_t* __restrict__ kl,
    int T, int Hk, int group, int splits, int hpc, int64_t sqt, int64_t sqh, int64_t skt, int64_t skh, int64_t svt, int64_t svh, int64_t sdot, int64_t sdoh, float scale
) {
    constexpr float LOG2E = 1.4426950408889634f;
    int blk = blockIdx.x, hs = blockIdx.y, hk = hs / splits, sub = hs % splits, hq0 = hk * group + sub * hpc;
    int doc = kd[blk], k0 = kl[blk], ds = cu[doc], dl = cu[doc + 1] - ds;
    int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127, warp = lt >> 5, lane = lt & 31, r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;

    extern __shared__ __align__(1024) uint8_t smem[];
    auto *sKV = reinterpret_cast<__nv_bfloat16*>(smem), *sQ0 = sKV + 10*4096, *sDO0 = sQ0 + 8*2048, *sQ1 = sDO0 + 8*2048, *sDO1 = sQ1 + 8*2048;
    auto *sTmpF = reinterpret_cast<float*>(sDO1 + 8*2048); auto *sP = reinterpret_cast<uint32_t*>(sTmpF), *sDS = sP + 1024;
    float *sL0 = sTmpF + 2048, *sD0 = sL0 + 32, *sL1 = sD0 + 32, *sD1 = sL1 + 32;

    const __nv_bfloat16 *kb = K + (int64_t)ds*skt + (int64_t)hk*skh, *vb = V + (int64_t)ds*svt + (int64_t)hk*svh;
    ld64(sKV, kb, skt, k0, dl, 0, tid); ld64(sKV + 4096, kb, skt, k0, dl, 64, tid);
    #pragma unroll
    for (int t = 0; t < 8; ++t) ld64(sKV + (2 + t) * 4096, vb, svt, k0, dl, t * 64, tid);
    float dk0[32] = {0}, dv0[32] = {0}, dv1[32] = {0}, dv2[32] = {0}, dv3[32] = {0}, sl2 = scale * LOG2E;
    cp_commit(); cp_wait<0>(); __syncthreads();

    for (int g = 0; g < hpc; ++g) {
        int hq = hq0 + g;
        const __nv_bfloat16 *qh = Q + (int64_t)ds*sqt + (int64_t)hq*sqh, *doh = dO + (int64_t)ds*sdot + (int64_t)hq*sdoh;
        const float *lh = LSE + (int64_t)hq*T + ds, *dh = Dp + (int64_t)hq*T + ds;
        auto load_qdo = [&](__nv_bfloat16* sq, __nv_bfloat16* sdo, float* sl, float* sd, int m0) {
            #pragma unroll
            for (int t = 0; t < 8; ++t) { ld32(sq + t*2048, qh, sqt, m0, dl, t*64, tid); ld32(sdo + t*2048, doh, sdot, m0, dl, (t==1?4:(t==4?1:t))*64, tid); }
            if (tid < 32) { int gm = m0 + tid; sl[tid] = gm < dl ? lh[gm] * LOG2E : 0.0f; sd[tid] = gm < dl ? dh[gm] : 0.0f; }
            cp_commit();
        };
        load_qdo(sQ0, sDO0, sL0, sD0, k0);
        int st = 0;
        for (int m0 = k0; m0 < dl; m0 += 32) {
            auto *sQc = st ? sQ1 : sQ0, *sDOc = st ? sDO1 : sDO0; float *sLc = st ? sL1 : sL0, *sDc = st ? sD1 : sD0;
            cp_wait<0>(); __syncthreads();
            if (m0 + 32 < dl) { if (st) load_qdo(sQ0, sDO0, sL0, sD0, m0 + 32); else load_qdo(sQ1, sDO1, sL1, sD1, m0 + 32); }

            float acc[16] = {0};
            if (wg == 0) mma_ss_8x4<4096, 2048, true, false>(acc, sKV, sQc);
            else {
                mma_ss_8x4<4096, 2048, false, false>(acc, sKV + 2 * 4096, sDOc);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int c0 = j * 8 + (lane & 3) * 2, b = (lt << 4) + 4 * j; float d0 = sDc[c0], d1 = sDc[c0 + 1];
                    sTmpF[b+0] = acc[4*j+0] - d0; sTmpF[b+1] = acc[4*j+1] - d1; sTmpF[b+2] = acc[4*j+2] - d0; sTmpF[b+3] = acc[4*j+3] - d1;
                }
            }
            __syncthreads();

            uint32_t pr[8], dsr[8];
            if (wg == 0) {
                bool ed = (m0 < k0 + 64) || (m0 + 32 > dl); int gn0 = k0 + r0, gn1 = k0 + r1;
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    float pv[8], dv[8];
                    #pragma unroll
                    for (int sj = 0; sj < 2; ++sj) {
                        int j = 2 * k + sj, c0 = j * 8 + (lane & 3) * 2, gm0 = m0 + c0, gm1 = gm0 + 1, b = (lt << 4) + 4 * j;
                        float l0 = sLc[c0], l1 = sLc[c0 + 1], p00 = exp2f(acc[4*j+0]*sl2 - l0), p01 = exp2f(acc[4*j+1]*sl2 - l1), p10 = exp2f(acc[4*j+2]*sl2 - l0), p11 = exp2f(acc[4*j+3]*sl2 - l1);
                        if (ed) { if (gn0 > gm0 || gm0 >= dl) p00 = 0.0f; if (gn0 > gm1 || gm1 >= dl) p01 = 0.0f; if (gn1 > gm0 || gm0 >= dl) p10 = 0.0f; if (gn1 > gm1 || gm1 >= dl) p11 = 0.0f; }
                        pv[4*sj+0]=p00; pv[4*sj+1]=p01; pv[4*sj+2]=p10; pv[4*sj+3]=p11;
                        dv[4*sj+0]=p00*sTmpF[b+0]*scale; dv[4*sj+1]=p01*sTmpF[b+1]*scale; dv[4*sj+2]=p10*sTmpF[b+2]*scale; dv[4*sj+3]=p11*sTmpF[b+3]*scale;
                    }
                    pr[4*k+0]=pbf2(pv[0],pv[1]); pr[4*k+1]=pbf2(pv[2],pv[3]); pr[4*k+2]=pbf2(pv[4],pv[5]); pr[4*k+3]=pbf2(pv[6],pv[7]);
                    dsr[4*k+0]=pbf2(dv[0],dv[1]); dsr[4*k+1]=pbf2(dv[2],dv[3]); dsr[4*k+2]=pbf2(dv[4],dv[5]); dsr[4*k+3]=pbf2(dv[6],dv[7]);
                }
                wg0_sync();
                #pragma unroll
                for (int i = 0; i < 8; ++i) { sP[(lt << 3) + i] = pr[i]; sDS[(lt << 3) + i] = dsr[i]; }
            }
            __syncthreads();
            if (wg == 1) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) { pr[i] = sP[(lt << 3) + i]; dsr[i] = sDS[(lt << 3) + i]; }
            }
            wg_fence();
            mma_rs_4<2>(dv0, dv1, dv2, dv3, pr, desc128(sDOc + wg*2048), desc128(sDOc + (2+wg)*2048), desc128(sDOc + (4+wg)*2048), desc128(sDOc + (6+wg)*2048));
            mma_rs_4<2>(dk0, dv1, dv2, dv3, dsr, desc128(sQc + wg*2048), desc128(sQc + (2+wg)*2048), desc128(sQc + (4+wg)*2048), desc128(sQc + (6+wg)*2048));
            wg_commit(); wg_wait<0>(); st ^= 1;
        }
        __syncthreads();
    }
    int gn0 = k0 + r0, gn1 = k0 + r1, cw = wg * 64;
    int64_t sl0 = ((int64_t)sub * T + ds + gn0) * Hk + hk, sl1 = ((int64_t)sub * T + ds + gn1) * Hk + hk;
    st_tile<OUT_BF16>(dk0, dKo, sl0*128, sl1*128, gn0 < dl, gn1 < dl, cw, lane, 1.0f, 1.0f);
    st_tile<OUT_BF16>(dv0, dVo, sl0*512, sl1*512, gn0 < dl, gn1 < dl, cw, lane, 1.0f, 1.0f);
    st_tile<OUT_BF16>(dv1, dVo, sl0*512, sl1*512, gn0 < dl, gn1 < dl, 128 + cw, lane, 1.0f, 1.0f);
    st_tile<OUT_BF16>(dv2, dVo, sl0*512, sl1*512, gn0 < dl, gn1 < dl, 256 + cw, lane, 1.0f, 1.0f);
    st_tile<OUT_BF16>(dv3, dVo, sl0*512, sl1*512, gn0 < dl, gn1 < dl, 384 + cw, lane, 1.0f, 1.0f);
}

constexpr int _FWD_SM = 26 * 8192 + 16384, _DQ_SM = 16 * 8192 + 20 * 4096 + 8192, _DKV_SM = 10 * 8192 + 32 * 4096 + 8192 + 512;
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
void fwd_keqv(torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor O, torch::Tensor LSE, torch::Tensor cu, torch::Tensor qd, torch::Tensor ql, double scale) {
    int T = Q.size(0), Hq = Q.size(1);
    d512_keqv_fwd_kernel<<<dim3(qd.size(0), Hq), 256, _FWD_SM, _STRM>>>(_BF(Q), _BF(K), _BF(V), reinterpret_cast<__nv_bfloat16*>(O.data_ptr()), LSE.data_ptr<float>(), _I32(cu), _I32(qd), _I32(ql), T, Hq, Hq / K.size(1), Q.stride(0), Q.stride(1), K.stride(0), K.stride(1), V.stride(0), V.stride(1), (float)scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void preproc_d(torch::Tensor O, torch::Tensor dO, torch::Tensor D) {
    d512_preproc_d_kernel<<<dim3((O.size(0) + 3) / 4, O.size(1)), 128, 0, _STRM>>>(_BF(O), _BF(dO), D.data_ptr<float>(), O.size(0), O.size(1), dO.stride(0), dO.stride(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void bwd_dq_keqv(torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor dO, torch::Tensor dQ, torch::Tensor LSE, torch::Tensor Dp, torch::Tensor cu, torch::Tensor qd, torch::Tensor ql, double scale) {
    int T = Q.size(0), Hq = Q.size(1);
    d512_keqv_bwd_dq_kernel<<<dim3(qd.size(0), Hq), 256, _DQ_SM, _STRM>>>(_BF(Q), _BF(K), _BF(V), _BF(dO), reinterpret_cast<__nv_bfloat16*>(dQ.data_ptr()), LSE.data_ptr<float>(), Dp.data_ptr<float>(), _I32(cu), _I32(qd), _I32(ql), T, Hq, Hq / K.size(1), Q.stride(0), Q.stride(1), K.stride(0), K.stride(1), V.stride(0), V.stride(1), dO.stride(0), dO.stride(1), (float)scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <bool BF16> void _launch_dkv(torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor dO, torch::Tensor dK, torch::Tensor dV, torch::Tensor LSE, torch::Tensor Dp, torch::Tensor cu, torch::Tensor kd, torch::Tensor kl, int splits, double scale) {
    int T = Q.size(0), Hq = Q.size(1), Hk = K.size(1), group = Hq / Hk;
    d512_keqv_bwd_dkv_kernel<BF16><<<dim3(kd.size(0), Hk * splits), 256, _DKV_SM, _STRM>>>(_BF(Q), _BF(K), _BF(V), _BF(dO), dK.data_ptr(), dV.data_ptr(), LSE.data_ptr<float>(), Dp.data_ptr<float>(), _I32(cu), _I32(kd), _I32(kl), T, Hk, group, splits, group / splits, Q.stride(0), Q.stride(1), K.stride(0), K.stride(1), V.stride(0), V.stride(1), dO.stride(0), dO.stride(1), (float)scale);
}
void bwd_dkv_keqv(torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor dO, torch::Tensor dK, torch::Tensor dV, torch::Tensor LSE, torch::Tensor Dp, torch::Tensor cu, torch::Tensor kd, torch::Tensor kl, int splits, double scale) {
    if (splits == 1) _launch_dkv<true>(Q, K, V, dO, dK, dV, LSE, Dp, cu, kd, kl, splits, scale);
    else             _launch_dkv<false>(Q, K, V, dO, dK, dV, LSE, Dp, cu, kd, kl, splits, scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void reduce_splits(torch::Tensor PK, torch::Tensor PV, torch::Tensor OK, torch::Tensor OV) {
    d512_reduce_splits_kernel<<<dim3(PK.size(1), PK.size(2)), 256, 0, _STRM>>>(PK.data_ptr<float>(), PV.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(OK.data_ptr()), reinterpret_cast<__nv_bfloat16*>(OV.data_ptr()), PK.size(1), PK.size(2), PK.size(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_smem", &init_smem); m.def("fwd_keqv", &fwd_keqv); m.def("preproc_d", &preproc_d);
    m.def("bwd_dq_keqv", &bwd_dq_keqv); m.def("bwd_dkv_keqv", &bwd_dkv_keqv); m.def("reduce_splits", &reduce_splits);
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
        build_dir = Path(tempfile.gettempdir()) / "halo_hopper_d512_wgmma_v3"
        build_dir.mkdir(parents=True, exist_ok=True)
        prev = os.environ.get("TORCH_CUDA_ARCH_LIST")
        with open(build_dir / ".build.lock", "w") as lf:
            if fcntl is not None:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
                ext = cpp_extension.load_inline(
                    name="halo_hopper_d512_wgmma_v3",
                    cpp_sources="",
                    cuda_sources=_WGMMA_CUDA_SRC,
                    build_directory=str(build_dir),
                    extra_cuda_cflags=["-O3", "--use_fast_math", "--expt-relaxed-constexpr"],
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


def _cached_lpt_table(cu: torch.Tensor, *, is_key: bool, cache) -> tuple[torch.Tensor, torch.Tensor]:
    key = (is_key, 64)
    if cache is not None and key in cache:
        return cache[key]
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


def _to_tf3(t: torch.Tensor) -> torch.Tensor:
    b, h, s, d = t.shape
    tf = t.transpose(1, 2)
    if b == 1:
        v = tf.squeeze(0)
        return v if v.stride(-1) == 1 else v.contiguous()
    return tf.view(b * s, h, d) if tf.is_contiguous() else tf.contiguous().view(b * s, h, d)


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
        qd, ql = _cached_lpt_table(cu_seqlens, is_key=False, cache=lpt_cache)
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
        if do3.stride(-1) != 1:
            do3 = do3.contiguous()
        delta = torch.empty((h, total), device=q3.device, dtype=torch.float32)
        ext.preproc_d(out3, do3, delta)
        gq = gk = gv = None
        if need_q:
            dq3 = torch.empty((total, h, 512), device=q3.device, dtype=torch.bfloat16)
            qd, ql = _cached_lpt_table(cu, is_key=False, cache=lpt_cache)
            ext.bwd_dq_keqv(q3, k3, v3, do3, dq3, lse, delta, cu, qd, ql, scale)
            gq = dq3.view(b, s, h, 512).transpose(1, 2)
        if need_k or need_v:
            grp = h // hk
            sp = 4 if grp % 4 == 0 else (2 if grp % 2 == 0 else 1)
            kd, kl = _cached_lpt_table(cu, is_key=True, cache=lpt_cache)
            bdt = torch.bfloat16 if sp == 1 else torch.float32
            dk_b = torch.empty((sp, total, hk, 128), device=k3.device, dtype=bdt)
            dv_b = torch.empty((sp, total, hk, 512), device=v3.device, dtype=bdt)
            ext.bwd_dkv_keqv(q3, k3, v3, do3, dk_b, dv_b, lse, delta, cu, kd, kl, sp, scale)
            if sp == 1:
                dk3, dv3 = dk_b[0], dv_b[0]
            else:
                dk3 = torch.empty((total, hk, 128), device=k3.device, dtype=torch.bfloat16)
                dv3 = torch.empty((total, hk, 512), device=v3.device, dtype=torch.bfloat16)
                ext.reduce_splits(dk_b, dv_b, dk3, dv3)
            gk = dk3.view(b, s, hk, 128).transpose(1, 2) if need_k else None
            gv = dv3.view(b, s, hk, 512).transpose(1, 2) if need_v else None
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
