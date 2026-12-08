"""Log-probs (and entropy) of target tokens straight from hidden states, never materializing the logits: a dual-chunked
(sequence × vocab) matmul with online softmax and a recompute backward. A row may carry several targets that share its
one ``log Z`` (a sampled token and its candidates). A LoRA adapter's delta joins each tile as its low-rank pair."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.utils import cpp_extension

from halo.env import env_flag
from halo.hardware import is_hopper_gpu
from halo.kernels.fp32_matmul import gemm_dtype, mm_fp32

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

# The working set is a few [seq, vocab] fp32 tiles (4096 × 16384 × 4 B = 256 MiB each); tiles sized well below this
# leave the sweep launch-bound on large-vocabulary models.
SEQ_TILE = 4096
VOCAB_TILE = 16384

# L2-resident vocab-outer tiling for single-target bf16 CUDA sweeps: keeps W_tile hot in L2, writes grad_weight
# directly in weight dtype (~2.5 GiB saved at V=262k), and chunks recompute to 4096 rows (-128 MiB raw_buf).
_TRITON_SEQ_TILE, _TRITON_BWD_SEQ_TILE, _TRITON_BWD_DIRECT_SEQ, _TRITON_VOCAB_TILE = 4096, 8192, 16384, 8192
_TRITON_FWD_BLOCK_W, _TRITON_BWD_BLOCK_W, _TRITON_BWD_ROWS = 2048, 1024, 2
_HOPPER_FWD_VCHUNK, _HOPPER_BWD_VTILE = 65536, 16384
_LOG2E = tl.constexpr(1.4426950408889634)

_head_hopper_ext = None
_head_hopper_ext_failed = False

_HEAD_HOPPER_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ uint64_t desc128(const void* p) {
    uint32_t a = smem_u32(p);
    return (uint64_t)((a >> 4) & 0x3FFF) | ((uint64_t)8 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int R> __device__ __forceinline__ void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(R) : "memory"); }
template <int R> __device__ __forceinline__ void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(R) : "memory"); }
__device__ __forceinline__ void wg_bar(int wg) {
    if (wg == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory");
    else         asm volatile("bar.sync 2, 128;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_init(uint64_t* mb, int cnt) { asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(smem_u32(mb)), "r"(cnt)); }
__device__ __forceinline__ void mbar_arrive(uint64_t* mb) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(smem_u32(mb))); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* mb, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n" :: "r"(smem_u32(mb)), "r"(bytes)); }
__device__ __forceinline__ void mbar_wait(uint64_t* mb, int phase) {
    uint32_t a = smem_u32(mb);
    asm volatile("{\n.reg .pred P1;\nL_W:\nmbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n@!P1 bra L_W;\n}\n" :: "r"(a), "r"(phase) : "memory");
}
__device__ __forceinline__ void tma_3d(void* dst, const CUtensorMap* tm, uint64_t* mb, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
        :: "r"(smem_u32(dst)), "l"(tm), "r"(smem_u32(mb)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "l"(p), "r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w));
}

#define _W32(x) "+f"(x[0]),"+f"(x[1]),"+f"(x[2]),"+f"(x[3]),"+f"(x[4]),"+f"(x[5]),"+f"(x[6]),"+f"(x[7]), \
                "+f"(x[8]),"+f"(x[9]),"+f"(x[10]),"+f"(x[11]),"+f"(x[12]),"+f"(x[13]),"+f"(x[14]),"+f"(x[15]), \
                "+f"(x[16]),"+f"(x[17]),"+f"(x[18]),"+f"(x[19]),"+f"(x[20]),"+f"(x[21]),"+f"(x[22]),"+f"(x[23]), \
                "+f"(x[24]),"+f"(x[25]),"+f"(x[26]),"+f"(x[27]),"+f"(x[28]),"+f"(x[29]),"+f"(x[30]),"+f"(x[31])

__device__ __forceinline__ void mma_ss_64x256_nn(float d0[32], float d1[32], float d2[32], float d3[32], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
        "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, "
        "%128, %129, 1, 1, 1, 0, 0;\n" : _W32(d0), _W32(d1), _W32(d2), _W32(d3) : "l"(a), "l"(b));
}
__device__ __forceinline__ float exact_tanh_f32(float x) {
    constexpr float NEG2_LOG2E = -2.8853900817779268f;
    float a = fabsf(x);
    float e = exp2f(NEG2_LOG2E * a);
    float t_pos = (a < 0.02f) ? (a * (1.0f - a * a * (1.0f / 3.0f))) : __fdividef(1.0f - e, 1.0f + e);
    return (x >= 0.0f) ? t_pos : -t_pos;
}

static CUtensorMap make_tma_3d(const void* ptr, int R, int K, int64_t row_stride, int box_rows) {
    CUtensorMap tm{};
    uint64_t gdim[3] = {64, (uint64_t)R, (uint64_t)(K / 64)};
    uint64_t gstr[2] = {(uint64_t)(row_stride * 2), 128ULL};
    uint32_t bdim[3] = {64, (uint32_t)box_rows, 1};
    uint32_t estr[3] = {1, 1, 1};
    CUresult err = cuTensorMapEncodeTiled(
        &tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    TORCH_CHECK(err == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)err);
    return tm;
}

constexpr int _PP_ST5 = 5;

template <bool HAS_CAP, bool ENTROPY>
__global__ __launch_bounds__(384) void head_fwd_pp256_kernel(
    const __grid_constant__ CUtensorMap tmH64, const __grid_constant__ CUtensorMap tmW128,
    const int64_t* __restrict__ targets,
    float* __restrict__ out_max, float* __restrict__ out_sum, float* __restrict__ out_sumz, float* __restrict__ out_tlogit,
    int N, int V, int K, int vchunk, int n_vchunks, float inv_t, float inv_cap, float softcap
) {
    constexpr float LOG2E = 1.4426950408889634f;
    int grid_m = (N + 127) >> 7, total_jobs = grid_m * n_vchunks, k_tiles = K >> 6;
    int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;

    extern __shared__ __align__(1024) uint8_t smem[];
    auto *sH = reinterpret_cast<__nv_bfloat16*>(smem), *sW = sH + _PP_ST5 * 4096;
    auto *mb = reinterpret_cast<uint64_t*>(sW + _PP_ST5 * 16384);
    uint64_t *mb_f = mb, *mb_e = mb + _PP_ST5, *mb_turn = mb + 2 * _PP_ST5;

    if (tid == 0) {
        for (int s = 0; s < _PP_ST5; ++s) { mbar_init(mb_f + s, 1); mbar_init(mb_e + s, 1); }
        mbar_init(mb_turn + 0, 1); mbar_init(mb_turn + 1, 1);
        mbar_arrive(mb_turn + 0);
    }
    __syncthreads();

    auto decode_job = [&](int job, int& mb_i, int& vc) {
        constexpr int M_GRP = 32;
        int grp_sz = M_GRP * n_vchunks, grp_id = job / grp_sz, in_grp = job % grp_sz;
        int m_start = grp_id * M_GRP, m_cnt = min(M_GRP, grid_m - m_start);
        mb_i = m_start + (in_grp % m_cnt); vc = in_grp / m_cnt;
    };

    if (wg == 2) {
        reg_dec<40>();
        if (lt == 0) {
            int gstep = 0, st = 0, e_ph = 0;
            for (int job = blockIdx.x; job < total_jobs; job += gridDim.x) {
                int mb_i, vc; decode_job(job, mb_i, vc);
                int m0 = mb_i << 7, v_start = vc * vchunk, v_end = min(v_start + vchunk, V);
                int n_ntiles = (v_end - v_start + 255) >> 8;
                for (int nt = 0; nt < n_ntiles; ++nt) {
                    int vn = v_start + (nt << 8);
                    for (int sub = 0; sub < 2; ++sub) {
                        int m_sub = m0 + sub * 64;
                        for (int kt = 0; kt < k_tiles; ++kt) {
                            if (gstep >= _PP_ST5) mbar_wait(mb_e + st, e_ph ^ 1);
                            mbar_expect_tx(mb_f + st, 40 * 1024);
                            tma_3d(sH + st * 4096, &tmH64, mb_f + st, 0, m_sub, kt);
                            tma_3d(sW + st * 16384, &tmW128, mb_f + st, 0, vn, kt);
                            tma_3d(sW + st * 16384 + 8192, &tmW128, mb_f + st, 0, vn + 128, kt);
                            ++gstep; if (++st == _PP_ST5) { st = 0; e_ph ^= 1; }
                        }
                    }
                }
            }
        }
        return;
    }

    reg_inc<232>();
    int warp = lt >> 5, lane = lt & 31, my_gstep_base = wg * k_tiles, turn_ph = 0;
    auto rel = [&](int s) { if (lt == 0) mbar_arrive(mb_e + s); };

    for (int job = blockIdx.x; job < total_jobs; job += gridDim.x) {
        int mb_i, vc; decode_job(job, mb_i, vc);
        int m0 = mb_i << 7, v_start = vc * vchunk, v_end = min(v_start + vchunk, V);
        int n_ntiles = (v_end - v_start + 255) >> 8;
        int r0 = m0 + wg * 64 + warp * 16 + (lane >> 2), r1 = r0 + 8;
        int64_t tgt0 = (r0 < N) ? targets[r0] : -1, tgt1 = (r1 < N) ? targets[r1] : -1;
        float m_cur0 = -1e30f, s_cur0 = 0.0f, sz_cur0 = 0.0f, tl0 = 0.0f;
        float m_cur1 = -1e30f, s_cur1 = 0.0f, sz_cur1 = 0.0f, tl1 = 0.0f;

        for (int nt = 0; nt < n_ntiles; ++nt) {
            int vn = v_start + (nt << 8);
            int st = my_gstep_base % _PP_ST5, f_ph = (my_gstep_base / _PP_ST5) & 1;
            my_gstep_base += 2 * k_tiles;

            mbar_wait(mb_turn + wg, turn_ph); turn_ph ^= 1;
            float d0[32] = {0}, d1[32] = {0}, d2[32] = {0}, d3[32] = {0};
            int st_m1 = 0, st_m2 = 0;
            for (int kt = 0; kt < k_tiles; ++kt) {
                mbar_wait(mb_f + st, f_ph);
                uint64_t dA = desc128(sH + st * 4096), dB = desc128(sW + st * 16384);
                wg_fence();
                #pragma unroll
                for (int k = 0; k < 4; ++k) mma_ss_64x256_nn(d0, d1, d2, d3, dA + 2 * k, dB + 2 * k);
                wg_commit();
                if (kt >= 2) { wg_wait<2>(); rel(st_m2); }
                st_m2 = st_m1; st_m1 = st;
                if (++st == _PP_ST5) { st = 0; f_ph ^= 1; }
            }
            if (lt == 0) mbar_arrive(mb_turn + (wg ^ 1));
            if (k_tiles >= 2) { wg_wait<1>(); rel(st_m2); }
            wg_wait<0>(); rel(st_m1);

            float tmx0 = m_cur0, tmx1 = m_cur1;
            auto prep = [&](float d[32], int cb) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int c0 = cb + j * 8 + (lane & 3) * 2, c1 = c0 + 1;
                    bool v0_ok = (c0 < v_end), v1_ok = (c1 < v_end);
                    auto proc = [&](float z, bool ok, int c, int64_t tgt, float& tl_out) {
                        if (!ok) return -1e30f;
                        if constexpr (HAS_CAP) z = exact_tanh_f32(z * inv_cap) * softcap;
                        z *= inv_t;
                        if (c == tgt) tl_out = z;
                        return z;
                    };
                    d[4*j+0] = proc(d[4*j+0], v0_ok, c0, tgt0, tl0);
                    d[4*j+1] = proc(d[4*j+1], v1_ok, c1, tgt0, tl0);
                    d[4*j+2] = proc(d[4*j+2], v0_ok, c0, tgt1, tl1);
                    d[4*j+3] = proc(d[4*j+3], v1_ok, c1, tgt1, tl1);
                    tmx0 = fmaxf(tmx0, fmaxf(d[4*j+0], d[4*j+1]));
                    tmx1 = fmaxf(tmx1, fmaxf(d[4*j+2], d[4*j+3]));
                }
            };
            prep(d0, vn + 0); prep(d1, vn + 64); prep(d2, vn + 128); prep(d3, vn + 192);
            tmx0 = fmaxf(tmx0, __shfl_xor_sync(0xffffffff, tmx0, 1)); tmx0 = fmaxf(tmx0, __shfl_xor_sync(0xffffffff, tmx0, 2));
            tmx1 = fmaxf(tmx1, __shfl_xor_sync(0xffffffff, tmx1, 1)); tmx1 = fmaxf(tmx1, __shfl_xor_sync(0xffffffff, tmx1, 2));
            float sc0 = exp2f((m_cur0 - tmx0) * LOG2E), sc1 = exp2f((m_cur1 - tmx1) * LOG2E);
            m_cur0 = tmx0; m_cur1 = tmx1;
            float ls0 = 0.0f, ls1 = 0.0f, lsz0 = 0.0f, lsz1 = 0.0f;
            auto acc_e = [&](float d[32], int cb) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int c0 = cb + j * 8 + (lane & 3) * 2, c1 = c0 + 1;
                    bool v0_ok = (c0 < v_end), v1_ok = (c1 < v_end);
                    float e00 = v0_ok ? exp2f((d[4*j+0] - m_cur0) * LOG2E) : 0.0f;
                    float e01 = v1_ok ? exp2f((d[4*j+1] - m_cur0) * LOG2E) : 0.0f;
                    float e10 = v0_ok ? exp2f((d[4*j+2] - m_cur1) * LOG2E) : 0.0f;
                    float e11 = v1_ok ? exp2f((d[4*j+3] - m_cur1) * LOG2E) : 0.0f;
                    ls0 += e00 + e01; ls1 += e10 + e11;
                    if constexpr (ENTROPY) { lsz0 += e00 * d[4*j+0] + e01 * d[4*j+1]; lsz1 += e10 * d[4*j+2] + e11 * d[4*j+3]; }
                }
            };
            acc_e(d0, vn + 0); acc_e(d1, vn + 64); acc_e(d2, vn + 128); acc_e(d3, vn + 192);
            ls0 += __shfl_xor_sync(0xffffffff, ls0, 1); ls0 += __shfl_xor_sync(0xffffffff, ls0, 2);
            ls1 += __shfl_xor_sync(0xffffffff, ls1, 1); ls1 += __shfl_xor_sync(0xffffffff, ls1, 2);
            s_cur0 = s_cur0 * sc0 + ls0; s_cur1 = s_cur1 * sc1 + ls1;
            if constexpr (ENTROPY) {
                lsz0 += __shfl_xor_sync(0xffffffff, lsz0, 1); lsz0 += __shfl_xor_sync(0xffffffff, lsz0, 2);
                lsz1 += __shfl_xor_sync(0xffffffff, lsz1, 1); lsz1 += __shfl_xor_sync(0xffffffff, lsz1, 2);
                sz_cur0 = sz_cur0 * sc0 + lsz0; sz_cur1 = sz_cur1 * sc1 + lsz1;
            }
        }
        tl0 += __shfl_xor_sync(0xffffffff, tl0, 1); tl0 += __shfl_xor_sync(0xffffffff, tl0, 2);
        tl1 += __shfl_xor_sync(0xffffffff, tl1, 1); tl1 += __shfl_xor_sync(0xffffffff, tl1, 2);
        if ((lane & 3) == 0) {
            if (r0 < N) {
                int64_t idx = (int64_t)vc * N + r0;
                out_max[idx] = m_cur0; out_sum[idx] = s_cur0;
                if constexpr (ENTROPY) out_sumz[idx] = sz_cur0;
                if (tgt0 >= v_start && tgt0 < v_end) out_tlogit[r0] = tl0;
            }
            if (r1 < N) {
                int64_t idx = (int64_t)vc * N + r1;
                out_max[idx] = m_cur1; out_sum[idx] = s_cur1;
                if constexpr (ENTROPY) out_sumz[idx] = sz_cur1;
                if (tgt1 >= v_start && tgt1 < v_end) out_tlogit[r1] = tl1;
            }
        }
    }
}

template <bool HAS_CAP>
__global__ __launch_bounds__(384) void head_bwd_pp256_kernel(
    const __grid_constant__ CUtensorMap tmH64, const __grid_constant__ CUtensorMap tmW128,
    const int64_t* __restrict__ targets, const float* __restrict__ log_z, const float* __restrict__ grad_lp,
    __nv_bfloat16* __restrict__ gl_out,
    int N, int VW, int K, int v0, int64_t gl_stride, float inv_t, float inv_cap, float softcap
) {
    constexpr float LOG2E = 1.4426950408889634f;
    int grid_m = (N + 127) >> 7, grid_n = (VW + 255) >> 8, total_jobs = grid_m * grid_n, k_tiles = K >> 6;
    int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;

    extern __shared__ __align__(1024) uint8_t smem[];
    auto *sH = reinterpret_cast<__nv_bfloat16*>(smem), *sW = sH + _PP_ST5 * 4096, *sOut = sW + _PP_ST5 * 16384;
    auto *mb = reinterpret_cast<uint64_t*>(sOut + 8192);
    uint64_t *mb_f = mb, *mb_e = mb + _PP_ST5, *mb_turn = mb + 2 * _PP_ST5;

    if (tid == 0) {
        for (int s = 0; s < _PP_ST5; ++s) { mbar_init(mb_f + s, 1); mbar_init(mb_e + s, 1); }
        mbar_init(mb_turn + 0, 1); mbar_init(mb_turn + 1, 1);
        mbar_arrive(mb_turn + 0);
    }
    __syncthreads();

    auto decode_job = [&](int job, int& m0, int& n0) {
        constexpr int M_GRP = 32;
        int grp_sz = M_GRP * grid_n, grp_id = job / grp_sz, in_grp = job % grp_sz;
        int m_start = grp_id * M_GRP, m_cnt = min(M_GRP, grid_m - m_start);
        m0 = (m_start + (in_grp % m_cnt)) << 7; n0 = (in_grp / m_cnt) << 8;
    };

    if (wg == 2) {
        reg_dec<40>();
        if (lt == 0) {
            int gstep = 0, st = 0, e_ph = 0;
            for (int job = blockIdx.x; job < total_jobs; job += gridDim.x) {
                int m0, n0; decode_job(job, m0, n0);
                for (int sub = 0; sub < 2; ++sub) {
                    int m_sub = m0 + sub * 64;
                    for (int kt = 0; kt < k_tiles; ++kt) {
                        if (gstep >= _PP_ST5) mbar_wait(mb_e + st, e_ph ^ 1);
                        mbar_expect_tx(mb_f + st, 40 * 1024);
                        tma_3d(sH + st * 4096, &tmH64, mb_f + st, 0, m_sub, kt);
                        tma_3d(sW + st * 16384, &tmW128, mb_f + st, 0, n0, kt);
                        tma_3d(sW + st * 16384 + 8192, &tmW128, mb_f + st, 0, n0 + 128, kt);
                        ++gstep; if (++st == _PP_ST5) { st = 0; e_ph ^= 1; }
                    }
                }
            }
        }
        return;
    }

    reg_inc<232>();
    int warp = lt >> 5, lane = lt & 31, my_gstep_base = wg * k_tiles, turn_ph = 0;
    auto rel = [&](int s) { if (lt == 0) mbar_arrive(mb_e + s); };
    __nv_bfloat16* my_sOut = sOut + wg * 4096;

    for (int job = blockIdx.x; job < total_jobs; job += gridDim.x) {
        int m0, n0; decode_job(job, m0, n0);
        int st = my_gstep_base % _PP_ST5, f_ph = (my_gstep_base / _PP_ST5) & 1;
        my_gstep_base += 2 * k_tiles;

        mbar_wait(mb_turn + wg, turn_ph); turn_ph ^= 1;
        float d0[32] = {0}, d1[32] = {0}, d2[32] = {0}, d3[32] = {0};
        int st_m1 = 0, st_m2 = 0;
        for (int kt = 0; kt < k_tiles; ++kt) {
            mbar_wait(mb_f + st, f_ph);
            uint64_t dA = desc128(sH + st * 4096), dB = desc128(sW + st * 16384);
            wg_fence();
            #pragma unroll
            for (int k = 0; k < 4; ++k) mma_ss_64x256_nn(d0, d1, d2, d3, dA + 2 * k, dB + 2 * k);
            wg_commit();
            if (kt >= 2) { wg_wait<2>(); rel(st_m2); }
            st_m2 = st_m1; st_m1 = st;
            if (++st == _PP_ST5) { st = 0; f_ph ^= 1; }
        }
        if (lt == 0) mbar_arrive(mb_turn + (wg ^ 1));
        if (k_tiles >= 2) { wg_wait<1>(); rel(st_m2); }
        wg_wait<0>(); rel(st_m1);

        int r0 = m0 + wg * 64 + warp * 16 + (lane >> 2), r1 = r0 + 8;
        int lr0 = warp * 16 + (lane >> 2), lr1 = lr0 + 8;
        int64_t tgt0 = (r0 < N) ? targets[r0] : -1, tgt1 = (r1 < N) ? targets[r1] : -1;
        float lz0 = (r0 < N) ? log_z[r0] : 0.0f, lz1 = (r1 < N) ? log_z[r1] : 0.0f;
        float gs0 = (r0 < N) ? (grad_lp[r0] * inv_t) : 0.0f, gs1 = (r1 < N) ? (grad_lp[r1] * inv_t) : 0.0f;

        auto flush64 = [&](float d[32], int col_base) {
            int lc = (lane & 3) * 2;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c0 = col_base + j * 8 + lc, c1 = c0 + 1;
                auto comp = [&](float raw, int c, int64_t tgt, float lz, float gs) -> __nv_bfloat16 {
                    if (c >= VW) return __float2bfloat16(0.0f);
                    float z, deriv = 1.0f;
                    if constexpr (HAS_CAP) {
                        float t = exact_tanh_f32(raw * inv_cap);
                        z = t * softcap * inv_t;
                        deriv = 1.0f - t * t;
                    } else { z = raw * inv_t; }
                    float p = exp2f((z - lz) * LOG2E);
                    return __float2bfloat16(gs * (((v0 + c) == tgt ? 1.0f : 0.0f) - p) * deriv);
                };
                int s_col = j * 8 + lc;
                my_sOut[lr0 * 64 + s_col + 0] = comp(d[4*j+0], c0, tgt0, lz0, gs0);
                my_sOut[lr0 * 64 + s_col + 1] = comp(d[4*j+1], c1, tgt0, lz0, gs0);
                my_sOut[lr1 * 64 + s_col + 0] = comp(d[4*j+2], c0, tgt1, lz1, gs1);
                my_sOut[lr1 * 64 + s_col + 1] = comp(d[4*j+3], c1, tgt1, lz1, gs1);
            }
            wg_bar(wg);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int idx8 = lt + s * 128, rr = idx8 >> 3, cc = (idx8 & 7) << 3;
                int gr = m0 + wg * 64 + rr, gc = col_base + cc;
                if (gr < N && gc + 8 <= VW) {
                    st_cs_u4(gl_out + (int64_t)gr * gl_stride + gc, *reinterpret_cast<const uint4*>(my_sOut + rr * 64 + cc));
                } else if (gr < N) {
                    for (int x = 0; x < 8 && gc + x < VW; ++x) gl_out[(int64_t)gr * gl_stride + gc + x] = my_sOut[rr * 64 + cc + x];
                }
            }
            wg_bar(wg);
        };
        flush64(d0, n0 + 0);
        if (n0 + 64 < VW) flush64(d1, n0 + 64);
        if (n0 + 128 < VW) flush64(d2, n0 + 128);
        if (n0 + 192 < VW) flush64(d3, n0 + 192);
    }
}

__global__ void head_fwd_reduce_chunks_kernel(
    const float* __restrict__ c_max, const float* __restrict__ c_sum, const float* __restrict__ c_sumz,
    const float* __restrict__ tlogit, float* __restrict__ out_lp, float* __restrict__ out_lz, float* __restrict__ out_ent,
    int N, int n_vchunks, bool do_ent
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= N) return;
    float mx = -1e30f;
    for (int c = 0; c < n_vchunks; ++c) mx = fmaxf(mx, c_max[(int64_t)c * N + r]);
    float s = 0.0f, sz = 0.0f;
    for (int c = 0; c < n_vchunks; ++c) {
        int64_t idx = (int64_t)c * N + r;
        float sc = expf(c_max[idx] - mx);
        s += c_sum[idx] * sc;
        if (do_ent) sz += c_sumz[idx] * sc;
    }
    float lz = mx + logf(s);
    out_lz[r] = lz; out_lp[r] = tlogit[r] - lz;
    if (do_ent) out_ent[r] = lz - sz / s;
}

constexpr int _FWD_SM = 202 * 1024;
constexpr int _BWD_SM = 218 * 1024;

void init_smem() {
    cudaFuncSetAttribute(head_fwd_pp256_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, _FWD_SM);
    cudaFuncSetAttribute(head_fwd_pp256_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, _FWD_SM);
    cudaFuncSetAttribute(head_fwd_pp256_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, _FWD_SM);
    cudaFuncSetAttribute(head_fwd_pp256_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, _FWD_SM);
    cudaFuncSetAttribute(head_bwd_pp256_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, _BWD_SM);
    cudaFuncSetAttribute(head_bwd_pp256_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, _BWD_SM);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> head_fwd_pp(
    torch::Tensor H, torch::Tensor W, torch::Tensor targets,
    int vchunk, double inv_t, bool has_cap, double softcap, bool do_ent
) {
    int N = H.size(0), K = H.size(1), V = W.size(0);
    int n_vchunks = (V + vchunk - 1) / vchunk;
    auto o_f = H.options().dtype(torch::kFloat32);
    auto c_max = torch::empty({n_vchunks, N}, o_f), c_sum = torch::empty({n_vchunks, N}, o_f);
    auto c_sumz = do_ent ? torch::empty({n_vchunks, N}, o_f) : torch::empty({0}, o_f);
    auto tlogit = torch::zeros({N}, o_f);
    auto out_lp = torch::empty({N}, o_f), out_lz = torch::empty({N}, o_f);
    auto out_ent = do_ent ? torch::empty({N}, o_f) : torch::zeros({N}, o_f);
    float inv_cap = has_cap ? (float)(1.0 / softcap) : 0.0f;
    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = min(132, ((N + 127) >> 7) * n_vchunks);
    CUtensorMap tmH64 = make_tma_3d(H.data_ptr(), N, K, K, 64);
    CUtensorMap tmW128 = make_tma_3d(W.data_ptr(), V, K, K, 128);
    if (has_cap && do_ent)
        head_fwd_pp256_kernel<true, true><<<grid, 384, _FWD_SM, stream>>>(tmH64, tmW128, targets.data_ptr<int64_t>(), c_max.data_ptr<float>(), c_sum.data_ptr<float>(), c_sumz.data_ptr<float>(), tlogit.data_ptr<float>(), N, V, K, vchunk, n_vchunks, (float)inv_t, inv_cap, (float)softcap);
    else if (has_cap)
        head_fwd_pp256_kernel<true, false><<<grid, 384, _FWD_SM, stream>>>(tmH64, tmW128, targets.data_ptr<int64_t>(), c_max.data_ptr<float>(), c_sum.data_ptr<float>(), c_sumz.data_ptr<float>(), tlogit.data_ptr<float>(), N, V, K, vchunk, n_vchunks, (float)inv_t, inv_cap, (float)softcap);
    else if (do_ent)
        head_fwd_pp256_kernel<false, true><<<grid, 384, _FWD_SM, stream>>>(tmH64, tmW128, targets.data_ptr<int64_t>(), c_max.data_ptr<float>(), c_sum.data_ptr<float>(), c_sumz.data_ptr<float>(), tlogit.data_ptr<float>(), N, V, K, vchunk, n_vchunks, (float)inv_t, inv_cap, (float)softcap);
    else
        head_fwd_pp256_kernel<false, false><<<grid, 384, _FWD_SM, stream>>>(tmH64, tmW128, targets.data_ptr<int64_t>(), c_max.data_ptr<float>(), c_sum.data_ptr<float>(), c_sumz.data_ptr<float>(), tlogit.data_ptr<float>(), N, V, K, vchunk, n_vchunks, (float)inv_t, inv_cap, (float)softcap);
    head_fwd_reduce_chunks_kernel<<<(N + 255) / 256, 256, 0, stream>>>(
        c_max.data_ptr<float>(), c_sum.data_ptr<float>(), c_sumz.data_ptr<float>(), tlogit.data_ptr<float>(),
        out_lp.data_ptr<float>(), out_lz.data_ptr<float>(), out_ent.data_ptr<float>(), N, n_vchunks, do_ent);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_lp, out_lz, out_ent};
}

void head_bwd_pp(
    torch::Tensor H, torch::Tensor W_tile, torch::Tensor targets,
    torch::Tensor log_z, torch::Tensor grad_lp, torch::Tensor gl_out,
    int v0, double inv_t, bool has_cap, double softcap
) {
    int N = H.size(0), K = H.size(1), VW = W_tile.size(0);
    float inv_cap = has_cap ? (float)(1.0 / softcap) : 0.0f;
    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = min(132, ((N + 127) >> 7) * ((VW + 255) >> 8));
    CUtensorMap tmH64 = make_tma_3d(H.data_ptr(), N, K, K, 64);
    CUtensorMap tmW128 = make_tma_3d(W_tile.data_ptr(), VW, K, K, 128);
    if (has_cap)
        head_bwd_pp256_kernel<true><<<grid, 384, _BWD_SM, stream>>>(tmH64, tmW128, targets.data_ptr<int64_t>(), log_z.data_ptr<float>(), grad_lp.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(gl_out.data_ptr()), N, VW, K, v0, gl_out.stride(0), (float)inv_t, inv_cap, (float)softcap);
    else
        head_bwd_pp256_kernel<false><<<grid, 384, _BWD_SM, stream>>>(tmH64, tmW128, targets.data_ptr<int64_t>(), log_z.data_ptr<float>(), grad_lp.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(gl_out.data_ptr()), N, VW, K, v0, gl_out.stride(0), (float)inv_t, inv_cap, (float)softcap);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_smem", &init_smem);
    m.def("head_fwd_pp", &head_fwd_pp);
    m.def("head_bwd_pp", &head_bwd_pp);
}
"""


def _get_head_hopper_ext():
    global _head_hopper_ext, _head_hopper_ext_failed
    if not env_flag("HALO_GEMMA4_KERNELS", True):
        return None
    if _head_hopper_ext is not None:
        return _head_hopper_ext
    if _head_hopper_ext_failed or not is_hopper_gpu():
        _head_hopper_ext_failed = True
        return None
    try:
        build_dir = Path(tempfile.gettempdir()) / "halo_head_logprobs_hopper_v1"
        build_dir.mkdir(parents=True, exist_ok=True)
        prev = os.environ.get("TORCH_CUDA_ARCH_LIST")
        with open(build_dir / ".build.lock", "w") as lf:
            if fcntl is not None:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
                ext = cpp_extension.load_inline(
                    name="halo_head_logprobs_hopper_v1",
                    cpp_sources="",
                    cuda_sources=_HEAD_HOPPER_CUDA_SRC,
                    build_directory=str(build_dir),
                    extra_cuda_cflags=["-O3", "--use_fast_math", "--expt-relaxed-constexpr"],
                    extra_ldflags=["-lcuda"],
                    verbose=False,
                )
                ext.init_smem()
                _head_hopper_ext = ext
            finally:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None) if prev is None else os.environ.__setitem__(
                    "TORCH_CUDA_ARCH_LIST", prev
                )
                if fcntl is not None:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        return _head_hopper_ext
    except Exception:
        _head_hopper_ext_failed = True
        return None


def _hopper_head_ext_if_supported(hidden: torch.Tensor, weight: torch.Tensor):
    if hidden.shape[1] >= 64 and hidden.shape[1] % 64 == 0 and not torch.are_deterministic_algorithms_enabled():
        return _get_head_hopper_ext()
    return None


@triton.jit
def _tanh_exp2_f32(x):
    a = tl.abs(x)
    e = tl.math.exp2((-2.0 * _LOG2E) * a)
    t_pos = tl.where(a < 0.02, a * (1.0 - a * a * (1.0 / 3.0)), (1.0 - e) / (1.0 + e))
    return tl.where(x >= 0.0, t_pos, -t_pos)


@triton.jit(do_not_specialize=["n_rows", "width", "vocab_start", "stride_r0"])
def _vocab_outer_fwd_tile_kernel(
    raw_ptr,
    targets_ptr,
    max_ptr,
    sum_ptr,
    sumz_ptr,
    tlogit_ptr,
    n_rows,
    width,
    vocab_start,
    stride_r0,
    inv_t,
    inv_cap,
    softcap,
    HAS_SOFTCAP: tl.constexpr,
    COMPUTE_ENTROPY: tl.constexpr,
    BLOCK_W: tl.constexpr,
    UNMASKED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    row_base, local_t = raw_ptr + row * stride_r0, tl.load(targets_ptr + row).to(tl.int64) - vocab_start
    m_cur, s_cur = tl.load(max_ptr + row), tl.load(sum_ptr + row)
    sz_cur = tl.load(sumz_ptr + row) if COMPUTE_ENTROPY else 0.0
    offs_base = tl.arange(0, BLOCK_W)
    for w0 in range(0, width, BLOCK_W):
        offs = w0 + offs_base
        mask = offs < width
        z = (
            tl.load(row_base + offs, eviction_policy="evict_first")
            if UNMASKED
            else tl.load(row_base + offs, mask=mask, other=-float("inf"), eviction_policy="evict_first")
        )
        if HAS_SOFTCAP:
            z = _tanh_exp2_f32(z * inv_cap) * softcap
        z = z * inv_t if UNMASKED else tl.where(mask, z * inv_t, -float("inf"))
        m_new = tl.maximum(m_cur, tl.max(z, axis=0))
        rescale = tl.math.exp2((m_cur - m_new) * _LOG2E)
        exps = tl.math.exp2((z - m_new) * _LOG2E)
        if not UNMASKED:
            exps = tl.where(mask, exps, 0.0)
        s_cur = s_cur * rescale + tl.sum(exps, axis=0)
        if COMPUTE_ENTROPY:
            sz_cur = sz_cur * rescale + tl.sum(exps * (z if UNMASKED else tl.where(mask, z, 0.0)), axis=0)
        m_cur = m_new
    tl.store(max_ptr + row, m_cur)
    tl.store(sum_ptr + row, s_cur)
    if COMPUTE_ENTROPY:
        tl.store(sumz_ptr + row, sz_cur)
    if (local_t >= 0) & (local_t < width):
        tz = tl.load(row_base + local_t, eviction_policy="evict_first")
        if HAS_SOFTCAP:
            tz = _tanh_exp2_f32(tz * inv_cap) * softcap
        tl.store(tlogit_ptr + row, tz * inv_t)


@triton.jit(do_not_specialize=["n_rows", "width", "vocab_start", "stride_r0", "stride_o0"])
def _vocab_outer_bwd_tile_kernel(
    raw_ptr,
    targets_ptr,
    logz_ptr,
    grad_ptr,
    out_ptr,
    n_rows,
    width,
    vocab_start,
    stride_r0,
    stride_o0,
    inv_t,
    inv_cap,
    softcap,
    HAS_SOFTCAP: tl.constexpr,
    BLOCK_W: tl.constexpr,
    ROWS: tl.constexpr,
    UNMASKED: tl.constexpr,
):
    row0, offs = tl.program_id(0).to(tl.int64) * ROWS, tl.program_id(1).to(tl.int64) * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = offs < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        if row < n_rows:
            z = (
                tl.load(raw_ptr + row * stride_r0 + offs, eviction_policy="evict_first")
                if UNMASKED
                else tl.load(raw_ptr + row * stride_r0 + offs, mask=mask, other=0.0, eviction_policy="evict_first")
            )
            grad, lz, local_t = (
                tl.load(grad_ptr + row),
                tl.load(logz_ptr + row),
                tl.load(targets_ptr + row).to(tl.int64) - vocab_start,
            )
            if HAS_SOFTCAP:
                th = _tanh_exp2_f32(z * inv_cap)
                logits = th * softcap
            else:
                logits = z
            probs = tl.math.exp2((logits * inv_t - lz) * _LOG2E)
            gl = (tl.where(offs == local_t, grad, 0.0) - grad * probs) * inv_t
            if HAS_SOFTCAP:
                gl = gl * (1.0 - th * th)
            if UNMASKED:
                tl.store(out_ptr + row * stride_o0 + offs, gl.to(tl.bfloat16), eviction_policy="evict_last")
            else:
                tl.store(out_ptr + row * stride_o0 + offs, gl.to(tl.bfloat16), mask=mask, eviction_policy="evict_last")


def _use_triton_vocab_outer(hidden, weight, targets, bias, logit_scale, low_rank) -> bool:
    return (
        hidden.is_cuda
        and weight.is_cuda
        and hidden.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and targets.dim() == 1
        and bias is None
        and logit_scale is None
        and not low_rank
        and hidden.shape[0] > 0
        and weight.shape[0] >= _TRITON_VOCAB_TILE
    )


@torch.no_grad()
def _triton_vocab_outer_forward(
    hidden, weight, targets, temperature: float, softcap: float | None, compute_entropy: bool
):
    n_rows, vocab_size, device = hidden.shape[0], weight.shape[0], hidden.device
    inv_t, has_cap = 1.0 / temperature, softcap is not None
    cap_val = float(softcap) if has_cap else 1.0
    ext = _hopper_head_ext_if_supported(hidden, weight)
    if ext is not None:
        vchunk = _HOPPER_FWD_VCHUNK if vocab_size >= _HOPPER_FWD_VCHUNK else vocab_size
        lp, lz, ent = ext.head_fwd_pp(
            hidden.contiguous(),
            weight.contiguous(),
            targets.to(torch.int64).contiguous(),
            vchunk,
            inv_t,
            has_cap,
            cap_val,
            compute_entropy,
        )
        return lp, lz, ent
    inv_cap = 1.0 / cap_val
    hidden_c, targets_c = hidden.contiguous(), targets.contiguous()
    max_all = torch.full((n_rows,), float("-inf"), device=device, dtype=torch.float32)
    sum_all = torch.zeros((n_rows,), device=device, dtype=torch.float32)
    sumz_all = torch.zeros((n_rows,), device=device, dtype=torch.float32) if compute_entropy else max_all
    target_logit = torch.zeros((n_rows,), device=device, dtype=torch.float32)
    raw_buf = torch.empty((min(n_rows, _TRITON_SEQ_TILE), _TRITON_VOCAB_TILE), device=device, dtype=torch.float32)
    for v0 in range(0, vocab_size, _TRITON_VOCAB_TILE):
        v1 = min(v0 + _TRITON_VOCAB_TILE, vocab_size)
        vw, w_chunk = v1 - v0, weight[v0:v1]
        for s0 in range(0, n_rows, _TRITON_SEQ_TILE):
            s1 = min(s0 + _TRITON_SEQ_TILE, n_rows)
            sn, raw = s1 - s0, raw_buf[: s1 - s0, :vw]
            torch.mm(hidden_c[s0:s1], w_chunk.t(), out_dtype=torch.float32, out=raw)
            _vocab_outer_fwd_tile_kernel[(sn,)](
                raw,
                targets_c[s0:s1],
                max_all[s0:s1],
                sum_all[s0:s1],
                sumz_all[s0:s1] if compute_entropy else max_all[s0:s1],
                target_logit[s0:s1],
                sn,
                vw,
                v0,
                raw.stride(0),
                inv_t,
                inv_cap,
                cap_val,
                HAS_SOFTCAP=has_cap,
                COMPUTE_ENTROPY=compute_entropy,
                BLOCK_W=_TRITON_FWD_BLOCK_W,
                UNMASKED=(vw % _TRITON_FWD_BLOCK_W == 0),
                num_warps=4,
            )
    log_z = max_all + torch.log(sum_all)
    entropy = (
        (log_z - sumz_all / sum_all) if compute_entropy else torch.zeros((n_rows,), device=device, dtype=torch.float32)
    )
    return target_logit - log_z, log_z, entropy


def _triton_vocab_outer_backward(
    hidden,
    weight,
    targets,
    log_z,
    grad_logprobs,
    temperature: float,
    softcap: float | None,
    needs_hidden: bool,
    needs_weight: bool,
):
    n_rows, hidden_dim, vocab_size, device = hidden.shape[0], hidden.shape[1], weight.shape[0], hidden.device
    if not needs_hidden and not needs_weight:
        return None, None
    inv_t, has_cap = 1.0 / temperature, softcap is not None
    cap_val = float(softcap) if has_cap else 1.0
    inv_cap = 1.0 / cap_val
    ext = _hopper_head_ext_if_supported(hidden, weight)
    if ext is not None:
        h_c, w_c = hidden.contiguous(), weight.contiguous()
        t_c, lz_c = targets.to(torch.int64).contiguous(), log_z.contiguous()
        g_c = grad_logprobs.to(torch.float32).contiguous()
        direct_dw = needs_weight and n_rows <= _TRITON_BWD_DIRECT_SEQ
        seq_tile = _TRITON_BWD_DIRECT_SEQ if direct_dw else _TRITON_BWD_SEQ_TILE
        vtile = _HOPPER_BWD_VTILE if direct_dw else _TRITON_VOCAB_TILE
        grad_hidden = torch.empty((n_rows, hidden_dim), device=device, dtype=torch.float32) if needs_hidden else None
        grad_weight = torch.empty(weight.shape, device=device, dtype=weight.dtype) if needs_weight else None
        dw_tile = (
            torch.empty((vtile, hidden_dim), device=device, dtype=torch.float32)
            if (needs_weight and not direct_dw)
            else None
        )
        gl_buf = torch.empty((min(n_rows, seq_tile), min(vocab_size, vtile)), device=device, dtype=torch.bfloat16)
        for v0 in range(0, vocab_size, vtile):
            v1 = min(v0 + vtile, vocab_size)
            vw, w_chunk = v1 - v0, w_c[v0:v1]
            for s0 in range(0, n_rows, seq_tile):
                s1 = min(s0 + seq_tile, n_rows)
                h_chunk, gl = h_c[s0:s1], gl_buf[: s1 - s0, :vw]
                ext.head_bwd_pp(h_chunk, w_chunk, t_c[s0:s1], lz_c[s0:s1], g_c[s0:s1], gl, v0, inv_t, has_cap, cap_val)
                if grad_hidden is not None:
                    if v0 == 0:
                        torch.mm(gl, w_chunk, out_dtype=torch.float32, out=grad_hidden[s0:s1])
                    else:
                        torch.addmm(grad_hidden[s0:s1], gl, w_chunk, out_dtype=torch.float32, out=grad_hidden[s0:s1])
                if direct_dw:
                    torch.mm(gl.t(), h_chunk, out=grad_weight[v0:v1])
                elif dw_tile is not None:
                    if s0 == 0:
                        torch.mm(gl.t(), h_chunk, out_dtype=torch.float32, out=dw_tile[:vw])
                    else:
                        torch.addmm(dw_tile[:vw], gl.t(), h_chunk, out_dtype=torch.float32, out=dw_tile[:vw])
            if grad_weight is not None and dw_tile is not None:
                grad_weight[v0:v1].copy_(dw_tile[:vw])
        return grad_hidden, grad_weight
    hidden_c, targets_c, log_z_c, grad_c = (
        hidden.contiguous(),
        targets.contiguous(),
        log_z.contiguous(),
        grad_logprobs.to(torch.float32).contiguous(),
    )
    direct_dw = needs_weight and n_rows <= _TRITON_BWD_DIRECT_SEQ
    seq_tile = _TRITON_BWD_DIRECT_SEQ if direct_dw else _TRITON_BWD_SEQ_TILE
    grad_hidden = torch.empty((n_rows, hidden_dim), device=device, dtype=torch.float32) if needs_hidden else None
    grad_weight = torch.empty(weight.shape, device=device, dtype=weight.dtype) if needs_weight else None
    dw_tile_buf = (
        torch.empty((_TRITON_VOCAB_TILE, hidden_dim), device=device, dtype=torch.float32)
        if (needs_weight and not direct_dw)
        else None
    )
    raw_buf = torch.empty((min(n_rows, _TRITON_SEQ_TILE), _TRITON_VOCAB_TILE), device=device, dtype=torch.float32)
    gl_buf = torch.empty((min(n_rows, seq_tile), _TRITON_VOCAB_TILE), device=device, dtype=torch.bfloat16)

    for v0 in range(0, vocab_size, _TRITON_VOCAB_TILE):
        v1 = min(v0 + _TRITON_VOCAB_TILE, vocab_size)
        vw, w_chunk = v1 - v0, weight[v0:v1]
        for s0 in range(0, n_rows, seq_tile):
            s1 = min(s0 + seq_tile, n_rows)
            sn, h_chunk, gl = s1 - s0, hidden_c[s0:s1], gl_buf[: s1 - s0, :vw]
            for r0 in range(0, sn, _TRITON_SEQ_TILE):
                r1 = min(r0 + _TRITON_SEQ_TILE, sn)
                rn, raw, gl_sub = r1 - r0, raw_buf[: r1 - r0, :vw], gl[r0:r1]
                torch.mm(h_chunk[r0:r1], w_chunk.t(), out_dtype=torch.float32, out=raw)
                _vocab_outer_bwd_tile_kernel[
                    (triton.cdiv(rn, _TRITON_BWD_ROWS), triton.cdiv(vw, _TRITON_BWD_BLOCK_W))
                ](
                    raw,
                    targets_c[s0 + r0 : s0 + r1],
                    log_z_c[s0 + r0 : s0 + r1],
                    grad_c[s0 + r0 : s0 + r1],
                    gl_sub,
                    rn,
                    vw,
                    v0,
                    raw.stride(0),
                    gl_sub.stride(0),
                    inv_t,
                    inv_cap,
                    cap_val,
                    HAS_SOFTCAP=has_cap,
                    BLOCK_W=_TRITON_BWD_BLOCK_W,
                    ROWS=_TRITON_BWD_ROWS,
                    UNMASKED=(vw % _TRITON_BWD_BLOCK_W == 0),
                    num_warps=4,
                )
            if grad_hidden is not None:
                if v0 == 0:
                    torch.mm(gl, w_chunk, out_dtype=torch.float32, out=grad_hidden[s0:s1])
                else:
                    torch.addmm(grad_hidden[s0:s1], gl, w_chunk, out_dtype=torch.float32, out=grad_hidden[s0:s1])
            if direct_dw:
                torch.mm(gl.t(), h_chunk, out=grad_weight[v0:v1])
            elif dw_tile_buf is not None:
                if s0 == 0:
                    torch.mm(gl.t(), h_chunk, out_dtype=torch.float32, out=dw_tile_buf[:vw])
                else:
                    torch.addmm(dw_tile_buf[:vw], gl.t(), h_chunk, out_dtype=torch.float32, out=dw_tile_buf[:vw])
        if grad_weight is not None and dw_tile_buf is not None:
            grad_weight[v0:v1].copy_(dw_tile_buf[:vw])
    return grad_hidden, grad_weight


# A CPU compile costs seconds per graph on a path only tests take, so there the same functions run eagerly.
_COMPILED_DEVICE_TYPES = frozenset({"cuda"})

# ``deterministic`` skips on-device benchmarking, so ranks seeing the same tiles (TP, ETP replicas) and reruns compile
# the same kernels. One thread builds a graph's few small kernels in-process, sparing a pool of up to 32 workers per
# rank.
_TILE_COMPILE_OPTIONS = {"deterministic": True, "compile_threads": 1}


@dataclass(frozen=True, eq=False)
class LowRankDelta:
    """``scaling · inputs @ down.T @ up.T`` added to the head's logits: a LoRA adapter's ``lora_A`` (``down``,
    ``[r, H]``) and ``lora_B`` (``up``, ``[V, r]``) weights, ``inputs`` its own ``(..., H)`` input (the head's input
    after the adapter's dropout)."""

    inputs: torch.Tensor
    down: torch.Tensor
    up: torch.Tensor
    scaling: float


def _low_rank_deltas(scalings: tuple[float, ...], tensors: Sequence[torch.Tensor]) -> list[LowRankDelta]:
    return [
        LowRankDelta(inputs, down, up, scaling)
        for scaling, (inputs, down, up) in zip(
            scalings, (tensors[i : i + 3] for i in range(0, len(tensors), 3)), strict=True
        )
    ]


def _low_rank_factors(low_rank: Sequence[LowRankDelta], start: int, end: int) -> list[torch.Tensor]:
    """Each delta's ``scaling · inputs @ down.T`` over rows ``[start, end)``: ``[rows, r]`` fp32, once per sequence
    tile, so a vocab tile pays one ``[rows, r] @ [r, width]`` GEMM per adapter."""
    return [mm_fp32(delta.inputs[start:end], delta.down.t()) * delta.scaling for delta in low_rank]


def _tile_raw(hidden_chunk, weight_chunk, low_rank, factors, vocab_start, vocab_end) -> torch.Tensor:
    """The tile's fp32 logits before the bias: the base GEMM plus each low-rank delta, never ``W + B·A``. The delta's
    product runs in fp32: its inner dimension is the rank, so it costs what a bf16 one does (the tile's read and write
    bound both), while rounding the factor and ``B`` to bf16 moved log-probs by up to 4e-2 nats."""
    raw = mm_fp32(hidden_chunk, weight_chunk.t())
    for delta, factor in zip(low_rank, factors, strict=True):
        raw.addmm_(factor, delta.up[vocab_start:vocab_end].t().float())
    return raw


def _head_logits(raw, bias, vocab_start, logit_scale, softcap) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Before the temperature: the fp32 bias, the logit scale, then the softcap, as the model's forward orders them.
    Also returns the cap's ``tanh``, which its derivative reuses."""
    logits = raw
    if bias is not None:
        logits = logits + bias.narrow(0, vocab_start, raw.shape[1])
    if logit_scale is not None:
        logits = logits * logit_scale
    if softcap is None:
        return logits, None
    tanh = torch.tanh(logits / softcap)
    return tanh * softcap, tanh


def _is_target(targets, vocab_start, width) -> torch.Tensor:
    """An iota compare rather than an index write, so a compiled tile keeps the one-hot inside its one kernel."""
    return torch.arange(width, device=targets.device) == (targets - vocab_start).unsqueeze(-1)


def _target_slots(targets, vocab_start, width) -> tuple[torch.Tensor, torch.Tensor]:
    """``(column, in_tile)`` of each ``[rows, m]`` target in this vocab tile; an id below 0 is in no tile."""
    column = targets - vocab_start
    in_tile = (targets >= 0) & (column >= 0) & (column < width)
    return column.clamp(0, width - 1), in_tile


def _forward_tile(
    raw, bias, targets, vocab_start, max_old, sum_exp, sum_exp_z, target_logit, inv_t, logit_scale, softcap
):
    """One vocab tile folded into ``(max, Σ exp(z − max), Σ exp(z − max)·z or None, target logit)`` over
    temperature-scaled logits ``z``. The entropy rides the same sweep (``log Z − Σ exp(z − max)·z / Σ exp(z − max)``),
    sparing a second full-vocab matmul."""
    logits = _head_logits(raw, bias, vocab_start, logit_scale, softcap)[0] * inv_t
    max_new = torch.maximum(max_old, logits.amax(dim=-1))
    rescale = torch.exp(max_old - max_new)
    exps = torch.exp(logits - max_new.unsqueeze(-1))
    sum_exp = sum_exp * rescale + exps.sum(dim=-1)
    if sum_exp_z is not None:
        sum_exp_z = sum_exp_z * rescale + (exps * logits).sum(dim=-1)
    if targets.dim() == 2:
        column, in_tile = _target_slots(targets, vocab_start, raw.shape[1])
        return max_new, sum_exp, sum_exp_z, target_logit + torch.where(in_tile, logits.gather(1, column), 0.0)
    is_target = _is_target(targets, vocab_start, raw.shape[1])
    target_logit = target_logit + torch.where(is_target, logits, 0.0).sum(dim=-1)
    return max_new, sum_exp, sum_exp_z, target_logit


def _backward_tile(raw, bias, targets, vocab_start, log_z, grad, inv_t, logit_scale, softcap, grad_dtype):
    """``grad · (onehot − softmax)`` carried through the temperature, the cap's ``1 − tanh²`` and the logit scale, in
    the dtype the gradient GEMMs take. The column sum, the bias's gradient, is taken before that cast. With ``m``
    targets per row it is ``Σ_j grad_j · onehot_j − (Σ_j grad_j) · softmax`` over the unmasked ones, the one-hots
    scatter-added so no ``[rows, m, width]`` plane exists."""
    logits, tanh = _head_logits(raw, bias, vocab_start, logit_scale, softcap)
    probs = torch.exp(logits * inv_t - log_z.unsqueeze(-1))
    if targets.dim() == 2:
        column, in_tile = _target_slots(targets, vocab_start, raw.shape[1])
        grad = torch.where(targets >= 0, grad, 0.0)
        picked = torch.zeros_like(probs).scatter_add(1, column, torch.where(in_tile, grad, 0.0))
        grad_logits = (picked - grad.sum(dim=-1, keepdim=True) * probs) * inv_t
    else:
        grad = grad.unsqueeze(-1)
        is_target = _is_target(targets, vocab_start, raw.shape[1])
        grad_logits = (torch.where(is_target, grad, 0.0) - grad * probs) * inv_t
    if tanh is not None:
        grad_logits = grad_logits * (1.0 - tanh.square())
    if logit_scale is not None:
        grad_logits = grad_logits * logit_scale
    return grad_logits.to(grad_dtype), grad_logits.sum(dim=0) if bias is not None else None


def _compile_tile(fn):
    """Compiled whole (a graph break raises): rows, tile width and vocab offset are symbolic, head scalars inputs."""
    return torch.compile(fn, dynamic=True, fullgraph=True, options=_TILE_COMPILE_OPTIONS)


_COMPILED_TILES = (_compile_tile(_forward_tile), _compile_tile(_backward_tile))


def _tile_functions(raw: torch.Tensor):
    """Eager on a tile one row or column wide. Dynamo specializes a size of 1, so such a tile, which a ragged batch can
    end on at any step, would compile a graph of its own mid-run, on that rank alone."""
    if raw.device.type in _COMPILED_DEVICE_TYPES and min(raw.shape) > 1:
        return _COMPILED_TILES
    return _forward_tile, _backward_tile


def _rows(t: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """A contiguous copy, as a compiled tile's guards would key on a view's base sizes, which change from step to step,
    or the stride 0 of an expanded upstream gradient (``logps.sum()``)."""
    return t[start:end].clone(memory_format=torch.contiguous_format)


def _tile_bias(bias: torch.Tensor | None) -> torch.Tensor | None:
    """fp32 and detached, so neither its dtype nor whether it trains gives a compiled tile a graph of its own."""
    return None if bias is None else bias.detach().float()


def _autocast_off(device: torch.device):
    """A caller's bf16 autocast would round an fp32 GEMM's logits to bf16 and give compiled tiles a graph per state."""
    return torch.autocast(device.type, enabled=False)


def _online_softmax_tile(
    hidden_chunk, weight, targets_chunk, bias, inv_t, logit_scale, softcap, compute_entropy, low_rank, factors
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """One sequence tile swept over every vocab tile: ``(target logit, log Z, entropy or None)``."""
    device = hidden_chunk.device
    n_chunk = hidden_chunk.shape[0]
    max_old = torch.full((n_chunk,), float("-inf"), device=device, dtype=torch.float32)
    sum_exp = torch.zeros((n_chunk,), device=device, dtype=torch.float32)
    sum_exp_z = torch.zeros((n_chunk,), device=device, dtype=torch.float32) if compute_entropy else None
    target_logit = torch.zeros(targets_chunk.shape, device=device, dtype=torch.float32)

    for vocab_start in range(0, weight.shape[0], VOCAB_TILE):
        vocab_end = min(vocab_start + VOCAB_TILE, weight.shape[0])
        weight_chunk = weight[vocab_start:vocab_end].to(hidden_chunk.dtype)
        raw = _tile_raw(hidden_chunk, weight_chunk, low_rank, factors, vocab_start, vocab_end)
        forward_tile, _ = _tile_functions(raw)
        max_old, sum_exp, sum_exp_z, target_logit = forward_tile(
            raw,
            bias,
            targets_chunk,
            vocab_start,
            max_old,
            sum_exp,
            sum_exp_z,
            target_logit,
            inv_t,
            logit_scale,
            softcap,
        )

    log_z = max_old + torch.log(sum_exp)
    return target_logit, log_z, log_z - sum_exp_z / sum_exp if compute_entropy else None


@torch.no_grad()
def _logprobs_forward(
    hidden, weight, targets, bias, temperature, logit_scale, softcap, compute_entropy, low_rank
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_triton_vocab_outer(hidden, weight, targets, bias, logit_scale, low_rank):
        return _triton_vocab_outer_forward(hidden, weight, targets, temperature, softcap, compute_entropy)
    n_rows = hidden.shape[0]
    inv_t = 1.0 / temperature
    bias = _tile_bias(bias)
    logprobs = torch.empty(targets.shape, device=hidden.device, dtype=torch.float32)
    log_z = torch.empty((n_rows,), device=hidden.device, dtype=torch.float32)
    entropy = torch.zeros((n_rows,), device=hidden.device, dtype=torch.float32)

    for seq_start in range(0, n_rows, SEQ_TILE):
        seq_end = min(seq_start + SEQ_TILE, n_rows)
        target_logit, log_z_chunk, entropy_chunk = _online_softmax_tile(
            hidden[seq_start:seq_end],
            weight,
            _rows(targets, seq_start, seq_end),
            bias,
            inv_t,
            logit_scale,
            softcap,
            compute_entropy,
            low_rank,
            _low_rank_factors(low_rank, seq_start, seq_end),
        )
        log_z[seq_start:seq_end] = log_z_chunk
        logprobs[seq_start:seq_end] = target_logit - (log_z_chunk if targets.dim() == 1 else log_z_chunk.unsqueeze(-1))
        if compute_entropy:
            entropy[seq_start:seq_end] = entropy_chunk
    if targets.dim() == 2:
        logprobs = logprobs.masked_fill(targets < 0, float("-inf"))
    return logprobs, log_z, entropy


def _logprobs_backward(
    hidden, weight, targets, bias, log_z, grad_logprobs, temperature, logit_scale, softcap, needs_grad, low_rank
):
    """``(grad_hidden, grad_weight, grad_bias, per delta (grad_inputs, grad_down, grad_up))``, ``None`` where
    ``needs_grad`` is false, so a frozen head builds no ``[V, H]`` buffer and runs no weight-gradient GEMM. Each logits
    tile is recomputed from the saved ``log_z`` instead of a stored ``[T, V]`` plane."""
    inv_t = 1.0 / temperature
    bias = _tile_bias(bias)
    n_rows, _ = hidden.shape
    vocab_size = weight.shape[0]
    grad_dtype = gemm_dtype(hidden)
    needs_hidden, needs_weight, needs_bias, needs_low_rank = needs_grad
    if _use_triton_vocab_outer(hidden, weight, targets, bias, logit_scale, low_rank):
        grad_hidden, grad_weight = _triton_vocab_outer_backward(
            hidden, weight, targets, log_z, grad_logprobs, temperature, softcap, needs_hidden, needs_weight
        )
        return grad_hidden, grad_weight, None, []

    grad_hidden = torch.zeros(hidden.shape, device=hidden.device, dtype=torch.float32) if needs_hidden else None
    grad_weight = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32) if needs_weight else None
    grad_bias = (
        torch.zeros((vocab_size,), device=weight.device, dtype=torch.float32)
        if bias is not None and needs_bias
        else None
    )
    grad_low_rank = [
        tuple(
            torch.zeros(t.shape, device=t.device, dtype=torch.float32) if needs else None
            for t, needs in zip((delta.inputs, delta.down, delta.up), flags, strict=True)
        )
        for delta, flags in zip(low_rank, needs_low_rank, strict=True)
    ]
    grad_logprobs = grad_logprobs.to(torch.float32)

    for seq_start in range(0, n_rows, SEQ_TILE):
        seq_end = min(seq_start + SEQ_TILE, n_rows)
        hidden_chunk = hidden[seq_start:seq_end]
        targets_chunk, log_z_chunk, grad_chunk = (
            _rows(t, seq_start, seq_end) for t in (targets, log_z, grad_logprobs)
        )
        factors = _low_rank_factors(low_rank, seq_start, seq_end)
        # A delta whose input and A are both frozen needs no gradient through its factor.
        grad_factors = [
            torch.zeros_like(factor) if grad_inputs is not None or grad_down is not None else None
            for factor, (grad_inputs, grad_down, _) in zip(factors, grad_low_rank, strict=True)
        ]
        for vocab_start in range(0, vocab_size, VOCAB_TILE):
            vocab_end = min(vocab_start + VOCAB_TILE, vocab_size)
            weight_chunk = weight[vocab_start:vocab_end].to(hidden_chunk.dtype)
            raw = _tile_raw(hidden_chunk, weight_chunk, low_rank, factors, vocab_start, vocab_end)
            _, backward_tile = _tile_functions(raw)
            grad_logits, grad_bias_tile = backward_tile(
                raw,
                bias,
                targets_chunk,
                vocab_start,
                log_z_chunk,
                grad_chunk,
                inv_t,
                logit_scale,
                softcap,
                grad_dtype,
            )
            if grad_hidden is not None:
                mm_fp32(grad_logits, weight_chunk, out=grad_hidden[seq_start:seq_end])
            if grad_weight is not None:
                mm_fp32(grad_logits.t(), hidden_chunk, out=grad_weight[vocab_start:vocab_end])
            if grad_bias is not None:
                grad_bias[vocab_start:vocab_end].add_(grad_bias_tile)
            for delta, factor, grad_factor, (_, _, grad_up) in zip(
                low_rank, factors, grad_factors, grad_low_rank, strict=True
            ):
                if grad_factor is not None:
                    mm_fp32(grad_logits, delta.up[vocab_start:vocab_end].to(grad_logits.dtype), out=grad_factor)
                if grad_up is not None:
                    mm_fp32(grad_logits.t(), factor.to(grad_logits.dtype), out=grad_up[vocab_start:vocab_end])
        for delta, grad_factor, (grad_inputs, grad_down, _) in zip(low_rank, grad_factors, grad_low_rank, strict=True):
            if grad_factor is None:
                continue
            # The factor is ``scaling · x @ A.T``, so the gradient reaching ``x`` and ``A`` takes the scaling.
            grad_factor = grad_factor * delta.scaling
            inputs_chunk = delta.inputs[seq_start:seq_end]
            if grad_inputs is not None:
                mm_fp32(grad_factor, delta.down, out=grad_inputs[seq_start:seq_end])
            if grad_down is not None:
                mm_fp32(grad_factor.t(), inputs_chunk, out=grad_down)

    return grad_hidden, grad_weight, grad_bias, grad_low_rank


class _HeadLogprobFunction(torch.autograd.Function):
    """Only the log-probs carry gradient; the entropy is a detached diagnostic. Each low-rank delta rides as its
    ``scaling`` in ``scalings`` and its three tensors, in order, in ``low_rank_tensors``."""

    @staticmethod
    def forward(
        ctx,
        hidden,
        weight,
        targets,
        bias,
        temperature,
        logit_scale,
        softcap,
        compute_entropy,
        scalings,
        *low_rank_tensors,
    ):
        low_rank = _low_rank_deltas(scalings, low_rank_tensors)
        with _autocast_off(hidden.device):
            logprobs, log_z, entropy = _logprobs_forward(
                hidden, weight, targets, bias, temperature, logit_scale, softcap, compute_entropy, low_rank
            )
        if bias is None:
            bias = hidden.new_empty((0,))
        ctx.save_for_backward(hidden, weight, targets, bias, log_z, *low_rank_tensors)
        ctx.has_bias = bias.numel() > 0
        ctx.temperature = temperature
        ctx.logit_scale = logit_scale
        ctx.softcap = softcap
        ctx.scalings = scalings
        ctx.mark_non_differentiable(entropy)
        return logprobs, entropy

    @staticmethod
    def backward(ctx, grad_logprobs, _grad_entropy):
        hidden, weight, targets, bias, log_z, *low_rank_tensors = ctx.saved_tensors
        bias = bias if ctx.has_bias else None
        needs_hidden, needs_weight, _, needs_bias = ctx.needs_input_grad[:4]
        needs_low_rank = ctx.needs_input_grad[9:]
        with _autocast_off(hidden.device):
            grad_hidden, grad_weight, grad_bias, grad_low_rank = _logprobs_backward(
                hidden,
                weight,
                targets,
                bias,
                log_z,
                grad_logprobs,
                ctx.temperature,
                ctx.logit_scale,
                ctx.softcap,
                (
                    needs_hidden,
                    needs_weight,
                    needs_bias,
                    [needs_low_rank[i : i + 3] for i in range(0, len(needs_low_rank), 3)],
                ),
                _low_rank_deltas(ctx.scalings, low_rank_tensors),
            )
        grad_low_rank_tensors = [
            None if grad is None else grad.to(tensor.dtype)
            for grad, tensor in zip((grad for grads in grad_low_rank for grad in grads), low_rank_tensors, strict=True)
        ]
        return (
            None if grad_hidden is None else grad_hidden.to(hidden.dtype),
            None if grad_weight is None else grad_weight.to(weight.dtype),
            None,
            None if grad_bias is None else grad_bias.to(bias.dtype),
            None,
            None,
            None,
            None,
            None,
            *grad_low_rank_tensors,
        )


def _validate_low_rank(hidden: torch.Tensor, weight: torch.Tensor, low_rank: Sequence[LowRankDelta]) -> None:
    """Raises on a delta whose shapes do not match the head: the sweep slices ``inputs`` by row and ``up`` by vocab
    tile, so extra rows would otherwise be dropped without a word."""
    for index, delta in enumerate(low_rank):
        rank = delta.down.shape[0]
        expected = {
            "inputs": (tuple(delta.inputs.shape), tuple(hidden.shape)),
            "down": (tuple(delta.down.shape), (rank, hidden.shape[-1])),
            "up": (tuple(delta.up.shape), (weight.shape[0], rank)),
        }
        wrong = {name: shapes for name, shapes in expected.items() if shapes[0] != shapes[1]}
        if wrong:
            detail = ", ".join(f"{name} {got}, expected {want}" for name, (got, want) in wrong.items())
            raise ValueError(
                f"low_rank[{index}] does not match the head (hidden {tuple(hidden.shape)}, weight "
                f"{tuple(weight.shape)}): {detail}. Pass each adapter's input shaped like hidden, lora_A as [r, H] and "
                f"lora_B as [V, r], cut to the same vocabulary as weight."
            )


def chunked_head_logprobs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None,
    temperature: float,
    *,
    logit_scale: float | None = None,
    softcap: float | None = None,
    compute_entropy: bool = False,
    low_rank: Sequence[LowRankDelta] = (),
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(logps, entropy)`` of ``targets`` under ``softcap(logit_scale · (hidden @ weight.T + Σ delta + bias)) /
    temperature``, each ``low_rank`` delta's ``inputs`` shaped like ``hidden``. ``hidden`` ``(..., H)`` and ``weight``
    ``(V, H)``. ``targets`` is ``(...)``, one per position, or ``(..., m)`` (``hidden``'s leading shape plus ``m``),
    ``m`` per position sharing its one ``log Z``: column 0 the sampled token, the rest candidate ids; an id below 0 is
    masked, its log-prob ``-inf`` and its gradient zero. ``logps`` is shaped like ``targets``, ``entropy`` like one
    target per position. The ``(..., m)`` form compiles a pair of tile graphs of its own, so a run's first call in each
    form is its warm-up. Raises ``ValueError`` on a ``low_rank`` delta whose shapes do not match the head."""
    _validate_low_rank(hidden, weight, low_rank)
    multi = targets.dim() > 1 and targets.shape[:-1] == hidden.shape[:-1]
    flat_targets = targets.reshape(-1, targets.shape[-1]) if multi else targets.reshape(-1)
    low_rank_tensors = [
        tensor
        for delta in low_rank
        for tensor in (delta.inputs.reshape(-1, delta.inputs.shape[-1]), delta.down, delta.up)
    ]
    logps, entropy = _HeadLogprobFunction.apply(
        hidden.reshape(-1, hidden.shape[-1]),
        weight,
        flat_targets,
        bias,
        temperature,
        logit_scale,
        softcap,
        compute_entropy,
        tuple(delta.scaling for delta in low_rank),
        *low_rank_tensors,
    )
    entropy_shape = targets.shape[:-1] if multi else targets.shape
    return logps.reshape(targets.shape), entropy.reshape(entropy_shape) if compute_entropy else None
