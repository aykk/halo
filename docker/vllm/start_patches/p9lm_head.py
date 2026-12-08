"""Hopper SM90a 1-launch Warp-Specialized TMA+WGMMA Fused `lm_head` + Sampling Phase 1 (`p9lm_head`).

For Gemma 4 26B-A4B TP=2 (`[M, 2816] @ [131072, 2816]^T`, 1 <= M <= 64):
  - Primary SM90a CUDA path (`_p9lm_ws_fused_tma_kernel`, 5-WG = 640t, 0 spills, 1 launch, chunk=1024):
    * WG0 (128t): Hardware TMA producer (`W[128,64]` evict_first + `X[MP,64]` evict_last).
    * WG1 (128t): Pure WGMMA consumer (`wg_wait<1>()` pipelined, 0 bar.sync in K-loop).
    * WG2-WG4 (384t = 12 warps): Async TMA S2G `out_logits` store (skipped when `write_logits=False`)
      + exact BF16 softcap + forced-ID + temp + online-LSE + branchless Murmur3 Gumbel-Max +
      fast `__ballot_sync`/`__ffs` lowest-index argmax + 20-warp cooperative atomic-tail reduce.
  - Safe Triton fallback (`_p9lm_tma_kernel` + `_p9v_tp_sweep_pdl_kernel`) for non-SM90a, `chunk != 1024`,
    or unaligned shapes (bit-exact with `p9v_tp_fused.run_tp_phase2`).
"""

from __future__ import annotations

try:
    import fcntl
except ImportError:
    fcntl = None
import os
from pathlib import Path
from typing import Optional

import p9v_tp_fused
import torch
import torch.nn.functional as F
import torch.utils.cpp_extension as cpp_ext
import triton
import triton.language as tl
from _common import (
    HAS_HOST_TD,
    INTERPRETED,
    LOG2E,
    NO_KWARGS,
    PDL_KWARGS,
    TensorDescriptor,
    env_flag,
    gdc_launch,
    gdc_wait,
    get_tma_desc,
    is_sm90_plus,
    tma_2d_aligned,
)
from p9v_tp_fused import _proc
from triton_noise import gumbel_noise_from_prefix, murmur3_prefix

_CUDA_EXT = None
_CUDA_EXT_FAILED = False
_DUMMY_OUT: dict[int, torch.Tensor] = {}

_P9LM_WS_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#include <math.h>
#include <unordered_map>

static constexpr float LOG2E_F  = 1.4426950408889634f;
static constexpr float LN2_F    = 0.6931471805599453f;
static constexpr float INV_30_F = 1.0f / 30.0f;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ uint64_t desc128(const void* p) {
    uint32_t a = smem_u32(p);
    return (uint64_t)((a >> 4) & 0x3FFF) | ((uint64_t)8 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int ID, int CNT> __device__ __forceinline__ void bar_sync() { asm volatile("bar.sync %0, %1;\n" :: "n"(ID), "n"(CNT) : "memory"); }

__device__ __forceinline__ void mb_init(uint64_t* mb, int cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(mb)), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mb_expect_tx(uint64_t* mb, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(mb)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint64_t* mb) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(mb)) : "memory");
}
__device__ __forceinline__ void mb_wait(uint64_t* mb, int phase) {
    uint32_t addr = smem_u32(mb);
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra LAB_WAIT_%=;\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory"
    );
}
__device__ __forceinline__ uint64_t make_evict_first_policy() {
    uint64_t p; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t make_evict_last_policy() {
    uint64_t p; asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void tma_load_2d_hint(void* smem_dst, const CUtensorMap* tmap, int c0, int c1, uint64_t* mb, uint64_t hint) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
        :: "r"(smem_u32(smem_dst)), "l"(tmap), "r"(c0), "r"(c1), "r"(smem_u32(mb)), "l"(hint) : "memory"
    );
}
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* tmap, int c0, int c1, const void* smem_src) {
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1, %2}], [%3];\n"
        :: "l"(tmap), "r"(c0), "r"(c1), "r"(smem_u32(smem_src)) : "memory"
    );
}
__device__ __forceinline__ void tma_store_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void tma_store_wait_read() {
    asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

__device__ __forceinline__ float fast_exp2f(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float fast_log2f(float x) { float r; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float ptx_tanh(float x)   { float r; asm("tanh.approx.f32 %0, %1;"    : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float ld_cg_f32(const float* p) {
    float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v;
}
__device__ __forceinline__ int32_t ld_cg_i32(const int32_t* p) {
    int32_t v; asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}

#define _W8  "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
#define _W16 _W8, "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
#define _W32 _W16,"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]), \
                  "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])

template <int MP>
__device__ __forceinline__ void wgmma_ss_64xMP(float* d, uint64_t a, uint64_t b) {
    if constexpr (MP == 16) {
        asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1, 0, 0;\n" : _W8 : "l"(a), "l"(b));
    } else if constexpr (MP == 32) {
        asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;\n" : _W16 : "l"(a), "l"(b));
    } else {
        asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n" : _W32 : "l"(a), "l"(b));
    }
}

__device__ __forceinline__ uint32_t m3_rotl32(uint32_t v, int s) { return (v << s) | (v >> (32 - s)); }
__device__ __forceinline__ uint32_t m3_mix(uint32_t h, uint32_t k) {
    k = m3_rotl32(k * 0xCC9E2D51u, 15) * 0x1B873593u;
    return m3_rotl32(h ^ k, 13) * 5u + 0xE6546B64u;
}
__device__ __forceinline__ uint32_t m3_fmix32(uint32_t h) {
    h = (h ^ (h >> 16)) * 0x85EBCA6Bu;
    h = (h ^ (h >> 13)) * 0xC2B2AE35u;
    return h ^ (h >> 16);
}
__device__ __forceinline__ uint32_t m3_prefix(int64_t seed, int64_t pos) {
    uint32_t h = 0u;
    h = m3_mix(h, static_cast<uint32_t>(seed & 0xFFFFFFFFLL));
    h = m3_mix(h, static_cast<uint32_t>((static_cast<uint64_t>(seed) >> 32) & 0xFFFFFFFFULL));
    return m3_mix(h, static_cast<uint32_t>(pos & 0xFFFFFFFFLL));
}
__device__ __forceinline__ float gumbel_fast(uint32_t hp, int32_t key) {
    uint32_t r32 = m3_fmix32(m3_mix(hp, static_cast<uint32_t>(key)) ^ 16u);
    int32_t hi16 = static_cast<int32_t>(r32 >> 16);
    int32_t lo16 = static_cast<int32_t>(r32 & 0xFFFFu);
    float u = fmaf(static_cast<float>(hi16), 1.52587890625e-05f, (static_cast<float>(lo16) + 0.5f) * 2.3283064365386963e-10f);
    float p = fmaf(u, 1.0f / 8.0f, 1.0f / 7.0f);
    p = fmaf(u, p, 1.0f / 6.0f);
    p = fmaf(u, p, 1.0f / 5.0f);
    p = fmaf(u, p, 1.0f / 4.0f);
    p = fmaf(u, p, 1.0f / 3.0f);
    p = fmaf(u, p, 1.0f / 2.0f);
    p = fmaf(u, p, 1.0f);
    float lp_hi = fast_log2f(fmaxf(1.0f - u, 5.960464477539063e-08f)) * LN2_F;
    float lp = (u < 0.25f) ? (-u * p) : lp_hi;
    return -fast_log2f(-lp) * LN2_F;
}
template <bool HAS_FORCED>
__device__ __forceinline__ float proc_bf16_fast(
    __nv_bfloat16 raw, int32_t g_off, int32_t forced_id, float temp, bool scale_t, float soft_cap
) {
    float x = __bfloat162float(raw);
    if (soft_cap > 0.0f) {
        float y = __bfloat162float(__float2bfloat16_rn((soft_cap == 30.0f) ? (x * INV_30_F) : __fdividef(x, soft_cap)));
        y = ptx_tanh(y);
        x = __bfloat162float(__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(y)) * soft_cap));
    }
    if constexpr (HAS_FORCED) {
        if (g_off == forced_id) x = 1.0e9f;
    }
    if (scale_t) x = __fdividef(x, temp);
    return x;
}

template <int MP, int STAGES, bool WRITE_LOGITS, bool HAS_FORCED>
__global__ void __launch_bounds__(640, 1)
_p9lm_ws_fused_tma_kernel(
    const __grid_constant__ CUtensorMap w_tmap,
    const __grid_constant__ CUtensorMap x_tmap,
    const __grid_constant__ CUtensorMap out_tmap,
    const void* __restrict__ map_ptr,
    const void* __restrict__ temp_ptr,
    const void* __restrict__ seed_ptr,
    const void* __restrict__ pos_ptr,
    const void* __restrict__ forced_ptr,
    float* __restrict__ partials_f32,
    int32_t* __restrict__ partials_i32,
    float* __restrict__ summary_local,
    int32_t* __restrict__ done_cnt,
    float* __restrict__ rank_f32,
    int M, int K, int valid_vocab, int vocab_start, int pad_m, float soft_cap, uint32_t dtype_flags
) {
    constexpr int TILES_PER_CTA = 8; // 8 * 128 = 1024 vocab cols per chunk
    constexpr int EP_THREADS = 384, EP_WARPS = 12, TOTAL_WARPS = 20;
    constexpr int J = MP / 8;
    constexpr int W_ELEMS = 128 * 64, X_ELEMS = MP * 64, ST_ELEMS = W_ELEMS + X_ELEMS;
    constexpr int TX_BYTES = ST_ELEMS * 2, EP_ELEMS = MP * 128;

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    auto* s_ring = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    auto* s_ep   = s_ring + STAGES * ST_ELEMS;

    __shared__ __align__(8) uint64_t mb_k_full[STAGES];
    __shared__ __align__(8) uint64_t mb_k_empty[STAGES];
    __shared__ __align__(8) uint64_t mb_ep_full[2];
    __shared__ __align__(8) uint64_t mb_ep_empty[2];

    __shared__ uint32_t s_hp[MP];
    __shared__ float s_temp[MP];
    __shared__ int32_t s_forced[MP];
    __shared__ float s_max[MP], s_sum[MP], s_best_sc[MP], s_best_held[MP];
    __shared__ int32_t s_best_loc[MP];
    __shared__ int s_is_last;

    const int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;
    const int chunk = blockIdx.x, chunks = gridDim.x;
    const int chunk_base = chunk * (TILES_PER_CTA * 128);
    const int num_k = K >> 6;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) { mb_init(&mb_k_full[s], 1); mb_init(&mb_k_empty[s], 4); }
        mb_init(&mb_ep_full[0], 4); mb_init(&mb_ep_empty[0], 1);
        mb_init(&mb_ep_full[1], 4); mb_init(&mb_ep_empty[1], 1);
        fence_proxy_async();
    }
    if (tid < M) {
        int64_t req = (dtype_flags & 1u)
            ? reinterpret_cast<const int64_t*>(map_ptr)[tid]
            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(map_ptr)[tid]);
        int64_t pv = (dtype_flags & 2u)
            ? reinterpret_cast<const int64_t*>(pos_ptr)[tid]
            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(pos_ptr)[tid]);
        int64_t sv = (dtype_flags & 4u)
            ? reinterpret_cast<const int64_t*>(seed_ptr)[req]
            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(seed_ptr)[req]);
        int32_t fv = -1;
        if constexpr (HAS_FORCED) {
            fv = (dtype_flags & 8u)
                ? static_cast<int32_t>(reinterpret_cast<const int64_t*>(forced_ptr)[tid])
                : reinterpret_cast<const int32_t*>(forced_ptr)[tid];
        }
        uint32_t tkind = (dtype_flags >> 4) & 3u;
        float tv = (tkind == 0u) ? reinterpret_cast<const float*>(temp_ptr)[req]
                 : (tkind == 1u) ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(temp_ptr)[req])
                 : __half2float(reinterpret_cast<const __half*>(temp_ptr)[req]);
        s_hp[tid] = m3_prefix(sv, pv);
        s_temp[tid] = tv;
        s_forced[tid] = fv;
        s_max[tid] = -INFINITY; s_sum[tid] = 0.0f;
        s_best_sc[tid] = -INFINITY; s_best_held[tid] = -INFINITY; s_best_loc[tid] = 0x7FFFFFFF;
    }
    __syncthreads();

    if (wg == 0) {
        if (lt == 0) {
            uint64_t h_w = make_evict_first_policy();
            uint64_t h_x = make_evict_last_policy();
            int gstep = 0;
            for (int t = 0; t < TILES_PER_CTA; ++t) {
                int r0 = chunk_base + t * 128;
                if (r0 >= valid_vocab) break;
                for (int ks = 0; ks < num_k; ++ks) {
                    int s = gstep % STAGES;
                    int ph = (gstep / STAGES) & 1;
                    if (gstep >= STAGES) mb_wait(&mb_k_empty[s], ph ^ 1);
                    __nv_bfloat16* sW = s_ring + s * ST_ELEMS;
                    __nv_bfloat16* sX = sW + W_ELEMS;
                    mb_expect_tx(&mb_k_full[s], TX_BYTES);
                    tma_load_2d_hint(sW, &w_tmap, ks << 6, r0, &mb_k_full[s], h_w);
                    tma_load_2d_hint(sX, &x_tmap, ks << 6, 0,  &mb_k_full[s], h_x);
                    ++gstep;
                }
            }
        }
    } else if (wg == 1) {
        const int w_in_wg = lt >> 5, lane = lt & 31;
        const int nr0 = w_in_wg * 16 + (lane >> 2), nr1 = nr0 + 8;
        int gstep = 0;
        for (int t = 0; t < TILES_PER_CTA; ++t) {
            int r0 = chunk_base + t * 128;
            if (r0 >= valid_vocab) break;
            float acc0[4 * J], acc1[4 * J];
            #pragma unroll
            for (int i = 0; i < 4 * J; ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }
            int prev_s = 0;
            for (int ks = 0; ks < num_k; ++ks) {
                int s = gstep % STAGES;
                int ph = (gstep / STAGES) & 1;
                mb_wait(&mb_k_full[s], ph);
                const __nv_bfloat16* sW0 = s_ring + s * ST_ELEMS;
                const __nv_bfloat16* sW1 = sW0 + 64 * 64;
                const __nv_bfloat16* sX  = sW0 + W_ELEMS;
                uint64_t dA0 = desc128(sW0), dA1 = desc128(sW1), dB = desc128(sX);
                wg_fence();
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    wgmma_ss_64xMP<MP>(acc0, dA0 + 2 * k, dB + 2 * k);
                    wgmma_ss_64xMP<MP>(acc1, dA1 + 2 * k, dB + 2 * k);
                }
                wg_commit();
                if (ks > 0) {
                    wg_wait<1>();
                    if (lane == 0) mb_arrive(&mb_k_empty[prev_s]);
                }
                prev_s = s;
                ++gstep;
            }
            wg_wait<0>();
            if (lane == 0) mb_arrive(&mb_k_empty[prev_s]);

            int eslot = t & 1, eph = (t >> 1) & 1;
            if (t >= 2) mb_wait(&mb_ep_empty[eslot], eph ^ 1);
            __nv_bfloat16* ep = s_ep + eslot * EP_ELEMS;
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                int m0 = j * 8 + (lane & 3) * 2, m1 = m0 + 1;
                if (m0 < M) {
                    ep[m0 * 128 + nr0]      = __float2bfloat16_rn(acc0[4*j+0]);
                    ep[m0 * 128 + nr1]      = __float2bfloat16_rn(acc0[4*j+2]);
                    ep[m0 * 128 + nr0 + 64] = __float2bfloat16_rn(acc1[4*j+0]);
                    ep[m0 * 128 + nr1 + 64] = __float2bfloat16_rn(acc1[4*j+2]);
                }
                if (m1 < M) {
                    ep[m1 * 128 + nr0]      = __float2bfloat16_rn(acc0[4*j+1]);
                    ep[m1 * 128 + nr1]      = __float2bfloat16_rn(acc0[4*j+3]);
                    ep[m1 * 128 + nr0 + 64] = __float2bfloat16_rn(acc1[4*j+1]);
                    ep[m1 * 128 + nr1 + 64] = __float2bfloat16_rn(acc1[4*j+3]);
                }
            }
            if constexpr (WRITE_LOGITS) fence_proxy_async();
            if (lane == 0) mb_arrive(&mb_ep_full[eslot]);
        }
    } else {
        const int etid = tid - 256, ewarp = etid >> 5, lane = etid & 31;
        for (int t = 0; t < TILES_PER_CTA; ++t) {
            int r0 = chunk_base + t * 128;
            if (r0 >= valid_vocab) break;
            int eslot = t & 1, eph = (t >> 1) & 1;
            mb_wait(&mb_ep_full[eslot], eph);
            const __nv_bfloat16* ep = s_ep + eslot * EP_ELEMS;

            if constexpr (WRITE_LOGITS) {
                if (etid == 0) {
                    tma_store_2d(&out_tmap, r0, 0, ep);
                    tma_store_commit();
                }
            }

            for (int row = ewarp; row < M; row += EP_WARPS) {
                const __nv_bfloat16* ep_row = ep + row * 128;
                int c0 = lane * 4;
                uint2 v4 = *reinterpret_cast<const uint2*>(ep_row + c0);
                const auto* vp = reinterpret_cast<const __nv_bfloat16*>(&v4);
                const float temp = s_temp[row];
                const bool scale_t = (temp != 0.0f) && (temp != 1.0f);
                const bool do_noise = (temp != 0.0f);
                const uint32_t hp = s_hp[row];
                const int32_t fid = s_forced[row];

                float xv[4], gv[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int loc = r0 + c0 + q;
                    int32_t g = vocab_start + loc;
                    xv[q] = (loc < valid_vocab) ? proc_bf16_fast<HAS_FORCED>(vp[q], g, fid, temp, scale_t, soft_cap) : -INFINITY;
                    gv[q] = (do_noise && loc < valid_vocab) ? gumbel_fast(hp, g) : 0.0f;
                }
                float tmax = fmaxf(fmaxf(xv[0], xv[1]), fmaxf(xv[2], xv[3]));
                float l_bsc = -INFINITY, l_bx = -INFINITY;
                int32_t l_bloc = 0x7FFFFFFF;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int loc = r0 + c0 + q;
                    if (loc < valid_vocab) {
                        float sc = xv[q] + gv[q];
                        if (sc > l_bsc) { l_bsc = sc; l_bloc = loc; l_bx = xv[q]; }
                    }
                }
                float wbsc = l_bsc;
                #pragma unroll
                for (int mask = 16; mask >= 1; mask >>= 1) {
                    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, mask));
                    wbsc = fmaxf(wbsc, __shfl_xor_sync(0xffffffffu, wbsc, mask));
                }
                uint32_t win_mask = __ballot_sync(0xffffffffu, l_bsc == wbsc && l_bloc < 0x7FFFFFFF);
                int win_lane = __ffs(win_mask) - 1;
                int32_t wbloc = (win_lane >= 0) ? __shfl_sync(0xffffffffu, l_bloc, win_lane) : 0x7FFFFFFF;
                float wbheld  = (win_lane >= 0) ? __shfl_sync(0xffffffffu, l_bx,   win_lane) : -INFINITY;

                float tsum = 0.0f;
                if (tmax > -INFINITY) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q)
                        if (xv[q] > -INFINITY) tsum += fast_exp2f((xv[q] - tmax) * LOG2E_F);
                    #pragma unroll
                    for (int mask = 16; mask >= 1; mask >>= 1) tsum += __shfl_xor_sync(0xffffffffu, tsum, mask);
                }
                if (lane == 0 && tmax > -INFINITY) {
                    float om = s_max[row], os = s_sum[row];
                    float nm = fmaxf(om, tmax);
                    float ns = (om > -INFINITY ? os * fast_exp2f((om - nm) * LOG2E_F) : 0.0f)
                             + tsum * fast_exp2f((tmax - nm) * LOG2E_F);
                    s_max[row] = nm; s_sum[row] = ns;
                    if (wbsc > s_best_sc[row] || (wbsc == s_best_sc[row] && wbloc < s_best_loc[row])) {
                        s_best_sc[row] = wbsc; s_best_loc[row] = wbloc; s_best_held[row] = wbheld;
                    }
                }
            }
            bar_sync<2, EP_THREADS>();
            if (etid == 0) {
                if constexpr (WRITE_LOGITS) tma_store_wait_read<0>();
                mb_arrive(&mb_ep_empty[eslot]);
            }
        }

        const int plane = M * chunks;
        if (etid < M) {
            int slot = etid * chunks + chunk;
            partials_f32[slot]             = s_max[etid];
            partials_f32[plane + slot]     = s_sum[etid];
            partials_f32[2 * plane + slot] = s_best_sc[etid];
            partials_f32[3 * plane + slot] = s_best_held[etid];
            partials_i32[slot]             = (s_best_loc[etid] < valid_vocab) ? (vocab_start + s_best_loc[etid]) : (vocab_start + 0x7FFFFFFF);
        }
        if (chunk == 0 && etid < pad_m) rank_f32[etid] = 0.0f;
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        s_is_last = (atomicAdd(&done_cnt[0], 1) + 1 == chunks);
    }
    __syncthreads();
    if (!s_is_last) return;
    if (tid == 0) done_cnt[0] = 0;

    const int gwarp = tid >> 5, lane = tid & 31, plane = M * chunks;
    for (int row = gwarp; row < M; row += TOTAL_WARPS) {
        int first = row * chunks;
        float rmax = -INFINITY, rsum = 0.0f, rbest = -INFINITY;
        int32_t best_c = 0x7FFFFFFF;
        for (int c0 = 0; c0 < chunks; c0 += 32) {
            int c = c0 + lane;
            float cm = (c < chunks) ? ld_cg_f32(&partials_f32[first + c]) : -INFINITY;
            float cs = (c < chunks) ? ld_cg_f32(&partials_f32[plane + first + c]) : 0.0f;
            float cb = (c < chunks) ? ld_cg_f32(&partials_f32[2 * plane + first + c]) : -INFINITY;
            float wmax = cm;
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, mask));
            float nmax = fmaxf(rmax, wmax);
            float res = (rmax > -INFINITY) ? (rsum * fast_exp2f((rmax - nmax) * LOG2E_F)) : 0.0f;
            float part = (cm > -INFINITY) ? (cs * fast_exp2f((cm - nmax) * LOG2E_F)) : 0.0f;
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) part += __shfl_xor_sync(0xffffffffu, part, mask);
            rsum = res + part; rmax = nmax;

            float wcb = cb;
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) wcb = fmaxf(wcb, __shfl_xor_sync(0xffffffffu, wcb, mask));
            if (wcb > -INFINITY) {
                int wlane = __ffs(__ballot_sync(0xffffffffu, cb == wcb && c < chunks)) - 1;
                int32_t wc = c0 + wlane;
                if (wcb > rbest || (wcb == rbest && wc < best_c)) { rbest = wcb; best_c = wc; }
            }
        }
        if (lane == 0) {
            int32_t win_id = (best_c < chunks) ? ld_cg_i32(&partials_i32[first + best_c]) : 0;
            float win_held = (best_c < chunks) ? ld_cg_f32(&partials_f32[3 * plane + first + best_c]) : -INFINITY;
            float* sb = summary_local + row * 8;
            sb[0] = rmax; sb[1] = rsum; sb[2] = rbest; sb[3] = static_cast<float>(win_id);
            sb[4] = win_held; sb[5] = 0.0f; sb[6] = 0.0f; sb[7] = 0.0f;
        }
    }
}

static inline CUtensorMap make_tmap_2d(
    const void* ptr, uint64_t rows, uint64_t cols, uint64_t stride_bytes,
    uint32_t box_r, uint32_t box_c, CUtensorMapSwizzle swz, CUtensorMapL2promotion l2p
) {
    CUtensorMap tm{};
    cuuint64_t gdim[2] = {cols, rows};
    cuuint64_t gstr[1] = {stride_bytes};
    cuuint32_t bdim[2] = {box_c, box_r};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = cuTensorMapEncodeTiled(
        &tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr),
        gdim, gstr, bdim, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
        swz, l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return tm;
}

struct WTmapKey {
    uintptr_t ptr;
    uint64_t rows, cols, stride_bytes;
    bool operator==(const WTmapKey& o) const {
        return ptr == o.ptr && rows == o.rows && cols == o.cols && stride_bytes == o.stride_bytes;
    }
};
struct WTmapHash {
    size_t operator()(const WTmapKey& k) const {
        return std::hash<uintptr_t>{}(k.ptr) ^ (k.rows << 1) ^ (k.cols << 17) ^ (k.stride_bytes << 33);
    }
};
static std::unordered_map<WTmapKey, CUtensorMap, WTmapHash> g_w_tmap_cache;

static inline const CUtensorMap& get_w_tmap(const void* ptr, uint64_t rows, uint64_t cols, uint64_t stride_bytes) {
    WTmapKey key{reinterpret_cast<uintptr_t>(ptr), rows, cols, stride_bytes};
    auto it = g_w_tmap_cache.find(key);
    if (it != g_w_tmap_cache.end()) return it->second;
    if (g_w_tmap_cache.size() >= 64) g_w_tmap_cache.clear();
    return g_w_tmap_cache.emplace(key, make_tmap_2d(
        ptr, rows, cols, stride_bytes, 128, 64, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE
    )).first->second;
}

template <typename K> void set_max_smem(K fn, size_t smem) {
    if (smem > 44 * 1024) cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
}

template <int MP, int STAGES, bool WL, bool HF>
void run_p9lm_ws_impl(
    const torch::Tensor& X, const torch::Tensor& W, const torch::Tensor& out,
    const torch::Tensor& map_t, const torch::Tensor& temp, const torch::Tensor& seed,
    const torch::Tensor& pos, const torch::Tensor& forced,
    torch::Tensor& pf32, torch::Tensor& pi32, torch::Tensor& sum_loc,
    torch::Tensor& dc, torch::Tensor& rf32, int vv, int vstart, int pad_m, float sc
) {
    int M = X.size(0), N = W.size(0), K = X.size(1);
    int chunks = (vv + 1023) / 1024;
    const CUtensorMap& wm = get_w_tmap(W.data_ptr(), N, K, (uint64_t)W.stride(0) * 2);
    CUtensorMap xm = make_tmap_2d(
        X.data_ptr(), M, K, (uint64_t)X.stride(0) * 2, MP, 64,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B
    );
    CUtensorMap om{};
    if constexpr (WL) {
        om = make_tmap_2d(
            out.data_ptr(), M, N, (uint64_t)out.stride(0) * 2, MP, 128,
            CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE
        );
    }
    auto int_flag = [](const torch::Tensor& t, uint32_t bit) -> uint32_t {
        if (t.scalar_type() == torch::kInt64) return bit;
        TORCH_CHECK(t.scalar_type() == torch::kInt32, "expected int32 or int64 tensor, got ", t.scalar_type());
        return 0u;
    };
    uint32_t dtype_flags = int_flag(map_t, 1u) | int_flag(pos, 2u) | int_flag(seed, 4u) | int_flag(forced, 8u);
    if (temp.scalar_type() == torch::kFloat32)       dtype_flags |= (0u << 4);
    else if (temp.scalar_type() == torch::kBFloat16) dtype_flags |= (1u << 4);
    else if (temp.scalar_type() == torch::kFloat16)  dtype_flags |= (2u << 4);
    else TORCH_CHECK(false, "unsupported temperature dtype: ", temp.scalar_type());

    constexpr size_t smem = (size_t)(STAGES * (128 * 64 + MP * 64) + 2 * MP * 128) * 2;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    _p9lm_ws_fused_tma_kernel<MP, STAGES, WL, HF><<<dim3(chunks), 640, smem, stream>>>(
        wm, xm, om, map_t.data_ptr(), temp.data_ptr(), seed.data_ptr(), pos.data_ptr(), forced.data_ptr(),
        pf32.data_ptr<float>(), pi32.data_ptr<int32_t>(),
        sum_loc.data_ptr<float>(), dc.data_ptr<int32_t>(), rf32.data_ptr<float>(),
        M, K, vv, vstart, pad_m, sc, dtype_flags
    );
}

void launch_p9lm_ws(
    torch::Tensor X, torch::Tensor W, torch::Tensor out, torch::Tensor map_t, torch::Tensor temp,
    torch::Tensor seed, torch::Tensor pos, torch::Tensor forced, torch::Tensor pf32, torch::Tensor pi32,
    torch::Tensor sum_loc, torch::Tensor dc, torch::Tensor rf32,
    int vv, int vstart, int pad_m, float sc, bool wl, bool hf
) {
    int M = X.size(0);
    #define DISP(MP_, ST_) \
        if (wl) (hf ? run_p9lm_ws_impl<MP_, ST_, true,  true> : run_p9lm_ws_impl<MP_, ST_, true,  false>)(X,W,out,map_t,temp,seed,pos,forced,pf32,pi32,sum_loc,dc,rf32,vv,vstart,pad_m,sc); \
        else    (hf ? run_p9lm_ws_impl<MP_, ST_, false, true> : run_p9lm_ws_impl<MP_, ST_, false, false>)(X,W,out,map_t,temp,seed,pos,forced,pf32,pi32,sum_loc,dc,rf32,vv,vstart,pad_m,sc);
    if (M <= 16)      { DISP(16, 8); }
    else if (M <= 32) { DISP(32, 8); }
    else              { DISP(64, 7); }
    #undef DISP
}

void warmup_smem() {
    auto sm = [](int mp, int st) -> size_t { return (size_t)(st * (128 * 64 + mp * 64) + 2 * mp * 128) * 2; };
    #define REG(MP_, ST_) \
        set_max_smem(_p9lm_ws_fused_tma_kernel<MP_, ST_, true,  false>, sm(MP_, ST_)); \
        set_max_smem(_p9lm_ws_fused_tma_kernel<MP_, ST_, true,  true>,  sm(MP_, ST_)); \
        set_max_smem(_p9lm_ws_fused_tma_kernel<MP_, ST_, false, false>, sm(MP_, ST_)); \
        set_max_smem(_p9lm_ws_fused_tma_kernel<MP_, ST_, false, true>,  sm(MP_, ST_));
    REG(16, 8); REG(32, 8); REG(64, 7);
    #undef REG
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_p9lm_ws", &launch_p9lm_ws);
    m.def("warmup_smem", &warmup_smem);
}
"""


def get_cuda_ext(*, allow_compile: bool = True):
    """Load (or compile once with multi-worker file lock) the SM90a fused lm_head CUDA extension."""
    global _CUDA_EXT, _CUDA_EXT_FAILED
    if _CUDA_EXT is not None:
        return _CUDA_EXT
    if _CUDA_EXT_FAILED or not allow_compile or torch.cuda.is_current_stream_capturing():
        return None
    if env_flag("HALO_P9LM_DISABLE_CUDA_EXT") or not is_sm90_plus():
        _CUDA_EXT_FAILED = True
        return None
    prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    try:
        build_dir = Path(os.environ.get("HALO_P9LM_CUDA_BUILD_DIR", "/tmp/halo_p9lm_v6c_ext"))
        build_dir.mkdir(parents=True, exist_ok=True)
        with open(build_dir / ".build.lock", "w") as lf:
            if fcntl is not None:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                _CUDA_EXT = cpp_ext.load_inline(
                    name="halo_p9lm_v6c_ext",
                    cpp_sources="",
                    cuda_sources=_P9LM_WS_CUDA_SRC,
                    build_directory=str(build_dir),
                    extra_cuda_cflags=["-O3", "--use_fast_math"],
                    extra_ldflags=["-lcuda"],
                    verbose=False,
                )
                _CUDA_EXT.warmup_smem()
            finally:
                if fcntl is not None:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        return _CUDA_EXT
    except Exception:
        _CUDA_EXT_FAILED = True
        return None
    finally:
        if prev_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch


def warmup_cuda_ext() -> bool:
    """Eagerly compile/load the SM90a fused lm_head extension and configure SMEM before CG capture."""
    return get_cuda_ext(allow_compile=True) is not None


def _get_dummy_out(device: torch.device) -> torch.Tensor:
    idx = device.index or 0
    if (buf := _DUMMY_OUT.get(idx)) is None:
        buf = _DUMMY_OUT[idx] = torch.empty((1, 8), dtype=torch.bfloat16, device=device)
    return buf


@triton.jit
def _p9lm_tma_kernel(
    x_desc, w_desc, out_ptr, M, N, K, stride_om,
    BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr, STAGES: tl.constexpr,
    SWAP: tl.constexpr, TILES_PER_CTA: tl.constexpr, EVICT_LAST_OUT: tl.constexpr, PDL_EARLY: tl.constexpr,
):  # fmt: skip
    gdc_launch(PDL_EARLY)
    pid = tl.program_id(0)
    offs_m = tl.arange(0, MP)
    m_ok = offs_m < M
    offs_m64 = offs_m.to(tl.int64)
    offs_r = tl.arange(0, BN)

    for t in range(0, TILES_PER_CTA):
        r0 = (pid * TILES_PER_CTA + t) * BN
        r_ok = r0 + offs_r < N
        r0_64 = r0.to(tl.int64)
        if SWAP:
            acc = tl.zeros([BN, MP], dtype=tl.float32)
            for k0 in tl.range(0, K, BK, num_stages=STAGES):
                acc = tl.dot(w_desc.load([r0, k0]), tl.trans(x_desc.load([0, k0])), acc)
            o_ptrs = out_ptr + offs_m64[None, :] * stride_om + (r0_64 + offs_r)[:, None]
            mask = r_ok[:, None] & m_ok[None, :]
        else:
            acc = tl.zeros([MP, BN], dtype=tl.float32)
            for k0 in tl.range(0, K, BK, num_stages=STAGES):
                acc = tl.dot(x_desc.load([0, k0]), tl.trans(w_desc.load([r0, k0])), acc)
            o_ptrs = out_ptr + offs_m64[:, None] * stride_om + (r0_64 + offs_r)[None, :]
            mask = m_ok[:, None] & r_ok[None, :]
        if EVICT_LAST_OUT:
            tl.store(o_ptrs, acc.to(tl.bfloat16), mask=mask, eviction_policy="evict_last")
        else:
            tl.store(o_ptrs, acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _p9v_tp_sweep_pdl_kernel(
    logits_ptr, map_ptr, temp_ptr, seed_ptr, pos_ptr, forced_ptr,
    partials_f32_ptr, partials_i32_ptr, rank_f32_ptr,
    valid_vocab, vocab_start, s_row, pad_m,
    SOFT_CAP: tl.constexpr, HAS_FORCED: tl.constexpr, USE_PTX_TANH: tl.constexpr,
    CH: tl.constexpr, WAIT_PDL: tl.constexpr, LAUNCH_PDL: tl.constexpr, PRE_GUMBEL: tl.constexpr,
):  # fmt: skip
    row, chunk = tl.program_id(0), tl.program_id(1)
    rows, chunks = tl.num_programs(0), tl.num_programs(1)

    request = tl.load(map_ptr + row).to(tl.int64)
    pos = tl.load(pos_ptr + row)
    temp = tl.load(temp_ptr + request).to(tl.float32)
    h_prefix = murmur3_prefix(tl.load(seed_ptr + request), pos)
    forced_id = tl.load(forced_ptr + row) if HAS_FORCED else -1

    first_local = chunk * CH
    first_global = vocab_start + first_local
    has_f = ((forced_id >= first_global) & (forced_id < first_global + CH)) if HAS_FORCED else False
    scale_t = (temp != 0.0) & (temp != 1.0)
    do_noise = temp != 0.0
    local_offs = first_local + tl.arange(0, CH)
    g_offs = vocab_start + local_offs
    base = logits_ptr + row.to(tl.int64) * s_row

    if PRE_GUMBEL:
        if do_noise:
            pre_noise = gumbel_noise_from_prefix(h_prefix, g_offs)
        else:
            pre_noise = tl.zeros([CH], dtype=tl.float32)
    gdc_wait(WAIT_PDL)

    in_bounds = first_local + CH <= valid_vocab
    live = local_offs < valid_vocab
    if in_bounds:
        raw = tl.load(base + local_offs)
    else:
        raw = tl.load(base + local_offs, mask=live, other=0.0)
    x = _proc(raw, g_offs, forced_id, has_f, temp, scale_t, SOFT_CAP, HAS_FORCED, USE_PTX_TANH, True)
    if not in_bounds:
        x = tl.where(live, x, -float("inf"))
    top = tl.max(x, axis=0)
    shift = tl.where(top == -float("inf"), 0.0, top)
    total = tl.sum(tl.exp2((x - shift) * LOG2E), axis=0)
    if PRE_GUMBEL:
        score = x + pre_noise
    elif do_noise:
        score = x + gumbel_noise_from_prefix(h_prefix, g_offs)
    else:
        score = x
    if not in_bounds:
        score = tl.where(live, score, -float("inf"))

    bits = tl.where(score == 0.0, 0.0, score).to(tl.uint32, bitcast=True)
    ordered = bits ^ tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)
    win_p = tl.max((ordered.to(tl.uint64) << 32) | (0x7FFFFFFF - local_offs).to(tl.uint32).to(tl.uint64), axis=0)
    win_ord = (win_p >> 32).to(tl.uint32)
    best = (win_ord ^ tl.where((win_ord & 0x80000000) != 0, 0x80000000, 0xFFFFFFFF).to(tl.uint32)).to(
        tl.float32, bitcast=True
    )
    best_local = 0x7FFFFFFF - (win_p & 0xFFFFFFFF).to(tl.int32)
    best_global = vocab_start + best_local
    if best_local < valid_vocab:
        held = _proc(
            tl.load(base + best_local), best_global, forced_id, True, temp, scale_t,
            SOFT_CAP, HAS_FORCED, USE_PTX_TANH, True,
        )  # fmt: skip
    else:
        held = -float("inf")

    plane, slot = rows * chunks, row * chunks + chunk
    tl.store(partials_f32_ptr + slot, top)
    tl.store(partials_f32_ptr + plane + slot, total)
    tl.store(partials_f32_ptr + 2 * plane + slot, best)
    tl.store(partials_f32_ptr + 3 * plane + slot, held)
    tl.store(partials_i32_ptr + slot, best_global)

    if chunk == 0:
        tl.store(rank_f32_ptr + row, 0.0)
        if row == 0:
            for tail in range(rows, pad_m):
                tl.store(rank_f32_ptr + tail, 0.0)
    gdc_launch(LAUNCH_PDL)


def _plan_lm(m: int, k: int) -> tuple[int, int, int, int, int, bool]:
    """Return (BN, BK, MP, STAGES, TILES_PER_CTA, SWAP) for Triton lm_head fallback."""
    if m <= 32:
        return 128, 64, (16 if m <= 16 else 32), 5, 4, True
    if m <= 48 and k % 128 == 0:
        return 128, 128, 64, 4, 2, False
    return 128, 64, 64, 3, 4, False


def can_use_p9lm(x: torch.Tensor, w: torch.Tensor, bk: int) -> bool:
    return (
        not INTERPRETED.value
        and HAS_HOST_TD
        and tma_2d_aligned(x, bk)
        and tma_2d_aligned(w, bk)
        and x.shape[1] == w.shape[1]
        and 1 <= x.shape[0] <= 64
    )


def can_use_p9lm_ws(
    x: torch.Tensor,
    w: torch.Tensor,
    valid_vocab: int,
    chunk: int,
    ws: p9v_tp_fused.TPWorkspace,
    *,
    out: Optional[torch.Tensor] = None,
    write_logits: bool = True,
) -> bool:
    if not (
        not INTERPRETED.value
        and is_sm90_plus(x.device.index or 0)
        and tma_2d_aligned(x, 64)
        and tma_2d_aligned(w, 64)
        and x.shape[1] == w.shape[1]
        and 1 <= x.shape[0] <= 64
        and 1 <= valid_vocab <= w.shape[0]
        and w.shape[0] % 8 == 0
        and chunk == 1024
        and triton.cdiv(valid_vocab, 1024) <= ws.max_chunks
    ):
        return False
    if write_logits and out is not None:
        return (
            out.is_cuda
            and out.dtype == torch.bfloat16
            and out.dim() == 2
            and out.stride(1) == 1
            and out.data_ptr() % 16 == 0
            and out.stride(0) % 8 == 0
            and out.shape[0] >= x.shape[0]
            and out.shape[1] >= w.shape[0]
        )
    return True


def run_lm_head(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    evict_last_out: bool = True,
    pdl_early: bool = False,
) -> torch.Tensor:
    if x.stride(1) != 1:
        x = x.contiguous()
    m, k = x.shape
    n = w.shape[0]
    bn, bk, mp, stages, tpc, swap = _plan_lm(m, k)
    if not can_use_p9lm(x, w, bk):
        res = F.linear(x, w)
        if out is not None:
            out.copy_(res)
            return out
        return res
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _p9lm_tma_kernel[(triton.cdiv(n, bn * tpc),)](
        TensorDescriptor.from_tensor(x, block_shape=[mp, bk]),
        get_tma_desc(w, (bn, bk), max_entries=256),
        out, m, n, k, out.stride(0),
        BN=bn, BK=bk, MP=mp, STAGES=stages, SWAP=swap, TILES_PER_CTA=tpc,
        EVICT_LAST_OUT=evict_last_out, PDL_EARLY=pdl_early, num_warps=4, num_stages=stages,
    )  # fmt: skip
    return out


def run_lm_head_and_tp_phase1(
    x: torch.Tensor,
    w: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    ws: p9v_tp_fused.TPWorkspace,
    *,
    out: Optional[torch.Tensor] = None,
    vocab_start: int = 0,
    valid_vocab: Optional[int] = None,
    forced_ids: Optional[torch.Tensor] = None,
    soft_cap: float = 30.0,
    use_ptx_tanh: bool = True,
    chunk: int = 2048,
    warps: int = 4,
    pre_gumbel: bool = True,
    write_logits: bool = True,
) -> tuple[Optional[torch.Tensor], torch.Tensor, tuple]:
    """Run 1-launch SM90a warp-specialized fused lm_head + Phase 1 (or Triton Early-PDL fallback)."""
    if x.stride(1) != 1:
        x = x.contiguous()
    rows, k = x.shape
    v_valid = w.shape[0] if valid_vocab is None else valid_vocab
    key = (rows, v_valid, chunk)
    if (lay := p9v_tp_fused._TP_LAYOUTS.get(key)) is None:
        lay = p9v_tp_fused._TP_LAYOUTS[key] = p9v_tp_fused._tp_layout(rows, v_valid, chunk)
    grid, grid1, chunks, pb, pad_m, _, _, _ = lay

    if (
        use_ptx_tanh
        and can_use_p9lm_ws(x, w, v_valid, chunk, ws, out=out, write_logits=write_logits)
        and (ext := get_cuda_ext(allow_compile=True)) is not None
    ):
        if write_logits:
            local_logits = torch.empty((rows, w.shape[0]), dtype=torch.bfloat16, device=x.device) if out is None else out  # fmt: skip
            out_arg = local_logits
        else:
            local_logits, out_arg = None, _get_dummy_out(x.device)
        if idx_mapping.stride(0) != 1:
            idx_mapping = idx_mapping.contiguous()
        if temperature.stride(0) != 1:
            temperature = temperature.contiguous()
        if seed.stride(0) != 1:
            seed = seed.contiguous()
        if pos.stride(0) != 1:
            pos = pos.contiguous()
        f_arg = forced_ids if forced_ids is not None else ws.dummy_forced
        if f_arg.stride(0) != 1:
            f_arg = f_arg.contiguous()
        ext.launch_p9lm_ws(
            x, w, out_arg, idx_mapping, temperature, seed, pos, f_arg,
            ws.partials_f32, ws.partials_i32, ws.summary_local, ws.done_counter, ws.rank_f32,
            int(v_valid), int(vocab_start), int(pad_m), float(soft_cap), bool(write_logits), forced_ids is not None,
        )  # fmt: skip
        return local_logits, ws.summary_local[:rows], lay

    use_pdl = can_use_p9lm(x, w, _plan_lm(rows, k)[1]) and ws.pdl_ready
    local_logits = run_lm_head(x, w, out=out, evict_last_out=True, pdl_early=use_pdl)
    _p9v_tp_sweep_pdl_kernel.run(
        local_logits, idx_mapping, temperature, seed, pos,
        forced_ids if forced_ids is not None else ws.dummy_forced,
        ws.partials_f32, ws.partials_i32, ws.rank_f32,
        v_valid, vocab_start, local_logits.stride(0), pad_m,
        SOFT_CAP=soft_cap, HAS_FORCED=forced_ids is not None, USE_PTX_TANH=use_ptx_tanh,
        CH=chunk, WAIT_PDL=use_pdl, LAUNCH_PDL=ws.pdl_ready, PRE_GUMBEL=pre_gumbel and use_pdl,
        num_warps=warps, grid=grid, warmup=False, **(PDL_KWARGS if use_pdl else NO_KWARGS),
    )  # fmt: skip
    p9v_tp_fused._p9v_tp_local_reduce_kernel.run(
        ws.partials_f32, ws.partials_i32, ws.summary_local, chunks,
        PB=pb, PDL=ws.pdl_ready, num_warps=1, grid=grid1, warmup=False,
        **(PDL_KWARGS if ws.pdl_ready else NO_KWARGS),
    )  # fmt: skip
    return local_logits, ws.summary_local[:rows], lay
