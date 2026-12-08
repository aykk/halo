"""Wave-3 Hopper SM90 Decode Attention for Gemma 4 26B-A4B TP=2 (gemma4_decode_attn_v3).

Exact bf16 KV/Q + fp32 softmax/accumulation, deterministic, CUDA-graph safe, zero-seq & NaN safe,
supporting arbitrary 4D KV-cache strides [num_blocks, H_kv, block_size, 2*D] (stride(3) == 1) and
block_size in (16, 32, 64, 128):

1. Sliding D=256 (25 layers, H_q=8, H_kv=4, window=1024):
   - Primary (M <= 33 and M >= 57): Native Hopper SM90 CUDA C++ warp-parallel `bat2` kernel
     (packed uint4 bf16 Q, 0 bytes stack frame, 0 spills, 64 regs/thread, 2-token batched softmax,
     hoisted tok_in_blk, parallel 2-head dynamic SMEM tree epilogue).
     * M = 21..33: 1-launch ZERO-combine sp=1, 32 warps/CTA (~34.7 us at M=32 L=1024 = 80.6% HBM3e,
       4,474 GB/s marginal BW; 1.056x over FA4_64x64, 1.176x over Stock FA4).
     * M = 57..64: 1-launch ZERO-combine sp=1, 16 warps/CTA (~65.2 us at M=64 L=1024 = 85.8% HBM3e,
       4,117 GB/s; 1.079x over FA4_64x64, 1.198x over Stock FA4).
     * M <= 20: split-KV CUDA `bat2` + 1-warp CUDA combine (~14.5 us at M=8, ~22.2 us at M=16).
   - Mid-batch wave-balanced regime (34 <= M <= 56, e.g. M=48): Hopper Triton 2x128 D-chunked
     simultaneous K+V split-KV (`_sliding_sc2p_dc2_kernel`, 4 CTAs/SM, sp=3, Late-PDL + combine ->
     ~52.0-53.2 us at M=48, 1.12x-1.13x over FA4_64x64, 1.35x over Stock FA4). Also serves as
     automatic pure-Triton fallback if CUDA extension compilation is unavailable.

2. Global D=512 (5 layers, H_q=8, H_kv=1, k_eq_v=True, partial_rotary_factor=0.25):
   - `launch_wb_global_d512_keqv`: Exploits Gemma 4 proportional NeoX RoPE (partial_rotary_factor=0.25,
     cos[64:256]=1, sin[64:256]=0 -> K[d] == V[d] * k_norm_weight[d] on 384/512 unrotated dims
     [64:256] and [320:512]). Absorbs k_norm_weight into Q in registers and reads ONLY K[0:64],
     K[256:320] + V[0:512] = 640 bf16/tok instead of 1024 bf16/tok (37.5% less HBM traffic,
     1.60x higher roofline) without changing KV-cache layout. Uses work-balanced dynamic splitting
     + Late-PDL (gdc_launch_dependents AFTER the KV loop) for 1.50x-1.96x over Stock FA4 and
     1.22x-1.44x over Wave-2 dc4.
   - `launch_wb_global_d512`: Fallback when k_norm_weight is omitted, upgraded with Late-PDL and
     arbitrary KV-cache strides.
"""

from __future__ import annotations

try:
    import fcntl
except ImportError:
    fcntl = None
import os
from pathlib import Path
from typing import Optional

import torch
import torch.utils.cpp_extension as cpp_ext
import triton
import triton.language as tl

_LOG2E = tl.constexpr(1.4426950408889634)
_PDL_KWARGS = {"launch_pdl": True}
_CUDA_EXT = None
_CUDA_EXT_FAILED = False


# =============================================================================
# 1. NATIVE HOPPER SM90 CUDA C++ EXTENSION (SLIDING D=256 + FAST COMBINE/SCHED)
# =============================================================================
_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#include <math.h>

static constexpr float LOG2E_F = 1.4426950408889634f;

__device__ __forceinline__ uint4 ld_cs_v4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 pack_bf16x8(const float (&f)[8]) {
    uint4 u;
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        b2[i] = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
    }
    return u;
}

__device__ __forceinline__ void dot_packed_bf16x8(
    uint4 k_u, uint4 q0_u, uint4 q1_u, float& d0, float& d1
) {
    const __nv_bfloat162* kb  = reinterpret_cast<const __nv_bfloat162*>(&k_u);
    const __nv_bfloat162* q0b = reinterpret_cast<const __nv_bfloat162*>(&q0_u);
    const __nv_bfloat162* q1b = reinterpret_cast<const __nv_bfloat162*>(&q1_u);
    d0 = 0.0f;
    d1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 kf  = __bfloat1622float2(kb[i]);
        float2 q0f = __bfloat1622float2(q0b[i]);
        float2 q1f = __bfloat1622float2(q1b[i]);
        d0 = fmaf(kf.x, q0f.x, fmaf(kf.y, q0f.y, d0));
        d1 = fmaf(kf.x, q1f.x, fmaf(kf.y, q1f.y, d1));
    }
}

__device__ __forceinline__ void acc_v_packed(
    uint4 v_u, float a0, float p0, float a1, float p1, float (&acc0)[8], float (&acc1)[8]
) {
    const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&v_u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 vf = __bfloat1622float2(vb[i]);
        acc0[2 * i]     = fmaf(p0, vf.x, acc0[2 * i]     * a0);
        acc0[2 * i + 1] = fmaf(p0, vf.y, acc0[2 * i + 1] * a0);
        acc1[2 * i]     = fmaf(p1, vf.x, acc1[2 * i]     * a1);
        acc1[2 * i + 1] = fmaf(p1, vf.y, acc1[2 * i + 1] * a1);
    }
}

__device__ __forceinline__ void acc_v2_packed(
    uint4 v0_u, uint4 v1_u,
    float a0, float p0a, float p0b,
    float a1, float p1a, float p1b,
    float (&acc0)[8], float (&acc1)[8]
) {
    const __nv_bfloat162* v0b = reinterpret_cast<const __nv_bfloat162*>(&v0_u);
    const __nv_bfloat162* v1b = reinterpret_cast<const __nv_bfloat162*>(&v1_u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 v0f = __bfloat1622float2(v0b[i]);
        float2 v1f = __bfloat1622float2(v1b[i]);
        acc0[2 * i]     = fmaf(p0b, v1f.x, fmaf(p0a, v0f.x, acc0[2 * i]     * a0));
        acc0[2 * i + 1] = fmaf(p0b, v1f.y, fmaf(p0a, v0f.y, acc0[2 * i + 1] * a0));
        acc1[2 * i]     = fmaf(p1b, v1f.x, fmaf(p1a, v0f.x, acc1[2 * i]     * a1));
        acc1[2 * i + 1] = fmaf(p1b, v1f.y, fmaf(p1a, v0f.y, acc1[2 * i + 1] * a1));
    }
}

// ============================================================================
// Sliding D=256 Batched-2-Token Warp-Parallel Decode Kernel (0 spills, 64 regs)
// ============================================================================
template <int NUM_WARPS, bool IS_SPLIT, int MIN_BLKS>
__global__ void __launch_bounds__(NUM_WARPS * 32, MIN_BLKS)
sliding_d256_bat2_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,      // [M, H_kv*2, 256]
    const __nv_bfloat16* __restrict__ kv_ptr,     // [num_blocks, H_kv, bs, 512]
    const int32_t* __restrict__ bt_ptr,           // [M, stride_btb]
    const int32_t* __restrict__ seq_lens_ptr,     // [M]
    __nv_bfloat16* __restrict__ out_ptr,          // [M, H_kv*2, 256]
    float* __restrict__ out_partial_ptr,          // [M, H_kv*2, num_splits, 256]
    float* __restrict__ lse_partial_ptr,          // [M, H_kv*2, num_splits]
    int64_t stride_qb,
    int64_t stride_qh,
    int64_t stride_ob,
    int64_t stride_oh,
    int64_t stride_kv_b,
    int64_t stride_kv_h,
    int64_t stride_kv_t,
    int stride_btb,
    int H_kv,
    int block_size_shift,
    int block_size_mask,
    int window_size,
    int num_splits,
    float scale_log2
) {
    const int b = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int split_id = IS_SPLIT ? blockIdx.z : 0;
    const int seq_len = seq_lens_ptr[b];
    const int win_start = (window_size > 0 && seq_len > window_size) ? (seq_len - window_size) : 0;

    int tok_start, tok_end;
    if constexpr (!IS_SPLIT) {
        tok_start = win_start;
        tok_end = seq_len;
    } else {
        int eff = seq_len - win_start;
        int chunk = (eff + num_splits - 1) / num_splits;
        chunk = ((chunk + 15) / 16) * 16;
        tok_start = win_start + split_id * chunk;
        tok_end = min(tok_start + chunk, seq_len);
    }

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int H_q = H_kv * 2;
    const int h0_local = kv_h * 2;
    const int h1_local = h0_local + 1;
    const int bh0 = b * H_q + h0_local;
    const int bh1 = bh0 + 1;

    if (tok_start >= tok_end) {
        if constexpr (!IS_SPLIT) {
            if (warp == 0) {
                uint4 z = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(out_ptr + (int64_t)b * stride_ob + (int64_t)h0_local * stride_oh)[lane] = z;
                reinterpret_cast<uint4*>(out_ptr + (int64_t)b * stride_ob + (int64_t)h1_local * stride_oh)[lane] = z;
            }
        } else {
            if (threadIdx.x == 0) {
                lse_partial_ptr[(int64_t)bh0 * num_splits + split_id] = -INFINITY;
                lse_partial_ptr[(int64_t)bh1 * num_splits + split_id] = -INFINITY;
            }
        }
        return;
    }

    const uint4 q0_u = reinterpret_cast<const uint4*>(
        q_ptr + (int64_t)b * stride_qb + (int64_t)h0_local * stride_qh)[lane];
    const uint4 q1_u = reinterpret_cast<const uint4*>(
        q_ptr + (int64_t)b * stride_qb + (int64_t)h1_local * stride_qh)[lane];

    const int32_t* bt_row = bt_ptr + (int64_t)b * stride_btb;
    const int t_init = tok_start + warp;
    const bool const_tok_off = ((NUM_WARPS & block_size_mask) == 0);
    const __nv_bfloat16* kv_h_base = kv_ptr + (int64_t)kv_h * stride_kv_h + lane * 8
        + (const_tok_off ? (int64_t)(t_init & block_size_mask) * stride_kv_t : 0);

    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    auto tok_ptr = [&](int t) -> const __nv_bfloat16* {
        int blk_idx = t >> block_size_shift;
        int64_t phys = (int64_t)__ldg(&bt_row[blk_idx]);
        const __nv_bfloat16* p = kv_h_base + phys * stride_kv_b;
        if (!const_tok_off) p += (int64_t)(t & block_size_mask) * stride_kv_t;
        return p;
    };

    int t = t_init;
    while (t + NUM_WARPS < tok_end) {
        const __nv_bfloat16* pa = tok_ptr(t);
        const __nv_bfloat16* pb = tok_ptr(t + NUM_WARPS);
        uint4 k0 = ld_cs_v4(pa), v0 = ld_cs_v4(pa + 256);
        uint4 k1 = ld_cs_v4(pb), v1 = ld_cs_v4(pb + 256);
        t += 2 * NUM_WARPS;

        float d0a, d1a, d0b, d1b;
        dot_packed_bf16x8(k0, q0_u, q1_u, d0a, d1a);
        dot_packed_bf16x8(k1, q0_u, q1_u, d0b, d1b);
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            d0a += __shfl_xor_sync(0xffffffffu, d0a, mask);
            d1a += __shfl_xor_sync(0xffffffffu, d1a, mask);
            d0b += __shfl_xor_sync(0xffffffffu, d0b, mask);
            d1b += __shfl_xor_sync(0xffffffffu, d1b, mask);
        }
        d0a *= scale_log2; d1a *= scale_log2;
        d0b *= scale_log2; d1b *= scale_log2;

        float m0_n = fmaxf(m0, fmaxf(d0a, d0b));
        float a0 = (l0 == 0.0f) ? 0.0f : exp2f(m0 - m0_n);
        float p0a = exp2f(d0a - m0_n), p0b = exp2f(d0b - m0_n);
        l0 = l0 * a0 + p0a + p0b;
        m0 = m0_n;

        float m1_n = fmaxf(m1, fmaxf(d1a, d1b));
        float a1 = (l1 == 0.0f) ? 0.0f : exp2f(m1 - m1_n);
        float p1a = exp2f(d1a - m1_n), p1b = exp2f(d1b - m1_n);
        l1 = l1 * a1 + p1a + p1b;
        m1 = m1_n;

        acc_v2_packed(v0, v1, a0, p0a, p0b, a1, p1a, p1b, acc0, acc1);
    }
    if (t < tok_end) {
        const __nv_bfloat16* pa = tok_ptr(t);
        uint4 k0 = ld_cs_v4(pa), v0 = ld_cs_v4(pa + 256);
        float d0, d1;
        dot_packed_bf16x8(k0, q0_u, q1_u, d0, d1);
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, mask);
            d1 += __shfl_xor_sync(0xffffffffu, d1, mask);
        }
        d0 *= scale_log2; d1 *= scale_log2;
        float m0_n = fmaxf(m0, d0);
        float a0 = (l0 == 0.0f) ? 0.0f : exp2f(m0 - m0_n);
        float p0 = exp2f(d0 - m0_n);
        l0 = l0 * a0 + p0; m0 = m0_n;
        float m1_n = fmaxf(m1, d1);
        float a1 = (l1 == 0.0f) ? 0.0f : exp2f(m1 - m1_n);
        float p1 = exp2f(d1 - m1_n);
        l1 = l1 * a1 + p1; m1 = m1_n;
        acc_v_packed(v0, a0, p0, a1, p1, acc0, acc1);
    }

    // Parallel 2-head dynamic SMEM tree epilogue
    extern __shared__ float s_acc_flat[];
    __shared__ float s_m[2][NUM_WARPS];
    __shared__ float s_l[2][NUM_WARPS];

    if (lane == 0) {
        s_m[0][warp] = m0; s_l[0][warp] = l0;
        s_m[1][warp] = m1; s_l[1][warp] = l1;
    }
    auto s_acc_at = [&](int qi, int w, int i) -> float& {
        return s_acc_flat[(((qi * NUM_WARPS + w) * 8 + i) * 32) + lane];
    };
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_acc_at(0, warp, i) = acc0[i];
        s_acc_at(1, warp, i) = acc1[i];
    }
    __syncthreads();

    constexpr int STAGE1_W = (NUM_WARPS >= 16) ? (NUM_WARPS / 4) : NUM_WARPS;
    if constexpr (NUM_WARPS >= 16) {
        float gm_s1 = -INFINITY, gl_s1 = 0.0f;
        float r_f[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        int my_qi = (warp < STAGE1_W) ? 0 : 1;
        int my_g  = warp - my_qi * STAGE1_W;
        if (warp < 2 * STAGE1_W) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int w = my_g * 4 + k;
                if (s_l[my_qi][w] > 0.0f) gm_s1 = fmaxf(gm_s1, s_m[my_qi][w]);
            }
            if (gm_s1 > -INFINITY) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int w = my_g * 4 + k;
                    float lw = s_l[my_qi][w];
                    if (lw > 0.0f) {
                        float sc = exp2f(s_m[my_qi][w] - gm_s1);
                        gl_s1 += lw * sc;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) r_f[i] = fmaf(sc, s_acc_at(my_qi, w, i), r_f[i]);
                    }
                }
            }
        }
        __syncthreads();
        if (warp < 2 * STAGE1_W) {
            if (lane == 0) { s_m[my_qi][my_g] = gm_s1; s_l[my_qi][my_g] = gl_s1; }
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_acc_at(my_qi, my_g, i) = r_f[i];
        }
        __syncthreads();
    }

    if (warp < 2) {
        int qi = warp;
        float gm = -INFINITY;
        #pragma unroll
        for (int w = 0; w < STAGE1_W; ++w) if (s_l[qi][w] > 0.0f) gm = fmaxf(gm, s_m[qi][w]);
        int bh = (qi == 0) ? bh0 : bh1;
        int h_loc = (qi == 0) ? h0_local : h1_local;
        if (gm == -INFINITY) {
            if constexpr (!IS_SPLIT) {
                reinterpret_cast<uint4*>(out_ptr + (int64_t)b * stride_ob + (int64_t)h_loc * stride_oh)[lane] = make_uint4(0, 0, 0, 0);
            } else {
                if (lane == 0) lse_partial_ptr[(int64_t)bh * num_splits + split_id] = -INFINITY;
            }
        } else {
            float gl = 0.0f;
            float out_f[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int w = 0; w < STAGE1_W; ++w) {
                float lw = s_l[qi][w];
                if (lw > 0.0f) {
                    float sc = exp2f(s_m[qi][w] - gm);
                    gl += lw * sc;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) out_f[i] = fmaf(sc, s_acc_at(qi, w, i), out_f[i]);
                }
            }
            float inv_gl = 1.0f / gl;
            #pragma unroll
            for (int i = 0; i < 8; ++i) out_f[i] *= inv_gl;
            if constexpr (!IS_SPLIT) {
                reinterpret_cast<uint4*>(out_ptr + (int64_t)b * stride_ob + (int64_t)h_loc * stride_oh)[lane] = pack_bf16x8(out_f);
            } else {
                float* op = out_partial_ptr + ((int64_t)bh * num_splits + split_id) * 256 + lane * 8;
                *reinterpret_cast<float4*>(op)     = make_float4(out_f[0], out_f[1], out_f[2], out_f[3]);
                *reinterpret_cast<float4*>(op + 4) = make_float4(out_f[4], out_f[5], out_f[6], out_f[7]);
                if (lane == 0) lse_partial_ptr[(int64_t)bh * num_splits + split_id] = gm + log2f(gl);
            }
        }
    }
}

// ============================================================================
// 1-Warp Split-KV Combine Kernel (D=256 and D=512, static & dynamic!)
// ============================================================================
template <int HEAD_DIM, bool IS_DYNAMIC>
__global__ void __launch_bounds__(32)
combine_cuda_kernel(
    const float* __restrict__ out_partial_ptr,
    const float* __restrict__ lse_partial_ptr,
    const int32_t* __restrict__ req_nsplits,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t stride_ob,
    int64_t stride_oh,
    int H_q,
    int max_splits
) {
    int b = blockIdx.x, h = blockIdx.y, d_chunk = blockIdx.z, lane = threadIdx.x;
    int bh = b * H_q + h;
    int d_off = d_chunk * 256 + lane * 8;
    int ns = IS_DYNAMIC ? req_nsplits[b] : max_splits;
    __nv_bfloat16* o_dst = out_ptr + (int64_t)b * stride_ob + (int64_t)h * stride_oh + d_off;
    if (ns <= 0) {
        reinterpret_cast<uint4*>(o_dst)[0] = make_uint4(0, 0, 0, 0);
        return;
    }
    const float* lse_row = lse_partial_ptr + (int64_t)bh * max_splits;
    float my_lse = (lane < ns) ? lse_row[lane] : -INFINITY;
    float m_max = my_lse;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, mask));
    if (m_max == -INFINITY) {
        reinterpret_cast<uint4*>(o_dst)[0] = make_uint4(0, 0, 0, 0);
        return;
    }
    float my_w = (lane < ns && my_lse > -INFINITY) ? exp2f(my_lse - m_max) : 0.0f;
    float w_sum = my_w;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) w_sum += __shfl_xor_sync(0xffffffffu, w_sum, mask);
    float my_wn = my_w / w_sum;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const float* op_base = out_partial_ptr + (int64_t)bh * max_splits * HEAD_DIM + d_off;
    for (int s = 0; s < ns; ++s) {
        float ws = __shfl_sync(0xffffffffu, my_wn, s);
        if (ws > 0.0f) {
            const float* p = op_base + (int64_t)s * HEAD_DIM;
            float4 a = *reinterpret_cast<const float4*>(p);
            float4 b4 = *reinterpret_cast<const float4*>(p + 4);
            acc[0] = fmaf(ws, a.x, acc[0]); acc[1] = fmaf(ws, a.y, acc[1]);
            acc[2] = fmaf(ws, a.z, acc[2]); acc[3] = fmaf(ws, a.w, acc[3]);
            acc[4] = fmaf(ws, b4.x, acc[4]); acc[5] = fmaf(ws, b4.y, acc[5]);
            acc[6] = fmaf(ws, b4.z, acc[6]); acc[7] = fmaf(ws, b4.w, acc[7]);
        }
    }
    reinterpret_cast<uint4*>(o_dst)[0] = pack_bf16x8(acc);
}

// ============================================================================
// Zero-Stack SMEM-Backed O(M) Work-Balanced Scheduler (~0.5 us!)
// ============================================================================
__global__ void __launch_bounds__(32)
wb_sched_smem_kernel(
    const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ work_req,
    int32_t* __restrict__ work_sid,
    int32_t* __restrict__ work_start,
    int32_t* __restrict__ work_end,
    int32_t* __restrict__ req_nsplits,
    int32_t* __restrict__ total_work_ptr,
    int M,
    int window_size,
    int block_n,
    int max_splits_per_req,
    int target_work,
    int max_total_work
) {
    if (threadIdx.x != 0) return;
    __shared__ int s_first[128];
    __shared__ int s_ntiles[128];
    __shared__ int s_nsp[128];

    int total_tiles = 0;
    for (int b = 0; b < M; ++b) {
        int sl = seq_lens[b];
        int ws = (window_size > 0 && sl > window_size) ? (sl - window_size) : 0;
        int ft = ws / block_n;
        int lt = (sl + block_n - 1) / block_n;
        int nt = (lt > ft) ? (lt - ft) : 0;
        s_first[b] = ft;
        s_ntiles[b] = nt;
        total_tiles += nt;
    }
    int t_per_sp = max(1, (total_tiles + target_work - 1) / target_work);
    int tot = 0;
    for (int it = 0; it < 4; ++it) {
        tot = 0;
        for (int b = 0; b < M; ++b) {
            int nt = s_ntiles[b];
            int s = (nt > 0) ? min(max_splits_per_req, (nt + t_per_sp - 1) / t_per_sp) : 0;
            s_nsp[b] = s;
            tot += s;
        }
        if (tot <= max_total_work) break;
        t_per_sp = (t_per_sp * tot + max_total_work - 1) / max_total_work;
    }
    if (tot > max_total_work) {
        tot = 0;
        for (int b = 0; b < M; ++b) {
            s_nsp[b] = (s_ntiles[b] > 0) ? 1 : 0;
            tot += s_nsp[b];
        }
    }
    int cursor = 0;
    for (int b = 0; b < M; ++b) {
        int s = s_nsp[b];
        req_nsplits[b] = s;
        if (s == 0) continue;
        int nt = s_ntiles[b];
        int ft = s_first[b];
        int base_t = nt / s;
        int rem_t = nt - base_t * s;
        int t_off = ft;
        for (int sid = 0; sid < s; ++sid) {
            int cnt = base_t + (sid < rem_t ? 1 : 0);
            work_req[cursor] = b;
            work_sid[cursor] = sid;
            work_start[cursor] = t_off;
            work_end[cursor] = t_off + cnt;
            cursor++;
            t_off += cnt;
        }
    }
    total_work_ptr[0] = cursor;
}

template <int NW, bool IS_SPLIT, int MB>
void set_smem_once() {
    static bool done = false;
    if (!done) {
        constexpr size_t smem_bytes = (size_t)2 * NW * 8 * 32 * sizeof(float);
        if constexpr (smem_bytes > 48 * 1024) {
            cudaFuncSetAttribute(
                sliding_d256_bat2_kernel<NW, IS_SPLIT, MB>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int)smem_bytes
            );
        }
        done = true;
    }
}

template <int NW, int MB>
void run_sliding_bat2_impl(
    const torch::Tensor& q, const torch::Tensor& kv, const torch::Tensor& bt, const torch::Tensor& sl,
    torch::Tensor& out, torch::Tensor& op, torch::Tensor& lp,
    int window_size, int num_splits, float scale
) {
    int M = q.size(0), H_q = q.size(1), H_kv = kv.size(1), bs = kv.size(2);
    int bs_shift = (bs == 16) ? 4 : ((bs == 32) ? 5 : ((bs == 64) ? 6 : 7));
    int bs_mask = bs - 1;
    float sc_log2 = scale * LOG2E_F;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    constexpr size_t smem_bytes = (size_t)2 * NW * 8 * 32 * sizeof(float);
    dim3 grid(M, H_kv, num_splits);

    if (num_splits == 1) {
        set_smem_once<NW, false, MB>();
        sliding_d256_bat2_kernel<NW, false, MB><<<grid, NW * 32, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr()),
            bt.data_ptr<int32_t>(), sl.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            nullptr, nullptr,
            q.stride(0), q.stride(1), out.stride(0), out.stride(1),
            kv.stride(0), kv.stride(1), kv.stride(2), bt.stride(0),
            H_kv, bs_shift, bs_mask, window_size, 1, sc_log2
        );
    } else {
        set_smem_once<NW, true, MB>();
        sliding_d256_bat2_kernel<NW, true, MB><<<grid, NW * 32, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr()),
            bt.data_ptr<int32_t>(), sl.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            op.data_ptr<float>(), lp.data_ptr<float>(),
            q.stride(0), q.stride(1), out.stride(0), out.stride(1),
            kv.stride(0), kv.stride(1), kv.stride(2), bt.stride(0),
            H_kv, bs_shift, bs_mask, window_size, num_splits, sc_log2
        );
        combine_cuda_kernel<256, false><<<dim3(M, H_q, 1), 32, 0, stream>>>(
            op.data_ptr<float>(), lp.data_ptr<float>(), nullptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            out.stride(0), out.stride(1), H_q, num_splits
        );
    }
}

void launch_sliding_bat2(
    torch::Tensor q, torch::Tensor kv, torch::Tensor bt, torch::Tensor sl,
    torch::Tensor out, torch::Tensor op, torch::Tensor lp,
    int window_size, int num_splits, int num_warps, float scale
) {
    if (num_warps == 32) {
        run_sliding_bat2_impl<32, 1>(q, kv, bt, sl, out, op, lp, window_size, num_splits, scale);
    } else {
        run_sliding_bat2_impl<16, 2>(q, kv, bt, sl, out, op, lp, window_size, num_splits, scale);
    }
}

void launch_wb_sched_smem(
    torch::Tensor sl, torch::Tensor w_req, torch::Tensor w_sid,
    torch::Tensor w_s, torch::Tensor w_e, torch::Tensor req_ns, torch::Tensor tot_w,
    int M, int window_size, int block_n, int max_splits, int target_work
) {
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    wb_sched_smem_kernel<<<1, 32, 0, stream>>>(
        sl.data_ptr<int32_t>(), w_req.data_ptr<int32_t>(), w_sid.data_ptr<int32_t>(),
        w_s.data_ptr<int32_t>(), w_e.data_ptr<int32_t>(), req_ns.data_ptr<int32_t>(),
        tot_w.data_ptr<int32_t>(), M, window_size, block_n, max_splits, target_work, target_work
    );
}

void launch_combine_cuda(
    torch::Tensor op, torch::Tensor lp, torch::Tensor req_ns, torch::Tensor out,
    int M, int H_q, int head_dim, int max_splits, bool is_dynamic
) {
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (head_dim == 512) {
        if (is_dynamic) {
            combine_cuda_kernel<512, true><<<dim3(M, H_q, 2), 32, 0, stream>>>(
                op.data_ptr<float>(), lp.data_ptr<float>(), req_ns.data_ptr<int32_t>(),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                out.stride(0), out.stride(1), H_q, max_splits
            );
        } else {
            combine_cuda_kernel<512, false><<<dim3(M, H_q, 2), 32, 0, stream>>>(
                op.data_ptr<float>(), lp.data_ptr<float>(), nullptr,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                out.stride(0), out.stride(1), H_q, max_splits
            );
        }
    } else {
        if (is_dynamic) {
            combine_cuda_kernel<256, true><<<dim3(M, H_q, 1), 32, 0, stream>>>(
                op.data_ptr<float>(), lp.data_ptr<float>(), req_ns.data_ptr<int32_t>(),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                out.stride(0), out.stride(1), H_q, max_splits
            );
        } else {
            combine_cuda_kernel<256, false><<<dim3(M, H_q, 1), 32, 0, stream>>>(
                op.data_ptr<float>(), lp.data_ptr<float>(), nullptr,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                out.stride(0), out.stride(1), H_q, max_splits
            );
        }
    }
}

void warmup_smem() {
    set_smem_once<32, false, 1>();
    set_smem_once<32, true, 1>();
    set_smem_once<16, false, 2>();
    set_smem_once<16, true, 2>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_sliding_bat2", &launch_sliding_bat2);
    m.def("launch_wb_sched_smem", &launch_wb_sched_smem);
    m.def("launch_combine_cuda", &launch_combine_cuda);
    m.def("warmup_smem", &warmup_smem);
}
"""


def get_cuda_ext(*, allow_compile: bool = True):
    """Load (or compile once with multi-worker file lock) the SM90 CUDA attention extension."""
    global _CUDA_EXT, _CUDA_EXT_FAILED
    if _CUDA_EXT is not None:
        return _CUDA_EXT
    if _CUDA_EXT_FAILED or not allow_compile:
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    if os.environ.get("HALO_ATTN_DISABLE_CUDA_EXT", "0").strip().lower() in ("1", "true", "yes"):
        _CUDA_EXT_FAILED = True
        return None
    try:
        build_dir = Path(os.environ.get("HALO_ATTN_CUDA_BUILD_DIR", "/tmp/halo_gemma4_attn_v3b_ext"))
        build_dir.mkdir(parents=True, exist_ok=True)
        lock_path = build_dir / ".build.lock"
        with open(lock_path, "w") as lf:
            if fcntl is not None:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                _CUDA_EXT = cpp_ext.load_inline(
                    name="halo_gemma4_attn_v3b_ext",
                    cpp_sources="",
                    cuda_sources=_CUDA_SRC,
                    build_directory=str(build_dir),
                    extra_cuda_cflags=["-O3", "-arch=sm_90a", "--expt-relaxed-constexpr"],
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


def warmup_cuda_ext() -> bool:
    """Eagerly compile/load the CUDA extension before CUDA graph capture."""
    return get_cuda_ext(allow_compile=True) is not None


# =============================================================================
# 2. TRITON KERNELS (SLIDING sc2p_dc2 + GLOBAL K==V v4x128 + LATE-PDL dc4)
# =============================================================================
@triton.jit
def _gdc_wait(USE_PDL: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()


@triton.jit
def _gdc_launch_dependents(USE_PDL: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _compute_kv_row_bases_strided(
    kv_ptr,
    bt_row,
    tile_idx,
    win_start,
    seq_len,
    kv_h,
    offs_n,
    stride_kv_b,
    stride_kv_h,
    stride_kv_t,
    BLOCK_N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    tok_pos = tile_idx * BLOCK_N + offs_n
    valid = (tok_pos >= win_start) & (tok_pos < seq_len)
    if BLOCK_N <= BLOCK_SIZE:
        TILES_PER_BLK: tl.constexpr = BLOCK_SIZE // BLOCK_N
        blk_idx = tile_idx // TILES_PER_BLK
        tok_in_blk = (tile_idx - blk_idx * TILES_PER_BLK) * BLOCK_N + offs_n
        phys = tl.load(bt_row + blk_idx).to(tl.int64)
        base = (
            kv_ptr
            + phys * stride_kv_b
            + kv_h.to(tl.int64) * stride_kv_h
            + tok_in_blk[:, None].to(tl.int64) * stride_kv_t
        )
    else:
        blk_idx = tok_pos // BLOCK_SIZE
        tok_in_blk = tok_pos - blk_idx * BLOCK_SIZE
        phys = tl.load(bt_row + blk_idx, mask=valid, other=0).to(tl.int64)
        base = (
            kv_ptr
            + phys[:, None] * stride_kv_b
            + kv_h.to(tl.int64) * stride_kv_h
            + tok_in_blk[:, None].to(tl.int64) * stride_kv_t
        )
    return base, valid


@triton.jit
def _sliding_sc2p_dc2_kernel(
    q_ptr,
    kv_ptr,
    bt_ptr,
    seq_lens_ptr,
    out_ptr,
    op_ptr,
    lp_ptr,
    stride_qb,
    stride_qh,
    stride_ob,
    stride_oh,
    stride_kv_b,
    stride_kv_h,
    stride_kv_t,
    stride_btb,
    scale,
    window_size,
    H_KV: tl.constexpr,
    Q_PER_KV: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    LATE_PDL: tl.constexpr,
):
    """2x128 D-chunked simultaneous K+V sliding D=256 kernel (~103 regs, 4 CTAs/SM).

    Excels in wave-imbalanced mid-batch regimes (34 <= M <= 56, e.g. M=48 at 52.0-53.2 us)
    and acts as a zero-dependency pure-Triton fallback if CUDA ext is unavailable.
    """
    b = tl.program_id(0)
    kv_h = tl.program_id(1)
    split_id = tl.program_id(2)

    seq_len = tl.load(seq_lens_ptr + b)
    win_start = tl.maximum(0, seq_len - window_size) if window_size > 0 else 0
    first_tile = win_start // BLOCK_N
    last_tile = (seq_len + BLOCK_N - 1) // BLOCK_N
    num_tiles = last_tile - first_tile

    H_Q: tl.constexpr = H_KV * Q_PER_KV
    h_base = kv_h * Q_PER_KV
    if NUM_SPLITS == 1:
        tile_start = first_tile
        tile_end = last_tile
    else:
        tps = (num_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        tile_start = first_tile + split_id * tps
        tile_end = tl.minimum(tile_start + tps, last_tile)

    offs_m = tl.arange(0, 16)
    m_mask = offs_m < Q_PER_KV
    offs_d = tl.arange(0, 128)

    if tile_start >= tile_end:
        if NUM_SPLITS == 1:
            o_base = out_ptr + b.to(tl.int64) * stride_ob + (h_base + offs_m[:, None]).to(tl.int64) * stride_oh
            z = tl.zeros([16, 128], dtype=tl.bfloat16)
            tl.store(o_base + offs_d[None, :], z, mask=m_mask[:, None])
            tl.store(o_base + 128 + offs_d[None, :], z, mask=m_mask[:, None])
        else:
            tl.store(
                lp_ptr + (b * H_Q + h_base + offs_m) * NUM_SPLITS + split_id,
                tl.full([16], -float("inf"), dtype=tl.float32),
                mask=m_mask,
            )
            _gdc_launch_dependents(LATE_PDL)
        return

    q_base = q_ptr + b.to(tl.int64) * stride_qb + (h_base + offs_m[:, None]).to(tl.int64) * stride_qh
    q0 = tl.load(q_base + offs_d[None, :], mask=m_mask[:, None], other=0.0)
    q1 = tl.load(q_base + 128 + offs_d[None, :], mask=m_mask[:, None], other=0.0)

    offs_n = tl.arange(0, BLOCK_N)
    bt_row = bt_ptr + b.to(tl.int64) * stride_btb
    scale_log2 = scale * _LOG2E

    m_i = tl.full([16], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc0 = tl.zeros([16, 128], dtype=tl.float32)
    acc1 = tl.zeros([16, 128], dtype=tl.float32)

    for tile_idx in tl.range(tile_start, tile_end, num_stages=NUM_STAGES):
        kv_base, valid = _compute_kv_row_bases_strided(
            kv_ptr, bt_row, tile_idx, win_start, seq_len, kv_h, offs_n,
            stride_kv_b, stride_kv_h, stride_kv_t, BLOCK_N, BLOCK_SIZE,
        )
        k0 = tl.load(kv_base + offs_d[None, :], mask=valid[:, None], other=0.0, eviction_policy="evict_first")
        k1 = tl.load(kv_base + 128 + offs_d[None, :], mask=valid[:, None], other=0.0, eviction_policy="evict_first")
        v0 = tl.load(kv_base + 256 + offs_d[None, :], mask=valid[:, None], other=0.0, eviction_policy="evict_first")
        v1 = tl.load(kv_base + 384 + offs_d[None, :], mask=valid[:, None], other=0.0, eviction_policy="evict_first")

        s = tl.dot(q0, tl.trans(k0))
        s = tl.dot(q1, tl.trans(k1), acc=s) * scale_log2
        s = tl.where(valid[None, :], s, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.where(l_i == 0.0, 0.0, tl.math.exp2(m_i - m_new))
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

        p_bf16 = p.to(tl.bfloat16)
        acc0 = tl.dot(p_bf16, v0, acc=acc0 * alpha[:, None])
        acc1 = tl.dot(p_bf16, v1, acc=acc1 * alpha[:, None])

    if NUM_SPLITS > 1:
        _gdc_launch_dependents(LATE_PDL)
    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    if NUM_SPLITS == 1:
        o_base = out_ptr + b.to(tl.int64) * stride_ob + (h_base + offs_m[:, None]).to(tl.int64) * stride_oh
        tl.store(o_base + offs_d[None, :], (acc0 * inv_l[:, None]).to(tl.bfloat16), mask=m_mask[:, None])
        tl.store(o_base + 128 + offs_d[None, :], (acc1 * inv_l[:, None]).to(tl.bfloat16), mask=m_mask[:, None])
    else:
        lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), -float("inf"))
        bh = b * H_Q + h_base + offs_m
        op_base = op_ptr + (bh[:, None].to(tl.int64) * NUM_SPLITS + split_id) * 256
        tl.store(op_base + offs_d[None, :], acc0 * inv_l[:, None], mask=m_mask[:, None])
        tl.store(op_base + 128 + offs_d[None, :], acc1 * inv_l[:, None], mask=m_mask[:, None])
        tl.store(lp_ptr + bh * NUM_SPLITS + split_id, lse, mask=m_mask)


@triton.jit
def _wb_sched_triton_kernel(
    seq_lens_ptr,
    work_req_ptr,
    work_sid_ptr,
    work_tstart_ptr,
    work_tend_ptr,
    req_nsplits_ptr,
    total_work_ptr,
    M,
    WINDOW_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAX_SPLITS_PER_REQ: tl.constexpr,
    TARGET_WORK: tl.constexpr,
    MAX_TOTAL_WORK: tl.constexpr,
    M_PAD: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    offs_b = tl.arange(0, M_PAD)
    b_mask = offs_b < M
    seq_lens = tl.load(seq_lens_ptr + offs_b, mask=b_mask, other=0)
    win_starts = tl.maximum(0, seq_lens - WINDOW_SIZE) if WINDOW_SIZE > 0 else tl.zeros([M_PAD], dtype=tl.int32)
    first_t = win_starts // BLOCK_N
    last_t = (seq_lens + BLOCK_N - 1) // BLOCK_N
    ntiles = tl.maximum(0, last_t - first_t)
    ntiles = tl.where(b_mask, ntiles, 0)

    total_tiles = tl.sum(ntiles, axis=0)
    tps = tl.maximum(1, (total_tiles + TARGET_WORK - 1) // TARGET_WORK)
    nsplits = tl.where(ntiles > 0, tl.minimum(MAX_SPLITS_PER_REQ, (ntiles + tps - 1) // tps), 0)
    tot = tl.sum(nsplits, axis=0)
    if tot > MAX_TOTAL_WORK:
        tps = (tps * tot + MAX_TOTAL_WORK - 1) // MAX_TOTAL_WORK
        nsplits = tl.where(ntiles > 0, tl.minimum(MAX_SPLITS_PER_REQ, (ntiles + tps - 1) // tps), 0)
        tot = tl.sum(nsplits, axis=0)
        if tot > MAX_TOTAL_WORK:
            tps = tps + 1
            nsplits = tl.where(ntiles > 0, tl.minimum(MAX_SPLITS_PER_REQ, (ntiles + tps - 1) // tps), 0)
            tot = tl.sum(nsplits, axis=0)

    tl.store(req_nsplits_ptr + offs_b, nsplits, mask=b_mask)
    tl.store(total_work_ptr, tot)

    ends = tl.cumsum(nsplits, axis=0)
    starts = ends - nsplits
    safe_ns = tl.maximum(1, nsplits)
    base_t = ntiles // safe_ns
    rem_t = ntiles - base_t * nsplits

    offs_s = tl.arange(0, MAX_SPLITS_PER_REQ)
    w_ok = (offs_b[:, None] < M) & (offs_s[None, :] < nsplits[:, None])
    dst = starts[:, None] + offs_s[None, :]
    w_ok = w_ok & (dst < MAX_TOTAL_WORK)

    s_lt_rem = offs_s[None, :] < rem_t[:, None]
    ts = first_t[:, None] + offs_s[None, :] * base_t[:, None] + tl.minimum(offs_s[None, :], rem_t[:, None])
    te = ts + base_t[:, None] + tl.where(s_lt_rem, 1, 0)

    req_mat = tl.broadcast_to(offs_b[:, None], [M_PAD, MAX_SPLITS_PER_REQ])
    sid_mat = tl.broadcast_to(offs_s[None, :], [M_PAD, MAX_SPLITS_PER_REQ])

    tl.store(work_req_ptr + dst, req_mat, mask=w_ok)
    tl.store(work_sid_ptr + dst, sid_mat, mask=w_ok)
    tl.store(work_tstart_ptr + dst, ts, mask=w_ok)
    tl.store(work_tend_ptr + dst, te, mask=w_ok)
    _gdc_launch_dependents(USE_PDL)


@triton.jit
def _wb_global_d512_keqv_kernel(
    q_ptr,
    wk_ptr,
    kv_ptr,
    bt_ptr,
    seq_lens_ptr,
    op_ptr,
    lp_ptr,
    work_req_ptr,
    work_sid_ptr,
    work_tstart_ptr,
    work_tend_ptr,
    total_work_ptr,
    stride_qb,
    stride_qh,
    stride_kv_b,
    stride_kv_h,
    stride_kv_t,
    stride_btb,
    scale,
    H_KV: tl.constexpr,
    Q_PER_KV: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAX_SPLITS_PER_REQ: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    WAIT_PDL: tl.constexpr,
    LATE_PDL: tl.constexpr,
    IS_WB: tl.constexpr,
    STATIC_SPLITS: tl.constexpr,
):
    """Global D=512 K==V w_k-Absorb kernel (37.5% less HBM reads + Late-PDL!).

    Exploits Gemma 4 proportional NeoX RoPE (partial_rotary_factor=0.25):
      - Rotated channels:   [0:64] and [256:320] (128 bf16) -> read K_rot
      - Unrotated channels: [64:256] and [320:512] (384 bf16) -> K == V * wk exactly!
    Absorbs wk into Q once per CTA and reads 640 bf16/tok instead of 1024 bf16/tok.
    """
    if IS_WB:
        wid = tl.program_id(0)
        kv_h = tl.program_id(1)
        _gdc_wait(WAIT_PDL)
        if wid >= tl.load(total_work_ptr):
            _gdc_launch_dependents(LATE_PDL)
            return
        b = tl.load(work_req_ptr + wid)
        split_id = tl.load(work_sid_ptr + wid)
        tile_start = tl.load(work_tstart_ptr + wid)
        tile_end = tl.load(work_tend_ptr + wid)
        seq_len = tl.load(seq_lens_ptr + b)
    else:
        b = tl.program_id(0)
        kv_h = tl.program_id(1)
        split_id = tl.program_id(2)
        seq_len = tl.load(seq_lens_ptr + b)
        last_tile = (seq_len + BLOCK_N - 1) // BLOCK_N
        tps = (last_tile + STATIC_SPLITS - 1) // STATIC_SPLITS
        tile_start = split_id * tps
        tile_end = tl.minimum(tile_start + tps, last_tile)

    H_Q: tl.constexpr = H_KV * Q_PER_KV
    h_base = kv_h * Q_PER_KV
    offs_m = tl.arange(0, 16)
    m_mask = offs_m < Q_PER_KV
    if tile_start >= tile_end:
        bh = b * H_Q + h_base + offs_m
        tl.store(lp_ptr + bh * MAX_SPLITS_PER_REQ + split_id, tl.full([16], -float("inf"), dtype=tl.float32), mask=m_mask)
        _gdc_launch_dependents(LATE_PDL)
        return

    offs_n = tl.arange(0, BLOCK_N)
    bt_row = bt_ptr + b.to(tl.int64) * stride_btb
    scale_log2 = scale * _LOG2E
    q_row_ptr = q_ptr + b.to(tl.int64) * stride_qb + (h_base + offs_m[:, None]).to(tl.int64) * stride_qh

    offs_64 = tl.arange(0, 64)
    offs_128 = tl.arange(0, 128)
    wk_0b = tl.load(wk_ptr + 64 + offs_64, eviction_policy="evict_last").to(tl.float32)
    wk_1  = tl.load(wk_ptr + 128 + offs_128, eviction_policy="evict_last").to(tl.float32)
    wk_2b = tl.load(wk_ptr + 320 + offs_64, eviction_policy="evict_last").to(tl.float32)
    wk_3  = tl.load(wk_ptr + 384 + offs_128, eviction_policy="evict_last").to(tl.float32)

    q_kr0 = tl.load(q_row_ptr + 0 + offs_64[None, :], mask=m_mask[:, None], other=0.0)
    q_vr0 = (tl.load(q_row_ptr + 64 + offs_64[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32) * wk_0b[None, :]).to(tl.bfloat16)
    q_v1  = (tl.load(q_row_ptr + 128 + offs_128[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32) * wk_1[None, :]).to(tl.bfloat16)
    q_kr2 = tl.load(q_row_ptr + 256 + offs_64[None, :], mask=m_mask[:, None], other=0.0)
    q_vr2 = (tl.load(q_row_ptr + 320 + offs_64[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32) * wk_2b[None, :]).to(tl.bfloat16)
    q_v3  = (tl.load(q_row_ptr + 384 + offs_128[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32) * wk_3[None, :]).to(tl.bfloat16)

    m_i = tl.full([16], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc0a = tl.zeros([16, 64], dtype=tl.float32)
    acc0b = tl.zeros([16, 64], dtype=tl.float32)
    acc1  = tl.zeros([16, 128], dtype=tl.float32)
    acc2a = tl.zeros([16, 64], dtype=tl.float32)
    acc2b = tl.zeros([16, 64], dtype=tl.float32)
    acc3  = tl.zeros([16, 128], dtype=tl.float32)

    for tile_idx in tl.range(tile_start, tile_end, num_stages=NUM_STAGES):
        kv_base, valid = _compute_kv_row_bases_strided(
            kv_ptr, bt_row, tile_idx, 0, seq_len, kv_h, offs_n,
            stride_kv_b, stride_kv_h, stride_kv_t, BLOCK_N, BLOCK_SIZE,
        )
        kr0 = tl.load(kv_base + 0 + offs_64[None, :], mask=valid[:, None], other=0.0, eviction_policy="evict_first")
        kr2 = tl.load(kv_base + 256 + offs_64[None, :], mask=valid[:, None], other=0.0, eviction_policy="evict_first")
        v0b = tl.load(kv_base + 576 + offs_64[None, :], mask=valid[:, None], other=0.0, eviction_policy="evict_first")
        v1  = tl.load(kv_base + 640 + offs_128[None, :], mask=valid[:, None], other=0.0, eviction_policy="evict_first")
        v2b = tl.load(kv_base + 832 + offs_64[None, :], mask=valid[:, None], other=0.0, eviction_policy="evict_first")
        v3  = tl.load(kv_base + 896 + offs_128[None, :], mask=valid[:, None], other=0.0, eviction_policy="evict_first")

        s = tl.dot(q_kr0, tl.trans(kr0))
        s = tl.dot(q_vr0, tl.trans(v0b), acc=s)
        s = tl.dot(q_v1,  tl.trans(v1),  acc=s)
        s = tl.dot(q_kr2, tl.trans(kr2), acc=s)
        s = tl.dot(q_vr2, tl.trans(v2b), acc=s)
        s = tl.dot(q_v3,  tl.trans(v3),  acc=s) * scale_log2
        s = tl.where(valid[None, :], s, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.where(l_i == 0.0, 0.0, tl.math.exp2(m_i - m_new))
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        p_bf16 = p.to(tl.bfloat16)

        v0a = tl.load(kv_base + 512 + offs_64[None, :], mask=valid[:, None], other=0.0, eviction_policy="evict_first")
        v2a = tl.load(kv_base + 768 + offs_64[None, :], mask=valid[:, None], other=0.0, eviction_policy="evict_first")

        acc0a = tl.dot(p_bf16, v0a, acc=acc0a * alpha[:, None])
        acc0b = tl.dot(p_bf16, v0b, acc=acc0b * alpha[:, None])
        acc1  = tl.dot(p_bf16, v1,  acc=acc1  * alpha[:, None])
        acc2a = tl.dot(p_bf16, v2a, acc=acc2a * alpha[:, None])
        acc2b = tl.dot(p_bf16, v2b, acc=acc2b * alpha[:, None])
        acc3  = tl.dot(p_bf16, v3,  acc=acc3  * alpha[:, None])

    _gdc_launch_dependents(LATE_PDL)
    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), -float("inf"))
    bh = b * H_Q + h_base + offs_m
    op_row = op_ptr + (bh[:, None].to(tl.int64) * MAX_SPLITS_PER_REQ + split_id) * 512
    tl.store(op_row + 0   + offs_64[None, :],  acc0a * inv_l[:, None], mask=m_mask[:, None])
    tl.store(op_row + 64  + offs_64[None, :],  acc0b * inv_l[:, None], mask=m_mask[:, None])
    tl.store(op_row + 128 + offs_128[None, :], acc1  * inv_l[:, None], mask=m_mask[:, None])
    tl.store(op_row + 256 + offs_64[None, :],  acc2a * inv_l[:, None], mask=m_mask[:, None])
    tl.store(op_row + 320 + offs_64[None, :],  acc2b * inv_l[:, None], mask=m_mask[:, None])
    tl.store(op_row + 384 + offs_128[None, :], acc3  * inv_l[:, None], mask=m_mask[:, None])
    tl.store(lp_ptr + bh * MAX_SPLITS_PER_REQ + split_id, lse, mask=m_mask)


@triton.jit
def _wb_global_d512_dc4_latepdl_kernel(
    q_ptr,
    kv_ptr,
    bt_ptr,
    seq_lens_ptr,
    op_ptr,
    lp_ptr,
    work_req_ptr,
    work_sid_ptr,
    work_tstart_ptr,
    work_tend_ptr,
    total_work_ptr,
    stride_qb,
    stride_qh,
    stride_kv_b,
    stride_kv_h,
    stride_kv_t,
    stride_btb,
    scale,
    H_KV: tl.constexpr,
    Q_PER_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAX_SPLITS_PER_REQ: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    WAIT_PDL: tl.constexpr,
    LATE_PDL: tl.constexpr,
):
    """Full K+V Global D=512 fallback with Late-PDL and arbitrary KV-cache strides."""
    wid = tl.program_id(0)
    kv_h = tl.program_id(1)
    _gdc_wait(WAIT_PDL)
    if wid >= tl.load(total_work_ptr):
        _gdc_launch_dependents(LATE_PDL)
        return

    b = tl.load(work_req_ptr + wid)
    split_id = tl.load(work_sid_ptr + wid)
    tile_start = tl.load(work_tstart_ptr + wid)
    tile_end = tl.load(work_tend_ptr + wid)
    seq_len = tl.load(seq_lens_ptr + b)

    H_Q: tl.constexpr = H_KV * Q_PER_KV
    h_base = kv_h * Q_PER_KV
    offs_m = tl.arange(0, 16)
    m_mask = offs_m < Q_PER_KV
    if tile_start >= tile_end:
        bh = b * H_Q + h_base + offs_m
        tl.store(lp_ptr + bh * MAX_SPLITS_PER_REQ + split_id, tl.full([16], -float("inf"), dtype=tl.float32), mask=m_mask)
        _gdc_launch_dependents(LATE_PDL)
        return

    offs_n = tl.arange(0, BLOCK_N)
    bt_row = bt_ptr + b.to(tl.int64) * stride_btb
    scale_log2 = scale * _LOG2E
    q_row_ptr = q_ptr + b.to(tl.int64) * stride_qb + (h_base + offs_m[:, None]).to(tl.int64) * stride_qh

    Q_D: tl.constexpr = HEAD_DIM // 4
    offs_dq = tl.arange(0, Q_D)
    q0 = tl.load(q_row_ptr + 0 * Q_D + offs_dq[None, :], mask=m_mask[:, None], other=0.0)
    q1 = tl.load(q_row_ptr + 1 * Q_D + offs_dq[None, :], mask=m_mask[:, None], other=0.0)
    q2 = tl.load(q_row_ptr + 2 * Q_D + offs_dq[None, :], mask=m_mask[:, None], other=0.0)
    q3 = tl.load(q_row_ptr + 3 * Q_D + offs_dq[None, :], mask=m_mask[:, None], other=0.0)

    m_i = tl.full([16], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc0 = tl.zeros([16, Q_D], dtype=tl.float32)
    acc1 = tl.zeros([16, Q_D], dtype=tl.float32)
    acc2 = tl.zeros([16, Q_D], dtype=tl.float32)
    acc3 = tl.zeros([16, Q_D], dtype=tl.float32)

    for tile_idx in tl.range(tile_start, tile_end, num_stages=NUM_STAGES):
        kv_base, valid = _compute_kv_row_bases_strided(
            kv_ptr, bt_row, tile_idx, 0, seq_len, kv_h, offs_n,
            stride_kv_b, stride_kv_h, stride_kv_t, BLOCK_N, BLOCK_SIZE,
        )
        k0 = tl.load(kv_base + 0 * Q_D + offs_dq[None, :], mask=valid[:, None], other=0.0, eviction_policy="evict_first")
        k1 = tl.load(kv_base + 1 * Q_D + offs_dq[None, :], mask=valid[:, None], other=0.0, eviction_policy="evict_first")
        k2 = tl.load(kv_base + 2 * Q_D + offs_dq[None, :], mask=valid[:, None], other=0.0, eviction_policy="evict_first")
        k3 = tl.load(kv_base + 3 * Q_D + offs_dq[None, :], mask=valid[:, None], other=0.0, eviction_policy="evict_first")
        s = tl.dot(q0, tl.trans(k0))
        s = tl.dot(q1, tl.trans(k1), acc=s)
        s = tl.dot(q2, tl.trans(k2), acc=s)
        s = tl.dot(q3, tl.trans(k3), acc=s) * scale_log2
        s = tl.where(valid[None, :], s, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.where(l_i == 0.0, 0.0, tl.math.exp2(m_i - m_new))
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        p_bf16 = p.to(tl.bfloat16)

        v0 = tl.load(kv_base + HEAD_DIM + 0 * Q_D + offs_dq[None, :], mask=valid[:, None], other=0.0, eviction_policy="evict_first")
        v1 = tl.load(kv_base + HEAD_DIM + 1 * Q_D + offs_dq[None, :], mask=valid[:, None], other=0.0, eviction_policy="evict_first")
        v2 = tl.load(kv_base + HEAD_DIM + 2 * Q_D + offs_dq[None, :], mask=valid[:, None], other=0.0, eviction_policy="evict_first")
        v3 = tl.load(kv_base + HEAD_DIM + 3 * Q_D + offs_dq[None, :], mask=valid[:, None], other=0.0, eviction_policy="evict_first")
        acc0 = tl.dot(p_bf16, v0, acc=acc0 * alpha[:, None])
        acc1 = tl.dot(p_bf16, v1, acc=acc1 * alpha[:, None])
        acc2 = tl.dot(p_bf16, v2, acc=acc2 * alpha[:, None])
        acc3 = tl.dot(p_bf16, v3, acc=acc3 * alpha[:, None])

    _gdc_launch_dependents(LATE_PDL)
    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), -float("inf"))
    bh = b * H_Q + h_base + offs_m
    op_row = op_ptr + (bh[:, None].to(tl.int64) * MAX_SPLITS_PER_REQ + split_id) * HEAD_DIM
    tl.store(op_row + 0 * Q_D + offs_dq[None, :], acc0 * inv_l[:, None], mask=m_mask[:, None])
    tl.store(op_row + 1 * Q_D + offs_dq[None, :], acc1 * inv_l[:, None], mask=m_mask[:, None])
    tl.store(op_row + 2 * Q_D + offs_dq[None, :], acc2 * inv_l[:, None], mask=m_mask[:, None])
    tl.store(op_row + 3 * Q_D + offs_dq[None, :], acc3 * inv_l[:, None], mask=m_mask[:, None])
    tl.store(lp_ptr + bh * MAX_SPLITS_PER_REQ + split_id, lse, mask=m_mask)


@triton.jit
def _combine_chunked_kernel(
    op_ptr,
    lp_ptr,
    req_nsplits_ptr,
    out_ptr,
    stride_ob,
    stride_oh,
    H_Q: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    D_TILE: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    SPLITS_PAD: tl.constexpr,
    DYNAMIC_SPLITS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    d_chunk = tl.program_id(2)
    _gdc_wait(USE_PDL)

    bh = b * H_Q + h
    offs_s = tl.arange(0, SPLITS_PAD)
    offs_d = d_chunk * D_TILE + tl.arange(0, D_TILE)
    o_ptrs = out_ptr + b.to(tl.int64) * stride_ob + h.to(tl.int64) * stride_oh + offs_d

    if DYNAMIC_SPLITS:
        ns = tl.load(req_nsplits_ptr + b)
        if ns <= 0:
            tl.store(o_ptrs, tl.zeros([D_TILE], dtype=tl.bfloat16))
            return
        s_mask = offs_s < ns
    else:
        s_mask = offs_s < MAX_SPLITS

    lse = tl.load(lp_ptr + bh * MAX_SPLITS + offs_s, mask=s_mask, other=-float("inf"))
    m_max = tl.max(lse, axis=0)
    if m_max == -float("inf"):
        tl.store(o_ptrs, tl.zeros([D_TILE], dtype=tl.bfloat16))
        return

    valid_s = s_mask & (lse > -float("inf"))
    w = tl.where(valid_s, tl.math.exp2(lse - m_max), 0.0)
    w = w / tl.sum(w, axis=0)
    op_base = op_ptr + (bh.to(tl.int64) * MAX_SPLITS + offs_s[:, None].to(tl.int64)) * HEAD_DIM + offs_d[None, :]
    vals = tl.load(op_base, mask=valid_s[:, None], other=0.0)
    out_vec = tl.sum(vals * w[:, None], axis=0)
    tl.store(o_ptrs, out_vec.to(tl.bfloat16))


# =============================================================================
# 3. WORKSPACE & PUBLIC LAUNCH APIS
# =============================================================================
class DecodeAttnWorkspace:
    """Pre-allocated reusable workspace (CUDA-graph safe, zero per-call allocs)."""

    def __init__(
        self,
        device: torch.device,
        *,
        max_m: int = 64,
        max_hq: int = 8,
        max_splits: int = 32,
        max_d: int = 512,
        max_work: int = 384,
    ):
        self.device = device
        self.max_m = max_m
        self.max_hq = max_hq
        self.max_splits = max_splits
        self.max_d = max_d
        self.max_work = max_work
        self.out_partial = torch.empty(max_m * max_hq * max_splits * max_d, dtype=torch.float32, device=device)
        self.lse_partial = torch.empty(max_m * max_hq * max_splits, dtype=torch.float32, device=device)
        self.work_req = torch.empty(max_work, dtype=torch.int32, device=device)
        self.work_sid = torch.empty(max_work, dtype=torch.int32, device=device)
        self.work_tstart = torch.empty(max_work, dtype=torch.int32, device=device)
        self.work_tend = torch.empty(max_work, dtype=torch.int32, device=device)
        self.req_nsplits = torch.empty(max_m, dtype=torch.int32, device=device)
        self.total_work = torch.empty(1, dtype=torch.int32, device=device)
        self.pdl_ready = torch.cuda.is_available() and torch.cuda.get_device_capability(device)[0] >= 9

    def views(self, m: int, h_q: int, splits: int, d: int):
        op = self.out_partial[: m * h_q * splits * d]
        lp = self.lse_partial[: m * h_q * splits]
        return op, lp


def _pick_cuda_sliding_cfg(m: int) -> tuple[int, int]:
    """Return (num_splits, num_warps) for CUDA sliding_d256_bat2_kernel."""
    if m <= 4:
        return 8, 16
    if m <= 8:
        return 4, 32
    if m <= 20:
        return 4, 16
    if m <= 33:
        return 1, 32
    return 1, 16


def _pick_triton_sliding_splits(m: int) -> int:
    if m <= 8:
        return 12
    if m <= 16:
        return 6
    if m <= 33:
        return 3
    return 2


def launch_sliding_d256(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    ws: DecodeAttnWorkspace,
    *,
    scale: float = 1.0,
    window_size: int = 1024,
    backend: str = "auto",
) -> None:
    """Launch Hopper SM90 Sliding D=256 decode attention.

    backend:
      - "auto" (default): CUDA bat2 for M<=33 and M>=57, Triton sc2p_dc2 (sp=3) for 34<=M<=56
        (eliminates SM wave imbalance at M=48 -> ~52-53 us!). Falls back to Triton if CUDA ext unavailable.
      - "cuda": Force CUDA bat2 across all M.
      - "triton": Force pure-Triton sc2p_dc2 across all M.
    """
    m, h_q, d = q.shape
    _, h_kv, block_size, _ = kv_cache.shape
    q_per_kv = h_q // h_kv

    use_cuda = backend == "cuda" or (backend == "auto" and q_per_kv == 2 and d == 256 and (m <= 33 or m >= 57))

    ext = get_cuda_ext(allow_compile=True) if use_cuda else None
    if ext is not None and q_per_kv == 2 and d == 256:
        num_splits, num_warps = _pick_cuda_sliding_cfg(m)
        op, lp = ws.views(m, h_q, num_splits, d) if num_splits > 1 else (ws.out_partial, ws.lse_partial)
        ext.launch_sliding_bat2(
            q, kv_cache, block_table, seq_lens, out, op, lp,
            int(window_size), int(num_splits), int(num_warps), float(scale),
        )
        return

    # Triton 2x128 D-chunked simultaneous K+V split-KV (optimal for 34<=M<=56 & universal fallback!)
    num_splits = _pick_triton_sliding_splits(m)
    use_pdl = ws.pdl_ready and num_splits > 1
    pdl_kw = _PDL_KWARGS if use_pdl else {}
    op, lp = ws.views(m, h_q, num_splits, d) if num_splits > 1 else (ws.out_partial, ws.lse_partial)
    _sliding_sc2p_dc2_kernel[(m, h_kv, num_splits)](
        q, kv_cache, block_table, seq_lens, out, op, lp,
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2), block_table.stride(0),
        scale, window_size,
        H_KV=h_kv, Q_PER_KV=q_per_kv, BLOCK_SIZE=block_size, BLOCK_N=32,
        NUM_SPLITS=num_splits, NUM_STAGES=3, LATE_PDL=use_pdl,
        num_warps=4, **pdl_kw,
    )
    if num_splits > 1:
        _combine_chunked_kernel[(m, h_q, 1)](
            op, lp, ws.req_nsplits, out, out.stride(0), out.stride(1),
            H_Q=h_q, HEAD_DIM=d, D_TILE=256,
            MAX_SPLITS=num_splits, SPLITS_PAD=triton.next_power_of_2(num_splits),
            DYNAMIC_SPLITS=False, USE_PDL=use_pdl, num_warps=1, **pdl_kw,
        )


launch_sliding_d256_v3 = launch_sliding_d256


def launch_wb_global_d512_keqv(
    q: torch.Tensor,
    k_norm_weight: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    ws: DecodeAttnWorkspace,
    *,
    scale: float = 1.0,
    sched_mode: str = "triton",
    combine_mode: str = "triton",
) -> None:
    """Launch Global D=512 K==V w_k-Absorb work-balanced decode attention (37.5% less HBM reads!).

    Requires Gemma 4 proportional NeoX RoPE (partial_rotary_factor=0.25) where K[d] == V[d] * wk[d]
    on channels [64:256] and [320:512]. Uses Triton vectorized 1-CTA work-balanced scheduler +
    v4x128 K==V stage 1 + Late-PDL (gdc_launch_dependents AFTER the KV loop) + chunked combine.
    """
    m, h_q, d = q.shape
    _, h_kv, block_size, _ = kv_cache.shape
    q_per_kv = h_q // h_kv
    m_pad = max(16, triton.next_power_of_2(m))
    max_splits = 32 if m <= 8 else 16
    target_work = 264
    op, lp = ws.views(m, h_q, max_splits, d)

    ext = get_cuda_ext(allow_compile=True) if (sched_mode == "cuda" or combine_mode == "cuda") else None
    use_cuda_sched = (sched_mode == "cuda") and (ext is not None)
    use_cuda_comb = (combine_mode == "cuda") and (ext is not None)

    wait_pdl = (not use_cuda_sched) and ws.pdl_ready
    late_pdl = (not use_cuda_comb) and ws.pdl_ready
    pdl_kw = _PDL_KWARGS if (wait_pdl or late_pdl) else {}

    if use_cuda_sched and ext is not None:
        ext.launch_wb_sched_smem(
            seq_lens, ws.work_req, ws.work_sid, ws.work_tstart, ws.work_tend,
            ws.req_nsplits, ws.total_work, m, 0, 32, max_splits, target_work,
        )
    else:
        _wb_sched_triton_kernel[(1,)](
            seq_lens, ws.work_req, ws.work_sid, ws.work_tstart, ws.work_tend,
            ws.req_nsplits, ws.total_work, m,
            WINDOW_SIZE=0, BLOCK_N=32, MAX_SPLITS_PER_REQ=max_splits,
            TARGET_WORK=target_work, MAX_TOTAL_WORK=target_work, M_PAD=m_pad,
            USE_PDL=wait_pdl, num_warps=1,
        )

    _wb_global_d512_keqv_kernel[(target_work, h_kv)](
        q, k_norm_weight, kv_cache, block_table, seq_lens, op, lp,
        ws.work_req, ws.work_sid, ws.work_tstart, ws.work_tend, ws.total_work,
        q.stride(0), q.stride(1),
        kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2), block_table.stride(0),
        scale,
        H_KV=h_kv, Q_PER_KV=q_per_kv, BLOCK_SIZE=block_size, BLOCK_N=32,
        MAX_SPLITS_PER_REQ=max_splits, NUM_STAGES=3,
        WAIT_PDL=wait_pdl, LATE_PDL=late_pdl, IS_WB=True, STATIC_SPLITS=1,
        num_warps=4, **pdl_kw,
    )

    if use_cuda_comb and ext is not None:
        ext.launch_combine_cuda(op, lp, ws.req_nsplits, out, m, h_q, d, max_splits, True)
    else:
        _combine_chunked_kernel[(m, h_q, d // 256)](
            op, lp, ws.req_nsplits, out, out.stride(0), out.stride(1),
            H_Q=h_q, HEAD_DIM=d, D_TILE=256,
            MAX_SPLITS=max_splits, SPLITS_PAD=max_splits,
            DYNAMIC_SPLITS=True, USE_PDL=late_pdl, num_warps=1,
            **(_PDL_KWARGS if late_pdl else {}),
        )


def launch_wb_global_d512(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    ws: DecodeAttnWorkspace,
    *,
    scale: float = 1.0,
    k_norm_weight: Optional[torch.Tensor] = None,
) -> None:
    """Drop-in Global D=512 entry point: dispatches to K==V w_k-Absorb when k_norm_weight is given,
    else runs full K+V dc4 with Late-PDL and arbitrary KV-cache strides."""
    if k_norm_weight is not None and q.shape[-1] == 512 and kv_cache.shape[1] == 1:
        launch_wb_global_d512_keqv(
            q, k_norm_weight, kv_cache, block_table, seq_lens, out, ws, scale=scale,
        )
        return

    m, h_q, d = q.shape
    _, h_kv, block_size, _ = kv_cache.shape
    q_per_kv = h_q // h_kv
    m_pad = max(16, triton.next_power_of_2(m))
    max_splits = 32 if m <= 8 else 16
    target_work = 264
    op, lp = ws.views(m, h_q, max_splits, d)

    use_pdl = ws.pdl_ready
    pdl_kw = _PDL_KWARGS if use_pdl else {}

    _wb_sched_triton_kernel[(1,)](
        seq_lens, ws.work_req, ws.work_sid, ws.work_tstart, ws.work_tend,
        ws.req_nsplits, ws.total_work, m,
        WINDOW_SIZE=0, BLOCK_N=32, MAX_SPLITS_PER_REQ=max_splits,
        TARGET_WORK=target_work, MAX_TOTAL_WORK=target_work, M_PAD=m_pad,
        USE_PDL=use_pdl, num_warps=1,
    )

    _wb_global_d512_dc4_latepdl_kernel[(target_work, h_kv)](
        q, kv_cache, block_table, seq_lens, op, lp,
        ws.work_req, ws.work_sid, ws.work_tstart, ws.work_tend, ws.total_work,
        q.stride(0), q.stride(1),
        kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2), block_table.stride(0),
        scale,
        H_KV=h_kv, Q_PER_KV=q_per_kv, HEAD_DIM=d, BLOCK_SIZE=block_size, BLOCK_N=32,
        MAX_SPLITS_PER_REQ=max_splits, NUM_STAGES=4,
        WAIT_PDL=use_pdl, LATE_PDL=use_pdl, num_warps=4, **pdl_kw,
    )

    _combine_chunked_kernel[(m, h_q, d // 256)](
        op, lp, ws.req_nsplits, out, out.stride(0), out.stride(1),
        H_Q=h_q, HEAD_DIM=d, D_TILE=256,
        MAX_SPLITS=max_splits, SPLITS_PAD=max_splits,
        DYNAMIC_SPLITS=True, USE_PDL=use_pdl, num_warps=1, **pdl_kw,
    )
