"""Wave-5 Hopper SM90 Native CUDA Decode Attention for Gemma 4 26B-A4B TP=2.

Exact bf16 Q/KV + fp32 softmax/accumulation, deterministic, CUDA-graph safe, zero-seq & NaN safe,
supporting arbitrary 4D KV-cache strides [num_blocks, H_kv, block_size, 2*D] (stride(3) == 1) and
block_size in (16, 32, 64, 128):
  1. Unified SM90 CUDA Sliding D=256 (25L, H_q=8, H_kv=4, window=1024, ALL M=1..64, zero Triton JIT):
     0-spill 64-reg bat2 splits (M<=16) and 80-reg 24-warp/SM pipelined pbat2 / bat4 schedules
     (M=17..20 sp=3 pbat2, M=21..33 sp=1 NW=24 pbat2, M=34..49 sp=2 NW=8 pbat2, M=50..64 sp=1 NW=12 bat4).
  2. SM90 CUDA Global D=512 K==V w_k-Absorb (5L, H_q=8, H_kv=1, partial_rotary_factor=0.25):
     `mma.sync.m16n8k16` + 3-stage `cp.async.cg` + XOR-swizzled SMEM + `ldmatrix` + vectorized `float2`
     QK reduction + branchless SFU `ex2.approx.ftz.f32` + inline 2-warp WB scheduler + Hopper PDL combine.
     Exploits Gemma 4 NeoX RoPE (rot=[0:64],[256:320]; unrot=[64:256],[320:512] -> -37.5% HBM), plus full K+V.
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
from _common import env_flag, is_sm90_plus

_CUDA_EXT = None
_CUDA_EXT_FAILED = False

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#include <math.h>

static constexpr float LOG2E_F = 1.4426950408889634f;

__device__ __forceinline__ float fast_exp2f(float x) {
    float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r;
}
__device__ __forceinline__ float fast_log2f(float x) {
    float r; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r;
}
__device__ __forceinline__ uint4 ld_cs_v4(const void* p) {
    uint4 v; asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ float ld_cg_f32(const float* p) {
    float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v;
}
__device__ __forceinline__ float4 ld_cg_f4(const float* p) {
    float4 v; asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ void cp_async_cg_16(uint32_t dst, const void* src, int sz) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void pdl_launch_dep() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void mma_m16n8k16_top8(float& d0, float& d1, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
    float j2 = 0.f, j3 = 0.f; uint32_t z = 0u;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(j2), "+f"(j3) : "r"(a0), "r"(z), "r"(a2), "r"(z), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 pack_bf16x8(const float (&f)[8]) {
    uint4 u; auto* b2 = reinterpret_cast<__nv_bfloat162*>(&u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) b2[i] = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
    return u;
}
__device__ __forceinline__ void dot_bf16x8(uint4 ku, uint4 q0u, uint4 q1u, float& d0, float& d1) {
    const auto *kb = reinterpret_cast<const __nv_bfloat162*>(&ku),
               *q0b = reinterpret_cast<const __nv_bfloat162*>(&q0u),
               *q1b = reinterpret_cast<const __nv_bfloat162*>(&q1u);
    d0 = 0.f; d1 = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 kf = __bfloat1622float2(kb[i]), q0f = __bfloat1622float2(q0b[i]), q1f = __bfloat1622float2(q1b[i]);
        d0 = fmaf(kf.x, q0f.x, fmaf(kf.y, q0f.y, d0));
        d1 = fmaf(kf.x, q1f.x, fmaf(kf.y, q1f.y, d1));
    }
}
__device__ __forceinline__ void acc_v1(uint4 vu, float a0, float p0, float a1, float p1, float (&o0)[8], float (&o1)[8]) {
    const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&vu);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 vf = __bfloat1622float2(vb[i]);
        o0[2*i] = fmaf(p0, vf.x, o0[2*i] * a0); o0[2*i+1] = fmaf(p0, vf.y, o0[2*i+1] * a0);
        o1[2*i] = fmaf(p1, vf.x, o1[2*i] * a1); o1[2*i+1] = fmaf(p1, vf.y, o1[2*i+1] * a1);
    }
}
__device__ __forceinline__ void acc_v2(
    uint4 v0u, uint4 v1u, float a0, float p0a, float p0b, float a1, float p1a, float p1b, float (&o0)[8], float (&o1)[8]
) {
    const auto *v0b = reinterpret_cast<const __nv_bfloat162*>(&v0u), *v1b = reinterpret_cast<const __nv_bfloat162*>(&v1u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(v0b[i]), f1 = __bfloat1622float2(v1b[i]);
        o0[2*i]   = fmaf(p0b, f1.x, fmaf(p0a, f0.x, o0[2*i]   * a0));
        o0[2*i+1] = fmaf(p0b, f1.y, fmaf(p0a, f0.y, o0[2*i+1] * a0));
        o1[2*i]   = fmaf(p1b, f1.x, fmaf(p1a, f0.x, o1[2*i]   * a1));
        o1[2*i+1] = fmaf(p1b, f1.y, fmaf(p1a, f0.y, o1[2*i+1] * a1));
    }
}
__device__ __forceinline__ void step_v1(
    uint4 k0, uint4 v0, uint4 q0_u, uint4 q1_u, float scale_log2,
    float& m0, float& l0, float& m1, float& l1, float (&acc0)[8], float (&acc1)[8]
) {
    float d0, d1; dot_bf16x8(k0, q0_u, q1_u, d0, d1);
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        d0 += __shfl_xor_sync(0xffffffffu, d0, mask); d1 += __shfl_xor_sync(0xffffffffu, d1, mask);
    }
    d0 *= scale_log2; d1 *= scale_log2;
    float m0n = fmaxf(m0, d0), a0 = (l0 == 0.f) ? 0.f : exp2f(m0 - m0n), p0 = exp2f(d0 - m0n);
    l0 = l0 * a0 + p0; m0 = m0n;
    float m1n = fmaxf(m1, d1), a1 = (l1 == 0.f) ? 0.f : exp2f(m1 - m1n), p1 = exp2f(d1 - m1n);
    l1 = l1 * a1 + p1; m1 = m1n;
    acc_v1(v0, a0, p0, a1, p1, acc0, acc1);
}
__device__ __forceinline__ void step_v2(
    uint4 k0, uint4 v0, uint4 k1, uint4 v1, uint4 q0_u, uint4 q1_u, float scale_log2,
    float& m0, float& l0, float& m1, float& l1, float (&acc0)[8], float (&acc1)[8]
) {
    float d0a, d1a, d0b, d1b;
    dot_bf16x8(k0, q0_u, q1_u, d0a, d1a); dot_bf16x8(k1, q0_u, q1_u, d0b, d1b);
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        d0a += __shfl_xor_sync(0xffffffffu, d0a, mask); d1a += __shfl_xor_sync(0xffffffffu, d1a, mask);
        d0b += __shfl_xor_sync(0xffffffffu, d0b, mask); d1b += __shfl_xor_sync(0xffffffffu, d1b, mask);
    }
    d0a *= scale_log2; d1a *= scale_log2; d0b *= scale_log2; d1b *= scale_log2;
    float m0n = fmaxf(m0, fmaxf(d0a, d0b)), a0 = (l0 == 0.f) ? 0.f : exp2f(m0 - m0n);
    float p0a = exp2f(d0a - m0n), p0b = exp2f(d0b - m0n);
    l0 = l0 * a0 + p0a + p0b; m0 = m0n;
    float m1n = fmaxf(m1, fmaxf(d1a, d1b)), a1 = (l1 == 0.f) ? 0.f : exp2f(m1 - m1n);
    float p1a = exp2f(d1a - m1n), p1b = exp2f(d1b - m1n);
    l1 = l1 * a1 + p1a + p1b; m1 = m1n;
    acc_v2(v0, v1, a0, p0a, p0b, a1, p1a, p1b, acc0, acc1);
}
__device__ __forceinline__ void step_v4(
    uint4 k0, uint4 v0, uint4 k1, uint4 v1, uint4 k2, uint4 v2, uint4 k3, uint4 v3,
    uint4 q0_u, uint4 q1_u, float scale_log2,
    float& m0, float& l0, float& m1, float& l1, float (&acc0)[8], float (&acc1)[8]
) {
    float d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
    dot_bf16x8(k0, q0_u, q1_u, d0a, d1a); dot_bf16x8(k1, q0_u, q1_u, d0b, d1b);
    dot_bf16x8(k2, q0_u, q1_u, d0c, d1c); dot_bf16x8(k3, q0_u, q1_u, d0d, d1d);
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        d0a += __shfl_xor_sync(0xffffffffu, d0a, mask); d1a += __shfl_xor_sync(0xffffffffu, d1a, mask);
        d0b += __shfl_xor_sync(0xffffffffu, d0b, mask); d1b += __shfl_xor_sync(0xffffffffu, d1b, mask);
        d0c += __shfl_xor_sync(0xffffffffu, d0c, mask); d1c += __shfl_xor_sync(0xffffffffu, d1c, mask);
        d0d += __shfl_xor_sync(0xffffffffu, d0d, mask); d1d += __shfl_xor_sync(0xffffffffu, d1d, mask);
    }
    d0a *= scale_log2; d1a *= scale_log2; d0b *= scale_log2; d1b *= scale_log2;
    d0c *= scale_log2; d1c *= scale_log2; d0d *= scale_log2; d1d *= scale_log2;
    float m0n = fmaxf(m0, fmaxf(fmaxf(d0a, d0b), fmaxf(d0c, d0d)));
    float a0 = (l0 == 0.f) ? 0.f : exp2f(m0 - m0n);
    float p0a = exp2f(d0a - m0n), p0b = exp2f(d0b - m0n), p0c = exp2f(d0c - m0n), p0d = exp2f(d0d - m0n);
    l0 = l0 * a0 + p0a + p0b + p0c + p0d; m0 = m0n;
    float m1n = fmaxf(m1, fmaxf(fmaxf(d1a, d1b), fmaxf(d1c, d1d)));
    float a1 = (l1 == 0.f) ? 0.f : exp2f(m1 - m1n);
    float p1a = exp2f(d1a - m1n), p1b = exp2f(d1b - m1n), p1c = exp2f(d1c - m1n), p1d = exp2f(d1d - m1n);
    l1 = l1 * a1 + p1a + p1b + p1c + p1d; m1 = m1n;
    acc_v2(v0, v1, a0, p0a, p0b, a1, p1a, p1b, acc0, acc1);
    acc_v2(v2, v3, 1.f, p0c, p0d, 1.f, p1c, p1d, acc0, acc1);
}
template <int R> __device__ __forceinline__ void cp_async_tile(
    uint32_t dst_u32, const __nv_bfloat16* gbase, int64_t stride_t, int r0, int r_step, int col, int row_stride_u4, int tok_base, int seq_len
) {
    #pragma unroll
    for (int it = 0; it < R; ++it) {
        int r = r0 + it * r_step, valid = (tok_base + r < seq_len);
        cp_async_cg_16(dst_u32 + ((uint32_t)(r * row_stride_u4 + (col ^ (r & 7))) << 4),
                       valid ? (const void*)(gbase + (int64_t)r * stride_t) : (const void*)gbase, valid ? 16 : 0);
    }
}

// ============================================================================
// 1. Unified Sliding D=256 Kernel (0 spills across all 5 instantiations, M=1..64)
//    MODE 0: 64-reg bat2 (NW=16, 32 split for M<=16)
//    MODE 1: 80-reg 24-warp/SM bat4 (NW=12 sp=1 for M=50..64)
//    MODE 2: 80-reg 24-warp/SM software-pipelined pbat2 (NW=24 sp=1 M=21..33; NW=8 sp=2/3 M=17..20, 34..49)
// ============================================================================
template <int NUM_WARPS, bool IS_SPLIT, int MIN_BLKS, int MODE>
__global__ void __launch_bounds__(NUM_WARPS * 32, MIN_BLKS)
sliding_d256_bat2_kernel(
    const __nv_bfloat16* __restrict__ q_ptr, const __nv_bfloat16* __restrict__ kv_ptr,
    const int32_t* __restrict__ bt_ptr, const int32_t* __restrict__ seq_lens_ptr,
    __nv_bfloat16* __restrict__ out_ptr, float* __restrict__ out_partial_ptr,
    float* __restrict__ lse_partial_ptr, int32_t* __restrict__ done_cnt_ptr,
    int64_t stride_qb, int64_t stride_qh, int64_t stride_ob, int64_t stride_oh,
    int64_t stride_kv_b, int64_t stride_kv_h, int64_t stride_kv_t,
    int stride_btb, int H_kv, int bs_shift, int bs_mask, int window_size, int num_splits, float scale_log2
) {
    const int b = blockIdx.x, kv_h = blockIdx.y, split_id = IS_SPLIT ? blockIdx.z : 0;
    const int seq_len = seq_lens_ptr[b];
    const int win_start = (window_size > 0 && seq_len > window_size) ? (seq_len - window_size) : 0;
    int tok_start = win_start, tok_end = seq_len;
    if constexpr (IS_SPLIT) {
        int chunk = (((seq_len - win_start) + num_splits - 1) / num_splits + 15) / 16 * 16;
        tok_start = win_start + split_id * chunk;
        tok_end = min(tok_start + chunk, seq_len);
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int H_q = H_kv * 2, h0 = kv_h * 2, h1 = h0 + 1, bh0 = b * H_q + h0, bh1 = bh0 + 1;
    __shared__ float s_m[2][NUM_WARPS], s_l[2][NUM_WARPS];
    __shared__ int s_is_last;

    if (tok_start >= tok_end) {
        if constexpr (!IS_SPLIT) {
            if (warp == 0) {
                uint4 z = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(out_ptr + (int64_t)b * stride_ob + (int64_t)h0 * stride_oh)[lane] = z;
                reinterpret_cast<uint4*>(out_ptr + (int64_t)b * stride_ob + (int64_t)h1 * stride_oh)[lane] = z;
            }
            return;
        } else if (threadIdx.x == 0) {
            lse_partial_ptr[(int64_t)bh0 * num_splits + split_id] = -INFINITY;
            lse_partial_ptr[(int64_t)bh1 * num_splits + split_id] = -INFINITY;
        }
    } else {
        const uint4 q0_u = reinterpret_cast<const uint4*>(q_ptr + (int64_t)b * stride_qb + (int64_t)h0 * stride_qh)[lane];
        const uint4 q1_u = reinterpret_cast<const uint4*>(q_ptr + (int64_t)b * stride_qb + (int64_t)h1 * stride_qh)[lane];
        const int32_t* bt_row = bt_ptr + (int64_t)b * stride_btb;
        const int t_init = tok_start + warp;
        float acc0[8] = {}, acc1[8] = {}, m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

        int t = t_init;
        if constexpr (MODE == 0 || MODE == 1) {
            // Single-base pointer (zero extra base-reg pressure in 64r bat2 & 80r NW=12 bat4)
            const bool const_off = ((NUM_WARPS & bs_mask) == 0);
            const __nv_bfloat16* kv_h_base = kv_ptr + (int64_t)kv_h * stride_kv_h + lane * 8
                + (const_off ? (int64_t)(t_init & bs_mask) * stride_kv_t : 0);
            auto tok_ptr = [&](int tt) -> const __nv_bfloat16* {
                const __nv_bfloat16* p = kv_h_base + (int64_t)__ldg(&bt_row[tt >> bs_shift]) * stride_kv_b;
                if (!const_off) p += (int64_t)(tt & bs_mask) * stride_kv_t;
                return p;
            };
            if constexpr (MODE == 1) {
                while (t + 3 * NUM_WARPS < tok_end) {
                    const __nv_bfloat16 *p0 = tok_ptr(t), *p1 = tok_ptr(t + NUM_WARPS);
                    const __nv_bfloat16 *p2 = tok_ptr(t + 2 * NUM_WARPS), *p3 = tok_ptr(t + 3 * NUM_WARPS);
                    uint4 k0 = ld_cs_v4(p0), v0 = ld_cs_v4(p0 + 256), k1 = ld_cs_v4(p1), v1 = ld_cs_v4(p1 + 256);
                    uint4 k2 = ld_cs_v4(p2), v2 = ld_cs_v4(p2 + 256), k3 = ld_cs_v4(p3), v3 = ld_cs_v4(p3 + 256);
                    t += 4 * NUM_WARPS;
                    step_v4(k0, v0, k1, v1, k2, v2, k3, v3, q0_u, q1_u, scale_log2, m0, l0, m1, l1, acc0, acc1);
                }
            }
            while (t + NUM_WARPS < tok_end) {
                const __nv_bfloat16 *pa = tok_ptr(t), *pb = tok_ptr(t + NUM_WARPS);
                uint4 k0 = ld_cs_v4(pa), v0 = ld_cs_v4(pa + 256), k1 = ld_cs_v4(pb), v1 = ld_cs_v4(pb + 256);
                t += 2 * NUM_WARPS;
                step_v2(k0, v0, k1, v1, q0_u, q1_u, scale_log2, m0, l0, m1, l1, acc0, acc1);
            }
            if (t < tok_end) {
                const __nv_bfloat16* pa = tok_ptr(t);
                step_v1(ld_cs_v4(pa), ld_cs_v4(pa + 256), q0_u, q1_u, scale_log2, m0, l0, m1, l1, acc0, acc1);
            }
        } else {
            // MODE 2: Software-pipelined bat2 (pbat2) with pair_const hoisting (NW=8 split & NW=24 sp=1)
            const bool pair_const = (((2 * NUM_WARPS) & bs_mask) == 0);
            const __nv_bfloat16* kv_h_base = kv_ptr + (int64_t)kv_h * stride_kv_h + lane * 8;
            const __nv_bfloat16* base_a = kv_h_base + (pair_const ? (int64_t)(t_init & bs_mask) * stride_kv_t : 0);
            const __nv_bfloat16* base_b = kv_h_base + (pair_const ? (int64_t)((t_init + NUM_WARPS) & bs_mask) * stride_kv_t : 0);
            auto ptr_a = [&](int tt) -> const __nv_bfloat16* {
                const __nv_bfloat16* p = base_a + (int64_t)__ldg(&bt_row[tt >> bs_shift]) * stride_kv_b;
                if (!pair_const) p += (int64_t)(tt & bs_mask) * stride_kv_t;
                return p;
            };
            auto ptr_b = [&](int tt) -> const __nv_bfloat16* {
                const __nv_bfloat16* p = base_b + (int64_t)__ldg(&bt_row[tt >> bs_shift]) * stride_kv_b;
                if (!pair_const) p += (int64_t)(tt & bs_mask) * stride_kv_t;
                return p;
            };
            if (t + NUM_WARPS < tok_end) {
                const __nv_bfloat16 *pa = ptr_a(t), *pb = ptr_b(t + NUM_WARPS);
                uint4 k0 = ld_cs_v4(pa), v0 = ld_cs_v4(pa + 256), k1 = ld_cs_v4(pb), v1 = ld_cs_v4(pb + 256);
                t += 2 * NUM_WARPS;
                while (t + NUM_WARPS < tok_end) {
                    const __nv_bfloat16 *npa = ptr_a(t), *npb = ptr_b(t + NUM_WARPS);
                    uint4 nk0 = ld_cs_v4(npa), nv0 = ld_cs_v4(npa + 256), nk1 = ld_cs_v4(npb), nv1 = ld_cs_v4(npb + 256);
                    t += 2 * NUM_WARPS;
                    step_v2(k0, v0, k1, v1, q0_u, q1_u, scale_log2, m0, l0, m1, l1, acc0, acc1);
                    k0 = nk0; v0 = nv0; k1 = nk1; v1 = nv1;
                }
                step_v2(k0, v0, k1, v1, q0_u, q1_u, scale_log2, m0, l0, m1, l1, acc0, acc1);
            }
            if (t < tok_end) {
                const __nv_bfloat16* pa = ptr_a(t);
                step_v1(ld_cs_v4(pa), ld_cs_v4(pa + 256), q0_u, q1_u, scale_log2, m0, l0, m1, l1, acc0, acc1);
            }
        }

        extern __shared__ float s_acc_flat[];
        if (lane == 0) { s_m[0][warp] = m0; s_l[0][warp] = l0; s_m[1][warp] = m1; s_l[1][warp] = l1; }
        auto s_acc_at = [&](int qi, int w, int i) -> float& { return s_acc_flat[(((qi * NUM_WARPS + w) * 8 + i) * 32) + lane]; };
        #pragma unroll
        for (int i = 0; i < 8; ++i) { s_acc_at(0, warp, i) = acc0[i]; s_acc_at(1, warp, i) = acc1[i]; }
        __syncthreads();

        auto merge_range = [&](int qi, int w0, int cnt, float& gm, float& gl, float (&out_f)[8]) {
            gm = -INFINITY; gl = 0.f;
            #pragma unroll
            for (int k = 0; k < cnt; ++k) if (s_l[qi][w0 + k] > 0.f) gm = fmaxf(gm, s_m[qi][w0 + k]);
            if (gm > -INFINITY) {
                #pragma unroll
                for (int k = 0; k < cnt; ++k) {
                    float lw = s_l[qi][w0 + k];
                    if (lw > 0.f) {
                        float sc = exp2f(s_m[qi][w0 + k] - gm); gl += lw * sc;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) out_f[i] = fmaf(sc, s_acc_at(qi, w0 + k, i), out_f[i]);
                    }
                }
            }
        };

        constexpr int GRP = (NUM_WARPS == 12) ? 3 : ((NUM_WARPS >= 16) ? 4 : 1);
        constexpr int STAGE1_W = NUM_WARPS / GRP;
        if constexpr (GRP > 1) {
            float gm1 = -INFINITY, gl1 = 0.f, r_f[8] = {};
            int qi = (warp < STAGE1_W) ? 0 : 1, g = warp - qi * STAGE1_W;
            if (warp < 2 * STAGE1_W) merge_range(qi, g * GRP, GRP, gm1, gl1, r_f);
            __syncthreads();
            if (warp < 2 * STAGE1_W) {
                if (lane == 0) { s_m[qi][g] = gm1; s_l[qi][g] = gl1; }
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_acc_at(qi, g, i) = r_f[i];
            }
            __syncthreads();
        }

        if (warp < 2) {
            int qi = warp, bh = (qi == 0) ? bh0 : bh1, h_loc = (qi == 0) ? h0 : h1;
            float gm, gl, out_f[8] = {};
            merge_range(qi, 0, STAGE1_W, gm, gl, out_f);
            if (gm == -INFINITY) {
                if constexpr (!IS_SPLIT) reinterpret_cast<uint4*>(out_ptr + (int64_t)b * stride_ob + (int64_t)h_loc * stride_oh)[lane] = make_uint4(0,0,0,0);
                else if (lane == 0) lse_partial_ptr[(int64_t)bh * num_splits + split_id] = -INFINITY;
            } else {
                float inv_gl = 1.f / gl;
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

    if constexpr (IS_SPLIT) {
        __syncthreads(); __threadfence();
        int cidx = b * H_kv + kv_h;
        if (threadIdx.x == 0) s_is_last = (atomicAdd(&done_cnt_ptr[cidx], 1) + 1 == num_splits);
        __syncthreads();
        if (!s_is_last) return;
        if (threadIdx.x == 0) done_cnt_ptr[cidx] = 0;

        if (warp < 2) {
            int qi = warp, bh = (qi == 0) ? bh0 : bh1, h_loc = (qi == 0) ? h0 : h1;
            __nv_bfloat16* o_dst = out_ptr + (int64_t)b * stride_ob + (int64_t)h_loc * stride_oh + lane * 8;
            const float* lse_row = lse_partial_ptr + (int64_t)bh * num_splits;
            float my_lse = (lane < num_splits) ? ld_cg_f32(&lse_row[lane]) : -INFINITY, m_max = my_lse;
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, mask));
            if (m_max == -INFINITY) { reinterpret_cast<uint4*>(o_dst)[0] = make_uint4(0,0,0,0); }
            else {
                float my_w = (lane < num_splits && my_lse > -INFINITY) ? exp2f(my_lse - m_max) : 0.f, w_sum = my_w;
                #pragma unroll
                for (int mask = 16; mask >= 1; mask >>= 1) w_sum += __shfl_xor_sync(0xffffffffu, w_sum, mask);
                float my_wn = my_w / w_sum, acc[8] = {};
                const float* op_base = out_partial_ptr + (int64_t)bh * num_splits * 256 + lane * 8;
                for (int s = 0; s < num_splits; ++s) {
                    float ws = __shfl_sync(0xffffffffu, my_wn, s);
                    if (ws > 0.f) {
                        const float* p = op_base + (int64_t)s * 256;
                        float4 a = ld_cg_f4(p), b4 = ld_cg_f4(p + 4);
                        acc[0] = fmaf(ws, a.x, acc[0]); acc[1] = fmaf(ws, a.y, acc[1]);
                        acc[2] = fmaf(ws, a.z, acc[2]); acc[3] = fmaf(ws, a.w, acc[3]);
                        acc[4] = fmaf(ws, b4.x, acc[4]); acc[5] = fmaf(ws, b4.y, acc[5]);
                        acc[6] = fmaf(ws, b4.z, acc[6]); acc[7] = fmaf(ws, b4.w, acc[7]);
                    }
                }
                reinterpret_cast<uint4*>(o_dst)[0] = pack_bf16x8(acc);
            }
        }
    }
}

// ============================================================================
// 2. Native SM90 CUDA Global D=512 K==V w_k-Absorb (MMA + 3-stage cp.async + float2 s_qk + SFU ex2 + PDL)
//    4 warps (128 threads), 128 dims/warp, BLOCK_N=16 (always 1 KV block!), 0 spills!
// ============================================================================
template <int NUM_STAGES, bool K_EQ_V, int MIN_BLKS>
__global__ void __launch_bounds__(128, MIN_BLKS)
global_d512_wb_keqv_kernel(
    const __nv_bfloat16* __restrict__ q_ptr, const __nv_bfloat16* __restrict__ wk_ptr,
    const __nv_bfloat16* __restrict__ kv_ptr, const int32_t* __restrict__ bt_ptr,
    const int32_t* __restrict__ seq_lens_ptr, __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ out_partial_ptr, float* __restrict__ lse_partial_ptr,
    int32_t* __restrict__ req_nsplits_ptr,
    int64_t stride_qb, int64_t stride_qh, int64_t stride_ob, int64_t stride_oh,
    int64_t stride_kv_b, int64_t stride_kv_t, int stride_btb,
    int M, int bs_shift_m4, int bs_tiles_mask, int max_splits, int target_work, float scale_log2
) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    constexpr int V_STAGE = 16384, K_STAGE = K_EQ_V ? 4096 : 16384, STAGE_BYTES = V_STAGE + K_STAGE;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, groupID = lane >> 2, tid4 = lane & 3, wid = blockIdx.x;

    // Inline 2-warp Work-Balanced Scheduler (M <= 64, guaranteed convergence, ZERO extra launch!)
    __shared__ int s_sched[8], s_wsum[2];
    {
        auto sum64 = [&](int v) {
            if (tid < 64) {
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
                if (lane == 0) s_wsum[warp] = v;
            }
            __syncthreads();
            return s_wsum[0] + s_wsum[1];
        };
        int my_sl = (tid < M) ? __ldg(&seq_lens_ptr[tid]) : 0;
        int my_nt = (my_sl > 0) ? ((my_sl + 15) >> 4) : 0;
        int tps = max(1, (sum64(my_nt) + target_work - 1) / target_work), my_ns = 0;
        for (int it = 0; it < 6; ++it) {
            my_ns = (tid < M) ? ((my_nt > 0) ? min(max_splits, (my_nt + tps - 1) / tps) : 1) : 0;
            int tot = sum64(my_ns);
            if (tot <= target_work) break;
            tps = max((tps * tot + target_work - 1) / target_work, tps + max(1, tps >> 2));
            if (it == 5) my_ns = (tid < M) ? 1 : 0;
        }
        if (wid == 0 && tid < M) req_nsplits_ptr[tid] = (my_ns == 1) ? -1 : my_ns;

        int my_end = my_ns;
        if (tid < 64) {
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) { int v = __shfl_up_sync(0xffffffffu, my_end, off); if (lane >= off) my_end += v; }
            if (lane == 31 && warp == 0) s_wsum[0] = my_end;
        }
        __syncthreads();
        if (tid < 64) { if (warp == 1) my_end += s_wsum[0]; if (tid == 0) s_sched[7] = 0; }
        __syncthreads();
        if (tid < M) {
            int my_start = my_end - my_ns;
            if (wid >= my_start && wid < my_end) {
                int sid = wid - my_start, base_t = my_nt / my_ns, rem_t = my_nt - base_t * my_ns;
                int ts = sid * base_t + min(sid, rem_t);
                s_sched[0] = tid; s_sched[1] = sid; s_sched[2] = my_ns;
                s_sched[3] = ts; s_sched[4] = ts + base_t + (sid < rem_t); s_sched[5] = my_sl; s_sched[7] = 1;
            }
        }
        __syncthreads();
    }
    if (s_sched[7] == 0) { pdl_launch_dep(); return; }

    const int b0 = s_sched[0], tile_start = s_sched[3], tile_end = s_sched[4], seq_len = s_sched[5];
    if (tile_start >= tile_end) {
        uint2 z = make_uint2(0, 0);
        for (int h = 0; h < 8; ++h)
            reinterpret_cast<uint2*>(out_ptr + (int64_t)b0 * stride_ob + (int64_t)h * stride_oh + warp * 128)[lane] = z;
        pdl_launch_dep(); return;
    }

    // Load Q[b, 0..7, warp*128..+127] and absorb wk on unrotated dims [64:256] & [320:512]
    uint32_t q_a0[8], q_a2[8];
    const __nv_bfloat16* q_h_ptr = q_ptr + (int64_t)b0 * stride_qb + (int64_t)groupID * stride_qh + warp * 128;
    #pragma unroll
    for (int k16 = 0; k16 < 8; ++k16) {
        int d0 = k16 * 16 + tid4 * 2, d2 = d0 + 8;
        __nv_bfloat162 qv0 = *reinterpret_cast<const __nv_bfloat162*>(q_h_ptr + d0);
        __nv_bfloat162 qv2 = *reinterpret_cast<const __nv_bfloat162*>(q_h_ptr + d2);
        if constexpr (K_EQ_V) {
            if (!((warp == 0 || warp == 2) && (k16 < 4))) {
                float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(wk_ptr + warp * 128 + d0));
                float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(wk_ptr + warp * 128 + d2));
                float2 f0 = __bfloat1622float2(qv0), f2 = __bfloat1622float2(qv2);
                qv0 = __floats2bfloat162_rn(f0.x * w0.x, f0.y * w0.y);
                qv2 = __floats2bfloat162_rn(f2.x * w2.x, f2.y * w2.y);
            }
        }
        q_a0[k16] = *reinterpret_cast<const uint32_t*>(&qv0);
        q_a2[k16] = *reinterpret_cast<const uint32_t*>(&qv2);
    }

    const uint32_t smem_base = smem_u32(smem_raw);
    const int32_t* bt_row = bt_ptr + (int64_t)b0 * stride_btb;
    auto issue_stage = [&](int tile_idx, int stage) {
        const int t = threadIdx.x, w = t >> 5, ln = t & 31;
        const int v_r0 = ln >> 4, v_c = ln & 15, v_col = w * 128 + v_c * 8;
        uint32_t st_u32 = smem_base + (uint32_t)stage * STAGE_BYTES;
        int64_t phys = (int64_t)__ldg(&bt_row[tile_idx >> bs_shift_m4]);
        const __nv_bfloat16* tkv = kv_ptr + phys * stride_kv_b + (int64_t)((tile_idx & bs_tiles_mask) << 4) * stride_kv_t;
        int tbase = tile_idx << 4;
        cp_async_tile<8>(st_u32 + (uint32_t)w * 4096u, tkv + 512 + v_col, stride_kv_t, v_r0, 2, v_c, 16, tbase, seq_len);
        if constexpr (K_EQ_V) {
            int kr_half = t >> 6, kr_r0 = (t >> 3) & 7, kr_c = t & 7;
            cp_async_tile<2>(st_u32 + V_STAGE + (uint32_t)kr_half * 2048u, tkv + kr_half * 256 + kr_c * 8, stride_kv_t, kr_r0, 8, kr_c, 8, tbase, seq_len);
        } else {
            cp_async_tile<8>(st_u32 + V_STAGE + (uint32_t)w * 4096u, tkv + v_col, stride_kv_t, v_r0, 2, v_c, 16, tbase, seq_len);
        }
        cp_async_commit();
    };

    const int prime = min(NUM_STAGES - 1, tile_end - tile_start);
    for (int s = 0; s < prime; ++s) issue_stage(tile_start + s, s);

    float o_acc[16][2];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { o_acc[i][0] = 0.f; o_acc[i][1] = 0.f; }
    float m_i = -INFINITY, l_i = 0.f;
    float2* s_qk2 = reinterpret_cast<float2*>(smem_raw + NUM_STAGES * STAGE_BYTES);
    int cur_stage = 0, next_stage = prime % NUM_STAGES;

    for (int cur_tile = tile_start; cur_tile < tile_end; ++cur_tile) {
        int next_tile = cur_tile + (NUM_STAGES - 1);
        if (next_tile < tile_end) {
            issue_stage(next_tile, next_stage);
            if (++next_stage == NUM_STAGES) next_stage = 0;
            cp_async_wait<NUM_STAGES - 1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int wp = threadIdx.x >> 5, ln = threadIdx.x & 31, gid = ln >> 2, t4 = ln & 3;
        const uint32_t st_u32 = smem_base + (uint32_t)cur_stage * STAGE_BYTES;
        if (++cur_stage == NUM_STAGES) cur_stage = 0;
        const uint32_t v_u32 = st_u32 + (uint32_t)wp * 4096u;
        const uint32_t k_u32 = st_u32 + V_STAGE + (K_EQ_V ? (uint32_t)(wp >> 1) * 2048u : (uint32_t)wp * 4096u);
        const int ldm_r8 = ln & 7, ldm_m = (ln >> 3) & 1, ldm_r16 = ln & 15;
        const bool is_rot_w = K_EQ_V && (wp == 0 || wp == 2);

        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        #pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
            uint32_t b0l, b1l, b0h, b1h;
            int c = k16 * 2 + ldm_m, rl = ldm_r8, rh = ldm_r8 + 8;
            bool use_kr = is_rot_w && (k16 < 4);
            uint32_t src_u32 = use_kr ? k_u32 : (K_EQ_V ? v_u32 : k_u32);
            int rstr = use_kr ? 8 : 16;
            ldmatrix_x2(b0l, b1l, src_u32 + ((uint32_t)(rl * rstr + (c ^ (rl & 7))) << 4));
            ldmatrix_x2(b0h, b1h, src_u32 + ((uint32_t)(rh * rstr + (c ^ (rh & 7))) << 4));
            mma_m16n8k16_top8(s0, s1, q_a0[k16], q_a2[k16], b0l, b1l);
            mma_m16n8k16_top8(s2, s3, q_a0[k16], q_a2[k16], b0h, b1h);
        }

        // Vectorized float2 SMEM write & 4-warp reduction (4x LDS.64 instead of 8x LDS.32)
        float2* my_sqk2 = s_qk2 + (wp * 8 + gid) * 8;
        my_sqk2[t4]     = make_float2(s0, s1);
        my_sqk2[t4 + 4] = make_float2(s2, s3);
        __syncthreads();

        int o0 = gid * 8 + t4, o2 = o0 + 4, tbase = cur_tile << 4;
        float2 r0 = s_qk2[o0], r1 = s_qk2[64 + o0], r2 = s_qk2[128 + o0], r3 = s_qk2[192 + o0];
        float2 q0 = s_qk2[o2], q1 = s_qk2[64 + o2], q2 = s_qk2[128 + o2], q3 = s_qk2[192 + o2];
        s0 = (r0.x + r1.x + r2.x + r3.x) * scale_log2;
        s1 = (r0.y + r1.y + r2.y + r3.y) * scale_log2;
        s2 = (q0.x + q1.x + q2.x + q3.x) * scale_log2;
        s3 = (q0.y + q1.y + q2.y + q3.y) * scale_log2;
        if (tbase + 16 > seq_len) {
            int col0 = t4 * 2, col2 = col0 + 8;
            if (tbase + col0     >= seq_len) s0 = -INFINITY;
            if (tbase + col0 + 1 >= seq_len) s1 = -INFINITY;
            if (tbase + col2     >= seq_len) s2 = -INFINITY;
            if (tbase + col2 + 1 >= seq_len) s3 = -INFINITY;
        }

        float rmax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
        float m_new = fmaxf(m_i, rmax), alpha = (l_i == 0.f) ? 0.f : fast_exp2f(m_i - m_new);
        float p0 = fast_exp2f(s0 - m_new), p1 = fast_exp2f(s1 - m_new);
        float p2 = fast_exp2f(s2 - m_new), p3 = fast_exp2f(s3 - m_new);
        float psum = (p0 + p1) + (p2 + p3);
        psum += __shfl_xor_sync(0xffffffffu, psum, 1); psum += __shfl_xor_sync(0xffffffffu, psum, 2);
        l_i = l_i * alpha + psum; m_i = m_new;

        __nv_bfloat162 pb0 = __floats2bfloat162_rn(p0, p1), pb2 = __floats2bfloat162_rn(p2, p3);
        uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&pb0), pa2 = *reinterpret_cast<const uint32_t*>(&pb2);
        #pragma unroll
        for (int c8 = 0; c8 < 16; ++c8) {
            o_acc[c8][0] *= alpha; o_acc[c8][1] *= alpha;
            uint32_t bv0, bv1;
            ldmatrix_x2_trans(bv0, bv1, v_u32 + ((uint32_t)(ldm_r16 * 16 + (c8 ^ (ldm_r16 & 7))) << 4));
            mma_m16n8k16_top8(o_acc[c8][0], o_acc[c8][1], pa0, pa2, bv0, bv1);
        }
        __syncthreads();
    }

    const int b = s_sched[0], sid = s_sched[1], ns = s_sched[2];
    float inv_l = (l_i > 0.f) ? (1.f / l_i) : 0.f;
    float* o_smem = reinterpret_cast<float*>(smem_raw) + warp * 1024;
    #pragma unroll
    for (int c8 = 0; c8 < 16; ++c8) {
        int col = c8 * 8 + tid4 * 2;
        o_smem[groupID * 128 + col] = o_acc[c8][0] * inv_l;
        o_smem[groupID * 128 + col + 1] = o_acc[c8][1] * inv_l;
    }
    __syncwarp();

    if (ns == 1) {
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float* src = o_smem + h * 128 + lane * 4;
            uint2 pk; auto* b2 = reinterpret_cast<__nv_bfloat162*>(&pk);
            b2[0] = __floats2bfloat162_rn(src[0], src[1]); b2[1] = __floats2bfloat162_rn(src[2], src[3]);
            reinterpret_cast<uint2*>(out_ptr + (int64_t)b * stride_ob + (int64_t)h * stride_oh + warp * 128)[lane] = pk;
        }
    } else {
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            float* dst = out_partial_ptr + (((int64_t)b * 8 + h) * max_splits + sid) * 512 + warp * 128 + lane * 4;
            *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(o_smem + h * 128 + lane * 4);
        }
        if (warp == 0 && tid4 == 0)
            lse_partial_ptr[((int64_t)b * 8 + groupID) * max_splits + sid] = (l_i > 0.f) ? (m_i + fast_log2f(l_i)) : -INFINITY;
    }
    pdl_launch_dep();
}

__global__ void __launch_bounds__(128)
combine_cuda_d512_kernel(
    const float* __restrict__ op_ptr, const float* __restrict__ lp_ptr, const int32_t* __restrict__ req_ns,
    __nv_bfloat16* __restrict__ out_ptr, int64_t stride_ob, int64_t stride_oh, int H_q, int max_splits
) {
    const int b = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, lane = tid & 31, bh = b * H_q + h, d_off = tid * 4;
    pdl_wait();
    int ns = req_ns[b];
    if (ns < 0) return;

    __nv_bfloat16* o_dst = out_ptr + (int64_t)b * stride_ob + (int64_t)h * stride_oh + d_off;
    const float* lse_row = lp_ptr + (int64_t)bh * max_splits;
    float my_lse = (lane < ns) ? lse_row[lane] : -INFINITY, m_max = my_lse;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, mask));
    if (m_max == -INFINITY) { reinterpret_cast<uint2*>(o_dst)[0] = make_uint2(0, 0); return; }

    float my_w = (lane < ns && my_lse > -INFINITY) ? fast_exp2f(my_lse - m_max) : 0.f, w_sum = my_w;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) w_sum += __shfl_xor_sync(0xffffffffu, w_sum, mask);
    float my_wn = my_w / w_sum, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    const float* op_base = op_ptr + (int64_t)bh * max_splits * 512 + d_off;
    #pragma unroll 4
    for (int s = 0; s < ns; ++s) {
        float ws = __shfl_sync(0xffffffffu, my_wn, s);
        float4 v4 = *reinterpret_cast<const float4*>(op_base + (int64_t)s * 512);
        a0 = fmaf(ws, v4.x, a0); a1 = fmaf(ws, v4.y, a1); a2 = fmaf(ws, v4.z, a2); a3 = fmaf(ws, v4.w, a3);
    }
    uint2 u; auto* b2 = reinterpret_cast<__nv_bfloat162*>(&u);
    b2[0] = __floats2bfloat162_rn(a0, a1); b2[1] = __floats2bfloat162_rn(a2, a3);
    reinterpret_cast<uint2*>(o_dst)[0] = u;
}

// ============================================================================
// Launchers & Eager SMEM Warmup (MUST run before CUDAGraph capture!)
// ============================================================================
static inline int bs_to_shift(int bs) { return (bs == 16) ? 4 : ((bs == 32) ? 5 : ((bs == 64) ? 6 : 7)); }
template <typename K> void set_max_smem(K fn, size_t smem) {
    if (smem > 44 * 1024) cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
}

template <int NW, bool SPLIT, int MB, int MODE>
void run_sliding_k(
    const torch::Tensor& q, const torch::Tensor& kv, const torch::Tensor& bt, const torch::Tensor& sl,
    torch::Tensor& out, torch::Tensor& op, torch::Tensor& lp, torch::Tensor& done_cnt,
    int window_size, int num_splits, float scale
) {
    int M = q.size(0), H_kv = kv.size(1), bs = kv.size(2);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    constexpr size_t smem = (size_t)2 * NW * 8 * 32 * sizeof(float);
    sliding_d256_bat2_kernel<NW, SPLIT, MB, MODE><<<dim3(M, H_kv, num_splits), NW * 32, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr()),
        bt.data_ptr<int32_t>(), sl.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        SPLIT ? op.data_ptr<float>() : nullptr, SPLIT ? lp.data_ptr<float>() : nullptr,
        SPLIT ? done_cnt.data_ptr<int32_t>() : nullptr,
        q.stride(0), q.stride(1), out.stride(0), out.stride(1), kv.stride(0), kv.stride(1), kv.stride(2),
        bt.stride(0), H_kv, bs_to_shift(bs), bs - 1, window_size, num_splits, scale * LOG2E_F
    );
}

void launch_sliding_bat2(
    torch::Tensor q, torch::Tensor kv, torch::Tensor bt, torch::Tensor sl, torch::Tensor out,
    torch::Tensor op, torch::Tensor lp, torch::Tensor done_cnt, int win, int ns, int nw, float scale
) {
    if (nw == 24)      run_sliding_k<24, false, 1, 2>(q, kv, bt, sl, out, op, lp, done_cnt, win, 1,  scale);
    else if (nw == 12) run_sliding_k<12, false, 2, 1>(q, kv, bt, sl, out, op, lp, done_cnt, win, 1,  scale);
    else if (nw == 32) run_sliding_k<32, true,  1, 0>(q, kv, bt, sl, out, op, lp, done_cnt, win, ns, scale);
    else if (nw == 16) run_sliding_k<16, true,  2, 0>(q, kv, bt, sl, out, op, lp, done_cnt, win, ns, scale);
    else               run_sliding_k<8,  true,  3, 2>(q, kv, bt, sl, out, op, lp, done_cnt, win, ns, scale);
}

template <int STAGES, bool K_EQ_V>
void run_global_k(
    const torch::Tensor& q, const torch::Tensor& wk, const torch::Tensor& kv, const torch::Tensor& bt, const torch::Tensor& sl,
    torch::Tensor& out, torch::Tensor& op, torch::Tensor& lp, torch::Tensor& req_ns, int max_splits, int target_work, float scale
) {
    constexpr size_t smem = (size_t)STAGES * (16384 + (K_EQ_V ? 4096 : 16384)) + 2048;
    int M = q.size(0), bs = kv.size(2);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    global_d512_wb_keqv_kernel<STAGES, K_EQ_V, 3><<<dim3(target_work), 128, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), K_EQ_V ? reinterpret_cast<const __nv_bfloat16*>(wk.data_ptr()) : nullptr,
        reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr()), bt.data_ptr<int32_t>(), sl.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), op.data_ptr<float>(), lp.data_ptr<float>(), req_ns.data_ptr<int32_t>(),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1), kv.stride(0), kv.stride(2), bt.stride(0),
        M, bs_to_shift(bs) - 4, (bs >> 4) - 1, max_splits, target_work, scale * LOG2E_F
    );
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(M, 8); cfg.blockDim = dim3(128); cfg.stream = stream; cfg.attrs = &attr; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, combine_cuda_d512_kernel, op.data_ptr<float>(), lp.data_ptr<float>(),
                       req_ns.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                       out.stride(0), out.stride(1), 8, max_splits);
}

void launch_global_d512_cuda(
    torch::Tensor q, torch::Tensor wk, torch::Tensor kv, torch::Tensor bt, torch::Tensor sl,
    torch::Tensor out, torch::Tensor op, torch::Tensor lp, torch::Tensor req_ns,
    int max_splits, int target_work, float scale, bool k_eq_v
) {
    if (k_eq_v) run_global_k<3, true>(q, wk, kv, bt, sl, out, op, lp, req_ns, max_splits, target_work, scale);
    else        run_global_k<2, false>(q, wk, kv, bt, sl, out, op, lp, req_ns, max_splits, target_work, scale);
}

void warmup_smem() {
    set_max_smem(sliding_d256_bat2_kernel<32, true,  1, 0>, (size_t)2 * 32 * 8 * 32 * sizeof(float));
    set_max_smem(sliding_d256_bat2_kernel<24, false, 1, 2>, (size_t)2 * 24 * 8 * 32 * sizeof(float));
    set_max_smem(global_d512_wb_keqv_kernel<3, true,  3>,   (size_t)3 * 20480 + 2048);
    set_max_smem(global_d512_wb_keqv_kernel<2, false, 3>,   (size_t)2 * 32768 + 2048);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_sliding_bat2", &launch_sliding_bat2);
    m.def("launch_global_d512_cuda", &launch_global_d512_cuda);
    m.def("warmup_smem", &warmup_smem);
}
"""


def get_cuda_ext(*, allow_compile: bool = True):
    """Load (or compile once with multi-worker file lock) the SM90 CUDA attention extension."""
    global _CUDA_EXT, _CUDA_EXT_FAILED
    if _CUDA_EXT is not None:
        return _CUDA_EXT
    if _CUDA_EXT_FAILED or not allow_compile or torch.cuda.is_current_stream_capturing():
        return None
    if env_flag("HALO_ATTN_DISABLE_CUDA_EXT") or not is_sm90_plus():
        _CUDA_EXT_FAILED = True
        return None
    try:
        build_dir = Path(os.environ.get("HALO_ATTN_CUDA_BUILD_DIR", "/tmp/halo_gemma4_attn_v5_ext"))
        build_dir.mkdir(parents=True, exist_ok=True)
        with open(build_dir / ".build.lock", "w") as lf:
            if fcntl is not None:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                _CUDA_EXT = cpp_ext.load_inline(
                    name="halo_gemma4_attn_v5_ext",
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
    """Eagerly compile/load the CUDA extension and configure SMEM attributes before CUDA graph capture."""
    return get_cuda_ext(allow_compile=True) is not None


class DecodeAttnWorkspace:
    """Pre-allocated reusable workspace (CUDA-graph safe, zero per-call allocs)."""

    def __init__(
        self, device: torch.device, *, max_m: int = 64, max_hq: int = 8, max_splits: int = 32,
        max_d: int = 512, max_work: int = 384,
    ):  # fmt: skip
        self.device, self.max_m, self.max_hq, self.max_splits, self.max_d, self.max_work = (
            device, max_m, max_hq, max_splits, max_d, max_work,
        )  # fmt: skip
        self.out_partial = torch.empty(max_m * max_hq * max_splits * max_d, dtype=torch.float32, device=device)
        self.lse_partial = torch.empty(max_m * max_hq * max_splits, dtype=torch.float32, device=device)
        self.req_nsplits = torch.empty(max_m, dtype=torch.int32, device=device)
        self.done_cnt = torch.zeros(max_m * 4, dtype=torch.int32, device=device)

    def views(self, m: int, h_q: int, splits: int, d: int):
        return self.out_partial[: m * h_q * splits * d], self.lse_partial[: m * h_q * splits]


def _paged_attn_fallback(
    q: torch.Tensor, kv_cache: torch.Tensor, block_table: torch.Tensor, seq_lens: torch.Tensor,
    out: torch.Tensor, *, scale: float = 1.0, window_size: int = 0,
) -> None:  # fmt: skip
    """Compact exact PyTorch fallback used only when the SM90 CUDA extension is unavailable."""
    m, h_q, d = q.shape
    _, h_kv, bs, _ = kv_cache.shape
    q_per_kv = h_q // h_kv
    out.zero_()
    for b, sl in enumerate(seq_lens[:m].tolist()):
        if sl <= 0:
            continue
        ws = max(0, sl - window_size) if window_size > 0 else 0
        fb, lb = ws // bs, (sl + bs - 1) // bs
        g = kv_cache[block_table[b, fb:lb]].float().transpose(0, 1).reshape(h_kv, -1, 2 * d)
        ls, le = ws - fb * bs, sl - fb * bs
        k, v, qf = g[:, ls:le, :d], g[:, ls:le, d:], q[b].float()
        for kh in range(h_kv):
            qh = qf[kh * q_per_kv : (kh + 1) * q_per_kv]
            out[b, kh * q_per_kv : (kh + 1) * q_per_kv] = torch.matmul(
                torch.softmax(torch.matmul(qh, k[kh].T) * scale, dim=-1), v[kh]
            ).to(out.dtype)


_SLIDING_SCHEDULE = ((4, 8, 16), (8, 4, 32), (16, 4, 16), (20, 3, 8), (33, 1, 24), (49, 2, 8))


def _pick_cuda_sliding_cfg(m: int) -> tuple[int, int]:
    """Return (num_splits, num_warps) for unified CUDA sliding_d256_bat2_kernel across ALL M=1..64."""
    for hi, ns, nw in _SLIDING_SCHEDULE:
        if m <= hi:
            return ns, nw
    return 1, 12


def launch_sliding_d256(
    q: torch.Tensor, kv_cache: torch.Tensor, block_table: torch.Tensor, seq_lens: torch.Tensor,
    out: torch.Tensor, ws: DecodeAttnWorkspace, *, scale: float = 1.0, window_size: int = 1024, backend: str = "auto",
) -> None:  # fmt: skip
    """Launch unified SM90 CUDA Sliding D=256 decode attention across all M=1..64."""
    m, h_q, d = q.shape
    ext = get_cuda_ext(allow_compile=True) if backend != "ref" else None
    if ext is not None and h_q == kv_cache.shape[1] * 2 and d == 256 and m <= ws.max_m:
        num_splits, num_warps = _pick_cuda_sliding_cfg(m)
        op, lp = ws.views(m, h_q, num_splits, d) if num_splits > 1 else (ws.out_partial, ws.lse_partial)
        ext.launch_sliding_bat2(
            q, kv_cache, block_table, seq_lens, out, op, lp, ws.done_cnt,
            int(window_size), int(num_splits), int(num_warps), float(scale),
        )  # fmt: skip
        return
    _paged_attn_fallback(q, kv_cache, block_table, seq_lens, out, scale=scale, window_size=window_size)


launch_sliding_d256_v3 = launch_sliding_d256


def launch_wb_global_d512_keqv(q, k_norm_weight, kv_cache, block_table, seq_lens, out, ws, *, scale: float = 1.0):
    launch_wb_global_d512(q, kv_cache, block_table, seq_lens, out, ws, scale=scale, k_norm_weight=k_norm_weight)


def launch_wb_global_d512(
    q: torch.Tensor, kv_cache: torch.Tensor, block_table: torch.Tensor, seq_lens: torch.Tensor,
    out: torch.Tensor, ws: DecodeAttnWorkspace, *, scale: float = 1.0, k_norm_weight: Optional[torch.Tensor] = None,
) -> None:  # fmt: skip
    """Launch SM90 CUDA Global D=512 work-balanced decode attention (K==V w_k-Absorb or full K+V)."""
    m, h_q, d = q.shape
    ext = get_cuda_ext(allow_compile=True)
    if ext is not None and h_q == 8 and kv_cache.shape[1] == 1 and d == 512 and m <= ws.max_m and m <= 64:
        k_eq_v = k_norm_weight is not None
        max_splits, target_work = (32 if m <= 3 else 16), (132 if m <= 8 else 264)
        op, lp = ws.views(m, h_q, max_splits, d)
        ext.launch_global_d512_cuda(
            q, k_norm_weight if k_eq_v else q, kv_cache, block_table, seq_lens, out, op, lp, ws.req_nsplits,
            int(max_splits), int(target_work), float(scale), bool(k_eq_v),
        )  # fmt: skip
        return
    _paged_attn_fallback(q, kv_cache, block_table, seq_lens, out, scale=scale, window_size=0)
