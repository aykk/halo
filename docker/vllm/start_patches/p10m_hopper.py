"""Hopper SM90 MoE Decode & Prefill Champion (p10m_hopper) for Gemma 4 26B-A4B TP=2."""

from __future__ import annotations

try:
    import fcntl
except ImportError:
    fcntl = None
import os
from pathlib import Path
from typing import Optional

import _common as C
import torch
import torch.utils.cpp_extension as cpp_ext
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "p10m-hopper-sm90a-tma"
EXPERT_BINS, TOKENS, PAIRS = 128, 128, 1024
CONFIGS: list[dict] = [{"bm": 16, "bk1": 128, "s1": 5, "kl_stages": 4, "bc_sum": 256, "warps_s": 4, "pdl": True}]
_CUDA_EXT = None
_CUDA_EXT_FAILED = False

_M3_CUDA_SRC = r"""
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <map>
#include <tuple>

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint64_t make_wgmma_desc_128b(uint32_t smem_addr) {
    uint64_t d = (uint64_t)((smem_addr & 0x3FFFFu) >> 4);
    d |= (uint64_t)(1u) << 16;
    d |= (uint64_t)(64u) << 32;
    d |= (uint64_t)(1u) << 62;
    return d;
}
__device__ __forceinline__ void mbarrier_init(uint64_t* mbar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(mbar)), "r"(count));
}
__device__ __forceinline__ void mbarrier_expect_tx(uint64_t* mbar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(mbar)), "r"(bytes));
}
__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* mbar, uint32_t parity) {
    uint32_t a = smem_u32(mbar);
    asm volatile(
        "{\n\t.reg .pred P1;\n\tL_MW_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t@!P1 bra L_MW_%=;\n}\n"
        :: "r"(a), "r"(parity) : "memory"
    );
}
__device__ __forceinline__ void tma_load_2d_ef(void* dst, const CUtensorMap* tm, uint64_t* mb, int32_t c0, int32_t c1, uint64_t hint) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;\n"
        :: "r"(smem_u32(dst)), "l"(tm), "r"(smem_u32(mb)), "r"(c0), "r"(c1), "l"(hint) : "memory"
    );
}
__device__ __forceinline__ void cp_async_ca_16(uint32_t dst, const void* src, int sz) {
    asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_wait()   { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ float tanh_approx_f32(float x) { float y; asm volatile("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float to_bf16_f32(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ __nv_bfloat16 gelu_mul_bf16(float g_f, float u_f) {
    float gv = to_bf16_f32(g_f), uv = to_bf16_f32(u_f);
    float inner = 0.7978845608028654f * (gv + 0.044715f * gv * gv * gv);
    return __float2bfloat16(to_bf16_f32(0.5f * gv * (1.0f + tanh_approx_f32(inner))) * uv);
}
__device__ __forceinline__ void wgmma_m64n8k16(float (&d)[4], uint64_t da, uint64_t db) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]) : "l"(da),"l"(db)
    );
}
__device__ __forceinline__ void wgmma_m64n16k16(float (&d)[8], uint64_t da, uint64_t db) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1, 0, 0;\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]) : "l"(da),"l"(db)
    );
}
__device__ __forceinline__ void load_8x64_swiz128(
    uint8_t* dst_base, const __nv_bfloat16* gptr, int stride_m, const int32_t* s_idx, int cnt, int k0, int tid
) {
    if (tid < 64) {
        int rm = tid >> 3, cu = tid & 7, sc = cu ^ (rm & 7);
        uint32_t dst = smem_u32(dst_base + (rm * 8 + sc) * 16);
        if (rm < cnt) cp_async_ca_16(dst, gptr + (int64_t)s_idx[rm] * stride_m + k0 + cu * 8, 16);
        else cp_async_ca_16(dst, gptr, 0);
    }
}
__device__ __forceinline__ void load_16x64_swiz128(
    uint8_t* dst_base, const __nv_bfloat16* gptr, int stride_m, const int32_t* s_idx, int cnt, int k0, int tid
) {
    int rm = tid >> 3, cu = tid & 7, sc = cu ^ (rm & 7);
    uint32_t dst = smem_u32(dst_base + (rm * 8 + sc) * 16);
    if (rm < cnt) cp_async_ca_16(dst, gptr + (int64_t)s_idx[rm] * stride_m + k0 + cu * 8, 16);
    else cp_async_ca_16(dst, gptr, 0);
}

// Deterministic SM90a Decoupled W4_X2 Dual-TMA + Adaptive n8/n16 WGMMA MoE Gate/Up + GeLU-tanh*Up.
// W_STAGES=4 (64KB) + X_STAGES=2 (8KB) = 73,984B SMEM -> 3 CTAs/SM, 34 regs, 0 spills, early PDL.
__global__ __launch_bounds__(128, 3) void m3_w4x2_ep_kernel(
    const __nv_bfloat16* __restrict__ x_ptr, const __grid_constant__ CUtensorMap w13_tmap,
    __nv_bfloat16* __restrict__ act_ptr,
    const int32_t* __restrict__ ecount_ptr, const int32_t* __restrict__ epairs_ptr,
    const int32_t* __restrict__ bexp_ptr, const int32_t* __restrict__ boff_ptr, const int32_t* __restrict__ meta_ptr,
    int N, int K, int cap, int stride_xm, int stride_am, int bpe
) {
    pdl_launch();
    constexpr int W_STAGES = 4, PREFILL_W = 3, BH = 32, BK_SUB = 64, BK = 128;
    constexpr int W_BOX = BH * BK_SUB * 2, W_HALF_K = 2 * W_BOX, W_BYTES = 2 * W_HALF_K;
    constexpr int X_SUB = 16 * BK_SUB * 2, X_BYTES = 2 * X_SUB;
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem_w = smem_raw;
    uint8_t* smem_x = smem_w + W_STAGES * W_BYTES;
    uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_x + 2 * X_BYTES);
    int32_t* s_pair = reinterpret_cast<int32_t*>(mbar + W_STAGES);
    int32_t* s_tok = s_pair + 16;

    const int b = (int)blockIdx.x, t = (int)blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    uint64_t hint;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(hint));
    pdl_wait();
    if (b >= meta_ptr[0]) return;
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < W_STAGES; ++s) mbarrier_init(&mbar[s], 1);
    }
    const int e = bexp_ptr[b], b_off = (bpe == 1) ? 0 : boff_ptr[b];
    const int b_cnt = min(16, ecount_ptr[e] - b_off);
    const int rg = e * (2 * N) + t * BH, ru = rg + N;
    if (tid < b_cnt) { int p = epairs_ptr[e * cap + b_off + tid]; s_pair[tid] = p; s_tok[tid] = p >> 3; }
    __syncthreads();

    const uint64_t da_base = make_wgmma_desc_128b(smem_u32(smem_w));
    const uint64_t db_base = make_wgmma_desc_128b(smem_u32(smem_x));
    const int nk_total = K >> 7;
    auto issue_w = [&](int s, int k_step) {
        if (tid == 0) {
            int k0 = k_step * BK;
            uint8_t* dst = smem_w + s * W_BYTES;
            mbarrier_expect_tx(&mbar[s], W_BYTES);
            tma_load_2d_ef(dst, &w13_tmap, &mbar[s], k0, rg, hint);
            tma_load_2d_ef(dst + W_BOX, &w13_tmap, &mbar[s], k0, ru, hint);
            tma_load_2d_ef(dst + W_HALF_K, &w13_tmap, &mbar[s], k0 + BK_SUB, rg, hint);
            tma_load_2d_ef(dst + W_HALF_K + W_BOX, &w13_tmap, &mbar[s], k0 + BK_SUB, ru, hint);
        }
    };
    #pragma unroll
    for (int k = 0; k < PREFILL_W; ++k) issue_w(k, k);
    uint32_t phase_mask = 0u;
    int sw_cons = 0, sw_prod = PREFILL_W;

    if (b_cnt <= 8) {
        load_8x64_swiz128(smem_x, x_ptr, stride_xm, s_tok, b_cnt, 0, tid);
        load_8x64_swiz128(smem_x + X_SUB, x_ptr, stride_xm, s_tok, b_cnt, BK_SUB, tid);
        cp_async_commit();
        float acc[4] = {0.f};
        for (int ki = 0; ki < nk_total; ++ki) {
            int sw = sw_cons, sx = ki & 1;
            mbarrier_wait_parity(&mbar[sw], (phase_mask >> sw) & 1u);
            phase_mask ^= (1u << sw);
            sw_cons = (sw_cons + 1) & 3;
            cp_async_wait<0>();
            if (ki > 0) wgmma_wait<0>();
            __syncthreads();
            if (ki + 1 < nk_total) {
                uint8_t* xdst = smem_x + (sx ^ 1) * X_BYTES;
                load_8x64_swiz128(xdst, x_ptr, stride_xm, s_tok, b_cnt, (ki + 1) * BK, tid);
                load_8x64_swiz128(xdst + X_SUB, x_ptr, stride_xm, s_tok, b_cnt, (ki + 1) * BK + BK_SUB, tid);
            }
            cp_async_commit();
            if (ki + PREFILL_W < nk_total) { issue_w(sw_prod, ki + PREFILL_W); sw_prod = (sw_prod + 1) & 3; }
            wgmma_fence();
            uint64_t a0 = da_base + (uint64_t)sw * (W_BYTES >> 4);
            uint64_t b0 = db_base + (uint64_t)sx * (X_BYTES >> 4);
            #pragma unroll
            for (int ksub = 0; ksub < 4; ++ksub) wgmma_m64n8k16(acc, a0 + ksub * 2, b0 + ksub * 2);
            #pragma unroll
            for (int ksub = 0; ksub < 4; ++ksub) wgmma_m64n8k16(acc, a0 + (W_HALF_K >> 4) + ksub * 2, b0 + (X_SUB >> 4) + ksub * 2);
            wgmma_commit();
        }
        cp_async_wait<0>();
        wgmma_wait<0>();
        __syncthreads();
        float* s_gu = reinterpret_cast<float*>(smem_w);
        int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8, c0 = (lane & 3) * 2, half = r0 >> 5, rh0 = r0 & 31, rh1 = r1 & 31;
        s_gu[(half * 8 + c0 + 0) * 32 + rh0] = acc[0];
        s_gu[(half * 8 + c0 + 1) * 32 + rh0] = acc[1];
        s_gu[(half * 8 + c0 + 0) * 32 + rh1] = acc[2];
        s_gu[(half * 8 + c0 + 1) * 32 + rh1] = acc[3];
        __syncthreads();
        __nv_bfloat16* s_act = reinterpret_cast<__nv_bfloat16*>(s_gu + 2 * 8 * 32);
        for (int idx = tid; idx < b_cnt * 32; idx += 128) s_act[idx] = gelu_mul_bf16(s_gu[idx], s_gu[8 * 32 + idx]);
        __syncthreads();
        if (tid < b_cnt * 4) {
            int rm = tid >> 2, cu = tid & 3;
            reinterpret_cast<uint4*>(act_ptr + (int64_t)s_pair[rm] * stride_am + t * BH)[cu] =
                reinterpret_cast<const uint4*>(s_act + rm * 32)[cu];
        }
    } else {
        load_16x64_swiz128(smem_x, x_ptr, stride_xm, s_tok, b_cnt, 0, tid);
        load_16x64_swiz128(smem_x + X_SUB, x_ptr, stride_xm, s_tok, b_cnt, BK_SUB, tid);
        cp_async_commit();
        float acc[8] = {0.f};
        for (int ki = 0; ki < nk_total; ++ki) {
            int sw = sw_cons, sx = ki & 1;
            mbarrier_wait_parity(&mbar[sw], (phase_mask >> sw) & 1u);
            phase_mask ^= (1u << sw);
            sw_cons = (sw_cons + 1) & 3;
            cp_async_wait<0>();
            if (ki > 0) wgmma_wait<0>();
            __syncthreads();
            if (ki + 1 < nk_total) {
                uint8_t* xdst = smem_x + (sx ^ 1) * X_BYTES;
                load_16x64_swiz128(xdst, x_ptr, stride_xm, s_tok, b_cnt, (ki + 1) * BK, tid);
                load_16x64_swiz128(xdst + X_SUB, x_ptr, stride_xm, s_tok, b_cnt, (ki + 1) * BK + BK_SUB, tid);
            }
            cp_async_commit();
            if (ki + PREFILL_W < nk_total) { issue_w(sw_prod, ki + PREFILL_W); sw_prod = (sw_prod + 1) & 3; }
            wgmma_fence();
            uint64_t a0 = da_base + (uint64_t)sw * (W_BYTES >> 4);
            uint64_t b0 = db_base + (uint64_t)sx * (X_BYTES >> 4);
            #pragma unroll
            for (int ksub = 0; ksub < 4; ++ksub) wgmma_m64n16k16(acc, a0 + ksub * 2, b0 + ksub * 2);
            #pragma unroll
            for (int ksub = 0; ksub < 4; ++ksub) wgmma_m64n16k16(acc, a0 + (W_HALF_K >> 4) + ksub * 2, b0 + (X_SUB >> 4) + ksub * 2);
            wgmma_commit();
        }
        cp_async_wait<0>();
        wgmma_wait<0>();
        __syncthreads();
        float* s_gu = reinterpret_cast<float*>(smem_w);
        int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8, c0 = (lane & 3) * 2, half = r0 >> 5, rh0 = r0 & 31, rh1 = r1 & 31;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            s_gu[(half * 16 + j * 8 + c0 + 0) * 32 + rh0] = acc[j * 4 + 0];
            s_gu[(half * 16 + j * 8 + c0 + 1) * 32 + rh0] = acc[j * 4 + 1];
            s_gu[(half * 16 + j * 8 + c0 + 0) * 32 + rh1] = acc[j * 4 + 2];
            s_gu[(half * 16 + j * 8 + c0 + 1) * 32 + rh1] = acc[j * 4 + 3];
        }
        __syncthreads();
        __nv_bfloat16* s_act = reinterpret_cast<__nv_bfloat16*>(s_gu + 2 * 16 * 32);
        for (int idx = tid; idx < b_cnt * 32; idx += 128) s_act[idx] = gelu_mul_bf16(s_gu[idx], s_gu[16 * 32 + idx]);
        __syncthreads();
        if (tid < b_cnt * 4) {
            int rm = tid >> 2, cu = tid & 3;
            reinterpret_cast<uint4*>(act_ptr + (int64_t)s_pair[rm] * stride_am + t * BH)[cu] =
                reinterpret_cast<const uint4*>(s_act + rm * 32)[cu];
        }
    }
}

static std::map<std::tuple<uintptr_t, int, int>, CUtensorMap> s_tma_cache;
static CUtensorMap get_tma_w13(void* ptr, int rows, int cols) {
    auto key = std::make_tuple(reinterpret_cast<uintptr_t>(ptr), rows, cols);
    auto it = s_tma_cache.find(key);
    if (it != s_tma_cache.end()) return it->second;
    if (s_tma_cache.size() >= 1024) s_tma_cache.clear();
    CUtensorMap tmap;
    uint64_t gdim[2] = {(uint64_t)cols, (uint64_t)rows}, gstr[1] = {(uint64_t)cols * 2};
    uint32_t bdim[2] = {64u, 32u}, estr[2] = {1u, 1u};
    cuTensorMapEncodeTiled(
        &tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    s_tma_cache[key] = tmap;
    return tmap;
}

static constexpr size_t kM3SmemBytes = 4 * 16384 + 2 * 4096 + 256;

void warmup_smem() {
    cudaFuncSetAttribute((const void*)m3_w4x2_ep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kM3SmemBytes);
}

void launch_m3_gate_up(
    torch::Tensor x, torch::Tensor w13, torch::Tensor act,
    torch::Tensor ec, torch::Tensor ep, torch::Tensor be, torch::Tensor bo, torch::Tensor mb,
    int max_b, int bpe, bool use_pdl
) {
    auto s = at::cuda::getCurrentCUDAStream().stream();
    int E = w13.size(0), N = w13.size(1) / 2, K = w13.size(2), cap = ep.size(1), sxm = x.stride(0), sam = act.stride(0);
    CUtensorMap tm = get_tma_w13(w13.data_ptr(), E * 2 * N, K);
    auto xp = (const __nv_bfloat16*)x.data_ptr();
    auto ap = (__nv_bfloat16*)act.data_ptr();
    auto ecp = ec.data_ptr<int32_t>(), epp = ep.data_ptr<int32_t>(), bep = be.data_ptr<int32_t>(), bop = bo.data_ptr<int32_t>(), mbp = mb.data_ptr<int32_t>();
    void* a[] = {&xp, &tm, &ap, &ecp, &epp, &bep, &bop, &mbp, &N, &K, &cap, &sxm, &sam, &bpe};
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(max_b, N / 32);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = kM3SmemBytes;
    cfg.stream = s;
    cudaLaunchAttribute attr[1];
    if (use_pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    cudaLaunchKernelExC(&cfg, (const void*)m3_w4x2_ep_kernel, a);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("warmup_smem", &warmup_smem);
    m.def("launch_m3_gate_up", &launch_m3_gate_up);
}
"""


def get_cuda_ext(*, allow_compile: bool = True):
    global _CUDA_EXT, _CUDA_EXT_FAILED
    if _CUDA_EXT is not None:
        return _CUDA_EXT
    if _CUDA_EXT_FAILED or not allow_compile or torch.cuda.is_current_stream_capturing() or not C.is_sm90_plus():
        return None
    prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    try:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        build_dir = Path("/tmp/halo_p10m_v7_ext")
        build_dir.mkdir(parents=True, exist_ok=True)
        with open(build_dir / ".build.lock", "w") as lf:
            if fcntl is not None:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                _CUDA_EXT = cpp_ext.load_inline(
                    name="halo_p10m_v7_ext",
                    cpp_sources="",
                    cuda_sources=_M3_CUDA_SRC,
                    build_directory=str(build_dir),
                    extra_cuda_cflags=[
                        "-O3",
                        "--use_fast_math",
                        "-std=c++20",
                        "-gencode=arch=compute_90a,code=sm_90a",
                    ],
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
    return get_cuda_ext(allow_compile=True) is not None


def _can_use_m3_cuda(x: torch.Tensor, w13: torch.Tensor, rows: int, top_k: int, bm: int, bpe: int) -> bool:
    if C.INTERPRETED.value or bm != 16 or bpe <= 1 or top_k != 8:
        return False
    if get_cuda_ext(allow_compile=True) is None:
        return False
    _, two_n, k = w13.shape
    return (
        w13.is_cuda and w13.dtype == torch.bfloat16 and w13.is_contiguous() and w13.data_ptr() % 16 == 0
        and x.is_cuda and x.dtype == torch.bfloat16 and x.stride(1) == 1 and x.data_ptr() % 16 == 0 and x.stride(0) % 8 == 0
        and k >= 512 and k % 128 == 0 and (two_n // 2) % 32 == 0
    )  # fmt: skip


def _can_use_w2_tma(w2: torch.Tensor, bo: int) -> bool:
    if C.INTERPRETED.value or not C.HAS_HOST_TD:
        return False
    if not (w2.is_cuda and w2.dtype == torch.bfloat16 and w2.dim() == 3 and w2.is_contiguous()):
        return False
    _, k, n = w2.shape
    return C.is_sm90_plus(w2.device.index or 0) and w2.data_ptr() % 16 == 0 and n % 8 == 0 and k % bo == 0


def can_use_prefill_tma(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor) -> bool:
    if C.INTERPRETED.value or not C.HAS_HOST_TD:
        return False
    if not (
        x.is_cuda and x.dtype == w13.dtype == w2.dtype == torch.bfloat16
        and x.dim() == 2 and w13.dim() == 3 and w2.dim() == 3
        and w13.is_contiguous() and w2.is_contiguous()
        and w13.data_ptr() % 16 == 0 and w2.data_ptr() % 16 == 0
    ):  # fmt: skip
        return False
    e, two_n, k = w13.shape
    n = w2.shape[2]
    return w2.shape == (e, k, n) and two_n == 2 * n and x.shape[1] == k and k % 128 == 0 and n % 8 == 0 and C.is_sm90_plus(x.device.index or 0)  # fmt: skip


@triton.jit
def _gelu_tanh_f32(gate, BETA: tl.constexpr, KAPPA: tl.constexpr):
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    if not C.INTERPRETED:
        t = tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [inner], dtype=tl.float32, is_pure=True, pack=1)  # fmt: skip
        return C.to_bf16_f32(0.5 * gate * (1.0 + t))
    return C.to_bf16_f32(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))


@triton.jit
def _swizzle_2d(pid, num_m, num_n, GROUP_M: tl.constexpr):
    gsz = GROUP_M * num_n
    gid = pid // gsz
    fm = gid * GROUP_M
    gm = tl.minimum(num_m - fm, GROUP_M)
    rem = pid - gid * gsz
    return fm + (rem % gm), rem // gm


@triton.jit
def _p10m_align_kernel(
    ids_ptr, routed_ptr, ecount_ptr, epairs_ptr, erw_ptr, bexp_ptr, boff_ptr, meta_ptr, P, cap,
    E: tl.constexpr, EB: tl.constexpr, PP: tl.constexpr, BM: tl.constexpr, BPE: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    C.gdc_launch(PDL)
    pid = tl.program_id(0)
    offs_p = tl.arange(0, PP)
    p_ok = offs_p < P
    C.gdc_wait(PDL)

    if pid < E:
        ids = tl.load(ids_ptr + offs_p, mask=p_ok, other=-1, eviction_policy="evict_last")
        match = (ids == pid) & p_ok
        m_i32 = match.to(tl.int32)
        rank = tl.cumsum(m_i32, axis=0) - 1
        cnt = tl.sum(m_i32, axis=0)
        tl.store(ecount_ptr + pid, cnt)
        if cnt > 0:
            rw = tl.load(routed_ptr + offs_p, mask=match, other=0.0, eviction_policy="evict_last")
            base = pid * cap
            safe_rank = tl.where(match, rank, 0)
            tl.store(epairs_ptr + base + safe_rank, offs_p, mask=match)
            tl.store(erw_ptr + base + safe_rank, rw, mask=match)
    else:
        ids = tl.load(ids_ptr + offs_p, mask=p_ok, other=EB, eviction_policy="evict_last")
        counts = tl.histogram(ids, EB, mask=p_ok)
        blocks = (counts + (BM - 1)) // BM
        starts = tl.cumsum(blocks, axis=0) - blocks
        tl.store(meta_ptr, tl.sum(blocks, axis=0))
        if BPE == 1:
            tl.store(bexp_ptr + starts, tl.arange(0, EB), mask=counts > 0)
        else:
            q = tl.arange(0, BPE)
            e_mat = tl.zeros([EB, BPE], dtype=tl.int32) + tl.arange(0, EB)[:, None]
            o_mat = tl.zeros([EB, BPE], dtype=tl.int32) + (q * BM)[None, :]
            q_ok = q[None, :] < blocks[:, None]
            tl.store(bexp_ptr + starts[:, None] + q[None, :], e_mat, mask=q_ok)
            tl.store(boff_ptr + starts[:, None] + q[None, :], o_mat, mask=q_ok)


@triton.jit
def _p10m_gate_up_kernel(
    x_ptr, w13_ptr, act_ptr, ecount_ptr, epairs_ptr, bexp_ptr, boff_ptr, meta_ptr,
    N, K, top_k, cap, stride_xm, stride_we, stride_wn, stride_am,
    BETA: tl.constexpr, KAPPA: tl.constexpr, BM: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr,
    BPE: tl.constexpr, STAGES: tl.constexpr, K_DIV: tl.constexpr, N_DIV: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    C.gdc_launch(PDL)
    b, t = tl.program_id(0), tl.program_id(1)
    C.gdc_wait(PDL)
    if b >= tl.load(meta_ptr):
        return
    e = tl.load(bexp_ptr + b)
    cnt = tl.load(ecount_ptr + e)
    b_off = 0 if BPE == 1 else tl.load(boff_ptr + b)
    offs_m = b_off + tl.arange(0, BM)
    live = offs_m < cnt
    pair = tl.load(epairs_ptr + e * cap + offs_m, mask=live, other=0, eviction_policy="evict_last")
    token = pair // top_k

    offs_r = tl.arange(0, 2 * BH)
    col = t * BH + (offs_r % BH)
    row = tl.where(offs_r < BH, col, col + N)
    r_ok = col < N
    offs_k = tl.arange(0, BK)
    w_ptrs = (w13_ptr + e.to(tl.int64) * stride_we) + (row[:, None] * stride_wn + offs_k[None, :])
    x_ptrs = x_ptr + token[None, :].to(tl.int64) * stride_xm + offs_k[:, None]

    acc = tl.zeros([2 * BH, BM], dtype=tl.float32)
    for k0 in tl.range(0, K, BK, num_stages=STAGES):
        if K_DIV:
            w = tl.load(w_ptrs + k0, eviction_policy="evict_first") if N_DIV else tl.load(w_ptrs + k0, mask=r_ok[:, None], other=0.0, eviction_policy="evict_first")  # fmt: skip
            xt = tl.load(x_ptrs + k0, mask=live[None, :], other=0.0, eviction_policy="evict_last")
        else:
            k_ok = offs_k < K - k0
            wm = k_ok[None, :] if N_DIV else (r_ok[:, None] & k_ok[None, :])
            w = tl.load(w_ptrs + k0, mask=wm, other=0.0, eviction_policy="evict_first")
            xt = tl.load(x_ptrs + k0, mask=k_ok[:, None] & live[None, :], other=0.0, eviction_policy="evict_last")
        acc = C.mma(w, xt, acc)

    gate, up = tl.split(tl.permute(tl.reshape(acc, [2, BH, BM]), (1, 2, 0)))
    act = (_gelu_tanh_f32(C.to_bf16_f32(gate), BETA, KAPPA) * C.to_bf16_f32(up)).to(tl.bfloat16)
    offs_c = t * BH + tl.arange(0, BH)
    act_ptrs = act_ptr + pair[None, :].to(tl.int64) * stride_am + offs_c[:, None]
    sm = live[None, :] if N_DIV else ((offs_c[:, None] < N) & live[None, :])
    tl.store(act_ptrs, act, mask=sm, eviction_policy="evict_last")


@triton.jit
def _p10m_down_tma_kl_t1_kernel(
    act_ptr, w2_desc, y_ptr, ecount_ptr, epairs_ptr, erw_ptr, bexp_ptr, boff_ptr, meta_ptr,
    N, K, cap, stride_am, stride_ym,
    BM: tl.constexpr, BO: tl.constexpr, BK2: tl.constexpr, BPE: tl.constexpr,
    STAGES: tl.constexpr, GRID_SWAP: tl.constexpr, PDL: tl.constexpr, LATE_PDL: tl.constexpr = True,
):  # fmt: skip
    if not LATE_PDL:
        C.gdc_launch(PDL)
    b, g = (tl.program_id(0), tl.program_id(1)) if GRID_SWAP else (tl.program_id(1), tl.program_id(0))
    C.gdc_wait(PDL)
    if b >= tl.load(meta_ptr):
        if LATE_PDL:
            C.gdc_launch(PDL)
        return
    e = tl.load(bexp_ptr + b)
    cnt = tl.load(ecount_ptr + e)
    b_off = 0 if BPE == 1 else tl.load(boff_ptr + b)
    offs_m = b_off + tl.arange(0, BM)
    live = offs_m < cnt
    e_base = e * cap
    pair = tl.load(epairs_ptr + e_base + offs_m, mask=live, other=0, eviction_policy="evict_last")
    routed = tl.load(erw_ptr + e_base + offs_m, mask=live, other=0.0, eviction_policy="evict_last")

    offs_bo, offs_k = tl.arange(0, BO), tl.arange(0, BK2)
    a_rows = act_ptr + pair[None, :].to(tl.int64) * stride_am
    y_cols = y_ptr + pair[None, :].to(tl.int64) * stride_ym
    o0 = g * BO
    r0 = e * K + o0

    acc = tl.zeros([BO, BM], dtype=tl.float32)
    for n0 in tl.range(0, N, BK2, num_stages=STAGES):
        w = w2_desc.load([r0, n0])
        at = tl.load(a_rows + (n0 + offs_k)[:, None], mask=((n0 + offs_k) < N)[:, None] & live[None, :], other=0.0, eviction_policy="evict_last")  # fmt: skip
        acc = tl.dot(w, at, acc)
    if LATE_PDL:
        C.gdc_launch(PDL)
    tl.store(y_cols + (o0 + offs_bo)[:, None], (acc * routed[None, :]).to(tl.bfloat16), mask=live[None, :], eviction_policy="evict_last")  # fmt: skip


@triton.jit
def _p10m_down_cp_fallback_kernel(
    act_ptr, w2_ptr, y_ptr, ecount_ptr, epairs_ptr, erw_ptr, bexp_ptr, boff_ptr, meta_ptr,
    N, K, cap, stride_am, stride_we, stride_wk, stride_ym,
    BM: tl.constexpr, BO: tl.constexpr, BK2: tl.constexpr, TILES: tl.constexpr,
    BPE: tl.constexpr, STAGES: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    C.gdc_launch(PDL)
    g, b = tl.program_id(0), tl.program_id(1)
    C.gdc_wait(PDL)
    if b >= tl.load(meta_ptr):
        return
    e = tl.load(bexp_ptr + b)
    cnt = tl.load(ecount_ptr + e)
    b_off = 0 if BPE == 1 else tl.load(boff_ptr + b)
    offs_m = b_off + tl.arange(0, BM)
    live = offs_m < cnt
    e_base = e * cap
    pair = tl.load(epairs_ptr + e_base + offs_m, mask=live, other=0, eviction_policy="evict_last")
    routed = tl.load(erw_ptr + e_base + offs_m, mask=live, other=0.0, eviction_policy="evict_last")

    offs_bo, offs_k = tl.arange(0, BO), tl.arange(0, BK2)
    w_base = w2_ptr + e.to(tl.int64) * stride_we
    a_rows = act_ptr + pair[None, :].to(tl.int64) * stride_am
    y_cols = y_ptr + pair[None, :].to(tl.int64) * stride_ym
    o_first = g * (TILES * BO)

    for tile in range(0, TILES):
        offs_o = o_first + tile * BO + offs_bo
        o_ok = offs_o < K
        w_rows = w_base + offs_o[:, None] * stride_wk
        acc = tl.zeros([BO, BM], dtype=tl.float32)
        for n0 in tl.range(0, N, BK2, num_stages=STAGES):
            k_ok = offs_k < N - n0
            w = tl.load(w_rows + n0 + offs_k[None, :], mask=o_ok[:, None] & k_ok[None, :], other=0.0, eviction_policy="evict_first")  # fmt: skip
            at = tl.load(a_rows + (n0 + offs_k)[:, None], mask=k_ok[:, None] & live[None, :], other=0.0, eviction_policy="evict_last")  # fmt: skip
            acc = C.mma(w, at, acc)
        tl.store(y_cols + offs_o[:, None], (acc * routed[None, :]).to(tl.bfloat16), mask=o_ok[:, None] & live[None, :], eviction_policy="evict_last")  # fmt: skip


@triton.jit
def _p10m_slot_sum_kernel(
    y_ptr, out_ptr, top_k, K, stride_ym, stride_om,
    BLOCK: tl.constexpr, TOPK: tl.constexpr, K_DIV: tl.constexpr, TOPK_EXACT: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    C.gdc_launch(PDL)
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < K
    row = token.to(tl.int64) * top_k
    C.gdc_wait(PDL)

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    if K_DIV and TOPK_EXACT:
        for slot in tl.static_range(TOPK):
            acc += tl.load(y_ptr + (row + slot) * stride_ym + offs, eviction_policy="evict_first").to(tl.float32)
        tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, acc.to(tl.bfloat16))
    else:
        for slot in tl.static_range(TOPK):
            slot_ok = (tl.zeros([BLOCK], dtype=tl.int32) + slot) < top_k
            part = tl.load(y_ptr + (row + slot) * stride_ym + offs, mask=ok & slot_ok, other=0.0, eviction_policy="evict_first")  # fmt: skip
            acc = tl.where(slot_ok, acc + part.to(tl.float32), acc)
        tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, acc.to(tl.bfloat16), mask=ok)


@triton.jit
def _p10m_prefill_gate_up_tma_kernel(
    x_ptr, w13_desc, act_ptr, sorted_ids_ptr, expert_ids_ptr, num_post_ptr,
    N, K, top_k, num_valid_pairs, stride_xm, stride_am,
    BETA: tl.constexpr, KAPPA: tl.constexpr, BM: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr, STAGES: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    C.gdc_launch(PDL)
    pid = tl.program_id(0)
    num_m, num_n = tl.cdiv(tl.load(num_post_ptr), BM), tl.cdiv(N, BH)
    if pid >= num_m * num_n:
        return
    pid_m, pid_n = _swizzle_2d(pid, num_m, num_n, GROUP_M)
    e = tl.load(expert_ids_ptr + pid_m)
    if e < 0:
        return

    pair = tl.load(sorted_ids_ptr + pid_m * BM + tl.arange(0, BM))
    live = pair < num_valid_pairs
    safe_pair = tl.where(live, pair, 0)
    x_ptrs = x_ptr + (safe_pair // top_k)[:, None].to(tl.int64) * stride_xm + tl.arange(0, BK)[None, :]
    rg = e * (2 * N) + pid_n * BH
    ru = rg + N
    ag = tl.zeros([BM, BH], dtype=tl.float32)
    au = tl.zeros([BM, BH], dtype=tl.float32)
    for k0 in tl.range(0, K, BK, num_stages=STAGES):
        x = tl.load(x_ptrs + k0, mask=live[:, None], other=0.0, eviction_policy="evict_last")
        ag = tl.dot(x, tl.trans(w13_desc.load([rg, k0])), ag)
        au = tl.dot(x, tl.trans(w13_desc.load([ru, k0])), au)
    act = (_gelu_tanh_f32(C.to_bf16_f32(ag), BETA, KAPPA) * C.to_bf16_f32(au)).to(tl.bfloat16)
    offs_c = pid_n * BH + tl.arange(0, BH)
    tl.store(act_ptr + safe_pair[:, None].to(tl.int64) * stride_am + offs_c[None, :], act, mask=live[:, None] & (offs_c[None, :] < N))  # fmt: skip


@triton.jit
def _p10m_prefill_down_tma_kernel(
    act_ptr, w2_desc, y_ptr, sorted_ids_ptr, expert_ids_ptr, num_post_ptr, tw_ptr,
    N, K, num_valid_pairs, stride_am, stride_ym,
    BM: tl.constexpr, BO: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr, STAGES: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    C.gdc_launch(PDL)
    pid = tl.program_id(0)
    num_m, num_o = tl.cdiv(tl.load(num_post_ptr), BM), K // BO
    C.gdc_wait(PDL)
    if pid >= num_m * num_o:
        return
    pid_m, pid_o = _swizzle_2d(pid, num_m, num_o, GROUP_M)
    e = tl.load(expert_ids_ptr + pid_m)
    if e < 0:
        return

    pair = tl.load(sorted_ids_ptr + pid_m * BM + tl.arange(0, BM))
    live = pair < num_valid_pairs
    safe_pair = tl.where(live, pair, 0)
    rw = tl.load(tw_ptr + safe_pair, mask=live, other=0.0, eviction_policy="evict_last")
    offs_k = tl.arange(0, BK)
    a_ptrs = act_ptr + safe_pair[:, None].to(tl.int64) * stride_am
    o0 = pid_o * BO
    r0 = e * K + o0
    acc = tl.zeros([BM, BO], dtype=tl.float32)
    for n0 in tl.range(0, N, BK, num_stages=STAGES):
        a = tl.load(a_ptrs + (n0 + offs_k)[None, :], mask=live[:, None] & ((n0 + offs_k) < N)[None, :], other=0.0, eviction_policy="evict_last")  # fmt: skip
        acc = tl.dot(a, tl.trans(w2_desc.load([r0, n0])), acc)
    tl.store(y_ptr + safe_pair[:, None].to(tl.int64) * stride_ym + (o0 + tl.arange(0, BO))[None, :], (acc * rw[:, None]).to(tl.bfloat16), mask=live[:, None])  # fmt: skip


def run_prefill_tma(
    x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:  # fmt: skip
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    if x.stride(1) != 1:
        x = x.contiguous()
    tw, ti = topk_weights.contiguous(), topk_ids.contiguous()
    m, k = x.shape
    e, n = w13.shape[0], w2.shape[2]
    top_k, pairs = ti.shape[1], m * ti.shape[1]
    if m <= 768:
        bm, bh, nw, stages, pdl = 64, 64, 4, 4, True
    elif m <= 1536 and n >= 128:
        bm, bh, nw, stages, pdl = 128, 128, 8, 3, False
    else:
        bm, bh, nw, stages, pdl = 128, 64, 4, 3, False

    sids, eids, npost = moe_align_block_size(ti, bm, e)
    max_m = sids.shape[0] // bm
    act = torch.empty((pairs, n), dtype=torch.bfloat16, device=x.device)
    yb = torch.empty((m, top_k, k), dtype=torch.bfloat16, device=x.device)
    dep = C.pdl_kwargs(x, enabled=pdl)
    use_gdc = bool(dep)

    w13_td = C.get_tma_desc(w13.view(e * 2 * n, k), (bh, 64))
    _p10m_prefill_gate_up_tma_kernel[(max_m * triton.cdiv(n, bh),)](
        x, w13_td, act, sids, eids, npost, n, k, top_k, pairs, x.stride(0), act.stride(0),
        BETA=C.GELU_BETA, KAPPA=C.GELU_KAPPA, BM=bm, BH=bh, BK=64, GROUP_M=8, STAGES=stages, PDL=use_gdc,
        num_warps=nw, num_stages=stages,
    )  # fmt: skip
    w2_td = C.get_tma_desc(w2.view(e * k, n), (128, 64))
    _p10m_prefill_down_tma_kernel[(max_m * (k // 128),)](
        act, w2_td, yb.view(pairs, k), sids, eids, npost, tw.view(-1), n, k, pairs, act.stride(0), k,
        BM=bm, BO=128, BK=64, GROUP_M=8, STAGES=stages, PDL=use_gdc, num_warps=nw, num_stages=stages, **dep,
    )  # fmt: skip
    if out is None:
        out = x.new_empty((m, k))
    if top_k in (2, 3, 4, 8) and out.is_contiguous() and hasattr(torch.ops._moe_C, "moe_sum"):
        torch.ops._moe_C.moe_sum(yb, out)
    else:
        out.copy_(yb.sum(dim=1, dtype=torch.float32))
    return out


def run(
    inputs: dict, state=None, bm: int = 16, bk1: int = 128, s1: int = 5, kl_stages: int = 4,
    bc_sum: int = 256, warps_s: int = 4, pdl: bool = True, out: Optional[torch.Tensor] = None,
) -> torch.Tensor:  # fmt: skip
    x = inputs["x"]
    if x.stride(1) != 1:
        x = x.contiguous()
    w13, w2 = inputs["w13"], inputs["w2"]
    ids = inputs["topk_ids"].contiguous().view(-1)
    routed = inputs["topk_weights"].contiguous().view(-1)
    rows, k = x.shape
    experts, n = w13.shape[0], w2.shape[2]
    top_k = inputs["topk_ids"].shape[1]
    pairs = rows * top_k
    assert rows <= TOKENS and pairs <= PAIRS and w13.stride(2) == 1 and w2.stride(2) == 1
    device = x.device

    pp = 64 if pairs <= 64 else (128 if pairs <= 128 else (256 if pairs <= 256 else (512 if pairs <= 512 else 1024)))
    bins = max(EXPERT_BINS, triton.next_power_of_2(experts))
    bpe = triton.next_power_of_2(triton.cdiv(rows, bm))
    cap = triton.cdiv(rows, bm) * bm
    max_blocks = min(pairs, experts) if bpe == 1 else min(pairs, triton.cdiv(pairs, bm) + min(experts, pairs))
    dep = C.pdl_kwargs(x, enabled=bool(pdl))
    use_gdc = bool(dep)

    ecount = torch.empty(experts, dtype=torch.int32, device=device)
    epairs = torch.empty((experts, cap), dtype=torch.int32, device=device)
    erw = torch.empty((experts, cap), dtype=torch.float32, device=device)
    bexp = torch.empty(max_blocks, dtype=torch.int32, device=device)
    boff = torch.empty(max_blocks, dtype=torch.int32, device=device) if bpe > 1 else bexp
    meta = torch.empty(1, dtype=torch.int32, device=device)
    act = torch.empty((pairs, n), dtype=torch.bfloat16, device=device)
    y_buf = torch.empty((pairs, k), dtype=torch.bfloat16, device=device)
    if out is None:
        out = x.new_empty((rows, k))
    else:
        assert out.shape == (rows, k) and out.dtype == torch.bfloat16 and out.stride(1) == 1

    align_warps = 4 if pp >= 1024 else (2 if pp >= 512 else 1)
    _p10m_align_kernel[(experts + 1,)](
        ids, routed, ecount, epairs, erw, bexp, boff, meta, pairs, cap,
        E=experts, EB=bins, PP=pp, BM=bm, BPE=bpe, PDL=use_gdc, num_warps=align_warps, **dep,
    )  # fmt: skip
    if _can_use_m3_cuda(x, w13, rows, top_k, bm, bpe):
        _CUDA_EXT.launch_m3_gate_up(x, w13, act, ecount, epairs, bexp, boff, meta, max_blocks, bpe, use_gdc)
    else:
        _p10m_gate_up_kernel[(max_blocks, triton.cdiv(n, 32))](
            x, w13, act, ecount, epairs, bexp, boff, meta, n, k, top_k, cap,
            x.stride(0), w13.stride(0), w13.stride(1), act.stride(0),
            BETA=C.GELU_BETA, KAPPA=C.GELU_KAPPA, BM=bm, BH=32, BK=bk1, BPE=bpe, STAGES=s1,
            K_DIV=(k % bk1) == 0, N_DIV=(n % 32) == 0, PDL=use_gdc, num_warps=4, num_stages=s1, **dep,
        )  # fmt: skip

    bo = 128 if _can_use_w2_tma(w2, 128) else (64 if _can_use_w2_tma(w2, 64) else 0)
    if bo:
        bk2, tpb = 64, k // bo
        w2_td = C.get_tma_desc(w2.view(experts * k, n), (bo, bk2))
        _p10m_down_tma_kl_t1_kernel[(tpb, max_blocks)](
            act, w2_td, y_buf, ecount, epairs, erw, bexp, boff, meta, n, k, cap, act.stride(0), y_buf.stride(0),
            BM=bm, BO=bo, BK2=bk2, BPE=bpe, STAGES=kl_stages, GRID_SWAP=False,
            PDL=use_gdc, LATE_PDL=True, num_warps=4, num_stages=kl_stages, **dep,
        )  # fmt: skip
    else:
        bo_fb = 64
        tiles2, s2_fb = (4, 4) if rows <= 8 else (11, 3)
        _p10m_down_cp_fallback_kernel[(triton.cdiv(k, bo_fb * tiles2), max_blocks)](
            act, w2, y_buf, ecount, epairs, erw, bexp, boff, meta, n, k, cap,
            act.stride(0), w2.stride(0), w2.stride(1), y_buf.stride(0),
            BM=bm, BO=bo_fb, BK2=128, TILES=tiles2, BPE=bpe, STAGES=s2_fb,
            PDL=use_gdc, num_warps=4, num_stages=s2_fb, **dep,
        )  # fmt: skip

    topk_p2 = triton.next_power_of_2(top_k)
    _p10m_slot_sum_kernel[(rows, triton.cdiv(k, bc_sum))](
        y_buf, out, top_k, k, y_buf.stride(0), out.stride(0),
        BLOCK=bc_sum, TOPK=topk_p2, K_DIV=(k % bc_sum) == 0, TOPK_EXACT=(top_k == topk_p2),
        PDL=use_gdc, num_warps=warps_s, **dep,
    )  # fmt: skip
    return out
