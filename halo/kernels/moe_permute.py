"""Atomic-free token permute/unpermute and per-expert bias gather for grouped-GEMM MoE expert compute. Both directions
reduce through ``inv_map`` in fp32 instead of the bf16 CAS-loop ``index_add_`` that serializes under high ``top_k``."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.utils import cpp_extension

from halo.env import env_flag
from halo.kernels.histogram import sync_free_bincount

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

_BLOCK_H = 1024
_GATHER_BLOCK_H, _GATHER_ROWS, _GATHER_WARPS = 256, 8, 2
# index_select reads an index of up to this many rows with a kernel of its own, and a longer one through gather's.
_SMALL_INDEX_ROWS = 16
_moe_cuda_ext = None
_moe_cuda_ext_failed = False

_MOE_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 v; asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ uint4 ld_ca_u4(const void* p) {
    uint4 v; asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "l"(p), "r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w));
}
__device__ __forceinline__ void red_add_f32(float* p, float v) {
    asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(p), "f"(v) : "memory");
}

__global__ void inv_scatter_kernel(
    const int64_t* __restrict__ sorted_tok, int32_t* __restrict__ counts,
    int64_t* __restrict__ inv_map, int64_t n_sorted, int64_t recv_n, int width
) {
    int64_t pos = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= n_sorted) return;
    int64_t tok = sorted_tok[pos];
    if (tok < 0 || tok >= recv_n) return;
    int slot = atomicAdd(counts + tok, 1);
    if (slot < width) inv_map[tok * width + slot] = pos;
}

__global__ void inv_sort_pad_kernel(
    const int32_t* __restrict__ counts, int64_t* __restrict__ inv_map, int64_t recv_n, int width, int64_t sentinel
) {
    int64_t tok = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= recv_n) return;
    int cnt = counts[tok];
    if (cnt > width) cnt = width;
    int64_t* row = inv_map + tok * width;
    if (width <= 16) {
        int64_t v[16];
        for (int i = 0; i < cnt; ++i) {
            int64_t x = row[i];
            int j = i - 1;
            while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; --j; }
            v[j + 1] = x;
        }
        for (int i = cnt; i < width; ++i) v[i] = sentinel;
        for (int i = 0; i < width; ++i) row[i] = v[i];
    } else {
        for (int i = 1; i < cnt; ++i) {
            int64_t x = row[i];
            int j = i - 1;
            while (j >= 0 && row[j] > x) { row[j + 1] = row[j]; --j; }
            row[j + 1] = x;
        }
        for (int i = cnt; i < width; ++i) row[i] = sentinel;
    }
}

// L2-column-tiled (256 bf16 = 32 uint4 cols/block -> 8 MB grad_out slice in L2, 2 rows/warp, non-blocking red.global).
template <bool NEED_WG, bool ALIGNED_G>
__global__ void unperm_bwd_ch32_kernel(
    const __nv_bfloat16* __restrict__ grad_out, const __nv_bfloat16* __restrict__ exp_out,
    const float* __restrict__ weights, const int64_t* __restrict__ tok_idx,
    __nv_bfloat16* __restrict__ grad_exp, float* __restrict__ grad_w,
    int64_t n_sorted, int h8, int64_t g_stride
) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c = blockIdx.y * 32 + lane;
    bool col_ok = (c < h8);
    int64_t row_base = ((int64_t)blockIdx.x * 4 + warp) * 2;
    const uint4* gp_base = reinterpret_cast<const uint4*>(grad_out) + c;
    const uint4* ep_base = reinterpret_cast<const uint4*>(exp_out) + c;
    uint4* op_base = reinterpret_cast<uint4*>(grad_exp) + c;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int64_t row = row_base + r;
        if (row >= n_sorted) break;
        int64_t tok = tok_idx[row];
        float w = weights[row], dot = 0.0f;
        if (col_ok) {
            uint4 gv, ev;
            if constexpr (ALIGNED_G) {
                gv = ld_ca_u4(gp_base + tok * (g_stride >> 3));
            } else {
                const __nv_bfloat16* gbp = grad_out + tok * g_stride + (int64_t)c * 8;
                __nv_bfloat16* gdst = reinterpret_cast<__nv_bfloat16*>(&gv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) gdst[i] = gbp[i];
            }
            if constexpr (NEED_WG) ev = ld_cs_u4(ep_base + row * h8);
            uint32_t *ga = reinterpret_cast<uint32_t*>(&gv), *ea = reinterpret_cast<uint32_t*>(&ev);
            uint4 ov; uint32_t *oa = reinterpret_cast<uint32_t*>(&ov);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ga[k]));
                __nv_bfloat162 out2 = __floats2bfloat162_rn(gf.x * w, gf.y * w);
                oa[k] = *reinterpret_cast<const uint32_t*>(&out2);
                if constexpr (NEED_WG) {
                    float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ea[k]));
                    dot += gf.x * ef.x + gf.y * ef.y;
                }
            }
            st_cs_u4(op_base + row * h8, ov);
        }
        if constexpr (NEED_WG) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
            if (lane == 0) red_add_f32(grad_w + row, dot);
        }
    }
}

#define _STRM at::cuda::getCurrentCUDAStream().stream()
#define _BF(x) reinterpret_cast<const __nv_bfloat16*>((x).data_ptr())
#define _BFM(x) reinterpret_cast<__nv_bfloat16*>((x).data_ptr())

void build_inv_map_cuda(torch::Tensor sorted_tok, torch::Tensor inv_map, int64_t recv_n, int width) {
    int64_t n = sorted_tok.size(0);
    auto counts = torch::zeros({recv_n}, sorted_tok.options().dtype(torch::kInt32));
    inv_scatter_kernel<<<(n + 255) / 256, 256, 0, _STRM>>>(sorted_tok.data_ptr<int64_t>(), counts.data_ptr<int32_t>(), inv_map.data_ptr<int64_t>(), n, recv_n, width);
    inv_sort_pad_kernel<<<(recv_n + 255) / 256, 256, 0, _STRM>>>(counts.data_ptr<int32_t>(), inv_map.data_ptr<int64_t>(), recv_n, width, n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void unperm_bwd_ch32(torch::Tensor go, torch::Tensor eo, torch::Tensor w, torch::Tensor tidx, torch::Tensor ge, torch::Tensor gw, bool need_wg) {
    int64_t n = tidx.size(0), gs = go.stride(0);
    int h8 = go.size(1) / 8;
    bool aligned_g = (gs % 8 == 0) && (reinterpret_cast<uintptr_t>(go.data_ptr()) % 16 == 0);
    dim3 grid((n + 7) / 8, (h8 + 31) / 32);
    if (need_wg) {
        gw.zero_();
        if (aligned_g) unperm_bwd_ch32_kernel<true, true><<<grid, 128, 0, _STRM>>>(_BF(go), _BF(eo), w.data_ptr<float>(), tidx.data_ptr<int64_t>(), _BFM(ge), gw.data_ptr<float>(), n, h8, gs);
        else           unperm_bwd_ch32_kernel<true, false><<<grid, 128, 0, _STRM>>>(_BF(go), _BF(eo), w.data_ptr<float>(), tidx.data_ptr<int64_t>(), _BFM(ge), gw.data_ptr<float>(), n, h8, gs);
    } else {
        if (aligned_g) unperm_bwd_ch32_kernel<false, true><<<grid, 128, 0, _STRM>>>(_BF(go), _BF(eo), w.data_ptr<float>(), tidx.data_ptr<int64_t>(), _BFM(ge), nullptr, n, h8, gs);
        else           unperm_bwd_ch32_kernel<false, false><<<grid, 128, 0, _STRM>>>(_BF(go), _BF(eo), w.data_ptr<float>(), tidx.data_ptr<int64_t>(), _BFM(ge), nullptr, n, h8, gs);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("build_inv_map_cuda", &build_inv_map_cuda);
    m.def("unperm_bwd_ch32", &unperm_bwd_ch32);
}
"""


def _get_moe_cuda_ext():
    global _moe_cuda_ext, _moe_cuda_ext_failed
    if not env_flag("HALO_GEMMA4_KERNELS", True):
        return None
    if _moe_cuda_ext is not None:
        return _moe_cuda_ext
    if _moe_cuda_ext_failed or not torch.cuda.is_available():
        _moe_cuda_ext_failed = True
        return None
    try:
        build_dir = Path(tempfile.gettempdir()) / "halo_moe_permute_cuda_v2"
        build_dir.mkdir(parents=True, exist_ok=True)
        with open(build_dir / ".build.lock", "w") as lf:
            if fcntl is not None:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                _moe_cuda_ext = cpp_extension.load_inline(
                    name="halo_moe_permute_cuda_v2",
                    cpp_sources="",
                    cuda_sources=_MOE_CUDA_SRC,
                    build_directory=str(build_dir),
                    extra_cuda_cflags=["-O3", "--use_fast_math"],
                    verbose=False,
                )
            finally:
                if fcntl is not None:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        return _moe_cuda_ext
    except Exception:
        _moe_cuda_ext_failed = True
        return None


@triton.jit(do_not_specialize=["n_sorted"])
def _gather_permute_fwd_kernel(
    src_ptr, idx_ptr, out_ptr, n_sorted, HIDDEN: tl.constexpr, BLOCK_H: tl.constexpr, ROWS: tl.constexpr
):
    row0, cols = tl.program_id(0).to(tl.int64) * ROWS, tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    for r in tl.static_range(ROWS):
        row = row0 + r
        if row < n_sorted:
            tok = tl.load(idx_ptr + row).to(tl.int64)
            vals = tl.load(src_ptr + tok * HIDDEN + cols, eviction_policy="evict_last")
            tl.store(out_ptr + row * HIDDEN + cols, vals, eviction_policy="evict_first")


# ``n_src`` (the dispatch's sorted-row count) changes every step; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k)
        valid = src_row < n_src
        vals = tl.load(src_ptr + src_row * hidden + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            vals = vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        acc += vals
    tl.store(out_ptr + row * hidden + cols, acc, mask=col_mask)


# ``weight_grad`` is a runtime branch, so the one binary the EP warm-up compiles serves both cases.
@triton.jit(do_not_specialize=["grad_out_stride", "weight_grad"])
def _weighted_unpermute_bwd_kernel(
    grad_out_ptr,
    expert_out_ptr,
    weight_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    hidden,
    grad_out_stride,
    weight_grad,
    BLOCK_H: tl.constexpr,
):
    # One program per sorted row j: grad_expert[j] = w[j] * grad_out[tok[j]], grad_w[j] = <grad_out[tok[j]], y[j]>.
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        grad = tl.load(
            grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0, eviction_policy="evict_last"
        ).to(tl.float32)
        tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask, eviction_policy="evict_first")
        if weight_grad:
            y = tl.load(expert_out_ptr + row * hidden + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            dot += grad * y
    if weight_grad:
        tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


def build_inv_map(sorted_token_idx: torch.Tensor, recv_N: int, width: int) -> torch.Tensor:
    """``inv_map[r, j]`` = the j-th sorted position whose recv token is ``r``, padded to ``width`` cols with sentinel
    ``N_sorted``. Sync-free (scatter + per-row sort on CUDA, stable argsort + cumulative counts otherwise)."""
    device = sorted_token_idx.device
    n_sorted = sorted_token_idx.shape[0]
    if (
        sorted_token_idx.is_cuda
        and sorted_token_idx.dtype == torch.int64
        and n_sorted > 0
        and recv_N > 0
        and width > 0
    ):
        ext = _get_moe_cuda_ext()
        if ext is not None:
            inv_map = torch.empty((recv_N, width), dtype=torch.long, device=device)
            ext.build_inv_map_cuda(sorted_token_idx.contiguous(), inv_map, recv_N, width)
            return inv_map
    inv_map = torch.full((recv_N, width), n_sorted, dtype=torch.long, device=device)
    if n_sorted == 0:
        return inv_map
    order = torch.argsort(sorted_token_idx, stable=True)
    rp = sorted_token_idx.index_select(0, order)  # recv positions, grouped & contiguous
    counts = sync_free_bincount(sorted_token_idx, recv_N, dtype=torch.long)
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.arange(n_sorted, device=device) - starts.index_select(0, rp)
    inv_map[rp, slot] = order
    return inv_map


def _gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    """``out[r] = sum_k w[j] * src[j]`` over ``j = inv_map[r, k] < len(src)``; ``w = 1`` without a weight."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return out
    src = src.contiguous()
    block_h, num_warps = _BLOCK_H, 4
    grid = (n_out, triton.cdiv(hidden, block_h))
    _gather_reduce_kernel[grid](
        src,
        weight.contiguous() if weight is not None else src,
        inv_map.contiguous(),
        out,
        src.shape[0],
        hidden,
        TOP_K=top_k,
        HAS_WEIGHT=weight is not None,
        BLOCK_H=block_h,
        num_warps=num_warps,
    )
    return out


def padded_gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """The CPU path, and the eager baseline the kernel replaces."""
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros(1, src.shape[1])
    return torch.cat([src, pad], 0)[inv_map].sum(dim=1)


def gather_reduce_rows(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Sum each output row's ``top_k`` source rows (optionally weighted) through ``inv_map``."""
    if src.is_cuda:
        return _gather_reduce(src, inv_map, weight)
    return padded_gather_reduce(src, inv_map, weight)


class MoEGatherPermute(torch.autograd.Function):
    """``sorted = tokens[sorted_token_idx]`` with an atomic-free gather-reduce backward over ``inv_map``."""

    @staticmethod
    def forward(ctx, tokens: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor):
        ctx.save_for_backward(inv_map)
        n_sorted = sorted_token_idx.shape[0]
        hidden = tokens.shape[-1]
        if tokens.is_cuda and n_sorted > 0 and hidden % _GATHER_BLOCK_H == 0:
            src, idx = tokens.contiguous(), sorted_token_idx.contiguous()
            out = torch.empty((n_sorted, hidden), device=tokens.device, dtype=tokens.dtype)
            _gather_permute_fwd_kernel[(triton.cdiv(n_sorted, _GATHER_ROWS), hidden // _GATHER_BLOCK_H)](
                src,
                idx,
                out,
                n_sorted,
                HIDDEN=hidden,
                BLOCK_H=_GATHER_BLOCK_H,
                ROWS=_GATHER_ROWS,
                num_warps=_GATHER_WARPS,
            )
            return out
        return tokens.index_select(0, sorted_token_idx)

    @staticmethod
    def backward(ctx, grad_sorted):
        (inv_map,) = ctx.saved_tensors
        return gather_reduce_rows(grad_sorted, inv_map), None, None


class MoEWeightedUnpermute(torch.autograd.Function):
    """``out[r] = sum_k w[j] * expert_out[j]`` for ``j = inv_map[r, k]``. Numerically the eager ``expert_out * w`` then
    padded gather-sum, without the intermediate bf16 rounding of each weighted row. ``expert_out`` is saved only when
    ``weights`` needs a gradient, the one gradient that reads it."""

    @staticmethod
    def forward(ctx, expert_out, weights, sorted_token_idx, inv_map):
        # The backward kernel indexes both by row with unit strides.
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.save_for_backward(expert_out if ctx.weight_grad else None, weights, sorted_token_idx.contiguous())
        return gather_reduce_rows(expert_out, inv_map, weights)

    @staticmethod
    def backward(ctx, grad_out):
        expert_out, weights, sorted_token_idx = ctx.saved_tensors
        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, sorted_token_idx)
            grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
            if not ctx.weight_grad:
                return grad_expert, None, None, None
            accumulate = torch.promote_types(expert_out.dtype, torch.float32)  # fp32 at least, fp64 kept
            grad_weights = (gathered.to(accumulate) * expert_out.to(accumulate)).sum(-1)
            return grad_expert, grad_weights.to(weights.dtype), None, None
        # Autograd casts the incoming gradient to the forward output's dtype, which is expert_out's.
        n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
        # Under EP the gradient arrives as a row-strided view of the padded transport buffer, read in place.
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        if n_sorted:
            ext = (
                _get_moe_cuda_ext()
                if (
                    grad_out.dtype == torch.bfloat16
                    and sorted_token_idx.dtype == torch.int64
                    and hidden % 8 == 0
                    and (
                        not ctx.weight_grad or (expert_out.dtype == torch.bfloat16 and expert_out.data_ptr() % 16 == 0)
                    )
                )
                else None
            )
            if ext is not None:
                wf = weights if weights.dtype == torch.float32 else weights.float()
                ext.unperm_bwd_ch32(
                    grad_out,
                    expert_out if ctx.weight_grad else grad_expert,
                    wf,
                    sorted_token_idx,
                    grad_expert,
                    grad_weights,
                    bool(ctx.weight_grad),
                )
            else:
                _weighted_unpermute_bwd_kernel[(n_sorted,)](
                    grad_out,
                    # Unread without the weight gradient; grad_expert has expert_out's dtype, so the binary is the same.
                    expert_out if ctx.weight_grad else grad_expert,
                    weights,
                    sorted_token_idx,
                    grad_expert,
                    grad_weights,
                    hidden,
                    grad_out.stride(0),
                    int(ctx.weight_grad),
                    BLOCK_H=_BLOCK_H,
                )
        return grad_expert, grad_weights.to(weights.dtype) if ctx.weight_grad else None, None, None


class MoEExpertBiasGather(torch.autograd.Function):
    """``bias[eids]`` to expert-sorted tokens. The default index_add_ backward is a bf16 atomic scatter that
    serializes, as all of an expert's tokens hit one bias row; here ``grad_bias`` is the one GEMM
    ``onehot(eids)ᵀ @ grad_out``, accumulated in fp32 (on the tensor cores for a bf16 bias)."""

    @staticmethod
    def forward(ctx, bias: torch.Tensor, eids: torch.Tensor):
        ctx.save_for_backward(eids)
        ctx.num_experts = bias.shape[0]
        return bias.index_select(0, eids)

    @staticmethod
    def backward(ctx, grad_out):
        (eids,) = ctx.saved_tensors
        # onehot[e, t] = 1 where token t routed to expert e; ([E, N] @ [N, I]) sums grad per expert.
        onehot = (torch.arange(ctx.num_experts, device=eids.device).unsqueeze(1) == eids).to(grad_out.dtype)
        return onehot @ grad_out, None


def warm_permute_kernels(num_tokens: int, hidden: int, top_k: int, device: torch.device, dtype: torch.dtype) -> None:
    """Call with grad enabled. The operands are zeros, drawn from no generator, so a call inside a recompute region
    leaves the RNG where the recompute expects it; the kernels compile on shape and dtype alone."""
    sorted_token_idx = torch.arange(num_tokens, device=device).repeat_interleave(top_k)
    inv_map = build_inv_map(sorted_token_idx, num_tokens, top_k)
    n_sorted = sorted_token_idx.numel()
    tokens = torch.zeros((num_tokens, hidden), device=device, dtype=dtype, requires_grad=True)
    expert_out = torch.zeros((n_sorted, hidden), device=device, dtype=dtype, requires_grad=True)
    weights = torch.zeros((n_sorted,), device=device, dtype=dtype, requires_grad=True)
    permuted = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
    unpermuted = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
    torch.autograd.grad(permuted.sum() + unpermuted.sum(), (tokens, expert_out, weights))
    _warm_index_select(hidden, device, dtype)


def _warm_index_select(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """At ``dtype`` and fp32, as expert biases are fp32 masters under ``fp32_experts``. Which of the two kernels a
    gather takes follows the routing, and CUDA loads a kernel on its first launch, which mid-step blocks the host while
    every peer waits in the next combine."""
    for value_dtype in dict.fromkeys((dtype, torch.float32)):
        rows = torch.zeros((1, width), device=device, dtype=value_dtype)
        for count in (1, _SMALL_INDEX_ROWS + 1):
            rows.index_select(0, torch.zeros(count, dtype=torch.long, device=device))
