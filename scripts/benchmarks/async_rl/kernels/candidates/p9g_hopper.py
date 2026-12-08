"""Hopper SM90 zero-split-K host-side TMA + WGMMA dense decode GEMM (`p9g_hopper`).

Computes exact `out [M, N] = x [M, K] @ w [N, K]^T` for decode batches `1 <= M <= 64`
(targeting Gemma 4 26B-A4B TP=2 attention projections: qkv_sl [4096, 2816], o_sl [2816, 2048],
qk_gl [4608, 2816], o_gl [2816, 4096], plus general aligned bf16 linear layers).

Key Hopper SM90 architectural upgrades over `p7g_shape_opt2`:
1. 100% Zero-Split-K single-launch execution across all 60 attention projections and all M = 1..64:
   eliminates all 30 `_p7g_sum_kernel` launches, partial fp32 buffers, and split-K synchronization.
2. Host-side `TensorDescriptor` (`triton.tools.tensor_descriptor.TensorDescriptor`) cached per weight
   tensor: emits `cp.async.bulk.tensor` + `wgmma.mma_async` with zero device-side `tensormap.replace`,
   zero scratch allocator, and full CUDA-graph safety.
3. Deep TMA pipelines filling Hopper's 227 KB opt-in shared memory:
   - M <= 16 (MP=16): SWAP=True, BN=64, BK=256, STAGES=5 (512B TMA bursts, 8-16 K steps).
   - 17 <= M <= 32 (MP=32): SWAP=True, BN=64, BK=128, STAGES=8-9 (192-216 KB smem).
   - 33 <= M < 64 (MP=64): SWAP=True BN=64 BK=128 STAGES=7 (or BN=32 STAGES=8 on o_sl).
   - M == 64 (MP=64): SWAP=False BN=32 BK=128 STAGES=8-9 (WGMMA m64n32k16, 1-wave 88-128 CTAs!)
     for N <= 4096, and SWAP=True BN=64 BK=128 STAGES=7 (1-wave 72 CTAs) for N > 4096.
4. Zero shared-memory epilogue transpose on SWAP=True + native SM90 `cvt.rn.bf16x2.f32` rounding.
5. Exact math: bf16 WGMMA into fp32 accumulator, single RNE rounding to bf16, deterministic,
   no atomics, no host syncs, CUDA-graph safe. Cleanly falls back to `F.linear` for unaligned shapes.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
    _HAS_HOST_TD = True
except Exception:
    TensorDescriptor = None
    _HAS_HOST_TD = False

TARGET = "dense_decode"
NAME = "p9g-hopper-tma-s1"

_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))

# Cached host-side TensorDescriptors keyed by (data_ptr, shape0, shape1, stride0, bn, bk).
# Weight tensors in vLLM are immutable static parameters, so descriptor creation is amortized to 0.
_WEIGHT_TD_CACHE: dict[tuple[int, int, int, int, int, int], object] = {}

CONFIGS: list[dict] = [
    # c0: Verified champion across ALL M=8..64 (maxnreg=64 beats uncapped at every M!)
    {"maxnreg_m16": 64, "maxnreg_m32": 64, "maxnreg_m64": 64},
    # c1: Uncapped maxnreg fallback
    {"maxnreg_m16": None, "maxnreg_m32": None, "maxnreg_m64": None},
]


@triton.jit
def _p9g_rne(v):
    """Round fp32 to nearest bf16, ties to even (native cvt.rn.bf16 on SM90; bit-exact under interpreter)."""
    if _INTERPRETED:
        bits = v.to(tl.int32, bitcast=True)
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
        return bits.to(tl.float32, bitcast=True).to(tl.bfloat16)
    return v.to(tl.bfloat16)


@triton.jit
def _p9g_hopper_tma_kernel(
    x_desc,
    w_desc,
    out_ptr,
    M,
    N,
    K,
    stride_om,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
    STAGES: tl.constexpr,
    SWAP: tl.constexpr,
):
    pid_n = tl.program_id(0)
    r0 = pid_n * BN
    r0_64 = r0.to(tl.int64)

    offs_r = tl.arange(0, BN)
    offs_m = tl.arange(0, MP)
    m_ok = offs_m < M
    r_ok = r0 + offs_r < N
    offs_m64 = offs_m.to(tl.int64)

    if SWAP:
        acc = tl.zeros([BN, MP], dtype=tl.float32)
        for k0 in tl.range(0, K, BK, num_stages=STAGES):
            w_tile = w_desc.load([r0, k0])
            x_tile = x_desc.load([0, k0])
            acc = tl.dot(w_tile, tl.trans(x_tile), acc)
        o_ptrs = out_ptr + offs_m64[None, :] * stride_om + (r0_64 + offs_r)[:, None]
        tl.store(o_ptrs, _p9g_rne(acc), mask=r_ok[:, None] & m_ok[None, :])
    else:
        acc = tl.zeros([MP, BN], dtype=tl.float32)
        for k0 in tl.range(0, K, BK, num_stages=STAGES):
            x_tile = x_desc.load([0, k0])
            w_tile = w_desc.load([r0, k0])
            acc = tl.dot(x_tile, tl.trans(w_tile), acc)
        o_ptrs = out_ptr + offs_m64[:, None] * stride_om + (r0_64 + offs_r)[None, :]
        tl.store(o_ptrs, _p9g_rne(acc), mask=m_ok[:, None] & r_ok[None, :])


def _get_weight_td(w: torch.Tensor, bn: int, bk: int):
    key = (w.data_ptr(), w.shape[0], w.shape[1], w.stride(0), bn, bk)
    td = _WEIGHT_TD_CACHE.get(key)
    if td is None:
        if len(_WEIGHT_TD_CACHE) > 2048:
            _WEIGHT_TD_CACHE.clear()
        td = TensorDescriptor.from_tensor(w, block_shape=[bn, bk])
        _WEIGHT_TD_CACHE[key] = td
    return td


def _plan(m: int, n: int, k: int) -> tuple[int, int, int, int, bool]:
    """Return (BN, BK, MP, STAGES, SWAP) for Hopper SM90 zero-split-K TMA + WGMMA."""
    if m <= 16:
        mp = 16
        if k % 256 == 0:
            return 64, 256, mp, 5, True
        return 64, 128, mp, 8, True
    if m <= 32:
        mp = 32
        st = 9 if k >= 4096 else 8
        return 64, 128, mp, st, True
    mp = 64
    if m < 64:
        # Avoid doubling TMA OOB zero-fill CTAs on x_desc when M < 64 except on narrow-N short-K o_sl
        if n <= 2816 and k <= 2048:
            return 32, 128, mp, 8, False
        return 64, 128, mp, 7, True
    # M == 64: BN=32 gives 88-128 CTAs (1 full wave on 132 SMs!) with WGMMA m64n32k16 for N <= 4096
    if n <= 4096:
        st = 8 if n >= 4096 else 9
        return 32, 128, mp, st, False
    # N > 4096 (e.g. qk_gl N=4608): BN=64 gives 72 CTAs (1 wave, zero tail wave!)
    return 64, 128, mp, 7, True


def can_use_tma(x: torch.Tensor, w: torch.Tensor, bk: int) -> bool:
    if _INTERPRETED.value or not _HAS_HOST_TD:
        return False
    if not (x.is_cuda and w.is_cuda and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16):
        return False
    if x.dim() != 2 or w.dim() != 2 or x.shape[1] != w.shape[1]:
        return False
    m, k = x.shape
    if not (1 <= m <= 64) or (k % bk != 0):
        return False
    if x.stride(1) != 1 or w.stride(1) != 1:
        return False
    if (x.data_ptr() % 16 != 0) or (w.data_ptr() % 16 != 0):
        return False
    return (x.stride(0) % 8 == 0) and (w.stride(0) % 8 == 0)


def run(
    inputs: dict,
    state=None,
    *,
    out: Optional[torch.Tensor] = None,
    maxnreg_m16: Optional[int] = 64,
    maxnreg_m32: Optional[int] = 64,
    maxnreg_m64: Optional[int] = 64,
) -> torch.Tensor:
    x, w = inputs["x"], inputs["w"]
    if x.stride(1) != 1:
        x = x.contiguous()
    m, k = x.shape
    n = w.shape[0]
    bn, bk, mp, stages, swap = _plan(m, n, k)

    if not can_use_tma(x, w, bk):
        res = F.linear(x, w)
        if out is not None:
            out.copy_(res)
            return out
        return res

    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)

    w_td = _get_weight_td(w, bn, bk)
    x_td = TensorDescriptor.from_tensor(x, block_shape=[mp, bk])
    grid = (triton.cdiv(n, bn),)

    maxnreg = maxnreg_m16 if m <= 16 else maxnreg_m32 if m <= 32 else maxnreg_m64
    extra = {"maxnreg": maxnreg} if maxnreg is not None else {}

    _p9g_hopper_tma_kernel[grid](
        x_td,
        w_td,
        out,
        m,
        n,
        k,
        out.stride(0),
        BN=bn,
        BK=bk,
        MP=mp,
        STAGES=stages,
        SWAP=swap,
        num_warps=4,
        num_stages=stages,
        **extra,
    )
    return out
