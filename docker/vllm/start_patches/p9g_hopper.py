"""Hopper SM90 zero-split-K host-side TMA + WGMMA dense decode GEMM (`p9g_hopper`).

Exact `out [M, N] = x [M, K] @ w [N, K]^T` for decode batches `1 <= M <= 64`, falling back to `F.linear`
for unaligned shapes.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from _common import HAS_HOST_TD, INTERPRETED, TensorDescriptor, get_tma_desc, rne_bf16, tma_2d_aligned

TARGET = "dense_decode"
NAME = "p9g-hopper-tma-s1"
CONFIGS: list[dict] = [
    {"maxnreg_m16": 64, "maxnreg_m32": 64, "maxnreg_m64": 64},
    {"maxnreg_m16": None, "maxnreg_m32": None, "maxnreg_m64": None},
]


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
    r0 = tl.program_id(0) * BN
    r0_64 = r0.to(tl.int64)
    offs_r = tl.arange(0, BN)
    offs_m = tl.arange(0, MP)
    m_ok = offs_m < M
    r_ok = r0 + offs_r < N
    offs_m64 = offs_m.to(tl.int64)

    if SWAP:
        acc = tl.zeros([BN, MP], dtype=tl.float32)
        for k0 in tl.range(0, K, BK, num_stages=STAGES):
            acc = tl.dot(w_desc.load([r0, k0]), tl.trans(x_desc.load([0, k0])), acc)
        o_ptrs = out_ptr + offs_m64[None, :] * stride_om + (r0_64 + offs_r)[:, None]
        tl.store(o_ptrs, rne_bf16(acc), mask=r_ok[:, None] & m_ok[None, :])
    else:
        acc = tl.zeros([MP, BN], dtype=tl.float32)
        for k0 in tl.range(0, K, BK, num_stages=STAGES):
            acc = tl.dot(x_desc.load([0, k0]), tl.trans(w_desc.load([r0, k0])), acc)
        o_ptrs = out_ptr + offs_m64[:, None] * stride_om + (r0_64 + offs_r)[None, :]
        tl.store(o_ptrs, rne_bf16(acc), mask=m_ok[:, None] & r_ok[None, :])


def _plan(m: int, n: int, k: int) -> tuple[int, int, int, int, bool]:
    """Return (BN, BK, MP, STAGES, SWAP) for Hopper SM90 zero-split-K TMA + WGMMA."""
    if m <= 16:
        return (64, 256, 16, 5, True) if k % 256 == 0 else (64, 128, 16, 8, True)
    if m <= 32:
        return 64, 128, 32, (9 if k >= 4096 else 8), True
    if m < 64:
        return (32, 128, 64, 8, False) if (n <= 2816 and k <= 2048) else (64, 128, 64, 7, True)
    if n <= 4096:
        return 32, 128, 64, (8 if n >= 4096 else 9), False
    return 64, 128, 64, 7, True


def can_use_tma(x: torch.Tensor, w: torch.Tensor, bk: int) -> bool:
    return (
        not INTERPRETED.value
        and HAS_HOST_TD
        and tma_2d_aligned(x, bk)
        and tma_2d_aligned(w, bk)
        and x.shape[1] == w.shape[1]
        and 1 <= x.shape[0] <= 64
    )


def run(
    inputs: dict,
    state=None,
    *,
    out: torch.Tensor | None = None,
    maxnreg_m16: int | None = 64,
    maxnreg_m32: int | None = 64,
    maxnreg_m64: int | None = 64,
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
    w_td = get_tma_desc(w, (bn, bk))
    x_td = TensorDescriptor.from_tensor(x, block_shape=[mp, bk])
    maxnreg = maxnreg_m16 if m <= 16 else maxnreg_m32 if m <= 32 else maxnreg_m64
    extra = {"maxnreg": maxnreg} if maxnreg is not None else {}
    _p9g_hopper_tma_kernel[(triton.cdiv(n, bn),)](
        x_td, w_td, out, m, n, k, out.stride(0),
        BN=bn, BK=bk, MP=mp, STAGES=stages, SWAP=swap, num_warps=4, num_stages=stages, **extra,
    )  # fmt: skip
    return out
