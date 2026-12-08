"""Hopper SM90 zero-split-K host-side TMA + WGMMA dense decode GEMM (`p9g_hopper`)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from _common import TensorDescriptor, can_use_tma_2d, get_tma_desc, rne_bf16

TARGET = "dense_decode"
NAME = "p9g-hopper-tma-s1"
CONFIGS: list[dict] = [
    {"maxnreg_m16": 64, "maxnreg_m32": 64, "maxnreg_m64": 64},
    {"maxnreg_m16": None, "maxnreg_m32": None, "maxnreg_m64": None},
]


@triton.jit
def _p9g_hopper_tma_kernel(
    x_desc, w_desc, out_ptr, M, N, K, stride_om,
    BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr, STAGES: tl.constexpr, SWAP: tl.constexpr,
):  # fmt: skip
    r0 = tl.program_id(0) * BN
    m0 = tl.program_id(1) * MP
    r0_64 = r0.to(tl.int64)
    offs_r = tl.arange(0, BN)
    offs_m = m0 + tl.arange(0, MP)
    m_ok = offs_m < M
    r_ok = r0 + offs_r < N
    offs_m64 = offs_m.to(tl.int64)
    if SWAP:
        acc = tl.zeros([BN, MP], dtype=tl.float32)
        for k0 in tl.range(0, K, BK, num_stages=STAGES):
            acc = tl.dot(w_desc.load([r0, k0]), tl.trans(x_desc.load([m0, k0])), acc)
        o_ptrs = out_ptr + offs_m64[None, :] * stride_om + (r0_64 + offs_r)[:, None]
        mask = r_ok[:, None] & m_ok[None, :]
    else:
        acc = tl.zeros([MP, BN], dtype=tl.float32)
        for k0 in tl.range(0, K, BK, num_stages=STAGES):
            acc = tl.dot(x_desc.load([m0, k0]), tl.trans(w_desc.load([r0, k0])), acc)
        o_ptrs = out_ptr + offs_m64[:, None] * stride_om + (r0_64 + offs_r)[None, :]
        mask = m_ok[:, None] & r_ok[None, :]
    tl.store(o_ptrs, rne_bf16(acc), mask=mask)


def _plan(m: int, n: int, k: int) -> tuple[int, int, int, int, bool]:
    if m <= 16:
        return (64, 256, 16, 5, True) if k % 256 == 0 else (64, 128, 16, 8, True)
    if m <= 32:
        return 64, 128, 32, (9 if k >= 4096 else 8), True
    return (32, 128, 64, 8, False) if (m >= 57 and n <= 4096) else (64, 128, 64, 7, True)


can_use_tma = can_use_tma_2d


def run(
    inputs: dict, state=None, *, out: torch.Tensor | None = None,
    maxnreg_m16: int | None = 64, maxnreg_m32: int | None = 64, maxnreg_m64: int | None = 64,
) -> torch.Tensor:  # fmt: skip
    del state
    x, w = inputs["x"], inputs["w"]
    x = x.contiguous() if x.stride(1) != 1 else x
    m, k, n = x.shape[0], x.shape[1], w.shape[0]
    bn, bk, mp, stages, swap = _plan(m, n, k)
    if not can_use_tma(x, w, bk):
        res = F.linear(x, w)
        return out.copy_(res) if out is not None else res
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device) if out is None else out
    maxnreg = maxnreg_m16 if m <= 16 else maxnreg_m32 if m <= 32 else maxnreg_m64
    extra = {"maxnreg": maxnreg} if maxnreg is not None else {}
    _p9g_hopper_tma_kernel[(triton.cdiv(n, bn), triton.cdiv(m, mp))](
        TensorDescriptor.from_tensor(x, block_shape=[mp, bk]), get_tma_desc(w, (bn, bk)), out, m, n, k, out.stride(0),
        BN=bn, BK=bk, MP=mp, STAGES=stages, SWAP=swap, num_warps=4, num_stages=stages, **extra,
    )  # fmt: skip
    return out
