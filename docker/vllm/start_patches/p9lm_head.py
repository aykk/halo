"""Hopper SM90 fast `lm_head` TMA GEMM + Early-PDL `PRE_GUMBEL` Packed-Argmax Phase 1 (`p9lm_head`).

For Gemma 4 26B-A4B TP=2 (`[M, 2816] @ [131072, 2816]^T`, 1 <= M <= 64):
  - M <= 32: BN=128, BK=64, STAGES=5, TPC=4, SWAP=True (~164 us = 93.7% HBM3e)
  - 33 <= M <= 48 (K % 128 == 0): BN=128, BK=128, STAGES=4, TPC=2, SWAP=False (~172 us)
  - M > 48: BN=128, BK=64, STAGES=3, TPC=4, SWAP=False (~175 us = 90.0% HBM3e)
  - Early-PDL + EVICT_LAST_OUT=True + PRE_GUMBEL=True (bit-exact with `p9v_tp_fused.run_tp_phase2`).
"""

from __future__ import annotations

from typing import Optional

import p9v_tp_fused
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from _common import (
    HAS_HOST_TD,
    INTERPRETED,
    LOG2E,
    NO_KWARGS,
    PDL_KWARGS,
    TensorDescriptor,
    gdc_launch,
    gdc_wait,
    get_tma_desc,
    tma_2d_aligned,
)
from p9v_tp_fused import _proc
from triton_noise import gumbel_noise_from_prefix, murmur3_prefix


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

    # Branchless 64-bit packed-argmax matching lowest-index tie-breaking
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
    """Return (BN, BK, MP, STAGES, TILES_PER_CTA, SWAP) for lm_head."""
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
) -> tuple[torch.Tensor, torch.Tensor, tuple]:
    """Run Hopper lm_head -> Early-PDL PRE_GUMBEL Phase 1 -> 1-warp PDL local reduce."""
    if x.stride(1) != 1:
        x = x.contiguous()
    rows, k = x.shape
    v_valid = w.shape[0] if valid_vocab is None else valid_vocab
    use_pdl = can_use_p9lm(x, w, _plan_lm(rows, k)[1]) and ws.pdl_ready
    local_logits = run_lm_head(x, w, out=out, evict_last_out=True, pdl_early=use_pdl)

    key = (rows, v_valid, chunk)
    if (lay := p9v_tp_fused._TP_LAYOUTS.get(key)) is None:
        lay = p9v_tp_fused._TP_LAYOUTS[key] = p9v_tp_fused._tp_layout(rows, v_valid, chunk)
    grid, grid1, chunks, pb, pad_m, _, _, _ = lay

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
