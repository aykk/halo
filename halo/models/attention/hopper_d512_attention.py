"""Hopper (SM90) Triton varlen causal FlashAttention for 512-wide distinct-KV GQA heads.

Serves wide global attention heads beyond FlashAttention's 256-dim cap directly on strided ``[B, H, S, 512]``
inputs with no KV head repeat copy and longest-processing-time-first block scheduling across packed documents.
"""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

from halo.hardware import is_hopper_gpu

logger = logging.getLogger(__name__)

HOPPER_D512_HEAD_DIM = 512

_FWD_BM = 64
_FWD_BN = 32
_FWD_WARPS = 8
_FWD_STAGES = 2

_PRE_ROWS = 4
_PRE_WARPS = 4

_DQ_BM = 32
_DQ_BN = 64
_DQ_WARPS = 4
_DQ_STAGES = 2

_DKV_BM = 32
_DKV_BN = 16
_DKV_WARPS = 4
_DKV_STAGES = 2

_REDUCE_ROWS = 4
_REDUCE_WARPS = 4


def _build_lpt_q_table(cu_seqlens: torch.Tensor, bm: int) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    blocks = []
    for doc, doc_len in enumerate(lengths):
        for q0 in range(0, doc_len, bm):
            blocks.append((min(doc_len, q0 + bm), doc, q0))
    blocks.sort(key=lambda item: -item[0])
    docs = torch.tensor([item[1] for item in blocks], device=cu_seqlens.device, dtype=torch.int32)
    locs = torch.tensor([item[2] for item in blocks], device=cu_seqlens.device, dtype=torch.int32)
    return docs, locs


def _build_lpt_k_table(cu_seqlens: torch.Tensor, bn: int) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    blocks = []
    for doc, doc_len in enumerate(lengths):
        for k0 in range(0, doc_len, bn):
            blocks.append((doc_len - k0, doc, k0))
    blocks.sort(key=lambda item: -item[0])
    docs = torch.tensor([item[1] for item in blocks], device=cu_seqlens.device, dtype=torch.int32)
    locs = torch.tensor([item[2] for item in blocks], device=cu_seqlens.device, dtype=torch.int32)
    return docs, locs


def _cached_lpt_table(
    cu_seqlens: torch.Tensor,
    block_size: int,
    *,
    is_key: bool,
    cache: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor]] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (is_key, block_size)
    if cache is not None and key in cache:
        return cache[key]
    table = _build_lpt_k_table(cu_seqlens, block_size) if is_key else _build_lpt_q_table(cu_seqlens, block_size)
    if cache is not None:
        cache[key] = table
    return table


def _to_tokens_first_3d(tensor: torch.Tensor) -> torch.Tensor:
    """View ``[B, H, S, D]`` as ``[B*S, H, D]`` with contiguous last dim; zero-copy for ``B == 1`` or tokens-first."""
    batch, heads, seq, dim = tensor.shape
    tokens_first = tensor.transpose(1, 2)
    if batch == 1:
        view = tokens_first.squeeze(0)
        return view if view.stride(-1) == 1 else view.contiguous()
    if tokens_first.is_contiguous():
        return tokens_first.view(batch * seq, heads, dim)
    return tokens_first.contiguous().view(batch * seq, heads, dim)


@triton.jit
def _bwd_preprocess_d_kernel(
    O_ptr,
    dO_ptr,
    D_ptr,
    T,
    Hq,
    stride_ot,
    stride_oh,
    stride_dot,
    stride_doh,
    stride_dh,
    D: tl.constexpr,
    ROWS: tl.constexpr,
):
    blk = tl.program_id(0).to(tl.int64)
    hq = tl.program_id(1).to(tl.int64)
    offs_d = tl.arange(0, D)
    t_base = blk * ROWS
    for i in tl.static_range(ROWS):
        t = t_base + i
        if t < T:
            o = tl.load(O_ptr + t * stride_ot + hq * stride_oh + offs_d).to(tl.float32)
            do = tl.load(dO_ptr + t * stride_dot + hq * stride_doh + offs_d).to(tl.float32)
            tl.store(D_ptr + hq * stride_dh + t, tl.sum(o * do, axis=0))


@triton.jit
def _reduce_splits_2_kernel(
    PK_ptr,
    PV_ptr,
    OK_ptr,
    OV_ptr,
    T,
    Hk,
    stride_ps,
    stride_pt,
    stride_ph,
    stride_ot,
    stride_oh,
    SPLITS: tl.constexpr,
    D: tl.constexpr,
    ROWS: tl.constexpr,
):
    blk = tl.program_id(0).to(tl.int64)
    hk = tl.program_id(1).to(tl.int64)
    offs_d = tl.arange(0, D)
    t_base = blk * ROWS
    for i in tl.static_range(ROWS):
        t = t_base + i
        if t < T:
            ak = tl.zeros([D], dtype=tl.float32)
            av = tl.zeros([D], dtype=tl.float32)
            for s in tl.static_range(SPLITS):
                off = s * stride_ps + t * stride_pt + hk * stride_ph + offs_d
                ak += tl.load(PK_ptr + off)
                av += tl.load(PV_ptr + off)
            tl.store(OK_ptr + t * stride_ot + hk * stride_oh + offs_d, ak.to(tl.bfloat16))
            tl.store(OV_ptr + t * stride_ot + hk * stride_oh + offs_d, av.to(tl.bfloat16))


@triton.jit
def _fwd_d512_kv_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    LSE_ptr,
    cu_seqlens_ptr,
    q_block_doc_ptr,
    q_block_local_ptr,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_ot,
    stride_oh,
    stride_lh,
    SCALE: tl.constexpr,
    GROUP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    STAGES: tl.constexpr,
):
    blk = tl.program_id(0)
    hq = tl.program_id(1)
    hk = hq // GROUP

    doc = tl.load(q_block_doc_ptr + blk)
    q_local = tl.load(q_block_local_ptr + blk)
    doc_start = tl.load(cu_seqlens_ptr + doc)
    doc_end = tl.load(cu_seqlens_ptr + doc + 1)
    doc_len = doc_end - doc_start

    offs_m = q_local + tl.arange(0, BM)
    m_mask = offs_m < doc_len
    d0 = tl.arange(0, 128)
    d1 = 128 + d0
    d2 = 256 + d0
    d3 = 384 + d0

    q_ptrs = Q_ptr + (doc_start + offs_m[:, None]).to(tl.int64) * stride_qt + hq.to(tl.int64) * stride_qh
    q0 = tl.load(q_ptrs + d0[None, :], mask=m_mask[:, None], other=0.0)
    q1 = tl.load(q_ptrs + d1[None, :], mask=m_mask[:, None], other=0.0)
    q2 = tl.load(q_ptrs + d2[None, :], mask=m_mask[:, None], other=0.0)
    q3 = tl.load(q_ptrs + d3[None, :], mask=m_mask[:, None], other=0.0)

    k_head_base = K_ptr + hk.to(tl.int64) * stride_kh
    v_head_base = V_ptr + hk.to(tl.int64) * stride_vh
    offs_n_base = tl.arange(0, BN)

    m_i = tl.full([BM], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc0 = tl.zeros([BM, 128], dtype=tl.float32)
    acc1 = tl.zeros([BM, 128], dtype=tl.float32)
    acc2 = tl.zeros([BM, 128], dtype=tl.float32)
    acc3 = tl.zeros([BM, 128], dtype=tl.float32)

    scale_log2 = SCALE * 1.4426950408889634
    kv_end = tl.minimum(doc_len, q_local + BM)
    full_end = (q_local // BN) * BN

    for n0 in tl.range(0, full_end, BN, num_stages=STAGES):
        offs_n = n0 + offs_n_base
        k_ptrs = k_head_base + (doc_start + offs_n[:, None]).to(tl.int64) * stride_kt
        k0 = tl.load(k_ptrs + d0[None, :])
        k1 = tl.load(k_ptrs + d1[None, :])
        k2 = tl.load(k_ptrs + d2[None, :])
        k3 = tl.load(k_ptrs + d3[None, :])
        qk = tl.dot(q0, tl.trans(k0))
        qk = tl.dot(q1, tl.trans(k1), qk)
        qk = tl.dot(q2, tl.trans(k2), qk)
        qk = tl.dot(q3, tl.trans(k3), qk)
        qk = qk * scale_log2
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 = acc0 * alpha[:, None]
        acc1 = acc1 * alpha[:, None]
        acc2 = acc2 * alpha[:, None]
        acc3 = acc3 * alpha[:, None]
        p_bf = p.to(tl.bfloat16)
        v_ptrs = v_head_base + (doc_start + offs_n[:, None]).to(tl.int64) * stride_vt
        acc0 = tl.dot(p_bf, tl.load(v_ptrs + d0[None, :]), acc0)
        acc1 = tl.dot(p_bf, tl.load(v_ptrs + d1[None, :]), acc1)
        acc2 = tl.dot(p_bf, tl.load(v_ptrs + d2[None, :]), acc2)
        acc3 = tl.dot(p_bf, tl.load(v_ptrs + d3[None, :]), acc3)
        m_i = m_ij

    for n0 in range(full_end, kv_end, BN):
        offs_n = n0 + offs_n_base
        n_mask = offs_n < doc_len
        k_ptrs = k_head_base + (doc_start + offs_n[:, None]).to(tl.int64) * stride_kt
        k0 = tl.load(k_ptrs + d0[None, :], mask=n_mask[:, None], other=0.0)
        k1 = tl.load(k_ptrs + d1[None, :], mask=n_mask[:, None], other=0.0)
        k2 = tl.load(k_ptrs + d2[None, :], mask=n_mask[:, None], other=0.0)
        k3 = tl.load(k_ptrs + d3[None, :], mask=n_mask[:, None], other=0.0)
        qk = tl.dot(q0, tl.trans(k0))
        qk = tl.dot(q1, tl.trans(k1), qk)
        qk = tl.dot(q2, tl.trans(k2), qk)
        qk = tl.dot(q3, tl.trans(k3), qk)
        qk = qk * scale_log2
        causal = (offs_n[None, :] <= offs_m[:, None]) & n_mask[None, :]
        qk = tl.where(causal, qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 = acc0 * alpha[:, None]
        acc1 = acc1 * alpha[:, None]
        acc2 = acc2 * alpha[:, None]
        acc3 = acc3 * alpha[:, None]
        p_bf = p.to(tl.bfloat16)
        v_ptrs = v_head_base + (doc_start + offs_n[:, None]).to(tl.int64) * stride_vt
        acc0 = tl.dot(p_bf, tl.load(v_ptrs + d0[None, :], mask=n_mask[:, None], other=0.0), acc0)
        acc1 = tl.dot(p_bf, tl.load(v_ptrs + d1[None, :], mask=n_mask[:, None], other=0.0), acc1)
        acc2 = tl.dot(p_bf, tl.load(v_ptrs + d2[None, :], mask=n_mask[:, None], other=0.0), acc2)
        acc3 = tl.dot(p_bf, tl.load(v_ptrs + d3[None, :], mask=n_mask[:, None], other=0.0), acc3)
        m_i = m_ij

    inv_l = 1.0 / l_i
    lse = m_i * 0.6931471805599453 + tl.log(l_i)
    o_ptrs = O_ptr + (doc_start + offs_m[:, None]).to(tl.int64) * stride_ot + hq.to(tl.int64) * stride_oh
    tl.store(o_ptrs + d0[None, :], (acc0 * inv_l[:, None]).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(o_ptrs + d1[None, :], (acc1 * inv_l[:, None]).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(o_ptrs + d2[None, :], (acc2 * inv_l[:, None]).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(o_ptrs + d3[None, :], (acc3 * inv_l[:, None]).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(LSE_ptr + hq.to(tl.int64) * stride_lh + (doc_start + offs_m), lse, mask=m_mask)


@triton.jit
def _bwd_dq_d512_kv_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    dO_ptr,
    dQ_ptr,
    LSE_ptr,
    D_ptr,
    cu_seqlens_ptr,
    q_block_doc_ptr,
    q_block_local_ptr,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_dot,
    stride_doh,
    stride_dqt,
    stride_dqh,
    stride_lh,
    SCALE: tl.constexpr,
    GROUP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    STAGES: tl.constexpr,
):
    blk = tl.program_id(0)
    hq = tl.program_id(1)
    hk = hq // GROUP

    doc = tl.load(q_block_doc_ptr + blk)
    q_local = tl.load(q_block_local_ptr + blk)
    doc_start = tl.load(cu_seqlens_ptr + doc)
    doc_end = tl.load(cu_seqlens_ptr + doc + 1)
    doc_len = doc_end - doc_start

    offs_m = q_local + tl.arange(0, BM)
    m_mask = offs_m < doc_len
    d0 = tl.arange(0, 128)
    d1 = 128 + d0
    d2 = 256 + d0
    d3 = 384 + d0

    q_ptrs = Q_ptr + (doc_start + offs_m[:, None]).to(tl.int64) * stride_qt + hq.to(tl.int64) * stride_qh
    do_ptrs = dO_ptr + (doc_start + offs_m[:, None]).to(tl.int64) * stride_dot + hq.to(tl.int64) * stride_doh
    q0 = tl.load(q_ptrs + d0[None, :], mask=m_mask[:, None], other=0.0)
    q1 = tl.load(q_ptrs + d1[None, :], mask=m_mask[:, None], other=0.0)
    q2 = tl.load(q_ptrs + d2[None, :], mask=m_mask[:, None], other=0.0)
    q3 = tl.load(q_ptrs + d3[None, :], mask=m_mask[:, None], other=0.0)
    do0 = tl.load(do_ptrs + d0[None, :], mask=m_mask[:, None], other=0.0)
    do1 = tl.load(do_ptrs + d1[None, :], mask=m_mask[:, None], other=0.0)
    do2 = tl.load(do_ptrs + d2[None, :], mask=m_mask[:, None], other=0.0)
    do3 = tl.load(do_ptrs + d3[None, :], mask=m_mask[:, None], other=0.0)

    lse_log2 = (
        tl.load(LSE_ptr + hq.to(tl.int64) * stride_lh + (doc_start + offs_m), mask=m_mask, other=0.0)
        * 1.4426950408889634
    )
    Di = tl.load(D_ptr + hq.to(tl.int64) * stride_lh + (doc_start + offs_m), mask=m_mask, other=0.0)

    k_head_base = K_ptr + hk.to(tl.int64) * stride_kh
    v_head_base = V_ptr + hk.to(tl.int64) * stride_vh
    offs_n_base = tl.arange(0, BN)

    dq0 = tl.zeros([BM, 128], dtype=tl.float32)
    dq1 = tl.zeros([BM, 128], dtype=tl.float32)
    dq2 = tl.zeros([BM, 128], dtype=tl.float32)
    dq3 = tl.zeros([BM, 128], dtype=tl.float32)

    scale_log2 = SCALE * 1.4426950408889634
    kv_end = tl.minimum(doc_len, q_local + BM)
    full_end = (q_local // BN) * BN

    for n0 in tl.range(0, full_end, BN, num_stages=STAGES):
        offs_n = n0 + offs_n_base
        k_ptrs = k_head_base + (doc_start + offs_n[:, None]).to(tl.int64) * stride_kt
        v_ptrs = v_head_base + (doc_start + offs_n[:, None]).to(tl.int64) * stride_vt
        k0 = tl.load(k_ptrs + d0[None, :])
        k1 = tl.load(k_ptrs + d1[None, :])
        k2 = tl.load(k_ptrs + d2[None, :])
        k3 = tl.load(k_ptrs + d3[None, :])
        qk = tl.dot(q0, tl.trans(k0))
        qk = tl.dot(q1, tl.trans(k1), qk)
        qk = tl.dot(q2, tl.trans(k2), qk)
        qk = tl.dot(q3, tl.trans(k3), qk)
        p = tl.math.exp2(qk * scale_log2 - lse_log2[:, None])
        dp = tl.dot(do0, tl.trans(tl.load(v_ptrs + d0[None, :])))
        dp = tl.dot(do1, tl.trans(tl.load(v_ptrs + d1[None, :])), dp)
        dp = tl.dot(do2, tl.trans(tl.load(v_ptrs + d2[None, :])), dp)
        dp = tl.dot(do3, tl.trans(tl.load(v_ptrs + d3[None, :])), dp)
        ds = (p * (dp - Di[:, None])).to(tl.bfloat16)
        dq0 = tl.dot(ds, k0, dq0)
        dq1 = tl.dot(ds, k1, dq1)
        dq2 = tl.dot(ds, k2, dq2)
        dq3 = tl.dot(ds, k3, dq3)

    for n0 in range(full_end, kv_end, BN):
        offs_n = n0 + offs_n_base
        n_mask = offs_n < doc_len
        k_ptrs = k_head_base + (doc_start + offs_n[:, None]).to(tl.int64) * stride_kt
        v_ptrs = v_head_base + (doc_start + offs_n[:, None]).to(tl.int64) * stride_vt
        k0 = tl.load(k_ptrs + d0[None, :], mask=n_mask[:, None], other=0.0)
        k1 = tl.load(k_ptrs + d1[None, :], mask=n_mask[:, None], other=0.0)
        k2 = tl.load(k_ptrs + d2[None, :], mask=n_mask[:, None], other=0.0)
        k3 = tl.load(k_ptrs + d3[None, :], mask=n_mask[:, None], other=0.0)
        qk = tl.dot(q0, tl.trans(k0))
        qk = tl.dot(q1, tl.trans(k1), qk)
        qk = tl.dot(q2, tl.trans(k2), qk)
        qk = tl.dot(q3, tl.trans(k3), qk)
        causal = (offs_n[None, :] <= offs_m[:, None]) & n_mask[None, :]
        p = tl.where(causal, tl.math.exp2(qk * scale_log2 - lse_log2[:, None]), 0.0)
        dp = tl.dot(do0, tl.trans(tl.load(v_ptrs + d0[None, :], mask=n_mask[:, None], other=0.0)))
        dp = tl.dot(do1, tl.trans(tl.load(v_ptrs + d1[None, :], mask=n_mask[:, None], other=0.0)), dp)
        dp = tl.dot(do2, tl.trans(tl.load(v_ptrs + d2[None, :], mask=n_mask[:, None], other=0.0)), dp)
        dp = tl.dot(do3, tl.trans(tl.load(v_ptrs + d3[None, :], mask=n_mask[:, None], other=0.0)), dp)
        ds = (p * (dp - Di[:, None])).to(tl.bfloat16)
        dq0 = tl.dot(ds, k0, dq0)
        dq1 = tl.dot(ds, k1, dq1)
        dq2 = tl.dot(ds, k2, dq2)
        dq3 = tl.dot(ds, k3, dq3)

    dq_ptrs = dQ_ptr + (doc_start + offs_m[:, None]).to(tl.int64) * stride_dqt + hq.to(tl.int64) * stride_dqh
    tl.store(dq_ptrs + d0[None, :], (dq0 * SCALE).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(dq_ptrs + d1[None, :], (dq1 * SCALE).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(dq_ptrs + d2[None, :], (dq2 * SCALE).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(dq_ptrs + d3[None, :], (dq3 * SCALE).to(tl.bfloat16), mask=m_mask[:, None])


@triton.jit
def _bwd_dk_dv_fused_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    dO_ptr,
    dK_out_ptr,
    dV_out_ptr,
    LSE_ptr,
    D_ptr,
    cu_seqlens_ptr,
    k_block_doc_ptr,
    k_block_local_ptr,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_dot,
    stride_doh,
    stride_os,
    stride_ot,
    stride_oh,
    stride_lh,
    SCALE: tl.constexpr,
    GROUP: tl.constexpr,
    H_PER_CTA: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    STAGES: tl.constexpr,
    OUT_BF16: tl.constexpr,
):
    blk = tl.program_id(0)
    h_slot = tl.program_id(1)
    splits: tl.constexpr = GROUP // H_PER_CTA
    hk = h_slot // splits
    sub = h_slot % splits
    hq_start = hk * GROUP + sub * H_PER_CTA

    doc = tl.load(k_block_doc_ptr + blk)
    k_local = tl.load(k_block_local_ptr + blk)
    doc_start = tl.load(cu_seqlens_ptr + doc)
    doc_end = tl.load(cu_seqlens_ptr + doc + 1)
    doc_len = doc_end - doc_start

    offs_n = k_local + tl.arange(0, BN)
    n_mask = offs_n < doc_len
    d0 = tl.arange(0, 128)
    d1 = 128 + d0
    d2 = 256 + d0
    d3 = 384 + d0

    k_ptrs = K_ptr + (doc_start + offs_n[:, None]).to(tl.int64) * stride_kt + hk.to(tl.int64) * stride_kh
    v_ptrs = V_ptr + (doc_start + offs_n[:, None]).to(tl.int64) * stride_vt + hk.to(tl.int64) * stride_vh
    k0 = tl.load(k_ptrs + d0[None, :], mask=n_mask[:, None], other=0.0)
    k1 = tl.load(k_ptrs + d1[None, :], mask=n_mask[:, None], other=0.0)
    k2 = tl.load(k_ptrs + d2[None, :], mask=n_mask[:, None], other=0.0)
    k3 = tl.load(k_ptrs + d3[None, :], mask=n_mask[:, None], other=0.0)
    v0 = tl.load(v_ptrs + d0[None, :], mask=n_mask[:, None], other=0.0)
    v1 = tl.load(v_ptrs + d1[None, :], mask=n_mask[:, None], other=0.0)
    v2 = tl.load(v_ptrs + d2[None, :], mask=n_mask[:, None], other=0.0)
    v3 = tl.load(v_ptrs + d3[None, :], mask=n_mask[:, None], other=0.0)

    dk0 = tl.zeros([BN, 128], dtype=tl.float32)
    dk1 = tl.zeros([BN, 128], dtype=tl.float32)
    dk2 = tl.zeros([BN, 128], dtype=tl.float32)
    dk3 = tl.zeros([BN, 128], dtype=tl.float32)
    dv0 = tl.zeros([BN, 128], dtype=tl.float32)
    dv1 = tl.zeros([BN, 128], dtype=tl.float32)
    dv2 = tl.zeros([BN, 128], dtype=tl.float32)
    dv3 = tl.zeros([BN, 128], dtype=tl.float32)

    scale_log2 = SCALE * 1.4426950408889634
    offs_m_base = tl.arange(0, BM)
    diag_steps = (BN + BM - 1) // BM
    lower_start = tl.minimum(doc_len, k_local + diag_steps * BM)
    n_full_interior = tl.maximum(0, (doc_len - lower_start) // BM)
    full_m_end = lower_start + n_full_interior * BM

    for g in range(H_PER_CTA):
        hq = hq_start + g
        q_head_base = Q_ptr + hq.to(tl.int64) * stride_qh
        do_head_base = dO_ptr + hq.to(tl.int64) * stride_doh
        lse_head_base = LSE_ptr + hq.to(tl.int64) * stride_lh
        d_head_base = D_ptr + hq.to(tl.int64) * stride_lh

        for m0 in range(k_local, lower_start, BM):
            offs_m = m0 + offs_m_base
            m_mask = offs_m < doc_len
            q_ptrs = q_head_base + (doc_start + offs_m[:, None]).to(tl.int64) * stride_qt
            do_ptrs = do_head_base + (doc_start + offs_m[:, None]).to(tl.int64) * stride_dot
            q0 = tl.load(q_ptrs + d0[None, :], mask=m_mask[:, None], other=0.0)
            q1 = tl.load(q_ptrs + d1[None, :], mask=m_mask[:, None], other=0.0)
            q2 = tl.load(q_ptrs + d2[None, :], mask=m_mask[:, None], other=0.0)
            q3 = tl.load(q_ptrs + d3[None, :], mask=m_mask[:, None], other=0.0)
            do0 = tl.load(do_ptrs + d0[None, :], mask=m_mask[:, None], other=0.0)
            do1 = tl.load(do_ptrs + d1[None, :], mask=m_mask[:, None], other=0.0)
            do2 = tl.load(do_ptrs + d2[None, :], mask=m_mask[:, None], other=0.0)
            do3 = tl.load(do_ptrs + d3[None, :], mask=m_mask[:, None], other=0.0)
            lse = tl.load(lse_head_base + (doc_start + offs_m), mask=m_mask, other=0.0) * 1.4426950408889634
            Di = tl.load(d_head_base + (doc_start + offs_m), mask=m_mask, other=0.0)

            qkT = tl.dot(k0, tl.trans(q0))
            qkT = tl.dot(k1, tl.trans(q1), qkT)
            qkT = tl.dot(k2, tl.trans(q2), qkT)
            qkT = tl.dot(k3, tl.trans(q3), qkT)
            causal = (offs_n[:, None] <= offs_m[None, :]) & m_mask[None, :]
            pT = tl.where(causal, tl.math.exp2(qkT * scale_log2 - lse[None, :]), 0.0)
            pT_bf = pT.to(tl.bfloat16)
            dv0 = tl.dot(pT_bf, do0, dv0)
            dv1 = tl.dot(pT_bf, do1, dv1)
            dv2 = tl.dot(pT_bf, do2, dv2)
            dv3 = tl.dot(pT_bf, do3, dv3)
            dpT = tl.dot(v0, tl.trans(do0))
            dpT = tl.dot(v1, tl.trans(do1), dpT)
            dpT = tl.dot(v2, tl.trans(do2), dpT)
            dpT = tl.dot(v3, tl.trans(do3), dpT)
            dsT = (pT * (dpT - Di[None, :]) * SCALE).to(tl.bfloat16)
            dk0 = tl.dot(dsT, q0, dk0)
            dk1 = tl.dot(dsT, q1, dk1)
            dk2 = tl.dot(dsT, q2, dk2)
            dk3 = tl.dot(dsT, q3, dk3)

        for m0 in tl.range(lower_start, full_m_end, BM, num_stages=STAGES):
            offs_m = m0 + offs_m_base
            q_ptrs = q_head_base + (doc_start + offs_m[:, None]).to(tl.int64) * stride_qt
            do_ptrs = do_head_base + (doc_start + offs_m[:, None]).to(tl.int64) * stride_dot
            q0 = tl.load(q_ptrs + d0[None, :])
            q1 = tl.load(q_ptrs + d1[None, :])
            q2 = tl.load(q_ptrs + d2[None, :])
            q3 = tl.load(q_ptrs + d3[None, :])
            do0 = tl.load(do_ptrs + d0[None, :])
            do1 = tl.load(do_ptrs + d1[None, :])
            do2 = tl.load(do_ptrs + d2[None, :])
            do3 = tl.load(do_ptrs + d3[None, :])
            lse = tl.load(lse_head_base + (doc_start + offs_m)) * 1.4426950408889634
            Di = tl.load(d_head_base + (doc_start + offs_m))

            qkT = tl.dot(k0, tl.trans(q0))
            qkT = tl.dot(k1, tl.trans(q1), qkT)
            qkT = tl.dot(k2, tl.trans(q2), qkT)
            qkT = tl.dot(k3, tl.trans(q3), qkT)
            pT = tl.math.exp2(qkT * scale_log2 - lse[None, :])
            pT_bf = pT.to(tl.bfloat16)
            dv0 = tl.dot(pT_bf, do0, dv0)
            dv1 = tl.dot(pT_bf, do1, dv1)
            dv2 = tl.dot(pT_bf, do2, dv2)
            dv3 = tl.dot(pT_bf, do3, dv3)
            dpT = tl.dot(v0, tl.trans(do0))
            dpT = tl.dot(v1, tl.trans(do1), dpT)
            dpT = tl.dot(v2, tl.trans(do2), dpT)
            dpT = tl.dot(v3, tl.trans(do3), dpT)
            dsT = (pT * (dpT - Di[None, :]) * SCALE).to(tl.bfloat16)
            dk0 = tl.dot(dsT, q0, dk0)
            dk1 = tl.dot(dsT, q1, dk1)
            dk2 = tl.dot(dsT, q2, dk2)
            dk3 = tl.dot(dsT, q3, dk3)

        if full_m_end < doc_len:
            offs_m = full_m_end + offs_m_base
            m_mask = offs_m < doc_len
            q_ptrs = q_head_base + (doc_start + offs_m[:, None]).to(tl.int64) * stride_qt
            do_ptrs = do_head_base + (doc_start + offs_m[:, None]).to(tl.int64) * stride_dot
            q0 = tl.load(q_ptrs + d0[None, :], mask=m_mask[:, None], other=0.0)
            q1 = tl.load(q_ptrs + d1[None, :], mask=m_mask[:, None], other=0.0)
            q2 = tl.load(q_ptrs + d2[None, :], mask=m_mask[:, None], other=0.0)
            q3 = tl.load(q_ptrs + d3[None, :], mask=m_mask[:, None], other=0.0)
            do0 = tl.load(do_ptrs + d0[None, :], mask=m_mask[:, None], other=0.0)
            do1 = tl.load(do_ptrs + d1[None, :], mask=m_mask[:, None], other=0.0)
            do2 = tl.load(do_ptrs + d2[None, :], mask=m_mask[:, None], other=0.0)
            do3 = tl.load(do_ptrs + d3[None, :], mask=m_mask[:, None], other=0.0)
            lse = tl.load(lse_head_base + (doc_start + offs_m), mask=m_mask, other=0.0) * 1.4426950408889634
            Di = tl.load(d_head_base + (doc_start + offs_m), mask=m_mask, other=0.0)

            qkT = tl.dot(k0, tl.trans(q0))
            qkT = tl.dot(k1, tl.trans(q1), qkT)
            qkT = tl.dot(k2, tl.trans(q2), qkT)
            qkT = tl.dot(k3, tl.trans(q3), qkT)
            pT = tl.where(m_mask[None, :], tl.math.exp2(qkT * scale_log2 - lse[None, :]), 0.0)
            pT_bf = pT.to(tl.bfloat16)
            dv0 = tl.dot(pT_bf, do0, dv0)
            dv1 = tl.dot(pT_bf, do1, dv1)
            dv2 = tl.dot(pT_bf, do2, dv2)
            dv3 = tl.dot(pT_bf, do3, dv3)
            dpT = tl.dot(v0, tl.trans(do0))
            dpT = tl.dot(v1, tl.trans(do1), dpT)
            dpT = tl.dot(v2, tl.trans(do2), dpT)
            dpT = tl.dot(v3, tl.trans(do3), dpT)
            dsT = (pT * (dpT - Di[None, :]) * SCALE).to(tl.bfloat16)
            dk0 = tl.dot(dsT, q0, dk0)
            dk1 = tl.dot(dsT, q1, dk1)
            dk2 = tl.dot(dsT, q2, dk2)
            dk3 = tl.dot(dsT, q3, dk3)

    off = (
        sub.to(tl.int64) * stride_os
        + (doc_start + offs_n[:, None]).to(tl.int64) * stride_ot
        + hk.to(tl.int64) * stride_oh
    )
    if OUT_BF16:
        tl.store(dK_out_ptr + off + d0[None, :], dk0.to(tl.bfloat16), mask=n_mask[:, None])
        tl.store(dK_out_ptr + off + d1[None, :], dk1.to(tl.bfloat16), mask=n_mask[:, None])
        tl.store(dK_out_ptr + off + d2[None, :], dk2.to(tl.bfloat16), mask=n_mask[:, None])
        tl.store(dK_out_ptr + off + d3[None, :], dk3.to(tl.bfloat16), mask=n_mask[:, None])
        tl.store(dV_out_ptr + off + d0[None, :], dv0.to(tl.bfloat16), mask=n_mask[:, None])
        tl.store(dV_out_ptr + off + d1[None, :], dv1.to(tl.bfloat16), mask=n_mask[:, None])
        tl.store(dV_out_ptr + off + d2[None, :], dv2.to(tl.bfloat16), mask=n_mask[:, None])
        tl.store(dV_out_ptr + off + d3[None, :], dv3.to(tl.bfloat16), mask=n_mask[:, None])
    else:
        tl.store(dK_out_ptr + off + d0[None, :], dk0, mask=n_mask[:, None])
        tl.store(dK_out_ptr + off + d1[None, :], dk1, mask=n_mask[:, None])
        tl.store(dK_out_ptr + off + d2[None, :], dk2, mask=n_mask[:, None])
        tl.store(dK_out_ptr + off + d3[None, :], dk3, mask=n_mask[:, None])
        tl.store(dV_out_ptr + off + d0[None, :], dv0, mask=n_mask[:, None])
        tl.store(dV_out_ptr + off + d1[None, :], dv1, mask=n_mask[:, None])
        tl.store(dV_out_ptr + off + d2[None, :], dv2, mask=n_mask[:, None])
        tl.store(dV_out_ptr + off + d3[None, :], dv3, mask=n_mask[:, None])


class _HopperD512VarlenCausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cu_seqlens: torch.Tensor,
        scale: float,
        lpt_cache: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor]] | None,
    ) -> torch.Tensor:
        batch, heads, seq, dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        q3 = _to_tokens_first_3d(query)
        k3 = _to_tokens_first_3d(key)
        v3 = _to_tokens_first_3d(value)
        total_tokens = q3.shape[0]
        out3 = torch.empty((total_tokens, heads, dim), device=query.device, dtype=torch.bfloat16)
        if total_tokens == 0:
            ctx.save_for_backward(q3, k3, v3, out3, out3, cu_seqlens)
            ctx.meta = (batch, heads, kv_heads, seq, scale, lpt_cache)
            return out3.view(batch, seq, heads, dim)

        lse = torch.empty((heads, total_tokens), device=query.device, dtype=torch.float32)
        q_docs, q_locs = _cached_lpt_table(cu_seqlens, _FWD_BM, is_key=False, cache=lpt_cache)
        _fwd_d512_kv_kernel[(q_docs.numel(), heads)](
            q3,
            k3,
            v3,
            out3,
            lse,
            cu_seqlens,
            q_docs,
            q_locs,
            q3.stride(0),
            q3.stride(1),
            k3.stride(0),
            k3.stride(1),
            v3.stride(0),
            v3.stride(1),
            out3.stride(0),
            out3.stride(1),
            lse.stride(0),
            SCALE=scale,
            GROUP=group,
            BM=_FWD_BM,
            BN=_FWD_BN,
            STAGES=_FWD_STAGES,
            num_warps=_FWD_WARPS,
            num_stages=_FWD_STAGES,
        )
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(q3, k3, v3, out3, lse, cu_seqlens)
            ctx.meta = (batch, heads, kv_heads, seq, scale, lpt_cache)
        return out3.view(batch, seq, heads, dim)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        q3, k3, v3, out3, lse, cu_seqlens = ctx.saved_tensors
        batch, heads, kv_heads, seq, scale, lpt_cache = ctx.meta
        need_q, need_k, need_v = ctx.needs_input_grad[:3]
        total_tokens = q3.shape[0]
        if total_tokens == 0:
            dq = (
                torch.empty((batch, heads, seq, HOPPER_D512_HEAD_DIM), device=q3.device, dtype=q3.dtype)
                if need_q
                else None
            )
            dk = (
                torch.empty((batch, kv_heads, seq, HOPPER_D512_HEAD_DIM), device=k3.device, dtype=k3.dtype)
                if need_k
                else None
            )
            dv = (
                torch.empty((batch, kv_heads, seq, HOPPER_D512_HEAD_DIM), device=v3.device, dtype=v3.dtype)
                if need_v
                else None
            )
            return dq, dk, dv, None, None, None

        group = heads // kv_heads
        do3 = grad_output.reshape(total_tokens, heads, HOPPER_D512_HEAD_DIM)
        if do3.stride(-1) != 1:
            do3 = do3.contiguous()

        delta = torch.empty((heads, total_tokens), device=q3.device, dtype=torch.float32)
        _bwd_preprocess_d_kernel[(triton.cdiv(total_tokens, _PRE_ROWS), heads)](
            out3,
            do3,
            delta,
            total_tokens,
            heads,
            out3.stride(0),
            out3.stride(1),
            do3.stride(0),
            do3.stride(1),
            delta.stride(0),
            D=HOPPER_D512_HEAD_DIM,
            ROWS=_PRE_ROWS,
            num_warps=_PRE_WARPS,
        )

        grad_query = None
        if need_q:
            dq3 = torch.empty((total_tokens, heads, HOPPER_D512_HEAD_DIM), device=q3.device, dtype=torch.bfloat16)
            dq_docs, dq_locs = _cached_lpt_table(cu_seqlens, _DQ_BM, is_key=False, cache=lpt_cache)
            _bwd_dq_d512_kv_kernel[(dq_docs.numel(), heads)](
                q3,
                k3,
                v3,
                do3,
                dq3,
                lse,
                delta,
                cu_seqlens,
                dq_docs,
                dq_locs,
                q3.stride(0),
                q3.stride(1),
                k3.stride(0),
                k3.stride(1),
                v3.stride(0),
                v3.stride(1),
                do3.stride(0),
                do3.stride(1),
                dq3.stride(0),
                dq3.stride(1),
                lse.stride(0),
                SCALE=scale,
                GROUP=group,
                BM=_DQ_BM,
                BN=_DQ_BN,
                STAGES=_DQ_STAGES,
                num_warps=_DQ_WARPS,
                num_stages=_DQ_STAGES,
            )
            grad_query = dq3.view(batch, seq, heads, HOPPER_D512_HEAD_DIM).transpose(1, 2)

        grad_key = None
        grad_value = None
        if need_k or need_v:
            splits = 2 if (group >= 2 and group % 2 == 0) else 1
            h_per_cta = group // splits
            k_docs, k_locs = _cached_lpt_table(cu_seqlens, _DKV_BN, is_key=True, cache=lpt_cache)
            if splits == 1:
                dk3 = torch.empty(
                    (total_tokens, kv_heads, HOPPER_D512_HEAD_DIM), device=k3.device, dtype=torch.bfloat16
                )
                dv3 = torch.empty(
                    (total_tokens, kv_heads, HOPPER_D512_HEAD_DIM), device=v3.device, dtype=torch.bfloat16
                )
                _bwd_dk_dv_fused_kernel[(k_docs.numel(), kv_heads)](
                    q3,
                    k3,
                    v3,
                    do3,
                    dk3,
                    dv3,
                    lse,
                    delta,
                    cu_seqlens,
                    k_docs,
                    k_locs,
                    q3.stride(0),
                    q3.stride(1),
                    k3.stride(0),
                    k3.stride(1),
                    v3.stride(0),
                    v3.stride(1),
                    do3.stride(0),
                    do3.stride(1),
                    0,
                    dk3.stride(0),
                    dk3.stride(1),
                    lse.stride(0),
                    SCALE=scale,
                    GROUP=group,
                    H_PER_CTA=h_per_cta,
                    BM=_DKV_BM,
                    BN=_DKV_BN,
                    STAGES=_DKV_STAGES,
                    OUT_BF16=True,
                    num_warps=_DKV_WARPS,
                    num_stages=_DKV_STAGES,
                )
            else:
                dk_part = torch.empty(
                    (splits, total_tokens, kv_heads, HOPPER_D512_HEAD_DIM), device=k3.device, dtype=torch.float32
                )
                dv_part = torch.empty(
                    (splits, total_tokens, kv_heads, HOPPER_D512_HEAD_DIM), device=v3.device, dtype=torch.float32
                )
                _bwd_dk_dv_fused_kernel[(k_docs.numel(), kv_heads * splits)](
                    q3,
                    k3,
                    v3,
                    do3,
                    dk_part,
                    dv_part,
                    lse,
                    delta,
                    cu_seqlens,
                    k_docs,
                    k_locs,
                    q3.stride(0),
                    q3.stride(1),
                    k3.stride(0),
                    k3.stride(1),
                    v3.stride(0),
                    v3.stride(1),
                    do3.stride(0),
                    do3.stride(1),
                    dk_part.stride(0),
                    dk_part.stride(1),
                    dk_part.stride(2),
                    lse.stride(0),
                    SCALE=scale,
                    GROUP=group,
                    H_PER_CTA=h_per_cta,
                    BM=_DKV_BM,
                    BN=_DKV_BN,
                    STAGES=_DKV_STAGES,
                    OUT_BF16=False,
                    num_warps=_DKV_WARPS,
                    num_stages=_DKV_STAGES,
                )
                dk3 = torch.empty(
                    (total_tokens, kv_heads, HOPPER_D512_HEAD_DIM), device=k3.device, dtype=torch.bfloat16
                )
                dv3 = torch.empty(
                    (total_tokens, kv_heads, HOPPER_D512_HEAD_DIM), device=v3.device, dtype=torch.bfloat16
                )
                _reduce_splits_2_kernel[(triton.cdiv(total_tokens, _REDUCE_ROWS), kv_heads)](
                    dk_part,
                    dv_part,
                    dk3,
                    dv3,
                    total_tokens,
                    kv_heads,
                    dk_part.stride(0),
                    dk_part.stride(1),
                    dk_part.stride(2),
                    dk3.stride(0),
                    dk3.stride(1),
                    SPLITS=splits,
                    D=HOPPER_D512_HEAD_DIM,
                    ROWS=_REDUCE_ROWS,
                    num_warps=_REDUCE_WARPS,
                )
            if need_k:
                grad_key = dk3.view(batch, seq, kv_heads, HOPPER_D512_HEAD_DIM).transpose(1, 2)
            if need_v:
                grad_value = dv3.view(batch, seq, kv_heads, HOPPER_D512_HEAD_DIM).transpose(1, 2)

        return grad_query, grad_key, grad_value, None, None, None


def supports_hopper_d512_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    """Whether ``hopper_d512_varlen_causal_attention`` serves ``[B, H, S, D]`` on this device and dtype."""
    return (
        is_hopper_gpu()
        and query.is_cuda
        and query.dtype == torch.bfloat16
        and key.dtype == torch.bfloat16
        and value.dtype == torch.bfloat16
        and query.shape[-1] == HOPPER_D512_HEAD_DIM
        and key.shape[-1] == HOPPER_D512_HEAD_DIM
        and value.shape[-1] == HOPPER_D512_HEAD_DIM
        and key.shape[1] == value.shape[1]
        and query.shape[1] % key.shape[1] == 0
        and not torch.are_deterministic_algorithms_enabled()
    )


def hopper_d512_varlen_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scaling: float,
    *,
    lpt_cache: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> torch.Tensor:
    """Varlen causal attention for 512-wide bf16 heads on Hopper. Takes ``[B, H, S, 512]`` and returns ``[B, S, H, 512]``."""
    with torch.autocast(query.device.type, enabled=False):
        return _HopperD512VarlenCausalAttention.apply(query, key, value, cu_seqlens, float(scaling), lpt_cache)


def warm_hopper_d512_attention(
    heads: int,
    kv_heads: int,
    *,
    scaling: float,
    device: torch.device,
) -> None:
    """Compile the Hopper d=512 forward and backward Triton kernels once at load so no rank compiles mid-run."""
    if not is_hopper_gpu() or heads % kv_heads != 0:
        return
    cu_seqlens = torch.tensor([0, 128, 193], device=device, dtype=torch.int32)
    lpt_cache: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor]] = {}
    q = torch.zeros((1, heads, 193, HOPPER_D512_HEAD_DIM), device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.zeros((1, kv_heads, 193, HOPPER_D512_HEAD_DIM), device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.zeros((1, kv_heads, 193, HOPPER_D512_HEAD_DIM), device=device, dtype=torch.bfloat16, requires_grad=True)
    out = hopper_d512_varlen_causal_attention(q, k, v, cu_seqlens, scaling, lpt_cache=lpt_cache)
    out.sum().backward()
