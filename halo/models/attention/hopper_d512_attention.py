"""Hopper (SM90) Triton varlen causal FlashAttention for 512-wide GQA heads.

Serves both distinct-KV ``[B, H, S, 512]`` inputs and Gemma 4 ``k_eq_v`` ``w_k``-absorbed inputs (where ``Q`` and ``V``
are channel-permuted via involution ``[64:128] <-> [256:320]`` and ``K`` holds only the 128 rotated channels) with
zero KV head repeat copy and longest-processing-time-first block scheduling across packed documents.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.hardware import is_hopper_gpu

HOPPER_D512_HEAD_DIM = 512
HOPPER_D512_ROT_DIM = 128

_FWD_BM, _FWD_BN_KV, _FWD_BN_KEQV, _FWD_WARPS, _FWD_STAGES = 64, 32, 64, 8, 2
_DQ_BM, _DQ_BN, _DQ_WARPS, _DQ_STAGES = 32, 64, 4, 2
_DKV_BM, _DKV_BN, _DKV_WARPS, _DKV_STAGES = 32, 16, 4, 2
_PRE_ROWS, _PRE_WARPS, _REDUCE_ROWS, _REDUCE_WARPS = 4, 4, 4, 4
_LOG2E = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)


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
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    blocks = sorted(
        (
            ((doc_len - off) if is_key else min(doc_len, off + block_size), doc, off)
            for doc, doc_len in enumerate(lengths)
            for off in range(0, doc_len, block_size)
        ),
        key=lambda item: -item[0],
    )
    table = (
        torch.tensor([item[1] for item in blocks], device=cu_seqlens.device, dtype=torch.int32),
        torch.tensor([item[2] for item in blocks], device=cu_seqlens.device, dtype=torch.int32),
    )
    if cache is not None:
        cache[key] = table
    return table


def _to_tokens_first_3d(tensor: torch.Tensor) -> torch.Tensor:
    """View ``[B, H, S, D]`` as ``[B*S, H, D]`` with contiguous last dim; zero-copy for ``B == 1`` or tokens-first."""
    batch, heads, seq, dim = tensor.shape
    tf = tensor.transpose(1, 2)
    if batch == 1:
        view = tf.squeeze(0)
        return view if view.stride(-1) == 1 else view.contiguous()
    return tf.view(batch * seq, heads, dim) if tf.is_contiguous() else tf.contiguous().view(batch * seq, heads, dim)


@triton.jit
def _bwd_preprocess_d_kernel(
    O_ptr,
    dO_ptr,
    D_ptr,
    dOP_ptr,
    T,
    Hq,
    stride_dot,
    stride_doh,
    D: tl.constexpr,
    ROWS: tl.constexpr,
    WRITE_PERM: tl.constexpr,
):
    blk, hq = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, D)
    idx = (
        tl.where((offs >= 64) & (offs < 128), offs + 192, tl.where((offs >= 256) & (offs < 320), offs - 192, offs))
        if WRITE_PERM
        else offs
    )
    for i in tl.static_range(ROWS):
        t = blk * ROWS + i
        if t < T:
            o = tl.load(O_ptr + (t * Hq + hq) * D + idx).to(tl.float32)
            do = tl.load(dO_ptr + t * stride_dot + hq * stride_doh + idx)
            tl.store(D_ptr + hq * T + t, tl.sum(o * do.to(tl.float32), axis=0))
            if WRITE_PERM:
                tl.store(dOP_ptr + (t * Hq + hq) * D + offs, do)


@triton.jit
def _reduce_splits_kernel(
    PK_ptr,
    PV_ptr,
    OK_ptr,
    OV_ptr,
    T,
    Hk,
    SPLITS: tl.constexpr,
    DK_DIM: tl.constexpr,
    DV_DIM: tl.constexpr,
    ROWS: tl.constexpr,
):
    blk, hk = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    dk_offs, dv_offs = tl.arange(0, DK_DIM), tl.arange(0, DV_DIM)
    for i in tl.static_range(ROWS):
        t = blk * ROWS + i
        if t < T:
            ak, av = tl.zeros([DK_DIM], dtype=tl.float32), tl.zeros([DV_DIM], dtype=tl.float32)
            for s in tl.static_range(SPLITS):
                slot = (s * T + t) * Hk + hk
                ak += tl.load(PK_ptr + slot * DK_DIM + dk_offs)
                av += tl.load(PV_ptr + slot * DV_DIM + dv_offs)
            out_slot = t * Hk + hk
            tl.store(OK_ptr + out_slot * DK_DIM + dk_offs, ak.to(tl.bfloat16))
            tl.store(OV_ptr + out_slot * DV_DIM + dv_offs, av.to(tl.bfloat16))


@triton.jit
def _fwd_d512_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    LSE_ptr,
    cu_seqlens_ptr,
    q_block_doc_ptr,
    q_block_local_ptr,
    T,
    Hq,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    SCALE: tl.constexpr,
    GROUP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    STAGES: tl.constexpr,
    KEQV: tl.constexpr,
):
    blk, hq = tl.program_id(0), tl.program_id(1)
    hk = hq // GROUP
    doc, q_local = tl.load(q_block_doc_ptr + blk), tl.load(q_block_local_ptr + blk)
    doc_start = tl.load(cu_seqlens_ptr + doc)
    doc_len = tl.load(cu_seqlens_ptr + doc + 1) - doc_start

    offs_m = q_local + tl.arange(0, BM)
    m_mask = offs_m < doc_len
    d0 = tl.arange(0, 128)
    d1, d2, d3 = 128 + d0, 256 + d0, 384 + d0

    qp = Q_ptr + (doc_start + offs_m[:, None]).to(tl.int64) * stride_qt + hq.to(tl.int64) * stride_qh
    q0 = tl.load(qp + d0[None, :], mask=m_mask[:, None], other=0.0)
    q1 = tl.load(qp + d1[None, :], mask=m_mask[:, None], other=0.0)
    q2 = tl.load(qp + d2[None, :], mask=m_mask[:, None], other=0.0)
    q3 = tl.load(qp + d3[None, :], mask=m_mask[:, None], other=0.0)

    k_head, v_head = K_ptr + hk.to(tl.int64) * stride_kh, V_ptr + hk.to(tl.int64) * stride_vh
    offs_n_base = tl.arange(0, BN)
    m_i = tl.full([BM], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc0 = tl.zeros([BM, 128], dtype=tl.float32)
    acc1 = tl.zeros([BM, 128], dtype=tl.float32)
    acc2 = tl.zeros([BM, 128], dtype=tl.float32)
    acc3 = tl.zeros([BM, 128], dtype=tl.float32)
    scale_log2 = SCALE * _LOG2E
    kv_end = tl.minimum(doc_len, q_local + BM)
    full_end = (q_local // BN) * BN

    for n0 in tl.range(0, full_end, BN, num_stages=STAGES):
        offs_n = n0 + offs_n_base
        k_ptrs = k_head + (doc_start + offs_n[:, None]).to(tl.int64) * stride_kt
        v_ptrs = v_head + (doc_start + offs_n[:, None]).to(tl.int64) * stride_vt
        k0 = tl.load(k_ptrs + d0[None, :])
        kv_src = v_ptrs if KEQV else k_ptrs
        k1, k2, k3 = tl.load(kv_src + d1[None, :]), tl.load(kv_src + d2[None, :]), tl.load(kv_src + d3[None, :])
        qk = tl.dot(q0, tl.trans(k0))
        qk = tl.dot(q1, tl.trans(k1), qk)
        qk = tl.dot(q2, tl.trans(k2), qk)
        qk = tl.dot(q3, tl.trans(k3), qk) * scale_log2
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 *= alpha[:, None]
        acc1 *= alpha[:, None]
        acc2 *= alpha[:, None]
        acc3 *= alpha[:, None]
        p_bf = p.to(tl.bfloat16)
        v0 = tl.load(v_ptrs + d0[None, :])
        v1 = k1 if KEQV else tl.load(v_ptrs + d1[None, :])
        v2 = k2 if KEQV else tl.load(v_ptrs + d2[None, :])
        v3 = k3 if KEQV else tl.load(v_ptrs + d3[None, :])
        acc0 = tl.dot(p_bf, v0, acc0)
        acc1 = tl.dot(p_bf, v1, acc1)
        acc2 = tl.dot(p_bf, v2, acc2)
        acc3 = tl.dot(p_bf, v3, acc3)
        m_i = m_ij

    for n0 in range(full_end, kv_end, BN):
        offs_n = n0 + offs_n_base
        n_mask = offs_n < doc_len
        k_ptrs = k_head + (doc_start + offs_n[:, None]).to(tl.int64) * stride_kt
        v_ptrs = v_head + (doc_start + offs_n[:, None]).to(tl.int64) * stride_vt
        k0 = tl.load(k_ptrs + d0[None, :], mask=n_mask[:, None], other=0.0)
        kv_src = v_ptrs if KEQV else k_ptrs
        k1 = tl.load(kv_src + d1[None, :], mask=n_mask[:, None], other=0.0)
        k2 = tl.load(kv_src + d2[None, :], mask=n_mask[:, None], other=0.0)
        k3 = tl.load(kv_src + d3[None, :], mask=n_mask[:, None], other=0.0)
        qk = tl.dot(q0, tl.trans(k0))
        qk = tl.dot(q1, tl.trans(k1), qk)
        qk = tl.dot(q2, tl.trans(k2), qk)
        qk = tl.dot(q3, tl.trans(k3), qk) * scale_log2
        qk = tl.where((offs_n[None, :] <= offs_m[:, None]) & n_mask[None, :], qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 *= alpha[:, None]
        acc1 *= alpha[:, None]
        acc2 *= alpha[:, None]
        acc3 *= alpha[:, None]
        p_bf = p.to(tl.bfloat16)
        v0 = tl.load(v_ptrs + d0[None, :], mask=n_mask[:, None], other=0.0)
        v1 = k1 if KEQV else tl.load(v_ptrs + d1[None, :], mask=n_mask[:, None], other=0.0)
        v2 = k2 if KEQV else tl.load(v_ptrs + d2[None, :], mask=n_mask[:, None], other=0.0)
        v3 = k3 if KEQV else tl.load(v_ptrs + d3[None, :], mask=n_mask[:, None], other=0.0)
        acc0 = tl.dot(p_bf, v0, acc0)
        acc1 = tl.dot(p_bf, v1, acc1)
        acc2 = tl.dot(p_bf, v2, acc2)
        acc3 = tl.dot(p_bf, v3, acc3)
        m_i = m_ij

    inv_l = 1.0 / l_i
    o_d0 = tl.where(d0 < 64, d0, 192 + d0) if KEQV else d0
    o_d2 = tl.where(d0 < 64, 64 + d0, 256 + d0) if KEQV else d2
    op = O_ptr + ((doc_start + offs_m[:, None]).to(tl.int64) * Hq + hq.to(tl.int64)) * 512
    tl.store(op + o_d0[None, :], (acc0 * inv_l[:, None]).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(op + d1[None, :], (acc1 * inv_l[:, None]).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(op + o_d2[None, :], (acc2 * inv_l[:, None]).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(op + d3[None, :], (acc3 * inv_l[:, None]).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(LSE_ptr + hq.to(tl.int64) * T + (doc_start + offs_m), m_i * _LN2 + tl.log(l_i), mask=m_mask)


@triton.jit
def _bwd_dq_d512_kernel(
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
    T,
    Hq,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_dot,
    stride_doh,
    SCALE: tl.constexpr,
    GROUP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    STAGES: tl.constexpr,
    KEQV: tl.constexpr,
):
    blk, hq = tl.program_id(0), tl.program_id(1)
    hk = hq // GROUP
    doc, q_local = tl.load(q_block_doc_ptr + blk), tl.load(q_block_local_ptr + blk)
    doc_start = tl.load(cu_seqlens_ptr + doc)
    doc_len = tl.load(cu_seqlens_ptr + doc + 1) - doc_start

    offs_m = q_local + tl.arange(0, BM)
    m_mask = offs_m < doc_len
    d0 = tl.arange(0, 128)
    d1, d2, d3 = 128 + d0, 256 + d0, 384 + d0

    qp = Q_ptr + (doc_start + offs_m[:, None]).to(tl.int64) * stride_qt + hq.to(tl.int64) * stride_qh
    dop = dO_ptr + (doc_start + offs_m[:, None]).to(tl.int64) * stride_dot + hq.to(tl.int64) * stride_doh
    q0 = tl.load(qp + d0[None, :], mask=m_mask[:, None], other=0.0)
    q1 = tl.load(qp + d1[None, :], mask=m_mask[:, None], other=0.0)
    q2 = tl.load(qp + d2[None, :], mask=m_mask[:, None], other=0.0)
    q3 = tl.load(qp + d3[None, :], mask=m_mask[:, None], other=0.0)
    do0 = tl.load(dop + d0[None, :], mask=m_mask[:, None], other=0.0)
    do1 = tl.load(dop + d1[None, :], mask=m_mask[:, None], other=0.0)
    do2 = tl.load(dop + d2[None, :], mask=m_mask[:, None], other=0.0)
    do3 = tl.load(dop + d3[None, :], mask=m_mask[:, None], other=0.0)
    lse_log2 = tl.load(LSE_ptr + hq.to(tl.int64) * T + (doc_start + offs_m), mask=m_mask, other=0.0) * _LOG2E
    Di = tl.load(D_ptr + hq.to(tl.int64) * T + (doc_start + offs_m), mask=m_mask, other=0.0)

    k_head, v_head = K_ptr + hk.to(tl.int64) * stride_kh, V_ptr + hk.to(tl.int64) * stride_vh
    offs_n_base = tl.arange(0, BN)
    dq0 = tl.zeros([BM, 128], dtype=tl.float32)
    dq1 = tl.zeros([BM, 128], dtype=tl.float32)
    dq2 = tl.zeros([BM, 128], dtype=tl.float32)
    dq3 = tl.zeros([BM, 128], dtype=tl.float32)
    scale_log2 = SCALE * _LOG2E
    kv_end = tl.minimum(doc_len, q_local + BM)
    full_end = (q_local // BN) * BN

    for n0 in tl.range(0, full_end, BN, num_stages=STAGES):
        offs_n = n0 + offs_n_base
        k_ptrs = k_head + (doc_start + offs_n[:, None]).to(tl.int64) * stride_kt
        v_ptrs = v_head + (doc_start + offs_n[:, None]).to(tl.int64) * stride_vt
        k0 = tl.load(k_ptrs + d0[None, :])
        v0, v1 = tl.load(v_ptrs + d0[None, :]), tl.load(v_ptrs + d1[None, :])
        v2, v3 = tl.load(v_ptrs + d2[None, :]), tl.load(v_ptrs + d3[None, :])
        k1 = v1 if KEQV else tl.load(k_ptrs + d1[None, :])
        k2 = v2 if KEQV else tl.load(k_ptrs + d2[None, :])
        k3 = v3 if KEQV else tl.load(k_ptrs + d3[None, :])
        qk = tl.dot(q0, tl.trans(k0))
        qk = tl.dot(q1, tl.trans(k1), qk)
        qk = tl.dot(q2, tl.trans(k2), qk)
        qk = tl.dot(q3, tl.trans(k3), qk)
        p = tl.math.exp2(qk * scale_log2 - lse_log2[:, None])
        dp = tl.dot(do0, tl.trans(v0))
        dp = tl.dot(do1, tl.trans(v1), dp)
        dp = tl.dot(do2, tl.trans(v2), dp)
        dp = tl.dot(do3, tl.trans(v3), dp)
        ds = (p * (dp - Di[:, None])).to(tl.bfloat16)
        dq0 = tl.dot(ds, k0, dq0)
        dq1 = tl.dot(ds, k1, dq1)
        dq2 = tl.dot(ds, k2, dq2)
        dq3 = tl.dot(ds, k3, dq3)

    for n0 in range(full_end, kv_end, BN):
        offs_n = n0 + offs_n_base
        n_mask = offs_n < doc_len
        k_ptrs = k_head + (doc_start + offs_n[:, None]).to(tl.int64) * stride_kt
        v_ptrs = v_head + (doc_start + offs_n[:, None]).to(tl.int64) * stride_vt
        k0 = tl.load(k_ptrs + d0[None, :], mask=n_mask[:, None], other=0.0)
        v0 = tl.load(v_ptrs + d0[None, :], mask=n_mask[:, None], other=0.0)
        v1 = tl.load(v_ptrs + d1[None, :], mask=n_mask[:, None], other=0.0)
        v2 = tl.load(v_ptrs + d2[None, :], mask=n_mask[:, None], other=0.0)
        v3 = tl.load(v_ptrs + d3[None, :], mask=n_mask[:, None], other=0.0)
        k1 = v1 if KEQV else tl.load(k_ptrs + d1[None, :], mask=n_mask[:, None], other=0.0)
        k2 = v2 if KEQV else tl.load(k_ptrs + d2[None, :], mask=n_mask[:, None], other=0.0)
        k3 = v3 if KEQV else tl.load(k_ptrs + d3[None, :], mask=n_mask[:, None], other=0.0)
        qk = tl.dot(q0, tl.trans(k0))
        qk = tl.dot(q1, tl.trans(k1), qk)
        qk = tl.dot(q2, tl.trans(k2), qk)
        qk = tl.dot(q3, tl.trans(k3), qk)
        p = tl.where(
            (offs_n[None, :] <= offs_m[:, None]) & n_mask[None, :],
            tl.math.exp2(qk * scale_log2 - lse_log2[:, None]),
            0.0,
        )
        dp = tl.dot(do0, tl.trans(v0))
        dp = tl.dot(do1, tl.trans(v1), dp)
        dp = tl.dot(do2, tl.trans(v2), dp)
        dp = tl.dot(do3, tl.trans(v3), dp)
        ds = (p * (dp - Di[:, None])).to(tl.bfloat16)
        dq0 = tl.dot(ds, k0, dq0)
        dq1 = tl.dot(ds, k1, dq1)
        dq2 = tl.dot(ds, k2, dq2)
        dq3 = tl.dot(ds, k3, dq3)

    dqp = dQ_ptr + ((doc_start + offs_m[:, None]).to(tl.int64) * Hq + hq.to(tl.int64)) * 512
    tl.store(dqp + d0[None, :], (dq0 * SCALE).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(dqp + d1[None, :], (dq1 * SCALE).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(dqp + d2[None, :], (dq2 * SCALE).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(dqp + d3[None, :], (dq3 * SCALE).to(tl.bfloat16), mask=m_mask[:, None])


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
    T,
    Hk,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_dot,
    stride_doh,
    SCALE: tl.constexpr,
    GROUP: tl.constexpr,
    H_PER_CTA: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    STAGES: tl.constexpr,
    OUT_BF16: tl.constexpr,
    KEQV: tl.constexpr,
):
    blk, h_slot = tl.program_id(0), tl.program_id(1)
    splits: tl.constexpr = GROUP // H_PER_CTA
    hk, sub = h_slot // splits, h_slot % splits
    hq_start = hk * GROUP + sub * H_PER_CTA

    doc, k_local = tl.load(k_block_doc_ptr + blk), tl.load(k_block_local_ptr + blk)
    doc_start = tl.load(cu_seqlens_ptr + doc)
    doc_len = tl.load(cu_seqlens_ptr + doc + 1) - doc_start

    offs_n = k_local + tl.arange(0, BN)
    n_mask = offs_n < doc_len
    d0 = tl.arange(0, 128)
    d1, d2, d3 = 128 + d0, 256 + d0, 384 + d0

    kp = K_ptr + (doc_start + offs_n[:, None]).to(tl.int64) * stride_kt + hk.to(tl.int64) * stride_kh
    vp = V_ptr + (doc_start + offs_n[:, None]).to(tl.int64) * stride_vt + hk.to(tl.int64) * stride_vh
    k0 = tl.load(kp + d0[None, :], mask=n_mask[:, None], other=0.0)
    v0 = tl.load(vp + d0[None, :], mask=n_mask[:, None], other=0.0)
    v1 = tl.load(vp + d1[None, :], mask=n_mask[:, None], other=0.0)
    v2 = tl.load(vp + d2[None, :], mask=n_mask[:, None], other=0.0)
    v3 = tl.load(vp + d3[None, :], mask=n_mask[:, None], other=0.0)
    k1 = v1 if KEQV else tl.load(kp + d1[None, :], mask=n_mask[:, None], other=0.0)
    k2 = v2 if KEQV else tl.load(kp + d2[None, :], mask=n_mask[:, None], other=0.0)
    k3 = v3 if KEQV else tl.load(kp + d3[None, :], mask=n_mask[:, None], other=0.0)

    dk0 = tl.zeros([BN, 128], dtype=tl.float32)
    dk1 = dk0 if KEQV else tl.zeros([BN, 128], dtype=tl.float32)
    dk2 = dk0 if KEQV else tl.zeros([BN, 128], dtype=tl.float32)
    dk3 = dk0 if KEQV else tl.zeros([BN, 128], dtype=tl.float32)
    dv0 = tl.zeros([BN, 128], dtype=tl.float32)
    dv1 = tl.zeros([BN, 128], dtype=tl.float32)
    dv2 = tl.zeros([BN, 128], dtype=tl.float32)
    dv3 = tl.zeros([BN, 128], dtype=tl.float32)
    scale_log2 = SCALE * _LOG2E
    offs_m_base = tl.arange(0, BM)
    lower_start = tl.minimum(doc_len, k_local + BM)
    full_m_end = lower_start + tl.maximum(0, (doc_len - lower_start) // BM) * BM

    for g in range(H_PER_CTA):
        hq = (hq_start + g).to(tl.int64)
        q_head, do_head = Q_ptr + hq * stride_qh, dO_ptr + hq * stride_doh
        lse_head, d_head = LSE_ptr + hq * T, D_ptr + hq * T

        for m0 in tl.range(lower_start, full_m_end, BM, num_stages=STAGES):
            offs_m = m0 + offs_m_base
            qp = q_head + (doc_start + offs_m[:, None]).to(tl.int64) * stride_qt
            dop = do_head + (doc_start + offs_m[:, None]).to(tl.int64) * stride_dot
            q0, q1 = tl.load(qp + d0[None, :]), tl.load(qp + d1[None, :])
            q2, q3 = tl.load(qp + d2[None, :]), tl.load(qp + d3[None, :])
            do0, do1 = tl.load(dop + d0[None, :]), tl.load(dop + d1[None, :])
            do2, do3 = tl.load(dop + d2[None, :]), tl.load(dop + d3[None, :])
            lse = tl.load(lse_head + (doc_start + offs_m)) * _LOG2E
            Di = tl.load(d_head + (doc_start + offs_m))

            qkT = tl.dot(k0, tl.trans(q0))
            qkT = tl.dot(v1 if KEQV else k1, tl.trans(q1), qkT)
            qkT = tl.dot(v2 if KEQV else k2, tl.trans(q2), qkT)
            qkT = tl.dot(v3 if KEQV else k3, tl.trans(q3), qkT)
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
            if KEQV:
                dv1 = tl.dot(dsT, q1, dv1)
                dv2 = tl.dot(dsT, q2, dv2)
                dv3 = tl.dot(dsT, q3, dv3)
            else:
                dk1 = tl.dot(dsT, q1, dk1)
                dk2 = tl.dot(dsT, q2, dk2)
                dk3 = tl.dot(dsT, q3, dk3)

        for edge in tl.static_range(2):
            m0 = k_local if edge == 0 else full_m_end
            if edge == 0 or full_m_end < doc_len:
                offs_m = m0 + offs_m_base
                m_mask = offs_m < doc_len
                qp = q_head + (doc_start + offs_m[:, None]).to(tl.int64) * stride_qt
                dop = do_head + (doc_start + offs_m[:, None]).to(tl.int64) * stride_dot
                q0 = tl.load(qp + d0[None, :], mask=m_mask[:, None], other=0.0)
                q1 = tl.load(qp + d1[None, :], mask=m_mask[:, None], other=0.0)
                q2 = tl.load(qp + d2[None, :], mask=m_mask[:, None], other=0.0)
                q3 = tl.load(qp + d3[None, :], mask=m_mask[:, None], other=0.0)
                do0 = tl.load(dop + d0[None, :], mask=m_mask[:, None], other=0.0)
                do1 = tl.load(dop + d1[None, :], mask=m_mask[:, None], other=0.0)
                do2 = tl.load(dop + d2[None, :], mask=m_mask[:, None], other=0.0)
                do3 = tl.load(dop + d3[None, :], mask=m_mask[:, None], other=0.0)
                lse = tl.load(lse_head + (doc_start + offs_m), mask=m_mask, other=0.0) * _LOG2E
                Di = tl.load(d_head + (doc_start + offs_m), mask=m_mask, other=0.0)

                qkT = tl.dot(k0, tl.trans(q0))
                qkT = tl.dot(v1 if KEQV else k1, tl.trans(q1), qkT)
                qkT = tl.dot(v2 if KEQV else k2, tl.trans(q2), qkT)
                qkT = tl.dot(v3 if KEQV else k3, tl.trans(q3), qkT)
                pT = tl.where(
                    (offs_n[:, None] <= offs_m[None, :]) & m_mask[None, :],
                    tl.math.exp2(qkT * scale_log2 - lse[None, :]),
                    0.0,
                )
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
                if KEQV:
                    dv1 = tl.dot(dsT, q1, dv1)
                    dv2 = tl.dot(dsT, q2, dv2)
                    dv3 = tl.dot(dsT, q3, dv3)
                else:
                    dk1 = tl.dot(dsT, q1, dk1)
                    dk2 = tl.dot(dsT, q2, dk2)
                    dk3 = tl.dot(dsT, q3, dk3)

    dk_dim: tl.constexpr = 128 if KEQV else 512
    slot_base = (sub.to(tl.int64) * T + (doc_start + offs_n[:, None]).to(tl.int64)) * Hk + hk.to(tl.int64)
    ok_p, ov_p = dK_out_ptr + slot_base * dk_dim, dV_out_ptr + slot_base * 512
    out_dtype = tl.bfloat16 if OUT_BF16 else tl.float32
    tl.store(ok_p + d0[None, :], dk0.to(out_dtype), mask=n_mask[:, None])
    if not KEQV:
        tl.store(ok_p + d1[None, :], dk1.to(out_dtype), mask=n_mask[:, None])
        tl.store(ok_p + d2[None, :], dk2.to(out_dtype), mask=n_mask[:, None])
        tl.store(ok_p + d3[None, :], dk3.to(out_dtype), mask=n_mask[:, None])
    tl.store(ov_p + d0[None, :], dv0.to(out_dtype), mask=n_mask[:, None])
    tl.store(ov_p + d1[None, :], dv1.to(out_dtype), mask=n_mask[:, None])
    tl.store(ov_p + d2[None, :], dv2.to(out_dtype), mask=n_mask[:, None])
    tl.store(ov_p + d3[None, :], dv3.to(out_dtype), mask=n_mask[:, None])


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
        keqv_perm: bool,
    ) -> torch.Tensor:
        batch, heads, seq, dim = query.shape
        kv_heads, k_dim = key.shape[1], key.shape[-1]
        q3, k3, v3 = _to_tokens_first_3d(query), _to_tokens_first_3d(key), _to_tokens_first_3d(value)
        total_tokens = q3.shape[0]
        out3 = torch.empty((total_tokens, heads, dim), device=query.device, dtype=torch.bfloat16)
        if total_tokens == 0:
            ctx.save_for_backward(q3, k3, v3, out3, out3, cu_seqlens)
            ctx.meta = (batch, heads, kv_heads, k_dim, seq, scale, lpt_cache, keqv_perm)
            return out3.view(batch, seq, heads, dim)

        lse = torch.empty((heads, total_tokens), device=query.device, dtype=torch.float32)
        q_docs, q_locs = _cached_lpt_table(cu_seqlens, _FWD_BM, is_key=False, cache=lpt_cache)
        _fwd_d512_kernel[(q_docs.numel(), heads)](
            q3,
            k3,
            v3,
            out3,
            lse,
            cu_seqlens,
            q_docs,
            q_locs,
            total_tokens,
            heads,
            q3.stride(0),
            q3.stride(1),
            k3.stride(0),
            k3.stride(1),
            v3.stride(0),
            v3.stride(1),
            SCALE=scale,
            GROUP=heads // kv_heads,
            BM=_FWD_BM,
            BN=_FWD_BN_KEQV if keqv_perm else _FWD_BN_KV,
            STAGES=_FWD_STAGES,
            KEQV=keqv_perm,
            num_warps=_FWD_WARPS,
            num_stages=_FWD_STAGES,
        )
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(q3, k3, v3, out3, lse, cu_seqlens)
            ctx.meta = (batch, heads, kv_heads, k_dim, seq, scale, lpt_cache, keqv_perm)
        return out3.view(batch, seq, heads, dim)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        q3, k3, v3, out3, lse, cu_seqlens = ctx.saved_tensors
        batch, heads, kv_heads, k_dim, seq, scale, lpt_cache, keqv_perm = ctx.meta
        need_q, need_k, need_v = ctx.needs_input_grad[:3]
        total_tokens = q3.shape[0]
        if total_tokens == 0:
            return (
                torch.empty((batch, heads, seq, HOPPER_D512_HEAD_DIM), device=q3.device, dtype=q3.dtype)
                if need_q
                else None,
                torch.empty((batch, kv_heads, seq, k_dim), device=k3.device, dtype=k3.dtype) if need_k else None,
                torch.empty((batch, kv_heads, seq, HOPPER_D512_HEAD_DIM), device=v3.device, dtype=v3.dtype)
                if need_v
                else None,
                None,
                None,
                None,
                None,
            )

        group = heads // kv_heads
        do3 = grad_output.reshape(total_tokens, heads, HOPPER_D512_HEAD_DIM)
        if do3.stride(-1) != 1:
            do3 = do3.contiguous()

        delta = torch.empty((heads, total_tokens), device=q3.device, dtype=torch.float32)
        do_bwd = (
            torch.empty((total_tokens, heads, HOPPER_D512_HEAD_DIM), device=do3.device, dtype=do3.dtype)
            if keqv_perm
            else do3
        )
        _bwd_preprocess_d_kernel[(triton.cdiv(total_tokens, _PRE_ROWS), heads)](
            out3,
            do3,
            delta,
            do_bwd,
            total_tokens,
            heads,
            do3.stride(0),
            do3.stride(1),
            D=HOPPER_D512_HEAD_DIM,
            ROWS=_PRE_ROWS,
            WRITE_PERM=keqv_perm,
            num_warps=_PRE_WARPS,
        )

        grad_query = None
        if need_q:
            dq3 = torch.empty((total_tokens, heads, HOPPER_D512_HEAD_DIM), device=q3.device, dtype=torch.bfloat16)
            dq_docs, dq_locs = _cached_lpt_table(cu_seqlens, _DQ_BM, is_key=False, cache=lpt_cache)
            _bwd_dq_d512_kernel[(dq_docs.numel(), heads)](
                q3,
                k3,
                v3,
                do_bwd,
                dq3,
                lse,
                delta,
                cu_seqlens,
                dq_docs,
                dq_locs,
                total_tokens,
                heads,
                q3.stride(0),
                q3.stride(1),
                k3.stride(0),
                k3.stride(1),
                v3.stride(0),
                v3.stride(1),
                do_bwd.stride(0),
                do_bwd.stride(1),
                SCALE=scale,
                GROUP=group,
                BM=_DQ_BM,
                BN=_DQ_BN,
                STAGES=_DQ_STAGES,
                KEQV=keqv_perm,
                num_warps=_DQ_WARPS,
                num_stages=_DQ_STAGES,
            )
            grad_query = dq3.view(batch, seq, heads, HOPPER_D512_HEAD_DIM).transpose(1, 2)

        grad_key = grad_value = None
        if need_k or need_v:
            splits = 2 if (group >= 2 and group % 2 == 0) else 1
            k_docs, k_locs = _cached_lpt_table(cu_seqlens, _DKV_BN, is_key=True, cache=lpt_cache)
            out_bf16 = splits == 1
            buf_dtype = torch.bfloat16 if out_bf16 else torch.float32
            dk_buf = torch.empty((splits, total_tokens, kv_heads, k_dim), device=k3.device, dtype=buf_dtype)
            dv_buf = torch.empty(
                (splits, total_tokens, kv_heads, HOPPER_D512_HEAD_DIM), device=v3.device, dtype=buf_dtype
            )
            _bwd_dk_dv_fused_kernel[(k_docs.numel(), kv_heads * splits)](
                q3,
                k3,
                v3,
                do_bwd,
                dk_buf,
                dv_buf,
                lse,
                delta,
                cu_seqlens,
                k_docs,
                k_locs,
                total_tokens,
                kv_heads,
                q3.stride(0),
                q3.stride(1),
                k3.stride(0),
                k3.stride(1),
                v3.stride(0),
                v3.stride(1),
                do_bwd.stride(0),
                do_bwd.stride(1),
                SCALE=scale,
                GROUP=group,
                H_PER_CTA=group // splits,
                BM=_DKV_BM,
                BN=_DKV_BN,
                STAGES=_DKV_STAGES,
                OUT_BF16=out_bf16,
                KEQV=keqv_perm,
                num_warps=_DKV_WARPS,
                num_stages=_DKV_STAGES,
            )
            if out_bf16:
                dk3, dv3 = dk_buf[0], dv_buf[0]
            else:
                dk3 = torch.empty((total_tokens, kv_heads, k_dim), device=k3.device, dtype=torch.bfloat16)
                dv3 = torch.empty(
                    (total_tokens, kv_heads, HOPPER_D512_HEAD_DIM), device=v3.device, dtype=torch.bfloat16
                )
                _reduce_splits_kernel[(triton.cdiv(total_tokens, _REDUCE_ROWS), kv_heads)](
                    dk_buf,
                    dv_buf,
                    dk3,
                    dv3,
                    total_tokens,
                    kv_heads,
                    SPLITS=splits,
                    DK_DIM=k_dim,
                    DV_DIM=HOPPER_D512_HEAD_DIM,
                    ROWS=_REDUCE_ROWS,
                    num_warps=_REDUCE_WARPS,
                )
            if need_k:
                grad_key = dk3.view(batch, seq, kv_heads, k_dim).transpose(1, 2)
            if need_v:
                grad_value = dv3.view(batch, seq, kv_heads, HOPPER_D512_HEAD_DIM).transpose(1, 2)

        return grad_query, grad_key, grad_value, None, None, None, None


def supports_hopper_d512_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *, keqv_perm: bool = False
) -> bool:
    """Whether ``hopper_d512_varlen_causal_attention`` serves ``[B, H, S, D]`` on this device and dtype."""
    k_dim = HOPPER_D512_ROT_DIM if keqv_perm else HOPPER_D512_HEAD_DIM
    return (
        is_hopper_gpu()
        and query.is_cuda
        and query.dtype == torch.bfloat16
        and key.dtype == torch.bfloat16
        and value.dtype == torch.bfloat16
        and query.shape[-1] == HOPPER_D512_HEAD_DIM
        and key.shape[-1] == k_dim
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
    keqv_perm: bool = False,
) -> torch.Tensor:
    """Varlen causal attention for 512-wide bf16 heads on Hopper. Returns ``[B, S, H, 512]``."""
    with torch.autocast(query.device.type, enabled=False):
        return _HopperD512VarlenCausalAttention.apply(
            query, key, value, cu_seqlens, float(scaling), lpt_cache, keqv_perm
        )


def warm_hopper_d512_attention(
    heads: int, kv_heads: int, *, scaling: float, device: torch.device, keqv_perm: bool = False
) -> None:
    """Compile the Hopper d=512 forward and backward Triton kernels once at load so no rank compiles mid-run."""
    if not is_hopper_gpu() or heads % kv_heads != 0:
        return
    cu_seqlens = torch.tensor([0, 128, 193], device=device, dtype=torch.int32)
    k_dim = HOPPER_D512_ROT_DIM if keqv_perm else HOPPER_D512_HEAD_DIM
    q = torch.zeros((1, heads, 193, HOPPER_D512_HEAD_DIM), device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.zeros((1, kv_heads, 193, k_dim), device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.zeros((1, kv_heads, 193, HOPPER_D512_HEAD_DIM), device=device, dtype=torch.bfloat16, requires_grad=True)
    hopper_d512_varlen_causal_attention(
        q, k, v, cu_seqlens, scaling, lpt_cache={}, keqv_perm=keqv_perm
    ).sum().backward()
