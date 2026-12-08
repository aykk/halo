"""Hopper SM90 MoE Decode & Prefill Champion (p10m_hopper) for Gemma 4 26B-A4B TP=2."""

from __future__ import annotations

from typing import Optional

import _common as C
import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "p10m-hopper-tma"
EXPERT_BINS, TOKENS, PAIRS = 128, 128, 1024
CONFIGS: list[dict] = [{"bm": 16, "bk1": 128, "s1": 5, "kl_stages": 4, "bc_sum": 256, "warps_s": 4, "pdl": True}]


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


@triton.jit(do_not_specialize=["P"])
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
            w = tl.load(w_ptrs + k0) if N_DIV else tl.load(w_ptrs + k0, mask=r_ok[:, None], other=0.0)
            xt = tl.load(x_ptrs + k0, mask=live[None, :], other=0.0, eviction_policy="evict_last")
        else:
            k_ok = offs_k < K - k0
            wm = k_ok[None, :] if N_DIV else (r_ok[:, None] & k_ok[None, :])
            w = tl.load(w_ptrs + k0, mask=wm, other=0.0)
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


@triton.jit(do_not_specialize=["num_valid_pairs"])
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


@triton.jit(do_not_specialize=["num_valid_pairs"])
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
    _p10m_gate_up_kernel[(max_blocks, triton.cdiv(n, 32))](
        x, w13, act, ecount, epairs, bexp, boff, meta, n, k, top_k, cap,
        x.stride(0), w13.stride(0), w13.stride(1), act.stride(0),
        BETA=C.GELU_BETA, KAPPA=C.GELU_KAPPA, BM=bm, BH=32, BK=bk1, BPE=bpe, STAGES=s1,
        K_DIV=(k % bk1) == 0, N_DIV=(n % 32) == 0, PDL=use_gdc, num_warps=4, num_stages=s1, **dep,
    )  # fmt: skip

    dn_swap = rows > 16
    bo = (
        64
        if (dn_swap and _can_use_w2_tma(w2, 64))
        else (128 if _can_use_w2_tma(w2, 128) else (64 if _can_use_w2_tma(w2, 64) else 0))
    )
    if bo:
        bk2, tpb = 64, k // bo
        w2_td = C.get_tma_desc(w2.view(experts * k, n), (bo, bk2))
        grid_dn = (max_blocks, tpb) if dn_swap else (tpb, max_blocks)
        _p10m_down_tma_kl_t1_kernel[grid_dn](
            act, w2_td, y_buf, ecount, epairs, erw, bexp, boff, meta, n, k, cap, act.stride(0), y_buf.stride(0),
            BM=bm, BO=bo, BK2=bk2, BPE=bpe, STAGES=kl_stages, GRID_SWAP=dn_swap,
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
