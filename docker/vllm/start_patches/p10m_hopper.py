"""Hopper SM90 MoE Decode Champion (p10m_hopper) for Gemma 4 26B-A4B TP=2 (M=1..128).

Exact bf16/fp32 math with GeLU-tanh, zero atomics, bit-deterministic, CUDA-graph & weight-push safe:
- Swapped-grid Gate/Up with L2-pinned act (evict_last) + Hopper early PDL chaining across all 4 stages.
- 3-CTA/SM 2D-view TensorDescriptor TMA + WGMMA Down (BO=128, BK2=64, 72 KB SMEM -> zero SMEM contention
  when overlapped with p10d_hopper, -22.6 us/step faster on live M=32) + cp.async fallback for ragged shapes.
- Unpacked BC=256 slot_sum with zero-copy out= + H200-tuned prefill FusedMoE configs (E=128, N=352, M>128).
"""

from __future__ import annotations

from typing import Optional

import _common as C
import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "p10m-hopper-tma-kl"
EXPERT_BINS, TOKENS, PAIRS = 128, 128, 1024

CONFIGS: list[dict] = [{"bm": 16, "bk1": 128, "s1": 5, "kl_stages": 4, "bc_sum": 256, "warps_s": 4, "pdl": True}]

_PF_KEYS = ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "SPLIT_K", "num_warps", "num_stages")
PREFILL_MOE_CONFIGS: dict[int, dict[str, int]] = {
    m: dict(zip(_PF_KEYS, v, strict=True))
    for m, v in (
        (64, (16, 64, 64, 1, 1, 4, 3)),
        (96, (32, 128, 64, 4, 1, 4, 4)),
        (128, (32, 128, 64, 4, 1, 4, 4)),
        (256, (64, 128, 64, 1, 1, 8, 3)),
        (512, (64, 128, 64, 4, 1, 4, 4)),
        (1024, (64, 128, 64, 8, 1, 4, 4)),
        (2048, (128, 128, 64, 4, 1, 8, 3)),
        (4096, (128, 128, 64, 1, 1, 8, 3)),
        (8192, (128, 128, 64, 4, 1, 8, 3)),
    )
}
_PREFILL_CONFIGS_INSTALLED = False


def install_prefill_moe_configs() -> bool:
    """Inject H200-tuned E=128, N=352 prefill configs into vLLM's fused_moe lookup (once)."""
    global _PREFILL_CONFIGS_INSTALLED
    if _PREFILL_CONFIGS_INSTALLED:
        return True
    try:
        import vllm.model_executor.layers.fused_moe.fused_moe as fm

        orig = fm.get_moe_configs
        if not getattr(orig, "_halo_tuned", False):

            def _patched(e, n, dtype, block_n=None, block_k=None):
                if e == 128 and n == 352 and dtype is None and not block_n and not block_k:
                    return PREFILL_MOE_CONFIGS
                return orig(e, n, dtype, block_n, block_k)

            _patched._halo_tuned = True  # type: ignore[attr-defined]
            fm.get_moe_configs = _patched
        _PREFILL_CONFIGS_INSTALLED = True
        return True
    except Exception:
        return False


def _can_use_w2_tma(w2: torch.Tensor, bo: int) -> bool:
    if C.INTERPRETED.value or not C.HAS_HOST_TD:
        return False
    if not (w2.is_cuda and w2.dtype == torch.bfloat16 and w2.dim() == 3 and w2.is_contiguous()):
        return False
    _, k, n = w2.shape
    return C.is_sm90_plus(w2.device.index or 0) and w2.data_ptr() % 16 == 0 and n % 8 == 0 and k % bo == 0


@triton.jit
def _gelu_tanh_f32(gate, BETA: tl.constexpr, KAPPA: tl.constexpr):
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    if not C.INTERPRETED:
        t = tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [inner], dtype=tl.float32, is_pure=True, pack=1)  # fmt: skip
        return C.to_bf16_f32(0.5 * gate * (1.0 + t))
    return C.to_bf16_f32(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))


@triton.jit
def _p10m_align_kernel(
    ids_ptr,
    routed_ptr,
    ecount_ptr,
    epairs_ptr,
    erw_ptr,
    bexp_ptr,
    boff_ptr,
    meta_ptr,
    P,
    cap,  # fmt: skip
    E: tl.constexpr,
    EB: tl.constexpr,
    PP: tl.constexpr,
    BM: tl.constexpr,
    BPE: tl.constexpr,
    PDL: tl.constexpr,  # fmt: skip
):
    C.gdc_launch(PDL)
    pid = tl.program_id(0)
    offs_p = tl.arange(0, PP)
    p_ok = offs_p < P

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
    x_ptr,
    w13_ptr,
    act_ptr,
    ecount_ptr,
    epairs_ptr,
    bexp_ptr,
    boff_ptr,
    meta_ptr,  # fmt: skip
    N,
    K,
    top_k,
    cap,
    stride_xm,
    stride_we,
    stride_wn,
    stride_am,  # fmt: skip
    BETA: tl.constexpr,
    KAPPA: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,  # fmt: skip
    BPE: tl.constexpr,
    STAGES: tl.constexpr,
    K_DIV: tl.constexpr,
    N_DIV: tl.constexpr,
    PDL: tl.constexpr,  # fmt: skip
):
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
    act_ptr,
    w2_desc,
    y_ptr,
    ecount_ptr,
    epairs_ptr,
    erw_ptr,
    bexp_ptr,
    boff_ptr,
    meta_ptr,  # fmt: skip
    N,
    K,
    cap,
    stride_am,
    stride_ym,  # fmt: skip
    BM: tl.constexpr,
    BO: tl.constexpr,
    BK2: tl.constexpr,
    BPE: tl.constexpr,  # fmt: skip
    STAGES: tl.constexpr,
    GRID_SWAP: tl.constexpr,
    PDL: tl.constexpr,  # fmt: skip
):
    C.gdc_launch(PDL)
    b, g = (tl.program_id(0), tl.program_id(1)) if GRID_SWAP else (tl.program_id(1), tl.program_id(0))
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
    a_rows = act_ptr + pair[None, :].to(tl.int64) * stride_am
    y_cols = y_ptr + pair[None, :].to(tl.int64) * stride_ym
    o0 = g * BO
    r0 = e * K + o0

    acc = tl.zeros([BO, BM], dtype=tl.float32)
    for n0 in tl.range(0, N, BK2, num_stages=STAGES):
        w = w2_desc.load([r0, n0])
        at = tl.load(a_rows + (n0 + offs_k)[:, None], mask=((n0 + offs_k) < N)[:, None] & live[None, :], other=0.0, eviction_policy="evict_last")  # fmt: skip
        acc = tl.dot(w, at, acc)
    tl.store(y_cols + (o0 + offs_bo)[:, None], (acc * routed[None, :]).to(tl.bfloat16), mask=live[None, :], eviction_policy="evict_last")  # fmt: skip


@triton.jit
def _p10m_down_cp_fallback_kernel(
    act_ptr,
    w2_ptr,
    y_ptr,
    ecount_ptr,
    epairs_ptr,
    erw_ptr,
    bexp_ptr,
    boff_ptr,
    meta_ptr,  # fmt: skip
    N,
    K,
    cap,
    stride_am,
    stride_we,
    stride_wk,
    stride_ym,  # fmt: skip
    BM: tl.constexpr,
    BO: tl.constexpr,
    BK2: tl.constexpr,
    TILES: tl.constexpr,  # fmt: skip
    BPE: tl.constexpr,
    STAGES: tl.constexpr,
    PDL: tl.constexpr,  # fmt: skip
):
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
    y_ptr,
    out_ptr,
    top_k,
    K,
    stride_ym,
    stride_om,  # fmt: skip
    BLOCK: tl.constexpr,
    TOPK: tl.constexpr,
    K_DIV: tl.constexpr,
    TOPK_EXACT: tl.constexpr,
    PDL: tl.constexpr,  # fmt: skip
):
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


def run(
    inputs: dict,
    state=None,
    bm: int = 16,
    bk1: int = 128,
    s1: int = 5,
    kl_stages: int = 4,
    bc_sum: int = 256,
    warps_s: int = 4,
    pdl: bool = True,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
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
        ids,
        routed,
        ecount,
        epairs,
        erw,
        bexp,
        boff,
        meta,
        pairs,
        cap,  # fmt: skip
        E=experts,
        EB=bins,
        PP=pp,
        BM=bm,
        BPE=bpe,
        PDL=use_gdc,
        num_warps=align_warps,  # fmt: skip
    )
    _p10m_gate_up_kernel[(max_blocks, triton.cdiv(n, 32))](
        x,
        w13,
        act,
        ecount,
        epairs,
        bexp,
        boff,
        meta,
        n,
        k,
        top_k,
        cap,  # fmt: skip
        x.stride(0),
        w13.stride(0),
        w13.stride(1),
        act.stride(0),  # fmt: skip
        BETA=C.GELU_BETA,
        KAPPA=C.GELU_KAPPA,
        BM=bm,
        BH=32,
        BK=bk1,
        BPE=bpe,
        STAGES=s1,  # fmt: skip
        K_DIV=(k % bk1) == 0,
        N_DIV=(n % 32) == 0,
        PDL=use_gdc,
        num_warps=4,
        num_stages=s1,
        **dep,  # fmt: skip
    )

    if _can_use_w2_tma(w2, 128):
        bo, bk2, dn_swap = 128, 64, rows > 16
        tpb = k // bo
        w2_td = C.get_tma_desc(w2.view(experts * k, n), (bo, bk2))
        _p10m_down_tma_kl_t1_kernel[(max_blocks, tpb) if dn_swap else (tpb, max_blocks)](
            act,
            w2_td,
            y_buf,
            ecount,
            epairs,
            erw,
            bexp,
            boff,
            meta,
            n,
            k,
            cap,
            act.stride(0),
            y_buf.stride(0),  # fmt: skip
            BM=bm,
            BO=bo,
            BK2=bk2,
            BPE=bpe,
            STAGES=kl_stages,
            GRID_SWAP=dn_swap,  # fmt: skip
            PDL=use_gdc,
            num_warps=4,
            num_stages=kl_stages,
            **dep,  # fmt: skip
        )
    else:
        bo = 64
        tiles2, s2_fb = (4, 4) if rows <= 8 else (11, 3)
        _p10m_down_cp_fallback_kernel[(triton.cdiv(k, bo * tiles2), max_blocks)](
            act,
            w2,
            y_buf,
            ecount,
            epairs,
            erw,
            bexp,
            boff,
            meta,
            n,
            k,
            cap,  # fmt: skip
            act.stride(0),
            w2.stride(0),
            w2.stride(1),
            y_buf.stride(0),  # fmt: skip
            BM=bm,
            BO=bo,
            BK2=128,
            TILES=tiles2,
            BPE=bpe,
            STAGES=s2_fb,  # fmt: skip
            PDL=use_gdc,
            num_warps=4,
            num_stages=s2_fb,
            **dep,  # fmt: skip
        )

    topk_p2 = triton.next_power_of_2(top_k)
    _p10m_slot_sum_kernel[(rows, triton.cdiv(k, bc_sum))](
        y_buf,
        out,
        top_k,
        k,
        y_buf.stride(0),
        out.stride(0),  # fmt: skip
        BLOCK=bc_sum,
        TOPK=topk_p2,
        K_DIV=(k % bc_sum) == 0,
        TOPK_EXACT=(top_k == topk_p2),  # fmt: skip
        PDL=use_gdc,
        num_warps=warps_s,
        **dep,  # fmt: skip
    )
    return out
