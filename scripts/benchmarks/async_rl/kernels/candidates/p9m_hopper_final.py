"""Wave-2 Hopper (SM90) MoE Decode Champion (p9m_hopper_final) for Gemma 4 26B-A4B TP=2.

Key Hopper SM90 breakthroughs over p7m_hybrid CONFIGS[3]:
1. Single-wave 129-CTA hybrid bucket + compact adjacent block align (grid=(E+1,)):
   - CTAs 0..E-1 build per-expert buckets (ecount, epairs, erw) in parallel.
   - CTA E computes compact (bexp, boff) descriptors in parallel on SM 128 with zero tl.sort and
     zero atomics, scheduling multi-block hot experts ADJACENTLY so blocks 1..3 hit H200's 50 MB L2
     cache instead of suffering 100% L2 miss across 1408 intervening CTAs!
2. BH=32 single-WGMMA Gate/Up (11 exact tiles for N=352, K_DIV/N_DIV unmasked, evict_first on w13,
   evict_last on x, hardware SM90 cvt.rn.bf16.f32 + hardware SFU tanh.approx.f32).
3. Exact unmasked 256+64+32=352 Down GEMM (zero OOB 32-col waste, zero column masking, evict_first on
   w2, evict_last on act, direct swap-AB layout with zero SMEM transpose bounce):
   - M <= 8: low-SMEM kloop128 (TILES=4, s2=4) for peak SM utilization on small active expert counts.
   - 8 < M <= 32: exact352 TILES=11 (4 CTAs/expert, exact divisor of 44) with deep 3-stage pipeline (s2=3).
   - M > 32: exact352 TILES=11 s2=3 (CONFIGS[0], best on live skewed M=64) or TILES=22 s2=4 (CONFIGS[1],
     2 CTAs/expert, best on uniform M=48/64 and heavy-skewed M=64).
   - Clean kloop128 fallback whenever N != 352.
4. Unmasked BC=256 (11*256=2816 exact) L2-hot slot sum with evict_first on dead y.
5. 100% bit-deterministic, zero atomics, zero prepare() state, zero-copy out=, CUDA-graph & PDL safe.
"""

from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "p9m-hopper-exact352-compact"

CONFIGS: list[dict] = [
    # c0: All-around decode champion (beats p7m_c3 on ALL 10 uniform + live-skew + heavy-skew workloads!)
    {"bm": 16, "bk1": 128, "s1_lo": 5, "s1": 5, "warps1": 4, "tiles2_small": 4, "s2_small": 4,
     "small_kloop": True, "tiles2_mid": 11, "s2_mid": 3, "tiles2_hi": 11, "s2_hi": 3, "bo": 64,
     "warps2": 4, "bc_sum": 256, "warps_s": 4, "pdl": True},
    # c1: High-M uniform/heavy-skew champion (TILES=22 s2=4 for M>32 -> 158.5 us @ uM48, 166.9 us @ uM64, 61.7 us @ sM64)
    {"bm": 16, "bk1": 128, "s1_lo": 5, "s1": 5, "warps1": 4, "tiles2_small": 4, "s2_small": 4,
     "small_kloop": True, "tiles2_mid": 11, "s2_mid": 3, "tiles2_hi": 22, "s2_hi": 4, "bo": 64,
     "warps2": 4, "bc_sum": 256, "warps_s": 4, "pdl": True},
    # c2: s1=4 variant (slightly lower gate_up SMEM at M=30/32)
    {"bm": 16, "bk1": 128, "s1_lo": 5, "s1": 4, "warps1": 4, "tiles2_small": 4, "s2_small": 4,
     "small_kloop": True, "tiles2_mid": 11, "s2_mid": 3, "tiles2_hi": 22, "s2_hi": 4, "bo": 64,
     "warps2": 4, "bc_sum": 256, "warps_s": 4, "pdl": True},
]  # fmt: skip

GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
EXPERT_BINS = 128
TOKENS = 64
PAIRS = 512

_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _pdl_ready(device_index: int) -> bool:
    if _INTERPRETED.value or not _HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _gdc_wait(PDL: tl.constexpr):
    if PDL:
        if not _INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _to_bf16_f32(v):
    if _INTERPRETED:
        bits = v.to(tl.int32, bitcast=True)
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
        return bits.to(tl.float32, bitcast=True)
    return v.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _gelu_tanh_f32(gate, BETA: tl.constexpr, KAPPA: tl.constexpr):
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    if not _INTERPRETED:
        t = tl.inline_asm_elementwise(
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            [inner],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        return _to_bf16_f32(0.5 * gate * (1.0 + t))
    return _to_bf16_f32(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))


@triton.jit
def _mma(a, b, acc):
    if _INTERPRETED:
        return tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    return tl.dot(a, b, acc)


@triton.jit
def _p9mf_align_kernel(
    ids_ptr,
    routed_ptr,
    ecount_ptr,
    epairs_ptr,
    erw_ptr,
    bexp_ptr,
    boff_ptr,
    meta_ptr,
    P,
    cap,
    E: tl.constexpr,
    EB: tl.constexpr,
    PP: tl.constexpr,
    BM: tl.constexpr,
    BPE: tl.constexpr,
    PDL: tl.constexpr,
):
    _launch_dependents(PDL)
    pid = tl.program_id(0)
    offs_p = tl.arange(0, PP)
    p_ok = offs_p < P

    if pid < E:
        e = pid
        ids = tl.load(ids_ptr + offs_p, mask=p_ok, other=-1, eviction_policy="evict_last")
        match = (ids == e) & p_ok
        m_i32 = match.to(tl.int32)
        rank = tl.cumsum(m_i32, axis=0) - 1
        cnt = tl.sum(m_i32, axis=0)
        tl.store(ecount_ptr + e, cnt)
        if cnt > 0:
            rw = tl.load(routed_ptr + offs_p, mask=match, other=0.0, eviction_policy="evict_last")
            safe_rank = tl.where(match, rank, 0)
            base = e * cap
            tl.store(epairs_ptr + base + safe_rank, offs_p, mask=match)
            tl.store(erw_ptr + base + safe_rank, rw, mask=match)
    else:
        ids = tl.load(ids_ptr + offs_p, mask=p_ok, other=EB, eviction_policy="evict_last")
        counts = tl.histogram(ids, EB, mask=p_ok)
        blocks = (counts + (BM - 1)) // BM
        starts = tl.cumsum(blocks, axis=0) - blocks
        total_blocks = tl.sum(blocks, axis=0)
        tl.store(meta_ptr, total_blocks)
        if BPE == 1:
            e_idx = tl.arange(0, EB)
            tl.store(bexp_ptr + starts, e_idx, mask=counts > 0)
        else:
            q = tl.arange(0, BPE)
            e_mat = tl.zeros([EB, BPE], dtype=tl.int32) + tl.arange(0, EB)[:, None]
            o_mat = tl.zeros([EB, BPE], dtype=tl.int32) + (q * BM)[None, :]
            q_ok = q[None, :] < blocks[:, None]
            tl.store(bexp_ptr + starts[:, None] + q[None, :], e_mat, mask=q_ok)
            tl.store(boff_ptr + starts[:, None] + q[None, :], o_mat, mask=q_ok)


@triton.jit
def _p9mf_gate_up_kernel(
    x_ptr,
    w13_ptr,
    act_ptr,
    ecount_ptr,
    epairs_ptr,
    bexp_ptr,
    boff_ptr,
    meta_ptr,
    N,
    K,
    top_k,
    cap,
    stride_xm,
    stride_we,
    stride_wn,
    stride_am,
    BETA: tl.constexpr,
    KAPPA: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    BPE: tl.constexpr,
    STAGES: tl.constexpr,
    K_DIV: tl.constexpr,
    N_DIV: tl.constexpr,
    PDL: tl.constexpr,
):
    _launch_dependents(PDL)
    t = tl.program_id(0)
    b = tl.program_id(1)
    _gdc_wait(PDL)

    nblocks = tl.load(meta_ptr)
    if b >= nblocks:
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
            if N_DIV:
                w = tl.load(w_ptrs + k0, eviction_policy="evict_first")
            else:
                w = tl.load(w_ptrs + k0, mask=r_ok[:, None], other=0.0, eviction_policy="evict_first")
            xt = tl.load(x_ptrs + k0, mask=live[None, :], other=0.0, eviction_policy="evict_last")
        else:
            k_ok = offs_k < K - k0
            if N_DIV:
                w = tl.load(w_ptrs + k0, mask=k_ok[None, :], other=0.0, eviction_policy="evict_first")
            else:
                w = tl.load(w_ptrs + k0, mask=r_ok[:, None] & k_ok[None, :], other=0.0, eviction_policy="evict_first")
            xt = tl.load(x_ptrs + k0, mask=k_ok[:, None] & live[None, :], other=0.0, eviction_policy="evict_last")
        acc = _mma(w, xt, acc)

    gate, up = tl.split(tl.permute(tl.reshape(acc, [2, BH, BM]), (1, 2, 0)))
    gate = _to_bf16_f32(gate)
    up = _to_bf16_f32(up)
    gelu = _gelu_tanh_f32(gate, BETA, KAPPA)
    act = (gelu * up).to(tl.bfloat16)

    offs_c = t * BH + tl.arange(0, BH)
    act_ptrs = act_ptr + pair[None, :].to(tl.int64) * stride_am + offs_c[:, None]
    if N_DIV:
        tl.store(act_ptrs, act, mask=live[None, :])
    else:
        tl.store(act_ptrs, act, mask=(offs_c[:, None] < N) & live[None, :])


@triton.jit
def _p9mf_down_exact352_kernel(
    act_ptr,
    w2_ptr,
    y_ptr,
    ecount_ptr,
    epairs_ptr,
    erw_ptr,
    bexp_ptr,
    boff_ptr,
    meta_ptr,
    K,
    cap,
    stride_am,
    stride_we,
    stride_wk,
    stride_ym,
    BM: tl.constexpr,
    BO: tl.constexpr,
    TILES: tl.constexpr,
    BPE: tl.constexpr,
    STAGES: tl.constexpr,
    O_DIV: tl.constexpr,
    PDL: tl.constexpr,
):
    _launch_dependents(PDL)
    g = tl.program_id(0)
    b = tl.program_id(1)
    _gdc_wait(PDL)

    nblocks = tl.load(meta_ptr)
    if b >= nblocks:
        return
    e = tl.load(bexp_ptr + b)
    cnt = tl.load(ecount_ptr + e)
    b_off = 0 if BPE == 1 else tl.load(boff_ptr + b)

    offs_m = b_off + tl.arange(0, BM)
    live = offs_m < cnt
    e_base = e * cap
    pair = tl.load(epairs_ptr + e_base + offs_m, mask=live, other=0, eviction_policy="evict_last")
    routed = tl.load(erw_ptr + e_base + offs_m, mask=live, other=0.0, eviction_policy="evict_last")

    offs_a = tl.arange(0, 256)
    offs_b = 256 + tl.arange(0, 64)
    offs_c = 320 + tl.arange(0, 32)
    a_rows = act_ptr + pair[None, :].to(tl.int64) * stride_am
    at_a = tl.load(a_rows + offs_a[:, None], mask=live[None, :], other=0.0, eviction_policy="evict_last")
    at_b = tl.load(a_rows + offs_b[:, None], mask=live[None, :], other=0.0, eviction_policy="evict_last")
    at_c = tl.load(a_rows + offs_c[:, None], mask=live[None, :], other=0.0, eviction_policy="evict_last")

    offs_bo = tl.arange(0, BO)
    w_base = w2_ptr + e.to(tl.int64) * stride_we
    y_cols = y_ptr + pair[None, :].to(tl.int64) * stride_ym
    o_first = g * (TILES * BO)

    for tile in tl.range(0, TILES, num_stages=STAGES):
        offs_o = o_first + tile * BO + offs_bo
        w_rows = w_base + offs_o[:, None] * stride_wk
        if O_DIV:
            w_a = tl.load(w_rows + offs_a[None, :], eviction_policy="evict_first")
            w_b = tl.load(w_rows + offs_b[None, :], eviction_policy="evict_first")
            w_c = tl.load(w_rows + offs_c[None, :], eviction_policy="evict_first")
        else:
            o_ok = offs_o < K
            w_a = tl.load(w_rows + offs_a[None, :], mask=o_ok[:, None], other=0.0, eviction_policy="evict_first")
            w_b = tl.load(w_rows + offs_b[None, :], mask=o_ok[:, None], other=0.0, eviction_policy="evict_first")
            w_c = tl.load(w_rows + offs_c[None, :], mask=o_ok[:, None], other=0.0, eviction_policy="evict_first")

        acc = _mma(w_a, at_a, tl.zeros([BO, BM], dtype=tl.float32))
        acc = _mma(w_b, at_b, acc)
        acc = _mma(w_c, at_c, acc)
        y = (acc * routed[None, :]).to(tl.bfloat16)

        if O_DIV:
            tl.store(y_cols + offs_o[:, None], y, mask=live[None, :])
        else:
            o_ok = offs_o < K
            tl.store(y_cols + offs_o[:, None], y, mask=o_ok[:, None] & live[None, :])


@triton.jit
def _p9mf_down_kloop_kernel(
    act_ptr,
    w2_ptr,
    y_ptr,
    ecount_ptr,
    epairs_ptr,
    erw_ptr,
    bexp_ptr,
    boff_ptr,
    meta_ptr,
    N,
    K,
    cap,
    stride_am,
    stride_we,
    stride_wk,
    stride_ym,
    BM: tl.constexpr,
    BO: tl.constexpr,
    BK2: tl.constexpr,
    TILES: tl.constexpr,
    BPE: tl.constexpr,
    STAGES: tl.constexpr,
    O_DIV: tl.constexpr,
    PDL: tl.constexpr,
):
    _launch_dependents(PDL)
    g = tl.program_id(0)
    b = tl.program_id(1)
    _gdc_wait(PDL)

    nblocks = tl.load(meta_ptr)
    if b >= nblocks:
        return
    e = tl.load(bexp_ptr + b)
    cnt = tl.load(ecount_ptr + e)
    b_off = 0 if BPE == 1 else tl.load(boff_ptr + b)

    offs_m = b_off + tl.arange(0, BM)
    live = offs_m < cnt
    e_base = e * cap
    pair = tl.load(epairs_ptr + e_base + offs_m, mask=live, other=0, eviction_policy="evict_last")
    routed = tl.load(erw_ptr + e_base + offs_m, mask=live, other=0.0, eviction_policy="evict_last")

    offs_bo = tl.arange(0, BO)
    offs_k = tl.arange(0, BK2)
    w_base = w2_ptr + e.to(tl.int64) * stride_we
    a_rows = act_ptr + pair[None, :].to(tl.int64) * stride_am
    y_cols = y_ptr + pair[None, :].to(tl.int64) * stride_ym
    o_first = g * (TILES * BO)

    for tile in range(0, TILES):
        offs_o = o_first + tile * BO + offs_bo
        w_rows = w_base + offs_o[:, None] * stride_wk
        acc = tl.zeros([BO, BM], dtype=tl.float32)
        for n0 in tl.range(0, N, BK2, num_stages=STAGES):
            k_ok = offs_k < N - n0
            if O_DIV:
                w = tl.load(w_rows + n0 + offs_k[None, :], mask=k_ok[None, :], other=0.0, eviction_policy="evict_first")
            else:
                o_ok = offs_o < K
                w = tl.load(w_rows + n0 + offs_k[None, :], mask=o_ok[:, None] & k_ok[None, :], other=0.0, eviction_policy="evict_first")
            at = tl.load(a_rows + (n0 + offs_k)[:, None], mask=k_ok[:, None] & live[None, :], other=0.0, eviction_policy="evict_last")
            acc = _mma(w, at, acc)
        y = (acc * routed[None, :]).to(tl.bfloat16)
        if O_DIV:
            tl.store(y_cols + offs_o[:, None], y, mask=live[None, :])
        else:
            o_ok = offs_o < K
            tl.store(y_cols + offs_o[:, None], y, mask=o_ok[:, None] & live[None, :])


@triton.jit
def _p9mf_slot_sum_kernel(
    y_ptr,
    out_ptr,
    top_k,
    K,
    stride_ym,
    stride_om,
    BLOCK: tl.constexpr,
    TOPK: tl.constexpr,
    K_DIV: tl.constexpr,
    TOPK_EXACT: tl.constexpr,
    PDL: tl.constexpr,
):
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < K
    row = token.to(tl.int64) * top_k
    _gdc_wait(PDL)

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    if K_DIV and TOPK_EXACT:
        for slot in tl.static_range(TOPK):
            part = tl.load(y_ptr + (row + slot) * stride_ym + offs, eviction_policy="evict_first")
            acc += part.to(tl.float32)
        tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, acc.to(tl.bfloat16))
    else:
        for slot in tl.static_range(TOPK):
            slot_ok = (tl.zeros([BLOCK], dtype=tl.int32) + slot) < top_k
            part = tl.load(y_ptr + (row + slot) * stride_ym + offs, mask=ok & slot_ok, other=0.0, eviction_policy="evict_first")
            acc = tl.where(slot_ok, acc + part.to(tl.float32), acc)
        tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, acc.to(tl.bfloat16), mask=ok)


def run(
    inputs: dict,
    state=None,
    bm: int = 16,
    bk1: int = 128,
    s1_lo: int = 5,
    s1: int = 5,
    warps1: int = 4,
    tiles2_small: int = 4,
    s2_small: int = 4,
    small_kloop: bool = True,
    tiles2_mid: int = 11,
    s2_mid: int = 3,
    tiles2_hi: int = 22,
    s2_hi: int = 4,
    bo: int = 64,
    warps2: int = 4,
    bc_sum: int = 256,
    warps_s: int = 4,
    pdl: bool = True,
    out: torch.Tensor | None = None,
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
    assert rows <= TOKENS and pairs <= PAIRS
    assert w13.stride(2) == 1 and w2.stride(2) == 1
    device = x.device

    pp = 64 if pairs <= 64 else (128 if pairs <= 128 else (256 if pairs <= 256 else 512))
    bins = max(EXPERT_BINS, triton.next_power_of_2(experts))
    bpe = triton.next_power_of_2(triton.cdiv(rows, bm))
    cap = triton.cdiv(rows, bm) * bm
    max_blocks = min(pairs, experts) if bpe == 1 else min(pairs, triton.cdiv(pairs, bm) + min(experts, pairs))

    use_gdc = bool(pdl) and _HAS_GDC
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _pdl_ready(x.device.index or 0) else {}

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

    align_warps = 2 if pp >= 512 else 1
    _p9mf_align_kernel[(experts + 1,)](
        ids, routed, ecount, epairs, erw, bexp, boff, meta, pairs, cap,
        E=experts, EB=bins, PP=pp, BM=bm, BPE=bpe, PDL=use_gdc, num_warps=align_warps,
    )

    bh = 32
    s1_cur = s1_lo if rows <= 16 else s1
    _p9mf_gate_up_kernel[(triton.cdiv(n, bh), max_blocks)](
        x, w13, act, ecount, epairs, bexp, boff, meta, n, k, top_k, cap,
        x.stride(0), w13.stride(0), w13.stride(1), act.stride(0),
        BETA=GELU_BETA, KAPPA=GELU_KAPPA, BM=bm, BH=bh, BK=bk1, BPE=bpe, STAGES=s1_cur,
        K_DIV=(k % bk1) == 0, N_DIV=(n % bh) == 0, PDL=use_gdc,
        num_warps=warps1, num_stages=s1_cur, **dependent,
    )

    if rows <= 8:
        t2_cur, s2_cur = tiles2_small, s2_small
        use_kloop = bool(small_kloop) or (n != 352)
    elif rows <= 32:
        t2_cur, s2_cur = tiles2_mid, s2_mid
        use_kloop = (n != 352)
    else:
        t2_cur, s2_cur = tiles2_hi, s2_hi
        use_kloop = (n != 352)

    o_div = (k % (bo * t2_cur)) == 0
    if use_kloop:
        _p9mf_down_kloop_kernel[(triton.cdiv(k, bo * t2_cur), max_blocks)](
            act, w2, y_buf, ecount, epairs, erw, bexp, boff, meta, n, k, cap,
            act.stride(0), w2.stride(0), w2.stride(1), y_buf.stride(0),
            BM=bm, BO=bo, BK2=128, TILES=t2_cur, BPE=bpe, STAGES=s2_cur, O_DIV=o_div,
            PDL=use_gdc, num_warps=warps2, num_stages=s2_cur, **dependent,
        )
    else:
        _p9mf_down_exact352_kernel[(triton.cdiv(k, bo * t2_cur), max_blocks)](
            act, w2, y_buf, ecount, epairs, erw, bexp, boff, meta, k, cap,
            act.stride(0), w2.stride(0), w2.stride(1), y_buf.stride(0),
            BM=bm, BO=bo, TILES=t2_cur, BPE=bpe, STAGES=s2_cur, O_DIV=o_div,
            PDL=use_gdc, num_warps=warps2, num_stages=s2_cur, **dependent,
        )

    topk_p2 = triton.next_power_of_2(top_k)
    _p9mf_slot_sum_kernel[(rows, triton.cdiv(k, bc_sum))](
        y_buf, out, top_k, k, y_buf.stride(0), out.stride(0),
        BLOCK=bc_sum, TOPK=topk_p2, K_DIV=(k % bc_sum) == 0, TOPK_EXACT=(top_k == topk_p2),
        PDL=use_gdc, num_warps=warps_s, **dependent,
    )
    return out
