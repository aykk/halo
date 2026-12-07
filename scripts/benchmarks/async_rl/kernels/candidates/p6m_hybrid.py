"""moe_decode Wave-2 hybrid champion: regime-adaptive combination of parallel 128-CTA bucket-align + no-loop 3D split
BH=32 (for M <= m_hi) and affine BH=64 dual-WGMMA (for M > m_hi), with K_DIV/N_DIV/O_DIV unmasked loop specialization,
configurable start-of-launch vs end-of-launch PDL, 1-wave slot sum (BC=1024/2048), and optional pre-allocated `out`.

launches, in order:
1. align (plain stream order, never launch_pdl=True):
   - for M <= m_hi (and for M > m_hi when hi_align == "split"): 128-CTA parallel per-expert bucket-align
     (`grid=(experts,)`), writing ecount[e], epairs[e, 0..cnt-1], and pre-gathered erw[e, 0..cnt-1].
   - for M > m_hi when hi_align == "sort": M-adaptive 1-CTA sort align (`PP` in 64/128/256/512).
2. gate/up (launch_pdl=True):
   - for M <= m_hi: no-loop 3D split (`grid=(cdiv(N, 32), experts, cdiv(M, BM))`), stacked [64, 128] WGMMA m64n16k16,
     fully unmasked interior K-loop when K_DIV and N_DIV (48 regs, 0 predicated cp.async.cg at Gemma 4's K=2816, N=352).
   - for M > m_hi: affine BH=64 dual-WGMMA (6 slabs/expert, -45% x L2 reads, zero row-stacking or epilogue permute),
     paired with either no-loop 3D bucket-align (`hi_align == "split"`) or padded block-table (`hi_align == "sort"`).
3. down (launch_pdl=True): full-row split_ab (`na=256, nb=128`, `bo=64, s2=2`), with `O_DIV` unmasked output tiles and
   batch-band `tiles2_lo` (for M <= 16: 8 gives 0.98 single wave at M=8; 4 or 2) vs `tiles2` (for M > 16).
4. slot sum (launch_pdl=True): 1-wave unrolled fp32 slot-ordered reduction (`BC=1024` or `BC=2048`, 8 warps), writing
   directly into `out` when provided (zero-copy server path) or a freshly allocated bf16 [M, K] tensor.

roundings follow stock exactly (bf16 MMA compiled, tf32-widened dot under TRITON_INTERPRET, four RNE points).
"""

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "p6m-hybrid-bkt-bh64-pdl"
BUILDS_ON = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): expert-grouped BLOCK_SIZE_M "
    "blocks, SWAP_AB orientation, fp32 accumulation, and routed-weight scaling before the bf16 store",
    "vLLM v0.32.0 moe_align_block_size (csrc/moe/moe_align_sum_kernels.cu), gelu_tanh_and_mul "
    "(csrc/activation_kernels.cu), and moe_sum (csrc/moe): block table layout, four bf16 rounding points, and "
    "slot-ordered fp32 reduction",
    "kernel swarm pass 5, p5m_bktpdl: parallel 128-CTA bucket-align with pre-gathered routed weights, no-loop 3D split "
    "BH=32 gate/up and down, and 1-wave BC=1024 slot sum",
    "kernel swarm pass 5, p5m_bh64: affine BH=64 dual-WGMMA gate/up (6 slabs/expert) with M-adaptive sort align",
    "kernel swarm pass 3, p3a_padpdl (P3A) and p3b_balpre (P3B): padded swap-ab kernels, 5-stage small-M gate/up, "
    "PDL readiness probe, and bf16/tf32 interpreter dot switch",
    "kernel swarm pass 2, s4_swapab (S4) and s5_swapscan_pdl (S5): int32 intra-expert offsets, na+nb down split, "
    "and PTX griddepcontrol",
    "kernel swarm pass 1, s5_nosort_scan / s5_nosort_stream: ieee-division gelu_tanh and bit-exact RNE helper",
    "Triton tl.cumsum, tl.histogram / tl.sort / tl.gather, tl.range(num_stages=...), tl.static_range, and "
    "triton.language.extra.cuda gdc_wait / gdc_launch_dependents with launch_pdl",
]

# Regime-adaptive knobs:
#   M <= 16:          bucket split BH=32, s1=s1_lo, down tiles2=tiles2_lo
#   16 < M <= m_hi:   bucket split BH=32, s1=s1,    down tiles2=tiles2
#   M > m_hi:         BH=64 dual-WGMMA, hi_align ("split" no-loop bucket or "sort"), s1=s1_hi, down tiles2=tiles2
CONFIGS: list[dict] = [
    # 0: hero hybrid — mode='split' + s1=4 + unmasked K/N (M<=32), BH=64 + no-loop split bucket-align (M=64)
    {"m_hi": 32, "hi_align": "split", "s1_lo": 5, "s1": 4, "s1_hi": 3, "tiles2_lo": 4, "tiles2": 4, "s2": 2,
     "bc": 1024, "warps_s": 8, "aw": 1, "pdl_late": False, "pdl": True},
    # 1: single-wave M=8 down (tiles2_lo=8 -> 0.98 wave) + s1=4 (M=30/32) + proven sort BH=64 (M=64)
    {"m_hi": 32, "hi_align": "sort", "s1_lo": 5, "s1": 4, "s1_hi": 3, "tiles2_lo": 8, "tiles2": 4, "s2": 2,
     "bc": 1024, "warps_s": 8, "aw": 1, "pdl_late": False, "pdl": True},
    # 2: tiles2_lo=2 (M=8) + 128-bit BC=2048 1-wave slot sum (60 CTAs @ M=30, 128 CTAs = 0.97 wave @ M=64)
    {"m_hi": 32, "hi_align": "split", "s1_lo": 5, "s1": 4, "s1_hi": 3, "tiles2_lo": 2, "tiles2": 4, "s2": 2,
     "bc": 2048, "warps_s": 8, "aw": 1, "pdl_late": False, "pdl": True},
    # 3: end-of-launch PDL (pdl_late=True) A/B against c0/c1 across M=8, 30, 32, 64
    {"m_hi": 32, "hi_align": "sort", "s1_lo": 5, "s1": 4, "s1_hi": 3, "tiles2_lo": 4, "tiles2": 4, "s2": 2,
     "bc": 1024, "warps_s": 8, "aw": 1, "pdl_late": True, "pdl": True},
    # 4: s1=3 control at M=30/32 (isolating unmasked K/N vs s1=4) + s1_hi=4 on BH=64 at M=64
    {"m_hi": 32, "hi_align": "sort", "s1_lo": 5, "s1": 3, "s1_hi": 4, "tiles2_lo": 4, "tiles2": 4, "s2": 2,
     "bc": 1024, "warps_s": 8, "aw": 1, "pdl_late": False, "pdl": True},
    # 5: 2-warp bucket-align (aw=2) + BC=2048 slot sum + end-of-launch PDL + single-wave M=8 down (tiles2_lo=8)
    {"m_hi": 32, "hi_align": "split", "s1_lo": 5, "s1": 4, "s1_hi": 3, "tiles2_lo": 8, "tiles2": 4, "s2": 2,
     "bc": 2048, "warps_s": 8, "aw": 2, "pdl_late": True, "pdl": True},
]  # fmt: skip

GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
TOKENS = 64
PAIRS = 512
EXPERT_BINS = 128
BM = 16
BK = 128
BO = 64
NA = 256
NB = 128
_P6M_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
_P6M_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _p6m_launch_pdl_ready(device_index: int) -> bool:
    """True when Triton accepts launch_pdl and the GPU supports griddepcontrol (sm_90+)."""
    if _P6M_INTERPRETED.value or not _P6M_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _p6m_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _P6M_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _p6m_wait(PDL: tl.constexpr):
    if PDL:
        if not _P6M_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _p6m_rne(v):
    """fp32 to nearest bf16, ties to even, kept in fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _p6m_mma(a, b, acc):
    """acc + a @ b for bf16 tiles a and b: exact products, fp32 sums."""
    if _P6M_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _p6m_align_bucket_kernel(ids_ptr, routed_ptr, ecount_ptr, epairs_ptr, erw_ptr, P, cap, PP: tl.constexpr,
                             PDL: tl.constexpr, PDL_LATE: tl.constexpr):  # fmt: skip
    """One CTA per expert: scans flat top-k ids (L2 broadcast), writes ecount[e], epairs[e], and erw[e]."""
    if not PDL_LATE:
        _p6m_launch_dependents(PDL)
    e = tl.program_id(0)
    offs_p = tl.arange(0, PP)
    p_ok = offs_p < P
    ids = tl.load(ids_ptr + offs_p, mask=p_ok, other=-1)
    match = (ids == e) & p_ok
    m_i32 = match.to(tl.int32)
    rank = tl.cumsum(m_i32, axis=0) - 1
    cnt = tl.sum(m_i32, axis=0)
    tl.store(ecount_ptr + e, cnt)
    if cnt > 0:
        rw = tl.load(routed_ptr + offs_p, mask=match, other=0.0)
        safe_rank = tl.where(match, rank, 0)
        base = e * cap
        tl.store(epairs_ptr + base + safe_rank, offs_p, mask=match)
        tl.store(erw_ptr + base + safe_rank, rw, mask=match)
    if PDL_LATE:
        _p6m_launch_dependents(PDL)


@triton.jit
def _p6m_align_sort_kernel(ids_ptr, bexp_ptr, bpair_ptr, meta_ptr, P, BM: tl.constexpr, PP: tl.constexpr,
                           EB: tl.constexpr, BPE: tl.constexpr, PDL: tl.constexpr,
                           PDL_LATE: tl.constexpr):  # fmt: skip
    """M-adaptive one-CTA block align for M > m_hi when hi_align == 'sort'."""
    if not PDL_LATE:
        _p6m_launch_dependents(PDL)
    offs_p = tl.arange(0, PP)
    p_ok = offs_p < P
    ids = tl.load(ids_ptr + offs_p, mask=p_ok, other=EB)
    counts = tl.histogram(ids, EB, mask=p_ok)
    blocks = (counts + (BM - 1)) // BM
    starts = tl.cumsum(blocks, axis=0) - blocks
    tl.store(meta_ptr, tl.sum(blocks, axis=0))
    keys = tl.sort(ids * PP + offs_p)
    expert = keys // PP
    real = expert < EB
    e_idx = tl.where(real, expert, 0)
    first = tl.cumsum(counts, axis=0) - counts
    dest = tl.gather(starts, e_idx, axis=0) * BM + (offs_p - tl.gather(first, e_idx, axis=0))
    tl.store(bpair_ptr + dest, keys - expert * PP, mask=real)
    slot = tl.arange(0, BM)
    tl.store(bpair_ptr + (starts * BM + counts)[:, None] + slot[None, :], tl.full([EB, BM], -1, tl.int32),
             mask=slot[None, :] < (blocks * BM - counts)[:, None])  # fmt: skip
    q = tl.arange(0, BPE)
    owner = tl.zeros([EB, BPE], dtype=tl.int32) + tl.arange(0, EB)[:, None]
    tl.store(bexp_ptr + starts[:, None] + q[None, :], owner, mask=q[None, :] < blocks[:, None])
    if PDL_LATE:
        _p6m_launch_dependents(PDL)


@triton.jit
def _p6m_gate_up_bh32_bkt_kernel(x_ptr, w13_ptr, act_ptr, ecount_ptr, epairs_ptr, N, K, top_k, cap, stride_xm,
                                 stride_we, stride_wn, stride_am, BETA: tl.constexpr, KAPPA: tl.constexpr,
                                 BM: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr,
                                 K_DIV: tl.constexpr, N_DIV: tl.constexpr, PDL: tl.constexpr,
                                 PDL_LATE: tl.constexpr):  # fmt: skip
    """No-loop 3D split BH=32 gate/up over parallel per-expert buckets with unmasked K_DIV/N_DIV fast path."""
    if not PDL_LATE:
        _p6m_launch_dependents(PDL)
    t = tl.program_id(0)
    e = tl.program_id(1)
    blk = tl.program_id(2)
    _p6m_wait(PDL)
    cnt = tl.load(ecount_ptr + e)
    b_off = blk * BM
    if b_off >= cnt:
        if PDL_LATE:
            _p6m_launch_dependents(PDL)
        return
    offs_m = b_off + tl.arange(0, BM)
    live = offs_m < cnt
    pair = tl.load(epairs_ptr + e * cap + offs_m, mask=live, other=0)
    offs_r = tl.arange(0, 2 * BH)
    col = t * BH + (offs_r % BH)
    row = tl.where(offs_r < BH, col, col + N)
    r_ok = col < N
    offs_k = tl.arange(0, BK)
    token = pair // top_k
    w_ptrs = (w13_ptr + e.to(tl.int64) * stride_we) + (row[:, None] * stride_wn + offs_k[None, :])
    x_ptrs = x_ptr + token[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
    acc = tl.zeros([2 * BH, BM], dtype=tl.float32)
    for k0 in tl.range(0, K, BK, num_stages=STAGES):
        if K_DIV:
            if N_DIV:
                w = tl.load(w_ptrs + k0)
            else:
                w = tl.load(w_ptrs + k0, mask=r_ok[:, None], other=0.0)
            xt = tl.load(x_ptrs + k0)
        else:
            k_ok = offs_k < K - k0
            if N_DIV:
                w = tl.load(w_ptrs + k0, mask=k_ok[None, :], other=0.0)
            else:
                w = tl.load(w_ptrs + k0, mask=r_ok[:, None] & k_ok[None, :], other=0.0)
            xt = tl.load(x_ptrs + k0, mask=k_ok[:, None], other=0.0)
        acc = _p6m_mma(w, xt, acc)
    gate, up = tl.split(tl.permute(tl.reshape(acc, [2, BH, BM]), (1, 2, 0)))
    gate = _p6m_rne(gate)
    up = _p6m_rne(up)
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    gelu = _p6m_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
    act = _p6m_rne(gelu * up).to(tl.bfloat16)
    offs_c = t * BH + tl.arange(0, BH)
    act_ptrs = act_ptr + pair[None, :].to(tl.int64) * stride_am + offs_c[:, None]
    if PDL_LATE:
        _p6m_launch_dependents(PDL)
    if N_DIV:
        tl.store(act_ptrs, act, mask=live[None, :])
    else:
        tl.store(act_ptrs, act, mask=(offs_c[:, None] < N) & live[None, :])


@triton.jit
def _p6m_gate_up_bh64_bkt_kernel(x_ptr, w13_ptr, act_ptr, ecount_ptr, epairs_ptr, N, K, top_k, cap, stride_xm,
                                 stride_we, stride_wn, stride_am, BETA: tl.constexpr, KAPPA: tl.constexpr,
                                 BM: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr,
                                 K_DIV: tl.constexpr, N_DIV: tl.constexpr, PDL: tl.constexpr,
                                 PDL_LATE: tl.constexpr):  # fmt: skip
    """No-loop 3D split affine BH=64 dual-WGMMA gate/up over parallel per-expert buckets."""
    if not PDL_LATE:
        _p6m_launch_dependents(PDL)
    t = tl.program_id(0)
    e = tl.program_id(1)
    blk = tl.program_id(2)
    _p6m_wait(PDL)
    cnt = tl.load(ecount_ptr + e)
    b_off = blk * BM
    if b_off >= cnt:
        if PDL_LATE:
            _p6m_launch_dependents(PDL)
        return
    offs_m = b_off + tl.arange(0, BM)
    live = offs_m < cnt
    pair = tl.load(epairs_ptr + e * cap + offs_m, mask=live, other=0)
    offs_h = t * BH + tl.arange(0, BH)
    h_ok = offs_h < N
    offs_k = tl.arange(0, BK)
    token = pair // top_k
    w_base = w13_ptr + e.to(tl.int64) * stride_we
    wg_ptrs = w_base + (offs_h[:, None] * stride_wn + offs_k[None, :])
    wu_ptrs = wg_ptrs + N * stride_wn
    x_ptrs = x_ptr + token[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
    acc_g = tl.zeros([BH, BM], dtype=tl.float32)
    acc_u = tl.zeros([BH, BM], dtype=tl.float32)
    for k0 in tl.range(0, K, BK, num_stages=STAGES):
        if K_DIV:
            if N_DIV:
                wg = tl.load(wg_ptrs + k0)
                wu = tl.load(wu_ptrs + k0)
            else:
                wg = tl.load(wg_ptrs + k0, mask=h_ok[:, None], other=0.0)
                wu = tl.load(wu_ptrs + k0, mask=h_ok[:, None], other=0.0)
            xt = tl.load(x_ptrs + k0)
        else:
            k_ok = offs_k < K - k0
            if N_DIV:
                wg = tl.load(wg_ptrs + k0, mask=k_ok[None, :], other=0.0)
                wu = tl.load(wu_ptrs + k0, mask=k_ok[None, :], other=0.0)
            else:
                wg = tl.load(wg_ptrs + k0, mask=h_ok[:, None] & k_ok[None, :], other=0.0)
                wu = tl.load(wu_ptrs + k0, mask=h_ok[:, None] & k_ok[None, :], other=0.0)
            xt = tl.load(x_ptrs + k0, mask=k_ok[:, None], other=0.0)
        acc_g = _p6m_mma(wg, xt, acc_g)
        acc_u = _p6m_mma(wu, xt, acc_u)
    gate = _p6m_rne(acc_g)
    up = _p6m_rne(acc_u)
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    gelu = _p6m_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
    act = _p6m_rne(gelu * up).to(tl.bfloat16)
    act_ptrs = act_ptr + pair[None, :].to(tl.int64) * stride_am + offs_h[:, None]
    if PDL_LATE:
        _p6m_launch_dependents(PDL)
    if N_DIV:
        tl.store(act_ptrs, act, mask=live[None, :])
    else:
        tl.store(act_ptrs, act, mask=h_ok[:, None] & live[None, :])


@triton.jit
def _p6m_gate_up_bh64_sort_kernel(x_ptr, w13_ptr, act_ptr, bexp_ptr, bpair_ptr, meta_ptr, N, K, top_k, stride_xm,
                                  stride_we, stride_wn, stride_am, BETA: tl.constexpr, KAPPA: tl.constexpr,
                                  BM: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr,
                                  K_DIV: tl.constexpr, N_DIV: tl.constexpr, PDL: tl.constexpr,
                                  PDL_LATE: tl.constexpr):  # fmt: skip
    """Affine BH=64 dual-WGMMA gate/up over sort-aligned padded blocks."""
    if not PDL_LATE:
        _p6m_launch_dependents(PDL)
    t = tl.program_id(0)
    b = tl.program_id(1)
    _p6m_wait(PDL)
    nblocks = tl.load(meta_ptr)
    if b >= nblocks:
        if PDL_LATE:
            _p6m_launch_dependents(PDL)
        return
    expert = tl.load(bexp_ptr + b)
    pair = tl.load(bpair_ptr + b * BM + tl.arange(0, BM))
    live = pair >= 0
    pair = tl.where(live, pair, 0)
    offs_h = t * BH + tl.arange(0, BH)
    h_ok = offs_h < N
    offs_k = tl.arange(0, BK)
    token = pair // top_k
    w_base = w13_ptr + expert.to(tl.int64) * stride_we
    wg_ptrs = w_base + (offs_h[:, None] * stride_wn + offs_k[None, :])
    wu_ptrs = wg_ptrs + N * stride_wn
    x_ptrs = x_ptr + token[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
    acc_g = tl.zeros([BH, BM], dtype=tl.float32)
    acc_u = tl.zeros([BH, BM], dtype=tl.float32)
    for k0 in tl.range(0, K, BK, num_stages=STAGES):
        if K_DIV:
            if N_DIV:
                wg = tl.load(wg_ptrs + k0)
                wu = tl.load(wu_ptrs + k0)
            else:
                wg = tl.load(wg_ptrs + k0, mask=h_ok[:, None], other=0.0)
                wu = tl.load(wu_ptrs + k0, mask=h_ok[:, None], other=0.0)
            xt = tl.load(x_ptrs + k0)
        else:
            k_ok = offs_k < K - k0
            if N_DIV:
                wg = tl.load(wg_ptrs + k0, mask=k_ok[None, :], other=0.0)
                wu = tl.load(wu_ptrs + k0, mask=k_ok[None, :], other=0.0)
            else:
                wg = tl.load(wg_ptrs + k0, mask=h_ok[:, None] & k_ok[None, :], other=0.0)
                wu = tl.load(wu_ptrs + k0, mask=h_ok[:, None] & k_ok[None, :], other=0.0)
            xt = tl.load(x_ptrs + k0, mask=k_ok[:, None], other=0.0)
        acc_g = _p6m_mma(wg, xt, acc_g)
        acc_u = _p6m_mma(wu, xt, acc_u)
    gate = _p6m_rne(acc_g)
    up = _p6m_rne(acc_u)
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    gelu = _p6m_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
    act = _p6m_rne(gelu * up).to(tl.bfloat16)
    act_ptrs = act_ptr + pair[None, :].to(tl.int64) * stride_am + offs_h[:, None]
    if PDL_LATE:
        _p6m_launch_dependents(PDL)
    if N_DIV:
        tl.store(act_ptrs, act, mask=live[None, :])
    else:
        tl.store(act_ptrs, act, mask=h_ok[:, None] & live[None, :])


@triton.jit
def _p6m_down_bkt_kernel(act_ptr, w2_ptr, y_ptr, ecount_ptr, epairs_ptr, erw_ptr, N, K, cap, stride_am, stride_we,
                         stride_wk, stride_ym, BM: tl.constexpr, BO: tl.constexpr, NA: tl.constexpr, NB: tl.constexpr,
                         TILES: tl.constexpr, STAGES: tl.constexpr, O_DIV: tl.constexpr, PDL: tl.constexpr,
                         PDL_LATE: tl.constexpr):  # fmt: skip
    """No-loop 3D split full-row split_ab down GEMM over parallel per-expert buckets."""
    if not PDL_LATE:
        _p6m_launch_dependents(PDL)
    g = tl.program_id(0)
    e = tl.program_id(1)
    blk = tl.program_id(2)
    _p6m_wait(PDL)
    cnt = tl.load(ecount_ptr + e)
    b_off = blk * BM
    if b_off >= cnt:
        if PDL_LATE:
            _p6m_launch_dependents(PDL)
        return
    offs_m = b_off + tl.arange(0, BM)
    live = offs_m < cnt
    e_base = e * cap
    pair = tl.load(epairs_ptr + e_base + offs_m, mask=live, other=0)
    routed = tl.load(erw_ptr + e_base + offs_m, mask=live, other=0.0)
    offs_a = tl.arange(0, NA)
    offs_h = NA + tl.arange(0, NB)
    a_ok = offs_a < N
    h_ok = offs_h < N
    a_rows = act_ptr + pair[None, :].to(tl.int64) * stride_am
    at_lo = tl.load(a_rows + offs_a[:, None], mask=a_ok[:, None], other=0.0)
    at_hi = tl.load(a_rows + offs_h[:, None], mask=h_ok[:, None], other=0.0)
    offs_b = tl.arange(0, BO)
    w_base = w2_ptr + e.to(tl.int64) * stride_we
    y_cols = y_ptr + pair[None, :].to(tl.int64) * stride_ym
    o_first = g * (TILES * BO)
    for tile in tl.range(0, TILES, num_stages=STAGES):
        offs_o = o_first + tile * BO + offs_b
        w_rows = w_base + offs_o[:, None] * stride_wk
        if O_DIV:
            w_lo = tl.load(w_rows + offs_a[None, :], mask=a_ok[None, :], other=0.0)
            w_hi = tl.load(w_rows + offs_h[None, :], mask=h_ok[None, :], other=0.0)
        else:
            o_ok = offs_o < K
            w_lo = tl.load(w_rows + offs_a[None, :], mask=o_ok[:, None] & a_ok[None, :], other=0.0)
            w_hi = tl.load(w_rows + offs_h[None, :], mask=o_ok[:, None] & h_ok[None, :], other=0.0)
        acc = _p6m_mma(w_lo, at_lo, tl.zeros([BO, BM], dtype=tl.float32))
        acc = _p6m_mma(w_hi, at_hi, acc)
        y = _p6m_rne(acc * routed[None, :]).to(tl.bfloat16)
        if O_DIV:
            tl.store(y_cols + offs_o[:, None], y, mask=live[None, :])
        else:
            o_ok = offs_o < K
            tl.store(y_cols + offs_o[:, None], y, mask=o_ok[:, None] & live[None, :])
    if PDL_LATE:
        _p6m_launch_dependents(PDL)


@triton.jit
def _p6m_down_sort_kernel(act_ptr, w2_ptr, routed_ptr, y_ptr, bexp_ptr, bpair_ptr, meta_ptr, N, K, stride_am,
                          stride_we, stride_wk, stride_ym, BM: tl.constexpr, BO: tl.constexpr, NA: tl.constexpr,
                          NB: tl.constexpr, TILES: tl.constexpr, STAGES: tl.constexpr, O_DIV: tl.constexpr,
                          PDL: tl.constexpr, PDL_LATE: tl.constexpr):  # fmt: skip
    """Full-row split_ab down GEMM over sort-aligned padded blocks."""
    if not PDL_LATE:
        _p6m_launch_dependents(PDL)
    g = tl.program_id(0)
    b = tl.program_id(1)
    _p6m_wait(PDL)
    nblocks = tl.load(meta_ptr)
    if b >= nblocks:
        if PDL_LATE:
            _p6m_launch_dependents(PDL)
        return
    expert = tl.load(bexp_ptr + b)
    pair = tl.load(bpair_ptr + b * BM + tl.arange(0, BM))
    live = pair >= 0
    safe = tl.where(live, pair, 0)
    routed = tl.load(routed_ptr + safe, mask=live, other=0.0)
    offs_a = tl.arange(0, NA)
    offs_h = NA + tl.arange(0, NB)
    a_ok = offs_a < N
    h_ok = offs_h < N
    a_rows = act_ptr + safe[None, :].to(tl.int64) * stride_am
    at_lo = tl.load(a_rows + offs_a[:, None], mask=a_ok[:, None], other=0.0)
    at_hi = tl.load(a_rows + offs_h[:, None], mask=h_ok[:, None], other=0.0)
    offs_b = tl.arange(0, BO)
    w_base = w2_ptr + expert.to(tl.int64) * stride_we
    y_cols = y_ptr + safe[None, :].to(tl.int64) * stride_ym
    o_first = g * (TILES * BO)
    for tile in tl.range(0, TILES, num_stages=STAGES):
        offs_o = o_first + tile * BO + offs_b
        w_rows = w_base + offs_o[:, None] * stride_wk
        if O_DIV:
            w_lo = tl.load(w_rows + offs_a[None, :], mask=a_ok[None, :], other=0.0)
            w_hi = tl.load(w_rows + offs_h[None, :], mask=h_ok[None, :], other=0.0)
        else:
            o_ok = offs_o < K
            w_lo = tl.load(w_rows + offs_a[None, :], mask=o_ok[:, None] & a_ok[None, :], other=0.0)
            w_hi = tl.load(w_rows + offs_h[None, :], mask=o_ok[:, None] & h_ok[None, :], other=0.0)
        acc = _p6m_mma(w_lo, at_lo, tl.zeros([BO, BM], dtype=tl.float32))
        acc = _p6m_mma(w_hi, at_hi, acc)
        y = _p6m_rne(acc * routed[None, :]).to(tl.bfloat16)
        if O_DIV:
            tl.store(y_cols + offs_o[:, None], y, mask=live[None, :])
        else:
            o_ok = offs_o < K
            tl.store(y_cols + offs_o[:, None], y, mask=o_ok[:, None] & live[None, :])
    if PDL_LATE:
        _p6m_launch_dependents(PDL)


@triton.jit
def _p6m_slot_sum_kernel(y_ptr, out_ptr, top_k, K, stride_ym, stride_om, BLOCK: tl.constexpr, TOPK: tl.constexpr,
                         PDL: tl.constexpr):  # fmt: skip
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < K
    row = token.to(tl.int64) * top_k
    _p6m_wait(PDL)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for slot in tl.static_range(TOPK):
        slot_ok = (tl.zeros([BLOCK], dtype=tl.int32) + slot) < top_k
        part = tl.load(y_ptr + (row + slot) * stride_ym + offs, mask=ok & slot_ok, other=0.0)
        acc = tl.where(slot_ok, acc + part.to(tl.float32), acc)
    tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, _p6m_rne(acc).to(tl.bfloat16), mask=ok)


def run(inputs: dict, state, m_hi: int = 32, hi_align: str = "split", s1_lo: int = 5, s1: int = 4, s1_hi: int = 3,
        tiles2_lo: int = 4, tiles2: int = 4, s2: int = 2, bc: int = 1024, warps_s: int = 8, aw: int = 1,
        pdl_late: bool = False, pdl: bool = True, out: torch.Tensor | None = None) -> torch.Tensor:  # fmt: skip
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
    assert rows <= TOKENS and pairs <= PAIRS, "decode batches above 64 tokens stay on stock"
    assert w13.stride(2) == 1 and w2.stride(2) == 1, "the weights' last dimension is contiguous"
    assert n <= NA + NB, "down takes the whole intermediate width in one step: na + nb must cover n"
    assert w13.stride(1) * 2 * n < 2**31 and w2.stride(1) * k < 2**31, "offsets inside one expert fit int32"

    pp = 64 if pairs <= 64 else (128 if pairs <= 128 else (256 if pairs <= 256 else 512))
    use_gdc = bool(pdl) and _P6M_HAS_GDC
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _p6m_launch_pdl_ready(x.device.index or 0) else {}
    device = x.device
    k_div = (k % BK) == 0

    act = torch.empty((pairs, n), dtype=torch.bfloat16, device=device)
    y = torch.empty((pairs, k), dtype=torch.bfloat16, device=device)
    if out is None:
        out = x.new_empty((rows, k))
    else:
        assert out.shape == (rows, k) and out.dtype == torch.bfloat16 and out.stride(1) == 1

    if rows <= m_hi:
        bh = 32
        s1_cur = s1_lo if rows <= 16 else s1
        t2_cur = tiles2_lo if rows <= 16 else tiles2
        n_div = (n % bh) == 0
        o_div = (k % (BO * t2_cur)) == 0
        n_blk = triton.cdiv(rows, BM)
        cap = n_blk * BM
        ecount = torch.empty(experts, dtype=torch.int32, device=device)
        epairs = torch.empty((experts, cap), dtype=torch.int32, device=device)
        erw = torch.empty((experts, cap), dtype=torch.float32, device=device)
        # Launch 1: plain stream order (never launch_pdl=True on the first launch of run())
        _p6m_align_bucket_kernel[(experts,)](
            ids, routed, ecount, epairs, erw, pairs, cap, PP=pp, PDL=use_gdc, PDL_LATE=pdl_late, num_warps=aw,
        )  # fmt: skip
        _p6m_gate_up_bh32_bkt_kernel[(triton.cdiv(n, bh), experts, n_blk)](
            x, w13, act, ecount, epairs, n, k, top_k, cap, x.stride(0), w13.stride(0), w13.stride(1), act.stride(0),
            BETA=GELU_BETA, KAPPA=GELU_KAPPA, BM=BM, BH=bh, BK=BK, STAGES=s1_cur, K_DIV=k_div, N_DIV=n_div,
            PDL=use_gdc, PDL_LATE=pdl_late, num_warps=4, num_stages=s1_cur, **dependent,
        )  # fmt: skip
        _p6m_down_bkt_kernel[(triton.cdiv(k, BO * t2_cur), experts, n_blk)](
            act, w2, y, ecount, epairs, erw, n, k, cap, act.stride(0), w2.stride(0), w2.stride(1), y.stride(0),
            BM=BM, BO=BO, NA=NA, NB=NB, TILES=t2_cur, STAGES=s2, O_DIV=o_div, PDL=use_gdc, PDL_LATE=pdl_late,
            num_warps=4, num_stages=s2, **dependent,
        )  # fmt: skip
    else:
        bh = 64
        n_div = (n % bh) == 0
        o_div = (k % (BO * tiles2)) == 0
        if hi_align == "split":
            n_blk = triton.cdiv(rows, BM)
            cap = n_blk * BM
            ecount = torch.empty(experts, dtype=torch.int32, device=device)
            epairs = torch.empty((experts, cap), dtype=torch.int32, device=device)
            erw = torch.empty((experts, cap), dtype=torch.float32, device=device)
            # Launch 1: plain stream order (never launch_pdl=True on the first launch of run())
            _p6m_align_bucket_kernel[(experts,)](
                ids, routed, ecount, epairs, erw, pairs, cap, PP=pp, PDL=use_gdc, PDL_LATE=pdl_late, num_warps=aw,
            )  # fmt: skip
            _p6m_gate_up_bh64_bkt_kernel[(triton.cdiv(n, bh), experts, n_blk)](
                x, w13, act, ecount, epairs, n, k, top_k, cap, x.stride(0), w13.stride(0), w13.stride(1),
                act.stride(0), BETA=GELU_BETA, KAPPA=GELU_KAPPA, BM=BM, BH=bh, BK=BK, STAGES=s1_hi, K_DIV=k_div,
                N_DIV=n_div, PDL=use_gdc, PDL_LATE=pdl_late, num_warps=4, num_stages=s1_hi, **dependent,
            )  # fmt: skip
            _p6m_down_bkt_kernel[(triton.cdiv(k, BO * tiles2), experts, n_blk)](
                act, w2, y, ecount, epairs, erw, n, k, cap, act.stride(0), w2.stride(0), w2.stride(1), y.stride(0),
                BM=BM, BO=BO, NA=NA, NB=NB, TILES=tiles2, STAGES=s2, O_DIV=o_div, PDL=use_gdc, PDL_LATE=pdl_late,
                num_warps=4, num_stages=s2, **dependent,
            )  # fmt: skip
        else:
            bins = max(EXPERT_BINS, triton.next_power_of_2(experts))
            max_blocks = min(pairs, triton.cdiv(pairs, BM) + min(experts, pairs))
            per_expert = triton.next_power_of_2(triton.cdiv(TOKENS, BM))
            meta = torch.empty(1, dtype=torch.int32, device=device)
            bexp = torch.empty(max_blocks, dtype=torch.int32, device=device)
            bpair = torch.empty(max_blocks * BM, dtype=torch.int32, device=device)
            # Launch 1: plain stream order (never launch_pdl=True on the first launch of run())
            _p6m_align_sort_kernel[(1,)](
                ids, bexp, bpair, meta, pairs, BM=BM, PP=pp, EB=bins, BPE=per_expert, PDL=use_gdc, PDL_LATE=pdl_late,
                num_warps=4,
            )  # fmt: skip
            _p6m_gate_up_bh64_sort_kernel[(triton.cdiv(n, bh), max_blocks)](
                x, w13, act, bexp, bpair, meta, n, k, top_k, x.stride(0), w13.stride(0), w13.stride(1), act.stride(0),
                BETA=GELU_BETA, KAPPA=GELU_KAPPA, BM=BM, BH=bh, BK=BK, STAGES=s1_hi, K_DIV=k_div, N_DIV=n_div,
                PDL=use_gdc, PDL_LATE=pdl_late, num_warps=4, num_stages=s1_hi, **dependent,
            )  # fmt: skip
            _p6m_down_sort_kernel[(triton.cdiv(k, BO * tiles2), max_blocks)](
                act, w2, routed, y, bexp, bpair, meta, n, k, act.stride(0), w2.stride(0), w2.stride(1), y.stride(0),
                BM=BM, BO=BO, NA=NA, NB=NB, TILES=tiles2, STAGES=s2, O_DIV=o_div, PDL=use_gdc, PDL_LATE=pdl_late,
                num_warps=4, num_stages=s2, **dependent,
            )  # fmt: skip

    _p6m_slot_sum_kernel[(rows, triton.cdiv(k, bc))](
        y, out, top_k, k, y.stride(0), out.stride(0), BLOCK=bc, TOPK=triton.next_power_of_2(top_k), PDL=use_gdc,
        num_warps=warps_s, **dependent,
    )  # fmt: skip
    return out
