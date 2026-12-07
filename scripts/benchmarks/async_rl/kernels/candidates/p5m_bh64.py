"""moe_decode with affine BH=64 dual-WGMMA gate/up (6 slabs per expert, exact 2.00 waves at M=30, 0.98 waves at M=8,
45% less x L2 traffic, zero row-stacking indirection or epilogue permute), unmasked interior full-K loop,
M-adaptive sort align (or parallel 128-CTA bucket-align in config 5), fast BO=64 down, 1-wave slot sum, and PDL.

launches, in order:
1. align, plain stream order (never launch_pdl=True): M-adaptive 1-CTA sort align (PP in 64/128/256/512) for
   configs 0-4, or parallel 128-CTA bucket-align (1 CTA per expert) for config 5. Calls gdc_launch_dependents.
2. affine BH=64 dual-WGMMA gate/up, grid (cdiv(N, 64), blocks), launch_pdl: loads two contiguous [64, BK] weight
   tiles (w_gate at rows [t*64..t*64+63] and w_up at rows [N+t*64..N+t*64+63]) and reuses each [BK, 16] x tile
   across two Hopper WGMMA m64n16k16 accumulators acc_g and acc_u. Splits K into an unmasked interior loop over
   [0, (K // BK) * BK) (5 of 6 slabs completely unmasked at Gemma 4's N=352, K=2816) plus an optional masked tail.
   Eliminates tl.where row stacking and the reshape/permute/split epilogue.
3. down, grid (cdiv(K, BO * TILES), blocks), launch_pdl: BO=64 full-row down split at na+nb=256+128 (TILES=4 or 2).
4. slot sum, grid (M, cdiv(K, BC)), launch_pdl: 1-wave unrolled fp32 slot-ordered reduction (BC=1024, 8 warps).

roundings follow stock exactly (bf16 MMA compiled, tf32-widened dot under TRITON_INTERPRET, four RNE points).
"""

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "p5m-bh64-dualwgmma-pdl"
BUILDS_ON = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): expert-sorted BLOCK_SIZE_M "
    "blocks, SWAP_AB orientation, fp32 accumulation, and routed-weight scaling before the bf16 store",
    "vLLM v0.32.0 moe_align_block_size (csrc/moe/moe_align_sum_kernels.cu): padded block table layout",
    "vLLM v0.32.0 gelu_tanh_and_mul (csrc/activation_kernels.cu) and moe_sum (csrc/moe): stock's four bf16 rounding "
    "points and slot-ordered fp32 reduction",
    "kernel swarm pass 3, p3a_padpdl (P3A): padded block align, full-row na+nb down, unrolled slot sum, PDL "
    "readiness probe, and bf16/tf32 interpreter dot switch",
    "kernel swarm pass 2, s4_swapab (S4) and s5_swapscan_pdl (S5): int32 intra-expert offsets, na+nb down split, "
    "and PTX griddepcontrol",
    "kernel swarm pass 1, s5_nosort_scan / s5_nosort_stream: ieee-division gelu_tanh and bit-exact RNE helper",
    "Triton tl.histogram / tl.sort / tl.gather, tl.cumsum, tl.range(num_stages=...), tl.static_range, and "
    "triton.language.extra.cuda gdc_wait / gdc_launch_dependents with launch_pdl",
]

# align: "sort" (M-adaptive 1-CTA sort align) or "bucket" (parallel per-expert 128-CTA bucket-align).
CONFIGS: list[dict] = [
    # 0: BH=64 BK=128 s1=3 (108 KB -> 2 CTAs/SM -> exact 2.00 waves at M=30, 0.98 waves at M=8) + BO=64x4 down
    {"align": "sort", "bh": 64, "bk": 128, "s1": 3, "warps1": 4, "bo": 64, "tiles2": 4, "s2": 2, "warps2": 4,
     "bm": 16, "na": 256, "nb": 128, "bc": 1024, "warps_s": 8, "pdl": True},
    # 1: BH=64 BK=128 s1=2 (72 KB -> 3 CTAs/SM, 396 resident CTAs) + BO=64x4 down
    {"align": "sort", "bh": 64, "bk": 128, "s1": 2, "warps1": 4, "bo": 64, "tiles2": 4, "s2": 2, "warps2": 4,
     "bm": 16, "na": 256, "nb": 128, "bc": 1024, "warps_s": 8, "pdl": True},
    # 2: BH=64 BK=64 s1=5 (90 KB -> 2 CTAs/SM, 4 steps ahead, exact 2.00 waves at M=30) + BO=64x4 down
    {"align": "sort", "bh": 64, "bk": 64, "s1": 5, "warps1": 4, "bo": 64, "tiles2": 4, "s2": 2, "warps2": 4,
     "bm": 16, "na": 256, "nb": 128, "bc": 1024, "warps_s": 8, "pdl": True},
    # 3: BH=64 BK=64 s1=4 (72 KB -> 3 CTAs/SM, 3 steps ahead) + BO=64x4 down
    {"align": "sort", "bh": 64, "bk": 64, "s1": 4, "warps1": 4, "bo": 64, "tiles2": 4, "s2": 2, "warps2": 4,
     "bm": 16, "na": 256, "nb": 128, "bc": 1024, "warps_s": 8, "pdl": True},
    # 4: BH=64 BK=128 s1=3 + shorter BO=64x2 down programs (22 row groups for smaller launch-3 tail)
    {"align": "sort", "bh": 64, "bk": 128, "s1": 3, "warps1": 4, "bo": 64, "tiles2": 2, "s2": 2, "warps2": 4,
     "bm": 16, "na": 256, "nb": 128, "bc": 1024, "warps_s": 8, "pdl": True},
    # 5: parallel 128-CTA bucket-align + BH=64 BK=128 s1=3 dual-WGMMA + BO=64x4 down + 1-wave slot sum
    {"align": "bucket", "bh": 64, "bk": 128, "s1": 3, "warps1": 4, "bo": 64, "tiles2": 4, "s2": 2, "warps2": 4,
     "bm": 16, "na": 256, "nb": 128, "bc": 1024, "warps_s": 8, "pdl": True},
]  # fmt: skip

GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
TOKENS = 64
PAIRS = 512
EXPERT_BINS = 128
_P5H_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
_P5H_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _p5h_launch_pdl_ready(device_index: int) -> bool:
    """True when Triton accepts launch_pdl and the GPU supports griddepcontrol (sm_90+)."""
    if _P5H_INTERPRETED.value or not _P5H_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _p5h_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _P5H_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _p5h_wait(PDL: tl.constexpr):
    if PDL:
        if not _P5H_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _p5h_rne(v):
    """fp32 to nearest bf16, ties to even, kept in fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _p5h_mma(a, b, acc):
    """acc + a @ b for bf16 tiles a and b: exact products, fp32 sums."""
    if _P5H_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _p5h_align_sort_kernel(ids_ptr, bexp_ptr, bpair_ptr, meta_ptr, P, BM: tl.constexpr, PP: tl.constexpr,
                           EB: tl.constexpr, BPE: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    _p5h_launch_dependents(PDL)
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


@triton.jit
def _p5h_align_bucket_kernel(ids_ptr, routed_ptr, ecount_ptr, epairs_ptr, erw_ptr, P, cap, PP: tl.constexpr,
                             PDL: tl.constexpr):  # fmt: skip
    _p5h_launch_dependents(PDL)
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


@triton.jit
def _p5h_gate_up_sort_kernel(x_ptr, w13_ptr, act_ptr, bexp_ptr, bpair_ptr, meta_ptr, N, K, top_k, stride_xm, stride_we,
                             stride_wn, stride_am, BETA: tl.constexpr, KAPPA: tl.constexpr, BM: tl.constexpr,
                             BH: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    """Affine BH=64 dual-WGMMA gate/up over block-table blocks."""
    _p5h_launch_dependents(PDL)
    t = tl.program_id(0)
    b = tl.program_id(1)
    _p5h_wait(PDL)
    nblocks = tl.load(meta_ptr)
    if b >= nblocks:
        return
    expert = tl.load(bexp_ptr + b)
    pair = tl.load(bpair_ptr + b * BM + tl.arange(0, BM))
    live = pair >= 0
    pair = tl.where(live, pair, 0)
    offs_h = t * BH + tl.arange(0, BH)
    h_ok = offs_h < N
    offs_k = tl.arange(0, BK)
    token = tl.where(live, pair // top_k, 0)
    w_base = w13_ptr + expert.to(tl.int64) * stride_we
    wg_ptrs = w_base + (offs_h[:, None] * stride_wn + offs_k[None, :])
    wu_ptrs = wg_ptrs + N * stride_wn
    x_ptrs = x_ptr + token[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
    acc_g = tl.zeros([BH, BM], dtype=tl.float32)
    acc_u = tl.zeros([BH, BM], dtype=tl.float32)
    k_full = (K // BK) * BK
    for k0 in tl.range(0, k_full, BK, num_stages=STAGES):
        wg = tl.load(wg_ptrs + k0, mask=h_ok[:, None], other=0.0)
        wu = tl.load(wu_ptrs + k0, mask=h_ok[:, None], other=0.0)
        xt = tl.load(x_ptrs + k0)
        acc_g = _p5h_mma(wg, xt, acc_g)
        acc_u = _p5h_mma(wu, xt, acc_u)
    if k_full < K:
        k_ok = offs_k < K - k_full
        wg = tl.load(wg_ptrs + k_full, mask=h_ok[:, None] & k_ok[None, :], other=0.0)
        wu = tl.load(wu_ptrs + k_full, mask=h_ok[:, None] & k_ok[None, :], other=0.0)
        xt = tl.load(x_ptrs + k_full, mask=k_ok[:, None] & live[None, :], other=0.0)
        acc_g = _p5h_mma(wg, xt, acc_g)
        acc_u = _p5h_mma(wu, xt, acc_u)
    gate = _p5h_rne(acc_g)
    up = _p5h_rne(acc_u)
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    gelu = _p5h_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
    act = _p5h_rne(gelu * up).to(tl.bfloat16)
    act_ptrs = act_ptr + pair[None, :].to(tl.int64) * stride_am + offs_h[:, None]
    tl.store(act_ptrs, act, mask=h_ok[:, None] & live[None, :])


@triton.jit
def _p5h_gate_up_bkt_kernel(x_ptr, w13_ptr, act_ptr, ecount_ptr, epairs_ptr, N, K, top_k, cap, n_blk, stride_xm,
                            stride_we, stride_wn, stride_am, BETA: tl.constexpr, KAPPA: tl.constexpr, BM: tl.constexpr,
                            BH: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    """Affine BH=64 dual-WGMMA gate/up over parallel per-expert buckets."""
    _p5h_launch_dependents(PDL)
    t = tl.program_id(0)
    e = tl.program_id(1)
    blk = tl.program_id(2)
    _p5h_wait(PDL)
    cnt = tl.load(ecount_ptr + e)
    b_start = blk * BM
    if b_start >= cnt:
        return
    w_base = w13_ptr + e.to(tl.int64) * stride_we
    e_base = e * cap
    step_m = n_blk * BM
    k_full = (K // BK) * BK
    for b_off in range(b_start, cnt, step_m):
        offs_m = b_off + tl.arange(0, BM)
        live = offs_m < cnt
        pair = tl.load(epairs_ptr + e_base + offs_m, mask=live, other=0)
        offs_h = t * BH + tl.arange(0, BH)
        h_ok = offs_h < N
        offs_k = tl.arange(0, BK)
        token = tl.where(live, pair // top_k, 0)
        wg_ptrs = w_base + (offs_h[:, None] * stride_wn + offs_k[None, :])
        wu_ptrs = wg_ptrs + N * stride_wn
        x_ptrs = x_ptr + token[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
        acc_g = tl.zeros([BH, BM], dtype=tl.float32)
        acc_u = tl.zeros([BH, BM], dtype=tl.float32)
        for k0 in tl.range(0, k_full, BK, num_stages=STAGES):
            wg = tl.load(wg_ptrs + k0, mask=h_ok[:, None], other=0.0)
            wu = tl.load(wu_ptrs + k0, mask=h_ok[:, None], other=0.0)
            xt = tl.load(x_ptrs + k0)
            acc_g = _p5h_mma(wg, xt, acc_g)
            acc_u = _p5h_mma(wu, xt, acc_u)
        if k_full < K:
            k_ok = offs_k < K - k_full
            wg = tl.load(wg_ptrs + k_full, mask=h_ok[:, None] & k_ok[None, :], other=0.0)
            wu = tl.load(wu_ptrs + k_full, mask=h_ok[:, None] & k_ok[None, :], other=0.0)
            xt = tl.load(x_ptrs + k_full, mask=k_ok[:, None] & live[None, :], other=0.0)
            acc_g = _p5h_mma(wg, xt, acc_g)
            acc_u = _p5h_mma(wu, xt, acc_u)
        gate = _p5h_rne(acc_g)
        up = _p5h_rne(acc_u)
        inner = BETA * (gate + KAPPA * (gate * gate * gate))
        gelu = _p5h_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
        act = _p5h_rne(gelu * up).to(tl.bfloat16)
        act_ptrs = act_ptr + pair[None, :].to(tl.int64) * stride_am + offs_h[:, None]
        tl.store(act_ptrs, act, mask=h_ok[:, None] & live[None, :])


@triton.jit
def _p5h_down_sort_kernel(act_ptr, w2_ptr, routed_ptr, y_ptr, bexp_ptr, bpair_ptr, meta_ptr, N, K, stride_am,
                          stride_we, stride_wk, stride_ym, BM: tl.constexpr, BO: tl.constexpr, NA: tl.constexpr,
                          NB: tl.constexpr, TILES: tl.constexpr, STAGES: tl.constexpr,
                          PDL: tl.constexpr):  # fmt: skip
    _p5h_launch_dependents(PDL)
    g = tl.program_id(0)
    b = tl.program_id(1)
    _p5h_wait(PDL)
    nblocks = tl.load(meta_ptr)
    if b >= nblocks:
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
    at_lo = tl.load(a_rows + offs_a[:, None], mask=a_ok[:, None] & live[None, :], other=0.0)
    at_hi = tl.load(a_rows + offs_h[:, None], mask=h_ok[:, None] & live[None, :], other=0.0)
    offs_b = tl.arange(0, BO)
    w_base = w2_ptr + expert.to(tl.int64) * stride_we
    y_cols = y_ptr + safe[None, :].to(tl.int64) * stride_ym
    o_first = g * (TILES * BO)
    for tile in tl.range(0, TILES, num_stages=STAGES):
        offs_o = o_first + tile * BO + offs_b
        o_ok = offs_o < K
        w_rows = w_base + offs_o[:, None] * stride_wk
        w_lo = tl.load(w_rows + offs_a[None, :], mask=o_ok[:, None] & a_ok[None, :], other=0.0)
        w_hi = tl.load(w_rows + offs_h[None, :], mask=o_ok[:, None] & h_ok[None, :], other=0.0)
        acc = _p5h_mma(w_lo, at_lo, tl.zeros([BO, BM], dtype=tl.float32))
        acc = _p5h_mma(w_hi, at_hi, acc)
        y = _p5h_rne(acc * routed[None, :]).to(tl.bfloat16)
        tl.store(y_cols + offs_o[:, None], y, mask=o_ok[:, None] & live[None, :])


@triton.jit
def _p5h_down_bkt_kernel(act_ptr, w2_ptr, y_ptr, ecount_ptr, epairs_ptr, erw_ptr, N, K, cap, n_blk, stride_am,
                         stride_we, stride_wk, stride_ym, BM: tl.constexpr, BO: tl.constexpr, NA: tl.constexpr,
                         NB: tl.constexpr, TILES: tl.constexpr, STAGES: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    _p5h_launch_dependents(PDL)
    g = tl.program_id(0)
    e = tl.program_id(1)
    blk = tl.program_id(2)
    _p5h_wait(PDL)
    cnt = tl.load(ecount_ptr + e)
    b_start = blk * BM
    if b_start >= cnt:
        return
    w_base = w2_ptr + e.to(tl.int64) * stride_we
    o_first = g * (TILES * BO)
    e_base = e * cap
    step_m = n_blk * BM
    for b_off in range(b_start, cnt, step_m):
        offs_m = b_off + tl.arange(0, BM)
        live = offs_m < cnt
        pair = tl.load(epairs_ptr + e_base + offs_m, mask=live, other=0)
        routed = tl.load(erw_ptr + e_base + offs_m, mask=live, other=0.0)
        offs_a = tl.arange(0, NA)
        offs_h = NA + tl.arange(0, NB)
        a_ok = offs_a < N
        h_ok = offs_h < N
        a_rows = act_ptr + pair[None, :].to(tl.int64) * stride_am
        at_lo = tl.load(a_rows + offs_a[:, None], mask=a_ok[:, None] & live[None, :], other=0.0)
        at_hi = tl.load(a_rows + offs_h[:, None], mask=h_ok[:, None] & live[None, :], other=0.0)
        offs_b = tl.arange(0, BO)
        y_cols = y_ptr + pair[None, :].to(tl.int64) * stride_ym
        for tile in tl.range(0, TILES, num_stages=STAGES):
            offs_o = o_first + tile * BO + offs_b
            o_ok = offs_o < K
            w_rows = w_base + offs_o[:, None] * stride_wk
            w_lo = tl.load(w_rows + offs_a[None, :], mask=o_ok[:, None] & a_ok[None, :], other=0.0)
            w_hi = tl.load(w_rows + offs_h[None, :], mask=o_ok[:, None] & h_ok[None, :], other=0.0)
            acc = _p5h_mma(w_lo, at_lo, tl.zeros([BO, BM], dtype=tl.float32))
            acc = _p5h_mma(w_hi, at_hi, acc)
            y = _p5h_rne(acc * routed[None, :]).to(tl.bfloat16)
            tl.store(y_cols + offs_o[:, None], y, mask=o_ok[:, None] & live[None, :])


@triton.jit
def _p5h_slot_sum_kernel(y_ptr, out_ptr, top_k, K, stride_ym, stride_om, BLOCK: tl.constexpr, TOPK: tl.constexpr,
                         PDL: tl.constexpr):  # fmt: skip
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < K
    row = token.to(tl.int64) * top_k
    _p5h_wait(PDL)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for slot in tl.static_range(TOPK):
        slot_ok = (tl.zeros([BLOCK], dtype=tl.int32) + slot) < top_k
        part = tl.load(y_ptr + (row + slot) * stride_ym + offs, mask=ok & slot_ok, other=0.0)
        acc = tl.where(slot_ok, acc + part.to(tl.float32), acc)
    tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, _p5h_rne(acc).to(tl.bfloat16), mask=ok)


def run(inputs: dict, state, align: str = "sort", bh: int = 64, bk: int = 128, s1: int = 3, warps1: int = 4,
        bo: int = 64, tiles2: int = 4, s2: int = 2, warps2: int = 4, bm: int = 16, na: int = 256, nb: int = 128,
        bc: int = 1024, warps_s: int = 8, pdl: bool = True) -> torch.Tensor:  # fmt: skip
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
    assert n <= na + nb, "down takes the whole intermediate width in one step: na + nb must cover n"
    assert w13.stride(1) * 2 * n < 2**31 and w2.stride(1) * k < 2**31, "offsets inside one expert fit int32"

    pp = 64 if pairs <= 64 else (128 if pairs <= 128 else (256 if pairs <= 256 else 512))
    use_gdc = bool(pdl) and _P5H_HAS_GDC
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _p5h_launch_pdl_ready(x.device.index or 0) else {}
    device = x.device

    act = torch.empty((pairs, n), dtype=torch.bfloat16, device=device)
    y = torch.empty((pairs, k), dtype=torch.bfloat16, device=device)
    out = torch.empty((rows, k), dtype=torch.bfloat16, device=device)

    if align == "bucket":
        cap = triton.cdiv(rows, bm) * bm
        n_blk = 1 if rows <= 32 else 2
        ecount = torch.empty(experts, dtype=torch.int32, device=device)
        epairs = torch.empty((experts, cap), dtype=torch.int32, device=device)
        erw = torch.empty((experts, cap), dtype=torch.float32, device=device)
        # Launch 1: plain stream order (never launch_pdl=True on the first launch of run())
        _p5h_align_bucket_kernel[(experts,)](
            ids, routed, ecount, epairs, erw, pairs, cap, PP=pp, PDL=use_gdc, num_warps=1,
        )  # fmt: skip
        _p5h_gate_up_bkt_kernel[(triton.cdiv(n, bh), experts, n_blk)](
            x, w13, act, ecount, epairs, n, k, top_k, cap, n_blk, x.stride(0), w13.stride(0), w13.stride(1),
            act.stride(0), BETA=GELU_BETA, KAPPA=GELU_KAPPA, BM=bm, BH=bh, BK=bk, STAGES=s1, PDL=use_gdc,
            num_warps=warps1, num_stages=s1, **dependent,
        )  # fmt: skip
        _p5h_down_bkt_kernel[(triton.cdiv(k, bo * tiles2), experts, n_blk)](
            act, w2, y, ecount, epairs, erw, n, k, cap, n_blk, act.stride(0), w2.stride(0), w2.stride(1), y.stride(0),
            BM=bm, BO=bo, NA=na, NB=nb, TILES=tiles2, STAGES=s2, PDL=use_gdc, num_warps=warps2, num_stages=s2,
            **dependent,
        )  # fmt: skip
    else:
        bins = max(EXPERT_BINS, triton.next_power_of_2(experts))
        max_blocks = min(pairs, triton.cdiv(pairs, bm) + min(experts, pairs))
        per_expert = triton.next_power_of_2(triton.cdiv(TOKENS, bm))
        meta = torch.empty(1, dtype=torch.int32, device=device)
        bexp = torch.empty(max_blocks, dtype=torch.int32, device=device)
        bpair = torch.empty(max_blocks * bm, dtype=torch.int32, device=device)
        # Launch 1: plain stream order (never launch_pdl=True on the first launch of run())
        _p5h_align_sort_kernel[(1,)](
            ids, bexp, bpair, meta, pairs, BM=bm, PP=pp, EB=bins, BPE=per_expert, PDL=use_gdc, num_warps=4,
        )  # fmt: skip
        _p5h_gate_up_sort_kernel[(triton.cdiv(n, bh), max_blocks)](
            x, w13, act, bexp, bpair, meta, n, k, top_k, x.stride(0), w13.stride(0), w13.stride(1), act.stride(0),
            BETA=GELU_BETA, KAPPA=GELU_KAPPA, BM=bm, BH=bh, BK=bk, STAGES=s1, PDL=use_gdc, num_warps=warps1,
            num_stages=s1, **dependent,
        )  # fmt: skip
        _p5h_down_sort_kernel[(triton.cdiv(k, bo * tiles2), max_blocks)](
            act, w2, routed, y, bexp, bpair, meta, n, k, act.stride(0), w2.stride(0), w2.stride(1), y.stride(0),
            BM=bm, BO=bo, NA=na, NB=nb, TILES=tiles2, STAGES=s2, PDL=use_gdc, num_warps=warps2, num_stages=s2,
            **dependent,
        )  # fmt: skip

    _p5h_slot_sum_kernel[(rows, triton.cdiv(k, bc))](
        y, out, top_k, k, y.stride(0), out.stride(0), BLOCK=bc, TOPK=triton.next_power_of_2(top_k), PDL=use_gdc,
        num_warps=warps_s, **dependent,
    )  # fmt: skip
    return out
