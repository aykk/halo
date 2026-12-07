"""moe_decode with a parallel per-expert bucket-align launch, low-register padded swap-ab gate/up and down GEMMs,
one-wave slot sum, and programmatic dependent launch inside the call.

launches, in order:
1. bucket align, grid (experts,), plain stream order: each program e scans the flat top-k ids (<= 512 ints, broadcast
   from L2), ranks its matching pairs with a prefix sum, writes ecount[e] and compact per-expert pair indices and
   routed weights (epairs[e, 0..cnt-1], erw[e, 0..cnt-1]). Calls griddepcontrol.launch_dependents at its start.
2. gate/up, grid (cdiv(N, BH), experts, n_blk), launch_pdl: waits for launch 1, checks ecount[e] and returns at once
   if idle; otherwise streams stacked [2*BH, BK] gate+up tiles of w13[e] against gathered [BK, BM] x columns with bf16
   MMA and stock's RNE roundings and gelu_tanh(gate) * up epilogue. Supports looped multi-block handling on 1408 CTAs
   (n_blk = 1), hi-batch splitting (n_blk = 2 for M > 32), or full no-loop 3D splitting (n_blk = cdiv(M, BM)).
3. down, grid (cdiv(K, BO * TILES), experts, n_blk), launch_pdl: waits for launch 2, reads ecount[e], epairs[e] and
   pre-gathered erw[e], loads the block's activation columns once split at na + nb >= N, and streams TILES steps of BO
   whole rows of w2[e] with routed weight applied in fp32 before the bf16 store to y.
4. slot sum, grid (M, cdiv(K, BC)), launch_pdl: waits for launch 3, sums each token's top-k slot rows in fp32 in slot
   order with unrolled loads, rounded once to bf16. BC = 1024 with 8 warps runs in a single wave (90 CTAs at M = 30).

roundings match stock (fused_moe_kernel, gelu_tanh_and_mul, moe_sum): gemm1 in fp32, gate and up RNE to bf16,
gelu_tanh(gate) RNE to bf16, product with up RNE to bf16; gemm2 in fp32 times routed weight RNE to bf16 per slot;
slot sum in fp32 in slot order, RNE once to bf16. Compiled on GPU the dot uses bf16 MMA; under TRITON_INTERPRET it
widens bf16 operands to fp32 with tf32 precision (exact for bf16).
"""

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "p5m-bucket-align-pdl"
BUILDS_ON = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): expert-grouped BLOCK_SIZE_M "
    "blocks, SWAP_AB weight orientation, fp32 accumulation, and routed-weight scaling before the bf16 store",
    "vLLM v0.32.0 gelu_tanh_and_mul (csrc/activation_kernels.cu) and moe_sum (csrc/moe): stock's four bf16 rounding "
    "points and slot-ordered fp32 reduction",
    "kernel swarm pass 3, p3a_padpdl (P3A): low-register stacked [gate; up] swap-ab gate/up, full-row na+nb down, "
    "unrolled slot sum, programmatic dependent launch readiness probe, and bf16/tf32 interpreter dot switch",
    "kernel swarm pass 3, p3b_balpre (P3B): 5-stage gate/up depth for small decode batches (M <= 16)",
    "kernel swarm pass 2, s4_swapab (S4) and s5_swapscan_pdl (S5): int32 intra-expert offsets, na+nb down split, "
    "and PTX griddepcontrol ordering inside one call",
    "kernel swarm pass 1, s5_nosort_scan / s5_nosort_stream: ieee-division gelu_tanh form g / (1 + exp(-2u)) and "
    "bit-exact RNE rounding helper",
    "Triton tl.cumsum, tl.range(num_stages=...), tl.static_range, and triton.language.extra.cuda "
    "gdc_wait / gdc_launch_dependents with launch_pdl",
]

# mode: "loop" -> n_blk=1 (1408 CTAs at all M, loops if cnt > BM); "split_hi" -> n_blk=1 for M<=32, n_blk=2 for M>32;
# "split" -> no-loop 3D grid with n_blk=cdiv(M, BM). s1_lo applies for M<=16, s1 above. aw = align num_warps.
CONFIGS: list[dict] = [
    # 0: parallel bucket-align (1 warp) + looped 1408-CTA grid + p3a c1 tiles (s1_lo=5 at M<=16) + 1-wave slot sum
    {"mode": "loop", "bh": 32, "bk": 128, "s1_lo": 5, "s1": 3, "warps1": 4, "bo": 64, "tiles2": 4, "s2": 2,
     "warps2": 4, "bm": 16, "na": 256, "nb": 128, "bc": 1024, "warps_s": 8, "aw": 1, "pdl": True},
    # 1: loop for M<=32 (1408 CTAs), split across 2 CTAs per expert for M>32 to eliminate heavy-expert M=64 tail
    {"mode": "split_hi", "bh": 32, "bk": 128, "s1_lo": 5, "s1": 3, "warps1": 4, "bo": 64, "tiles2": 4, "s2": 2,
     "warps2": 4, "bm": 16, "na": 256, "nb": 128, "bc": 1024, "warps_s": 8, "aw": 1, "pdl": True},
    # 2: pure no-loop 3D grid (n_blk = cdiv(M, BM)) for minimum register pressure across all M
    {"mode": "split", "bh": 32, "bk": 128, "s1_lo": 5, "s1": 3, "warps1": 4, "bo": 64, "tiles2": 4, "s2": 2,
     "warps2": 4, "bm": 16, "na": 256, "nb": 128, "bc": 1024, "warps_s": 8, "aw": 1, "pdl": True},
    # 3: looped 1408-CTA grid with s1=4 (80 KB, 2 CTAs/SM, 3 steps ahead) for M>16
    {"mode": "loop", "bh": 32, "bk": 128, "s1_lo": 5, "s1": 4, "warps1": 4, "bo": 64, "tiles2": 4, "s2": 2,
     "warps2": 4, "bm": 16, "na": 256, "nb": 128, "bc": 1024, "warps_s": 8, "aw": 1, "pdl": True},
    # 4: looped 1408-CTA grid with s1=5 + 3-CTA/SM down (bo=32, tiles2=4, s2=3)
    {"mode": "loop", "bh": 32, "bk": 128, "s1_lo": 5, "s1": 5, "warps1": 4, "bo": 32, "tiles2": 4, "s2": 3,
     "warps2": 4, "bm": 16, "na": 256, "nb": 128, "bc": 1024, "warps_s": 8, "aw": 1, "pdl": True},
    # 5: clean control matching p3a_padpdl c1 tiles & bc=512 everywhere, isolating 2-warp parallel bucket-align
    {"mode": "loop", "bh": 32, "bk": 128, "s1_lo": 3, "s1": 3, "warps1": 4, "bo": 64, "tiles2": 4, "s2": 2,
     "warps2": 4, "bm": 16, "na": 256, "nb": 128, "bc": 512, "warps_s": 4, "aw": 2, "pdl": True},
]  # fmt: skip

GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
TOKENS = 64
PAIRS = 512
_P5B_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
_P5B_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _p5b_launch_pdl_ready(device_index: int) -> bool:
    """True when Triton accepts launch_pdl and the GPU supports griddepcontrol (sm_90+)."""
    if _P5B_INTERPRETED.value or not _P5B_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _p5b_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _P5B_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _p5b_wait(PDL: tl.constexpr):
    if PDL:
        if not _P5B_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _p5b_rne(v):
    """fp32 to nearest bf16, ties to even, kept in fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _p5b_mma(a, b, acc):
    """acc + a @ b for bf16 tiles a and b: exact products, fp32 sums."""
    if _P5B_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _p5b_bucket_align_kernel(ids_ptr, routed_ptr, ecount_ptr, epairs_ptr, erw_ptr, P, cap, PP: tl.constexpr,
                             PDL: tl.constexpr):  # fmt: skip
    """One CTA per expert: scans the flat top-k ids once (broadcast from L2), prefix-sums matches, writes ecount[e]
    and compact per-expert pair indices and routed weights in ascending flat order."""
    _p5b_launch_dependents(PDL)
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
def _p5b_gate_up_noloop_kernel(x_ptr, w13_ptr, act_ptr, ecount_ptr, epairs_ptr, N, K, top_k, cap, stride_xm,
                               stride_we, stride_wn, stride_am, BETA: tl.constexpr, KAPPA: tl.constexpr,
                               BM: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr,
                               PDL: tl.constexpr):  # fmt: skip
    _p5b_launch_dependents(PDL)
    t = tl.program_id(0)
    e = tl.program_id(1)
    blk = tl.program_id(2)
    _p5b_wait(PDL)
    cnt = tl.load(ecount_ptr + e)
    b_off = blk * BM
    if b_off >= cnt:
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
        k_ok = offs_k < K - k0
        w = tl.load(w_ptrs + k0, mask=r_ok[:, None] & k_ok[None, :], other=0.0)
        xt = tl.load(x_ptrs + k0, mask=k_ok[:, None] & live[None, :], other=0.0)
        acc = _p5b_mma(w, xt, acc)
    gate, up = tl.split(tl.permute(tl.reshape(acc, [2, BH, BM]), (1, 2, 0)))
    gate = _p5b_rne(gate)
    up = _p5b_rne(up)
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    gelu = _p5b_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
    act = _p5b_rne(gelu * up).to(tl.bfloat16)
    offs_c = t * BH + tl.arange(0, BH)
    act_ptrs = act_ptr + pair[None, :].to(tl.int64) * stride_am + offs_c[:, None]
    tl.store(act_ptrs, act, mask=(offs_c[:, None] < N) & live[None, :])


@triton.jit
def _p5b_gate_up_loop_kernel(x_ptr, w13_ptr, act_ptr, ecount_ptr, epairs_ptr, N, K, top_k, cap, n_blk, stride_xm,
                             stride_we, stride_wn, stride_am, BETA: tl.constexpr, KAPPA: tl.constexpr,
                             BM: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr,
                             PDL: tl.constexpr):  # fmt: skip
    _p5b_launch_dependents(PDL)
    t = tl.program_id(0)
    e = tl.program_id(1)
    blk = tl.program_id(2)
    _p5b_wait(PDL)
    cnt = tl.load(ecount_ptr + e)
    b_start = blk * BM
    if b_start >= cnt:
        return
    w_base = w13_ptr + e.to(tl.int64) * stride_we
    e_base = e * cap
    step_m = n_blk * BM
    for b_off in range(b_start, cnt, step_m):
        offs_m = b_off + tl.arange(0, BM)
        live = offs_m < cnt
        pair = tl.load(epairs_ptr + e_base + offs_m, mask=live, other=0)
        offs_r = tl.arange(0, 2 * BH)
        col = t * BH + (offs_r % BH)
        row = tl.where(offs_r < BH, col, col + N)
        r_ok = col < N
        offs_k = tl.arange(0, BK)
        token = pair // top_k
        w_ptrs = w_base + (row[:, None] * stride_wn + offs_k[None, :])
        x_ptrs = x_ptr + token[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
        acc = tl.zeros([2 * BH, BM], dtype=tl.float32)
        for k0 in tl.range(0, K, BK, num_stages=STAGES):
            k_ok = offs_k < K - k0
            w = tl.load(w_ptrs + k0, mask=r_ok[:, None] & k_ok[None, :], other=0.0)
            xt = tl.load(x_ptrs + k0, mask=k_ok[:, None] & live[None, :], other=0.0)
            acc = _p5b_mma(w, xt, acc)
        gate, up = tl.split(tl.permute(tl.reshape(acc, [2, BH, BM]), (1, 2, 0)))
        gate = _p5b_rne(gate)
        up = _p5b_rne(up)
        inner = BETA * (gate + KAPPA * (gate * gate * gate))
        gelu = _p5b_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
        act = _p5b_rne(gelu * up).to(tl.bfloat16)
        offs_c = t * BH + tl.arange(0, BH)
        act_ptrs = act_ptr + pair[None, :].to(tl.int64) * stride_am + offs_c[:, None]
        tl.store(act_ptrs, act, mask=(offs_c[:, None] < N) & live[None, :])


@triton.jit
def _p5b_down_noloop_kernel(act_ptr, w2_ptr, y_ptr, ecount_ptr, epairs_ptr, erw_ptr, N, K, cap, stride_am, stride_we,
                            stride_wk, stride_ym, BM: tl.constexpr, BO: tl.constexpr, NA: tl.constexpr,
                            NB: tl.constexpr, TILES: tl.constexpr, STAGES: tl.constexpr,
                            PDL: tl.constexpr):  # fmt: skip
    _p5b_launch_dependents(PDL)
    g = tl.program_id(0)
    e = tl.program_id(1)
    blk = tl.program_id(2)
    _p5b_wait(PDL)
    cnt = tl.load(ecount_ptr + e)
    b_off = blk * BM
    if b_off >= cnt:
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
    at_lo = tl.load(a_rows + offs_a[:, None], mask=a_ok[:, None] & live[None, :], other=0.0)
    at_hi = tl.load(a_rows + offs_h[:, None], mask=h_ok[:, None] & live[None, :], other=0.0)
    offs_b = tl.arange(0, BO)
    w_base = w2_ptr + e.to(tl.int64) * stride_we
    y_cols = y_ptr + pair[None, :].to(tl.int64) * stride_ym
    o_first = g * (TILES * BO)
    for tile in tl.range(0, TILES, num_stages=STAGES):
        offs_o = o_first + tile * BO + offs_b
        o_ok = offs_o < K
        w_rows = w_base + offs_o[:, None] * stride_wk
        w_lo = tl.load(w_rows + offs_a[None, :], mask=o_ok[:, None] & a_ok[None, :], other=0.0)
        w_hi = tl.load(w_rows + offs_h[None, :], mask=o_ok[:, None] & h_ok[None, :], other=0.0)
        acc = _p5b_mma(w_lo, at_lo, tl.zeros([BO, BM], dtype=tl.float32))
        acc = _p5b_mma(w_hi, at_hi, acc)
        y = _p5b_rne(acc * routed[None, :]).to(tl.bfloat16)
        tl.store(y_cols + offs_o[:, None], y, mask=o_ok[:, None] & live[None, :])


@triton.jit
def _p5b_down_loop_kernel(act_ptr, w2_ptr, y_ptr, ecount_ptr, epairs_ptr, erw_ptr, N, K, cap, n_blk, stride_am,
                          stride_we, stride_wk, stride_ym, BM: tl.constexpr, BO: tl.constexpr, NA: tl.constexpr,
                          NB: tl.constexpr, TILES: tl.constexpr, STAGES: tl.constexpr,
                          PDL: tl.constexpr):  # fmt: skip
    _p5b_launch_dependents(PDL)
    g = tl.program_id(0)
    e = tl.program_id(1)
    blk = tl.program_id(2)
    _p5b_wait(PDL)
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
            acc = _p5b_mma(w_lo, at_lo, tl.zeros([BO, BM], dtype=tl.float32))
            acc = _p5b_mma(w_hi, at_hi, acc)
            y = _p5b_rne(acc * routed[None, :]).to(tl.bfloat16)
            tl.store(y_cols + offs_o[:, None], y, mask=o_ok[:, None] & live[None, :])


@triton.jit
def _p5b_slot_sum_kernel(y_ptr, out_ptr, top_k, K, stride_ym, stride_om, BLOCK: tl.constexpr, TOPK: tl.constexpr,
                         PDL: tl.constexpr):  # fmt: skip
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < K
    row = token.to(tl.int64) * top_k
    _p5b_wait(PDL)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for slot in tl.static_range(TOPK):
        slot_ok = (tl.zeros([BLOCK], dtype=tl.int32) + slot) < top_k
        part = tl.load(y_ptr + (row + slot) * stride_ym + offs, mask=ok & slot_ok, other=0.0)
        acc = tl.where(slot_ok, acc + part.to(tl.float32), acc)
    tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, _p5b_rne(acc).to(tl.bfloat16), mask=ok)


def run(inputs: dict, state, mode: str = "loop", bh: int = 32, bk: int = 128, s1_lo: int = 5, s1: int = 3,
        warps1: int = 4, bo: int = 64, tiles2: int = 4, s2: int = 2, warps2: int = 4, bm: int = 16, na: int = 256,
        nb: int = 128, bc: int = 1024, warps_s: int = 8, aw: int = 1, pdl: bool = True) -> torch.Tensor:  # fmt: skip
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
    s1_cur = s1_lo if rows <= 16 else s1
    cap = triton.cdiv(rows, bm) * bm
    use_gdc = bool(pdl) and _P5B_HAS_GDC
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _p5b_launch_pdl_ready(x.device.index or 0) else {}
    device = x.device

    act = torch.empty((pairs, n), dtype=torch.bfloat16, device=device)
    y = torch.empty((pairs, k), dtype=torch.bfloat16, device=device)
    out = torch.empty((rows, k), dtype=torch.bfloat16, device=device)
    ecount = torch.empty(experts, dtype=torch.int32, device=device)
    epairs = torch.empty((experts, cap), dtype=torch.int32, device=device)
    erw = torch.empty((experts, cap), dtype=torch.float32, device=device)

    # Launch 1: plain stream order (never launch_pdl=True on the first launch of run())
    _p5b_bucket_align_kernel[(experts,)](
        ids, routed, ecount, epairs, erw, pairs, cap, PP=pp, PDL=use_gdc, num_warps=aw,
    )  # fmt: skip

    if mode == "split":
        n_blk = triton.cdiv(rows, bm)
        _p5b_gate_up_noloop_kernel[(triton.cdiv(n, bh), experts, n_blk)](
            x, w13, act, ecount, epairs, n, k, top_k, cap, x.stride(0), w13.stride(0), w13.stride(1), act.stride(0),
            BETA=GELU_BETA, KAPPA=GELU_KAPPA, BM=bm, BH=bh, BK=bk, STAGES=s1_cur, PDL=use_gdc, num_warps=warps1,
            num_stages=s1_cur, **dependent,
        )  # fmt: skip
        _p5b_down_noloop_kernel[(triton.cdiv(k, bo * tiles2), experts, n_blk)](
            act, w2, y, ecount, epairs, erw, n, k, cap, act.stride(0), w2.stride(0), w2.stride(1), y.stride(0),
            BM=bm, BO=bo, NA=na, NB=nb, TILES=tiles2, STAGES=s2, PDL=use_gdc, num_warps=warps2, num_stages=s2,
            **dependent,
        )  # fmt: skip
    else:
        n_blk = 1 if (mode == "loop" or rows <= 32) else 2
        _p5b_gate_up_loop_kernel[(triton.cdiv(n, bh), experts, n_blk)](
            x, w13, act, ecount, epairs, n, k, top_k, cap, n_blk, x.stride(0), w13.stride(0), w13.stride(1),
            act.stride(0), BETA=GELU_BETA, KAPPA=GELU_KAPPA, BM=bm, BH=bh, BK=bk, STAGES=s1_cur, PDL=use_gdc,
            num_warps=warps1, num_stages=s1_cur, **dependent,
        )  # fmt: skip
        _p5b_down_loop_kernel[(triton.cdiv(k, bo * tiles2), experts, n_blk)](
            act, w2, y, ecount, epairs, erw, n, k, cap, n_blk, act.stride(0), w2.stride(0), w2.stride(1), y.stride(0),
            BM=bm, BO=bo, NA=na, NB=nb, TILES=tiles2, STAGES=s2, PDL=use_gdc, num_warps=warps2, num_stages=s2,
            **dependent,
        )  # fmt: skip

    _p5b_slot_sum_kernel[(rows, triton.cdiv(k, bc))](
        y, out, top_k, k, y.stride(0), out.stride(0), BLOCK=bc, TOPK=triton.next_power_of_2(top_k), PDL=use_gdc,
        num_warps=warps_s, **dependent,
    )  # fmt: skip
    return out
