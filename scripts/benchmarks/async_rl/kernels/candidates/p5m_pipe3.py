"""moe_decode with M-adaptive align sort width, unmasked interior full-K gate/up loop, flattened 3-CTA/SM pipelined
down kernel (BO=64, BR=128/64), one-wave slot sum, and programmatic dependent launch inside the call.

launches, in order:
1. M-adaptive align, 1 program, plain stream order: adapts sort width PP to the batch's pair count (64 for <=64,
   128 for <=128, 256 for <=256, 512 for <=512) to cut bitonic sort stages on small and primary decode batches.
   Calls griddepcontrol.launch_dependents at its start.
2. unmasked full-K gate/up, grid (cdiv(N, BH), max_blocks), launch_pdl: clamps dead token slots to 0 so x loads need
   no live mask, splits K into an unmasked interior loop over [0, (K // BK) * BK) (zero masks on w13 and x for all
   22 K-steps at Gemma 4's K=2816, N=352) plus an optional masked tail for ragged K/N.
3. flattened pipelined down, grid (cdiv(K, BO * TILES), max_blocks), launch_pdl: flattens TILES * cdiv(N, BR) steps
   into one continuous pipelined tl.range(num_stages=STAGES) loop with Hopper WGMMA BO=64 and BR=128 (or BR=64),
   keeping shared memory at 60 KB (3 CTAs/SM, 2 steps ahead) instead of 110 KB (2 CTAs/SM, 1 step ahead) and avoiding
   inter-tile pipeline drains. Config 5 keeps the na+nb=256+128 down path as a control isolating launches 1, 2 and 4.
4. slot sum, grid (M, cdiv(K, BC)), launch_pdl: 1-wave unrolled fp32 slot-ordered reduction (BC=1024, 8 warps).

roundings follow stock exactly (bf16 MMA compiled, tf32-widened dot under TRITON_INTERPRET, four RNE points).
"""

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "p5m-unmasked-pipe3-pdl"
BUILDS_ON = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): expert-sorted BLOCK_SIZE_M "
    "blocks, SWAP_AB orientation, fp32 accumulation, and routed-weight scaling before the bf16 store",
    "vLLM v0.32.0 moe_align_block_size (csrc/moe/moe_align_sum_kernels.cu): padded block table layout",
    "vLLM v0.32.0 gelu_tanh_and_mul (csrc/activation_kernels.cu) and moe_sum (csrc/moe): stock's four bf16 rounding "
    "points and slot-ordered fp32 reduction",
    "kernel swarm pass 3, p3a_padpdl (P3A): padded block align, stacked [gate; up] swap-ab gate/up, na+nb down "
    "control, unrolled slot sum, PDL readiness probe, and bf16/tf32 interpreter dot switch",
    "kernel swarm pass 3, p3b_balpre (P3B): 5-stage gate/up depth for small batches (M <= 16)",
    "kernel swarm pass 2, s4_swapab (S4) and s5_swapscan_pdl (S5): int32 intra-expert offsets and PTX griddepcontrol",
    "kernel swarm pass 1, s5_nosort_scan / s5_nosort_stream: ieee-division gelu_tanh and bit-exact RNE helper",
    "Triton tl.histogram / tl.sort / tl.gather, tl.range(num_stages=...), tl.static_range, and "
    "triton.language.extra.cuda gdc_wait / gdc_launch_dependents with launch_pdl",
]

# down_mode: "pipe" uses flattened (TILES * cdiv(N, br)) pipelined down; "split_ab" uses p3a's na+nb=256+128 control.
CONFIGS: list[dict] = [
    # 0: flattened BO=64 BR=128 s2=3 (60 KB -> 3 CTAs/SM, 2 steps ahead) + unmasked gate/up + M-adaptive align + bc=1024
    {"down_mode": "pipe", "bh": 32, "bk": 128, "s1_lo": 5, "s1": 3, "warps1": 4, "bo": 64, "br": 128, "tiles2": 4,
     "s2": 3, "warps2": 4, "bm": 16, "na": 256, "nb": 128, "bc": 1024, "warps_s": 8, "pdl": True},
    # 1: flattened BO=64 BR=128 s2=4 (80 KB -> 2 CTAs/SM, 3 steps ahead)
    {"down_mode": "pipe", "bh": 32, "bk": 128, "s1_lo": 5, "s1": 3, "warps1": 4, "bo": 64, "br": 128, "tiles2": 4,
     "s2": 4, "warps2": 4, "bm": 16, "na": 256, "nb": 128, "bc": 1024, "warps_s": 8, "pdl": True},
    # 2: flattened BO=64 BR=64 s2=5 (50 KB -> 4 CTAs/SM, 4 steps ahead, 5/6 unmasked N-chunks at N=352)
    {"down_mode": "pipe", "bh": 32, "bk": 128, "s1_lo": 5, "s1": 3, "warps1": 4, "bo": 64, "br": 64, "tiles2": 4,
     "s2": 5, "warps2": 4, "bm": 16, "na": 256, "nb": 128, "bc": 1024, "warps_s": 8, "pdl": True},
    # 3: flattened BO=64 BR=128 tiles2=2 s2=3 (shorter down programs, 22 row groups for smaller launch-3 tail)
    {"down_mode": "pipe", "bh": 32, "bk": 128, "s1_lo": 5, "s1": 3, "warps1": 4, "bo": 64, "br": 128, "tiles2": 2,
     "s2": 3, "warps2": 4, "bm": 16, "na": 256, "nb": 128, "bc": 1024, "warps_s": 8, "pdl": True},
    # 4: flattened BO=64 BR=128 s2=3 + deeper gate/up s1=4 (80 KB, 2 CTAs/SM, 3 steps ahead) everywhere
    {"down_mode": "pipe", "bh": 32, "bk": 128, "s1_lo": 5, "s1": 4, "warps1": 4, "bo": 64, "br": 128, "tiles2": 4,
     "s2": 3, "warps2": 4, "bm": 16, "na": 256, "nb": 128, "bc": 1024, "warps_s": 8, "pdl": True},
    # 5: control keeping p3a_padpdl's na+nb=256+128 down (bo=64, tiles2=4, s2=2) and s1=3 everywhere to isolate
    #    unmasked full-K gate/up + M-adaptive align + 1-wave slot sum
    {"down_mode": "split_ab", "bh": 32, "bk": 128, "s1_lo": 3, "s1": 3, "warps1": 4, "bo": 64, "br": 128, "tiles2": 4,
     "s2": 2, "warps2": 4, "bm": 16, "na": 256, "nb": 128, "bc": 1024, "warps_s": 8, "pdl": True},
]  # fmt: skip

GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
TOKENS = 64
PAIRS = 512
EXPERT_BINS = 128
_P5P_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
_P5P_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _p5p_launch_pdl_ready(device_index: int) -> bool:
    """True when Triton accepts launch_pdl and the GPU supports griddepcontrol (sm_90+)."""
    if _P5P_INTERPRETED.value or not _P5P_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _p5p_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _P5P_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _p5p_wait(PDL: tl.constexpr):
    if PDL:
        if not _P5P_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _p5p_rne(v):
    """fp32 to nearest bf16, ties to even, kept in fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _p5p_mma(a, b, acc):
    """acc + a @ b for bf16 tiles a and b: exact products, fp32 sums."""
    if _P5P_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _p5p_align_kernel(ids_ptr, bexp_ptr, bpair_ptr, meta_ptr, P, BM: tl.constexpr, PP: tl.constexpr, EB: tl.constexpr,
                      BPE: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    """M-adaptive one-program block align: sorts PP keys (64/128/256/512 chosen from pairs) into padded BM blocks."""
    _p5p_launch_dependents(PDL)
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
def _p5p_gate_up_kernel(x_ptr, w13_ptr, act_ptr, bexp_ptr, bpair_ptr, meta_ptr, N, K, top_k, stride_xm, stride_we,
                        stride_wn, stride_am, BETA: tl.constexpr, KAPPA: tl.constexpr, BM: tl.constexpr,
                        BH: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    _p5p_launch_dependents(PDL)
    t = tl.program_id(0)
    b = tl.program_id(1)
    _p5p_wait(PDL)
    nblocks = tl.load(meta_ptr)
    if b >= nblocks:
        return
    expert = tl.load(bexp_ptr + b)
    pair = tl.load(bpair_ptr + b * BM + tl.arange(0, BM))
    live = pair >= 0
    pair = tl.where(live, pair, 0)
    offs_r = tl.arange(0, 2 * BH)
    col = t * BH + (offs_r % BH)
    row = tl.where(offs_r < BH, col, col + N)
    r_ok = col < N
    offs_k = tl.arange(0, BK)
    # dead slots have pair == 0 -> token == 0 (in-bounds row), so interior xt loads need no live mask
    token = tl.where(live, pair // top_k, 0)
    w_ptrs = (w13_ptr + expert.to(tl.int64) * stride_we) + (row[:, None] * stride_wn + offs_k[None, :])
    x_ptrs = x_ptr + token[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
    acc = tl.zeros([2 * BH, BM], dtype=tl.float32)
    k_full = (K // BK) * BK
    if t * BH + BH <= N:
        for k0 in tl.range(0, k_full, BK, num_stages=STAGES):
            w = tl.load(w_ptrs + k0)
            xt = tl.load(x_ptrs + k0)
            acc = _p5p_mma(w, xt, acc)
    else:
        for k0 in tl.range(0, k_full, BK, num_stages=1):
            w = tl.load(w_ptrs + k0, mask=r_ok[:, None], other=0.0)
            xt = tl.load(x_ptrs + k0)
            acc = _p5p_mma(w, xt, acc)
    if k_full < K:
        k_ok = offs_k < K - k_full
        w = tl.load(w_ptrs + k_full, mask=r_ok[:, None] & k_ok[None, :], other=0.0)
        xt = tl.load(x_ptrs + k_full, mask=k_ok[:, None] & live[None, :], other=0.0)
        acc = _p5p_mma(w, xt, acc)
    gate, up = tl.split(tl.permute(tl.reshape(acc, [2, BH, BM]), (1, 2, 0)))
    gate = _p5p_rne(gate)
    up = _p5p_rne(up)
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    gelu = _p5p_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
    act = _p5p_rne(gelu * up).to(tl.bfloat16)
    offs_c = t * BH + tl.arange(0, BH)
    act_ptrs = act_ptr + pair[None, :].to(tl.int64) * stride_am + offs_c[:, None]
    tl.store(act_ptrs, act, mask=(offs_c[:, None] < N) & live[None, :])


@triton.jit
def _p5p_down_pipe_kernel(act_ptr, w2_ptr, routed_ptr, y_ptr, bexp_ptr, bpair_ptr, meta_ptr, N, K, stride_am,
                          stride_we, stride_wk, stride_ym, BM: tl.constexpr, BO: tl.constexpr, BR: tl.constexpr,
                          TILES: tl.constexpr, STAGES: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    """Flattened pipelined down GEMM: runs TILES * cdiv(N, BR) steps in one continuous software-pipelined loop so
    w2[e] tiles stay continuously in flight across output-row tile boundaries at 3 CTAs/SM."""
    _p5p_launch_dependents(PDL)
    g = tl.program_id(0)
    b = tl.program_id(1)
    _p5p_wait(PDL)
    nblocks = tl.load(meta_ptr)
    if b >= nblocks:
        return
    expert = tl.load(bexp_ptr + b)
    pair = tl.load(bpair_ptr + b * BM + tl.arange(0, BM))
    live = pair >= 0
    safe = tl.where(live, pair, 0)
    routed = tl.load(routed_ptr + safe, mask=live, other=0.0)
    offs_b = tl.arange(0, BO)
    offs_r = tl.arange(0, BR)
    w_base = w2_ptr + expert.to(tl.int64) * stride_we
    a_rows = act_ptr + safe[None, :].to(tl.int64) * stride_am
    y_cols = y_ptr + safe[None, :].to(tl.int64) * stride_ym
    o_first = g * (TILES * BO)
    n_chunks = tl.cdiv(N, BR)
    total_steps = TILES * n_chunks
    acc = tl.zeros([BO, BM], dtype=tl.float32)
    tile = 0
    c = 0
    for _ in tl.range(0, total_steps, num_stages=STAGES):
        n0 = c * BR
        offs_o = o_first + tile * BO + offs_b
        offs_n = n0 + offs_r
        o_ok = offs_o < K
        n_ok = offs_n < N
        w = tl.load(w_base + offs_o[:, None] * stride_wk + offs_n[None, :],
                    mask=o_ok[:, None] & n_ok[None, :], other=0.0)  # fmt: skip
        at = tl.load(a_rows + offs_n[:, None], mask=n_ok[:, None], other=0.0)
        acc = _p5p_mma(w, at, acc)
        is_last = c == n_chunks - 1
        if is_last:
            y = _p5p_rne(acc * routed[None, :]).to(tl.bfloat16)
            tl.store(y_cols + offs_o[:, None], y, mask=o_ok[:, None] & live[None, :])
            acc = tl.zeros([BO, BM], dtype=tl.float32)
        tile = tile + is_last.to(tl.int32)
        c = tl.where(is_last, 0, c + 1)


@triton.jit
def _p5p_down_split_kernel(act_ptr, w2_ptr, routed_ptr, y_ptr, bexp_ptr, bpair_ptr, meta_ptr, N, K, stride_am,
                           stride_we, stride_wk, stride_ym, BM: tl.constexpr, BO: tl.constexpr, NA: tl.constexpr,
                           NB: tl.constexpr, TILES: tl.constexpr, STAGES: tl.constexpr,
                           PDL: tl.constexpr):  # fmt: skip
    """Control down kernel matching p3a_padpdl's full-row na+nb=256+128 path."""
    _p5p_launch_dependents(PDL)
    g = tl.program_id(0)
    b = tl.program_id(1)
    _p5p_wait(PDL)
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
        acc = _p5p_mma(w_lo, at_lo, tl.zeros([BO, BM], dtype=tl.float32))
        acc = _p5p_mma(w_hi, at_hi, acc)
        y = _p5p_rne(acc * routed[None, :]).to(tl.bfloat16)
        tl.store(y_cols + offs_o[:, None], y, mask=o_ok[:, None] & live[None, :])


@triton.jit
def _p5p_slot_sum_kernel(y_ptr, out_ptr, top_k, K, stride_ym, stride_om, BLOCK: tl.constexpr, TOPK: tl.constexpr,
                         PDL: tl.constexpr):  # fmt: skip
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < K
    row = token.to(tl.int64) * top_k
    _p5p_wait(PDL)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for slot in tl.static_range(TOPK):
        slot_ok = (tl.zeros([BLOCK], dtype=tl.int32) + slot) < top_k
        part = tl.load(y_ptr + (row + slot) * stride_ym + offs, mask=ok & slot_ok, other=0.0)
        acc = tl.where(slot_ok, acc + part.to(tl.float32), acc)
    tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, _p5p_rne(acc).to(tl.bfloat16), mask=ok)


def run(inputs: dict, state, down_mode: str = "pipe", bh: int = 32, bk: int = 128, s1_lo: int = 5, s1: int = 3,
        warps1: int = 4, bo: int = 64, br: int = 128, tiles2: int = 4, s2: int = 3, warps2: int = 4, bm: int = 16,
        na: int = 256, nb: int = 128, bc: int = 1024, warps_s: int = 8, pdl: bool = True) -> torch.Tensor:  # fmt: skip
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
    assert w13.stride(1) * 2 * n < 2**31 and w2.stride(1) * k < 2**31, "offsets inside one expert fit int32"

    pp = 64 if pairs <= 64 else (128 if pairs <= 128 else (256 if pairs <= 256 else 512))
    s1_cur = s1_lo if rows <= 16 else s1
    bins = max(EXPERT_BINS, triton.next_power_of_2(experts))
    max_blocks = min(pairs, triton.cdiv(pairs, bm) + min(experts, pairs))
    per_expert = triton.next_power_of_2(triton.cdiv(TOKENS, bm))
    use_gdc = bool(pdl) and _P5P_HAS_GDC
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _p5p_launch_pdl_ready(x.device.index or 0) else {}
    device = x.device

    act = torch.empty((pairs, n), dtype=torch.bfloat16, device=device)
    y = torch.empty((pairs, k), dtype=torch.bfloat16, device=device)
    out = torch.empty((rows, k), dtype=torch.bfloat16, device=device)
    meta = torch.empty(1, dtype=torch.int32, device=device)
    bexp = torch.empty(max_blocks, dtype=torch.int32, device=device)
    bpair = torch.empty(max_blocks * bm, dtype=torch.int32, device=device)

    # Launch 1: plain stream order (never launch_pdl=True on the first launch of run())
    _p5p_align_kernel[(1,)](
        ids, bexp, bpair, meta, pairs, BM=bm, PP=pp, EB=bins, BPE=per_expert, PDL=use_gdc, num_warps=4,
    )  # fmt: skip

    _p5p_gate_up_kernel[(triton.cdiv(n, bh), max_blocks)](
        x, w13, act, bexp, bpair, meta, n, k, top_k, x.stride(0), w13.stride(0), w13.stride(1), act.stride(0),
        BETA=GELU_BETA, KAPPA=GELU_KAPPA, BM=bm, BH=bh, BK=bk, STAGES=s1_cur, PDL=use_gdc, num_warps=warps1,
        num_stages=s1_cur, **dependent,
    )  # fmt: skip

    if down_mode == "split_ab":
        assert n <= na + nb, "split_ab down requires na + nb >= n"
        _p5p_down_split_kernel[(triton.cdiv(k, bo * tiles2), max_blocks)](
            act, w2, routed, y, bexp, bpair, meta, n, k, act.stride(0), w2.stride(0), w2.stride(1), y.stride(0),
            BM=bm, BO=bo, NA=na, NB=nb, TILES=tiles2, STAGES=s2, PDL=use_gdc, num_warps=warps2, num_stages=s2,
            **dependent,
        )  # fmt: skip
    else:
        _p5p_down_pipe_kernel[(triton.cdiv(k, bo * tiles2), max_blocks)](
            act, w2, routed, y, bexp, bpair, meta, n, k, act.stride(0), w2.stride(0), w2.stride(1), y.stride(0),
            BM=bm, BO=bo, BR=br, TILES=tiles2, STAGES=s2, PDL=use_gdc, num_warps=warps2, num_stages=s2, **dependent,
        )  # fmt: skip

    _p5p_slot_sum_kernel[(rows, triton.cdiv(k, bc))](
        y, out, top_k, k, y.stride(0), out.stride(0), BLOCK=bc, TOPK=triton.next_power_of_2(top_k), PDL=use_gdc,
        num_warps=warps_s, **dependent,
    )  # fmt: skip
    return out
