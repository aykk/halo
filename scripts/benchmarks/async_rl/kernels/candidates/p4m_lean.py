"""moe_decode as p3a_padpdl's padded swap-ab blocks (align launch, gate/up with the activation in the epilogue, full-row
down, slot sum, programmatic dependent launch inside the call) with three changes:

1. a sort-free align. p3a_padpdl's one-program align sorts 512 (expert, flat index) keys with tl.sort and places them
   with two tl.gather, and every gate/up program waits for it with nothing to stream. here the program builds a
   [64 tokens, 128 experts] hit matrix from eight unrolled loads of the ids (one per slot), and a column cumsum gives each
   token its rank among the expert's tokens: the same layout (each expert's pairs in flat order, whole blocks of BM,
   -1 in the unused slots), with no sort and no gather. it also writes each block slot's routed weight and -1 as the
   expert of every block past the count, so no block-count word is needed.
2. one table round trip before the first weight load. a gate/up program loads its block's expert and pair list
   together (a down program also the routed weights) and returns at once on expert -1; p3a_padpdl loaded the block count,
   branched, then loaded the expert and pairs (two round trips), and the down program a third for the routed weights.
3. tiles from three bands of the batch size: m <= bands[0] (small), m <= bands[1] (mid), above (large). each band has
   its own gate/up tiles [bh, bk, stages, warps] and down tiles [bo, tiles, stages, warps].

launches, in order:
1. align, one program (plain stream order; calls griddepcontrol.launch_dependents at its start).
2. gate/up, grid (gate tile of BH intermediate columns, padded block), launch_pdl: one [2 BH, BK] tile of stacked gate
   and up rows of w13[expert] a k step against the block's [BK, BM] gathered token columns; the epilogue applies
   stock's roundings and the gelu-tanh times up and stores the bf16 activation. waits (griddepcontrol.wait) before its
   first read of the table.
3. down, grid (group of TILES steps of BO w2 rows, padded block), launch_pdl: the block's activation columns once, then
   BO whole rows of w2[expert] a step (one contiguous run), the reduction split at na + nb >= n, the routed weight on the
   fp32 sums, bf16 slot rows of y. waits before reading the table or the activation.
4. slot sum, launch_pdl: each token's top-k slot rows in fp32 in slot order, rounded once; loads unrolled. waits before
   reading y.

every read of a buffer another launch of the call writes (the table, act, y) follows the reading program's own
griddepcontrol.wait, which returns once the prior grid has completed and its writes are visible; every gate/up program
passes its wait before the gate/up grid completes, so the table's writer completed before any down program passes its
wait. without launch_pdl in the installed triton the launches run in stream order; under triton's cpu interpreter
neither instruction is emitted.

roundings follow stock (fused_moe_kernel, gelu_tanh_and_mul, moe_sum), as in p3a_padpdl: gemm1 in fp32, gate and up
rounded to bf16, the gelu (tanh form) rounded, times up rounded; gemm2 in fp32 times the routed weight, rounded per
(token, slot); the slot sum in fp32, rounded once; round-to-nearest-even on the fp32 bits. compiled, the dot takes the
bf16 tiles (stock's mma); under the interpreter they are widened to fp32 at tf32, exact for bf16 values.
"""

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "p4m-padded-swapab-lean-align"
BUILDS_ON = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): expert-sorted BLOCK_SIZE_M "
    "blocks, one weight tile stream per block, fp32 accumulation, the routed weight applied to the second gemm's fp32 "
    "accumulator before the bf16 store, and its SWAP_AB orientation (weight rows as the mma's m side)",
    "vLLM v0.32.0 moe_align_block_size (csrc/moe/moe_align_sum_kernels.cu): per-expert counts padded to whole blocks "
    "and laid out by an exclusive prefix sum",
    "vLLM v0.32.0 gelu_tanh_and_mul (csrc/activation_kernels.cu): the gelu of the gate rounded to bf16, times up, "
    "rounded to bf16; moe_sum (csrc/moe): the top-k slots of each token summed in fp32",
    "kernel swarm pass 3, p3a_padpdl (P3A): the file this one changes (align launch, stacked [gate; up] swap-ab gate/up "
    "with the activation in its epilogue, full-row down split at na + nb, unrolled slot sum, programmatic dependent "
    "launch inside the call with its readiness probe, tiles chosen from m) and its measured tiles (CONFIGS[1])",
    "kernel swarm pass 3, p3b_balpre (P3B): its measured m = 8 rows, where a 5-stage gate/up beat a 3-stage one, taken "
    "here as the small band's gate/up depth",
    "kernel swarm pass 2, s4_swapab (S4): the padded layout, the bf16 mma compiled and the tf32-widened dot under the "
    "interpreter; s5_swapscan_pdl / s5_swapscan (S5): griddepcontrol inside one call, int32 offsets inside an expert",
    "kernel swarm pass 1, s5_nosort_scan / s5_nosort_stream: the gelu written as g / (1 + exp(-2u)) with an ieee "
    "division and the rne-on-bits rounding",
    "Triton tl.range(num_stages=...), tl.static_range, tl.cumsum, eviction_policy and triton.language.extra.cuda "
    "gdc_wait / gdc_launch_dependents with the launch_pdl launch option (CUDA programmatic dependent launch, PTX "
    "griddepcontrol)",
]

# bands: [small, mid] batch-size bounds (m <= bands[0] small, m <= bands[1] mid, above large). gu: per band
# [bh gate rows (and as many up rows) per gate/up program, bk its k step, its pipeline depth, its warps]. dn: per band
# [bo w2 rows per down step, steps per down program, its depth, its warps]. na + nb >= n the down reduction split; bm
# pairs per padded block; bc the slot-sum width. each config varies the three bands at once: m = 8 reads the small
# entry, m = 30 / 32 the mid one, m = 48 / 64 the large one, so one round ranks six choices for each band.
CONFIGS: list[dict] = [
    # 0: p3a_padpdl CONFIGS[1]'s tiles at m > 16; at m <= 16 the 5-stage gate/up (2 programs per sm, 4 tiles ahead)
    {"bands": [16, 40], "gu": [[32, 128, 5, 4], [32, 128, 3, 4], [32, 128, 3, 4]],
     "dn": [[64, 4, 2, 4], [64, 4, 2, 4], [64, 4, 2, 4]], "na": 256, "nb": 128, "bm": 16, "bc": 512, "pdl": True},
    # 1: 4-stage gate/up in every band (80 kb, 2 programs per sm, 3 tiles ahead)
    {"bands": [16, 40], "gu": [[32, 128, 4, 4], [32, 128, 4, 4], [32, 128, 4, 4]],
     "dn": [[64, 4, 2, 4], [64, 4, 2, 4], [64, 4, 2, 4]], "na": 256, "nb": 128, "bm": 16, "bc": 512, "pdl": True},
    # 2: 5-stage gate/up in every band
    {"bands": [16, 40], "gu": [[32, 128, 5, 4], [32, 128, 5, 4], [32, 128, 5, 4]],
     "dn": [[64, 4, 2, 4], [64, 4, 2, 4], [64, 4, 2, 4]], "na": 256, "nb": 128, "bm": 16, "bc": 512, "pdl": True},
    # 3: config 0's gate/up; down programs of 4 steps of 32 rows at 3 stages (61 kb, 3 per sm, 2 steps ahead)
    {"bands": [16, 40], "gu": [[32, 128, 5, 4], [32, 128, 3, 4], [32, 128, 3, 4]],
     "dn": [[32, 4, 3, 4], [32, 4, 3, 4], [32, 4, 3, 4]], "na": 256, "nb": 128, "bm": 16, "bc": 512, "pdl": True},
    # 4: config 0's gate/up; down programs of 2 steps of 64 rows (half as long, twice as many)
    {"bands": [16, 40], "gu": [[32, 128, 5, 4], [32, 128, 3, 4], [32, 128, 3, 4]],
     "dn": [[64, 2, 2, 4], [64, 2, 2, 4], [64, 2, 2, 4]], "na": 256, "nb": 128, "bm": 16, "bc": 512, "pdl": True},
    # 5: p3a_padpdl CONFIGS[1]'s tiles in every band: against its measured rows, the worth of changes 1 and 2 alone
    {"bands": [16, 40], "gu": [[32, 128, 3, 4], [32, 128, 3, 4], [32, 128, 3, 4]],
     "dn": [[64, 4, 2, 4], [64, 4, 2, 4], [64, 4, 2, 4]], "na": 256, "nb": 128, "bm": 16, "bc": 512, "pdl": True},
]  # fmt: skip

# sqrt(2 / pi) (stock: M_SQRT2 * M_2_SQRTPI * 0.5f) and the cubic coefficient
GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
# tokens one hit matrix covers and flat (token, slot) pairs: every decode batch sent here (m <= 64, top-8)
TOKENS = 64
PAIRS = 512
# narrowest expert axis: one width for every e <= 128, so one compiled specialization serves them
EXPERT_BINS = 128
# true only under triton's cpu interpreter, whose dot reads bf16 operands as raw integers and which has no grid
# dependency control
_P4L_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
# the installed triton exposes the griddepcontrol instructions
_P4L_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _p4l_launch_pdl_ready(device_index: int) -> bool:
    """the installed triton takes the launch_pdl option and the gpu has grid dependency control (sm_90 and up)."""
    if _P4L_INTERPRETED.value or not _P4L_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _p4l_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _P4L_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _p4l_wait(PDL: tl.constexpr):
    if PDL:
        if not _P4L_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _p4l_rne(v):
    """fp32 to the nearest bf16, ties to even, kept in fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _p4l_mma(a, b, acc):
    """acc + a @ b for bf16 tiles a and b: exact products, fp32 sums."""
    if _P4L_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _p4l_align_kernel(ids_ptr, routed_ptr, bexp_ptr, bpair_ptr, brw_ptr, rows, top_k, max_blocks, BM: tl.constexpr,
                      TB: tl.constexpr, TOPK: tl.constexpr, EB: tl.constexpr, BPE: tl.constexpr, BB: tl.constexpr,
                      PDL: tl.constexpr):  # fmt: skip
    """moe_align_block_size in one program, without a sort: hit[t, e] = 1 when token t routes to expert e (a row's
    top-k ids are distinct, so at most once), and its column cumsum ranks each token among the expert's tokens. each
    expert's pairs fill its padded blocks in token (= flat) order; the unused slots of its last block hold pair -1 and
    weight 0; every block records its expert, and every block past the count expert -1. every store is disjoint."""
    # launch 2 may be scheduled at once; its programs wait for this one to complete before reading the table
    _p4l_launch_dependents(PDL)
    offs_t = tl.arange(0, TB)
    t_ok = offs_t < rows
    experts = tl.arange(0, EB)
    hit = tl.zeros([TB, EB], dtype=tl.int32)
    slot_of = tl.zeros([TB, EB], dtype=tl.int32)
    # eight loads with no dependence between them, all in flight together
    for s in tl.static_range(TOPK):
        s_ok = (offs_t * 0 + s) < top_k
        ids = tl.load(ids_ptr + offs_t * top_k + s, mask=t_ok & s_ok, other=-1)
        eq = ids[:, None] == experts[None, :]
        hit += eq.to(tl.int32)
        slot_of += tl.where(eq, s, 0)
    counts = tl.sum(hit, axis=0)
    blocks = (counts + (BM - 1)) // BM
    starts = tl.cumsum(blocks, axis=0) - blocks
    nblocks = tl.sum(blocks, axis=0)
    rank = tl.cumsum(hit, axis=0) - hit
    routed_on = hit > 0
    pair = offs_t[:, None] * top_k + slot_of
    dest = starts[None, :] * BM + rank
    weight = tl.load(routed_ptr + pair, mask=routed_on, other=0.0)
    tl.store(bpair_ptr + dest, pair, mask=routed_on)
    tl.store(brw_ptr + dest, weight, mask=routed_on)
    slot = tl.arange(0, BM)
    pad_at = (starts * BM + counts)[:, None] + slot[None, :]
    pad_ok = slot[None, :] < (blocks * BM - counts)[:, None]
    tl.store(bpair_ptr + pad_at, tl.full([EB, BM], -1, tl.int32), mask=pad_ok)
    tl.store(brw_ptr + pad_at, tl.zeros([EB, BM], dtype=tl.float32), mask=pad_ok)
    q = tl.arange(0, BPE)
    owner = tl.zeros([EB, BPE], dtype=tl.int32) + experts[:, None]
    tl.store(bexp_ptr + starts[:, None] + q[None, :], owner, mask=q[None, :] < blocks[:, None])
    offs_b = tl.arange(0, BB)
    tl.store(bexp_ptr + offs_b, tl.full([BB], -1, tl.int32), mask=(offs_b >= nblocks) & (offs_b < max_blocks))


@triton.jit
def _p4l_gate_up_kernel(x_ptr, w13_ptr, act_ptr, bexp_ptr, bpair_ptr, N, K, top_k, stride_xm, stride_we, stride_wn,
                        stride_am, BETA: tl.constexpr, KAPPA: tl.constexpr, BM: tl.constexpr, BH: tl.constexpr,
                        BK: tl.constexpr, STAGES: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    # launch 3 may be scheduled once every program of this grid has started
    _p4l_launch_dependents(PDL)
    t = tl.program_id(0)
    b = tl.program_id(1)
    # launch 1 writes the table: every read of it follows the end of launch 1
    _p4l_wait(PDL)
    # one round trip: the expert and the pairs are loaded together, before the exit test
    expert = tl.load(bexp_ptr + b)
    pair = tl.load(bpair_ptr + b * BM + tl.arange(0, BM))
    if expert < 0:
        return
    live = pair >= 0
    pair = tl.where(live, pair, 0)
    # stacked weight rows: [0, BH) are gate rows t*BH + i, [BH, 2BH) the matching up rows N + t*BH + i
    offs_r = tl.arange(0, 2 * BH)
    col = t * BH + (offs_r % BH)
    row = tl.where(offs_r < BH, col, col + N)
    r_ok = col < N
    offs_k = tl.arange(0, BK)
    token = pair // top_k
    # the expert's base in int64; offsets inside one expert (< 2n * k, asserted on the host) stay int32
    w_ptrs = (w13_ptr + expert.to(tl.int64) * stride_we) + (row[:, None] * stride_wn + offs_k[None, :])
    x_ptrs = x_ptr + token[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
    acc = tl.zeros([2 * BH, BM], dtype=tl.float32)
    for k0 in tl.range(0, K, BK, num_stages=STAGES):
        k_ok = offs_k < K - k0
        w = tl.load(w_ptrs + k0, mask=r_ok[:, None] & k_ok[None, :], other=0.0, eviction_policy="evict_first")
        xt = tl.load(x_ptrs + k0, mask=k_ok[:, None] & live[None, :], other=0.0)
        acc = _p4l_mma(w, xt, acc)
    gate, up = tl.split(tl.permute(tl.reshape(acc, [2, BH, BM]), (1, 2, 0)))
    gate = _p4l_rne(gate)
    up = _p4l_rne(up)
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    gelu = _p4l_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
    act = _p4l_rne(gelu * up).to(tl.bfloat16)
    offs_c = t * BH + tl.arange(0, BH)
    act_ptrs = act_ptr + pair[None, :].to(tl.int64) * stride_am + offs_c[:, None]
    tl.store(act_ptrs, act, mask=(offs_c[:, None] < N) & live[None, :])


@triton.jit
def _p4l_down_kernel(act_ptr, w2_ptr, y_ptr, bexp_ptr, bpair_ptr, brw_ptr, N, K, stride_am, stride_we, stride_wk,
                     stride_ym, BM: tl.constexpr, BO: tl.constexpr, NA: tl.constexpr, NB: tl.constexpr,
                     TILES: tl.constexpr, STAGES: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    # launch 4 may be scheduled once every program of this grid has started
    _p4l_launch_dependents(PDL)
    g = tl.program_id(0)
    b = tl.program_id(1)
    # launch 2 writes the activation (and launch 1, which completed before launch 2 could, the table): every read of
    # either follows the end of launch 2
    _p4l_wait(PDL)
    offs_m = b * BM + tl.arange(0, BM)
    # one round trip: the expert, the pairs and their routed weights together, before the exit test
    expert = tl.load(bexp_ptr + b)
    pair = tl.load(bpair_ptr + offs_m)
    routed = tl.load(brw_ptr + offs_m)
    if expert < 0:
        return
    live = pair >= 0
    safe = tl.where(live, pair, 0)
    # the block's activation columns over the whole reduction, loaded once, in two chunks covering n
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
    # one step: BO whole rows of w2[expert], one contiguous run, against every activation column at once
    for tile in tl.range(0, TILES, num_stages=STAGES):
        offs_o = o_first + tile * BO + offs_b
        o_ok = offs_o < K
        w_rows = w_base + offs_o[:, None] * stride_wk
        w_lo = tl.load(w_rows + offs_a[None, :], mask=o_ok[:, None] & a_ok[None, :], other=0.0,
                       eviction_policy="evict_first")  # fmt: skip
        w_hi = tl.load(w_rows + offs_h[None, :], mask=o_ok[:, None] & h_ok[None, :], other=0.0,
                       eviction_policy="evict_first")  # fmt: skip
        acc = _p4l_mma(w_lo, at_lo, tl.zeros([BO, BM], dtype=tl.float32))
        acc = _p4l_mma(w_hi, at_hi, acc)
        y = _p4l_rne(acc * routed[None, :]).to(tl.bfloat16)
        tl.store(y_cols + offs_o[:, None], y, mask=o_ok[:, None] & live[None, :])


@triton.jit
def _p4l_slot_sum_kernel(y_ptr, out_ptr, top_k, K, stride_ym, stride_om, BLOCK: tl.constexpr, TOPK: tl.constexpr,
                         PDL: tl.constexpr):  # fmt: skip
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < K
    row = token.to(tl.int64) * top_k
    # launch 3 writes y: every read of it follows the end of launch 3
    _p4l_wait(PDL)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    # unrolled: the loads do not depend on the sum, so they are all in flight before the first add; the adds keep slot
    # order, and a slot at or past top_k leaves the sum as it is
    for slot in tl.static_range(TOPK):
        slot_ok = (tl.zeros([BLOCK], dtype=tl.int32) + slot) < top_k
        part = tl.load(y_ptr + (row + slot) * stride_ym + offs, mask=ok & slot_ok, other=0.0)
        acc = tl.where(slot_ok, acc + part.to(tl.float32), acc)
    tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, _p4l_rne(acc).to(tl.bfloat16), mask=ok)


def run(inputs: dict, state, bands=(16, 40), gu=((32, 128, 5, 4), (32, 128, 3, 4), (32, 128, 3, 4)),
        dn=((64, 4, 2, 4), (64, 4, 2, 4), (64, 4, 2, 4)), na: int = 256, nb: int = 128, bm: int = 16, bc: int = 512,
        pdl: bool = True) -> torch.Tensor:  # fmt: skip
    x = inputs["x"]
    if x.stride(1) != 1:
        x = x.contiguous()
    w13, w2 = inputs["w13"], inputs["w2"]
    ids = inputs["topk_ids"].contiguous()
    routed = inputs["topk_weights"].contiguous()
    rows, k = x.shape
    experts, n = w13.shape[0], w2.shape[2]
    top_k = ids.shape[1]
    pairs = rows * top_k
    assert rows <= TOKENS and pairs <= PAIRS, "decode batches above 64 tokens stay on stock"
    assert w13.stride(2) == 1 and w2.stride(2) == 1, "the weights' last dimension is contiguous"
    assert n <= na + nb, "launch 3 takes the whole intermediate width in one step: na + nb must cover n"
    assert w13.stride(1) * 2 * n < 2**31 and w2.stride(1) * k < 2**31, "offsets inside one expert fit int32"
    # the tile set from the batch size alone
    band = 0 if rows <= bands[0] else (1 if rows <= bands[1] else 2)
    bh, bk, s1, warps1 = gu[band]
    bo, tiles2, s2, warps2 = dn[band]
    bins = max(EXPERT_BINS, triton.next_power_of_2(experts))
    # padded blocks: sum over experts of cdiv(count, bm) < pairs / bm + experts hit, and never more than the pairs
    max_blocks = min(pairs, triton.cdiv(pairs, bm) + min(experts, pairs))
    # an expert takes at most one pair per token, so at most cdiv(64, bm) blocks
    per_expert = triton.next_power_of_2(triton.cdiv(TOKENS, bm))
    topk_block = triton.next_power_of_2(top_k)
    # the instructions are compiled whenever the installed triton has them; the launch attribute only on a gpu that
    # takes it
    use_gdc = bool(pdl) and _P4L_HAS_GDC
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _p4l_launch_pdl_ready(x.device.index or 0) else {}
    device = x.device
    act = torch.empty((pairs, n), dtype=torch.bfloat16, device=device)
    y = torch.empty((pairs, k), dtype=torch.bfloat16, device=device)
    out = torch.empty((rows, k), dtype=torch.bfloat16, device=device)
    bexp = torch.empty(max_blocks, dtype=torch.int32, device=device)
    bpair = torch.empty(max_blocks * bm, dtype=torch.int32, device=device)
    brw = torch.empty(max_blocks * bm, dtype=torch.float32, device=device)
    _p4l_align_kernel[(1,)](ids, routed, bexp, bpair, brw, rows, top_k, max_blocks, BM=bm, TB=TOKENS, TOPK=topk_block,
                            EB=bins, BPE=per_expert, BB=PAIRS, PDL=use_gdc, num_warps=16)  # fmt: skip
    _p4l_gate_up_kernel[(triton.cdiv(n, bh), max_blocks)](
        x, w13, act, bexp, bpair, n, k, top_k, x.stride(0), w13.stride(0), w13.stride(1), act.stride(0),
        BETA=GELU_BETA, KAPPA=GELU_KAPPA, BM=bm, BH=bh, BK=bk, STAGES=s1, PDL=use_gdc, num_warps=warps1,
        num_stages=s1, **dependent,
    )  # fmt: skip
    _p4l_down_kernel[(triton.cdiv(k, bo * tiles2), max_blocks)](
        act, w2, y, bexp, bpair, brw, n, k, act.stride(0), w2.stride(0), w2.stride(1), y.stride(0), BM=bm, BO=bo,
        NA=na, NB=nb, TILES=tiles2, STAGES=s2, PDL=use_gdc, num_warps=warps2, num_stages=s2, **dependent,
    )  # fmt: skip
    _p4l_slot_sum_kernel[(rows, triton.cdiv(k, bc))](
        y, out, top_k, k, y.stride(0), out.stride(0), BLOCK=bc, TOPK=topk_block, PDL=use_gdc, num_warps=4,
        **dependent,
    )  # fmt: skip
    return out
