"""moe_decode as stock's two gemms rebuilt for decode: padded expert blocks found in-kernel, swap-ab, three launches.

stock's fused_moe path at m = 30 runs moe_align_block_size, the gate/up gemm, gelu_tanh_and_mul, the down gemm and
moe_sum: five kernels. fitting round 1's tuned-stock rows (82.7 us at m = 8 with 44 experts, 180.9 us at m = 64 with
111) gives t ~ 18 us + bytes / 4.06 tb/s: the weights stream at ~84.5% of hbm, and ~18 us does not scale with the
experts hit. this file keeps stock's shape (expert-sorted blocks of BM (token, slot) pairs, one weight tile stream per
block, fp32 accumulation, a slot buffer and a fixed-order slot sum) and cuts the fixed part:

launch 1, grid (gate tile of BH intermediate columns, padded block b). each program loads the flat top-k ids (one masked
512-wide load covers m <= 64), takes their per-expert histogram, rounds each expert's count up to whole BM-pair blocks
and prefix-sums them: that is moe_align_block_size's padded layout, rebuilt in registers in every program, so there is
no align launch and no sorted-id buffer. program b reads its expert from the prefix sums and its BM pairs by rank among
the expert's pairs in flat order; a block past the last one ends there. the weight rows are the mma's wide side
(swap-ab): one [2 BH, BK] tile per k step stacks the gate rows and the matching up rows, so one dot with a 64-row m side
covers both halves against the [BK, BM] gathered token columns. the epilogue splits the accumulator into gate and up and
applies stock's roundings and the activation, so the 704-wide gemm1 output never goes to memory and the activation
launch is gone. the first tile's program of each block also writes the block's expert and pair ids, and block 0 the
block count, for launch 2.

launch 2, grid (group of TILES output tiles of BO hidden rows, padded block b). a program reads the block table (three
loads, no scan) and loads its pairs' [NP, BM] activation columns once (NP >= N covers the whole reduction, 11 kb at
n = 352). each loop step then loads one [BO, NP] tile of w2[expert]: BO whole rows, BO x 704 b of one contiguous run, so
a program streams TILES x BO consecutive rows (180 kb at the default tiles) in full-row steps, with no reduction loop,
no reloaded activation and no partial sums. every step's fp32 sum takes the routed weight, is rounded to bf16 and
stored as its pairs' slot rows.

launch 3: each token's top-k slot rows summed in fp32 in slot order, rounded to bf16 once.

with "align": "launch" a one-program kernel writes the block table first (histogram, padded prefix sums, the pairs
sorted by (expert, flat index) and scattered to their slots, -1 in each expert's unused slots) and launch 1 reads it
as launch 2 does: four launches, but no launch-1 program spends time finding its block.

roundings follow stock (fused_moe_kernel, gelu_tanh_and_mul, moe_sum): gemm1 accumulates in fp32 and rounds gate and up
to bf16; the gelu (tanh form) of the bf16 gate is rounded to bf16, multiplied by up in fp32 and rounded to bf16; gemm2
accumulates in fp32, multiplies the fp32 accumulator by the routed weight and rounds to bf16 per (token, slot); the
slots are summed in fp32 and rounded to bf16 once. every rounding is round-to-nearest-even written on the fp32 bits
(_s4_rne), which is what cvt.rn.bf16.f32 does; the interpreter's own fp32 -> bf16 cast truncates. the gelu is
g / (1 + exp(-2u)), u = sqrt(2/pi) (g + 0.044715 g^3): 0.5 g (1 + tanh u) in real arithmetic, without the cancellation
of 1 + tanh u at negative u, with an ieee division.

products: compiled, the dot takes the bf16 tiles as they load, a bf16 mma with an fp32 accumulator, which is what
stock's fused_moe_kernel runs (compute_type bf16, fp32 accumulator). triton's cpu interpreter multiplies bf16 dot
operands as their raw 16-bit integers (interpreter.py create_dot), so under the interpreter the same tiles are widened
to fp32 and multiplied at tf32, where a bf16 value enters unchanged: in both paths every product is exact and every sum
fp32. the switch is _S4_INTERPRETED, read once from TRITON_INTERPRET at import; harness.py's sm_90 compile check runs
in a process without TRITON_INTERPRET, so it builds the bf16 path the gpu runs. the config "mma": "tf32" widens on the
gpu too, as every pass-1 moe kernel did, so one round times both paths on the same kernel.
"""

import os

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "s4-padded-swap-ab"
BUILDS_ON = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): expert-sorted BLOCK_SIZE_M "
    "blocks, one weight tile stream per block, fp32 accumulation, the routed weight applied to the second gemm's fp32 "
    "accumulator before the bf16 store, and its SWAP_AB orientation (weight rows as the mma's m side)",
    "vLLM v0.32.0 moe_align_block_size (csrc/moe/moe_align_sum_kernels.cu): per-expert counts padded to whole blocks "
    "and laid out by an exclusive prefix sum",
    "vLLM v0.32.0 gelu_tanh_and_mul (csrc/activation_kernels.cu): the gelu of the gate rounded to bf16, times up, "
    "rounded to bf16; moe_sum (csrc/moe): the top-k slots of each token summed in fp32",
    "kernel swarm pass 1, s5_nosort_scan / s5_nosort_stream: the gelu written as g / (1 + exp(-2u)) with an ieee "
    "division and the rne-on-bits rounding; g1_ostat: the rank-in-flat-order pair compaction",
]

# CONFIGS[0] is the one pass 1 times. bm: pairs per padded block (the mma's n side); bh: gate rows (and as many up rows)
# per launch-1 program, so 2 * bh is the mma's m side; bk: launch-1 k step; bo: hidden rows per launch-2 step; np2: the
# launch-2 reduction width, a power of two >= n (512 covers n = 352); tiles2: launch-2 steps per program; bc: slot-sum
# width; mma: "bf16" (compiled bf16 mma) or "tf32" (bf16 tiles widened to fp32 on the gpu as well); align: "fused"
# (every launch-1 program finds its own block, 3 launches) or "launch" (one program writes the block table first and
# launch 1 reads it as launch 2 does, 4 launches). shared memory per program at the bench shape, from an sm_90 build
# with the 16-divisibility the real launch specializes on (launch 1 / launch 2): configs 0 and 1 80 / 81 kb (2 programs
# per sm), config 2 60 / 49 kb (3 per sm), config 3 72 / 81 kb, config 4 160 / 210 kb (1 per sm, 8 warps), config 5
# 68 / 97 kb
CONFIGS: list[dict] = [
    {"bm": 16, "bh": 32, "bk": 128, "warps1": 4, "stages1": 4,
     "bo": 32, "np2": 512, "tiles2": 8, "warps2": 4, "stages2": 3, "bc": 512, "mma": "bf16", "align": "fused"},
    {"bm": 16, "bh": 32, "bk": 128, "warps1": 4, "stages1": 4,
     "bo": 32, "np2": 512, "tiles2": 8, "warps2": 4, "stages2": 3, "bc": 512, "mma": "bf16", "align": "launch"},
    {"bm": 16, "bh": 32, "bk": 128, "warps1": 4, "stages1": 3,
     "bo": 32, "np2": 512, "tiles2": 8, "warps2": 4, "stages2": 2, "bc": 512, "mma": "bf16", "align": "fused"},
    {"bm": 16, "bh": 16, "bk": 256, "warps1": 4, "stages1": 4,
     "bo": 16, "np2": 512, "tiles2": 16, "warps2": 4, "stages2": 5, "bc": 512, "mma": "bf16", "align": "fused"},
    {"bm": 16, "bh": 32, "bk": 256, "warps1": 8, "stages1": 4,
     "bo": 64, "np2": 512, "tiles2": 4, "warps2": 8, "stages2": 3, "bc": 512, "mma": "bf16", "align": "fused"},
    {"bm": 16, "bh": 32, "bk": 128, "warps1": 4, "stages1": 4,
     "bo": 32, "np2": 512, "tiles2": 8, "warps2": 4, "stages2": 3, "bc": 512, "mma": "tf32", "align": "fused"},
]  # fmt: skip

# sqrt(2 / pi) (stock: M_SQRT2 * M_2_SQRTPI * 0.5f) and the cubic coefficient
GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
# tokens and flat (token, slot) ids one load covers: every decode batch sent here (m <= 64, top-8)
TOKENS = 64
PAIRS = 512
# narrowest expert histogram: one width for every e <= 128, so one compiled specialization serves them
EXPERT_BINS = 128
# true only under triton's cpu interpreter, whose dot reads bf16 operands as raw integers
_S4_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))


@triton.jit
def _s4_rne(v):
    """fp32 to the nearest bf16, ties to even, kept in fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _s4_mma(a, b, acc, BF16_MMA: tl.constexpr):
    """acc + a @ b for bf16 tiles a and b: exact products, fp32 sums."""
    if _S4_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    elif BF16_MMA:
        acc = tl.dot(a, b, acc)
    else:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    return acc


@triton.jit
def _s4_align_kernel(ids_ptr, bexp_ptr, bpair_ptr, meta_ptr, P, BM: tl.constexpr, PP: tl.constexpr, EB: tl.constexpr,
                     BPE: tl.constexpr):  # fmt: skip
    """moe_align_block_size in one program: each expert's pairs in flat order fill its padded blocks, the unused slots
    of its last block hold -1, every block records its expert, and meta the block count. every store is disjoint."""
    offs_p = tl.arange(0, PP)
    p_ok = offs_p < P
    ids = tl.load(ids_ptr + offs_p, mask=p_ok, other=EB)
    counts = tl.histogram(ids, EB, mask=p_ok)
    blocks = (counts + (BM - 1)) // BM
    starts = tl.cumsum(blocks, axis=0) - blocks
    tl.store(meta_ptr, tl.sum(blocks, axis=0))
    # (expert, flat index) keys sorted: the pairs grouped by expert, each group in flat order; padding sorts last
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
def _s4_gate_up_kernel(x_ptr, w13_ptr, ids_ptr, act_ptr, bexp_ptr, bpair_ptr, meta_ptr, P, N, K, top_k, stride_xm,
                       stride_we, stride_wn, BETA: tl.constexpr, KAPPA: tl.constexpr, BM: tl.constexpr,
                       BH: tl.constexpr, BK: tl.constexpr, PP: tl.constexpr, EB: tl.constexpr, EVEN_K: tl.constexpr,
                       FUSED_ALIGN: tl.constexpr, BF16_MMA: tl.constexpr):  # fmt: skip
    t = tl.program_id(0)
    b = tl.program_id(1)
    if FUSED_ALIGN:
        # moe_align_block_size's padded layout from the ids: counts, whole blocks per expert, their prefix sums
        offs_p = tl.arange(0, PP)
        p_ok = offs_p < P
        ids = tl.load(ids_ptr + offs_p, mask=p_ok, other=0)
        counts = tl.histogram(ids, EB, mask=p_ok)
        blocks = (counts + (BM - 1)) // BM
        ends = tl.cumsum(blocks, axis=0)
        nblocks = tl.sum(blocks, axis=0)
        if b + t == 0:
            tl.store(meta_ptr, nblocks)
        if b >= nblocks:
            return
        # this block's expert: the first whose blocks end past b; its pairs: ranks r0 .. r0 + BM - 1 in flat order
        expert = tl.sum((ends <= b).to(tl.int32), axis=0)
        first = tl.sum(tl.where(tl.arange(0, EB) == expert, ends - blocks, 0), axis=0)
        r0 = (b - first) * BM
        hit = (ids == expert) & p_ok
        rank = tl.cumsum(hit.to(tl.int32), axis=0) - 1
        want = r0 + tl.arange(0, BM)
        pick = hit[None, :] & (rank[None, :] == want[:, None])
        pair = tl.sum(tl.where(pick, offs_p[None, :], 0), axis=1)
        live = tl.sum(pick.to(tl.int32), axis=1) > 0
        if t == 0:
            tl.store(bexp_ptr + b, expert)
            tl.store(bpair_ptr + b * BM + tl.arange(0, BM), tl.where(live, pair, -1))
    else:
        # the table _s4_align_kernel wrote
        nblocks = tl.load(meta_ptr)
        if b >= nblocks:
            return
        expert = tl.load(bexp_ptr + b)
        pair = tl.load(bpair_ptr + b * BM + tl.arange(0, BM))
        live = pair >= 0
        pair = tl.where(live, pair, 0)
    # stacked weight rows: [0, BH) are gate rows t*BH + i, [BH, 2BH) the matching up rows N + t*BH + i
    offs_r = tl.arange(0, 2 * BH)
    col = t * BH + (offs_r % BH)
    row = tl.where(offs_r < BH, col, col + N)
    r_ok = col < N
    offs_k = tl.arange(0, BK)
    token = pair // top_k
    w_ptrs = w13_ptr + expert.to(tl.int64) * stride_we + row[:, None].to(tl.int64) * stride_wn + offs_k[None, :]
    x_ptrs = x_ptr + token[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
    acc = tl.zeros([2 * BH, BM], dtype=tl.float32)
    for k0 in range(0, K, BK):
        if EVEN_K:
            w = tl.load(w_ptrs + k0, mask=r_ok[:, None], other=0.0)
            xt = tl.load(x_ptrs + k0, mask=live[None, :], other=0.0)
        else:
            k_ok = offs_k < K - k0
            w = tl.load(w_ptrs + k0, mask=r_ok[:, None] & k_ok[None, :], other=0.0)
            xt = tl.load(x_ptrs + k0, mask=k_ok[:, None] & live[None, :], other=0.0)
        acc = _s4_mma(w, xt, acc, BF16_MMA)
    gate, up = tl.split(tl.permute(tl.reshape(acc, [2, BH, BM]), (1, 2, 0)))
    gate = _s4_rne(gate)
    up = _s4_rne(up)
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    gelu = _s4_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
    act = _s4_rne(gelu * up).to(tl.bfloat16)
    offs_c = t * BH + tl.arange(0, BH)
    act_ptrs = act_ptr + pair[None, :].to(tl.int64) * N + offs_c[:, None]
    tl.store(act_ptrs, act, mask=(offs_c[:, None] < N) & live[None, :])


@triton.jit
def _s4_down_kernel(act_ptr, w2_ptr, routed_ptr, y_ptr, bexp_ptr, bpair_ptr, meta_ptr, N, K, stride_we, stride_wk,
                    BM: tl.constexpr, BO: tl.constexpr, NP: tl.constexpr, TILES: tl.constexpr,
                    BF16_MMA: tl.constexpr):  # fmt: skip
    g = tl.program_id(0)
    b = tl.program_id(1)
    nblocks = tl.load(meta_ptr)
    if b >= nblocks:
        return
    expert = tl.load(bexp_ptr + b)
    pair = tl.load(bpair_ptr + b * BM + tl.arange(0, BM))
    live = pair >= 0
    safe = tl.where(live, pair, 0)
    routed = tl.load(routed_ptr + safe, mask=live, other=0.0)
    # the block's activation columns over the whole reduction, loaded once
    offs_n = tl.arange(0, NP)
    n_ok = offs_n < N
    at = tl.load(act_ptr + safe[None, :].to(tl.int64) * N + offs_n[:, None], mask=n_ok[:, None] & live[None, :],
                 other=0.0)  # fmt: skip
    offs_b = tl.arange(0, BO)
    w_rows = w2_ptr + expert.to(tl.int64) * stride_we + offs_n[None, :]
    y_cols = y_ptr + safe[None, :].to(tl.int64) * K
    o_first = g * (TILES * BO)
    # one step: BO whole rows of w2[expert], one contiguous run, against every activation column at once
    for tile in range(0, TILES):
        offs_o = o_first + tile * BO + offs_b
        o_ok = offs_o < K
        w = tl.load(w_rows + offs_o[:, None].to(tl.int64) * stride_wk, mask=o_ok[:, None] & n_ok[None, :], other=0.0)
        acc = _s4_mma(w, at, tl.zeros([BO, BM], dtype=tl.float32), BF16_MMA)
        y = _s4_rne(acc * routed[None, :]).to(tl.bfloat16)
        tl.store(y_cols + offs_o[:, None], y, mask=o_ok[:, None] & live[None, :])


@triton.jit
def _s4_slot_sum_kernel(y_ptr, out_ptr, top_k, K, stride_om, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < K
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    row = token.to(tl.int64) * top_k
    for slot in range(0, top_k):
        acc += tl.load(y_ptr + (row + slot) * K + offs, mask=ok, other=0.0).to(tl.float32)
    tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, _s4_rne(acc).to(tl.bfloat16), mask=ok)


def run(inputs: dict, state, bm: int = 16, bh: int = 32, bk: int = 128, warps1: int = 4, stages1: int = 4,
        bo: int = 32, np2: int = 512, tiles2: int = 8, warps2: int = 4, stages2: int = 3, bc: int = 512,
        mma: str = "bf16", align: str = "fused") -> torch.Tensor:  # fmt: skip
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
    assert mma in ("bf16", "tf32") and align in ("fused", "launch")
    assert n <= np2, "launch 2 takes the whole intermediate width in one step: np2 must cover n"
    bins = max(EXPERT_BINS, triton.next_power_of_2(experts))
    # padded blocks: sum over experts of cdiv(count, bm) < pairs / bm + experts hit, and never more than the pairs
    max_blocks = min(pairs, triton.cdiv(pairs, bm) + min(experts, pairs))
    device = x.device
    act = torch.empty((pairs, n), dtype=torch.bfloat16, device=device)
    y = torch.empty((pairs, k), dtype=torch.bfloat16, device=device)
    out = torch.empty((rows, k), dtype=torch.bfloat16, device=device)
    meta = torch.empty(1, dtype=torch.int32, device=device)
    bexp = torch.empty(max_blocks, dtype=torch.int32, device=device)
    bpair = torch.empty(max_blocks * bm, dtype=torch.int32, device=device)
    bf16_mma = mma == "bf16"
    fused = align == "fused"
    if not fused:
        # an expert takes at most one pair per token, so at most cdiv(64, bm) blocks
        per_expert = triton.next_power_of_2(triton.cdiv(TOKENS, bm))
        _s4_align_kernel[(1,)](ids, bexp, bpair, meta, pairs, BM=bm, PP=PAIRS, EB=bins, BPE=per_expert, num_warps=4)
    _s4_gate_up_kernel[(triton.cdiv(n, bh), max_blocks)](
        x, w13, ids, act, bexp, bpair, meta, pairs, n, k, top_k, x.stride(0), w13.stride(0), w13.stride(1),
        BETA=GELU_BETA, KAPPA=GELU_KAPPA, BM=bm, BH=bh, BK=bk, PP=PAIRS, EB=bins, EVEN_K=k % bk == 0,
        FUSED_ALIGN=fused, BF16_MMA=bf16_mma, num_warps=warps1, num_stages=stages1,
    )  # fmt: skip
    _s4_down_kernel[(triton.cdiv(k, bo * tiles2), max_blocks)](
        act, w2, routed, y, bexp, bpair, meta, n, k, w2.stride(0), w2.stride(1), BM=bm, BO=bo, NP=np2, TILES=tiles2,
        BF16_MMA=bf16_mma, num_warps=warps2, num_stages=stages2,
    )  # fmt: skip
    _s4_slot_sum_kernel[(rows, triton.cdiv(k, bc))](y, out, top_k, k, out.stride(0), BLOCK=bc, num_warps=4)
    return out
