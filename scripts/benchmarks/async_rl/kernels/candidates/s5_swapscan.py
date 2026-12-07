"""moe_decode without a token-sorting step: expert-indexed programs that scan the route ids, weight rows as the mma's wide
side (swap-ab), bf16 mma on the compiled path, three launches.

grids are (weight slab, expert): axis 1 is the expert id, so the grid is fixed by e and the shapes alone and the slabs of
one expert are adjacent in launch order. every program reads topk_ids as one masked [64, top_k] tile (m <= 64), counts
its expert's routes and compacts them in token order into a tile of route columns (a route's column is its prefix count
among the expert's routes). a program whose expert drew no route ends after that pass: no moe_align_block_size, no
sorted or padded id buffers, no block table between the launches.

launch 1, gate/up: one [2 BH, BK] tile per k step stacks BH gate rows and the matching BH up rows of w13[expert], the mma's
m side against the [BK, BM] gathered token columns, so one dot covers both halves. the route count picks the token width
on the device: up to BM_S routes run a BM_S-wide tile with a deep pipeline; more routes (only when one expert draws many
of up to 64 tokens) run one BM_L-wide pass with a shallow pipeline, so a hot expert's slab is streamed once. the
epilogue splits the accumulator into gate and up, applies stock's roundings and the activation and stores the bf16
activation rows: the 2n-wide gemm1 output never reaches memory and stock's activation launch is gone.

launch 2, down: a program loads its routes' activation columns once (two power-of-two chunks NA + NB >= n cover the
whole reduction) and streams TILES x BO consecutive rows of w2[expert]: every step loads BO whole rows, one contiguous
run of BO x n bf16, with no reduction loop and no partial sums; the fp32 sum takes the routed weight and is rounded to
bf16 per (token, slot). an expert with more than BM_S routes repeats the slab per BM_S routes.

launch 3: each token's top-k slot rows summed in fp32 in slot order, rounded to bf16 once.

roundings follow stock (fused_moe_kernel, gelu_tanh_and_mul, moe_sum): gemm1 accumulates in fp32 and rounds gate and up
to bf16; the gelu (tanh form) of the bf16 gate is rounded to bf16, multiplied by up in fp32 and rounded to bf16; gemm2
accumulates in fp32, multiplies the fp32 accumulator by the routed weight and rounds to bf16; the slots are summed in
fp32 and rounded to bf16 once. every rounding is round-to-nearest-even written on the fp32 bits (_s5_rne), which is
what cvt.rn.bf16.f32 does; the interpreter's own fp32 -> bf16 cast truncates. the gelu is g / (1 + exp(-2u)),
u = sqrt(2/pi) (g + 0.044715 g^3): 0.5 g (1 + tanh u) in real arithmetic, without the cancellation of 1 + tanh u at
negative u, with an ieee division.

products: compiled, the dot takes the bf16 tiles as they load (a bf16 mma with an fp32 accumulator, stock's own
fused_moe_kernel path). triton's cpu interpreter multiplies bf16 dot operands as their raw 16-bit integers, so under
the interpreter the same tiles are widened to fp32 and multiplied at tf32, where a bf16 value enters unchanged: in
both paths every product is exact and every sum fp32. the switch is _S5_INTERPRETED, read once from TRITON_INTERPRET at
import; a process without TRITON_INTERPRET (the gpu, harness.py's sm_90 compile check) builds the bf16 path.
"""

import os

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "s5-nosort-swapab"
BUILDS_ON = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): per-expert weight tile stream, "
    "bf16 dot with an fp32 accumulator, the routed weight applied to the second gemm's fp32 accumulator before the bf16 "
    "store, and its SWAP_AB orientation (weight rows as the mma's m side)",
    "vLLM v0.32.0 gelu_tanh_and_mul (csrc/activation_kernels.cu): the gelu of the gate rounded to bf16, times up, "
    "rounded to bf16; moe_sum (csrc/moe): the top-k slots of each token summed in fp32",
    "kernel swarm pass 2, s4_swapab (S4): the bf16 mma compiled and the tf32-widened dot under the interpreter "
    "(TRITON_INTERPRET switch), the stacked [gate; up] weight tile split in the epilogue, full-row w2 tiles with the "
    "whole reduction in one step",
    "kernel swarm pass 2, s7_fma_gemv (S7): the loop chosen on the device by the expert's route count",
    "kernel swarm pass 1, s5_nosort_stream (S5): the expert-indexed grid with the in-program route scan, the rne-on-bits "
    "rounding and the gelu form",
    "Triton tl.range(num_stages=...): a software-pipeline depth per loop",
]

# CONFIGS[0] is the first one timed. bh: gate rows (and as many up rows) per launch-1 program, so 2 * bh is the mma's
# m side; bk: launch-1 k step; s1: launch-1 pipeline depth for up to bm_s routes; s1l: depth of the bm_l-wide pass;
# bo: w2 rows per launch-2 step; na + nb: the launch-2 reduction width, two powers of two covering n (256 + 128 cover
# n = 352); tiles2: launch-2 steps per program; s2: launch-2 pipeline depth; bm_s / bm_l: route columns per tile;
# bc: slot-sum width
CONFIGS: list[dict] = [
    {"bh": 32, "bk": 128, "s1": 5, "s1l": 3, "warps1": 4,
     "bo": 32, "na": 256, "nb": 128, "tiles2": 8, "s2": 5, "warps2": 4, "bm_s": 16, "bm_l": 64, "bc": 512},
    {"bh": 32, "bk": 64, "s1": 6, "s1l": 3, "warps1": 4,
     "bo": 32, "na": 256, "nb": 128, "tiles2": 8, "s2": 5, "warps2": 4, "bm_s": 16, "bm_l": 64, "bc": 512},
    {"bh": 32, "bk": 128, "s1": 5, "s1l": 3, "warps1": 4,
     "bo": 64, "na": 256, "nb": 128, "tiles2": 4, "s2": 2, "warps2": 4, "bm_s": 16, "bm_l": 64, "bc": 512},
    {"bh": 32, "bk": 128, "s1": 4, "s1l": 2, "warps1": 4,
     "bo": 32, "na": 256, "nb": 128, "tiles2": 4, "s2": 4, "warps2": 4, "bm_s": 16, "bm_l": 64, "bc": 512},
    {"bh": 32, "bk": 64, "s1": 8, "s1l": 4, "warps1": 4,
     "bo": 16, "na": 256, "nb": 128, "tiles2": 16, "s2": 6, "warps2": 4, "bm_s": 16, "bm_l": 64, "bc": 512},
    {"bh": 32, "bk": 128, "s1": 5, "s1l": 3, "warps1": 4,
     "bo": 32, "na": 256, "nb": 128, "tiles2": 8, "s2": 5, "warps2": 4, "bm_s": 16, "bm_l": 16, "bc": 512},
]  # fmt: skip

# sqrt(2 / pi) (stock: M_SQRT2 * M_2_SQRTPI * 0.5f) and the cubic coefficient
GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
# tokens per scan step: one step covers every decode batch sent here (m <= 64)
TOKEN_BLOCK = 64
MAX_TOKENS = 64
# true only under triton's cpu interpreter, whose dot reads bf16 operands as raw integers
_S5_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))


@triton.jit
def _s5_rne(v):
    """fp32 to the nearest bf16, ties to even, kept in fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _s5_mma(a, b, acc):
    """acc + a @ b for bf16 tiles a and b: exact products, fp32 sums."""
    if _S5_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _s5_routes(ids_ptr, rows, top_k, expert, r0, BM: tl.constexpr, TB: tl.constexpr, TOPK: tl.constexpr):
    """this expert's routes of rank r0 .. r0 + BM - 1 in token order: token and slot per route column, which columns hold
    a route, and the expert's route count. a row's top-k ids are distinct, so a token routes here at most once."""
    want = r0 + tl.arange(0, BM)
    slots = tl.arange(0, TOPK)
    token = tl.zeros([BM], dtype=tl.int32)
    slot = tl.zeros([BM], dtype=tl.int32)
    found = tl.zeros([BM], dtype=tl.int32)
    total = expert * 0
    for t0 in range(0, rows, TB):
        offs_t = t0 + tl.arange(0, TB)
        ok = (offs_t[:, None] < rows) & (slots[None, :] < top_k)
        ids = tl.load(ids_ptr + offs_t[:, None] * top_k + slots[None, :], mask=ok, other=-1)
        eq = (ids == expert).to(tl.int32)
        hit = tl.sum(eq, axis=1)
        hit_slot = tl.sum(eq * slots[None, :], axis=1)
        rank = tl.cumsum(hit, axis=0) - 1 + total
        pick = (hit[None, :] > 0) & (rank[None, :] == want[:, None])
        token += tl.sum(tl.where(pick, offs_t[None, :], 0), axis=1)
        slot += tl.sum(tl.where(pick, hit_slot[None, :], 0), axis=1)
        found += tl.sum(pick.to(tl.int32), axis=1)
        total += tl.sum(hit, axis=0)
    return token, slot, found > 0, total


@triton.jit
def _s5_gate_up_tile(x_ptr, w_ptrs, r_ok, act_ptr, token, slot, live, t, top_k, N, K, stride_xm, stride_am,
                     BETA: tl.constexpr, KAPPA: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr,
                     STAGES: tl.constexpr, EVEN_K: tl.constexpr):  # fmt: skip
    """the [2 BH, BM] gate/up sums of one route tile over the whole of k, then stock's roundings and the activation."""
    offs_k = tl.arange(0, BK)
    x_ptrs = x_ptr + token[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
    acc = tl.zeros([2 * BH, BM], dtype=tl.float32)
    for k0 in tl.range(0, K, BK, num_stages=STAGES):
        if EVEN_K:
            w = tl.load(w_ptrs + k0, mask=r_ok[:, None], other=0.0)
            xt = tl.load(x_ptrs + k0, mask=live[None, :], other=0.0)
        else:
            k_ok = offs_k < K - k0
            w = tl.load(w_ptrs + k0, mask=r_ok[:, None] & k_ok[None, :], other=0.0)
            xt = tl.load(x_ptrs + k0, mask=k_ok[:, None] & live[None, :], other=0.0)
        acc = _s5_mma(w, xt, acc)
    gate, up = tl.split(tl.permute(tl.reshape(acc, [2, BH, BM]), (1, 2, 0)))
    gate = _s5_rne(gate)
    up = _s5_rne(up)
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    gelu = _s5_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
    act = _s5_rne(gelu * up).to(tl.bfloat16)
    offs_c = t * BH + tl.arange(0, BH)
    flat = token * top_k + slot
    act_ptrs = act_ptr + flat[None, :].to(tl.int64) * stride_am + offs_c[:, None]
    tl.store(act_ptrs, act, mask=(offs_c[:, None] < N) & live[None, :])


@triton.jit
def _s5_gate_up_kernel(x_ptr, w13_ptr, ids_ptr, act_ptr, rows, top_k, N, K, stride_xm, stride_we, stride_wn, stride_am,
                       BETA: tl.constexpr, KAPPA: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr,
                       BM_S: tl.constexpr, BM_L: tl.constexpr, S_SMALL: tl.constexpr, S_LARGE: tl.constexpr,
                       TB: tl.constexpr, TOPK: tl.constexpr, EVEN_K: tl.constexpr):  # fmt: skip
    t = tl.program_id(0)
    expert = tl.program_id(1)
    token, slot, live, count = _s5_routes(ids_ptr, rows, top_k, expert, 0, BM_S, TB, TOPK)
    # stacked weight rows: [0, BH) are gate rows t*BH + i, [BH, 2BH) the matching up rows N + t*BH + i
    offs_r = tl.arange(0, 2 * BH)
    col = t * BH + (offs_r % BH)
    row = tl.where(offs_r < BH, col, col + N)
    r_ok = col < N
    offs_k = tl.arange(0, BK)
    # the expert's base in int64; offsets inside one expert (< 2n * k, asserted on the host) stay int32
    w_ptrs = (w13_ptr + expert.to(tl.int64) * stride_we) + (row[:, None] * stride_wn + offs_k[None, :])
    # an idle expert runs neither branch: the program ends after the scan
    if count > 0:
        if count <= BM_S:
            _s5_gate_up_tile(x_ptr, w_ptrs, r_ok, act_ptr, token, slot, live, t, top_k, N, K, stride_xm, stride_am,
                             BETA, KAPPA, BH, BK, BM_S, S_SMALL, EVEN_K)  # fmt: skip
        else:
            for r0 in range(0, count, BM_L):
                token_l, slot_l, live_l, unused = _s5_routes(ids_ptr, rows, top_k, expert, r0, BM_L, TB, TOPK)
                _s5_gate_up_tile(x_ptr, w_ptrs, r_ok, act_ptr, token_l, slot_l, live_l, t, top_k, N, K, stride_xm,
                                 stride_am, BETA, KAPPA, BH, BK, BM_L, S_LARGE, EVEN_K)  # fmt: skip


@triton.jit
def _s5_down_kernel(act_ptr, w2_ptr, ids_ptr, weights_ptr, y_ptr, rows, top_k, N, K, stride_am, stride_we, stride_wk,
                    stride_ym, stride_tm, BO: tl.constexpr, NA: tl.constexpr, NB: tl.constexpr, TILES: tl.constexpr,
                    BM: tl.constexpr, STAGES: tl.constexpr, TB: tl.constexpr, TOPK: tl.constexpr):  # fmt: skip
    g = tl.program_id(0)
    expert = tl.program_id(1)
    token, slot, live, count = _s5_routes(ids_ptr, rows, top_k, expert, 0, BM, TB, TOPK)
    offs_a = tl.arange(0, NA)
    offs_h = NA + tl.arange(0, NB)
    a_ok = offs_a < N
    h_ok = offs_h < N
    offs_b = tl.arange(0, BO)
    w_base = w2_ptr + expert.to(tl.int64) * stride_we
    o_first = g * (TILES * BO)
    # an idle expert runs no iteration: the program ends after the scan
    for r0 in range(0, count, BM):
        if r0 > 0:
            token, slot, live, unused = _s5_routes(ids_ptr, rows, top_k, expert, r0, BM, TB, TOPK)
        flat = token * top_k + slot
        routed = tl.load(weights_ptr + token.to(tl.int64) * stride_tm + slot, mask=live, other=0.0)
        a_rows = act_ptr + flat[None, :].to(tl.int64) * stride_am
        # the route tile's activation columns over the whole reduction, loaded once
        at_lo = tl.load(a_rows + offs_a[:, None], mask=a_ok[:, None] & live[None, :], other=0.0)
        at_hi = tl.load(a_rows + offs_h[:, None], mask=h_ok[:, None] & live[None, :], other=0.0)
        y_cols = y_ptr + flat[None, :].to(tl.int64) * stride_ym
        # one step: BO whole rows of w2[expert], one contiguous run, against every activation column at once
        for tile in tl.range(0, TILES, num_stages=STAGES):
            offs_o = o_first + tile * BO + offs_b
            o_ok = offs_o < K
            w_rows = w_base + offs_o[:, None] * stride_wk
            w_lo = tl.load(w_rows + offs_a[None, :], mask=o_ok[:, None] & a_ok[None, :], other=0.0)
            w_hi = tl.load(w_rows + offs_h[None, :], mask=o_ok[:, None] & h_ok[None, :], other=0.0)
            acc = _s5_mma(w_lo, at_lo, tl.zeros([BO, BM], dtype=tl.float32))
            acc = _s5_mma(w_hi, at_hi, acc)
            y = _s5_rne(acc * routed[None, :]).to(tl.bfloat16)
            tl.store(y_cols + offs_o[:, None], y, mask=o_ok[:, None] & live[None, :])


@triton.jit
def _s5_slot_sum_kernel(y_ptr, out_ptr, top_k, K, stride_ym, stride_om, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < K
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    row = token.to(tl.int64) * top_k
    for slot in range(0, top_k):
        acc += tl.load(y_ptr + (row + slot) * stride_ym + offs, mask=ok, other=0.0).to(tl.float32)
    tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, _s5_rne(acc).to(tl.bfloat16), mask=ok)


def run(inputs: dict, state, bh: int = 32, bk: int = 128, s1: int = 4, s1l: int = 2, warps1: int = 4, bo: int = 32,
        na: int = 256, nb: int = 128, tiles2: int = 8, s2: int = 4, warps2: int = 4, bm_s: int = 16, bm_l: int = 64,
        bc: int = 512) -> torch.Tensor:  # fmt: skip
    x = inputs["x"]
    if x.stride(1) != 1:
        x = x.contiguous()
    w13, w2 = inputs["w13"], inputs["w2"]
    ids = inputs["topk_ids"].contiguous()
    weights = inputs["topk_weights"].contiguous()
    rows, k = x.shape
    experts, n = w13.shape[0], w2.shape[2]
    top_k = ids.shape[1]
    assert rows <= MAX_TOKENS, "decode batches above 64 tokens stay on stock"
    assert w13.stride(2) == 1 and w2.stride(2) == 1, "the weights' last dimension is contiguous"
    assert n <= na + nb, "launch 2 takes the whole intermediate width in one step: na + nb must cover n"
    assert w13.stride(1) * 2 * n < 2**31 and w2.stride(1) * k < 2**31, "offsets inside one expert fit int32"
    topk_block = triton.next_power_of_2(top_k)
    n_slots = rows * top_k
    act = torch.empty(n_slots, n, dtype=torch.bfloat16, device=x.device)
    y = torch.empty(n_slots, k, dtype=torch.bfloat16, device=x.device)
    out = torch.empty(rows, k, dtype=torch.bfloat16, device=x.device)
    _s5_gate_up_kernel[(triton.cdiv(n, bh), experts)](
        x, w13, ids, act, rows, top_k, n, k, x.stride(0), w13.stride(0), w13.stride(1), act.stride(0),
        BETA=GELU_BETA, KAPPA=GELU_KAPPA, BH=bh, BK=bk, BM_S=bm_s, BM_L=bm_l, S_SMALL=s1, S_LARGE=s1l,
        TB=TOKEN_BLOCK, TOPK=topk_block, EVEN_K=k % bk == 0, num_warps=warps1, num_stages=s1,
    )  # fmt: skip
    _s5_down_kernel[(triton.cdiv(k, bo * tiles2), experts)](
        act, w2, ids, weights, y, rows, top_k, n, k, act.stride(0), w2.stride(0), w2.stride(1), y.stride(0),
        weights.stride(0), BO=bo, NA=na, NB=nb, TILES=tiles2, BM=bm_s, STAGES=s2, TB=TOKEN_BLOCK, TOPK=topk_block,
        num_warps=warps2, num_stages=s2,
    )  # fmt: skip
    _s5_slot_sum_kernel[(rows, triton.cdiv(k, bc))](y, out, top_k, k, y.stride(0), out.stride(0), BLOCK=bc, num_warps=4)
    return out
