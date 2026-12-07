"""moe_decode with the top-k combine folded into an output-stationary down gemm run at a thousand programs: the expert
list split into G interleaved groups, fixed-order fp32 partials, bf16 operands and descriptor-fed gate/up tiles.

seam: S5+S4+S6+S1. the gate/up launch is g1_tmabf16's (S6 descriptor boxes, S4 bf16 swap-ab, S5 per-expert route scan)
and also writes the work-item table; the down launch is g1_ostat's output-stationary combine (pass 1, 176 programs)
rebuilt at s5's program counts, the echo of the confirmed vocab kernels (many short programs, fixed-order partials, the
combine inside the consumer launch).

launches, every grid fixed by the shapes (never by the routing):
1. gate/up, grid (expert, gate tile of BH columns), as in g1_tmabf16: bf16 act[token * top_k + slot, n]. the program of
   gate tile 0 of each hit expert also writes the expert's work items: its routes in token order in blocks of TB
   (moe_align_block_size's padded blocks), stored from the item index the lower experts' blocks end at; expert 0's
   program stores the item count.
2. down, grid (output tile of BO hidden rows, group g of G): the program owns out[:, rows] for every token in an fp32
   [BO, 64] accumulator and walks the items g, g + G, g + 2G, ... in one flattened (item, n step) loop. each step
   loads BO whole-row segments of w2[expert] ([BO, BR], contiguous rows) and the item's [BR, TB] act columns, one bf16
   mma. on an item's last step the fp32 sum takes the routed weight, is rounded to bf16 per (token, slot) (stock's
   gemm2 store), and is added into the token accumulator by a [BO, TB] x [TB, 64] ieee dot with a 0/1 token-selection
   matrix: each output gets exactly one nonzero product, so it is one exact fp32 addition. after the loop the program
   stores its fp32 partial part[g, token, rows].
3. combine: out = the G partials added in group order in fp32, rounded to bf16 once.

no y buffer of [pairs, k], no slot-sum launch; the partials are G x m x k fp32 (2 mb at m = 30, G = 6).

order of the fp32 sum per output: a token's slots are added in expert order within a group, then the groups in order.
these are the same bf16 terms stock's moe_sum adds in slot order, added in another fixed order, so the precision is
stock's (g1_ostat measured vs_stock_max_rel below stock's own error with expert order). products: compiled, bf16 mma
with fp32 accumulators (stock's product); under the interpreter the tiles are widened to fp32 at tf32, where a bf16
value enters unchanged (_G1G_INTERPRETED, read from TRITON_INTERPRET at import, as s4_swapab does). roundings and the
gelu as g1_tmabf16: rne on the fp32 bits at stock's four points, gelu = g / (1 + exp(-2u)) with an ieee division.
"""

import os

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "g1-ostat-grouped"
BUILDS_ON = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): bf16 operands, fp32 "
    "accumulator, the routed weight applied to the second gemm's fp32 accumulator before the bf16 store, SWAP_AB, the "
    "USE_TD per-expert descriptor and the rule that drops descriptors when K is not a multiple of BLOCK_SIZE_K",
    "vLLM v0.32.0 moe_align_block_size (csrc/moe/moe_align_sum_kernels.cu): each expert's routes in padded blocks laid "
    "out by an exclusive prefix sum of the per-expert block counts",
    "vLLM v0.32.0 gelu_tanh_and_mul (csrc/activation_kernels.cu) and moe_sum (csrc/moe): the activation's roundings and "
    "the fp32 slot sum",
    "vLLM v0.32.0 vllm/triton_utils/allocation.py set_triton_allocator: the scratch allocator a device-side descriptor "
    "needs",
    "kernel swarm pass 1, candidates/g1_ostat.py (G1): the output-stationary down gemm with the top-k combine folded in "
    "through a 0/1 token-selection dot, and the work items written by gate tile 0 of each expert",
    "kernel swarm pass 2, candidates/s6_tma_onebox.py (S6): w13 described as [E, 2, N, K] so one box carries the gate "
    "and up rows; candidates/s4_swapab.py (S4): bf16 dot operands with a widened path only under the interpreter, and "
    "the padded-block bound min(P, cdiv(P, BM) + min(E, P))",
    "kernel swarm pass 1, candidates/s5_nosort_stream.py (S5): the per-expert route scan and the flattened loop that "
    "stores on a tile's last reduction step",
    "kernel swarm pass 1, candidates/s4_hostlean.py and s7_redundant.py (vocab_pass): many short programs writing "
    "fixed-order partials",
]

# CONFIGS[0] is the first timed. gate/up as g1_tmabf16 (tb, bh, bk1, warps1, stages1). bo: hidden rows per down
# program; groups: interleaved item groups (down grid = cdiv(k, bo) x groups); br: down reduction step over n; bc:
# combine width. down programs at k = 2816: config 0 176 x 6 = 1056, config 1 88 x 12 = 1056, config 2 176 x 8 = 1408
CONFIGS: list[dict] = [
    {"tb": 16, "bh": 32, "bk1": 64, "warps1": 4, "stages1": 5,
     "bo": 16, "groups": 6, "br": 128, "warps2": 4, "stages2": 6, "bc": 512},
    {"tb": 16, "bh": 32, "bk1": 64, "warps1": 4, "stages1": 5,
     "bo": 32, "groups": 12, "br": 128, "warps2": 4, "stages2": 5, "bc": 512},
    {"tb": 16, "bh": 32, "bk1": 64, "warps1": 4, "stages1": 5,
     "bo": 16, "groups": 8, "br": 64, "warps2": 4, "stages2": 8, "bc": 512},
]  # fmt: skip

# sqrt(2 / pi), the constant stock writes as M_SQRT2 * M_2_SQRTPI * 0.5f, and the cubic coefficient
GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
# tokens one scan step and one accumulator cover, and flat (token, slot) ids one load covers: every decode batch sent
# here (m <= 64, top-8)
TOKENS = 64
PAIRS = 512
# experts one item-table count covers, in chunks of EXPERT_CHUNK; fixed so one specialization serves every e <= 128
EXPERT_BINS = 128
EXPERT_CHUNK = 32
# true only under triton's cpu interpreter, whose dot reads bf16 operands as raw integers
_G1G_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))


def _g1g_alloc(size: int, alignment: int, stream):
    """scratch for the device-side descriptors, allocated per launch through torch so a cuda graph capture takes it from
    the graph's pool."""
    return torch.empty(size, device="cuda", dtype=torch.int8)


@triton.jit
def _g1g_rne(v):
    """fp32 to the nearest bf16, ties to even, returned as fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _g1g_mma(a, b, acc):
    """acc + a @ b for bf16 tiles a and b: exact products, fp32 sums."""
    if _G1G_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _g1g_routes(ids_ptr, rows, top_k, expert, r0, TB: tl.constexpr, SCAN: tl.constexpr, TOPK: tl.constexpr):
    """this expert's routes of rank r0 .. r0 + TB - 1 in token order: token and slot per column, which columns hold a
    route, and the expert's route count. a row's top-k ids are distinct, so a token routes here at most once."""
    want = r0 + tl.arange(0, TB)
    slots = tl.arange(0, TOPK)
    token = tl.zeros([TB], dtype=tl.int32)
    slot = tl.zeros([TB], dtype=tl.int32)
    found = tl.zeros([TB], dtype=tl.int32)
    total = expert * 0
    for t0 in range(0, rows, SCAN):
        offs_t = t0 + tl.arange(0, SCAN)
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
def _g1g_route_tile(ids_ptr, rows, top_k, expert, r0, TB: tl.constexpr, SCAN: tl.constexpr, TOPK: tl.constexpr):
    token, slot, live, total = _g1g_routes(ids_ptr, rows, top_k, expert, r0, TB, SCAN, TOPK)
    return token, slot, live


@triton.jit
def _g1g_gate_up_kernel(x_ptr, w13_ptr, ids_ptr, act_ptr, item_exp_ptr, item_pair_ptr, meta_ptr, rows, top_k, E, N, K,
                        stride_xm, stride_we, stride_wn, BETA: tl.constexpr, KAPPA: tl.constexpr, BH: tl.constexpr,
                        BK: tl.constexpr, TB: tl.constexpr, SCAN: tl.constexpr, TOPK: tl.constexpr, PP: tl.constexpr,
                        EB: tl.constexpr, ECH: tl.constexpr, USE_TD: tl.constexpr):  # fmt: skip
    expert = tl.program_id(0)
    pid_n = tl.program_id(1)
    n0 = pid_n * BH
    half_stride = N.to(tl.int64) * stride_wn
    if USE_TD:
        # w13 as [expert, half, row, k]; rows past N in either half are out of bounds: zero-filled, never fetched
        w_desc = tl.make_tensor_descriptor(w13_ptr, shape=[E, 2, N, K], strides=[stride_we, half_stride, stride_wn, 1],
                                           block_shape=[1, 2, BH, BK])  # fmt: skip
    token, slot, live, count = _g1g_routes(ids_ptr, rows, top_k, expert, 0, TB, SCAN, TOPK)
    offs_s = tl.arange(0, 2 * BH)
    half = offs_s // BH
    offs_n = n0 + offs_s - half * BH
    n_ok = offs_n < N
    offs_k = tl.arange(0, BK)
    w_rows = (w13_ptr + expert.to(tl.int64) * stride_we + half[:, None].to(tl.int64) * half_stride
              + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :])  # fmt: skip
    offs_c = n0 + tl.arange(0, BH)
    c_ok = offs_c < N
    for r0 in range(0, count, TB):
        if r0 > 0:
            token, slot, live = _g1g_route_tile(ids_ptr, rows, top_k, expert, r0, TB, SCAN, TOPK)
        x_cols = x_ptr + token[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
        acc = tl.zeros([2 * BH, TB], dtype=tl.float32)
        for k0 in range(0, K, BK):
            if USE_TD:
                xt = tl.load(x_cols + k0, mask=live[None, :], other=0.0)
                w = tl.reshape(w_desc.load([expert, 0, n0, k0]), [2 * BH, BK])
            else:
                k_ok = offs_k < K - k0
                xt = tl.load(x_cols + k0, mask=k_ok[:, None] & live[None, :], other=0.0)
                w = tl.load(w_rows + k0, mask=n_ok[:, None] & k_ok[None, :], other=0.0)
            acc = _g1g_mma(w, xt, acc)
        gate, up = tl.split(tl.permute(tl.reshape(acc, [2, BH, TB]), (1, 2, 0)))
        gate = _g1g_rne(gate)
        up = _g1g_rne(up)
        inner = BETA * (gate + KAPPA * (gate * gate * gate))
        gelu = _g1g_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
        act = _g1g_rne(gelu * up).to(tl.bfloat16)
        flat = token * top_k + slot
        act_ptrs = act_ptr + flat[None, :].to(tl.int64) * N + offs_c[:, None]
        tl.store(act_ptrs, act, mask=c_ok[:, None] & live[None, :])
    # gate tile 0 of each hit expert writes its work items after its gemm, so the table costs the weight stream
    # nothing; expert 0's program also writes the item count
    if pid_n == 0:
        if (count > 0) | (expert == 0):
            offs_p = tl.arange(0, PP)
            flat_ids = tl.load(ids_ptr + offs_p, mask=offs_p < rows * top_k, other=-1)
            base = expert * 0
            total = expert * 0
            for e0 in range(0, EB, ECH):
                offs_e = e0 + tl.arange(0, ECH)
                cnt = tl.sum((flat_ids[None, :] == offs_e[:, None]).to(tl.int32), axis=1)
                blocks = (cnt + (TB - 1)) // TB
                base += tl.sum(tl.where(offs_e < expert, blocks, 0), axis=0)
                total += tl.sum(blocks, axis=0)
            if expert == 0:
                tl.store(meta_ptr, total)
            for r0 in range(0, count, TB):
                tok_r, slot_r, live_r = _g1g_route_tile(ids_ptr, rows, top_k, expert, r0, TB, SCAN, TOPK)
                item = base + r0 // TB
                tl.store(item_exp_ptr + item, expert)
                tl.store(item_pair_ptr + item * TB + tl.arange(0, TB), tl.where(live_r, tok_r * top_k + slot_r, -1))


@triton.jit
def _g1g_down_kernel(act_ptr, w2_ptr, weights_ptr, part_ptr, item_exp_ptr, item_pair_ptr, meta_ptr, rows, top_k, N, K,
                     G, stride_we, stride_wk, BO: tl.constexpr, BR: tl.constexpr, TB: tl.constexpr,
                     TOK: tl.constexpr):  # fmt: skip
    t = tl.program_id(0)
    g = tl.program_id(1)
    offs_o = t * BO + tl.arange(0, BO)
    o_ok = offs_o < K
    offs_r = tl.arange(0, BR)
    offs_j = tl.arange(0, TB)
    tok_ids = tl.arange(0, TOK)
    n_items = tl.load(meta_ptr)
    # items g, g + G, ... below n_items; never negative since g < G
    mine = (n_items - g + G - 1) // G
    steps = tl.cdiv(N, BR)
    w_rows = w2_ptr + offs_o[:, None].to(tl.int64) * stride_wk + offs_r[None, :]
    out_acc = tl.zeros([BO, TOK], dtype=tl.float32)
    acc = tl.zeros([BO, TB], dtype=tl.float32)
    # (item, reduction step) flattened: an item's last step folds it into the token accumulator
    for it in range(0, mine * steps):
        q = it // steps
        n0 = (it - q * steps) * BR
        item = g + q * G
        expert = tl.load(item_exp_ptr + item)
        pair = tl.load(item_pair_ptr + item * TB + offs_j)
        live = pair >= 0
        safe = tl.where(live, pair, 0)
        r_ok = offs_r < N - n0
        at = tl.load(act_ptr + safe[None, :].to(tl.int64) * N + n0 + offs_r[:, None], mask=r_ok[:, None] & live[None, :],
                     other=0.0)  # fmt: skip
        wt = tl.load(w_rows + expert.to(tl.int64) * stride_we + n0, mask=o_ok[:, None] & r_ok[None, :], other=0.0)
        acc = _g1g_mma(wt, at, acc)
        if n0 + BR >= N:
            routed = tl.load(weights_ptr + safe, mask=live, other=0.0)
            y = tl.where(live[None, :], _g1g_rne(acc * routed[None, :]), 0.0)
            token = safe // top_k
            sel = ((token[:, None] == tok_ids[None, :]) & live[:, None]).to(tl.float32)
            out_acc = tl.dot(y, sel, out_acc, input_precision="ieee")
            acc = tl.zeros([BO, TB], dtype=tl.float32)
    part = part_ptr + (g * rows + tok_ids[None, :]).to(tl.int64) * K + offs_o[:, None]
    tl.store(part, out_acc, mask=o_ok[:, None] & (tok_ids[None, :] < rows))


@triton.jit
def _g1g_combine_kernel(part_ptr, out_ptr, rows, K, G, stride_om, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < K
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for g in range(0, G):
        acc += tl.load(part_ptr + (g * rows + token).to(tl.int64) * K + offs, mask=ok, other=0.0)
    tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, _g1g_rne(acc).to(tl.bfloat16), mask=ok)


def _g1g_descriptor_ok(weight: torch.Tensor, row_elems: int, reduction: int, box: int) -> bool:
    """a descriptor is exact here: contiguous, 16-byte aligned base and rows, a whole number of reduction boxes."""
    return (weight.is_contiguous() and weight.data_ptr() % 16 == 0 and row_elems % 8 == 0
            and reduction % box == 0)  # fmt: skip


def run(inputs: dict, state, tb: int = 16, bh: int = 32, bk1: int = 64, warps1: int = 4, stages1: int = 5,
        bo: int = 16, groups: int = 6, br: int = 128, warps2: int = 4, stages2: int = 6,
        bc: int = 512) -> torch.Tensor:  # fmt: skip
    x = inputs["x"]
    if x.stride(1) != 1:
        x = x.contiguous()
    w13, w2 = inputs["w13"], inputs["w2"]
    ids = inputs["topk_ids"].contiguous()
    weights = inputs["topk_weights"].contiguous().view(-1)
    rows, k = x.shape
    experts, n = w13.shape[0], w2.shape[2]
    top_k = ids.shape[1]
    pairs = rows * top_k
    assert rows <= TOKENS and pairs <= PAIRS and experts <= EXPERT_BINS, "decode batches above 64 stay on stock"
    assert w13.stride(2) == 1 and w2.stride(2) == 1, "the weights' last dimension is contiguous"
    td1 = _g1g_descriptor_ok(w13, k, k, bk1)
    if x.is_cuda and td1:
        triton.set_allocator(_g1g_alloc)
    topk_block = triton.next_power_of_2(top_k)
    # items: sum over experts of cdiv(count, tb) < pairs / tb + experts hit, and never more than the pairs
    max_items = min(pairs, triton.cdiv(pairs, tb) + min(experts, pairs))
    device = x.device
    act = torch.empty(pairs, n, dtype=torch.bfloat16, device=device)
    item_exp = torch.empty(max_items, dtype=torch.int32, device=device)
    item_pair = torch.empty(max_items * tb, dtype=torch.int32, device=device)
    meta = torch.empty(1, dtype=torch.int32, device=device)
    part = torch.empty(groups, rows, k, dtype=torch.float32, device=device)
    out = torch.empty(rows, k, dtype=torch.bfloat16, device=device)
    _g1g_gate_up_kernel[(experts, triton.cdiv(n, bh))](
        x, w13, ids, act, item_exp, item_pair, meta, rows, top_k, experts, n, k, x.stride(0), w13.stride(0),
        w13.stride(1), BETA=GELU_BETA, KAPPA=GELU_KAPPA, BH=bh, BK=bk1, TB=tb, SCAN=TOKENS, TOPK=topk_block, PP=PAIRS,
        EB=EXPERT_BINS, ECH=EXPERT_CHUNK, USE_TD=td1, num_warps=warps1, num_stages=stages1,
    )  # fmt: skip
    _g1g_down_kernel[(triton.cdiv(k, bo), groups)](
        act, w2, weights, part, item_exp, item_pair, meta, rows, top_k, n, k, groups, w2.stride(0), w2.stride(1),
        BO=bo, BR=br, TB=tb, TOK=TOKENS, num_warps=warps2, num_stages=stages2,
    )  # fmt: skip
    _g1g_combine_kernel[(rows, triton.cdiv(k, bc))](part, out, rows, k, groups, out.stride(0), BLOCK=bc, num_warps=4)
    return out
