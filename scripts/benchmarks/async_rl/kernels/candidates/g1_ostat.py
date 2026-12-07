"""moe_decode in two launches: a no-sort gate/up gemm with the activation in its epilogue, then an output-stationary
down gemm that also does the top-k combine, so no slot buffer and no moe_sum launch.

launch 1, grid (expert, gate tile of BN1 intermediate columns). each program scans the flat (token, slot) pair ids
p = m * top_k + j, compacts its expert's pairs in pair order into a TB1-wide tile (a token routes to an expert at
most once, so pair order is token order), and runs the gate and up products with the weight rows as the mma's wide
side (swap-ab): [BN1, BK] weight tiles against [BK, TB1] gathered token columns, fp32 accumulators over the full
hidden width. the epilogue applies stock's roundings and the activation and stores the bf16 activation row of each
pair. an idle expert's programs run no gemm iteration. program (expert, 0) also writes the expert's work items for
launch 2: the experts' pair lists cut into TB2-wide blocks, laid out in expert order (the expert's first block sits
after every block of the lower experts, a prefix it counts itself from topk_ids), with -1 in the unused slots of the
last block.

launch 2, grid (output tile of BO hidden columns,). every program walks every work item in item order, so all
programs do the same amount of work whatever the routing. per item it streams the item expert's [BO, N] slice of w2
in BN2-wide chunks against the item's [N, TB2] activation columns (one flattened (item, chunk) loop, so the next
item's weight loads are issued while this item's math runs). on the item's last chunk the fp32 sum takes the routed
weight and is rounded to bf16 per pair (stock's second-gemm store), then added into the program's [BO, 64-token]
fp32 output accumulator through a dot with a 0/1 token-selection matrix at ieee precision: each output takes exactly
one nonzero product, so the scatter is one exact fp32 addition. the accumulator holds every token's sum for the
program's columns; it is rounded to bf16 once at the end. every token's slot contributions are added in item order
(expert order), a fixed order, so two runs agree bit for bit and no atomics are used.

roundings follow stock (fused_moe_kernel, gelu_tanh_and_mul, moe_sum): gemm1 accumulates in fp32 and rounds gate and up
to bf16; gelu (tanh form) of the bf16 gate is rounded to bf16, multiplied by up in fp32 and rounded to bf16; gemm2
accumulates in fp32, multiplies by the routed weight and rounds each (token, slot) row to bf16; the slots are summed in
fp32 and rounded to bf16 once. the slot sum runs in expert order where moe_sum runs in slot order: both are fp32 sums
of the same bf16 values.

products: tl.dot takes bf16 tiles widened to fp32 at input_precision "tf32"; tf32 keeps 10 mantissa bits, a bf16 value
has 7, so operands enter the mma unchanged and every product is exact; sums are fp32. triton's cpu interpreter
multiplies bf16 dot operands as raw 16-bit integers, so only widened operands can be checked on cpu. every bf16
rounding is round-to-nearest-even written on the fp32 bits (the interpreter's own fp32 -> bf16 cast truncates); a
store of a rounded value then casts exactly. gelu is g / (1 + exp(-2u)), u = sqrt(2/pi) (g + 0.044715 g^3), which is
0.5 g (1 + tanh(u)) in real arithmetic without the cancellation of 1 + tanh(u) at negative u.
"""

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "g1-ostat"
BUILDS_ON = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): expert-indexed weight tiles, "
    "fp32 accumulation, the routed weight applied to the second gemm's fp32 accumulator before the bf16 store, the "
    "swap-ab orientation (weight rows as the mma's wide side) for decode-sized token tiles",
    "vLLM v0.32.0 gelu_tanh_and_mul (csrc/activation_kernels.cu): gelu of the gate rounded to bf16, times up, rounded "
    "to bf16; moe_sum (csrc/moe): the top-k slots of each token summed in fp32",
    "Triton tutorial 09-persistent-matmul: one flattened (tile, k-step) loop that finishes a tile on its last k-step",
]

# CONFIGS[0] is timed in pass 1. bn1: gate (and as many up) rows per launch-1 program; bk1: launch-1 k step; tb1: token
# columns per launch-1 tile; bo2: hidden columns per launch-2 program (16 gives 176 programs at k = 2816); bn2:
# launch-2 reduction chunk over the intermediate width (128 leaves 9% of the lanes masked at n = 352, 512 takes an
# item in one chunk); tb2: pairs per work item
CONFIGS: list[dict] = [
    {"bn1": 32, "bk1": 128, "tb1": 16, "warps1": 4, "stages1": 4,
     "bo2": 16, "bn2": 128, "tb2": 16, "warps2": 4, "stages2": 8},
    {"bn1": 32, "bk1": 128, "tb1": 16, "warps1": 4, "stages1": 4,
     "bo2": 16, "bn2": 512, "tb2": 16, "warps2": 4, "stages2": 3},
    {"bn1": 64, "bk1": 64, "tb1": 16, "warps1": 4, "stages1": 4,
     "bo2": 16, "bn2": 64, "tb2": 16, "warps2": 4, "stages2": 8},
    {"bn1": 32, "bk1": 256, "tb1": 16, "warps1": 8, "stages1": 3,
     "bo2": 16, "bn2": 256, "tb2": 16, "warps2": 4, "stages2": 4},
    {"bn1": 32, "bk1": 64, "tb1": 16, "warps1": 4, "stages1": 6,
     "bo2": 16, "bn2": 128, "tb2": 16, "warps2": 8, "stages2": 6},
]  # fmt: skip

# sqrt(2 / pi) (stock: M_SQRT2 * M_2_SQRTPI * 0.5f) and the cubic coefficient
GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
# token columns of launch 2's output accumulator: every decode batch the server sends here (m <= 64)
TOKENS = 64
# pair ids per scan step, experts per prefix-count step, and the most work items one expert can own (64 tokens)
PAIR_BLOCK = 128
EXPERT_BLOCK = 32
ITEMS_PER_EXPERT = 64


@triton.jit
def _g1_rne(v):
    """fp32 to the nearest bf16, ties to even, kept in fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _g1_pairs(ids_ptr, P, expert, r0, TB: tl.constexpr, PB: tl.constexpr):
    """the expert's pairs of rank r0 .. r0 + TB - 1 in pair order, which tile slots hold one, and the expert's count."""
    want = r0 + tl.arange(0, TB)
    pair = tl.zeros([TB], dtype=tl.int32)
    found = tl.zeros([TB], dtype=tl.int32)
    total = expert * 0
    for p0 in range(0, P, PB):
        offs_p = p0 + tl.arange(0, PB)
        ids = tl.load(ids_ptr + offs_p, mask=offs_p < P, other=-1)
        hit = (ids == expert).to(tl.int32)
        rank = tl.cumsum(hit, axis=0) - 1 + total
        pick = (hit[None, :] > 0) & (rank[None, :] == want[:, None])
        pair += tl.sum(tl.where(pick, offs_p[None, :], 0), axis=1)
        found += tl.sum(pick.to(tl.int32), axis=1)
        total += tl.sum(hit, axis=0)
    return pair, found > 0, total


@triton.jit
def _g1_pair_tile(ids_ptr, P, expert, r0, TB: tl.constexpr, PB: tl.constexpr):
    pair, live, total = _g1_pairs(ids_ptr, P, expert, r0, TB, PB)
    return pair, live


@triton.jit
def _g1_record_items(ids_ptr, item_expert_ptr, item_pairs_ptr, total_ptr, P, E, expert, TB2: tl.constexpr,
                     PB: tl.constexpr, EC: tl.constexpr, IPE: tl.constexpr):  # fmt: skip
    """the expert's work items: its first item index is the number of TB2-blocks the lower experts own; its pairs fill
    item_pairs from that item on in pair order, the last block padded with -1. expert 0 stores the item count."""
    start = expert * 0
    items = expert * 0
    for e0 in range(0, E, EC):
        offs_e = e0 + tl.arange(0, EC)
        count = tl.zeros([EC], dtype=tl.int32)
        for p0 in range(0, P, PB):
            offs_p = p0 + tl.arange(0, PB)
            ids = tl.load(ids_ptr + offs_p, mask=offs_p < P, other=-1)
            count += tl.sum((ids[None, :] == offs_e[:, None]).to(tl.int32), axis=1)
        blocks = (count + TB2 - 1) // TB2
        start += tl.sum(tl.where(offs_e < expert, blocks, 0), axis=0)
        items += tl.sum(blocks, axis=0)
    mine = expert * 0
    for p0 in range(0, P, PB):
        offs_p = p0 + tl.arange(0, PB)
        ids = tl.load(ids_ptr + offs_p, mask=offs_p < P, other=-1)
        hit = (ids == expert).to(tl.int32)
        rank = tl.cumsum(hit, axis=0) - 1 + mine
        tl.store(item_pairs_ptr + start * TB2 + rank, offs_p, mask=hit > 0)
        mine += tl.sum(hit, axis=0)
    owned = (mine + TB2 - 1) // TB2
    slot = (owned - 1) * TB2 + tl.arange(0, TB2)
    # an expert that owns no block has slot < 0 everywhere and writes nothing
    tl.store(item_pairs_ptr + start * TB2 + slot, tl.full([TB2], -1, tl.int32), mask=(slot >= mine) & (slot >= 0))
    b = tl.arange(0, IPE)
    tl.store(item_expert_ptr + start + b, tl.full([IPE], 0, tl.int32) + expert, mask=b < owned)
    if expert == 0:
        tl.store(total_ptr, items)


@triton.jit
def _g1_gate_up_kernel(x_ptr, w13_ptr, ids_ptr, act_ptr, item_expert_ptr, item_pairs_ptr, total_ptr, P, E, N, K, top_k,
                       stride_xm, stride_we, stride_wn, BETA: tl.constexpr, KAPPA: tl.constexpr, BN: tl.constexpr,
                       BK: tl.constexpr, TB: tl.constexpr, TB2: tl.constexpr, PB: tl.constexpr, EC: tl.constexpr,
                       IPE: tl.constexpr):  # fmt: skip
    expert = tl.program_id(0)
    pid_n = tl.program_id(1)
    if pid_n == 0:
        _g1_record_items(ids_ptr, item_expert_ptr, item_pairs_ptr, total_ptr, P, E, expert, TB2, PB, EC, IPE)
    pair, live, count = _g1_pairs(ids_ptr, P, expert, 0, TB, PB)
    offs_n = pid_n * BN + tl.arange(0, BN)
    n_ok = offs_n < N
    offs_k = tl.arange(0, BK)
    w_base = w13_ptr + expert.to(tl.int64) * stride_we
    gate_rows = w_base + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :]
    up_rows = w_base + (offs_n[:, None] + N).to(tl.int64) * stride_wn + offs_k[None, :]
    w_mask_n = n_ok[:, None]
    # an idle expert runs no iteration
    for r0 in range(0, count, TB):
        if r0 > 0:
            pair, live = _g1_pair_tile(ids_ptr, P, expert, r0, TB, PB)
        token = pair // top_k
        x_cols = x_ptr + token[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
        acc_gate = tl.zeros([BN, TB], dtype=tl.float32)
        acc_up = tl.zeros([BN, TB], dtype=tl.float32)
        for k0 in range(0, K, BK):
            k_ok = offs_k < K - k0
            xt = tl.load(x_cols + k0, mask=k_ok[:, None] & live[None, :], other=0.0).to(tl.float32)
            w_mask = w_mask_n & k_ok[None, :]
            wg = tl.load(gate_rows + k0, mask=w_mask, other=0.0).to(tl.float32)
            wu = tl.load(up_rows + k0, mask=w_mask, other=0.0).to(tl.float32)
            acc_gate = tl.dot(wg, xt, acc_gate, input_precision="tf32")
            acc_up = tl.dot(wu, xt, acc_up, input_precision="tf32")
        gate = _g1_rne(acc_gate)
        up = _g1_rne(acc_up)
        inner = BETA * (gate + KAPPA * (gate * gate * gate))
        gelu = _g1_rne(gate / (1.0 + tl.exp(-2.0 * inner)))
        act = _g1_rne(gelu * up).to(tl.bfloat16)
        act_ptrs = act_ptr + pair[None, :].to(tl.int64) * N + offs_n[:, None]
        tl.store(act_ptrs, act, mask=w_mask_n & live[None, :])


@triton.jit
def _g1_down_combine_kernel(act_ptr, w2_ptr, routed_ptr, item_expert_ptr, item_pairs_ptr, total_ptr, out_ptr, M, K, N,
                            top_k, stride_we, stride_wk, stride_om, BO: tl.constexpr, BN: tl.constexpr,
                            TB: tl.constexpr, TOKENS: tl.constexpr):  # fmt: skip
    pid = tl.program_id(0)
    offs_o = pid * BO + tl.arange(0, BO)
    o_ok = offs_o < K
    offs_n = tl.arange(0, BN)
    offs_r = tl.arange(0, TB)
    offs_t = tl.arange(0, TOKENS)
    items = tl.load(total_ptr)
    chunks = tl.cdiv(N, BN)
    w_rows = w2_ptr + offs_o[:, None].to(tl.int64) * stride_wk + offs_n[None, :]
    y = tl.zeros([BO, TB], dtype=tl.float32)
    acc = tl.zeros([BO, TOKENS], dtype=tl.float32)
    # (item, chunk) flattened: an item's last chunk adds it into the accumulator and restarts the item sum from zero
    for it in range(0, items * chunks):
        item = it // chunks
        n0 = (it - item * chunks) * BN
        expert = tl.load(item_expert_ptr + item)
        pair = tl.load(item_pairs_ptr + item * TB + offs_r)
        live = pair >= 0
        n_ok = offs_n < N - n0
        wt = tl.load(w_rows + expert.to(tl.int64) * stride_we + n0, mask=o_ok[:, None] & n_ok[None, :],
                     other=0.0).to(tl.float32)  # fmt: skip
        at = tl.load(act_ptr + pair[None, :].to(tl.int64) * N + n0 + offs_n[:, None], mask=n_ok[:, None] & live[None, :],
                     other=0.0).to(tl.float32)  # fmt: skip
        y = tl.dot(wt, at, y, input_precision="tf32")
        if n0 + BN >= N:
            routed = tl.load(routed_ptr + pair, mask=live, other=0.0)
            contrib = _g1_rne(y * routed[None, :])
            token = pair // top_k
            select = ((token[:, None] == offs_t[None, :]) & live[:, None]).to(tl.float32)
            acc = tl.dot(contrib, select, acc, input_precision="ieee")
            y = tl.zeros([BO, TB], dtype=tl.float32)
    res = _g1_rne(acc).to(tl.bfloat16)
    out_ptrs = out_ptr + offs_t[None, :].to(tl.int64) * stride_om + offs_o[:, None]
    tl.store(out_ptrs, res, mask=o_ok[:, None] & (offs_t[None, :] < M))


def run(inputs: dict, state, bn1: int = 32, bk1: int = 128, tb1: int = 16, warps1: int = 4, stages1: int = 4,
        bo2: int = 16, bn2: int = 128, tb2: int = 16, warps2: int = 4, stages2: int = 8) -> torch.Tensor:  # fmt: skip
    x = inputs["x"]
    if x.stride(1) != 1:
        x = x.contiguous()
    w13, w2 = inputs["w13"], inputs["w2"]
    ids = inputs["topk_ids"].contiguous().view(-1)
    routed = inputs["topk_weights"].contiguous().view(-1)
    rows, k = x.shape
    experts, n = w13.shape[0], w2.shape[2]
    top_k = inputs["topk_ids"].shape[1]
    assert rows <= TOKENS, "decode batches above 64 stay on stock"
    assert w13.stride(2) == 1 and w2.stride(2) == 1, "the weights' last dimension is contiguous"
    pairs = rows * top_k
    slots = max(pairs, 1)
    act = torch.empty((slots, n), dtype=torch.bfloat16, device=x.device)
    item_expert = torch.empty(slots, dtype=torch.int32, device=x.device)
    item_pairs = torch.empty(slots * tb2, dtype=torch.int32, device=x.device)
    total = torch.empty(1, dtype=torch.int32, device=x.device)
    out = torch.empty((rows, k), dtype=torch.bfloat16, device=x.device)
    _g1_gate_up_kernel[(experts, triton.cdiv(n, bn1))](
        x, w13, ids, act, item_expert, item_pairs, total, pairs, experts, n, k, top_k,
        x.stride(0), w13.stride(0), w13.stride(1), BETA=GELU_BETA, KAPPA=GELU_KAPPA, BN=bn1, BK=bk1, TB=tb1, TB2=tb2,
        PB=PAIR_BLOCK, EC=EXPERT_BLOCK, IPE=ITEMS_PER_EXPERT, num_warps=warps1, num_stages=stages1,
    )  # fmt: skip
    _g1_down_combine_kernel[(triton.cdiv(k, bo2),)](
        act, w2, routed, item_expert, item_pairs, total, out, rows, k, n, top_k, w2.stride(0), w2.stride(1),
        out.stride(0), BO=bo2, BN=bn2, TB=tb2, TOKENS=TOKENS, num_warps=warps2, num_stages=stages2,
    )  # fmt: skip
    return out
