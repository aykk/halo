"""moe_decode with every weight tile moved by the tensor memory accelerator (tma) and kept in a deep load pipeline.

the weights are 99% of the bytes, so each program's job is to keep its sm's share of hbm busy. every weight tile is
read through a device-side tensor descriptor (tl.make_tensor_descriptor): one thread issues a bulk copy of a whole
[rows, cols] box into shared memory, no address registers, no per-thread masks, out-of-bounds rows filled with zeros by
the hardware and never fetched. the software pipeline holds num_stages - 1 boxes in flight per program while the
mma of the oldest one runs, and two programs share an sm (shared memory sized for it), so one program's route scan and
epilogue run while the other one streams.

the weight tile is the mma's wide (m) side and the few routed tokens its narrow (n) side (swap-ab), so the widened fp32
weight tile can stay in registers as the a operand and only the small token tile goes through shared memory.

launches, all with grids fixed by the shapes (never by the routing):
1. gate/up, grid (expert, n-tile): a program scans topk_ids for its expert's routes (an idle expert's program ends
   there), streams gate rows [n0, n0 + BN) and up rows [N + n0, N + n0 + BN) of w13[e] over the full K in BK steps
   through two per-expert descriptors of shape [N, K], and applies stock's activation in the epilogue: bf16
   act[token * top_k + slot, n].
2. down, grid (expert, row slab): a program owns TILES consecutive BO-row tiles of w2[e] and walks (tile, n step) as
   one flattened loop, so the next tile's boxes are already in flight when a tile's last step stores bf16
   y[token * top_k + slot, rows] (the routed weight applied to the fp32 sum first, as stock does).
3. slot sum: each token's top_k y rows added in slot order in fp32, rounded to bf16 once (stock's moe_sum).

a descriptor is used only where it is exact on hopper: base and row strides 16-byte aligned (k % 8 == 0 for w13,
n % 8 == 0 for w2) and the reduction dimension a whole number of boxes (k % BK == 0 for gate/up, n % BR == 0 for down):
a descriptor feeding tl.dot is known to miscompile when the reduction dimension leaves a partial box. any other shape
takes the same kernels with masked pointer loads (USE_TD false); at the bench shape (k = 2816 = 22 x 128,
n = 352 = 11 x 32) both gemms take descriptors. vllm's tensor-descriptor gather (tma gather4) needs sm_100 and is
not used: token rows are gathered with ordinary loads (x and act are 0.2 mb and stay in l2).

roundings follow stock (fused_moe_kernel, gelu_tanh_and_mul, moe_sum): gemm1 accumulates in fp32 and rounds gate and up
to bf16; the gelu (tanh form) of the bf16 gate is rounded to bf16, multiplied by up in fp32 and rounded to bf16; gemm2
accumulates in fp32, multiplies the fp32 accumulator by the routed weight and rounds to bf16 per (token, slot); the
slots are summed in fp32 in slot order and rounded to bf16 once.

products: tl.dot takes the bf16 tiles widened to fp32 at input_precision "tf32". tf32 keeps 10 mantissa bits, so a
widened bf16 value (7 bits) enters the mma unchanged and every product is exact, as in a bf16 mma; sums are fp32.
triton's cpu interpreter multiplies bf16 dot operands as their raw 16-bit integers, so only widened operands can be
checked on cpu. every bf16 rounding is round-to-nearest-even written on the fp32 bits (_s6_rne), which is what
cvt.rn.bf16.f32 does on the gpu; a store of a rounded value then casts exactly.

the gelu is evaluated as g / (1 + exp(-2 u)) with u = sqrt(2 / pi) * (g + 0.044715 * g^3), which is
0.5 * g * (1 + tanh(u)) in real arithmetic without the cancellation of 1 + tanh(u) at negative u.
"""

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "s6-tma-stream"
BUILDS_ON = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): per-expert tile gemm with fp32 "
    "accumulation and bf16 stores, the routed weight applied to the second gemm's fp32 accumulator; its USE_TD path "
    "(a per-expert tl.make_tensor_descriptor of shape (N, K) for the weight tile) and its rule to drop descriptors when "
    "K is not a multiple of BLOCK_SIZE_K",
    "vLLM v0.32.0 vllm/triton_utils/allocation.py set_triton_allocator: the torch-backed scratch allocator a device-side "
    "descriptor needs",
    "vLLM v0.32.0 gelu_tanh_and_mul (csrc/activation_kernels.cu) and moe_sum (csrc/moe): the activation's and the "
    "slot sum's roundings",
    "candidates/s5_nosort_stream.py (swarm pass 1, S5): the no-sort route scan per program, the (expert, tile) grids and "
    "the flattened (tile, reduction step) down loop",
    "Triton tutorial 09-persistent-matmul / the tensor-descriptor matmul examples: device-side descriptors in a "
    "pipelined k loop",
]

# CONFIGS[0] is the first timed. tb: route columns per tile (the mma's n side); bn1: gate (and as many up) rows per
# gemm1 program; bk1: gemm1 k box; bo2: w2 rows per down tile; br2: down reduction box over n; tiles2: down tiles per
# program; stages: pipeline depth (boxes in flight = stages - 1); bc: slot-sum width
CONFIGS: list[dict] = [
    {"tb": 16, "bn1": 64, "bk1": 64, "warps1": 4, "stages1": 4,
     "bo2": 128, "br2": 32, "tiles2": 2, "warps2": 4, "stages2": 6, "bc": 512},
    {"tb": 16, "bn1": 64, "bk1": 64, "warps1": 4, "stages1": 3,
     "bo2": 128, "br2": 32, "tiles2": 2, "warps2": 4, "stages2": 4, "bc": 512},
    {"tb": 16, "bn1": 64, "bk1": 64, "warps1": 4, "stages1": 5,
     "bo2": 256, "br2": 32, "tiles2": 1, "warps2": 8, "stages2": 5, "bc": 512},
    {"tb": 16, "bn1": 64, "bk1": 128, "warps1": 4, "stages1": 3,
     "bo2": 64, "br2": 32, "tiles2": 4, "warps2": 4, "stages2": 6, "bc": 512},
    {"tb": 16, "bn1": 64, "bk1": 32, "warps1": 4, "stages1": 8,
     "bo2": 128, "br2": 32, "tiles2": 2, "warps2": 8, "stages2": 6, "bc": 512},
]  # fmt: skip

# sqrt(2 / pi), the constant stock writes as M_SQRT2 * M_2_SQRTPI * 0.5f, and the cubic coefficient
GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
# tokens per route-scan step: one step covers every decode batch the server sends here (m <= 64)
SCAN_BLOCK = 64


def _s6_alloc(size: int, alignment: int, stream):
    """scratch for the device-side descriptors (128 bytes per descriptor per program), allocated per launch through
    torch so a cuda graph capture takes it from the graph's pool."""
    return torch.empty(size, device="cuda", dtype=torch.int8)


@triton.jit
def _s6_rne(v):
    """fp32 to the nearest bf16, ties to even, returned as fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _s6_routes(ids_ptr, rows, top_k, expert, r0, TB: tl.constexpr, SCAN: tl.constexpr, TOPK: tl.constexpr):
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
def _s6_route_tile(ids_ptr, rows, top_k, expert, r0, TB: tl.constexpr, SCAN: tl.constexpr, TOPK: tl.constexpr):
    token, slot, live, total = _s6_routes(ids_ptr, rows, top_k, expert, r0, TB, SCAN, TOPK)
    return token, slot, live


@triton.jit
def _s6_gate_up_kernel(x_ptr, w13_ptr, ids_ptr, act_ptr, rows, top_k, N, K, stride_xm, stride_we, stride_wn,
                       BETA: tl.constexpr, KAPPA: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, TB: tl.constexpr,
                       SCAN: tl.constexpr, TOPK: tl.constexpr, USE_TD: tl.constexpr):  # fmt: skip
    expert = tl.program_id(0)
    pid_n = tl.program_id(1)
    token, slot, live, count = _s6_routes(ids_ptr, rows, top_k, expert, 0, TB, SCAN, TOPK)
    n0 = pid_n * BN
    offs_n = n0 + tl.arange(0, BN)
    n_ok = offs_n < N
    offs_k = tl.arange(0, BK)
    w_base = w13_ptr + expert.to(tl.int64) * stride_we
    up_offset = N.to(tl.int64) * stride_wn
    if USE_TD:
        # per-expert boxes of the gate half and the up half: rows past N are zero-filled, never fetched
        gate_desc = tl.make_tensor_descriptor(w_base, shape=[N, K], strides=[stride_wn, 1], block_shape=[BN, BK])
        up_desc = tl.make_tensor_descriptor(w_base + up_offset, shape=[N, K], strides=[stride_wn, 1],
                                            block_shape=[BN, BK])  # fmt: skip
    gate_rows = w_base + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :]
    up_rows = gate_rows + up_offset
    # an idle expert runs no iteration: the program ends after the scan
    for r0 in range(0, count, TB):
        if r0 > 0:
            token, slot, live = _s6_route_tile(ids_ptr, rows, top_k, expert, r0, TB, SCAN, TOPK)
        x_cols = x_ptr + token[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
        acc_gate = tl.zeros([BN, TB], dtype=tl.float32)
        acc_up = tl.zeros([BN, TB], dtype=tl.float32)
        for k0 in range(0, K, BK):
            k_ok = offs_k < K - k0
            xt = tl.load(x_cols + k0, mask=k_ok[:, None] & live[None, :], other=0.0).to(tl.float32)
            if USE_TD:
                wg = gate_desc.load([n0, k0]).to(tl.float32)
                wu = up_desc.load([n0, k0]).to(tl.float32)
            else:
                w_mask = n_ok[:, None] & k_ok[None, :]
                wg = tl.load(gate_rows + k0, mask=w_mask, other=0.0).to(tl.float32)
                wu = tl.load(up_rows + k0, mask=w_mask, other=0.0).to(tl.float32)
            acc_gate = tl.dot(wg, xt, acc_gate, input_precision="tf32")
            acc_up = tl.dot(wu, xt, acc_up, input_precision="tf32")
        gate = _s6_rne(acc_gate)
        up = _s6_rne(acc_up)
        inner = BETA * (gate + KAPPA * (gate * gate * gate))
        gelu = _s6_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
        act = _s6_rne(gelu * up).to(tl.bfloat16)
        flat = token * top_k + slot
        act_ptrs = act_ptr + flat[None, :].to(tl.int64) * N + offs_n[:, None]
        tl.store(act_ptrs, act, mask=n_ok[:, None] & live[None, :])


@triton.jit
def _s6_down_kernel(act_ptr, w2_ptr, ids_ptr, weights_ptr, y_ptr, rows, top_k, N, K, stride_we, stride_wk, stride_tm,
                    BO: tl.constexpr, BR: tl.constexpr, TILES: tl.constexpr, TB: tl.constexpr, SCAN: tl.constexpr,
                    TOPK: tl.constexpr, USE_TD: tl.constexpr):  # fmt: skip
    expert = tl.program_id(0)
    pid = tl.program_id(1)
    token, slot, live, count = _s6_routes(ids_ptr, rows, top_k, expert, 0, TB, SCAN, TOPK)
    offs_r = tl.arange(0, BR)
    offs_b = tl.arange(0, BO)
    w_base = w2_ptr + expert.to(tl.int64) * stride_we
    if USE_TD:
        # per-expert boxes of w2[e] (rows past K zero-filled); the reduction (n) is a whole number of boxes
        w_desc = tl.make_tensor_descriptor(w_base, shape=[K, N], strides=[stride_wk, 1], block_shape=[BO, BR])
    o_first = pid * (TILES * BO)
    steps = tl.cdiv(N, BR)
    for r0 in range(0, count, TB):
        if r0 > 0:
            token, slot, live = _s6_route_tile(ids_ptr, rows, top_k, expert, r0, TB, SCAN, TOPK)
        flat = token * top_k + slot
        a_cols = act_ptr + flat[None, :].to(tl.int64) * N + offs_r[:, None]
        y_cols = y_ptr + flat[None, :].to(tl.int64) * K
        routed = tl.load(weights_ptr + token.to(tl.int64) * stride_tm + slot, mask=live, other=0.0)
        acc = tl.zeros([BO, TB], dtype=tl.float32)
        # (tile, reduction step) flattened: a tile's last step stores it and starts the next tile's sum from zero
        for it in range(0, TILES * steps):
            tile = it // steps
            n0 = (it - tile * steps) * BR
            o0 = o_first + tile * BO
            offs_o = o0 + offs_b
            o_ok = offs_o < K
            r_ok = offs_r < N - n0
            at = tl.load(a_cols + n0, mask=r_ok[:, None] & live[None, :], other=0.0).to(tl.float32)
            if USE_TD:
                wt = w_desc.load([o0, n0]).to(tl.float32)
            else:
                w_ptrs = w_base + offs_o[:, None].to(tl.int64) * stride_wk + n0 + offs_r[None, :]
                wt = tl.load(w_ptrs, mask=o_ok[:, None] & r_ok[None, :], other=0.0).to(tl.float32)
            acc = tl.dot(wt, at, acc, input_precision="tf32")
            if n0 + BR >= N:
                y = _s6_rne(acc * routed[None, :]).to(tl.bfloat16)
                tl.store(y_cols + offs_o[:, None], y, mask=o_ok[:, None] & live[None, :])
                acc = tl.zeros([BO, TB], dtype=tl.float32)


@triton.jit
def _s6_slot_sum_kernel(y_ptr, out_ptr, top_k, K, stride_om, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < K
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    row = token.to(tl.int64) * top_k
    for slot in range(0, top_k):
        acc += tl.load(y_ptr + (row + slot) * K + offs, mask=ok, other=0.0).to(tl.float32)
    tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, _s6_rne(acc).to(tl.bfloat16), mask=ok)


def _s6_descriptor_ok(weight: torch.Tensor, row_elems: int, reduction: int, box: int) -> bool:
    """a descriptor is exact here: contiguous, 16-byte aligned base and rows, a whole number of reduction boxes."""
    return (weight.is_contiguous() and weight.data_ptr() % 16 == 0 and row_elems % 8 == 0
            and reduction % box == 0)  # fmt: skip


def run(inputs: dict, state, tb: int = 16, bn1: int = 64, bk1: int = 64, warps1: int = 4, stages1: int = 6,
        bo2: int = 128, br2: int = 32, tiles2: int = 2, warps2: int = 4, stages2: int = 8,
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
    assert rows <= SCAN_BLOCK, "decode batches above 64 stay on stock"
    assert w13.stride(2) == 1 and w2.stride(2) == 1, "the weights' last dimension is contiguous"
    td1 = _s6_descriptor_ok(w13, k, k, bk1)
    td2 = _s6_descriptor_ok(w2, n, n, br2)
    if x.is_cuda and (td1 or td2):
        triton.set_allocator(_s6_alloc)
    topk_block = triton.next_power_of_2(top_k)
    pairs = rows * top_k
    act = torch.empty(pairs, n, dtype=torch.bfloat16, device=x.device)
    y = torch.empty(pairs, k, dtype=torch.bfloat16, device=x.device)
    out = torch.empty(rows, k, dtype=torch.bfloat16, device=x.device)
    _s6_gate_up_kernel[(experts, triton.cdiv(n, bn1))](
        x, w13, ids, act, rows, top_k, n, k, x.stride(0), w13.stride(0), w13.stride(1),
        BETA=GELU_BETA, KAPPA=GELU_KAPPA, BN=bn1, BK=bk1, TB=tb, SCAN=SCAN_BLOCK, TOPK=topk_block, USE_TD=td1,
        num_warps=warps1, num_stages=stages1,
    )  # fmt: skip
    _s6_down_kernel[(experts, triton.cdiv(k, bo2 * tiles2))](
        act, w2, ids, weights, y, rows, top_k, n, k, w2.stride(0), w2.stride(1), weights.stride(0),
        BO=bo2, BR=br2, TILES=tiles2, TB=tb, SCAN=SCAN_BLOCK, TOPK=topk_block, USE_TD=td2,
        num_warps=warps2, num_stages=stages2,
    )  # fmt: skip
    _s6_slot_sum_kernel[(rows, triton.cdiv(k, bc))](y, out, top_k, k, out.stride(0), BLOCK=bc, num_warps=4)
    return out
