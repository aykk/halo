"""moe_decode without a token-sorting step, the down gemm streamed in long per-program runs.

each program of the two gemm kernels owns one expert: grid axis 0 is the expert id and axis 1 a weight slab, so the grid
is fixed by e and the shapes alone, never by the routing. a program reads topk_ids as a [token, slot] tile (one masked
[64, top_k] load covers every m <= 64), counts its expert's routes and compacts them in token order into a BLOCK_M row
tile in the same pass: a route's tile row is its prefix count among the expert's routes. a program whose expert drew no
route ends after that pass. no moe_align_block_size launch, no sorted or padded id buffers.

the down gemm program owns TILES consecutive output tiles of its expert's w2 and walks (tile, reduction step) as one
flattened loop, storing a tile when its last reduction step lands, so the software pipeline keeps the next tile's loads
in flight across the tile boundary and one route scan serves TILES * BLOCK_O rows of w2 (256 rows, 180 KB at the bench
shape) instead of one tile.

launches: gate/up gemm with the activation fused into its epilogue, down gemm with the routed weight, slot sum.

roundings follow stock (fused_moe_kernel, gelu_tanh_and_mul, moe_sum): gemm1 accumulates in fp32 and rounds gate and up
to bf16; the gelu (tanh form) of the bf16 gate is rounded to bf16, multiplied by up in fp32 and rounded to bf16; gemm2
accumulates in fp32, multiplies the fp32 accumulator by the routed weight and rounds to bf16 per (token, slot); the
slots are summed in fp32 in slot order and rounded to bf16 once.

products: tl.dot takes the bf16 tiles widened to fp32 at input_precision "tf32". tf32 keeps 10 mantissa bits, so a
widened bf16 value (7 bits) enters the mma unchanged and every product is exact, as in a bf16 mma; sums are fp32.
triton's cpu interpreter multiplies bf16 dot operands as their raw 16-bit integers, so only widened operands can be
checked on cpu.

bf16 rounding: every rounding is round-to-nearest-even written on the fp32 bits (_bf16_rne), which is what
cvt.rn.bf16.f32 does on the gpu; the cpu interpreter's own fp32 -> bf16 cast truncates. a store of a rounded value
then casts exactly.

the gelu is evaluated as g / (1 + exp(-2 u)) with u = sqrt(2 / pi) * (g + 0.044715 * g^3). that is 0.5 * g * (1 + tanh(u))
exactly in real arithmetic (0.5 * (1 + tanh(u)) = 1 / (1 + exp(-2 u))) and avoids the cancellation 1 + tanh(u) has for
negative u in fp32.
"""

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "s5-nosort-stream"
BUILDS_ON = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): per-expert tile gemm with fp32 "
    "accumulation, bf16 stores, the routed weight applied to the second gemm's fp32 accumulator",
    "vLLM v0.32.0 gelu_tanh_and_mul (csrc/activation_kernels.cu): the gelu of the gate rounded to bf16, times up, "
    "rounded to bf16",
    "vLLM v0.32.0 moe_sum (csrc/moe/moe_align_sum_kernels.cu): the top-k slots of each token summed in fp32",
    "Triton tutorial 09-persistent-matmul: one flattened (tile, k-step) loop that stores a tile on its last k-step",
]

# CONFIGS[0] is the timed one in pass 1. block_m: route rows per tile; bn1: gate (and as many up) rows per gemm1
# program; bk1: gemm1 k step; bo2: output columns per down tile; br2: down reduction step over n; tiles2: down tiles per
# program; bc: slot-sum width
CONFIGS: list[dict] = [
    {"block_m": 16, "bn1": 32, "bk1": 128, "warps1": 4, "stages1": 4,
     "bo2": 64, "br2": 128, "tiles2": 4, "warps2": 4, "stages2": 4, "bc": 512},
    {"block_m": 16, "bn1": 32, "bk1": 128, "warps1": 4, "stages1": 4,
     "bo2": 128, "br2": 64, "tiles2": 2, "warps2": 4, "stages2": 4, "bc": 512},
    {"block_m": 16, "bn1": 16, "bk1": 256, "warps1": 4, "stages1": 3,
     "bo2": 64, "br2": 128, "tiles2": 8, "warps2": 4, "stages2": 3, "bc": 512},
]  # fmt: skip

# sqrt(2 / pi), the constant stock writes as M_SQRT2 * M_2_SQRTPI * 0.5f, and the cubic coefficient
GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
# tokens per scan step: one step covers every decode batch the server sends here (m <= 64)
TOKEN_BLOCK = 64


@triton.jit
def _bf16_rne(v):
    """fp32 to the nearest bf16, ties to even, returned as fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _expert_routes(ids_ptr, rows, top_k, expert, r0, BLOCK_M: tl.constexpr, TB: tl.constexpr, TOPK: tl.constexpr):
    """this expert's routes of rank r0 .. r0 + BLOCK_M - 1 in token order: token and slot per tile row, which rows hold
    a route, and the expert's route count. a row's top-k ids are distinct, so a token routes here at most once."""
    want = r0 + tl.arange(0, BLOCK_M)
    slots = tl.arange(0, TOPK)
    token = tl.zeros([BLOCK_M], dtype=tl.int32)
    slot = tl.zeros([BLOCK_M], dtype=tl.int32)
    found = tl.zeros([BLOCK_M], dtype=tl.int32)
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
def _route_tile(ids_ptr, rows, top_k, expert, r0, BLOCK_M: tl.constexpr, TB: tl.constexpr, TOPK: tl.constexpr):
    token, slot, live, total = _expert_routes(ids_ptr, rows, top_k, expert, r0, BLOCK_M, TB, TOPK)
    return token, slot, live


@triton.jit
def _gate_up_kernel(x_ptr, w13_ptr, ids_ptr, act_ptr, rows, top_k, N, K, stride_xm, stride_we, stride_wn, stride_am,
                    BETA: tl.constexpr, KAPPA: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                    BLOCK_K: tl.constexpr, TB: tl.constexpr, TOPK: tl.constexpr):  # fmt: skip
    expert = tl.program_id(0)
    pid_n = tl.program_id(1)
    token, slot, live, count = _expert_routes(ids_ptr, rows, top_k, expert, 0, BLOCK_M, TB, TOPK)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    w_base = w13_ptr + expert.to(tl.int64) * stride_we
    gate_ptrs = w_base + offs_n[None, :].to(tl.int64) * stride_wn + offs_k[:, None]
    up_ptrs = w_base + (offs_n[None, :] + N).to(tl.int64) * stride_wn + offs_k[:, None]
    # an idle expert runs no iteration: the program ends after the scan
    for r0 in range(0, count, BLOCK_M):
        if r0 > 0:
            token, slot, live = _route_tile(ids_ptr, rows, top_k, expert, r0, BLOCK_M, TB, TOPK)
        x_ptrs = x_ptr + token[:, None].to(tl.int64) * stride_xm + offs_k[None, :]
        acc_gate = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        acc_up = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k_ok = offs_k < K - k0
            xt = tl.load(x_ptrs + k0, mask=live[:, None] & k_ok[None, :], other=0.0).to(tl.float32)
            w_mask = k_ok[:, None] & n_ok[None, :]
            wg = tl.load(gate_ptrs + k0, mask=w_mask, other=0.0).to(tl.float32)
            wu = tl.load(up_ptrs + k0, mask=w_mask, other=0.0).to(tl.float32)
            acc_gate = tl.dot(xt, wg, acc=acc_gate, input_precision="tf32")
            acc_up = tl.dot(xt, wu, acc=acc_up, input_precision="tf32")
        gate = _bf16_rne(acc_gate)
        up = _bf16_rne(acc_up)
        inner = BETA * (gate + KAPPA * (gate * gate * gate))
        gelu = _bf16_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
        act = _bf16_rne(gelu * up).to(tl.bfloat16)
        flat = token * top_k + slot
        act_ptrs = act_ptr + flat[:, None].to(tl.int64) * stride_am + offs_n[None, :]
        tl.store(act_ptrs, act, mask=live[:, None] & n_ok[None, :])


@triton.jit
def _down_stream_kernel(act_ptr, w2_ptr, ids_ptr, weights_ptr, y_ptr, rows, top_k, N, K, stride_am, stride_we,
                        stride_wk, stride_ym, stride_tm, BLOCK_M: tl.constexpr, BLOCK_O: tl.constexpr,
                        BLOCK_R: tl.constexpr, TILES: tl.constexpr, TB: tl.constexpr, TOPK: tl.constexpr):  # fmt: skip
    expert = tl.program_id(0)
    pid = tl.program_id(1)
    token, slot, live, count = _expert_routes(ids_ptr, rows, top_k, expert, 0, BLOCK_M, TB, TOPK)
    offs_r = tl.arange(0, BLOCK_R)
    offs_b = tl.arange(0, BLOCK_O)
    w_base = w2_ptr + expert.to(tl.int64) * stride_we
    o_first = pid * (TILES * BLOCK_O)
    steps = tl.cdiv(N, BLOCK_R)
    for r0 in range(0, count, BLOCK_M):
        if r0 > 0:
            token, slot, live = _route_tile(ids_ptr, rows, top_k, expert, r0, BLOCK_M, TB, TOPK)
        flat = token * top_k + slot
        a_ptrs = act_ptr + flat[:, None].to(tl.int64) * stride_am + offs_r[None, :]
        y_rows = y_ptr + flat[:, None].to(tl.int64) * stride_ym
        routed = tl.load(weights_ptr + token.to(tl.int64) * stride_tm + slot, mask=live, other=0.0)
        acc = tl.zeros([BLOCK_M, BLOCK_O], dtype=tl.float32)
        # (tile, reduction step) flattened: a tile's last step stores it and starts the next tile's sum from zero
        for it in range(0, TILES * steps):
            tile = it // steps
            n0 = (it - tile * steps) * BLOCK_R
            offs_o = o_first + tile * BLOCK_O + offs_b
            o_ok = offs_o < K
            r_ok = offs_r < N - n0
            at = tl.load(a_ptrs + n0, mask=live[:, None] & r_ok[None, :], other=0.0).to(tl.float32)
            w_ptrs = w_base + offs_o[None, :].to(tl.int64) * stride_wk + n0 + offs_r[:, None]
            wt = tl.load(w_ptrs, mask=r_ok[:, None] & o_ok[None, :], other=0.0).to(tl.float32)
            acc = tl.dot(at, wt, acc=acc, input_precision="tf32")
            if n0 + BLOCK_R >= N:
                y = _bf16_rne(acc * routed[:, None]).to(tl.bfloat16)
                tl.store(y_rows + offs_o[None, :], y, mask=live[:, None] & o_ok[None, :])
                acc = tl.zeros([BLOCK_M, BLOCK_O], dtype=tl.float32)


@triton.jit
def _slot_sum_kernel(y_ptr, out_ptr, top_k, K, stride_ym, stride_om, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < K
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    row = token.to(tl.int64) * top_k
    for slot in range(0, top_k):
        acc += tl.load(y_ptr + (row + slot) * stride_ym + offs, mask=ok, other=0.0).to(tl.float32)
    tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, _bf16_rne(acc).to(tl.bfloat16), mask=ok)


def run(inputs: dict, state, block_m: int = 16, bn1: int = 32, bk1: int = 128, warps1: int = 4, stages1: int = 4,
        bo2: int = 64, br2: int = 128, tiles2: int = 4, warps2: int = 4, stages2: int = 4,
        bc: int = 512) -> torch.Tensor:  # fmt: skip
    x = inputs["x"].contiguous()
    w13, w2 = inputs["w13"], inputs["w2"]
    ids = inputs["topk_ids"].contiguous()
    weights = inputs["topk_weights"].contiguous()
    rows, k = x.shape
    experts, n = w13.shape[0], w2.shape[2]
    top_k = ids.shape[1]
    assert w13.stride(2) == 1 and w2.stride(2) == 1, "the weights' last dimension is contiguous"
    topk_block = triton.next_power_of_2(top_k)
    n_slots = rows * top_k
    act = torch.empty(n_slots, n, dtype=torch.bfloat16, device=x.device)
    y = torch.empty(n_slots, k, dtype=torch.bfloat16, device=x.device)
    out = torch.empty(rows, k, dtype=torch.bfloat16, device=x.device)
    _gate_up_kernel[(experts, triton.cdiv(n, bn1))](
        x, w13, ids, act, rows, top_k, n, k, x.stride(0), w13.stride(0), w13.stride(1), act.stride(0),
        BETA=GELU_BETA, KAPPA=GELU_KAPPA, BLOCK_M=block_m, BLOCK_N=bn1, BLOCK_K=bk1, TB=TOKEN_BLOCK, TOPK=topk_block,
        num_warps=warps1, num_stages=stages1,
    )  # fmt: skip
    _down_stream_kernel[(experts, triton.cdiv(k, bo2 * tiles2))](
        act, w2, ids, weights, y, rows, top_k, n, k, act.stride(0), w2.stride(0), w2.stride(1), y.stride(0),
        weights.stride(0), BLOCK_M=block_m, BLOCK_O=bo2, BLOCK_R=br2, TILES=tiles2, TB=TOKEN_BLOCK, TOPK=topk_block,
        num_warps=warps2, num_stages=stages2,
    )  # fmt: skip
    _slot_sum_kernel[(rows, triton.cdiv(k, bc))](y, out, top_k, k, y.stride(0), out.stride(0), BLOCK=bc, num_warps=4)
    return out
