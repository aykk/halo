"""moe_decode: GEMM1 -> gelu_tanh(gate) * up -> GEMM2 in one kernel, split along the intermediate width.

a program owns (expert, token block, intermediate slice of BLOCK_N columns). it finds its expert's (token, slot) pairs
by scanning topk_ids (no sort, no alignment kernel), runs the gate and up products of its slice over the full hidden
width with fp32 accumulators, applies stock's bf16 roundings and the activation in registers, multiplies by w2's
matching column slice and stores one fp32 partial per (slice, pair). the activation is elementwise in the intermediate
width and the second gemm sums over it, so slices are independent until that sum. a second kernel adds the slices in
slice order in fp32, applies the routed weight in fp32, rounds each slot to bf16 as stock's second gemm stores it, and
adds the slots in slot order in fp32 (stock's moe_sum). the gemm1 output and the activation never leave the program:
two launches against stock's alignment, gemm1, activation, gemm2 and sum.

products: tl.dot takes the bf16 tiles widened to fp32 at tf32 input precision. tf32 keeps 10 mantissa bits and a bf16
value has 7, so every product is exact, as in a bf16 mma, and the sums are fp32 (triton's cpu interpreter multiplies
bf16 dot operands as raw 16-bit integers). every bf16 rounding is round-to-nearest-even written on the fp32 bits.
"""

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "s3-fused2-splitn"
BUILDS_ON: list[str] = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): expert-indexed weight tile "
    "pointers, fp32 accumulator times the routed weight before the bf16 store",
    "vLLM v0.32.0 gelu_tanh_and_mul and moe_sum (csrc/activation_kernels.cu, csrc/moe): bf16 roundings of the gemm1 "
    "output, of the gelu of the gate and of the product; fp32 sum of the top-k slots",
]
# BLOCK_N: intermediate columns a program owns (352 = 128 + 128 + 96 at the bench's size); BLOCK_K / BLOCK_K2: hidden
# rows per step of the first / second gemm; BLOCK_T: tokens a program takes from its expert
CONFIGS: list[dict] = [
    {"BLOCK_N": 128, "BLOCK_K": 32, "BLOCK_K2": 32, "BLOCK_T": 16, "num_warps": 4, "num_stages": 3},
    {"BLOCK_N": 64, "BLOCK_K": 32, "BLOCK_K2": 32, "BLOCK_T": 16, "num_warps": 4, "num_stages": 4},
    {"BLOCK_N": 128, "BLOCK_K": 16, "BLOCK_K2": 32, "BLOCK_T": 16, "num_warps": 4, "num_stages": 4},
    {"BLOCK_N": 128, "BLOCK_K": 16, "BLOCK_K2": 64, "BLOCK_T": 16, "num_warps": 4, "num_stages": 6},
    {"BLOCK_N": 256, "BLOCK_K": 16, "BLOCK_K2": 32, "BLOCK_T": 16, "num_warps": 8, "num_stages": 4},
]
# (token, slot) pairs a program scans: 64 tokens x top-8, fixed so it never depends on the batch
P_PAD = 512
# hidden columns a combine program sums
BLOCK_C = 256


@triton.jit
def _s3_bf16_rne(x):
    """x rounded to the nearest bf16 (ties to even) and kept in fp32: cvt.rn.bf16.f32 on a finite value, written on the
    fp32 bits because the cpu interpreter's own fp32 -> bf16 cast truncates."""
    bits = x.to(tl.uint32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _s3_split_expert_kernel(x_ptr, w13_ptr, w2_ptr, ids_ptr, part_ptr, P, K, N, top_k, n_splits, n_tblocks,
                            stride_xm, stride_w13e, stride_w13n, stride_w2e, stride_w2k,
                            BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_K2: tl.constexpr,
                            BLOCK_T: tl.constexpr, P_PAD: tl.constexpr):  # fmt: skip
    pid = tl.program_id(0)
    split = pid % n_splits
    rest = pid // n_splits
    tblock = rest % n_tblocks
    expert = rest // n_tblocks

    # the expert's pairs in ascending pair order: the r-th match is the pair whose inclusive match count is r + 1
    offs_p = tl.arange(0, P_PAD)
    ids = tl.load(ids_ptr + offs_p, mask=offs_p < P, other=-1)
    match = (ids == expert).to(tl.int32)
    count = tl.sum(match, axis=0)
    if tblock * BLOCK_T >= count:
        return
    rank = tl.cumsum(match, axis=0) - 1
    r = tblock * BLOCK_T + tl.arange(0, BLOCK_T)
    sel = (match[None, :] != 0) & (rank[None, :] == r[:, None])
    pair = tl.sum(tl.where(sel, offs_p[None, :], 0), axis=1)
    valid = r < count
    token = pair // top_k

    # gemm1 with the weight rows as the wide side: [BLOCK_N, BLOCK_K] of gate and of up against [BLOCK_K, BLOCK_T]
    # gathered tokens, fp32 accumulators over the full hidden width. the bf16 tiles enter the mma widened to fp32 at
    # tf32 input precision: tf32 keeps 10 mantissa bits, a bf16 value has 7, so every product is exact as in a bf16 mma
    # and the sums are fp32 (the cpu interpreter multiplies bf16 dot operands as raw 16-bit integers)
    offs_n = split * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = offs_n < N
    expert64 = expert.to(tl.int64)
    gate_rows = w13_ptr + expert64 * stride_w13e + offs_n[:, None].to(tl.int64) * stride_w13n
    up_rows = gate_rows + N * stride_w13n
    x_rows = x_ptr + token[None, :].to(tl.int64) * stride_xm
    acc_gate = tl.zeros((BLOCK_N, BLOCK_T), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_N, BLOCK_T), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_ok = offs_k < K
        xt = tl.load(x_rows + offs_k[:, None], mask=k_ok[:, None] & valid[None, :], other=0.0).to(tl.float32)
        w_mask = n_ok[:, None] & k_ok[None, :]
        wg = tl.load(gate_rows + offs_k[None, :], mask=w_mask, other=0.0).to(tl.float32)
        wu = tl.load(up_rows + offs_k[None, :], mask=w_mask, other=0.0).to(tl.float32)
        acc_gate = tl.dot(wg, xt, acc_gate, input_precision="tf32")
        acc_up = tl.dot(wu, xt, acc_up, input_precision="tf32")

    # stock's roundings: gemm1 stores bf16; the gelu of the bf16 gate is rounded to bf16, multiplied by the bf16 up in
    # fp32 and rounded to bf16. 0.5 * (1 + tanh(z)) == 1 / (1 + exp(-2z)): the same function, without the cancellation
    # of 1 + tanh(z) at negative z
    h_gate = _s3_bf16_rne(acc_gate)
    h_up = _s3_bf16_rne(acc_up)
    inner = 0.7978845608028654 * (h_gate + 0.044715 * (h_gate * h_gate * h_gate))
    gate = _s3_bf16_rne(h_gate / (1.0 + tl.exp(-2.0 * inner)))
    act = _s3_bf16_rne(gate * h_up)

    # gemm2 on this slice of the intermediate: [BLOCK_K2, BLOCK_N] of w2 against the [BLOCK_N, BLOCK_T] activation (bf16
    # values held in fp32, so tf32 takes them exactly); every (slice, pair) row of the partials is written by exactly
    # one program
    w2_cols = w2_ptr + expert64 * stride_w2e + offs_n[None, :]
    part_rows = part_ptr + (split * P + pair[None, :]).to(tl.int64) * K
    for k0 in range(0, K, BLOCK_K2):
        offs_k = k0 + tl.arange(0, BLOCK_K2)
        k_ok = offs_k < K
        w2t = tl.load(w2_cols + offs_k[:, None].to(tl.int64) * stride_w2k, mask=k_ok[:, None] & n_ok[None, :],
                      other=0.0).to(tl.float32)  # fmt: skip
        y = tl.dot(w2t, act, input_precision="tf32")
        tl.store(part_rows + offs_k[:, None], y, mask=k_ok[:, None] & valid[None, :])


@triton.jit
def _s3_split_combine_kernel(part_ptr, w_ptr, out_ptr, P, K, top_k, n_splits, stride_om,
                             TOPK_P2: tl.constexpr, BLOCK_C: tl.constexpr):  # fmt: skip
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    slots = tl.arange(0, TOPK_P2)
    k_ok = offs < K
    s_ok = slots < top_k
    pairs = token * top_k + slots
    mask = s_ok[:, None] & k_ok[None, :]
    # the slices of every slot of this token in one tile, added in slice order in fp32
    y = tl.zeros((TOPK_P2, BLOCK_C), dtype=tl.float32)
    for split in range(0, n_splits):
        rows = (split * P + pairs[:, None]).to(tl.int64) * K
        y += tl.load(part_ptr + rows + offs[None, :], mask=mask, other=0.0)
    # stock's second gemm: the fp32 sum times the routed weight, stored bf16; moe_sum: the slots in slot order in fp32
    weight = tl.load(w_ptr + pairs, mask=s_ok, other=0.0)
    slot_out = _s3_bf16_rne(y * weight[:, None])
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for s in tl.static_range(TOPK_P2):
        acc += tl.sum(tl.where(slots[:, None] == s, slot_out, 0.0), axis=0)
    # a bf16-rounded fp32 value casts to bf16 exactly
    tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, _s3_bf16_rne(acc).to(tl.bfloat16), mask=k_ok)


def run(inputs: dict, state, BLOCK_N: int = 128, BLOCK_K: int = 32, BLOCK_K2: int = 32, BLOCK_T: int = 16,
        num_warps: int = 4, num_stages: int = 3) -> torch.Tensor:  # fmt: skip
    x, w13, w2 = inputs["x"], inputs["w13"], inputs["w2"]
    ids, weights = inputs["topk_ids"], inputs["topk_weights"]
    rows, width = x.shape
    experts, n = w13.shape[0], w2.shape[2]
    top_k = ids.shape[1]
    pairs = rows * top_k
    assert pairs <= P_PAD and w13.stride(2) == 1 and w2.stride(2) == 1
    x = x.contiguous()
    ids_flat = ids.contiguous().view(-1)
    weights_flat = weights.contiguous().view(-1)
    n_splits = triton.cdiv(n, BLOCK_N)
    n_tblocks = triton.cdiv(rows, BLOCK_T)
    part = torch.empty((n_splits, pairs, width), dtype=torch.float32, device=x.device)
    out = torch.empty((rows, width), dtype=torch.bfloat16, device=x.device)
    _s3_split_expert_kernel[(experts * n_tblocks * n_splits,)](
        x, w13, w2, ids_flat, part, pairs, width, n, top_k, n_splits, n_tblocks,
        x.stride(0), w13.stride(0), w13.stride(1), w2.stride(0), w2.stride(1),
        BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, BLOCK_K2=BLOCK_K2, BLOCK_T=BLOCK_T, P_PAD=P_PAD,
        num_warps=num_warps, num_stages=num_stages,
    )  # fmt: skip
    _s3_split_combine_kernel[(rows, triton.cdiv(width, BLOCK_C))](
        part, weights_flat, out, pairs, width, top_k, n_splits, out.stride(0),
        TOPK_P2=triton.next_power_of_2(top_k), BLOCK_C=BLOCK_C, num_warps=4,
    )  # fmt: skip
    return out
