"""moe_decode: one program per hit expert streams that expert's w13, then its w2, once for all of its tokens.

program e scans topk_ids for its (token, slot) pairs (no sort, no alignment kernel); an idle expert's program finds no
pairs and ends. for each block of up to BLOCK_T pairs (one block at m <= 64 unless the expert draws more than BLOCK_T
pairs) it runs two pipelined loops:
  1. over (intermediate chunk, hidden step): the gate and up tiles of the chunk against the pairs' x columns, fp32
     accumulators. at a chunk's last hidden step it applies stock's roundings (gemm1 stores bf16; the tanh-form gelu of
     the bf16 gate is rounded to bf16, multiplied by the bf16 up in fp32 and rounded to bf16) and stores the chunk in
     the pairs' rows of a small scratch, stock's intermediate cache 2 (240 x 352 bf16 at m = 30).
  2. after a barrier inside the program, over (hidden block, intermediate chunk): w2 tiles against those rows. at a
     block's last chunk each pair's fp32 sum is multiplied by its routed weight and stored as bf16, stock's cache 3.
the loops are flattened, so the loads of the next chunk are already in flight while a chunk's epilogue runs, and every
weight tile is BLOCK_K (or BLOCK_N) contiguous bf16 values per row. a second kernel adds each token's top-k slots in
slot order in fp32 and rounds once (stock's moe_sum). no state, two launches.

products: tl.dot takes the bf16 tiles widened to fp32 at tf32 input precision. tf32 keeps 10 mantissa bits and a bf16
value has 7, so every product is exact, as in a bf16 mma, and the sums are fp32 (triton's cpu interpreter multiplies
bf16 dot operands as raw 16-bit integers). every bf16 rounding is round-to-nearest-even written on the fp32 bits.
"""

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "s1-stream-experts"
BUILDS_ON: list[str] = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): expert-indexed weight tile "
    "pointers, fp32 accumulator times the routed weight before the bf16 store",
    "vLLM v0.32.0 gelu_tanh_and_mul and moe_sum (csrc/activation_kernels.cu, csrc/moe/moe_align_sum_kernels.cu): "
    "tanh-form GELU constants, bf16 roundings of the gemm1 output, of the gelu of the gate and of the product; the "
    "top-k slots added in slot order",
    "Triton tutorial 09-persistent-matmul (python/tutorials/09-persistent-matmul.py): one flattened loop over "
    "(tile, k step) with the tile epilogue under a last-k-step branch, so loads run ahead across tile boundaries",
    "PyTorch c10/util/BFloat16.h round_to_nearest_even: fp32 to bf16 rounding on the fp32 bits",
]
# BLOCK_T: pairs a program holds at once (the mma's narrow side); BLOCK_N: intermediate columns per chunk; BLOCK_K /
# BLOCK_K2: hidden columns per step of the first gemm / hidden rows per block of the second; FLAT: one flattened loop
# per gemm (True) or a chunk loop around a hidden loop (False)
CONFIGS: list[dict] = [
    {"BLOCK_T": 16, "BLOCK_N": 64, "BLOCK_K": 128, "BLOCK_K2": 256, "FLAT": True, "num_warps": 4, "num_stages": 4},
    {"BLOCK_T": 16, "BLOCK_N": 64, "BLOCK_K": 128, "BLOCK_K2": 128, "FLAT": True, "num_warps": 8, "num_stages": 4},
    {"BLOCK_T": 32, "BLOCK_N": 64, "BLOCK_K": 128, "BLOCK_K2": 256, "FLAT": True, "num_warps": 4, "num_stages": 4},
    {"BLOCK_T": 16, "BLOCK_N": 64, "BLOCK_K": 128, "BLOCK_K2": 128, "FLAT": False, "num_warps": 4, "num_stages": 3},
]
# (token, slot) pairs a program scans: 64 tokens x top-8, fixed so it never depends on the batch
P_PAD = 512
# hidden columns a slot-sum program adds
BLOCK_C = 256


@triton.jit
def _s1_bf16_rne(x):
    """x rounded to the nearest bf16 (ties to even), kept in fp32: on the fp32 bits, since the cpu interpreter's own
    fp32 -> bf16 cast truncates. a value this returns casts to bf16 exactly."""
    bits = x.to(tl.uint32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _s1_gelu_tanh_mul(acc_gate, acc_up):
    """stock's gemm1 store and gelu_tanh_and_mul on fp32 accumulators. 0.5 * g * (1 + tanh(z)) == g / (1 + exp(-2z)):
    the same function, without the cancellation of 1 + tanh(z) at negative z; it saturates to g or -0.0, never nan."""
    gate = _s1_bf16_rne(acc_gate)
    up = _s1_bf16_rne(acc_up)
    inner = 0.7978845608028654 * (gate + 0.044715 * (gate * gate * gate))
    gelu = _s1_bf16_rne(gate / (1.0 + tl.exp(-2.0 * inner)))
    return _s1_bf16_rne(gelu * up)


@triton.jit
def _s1_stream_expert_kernel(x_ptr, w13_ptr, w2_ptr, rw_ptr, ids_ptr, act_ptr, y_ptr, n_pairs, top_k, N, K,
                             stride_xm, stride_w13e, stride_w13n, stride_w2e, stride_w2k,
                             BLOCK_T: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                             BLOCK_K2: tl.constexpr, FLAT: tl.constexpr, P_PAD: tl.constexpr):  # fmt: skip
    expert = tl.program_id(0)

    # the expert's pairs in ascending pair order: the r-th match is the pair whose inclusive match count is r + 1
    offs_p = tl.arange(0, P_PAD)
    ids = tl.load(ids_ptr + offs_p, mask=offs_p < n_pairs, other=-1)
    match = (ids == expert).to(tl.int32)
    count = tl.sum(match, axis=0)
    rank = tl.where(match != 0, tl.cumsum(match, axis=0) - 1, -1)

    expert64 = expert.to(tl.int64)
    gate_base = w13_ptr + expert64 * stride_w13e
    up_base = gate_base + N * stride_w13n
    w2_base = w2_ptr + expert64 * stride_w2e
    n_chunks = tl.cdiv(N, BLOCK_N)
    k_steps = tl.cdiv(K, BLOCK_K)
    k2_blocks = tl.cdiv(K, BLOCK_K2)
    arange_t = tl.arange(0, BLOCK_T)
    arange_n = tl.arange(0, BLOCK_N)
    arange_k = tl.arange(0, BLOCK_K)
    arange_k2 = tl.arange(0, BLOCK_K2)

    for t0 in range(0, count, BLOCK_T):
        r = t0 + arange_t
        pair = tl.sum(tl.where(rank[None, :] == r[:, None], offs_p[None, :], 0), axis=1)
        valid = r < count
        token = pair // top_k
        route = tl.load(rw_ptr + pair, mask=valid, other=0.0)
        x_cols = x_ptr + token[None, :].to(tl.int64) * stride_xm
        act_cols = act_ptr + pair[None, :].to(tl.int64) * N
        y_cols = y_ptr + pair[None, :].to(tl.int64) * K

        # gemm1 with the weight rows as the wide side: [BLOCK_N, BLOCK_K] of gate and of up against [BLOCK_K, BLOCK_T]
        # gathered x columns, fp32 accumulators over the full hidden width
        if FLAT:
            acc_gate = tl.zeros((BLOCK_N, BLOCK_T), dtype=tl.float32)
            acc_up = tl.zeros((BLOCK_N, BLOCK_T), dtype=tl.float32)
            for step in range(0, n_chunks * k_steps):
                chunk = step // k_steps
                kstep = step - chunk * k_steps
                offs_n = chunk * BLOCK_N + arange_n
                offs_k = kstep * BLOCK_K + arange_k
                n_ok = offs_n < N
                k_ok = offs_k < K
                xt = tl.load(x_cols + offs_k[:, None], mask=k_ok[:, None] & valid[None, :], other=0.0)
                w_off = offs_n[:, None] * stride_w13n + offs_k[None, :]
                w_mask = n_ok[:, None] & k_ok[None, :]
                wg = tl.load(gate_base + w_off, mask=w_mask, other=0.0)
                wu = tl.load(up_base + w_off, mask=w_mask, other=0.0)
                acc_gate = tl.dot(wg.to(tl.float32), xt.to(tl.float32), acc_gate, input_precision="tf32")
                acc_up = tl.dot(wu.to(tl.float32), xt.to(tl.float32), acc_up, input_precision="tf32")
                if kstep == k_steps - 1:
                    act = _s1_gelu_tanh_mul(acc_gate, acc_up)
                    tl.store(act_cols + offs_n[:, None], act.to(tl.bfloat16), mask=n_ok[:, None] & valid[None, :])
                    acc_gate = tl.zeros((BLOCK_N, BLOCK_T), dtype=tl.float32)
                    acc_up = tl.zeros((BLOCK_N, BLOCK_T), dtype=tl.float32)
        else:
            for chunk in range(0, n_chunks):
                offs_n = chunk * BLOCK_N + arange_n
                n_ok = offs_n < N
                acc_gate = tl.zeros((BLOCK_N, BLOCK_T), dtype=tl.float32)
                acc_up = tl.zeros((BLOCK_N, BLOCK_T), dtype=tl.float32)
                for kstep in range(0, k_steps):
                    offs_k = kstep * BLOCK_K + arange_k
                    k_ok = offs_k < K
                    xt = tl.load(x_cols + offs_k[:, None], mask=k_ok[:, None] & valid[None, :], other=0.0)
                    w_off = offs_n[:, None] * stride_w13n + offs_k[None, :]
                    w_mask = n_ok[:, None] & k_ok[None, :]
                    wg = tl.load(gate_base + w_off, mask=w_mask, other=0.0)
                    wu = tl.load(up_base + w_off, mask=w_mask, other=0.0)
                    acc_gate = tl.dot(wg.to(tl.float32), xt.to(tl.float32), acc_gate, input_precision="tf32")
                    acc_up = tl.dot(wu.to(tl.float32), xt.to(tl.float32), acc_up, input_precision="tf32")
                act = _s1_gelu_tanh_mul(acc_gate, acc_up)
                tl.store(act_cols + offs_n[:, None], act.to(tl.bfloat16), mask=n_ok[:, None] & valid[None, :])

        # the second gemm reads activation columns other threads of this program wrote
        tl.debug_barrier()

        # gemm2: [BLOCK_K2, BLOCK_N] of w2 against the [BLOCK_N, BLOCK_T] activation (bf16 values, exact in tf32). each
        # (pair, hidden block) of cache 3 is written by exactly one program, once
        if FLAT:
            acc = tl.zeros((BLOCK_K2, BLOCK_T), dtype=tl.float32)
            for step in range(0, k2_blocks * n_chunks):
                kblock = step // n_chunks
                chunk = step - kblock * n_chunks
                offs_n = chunk * BLOCK_N + arange_n
                offs_k = kblock * BLOCK_K2 + arange_k2
                n_ok = offs_n < N
                k_ok = offs_k < K
                at = tl.load(act_cols + offs_n[:, None], mask=n_ok[:, None] & valid[None, :], other=0.0)
                w2t = tl.load(w2_base + offs_k[:, None] * stride_w2k + offs_n[None, :],
                              mask=k_ok[:, None] & n_ok[None, :], other=0.0)  # fmt: skip
                acc = tl.dot(w2t.to(tl.float32), at.to(tl.float32), acc, input_precision="tf32")
                if chunk == n_chunks - 1:
                    y = _s1_bf16_rne(acc * route[None, :])
                    tl.store(y_cols + offs_k[:, None], y.to(tl.bfloat16), mask=k_ok[:, None] & valid[None, :])
                    acc = tl.zeros((BLOCK_K2, BLOCK_T), dtype=tl.float32)
        else:
            for kblock in range(0, k2_blocks):
                offs_k = kblock * BLOCK_K2 + arange_k2
                k_ok = offs_k < K
                acc = tl.zeros((BLOCK_K2, BLOCK_T), dtype=tl.float32)
                for chunk in range(0, n_chunks):
                    offs_n = chunk * BLOCK_N + arange_n
                    n_ok = offs_n < N
                    at = tl.load(act_cols + offs_n[:, None], mask=n_ok[:, None] & valid[None, :], other=0.0)
                    w2t = tl.load(w2_base + offs_k[:, None] * stride_w2k + offs_n[None, :],
                                  mask=k_ok[:, None] & n_ok[None, :], other=0.0)  # fmt: skip
                    acc = tl.dot(w2t.to(tl.float32), at.to(tl.float32), acc, input_precision="tf32")
                y = _s1_bf16_rne(acc * route[None, :])
                tl.store(y_cols + offs_k[:, None], y.to(tl.bfloat16), mask=k_ok[:, None] & valid[None, :])


@triton.jit
def _s1_slot_sum_kernel(y_ptr, out_ptr, K, top_k, stride_om, BLOCK_C: tl.constexpr):
    """stock's moe_sum: a token's top-k bf16 slots added in slot order in fp32, rounded to bf16 once."""
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    k_ok = offs < K
    rows = y_ptr + token.to(tl.int64) * top_k * K + offs
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for slot in range(0, top_k):
        acc += tl.load(rows + slot * K, mask=k_ok, other=0.0).to(tl.float32)
    tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, _s1_bf16_rne(acc).to(tl.bfloat16), mask=k_ok)


def run(inputs: dict, state, BLOCK_T: int = 16, BLOCK_N: int = 64, BLOCK_K: int = 128, BLOCK_K2: int = 128,
        FLAT: bool = True, num_warps: int = 4, num_stages: int = 4) -> torch.Tensor:  # fmt: skip
    x, w13, w2 = inputs["x"], inputs["w13"], inputs["w2"]
    ids, weights = inputs["topk_ids"], inputs["topk_weights"]
    rows, width = x.shape
    experts, n = w13.shape[0], w2.shape[2]
    top_k = ids.shape[1]
    pairs = rows * top_k
    assert pairs <= P_PAD and x.stride(1) == 1 and w13.stride(2) == 1 and w2.stride(2) == 1
    ids_flat = ids.contiguous().view(-1)
    weights_flat = weights.contiguous().view(-1)
    act = torch.empty((pairs, n), dtype=torch.bfloat16, device=x.device)
    slots = torch.empty((pairs, width), dtype=torch.bfloat16, device=x.device)
    out = torch.empty((rows, width), dtype=torch.bfloat16, device=x.device)
    _s1_stream_expert_kernel[(experts,)](
        x, w13, w2, weights_flat, ids_flat, act, slots, pairs, top_k, n, width,
        x.stride(0), w13.stride(0), w13.stride(1), w2.stride(0), w2.stride(1),
        BLOCK_T=BLOCK_T, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, BLOCK_K2=BLOCK_K2, FLAT=FLAT, P_PAD=P_PAD,
        num_warps=num_warps, num_stages=num_stages,
    )  # fmt: skip
    _s1_slot_sum_kernel[(rows, triton.cdiv(width, BLOCK_C))](
        slots, out, width, top_k, out.stride(0), BLOCK_C=BLOCK_C, num_warps=4,
    )  # fmt: skip
    return out
