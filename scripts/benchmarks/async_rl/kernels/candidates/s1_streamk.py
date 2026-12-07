"""moe_decode: a fixed grid of persistent programs splits the hit experts' streamed weights into equal shares.

the work is the hit experts in ascending id order, each cut into U = cdiv(N, BLOCK_N) units: a unit is BLOCK_N rows of
gate, the same rows of up and the matching BLOCK_N columns of w2. with A hit experts there are T = A * U units, and
program p of PROGRAMS takes units [p * T // PROGRAMS, (p + 1) * T // PROGRAMS): every program streams the same number
of weight bytes to within one unit, whatever the routing, and a fixed grid of one program per SM keeps every SM busy
(at m = 30, ~90 hit experts x 11 units over 132 programs is 7 or 8 units each). a program walks its range one expert
segment at a time; for a segment (expert e, chunks [c0, c1)) it scans topk_ids for e's (token, slot) pairs and runs
two pipelined loops, as one program per expert would:
  1. over (chunk, hidden step): gate and up tiles against the pairs' x columns, fp32 accumulators; at a chunk's last
     step stock's roundings (gemm1 stores bf16; the tanh-form gelu of the bf16 gate rounded to bf16, times the bf16 up
     in fp32, rounded to bf16) and a store into the pairs' rows of the activation scratch, columns of this chunk only.
  2. after a barrier inside the program, over (hidden block, chunk): w2 tiles against those columns; the fp32 sum of
     the segment's chunks is stored in the pairs' partial row for segment start c0.
every program derives A and the schedule from topk_ids alone (a histogram of the ids), so the second kernel knows
which partial rows exist: per token and hidden block it adds each slot's segment partials in chunk order in fp32,
multiplies by the routed weight and rounds to bf16 (stock's gemm2 store), then adds the slots in slot order in fp32 and
rounds once (stock's moe_sum). no state, two launches.

products: tl.dot takes the bf16 tiles widened to fp32 at tf32 input precision. tf32 keeps 10 mantissa bits and a bf16
value has 7, so every product is exact, as in a bf16 mma, and the sums are fp32 (triton's cpu interpreter multiplies
bf16 dot operands as raw 16-bit integers). every bf16 rounding is round-to-nearest-even written on the fp32 bits. the
histogram counts integers inside one program, so its result does not depend on order.
"""

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "s1-stream-experts-balanced"
BUILDS_ON: list[str] = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): expert-indexed weight tile "
    "pointers, fp32 accumulator times the routed weight before the bf16 store",
    "vLLM v0.32.0 gelu_tanh_and_mul and moe_sum (csrc/activation_kernels.cu, csrc/moe/moe_align_sum_kernels.cu): "
    "tanh-form GELU constants, bf16 roundings of the gemm1 output, of the gelu of the gate and of the product; the "
    "top-k slots added in slot order",
    "Stream-K, Osama et al., 'Stream-K: Work-centric Parallel Decomposition for Dense Matrix Multiplication on the GPU' "
    "(PPoPP 2023, arXiv:2301.03598): a fixed grid that splits the total work into equal contiguous shares, partial "
    "sums of split tiles fixed up afterwards",
    "Triton tutorial 09-persistent-matmul (python/tutorials/09-persistent-matmul.py): one flattened loop over "
    "(tile, k step) with the tile epilogue under a last-k-step branch, so loads run ahead across tile boundaries",
    "PyTorch c10/util/BFloat16.h round_to_nearest_even: fp32 to bf16 rounding on the fp32 bits",
]
# PROGRAMS: the fixed grid (132 = H200's SMs); BLOCK_T: pairs a program holds at once; BLOCK_N: intermediate columns
# per unit; BLOCK_K / BLOCK_K2: hidden columns per step of the first gemm / hidden rows per block of the second
CONFIGS: list[dict] = [
    {"PROGRAMS": 132, "BLOCK_T": 16, "BLOCK_N": 32, "BLOCK_K": 256, "BLOCK_K2": 256, "num_warps": 4, "num_stages": 4},
    {"PROGRAMS": 132, "BLOCK_T": 16, "BLOCK_N": 32, "BLOCK_K": 128, "BLOCK_K2": 256, "num_warps": 4, "num_stages": 5},
    {"PROGRAMS": 264, "BLOCK_T": 16, "BLOCK_N": 32, "BLOCK_K": 256, "BLOCK_K2": 256, "num_warps": 4, "num_stages": 3},
    {"PROGRAMS": 132, "BLOCK_T": 16, "BLOCK_N": 64, "BLOCK_K": 128, "BLOCK_K2": 256, "num_warps": 4, "num_stages": 4},
]
# (token, slot) pairs a program scans: 64 tokens x top-8, fixed so it never depends on the batch
P_PAD = 512
# experts per histogram block; more experts take more blocks
E_BLK = 128
# hidden columns a combine program adds
BLOCK_C = 256


@triton.jit
def _s1k_bf16_rne(x):
    """x rounded to the nearest bf16 (ties to even), kept in fp32: on the fp32 bits, since the cpu interpreter's own
    fp32 -> bf16 cast truncates. a value this returns casts to bf16 exactly."""
    bits = x.to(tl.uint32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _s1k_gelu_tanh_mul(acc_gate, acc_up):
    """stock's gemm1 store and gelu_tanh_and_mul on fp32 accumulators. 0.5 * g * (1 + tanh(z)) == g / (1 + exp(-2z)):
    the same function, without the cancellation of 1 + tanh(z) at negative z; it saturates to g or -0.0, never nan."""
    gate = _s1k_bf16_rne(acc_gate)
    up = _s1k_bf16_rne(acc_up)
    inner = 0.7978845608028654 * (gate + 0.044715 * (gate * gate * gate))
    gelu = _s1k_bf16_rne(gate / (1.0 + tl.exp(-2.0 * inner)))
    return _s1k_bf16_rne(gelu * up)


@triton.jit
def _s1k_present(ids, valid_p, e0, E_BLK: tl.constexpr):
    """1 for each expert in [e0, e0 + E_BLK) that some (token, slot) pair routes to, else 0."""
    shifted = ids - e0
    ok = valid_p & (shifted >= 0) & (shifted < E_BLK)
    return (tl.histogram(tl.where(ok, shifted, 0), E_BLK, mask=ok) > 0).to(tl.int32)


@triton.jit
def _s1k_expert_at(ids, valid_p, E, a, E_BLK: tl.constexpr):
    """the id of the a-th hit expert in ascending id order (0 when a is out of range), and the number of hit experts."""
    found = a * 0
    total = a * 0
    for e0 in range(0, E, E_BLK):
        present = _s1k_present(ids, valid_p, e0, E_BLK)
        rank = total + tl.cumsum(present, axis=0) - 1
        found += tl.sum(tl.where((present != 0) & (rank == a), e0 + tl.arange(0, E_BLK), 0), axis=0)
        total += tl.sum(present, axis=0)
    return found, total


@triton.jit
def _s1k_rank_of(ids, valid_p, E, e, E_BLK: tl.constexpr):
    """expert e's position among the hit experts in ascending id order, and the number of hit experts."""
    rank = e * 0
    total = e * 0
    for e0 in range(0, E, E_BLK):
        present = _s1k_present(ids, valid_p, e0, E_BLK)
        rank += tl.sum(tl.where(e0 + tl.arange(0, E_BLK) < e, present, 0), axis=0)
        total += tl.sum(present, axis=0)
    return rank, total


@triton.jit
def _s1k_owner(v, T, G):
    """the program whose unit range [p * T // G, (p + 1) * T // G) holds unit v: the largest p with p * T // G <= v."""
    return ((v + 1) * G + T - 1) // T - 1


@triton.jit
def _s1k_stream_kernel(x_ptr, w13_ptr, w2_ptr, ids_ptr, act_ptr, part_ptr, n_pairs, top_k, N, K, E, G,
                       stride_xm, stride_w13e, stride_w13n, stride_w2e, stride_w2k,
                       BLOCK_T: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_K2: tl.constexpr,
                       P_PAD: tl.constexpr, E_BLK: tl.constexpr):  # fmt: skip
    pid = tl.program_id(0)
    offs_p = tl.arange(0, P_PAD)
    valid_p = offs_p < n_pairs
    ids = tl.load(ids_ptr + offs_p, mask=valid_p, other=-1)
    _, hit_experts = _s1k_expert_at(ids, valid_p, E, pid * 0 - 1, E_BLK)
    U = tl.cdiv(N, BLOCK_N)
    T = hit_experts * U
    end = ((pid + 1) * T) // G
    k_steps = tl.cdiv(K, BLOCK_K)
    k2_blocks = tl.cdiv(K, BLOCK_K2)
    arange_t = tl.arange(0, BLOCK_T)
    arange_n = tl.arange(0, BLOCK_N)
    arange_k = tl.arange(0, BLOCK_K)
    arange_k2 = tl.arange(0, BLOCK_K2)

    u = (pid * T) // G
    while u < end:
        # one segment: the a-th hit expert's chunks [c0, c1) that fall in this program's range
        a = u // U
        c0 = u - a * U
        nc = tl.minimum(U - c0, end - u)
        expert, _ = _s1k_expert_at(ids, valid_p, E, a, E_BLK)
        expert64 = expert.to(tl.int64)
        gate_base = w13_ptr + expert64 * stride_w13e
        up_base = gate_base + N * stride_w13n
        w2_base = w2_ptr + expert64 * stride_w2e

        # the expert's pairs in ascending pair order: the r-th match is the pair whose inclusive match count is r + 1
        match = (ids == expert).to(tl.int32)
        count = tl.sum(match, axis=0)
        rank = tl.where(match != 0, tl.cumsum(match, axis=0) - 1, -1)
        for t0 in range(0, count, BLOCK_T):
            r = t0 + arange_t
            pair = tl.sum(tl.where(rank[None, :] == r[:, None], offs_p[None, :], 0), axis=1)
            valid = r < count
            token = pair // top_k
            x_cols = x_ptr + token[None, :].to(tl.int64) * stride_xm
            act_cols = act_ptr + pair[None, :].to(tl.int64) * N
            part_cols = part_ptr + (pair[None, :] * U + c0).to(tl.int64) * K

            # gemm1 with the weight rows as the wide side: [BLOCK_N, BLOCK_K] of gate and of up against
            # [BLOCK_K, BLOCK_T] gathered x columns, fp32 accumulators over the full hidden width
            acc_gate = tl.zeros((BLOCK_N, BLOCK_T), dtype=tl.float32)
            acc_up = tl.zeros((BLOCK_N, BLOCK_T), dtype=tl.float32)
            for step in range(0, nc * k_steps):
                local = step // k_steps
                kstep = step - local * k_steps
                offs_n = (c0 + local) * BLOCK_N + arange_n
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
                    act = _s1k_gelu_tanh_mul(acc_gate, acc_up)
                    tl.store(act_cols + offs_n[:, None], act.to(tl.bfloat16), mask=n_ok[:, None] & valid[None, :])
                    acc_gate = tl.zeros((BLOCK_N, BLOCK_T), dtype=tl.float32)
                    acc_up = tl.zeros((BLOCK_N, BLOCK_T), dtype=tl.float32)

            # the second gemm reads activation columns other threads of this program wrote
            tl.debug_barrier()

            # gemm2 on the segment's columns: [BLOCK_K2, BLOCK_N] of w2 against the [BLOCK_N, BLOCK_T] activation
            # (bf16 values, exact in tf32); each (pair, segment start, hidden block) partial is written once
            acc = tl.zeros((BLOCK_K2, BLOCK_T), dtype=tl.float32)
            for step in range(0, k2_blocks * nc):
                kblock = step // nc
                local = step - kblock * nc
                offs_n = (c0 + local) * BLOCK_N + arange_n
                offs_k = kblock * BLOCK_K2 + arange_k2
                n_ok = offs_n < N
                k_ok = offs_k < K
                at = tl.load(act_cols + offs_n[:, None], mask=n_ok[:, None] & valid[None, :], other=0.0)
                w2t = tl.load(w2_base + offs_k[:, None] * stride_w2k + offs_n[None, :],
                              mask=k_ok[:, None] & n_ok[None, :], other=0.0)  # fmt: skip
                acc = tl.dot(w2t.to(tl.float32), at.to(tl.float32), acc, input_precision="tf32")
                if local == nc - 1:
                    tl.store(part_cols + offs_k[:, None], acc, mask=k_ok[:, None] & valid[None, :])
                    acc = tl.zeros((BLOCK_K2, BLOCK_T), dtype=tl.float32)
        u += nc


@triton.jit
def _s1k_combine_kernel(part_ptr, rw_ptr, ids_ptr, out_ptr, n_pairs, top_k, N, K, E, G, stride_om,
                        BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr, P_PAD: tl.constexpr,
                        E_BLK: tl.constexpr):  # fmt: skip
    """per token and hidden block: each slot's segment partials in chunk order in fp32, times the routed weight,
    rounded to bf16 (stock's gemm2 store); the slots in slot order in fp32, rounded once (stock's moe_sum)."""
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    k_ok = offs < K
    offs_p = tl.arange(0, P_PAD)
    valid_p = offs_p < n_pairs
    ids = tl.load(ids_ptr + offs_p, mask=valid_p, other=-1)
    U = tl.cdiv(N, BLOCK_N)
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for slot in range(0, top_k):
        pair = token * top_k + slot
        expert = tl.load(ids_ptr + pair)
        a, hit_experts = _s1k_rank_of(ids, valid_p, E, expert, E_BLK)
        T = hit_experts * U
        y = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for c in range(0, U):
            # a segment starts at chunk c when c is the expert's first chunk or a program's range starts there
            v = a * U + c
            starts = ((v == a * U) | ((_s1k_owner(v, T, G) * T) // G == v)).to(tl.int32)
            read = k_ok & ((offs * 0 + starts) != 0)
            y += tl.load(part_ptr + (pair * U + c).to(tl.int64) * K + offs, mask=read, other=0.0)
        weight = tl.load(rw_ptr + pair)
        acc += _s1k_bf16_rne(y * weight)
    tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, _s1k_bf16_rne(acc).to(tl.bfloat16), mask=k_ok)


def run(inputs: dict, state, PROGRAMS: int = 132, BLOCK_T: int = 16, BLOCK_N: int = 32, BLOCK_K: int = 256,
        BLOCK_K2: int = 256, num_warps: int = 4, num_stages: int = 4) -> torch.Tensor:  # fmt: skip
    x, w13, w2 = inputs["x"], inputs["w13"], inputs["w2"]
    ids, weights = inputs["topk_ids"], inputs["topk_weights"]
    rows, width = x.shape
    experts, n = w13.shape[0], w2.shape[2]
    top_k = ids.shape[1]
    pairs = rows * top_k
    assert pairs <= P_PAD and x.stride(1) == 1 and w13.stride(2) == 1 and w2.stride(2) == 1
    units = triton.cdiv(n, BLOCK_N)
    ids_flat = ids.contiguous().view(-1)
    weights_flat = weights.contiguous().view(-1)
    act = torch.empty((pairs, n), dtype=torch.bfloat16, device=x.device)
    # one fp32 row per (pair, chunk where a segment may start); only the rows of actual segment starts are written
    # and read
    part = torch.empty((pairs, units, width), dtype=torch.float32, device=x.device)
    out = torch.empty((rows, width), dtype=torch.bfloat16, device=x.device)
    _s1k_stream_kernel[(PROGRAMS,)](
        x, w13, w2, ids_flat, act, part, pairs, top_k, n, width, experts, PROGRAMS,
        x.stride(0), w13.stride(0), w13.stride(1), w2.stride(0), w2.stride(1),
        BLOCK_T=BLOCK_T, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, BLOCK_K2=BLOCK_K2, P_PAD=P_PAD, E_BLK=E_BLK,
        num_warps=num_warps, num_stages=num_stages,
    )  # fmt: skip
    _s1k_combine_kernel[(rows, triton.cdiv(width, BLOCK_C))](
        part, weights_flat, ids_flat, out, pairs, top_k, n, width, experts, PROGRAMS, out.stride(0),
        BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C, P_PAD=P_PAD, E_BLK=E_BLK, num_warps=4,
    )  # fmt: skip
    return out
