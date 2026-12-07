"""split-k expert block for decode, with the split combine and the activation folded into the second gemm.

four launches, every one with a fixed grid (cuda-graph safe):
  1. route: one program per expert lists its (token, slot) pairs p = m * top_k + j in ascending p, and counts them.
  2. gemm1, split over K: program (expert, n tile, k split) streams its slice of the gate rows and the matching up
     rows once for all the expert's tokens and writes fp32 partial sums. an idle expert's programs run no iteration.
  3. gemm2: program (output tile, expert). for each chunk of the intermediate width it adds the SPLIT fp32 partials
     of gate and up in split order 0..SPLIT-1 (a fixed order, no atomics), rounds both to bf16 as stock's gemm1 store
     does, takes gelu_tanh(gate) rounded to bf16, times up in fp32, rounded to bf16 (stock's gelu_tanh_and_mul), and
     feeds that bf16 chunk to the dot with the w2 tile. the routed weight multiplies the fp32 accumulator before the
     slot's bf16 store (stock's second gemm with MUL_ROUTED_WEIGHT). every output tile of an expert recomputes the
     same activation from the same partials in the same order, so the tiles agree bit for bit.
  4. slot sum: out[m] = sum_j y[m, j] in slot order in fp32, stored bf16 (stock's moe_sum).

the dots take bf16 tiles widened to fp32 at input_precision "tf32": a bf16 value has 8 significant bits and tf32 keeps
11, so the widening and the tf32 operand conversion are exact, every product of two such values is exact in fp32, and
the sum runs in the fp32 accumulator, as stock's bf16 mma does. every fp32 -> bf16 rounding goes through _rne_bf16,
round to nearest with ties to even (what cvt.rn.bf16.f32 does for finite values), written in integer ops so the
interpreter, which truncates in .to(tl.bfloat16), rounds as the gpu does.
"""

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "s2-splitk-fusedact"
BUILDS_ON: list[str] = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): per-expert tl.dot with fp32 "
    "accumulation, routed weight applied in fp32 before the bf16 store, moe_sum's slot-order sum",
    "vLLM v0.32.0 gelu_tanh_and_mul (csrc/activation_kernels.cu): tanh-form GELU constants, gate rounded to bf16 "
    "before the multiply",
    "split-K GEMM with a separate fixed-order reduction of the partials (CUTLASS parallel split-K, NVIDIA)",
    "fp32 -> bf16 round-to-nearest-even by integer bias (PyTorch c10/util/BFloat16.h round_to_nearest_even)",
]
CONFIGS: list[dict] = [
    {"block_m": 16, "block_n1": 32, "block_k1": 64, "split": 4, "block_o": 128, "block_n2": 32, "num_warps": 4,
     "num_stages": 3},
    {"block_m": 16, "block_n1": 32, "block_k1": 128, "split": 2, "block_o": 128, "block_n2": 32, "num_warps": 4,
     "num_stages": 3},
    {"block_m": 16, "block_n1": 32, "block_k1": 64, "split": 2, "block_o": 64, "block_n2": 64, "num_warps": 4,
     "num_stages": 4},
    {"block_m": 16, "block_n1": 64, "block_k1": 64, "split": 4, "block_o": 256, "block_n2": 32, "num_warps": 8,
     "num_stages": 3},
]  # fmt: skip

ROUTE_CHUNK = 256
SUM_BLOCK = 512


@triton.jit
def _rne_bf16(v):
    """fp32 rounded to the nearest bf16 value, ties to even, returned as fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _route_kernel(ids_ptr, s_im, s_ij, count_ptr, list_ptr, P, M, TOP_K, CHUNK: tl.constexpr):
    e = tl.program_id(0)
    running = e * 0
    for start in range(0, P, CHUNK):
        p = start + tl.arange(0, CHUNK)
        live = p < P
        ids = tl.load(ids_ptr + (p // TOP_K) * s_im + (p % TOP_K) * s_ij, mask=live, other=-1)
        hit = (ids == e).to(tl.int32)
        pos = running + tl.cumsum(hit, axis=0) - 1
        tl.store(list_ptr + e * M + pos, p, mask=hit > 0)
        running += tl.sum(hit, axis=0)
    tl.store(count_ptr + e, running)


@triton.jit
def _gemm1_splitk_kernel(x_ptr, s_xm, s_xk, w_ptr, s_we, s_wn, s_wk, count_ptr, list_ptr, part_ptr, P, M, N, K, TOP_K,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT: tl.constexpr):  # fmt: skip
    e = tl.program_id(0)
    nt = tl.program_id(1)
    s = tl.program_id(2)
    count = tl.load(count_ptr + e)
    k_chunk = tl.cdiv(tl.cdiv(K, BLOCK_K), SPLIT) * BLOCK_K
    k_lo = s * k_chunk
    k_hi = tl.minimum(K, k_lo + k_chunk)
    offs_n = nt * BLOCK_N + tl.arange(0, BLOCK_N)
    n_live = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    w_base = w_ptr + e.to(tl.int64) * s_we
    gate_ptrs = w_base + offs_n[None, :].to(tl.int64) * s_wn + offs_k[:, None] * s_wk
    up_ptrs = gate_ptrs + N * s_wn
    for tb in range(0, count, BLOCK_M):
        slot = tb + tl.arange(0, BLOCK_M)
        live = slot < count
        p = tl.load(list_ptr + e * M + slot, mask=live, other=0)
        token = (p // TOP_K).to(tl.int64)
        x_ptrs = x_ptr + token[:, None] * s_xm + offs_k[None, :] * s_xk
        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(k_lo, k_hi, BLOCK_K):
            k_live = (k + offs_k) < k_hi
            xa = tl.load(x_ptrs + k * s_xk, mask=live[:, None] & k_live[None, :], other=0.0).to(tl.float32)
            w_mask = k_live[:, None] & n_live[None, :]
            wg = tl.load(gate_ptrs + k * s_wk, mask=w_mask, other=0.0).to(tl.float32)
            wu = tl.load(up_ptrs + k * s_wk, mask=w_mask, other=0.0).to(tl.float32)
            acc_g = tl.dot(xa, wg, acc=acc_g, input_precision="tf32")
            acc_u = tl.dot(xa, wu, acc=acc_u, input_precision="tf32")
        rows = (s * P + p).to(tl.int64) * (2 * N)
        out_ptrs = part_ptr + rows[:, None] + offs_n[None, :]
        out_mask = live[:, None] & n_live[None, :]
        tl.store(out_ptrs, acc_g, mask=out_mask)
        tl.store(out_ptrs + N, acc_u, mask=out_mask)


@triton.jit
def _gemm2_act_kernel(part_ptr, w_ptr, s_we, s_wk, s_wn, tw_ptr, s_tm, s_tj, count_ptr, list_ptr, y_ptr, P, M, N, K,
                      TOP_K, BLOCK_M: tl.constexpr, BLOCK_O: tl.constexpr, BLOCK_N: tl.constexpr,
                      SPLIT: tl.constexpr):  # fmt: skip
    ot = tl.program_id(0)
    e = tl.program_id(1)
    count = tl.load(count_ptr + e)
    offs_o = ot * BLOCK_O + tl.arange(0, BLOCK_O)
    o_live = offs_o < K
    offs_n = tl.arange(0, BLOCK_N)
    w_ptrs = w_ptr + e.to(tl.int64) * s_we + offs_o[None, :].to(tl.int64) * s_wk + offs_n[:, None] * s_wn
    for tb in range(0, count, BLOCK_M):
        slot = tb + tl.arange(0, BLOCK_M)
        live = slot < count
        p = tl.load(list_ptr + e * M + slot, mask=live, other=0)
        part_ptrs = part_ptr + p.to(tl.int64)[:, None] * (2 * N) + offs_n[None, :]
        acc = tl.zeros((BLOCK_M, BLOCK_O), dtype=tl.float32)
        for n in range(0, N, BLOCK_N):
            n_live = (n + offs_n) < N
            a_mask = live[:, None] & n_live[None, :]
            gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for s in tl.static_range(SPLIT):
                src = part_ptrs + (s * P).to(tl.int64) * (2 * N) + n
                gate += tl.load(src, mask=a_mask, other=0.0)
                up += tl.load(src + N, mask=a_mask, other=0.0)
            g = _rne_bf16(gate)
            u = _rne_bf16(up)
            # gelu_tanh(g) = 0.5 * g * (1 + tanh(inner)) = g * sigmoid(2 * inner), the same function written through
            # 1 + tanh(z) = 2 / (1 + exp(-2z)), evaluated in fp32; it saturates to g or -0.0 at large |inner|, never nan
            inner = 0.7978845608028654 * (g + 0.044715 * (g * g * g))
            gelu = _rne_bf16(tl.math.div_rn(g, 1.0 + tl.exp(-2.0 * inner)))
            a = _rne_bf16(gelu * u)
            w = tl.load(w_ptrs + n * s_wn, mask=n_live[:, None] & o_live[None, :], other=0.0).to(tl.float32)
            acc = tl.dot(a, w, acc=acc, input_precision="tf32")
        weight = tl.load(tw_ptr + (p // TOP_K) * s_tm + (p % TOP_K) * s_tj, mask=live, other=0.0)
        y_ptrs = y_ptr + p.to(tl.int64)[:, None] * K + offs_o[None, :]
        tl.store(y_ptrs, _rne_bf16(acc * weight[:, None]).to(tl.bfloat16), mask=live[:, None] & o_live[None, :])


@triton.jit
def _slot_sum_kernel(y_ptr, out_ptr, K, TOP_K, BLOCK: tl.constexpr):
    m = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = offs < K
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for j in range(0, TOP_K):
        row = (m * TOP_K + j).to(tl.int64) * K
        acc += tl.load(y_ptr + row + offs, mask=live, other=0.0).to(tl.float32)
    tl.store(out_ptr + m.to(tl.int64) * K + offs, _rne_bf16(acc).to(tl.bfloat16), mask=live)


def run(inputs: dict, state, block_m: int = 16, block_n1: int = 32, block_k1: int = 64, split: int = 4,
        block_o: int = 128, block_n2: int = 32, num_warps: int = 4, num_stages: int = 3) -> torch.Tensor:  # fmt: skip
    x, w13, w2 = inputs["x"], inputs["w13"], inputs["w2"]
    weights, ids = inputs["topk_weights"], inputs["topk_ids"]
    m, k = x.shape
    experts, n = w13.shape[0], w2.shape[2]
    top_k = ids.shape[1]
    pairs = m * top_k
    device = x.device
    count = torch.empty(experts, dtype=torch.int32, device=device)
    lists = torch.empty(experts * m, dtype=torch.int32, device=device)
    part = torch.empty(split * pairs * 2 * n, dtype=torch.float32, device=device)
    y = torch.empty(pairs * k, dtype=torch.bfloat16, device=device)
    out = torch.empty(m, k, dtype=torch.bfloat16, device=device)
    _route_kernel[(experts,)](ids, ids.stride(0), ids.stride(1), count, lists, pairs, m, top_k, CHUNK=ROUTE_CHUNK)
    _gemm1_splitk_kernel[(experts, triton.cdiv(n, block_n1), split)](
        x, x.stride(0), x.stride(1), w13, w13.stride(0), w13.stride(1), w13.stride(2), count, lists, part,
        pairs, m, n, k, top_k, BLOCK_M=block_m, BLOCK_N=block_n1, BLOCK_K=block_k1, SPLIT=split,
        num_warps=num_warps, num_stages=num_stages,
    )  # fmt: skip
    _gemm2_act_kernel[(triton.cdiv(k, block_o), experts)](
        part, w2, w2.stride(0), w2.stride(1), w2.stride(2), weights, weights.stride(0), weights.stride(1), count, lists,
        y, pairs, m, n, k, top_k, BLOCK_M=block_m, BLOCK_O=block_o, BLOCK_N=block_n2, SPLIT=split,
        num_warps=num_warps, num_stages=num_stages,
    )  # fmt: skip
    _slot_sum_kernel[(m, triton.cdiv(k, SUM_BLOCK))](y, out, k, top_k, BLOCK=SUM_BLOCK)
    return out
