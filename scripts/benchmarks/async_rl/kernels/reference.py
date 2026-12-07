"""fp32 truth for the targets, and the bf16 roundings of vllm 0.32.0's stock path for the moe and dense ones.

moe_decode: vllm's fused_experts for gemma 4 (`vllm/model_executor/models/gemma4.py`, FusedMoE with activation
"gelu_tanh"): out[m] = sum_j w[m, j] * w2[e] @ (gelu_tanh(gate) * up), e = ids[m, j], where w13[e] stacks gate on
rows [0, n) and up on rows [n, 2n) (GeluAndMul takes the first half as the gate). The routing weights already carry
the renormalized softmax and the per-expert scale (gemma4_routing_function_torch).

vocab_pass: the sampler's work per decode row as the rollouts reach it (`vllm/v1/worker/gpu/sample/sampler.py`).
every rollout request carries a thinking-token budget, so the sampler copies the batch's logits to fp32 and runs the
logits processors, the thinking budget among them, which writes 1e9 into the forced end token of a row whose budget
ran out (`sample/thinking_budget.py:365`). on those processed fp32 logits it samples with gumbel_sample at
apply_temperature=False (`sampler.py:346-355`): rows of temperature 0 take the plain argmax, the others the argmax
after vllm's murmur3 gumbel noise keyed by (the request's seed, the row's position, the token id); the request is the
row's entry in idx_mapping. logprobs mode is processed: the sampled token's fp32 log-softmax and its rank (the count
of logits >= its logit) are read from the same processed logits (`logprob.py:84-108,173-181`). the logits before
processing are the model's bf16 output after the final softcap, three bf16 torch ops
(`vllm/model_executor/layers/logits_processor.py:113-116`).
"""

import torch

M32 = 0xFFFFFFFF


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(x, approximate="tanh")


def moe_decode_ref(x, w13, w2, topk_weights, topk_ids) -> torch.Tensor:
    """fp32 math of the expert block, every product and sum in fp32."""
    n = w2.shape[2]
    xf = x.float()
    out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
    ids = topk_ids.long()
    for expert in torch.unique(ids).tolist():
        rows, slots = (ids == expert).nonzero(as_tuple=True)
        h = xf[rows] @ w13[expert].float().t()
        a = gelu_tanh(h[:, :n]) * h[:, n:]
        y = a @ w2[expert].float().t()
        out.index_add_(0, rows, y * topk_weights[rows, slots].float().unsqueeze(1))
    return out


def moe_decode_stock_roundings(x, w13, w2, topk_weights, topk_ids) -> torch.Tensor:
    """the stock triton path's roundings, a cpu stand-in for stock's error when no gpu is at hand. the first gemm
    accumulates in fp32 and stores bf16; gelu_tanh_and_mul returns the gelu of the gate as bf16 before it multiplies
    the up half in fp32, then stores the product as bf16 (`csrc/activation_kernels.cu:44`); the second gemm's fp32
    accumulator takes the routed weight before its bf16 store; moe_sum adds the top-k slots in slot order in fp32."""
    rows_total, width = x.shape
    n, top_k = w2.shape[2], topk_ids.shape[1]
    slots = torch.zeros(rows_total, top_k, width, dtype=torch.bfloat16, device=x.device)
    ids = topk_ids.long()
    for expert in torch.unique(ids).tolist():
        rows, picked = (ids == expert).nonzero(as_tuple=True)
        h = (x[rows].float() @ w13[expert].float().t()).to(torch.bfloat16).float()
        gate = gelu_tanh(h[:, :n]).to(torch.bfloat16).float()
        a = (gate * h[:, n:]).to(torch.bfloat16).float()
        y = (a @ w2[expert].float().t()) * topk_weights[rows, picked].float().unsqueeze(1)
        slots[rows, picked] = y.to(torch.bfloat16)
    out = torch.zeros(rows_total, width, dtype=torch.float32, device=x.device)
    for slot in range(top_k):
        out += slots[:, slot].float()
    return out.to(torch.bfloat16)


def dense_ref(x, w) -> torch.Tensor:
    """fp32 math of one projection: x @ w^T."""
    return x.float() @ w.float().t()


def dense_stock_roundings(x, w) -> torch.Tensor:
    """cublas's roundings, the cpu stand-in for stock's error: an fp32 accumulator stored as bf16."""
    return dense_ref(x, w).to(torch.bfloat16)


def dense_mlp_ref(x, w13, w2) -> torch.Tensor:
    """fp32 math of the dense mlp (vllm's Gemma4MLP: MergedColumnParallelLinear gate_up, GeluAndMul("tanh"), down)."""
    n = w2.shape[1]
    h = x.float() @ w13.float().t()
    return (gelu_tanh(h[:, :n]) * h[:, n:]) @ w2.float().t()


def dense_mlp_stock_roundings(x, w13, w2) -> torch.Tensor:
    """stock's roundings: gate_up stored as bf16, the gelu of the gate as bf16 times up in fp32 stored as bf16
    (csrc/activation_kernels.cu:44, as in the moe stand-in), down stored as bf16."""
    n = w2.shape[1]
    h = (x.float() @ w13.float().t()).to(torch.bfloat16).float()
    gate = gelu_tanh(h[:, :n]).to(torch.bfloat16).float()
    a = (gate * h[:, n:]).to(torch.bfloat16).float()
    return (a @ w2.float().t()).to(torch.bfloat16)


def _mul32(value: torch.Tensor, constant: int) -> torch.Tensor:
    """value * constant mod 2**32 for value in [0, 2**32), split so no int64 product overflows."""
    low = value * (constant & 0xFFFF)
    high = ((value * (constant >> 16)) & 0xFFFF) << 16
    return (low + high) & M32


def _rotl32(value: torch.Tensor, shift: int) -> torch.Tensor:
    return ((value << shift) & M32) | (value >> (32 - shift))


def _mix(h: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    key = _mul32(key, 0xCC9E2D51)
    key = _rotl32(key, 15)
    key = _mul32(key, 0x1B873593)
    h = h ^ key
    h = _rotl32(h, 13)
    return (h * 5 + 0xE6546B64) & M32


def _fmix32(h: torch.Tensor) -> torch.Tensor:
    h = h ^ (h >> 16)
    h = _mul32(h, 0x85EBCA6B)
    h = h ^ (h >> 13)
    h = _mul32(h, 0xC2B2AE35)
    return h ^ (h >> 16)


def murmur3_hash32(seed: torch.Tensor, pos: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """vllm's murmur3_hash32 (domain 0) on int64 tensors holding uint32 values; seed and pos [m, 1], offset [1, v]."""
    h = torch.zeros(torch.broadcast_shapes(seed.shape, offset.shape), dtype=torch.int64, device=offset.device)
    h = _mix(h, (seed & M32).expand_as(h))
    h = _mix(h, ((seed >> 32) & M32).expand_as(h))
    h = _mix(h, (pos & M32).expand_as(h))
    h = _mix(h, (offset & M32).expand_as(h))
    return _fmix32(h ^ 16)


def murmur3_uniform32(seed: torch.Tensor, pos: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    random32 = murmur3_hash32(seed, pos, offset)
    hi16 = (random32 >> 16).to(torch.float32)
    lo16 = (random32 & 0xFFFF).to(torch.float32)
    return hi16 * 1.52587890625e-05 + (lo16 + 0.5) * 2.3283064365386963e-10


def log1p_neg_stable(value: torch.Tensor) -> torch.Tensor:
    polynomial = torch.full_like(value, 1.0 / 8.0)
    for coefficient in (1.0 / 7.0, 1.0 / 6.0, 1.0 / 5.0, 1.0 / 4.0, 1.0 / 3.0, 1.0 / 2.0, 1.0):
        polynomial = coefficient + value * polynomial
    series = -value * polynomial
    direct = torch.log(torch.clamp(1.0 - value, min=5.960464477539063e-08))
    return torch.where(value < 0.25, series, direct)


def gumbel_noise(seed: torch.Tensor, pos: torch.Tensor, vocab: int) -> torch.Tensor:
    """vllm's fp32 gumbel noise for every (row, token): seed (the row's request seed) and pos [m] int64."""
    keys = torch.arange(vocab, dtype=torch.int64, device=seed.device).unsqueeze(0)
    u = murmur3_uniform32(seed.long().unsqueeze(1), pos.long().unsqueeze(1), keys)
    return -torch.log(-log1p_neg_stable(u))


def softcap_bf16(logits_raw: torch.Tensor, cap: float) -> torch.Tensor:
    """the logits processor's softcap on a bf16 tensor: three ops, each rounding to bf16."""
    return torch.tanh(logits_raw / cap) * cap


def noised_scores(logits, idx_mapping, temperature, seed, pos) -> torch.Tensor:
    """the scores gumbel_sample takes the argmax of at apply_temperature=False: the processed logits, plus the noise
    on every row whose request has a nonzero temperature."""
    request = idx_mapping.long()
    noise = gumbel_noise(seed[request], pos, logits.shape[1])
    sampling = (temperature[request] != 0).unsqueeze(1)
    return torch.where(sampling, logits.float() + noise, logits.float())


def vocab_pass_ref(logits, idx_mapping, temperature, seed, pos) -> dict:
    """the sample, its log-prob (fp64 truth) and its rank, on processed fp32 logits."""
    scores = noised_scores(logits, idx_mapping, temperature, seed, pos)
    sampled = scores.argmax(dim=-1)
    truth = logits.double()
    logprob = truth.gather(1, sampled.unsqueeze(1)).squeeze(1) - torch.logsumexp(truth, dim=-1)
    rank = (logits >= logits.gather(1, sampled.unsqueeze(1))).sum(dim=-1)
    return {"sampled": sampled, "logprob": logprob, "rank": rank, "scores": scores}
