"""fp32 truth for the two targets, and the bf16 roundings of vllm 0.32.0's stock path for the moe one.

moe_decode: vllm's fused_experts for gemma 4 (`vllm/model_executor/models/gemma4.py`, FusedMoE with activation
"gelu_tanh"): out[m] = sum_j w[m, j] * w2[e] @ (gelu_tanh(gate) * up), e = ids[m, j], where w13[e] stacks gate on
rows [0, n) and up on rows [n, 2n) (GeluAndMul takes the first half as the gate). The routing weights already carry
the renormalized softmax and the per-expert scale (gemma4_routing_function_torch).

vocab_pass: what the server computes per decode row at temperature 1.0, top_p 1.0, logprobs 0
(`vllm/v1/worker/gpu/sample/{gumbel,logprob}.py`): the gumbel-max sample with vllm's murmur3 noise keyed by
(seed, pos, token id), the sampled token's log-softmax in fp32, and its rank (the count of logits >= its logit).
The logits are the model's bf16 output after the final softcap, applied as three bf16 torch ops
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
    """the stock triton path's roundings on cpu: each gemm accumulates in fp32 and stores bf16, the activation runs in
    fp32 and stores bf16, the routed weight multiplies the second gemm's fp32 accumulator, the top-k sum adds bf16
    rows in fp32. a cpu stand-in for stock's error when no gpu is at hand."""
    n = w2.shape[2]
    out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
    ids = topk_ids.long()
    for expert in torch.unique(ids).tolist():
        rows, slots = (ids == expert).nonzero(as_tuple=True)
        h = (x[rows].float() @ w13[expert].float().t()).to(torch.bfloat16).float()
        a = (gelu_tanh(h[:, :n]) * h[:, n:]).to(torch.bfloat16).float()
        y = (a @ w2[expert].float().t()) * topk_weights[rows, slots].float().unsqueeze(1)
        out.index_add_(0, rows, y.to(torch.bfloat16).float())
    return out.to(torch.bfloat16)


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
    """vllm's fp32 gumbel noise for every (row, token): seed and pos [m] int64."""
    keys = torch.arange(vocab, dtype=torch.int64, device=seed.device).unsqueeze(0)
    u = murmur3_uniform32(seed.long().unsqueeze(1), pos.long().unsqueeze(1), keys)
    return -torch.log(-log1p_neg_stable(u))


def softcap_bf16(logits_raw: torch.Tensor, cap: float) -> torch.Tensor:
    """the logits processor's softcap on a bf16 tensor: three ops, each rounding to bf16."""
    return torch.tanh(logits_raw / cap) * cap


def noised_scores(logits: torch.Tensor, seed, pos, temperature) -> torch.Tensor:
    scaled = logits.float() / temperature.float().unsqueeze(1)
    return scaled + gumbel_noise(seed, pos, logits.shape[1])


def vocab_pass_ref(logits, seed, pos, temperature) -> dict:
    """the sample, its log-prob (fp64 truth) and its rank; temperature > 0 for every row."""
    scores = noised_scores(logits, seed, pos, temperature)
    sampled = scores.argmax(dim=-1)
    processed = logits.double() / temperature.double().unsqueeze(1)
    logprob = processed.gather(1, sampled.unsqueeze(1)).squeeze(1) - torch.logsumexp(processed, dim=-1)
    chosen = logits.gather(1, sampled.unsqueeze(1))
    rank = (logits >= chosen).sum(dim=-1)
    return {"sampled": sampled, "logprob": logprob, "rank": rank, "scores": scores}
