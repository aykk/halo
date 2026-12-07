"""seeded inputs at a shape, built on the device that runs them."""

import torch
from reference import softcap_bf16
from shapes import FINAL_LOGIT_SOFTCAP, REQUEST_SLOTS, DenseMlpShape, DenseShape, MoeShape, VocabShape

# the forced end token's logit the thinking budget writes
FORCED_LOGIT = 1.0e9


def _generator(device: str, seed: int) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def route(router_logits: torch.Tensor, top_k: int, per_expert_scale: torch.Tensor):
    """gemma4_routing_function_torch: top-k of the logits, softmax over every expert renormalized over the top-k, times
    the per-expert scale."""
    _, ids = torch.topk(router_logits, k=top_k, dim=-1)
    probabilities = torch.softmax(router_logits.float(), dim=-1)
    picked = probabilities.gather(1, ids)
    weights = picked / picked.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    weights = weights * per_expert_scale[ids].float()
    return weights.float(), ids.to(torch.int32)


def moe_weights(shape: MoeShape, seed: int, device: str) -> dict:
    """weights at checkpoint-like scales; a new seed stands for the weights after a training step's push."""
    g = _generator(device, seed)
    w13 = (torch.randn(shape.experts, 2 * shape.n, shape.k, generator=g, device=device) * 0.02).to(torch.bfloat16)
    w2 = (torch.randn(shape.experts, shape.k, shape.n, generator=g, device=device) * 0.03).to(torch.bfloat16)
    return {"w13": w13, "w2": w2}


def dense_weights(shape: DenseShape, seed: int, device: str) -> dict:
    g = _generator(device, seed)
    return {"w": (torch.randn(shape.n, shape.k, generator=g, device=device) * 0.02).to(torch.bfloat16)}


def dense_inputs(shape: DenseShape, seed: int = 0, device: str = "cpu", weights: dict | None = None) -> dict:
    """unit-scale bf16 activations (a projection's input is rms-normed or an attention output) and the weight."""
    weights = weights if weights is not None else dense_weights(shape, seed + 7919, device)
    g = _generator(device, seed)
    return {"x": torch.randn(shape.m, shape.k, generator=g, device=device).to(torch.bfloat16)} | weights


def dense_mlp_weights(shape: DenseMlpShape, seed: int, device: str) -> dict:
    g = _generator(device, seed)
    w13 = (torch.randn(2 * shape.n, shape.k, generator=g, device=device) * 0.02).to(torch.bfloat16)
    w2 = (torch.randn(shape.k, shape.n, generator=g, device=device) * 0.03).to(torch.bfloat16)
    return {"w13": w13, "w2": w2}


def dense_mlp_inputs(shape: DenseMlpShape, seed: int = 0, device: str = "cpu", weights: dict | None = None) -> dict:
    weights = weights if weights is not None else dense_mlp_weights(shape, seed + 7919, device)
    g = _generator(device, seed)
    return {"x": torch.randn(shape.m, shape.k, generator=g, device=device).to(torch.bfloat16)} | weights


def moe_inputs(shape: MoeShape, seed: int = 0, device: str = "cpu", weights: dict | None = None,
               routing: str = "trained") -> dict:  # fmt: skip
    """bf16 activations of unit scale (the block's input is rms-normed) and routing. "trained" routes with a fixed
    per-expert popularity bias, so some experts draw more tokens than others; "concentrated" sends every token to the
    same 8 experts; "tail" puts the first and the last expert id in every row."""
    weights = weights if weights is not None else moe_weights(shape, seed + 7919, device)
    g = _generator(device, seed)
    x = torch.randn(shape.m, shape.k, generator=g, device=device).to(torch.bfloat16)
    popularity = torch.randn(shape.experts, generator=g, device=device) * 0.7
    router_logits = torch.randn(shape.m, shape.experts, generator=g, device=device) * 1.5 + popularity
    if routing == "concentrated":
        router_logits[:, torch.randperm(shape.experts, generator=g, device=device)[: shape.top_k]] += 100.0
    elif routing == "tail":
        router_logits[:, 0] += 100.0
        router_logits[:, shape.experts - 1] += 100.0
    per_expert_scale = 1.0 + 0.1 * torch.randn(shape.experts, generator=g, device=device)
    topk_weights, topk_ids = route(router_logits, shape.top_k, per_expert_scale)
    return {"x": x, "topk_weights": topk_weights, "topk_ids": topk_ids} | weights


def vocab_inputs(shape: VocabShape, seed: int = 0, device: str = "cpu", greedy: bool = False) -> dict:
    """processed fp32 logits as the rollouts reach the sampler, the request tables and the row positions.

    the bf16 lm-head logits are softcapped as the logits processor does and copied to fp32. even rows hold a few
    strong candidates, as a model writing code has; odd rows are flat, so the noise decides the sample and a candidate
    that draws other noise, or none, fails. every fourth row is forced (its end token at 1e9, as the thinking budget
    writes), one row holds an exact tie for its largest logit, one row holds -inf entries as a masking processor
    writes, and rows reach shuffled request slots whose seeds are signed int64. greedy sets temperature 0 on the slots
    of every third row from row 1 (rows the noise would decide) and on the tied row."""
    g = _generator(device, seed)
    raw = torch.randn(shape.m, shape.vocab, generator=g, device=device) * 2.5
    spikes = torch.randint(0, shape.vocab, (shape.m, 8), generator=g, device=device)
    boost = 8.0 + 12.0 * torch.rand(shape.m, 8, generator=g, device=device)
    boost[1::2] = 0.0
    raw[1::2] *= 0.4
    raw = raw.scatter_add(1, spikes, boost).to(torch.bfloat16)
    logits = softcap_bf16(raw, FINAL_LOGIT_SOFTCAP).float()
    if shape.m > 2:
        top = int(logits[2].argmax())
        twin = (top + 1 + int(torch.randint(0, shape.vocab - 1, (1,), generator=g, device=device))) % shape.vocab
        logits[2, twin] = logits[2, top].item()
    if shape.m > 1:
        masked = torch.rand(shape.vocab, generator=g, device=device) < 0.05
        masked[logits[1].argmax()] = False
        logits[1, masked] = float("-inf")
    forced = torch.arange(3, shape.m, 4, device=device)
    if forced.numel():
        ids = torch.randint(0, shape.vocab, (forced.numel(),), generator=g, device=device)
        logits[forced, ids] = FORCED_LOGIT
    slots = max(REQUEST_SLOTS, shape.m)
    mapping = torch.randperm(slots, generator=g, device=device)[: shape.m].to(torch.int32)
    temperature = torch.ones(slots, dtype=torch.float32, device=device)
    if greedy:
        temperature[mapping[1::3].long()] = 0.0
        temperature[mapping[2:3].long()] = 0.0
    return {
        "logits": logits,
        "idx_mapping": mapping,
        "temperature": temperature,
        "seed": torch.randint(-(2**62), 2**62, (slots,), generator=g, device=device, dtype=torch.int64),
        "pos": torch.randint(0, 8192, (shape.m,), generator=g, device=device, dtype=torch.int64),
    }
