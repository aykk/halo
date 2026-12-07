"""seeded inputs at a shape, built on the device that runs them."""

import torch
from shapes import FINAL_LOGIT_SOFTCAP, MoeShape, VocabShape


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


def moe_inputs(shape: MoeShape, seed: int = 0, device: str = "cpu") -> dict:
    """bf16 activations of unit scale (the block's input is rms-normed), weights at checkpoint-like scales, and routing
    with a fixed per-expert popularity bias, so some experts draw more tokens than others as in a trained router."""
    g = _generator(device, seed)
    x = torch.randn(shape.m, shape.k, generator=g, device=device).to(torch.bfloat16)
    w13 = (torch.randn(shape.experts, 2 * shape.n, shape.k, generator=g, device=device) * 0.02).to(torch.bfloat16)
    w2 = (torch.randn(shape.experts, shape.k, shape.n, generator=g, device=device) * 0.03).to(torch.bfloat16)
    popularity = torch.randn(shape.experts, generator=g, device=device) * 0.7
    router_logits = torch.randn(shape.m, shape.experts, generator=g, device=device) * 1.5 + popularity
    per_expert_scale = 1.0 + 0.1 * torch.randn(shape.experts, generator=g, device=device)
    topk_weights, topk_ids = route(router_logits, shape.top_k, per_expert_scale)
    return {"x": x, "w13": w13, "w2": w2, "topk_weights": topk_weights, "topk_ids": topk_ids}


def vocab_inputs(shape: VocabShape, seed: int = 0, device: str = "cpu") -> dict:
    """bf16 lm-head logits, the softcapped logits the sampler reads, and a per-row seed, position and temperature 1.0.
    even rows hold a few strong candidates, as a model writing code has; odd rows are flat, so the noise decides the
    sample and a candidate that draws other noise, or none, fails."""
    g = _generator(device, seed)
    raw = torch.randn(shape.m, shape.vocab, generator=g, device=device) * 2.5
    spikes = torch.randint(0, shape.vocab, (shape.m, 8), generator=g, device=device)
    boost = 8.0 + 12.0 * torch.rand(shape.m, 8, generator=g, device=device)
    boost[1::2] = 0.0
    raw[1::2] *= 0.4
    raw = raw.scatter_add(1, spikes, boost).to(torch.bfloat16)
    logits = torch.tanh(raw / FINAL_LOGIT_SOFTCAP) * FINAL_LOGIT_SOFTCAP
    return {
        "logits": logits,
        "logits_raw": raw,
        "softcap": FINAL_LOGIT_SOFTCAP,
        "seed": torch.randint(0, 2**62, (shape.m,), generator=g, device=device, dtype=torch.int64),
        "pos": torch.randint(0, 8192, (shape.m,), generator=g, device=device, dtype=torch.int64),
        "temperature": torch.ones(shape.m, dtype=torch.float32, device=device),
    }
