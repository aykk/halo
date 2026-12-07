"""vllm 0.32.0's stock kernels for the two targets, called as the server calls them. gpu only: imports vllm lazily.

the server runs `--moe-backend triton` (hf_jobs/launch_aa.py), so the expert block is fused_experts on its triton
kernel, with the default tile config it logs for gemma 4 ("Using default MoE config"). the sampler takes the gumbel
path at top_p 1.0 and no top_k (`v1/worker/gpu/sample/sampler.py`), then compute_topk_scores' token log-prob and
rank kernels (`v1/worker/gpu/sample/logprob.py:84-108,173-181`).
"""

import contextlib
import importlib

import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.sample.logprob import _ranks_kernel, compute_token_logprobs


def _vllm_config_context():
    """a default vllm config for code that reads the current one; none where this build has no setter."""
    config = importlib.import_module("vllm.config")
    if not hasattr(config, "set_current_vllm_config"):
        return contextlib.nullcontext()
    return config.set_current_vllm_config(config.VllmConfig())


def stock_moe(x, w13, w2, topk_weights, topk_ids) -> torch.Tensor:
    with _vllm_config_context():
        return fused_experts(x, w13, w2, topk_weights, topk_ids, activation=MoEActivation.from_str("gelu_tanh"))


def stock_softcap(logits_raw: torch.Tensor, cap: float) -> torch.Tensor:
    """the logits processor's three ops."""
    logits = logits_raw / cap
    logits = torch.tanh(logits)
    return logits * cap


def stock_vocab(logits, seed, pos, temperature) -> dict:
    rows, vocab = logits.shape
    mapping = torch.arange(rows, dtype=torch.int32, device=logits.device)
    sampled = gumbel_sample(logits, mapping, temperature, seed, pos, apply_temperature=True, is_drafting=False)
    logprob = compute_token_logprobs(logits, sampled.unsqueeze(1)).squeeze(1)
    rank = torch.empty(rows, dtype=torch.int64, device=logits.device)
    _ranks_kernel[(rows,)](rank, logits, logits.stride(0), sampled, vocab, BLOCK_SIZE=8192)
    return {"sampled": sampled, "logprob": logprob, "rank": rank}


def stock_softcap_vocab(logits_raw, cap, seed, pos, temperature) -> dict:
    """the softcap ops and the sampler, the stock work a candidate that reads the raw logits replaces."""
    return stock_vocab(stock_softcap(logits_raw, cap), seed, pos, temperature)
