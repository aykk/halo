"""vllm 0.32.0's stock kernels for the two targets, called as the server calls them. gpu only: imports vllm.

the server runs `--moe-backend triton` (hf_jobs/launch_aa.py), whose modular TritonExperts runs the same triton
fused-moe kernels, default tile config, activation and moe_sum that fused_experts runs; fused_experts allocates its
intermediates where TritonExperts reuses workspaces, which graph timing does not see and eager timing does. the
sampler takes the gumbel path on the processed logits at apply_temperature=False (`sample/sampler.py:346-355`),
then compute_topk_scores' token log-prob and rank kernels (`sample/logprob.py:84-108,173-181`).
"""

import contextlib
import importlib

import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.sample.logprob import _ranks_kernel, compute_token_logprobs

GELU_TANH = MoEActivation.from_str("gelu_tanh")
_CONTEXT: list = []


def enter_vllm_config() -> None:
    """a default vllm config for code that reads the current one, entered once for the process, outside any timing."""
    if _CONTEXT:
        return
    config = importlib.import_module("vllm.config")
    context = (
        config.set_current_vllm_config(config.VllmConfig())
        if hasattr(config, "set_current_vllm_config")
        else contextlib.nullcontext()
    )
    context.__enter__()
    _CONTEXT.append(context)


def stock_moe(x, w13, w2, topk_weights, topk_ids) -> torch.Tensor:
    return fused_experts(x, w13, w2, topk_weights, topk_ids, activation=GELU_TANH)


def stock_vocab(logits, idx_mapping, temperature, seed, pos) -> dict:
    rows, vocab = logits.shape
    sampled = gumbel_sample(logits, idx_mapping, temperature, seed, pos, apply_temperature=False, is_drafting=False)
    logprob = compute_token_logprobs(logits, sampled.unsqueeze(1)).squeeze(1)
    rank = torch.empty(rows, dtype=torch.int64, device=logits.device)
    _ranks_kernel[(rows,)](rank, logits, logits.stride(0), sampled, vocab, BLOCK_SIZE=8192)
    return {"sampled": sampled, "logprob": logprob, "rank": rank}
