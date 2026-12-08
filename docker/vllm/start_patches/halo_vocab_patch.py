"""Vocab patch of halo_start_patches: fuses vLLM 0.32.0 Sampler's gumbel_sample + log-softmax + rank into
two PDL launches via `p9v_tp_fused.run_bf16_single_gpu` (soft_cap=0, apply_temp=False) on processed fp32 logits.
"""

from __future__ import annotations

import halo_start_patches
import p9v_tp_fused
import torch
from _common import Shadow
from vllm.v1.outputs import LogprobsTensors

MAX_ROWS = 64
CACHE_ARGS = ("logits_cache", "logits_cache_col", "use_fp64", "logits_cache_source")
STATE: dict = {"armed": 0, "taken": None, "fused": 0, "stock": 0}
_SHADOW = Shadow("vocab", STATE, tol=2e-5, first=300, every=10, report_every=100, vocab=True)
SHADOW = _SHADOW.data
report = _SHADOW.report


def apply(module) -> None:
    stock_gumbel, stock_topk, stock_call = module.gumbel_sample, module.compute_topk_scores, module.Sampler.__call__

    def __call__(self, logits, input_batch):
        rows = input_batch.idx_mapping_np.shape[0]
        STATE["armed"] = (
            rows
            if self.trace_replay_state is None
            and self.logprobs_mode == "processed_logprobs"
            and logits.dim() == 2
            and logits.shape[0] == rows
            and 1 <= rows <= MAX_ROWS
            and self.get_logprobs_dims(input_batch.idx_mapping_np) == (0, 0)
            else 0
        )
        try:
            return stock_call(self, logits, input_batch)
        finally:
            STATE["armed"], STATE["taken"] = 0, None

    def gumbel_sample(logits, expanded_idx_mapping, temperature, seed, pos, apply_temperature, is_drafting, *args, **kwargs):  # fmt: skip
        extra = dict(zip(CACHE_ARGS, args, strict=False)) | kwargs
        if (STATE["armed"] and STATE["armed"] == logits.shape[0] and not apply_temperature and not is_drafting
                and set(extra) <= set(CACHE_ARGS) and extra.get("use_fp64", False) is False
                and all(extra.get(name) is None for name in CACHE_ARGS if name != "use_fp64")
                and logits.dtype == torch.float32 and logits.dim() == 2 and logits.is_cuda):  # fmt: skip
            idx_c, pos_c = expanded_idx_mapping.contiguous(), pos.contiguous()
            ws = p9v_tp_fused.get_tp_workspace(logits.device)
            out = p9v_tp_fused.run_bf16_single_gpu(
                logits, idx_c, temperature, seed, pos_c, ws,
                soft_cap=0.0, use_ptx_tanh=False, apply_temp=False, warps2=1, pdl=True,
            )  # fmt: skip
            STATE["fused"] += 1
            if STATE["fused"] == 1:
                halo_start_patches.say(f"vocab fused path in use (first call: {logits.shape[0]} rows)")
            if _SHADOW.should_check(STATE["fused"]):
                ref_s = stock_gumbel(logits, idx_c, temperature, seed, pos_c, False, False)
                ref_t = stock_topk(logits, 0, ref_s)
                _SHADOW.record_vocab(
                    logits.shape[0], out["sampled"], out["logprob"], out["rank"],
                    ref_s, ref_t.logprobs[:, 0], ref_t.selected_token_ranks,
                )  # fmt: skip
            STATE["taken"] = (logits, out["sampled"], out["logprob"], out["rank"])
            return out["sampled"]
        STATE["stock"] += 1
        return stock_gumbel(logits, expanded_idx_mapping, temperature, seed, pos, apply_temperature, is_drafting, *args, **kwargs)  # fmt: skip

    def compute_topk_scores(logits, num_logprobs, sampled_token_ids, cu_num_logits=None, logprob_token_ids_state=None, expanded_idx_mapping=None, max_per_req_token_ids=0, logits_mode=False):  # fmt: skip
        taken = STATE["taken"]
        STATE["taken"] = None
        if (taken is not None and taken[0] is logits and taken[1] is sampled_token_ids and num_logprobs == 0
                and cu_num_logits is None and max_per_req_token_ids == 0 and not logits_mode):  # fmt: skip
            _, sampled, logprob, rank = taken
            return LogprobsTensors(
                logprob_token_ids=sampled.unsqueeze(-1),
                logprobs=logprob.unsqueeze(-1),
                selected_token_ranks=rank,
                cu_num_generated_tokens=None,
                cu_num_generated_tokens_tensor=None,
            )
        return stock_topk(logits, num_logprobs, sampled_token_ids, cu_num_logits, logprob_token_ids_state, expanded_idx_mapping, max_per_req_token_ids, logits_mode)  # fmt: skip

    module.Sampler.__call__ = __call__
    module.gumbel_sample = gumbel_sample
    module.compute_topk_scores = compute_topk_scores
