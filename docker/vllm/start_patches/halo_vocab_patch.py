"""the vocab patch of halo_start_patches: vllm 0.32.0's model runner v2 sampler (vllm/v1/worker/gpu/sample/sampler.py)
runs gumbel_sample (sample/gumbel.py:336-409), then compute_topk_scores' log-softmax and rank kernels
(sample/logprob.py:84-189), three passes over each row's processed fp32 logits with one program a row. s4_hostlean.py
(kernels/candidates/, pass 1 of the kernel swarm, HF job 6b1661c9: 71.7 us against stock's 327.7 us at 30 rows on one
H200, every sampled id and rank equal to stock's) does all three in two launches split along the row.

the patch takes a batch where every request asks for the sampled token's log-prob alone on processed logits: the
rollout client's logprobs=True, top_logprobs=0 under --logprobs-mode processed_logprobs. everything else runs stock:
temperature applied inside the sample, drafting, fp64 gumbel, a draft logits cache, top-k log-probs, custom log-prob
token ids, expanded logits (speculative decoding), raw or logits modes, trace replay, and logits that are not fp32.
"""

import s4_hostlean
from vllm.v1.outputs import LogprobsTensors

CONFIG = s4_hostlean.CONFIGS[0]
LAYOUTS: dict = {}
STATE: dict = {"armed": False, "taken": None}


def fused(logits, idx_mapping, temperature, seed, pos):
    """sampled ids, their log-probs and ranks, as s4_hostlean.run returns them."""
    rows, vocab = logits.shape
    if (rows, vocab) not in LAYOUTS:
        LAYOUTS[rows, vocab] = s4_hostlean._layout(rows, vocab, CONFIG["chunk"])
    inputs = {"logits": logits, "idx_mapping": idx_mapping, "temperature": temperature, "seed": seed, "pos": pos}
    return s4_hostlean.run(inputs, {CONFIG["chunk"]: LAYOUTS}, **CONFIG)


def apply(module) -> None:
    stock_gumbel = module.gumbel_sample
    stock_topk = module.compute_topk_scores
    stock_call = module.Sampler.__call__

    def __call__(self, logits, input_batch):
        STATE["armed"] = self.trace_replay_state is None and self.logprobs_mode == "processed_logprobs"
        try:
            return stock_call(self, logits, input_batch)
        finally:
            STATE["armed"], STATE["taken"] = False, None

    def gumbel_sample(logits, expanded_idx_mapping, temperature, seed, pos, apply_temperature, is_drafting, *args,
                      **kwargs):  # fmt: skip
        extra = (
            dict(zip(("logits_cache", "logits_cache_col", "use_fp64", "logits_cache_source"), args, strict=False))
            | kwargs
        )
        if (STATE["armed"] and not apply_temperature and not is_drafting and not any(extra.values())
                and logits.dtype.is_floating_point and logits.element_size() == 4 and logits.dim() == 2):  # fmt: skip
            out = fused(logits, expanded_idx_mapping.contiguous(), temperature, seed, pos.contiguous())
            STATE["taken"] = (logits, out["sampled"], out["logprob"], out["rank"])
            return out["sampled"]
        return stock_gumbel(logits, expanded_idx_mapping, temperature, seed, pos, apply_temperature, is_drafting,
                            *args, **kwargs)  # fmt: skip

    def compute_topk_scores(logits, num_logprobs, sampled_token_ids, cu_num_logits=None, logprob_token_ids_state=None,
                            expanded_idx_mapping=None, max_per_req_token_ids=0, logits_mode=False):  # fmt: skip
        taken = STATE["taken"]
        STATE["taken"] = None
        if (taken is not None and taken[0] is logits and taken[1] is sampled_token_ids and num_logprobs == 0
                and cu_num_logits is None and max_per_req_token_ids == 0 and not logits_mode):  # fmt: skip
            _, sampled, logprob, rank = taken
            return LogprobsTensors(logprob_token_ids=sampled.unsqueeze(-1), logprobs=logprob.unsqueeze(-1),
                                   selected_token_ranks=rank, cu_num_generated_tokens=None,
                                   cu_num_generated_tokens_tensor=None)  # fmt: skip
        return stock_topk(logits, num_logprobs, sampled_token_ids, cu_num_logits, logprob_token_ids_state,
                          expanded_idx_mapping, max_per_req_token_ids, logits_mode)  # fmt: skip

    module.Sampler.__call__ = __call__
    module.gumbel_sample = gumbel_sample
    module.compute_topk_scores = compute_topk_scores
