"""the vocab patch of halo_start_patches: vllm 0.32.0's model runner v2 sampler (vllm/v1/worker/gpu/sample/sampler.py)
runs gumbel_sample (sample/gumbel.py:336-409), then compute_topk_scores' log-softmax and rank kernels
(sample/logprob.py:84-189), three passes over each row's processed fp32 logits with one program a row. s4_hostlean.py
(kernels/candidates/, pass 1 of the kernel swarm, HF job 6b1661c9: 71.7 us against stock's 327.7 us at 30 rows on one
H200, every sampled id and rank equal to stock's) does all three in two launches split along the row.

the sampler call is armed only where every request asks for the sampled token's log-prob alone on processed logits
(get_logprobs_dims is (0, 0): the rollout client's logprobs=True, top_logprobs=0 under --logprobs-mode
processed_logprobs), with one logit row a request, 1 to MAX_ROWS rows and no trace replay. inside an armed call the
sample takes the fused path only for fp32 cuda logits with no temperature applied in the sample, no drafting, no fp64
noise and no draft logits cache. everything else runs stock, sample included.

HALO_VOCAB_SHADOW names a flag file: while it exists, the fused calls also run stock on the same logits (every call up
to SHADOW_FIRST checks, then every SHADOW_EVERY-th) and print HALO_START_PATCH lines with the checks, the ids and ranks
that differ, the checks with a log-prob gap that is not finite or over GAP_TOLERANCE, the largest gap and the batch
sizes seen; one last line when the file goes. the proof, on a live server, that the fused path ran and agreed, kept out
of timed rounds by removing the file.
"""

import math
import os

import halo_start_patches
import s4_hostlean
import torch
from vllm.v1.outputs import LogprobsTensors

CONFIG = s4_hostlean.CONFIGS[0]
MAX_ROWS = 64
SHADOW_FIRST, SHADOW_EVERY, SHADOW_REPORT, FLAG_EVERY = 300, 10, 100, 32
# the log-prob gap a shadow check reports at once: stock's own sum order against the fused one's moves ~1e-7
GAP_TOLERANCE = 2e-5
CACHE_ARGS = ("logits_cache", "logits_cache_col", "use_fp64", "logits_cache_source")
LAYOUTS: dict = {}
STATE: dict = {"armed": 0, "taken": None, "fused": 0, "stock": 0}
SHADOW: dict = {
    "checks": 0,
    "ids_differ": 0,
    "ranks_differ": 0,
    "bad_gaps": 0,
    "max_gap": 0.0,
    "rows": set(),
    "on": False,
}


def fused(logits, idx_mapping, temperature, seed, pos):
    """sampled ids, their log-probs and ranks, as s4_hostlean.run returns them."""
    rows, vocab = logits.shape
    if (rows, vocab) not in LAYOUTS:
        LAYOUTS[rows, vocab] = s4_hostlean._layout(rows, vocab, CONFIG["chunk"])
    inputs = {"logits": logits, "idx_mapping": idx_mapping, "temperature": temperature, "seed": seed, "pos": pos}
    return s4_hostlean.run(inputs, {CONFIG["chunk"]: LAYOUTS}, **CONFIG)


def shadow(stock_gumbel, stock_topk, args: tuple, out: dict) -> None:
    """stock's sample, log-prob and rank on the same logits, against the fused ones."""
    logits, idx_mapping, temperature, seed, pos = args
    sampled = stock_gumbel(logits, idx_mapping, temperature, seed, pos, False, False)
    reference = stock_topk(logits, 0, sampled)
    SHADOW["checks"] += 1
    SHADOW["rows"].add(logits.shape[0])
    ids_differ = int((sampled != out["sampled"]).sum())
    ranks_differ = int((reference.selected_token_ranks != out["rank"]).sum())
    gap = float((reference.logprobs[:, 0] - out["logprob"]).abs().max())
    bad = not math.isfinite(gap) or gap > GAP_TOLERANCE
    SHADOW["ids_differ"] += ids_differ
    SHADOW["ranks_differ"] += ranks_differ
    SHADOW["bad_gaps"] += bad
    SHADOW["max_gap"] = gap if not math.isfinite(gap) else max(SHADOW["max_gap"], gap)
    if ids_differ or ranks_differ or bad or SHADOW["checks"] % SHADOW_REPORT == 1:
        report()


def report() -> None:
    rows = sorted(SHADOW["rows"]) or [0]
    halo_start_patches.say(
        f"vocab shadow checks {SHADOW['checks']} ids_differ {SHADOW['ids_differ']} ranks_differ "
        f"{SHADOW['ranks_differ']} bad_gaps {SHADOW['bad_gaps']} max_logprob_gap {SHADOW['max_gap']!r} "
        f"rows {rows[0]}-{rows[-1]} fused {STATE['fused']} stock {STATE['stock']}"
    )


def shadow_on(flag: str | None) -> bool:
    """whether the flag file exists, looked up every FLAG_EVERY fused calls; a last report when it goes."""
    if flag and STATE["fused"] % FLAG_EVERY == 1:
        was, SHADOW["on"] = SHADOW["on"], os.path.exists(flag)
        if was and not SHADOW["on"]:
            report()
    return SHADOW["on"]


def apply(module) -> None:
    stock_gumbel = module.gumbel_sample
    stock_topk = module.compute_topk_scores
    stock_call = module.Sampler.__call__
    flag = os.environ.get("HALO_VOCAB_SHADOW")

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

    def gumbel_sample(logits, expanded_idx_mapping, temperature, seed, pos, apply_temperature, is_drafting, *args,
                      **kwargs):  # fmt: skip
        extra = dict(zip(CACHE_ARGS, args, strict=False)) | kwargs
        if (STATE["armed"] and STATE["armed"] == logits.shape[0] and not apply_temperature and not is_drafting
                and set(extra) <= set(CACHE_ARGS) and extra.get("use_fp64", False) is False
                and all(extra.get(name) is None for name in CACHE_ARGS if name != "use_fp64")
                and logits.dtype == torch.float32 and logits.dim() == 2 and logits.is_cuda):  # fmt: skip
            call = (logits, expanded_idx_mapping.contiguous(), temperature, seed, pos.contiguous())
            out = fused(*call)
            STATE["fused"] += 1
            if STATE["fused"] == 1:
                halo_start_patches.say(f"vocab fused path in use (first call: {logits.shape[0]} rows)")
            if shadow_on(flag) and (SHADOW["checks"] < SHADOW_FIRST or STATE["fused"] % SHADOW_EVERY == 0):
                shadow(stock_gumbel, stock_topk, call, out)
            STATE["taken"] = (logits, out["sampled"], out["logprob"], out["rank"])
            return out["sampled"]
        STATE["stock"] += 1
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
