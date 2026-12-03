#!/usr/bin/env python
"""packed against per-row scoring of one round on a real checkpoint, one gpu, no gradient: log-prob parity per row,
whether a neighbour's tokens move a row, the attention kernels each path reached and the time of each pass.

the rows and budgets below are fixed before any timing. stop criteria: mean |packed - per-row| over 1e-2 nats, or a
neighbour moving another row's scores by more than 1e-6.

--dtype float32 scores in fp32, where no kernel's rounding separates the two paths: the test of the packed forward
itself. --save and --compare carry the per-row scores from one run to the next, to measure how far two per-row runs
on different kernels sit apart (HALO_FLEX_SLIDING=0 on the second).

    torchrun --nproc_per_node=1 scripts/benchmarks/async_rl/probes/packed_scoring_probe.py [--model <hub id>]
        [--dtype float32] [--save <file>] [--compare <file>]
"""

import argparse
import time
from unittest.mock import patch

import torch

from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.loader import load_distributed_model
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.selection import effective_attn_implementation
from halo.trainers.grpo.rounds.microbatch_plan import agree_microbatch_geometry
from halo.trainers.grpo.rounds.packed_rules import reject_unpackable_model
from tests.common.attention_kernels import kernel_calls
from tests.common.harness import gpu_test_main, record_check
from tests.common.length_deal import packed_host, stacked, world_accelerator
from tests.common.rank_log import log
from tests.common.rank_rounds import reversed_order_round

# two rows per length: under one flexattention tile, inside and past the 1,024-token sliding window, and long enough
# that a bin crosses the global layers' matmul budget (about 4,700 tokens at 16 heads)
ROW_TOKENS = [96, 256, 512, 900, 1400, 2200, 3000, 4000] * 2
BUDGETS = (4096, 8192, 16384)
# the low ids of the vocabulary: text pieces, no image or audio placeholder
VOCAB = 32_000
PASSES = 2
LOGP_MEAN_ABS_MAX = 1e-2
FP32_LOGP_MEAN_ABS_MAX = 1e-3
ISOLATED_LOGP_MAX = 1e-6

_PARSER = argparse.ArgumentParser(description=__doc__)
_PARSER.add_argument("--model", default="google/gemma-4-26B-A4B-it")
_PARSER.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
_PARSER.add_argument("--save", help="write the per-row scores here")
_PARSER.add_argument("--compare", help="per-row scores of an earlier run to compare this run's with")
ARGS = _PARSER.parse_args()


def _timed(score) -> tuple[torch.Tensor, list[float]]:
    """the pass's scores and the seconds of each of its runs: the first carries every compile and first-call load."""
    seconds = []
    for _ in range(PASSES):
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            scores = score()
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
    return scores, seconds


@gpu_test_main(exact_world_size=1, prefix="packed_scoring_probe")
def run(ctx) -> dict:
    dtype = getattr(torch, ARGS.dtype)
    model, _ = load_distributed_model(
        ARGS.model, ParallelismConfig(), dtype, trust_remote_code=False, attn_implementation="sdpa"
    )
    model.train()
    attn = effective_attn_implementation(model.config)
    reject_unpackable_model(model, attn)
    batch = reversed_order_round(ctx, ROW_TOKENS, VOCAB)
    ids, mask, keep = stacked(batch)
    real = mask[:, -keep:].bool()
    lengths = mask.sum(1).tolist()
    checks, metrics = {}, {"attn": attn, "dtype": ARGS.dtype, "rows": len(lengths), "row_tokens": sum(lengths)}
    # fp32 leaves accumulation order alone between the two paths
    parity_bar = LOGP_MEAN_ABS_MAX if ARGS.dtype == "bfloat16" else FP32_LOGP_MEAN_ABS_MAX

    def per_row_means(diff: torch.Tensor) -> list[float]:
        return [round((diff[row] * real[row]).sum().item() / int(real[row].sum()), 6) for row in range(len(lengths))]

    def per_token(diff: torch.Tensor) -> dict:
        """a routing flip moves every later token of its row and no token before it, so the median token tells a
        forward that differs everywhere from one that differs after a few flips."""
        tokens = diff[real].float().cpu()
        quantiles = torch.quantile(tokens, torch.tensor([0.5, 0.9, 0.99])).tolist()
        return {
            "median": quantiles[0],
            "p90": quantiles[1],
            "p99": quantiles[2],
            "share_over_1e-3": (tokens > 1e-3).float().mean().item(),
            "share_over_1e-1": (tokens > 1e-1).float().mean().item(),
        }

    def host(packed: bool):
        built = packed_host(model, slots=len(lengths), accelerator=world_accelerator())
        built._packs_microbatches = packed
        return built

    per_row, per_row_seconds = _timed(lambda: host(False)._scored_rows(model, ids, mask, keep, None))
    metrics["per_row_seconds"] = per_row_seconds
    log(f"  per-row: {len(lengths)} calls, {sum(lengths)} tokens, {per_row_seconds} s, row lengths {lengths}")
    if ARGS.save:
        torch.save(per_row.float().cpu(), ARGS.save)
    if ARGS.compare:
        other = (per_row - torch.load(ARGS.compare).to(per_row)).abs()
        metrics["per_row_vs_saved"] = {
            "mean_abs_diff": other[real].mean().item(),
            "max_abs_diff": other[real].max().item(),
            "mean_abs_diff_per_row": per_row_means(other),
            "per_token": per_token(other),
        }
        log(f"  per-row against the saved per-row scores: {metrics['per_row_vs_saved']}")

    for budget in BUDGETS:
        plan = agree_microbatch_geometry(lengths, budget, slots=len(lengths), ceiling=None, round_rows=len(lengths))
        order = torch.tensor(plan.order, device=ctx.device)

        def packed_scores(input_ids: torch.Tensor, plan=plan, order=order) -> torch.Tensor:
            return host(True)._scored_rows(model, input_ids[order], mask[order], keep, order, plan)

        counted = {"matmul": 0, "per_document": 0}
        matmul, varlen = sdpa_flex_sliding._matmul_global_attention, sdpa_flex_sliding._varlen_causal_attention

        def count(name: str, function, counted=counted):
            def counting(*args, **kwargs):
                counted[name] += 1
                return function(*args, **kwargs)

            return counting

        with (
            kernel_calls() as calls,
            patch.object(sdpa_flex_sliding, "_matmul_global_attention", count("matmul", matmul)),
            patch.object(sdpa_flex_sliding, "_varlen_causal_attention", count("per_document", varlen)),
        ):
            packed, seconds = _timed(lambda packed_scores=packed_scores: packed_scores(ids))
        row_diff = (packed - per_row).abs()
        diff = row_diff[real]
        changed = ids.clone()
        start = int(mask[0].nonzero()[0])
        changed[0, start:] = (changed[0, start:] + 7) % VOCAB
        with torch.no_grad():
            moved = (packed_scores(changed) - packed).abs() * mask[:, -keep:]
        result = {
            "bins": plan.num_bins,
            "bin_tokens": [sum(lengths[row] for row in rows) for rows in plan.bins],
            "seconds": seconds,
            "speedup_second_pass": per_row_seconds[-1] / seconds[-1],
            "mean_abs_diff": diff.mean().item(),
            "max_abs_diff": diff.max().item(),
            "mean_abs_diff_per_row": per_row_means(row_diff),
            "per_token": per_token(row_diff),
            "neighbour_drift": moved[1:].max().item(),
            "victim_drift": moved[0].max().item(),
            "kernel_calls": {**dict(calls), **counted},
        }
        metrics[f"budget_{budget}"] = result
        log(f"  budget {budget}: {result}")
        checks[f"budget_{budget}_matches_per_row"] = result["mean_abs_diff"] <= parity_bar
        checks[f"budget_{budget}_isolates_rows"] = (
            result["neighbour_drift"] <= ISOLATED_LOGP_MAX and result["victim_drift"] > 1e-3
        )
    if attn == sdpa_flex_sliding.SDPA_FLEX_SLIDING:
        record_check(checks, "a_bin_reached_the_per_document_path", lambda: _require_per_document(metrics))
    return {"checks": checks, "metrics": metrics}


def _require_per_document(metrics: dict) -> None:
    reached = sum(metrics[f"budget_{budget}"]["kernel_calls"]["per_document"] for budget in BUDGETS)
    assert reached > 0, "premise: no bin crossed the matmul budget, so the per-document path stayed unmeasured"


if __name__ == "__main__":
    run()
