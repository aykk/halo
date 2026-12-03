#!/usr/bin/env python
"""Packed GRPO micro-batches on real ranks: a window of bins trains as the per-row window does.

On the trainer's real scoring path, plan and TRL's real buffer and loss (Qwen3-0.6B under FSDP2, FlashAttention-2):

1. the packed no-grad recompute scores every row as the per-row recompute does, and every rank ran the world's bin
   count of scoring calls;
2. the packed window's loss equals the per-row window's;
3. its gradients, through the FSDP2 reduce-scatter and the leading no-op slots, stray from the per-row window in fp32
   (the same rows on sdpa) no further than twice as far as the per-row bf16 window does, and point the same way;
4. negative control: without the row-mean rescale the gradient is off by the rows-per-bin factor.

``--moe`` runs a tiny Qwen3-MoE at ``ep_size = 2`` (DeepEP dispatch, one dispatch per bin), where the bins must run
on every rank in equal number, under R2 capture and R3 replay (its gradient floor stays a per-row window in another
shuffle: no fp32 copy of an EP model):

5. the packed recompute captures each row's routing into its own batch slot: a selection that differs from the
   per-row run's has a near-tie margin there (packed bf16 hidden states differ slightly), wide-margin selections
   match exactly, and a packed forward over tokens shifted one position is caught. The flip count does not depend on
   the bin plan: varlen attention and the router read each row alone, so a row's gate input is the same in any bin
   and only the varlen-versus-dense numerics per row can flip a selection;
6. the packed recompute replays each row its own engine routing, and the window's gradient forwards consume each armed
   mask whole.

``--gemma`` runs a tiny Gemma 4 text tower on ``sdpa_flex_sliding``, the mask-built backend its family packs on. The
model the loader builds (grouped-GEMM expert layers at ``ep_size = 1``) takes check 1 and:

7. the packed bins reach FlexAttention on the sliding layers and matmul attention on the wide-head global ones, and
   nothing compiles after the construction warm-up;
8. changing one row's tokens moves that row's packed scores and no other row's.

The gradient checks run on the same tower with its MoE block off, as transformers loads it, under FSDP2 (the
loader's expert layers hold a process group no fp32 copy can be made of):

9. in fp32, where no kernel's rounding separates the two, the packed window's gradient equals the per-row window's,
   and without the row-mean rescale it is off by the rows-per-bin factor;
10. the bf16 packed window keeps check 2 and stays as close to the fp32 per-row window as the bf16 per-row window
    does. The tiny tower's bf16 window sits half its norm from fp32, a bar the control of check 4 cannot clear, so
    that control is check 9's.

    torchrun --nproc_per_node=2 tests/gpu/trainers/grpo/test_env_packed_microbatches.py [--moe | --gemma]
"""

import argparse
import types
from unittest.mock import patch

import torch
from torch._C._dynamo.eval_frame import _debug_get_cache_entry_list
from torch.nn.attention.flex_attention import flex_attention
from transformers import AutoModelForCausalLM

from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.fsdp import apply_fsdp2_for_dp
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.loader import load_distributed_model
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.sdpa_flex_sliding import warm_flex_sliding_kernels
from halo.models.attention.selection import effective_attn_implementation
from halo.trainers.grpo.environmental.routing_replay import build_routing_replay_injector
from halo.trainers.grpo.environmental.step_batch import ROUTING_ROWS_KEY
from halo.trainers.grpo.rounds.microbatch_plan import agree_microbatch_geometry
from halo.trainers.grpo.rounds.packed_rules import reject_unpackable_model, uses_mask_isolated_rows
from tests.common.attention_kernels import kernel_calls
from tests.common.harness import gpu_test_main, record_check
from tests.common.length_deal import (
    PACKED_DENSE_BUDGET,
    PACKED_DENSE_ROW_TOKENS,
    PACKED_MOE_BUDGET,
    PACKED_MOE_ROW_TOKENS,
    PACKED_ROWS,
    PACKED_SLOTS,
    packed_host,
    stacked,
    train_window,
    world_accelerator,
)
from tests.common.models import QWEN3_0_6B
from tests.common.numerics import relative_l2
from tests.common.packed_grad_floor import (
    CONTROL_MARGIN,
    IDENTICAL_WINDOW_TOLERANCE,
    build_fp32_reference,
    judge_packed_grads,
)
from tests.common.rank_log import log, log_all
from tests.common.rank_rounds import reversed_order_round
from tests.common.routing import (
    check_flips_are_near_ties,
    dense_rows,
    distinct_expert_picks,
    ragged_routing,
    router_margins,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, shared_tiny_family_checkpoint, word_level_tokenizer

MODEL, ATTN = QWEN3_0_6B, "flash_attention_2"
ROWS, SLOTS = PACKED_ROWS, PACKED_SLOTS
ROW_TOKENS, BUDGET = PACKED_DENSE_ROW_TOKENS, PACKED_DENSE_BUDGET
DENSE_VOCAB = 32_000
SHUFFLE_SEED, FLOOR_SEED = 7, 8
ROW_MEAN_LOSS = "grpo"
LOGP_MEAN_ABS_MAX = 1e-2
MOE_FAMILY, MOE_WORDS, MOE_SEED = "qwen3_moe", 500, 0
MOE_ROW_TOKENS, MOE_BUDGET = PACKED_MOE_ROW_TOKENS, PACKED_MOE_BUDGET
# Sliding heads FlexAttention takes and global heads past flash's width, as the release's 256 and 512.
GEMMA_FAMILY, GEMMA_HEADS = "gemma4_text", {"head_dim": 64, "global_head_dim": 512}
GEMMA_DENSE = {**GEMMA_HEADS, "enable_moe_block": False}
ISOLATED_LOGP_MAX = 1e-6

_PARSER = argparse.ArgumentParser(description=__doc__)
_ARM = _PARSER.add_mutually_exclusive_group()
_ARM.add_argument("--moe", action="store_true", help="the EP-2 MoE arm under routing replay")
_ARM.add_argument("--gemma", action="store_true", help="the Gemma 4 arm on its mask-built backend")
ARGS = _PARSER.parse_args()


def _plan(batch: dict, budget: int):
    """COLLECTIVE."""
    lengths = (batch["prompt_mask"].sum(1) + batch["completion_mask"].sum(1)).clamp(min=2).tolist()
    return agree_microbatch_geometry(lengths, budget, slots=SLOTS, ceiling=None, round_rows=ROWS)


def _window(model, batch: dict, *, plan=None, seed: int = SHUFFLE_SEED, scaled: bool = True, loss_type: str = "dapo"):
    host = packed_host(model, slots=SLOTS, accelerator=world_accelerator(), loss_type=loss_type)
    host.use_liger_kernel = False
    host._packs_microbatches = plan is not None
    if not scaled:
        host._scale_packed_loss = lambda loss, inputs: loss
    model.zero_grad(set_to_none=True)
    return train_window(host, batch, plan, seed)


def _check_window(model, reference_model, batch: dict, budget: int, checks: dict, metrics: dict) -> None:
    """``reference_model`` is the fp32 copy the gradient floor is measured against, or ``None`` (the MoE arm)."""
    plan = _plan(batch, budget)
    assert 1 < plan.num_bins < SLOTS, f"the budget should leave both bins and no-op slots, got {plan.num_bins}"
    loss_s, grads_s = _window(model, batch)
    loss_f, grads_f = _window(model, batch, seed=FLOOR_SEED)
    loss_p, grads_p = _window(model, batch, plan=plan)
    unscaled = _window(model, batch, plan=plan, scaled=False)[1]
    repeat = _window(model, batch, plan=plan)[1]
    grads_ref = None if reference_model is None else _window(reference_model, batch)[1]
    verdict = judge_packed_grads(grads_s, grads_f, grads_p, unscaled, grads_ref, repeat=repeat)
    metrics.update(loss_per_row=loss_s, loss_order_floor=loss_f, loss_packed=loss_p, **verdict.metrics)
    metrics.update(bins=plan.num_bins, rows_per_bin=plan.rows_per_bin)
    log_all(
        f"  packed {verdict.packed_err:.3e} vs floor {verdict.floor:.3e} (order floor {verdict.order_floor:.3e}), "
        f"cosine {verdict.cosine:.5f}, unscaled {verdict.unscaled_err:.3e}"
    )
    checks["loss_matches_per_row"] = abs(loss_p - loss_s) <= 5e-3 * max(1.0, abs(loss_s))
    checks["grads_inside_the_floor"] = verdict.inside_the_floor
    checks["grads_point_the_same_way"] = verdict.points_the_same_way
    checks["token_global_loss_ignores_the_rescale"] = verdict.rescale_changes_nothing
    _check_row_mean_rescale(model, reference_model, batch, plan, checks, metrics)


def _check_row_mean_rescale(model, reference_model, batch: dict, plan, checks: dict, metrics: dict) -> None:
    """The default dapo normalizer is one round-global token count, so the per-bin rescale is 1 there and dropping it
    changes nothing. A row-mean loss divides each slot by its own row count: there the rescale carries the gradient and
    dropping it (the negative control) moves it by rows_per_bin * slots / round_rows."""
    grads_s = _window(model, batch, loss_type=ROW_MEAN_LOSS)[1]
    grads_f = _window(model, batch, seed=FLOOR_SEED, loss_type=ROW_MEAN_LOSS)[1]
    grads_p = _window(model, batch, plan=plan, loss_type=ROW_MEAN_LOSS)[1]
    unscaled = _window(model, batch, plan=plan, scaled=False, loss_type=ROW_MEAN_LOSS)[1]
    grads_ref = None if reference_model is None else _window(reference_model, batch, loss_type=ROW_MEAN_LOSS)[1]
    verdict = judge_packed_grads(grads_s, grads_f, grads_p, unscaled, grads_ref)
    metrics.update({f"row_mean_{key}": value for key, value in verdict.metrics.items()})
    log_all(
        f"  row-mean {ROW_MEAN_LOSS}: packed {verdict.packed_err:.3e} vs floor {verdict.floor:.3e} "
        f"(order floor {verdict.order_floor:.3e}), unscaled {verdict.unscaled_err:.3e}"
    )
    checks["row_mean_grads_inside_the_floor"] = verdict.inside_the_floor
    checks["negative_control_unscaled_row_mean_grads_are_off"] = verdict.control_bites


def run_dense(ctx) -> dict:
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation=ATTN).to(ctx.device)
    reference_model = build_fp32_reference(model, world_size=ctx.world_size)
    apply_fsdp2_for_dp(
        model, ctx.world_size, compute_dtype=torch.bfloat16, fp32_reduce=True, reshard_after_forward=True
    )
    model.train()
    batch = reversed_order_round(ctx, ROW_TOKENS, DENSE_VOCAB)
    ids, mask, keep = stacked(batch)
    checks, metrics = {}, {}

    def recompute_matches_per_row():
        plan = _plan(batch, BUDGET)
        order = torch.tensor(plan.order, device=ctx.device)
        host = packed_host(model, slots=SLOTS, accelerator=world_accelerator())
        host.use_liger_kernel = False
        with torch.no_grad():
            host._packs_microbatches = False
            per_row = host._scored_rows(model, ids, mask, keep, None)
            host._packs_microbatches = True
            packed = host._scored_rows(model, ids[order], mask[order], keep, order, plan)
        real = mask[:, -keep:].bool()
        diff = (packed - per_row).abs()[real].mean().item()
        metrics["recompute_mean_abs_diff"] = diff
        log_all(f"  recompute: mean |packed - per-row| {diff:.3e} over {plan.num_bins} bins")
        assert diff <= LOGP_MEAN_ABS_MAX, f"packed recompute strays {diff:.3e} nats from the per-row one"

    record_check(checks, "recompute_matches_per_row", recompute_matches_per_row)
    _check_window(model, reference_model, batch, BUDGET, checks, metrics)
    return {"checks": checks, "metrics": metrics}


def _load_moe_policy(ctx):
    tokenizer = word_level_tokenizer([f"w{i}" for i in range(MOE_WORDS)])
    family = TINY_MOE_FAMILIES[MOE_FAMILY]
    checkpoint = shared_tiny_family_checkpoint(ctx, family, "packed_microbatch_qwen3_moe", tokenizer, MOE_SEED)
    model, _ = load_distributed_model(
        checkpoint,
        ParallelismConfig(ep_size=ctx.world_size),
        torch.bfloat16,
        trust_remote_code=False,
        attn_implementation=ATTN,
    )
    ep_params = [param for _, layer in named_ep_layers(model) for param in layer.parameters()]
    apply_fsdp2_for_dp(model, ctx.world_size, compute_dtype=torch.bfloat16, fp32_reduce=True, ignored_params=ep_params)
    return model.train(), len(tokenizer)


def run_moe(ctx) -> dict:
    model, vocab = _load_moe_policy(ctx)
    injector = build_routing_replay_injector(model)
    batch = reversed_order_round(ctx, MOE_ROW_TOKENS, vocab)
    ids, mask, keep = stacked(batch)
    checks, metrics = {}, {}
    plan = _plan(batch, MOE_BUDGET)
    order = torch.tensor(plan.order, device=ctx.device)
    log(f"  {MOE_FAMILY}: {plan.num_bins} bins of up to {plan.rows_per_bin} rows, {injector.num_ep_layers} EP layers")

    def host():
        built = packed_host(model, slots=SLOTS, accelerator=world_accelerator())
        built.use_liger_kernel = False
        built._routing_injector, built._replay_row_spans = injector, True
        return built

    def r2_capture_follows_each_row():
        per_row, packed = host(), host()
        per_row._packs_microbatches = False
        gate_logits = [[] for _ in range(injector.num_ep_layers)]
        hooks = [
            layer.gate.register_forward_hook(
                lambda _gate, _args, out, chunks=chunks: chunks.append(
                    (out[0] if isinstance(out, tuple) else out).detach()
                )
            )
            for chunks, (_, layer) in zip(gate_logits, named_ep_layers(model), strict=True)
        ]
        with torch.no_grad():
            try:
                _, plain = per_row._recompute_logps_and_routing(ids, mask, keep, None, "train")
            finally:
                for hook in hooks:
                    hook.remove()
            _, captured = packed._recompute_logps_and_routing(ids, mask, keep, None, "train", order, plan)
            shifted = ids.roll(1, dims=1)
            _, misrouted = packed._recompute_logps_and_routing(shifted, mask, keep, None, "train", order, plan)
        plain, captured, misrouted = (dense_rows(r, ctx.device) for r in (plain, captured, misrouted))
        real = plain[..., 0] >= 0
        margins = torch.zeros(plain.shape[:3], device=plain.device)
        for layer_index, chunks in enumerate(gate_logits):
            margins[..., layer_index][real[..., layer_index]] = router_margins(torch.cat(chunks), injector.top_k).to(
                plain.device
            )
        stats = check_flips_are_near_ties(captured, plain, margins)
        metrics.update({f"r2_{key}": value for key, value in stats.items()})
        try:
            check_flips_are_near_ties(misrouted, plain, margins)
        except AssertionError as err:
            metrics["r2_negative_control"] = str(err)
        else:
            raise AssertionError("the check passed a packed forward over tokens shifted one position")

    def r3_recompute_and_loss_forwards_consume_the_armed_masks():
        engine = distinct_expert_picks(
            (ROWS, ids.size(1)), injector.num_ep_layers, injector.top_k, injector.num_experts
        )
        engine = engine.masked_fill(~mask.bool().cpu()[:, :, None, None], -1)
        routing = ragged_routing(engine)
        built = host()
        built._rollout_routing_replay = True
        built._rollout_routing = routing
        with torch.no_grad():
            logps, _ = built._recompute_logps_and_routing(ids, mask, keep, routing, "train", order, plan)
        assert bool(torch.isfinite(logps).all()), "the replayed packed recompute returned non-finite log-probs"
        round_batch = batch | {ROUTING_ROWS_KEY: torch.arange(ROWS, device=ctx.device)}
        built._step, built._buffered_inputs = 0, None
        built._packs_microbatches = True
        built._generate_and_score_completions = lambda _inputs: built._lay_out_packed_round(dict(round_batch), plan)
        model.zero_grad(set_to_none=True)
        for _ in range(SLOTS):
            inputs = built._prepare_inputs({})
            built._step += 1
            loss = type(built).compute_loss(built, model, inputs)
            loss.backward()
            injector.disarm()
        model.zero_grad(set_to_none=True)

    record_check(checks, "r2_capture_follows_each_row", r2_capture_follows_each_row)
    record_check(checks, "r3_replay_is_consumed_whole", r3_recompute_and_loss_forwards_consume_the_armed_masks)
    _check_window(model, None, batch, MOE_BUDGET, checks, metrics)
    return {"checks": checks, "metrics": metrics}


def _load_gemma_policy(ctx):
    tokenizer = word_level_tokenizer([f"w{i}" for i in range(MOE_WORDS)])
    checkpoint = shared_tiny_family_checkpoint(
        ctx, TINY_MOE_FAMILIES[GEMMA_FAMILY], "packed_microbatch_gemma4", tokenizer, MOE_SEED, overrides=GEMMA_HEADS
    )
    model, _ = load_distributed_model(
        checkpoint, ParallelismConfig(), torch.bfloat16, trust_remote_code=False, attn_implementation="sdpa"
    )
    ep_params = [param for _, layer in named_ep_layers(model) for param in layer.parameters()]
    apply_fsdp2_for_dp(model, ctx.world_size, compute_dtype=torch.bfloat16, fp32_reduce=True, ignored_params=ep_params)
    return model.train(), tokenizer


def _load_dense_gemma_with_fp32_reference(ctx, tokenizer, attn: str):
    """The tower with its MoE block off as transformers loads it, on the backend the loader resolved, and its fp32
    copy."""
    family, name = TINY_MOE_FAMILIES[GEMMA_FAMILY], "packed_microbatch_gemma4_dense"
    checkpoint = shared_tiny_family_checkpoint(ctx, family, name, tokenizer, MOE_SEED, overrides=GEMMA_DENSE)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to(ctx.device)
    reference_model = build_fp32_reference(model, world_size=ctx.world_size)
    model.config._attn_implementation = attn
    apply_fsdp2_for_dp(
        model, ctx.world_size, compute_dtype=torch.bfloat16, fp32_reduce=True, reshard_after_forward=True
    )
    warm_flex_sliding_kernels(model, dtype=torch.bfloat16)
    return model.train(), reference_model


def _distance(got: list[torch.Tensor], want: list[torch.Tensor]) -> float:
    return relative_l2(dict(enumerate(got)), dict(enumerate(want)))


def _check_gemma_windows(model, reference_model, batch: dict, checks: dict, metrics: dict) -> None:
    plan = _plan(batch, MOE_BUDGET)
    assert 1 < plan.num_bins < SLOTS, f"the budget should leave both bins and no-op slots, got {plan.num_bins}"
    exact = _window(reference_model, batch)[1]
    exact_packed = _window(reference_model, batch, plan=plan)[1]
    row_mean = _window(reference_model, batch, loss_type=ROW_MEAN_LOSS)[1]
    row_mean_packed = _window(reference_model, batch, plan=plan, loss_type=ROW_MEAN_LOSS)[1]
    row_mean_unscaled = _window(reference_model, batch, plan=plan, scaled=False, loss_type=ROW_MEAN_LOSS)[1]
    metrics.update(
        fp32_packed_vs_per_row=_distance(exact_packed, exact),
        fp32_row_mean_packed_vs_per_row=_distance(row_mean_packed, row_mean),
        fp32_row_mean_unscaled_vs_per_row=_distance(row_mean_unscaled, row_mean),
    )
    checks["fp32_packed_window_equals_per_row"] = metrics["fp32_packed_vs_per_row"] <= IDENTICAL_WINDOW_TOLERANCE
    checks["fp32_row_mean_packed_window_equals_per_row"] = (
        metrics["fp32_row_mean_packed_vs_per_row"] <= IDENTICAL_WINDOW_TOLERANCE
    )
    checks["negative_control_unscaled_row_mean_grads_are_off"] = metrics[
        "fp32_row_mean_unscaled_vs_per_row"
    ] > CONTROL_MARGIN * max(metrics["fp32_row_mean_packed_vs_per_row"], IDENTICAL_WINDOW_TOLERANCE)

    loss_s, grads_s = _window(model, batch)
    grads_f = _window(model, batch, seed=FLOOR_SEED)[1]
    loss_p, grads_p = _window(model, batch, plan=plan)
    verdict = judge_packed_grads(grads_s, grads_f, grads_p, grads_p, exact)
    # The same per-row window on plain sdpa: how far two kernels of one forward sit apart, for the record.
    flex, model.config._attn_implementation = model.config._attn_implementation, "sdpa"
    try:
        grads_sdpa = _window(model, batch)[1]
    finally:
        model.config._attn_implementation = flex
    metrics.update(
        loss_per_row=loss_s,
        loss_packed=loss_p,
        bf16_packed_vs_per_row=_distance(grads_p, grads_s),
        bf16_sdpa_vs_flex_per_row=_distance(grads_sdpa, grads_s),
        bf16_sdpa_per_row_vs_fp32=_distance(grads_sdpa, exact),
        bins=plan.num_bins,
        rows_per_bin=plan.rows_per_bin,
        **verdict.metrics,
    )
    log_all(
        f"  fp32 packed vs per-row {metrics['fp32_packed_vs_per_row']:.3e}, row-mean "
        f"{metrics['fp32_row_mean_packed_vs_per_row']:.3e}, its unscaled control "
        f"{metrics['fp32_row_mean_unscaled_vs_per_row']:.3e}"
    )
    log_all(
        f"  bf16 packed {verdict.packed_err:.3e} vs floor {verdict.floor:.3e} from fp32, cosine {verdict.cosine:.5f}, "
        f"packed vs per-row {metrics['bf16_packed_vs_per_row']:.3e}, sdpa vs flex per-row "
        f"{metrics['bf16_sdpa_vs_flex_per_row']:.3e}"
    )
    checks["loss_matches_per_row"] = abs(loss_p - loss_s) <= 5e-3 * max(1.0, abs(loss_s))
    checks["grads_inside_the_floor"] = verdict.inside_the_floor
    checks["grads_point_the_same_way"] = verdict.points_the_same_way


def run_gemma(ctx) -> dict:
    model, tokenizer = _load_gemma_policy(ctx)
    vocab = len(tokenizer)
    attn = effective_attn_implementation(model.config)
    assert uses_mask_isolated_rows(model.config, attn), f"the load resolved {attn!r}, where the family does not pack"
    reject_unpackable_model(model, attn)
    dense_model, reference_model = _load_dense_gemma_with_fp32_reference(ctx, tokenizer, attn)
    batch = reversed_order_round(ctx, MOE_ROW_TOKENS, vocab)
    ids, mask, keep = stacked(batch)
    checks, metrics = {}, {}

    def flex_graphs(phase: str) -> int:
        """Compiled variants of FlexAttention alone: the head's log-prob tiles compile theirs at the first loss
        forward on either path."""
        metrics[f"flex_graphs_after_{phase}"] = len(_debug_get_cache_entry_list(flex_attention.__code__))
        return metrics[f"flex_graphs_after_{phase}"]

    flex_graphs("load")
    plan = _plan(batch, MOE_BUDGET)
    order = torch.tensor(plan.order, device=ctx.device)

    def host():
        built = packed_host(model, slots=SLOTS, accelerator=world_accelerator())
        built.use_liger_kernel = False
        return built

    def packed_scores(input_ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return host()._scored_rows(model, input_ids[order], mask[order], keep, order, plan)

    warmed = host()
    warmed.async_config = types.SimpleNamespace(packed_microbatch_tokens=MOE_BUDGET)
    # FSDP2's own hooks finish each backward here, as in every window below.
    warmed._finish_fsdp2_backward = lambda _model: None
    warmed._warm_packed_row_kernels(full_bin=True)
    compiled = flex_graphs("warm_up")

    def recompute_matches_per_row_on_the_family_kernels():
        per_row_host = host()
        per_row_host._packs_microbatches = False
        matmul_calls = []
        matmul = sdpa_flex_sliding._matmul_global_attention
        with torch.no_grad():
            per_row = per_row_host._scored_rows(model, ids, mask, keep, None)
        with (
            kernel_calls() as calls,
            patch.object(
                sdpa_flex_sliding,
                "_matmul_global_attention",
                lambda *args, **kwargs: matmul_calls.append(1) or matmul(*args, **kwargs),
            ),
        ):
            packed = packed_scores(ids)
        flex_graphs("recompute")
        real = mask[:, -keep:].bool()
        diff = (packed - per_row).abs()[real].mean().item()
        metrics.update(recompute_mean_abs_diff=diff, flex_calls=calls[attn], matmul_calls=len(matmul_calls))
        log_all(f"  recompute: mean |packed - per-row| {diff:.3e}, kernels {dict(calls)}, matmul {len(matmul_calls)}")
        assert diff <= LOGP_MEAN_ABS_MAX, f"packed recompute strays {diff:.3e} nats from the per-row one"
        assert calls[attn] > 0, "premise: no packed bin reached FlexAttention"
        assert matmul_calls, "premise: no packed bin reached matmul attention on a global layer"

    def changing_one_row_moves_no_other():
        victim = 0
        changed = ids.clone()
        start = int(mask[victim].nonzero()[0])
        changed[victim, start:] = (changed[victim, start:] + 7) % vocab
        moved = (packed_scores(changed) - packed_scores(ids)).abs() * mask[:, -keep:]
        others = torch.arange(ROWS, device=ctx.device) != victim
        metrics.update(neighbour_drift=moved[others].max().item(), victim_drift=moved[victim].max().item())
        log_all(
            f"  one row changed: its scores moved {metrics['victim_drift']:.3e}, the others' at most "
            f"{metrics['neighbour_drift']:.3e}"
        )
        assert metrics["neighbour_drift"] <= ISOLATED_LOGP_MAX, "a neighbour's tokens reached another row's scores"
        assert metrics["victim_drift"] > 1e-3, "the edit must reach the row it changed"

    def nothing_compiles_after_the_warm_up():
        by_the_end = flex_graphs("windows")
        assert compiled > 0, "premise: the warm-up compiled no FlexAttention graph"
        assert by_the_end == compiled, f"{by_the_end} FlexAttention graphs after the warm-up's {compiled}"

    record_check(checks, "recompute_matches_per_row", recompute_matches_per_row_on_the_family_kernels)
    record_check(checks, "changing_one_row_moves_no_other", changing_one_row_moves_no_other)
    _check_gemma_windows(dense_model, reference_model, batch, checks, metrics)
    record_check(checks, "nothing_compiles_after_the_warm_up", nothing_compiles_after_the_warm_up)
    return {"checks": checks, "metrics": metrics}


_ARM_NAME = "_moe" if ARGS.moe else "_gemma" if ARGS.gemma else ""


@gpu_test_main(exact_world_size=2, prefix=f"env_packed_microbatches{_ARM_NAME}")
def run(ctx) -> dict:
    if ARGS.gemma:
        return run_gemma(ctx)
    return run_moe(ctx) if ARGS.moe else run_dense(ctx)


if __name__ == "__main__":
    run()
