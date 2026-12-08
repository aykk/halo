#!/usr/bin/env python
"""T4 tests: ``HALO_SINGLE_BIN_FUSED_LOSS=1`` fuses the environmental GRPO no-grad scoring pass into the single active
loss forward whenever ``plan.num_bins == 1``, preserving exact round-wide IS masks (geo_band, veto, opsm), token-mass
balance, trust-region breaker, KL clamping, gradients, completion logs and metrics, while falling back cleanly on
multi-bin rounds and keeping base intact when unset."""

from __future__ import annotations

import types
from collections import defaultdict
from contextlib import nullcontext

import pytest
import torch

from halo.configs.grpo_environmental import AsyncRolloutConfig, ISRMaskConfig
from halo.diagnostics.phase_timers import PhaseTimers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.env import single_bin_fused_loss
from halo.trainers.grpo.environmental.step_batch import (
    IS_WEIGHTS_FROM_LOSS_FORWARD_KEY,
    ZERO_GRADIENT_ROUND_KEY,
    BatchBuildFence,
)
from halo.trainers.grpo.environmental.trajectory_tokenize import TurnRow
from halo.trainers.grpo.objective.logratio import UPDATE_SKIPPED_KEY
from halo.trainers.grpo.rollout.completions_logging import unbounded_completion_logs
from tests.common.env_grpo_batch import episode
from tests.common.length_deal import packed_host, single_process_accelerator, tiny_llama
from tests.common.world_metrics import attach_world_metrics

_VOCAB = 64
_SLOTS = 4
_CLOSE = 7


def _make_round_rows(model, *, drift_scale: float = 0.08, seed: int = 17) -> tuple[list, list[list[TurnRow]]]:
    """Two GRPO groups of 2 episodes each: group 0 has non-degenerate rewards (1.0 vs 0.0) with multi-turn rows, a
    forced close, and a negative_only row; group 1 is degenerate (0.5 vs 0.5) so it is dropped."""
    gen = torch.Generator().manual_seed(seed)
    # Build deterministic token sequences with shared group prefixes.
    p0 = torch.tensor([5, 11, 12, 13], dtype=torch.long)
    p1 = torch.tensor([5, 21, 22, 23], dtype=torch.long)
    c0a = torch.tensor([14, _CLOSE, 15, 16], dtype=torch.long)
    c0b = torch.tensor([17, 18, 19], dtype=torch.long)
    c1a = torch.tensor([24, 25, 26, 27], dtype=torch.long)
    c1b = torch.tensor([28, 29, 30], dtype=torch.long)
    c2 = torch.tensor([31, 32, 33], dtype=torch.long)
    c3 = torch.tensor([34, 35, 36], dtype=torch.long)

    def true_logps(prompt: torch.Tensor, comp: torch.Tensor) -> torch.Tensor:
        ids = torch.cat([prompt, comp]).unsqueeze(0)
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0, prompt.numel() - 1 : -1]
            lps = torch.log_softmax(logits.float(), dim=-1)
            return lps.gather(-1, comp.unsqueeze(-1)).squeeze(-1)

    def make_turn(
        prompt: torch.Tensor,
        comp: torch.Tensor,
        *,
        drift: float,
        forced_idx: int | None = None,
        neg_only: bool = False,
    ) -> TurnRow:
        lp = true_logps(prompt, comp)
        noise = torch.randn(comp.numel(), generator=gen) * drift
        samp = lp - noise
        if forced_idx is not None:
            samp[forced_idx] = 0.0
        return TurnRow(prompt, comp, torch.ones(comp.numel(), dtype=torch.long), samp, None, neg_only)

    ep0_turns = [
        make_turn(p0, c0a, drift=drift_scale, forced_idx=1),
        make_turn(torch.cat([p0, c0a]), c0b, drift=drift_scale),
    ]
    ep1_turns = [
        make_turn(p0, c1a, drift=drift_scale * 2.5),
        make_turn(torch.cat([p0, c1a]), c1b, drift=drift_scale, neg_only=True),
    ]
    ep2_turns = [make_turn(p1, c2, drift=drift_scale)]
    ep3_turns = [make_turn(p1, c3, drift=drift_scale)]
    episodes = [episode(1.0), episode(0.0), episode(0.5), episode(0.5)]
    return episodes, [ep0_turns, ep1_turns, ep2_turns, ep3_turns]


def _make_full_host(
    *,
    budget: int,
    beta: float = 0.0,
    skip_update_masked_frac: float | None = 0.6,
    isr_masks: ISRMaskConfig | None = None,
    balance_token_mass: bool = True,
    forced_close_ids: tuple[int, ...] | None = (_CLOSE,),
):
    model = tiny_llama(_VOCAB, 0)
    ref_model = tiny_llama(_VOCAB, 9) if beta != 0.0 else None
    host = attach_world_metrics(
        packed_host(model, slots=_SLOTS, loss_type="dapo", accelerator=single_process_accelerator())
    )
    host.ref_model = ref_model
    host.beta = beta
    host.args.scale_rewards = "group"
    host.args.mask_truncated_completions = False
    host.args.use_bias_correction_kl = False
    host.async_config = AsyncRolloutConfig(
        train_on_sampled_tokens=True,
        drop_degenerate_groups=True,
        balance_token_mass=balance_token_mass,
        skip_update_masked_frac=skip_update_masked_frac,
        scale_rewards_std_floor=0.0,
    )
    host._level_reasoning_terms = {None: (None, 0.0)}
    host._carry_reasoning = False
    host._is_correction = True
    host._forced_close_ids = forced_close_ids
    host._isr_mask_config = (
        isr_masks
        if isr_masks is not None
        else ISRMaskConfig(geo_band_min=0.85, geo_band_max=1.18, veto_min=0.10, opsm_delta=0.15)
    )
    host._breaker_tripped_this_step = False
    host.callback_handler = types.SimpleNamespace(callbacks=[])
    host._routing_injector = None
    host._score_centering = None
    host._early_scoring = False
    host._batch_errors = BatchBuildFence()
    host._phase_timers = PhaseTimers(enabled=False)
    host.vllm_importance_sampling_clip_max = 2.0
    host.num_iterations = 1
    host.num_generations = host.num_generations_eval = 2
    host.pad_token_id, host.eos_token_id = 0, 2
    host._offered_packed_microbatch_tokens = budget
    host._packs_microbatches = True
    host._packed_dispatch_ceiling = None
    host._skips_logprob_pass = False
    host._single_bin_fused_state = None
    host._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    host._save_completions, host.log_completions = True, False
    host._logs = unbounded_completion_logs()
    host.parallelism_config = ParallelismConfig()
    host._get_tp_or_etp_process_group = lambda: None
    if ref_model is not None:
        host._reference_policy = lambda: nullcontext(ref_model)
    return host


def _run_round(host, episodes, per_traj_rows):
    host._tokenize_step_rows = lambda _results: per_traj_rows
    policy_fwd_calls = 0

    def count_hook(_mod, _inp):
        nonlocal policy_fwd_calls
        policy_fwd_calls += 1

    handle = host.model.model.register_forward_pre_hook(count_hook)
    try:
        layout = host._build_training_tensors(episodes, torch.device("cpu"), "train", 0, [[] for _ in episodes])
        host._generate_and_score_completions = lambda _inputs: dict(layout)
        host._step, host._buffered_inputs = 0, None
        total_loss = 0.0
        for _ in range(host.args.steps_per_generation):
            inputs = host._prepare_inputs({})
            host._step += 1
            loss = host.compute_loss(host.model, inputs)
            loss.backward()
            total_loss += loss.item()
    finally:
        handle.remove()
    grads = {name: p.grad.clone() for name, p in host.model.named_parameters() if p.grad is not None}
    return total_loss, grads, policy_fwd_calls


def test_single_bin_fused_loss_default_off_keeps_base_intact(monkeypatch):
    monkeypatch.delenv("HALO_SINGLE_BIN_FUSED_LOSS", raising=False)
    assert single_bin_fused_loss() is False
    assert rank_uniform_settings()["HALO_SINGLE_BIN_FUSED_LOSS"] is False
    host = _make_full_host(budget=256)
    assert host._can_single_bin_fuse("train") is False


@pytest.mark.parametrize("beta", [0.0, 0.04], ids=["beta=0", "beta=0.04"])
def test_single_bin_fused_matches_two_pass_loss_grads_and_all_metrics(monkeypatch, beta):
    monkeypatch.setenv("HALO_SKIP_ZERO_LOSS_NO_GRAD", "1")

    monkeypatch.delenv("HALO_SINGLE_BIN_FUSED_LOSS", raising=False)
    ref_host = _make_full_host(budget=256, beta=beta)
    episodes_ref, rows_ref = _make_round_rows(ref_host.model)
    loss_ref, grads_ref, calls_ref = _run_round(ref_host, episodes_ref, rows_ref)

    monkeypatch.setenv("HALO_SINGLE_BIN_FUSED_LOSS", "1")
    fused_host = _make_full_host(budget=256, beta=beta)
    episodes_fused, rows_fused = _make_round_rows(fused_host.model)
    loss_fused, grads_fused, calls_fused = _run_round(fused_host, episodes_fused, rows_fused)

    assert calls_ref == 2 and calls_fused == 1, f"expected 2->1 policy forward, got {calls_ref}->{calls_fused}"
    assert max(g.abs().max().item() for g in grads_ref.values()) > 1e-3
    if beta > 0.0:
        assert abs(loss_ref) > 1e-4
    assert loss_fused == pytest.approx(loss_ref, rel=1e-5, abs=1e-6)
    assert fused_host._single_bin_fused_state is None
    assert fused_host._breaker_tripped_this_step is ref_host._breaker_tripped_this_step

    assert grads_fused.keys() == grads_ref.keys()
    for name in grads_ref:
        assert torch.allclose(grads_fused[name], grads_ref[name], rtol=1e-4, atol=1e-5), name

    assert ref_host._metrics["train"][IS_WEIGHTS_FROM_LOSS_FORWARD_KEY] == [0.0]
    assert fused_host._metrics["train"][IS_WEIGHTS_FROM_LOSS_FORWARD_KEY] == [1.0]
    ref_keys = set(ref_host._metrics["train"]) - {IS_WEIGHTS_FROM_LOSS_FORWARD_KEY}
    fused_keys = set(fused_host._metrics["train"]) - {IS_WEIGHTS_FROM_LOSS_FORWARD_KEY}
    assert fused_keys == ref_keys
    for key in sorted(ref_keys):
        assert fused_host._metrics["train"][key] == pytest.approx(
            ref_host._metrics["train"][key], rel=1e-4, abs=1e-6
        ), key
    assert list(fused_host._logs["advantages"]) == pytest.approx(
        list(ref_host._logs["advantages"]), rel=1e-5, abs=1e-6
    )


def test_single_bin_fused_trips_breaker_identically_to_two_pass(monkeypatch):
    monkeypatch.setenv("HALO_SKIP_ZERO_LOSS_NO_GRAD", "1")
    strict_masks = ISRMaskConfig(geo_band_min=0.999, geo_band_max=1.001, veto_min=0.99, opsm_delta=0.001)

    monkeypatch.delenv("HALO_SINGLE_BIN_FUSED_LOSS", raising=False)
    ref_host = _make_full_host(budget=256, skip_update_masked_frac=0.1, isr_masks=strict_masks)
    ep_ref, rows_ref = _make_round_rows(ref_host.model, drift_scale=0.5)
    loss_ref, grads_ref, _ = _run_round(ref_host, ep_ref, rows_ref)

    monkeypatch.setenv("HALO_SINGLE_BIN_FUSED_LOSS", "1")
    fused_host = _make_full_host(budget=256, skip_update_masked_frac=0.1, isr_masks=strict_masks)
    ep_fused, rows_fused = _make_round_rows(fused_host.model, drift_scale=0.5)
    loss_fused, grads_fused, calls_fused = _run_round(fused_host, ep_fused, rows_fused)

    assert calls_fused == 1
    assert ref_host._breaker_tripped_this_step is True
    assert fused_host._breaker_tripped_this_step is True
    assert ref_host._metrics["train"][UPDATE_SKIPPED_KEY] == [1.0]
    assert fused_host._metrics["train"][UPDATE_SKIPPED_KEY] == [1.0]
    assert fused_host._metrics["train"][ZERO_GRADIENT_ROUND_KEY] == [1.0]
    assert loss_ref == 0.0 and loss_fused == 0.0
    for name in grads_ref:
        assert torch.allclose(grads_fused[name], torch.zeros_like(grads_fused[name]), atol=1e-7), name
    assert all(a == 0.0 for a in fused_host._logs["advantages"])


def test_single_bin_fused_falls_back_seamlessly_on_multi_bin_round(monkeypatch):
    monkeypatch.setenv("HALO_SKIP_ZERO_LOSS_NO_GRAD", "1")
    # Budget 20 forces the 4 trained rows (~8-11 tokens each) into >= 2 bins -> must fall back cleanly!
    monkeypatch.delenv("HALO_SINGLE_BIN_FUSED_LOSS", raising=False)
    ref_host = _make_full_host(budget=20)
    ep_ref, rows_ref = _make_round_rows(ref_host.model)
    loss_ref, grads_ref, calls_ref = _run_round(ref_host, ep_ref, rows_ref)

    monkeypatch.setenv("HALO_SINGLE_BIN_FUSED_LOSS", "1")
    fused_host = _make_full_host(budget=20)
    ep_fused, rows_fused = _make_round_rows(fused_host.model)
    loss_fused, grads_fused, calls_fused = _run_round(fused_host, ep_fused, rows_fused)

    assert calls_ref >= 4 and calls_fused == calls_ref
    assert fused_host._single_bin_fused_state is None
    assert fused_host._metrics["train"][IS_WEIGHTS_FROM_LOSS_FORWARD_KEY] == [0.0]
    assert loss_fused == pytest.approx(loss_ref, rel=1e-5, abs=1e-6)
    for name in grads_ref:
        assert torch.allclose(grads_fused[name], grads_ref[name], rtol=1e-4, atol=1e-5), name


def test_single_bin_fused_handles_all_degenerate_empty_bin_round(monkeypatch):
    monkeypatch.setenv("HALO_SKIP_ZERO_LOSS_NO_GRAD", "1")
    monkeypatch.setenv("HALO_SINGLE_BIN_FUSED_LOSS", "1")
    host = _make_full_host(budget=256)
    _, rows = _make_round_rows(host.model)
    tied_episodes = [episode(1.0), episode(1.0), episode(0.0), episode(0.0)]
    loss, grads, calls = _run_round(host, tied_episodes, rows)

    assert calls == 1
    assert loss == 0.0
    assert host._single_bin_fused_state is None
    assert host._metrics["train"][IS_WEIGHTS_FROM_LOSS_FORWARD_KEY] == [1.0]
    assert host._metrics["train"][ZERO_GRADIENT_ROUND_KEY] == [1.0]
    for g in grads.values():
        assert torch.allclose(g, torch.zeros_like(g), atol=1e-7)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
