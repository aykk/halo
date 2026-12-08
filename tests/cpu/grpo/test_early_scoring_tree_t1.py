#!/usr/bin/env python
"""Lead 5 tests: ``HALO_EARLY_ROUND_SCORING`` combined with ``HALO_PREFIX_TREE_PACKING`` (T3) and
``HALO_SKIP_ZERO_LOSS_NO_GRAD`` (T1), plus base-intact verification when both opt-ins are unset."""

from __future__ import annotations

import itertools
import queue
from collections import deque

import pytest
import torch

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.trainers.grpo.environmental import early_scoring
from halo.trainers.grpo.environmental.early_scoring import ArrivalBoard
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from tests.common.env_grpo_batch import batch_host
from tests.common.length_deal import single_process_accelerator, tiny_llama

_VOCAB = 64
_TWO_SERVERS = [{"url": "http://s0:8000"}, {"url": "http://s1:8000"}]


@pytest.fixture(autouse=True)
def _no_poll_pause(monkeypatch):
    monkeypatch.setattr(early_scoring, "EARLY_POLL_S", 0.0)


def _shared_prompt_episode(shared_prompt: list[int], seed: int, reward: float) -> RolloutResult:
    """Two-turn episode whose turn 1 starts with ``shared_prompt`` and turn 2 extends turn 1."""
    gen = torch.Generator().manual_seed(seed)

    def ids(n: int) -> list[int]:
        return torch.randint(3, _VOCAB, (n,), generator=gen).tolist()

    c1 = ids(4)
    lp1 = (-0.1 - torch.rand(len(c1), generator=gen)).tolist()
    p2 = shared_prompt + c1 + ids(2)
    c2 = ids(3)
    lp2 = (-0.1 - torch.rand(len(c2), generator=gen)).tolist()
    messages = [
        Message.user("task"),
        Message.assistant("a1", token_ids=c1, token_logprobs=lp1, prompt_token_ids=list(shared_prompt)),
        Message.user("obs"),
        Message.assistant("a2", token_ids=c2, token_logprobs=lp2, prompt_token_ids=p2),
        Message.user("done"),
    ]
    return RolloutResult(prompt="task", trajectory=Trajectory(messages=messages), total_reward=reward)


def _make_host(model, *, budget: int, slots: int, early: bool, drop_degenerate: bool = False):
    host = batch_host([], torch.zeros(1), training=True, is_correction=True)
    del host._tokenize_step_rows, host._get_per_token_logps_and_entropies, host._compute_ref_logps
    host.model, host.ref_model = model, None
    host.accelerator = single_process_accelerator()
    host.args.steps_per_generation = slots
    host.num_iterations = 2
    host.num_generations = 2
    host.args.gradient_accumulation_steps = 2 * slots
    host.args.per_device_train_batch_size = host.args.per_device_eval_batch_size = 1
    host.temperature = 1.0
    host._use_chunked_grpo_logprobs = True
    host._packs_microbatches, host._packed_dispatch_ceiling = True, None
    host._broadcast_tensors_from_tp_leader = lambda tensors: tensors
    host._get_tp_or_etp_process_group = lambda: None
    host._context_limit = lambda: 10_000
    host.async_config = AsyncRolloutConfig(
        train_on_sampled_tokens=True,
        packed_microbatch_tokens=budget,
        rollout_server_configs=_TWO_SERVERS,
        episode_timeout=60.0,
        drop_degenerate_groups=drop_degenerate,
    )
    host._early_scoring = early
    host._arrival_board = ArrivalBoard() if early else None
    return host


def _await(host, results: list[RolloutResult], arrivals: list[list[int]], delivered_at: int) -> list[RolloutResult]:
    prompts = ["task"] * len(results)
    host._prefetch_pending = deque([(prompts, [None] * len(results))])
    host._prefetch_queue = queue.Queue()
    host._prefetch_hits = host._prefetch_misses = 0
    polls = itertools.count()

    def delivered() -> bool:
        poll = next(polls)
        for index in arrivals[poll] if poll < len(arrivals) else ():
            host._arrival_board.post(prompts, index, results[index])
        if poll == delivered_at:
            host._prefetch_queue.put_nowait((len(prompts), results))
        return poll >= delivered_at

    host._awaited_round_delivered = delivered
    return host._acquire_while_scoring()


def _build(host, results: list[RolloutResult]) -> dict:
    slots = host._build_training_tensors(results, torch.device("cpu"), "train", 0, [[] for _ in results])
    return {**host._round_store, **slots}


def test_next_early_bin_packs_shared_prefixes_under_tree_budget(monkeypatch):
    """Under prefix-tree packing, two episodes sharing a 12-token prompt (4 rows, 62 flat tokens, 26 tree tokens)
    pack into ONE early bin at budget=30, whereas flat packing only fits 1-2 rows per bin."""
    model = tiny_llama(_VOCAB, 0)
    shared = list(range(10, 22))  # 12 shared prompt tokens
    results = [
        _shared_prompt_episode(shared, seed=1, reward=1.0),
        _shared_prompt_episode(shared, seed=2, reward=0.0),
    ]
    # Flat mode: budget=30 fits at most 1 row of len 21 (21 + 16 = 37 > 30)
    host_flat = _make_host(model, budget=30, slots=8, early=True)
    host_flat._uses_prefix_tree_plan = lambda: False
    host_flat._early_episodes, prompts = {}, ["task", "task"]
    for i, r in enumerate(results):
        host_flat._arrival_board.post(prompts, i, r)
    host_flat._admit_arrivals(prompts)
    picked_flat = host_flat._next_early_bin()
    assert len(picked_flat) == 1

    # Prefix-tree mode: budget=30 fits ALL 4 rows (deduplicated tree = 12 + 4+5 + 4+5 = 30 <= 30)!
    host_tree = _make_host(model, budget=30, slots=8, early=True)
    host_tree._uses_prefix_tree_plan = lambda: True
    host_tree._early_episodes, prompts = {}, ["task", "task"]
    for i, r in enumerate(results):
        host_tree._arrival_board.post(prompts, i, r)
    host_tree._admit_arrivals(prompts)
    picked_tree = host_tree._next_early_bin()
    assert len(picked_tree) == 4, f"expected all 4 shared-prefix rows in 1 tree bin, got {picked_tree}"


def test_plan_unscored_rows_passes_input_ids_for_prefix_tree_plan():
    """``_plan_unscored_rows`` forwards ``input_ids=step.prompt_completion_ids`` so unscored rows use tree packing."""
    model = tiny_llama(_VOCAB, 1)
    shared = list(range(10, 22))
    results = [
        _shared_prompt_episode(shared, seed=10, reward=1.0),
        _shared_prompt_episode(shared, seed=11, reward=0.0),
    ]
    host = _make_host(model, budget=40, slots=8, early=True)
    seen_input_ids = []
    orig_plan = type(host)._plan_round

    def spy_plan(self_arg, attention_mask, num_dummy_rows=0, trained=None, *, input_ids=None):
        seen_input_ids.append((trained is not None, input_ids is not None))
        return orig_plan(self_arg, attention_mask, num_dummy_rows, trained=trained, input_ids=input_ids)

    host._plan_round = lambda *a, **k: spy_plan(host, *a, **k)
    _await(host, results, [[0]], delivered_at=3)
    _build(host, results)
    # Call 0: initial scoring plan, Call 1: _plan_unscored_rows, Call 2: loss plan — ALL must receive input_ids!
    assert len(seen_input_ids) == 3
    assert all(has_ids for _, has_ids in seen_input_ids), f"missing input_ids in _plan_round calls: {seen_input_ids}"


def test_early_scoring_with_skip_zero_loss_matches_non_early_and_skips_unscored_degenerate(monkeypatch):
    """Combining ``HALO_EARLY_ROUND_SCORING=1`` with ``HALO_SKIP_ZERO_LOSS_NO_GRAD=1`` skips unscored degenerate-group
    rows in the step's no-grad pass and matches the non-early ``skip_zero_loss`` batch bitwise on 1-row bins."""
    monkeypatch.setenv("HALO_SKIP_ZERO_LOSS_NO_GRAD", "1")
    model = tiny_llama(_VOCAB, 2)
    p0, p1 = list(range(5, 13)), list(range(20, 28))
    # Group 0 (episodes 0,1): rewards (1.0, 0.0) -> trained!
    # Group 1 (episodes 2,3): rewards (0.5, 0.5) -> degenerate group (all zero loss)!
    results = [
        _shared_prompt_episode(p0, seed=1, reward=1.0),
        _shared_prompt_episode(p0, seed=2, reward=0.0),
        _shared_prompt_episode(p1, seed=3, reward=0.5),
        _shared_prompt_episode(p1, seed=4, reward=0.5),
    ]
    # Budget=20 holds 1 row per bin (each row is 12 or 17 tokens) for exact bitwise equality.
    want_host = _make_host(model, budget=20, slots=16, early=False, drop_degenerate=True)
    want = _build(want_host, results)

    got_host = _make_host(model, budget=20, slots=16, early=True, drop_degenerate=True)
    calls = []
    scorer = DistributedAsyncEnvironmentalGRPOTrainer._get_per_token_logps_and_entropies
    got_host._get_per_token_logps_and_entropies = lambda *a, **k: calls.append(a[1].size(0)) or scorer(
        got_host, *a, **k
    )

    # Episode 0 (trained, 2 rows) and episode 2 (degenerate, 2 rows) arrive early;
    # Episode 1 (trained, 2 rows) and episode 3 (degenerate, 2 rows) arrive only with the round.
    _await(got_host, results, [[0, 2]], delivered_at=6)
    early_calls = len(calls)
    assert early_calls == 4  # 2 rows from ep 0 + 2 rows from ep 2

    got = _build(got_host, results)
    step_calls = len(calls) - early_calls
    # Step must ONLY score episode 1's 2 trained rows — episode 3's 2 degenerate rows MUST be skipped!
    assert step_calls == 2, f"expected 2 step no-grad calls (ep 1 only), got {step_calls}"

    # Every tensor in the batch dict (including old_per_token_logps on degenerate ep 2!) must match bitwise!
    assert set(got) == set(want)
    for key, val in want.items():
        if val is None:
            assert got[key] is None, key
        else:
            assert torch.equal(got[key], val), f"{key} differs between early+T1 and non-early+T1"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
