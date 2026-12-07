#!/usr/bin/env python
"""Early scoring of a prefetched round (``HALO_EARLY_ROUND_SCORING``): the episodes that finish while a step waits are
scored then, on the step's weights, and the step's batch is the batch it builds scoring the whole round after it
arrives. Ranks that see different arrivals run one schedule of polls and scoring calls, and unset changes nothing."""

import asyncio
import contextlib
import itertools
import logging
import queue
import types
from collections import deque

import pytest
import torch
import torch.distributed as dist

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.distributed.parallelism_config import ParallelismConfig
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.environments.rollouts.ray_actors import RolloutManager
from halo.trainers.grpo.environmental import early_scoring
from halo.trainers.grpo.environmental.async_rollouts import AsyncRolloutMixin
from halo.trainers.grpo.environmental.early_scoring import (
    EARLY_SCORED_ROW_FRAC_KEY,
    EARLY_SCORING_ROUNDS_KEY,
    ArrivalBoard,
)
from halo.trainers.grpo.environmental.step_batch import TrajectoryRowMap
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from tests.common.env_grpo_batch import batch_host
from tests.common.gloo import run_gloo_ranks
from tests.common.length_deal import single_process_accelerator, tiny_llama

_VOCAB = 64
_TWO_SERVERS = [{"url": "http://s0:8000"}, {"url": "http://s1:8000"}]
# Three turns an episode, (observation tokens, sampled tokens), each a row whose prompt is the previous row's whole
# sequence plus the observation: rows of 8, 11 and 13 tokens.
_TURNS = ((4, 4), (1, 2), (1, 1))
_REWARDS = (1.0, 0.0, 0.5, 0.25)
# A budget that holds every row but no two: each bin, early or at the step, is one row's single-document call.
_ONE_ROW_BUDGET, _ONE_ROW_SLOTS = 13, 16


def _episode(seed: int, reward: float, turns=_TURNS) -> RolloutResult:
    """An episode with the engine's ids on every turn, as ``train_on_sampled_tokens`` trains it."""
    gen = torch.Generator().manual_seed(seed)

    def ids(n: int) -> list[int]:
        return torch.randint(3, _VOCAB, (n,), generator=gen).tolist()

    messages, prompt, completion = [Message.user("task")], [], []
    for growth, length in turns:
        prompt = prompt + completion + ids(growth)
        completion = ids(length)
        logprobs = (-0.1 - torch.rand(length, generator=gen)).tolist()
        messages += [
            Message.assistant("a", token_ids=completion, token_logprobs=logprobs, prompt_token_ids=list(prompt)),
            Message.user("observation"),
        ]
    return RolloutResult(prompt="task", trajectory=Trajectory(messages=messages), total_reward=reward)


def _round(seed: int = 0, rewards=_REWARDS) -> list[RolloutResult]:
    return [_episode(seed * 100 + i, reward) for i, reward in enumerate(rewards)]


def _host(model, *, budget: int, slots: int, early: bool):
    """The environmental trainer's real batch build and packed scorer over a tiny Llama, its rows tokenized from the
    engine's ids; ``early`` arms early scoring as the construction gate would."""
    host = batch_host([], torch.zeros(1), training=True, is_correction=True)
    del host._tokenize_step_rows, host._get_per_token_logps_and_entropies, host._compute_ref_logps
    host.model, host.ref_model = model, None
    host.accelerator = single_process_accelerator()
    host.args.steps_per_generation = slots
    # Two iterations, so the recompute is also the round's old log-probs, which the round store keeps whole.
    host.num_iterations = 2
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
    )
    host._early_scoring = early
    host._arrival_board = ArrivalBoard() if early else None
    return host


def _await(host, results: list[RolloutResult], arrivals: list[list[int]], delivered_at: int) -> list[RolloutResult]:
    """The real wait and acquire of ``results`` as the step's one prefetched round: poll ``p`` posts the episodes
    ``arrivals[p]`` to the board, and the worker delivers the round at poll ``delivered_at``."""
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


def _assert_same_batch(got: dict, want: dict, **tolerance) -> None:
    assert set(got) == set(want)
    for key, value in want.items():
        if value is None:
            assert got[key] is None, key
        elif tolerance and value.is_floating_point():
            torch.testing.assert_close(got[key], value, **tolerance, msg=key)
        else:
            assert torch.equal(got[key], value), f"{key} differs from the batch scored after the round"


@pytest.fixture(autouse=True)
def _no_poll_pause(monkeypatch):
    monkeypatch.setattr(early_scoring, "EARLY_POLL_S", 0.0)


def test_early_scores_give_the_batch_the_step_builds_after_the_round_bitwise_in_one_row_bins():
    model = tiny_llama(_VOCAB, 0)
    results = _round()
    want = _build(_host(model, budget=_ONE_ROW_BUDGET, slots=_ONE_ROW_SLOTS, early=False), results)
    host = _host(model, budget=_ONE_ROW_BUDGET, slots=_ONE_ROW_SLOTS, early=True)
    calls = []
    scorer = DistributedAsyncEnvironmentalGRPOTrainer._get_per_token_logps_and_entropies
    host._get_per_token_logps_and_entropies = lambda *a, **k: calls.append(a[1].size(0)) or scorer(host, *a, **k)
    # Episodes 0 and 2 finish first, 1 later, 3 only with the round: 9 rows score early, one call each.
    acquired = _await(host, results, [[0, 2], [], [1]], delivered_at=12)
    assert acquired is results
    early_calls = len(calls)
    assert early_calls == 9 and set(calls) == {1}
    got = _build(host, results)
    _assert_same_batch(got, want)
    assert torch.count_nonzero(got["old_per_token_logps"]) > 0
    assert len(calls) - early_calls == 3, "the step scores only the rows the wait left: episode 3's three turns"
    assert host._metrics["train"][EARLY_SCORED_ROW_FRAC_KEY] == [pytest.approx(9 / 12)]
    assert host._metrics["train"][EARLY_SCORING_ROUNDS_KEY] == [9.0]


def test_early_scores_match_the_step_in_shared_bins_within_the_packed_calls_noise():
    """With several rows a bin, a row's early bin holds other rows than its step bin; the packed call isolates each
    row, so only the accumulation order of the shared matmuls moves, as packing's own bin composition does."""
    model = tiny_llama(_VOCAB, 1)
    results = _round(seed=3)
    want = _build(_host(model, budget=40, slots=4, early=False), results)
    host = _host(model, budget=40, slots=4, early=True)
    _await(host, results, [[1], [0, 3]], delivered_at=6)
    got = _build(host, results)
    _assert_same_batch(got, want, rtol=0, atol=1e-6)
    assert host._metrics["train"][EARLY_SCORED_ROW_FRAC_KEY] == [pytest.approx(9 / 12)]


def test_a_round_already_in_scores_nothing_early_and_a_fallback_round_takes_no_early_score():
    model = tiny_llama(_VOCAB, 2)
    results = _round(seed=5)
    host = _host(model, budget=_ONE_ROW_BUDGET, slots=_ONE_ROW_SLOTS, early=True)
    _await(host, results, [[0, 1, 2, 3]], delivered_at=0)
    assert host._early_episodes == {}, "a round in on every rank at the first poll goes to the step whole"
    # The step's own collection of a failed round brings other result objects: nothing the wait scored applies.
    _await(host, results, [[0, 1]], delivered_at=8)
    fallback = _round(seed=5)
    want = _build(_host(model, budget=_ONE_ROW_BUDGET, slots=_ONE_ROW_SLOTS, early=False), fallback)
    _assert_same_batch(_build(host, fallback), want)
    assert host._metrics["train"][EARLY_SCORED_ROW_FRAC_KEY][-1] == 0.0


def test_an_episode_tokenized_to_other_rows_at_the_step_is_scored_there_and_warned(caplog):
    model = tiny_llama(_VOCAB, 2)
    results = _round(seed=6)
    host = _host(model, budget=_ONE_ROW_BUDGET, slots=_ONE_ROW_SLOTS, early=True)
    _await(host, results, [[0, 1]], delivered_at=8)
    # A tokenization that moved between the wait and the step (it never does): the step must not take the scores.
    results[0].trajectory.messages[1].token_ids = results[0].trajectory.messages[1].token_ids[::-1]
    want = _build(_host(model, budget=_ONE_ROW_BUDGET, slots=_ONE_ROW_SLOTS, early=False), results)
    with caplog.at_level(logging.WARNING):
        got = _build(host, results)
    _assert_same_batch(got, want)
    assert "1 arrived episode(s) tokenized to other rows" in caplog.text
    assert host._metrics["train"][EARLY_SCORED_ROW_FRAC_KEY] == [pytest.approx(3 / 12)]


def test_an_arrival_whose_tokenization_records_a_failure_is_left_to_the_step_and_off_the_fence():
    host = _host(tiny_llama(_VOCAB, 0), budget=_ONE_ROW_BUDGET, slots=_ONE_ROW_SLOTS, early=True)
    host._batch_errors.record("an earlier failure")
    host._context_limit = lambda: 4
    host._early_episodes, prompts = {}, ["task"]
    host._arrival_board.post(prompts, 1, _round()[1])
    host._admit_arrivals(prompts)
    assert host._early_episodes == {}, "a row past the context window is the step's to record"
    assert host._batch_errors.reason == "an earlier failure", "the wait must leave the fence as it found it"


def test_unset_arms_nothing_and_the_build_plans_as_before(monkeypatch):
    monkeypatch.delenv("HALO_EARLY_ROUND_SCORING", raising=False)
    model = tiny_llama(_VOCAB, 0)
    host = _host(model, budget=_ONE_ROW_BUDGET, slots=_ONE_ROW_SLOTS, early=False)
    host._configure_early_scoring()
    assert host._early_scoring is False and host._arrival_board is None
    plans = []
    plan = type(host)._plan_round
    host._plan_round = lambda *a, **k: plans.append(k.get("trained")) or plan(host, *a, **k)
    _build(host, _round())
    assert len(plans) == 2 and plans[0] is None, "the scoring plan over every row, then the loss plan"
    assert EARLY_SCORED_ROW_FRAC_KEY not in host._metrics["train"]


def _gated_host(monkeypatch, **changes):
    monkeypatch.setenv("HALO_EARLY_ROUND_SCORING", "1")
    host = _host(tiny_llama(_VOCAB, 0), budget=64, slots=4, early=False)
    host._prefetch_enabled = True
    host._skips_logprob_pass = False
    host.parallelism_config = ParallelismConfig()
    for name, value in changes.items():
        setattr(host, name, value)
    return host


def test_a_run_that_passes_every_gate_arms(monkeypatch, caplog):
    host = _gated_host(monkeypatch)
    with caplog.at_level(logging.INFO):
        host._configure_early_scoring()
    assert host._early_scoring is True and isinstance(host._arrival_board, ArrivalBoard)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"_prefetch_enabled": False}, "prefetch is off"),
        ({"_is_correction": False, "num_iterations": 1}, "no no-grad recompute"),
        ({"_skips_logprob_pass": True}, "no no-grad recompute"),
        ({"_packs_microbatches": False}, "scored per row"),
        ({"async_config": AsyncRolloutConfig(routing_replay="recompute")}, "routing_replay: recompute"),
        ({"parallelism_config": types.SimpleNamespace(is_tp_mode=True, is_expert_tp_mode=False)}, "TP and ETP"),
    ],
)
def test_a_run_it_cannot_serve_stays_unarmed_with_one_warning(monkeypatch, caplog, changes, reason):
    host = _gated_host(monkeypatch, **changes)
    host.args.gradient_accumulation_steps = host.args.steps_per_generation * host.num_iterations
    with caplog.at_level(logging.WARNING):
        host._configure_early_scoring()
    assert host._early_scoring is False and host._arrival_board is None
    assert reason in caplog.text and "HALO_EARLY_ROUND_SCORING left this run" in caplog.text


def test_the_board_keeps_each_round_apart_and_forgets_a_discarded_one():
    board, older, younger = ArrivalBoard(), ["a", "a"], ["b", "b"]
    board.post(older, 1, "r1")
    board.post(younger, 0, "y0")
    board.post(older, 0, "r0")
    assert board.take(older) == [(1, "r1"), (0, "r0")]
    assert board.take(older) == [], "a take hands each arrival once"
    board.discard(older)
    assert board.take(older) == [] and board.take(younger) == [(0, "y0")]
    board.post(younger, 1, "y1")
    board.clear()
    assert board.take(younger) == []


def test_collect_rollouts_reports_each_finished_episode_and_no_failed_one():
    manager = object.__new__(RolloutManager)
    manager._started, manager.max_concurrent = True, 2

    @contextlib.contextmanager
    def episode_config():
        yield None, None

    async def play(prompt, ctx, config, adapter):
        if prompt == "boom":
            raise RuntimeError("engine down")
        return RolloutResult(prompt=prompt)

    manager._episode_config, manager._play_leased = episode_config, play
    reported = []
    results = asyncio.run(
        manager.collect_rollouts(["a", "boom", "c"], on_result=lambda i, r: reported.append((i, r.prompt)))
    )
    assert sorted(reported) == [(0, "a"), (2, "c")]
    assert [r.prompt for r in results] == ["a", "boom", "c"] and results[1].error


class _Worker(AsyncRolloutMixin):
    def __init__(self, board):
        self._arrival_board = board
        self.calls = []
        self._rollout_manager = types.SimpleNamespace(collect_rollouts=self._collect)

    async def _collect(self, prompts, contexts, **kwargs):
        self.calls.append(sorted(kwargs))
        if "on_result" in kwargs:
            for i, prompt in enumerate(prompts):
                kwargs["on_result"](i, f"episode:{prompt}")
        return [f"episode:{p}" for p in prompts]


@pytest.mark.parametrize("armed", [False, True])
def test_the_worker_posts_each_episode_under_its_round_only_when_armed(armed):
    board = ArrivalBoard() if armed else None
    worker, outputs, prompts = _Worker(board), queue.Queue(), ["p", "q"]
    stop = types.SimpleNamespace(is_set=lambda: False)
    asyncio.run(worker._collect_prefetch_round(prompts, [None, None], None, stop, outputs))
    assert outputs.get_nowait() == (2, ["episode:p", "episode:q"])
    assert worker.calls == ([["on_result"]] if armed else [[]]), "an unarmed run calls the manager as before"
    if armed:
        assert board.take(prompts) == [(0, "episode:p"), (1, "episode:q")]


def test_an_acquire_after_a_wait_that_ran_out_waits_no_longer_and_the_deadline_never_outlives_it():
    host = object.__new__(DistributedAsyncEnvironmentalGRPOTrainer)
    host.async_config = AsyncRolloutConfig(rollout_server_configs=_TWO_SERVERS, episode_timeout=600.0)
    host._init_async_state()
    host._batch_errors = batch_host([], torch.zeros(1), training=True)._batch_errors
    host._prefetch_pending.append((["task"], [None]))
    host._prefetch_wait_deadline = 0.0
    assert host._wait_for_inflight_prefetch() is None, "a spent deadline gives the acquire no wait of its own"
    assert "wedged" in host._batch_errors.reason and host._prefetch_wait_deadline is None
    host._batch_errors.reason = None
    host._score_while_waiting = lambda: 0.0
    host._acquire_prefetched_round = lambda: "round"
    assert host._acquire_while_scoring() == "round" and host._prefetch_wait_deadline is None


# Per rank of three, each poll's arrivals and the poll that delivers the round: rank 0 has every episode at once and its
# round early, rank 1 one episode a poll, rank 2 nothing until its round, the last to arrive.
_RANK_ARRIVALS = {0: ([[0, 1, 2, 3]], 2), 1: ([[2], [0], [3], [1]], 5), 2: ([], 9)}


def _scored_round(host, results: list[RolloutResult]) -> torch.Tensor:
    """COLLECTIVE. The step's recompute of ``results`` through its row build, plans and ``_score_step``."""
    device = torch.device("cpu")
    rows, turns = host._rows_for_step(results, 0, device)
    num_dummy = host._pad_rows_across_ranks(rows, None, device)
    step = host._stack_rows(rows, device)
    plan = host._plan_round(step.attention_mask, num_dummy)
    with torch.no_grad():
        scores = host._score_step(step, TrajectoryRowMap(results, turns, num_dummy, True), None, None, "train", plan)
    return scores.recompute_logps


def _schedule_rank(rank: int) -> None:
    model = tiny_llama(_VOCAB, 0)
    results = _round(seed=10 + rank)
    host = _host(model, budget=_ONE_ROW_BUDGET, slots=_ONE_ROW_SLOTS, early=True)
    events: list[str] = []
    poll = early_scoring.rank_max

    def polling(values):
        events.append("poll")
        return poll(values)

    early_scoring.rank_max = polling
    scorer = DistributedAsyncEnvironmentalGRPOTrainer._get_per_token_logps_and_entropies

    def collective_forward(*args, **kwargs):
        # A forward joins collectives, as FSDP's gathers do: a rank off its peers' schedule fails or stalls here.
        dist.all_reduce(torch.ones(3))
        events.append("forward")
        return scorer(host, *args, **kwargs)

    host._get_per_token_logps_and_entropies = collective_forward
    arrivals, delivered_at = _RANK_ARRIVALS[rank]
    _await(host, results, arrivals, delivered_at)
    wait_events = list(events)
    scored_early = sum(logps is not None for episode in host._early_episodes.values() for logps in episode.logps)
    early = _scored_round(host, results)
    host._early_scoring, host._early_episodes = False, None
    later = _scored_round(host, results)
    gathered: list = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, (wait_events, scored_early, torch.equal(early, later)))
    schedules = {tuple(events) for events, _, _ in gathered}
    assert len(schedules) == 1, f"the ranks ran different wait schedules: {gathered}"
    assert all(same for _, _, same in gathered), "a rank's early scores differ from its step's own"
    assert [count for _, count, _ in gathered] == [9, 9, 0]
    assert gathered[0][0].count("poll") == 10, "the wait lasts until the last rank's round is in"


def test_ranks_with_different_arrivals_run_one_schedule_and_score_what_the_step_would():
    run_gloo_ranks(_schedule_rank, 3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
