#!/usr/bin/env python
"""Lead 6b tests: ``HALO_EARLY_PREFETCH_SUBMIT`` keeps base intact when unset and submits steady-state prefetch
rounds before awaiting the oldest in-flight round without altering cold steps, staleness, or fallback behavior."""

from __future__ import annotations

import types

import pytest
import torch

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.diagnostics.phase_timers import PhaseTimers
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.env import early_prefetch_submit
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from tests.common.env_grpo_batch import batch_host

_TWO_SERVERS = [{"url": "http://s0:8000"}, {"url": "http://s1:8000"}]


def _make_prefetch_trainer(*, depth: int = 2) -> tuple[DistributedAsyncEnvironmentalGRPOTrainer, list[str]]:
    events: list[str] = []
    trainer = object.__new__(DistributedAsyncEnvironmentalGRPOTrainer)
    trainer.async_config = AsyncRolloutConfig(
        enable_prefetch=True,
        prefetch_depth=depth,
        rollout_server_configs=_TWO_SERVERS,
        episode_timeout=60.0,
    )
    trainer._init_async_state()
    trainer.accelerator = types.SimpleNamespace(device=torch.device("cpu"), is_main_process=False)
    trainer.model = types.SimpleNamespace(training=True)
    trainer._batch_errors = batch_host([], torch.zeros(1), training=True)._batch_errors
    trainer._phase_timers = PhaseTimers(enabled=False)
    trainer._group_random_effort = False
    trainer._tool_call_watch = None
    trainer._tokenizer = None
    trainer._is_tp_follower = lambda: False
    trainer.eval_split_rows = lambda n: n
    trainer._broadcast_object_from_tp_leader = lambda x: x
    trainer._log_rollout_metrics = lambda *a, **k: None
    trainer._build_training_tensors = lambda results, *a, **k: {"prompts": [r.prompt for r in results]}
    trainer.args = types.SimpleNamespace(logging_steps=1, report_to=[])
    trainer.state = types.SimpleNamespace(global_step=0)
    trainer.log_completions = False

    def sync_collect(prompts, contexts):
        events.append(f"sync:{prompts[0]}")
        return [RolloutResult(prompt=p) for p in prompts]

    trainer._loop = types.SimpleNamespace(run_until_complete=lambda res: res)
    trainer._rollout_manager = types.SimpleNamespace(collect_rollouts=sync_collect)

    orig_submit = DistributedAsyncEnvironmentalGRPOTrainer._submit_for_prefetch

    def tracked_submit(prompts, contexts):
        events.append(f"submit:{prompts[0]}")
        orig_submit(trainer, prompts, contexts)
        # Simulate the background prefetch worker pulling the submitted round immediately.
        if not trainer._prefetch_input_queue.empty():
            trainer._prefetch_input_queue.get_nowait()

    orig_acquire = DistributedAsyncEnvironmentalGRPOTrainer._acquire_prefetched_round

    def tracked_acquire():
        events.append(f"acquire:inflight={trainer._prefetch_inflight}")
        if trainer._prefetch_inflight >= depth and trainer._prefetch_queue.empty():
            oldest_prompts = trainer._prefetch_pending[0][0]
            trainer._prefetch_queue.put_nowait(
                (len(oldest_prompts), [RolloutResult(prompt=p) for p in oldest_prompts])
            )
        return orig_acquire(trainer)

    trainer._submit_for_prefetch = tracked_submit
    trainer._acquire_prefetched_round = tracked_acquire
    return trainer, events


def test_early_prefetch_submit_default_off_keeps_base_intact(monkeypatch):
    monkeypatch.delenv("HALO_EARLY_PREFETCH_SUBMIT", raising=False)
    assert early_prefetch_submit() is False
    assert rank_uniform_settings()["HALO_EARLY_PREFETCH_SUBMIT"] is False

    trainer, events = _make_prefetch_trainer(depth=2)
    assert trainer._prefetch_queue.maxsize == 2
    assert trainer._prefetch_input_queue.maxsize == 2

    # Steps 1, 2 (cold), then step 3 (steady state): base ALWAYS acquires before submitting!
    out1 = trainer._collect_and_score_rollouts([{"prompt": "r1"}])
    out2 = trainer._collect_and_score_rollouts([{"prompt": "r2"}])
    out3 = trainer._collect_and_score_rollouts([{"prompt": "r3"}])
    assert [out1["prompts"], out2["prompts"], out3["prompts"]] == [["r1"], ["r2"], ["r1"]]
    assert events == [
        "acquire:inflight=0",
        "sync:r1",
        "submit:r1",
        "acquire:inflight=1",
        "sync:r2",
        "submit:r2",
        "acquire:inflight=2",
        "submit:r3",
    ]
    assert trainer._prefetch_inflight == 2


def test_early_prefetch_submit_submits_before_acquire_on_steady_steps_only(monkeypatch):
    monkeypatch.setenv("HALO_EARLY_PREFETCH_SUBMIT", "1")
    assert early_prefetch_submit() is True
    assert rank_uniform_settings()["HALO_EARLY_PREFETCH_SUBMIT"] is True

    trainer, events = _make_prefetch_trainer(depth=2)
    assert trainer._prefetch_queue.maxsize == 3
    assert trainer._prefetch_input_queue.maxsize == 3

    out1 = trainer._collect_and_score_rollouts([{"prompt": "r1"}])
    out2 = trainer._collect_and_score_rollouts([{"prompt": "r2"}])
    out3 = trainer._collect_and_score_rollouts([{"prompt": "r3"}])
    out4 = trainer._collect_and_score_rollouts([{"prompt": "r4"}])

    # Trained sequence and staleness (r1, r2, r1, r2) are IDENTICAL to base!
    assert [out1["prompts"], out2["prompts"], out3["prompts"], out4["prompts"]] == [["r1"], ["r2"], ["r1"], ["r2"]]
    assert events == [
        "acquire:inflight=0",
        "sync:r1",
        "submit:r1",
        "acquire:inflight=1",
        "sync:r2",
        "submit:r2",
        # Steady-state step 3: submits r3 BEFORE acquiring r1!
        "submit:r3",
        "acquire:inflight=3",
        # Steady-state step 4: submits r4 BEFORE acquiring r2!
        "submit:r4",
        "acquire:inflight=3",
    ]
    assert [p for p, _ in trainer._prefetch_pending] == [["r3"], ["r4"]]


def test_early_prefetch_submit_handles_failed_round_without_double_submit(monkeypatch):
    monkeypatch.setenv("HALO_EARLY_PREFETCH_SUBMIT", "1")
    trainer, events = _make_prefetch_trainer(depth=2)
    trainer._collect_and_score_rollouts([{"prompt": "r1"}])
    trainer._collect_and_score_rollouts([{"prompt": "r2"}])
    events.clear()

    # Deliver a failure marker (None) for r1: must fallback-collect r3 synchronously and NOT double-submit r3!
    trainer._prefetch_queue.put_nowait((1, None))
    out3 = trainer._collect_and_score_rollouts([{"prompt": "r3"}])
    assert out3["prompts"] == ["r3"]
    assert events == ["submit:r3", "acquire:inflight=3", "sync:r3"]
    assert [p for p, _ in trainer._prefetch_pending] == [["r2"], ["r3"]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
