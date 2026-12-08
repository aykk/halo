#!/usr/bin/env python
"""Lead 6a tests: ``HALO_ROLLOUT_PROMPT_AFFINITY`` keeps base per-episode round-robin intact when unset, and routes
identical GRPO prompt siblings to the same rollout server URL when enabled while balancing load across ranks/rounds."""

from __future__ import annotations

import pytest

from halo.env import rollout_prompt_affinity
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.environments.rollouts.ray_actors import RolloutManager
from halo.weight_sync.adapter_routes import AdapterRoutes


class _FakeActor:
    def __init__(self, calls: list[tuple[str, str]], missing: set[tuple[str, str]] | None = None):
        self._calls = calls
        self._missing = missing or set()
        self.run_episode = self

    async def remote(self, *, prompt: str, context, server_url: str, config: RolloutConfig) -> RolloutResult:
        self._calls.append((prompt, server_url))
        if (server_url, config.model_name or "") in self._missing:
            return RolloutResult.errored(prompt, f"model {config.model_name} not found")
        return RolloutResult(prompt=prompt)


def _make_manager(urls: list[str], *, first_server: int = 0, calls: list[tuple[str, str]], adapter_routes=None):
    mgr = RolloutManager(
        num_workers=1,
        env_type="react_math",
        env_config={},
        server_urls=urls,
        rollout_config=RolloutConfig(),
        max_concurrent_rollouts=32,
        first_server=first_server,
        adapter_routes=adapter_routes,
    )
    mgr._started = True
    mgr._actors = [_FakeActor(calls)]
    return mgr


async def test_rollout_prompt_affinity_default_off_keeps_base_round_robin(monkeypatch):
    monkeypatch.delenv("HALO_ROLLOUT_PROMPT_AFFINITY", raising=False)
    assert rollout_prompt_affinity() is False

    urls = ["http://s0:8000", "http://s1:8000"]
    calls: list[tuple[str, str]] = []
    mgr = _make_manager(urls, first_server=0, calls=calls)
    prompts = ["P0"] * 4 + ["P1"] * 4
    await mgr.collect_rollouts(prompts)

    # Base alternates s0/s1 per episode, splitting each prompt 2+2 across servers.
    p0_urls = [u for p, u in calls if p == "P0"]
    p1_urls = [u for p, u in calls if p == "P1"]
    assert p0_urls.count(urls[0]) == 2 and p0_urls.count(urls[1]) == 2
    assert p1_urls.count(urls[0]) == 2 and p1_urls.count(urls[1]) == 2


async def test_rollout_prompt_affinity_groups_siblings_and_balances_across_ranks(monkeypatch):
    monkeypatch.setenv("HALO_ROLLOUT_PROMPT_AFFINITY", "1")
    assert rollout_prompt_affinity() is True

    urls = ["http://s0:8000", "http://s1:8000"]
    calls: list[tuple[str, str]] = []
    managers = [_make_manager(urls, first_server=rank, calls=calls) for rank in range(4)]

    # Simulate 2 consecutive 4-rank rounds with 3 unique prompts x 8 siblings per rank (= 96 eps/round).
    for rnd in range(2):
        calls.clear()
        for rank, mgr in enumerate(managers):
            prompts = [f"r{rnd}-rk{rank}-g{g}" for g in range(3) for _ in range(8)]
            await mgr.collect_rollouts(prompts)
        assert len(calls) == 96
        # Every 8-sibling group must land 100% on ONE server URL!
        by_prompt: dict[str, set[str]] = {}
        for p, u in calls:
            by_prompt.setdefault(p, set()).add(u)
        assert len(by_prompt) == 12
        assert all(len(s) == 1 for s in by_prompt.values()), by_prompt
        # Across all 4 ranks, load is exactly 48/48 on the two servers!
        s0 = sum(1 for _, u in calls if u == urls[0])
        s1 = sum(1 for _, u in calls if u == urls[1])
        assert (s0, s1) == (48, 48)


async def test_rollout_prompt_affinity_falls_back_when_preferred_server_lacks_adapter(monkeypatch):
    monkeypatch.setenv("HALO_ROLLOUT_PROMPT_AFFINITY", "1")
    urls = ["http://s0:8000", "http://s1:8000"]
    calls: list[tuple[str, str]] = []
    routes = AdapterRoutes(lambda err, ver: ver in err)
    routes.exclude(urls[0], "adapter-v2")
    mgr = _make_manager(urls, first_server=0, calls=calls, adapter_routes=routes)
    mgr._actors = [_FakeActor(calls)]
    cfg = RolloutConfig(model_name="adapter-v2")
    # Preferred URL is excluded for adapter-v2 -> must immediately route to s1 without touching s0!
    res = await mgr._play_leased("P0", None, cfg, "adapter-v2", preferred_url=urls[0])
    assert res.error is None
    assert calls == [("P0", urls[1])]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
