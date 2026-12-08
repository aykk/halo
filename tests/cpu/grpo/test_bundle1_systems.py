"""CPU tests for opt-in Bundle 1 systems knobs: HALO_SKIP_ZERO_LOSS_NO_GRAD, HALO_WEIGHT_SYNC_TOPOLOGY,
HALO_WEIGHT_SYNC_DENSE_GATHER_AHEAD, and HALO_FSDP_PREFETCH_DEPTH — verifying both base-intact defaults and exact math."""

import logging
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy

import halo.env as env_mod
from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.env import (
    fsdp_prefetch_depth,
    skip_zero_loss_no_grad,
    weight_sync_dense_gather_ahead,
    weight_sync_topology_override,
)
from halo.trainers.grpo.environmental.async_rollouts import _resolve_weight_sync_pool_args
from halo.trainers.grpo.objective.logratio import LOGRATIO_MEAN_KEY
from halo.trainers.grpo.objective.loss_inputs import IMPORTANCE_RATIO_KEY
from halo.trainers.grpo.rounds.packed_rounds import SLOT_ACTIVE_KEY, SLOT_ROWS_KEY
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.pool import WeightSyncPool
from tests.common.env_grpo_batch import batch_host, build, episode, row


def _rowwise_scores(_model, ids, mask, keep, compute_entropy=False):
    weights = torch.arange(1, ids.size(1) + 1, dtype=torch.float32)
    base = (ids.float() * mask * weights).sum(1, keepdim=True) / 1000.0
    return -(base + torch.arange(keep, dtype=torch.float32) * 0.01), None, None


def test_bundle1_env_defaults_keep_base_intact(monkeypatch):
    for var in (
        "HALO_SKIP_ZERO_LOSS_NO_GRAD",
        "HALO_WEIGHT_SYNC_TOPOLOGY",
        "HALO_WEIGHT_SYNC_DENSE_GATHER_AHEAD",
        "HALO_FSDP_PREFETCH_DEPTH",
    ):
        monkeypatch.delenv(var, raising=False)
    assert skip_zero_loss_no_grad() is False
    assert weight_sync_topology_override() is None
    assert weight_sync_dense_gather_ahead() == 0
    assert fsdp_prefetch_depth() == 0
    settings = rank_uniform_settings()
    assert settings["HALO_SKIP_ZERO_LOSS_NO_GRAD"] is False
    assert settings["HALO_WEIGHT_SYNC_DENSE_GATHER_AHEAD"] == 0
    assert settings["HALO_FSDP_PREFETCH_DEPTH"] == 0


def test_weight_sync_topology_override_collapses_contiguous_ports(monkeypatch, caplog):
    servers = [
        {"url": "http://127.0.0.1:8000", "group_port": 29600},
        {"url": "http://127.0.0.1:8001", "group_port": 29601},
    ]
    monkeypatch.delenv("HALO_WEIGHT_SYNC_TOPOLOGY", raising=False)
    out_cfgs, out_port, out_topo = _resolve_weight_sync_pool_args(servers, 51216, "per_server")
    assert (out_cfgs, out_port, out_topo) == (servers, 51216, "per_server")

    monkeypatch.setenv("HALO_WEIGHT_SYNC_TOPOLOGY", "auto")
    out_cfgs, out_port, out_topo = _resolve_weight_sync_pool_args(servers, 51216, "per_server")
    assert out_topo == "auto" and out_port == 29600
    assert out_cfgs == [{"url": "http://127.0.0.1:8000"}, {"url": "http://127.0.0.1:8001"}]
    pool = WeightSyncPool(
        out_cfgs, connection_timeout=5.0, client_cls=VLLMWeightSyncClient, base_group_port=out_port, topology=out_topo
    )
    assert [pool._group_port(0), pool._group_port(1)] == [29600, 29601]

    non_contiguous = [
        {"url": "http://127.0.0.1:8000", "group_port": 29600},
        {"url": "http://127.0.0.1:8001", "group_port": 31000},
    ]
    nc_cfgs, nc_port, nc_topo = _resolve_weight_sync_pool_args(non_contiguous, 51216, "per_server")
    assert nc_cfgs == non_contiguous and nc_port == 51216 and nc_topo == "auto"

    monkeypatch.setattr(env_mod, "_warned_flags", set())
    monkeypatch.setenv("HALO_WEIGHT_SYNC_TOPOLOGY", "bogus")
    with caplog.at_level(logging.WARNING, logger=env_mod.__name__):
        assert weight_sync_topology_override() is None
    assert "HALO_WEIGHT_SYNC_TOPOLOGY='bogus'" in caplog.text


def _build_env_step(*, skip_zero_loss: bool, rewards: tuple[float, ...], negative_only: tuple[bool, ...], monkeypatch):
    if skip_zero_loss:
        monkeypatch.setenv("HALO_SKIP_ZERO_LOSS_NO_GRAD", "1")
    else:
        monkeypatch.delenv("HALO_SKIP_ZERO_LOSS_NO_GRAD", raising=False)
    scored_rows: list[int] = []

    def recording(model, ids, mask, keep, compute_entropy=False):
        scored_rows.append(ids.size(0))
        return _rowwise_scores(model, ids, mask, keep)

    lengths = (5, 4, 6, 3, 5, 4, 6, 3)
    rows = [
        row(list(range(3, 3 + n)), sampling=[-0.15 * (i + 1) for i in range(n)], negative_only=neg)
        for n, neg in zip(lengths, negative_only, strict=True)
    ]
    host = batch_host(rows, torch.zeros(1), training=True, is_correction=True)
    host._get_per_token_logps_and_entropies = recording
    host.num_generations = 4
    host.args.steps_per_generation = 8
    host.async_config = AsyncRolloutConfig(
        train_on_sampled_tokens=False,
        packed_microbatch_tokens=16,
        drop_degenerate_groups=True,
        balance_token_mass=True,
    )
    host._packs_microbatches = True
    host._packed_dispatch_ceiling = None
    host._broadcast_tensors_from_tp_leader = lambda tensors: tensors
    host._get_tp_or_etp_process_group = lambda: None
    result = build(host, [episode(r) for r in rewards])
    return host, result, scored_rows


def test_skip_zero_loss_no_grad_matches_trained_tensors_and_skips_dead_rows(monkeypatch):
    # Group 0 (rows 0..3): degenerate (all reward 0.0 -> dropped).
    # Group 1 (rows 4..7): rewards (1.0, 1.0, 0.0, 0.0); rows 4, 5 are negative_only with adv > 0 -> dropped!
    # Only rows 6, 7 survive with loss_mask > 0.
    rewards = (0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
    neg_only = (False, False, False, False, True, True, True, False)
    base_host, base_out, base_scored = _build_env_step(
        skip_zero_loss=False, rewards=rewards, negative_only=neg_only, monkeypatch=monkeypatch
    )
    skip_host, skip_out, skip_scored = _build_env_step(
        skip_zero_loss=True, rewards=rewards, negative_only=neg_only, monkeypatch=monkeypatch
    )

    assert sum(skip_scored) == 2 < sum(base_scored) == 8
    assert torch.equal(skip_out[SLOT_ROWS_KEY], base_out[SLOT_ROWS_KEY])
    assert torch.equal(skip_out[SLOT_ACTIVE_KEY], base_out[SLOT_ACTIVE_KEY])
    assert torch.equal(skip_out["num_items_in_batch"], base_out["num_items_in_batch"])

    bstore, sstore = base_host._round_store, skip_host._round_store
    loss_mask = (bstore["completion_mask"] * bstore["tool_mask"]).bool()
    assert loss_mask[6:].any() and not loss_mask[:6].any()
    assert torch.equal(sstore["completion_mask"], bstore["completion_mask"])
    assert torch.equal(sstore["tool_mask"], bstore["tool_mask"])
    assert torch.allclose(sstore["advantages"][loss_mask.any(dim=1)], bstore["advantages"][loss_mask.any(dim=1)])
    assert torch.allclose(sstore[IMPORTANCE_RATIO_KEY][loss_mask], bstore[IMPORTANCE_RATIO_KEY][loss_mask])
    # Unscored zero-loss rows must NOT inject bogus 0 - sampling_logps (> 0) into sampling/logratio_mean.
    logratio_vals = skip_host._metrics["train"][LOGRATIO_MEAN_KEY]
    assert len(logratio_vals) == 1 and abs(logratio_vals[0]) < 1.0


def test_skip_zero_loss_no_grad_handles_all_degenerate_round(monkeypatch):
    rewards = (0.5,) * 8
    neg_only = (False,) * 8
    host, out, scored = _build_env_step(
        skip_zero_loss=True, rewards=rewards, negative_only=neg_only, monkeypatch=monkeypatch
    )
    assert scored == [1]  # one inert row so ranks remain in collective lockstep
    assert out["num_items_in_batch"].item() == 1  # gathered_num_items clamps 0 -> 1 to avoid div-by-zero
    assert (host._round_store["completion_mask"] == 0).all()


class _FakeFSDPLayer(nn.Module, FSDPModule):
    def __new__(cls, *args, **kwargs):
        return nn.Module.__new__(cls)

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        self.fwd_prefetch: list[FSDPModule] = []
        self.bwd_prefetch: list[FSDPModule] = []

    def set_modules_to_forward_prefetch(self, modules):
        self.fwd_prefetch = list(modules)

    def set_modules_to_backward_prefetch(self, modules):
        self.bwd_prefetch = list(modules)


class _TinyBackbone(nn.Module):
    def __init__(self, n_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([_FakeFSDPLayer() for _ in range(n_layers)])


class _TinyRoot(nn.Module):
    def __init__(self, n_layers: int):
        super().__init__()
        self.model = _TinyBackbone(n_layers)


def test_fsdp2_explicit_prefetch_wires_units_only_when_env_set(monkeypatch):
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    for depth, expected_fwd0, expected_bwd3 in (
        (0, [], []),
        (1, [1], [2]),
        (2, [1, 2], [2, 1]),
    ):
        if depth:
            monkeypatch.setenv("HALO_FSDP_PREFETCH_DEPTH", str(depth))
        else:
            monkeypatch.delenv("HALO_FSDP_PREFETCH_DEPTH", raising=False)
        root = _TinyRoot(4)
        with patch("halo.distributed.fsdp.fully_shard", side_effect=lambda mod, **_kw: mod):
            apply_fsdp2_per_layer(root, MagicMock(), mp, reshard_after_forward=True, ignored_params=IdentityParamSet())
        layers = list(root.model.layers)
        assert [layers.index(m) for m in layers[0].fwd_prefetch] == expected_fwd0
        assert [layers.index(m) for m in layers[3].bwd_prefetch] == expected_bwd3
        assert layers[3].fwd_prefetch == []
        assert layers[0].bwd_prefetch == []

    # Looped models (calls > 1) must skip linear prefetch even when depth > 0.
    monkeypatch.setenv("HALO_FSDP_PREFETCH_DEPTH", "2")
    looped_root = _TinyRoot(4)
    looped_layers = list(looped_root.model.layers)
    with (
        patch("halo.distributed.fsdp.fully_shard", side_effect=lambda mod, **_kw: mod),
        patch("halo.distributed.fsdp.module_calls", return_value={id(looped_layers[1]): 2}),
    ):
        apply_fsdp2_per_layer(
            looped_root, MagicMock(), mp, reshard_after_forward=True, ignored_params=IdentityParamSet()
        )
    assert all(not layer.fwd_prefetch and not layer.bwd_prefetch for layer in looped_layers)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
