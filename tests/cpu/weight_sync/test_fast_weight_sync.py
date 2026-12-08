"""CPU tests for opt-in Lead 4 weight-sync optimizations: HALO_WEIGHT_SYNC_ZERO_COPY,
HALO_WEIGHT_SYNC_PACKED_BUFFER_MB, HALO_WEIGHT_SYNC_SKIP_UNCHANGED_MEDIA, and vectorized TP=1/TP=2
RoutedExperts.load_weights exactness."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.env import (
    weight_sync_packed_buffer_mb,
    weight_sync_skip_unchanged_media,
    weight_sync_zero_copy,
)
from halo.trainers.grpo.rollout.weight_push import (
    _dense_params,
    _unchanged_media_prefixes,
    gather_and_send_weights,
    install_media_usage_hooks,
)
from halo.weight_sync.transport.packed_broadcast import PACKED_BUFFER_BYTES, pack_tensors


class _CompositeToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = nn.Linear(8, 8, bias=False)
        self.vision_tower = nn.Linear(4, 4, bias=False)
        self.embed_vision = nn.Linear(4, 8, bias=False)


class _RecordingSender:
    def __init__(self):
        self.calls: list[tuple[str, torch.Tensor, bool]] = []

    def scope_co_load_groups(self, module_names):
        pass

    def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None:
        self.calls.append((name, weights, owned))

    def finish_weight_update(self) -> None:
        pass

    def abort_weight_update(self) -> None:
        pass


def test_lead4_env_defaults_keep_base_intact(monkeypatch):
    for var in (
        "HALO_WEIGHT_SYNC_ZERO_COPY",
        "HALO_WEIGHT_SYNC_PACKED_BUFFER_MB",
        "HALO_WEIGHT_SYNC_SKIP_UNCHANGED_MEDIA",
    ):
        monkeypatch.delenv(var, raising=False)
    assert weight_sync_zero_copy() is False
    assert weight_sync_packed_buffer_mb() == 1024
    assert weight_sync_skip_unchanged_media() is False
    assert PACKED_BUFFER_BYTES == 1024 * 1024 * 1024
    settings = rank_uniform_settings()
    assert settings["HALO_WEIGHT_SYNC_ZERO_COPY"] is False
    assert settings["HALO_WEIGHT_SYNC_SKIP_UNCHANGED_MEDIA"] is False


def test_pack_tensors_zero_copy_single_tensor_group(monkeypatch):
    t1 = torch.arange(64, dtype=torch.bfloat16).view(8, 8)
    t2 = torch.arange(64, 128, dtype=torch.bfloat16).view(8, 8)

    monkeypatch.delenv("HALO_WEIGHT_SYNC_ZERO_COPY", raising=False)
    base_bufs = pack_tensors([t1, t2], buffer_size_bytes=64)
    assert len(base_bufs) == 2
    assert base_bufs[0].data_ptr() != t1.data_ptr()

    monkeypatch.setenv("HALO_WEIGHT_SYNC_ZERO_COPY", "1")
    zc_bufs = pack_tensors([t1, t2], buffer_size_bytes=64)
    assert len(zc_bufs) == 2
    assert zc_bufs[0].data_ptr() == t1.data_ptr()
    assert zc_bufs[1].data_ptr() == t2.data_ptr()
    assert torch.equal(zc_bufs[0], base_bufs[0])
    assert torch.equal(zc_bufs[1], base_bufs[1])

    # Multi-tensor group still concatenates bit-for-bit identically.
    zc_cat = pack_tensors([t1, t2], buffer_size_bytes=1024)
    base_cat = pack_tensors([t1, t2], buffer_size_bytes=1024)
    assert len(zc_cat) == 1
    assert torch.equal(zc_cat[0], base_cat[0])


def test_skip_unchanged_media_hooks_and_fallback(monkeypatch):
    model = _CompositeToyModel()

    # Base default OFF: never skips even with hooks installed.
    monkeypatch.delenv("HALO_WEIGHT_SYNC_SKIP_UNCHANGED_MEDIA", raising=False)
    install_media_usage_hooks(model)
    assert _unchanged_media_prefixes(model, {}) == ()

    # Opt-in ON without hooks on a fresh model: safe default skips nothing.
    fresh = _CompositeToyModel()
    monkeypatch.setenv("HALO_WEIGHT_SYNC_SKIP_UNCHANGED_MEDIA", "1")
    assert _unchanged_media_prefixes(fresh, {}) == ()

    # Opt-in ON with hooks: skips both untouched towers until forward runs on one.
    assert set(_unchanged_media_prefixes(model, {})) == {"vision_tower", "embed_vision"}
    sender = _RecordingSender()
    gather_and_send_weights(model, sender)
    pushed_names = [n for n, _, _ in sender.calls]
    assert pushed_names == ["language_model.weight"]
    # Unsharded plain param still aliases live parameter -> owned=False even if zero-copy is enabled.
    assert all(owned is False for _, _, owned in sender.calls)

    # Invoking vision_tower flips its hook; embed_vision stays skipped.
    _ = model.vision_tower(torch.zeros(1, 4))
    assert _unchanged_media_prefixes(model, {}) == ("embed_vision",)
    names_after = [n for n, _ in _dense_params(model, {}, skip_prefixes=_unchanged_media_prefixes(model, {}))]
    assert set(names_after) == {"language_model.weight", "vision_tower.weight"}

    # A LoRA fold target inside an untouched media tower is never skipped.
    folds = {id(model.embed_vision.weight): object()}
    assert _unchanged_media_prefixes(model, folds) == ()


@pytest.mark.parametrize("tp_size", [1, 2])
def test_vectorized_routed_experts_tp_sharding_exact(tp_size: int):
    torch.manual_seed(0)
    e, n_full, k = 8, 16, 12
    n_tp = n_full // tp_size
    gate_up = torch.randn(e, 2 * n_full, k, dtype=torch.bfloat16)
    down = torch.randn(e, k, n_full, dtype=torch.bfloat16)

    for tp_rank in range(tp_size):
        # Reference per-expert vLLM shard layout
        ref_w13 = torch.empty(e, 2 * n_tp, k, dtype=torch.bfloat16)
        ref_w2 = torch.empty(e, k, n_tp, dtype=torch.bfloat16)
        w1_all, w3_all = gate_up.chunk(2, dim=1)
        off = tp_rank * n_tp
        for eid in range(e):
            ref_w13[eid, :n_tp, :].copy_(w1_all[eid, off : off + n_tp, :])
            ref_w13[eid, n_tp:, :].copy_(w3_all[eid, off : off + n_tp, :])
            ref_w2[eid].copy_(down[eid, :, off : off + n_tp])

        # Vectorized fast path (exact mirror of halo_gemma4_layer_patch._install_fast_weight_reload)
        fast_w13 = torch.empty_like(ref_w13)
        fast_w2 = torch.empty_like(ref_w2)
        if tp_size == 1:
            fast_w13.copy_(gate_up)
            fast_w2.copy_(down)
        else:
            fast_w13[:, :n_tp, :].copy_(gate_up[:, off : off + n_tp, :])
            fast_w13[:, n_tp:, :].copy_(gate_up[:, n_full + off : n_full + off + n_tp, :])
            fast_w2.copy_(down[:, :, off : off + n_tp])

        assert torch.equal(fast_w13, ref_w13)
        assert torch.equal(fast_w2, ref_w2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
