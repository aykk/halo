#!/usr/bin/env python
"""The sparse start patch's expert fast path: a sparse update scattered into the TP-local w13/w2 equals loading the
updated checkpoint tensor through the layer patch's dense slicing, on every TP rank, both checkpoint orientations,
with untouched elements unchanged; dropping the up half (the negative control) is caught."""

import importlib
import types
from pathlib import Path

import pytest
import torch

PATCHES = Path(__file__).resolve().parents[3] / "docker" / "vllm" / "start_patches"
E, I_FULL, H, TP = 4, 12, 10, 2


@pytest.fixture
def patch(monkeypatch):
    monkeypatch.syspath_prepend(str(PATCHES))
    return importlib.import_module("halo_sparse_patch")


def routed(rank: int, transposed: bool):
    n_tp = I_FULL // TP
    return types.SimpleNamespace(
        w13_weight=torch.nn.Parameter(torch.zeros(E, 2 * n_tp, H, dtype=torch.bfloat16), requires_grad=False),
        w2_weight=torch.nn.Parameter(torch.zeros(E, H, n_tp, dtype=torch.bfloat16), requires_grad=False),
        moe_config=types.SimpleNamespace(tp_size=TP, tp_rank=rank),
        is_fused_checkpoint_transposed=transposed,
    )


def dense_load(target, gate_up: torch.Tensor, down: torch.Tensor) -> None:
    """The layer patch's vectorized loader (halo_gemma4_layer_patch.py:225-260) on oriented tensors."""
    rank, n_tp = target.moe_config.tp_rank, I_FULL // TP
    off = rank * n_tp
    target.w13_weight.data[:, :n_tp].copy_(gate_up[:, off : off + n_tp])
    target.w13_weight.data[:, n_tp:].copy_(gate_up[:, I_FULL + off : I_FULL + off + n_tp])
    target.w2_weight.data.copy_(down[:, :, off : off + n_tp])


def stored(oriented: torch.Tensor, transposed: bool) -> torch.Tensor:
    return oriented.transpose(-1, -2).contiguous() if transposed else oriented.contiguous()


def sparse_update(tensor: torch.Tensor, density: float, seed: int):
    g = torch.Generator().manual_seed(seed)
    flat = tensor.reshape(-1)
    idx = torch.randperm(flat.numel(), generator=g)[: max(1, int(flat.numel() * density))].sort().values
    values = torch.randn(idx.numel(), generator=g).to(tensor.dtype)
    updated = flat.clone()
    updated[idx] = values
    return idx.to(torch.int32), values, updated.view_as(tensor)


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("rank", [0, 1])
def test_the_fast_path_equals_a_dense_load_of_the_updated_tensor(patch, rank, transposed):
    g = torch.Generator().manual_seed(rank + 2 * transposed)
    gate_up = torch.randn(E, 2 * I_FULL, H, generator=g).to(torch.bfloat16)
    down = torch.randn(E, H, I_FULL, generator=g).to(torch.bfloat16)
    target, expected = routed(rank, transposed), routed(rank, transposed)
    dense_load(target, gate_up, down)
    s_gate_up, s_down = stored(gate_up, transposed), stored(down, transposed)
    i13, v13, new13 = sparse_update(s_gate_up, 0.2, 1)
    i2, v2, new2 = sparse_update(s_down, 0.2, 2)
    orient = (lambda t: t.transpose(-1, -2)) if transposed else (lambda t: t)
    dense_load(expected, orient(new13), orient(new2))
    before13, before2 = target.w13_weight.data.clone(), target.w2_weight.data.clone()
    assert patch._apply_gate_up(target, tuple(s_gate_up.shape), i13, v13, negative=False)
    assert patch._apply_down(target, tuple(s_down.shape), i2, v2)
    assert torch.equal(target.w13_weight.data, expected.w13_weight.data)
    assert torch.equal(target.w2_weight.data, expected.w2_weight.data)
    assert not torch.equal(before13, target.w13_weight.data) and not torch.equal(before2, target.w2_weight.data)


def test_dropping_the_up_half_is_caught(patch):
    gate_up = torch.randn(E, 2 * I_FULL, H).to(torch.bfloat16)
    target, expected = routed(1, False), routed(1, False)
    dense_load(target, gate_up, torch.zeros(E, H, I_FULL, dtype=torch.bfloat16))
    idx, values, updated = sparse_update(gate_up, 0.3, 3)
    dense_load(expected, updated, torch.zeros(E, H, I_FULL, dtype=torch.bfloat16))
    assert patch._apply_gate_up(target, tuple(gate_up.shape), idx, values, negative=True)
    assert not torch.equal(target.w13_weight.data, expected.w13_weight.data)


def test_a_shape_the_guard_does_not_know_falls_back(patch):
    target = routed(0, False)
    assert not patch._apply_gate_up(
        target, (E, 2 * I_FULL + 2, H), torch.zeros(1, dtype=torch.int32), torch.zeros(1), False
    )
    assert not patch._apply_down(target, (E, H + 1, I_FULL), torch.zeros(1, dtype=torch.int32), torch.zeros(1))


def received(*tensors):
    return [(f"t{i}", shape, torch.bfloat16, torch.tensor(idx, dtype=torch.int32), torch.tensor(vals, dtype=torch.bfloat16))
            for i, (shape, idx, vals) in enumerate(tensors)]  # fmt: skip


def test_validation_accepts_ordered_distinct_in_range_finite(patch):
    ok = received(((2, 3), [0, 2, 5], [1.0, 2.0, 3.0]), ((4,), [], []), ((3,), [1, 2], [0.5, -0.5]))
    assert patch._valid(ok, torch.device("cpu"), group=2)


@pytest.mark.parametrize(
    "bad",
    [
        ((6,), [0, 2, 2], [1.0, 1.0, 1.0]),  # duplicate
        ((6,), [3, 1], [1.0, 1.0]),  # not increasing
        ((6,), [-1, 1], [1.0, 1.0]),  # negative
        ((6,), [1, 6], [1.0, 1.0]),  # past the end, though below the next tensor's offset range
        ((6,), [1, 2], [1.0, float("nan")]),  # NaN, the unchanged sentinel
        ((6,), [1, 2], [1.0, float("inf")]),
    ],
)
def test_validation_refuses_each_bad_tensor_wherever_it_sits(patch, bad):
    batch = received(((4,), [0, 3], [1.0, 1.0]), bad, ((5,), [0], [1.0]))
    assert not patch._valid(batch, torch.device("cpu"), group=2)
    assert not patch._valid(batch, torch.device("cpu"), group=128)
