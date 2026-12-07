#!/usr/bin/env python
"""``HALO_UNCHECKPOINTED_BIN_TOKENS``: each packed slot takes its heaviest bin across ranks and runs that many of its
last decoder layers unchecked as the size affords, the loss and every gradient match full checkpointing bit for bit,
FSDP2 issues the same collectives in the same order whichever layers checkpoint (one rank unchecked beside a
checkpointed peer included), and unset leaves the layout, the collectives and the flags as they were."""

import contextlib
import datetime
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh

import halo.trainers.grpo.rounds.bin_checkpointing as bin_checkpointing
from halo.distributed import rank_uniform_env
from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy
from halo.env import uncheckpointed_bin_tokens
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.runtime.consensus import divergent_settings
from halo.trainers.grpo.rounds.bin_checkpointing import (
    agree_slot_tokens,
    last_layers_unchecked,
    slot_token_layout,
    unchecked_layer_count,
)
from halo.trainers.grpo.rounds.microbatch_plan import MicrobatchPlan
from halo.trainers.grpo.rounds.packed_rounds import BIN_TOKENS_KEY, SLOT_ACTIVE_KEY, SLOT_ROWS_KEY, SLOT_TOKENS_KEY
from tests.common.gloo import run_gloo_ranks
from tests.common.length_deal import (
    packed_host,
    plan_for,
    ragged_round,
    single_process_accelerator,
    tiny_llama,
    train_window,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_ENV = "HALO_UNCHECKPOINTED_BIN_TOKENS"
_VOCAB = 128
_SLOTS = 4
_BUDGET = 24
# Eight rows the budget packs into three bins of distinct sizes, so the window keeps one no-op slot.
_PROMPTS = [9, 3, 1, 6, 2, 4, 1, 3]
_COMPLETIONS = [7, 4, 2, 6, 3, 5, 2, 1]
_GEMMA_LAYERS = ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]
WORLD = 2
PG_TIMEOUT = datetime.timedelta(seconds=120)


def _gemma4(seed: int = 0):
    torch.manual_seed(seed)
    family = TINY_MOE_FAMILIES["gemma4_text"]
    overrides = {"num_hidden_layers": len(_GEMMA_LAYERS), "layer_types": _GEMMA_LAYERS, "vocab_size": _VOCAB}
    return tiny_family_model(family, overrides=overrides).train()


_MODELS = {"gemma4_moe": _gemma4, "llama": lambda: tiny_llama(_VOCAB, 0).train()}


@pytest.mark.parametrize(("raw", "expected"), [(None, 0), ("", 0), ("  ", 0), ("0", 0), ("4096", 4096)])
def test_the_variable_reads_a_token_count_and_unset_is_off(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(_ENV, raising=False)
    else:
        monkeypatch.setenv(_ENV, raw)
    assert uncheckpointed_bin_tokens() == expected


@pytest.mark.parametrize("raw", ["-1", "4k", "1.5", "on"])
def test_anything_but_a_non_negative_count_is_refused(monkeypatch, raw):
    monkeypatch.setenv(_ENV, raw)
    with pytest.raises(ValueError, match=f"{_ENV}={raw!r} is not a token count"):
        uncheckpointed_bin_tokens()


def test_ranks_holding_different_thresholds_are_refused(monkeypatch):
    """A rank that agrees its slots' sizes joins an all-reduce its peer never calls."""
    per_rank = []
    for value in ("0", "4096"):
        monkeypatch.setenv(_ENV, value)
        per_rank.append(rank_uniform_env.rank_uniform_settings())
    assert divergent_settings(per_rank) == {_ENV: ["0", "4096"]}


@pytest.mark.parametrize(
    ("tokens", "expected"), [(1, 30), (4096, 30), (4097, 29), (8192, 15), (16384, 7), (122_880, 1), (122_881, 0)]
)
def test_a_slot_runs_every_layer_unchecked_up_to_the_threshold_and_its_share_past_it(tokens, expected):
    assert unchecked_layer_count(tokens, 4096, 30) == expected
    assert unchecked_layer_count(tokens, 0, 30) == 0


def test_only_the_last_layers_that_checkpoint_turn_off_and_every_one_comes_back():
    layers = [SimpleNamespace(gradient_checkpointing=flag) for flag in (True, True, False, True)]
    with last_layers_unchecked(layers, 2) as turned:
        assert [layer.gradient_checkpointing for layer in layers] == [True, True, False, False]
        assert turned == 1, "a layer a policy left unchecked is not counted as turned"
    assert [layer.gradient_checkpointing for layer in layers] == [True, True, False, True]
    with pytest.raises(RuntimeError), last_layers_unchecked(layers, 9):
        assert not any(layer.gradient_checkpointing for layer in layers)
        raise RuntimeError("the forward failed")
    assert [layer.gradient_checkpointing for layer in layers] == [True, True, False, True]
    with last_layers_unchecked(layers, 0) as turned:
        assert turned == 0 and layers[-1].gradient_checkpointing


def test_each_slot_takes_its_heaviest_bin_across_ranks_and_a_no_op_slot_zero(monkeypatch):
    plan = MicrobatchPlan(bins=((4, 1, 0), (3, 2), (5,)), rows_per_bin=3, slots=5, round_rows=6)
    attended = [5, 7, 2, 9, 11, 30]
    peer = [10, 50, 1]
    monkeypatch.setattr(
        bin_checkpointing, "rank_max", lambda values: [max(a, b) for a, b in zip(values, peer, strict=True)]
    )
    agreed = agree_slot_tokens(attended, plan)
    assert agreed == [max(5 + 7 + 11, 10), max(9 + 2, 50), max(30, 1)] == [23, 50, 30]
    assert slot_token_layout(plan, agreed) == [0] * 6 + [23] * 3 + [50] * 3 + [30] * 3


def _round() -> dict:
    return ragged_round(_PROMPTS, _COMPLETIONS, vocab=_VOCAB, seed=4)


def _recording_flags(model) -> list[list[bool]]:
    """One entry per loss forward: every decoder layer's checkpoint flag as its forward began. The reentrant recompute
    calls the saved function and runs no module hook, so each forward counts once."""
    layers = plan_layers(model)
    forwards: list[list[bool]] = []

    def first(_module, _args):
        forwards.append([])

    def record(module, _args):
        forwards[-1].append(bool(module.gradient_checkpointing))

    layers[0].register_forward_pre_hook(first)
    for layer in layers:
        layer.register_forward_pre_hook(record)
    return forwards


def _host(model, threshold: int):
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    host = packed_host(model, slots=_SLOTS, accelerator=single_process_accelerator())
    host._unchecked_bin_tokens = threshold
    return host


@pytest.mark.parametrize("name", list(_MODELS))
def test_skipped_checkpointing_trains_the_same_loss_and_gradients_bit_for_bit(name):
    """Reentrant checkpointing reruns the very forward an unchecked layer keeps, on the same kernels: on the host that
    is the same arithmetic, so every value matches exactly."""
    model = _MODELS[name]()
    batch = _round()
    plan = plan_for(batch, _BUDGET, _SLOTS, len(_PROMPTS))
    assert plan.num_bins == _SLOTS - 1 and len(set(map(len, plan.bins))) > 1, "the geometry must vary by slot"
    host = _host(model, 0)
    forwards = _recording_flags(model)
    layers = plan_layers(model)
    checkpointed = train_window(host, batch, plan)
    assert all(all(flags) for flags in forwards) and len(forwards) == plan.num_bins
    assert abs(checkpointed[0]) > 1e-4, "a vanishing loss compares nothing"
    slot_tokens = [sum(row_tokens for row_tokens in _row_tokens(batch, rows)) for rows in plan.bins]
    # Every slot unchecked; the lighter slots unchecked and the heaviest in part; the heaviest's last half alone.
    for threshold in (max(slot_tokens), sorted(slot_tokens)[1], max(slot_tokens) // 2 + 1):
        forwards.clear()
        host._unchecked_bin_tokens = threshold
        skipped = train_window(host, batch, plan)
        expected = [_expected_flags(len(layers), tokens, threshold) for tokens in slot_tokens]
        assert forwards == expected, f"threshold {threshold}: slots {slot_tokens}"
        assert all(layer.gradient_checkpointing for layer in layers), "every flag must come back after its forward"
        assert skipped[0] == checkpointed[0]
        for got, want in zip(skipped[1], checkpointed[1], strict=True):
            assert torch.equal(got, want)
    assert any(not all(flags) for flags in expected), "the last threshold must still leave a layer unchecked"


def _row_tokens(batch: dict, rows) -> list[int]:
    attended = (batch["prompt_mask"].sum(1) + batch["completion_mask"].sum(1)).clamp(min=2)
    return [int(attended[row]) for row in rows]


def _expected_flags(num_layers: int, tokens: int, threshold: int) -> list[bool]:
    unchecked = unchecked_layer_count(tokens, threshold, num_layers)
    return [True] * (num_layers - unchecked) + [False] * unchecked


def test_negative_control_the_flags_do_move_what_the_backward_recomputes():
    """The equality above must not hold because checkpointing never ran: with the flags left on, the backward
    recomputes every layer; with the threshold over every slot, it recomputes none."""
    model = _gemma4()
    batch = _round()
    plan = plan_for(batch, _BUDGET, _SLOTS, len(_PROMPTS))
    host = _host(model, 0)
    calls = []
    for layer in plan_layers(model):
        inner = layer._gradient_checkpointing_func

        def counting(function, *args, _inner=inner, **kwargs):
            calls.append(1)
            return _inner(function, *args, **kwargs)

        layer._gradient_checkpointing_func = counting
    train_window(host, batch, plan)
    assert len(calls) == plan.num_bins * len(_GEMMA_LAYERS)
    calls.clear()
    host._unchecked_bin_tokens = 10**6
    train_window(host, batch, plan)
    assert calls == []


def test_unset_adds_no_slot_tensor_no_collective_and_moves_no_flag(monkeypatch):
    def no_collective(values):
        raise AssertionError("an unset threshold must agree nothing across ranks")

    monkeypatch.setattr(bin_checkpointing, "rank_max", no_collective)
    model = _gemma4()
    batch = _round()
    plan = plan_for(batch, _BUDGET, _SLOTS, len(_PROMPTS))
    host = _host(model, 0)
    forwards = _recording_flags(model)
    layout = host._lay_out_packed_round(dict(batch), plan)
    assert set(layout) == {SLOT_ROWS_KEY, SLOT_ACTIVE_KEY, "num_items_in_batch"}
    for index in range(_SLOTS):
        slot = {
            key: value[index * plan.rows_per_bin : (index + 1) * plan.rows_per_bin]
            for key, value in layout.items()
            if key != "num_items_in_batch"
        }
        assert BIN_TOKENS_KEY not in host._build_slot_view(slot | {"num_items_in_batch": layout["num_items_in_batch"]})
    train_window(host, batch, plan)
    assert len(forwards) == plan.num_bins and all(all(flags) for flags in forwards)


def test_a_set_threshold_lays_out_the_agreed_tokens_and_the_view_carries_its_slots():
    model = _gemma4()
    batch = _round()
    plan = plan_for(batch, _BUDGET, _SLOTS, len(_PROMPTS))
    host = _host(model, 20)
    layout = host._lay_out_packed_round(dict(batch), plan)
    width = plan.rows_per_bin
    slot_tokens = [sum(_row_tokens(batch, rows)) for rows in plan.bins]
    assert layout[SLOT_TOKENS_KEY].tolist() == slot_token_layout(plan, slot_tokens)
    views = []
    for index in range(_SLOTS):
        rows = slice(index * width, (index + 1) * width)
        slot = {key: value[rows] for key, value in layout.items() if key != "num_items_in_batch"}
        views.append(host._build_slot_view(slot | {"num_items_in_batch": layout["num_items_in_batch"]}))
    assert [view.get(BIN_TOKENS_KEY) for view in views] == [None, *slot_tokens]


def test_a_run_left_per_row_warns_that_its_checkpointing_stays(monkeypatch, caplog):
    host = packed_host(tiny_llama(_VOCAB, 0), slots=_SLOTS, accelerator=single_process_accelerator())
    monkeypatch.setenv(_ENV, "4096")
    with caplog.at_level("WARNING"):
        host._warn_unpacked_bin_checkpointing()
    assert f"{_ENV}=4096 acts on packed micro-batches, and this run trains per row" in caplog.text
    monkeypatch.delenv(_ENV)
    caplog.clear()
    host._warn_unpacked_bin_checkpointing()
    assert caplog.text == ""


@contextlib.contextmanager
def _recorded_collectives(log: list):
    """FSDP2's gathers and reduce-scatters, in issue order, with the sizes of the tensors they move."""
    reals = {"all_gather": dist.all_gather_into_tensor, "reduce_scatter": dist.reduce_scatter_tensor}

    def recording(name):
        def call(*args, **kwargs):
            tensors = [value for value in (*args, *kwargs.values()) if isinstance(value, torch.Tensor)]
            log.append([name, [tensor.numel() for tensor in tensors]])
            return reals[name](*args, **kwargs)

        return call

    with (
        patch.object(dist, "all_gather_into_tensor", recording("all_gather")),
        patch.object(dist, "reduce_scatter_tensor", recording("reduce_scatter")),
    ):
        yield


def _fsdp_step(model, layers, unchecked: int, ids: torch.Tensor) -> dict:
    model.zero_grad(set_to_none=True)
    log: list = []
    with _recorded_collectives(log):
        with last_layers_unchecked(layers, unchecked):
            logits = model(input_ids=ids).logits
        loss = F.cross_entropy(logits[0, :-1].float(), ids[0, 1:], reduction="sum")
        loss.backward()
    grads = [param.grad.to_local().flatten().tolist() for param in model.parameters() if param.grad is not None]
    return {"log": log, "loss": loss.item(), "grads": grads}


def _fsdp_worker(rank: int, out: str) -> None:
    mesh = init_device_mesh("cpu", (WORLD,))
    model = _gemma4()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    policy = mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)
    apply_fsdp2_per_layer(model, mesh, policy, reshard_after_forward=True, ignored_params=IdentityParamSet())
    layers = plan_layers(model)
    ids = torch.randint(1, _VOCAB, (1, 40 + 7 * rank), generator=torch.Generator().manual_seed(rank))
    _fsdp_step(model, layers, 0, ids)  # the root's lazy init
    cases = {"checkpointed": 0, "last_half": len(layers) // 2, "unchecked": len(layers)}
    results = {name: _fsdp_step(model, layers, unchecked, ids) for name, unchecked in cases.items()}
    results["one_rank_unchecked"] = _fsdp_step(model, layers, len(layers) if rank == 0 else 0, ids)
    plan = MicrobatchPlan(bins=((0, 1), (2,)) if rank == 0 else ((1,), (0, 2)), rows_per_bin=2, slots=3, round_rows=3)
    results["agreed"] = agree_slot_tokens([5, 9, 4] if rank == 0 else [20, 1, 2], plan)
    with open(f"{out}.{rank}", "w") as fh:
        json.dump(results, fh)


@pytest.fixture(scope="module")
def fsdp_runs(tmp_path_factory) -> list[dict]:
    out = str(tmp_path_factory.mktemp("bin_checkpointing") / "runs")
    run_gloo_ranks(_fsdp_worker, WORLD, out, pg_timeout=PG_TIMEOUT)
    per_rank = []
    for rank in range(WORLD):
        with open(f"{out}.{rank}") as fh:
            per_rank.append(json.load(fh))
    return per_rank


def test_fsdp2_issues_the_same_collectives_whichever_layers_checkpoint(fsdp_runs):
    """transformers checkpoints a layer's ``forward`` inside FSDP2's hooks, so the gather before a layer's backward
    and its reduce-scatter after are the same with or without the recompute, on every rank."""
    reference = fsdp_runs[0]["checkpointed"]["log"]
    assert {name for name, _ in reference} == {"all_gather", "reduce_scatter"}
    for rank, runs in enumerate(fsdp_runs):
        for name in ("checkpointed", "last_half", "unchecked", "one_rank_unchecked"):
            assert runs[name]["log"] == reference, f"rank {rank}, {name}"


def test_fsdp2_trains_the_same_loss_and_shards_bit_for_bit(fsdp_runs):
    for runs in fsdp_runs:
        want = runs["checkpointed"]
        for name in ("last_half", "unchecked", "one_rank_unchecked"):
            assert runs[name]["loss"] == want["loss"] and runs[name]["grads"] == want["grads"], name
        assert any(any(value != 0 for value in grad) for grad in want["grads"])


def test_every_rank_agrees_each_slots_heaviest_bin(fsdp_runs):
    assert [runs["agreed"] for runs in fsdp_runs] == [[max(5 + 9, 1), max(4, 20 + 2)]] * WORLD


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
