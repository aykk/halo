#!/usr/bin/env python
"""The sparse start patch's expert fast path: a sparse update scattered into the TP-local w13/w2 equals loading the
updated checkpoint tensor through the layer patch's dense slicing, on every TP rank, both checkpoint orientations,
with untouched elements unchanged; dropping the up half (the negative control) is caught."""

import importlib
import math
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


D, HID, VOC = 4, 6, 10


class ToyModel(torch.nn.Module):
    """vLLM-style loaders on one TP rank of two: a stacked qkv with full-attention k loading both K and V, row- and
    column-parallel slices, vocab-parallel rows, a transposed view, and a loader that copies (not a view)."""

    def __init__(self, rank: int):
        super().__init__()
        self.rank = rank
        z = lambda *s: torch.nn.Parameter(torch.zeros(*s, dtype=torch.bfloat16), requires_grad=False)  # noqa: E731
        self.qkv, self.o, self.emb, self.norm = z(3 * D, HID), z(HID, D), z(VOC // 2, HID), z(HID)
        self.t, self.c = z(HID, D), z(D, HID)

    def load_weights(self, weights):
        for name, w in weights:
            r = self.rank
            if name == "q_proj":
                self.qkv.data[:D].copy_(w.narrow(0, r * D, D))
            elif name == "k_proj":
                self.qkv.data[D : 2 * D].copy_(w.narrow(0, r * D, D))
                self.qkv.data[2 * D :].copy_(w.narrow(0, r * D, D))
            elif name == "o_proj":
                self.o.data.copy_(w.narrow(1, r * D, D))
            elif name == "embed":
                self.emb.data.copy_(w.narrow(0, r * (VOC // 2), VOC // 2))
            elif name == "norm":
                self.norm.data.copy_(w)
            elif name == "transposed":
                self.t.data.copy_(w.t())
            elif name == "q_alias":  # writes q's rows from a copy of the source: unmappable, aliases q_proj
                self.qkv.data[:D].copy_(w.narrow(0, r * D, D).clone())
            elif name == "copied":
                self.c.data.copy_(w.contiguous().t().contiguous().t())
        return set()


SHAPES = {"q_proj": (2 * D, HID), "k_proj": (2 * D, HID), "o_proj": (HID, 2 * D), "embed": (VOC, HID), "norm": (HID,),
          "transposed": (D, HID), "copied": (D, HID)}  # fmt: skip


def owners_of(model):
    out = {}
    for p in model.parameters():
        out.setdefault(p.untyped_storage().data_ptr(), []).append(p.data)
    return out


@pytest.mark.parametrize("rank", [0, 1])
def test_recorded_events_apply_like_the_loader_itself(patch, rank):
    g = torch.Generator().manual_seed(rank)
    base = {n: torch.randn(*s, generator=g).to(torch.bfloat16) for n, s in SHAPES.items()}
    applied, expected = ToyModel(rank), ToyModel(rank)
    applied.load_weights(base.items())
    for n, s in SHAPES.items():
        events, dests = patch._record(applied, n, s, torch.bfloat16, owners_of(applied))
        assert dests and {o.data_ptr() for o, _ in dests} <= {p.data_ptr() for p in applied.parameters()}
        if n == "copied":
            assert events is None
            continue
        assert events and (len(events) == 2) == (n == "k_proj")
        idx, values, updated = sparse_update(base[n], 0.4, 7)
        patch._apply_events(events, s, idx, values, drop_last=False)
        base[n] = updated
    expected.load_weights(base.items())
    for p, q, n in zip(
        applied.parameters(), expected.parameters(), ("qkv", "o", "emb", "norm", "t", "c"), strict=True
    ):
        if n != "c":
            assert torch.equal(p, q), n


def test_recording_writes_nothing(patch):
    model = ToyModel(0)
    model.load_weights((n, torch.ones(*s, dtype=torch.bfloat16)) for n, s in SHAPES.items())
    before = [p.clone() for p in model.parameters()]
    for n, s in SHAPES.items():
        patch._record(model, n, s, torch.bfloat16, owners_of(model))
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))


def test_dropping_the_v_copy_of_k_is_caught(patch):
    applied, expected = ToyModel(1), ToyModel(1)
    k = torch.randn(*SHAPES["k_proj"]).to(torch.bfloat16)
    applied.load_weights([("k_proj", k)])
    events, _ = patch._record(applied, "k_proj", SHAPES["k_proj"], torch.bfloat16, owners_of(applied))
    idx, values, updated = sparse_update(k, 0.5, 9)
    patch._apply_events(events, SHAPES["k_proj"], idx, values, drop_last=True)
    expected.load_weights([("k_proj", updated)])
    assert not torch.equal(applied.qkv, expected.qkv)


def test_byte_equality_tells_signed_zeros_apart(patch):
    zeros = torch.zeros(4, dtype=torch.bfloat16)
    assert torch.equal(zeros, -zeros) and not patch._same_bytes(zeros, -zeros)
    assert patch._same_bytes(zeros, zeros.clone())


def test_fan_out_events_are_disjoint_and_two_writers_of_one_parameter_overlap(patch):
    model = ToyModel(0)
    owners = owners_of(model)
    k = patch._entry(model, "k_proj", SHAPES["k_proj"], torch.bfloat16, owners)
    q = patch._entry(model, "q_proj", SHAPES["q_proj"], torch.bfloat16, owners)
    o = patch._entry(model, "o_proj", SHAPES["o_proj"], torch.bfloat16, owners)
    assert len(k["spans"]) == 2 and not patch._overlapping(k["spans"] + q["spans"] + o["spans"])
    assert patch._overlapping(q["spans"] + q["spans"])
    assert patch._overlapping(o["spans"] + [patch._tensor_span(model.o.data)])


def test_a_tensor_past_three_dims_is_not_mapped(patch):
    model = ToyModel(0)
    entry = patch._entry(model, "norm", (1, 1, 1, HID), torch.bfloat16, owners_of(model))
    assert entry["events"] is None and entry["spans"] == [patch._tensor_span(model.norm.data)]


def test_a_cached_map_goes_stale_when_its_parameter_is_replaced_or_the_dtype_changes(patch):
    model = ToyModel(0)
    entry = patch._entry(model, "q_proj", SHAPES["q_proj"], torch.bfloat16, owners_of(model))
    _, live = patch._live(model)
    assert patch._fresh(entry, live, torch.bfloat16)
    assert not patch._fresh(entry, live, torch.float16)
    model.qkv.data.copy_(torch.ones_like(model.qkv))
    assert patch._fresh(entry, patch._live(model)[1], torch.bfloat16)
    model.qkv.data = torch.zeros_like(model.qkv)
    assert not patch._fresh(entry, patch._live(model)[1], torch.bfloat16)


def native_load(model, patches):
    """vLLM's sparse loader semantics on CPU: each update as a NaN tensor holding its values, loaded through the model's
    own loader with copy_ masked to the finite elements."""
    fulls = []
    for name, shape, idx, values in patches:
        full = torch.full(shape, float("nan"), dtype=values.dtype)
        full.view(-1)[idx.long()] = values
        fulls.append((name, full))
    original = torch.Tensor.copy_

    def masked(destination, source, non_blocking=False):
        return original(destination, torch.where(torch.isnan(source), destination, source))

    torch.Tensor.copy_ = masked
    try:
        model.load_weights(fulls)
    finally:
        torch.Tensor.copy_ = original


@pytest.mark.parametrize("native_first", [False, True])
def test_a_native_tensor_aliasing_a_mapped_one_lands_in_received_order(patch, native_first):
    shape = SHAPES["q_proj"]
    base = torch.randn(*shape).to(torch.bfloat16)
    model, expected, natives_last = ToyModel(0), ToyModel(0), ToyModel(0)
    for m in (model, expected, natives_last):
        m.load_weights([("q_proj", base)])
    alias_entry = patch._entry(model, "q_alias", shape, torch.bfloat16, owners_of(model))
    assert alias_entry["events"] is None and alias_entry["spans"] == [patch._view_span(model.qkv.data[:D])]
    entry = patch._entry(model, "q_proj", shape, torch.bfloat16, owners_of(model))
    assert patch._crossing(entry["spans"], alias_entry["spans"])
    idx = torch.arange(0, math.prod(shape), 3, dtype=torch.int32)
    q = ("q_proj", shape, idx, torch.full((idx.numel(),), 1.0, dtype=torch.bfloat16))
    alias = ("q_alias", shape, idx, torch.full((idx.numel(),), 2.0, dtype=torch.bfloat16))
    order = [alias, q] if native_first else [q, alias]
    steps = [
        ("native", p, [], None, alias_entry["spans"])
        if p is alias
        else ("mapped", p, entry["owners"], entry, entry["spans"])
        for p in order
    ]

    def fast(batch):
        for step in batch:
            patch._apply_events(step[3]["events"], *step[1][1:], drop_last=False)

    assert patch._run_steps(steps, False, None, fast, lambda patches: native_load(model, patches)) == 1
    native_load(expected, order)
    assert torch.equal(model.qkv, expected.qkv)
    patch._apply_events(entry_for(natives_last, patch)["events"], *q[1:], drop_last=False)
    native_load(natives_last, [alias])
    assert torch.equal(natives_last.qkv, expected.qkv) == (not native_first)


def entry_for(model, patch):
    return patch._entry(model, "q_proj", SHAPES["q_proj"], torch.bfloat16, owners_of(model))


def st(kind: str, name: str, spans=()):
    return kind, name, [], None, None if spans is None else list(spans)


def test_native_runs_of_unknown_reach_split_the_fast_batches_in_received_order(patch):
    log = []
    steps = [st("mapped", "a"), st("mapped", "b"), st("native", "n1", None), st("native", "n2", None), st("expert", "e"),
             st("mapped", "c"), st("expert", "x"), st("native", "n3", [(0, 8)])]  # fmt: skip

    def expert(step):
        log.append(("expert", step[1]))
        return step[1] != "x"

    calls = patch._run_steps(
        steps, False, expert, lambda b: log.append(("fast", [s[1] for s in b])), lambda p: log.append(("native", p))
    )
    assert calls == 2
    assert log == [("fast", ["a", "b"]), ("native", ["n1", "n2"]), ("expert", "e"), ("expert", "x"), ("fast", ["c"]),
                   ("native", ["x"]), ("native", ["n3"])]  # fmt: skip


def test_natives_known_to_miss_every_fast_write_go_last_in_one_call(patch):
    log = []
    steps = [st("native", "n1", [(100, 108)]), st("mapped", "a", [(0, 16)]), st("native", "n2", [(16, 32)]),
             st("expert", "e", [(32, 64)]), st("mapped", "b", [(64, 80)])]  # fmt: skip
    record = lambda tag: lambda x: log.append((tag, [s[1] for s in x] if tag == "fast" else x))  # noqa: E731
    calls = patch._run_steps(
        steps, False, lambda s: log.append(("expert", s[1])) or True, record("fast"), record("native")
    )
    assert calls == 1 and log == [("expert", "e"), ("fast", ["a", "b"]), ("native", ["n1", "n2"])]
    log.clear()
    steps[2] = st("native", "n2", [(15, 32)])  # one byte into a's range: barriers again
    calls = patch._run_steps(
        steps, False, lambda s: log.append(("expert", s[1])) or True, record("fast"), record("native")
    )
    assert calls == 2
    assert log == [("native", ["n1"]), ("fast", ["a"]), ("native", ["n2"]), ("expert", "e"), ("fast", ["b"])]


def test_ordered_steps_go_one_tensor_per_call(patch):
    log = []
    steps = [st("mapped", "a"), st("mapped", "b"), st("native", "n", None), st("mapped", "c")]
    calls = patch._run_steps(
        steps, True, None, lambda b: log.append([s[1] for s in b]), lambda p: log.append(("native", p))
    )
    assert calls == 3 and log == [["a"], ["b"], ("native", ["n"]), ["c"]]


def test_crossing_finds_any_shared_byte(patch):
    spans = [(0, 10), (10, 20), (40, 50)]
    assert not patch._crossing(spans, [(20, 40), (50, 60)])
    assert patch._crossing(spans, [(39, 40)]) is False and patch._crossing(spans, [(39, 41)])
    assert (
        patch._crossing(spans, [(-5, 1)]) and patch._crossing(spans, [(15, 16)]) and not patch._crossing([], [(0, 1)])
    )


def test_validation_groups_bound_the_elements_they_hold(patch):
    batch = received(*[((40,), list(range(n)), [1.0] * n) for n in (10, 10, 30, 0, 5, 25)])
    parts = [[item[0] for item in part] for part in patch._groups(batch, group=128, entries=25)]
    assert parts == [["t0", "t1"], ["t2"], ["t4"], ["t5"]], (
        "a tensor past the bound goes alone; empty ones are skipped"
    )
    assert patch._valid(batch, torch.device("cpu"), entries=25)
    bad = received(((40,), list(range(10)), [1.0] * 10), ((40,), [3, 3], [1.0, 1.0]))
    assert not patch._valid(bad, torch.device("cpu"), entries=10)
