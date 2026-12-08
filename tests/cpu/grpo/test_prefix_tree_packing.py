"""Unit tests for opt-in prefix-tree packing (HALO_PREFIX_TREE_PACKING): base-intact defaults, exact FP64 forward and
backward equivalence, prefix-clustered bin planning, CSR sliding gather tables, and deduplicated slot token sizing."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
import torch

from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.env import prefix_tree_packing
from halo.models.attention.prefix_tree import (
    TreeCausalMask,
    active_tree_attention_mask,
    build_prefix_tree,
    exact_tree_token_count,
    get_active_tree_attention_mask,
    partition_prefix_tree_rows,
)
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING
from halo.models.segment_markers import SegmentMarkers
from halo.trainers.grpo.packed_forward import build_prefix_tree_rows
from halo.trainers.grpo.rounds.microbatch_plan import plan_round_prefix_tree_microbatches
from halo.trainers.grpo.rounds.packed_rounds import PackedRoundMixin


def _make_multiturn_forest(seed: int = 17) -> tuple[list[list[int]], list[int]]:
    rng = random.Random(seed)
    rows, widths = [], []
    for _ in range(2):
        prompt = [rng.randint(10, 60) for _ in range(24)]
        for _ in range(4):
            hist = list(prompt)
            for _ in range(3):
                th = [rng.randint(10, 60) for _ in range(10)]
                vis = [rng.randint(10, 60) for _ in range(8)]
                obs = [rng.randint(10, 60) for _ in range(6)]
                rows.append(hist + th + vis)
                widths.append(len(th) + len(vis))
                hist = hist + vis + obs
    # Add exact duplicate + strict prefix corner cases.
    rows.append(list(rows[0]))
    widths.append(widths[0])
    rows.append(list(rows[0][:14]))
    widths.append(4)
    return rows, widths


def test_prefix_tree_env_default_keeps_base_intact(monkeypatch):
    monkeypatch.delenv("HALO_PREFIX_TREE_PACKING", raising=False)
    assert prefix_tree_packing() is False
    assert rank_uniform_settings()["HALO_PREFIX_TREE_PACKING"] is False
    monkeypatch.setenv("HALO_PREFIX_TREE_PACKING", "1")
    assert prefix_tree_packing() is True
    assert rank_uniform_settings()["HALO_PREFIX_TREE_PACKING"] is True


@pytest.mark.parametrize("sliding_window", [None, 12, 24])
def test_prefix_tree_fp64_forward_backward_and_csr_exact(sliding_window):
    rows, widths = _make_multiturn_forest()
    tree = build_prefix_tree(
        rows, widths, device=torch.device("cpu"), sliding_window=sliding_window, min_savings_ratio=0.0
    )
    assert tree is not None
    assert tree.tree_tokens == exact_tree_token_count(rows)
    assert tree.tree_tokens < tree.flat_tokens * 0.6

    torch.manual_seed(3)
    vocab, dim = 64, 12
    emb = torch.nn.Embedding(vocab, dim, dtype=torch.float64)
    pos_emb = torch.nn.Embedding(256, dim, dtype=torch.float64)
    wq = torch.nn.Linear(dim, dim, bias=False, dtype=torch.float64)
    wk = torch.nn.Linear(dim, dim, bias=False, dtype=torch.float64)
    wv = torch.nn.Linear(dim, dim, bias=False, dtype=torch.float64)
    params = (emb.weight, pos_emb.weight, wq.weight, wk.weight, wv.weight)

    def _attn(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        q, k, v = wq(x), wk(x), wv(x)
        sc = (q @ k.T) * (dim**-0.5)
        sc = sc.masked_fill(~mask, -1e30)
        return torch.softmax(sc, dim=-1) @ v

    flat_parts = []
    for r, w in zip(rows, widths, strict=True):
        seq_len = len(r)
        x = emb(torch.tensor(r, dtype=torch.long)) + pos_emb(torch.arange(seq_len, dtype=torch.long))
        idx = torch.arange(seq_len)
        m = idx[None, :] <= idx[:, None]
        if sliding_window is not None:
            m &= (idx[:, None] - idx[None, :]) < sliding_window
        flat_parts.append(_attn(x, m)[seq_len - 1 - w : seq_len - 1])
    flat_h = torch.cat(flat_parts, dim=0)
    weight = torch.randn_like(flat_h)
    (flat_h * weight).sum().backward()
    flat_grads = [p.grad.clone() for p in params]
    for p in params:
        p.grad = None

    mask_obj = tree.sliding_mask if sliding_window is not None else tree.full_mask
    x_t = emb(tree.input_ids[0]) + pos_emb(tree.position_ids[0])
    tree_h = _attn(x_t, mask_obj.to_dense_bool_mask()[0, 0])[tree.hidden_index]
    assert (tree_h - flat_h).abs().max().item() < 1e-12
    (tree_h * weight).sum().backward()
    for fg, p in zip(flat_grads, params, strict=True):
        assert (p.grad - fg).abs().max().item() < 1e-11

    # Verify sliding FA3 plan + CSR reverse scatter table match k_index 1-for-1.
    cu_q, cu_k, max_q, max_k, k_idx = mask_obj.to_sliding_fa3_plan(sliding_window)
    assert int(cu_q[-1]) == tree.tree_tokens and max_q > 0 and max_k >= max_q
    csr = mask_obj.to_sliding_csr_tensors(sliding_window)
    assert k_idx is not None and csr is not None
    k_i32, rev_ofs, rev_idx = csr
    assert torch.equal(k_i32.long(), k_idx)
    reconstructed = torch.full_like(k_i32, -1)
    for src in range(tree.tree_tokens):
        for pos in rev_idx[int(rev_ofs[src]) : int(rev_ofs[src + 1])].tolist():
            reconstructed[pos] = src
    assert torch.equal(reconstructed, k_i32)


def test_build_prefix_tree_rows_and_active_mask_context():
    rows, widths = _make_multiturn_forest()
    max_len = max(len(r) for r in rows)
    ids = torch.zeros((len(rows), max_len), dtype=torch.long)
    spans = []
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r, dtype=torch.long)
        spans.append((0, len(r)))

    # Non-empty segment markers (conv/GDN) or single row must fall back cleanly to None.
    assert build_prefix_tree_rows(ids, spans, widths, SegmentMarkers(seq_idx=True), sliding_window=16) is None
    assert build_prefix_tree_rows(ids[:1], spans[:1], widths[:1], SegmentMarkers(), sliding_window=16) is None

    packed = build_prefix_tree_rows(ids, spans, widths, SegmentMarkers(), sliding_window=16)
    assert packed is not None
    assert packed.input_ids.shape == packed.position_ids.shape == (1, exact_tree_token_count(rows))
    assert packed.hidden_index.numel() == sum(widths)
    assert isinstance(packed.tree_mask, dict)
    assert isinstance(packed.tree_mask["full_attention"], TreeCausalMask)
    assert isinstance(packed.tree_mask["sliding_attention"], TreeCausalMask)

    assert get_active_tree_attention_mask() is None
    with active_tree_attention_mask(packed.tree_mask):
        assert get_active_tree_attention_mask() is packed.tree_mask
    assert get_active_tree_attention_mask() is None


def test_prefix_tree_bin_planning_and_slot_tokens(monkeypatch):
    rows, _ = _make_multiturn_forest()
    max_len = max(len(r) for r in rows)
    ids = torch.zeros((len(rows), max_len), dtype=torch.long)
    mask = torch.zeros((len(rows), max_len), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r, dtype=torch.long)
        mask[i, : len(r)] = 1

    # Flat tokens ~ 1250, tree tokens ~ 500 -> fits in 2 prefix-clustered bins of budget 320!
    bins, counts = partition_prefix_tree_rows(rows, num_bins=None, budget=320)
    assert len(bins) <= 3 and all(c <= 320 for c in counts)

    plan = plan_round_prefix_tree_microbatches(ids, mask, 0, budget=320, slots=8, ceiling=None)
    assert plan.num_bins == len(bins)
    assert sorted(plan.order) == list(range(len(rows)))

    # All-degenerate (trained all False) produces 1 empty bin cleanly.
    empty_plan = plan_round_prefix_tree_microbatches(
        ids, mask, 0, budget=320, slots=8, ceiling=None, trained=torch.zeros(len(rows), dtype=torch.bool)
    )
    assert empty_plan.num_bins == 1 and empty_plan.bins == ((),)

    # _slot_tokens reports deduplicated tree tokens when HALO_PREFIX_TREE_PACKING=1 and flat sum when off.
    class _Host(PackedRoundMixin):
        pass

    host = _Host()
    host.accelerator = SimpleNamespace(unwrap_model=lambda m: m)
    host.model = SimpleNamespace(config=SimpleNamespace(_attn_implementation=SDPA_FLEX_SLIDING))
    host._routing_injector = None
    host._unchecked_bin_tokens = 256
    host._logged_slot_checkpointing = True
    split = 10
    round_tensors = {
        "prompt_ids": ids[:, :split],
        "completion_ids": ids[:, split:],
        "prompt_mask": mask[:, :split],
        "completion_mask": mask[:, split:],
    }

    monkeypatch.delenv("HALO_PREFIX_TREE_PACKING", raising=False)
    flat_slots = host._slot_tokens(round_tensors, plan)
    monkeypatch.setenv("HALO_PREFIX_TREE_PACKING", "1")
    tree_slots = host._slot_tokens(round_tensors, plan)
    assert max(tree_slots) < max(flat_slots) * 0.6


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
