#!/usr/bin/env python
"""Packed micro-batches on Gemma 4's text path: the family packs on its mask-built backends and on no other, every
row of a flattened call scores as it does alone, a neighbour's tokens move nothing, and positions that do not restart
leak, which is what the restart is for."""

import pytest
import torch

from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.segment_markers import segment_markers_for
from halo.trainers.grpo.packed_forward import build_packed_rows
from halo.trainers.grpo.rounds.packed_rules import (
    MASK_BUILT_ATTN_IMPLEMENTATIONS,
    reject_image_rounds_on_mask_isolated_rows,
    reject_unpackable_model,
)
from tests.common.length_deal import ragged_round, scoring_host, single_process_accelerator, stacked
from tests.common.tiny_models import (
    TINY_DENSE_ATTENTION_FAMILIES,
    TINY_MOE_FAMILIES,
    TINY_SLIDING_DENSE_FAMILIES,
    tiny_family_model,
)

_FAMILY = TINY_MOE_FAMILIES["gemma4_text"]
_TOL = {"rtol": 1e-4, "atol": 1e-5}
# Rows past the tiny config's 16-token sliding window, a short row that starts inside its neighbour's window, and
# 1-token prompts and completions, whose spans the scorer widens by a neighbour.
_PROMPTS = [20, 3, 1, 9, 30, 2]
_COMPLETIONS = [6, 4, 2, 12, 5, 1]
_REFUSAL = "needs an attention backend that reads the row.s documents"


def _model(seed: int = 0):
    """In training mode, which the packed branch runs under; the tiny config has no dropout."""
    torch.manual_seed(seed)
    return tiny_family_model(_FAMILY).train()


def _round(model, seed: int = 3) -> tuple[torch.Tensor, torch.Tensor, int]:
    return stacked(ragged_round(_PROMPTS, _COMPLETIONS, vocab=model.config.vocab_size, seed=seed))


def _host(model, packed: bool):
    host = scoring_host(model, None, chunks=2, accelerator=single_process_accelerator())
    host._packs_microbatches = packed
    host.pad_token_id = 0
    return host


def _score(host, ids, mask, keep):
    return host._get_per_token_logps_and_entropies(host.model, ids, mask, keep, compute_entropy=False)[0]


@pytest.mark.parametrize("attn", MASK_BUILT_ATTN_IMPLEMENTATIONS)
def test_gemma4_packs_on_its_mask_built_backends(attn):
    reject_unpackable_model(_model(), attn)


@pytest.mark.parametrize("attn", ["eager", "flex_attention", None])
def test_gemma4_stays_refused_on_every_other_backend(attn):
    with pytest.raises(ValueError, match=_REFUSAL):
        reject_unpackable_model(_model(), attn)


@pytest.mark.parametrize("attn", MASK_BUILT_ATTN_IMPLEMENTATIONS)
@pytest.mark.parametrize(
    "family",
    [TINY_DENSE_ATTENTION_FAMILIES["llama"], TINY_SLIDING_DENSE_FAMILIES["mistral"]],
    ids=["llama", "mistral sliding window"],
)
def test_a_family_whose_mask_is_not_held_stays_refused_on_the_mask_built_backends(family, attn):
    with pytest.raises(ValueError, match=_REFUSAL):
        reject_unpackable_model(tiny_family_model(family), attn)


def test_image_rounds_are_refused_where_rows_pack_through_the_mask():
    config = _model().config
    reject_image_rounds_on_mask_isolated_rows(config, "sdpa", rounds_carry_images=False)
    with pytest.raises(ValueError, match="held on text rows alone"):
        reject_image_rounds_on_mask_isolated_rows(config, "sdpa", rounds_carry_images=True)
    llama = tiny_family_model(TINY_DENSE_ATTENTION_FAMILIES["llama"]).config
    reject_image_rounds_on_mask_isolated_rows(llama, "flash_attention_2", rounds_carry_images=True)


def test_a_packed_call_scores_every_row_as_the_per_row_path_does():
    model = _model()
    ids, mask, keep = _round(model)
    with torch.no_grad():
        dense = _score(_host(model, False), ids, mask, keep)
        packed = _score(_host(model, True), ids, mask, keep)
    torch.testing.assert_close(packed, dense, **_TOL)
    assert packed.shape == (len(_PROMPTS), keep) and dense.abs().sum() > 0


def test_changing_one_row_moves_no_other_rows_scores():
    model = _model()
    ids, mask, keep = _round(model)
    host = _host(model, True)
    with torch.no_grad():
        before = _score(host, ids, mask, keep)
        changed = ids.clone()
        victim = 0
        lo = int(mask[victim].nonzero()[0])
        changed[victim, lo:] = (changed[victim, lo:] + 7) % model.config.vocab_size
        after = _score(host, changed, mask, keep)
    others = [i for i in range(len(_PROMPTS)) if i != victim]
    torch.testing.assert_close(after[others], before[others], rtol=0, atol=1e-6)
    assert (after[victim] - before[victim]).abs().max() > 1e-3, "the edit must reach the row it changed"


def test_negative_control_positions_that_do_not_restart_leak_the_first_row_into_the_next():
    """Row 1 starts inside row 0's sliding window: under positions that run on, the mask builder sees one document
    and row 1 reads row 0 on the sliding layer and on the full one."""
    model = _model()
    ids, mask, _ = _round(model)
    spans = [(int(row.nonzero()[0]), int(row.nonzero()[-1]) + 1) for row in mask]
    rows = build_packed_rows(ids, spans, [1] * len(spans), segment_markers_for(model.config))
    first = spans[0][1] - spans[0][0]
    second = slice(first, first + spans[1][1] - spans[1][0])
    changed = rows.input_ids.clone()
    changed[0, :first] = (changed[0, :first] + 7) % model.config.vocab_size
    running = torch.arange(rows.input_ids.size(1)).unsqueeze(0)
    backbone = hidden_state_backbone(model)

    def hidden(input_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out = backbone(input_ids=input_ids, attention_mask=None, position_ids=position_ids, use_cache=False)
        return out.last_hidden_state[0, second]

    restarted = (hidden(changed, rows.position_ids) - hidden(rows.input_ids, rows.position_ids)).abs().max()
    leaked = (hidden(changed, running) - hidden(rows.input_ids, running)).abs().max()
    assert restarted == 0, f"restarting positions must keep row 1 apart from row 0, moved {restarted:.3e}"
    assert leaked > 1e-3, f"positions that run on must leak row 0 into row 1, moved {leaked:.3e}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
