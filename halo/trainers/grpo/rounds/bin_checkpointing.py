"""Activation checkpointing per packed slot, under ``HALO_UNCHECKPOINTED_BIN_TOKENS``. A slot whose heaviest bin across
ranks holds at most that many attended tokens runs its loss forward with no decoder layer checkpointed, so its backward
recomputes nothing; a heavier slot leaves its last ``layers * threshold // tokens`` layers unchecked, which hold no more
activations than a threshold-sized bin does. Only the layers' flags move, and only for the forward: transformers
checkpoints a layer's ``forward`` inside FSDP2's hooks, so a layer issues the same gathers and reduce-scatters either
way, and the recompute calls the function its checkpoint saved, not the flag."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

from torch import nn

from halo.runtime.consensus import rank_max
from halo.trainers.grpo.rounds.microbatch_plan import MicrobatchPlan


def unchecked_layer_count(slot_tokens: int, threshold: int, num_layers: int) -> int:
    """Decoder layers a slot of ``slot_tokens`` runs unchecked: all of them up to ``threshold`` tokens, past it the share
    whose activations a ``threshold``-token bin would hold, and none at a threshold of 0."""
    if threshold <= 0 or num_layers <= 0:
        return 0
    if slot_tokens <= threshold:
        return num_layers
    return num_layers * threshold // slot_tokens


def agree_slot_tokens(attended: Sequence[int], plan: MicrobatchPlan) -> list[int]:
    """COLLECTIVE. Each real slot's heaviest bin over the world, in the attended tokens the planner counts per row
    (``attended``, by round row). Every rank trains its k-th heaviest bin in the k-th real slot and the world agrees the
    bin count, so one all-reduce pairs them, and every rank takes the same decision for a slot."""
    return rank_max([sum(attended[row] for row in rows) for rows in plan.bins])


def slot_token_layout(plan: MicrobatchPlan, slot_tokens: Sequence[int]) -> list[int]:
    """Row-first, as :func:`~halo.trainers.grpo.rounds.microbatch_plan.build_slot_layout` lays the slots out: each real
    slot's tokens down its ``rows_per_bin`` rows, 0 for a leading no-op slot."""
    width = plan.rows_per_bin
    return [0] * ((plan.slots - plan.num_bins) * width) + [tokens for tokens in slot_tokens for _ in range(width)]


@contextmanager
def last_layers_unchecked(layers: Sequence[nn.Module], count: int) -> Iterator[int]:
    """The last ``count`` of ``layers`` that checkpoint run unchecked for the block and checkpoint again after it; yields
    how many it turned off. A layer a policy already leaves unchecked stays so."""
    tail = layers[max(len(layers) - count, 0) :] if count > 0 else []
    turned = [layer for layer in tail if layer.gradient_checkpointing]
    for layer in turned:
        layer.gradient_checkpointing = False
    try:
        yield len(turned)
    finally:
        for layer in turned:
            layer.gradient_checkpointing = True
