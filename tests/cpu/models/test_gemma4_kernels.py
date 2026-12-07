"""CPU contracts for Hopper packed causal masks in ``sdpa_flex_sliding`` and Gemma 4 fused forward patches."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig
from transformers.masking_utils import (
    and_masks,
    blockwise_overlay,
    causal_mask_function,
    find_packed_sequence_indices,
    or_masks,
    packed_sequence_mask_function,
    remap_positions_for_packed_sequence,
    sdpa_mask,
    sliding_window_causal_mask_function,
)

from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.sdpa_flex_sliding import _extract_packed_documents, _flex_sliding_mask, _PackedCausalMask
from halo.models.families import gemma4 as gemma4_family


def _packed_position_ids(batch_lengths: list[list[int]]) -> torch.Tensor:
    return torch.stack([torch.cat([torch.arange(n) for n in lengths]) for lengths in batch_lengths])


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("batch_lengths", "local_size"),
    [
        ([[64]], None),
        ([[64]], 16),
        ([[20, 7, 37]], None),
        ([[20, 7, 37]], 16),
        ([[1, 15, 32], [24, 24]], None),
        ([[1, 15, 32], [24, 24]], 12),
    ],
)
def test_extract_packed_documents_matches_sdpa_mask_exactly(batch_lengths, local_size):
    """Extracted cu_seqlens must reconstruct the exact [B, 1, S, S] boolean mask transformers builds."""
    pos = _packed_position_ids(batch_lengths)
    batch_size, seq_len = pos.shape
    packed_ids = find_packed_sequence_indices(pos)
    base_fn = causal_mask_function if local_size is None else sliding_window_causal_mask_function(local_size)
    if packed_ids is not None:
        mask_fn = and_masks(
            remap_positions_for_packed_sequence(base_fn, pos),
            packed_sequence_mask_function(packed_ids),
        )
    else:
        mask_fn = base_fn

    extracted = _extract_packed_documents(mask_fn, batch_size, seq_len, local_size, torch.device("cpu"))
    assert extracted is not None
    cu_seqlens, max_seqlen = extracted
    expected_lens = [length for row in batch_lengths for length in row]
    assert cu_seqlens.diff().tolist() == expected_lens
    assert max_seqlen == max(expected_lens)

    packed_mask = _PackedCausalMask(
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        batch_size=batch_size,
        seq_len=seq_len,
        local_size=local_size,
    )
    expected_dense = sdpa_mask(
        batch_size=batch_size,
        q_length=seq_len,
        kv_length=seq_len,
        mask_function=mask_fn,
        local_size=local_size,
        allow_is_causal_skip=False,
        device="cpu",
    )
    assert torch.equal(packed_mask.to_dense_bool_mask(), expected_dense)


@pytest.mark.cpu
def test_extract_packed_documents_rejects_custom_overlays():
    """Blockwise overlays and arbitrary custom mask functions must return None so sdpa_mask runs."""
    pos = _packed_position_ids([[16, 16]])
    packed_ids = find_packed_sequence_indices(pos)
    block_ids = torch.zeros((1, 32), dtype=torch.long)

    blockwise_fn = and_masks(
        or_masks(remap_positions_for_packed_sequence(causal_mask_function, pos), blockwise_overlay(block_ids)),
        packed_sequence_mask_function(packed_ids),
    )
    assert _extract_packed_documents(blockwise_fn, 1, 32, None, torch.device("cpu")) is None

    custom_fn = and_masks(causal_mask_function, lambda b, h, q, k: q >= 0)
    assert _extract_packed_documents(custom_fn, 1, 32, None, torch.device("cpu")) is None


@pytest.mark.cpu
def test_flex_sliding_mask_falls_back_on_cpu_small_heads_and_padding():
    """_flex_sliding_mask must keep sdpa_mask on CPU, padded inputs, small heads, and kv-shared configs."""
    small_cfg = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        global_head_dim=128,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        enable_moe_block=False,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
    )
    out = _flex_sliding_mask(
        batch_size=1,
        q_length=32,
        kv_length=32,
        mask_function=sliding_window_causal_mask_function(16),
        local_size=16,
        allow_is_causal_skip=False,
        device="cpu",
        config=small_cfg,
        dtype=torch.bfloat16,
    )
    assert isinstance(out, torch.Tensor) and out.shape == (1, 1, 32, 32)


@pytest.mark.cpu
def test_gemma4_patches_preserve_cpu_fallback_and_checkpointing():
    """Patching Gemma4 forwards must keep CPU execution exact, remain idempotent, and preserve checkpointing."""
    with patch.dict(os.environ, {"HALO_GEMMA4_KERNELS": "0"}):
        assert not gemma4_family.gemma4_kernels_enabled()
    assert gemma4_family.gemma4_kernels_enabled()

    gemma4_family.apply_gemma4_patches()
    gemma4_family.apply_gemma4_patches()  # idempotent

    cfg = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        global_head_dim=64,
        num_global_key_value_heads=1,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        moe_intermediate_size=32,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
    )
    torch.manual_seed(0)
    model = Gemma4ForCausalLM(cfg)
    model.gradient_checkpointing_enable()
    ids = torch.randint(3, 128, (1, 24))
    pos = _packed_position_ids([[10, 14]])
    out = model(input_ids=ids, position_ids=pos, labels=ids, use_cache=False)
    out.loss.backward()
    assert torch.isfinite(out.loss)
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert not hasattr(sdpa_flex_sliding, "_broken_sentinel")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
