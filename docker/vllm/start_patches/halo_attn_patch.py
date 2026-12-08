"""Decode attention patch of halo_start_patches: accelerates Gemma 4 TP=2 decode attention in
FlashAttentionImpl.forward using Hopper SM90 Triton paged split-KV kernels (gemma4_decode_attn.py):
- Global D=512 (H_q=8, H_kv=1): work-balanced 1-CTA scheduler + 4x128 D-chunked PDL stage 1 + chunked
  PDL combine (1.49x-1.62x on ragged rollouts, 1.18x-1.41x uniform).
- Sliding D=256 (H_q=8, H_kv=4, window=1024): simultaneous K+V multi-page BLOCK_N=32 PDL split-KV for
  M<=24 and 34<=M<=56 (1.16x-1.38x), falling through to FA4 tile=(64,64) (halo_fa4_tile_patch.py) at
  M=25..33 and M>=57 where FA4_64x64 is fastest and bit-exact.

Runs live HALO_START_SHADOW verification against stock FlashAttentionImpl.forward in eager mode.
"""

from __future__ import annotations

import math

import gemma4_decode_attn as gda
import halo_start_patches
import torch

MAX_ROWS = 64
ATTN_TOLERANCE = 2e-2
SHADOW_FIRST, SHADOW_EVERY, SHADOW_REPORT = 300, 20, 100
STATE: dict = {"fused": 0, "global": 0, "global_keqv": 0, "sliding": 0, "stock": 0}
SHADOW: dict = {"checks": 0, "bad": 0, "max_rel_l2": 0.0, "rows": set(), "on": False}
_WORKSPACES: dict[int, gda.DecodeAttnWorkspace] = {}
K_NORM_BY_LAYER_NAME: dict[str, torch.nn.Module] = {}


def report() -> None:
    rows = sorted(SHADOW["rows"]) or [0]
    cuda_ok = gda.get_cuda_ext(allow_compile=False) is not None
    halo_start_patches.say(
        f"attn shadow checks {SHADOW['checks']} bad {SHADOW['bad']} max_rel_l2 {SHADOW['max_rel_l2']!r} "
        f"rows {rows[0]}-{rows[-1]} fused {STATE['fused']} "
        f"(g={STATE['global']},g_keqv={STATE['global_keqv']},s={STATE['sliding']},cuda_ext={cuda_ok}) "
        f"stock {STATE['stock']}"
    )


def warmup(device: torch.device | None = None) -> None:
    """Eagerly compile the SM90 CUDA attention ext and pre-allocate workspace before CUDA graph capture."""
    if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return
    dev = device if device is not None else torch.device("cuda")
    ws = _get_workspace(dev)
    cuda_ok = gda.warmup_cuda_ext()
    if ws is not None:
        halo_start_patches.say(f"attn warmup done (dev={dev}, cuda_ext={cuda_ok})")


def _get_workspace(device: torch.device) -> gda.DecodeAttnWorkspace | None:
    idx = device.index or 0
    ws = _WORKSPACES.get(idx)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        gda.warmup_cuda_ext()
        ws = gda.DecodeAttnWorkspace(device, max_m=MAX_ROWS, max_hq=8, max_splits=32, max_d=512, max_work=384)
        _WORKSPACES[idx] = ws
    return ws


def apply(module) -> None:
    stock_forward = module.FlashAttentionImpl.forward
    decoder_type = module.AttentionType.DECODER

    def patched_forward(
        self,
        layer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            attn_metadata is None
            or output is None
            or output_scale is not None
            or output_block_scale is not None
            or self.attn_type != decoder_type
            or self.dcp_world_size != 1
            or self.alibi_slopes is not None
            or self.sinks is not None
            or self.logits_soft_cap != 0
            or self.kv_cache_dtype not in ("auto", "bfloat16")
            or attn_metadata.max_query_len != 1
            or attn_metadata.causal is not True
            or attn_metadata.mm_prefix_query_range_tensor is not None
            or attn_metadata.rswa_prefix_lens is not None
        ):
            STATE["stock"] += 1
            return stock_forward(
                self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale
            )

        m = attn_metadata.num_actual_tokens
        is_global = (
            self.head_size == 512
            and self.num_heads == 8
            and self.num_kv_heads == 1
            and self.sliding_window == (-1, -1)
        )
        is_sliding = (
            self.head_size == 256
            and self.num_heads == 8
            and self.num_kv_heads == 4
            and isinstance(self.sliding_window, tuple)
            and len(self.sliding_window) == 2
            and self.sliding_window[0] >= 0
            and self.sliding_window[1] == 0
        )
        if not (
            (is_global or is_sliding)
            and 1 <= m <= MAX_ROWS
            and query.dtype == torch.bfloat16
            and query.is_cuda
            and query.is_contiguous()
            and output.is_contiguous()
            and kv_cache.ndim == 4
            and kv_cache.stride(3) == 1
            and kv_cache.shape[1] == self.num_kv_heads
            and kv_cache.shape[2] in (16, 32, 64, 128)
            and kv_cache.shape[3] == 2 * self.head_size
            and attn_metadata.query_start_loc.shape[0] - 1 == m
            and attn_metadata.seq_lens.shape[0] >= m
            and attn_metadata.block_table.shape[0] >= m
        ):
            STATE["stock"] += 1
            return stock_forward(
                self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale
            )

        ws = _get_workspace(query.device)
        if ws is None:
            STATE["stock"] += 1
            return stock_forward(
                self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale
            )

        q_act = query[:m]
        out_act = output[:m]
        if is_global:
            kn_ref = getattr(layer, "_halo_k_norm_mod_ref", None) or getattr(self, "_halo_k_norm_mod_ref", None)
            if kn_ref is not None:
                k_norm_w = kn_ref[0].weight
            else:
                kn_mod = K_NORM_BY_LAYER_NAME.get(getattr(layer, "layer_name", ""))
                k_norm_w = kn_mod.weight if kn_mod is not None else None
            gda.launch_wb_global_d512(
                q_act,
                kv_cache,
                attn_metadata.block_table,
                attn_metadata.seq_lens,
                out_act,
                ws,
                scale=self.scale,
                k_norm_weight=k_norm_w,
            )
            STATE["global"] += 1
            if k_norm_w is not None:
                STATE["global_keqv"] += 1
            elif STATE["global"] == 1:
                halo_start_patches.say(
                    f"attn global keqv miss: layer={type(layer).__name__} ln={getattr(layer, 'layer_name', None)!r} "
                    f"registered={len(K_NORM_BY_LAYER_NAME)}"
                )
        else:
            gda.launch_sliding_d256(
                q_act,
                kv_cache,
                attn_metadata.block_table,
                attn_metadata.seq_lens,
                out_act,
                ws,
                scale=self.scale,
                window_size=self.sliding_window[0] + 1,
            )
            STATE["sliding"] += 1

        STATE["fused"] += 1
        if STATE["fused"] == 1:
            cuda_ok = gda.get_cuda_ext(allow_compile=False) is not None
            halo_start_patches.say(
                f"attn fused path in use (first call: {m} rows, D={self.head_size}, "
                f"bs={kv_cache.shape[2]}, keqv={STATE['global_keqv'] > 0}, cuda_ext={cuda_ok})"
            )

        capturing = torch.cuda.is_current_stream_capturing()
        if (
            not capturing
            and halo_start_patches.shadow_on(SHADOW, STATE["fused"], report)
            and (SHADOW["checks"] < SHADOW_FIRST or STATE["fused"] % SHADOW_EVERY == 0)
        ):
            ref_out = torch.empty_like(output)
            stock_forward(
                self, layer, query, key, value, kv_cache, attn_metadata, ref_out, output_scale, output_block_scale
            )
            ref_act = ref_out[:m]
            rel_l2 = float((out_act.float() - ref_act.float()).norm() / ref_act.float().norm().clamp_min(1e-30))
            bad = not math.isfinite(rel_l2) or rel_l2 > ATTN_TOLERANCE
            SHADOW["checks"] += 1
            SHADOW["bad"] += bad
            SHADOW["rows"].add(m)
            SHADOW["max_rel_l2"] = rel_l2 if not math.isfinite(rel_l2) else max(SHADOW["max_rel_l2"], rel_l2)
            if bad or SHADOW["checks"] % SHADOW_REPORT == 1:
                report()

        return output

    module.FlashAttentionImpl.forward = patched_forward
