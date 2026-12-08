"""Decode attention patch of halo_start_patches: accelerates Gemma 4 TP=2 decode attention in
FlashAttentionImpl.forward using native Hopper SM90a CUDA C++ kernels (`gemma4_decode_attn.py`):
- Global D=512 (H_q=8, H_kv=1): 2D-TMA WS K==V w_k-absorb + inline WB + 1-wave adaptive PDL combine.
- Sliding D=256 (H_q=8, H_kv=4, window=1024): unified NHD/HND 2D-TMA WS across ALL M=1..64.
Falls back cleanly to stock FlashAttentionImpl.forward (FA4 tile=(64,64)) if CUDA ext is unavailable.
"""

from __future__ import annotations

import gemma4_decode_attn as gda
import halo_start_patches
import torch
from _common import Shadow

MAX_ROWS = 64
STATE: dict = {"fused": 0, "global": 0, "global_keqv": 0, "sliding": 0, "sliding_tma": 0, "stock": 0}
_SHADOW = Shadow(
    "attn",
    STATE,
    tol=2e-2,
    first=300,
    every=20,
    report_every=100,
    extra_fn=lambda: (
        f" (g={STATE['global']},g_keqv={STATE['global_keqv']},s={STATE['sliding']},"
        f"s_tma={STATE['sliding_tma']},cuda_ext={gda.get_cuda_ext(allow_compile=False) is not None})"
    ),
)
SHADOW = _SHADOW.data
report = _SHADOW.report
_WORKSPACES: dict[int, gda.DecodeAttnWorkspace] = {}
K_NORM_BY_LAYER_NAME: dict[str, torch.nn.Module] = {}


def warmup(device: torch.device | None = None) -> None:
    """Eagerly compile SM90 CUDA extensions (calling warmup_smem) and allocate workspace before CG capture."""
    if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return
    dev = device if device is not None else torch.device("cuda")
    ws = _get_workspace(dev)
    cuda_ok = gda.warmup_cuda_ext()
    chosen = halo_start_patches.chosen()
    p9lm_ok = False
    if "vocab_tp" in chosen:
        import p9lm_head
        import p9v_tp_fused

        p9lm_ok = p9lm_head.warmup_cuda_ext()
        p9v_tp_fused.warmup_tp_phase2(dev)
    if "gemm" in chosen:
        import p9g_hopper

        for m_w, k_w in ((1, 256), (1, 384), (32, 384), (32, 4096), (48, 384), (64, 384)):
            p9g_hopper.run(
                {
                    "x": torch.zeros((m_w, k_w), dtype=torch.bfloat16, device=dev),
                    "w": torch.zeros((64, k_w), dtype=torch.bfloat16, device=dev),
                },
                **p9g_hopper.CONFIGS[0],
            )
    if ws is not None:
        halo_start_patches.say(f"attn warmup done (dev={dev}, cuda_ext={cuda_ok}, p9lm_ws={p9lm_ok})")


def _get_workspace(device: torch.device) -> gda.DecodeAttnWorkspace | None:
    idx = device.index or 0
    if (ws := _WORKSPACES.get(idx)) is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        gda.warmup_cuda_ext()
        ws = _WORKSPACES[idx] = gda.DecodeAttnWorkspace(device, max_m=MAX_ROWS, max_hq=8, max_splits=32, max_d=512)
    return ws


def apply(module) -> None:
    stock_forward = module.FlashAttentionImpl.forward
    decoder_type = module.AttentionType.DECODER

    def patched_forward(
        self, layer, query, key, value, kv_cache, attn_metadata,
        output=None, output_scale=None, output_block_scale=None,
    ) -> torch.Tensor:  # fmt: skip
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
            and kv_cache.ndim == 4
            and gda._can_use_sliding_tma(kv_cache)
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
        if ws is None or gda.get_cuda_ext(allow_compile=False) is None:
            STATE["stock"] += 1
            return stock_forward(
                self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale
            )

        q_act, out_act = query[:m], output[:m]
        if is_global:
            kn_ref = getattr(layer, "_halo_k_norm_mod_ref", None) or getattr(self, "_halo_k_norm_mod_ref", None)
            kn_mod = kn_ref[0] if kn_ref is not None else K_NORM_BY_LAYER_NAME.get(getattr(layer, "layer_name", ""))
            k_norm_w = kn_mod.weight if kn_mod is not None else None
            gda.launch_wb_global_d512(
                q_act, kv_cache, attn_metadata.block_table, attn_metadata.seq_lens, out_act, ws,
                scale=self.scale, k_norm_weight=k_norm_w,
            )  # fmt: skip
            STATE["global"] += 1
            if k_norm_w is not None:
                STATE["global_keqv"] += 1
            elif STATE["global"] == 1:
                halo_start_patches.say(
                    f"attn global keqv miss: layer={type(layer).__name__} ln={getattr(layer, 'layer_name', None)!r} "
                    f"registered={len(K_NORM_BY_LAYER_NAME)}"
                )
        else:
            sl_be = gda.launch_sliding_d256(
                q_act, kv_cache, attn_metadata.block_table, attn_metadata.seq_lens, out_act, ws,
                scale=self.scale, window_size=self.sliding_window[0] + 1,
            )  # fmt: skip
            STATE["sliding"] += 1
            if sl_be == "tma_ws":
                STATE["sliding_tma"] += 1

        STATE["fused"] += 1
        if STATE["fused"] == 1:
            halo_start_patches.say(
                f"attn fused path in use (first call: {m} rows, D={self.head_size}, "
                f"bs={kv_cache.shape[2]}, s_tma={STATE['sliding_tma']}, keqv={STATE['global_keqv'] > 0}, cuda_ext=True)"
            )

        if _SHADOW.should_check(STATE["fused"], capturing=torch.cuda.is_current_stream_capturing()):
            ref_out = torch.empty_like(output)
            stock_forward(
                self, layer, query, key, value, kv_cache, attn_metadata, ref_out, output_scale, output_block_scale
            )
            _SHADOW.record_rel_l2(m, out_act, ref_out[:m])

        return output

    module.FlashAttentionImpl.forward = patched_forward
