"""FA4 SM90 D=256 decode tile override of halo_start_patches (1 MMA warpgroup tile=(64,64), bit-exact)."""

from __future__ import annotations

import functools

import halo_start_patches
import torch

STATE: dict = {"overrides": 0}


def apply(module) -> None:
    stock_fwd = module._flash_attn_fwd
    is_sm90 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9

    @functools.wraps(stock_fwd)
    def patched_flash_attn_fwd(q, k, v, *args, **kwargs):
        if (
            is_sm90
            and not args
            and q is not None
            and v is not None
            and len(q.shape) >= 2
            and q.shape[-1] == 256
            and v.shape[-1] == 256
            and kwargs.get("max_seqlen_q") == 1
            and kwargs.get("cu_seqlens_q") is not None
            and kwargs.get("tile_mn") is None
            and kwargs.get("num_threads", 384) == 384
            and not kwargs.get("fp8_kv_dequant", False)
            and kwargs.get("block_sparse_tensors") is None
        ):
            kwargs["tile_mn"], kwargs["num_threads"], kwargs["intra_wg_overlap"] = (64, 64), 256, False
            STATE["overrides"] += 1
            if STATE["overrides"] == 1:
                halo_start_patches.say("fa4_tile_64x64 in use (SM90 D=256 decode tile=(64,64), threads=256)")
        return stock_fwd(q, k, v, *args, **kwargs)

    # Preserve _flash_attn_fwd.compile_cache (referenced by global name inside stock_fwd) and any other attributes.
    patched_flash_attn_fwd.__dict__.update(stock_fwd.__dict__)
    module._flash_attn_fwd = patched_flash_attn_fwd
