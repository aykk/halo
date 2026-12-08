"""Fused QKV split + RMSNorm (Q/K/V) + NeoX RoPE + direct paged KV-cache scatter for Gemma 4 26B-A4B."""

from __future__ import annotations

import gemma4_decode_attn as _gda
import torch
from _common import custom_op, tma_2d_aligned


def _qkv_fallback(
    qkv: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor, pos: torch.Tensor, cs: torch.Tensor,
    nq: int, nkv: int, hd: int, kv_cache: torch.Tensor | None, sm: torch.Tensor | None,
    eps: float, fuse_kv: bool, w_cache: bool, w_tens: bool, rne_pre: bool, q_out: torch.Tensor,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    m, half = qkv.shape[0], hd // 2
    x = qkv.reshape(m, -1, hd).float()
    xn = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
    w = torch.cat([qw.view(1, 1, hd).expand(1, nq, hd), kw.view(1, 1, hd).expand(1, nkv, hd)], dim=1).float()
    qk = xn[:, : nq + nkv] * w
    if rne_pre:
        qk = qk.to(torch.bfloat16).float()
    cs_p = cs[pos.long()].float()
    cos, sin = cs_p[:, None, :half], cs_p[:, None, half:]
    y1, y2 = qk[..., :half], qk[..., half:]
    rot = torch.cat([y1 * cos - y2 * sin, y2 * cos + y1 * sin], dim=-1).to(qkv.dtype)
    q_out.copy_(rot[:, :nq].reshape(m, -1))
    k_rot = rot[:, nq:]
    v_norm = (xn[:, nq : nq + nkv] if fuse_kv else xn[:, nq + nkv :]).to(qkv.dtype)
    if w_cache and kv_cache is not None and sm is not None:
        ns = min(m, sm.shape[0])
        if bool((valid := sm[:ns] >= 0).any()):
            vs, bs = sm[:ns][valid].long(), kv_cache.shape[2]
            kv_cache[vs // bs, :, vs % bs, :hd] = k_rot[:ns][valid]
            kv_cache[vs // bs, :, vs % bs, hd:] = v_norm[:ns][valid]
    return (q_out, k_rot.reshape(m, -1).contiguous(), v_norm.reshape(m, -1).contiguous()) if w_tens else q_out


def gemma4_decode_qkv_norm_rope_cache(
    qkv: torch.Tensor, q_norm_weight: torch.Tensor, k_norm_weight: torch.Tensor, positions: torch.Tensor,
    cos_sin_cache: torch.Tensor, num_heads: int, num_kv_heads: int, head_dim: int,
    kv_cache: torch.Tensor | None = None, slot_mapping: torch.Tensor | None = None, eps: float = 1e-6,
    k_eq_v: bool = False, write_kv_tensors: bool = False, rne_before_rope: bool = False,
    num_warps: int | None = None, q_out: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    """Run fused QKV norm + NeoX RoPE, optionally scattering K/V directly into paged kv_cache."""
    del num_warps
    m, q_size, kv_size = qkv.shape[0], num_heads * head_dim, num_kv_heads * head_dim
    fuse_kv = bool(k_eq_v) or (qkv.shape[-1] == q_size + kv_size)
    assert qkv.shape[-1] in (q_size + 2 * kv_size, q_size + kv_size) and head_dim in (64, 128, 256, 512)
    assert cos_sin_cache.shape[-1] == head_dim

    write_cache = kv_cache is not None and slot_mapping is not None
    write_tensors = bool(write_kv_tensors) or not write_cache
    q_out = torch.empty((m, q_size), dtype=qkv.dtype, device=qkv.device) if q_out is None else q_out

    if write_cache:
        assert kv_cache.ndim == 4 and kv_cache.dtype == qkv.dtype and kv_cache.stride(3) == 1
        assert kv_cache.shape[1] == num_kv_heads and kv_cache.shape[3] == 2 * head_dim
        block_size, num_slots, kv_arg, slot_arg = kv_cache.shape[2], slot_mapping.shape[0], kv_cache, slot_mapping
        s_kv_b, s_kv_h, s_kv_t = kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2)
    else:
        block_size, num_slots, kv_arg, slot_arg, s_kv_b, s_kv_h, s_kv_t = 16, 0, q_out, positions, 0, 0, 0

    if write_tensors:
        k_out = torch.empty((m, kv_size), dtype=qkv.dtype, device=qkv.device)
        v_out = torch.empty((m, kv_size), dtype=qkv.dtype, device=qkv.device)
        k_arg, v_arg, s_km, s_vm = k_out, v_out, k_out.stride(0), v_out.stride(0)
    else:
        k_out = v_out = None
        k_arg, v_arg, s_km, s_vm = q_out, q_out, 0, 0

    if (
        head_dim in (256, 512) and tma_2d_aligned(qkv) and tma_2d_aligned(q_out) and tma_2d_aligned(cos_sin_cache)
        and q_norm_weight.is_cuda and k_norm_weight.is_cuda
        and q_norm_weight.dtype == k_norm_weight.dtype == torch.bfloat16
        and q_norm_weight.is_contiguous() and k_norm_weight.is_contiguous()
        and (q_norm_weight.data_ptr() | k_norm_weight.data_ptr()) % 16 == 0
        and positions.is_contiguous() and positions.dtype in (torch.int32, torch.int64)
        and (not write_cache or (block_size in (16, 32, 64, 128) and kv_arg.data_ptr() % 16 == 0 and (s_kv_b | s_kv_h | s_kv_t) % 8 == 0 and slot_arg.is_contiguous() and slot_arg.dtype in (torch.int32, torch.int64)))
        and (not write_tensors or ((k_arg.data_ptr() | v_arg.data_ptr()) % 16 == 0 and (s_km | s_vm) % 8 == 0))
        and (ext := _gda.get_cuda_ext(allow_compile=not torch.cuda.is_current_stream_capturing())) is not None
    ):  # fmt: skip
        ext.launch_qkv_norm_rope_cache(
            qkv, q_norm_weight, k_norm_weight, positions, cos_sin_cache, q_out, kv_arg, slot_arg, k_arg, v_arg,
            int(num_slots), int(s_kv_b), int(s_kv_h), int(s_kv_t), int(s_km), int(s_vm),
            int(num_heads), int(num_kv_heads), int(head_dim), int(block_size), float(eps),
            bool(fuse_kv), bool(write_cache), bool(write_tensors), bool(rne_before_rope),
        )  # fmt: skip
        return (q_out, k_out, v_out) if write_tensors else q_out

    return _qkv_fallback(
        qkv, q_norm_weight, k_norm_weight, positions, cos_sin_cache, num_heads, num_kv_heads, head_dim,
        kv_cache, slot_mapping, eps, fuse_kv, write_cache, write_tensors, rne_before_rope, q_out,
    )  # fmt: skip


@custom_op("halo::gemma4_qkv_norm_rope_cache", lambda qkv, _qw, _kw, _p, _cs, nh, _nkv, hd, *_: qkv.new_empty((qkv.shape[0], nh * hd)))  # fmt: skip
def op_gemma4_qkv_norm_rope_cache(
    qkv: torch.Tensor, q_norm_weight: torch.Tensor, k_norm_weight: torch.Tensor, positions: torch.Tensor,
    cos_sin_cache: torch.Tensor, num_heads: int, num_kv_heads: int, head_dim: int,
    eps: float, k_eq_v: bool, layer_name: str,
) -> torch.Tensor:  # fmt: skip
    """Zero-graph-break custom op computing q and scattering k/v directly into vLLM's paged KV cache."""
    from vllm.model_executor.layers.attention.attention import get_attention_context  # noqa: PLC0415

    attn_meta, attn_layer, kv_cache, _ = get_attention_context(layer_name)
    sm = getattr(attn_meta, "slot_mapping", None) if attn_meta is not None else None
    if (
        sm is not None and kv_cache is not None and kv_cache.ndim == 4 and kv_cache.dtype == qkv.dtype
        and kv_cache.stride(3) == 1 and kv_cache.shape[1] == num_kv_heads and kv_cache.shape[3] == 2 * head_dim
        and getattr(attn_layer.impl, "kv_cache_dtype", "auto") in ("auto", "bfloat16")
    ):  # fmt: skip
        return gemma4_decode_qkv_norm_rope_cache(
            qkv, q_norm_weight, k_norm_weight, positions, cos_sin_cache,
            num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
            kv_cache=kv_cache, slot_mapping=sm, eps=eps, k_eq_v=k_eq_v,
        )  # fmt: skip
    q_out, k_out, v_out = gemma4_decode_qkv_norm_rope_cache(
        qkv, q_norm_weight, k_norm_weight, positions, cos_sin_cache,
        num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
        eps=eps, k_eq_v=k_eq_v, write_kv_tensors=True,
    )  # fmt: skip
    if sm is not None and kv_cache is not None:
        attn_layer.impl.do_kv_cache_update(
            attn_layer, k_out.view(-1, num_kv_heads, head_dim), v_out.view(-1, num_kv_heads, head_dim), kv_cache, sm
        )
    return q_out
