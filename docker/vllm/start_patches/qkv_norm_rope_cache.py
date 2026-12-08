"""Fused QKV split + RMSNorm (Q/K/V) + NeoX RoPE + direct paged KV-cache scatter for Gemma 4 26B-A4B.

Scatters normalized+rotated K and normalized V directly from registers into vLLM's contiguous paged KV cache
[num_blocks, H_kv, block_size, 2*D] (bf16), eliminating k_out/v_out allocations and reshape_and_cache launches.
"""

from __future__ import annotations

import gemma4_decode_attn as _gda
import torch
import triton
import triton.language as tl
from _common import custom_op, to_bf16_f32


@triton.jit
def _gemma4_qkv_norm_rope_cache_kernel(
    qkv_ptr, q_w_ptr, k_w_ptr, pos_ptr, cos_sin_ptr, q_out_ptr, kv_cache_ptr, slot_mapping_ptr, k_out_ptr, v_out_ptr,
    num_slots, stride_qkv_m, stride_cs_p, stride_qm, stride_kv_b, stride_kv_h, stride_kv_t, stride_km, stride_vm, eps,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, HALF: tl.constexpr,
    BLOCK_SIZE: tl.constexpr, K_EQ_V_FUSED: tl.constexpr, WRITE_KV_CACHE: tl.constexpr,
    WRITE_KV_TENSORS: tl.constexpr, RNE_BEFORE_ROPE: tl.constexpr,
):  # fmt: skip
    m = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    offs = tl.arange(0, HALF)
    is_q = h < NUM_Q_HEADS

    slot = tl.full((), -1, tl.int64)
    if not is_q and WRITE_KV_CACHE:
        if m < num_slots:
            slot = tl.load(slot_mapping_ptr + m).to(tl.int64)
        if not WRITE_KV_TENSORS and slot < 0:
            return

    qkv_base = qkv_ptr + m * stride_qkv_m + h.to(tl.int64) * HEAD_DIM
    x1 = tl.load(qkv_base + offs).to(tl.float32)
    x2 = tl.load(qkv_base + HALF + offs).to(tl.float32)
    inv_rms = tl.math.rsqrt(tl.sum(x1 * x1 + x2 * x2, axis=0) * (1.0 / HEAD_DIM) + eps)

    if h < NUM_Q_HEADS + NUM_KV_HEADS:
        if is_q:
            w1 = tl.load(q_w_ptr + offs, eviction_policy="evict_last").to(tl.float32)
            w2 = tl.load(q_w_ptr + HALF + offs, eviction_policy="evict_last").to(tl.float32)
        else:
            w1 = tl.load(k_w_ptr + offs, eviction_policy="evict_last").to(tl.float32)
            w2 = tl.load(k_w_ptr + HALF + offs, eviction_policy="evict_last").to(tl.float32)
        cs_base = cos_sin_ptr + tl.load(pos_ptr + m).to(tl.int64) * stride_cs_p
        cos = tl.load(cs_base + offs, eviction_policy="evict_last").to(tl.float32)
        sin = tl.load(cs_base + HALF + offs, eviction_policy="evict_last").to(tl.float32)
        y1, y2 = x1 * inv_rms * w1, x2 * inv_rms * w2
        if RNE_BEFORE_ROPE:
            y1, y2 = to_bf16_f32(y1), to_bf16_f32(y2)
        o1, o2 = (y1 * cos - y2 * sin).to(tl.bfloat16), (y2 * cos + y1 * sin).to(tl.bfloat16)

        if is_q:
            out_base = q_out_ptr + m * stride_qm + h.to(tl.int64) * HEAD_DIM
            tl.store(out_base + offs, o1)
            tl.store(out_base + HALF + offs, o2)
            return

        kh = (h - NUM_Q_HEADS).to(tl.int64)
        if WRITE_KV_CACHE and slot >= 0:
            bidx = slot // BLOCK_SIZE
            kv_base = (
                kv_cache_ptr
                + bidx * stride_kv_b.to(tl.int64)
                + kh * stride_kv_h.to(tl.int64)
                + (slot - bidx * BLOCK_SIZE) * stride_kv_t.to(tl.int64)
            )
            tl.store(kv_base + offs, o1)
            tl.store(kv_base + HALF + offs, o2)
            if K_EQ_V_FUSED:
                tl.store(kv_base + HEAD_DIM + offs, (x1 * inv_rms).to(tl.bfloat16))
                tl.store(kv_base + HEAD_DIM + HALF + offs, (x2 * inv_rms).to(tl.bfloat16))
        if WRITE_KV_TENSORS:
            k_base = k_out_ptr + m * stride_km + kh * HEAD_DIM
            tl.store(k_base + offs, o1)
            tl.store(k_base + HALF + offs, o2)
            if K_EQ_V_FUSED:
                v_base = v_out_ptr + m * stride_vm + kh * HEAD_DIM
                tl.store(v_base + offs, (x1 * inv_rms).to(tl.bfloat16))
                tl.store(v_base + HALF + offs, (x2 * inv_rms).to(tl.bfloat16))
    else:
        vh = (h - NUM_Q_HEADS - NUM_KV_HEADS).to(tl.int64)
        v1, v2 = (x1 * inv_rms).to(tl.bfloat16), (x2 * inv_rms).to(tl.bfloat16)
        if WRITE_KV_CACHE and slot >= 0:
            bidx = slot // BLOCK_SIZE
            kv_base = (
                kv_cache_ptr
                + bidx * stride_kv_b.to(tl.int64)
                + vh * stride_kv_h.to(tl.int64)
                + (slot - bidx * BLOCK_SIZE) * stride_kv_t.to(tl.int64)
                + HEAD_DIM
            )
            tl.store(kv_base + offs, v1)
            tl.store(kv_base + HALF + offs, v2)
        if WRITE_KV_TENSORS:
            v_base = v_out_ptr + m * stride_vm + vh * HEAD_DIM
            tl.store(v_base + offs, v1)
            tl.store(v_base + HALF + offs, v2)


def gemma4_decode_qkv_norm_rope_cache(
    qkv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_cache: torch.Tensor | None = None,
    slot_mapping: torch.Tensor | None = None,
    eps: float = 1e-6,
    k_eq_v: bool = False,
    write_kv_tensors: bool = False,
    rne_before_rope: bool = False,
    num_warps: int | None = None,
    q_out: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused QKV norm + NeoX RoPE, optionally scattering K/V directly into paged kv_cache."""
    m = qkv.shape[0]
    q_size, kv_size = num_heads * head_dim, num_kv_heads * head_dim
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
        k_arg = v_arg = q_out
        s_km = s_vm = 0

    if (
        head_dim in (256, 512)
        and qkv.dtype == torch.bfloat16
        and qkv.is_cuda
        and qkv.stride(1) == 1
        and qkv.data_ptr() % 16 == 0
        and qkv.stride(0) % 8 == 0
        and q_out.dtype == torch.bfloat16
        and q_out.stride(1) == 1
        and q_out.data_ptr() % 16 == 0
        and q_out.stride(0) % 8 == 0
        and q_norm_weight.dtype == torch.bfloat16
        and k_norm_weight.dtype == torch.bfloat16
        and cos_sin_cache.dtype == torch.bfloat16
        and q_norm_weight.is_contiguous()
        and k_norm_weight.is_contiguous()
        and cos_sin_cache.stride(1) == 1
        and cos_sin_cache.stride(0) % 8 == 0
        and q_norm_weight.data_ptr() % 16 == 0
        and k_norm_weight.data_ptr() % 16 == 0
        and cos_sin_cache.data_ptr() % 16 == 0
        and positions.is_contiguous()
        and positions.dtype in (torch.int32, torch.int64)
        and (
            not write_cache
            or (
                block_size in (16, 32, 64, 128)
                and kv_arg.data_ptr() % 16 == 0
                and s_kv_b % 8 == 0
                and s_kv_h % 8 == 0
                and s_kv_t % 8 == 0
                and slot_arg.is_contiguous()
                and slot_arg.dtype in (torch.int32, torch.int64)
            )
        )
        and (
            not write_tensors
            or (k_arg.data_ptr() % 16 == 0 and v_arg.data_ptr() % 16 == 0 and s_km % 8 == 0 and s_vm % 8 == 0)
        )
        and (ext := _gda.get_cuda_ext(allow_compile=not torch.cuda.is_current_stream_capturing())) is not None
    ):
        ext.launch_qkv_norm_rope_cache(
            qkv, q_norm_weight, k_norm_weight, positions, cos_sin_cache,
            q_out, kv_arg, slot_arg, k_arg, v_arg,
            int(num_slots), int(s_kv_b), int(s_kv_h), int(s_kv_t), int(s_km), int(s_vm),
            int(num_heads), int(num_kv_heads), int(head_dim), int(block_size), float(eps),
            bool(fuse_kv), bool(write_cache), bool(write_tensors), bool(rne_before_rope),
        )  # fmt: skip
        return (q_out, k_out, v_out) if write_tensors else q_out

    h_grid = num_heads + (num_kv_heads if fuse_kv else 2 * num_kv_heads)
    _gemma4_qkv_norm_rope_cache_kernel[(m, h_grid)](
        qkv, q_norm_weight, k_norm_weight, positions, cos_sin_cache, q_out, kv_arg, slot_arg, k_arg, v_arg,
        num_slots, qkv.stride(0), cos_sin_cache.stride(0), q_out.stride(0),
        s_kv_b, s_kv_h, s_kv_t, s_km, s_vm, eps,
        NUM_Q_HEADS=num_heads, NUM_KV_HEADS=num_kv_heads, HEAD_DIM=head_dim, HALF=head_dim // 2,
        BLOCK_SIZE=block_size, K_EQ_V_FUSED=fuse_kv, WRITE_KV_CACHE=write_cache,
        WRITE_KV_TENSORS=write_tensors, RNE_BEFORE_ROPE=rne_before_rope,
        num_warps=(2 if head_dim <= 256 else 4) if num_warps is None else num_warps,
    )  # fmt: skip
    return (q_out, k_out, v_out) if write_tensors else q_out


@custom_op(
    "halo::gemma4_qkv_norm_rope_cache",
    lambda qkv, _qw, _kw, _pos, _cs, num_heads, _nkv, head_dim, _eps, _keqv, _ln: qkv.new_empty(
        (qkv.shape[0], num_heads * head_dim)
    ),
)
def op_gemma4_qkv_norm_rope_cache(
    qkv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    k_eq_v: bool,
    layer_name: str,
) -> torch.Tensor:
    """Zero-graph-break custom op computing q and scattering k/v directly into vLLM's paged KV cache."""
    from vllm.model_executor.layers.attention.attention import get_attention_context  # noqa: PLC0415

    attn_meta, attn_layer, kv_cache, _ = get_attention_context(layer_name)
    sm = getattr(attn_meta, "slot_mapping", None) if attn_meta is not None else None
    if (
        sm is not None
        and kv_cache is not None
        and kv_cache.ndim == 4
        and kv_cache.dtype == qkv.dtype
        and kv_cache.stride(3) == 1
        and kv_cache.shape[1] == num_kv_heads
        and kv_cache.shape[3] == 2 * head_dim
        and getattr(attn_layer.impl, "kv_cache_dtype", "auto") in ("auto", "bfloat16")
    ):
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
