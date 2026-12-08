"""Fused QKV split + RMSNorm (Q/K/V) + NeoX RoPE + direct paged KV-cache scatter for Gemma 4 26B-A4B.

Eliminates both intermediate k_out/v_out allocations/writes/reads and the separate
reshape_and_cache_kernel_flash launch (30 launches/step) by scattering normalized+rotated K and
normalized V directly from registers into vLLM's contiguous paged KV cache
[num_blocks, H_kv, block_size, 2*D] (bf16).

Handles:
- Sliding layers (H_q=8, H_kv=4, D=256, k_eq_v=False)
- Global layers (H_q=8, H_kv=1, D=512, k_eq_v=True, compact [M, (H_q+H_kv)*D] or full [M, (H_q+2*H_kv)*D])
- Padded CUDA-graph batches where slot_mapping[m] < 0 (PAD_SLOT_ID = -1) or m >= slot_mapping.shape[0]
- int64 KV-cache pointer arithmetic safe for >4 GB caches.

vLLM 0.32.0 zero-graph-break integration pattern (verified against vllm.model_executor.layers.attention.attention):
  When Gemma4Attention.forward runs halo::gemma4_qkv_norm_rope_cache (which reads kv_cache and
  attn_metadata.slot_mapping from get_attention_context(layer_name)) and then calls
  self.attn(q, None, None), Attention.forward sees `key is None and value is None` and
  automatically skips torch.ops.vllm.unified_kv_cache_update (reshape_and_cache_flash) while
  preserving execution order via the direct `q` data dependency into unified_attention_with_output.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _to_bf16_f32(v):
    return v.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _gemma4_qkv_norm_rope_cache_kernel(
    qkv_ptr,
    q_w_ptr,
    k_w_ptr,
    pos_ptr,
    cos_sin_ptr,
    q_out_ptr,
    kv_cache_ptr,
    slot_mapping_ptr,
    k_out_ptr,
    v_out_ptr,
    num_slots,
    stride_qkv_m,
    stride_cs_p,
    stride_qm,
    stride_kv_b,
    stride_kv_h,
    stride_kv_t,
    stride_km,
    stride_vm,
    eps,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    K_EQ_V_FUSED: tl.constexpr,
    WRITE_KV_CACHE: tl.constexpr,
    WRITE_KV_TENSORS: tl.constexpr,
    RNE_BEFORE_ROPE: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    offs = tl.arange(0, HALF)

    if h < NUM_Q_HEADS:
        qkv_base = qkv_ptr + m * stride_qkv_m + h.to(tl.int64) * HEAD_DIM
        x1 = tl.load(qkv_base + offs).to(tl.float32)
        x2 = tl.load(qkv_base + HALF + offs).to(tl.float32)
        sum_sq = tl.sum(x1 * x1 + x2 * x2, axis=0)
        inv_rms = tl.math.rsqrt(sum_sq * (1.0 / HEAD_DIM) + eps)

        w1 = tl.load(q_w_ptr + offs, eviction_policy="evict_last").to(tl.float32)
        w2 = tl.load(q_w_ptr + HALF + offs, eviction_policy="evict_last").to(tl.float32)
        pos = tl.load(pos_ptr + m).to(tl.int64)
        cs_base = cos_sin_ptr + pos * stride_cs_p
        cos = tl.load(cs_base + offs, eviction_policy="evict_last").to(tl.float32)
        sin = tl.load(cs_base + HALF + offs, eviction_policy="evict_last").to(tl.float32)

        y1 = x1 * inv_rms * w1
        y2 = x2 * inv_rms * w2
        if RNE_BEFORE_ROPE:
            y1 = _to_bf16_f32(y1)
            y2 = _to_bf16_f32(y2)
        o1 = (y1 * cos - y2 * sin).to(tl.bfloat16)
        o2 = (y2 * cos + y1 * sin).to(tl.bfloat16)

        out_base = q_out_ptr + m * stride_qm + h.to(tl.int64) * HEAD_DIM
        tl.store(out_base + offs, o1)
        tl.store(out_base + HALF + offs, o2)
        return

    slot = tl.full((), -1, tl.int64)
    if WRITE_KV_CACHE:
        if m < num_slots:
            slot = tl.load(slot_mapping_ptr + m).to(tl.int64)
        if not WRITE_KV_TENSORS:
            if slot < 0:
                return

    qkv_base = qkv_ptr + m * stride_qkv_m + h.to(tl.int64) * HEAD_DIM
    x1 = tl.load(qkv_base + offs).to(tl.float32)
    x2 = tl.load(qkv_base + HALF + offs).to(tl.float32)
    sum_sq = tl.sum(x1 * x1 + x2 * x2, axis=0)
    inv_rms = tl.math.rsqrt(sum_sq * (1.0 / HEAD_DIM) + eps)

    if h < NUM_Q_HEADS + NUM_KV_HEADS:
        kh = (h - NUM_Q_HEADS).to(tl.int64)
        w1 = tl.load(k_w_ptr + offs, eviction_policy="evict_last").to(tl.float32)
        w2 = tl.load(k_w_ptr + HALF + offs, eviction_policy="evict_last").to(tl.float32)
        pos = tl.load(pos_ptr + m).to(tl.int64)
        cs_base = cos_sin_ptr + pos * stride_cs_p
        cos = tl.load(cs_base + offs, eviction_policy="evict_last").to(tl.float32)
        sin = tl.load(cs_base + HALF + offs, eviction_policy="evict_last").to(tl.float32)

        y1 = x1 * inv_rms * w1
        y2 = x2 * inv_rms * w2
        if RNE_BEFORE_ROPE:
            y1 = _to_bf16_f32(y1)
            y2 = _to_bf16_f32(y2)
        o1 = (y1 * cos - y2 * sin).to(tl.bfloat16)
        o2 = (y2 * cos + y1 * sin).to(tl.bfloat16)

        if WRITE_KV_CACHE:
            if slot >= 0:
                block_idx = slot // BLOCK_SIZE
                block_off = slot - block_idx * BLOCK_SIZE
                kv_base = (
                    kv_cache_ptr
                    + block_idx * stride_kv_b.to(tl.int64)
                    + kh * stride_kv_h.to(tl.int64)
                    + block_off * stride_kv_t.to(tl.int64)
                )
                tl.store(kv_base + offs, o1)
                tl.store(kv_base + HALF + offs, o2)
                if K_EQ_V_FUSED:
                    v1 = (x1 * inv_rms).to(tl.bfloat16)
                    v2 = (x2 * inv_rms).to(tl.bfloat16)
                    tl.store(kv_base + HEAD_DIM + offs, v1)
                    tl.store(kv_base + HEAD_DIM + HALF + offs, v2)

        if WRITE_KV_TENSORS:
            k_base = k_out_ptr + m * stride_km + kh * HEAD_DIM
            tl.store(k_base + offs, o1)
            tl.store(k_base + HALF + offs, o2)
            if K_EQ_V_FUSED:
                v1 = (x1 * inv_rms).to(tl.bfloat16)
                v2 = (x2 * inv_rms).to(tl.bfloat16)
                v_base = v_out_ptr + m * stride_vm + kh * HEAD_DIM
                tl.store(v_base + offs, v1)
                tl.store(v_base + HALF + offs, v2)
    else:
        vh = (h - NUM_Q_HEADS - NUM_KV_HEADS).to(tl.int64)
        v1 = (x1 * inv_rms).to(tl.bfloat16)
        v2 = (x2 * inv_rms).to(tl.bfloat16)
        if WRITE_KV_CACHE:
            if slot >= 0:
                block_idx = slot // BLOCK_SIZE
                block_off = slot - block_idx * BLOCK_SIZE
                kv_base = (
                    kv_cache_ptr
                    + block_idx * stride_kv_b.to(tl.int64)
                    + vh * stride_kv_h.to(tl.int64)
                    + block_off * stride_kv_t.to(tl.int64)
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
    """Run fused QKV norm + NeoX RoPE, optionally scattering K/V directly into paged kv_cache.

    When kv_cache and slot_mapping are provided and write_kv_tensors=False, returns q_out only
    (zero k_out/v_out allocations or global writes). Otherwise returns (q_out, k_out, v_out).
    """
    M = qkv.shape[0]
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    compact_k_eq_v = qkv.shape[-1] == q_size + kv_size
    fuse_kv = bool(k_eq_v) or compact_k_eq_v
    assert qkv.shape[-1] in (q_size + 2 * kv_size, q_size + kv_size)
    assert head_dim in (64, 128, 256, 512)
    assert cos_sin_cache.shape[-1] == head_dim

    write_cache = kv_cache is not None and slot_mapping is not None
    write_tensors = bool(write_kv_tensors) or not write_cache

    if q_out is None:
        q_out = torch.empty((M, q_size), dtype=qkv.dtype, device=qkv.device)
    else:
        assert q_out.shape == (M, q_size) and q_out.dtype == qkv.dtype and q_out.stride(1) == 1

    if write_cache:
        assert kv_cache.ndim == 4 and kv_cache.dtype == qkv.dtype and kv_cache.stride(3) == 1
        assert kv_cache.shape[1] == num_kv_heads and kv_cache.shape[3] == 2 * head_dim
        block_size = kv_cache.shape[2]
        num_slots = slot_mapping.shape[0]
        kv_arg = kv_cache
        slot_arg = slot_mapping
        s_kv_b, s_kv_h, s_kv_t = kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2)
    else:
        block_size = 16
        num_slots = 0
        kv_arg = q_out
        slot_arg = positions
        s_kv_b, s_kv_h, s_kv_t = 0, 0, 0

    if write_tensors:
        k_out = torch.empty((M, kv_size), dtype=qkv.dtype, device=qkv.device)
        v_out = torch.empty((M, kv_size), dtype=qkv.dtype, device=qkv.device)
        k_arg, v_arg = k_out, v_out
        s_km, s_vm = k_out.stride(0), v_out.stride(0)
    else:
        k_out, v_out = None, None
        k_arg, v_arg = q_out, q_out
        s_km, s_vm = 0, 0

    h_grid = num_heads + (num_kv_heads if fuse_kv else 2 * num_kv_heads)
    if num_warps is None:
        num_warps = 2 if head_dim <= 256 else 4

    _gemma4_qkv_norm_rope_cache_kernel[(M, h_grid)](
        qkv,
        q_norm_weight,
        k_norm_weight,
        positions,
        cos_sin_cache,
        q_out,
        kv_arg,
        slot_arg,
        k_arg,
        v_arg,
        num_slots,
        qkv.stride(0),
        cos_sin_cache.stride(0),
        q_out.stride(0),
        s_kv_b,
        s_kv_h,
        s_kv_t,
        s_km,
        s_vm,
        eps,
        NUM_Q_HEADS=num_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        HALF=head_dim // 2,
        BLOCK_SIZE=block_size,
        K_EQ_V_FUSED=fuse_kv,
        WRITE_KV_CACHE=write_cache,
        WRITE_KV_TENSORS=write_tensors,
        RNE_BEFORE_ROPE=rne_before_rope,
        num_warps=num_warps,
    )
    if write_tensors:
        return q_out, k_out, v_out
    return q_out


@torch.library.custom_op("halo::gemma4_qkv_norm_rope_cache", mutates_args=())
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
    """Zero-graph-break custom op that computes q and scatters k/v directly into vLLM's paged KV cache.

    Caller follows immediately with `self.attn(q, None, None)` so Attention.forward skips
    `unified_kv_cache_update` (reshape_and_cache_flash) automatically.
    """
    from vllm.model_executor.layers.attention.attention import get_attention_context  # noqa: PLC0415

    attn_metadata, attn_layer, kv_cache, _ = get_attention_context(layer_name)
    if (
        attn_metadata is not None
        and getattr(attn_metadata, "slot_mapping", None) is not None
        and kv_cache is not None
        and kv_cache.ndim == 4
        and kv_cache.dtype == qkv.dtype
        and kv_cache.stride(3) == 1
        and kv_cache.shape[1] == num_kv_heads
        and kv_cache.shape[3] == 2 * head_dim
        and getattr(attn_layer.impl, "kv_cache_dtype", "auto") in ("auto", "bfloat16")
    ):
        return gemma4_decode_qkv_norm_rope_cache(
            qkv,
            q_norm_weight,
            k_norm_weight,
            positions,
            cos_sin_cache,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            kv_cache=kv_cache,
            slot_mapping=attn_metadata.slot_mapping,
            eps=eps,
            k_eq_v=k_eq_v,
        )
    # Fallback (dummy profiling run where attn_metadata is None, or non-bf16/non-standard kv_cache layout).
    q_out, k_out, v_out = gemma4_decode_qkv_norm_rope_cache(
        qkv,
        q_norm_weight,
        k_norm_weight,
        positions,
        cos_sin_cache,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        eps=eps,
        k_eq_v=k_eq_v,
        write_kv_tensors=True,
    )
    if attn_metadata is not None and kv_cache is not None and getattr(attn_metadata, "slot_mapping", None) is not None:
        attn_layer.impl.do_kv_cache_update(
            attn_layer,
            k_out.view(-1, num_kv_heads, head_dim),
            v_out.view(-1, num_kv_heads, head_dim),
            kv_cache,
            attn_metadata.slot_mapping,
        )
    return q_out


@op_gemma4_qkv_norm_rope_cache.register_fake
def _(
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
    return qkv.new_empty((qkv.shape[0], num_heads * head_dim))
