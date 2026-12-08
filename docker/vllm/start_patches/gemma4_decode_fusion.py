"""Fused Hopper (SM90) Triton decode kernels for Gemma 4 26B-A4B (TP=2) — v2 optimized.

Exact bf16/fp32 math matching vLLM 0.32.0 stock Gemma4Attention, Gemma4DecoderLayer,
and Gemma4Router:
  (a) gemma4_decode_qkv_norm_rope: Q/K/V split + q_norm + k_norm + v_norm + RoPE
      (both sliding D=256 default RoPE and global D=512 proportional 0.25 RoPE;
      supports both standard [M, q+2*kv] and compact k_eq_v [M, q+kv]).
  (b) gemma4_decode_post_attn_quad_norm: post_attn_norm + residual add + pre_ff1 +
      pre_ff2 + router_norm_scale in one launch (single pow2 vector tile, native
      SM90 bf16 rounding, overlapped loads, evict_last on shared norm weights).
  (c) gemma4_decode_post_ffn_dual_norm_scale: post_ff1 + post_ff2 + add + post_ff +
      residual add + layer_scalar in one launch consuming a packed [2*M, H] single
      AllReduce buffer, with optional fused next-layer input_layernorm.
  (d) gemma4_decode_router_gemm_topk: 2-launch PDL split-K router projection
      (bf16->fp32) + fused reduce + Gemma4 softmax-over-all -> top-8 -> renorm ->
      per_expert_scale routing (supports both tl.sort and fast 8-iter tl.max top-k,
      plus BN=16/32/64 split-K configs and M=1..4 split-K GEMV fast path).
"""

from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl

_INTERPRETED = tl.constexpr(
    os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on")
)
_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(
    tl.extra.cuda, "gdc_launch_dependents"
)


@functools.lru_cache(maxsize=None)
def _pdl_ready(device_index: int) -> bool:
    if _INTERPRETED.value or not _HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _gdc_wait(PDL: tl.constexpr):
    if PDL:
        if not _INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _to_bf16_f32(v):
    """Hardware SM90 RNE bf16 round kept in fp32 (1 cvt.rn.bf16.f32 instruction)."""
    return v.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _mma(a, b, acc):
    if _INTERPRETED:
        return tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    return tl.dot(a, b, acc)


# =============================================================================
# (a) Fused QKV split + q_norm + k_norm + v_norm + NeoX RoPE (d=256 & d=512)
# =============================================================================
@triton.jit
def _gemma4_qkv_norm_rope_kernel(
    qkv_ptr,
    q_w_ptr,
    k_w_ptr,
    pos_ptr,
    cos_sin_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    stride_qkv_m,
    stride_cs_p,
    stride_qm,
    stride_km,
    stride_vm,
    eps,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
    K_EQ_V_FUSED: tl.constexpr,
    RNE_BEFORE_ROPE: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    offs = tl.arange(0, HALF)

    qkv_base = qkv_ptr + m * stride_qkv_m + h * HEAD_DIM
    x1 = tl.load(qkv_base + offs).to(tl.float32)
    x2 = tl.load(qkv_base + HALF + offs).to(tl.float32)

    sum_sq = tl.sum(x1 * x1 + x2 * x2, axis=0)
    inv_rms = tl.math.rsqrt(sum_sq * (1.0 / HEAD_DIM) + eps)

    if h < NUM_Q_HEADS:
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
        out_base = q_out_ptr + m * stride_qm + h * HEAD_DIM
        tl.store(out_base + offs, o1)
        tl.store(out_base + HALF + offs, o2)
    elif h < NUM_Q_HEADS + NUM_KV_HEADS:
        kh = h - NUM_Q_HEADS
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
        vh = h - NUM_Q_HEADS - NUM_KV_HEADS
        v1 = (x1 * inv_rms).to(tl.bfloat16)
        v2 = (x2 * inv_rms).to(tl.bfloat16)
        v_base = v_out_ptr + m * stride_vm + vh * HEAD_DIM
        tl.store(v_base + offs, v1)
        tl.store(v_base + HALF + offs, v2)


def gemma4_decode_qkv_norm_rope(
    qkv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float = 1e-6,
    k_eq_v: bool = False,
    rne_before_rope: bool = False,
    num_warps: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M = qkv.shape[0]
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    compact_k_eq_v = qkv.shape[-1] == q_size + kv_size
    fuse_kv = bool(k_eq_v) or compact_k_eq_v
    assert qkv.shape[-1] in (q_size + 2 * kv_size, q_size + kv_size)
    assert head_dim in (64, 128, 256, 512)
    assert cos_sin_cache.shape[-1] == head_dim

    q_out = torch.empty((M, q_size), dtype=qkv.dtype, device=qkv.device)
    k_out = torch.empty((M, kv_size), dtype=qkv.dtype, device=qkv.device)
    v_out = torch.empty((M, kv_size), dtype=qkv.dtype, device=qkv.device)

    h_grid = num_heads + (num_kv_heads if fuse_kv else 2 * num_kv_heads)
    if num_warps is None:
        num_warps = 2 if head_dim <= 256 else 4

    _gemma4_qkv_norm_rope_kernel[(M, h_grid)](
        qkv,
        q_norm_weight,
        k_norm_weight,
        positions,
        cos_sin_cache,
        q_out,
        k_out,
        v_out,
        qkv.stride(0),
        cos_sin_cache.stride(0),
        q_out.stride(0),
        k_out.stride(0),
        v_out.stride(0),
        eps,
        NUM_Q_HEADS=num_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        HALF=head_dim // 2,
        K_EQ_V_FUSED=fuse_kv,
        RNE_BEFORE_ROPE=rne_before_rope,
        num_warps=num_warps,
    )
    return q_out, k_out, v_out


# =============================================================================
# (b) Fused post_attn_layernorm + residual + pre_ff1 + pre_ff2 + router_norm
# =============================================================================
@triton.jit
def _gemma4_post_attn_quad_norm_kernel(
    res_ptr,
    attn_ptr,
    w_post_ptr,
    w_pre1_ptr,
    w_pre2_ptr,
    w_rscale_ptr,
    h_out_ptr,
    h_mlp_ptr,
    h_moe_ptr,
    h_router_ptr,
    stride_res_m,
    stride_attn_m,
    stride_h_m,
    stride_mlp_m,
    stride_moe_m,
    stride_rtr_m,
    root_f32,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    DO_POST_ATTN_NORM: tl.constexpr,
    EXACT_RTR_ROUND: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    ok = offs < H

    # Issue both independent activation loads upfront to overlap latency
    a = tl.load(attn_ptr + m * stride_attn_m + offs, mask=ok, other=0.0, eviction_policy="evict_first").to(tl.float32)
    r = tl.load(res_ptr + m * stride_res_m + offs, mask=ok, other=0.0, eviction_policy="evict_first").to(tl.float32)

    if DO_POST_ATTN_NORM:
        wp = tl.load(w_post_ptr + offs, mask=ok, other=0.0, eviction_policy="evict_last").to(tl.float32)
        sq_a = tl.sum(a * a, axis=0)
        inv_a = tl.math.rsqrt(sq_a * (1.0 / H) + eps)
        a = _to_bf16_f32(a * inv_a * wp)

    h_bf16 = (a + r).to(tl.bfloat16)
    tl.store(h_out_ptr + m * stride_h_m + offs, h_bf16, mask=ok)

    # Pre-issue shared weight loads while reducing h^2
    w1 = tl.load(w_pre1_ptr + offs, mask=ok, other=0.0, eviction_policy="evict_last").to(tl.float32)
    w2 = tl.load(w_pre2_ptr + offs, mask=ok, other=0.0, eviction_policy="evict_last").to(tl.float32)
    ws = tl.load(w_rscale_ptr + offs, mask=ok, other=0.0, eviction_policy="evict_last").to(tl.float32)

    h = tl.where(ok, h_bf16.to(tl.float32), 0.0)
    sq_h = tl.sum(h * h, axis=0)
    inv_h = tl.math.rsqrt(sq_h * (1.0 / H) + eps)
    hn = h * inv_h

    tl.store(h_mlp_ptr + m * stride_mlp_m + offs, (hn * w1).to(tl.bfloat16), mask=ok)
    tl.store(h_moe_ptr + m * stride_moe_m + offs, (hn * w2).to(tl.bfloat16), mask=ok)

    if EXACT_RTR_ROUND:
        hr = _to_bf16_f32(_to_bf16_f32(hn) * root_f32) * ws
    else:
        hr = hn * (root_f32 * ws)
    tl.store(h_router_ptr + m * stride_rtr_m + offs, hr.to(tl.bfloat16), mask=ok)


def gemma4_decode_post_attn_quad_norm(
    residual: torch.Tensor,
    attn_out: torch.Tensor,
    w_post_attn: torch.Tensor | None,
    w_pre1: torch.Tensor,
    w_pre2: torch.Tensor,
    router_scale: torch.Tensor,
    root_size: float,
    eps: float = 1e-6,
    exact_rtr_round: bool = False,
    num_warps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M, H = residual.shape
    do_post = w_post_attn is not None
    w_post_arg = w_post_attn if do_post else w_pre1
    root_arg = float(torch.tensor(root_size, dtype=torch.bfloat16).item()) if exact_rtr_round else float(root_size)

    h_out = torch.empty((M, H), dtype=residual.dtype, device=residual.device)
    h_mlp = torch.empty((M, H), dtype=residual.dtype, device=residual.device)
    h_moe = torch.empty((M, H), dtype=residual.dtype, device=residual.device)
    h_router = torch.empty((M, H), dtype=residual.dtype, device=residual.device)

    _gemma4_post_attn_quad_norm_kernel[(M,)](
        residual,
        attn_out,
        w_post_arg,
        w_pre1,
        w_pre2,
        router_scale,
        h_out,
        h_mlp,
        h_moe,
        h_router,
        residual.stride(0),
        attn_out.stride(0),
        h_out.stride(0),
        h_mlp.stride(0),
        h_moe.stride(0),
        h_router.stride(0),
        root_arg,
        eps,
        H=H,
        BLOCK_H=triton.next_power_of_2(H),
        DO_POST_ATTN_NORM=do_post,
        EXACT_RTR_ROUND=exact_rtr_round,
        num_warps=num_warps,
    )
    return h_out, h_mlp, h_moe, h_router


# =============================================================================
# (c) Fused post_ff1 + post_ff2 + add + post_ff + residual + layer_scalar
#     (+ optional next-layer input_layernorm)
# =============================================================================
@triton.jit
def _gemma4_post_ffn_dual_norm_scale_kernel(
    res_ptr,
    mlp_ptr,
    moe_ptr,
    w_ff1_ptr,
    w_ff2_ptr,
    w_ff_ptr,
    scalar_ptr,
    w_next_ptr,
    out_ptr,
    next_norm_ptr,
    stride_res_m,
    stride_mlp_m,
    stride_moe_m,
    stride_out_m,
    stride_next_m,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_NEXT_NORM: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    ok = offs < H

    # Overlap mlp & moe loads + weights
    x1 = tl.load(mlp_ptr + m * stride_mlp_m + offs, mask=ok, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x2 = tl.load(moe_ptr + m * stride_moe_m + offs, mask=ok, other=0.0, eviction_policy="evict_first").to(tl.float32)
    w1 = tl.load(w_ff1_ptr + offs, mask=ok, other=0.0, eviction_policy="evict_last").to(tl.float32)
    w2 = tl.load(w_ff2_ptr + offs, mask=ok, other=0.0, eviction_policy="evict_last").to(tl.float32)

    inv1 = tl.math.rsqrt(tl.sum(x1 * x1, axis=0) * (1.0 / H) + eps)
    inv2 = tl.math.rsqrt(tl.sum(x2 * x2, axis=0) * (1.0 / H) + eps)
    ff1 = _to_bf16_f32(x1 * inv1 * w1)
    ff2 = _to_bf16_f32(x2 * inv2 * w2)

    # Pre-issue residual + wf + scalar loads while reducing combined sum
    r = tl.load(res_ptr + m * stride_res_m + offs, mask=ok, other=0.0, eviction_policy="evict_first").to(tl.float32)
    wf = tl.load(w_ff_ptr + offs, mask=ok, other=0.0, eviction_policy="evict_last").to(tl.float32)
    scalar = tl.load(scalar_ptr, eviction_policy="evict_last").to(tl.float32)

    c = tl.where(ok, _to_bf16_f32(ff1 + ff2), 0.0)
    invc = tl.math.rsqrt(tl.sum(c * c, axis=0) * (1.0 / H) + eps)
    ff = _to_bf16_f32(c * invc * wf)

    added = _to_bf16_f32(ff + r)
    out_bf16 = (added * scalar).to(tl.bfloat16)
    tl.store(out_ptr + m * stride_out_m + offs, out_bf16, mask=ok)

    if HAS_NEXT_NORM:
        wn = tl.load(w_next_ptr + offs, mask=ok, other=0.0, eviction_policy="evict_last").to(tl.float32)
        o = tl.where(ok, out_bf16.to(tl.float32), 0.0)
        invo = tl.math.rsqrt(tl.sum(o * o, axis=0) * (1.0 / H) + eps)
        tl.store(next_norm_ptr + m * stride_next_m + offs, (o * invo * wn).to(tl.bfloat16), mask=ok)


def gemma4_decode_post_ffn_dual_norm_scale(
    residual: torch.Tensor,
    mlp_out: torch.Tensor,
    moe_out: torch.Tensor | None,
    w_ff1: torch.Tensor,
    w_ff2: torch.Tensor,
    w_ff: torch.Tensor,
    layer_scalar: torch.Tensor,
    eps: float = 1e-6,
    w_next_norm: torch.Tensor | None = None,
    num_warps: int | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    M, H = residual.shape
    if moe_out is None:
        assert mlp_out.shape == (2 * M, H)
        mlp_t, moe_t = mlp_out[:M], mlp_out[M:]
    else:
        mlp_t, moe_t = mlp_out, moe_out

    has_next = w_next_norm is not None
    if num_warps is None:
        num_warps = 4 if has_next else 8
    out = torch.empty((M, H), dtype=residual.dtype, device=residual.device)
    next_norm = (
        torch.empty((M, H), dtype=residual.dtype, device=residual.device)
        if has_next
        else out
    )
    w_next_arg = w_next_norm if has_next else w_ff

    _gemma4_post_ffn_dual_norm_scale_kernel[(M,)](
        residual,
        mlp_t,
        moe_t,
        w_ff1,
        w_ff2,
        w_ff,
        layer_scalar,
        w_next_arg,
        out,
        next_norm,
        residual.stride(0),
        mlp_t.stride(0),
        moe_t.stride(0),
        out.stride(0),
        next_norm.stride(0),
        eps,
        H=H,
        BLOCK_H=triton.next_power_of_2(H),
        HAS_NEXT_NORM=has_next,
        num_warps=num_warps,
    )
    return (out, next_norm) if has_next else out


# =============================================================================
# (d) Fused router_proj ([M, 2816] @ [128, 2816]^T -> fp32) + Gemma4 Top-K
# =============================================================================
@triton.jit
def _gemma4_topk_sort(
    logits,
    per_expert_scale_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    pid,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    offs_e = tl.arange(0, BLOCK_E)
    valid = offs_e < E
    logits = tl.where(valid, logits, -float("inf"))
    max_l = tl.max(logits, axis=0)

    MIN32 = -2147483648
    logit_bits = logits.to(tl.int32, bitcast=True)
    sign_b = logit_bits >> 31
    key = tl.where(sign_b == 0, logit_bits ^ -1, logit_bits ^ MIN32)
    key = tl.where(valid, key, 0x7FFFFFFF)
    sk64 = key.to(tl.int64) & 0x00000000FFFFFFFF
    packed = (sk64 << 32) | offs_e.to(tl.int64)
    sorted_p = tl.sort(packed, descending=False)

    all_keys = ((sorted_p >> 32) & 0x00000000FFFFFFFF).to(tl.int32)
    all_ids = (sorted_p & 0x00000000FFFFFFFF).to(tl.int32)

    sign_k = all_keys >> 31
    all_bits = tl.where(sign_k < 0, all_keys ^ -1, all_keys ^ MIN32)
    all_logits = all_bits.to(tl.float32, bitcast=True)

    all_raw_exp = tl.math.exp2((all_logits - max_l) * 1.4426950408889634)

    top_mask = offs_e < K
    renorm_raw = tl.sum(tl.where(top_mask, all_raw_exp, 0.0), axis=0)
    renorm_raw = tl.where(renorm_raw > 0.0, renorm_raw, 1.0)
    inv_renorm = 1.0 / renorm_raw

    all_scales = tl.load(
        per_expert_scale_ptr + all_ids.to(tl.int64),
        mask=top_mask,
        other=1.0,
    ).to(tl.float32)

    all_weights = (all_raw_exp * inv_renorm * all_scales).to(tl.float32)

    base_off = pid.to(tl.int64) * K + offs_e
    tl.store(topk_ids_ptr + base_off, all_ids, mask=top_mask)
    tl.store(topk_weights_ptr + base_off, all_weights, mask=top_mask)


@triton.jit
def _gemma4_topk_iter_max(
    logits,
    per_expert_scale_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    pid,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Fast K-iteration descending tl.max extraction (8 warp reductions vs 28-stage bitonic sort).

    Preserves exact float32 ordering and ascending-index tie-breaking matching _gemma4_routing_kernel.
    """
    offs_e = tl.arange(0, BLOCK_E)
    valid = offs_e < E
    logits = tl.where(valid, logits, -float("inf"))
    max_l = tl.max(logits, axis=0)

    # Signed int32 monotonic bijection (larger float -> larger signed int32)
    bits = logits.to(tl.int32, bitcast=True)
    key_desc = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    tie = (BLOCK_E - 1 - offs_e).to(tl.int64)
    # Shift by 8 fits cleanly in signed int64 with zero sign overflow (BLOCK_E <= 256)
    SENTINEL: tl.constexpr = -9223372036854775807
    packed = tl.where(valid, (key_desc.to(tl.int64) << 8) | tie, SENTINEL)

    base = pid.to(tl.int64) * K
    renorm_raw = 0.0
    for k in tl.static_range(K):
        best_p = tl.max(packed, axis=0)
        best_id = (BLOCK_E - 1 - (best_p & 255)).to(tl.int32)
        best_key = (best_p >> 8).to(tl.int32)
        best_bits = tl.where(best_key >= 0, best_key, best_key ^ 0x7FFFFFFF)
        best_logit = best_bits.to(tl.float32, bitcast=True)
        raw_exp = tl.math.exp2((best_logit - max_l) * 1.4426950408889634)
        renorm_raw += raw_exp
        tl.store(topk_ids_ptr + base + k, best_id)
        tl.store(topk_weights_ptr + base + k, raw_exp)
        packed = tl.where(offs_e == best_id, SENTINEL, packed)

    inv_renorm = 1.0 / tl.where(renorm_raw > 0.0, renorm_raw, 1.0)
    # Final vectorized normalize + scale over K slots (hits L1 for raw_exp & ids)
    k_offs = tl.arange(0, K)
    ids_k = tl.load(topk_ids_ptr + base + k_offs)
    raw_k = tl.load(topk_weights_ptr + base + k_offs)
    scales_k = tl.load(per_expert_scale_ptr + ids_k.to(tl.int64)).to(tl.float32)
    tl.store(topk_weights_ptr + base + k_offs, raw_k * inv_renorm * scales_k)


@triton.jit
def _router_splitk_gemm_kernel(
    x_ptr,
    w_ptr,
    part_ptr,
    M,
    E,
    K,
    S,
    KB,
    stride_xm,
    stride_we,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
    STAGES: tl.constexpr,
    MASK_M: tl.constexpr,
    K_TAIL: tl.constexpr,
    SWAP: tl.constexpr,
    PDL: tl.constexpr,
):
    _launch_dependents(PDL)
    pid_n = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1)

    r0 = pid_n * BN
    offs_r = tl.arange(0, BN)
    r_ok = r0 + offs_r < E
    safe_r = tl.minimum(r0 + offs_r, E - 1)

    offs_m = tl.arange(0, MP)
    m_ok = offs_m < M
    offs_m64 = offs_m.to(tl.int64)
    offs_k = tl.arange(0, BK)

    kb_lo = s * KB // S
    kb_hi = (s + 1) * KB // S
    k_lo = kb_lo * BK
    k_hi = tl.minimum(kb_hi * BK, K)

    if SWAP:
        a_ptrs = w_ptr + safe_r[:, None] * stride_we + offs_k[None, :]
        b_ptrs = x_ptr + offs_m64[None, :] * stride_xm + offs_k[:, None]
        acc = tl.zeros([BN, MP], dtype=tl.float32)
        if not K_TAIL:
            for k0 in tl.range(k_lo, k_hi, BK, num_stages=STAGES):
                a = tl.load(a_ptrs + k0, eviction_policy="evict_first")
                if MASK_M:
                    b = tl.load(b_ptrs + k0, mask=m_ok[None, :], other=0.0)
                else:
                    b = tl.load(b_ptrs + k0)
                acc = _mma(a, b, acc)
        else:
            for k0 in tl.range(k_lo, k_hi, BK, num_stages=STAGES):
                k_ok = offs_k < K - k0
                a = tl.load(a_ptrs + k0, mask=k_ok[None, :], other=0.0, eviction_policy="evict_first")
                if MASK_M:
                    b = tl.load(b_ptrs + k0, mask=k_ok[:, None] & m_ok[None, :], other=0.0)
                else:
                    b = tl.load(b_ptrs + k0, mask=k_ok[:, None], other=0.0)
                acc = _mma(a, b, acc)
        keep = r_ok[:, None] & m_ok[None, :]
        p_cols = offs_m64[None, :] * E + (r0 + offs_r)[:, None]
        tl.store(part_ptr + (s * M).to(tl.int64) * E + p_cols, acc, mask=keep)
    else:
        a_ptrs = x_ptr + offs_m64[:, None] * stride_xm + offs_k[None, :]
        b_ptrs = w_ptr + safe_r[None, :] * stride_we + offs_k[:, None]
        acc = tl.zeros([MP, BN], dtype=tl.float32)
        if not K_TAIL:
            for k0 in tl.range(k_lo, k_hi, BK, num_stages=STAGES):
                if MASK_M:
                    a = tl.load(a_ptrs + k0, mask=m_ok[:, None], other=0.0)
                else:
                    a = tl.load(a_ptrs + k0)
                b = tl.load(b_ptrs + k0, eviction_policy="evict_first")
                acc = _mma(a, b, acc)
        else:
            for k0 in tl.range(k_lo, k_hi, BK, num_stages=STAGES):
                k_ok = offs_k < K - k0
                if MASK_M:
                    a = tl.load(a_ptrs + k0, mask=m_ok[:, None] & k_ok[None, :], other=0.0)
                else:
                    a = tl.load(a_ptrs + k0, mask=k_ok[None, :], other=0.0)
                b = tl.load(b_ptrs + k0, mask=k_ok[:, None], other=0.0, eviction_policy="evict_first")
                acc = _mma(a, b, acc)
        keep = m_ok[:, None] & r_ok[None, :]
        p_cols = offs_m64[:, None] * E + (r0 + offs_r)[None, :]
        tl.store(part_ptr + (s * M).to(tl.int64) * E + p_cols, acc, mask=keep)


@triton.jit
def _router_splitk_gemv_m1_kernel(
    x_ptr,
    w_ptr,
    part_ptr,
    E,
    K,
    S,
    KB,
    stride_we,
    BN: tl.constexpr,
    BK: tl.constexpr,
    STAGES: tl.constexpr,
    PDL: tl.constexpr,
):
    """Specialized M=1 split-K GEMV (zero padded rows, minimal smem/regs)."""
    _launch_dependents(PDL)
    pid_n = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1)

    r0 = pid_n * BN
    offs_r = tl.arange(0, BN)
    r_ok = r0 + offs_r < E
    safe_r = tl.minimum(r0 + offs_r, E - 1)
    offs_k = tl.arange(0, BK)

    kb_lo = s * KB // S
    kb_hi = (s + 1) * KB // S
    k_lo = kb_lo * BK
    k_hi = tl.minimum(kb_hi * BK, K)

    w_ptrs = w_ptr + safe_r[:, None] * stride_we + offs_k[None, :]
    acc = tl.zeros([BN], dtype=tl.float32)
    for k0 in tl.range(k_lo, k_hi, BK, num_stages=STAGES):
        xv = tl.load(x_ptr + k0 + offs_k).to(tl.float32)
        wv = tl.load(w_ptrs + k0, eviction_policy="evict_first").to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)

    tl.store(part_ptr + s.to(tl.int64) * E + r0 + offs_r, acc, mask=r_ok)


@triton.jit
def _router_reduce_topk_kernel(
    part_ptr,
    per_expert_scale_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    stride_s,
    E: tl.constexpr,
    K: tl.constexpr,
    S: tl.constexpr,
    BLOCK_E: tl.constexpr,
    USE_ITER_MAX: tl.constexpr,
    PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_e = tl.arange(0, BLOCK_E)
    valid = offs_e < E
    _gdc_wait(PDL)

    base = pid.to(tl.int64) * E + offs_e
    logits = tl.load(part_ptr + base, mask=valid, other=0.0)
    for s in tl.static_range(1, S):
        logits += tl.load(part_ptr + s * stride_s + base, mask=valid, other=0.0)

    if USE_ITER_MAX:
        _gemma4_topk_iter_max(
            logits,
            per_expert_scale_ptr,
            topk_weights_ptr,
            topk_ids_ptr,
            pid,
            E=E,
            K=K,
            BLOCK_E=BLOCK_E,
        )
    else:
        _gemma4_topk_sort(
            logits,
            per_expert_scale_ptr,
            topk_weights_ptr,
            topk_ids_ptr,
            pid,
            E=E,
            K=K,
            BLOCK_E=BLOCK_E,
        )


def gemma4_decode_router_gemm_topk(
    x: torch.Tensor,
    w: torch.Tensor,
    per_expert_scale: torch.Tensor,
    topk: int = 8,
    bn: int = 32,
    bk: int = 64,
    split_k: int = 11,
    stages: int = 4,
    warps1: int = 4,
    warps2: int = 1,
    swap: bool = True,
    use_iter_max: bool = False,
    gemv_m1: bool = True,
    pdl: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, K_DIM = x.shape
    E = w.shape[0]
    BLOCK_E = triton.next_power_of_2(E)
    weights = torch.empty((M, topk), dtype=torch.float32, device=x.device)
    ids = torch.empty((M, topk), dtype=torch.int32, device=x.device)

    kb = triton.cdiv(K_DIM, bk)
    s = max(1, min(split_k, kb))

    use_gdc = bool(pdl) and _HAS_GDC
    dependent = (
        {"launch_pdl": True}
        if use_gdc and x.is_cuda and _pdl_ready(x.device.index or 0)
        else {}
    )

    part = torch.empty((s, M, E), dtype=torch.float32, device=x.device)

    if gemv_m1 and M == 1 and (K_DIM % bk == 0):
        _router_splitk_gemv_m1_kernel[(triton.cdiv(E, bn), s)](
            x,
            w,
            part,
            E,
            K_DIM,
            s,
            kb,
            w.stride(0),
            BN=bn,
            BK=bk,
            STAGES=stages,
            PDL=use_gdc,
            num_warps=warps1,
            num_stages=stages,
        )
    else:
        mp = 16 if M <= 16 else (32 if M <= 32 else 64)
        mask_m = mp > M
        k_tail = (K_DIM % bk) != 0
        _router_splitk_gemm_kernel[(triton.cdiv(E, bn), s)](
            x,
            w,
            part,
            M,
            E,
            K_DIM,
            s,
            kb,
            x.stride(0),
            w.stride(0),
            BN=bn,
            BK=bk,
            MP=mp,
            STAGES=stages,
            MASK_M=mask_m,
            K_TAIL=k_tail,
            SWAP=swap,
            PDL=use_gdc,
            num_warps=warps1,
            num_stages=stages,
        )

    _router_reduce_topk_kernel[(M,)](
        part,
        per_expert_scale,
        weights,
        ids,
        M * E,
        E=E,
        K=topk,
        S=s,
        BLOCK_E=BLOCK_E,
        USE_ITER_MAX=use_iter_max,
        PDL=use_gdc,
        num_warps=warps2,
        **dependent,
    )
    return weights, ids


# =============================================================================
# torch.library.custom_op wrappers (CUDA-graph & torch.compile safe, 0 breaks)
# =============================================================================
@torch.library.custom_op("halo::gemma4_qkv_norm_rope", mutates_args=())
def op_gemma4_qkv_norm_rope(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return gemma4_decode_qkv_norm_rope(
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
    )


@op_gemma4_qkv_norm_rope.register_fake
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M = qkv.shape[0]
    return (
        qkv.new_empty((M, num_heads * head_dim)),
        qkv.new_empty((M, num_kv_heads * head_dim)),
        qkv.new_empty((M, num_kv_heads * head_dim)),
    )


@torch.library.custom_op("halo::gemma4_post_attn_quad_norm", mutates_args=())
def op_gemma4_post_attn_quad_norm(
    residual: torch.Tensor,
    attn_out: torch.Tensor,
    w_post_attn: torch.Tensor,
    w_pre1: torch.Tensor,
    w_pre2: torch.Tensor,
    router_scale: torch.Tensor,
    root_size: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return gemma4_decode_post_attn_quad_norm(
        residual,
        attn_out,
        w_post_attn,
        w_pre1,
        w_pre2,
        router_scale,
        root_size=root_size,
        eps=eps,
        exact_rtr_round=True,
    )


@op_gemma4_post_attn_quad_norm.register_fake
def _(
    residual: torch.Tensor,
    attn_out: torch.Tensor,
    w_post_attn: torch.Tensor,
    w_pre1: torch.Tensor,
    w_pre2: torch.Tensor,
    router_scale: torch.Tensor,
    root_size: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(residual),
        torch.empty_like(residual),
        torch.empty_like(residual),
        torch.empty_like(residual),
    )


@torch.library.custom_op("halo::gemma4_post_ffn_dual_norm_scale", mutates_args=())
def op_gemma4_post_ffn_dual_norm_scale(
    residual: torch.Tensor,
    packed_out: torch.Tensor,
    w_ff1: torch.Tensor,
    w_ff2: torch.Tensor,
    w_ff: torch.Tensor,
    layer_scalar: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return gemma4_decode_post_ffn_dual_norm_scale(
        residual,
        packed_out,
        None,
        w_ff1,
        w_ff2,
        w_ff,
        layer_scalar,
        eps=eps,
    )


@op_gemma4_post_ffn_dual_norm_scale.register_fake
def _(
    residual: torch.Tensor,
    packed_out: torch.Tensor,
    w_ff1: torch.Tensor,
    w_ff2: torch.Tensor,
    w_ff: torch.Tensor,
    layer_scalar: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.empty_like(residual)


@torch.library.custom_op("halo::gemma4_post_ffn_dual_norm_scale_next", mutates_args=())
def op_gemma4_post_ffn_dual_norm_scale_next(
    residual: torch.Tensor,
    packed_out: torch.Tensor,
    w_ff1: torch.Tensor,
    w_ff2: torch.Tensor,
    w_ff: torch.Tensor,
    layer_scalar: torch.Tensor,
    w_next_norm: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return gemma4_decode_post_ffn_dual_norm_scale(
        residual,
        packed_out,
        None,
        w_ff1,
        w_ff2,
        w_ff,
        layer_scalar,
        eps=eps,
        w_next_norm=w_next_norm,
    )


@op_gemma4_post_ffn_dual_norm_scale_next.register_fake
def _(
    residual: torch.Tensor,
    packed_out: torch.Tensor,
    w_ff1: torch.Tensor,
    w_ff2: torch.Tensor,
    w_ff: torch.Tensor,
    layer_scalar: torch.Tensor,
    w_next_norm: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(residual), torch.empty_like(residual)


@torch.library.custom_op("halo::gemma4_router_gemm_topk", mutates_args=())
def op_gemma4_router_gemm_topk(
    x: torch.Tensor,
    w: torch.Tensor,
    per_expert_scale: torch.Tensor,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return gemma4_decode_router_gemm_topk(x, w, per_expert_scale, topk=topk)


@op_gemma4_router_gemm_topk.register_fake
def _(
    x: torch.Tensor,
    w: torch.Tensor,
    per_expert_scale: torch.Tensor,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    M = x.shape[0]
    return (
        x.new_empty((M, topk), dtype=torch.float32),
        x.new_empty((M, topk), dtype=torch.int32),
    )
