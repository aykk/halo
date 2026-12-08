"""Fused Hopper SM90 Triton decode kernels (quad-norm, dual-norm+scale, router GEMM+TopK) for Gemma 4."""

from __future__ import annotations

import _common as C
import torch
import triton
import triton.language as tl


@triton.jit
def _gemma4_post_attn_quad_norm_kernel(
    res_ptr, attn_ptr, w_post_ptr, w_pre1_ptr, w_pre2_ptr, w_rscale_ptr,
    h_out_ptr, h_mlp_ptr, h_moe_ptr, h_router_ptr,
    stride_res_m, stride_attn_m, stride_h_m, stride_mlp_m, stride_moe_m, stride_rtr_m,
    root_f32, eps, H: tl.constexpr, BLOCK_H: tl.constexpr,
    DO_POST_ATTN_NORM: tl.constexpr, EXACT_RTR_ROUND: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    C.gdc_launch(PDL)
    m = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    ok = offs < H

    # Preload read-only weights + pre-AR residual while FlashInfer AllReduce finishes.
    r = tl.load(res_ptr + m * stride_res_m + offs, mask=ok, other=0.0, eviction_policy="evict_first").to(tl.float32)
    wp = tl.load(w_post_ptr + offs, mask=ok, other=0.0, eviction_policy="evict_last").to(tl.float32) if DO_POST_ATTN_NORM else 1.0  # fmt: skip
    w1 = tl.load(w_pre1_ptr + offs, mask=ok, other=0.0, eviction_policy="evict_last").to(tl.float32)
    w2 = tl.load(w_pre2_ptr + offs, mask=ok, other=0.0, eviction_policy="evict_last").to(tl.float32)
    ws = tl.load(w_rscale_ptr + offs, mask=ok, other=0.0, eviction_policy="evict_last").to(tl.float32)
    C.gdc_wait(PDL)

    a = tl.load(attn_ptr + m * stride_attn_m + offs, mask=ok, other=0.0, eviction_policy="evict_first").to(tl.float32)
    if DO_POST_ATTN_NORM:
        a = C.to_bf16_f32(a * tl.math.rsqrt(tl.sum(a * a, axis=0) * (1.0 / H) + eps) * wp)
    h_bf16 = (a + r).to(tl.bfloat16)
    tl.store(h_out_ptr + m * stride_h_m + offs, h_bf16, mask=ok)

    h = tl.where(ok, h_bf16.to(tl.float32), 0.0)
    hn = h * tl.math.rsqrt(tl.sum(h * h, axis=0) * (1.0 / H) + eps)
    tl.store(h_mlp_ptr + m * stride_mlp_m + offs, (hn * w1).to(tl.bfloat16), mask=ok)
    tl.store(h_moe_ptr + m * stride_moe_m + offs, (hn * w2).to(tl.bfloat16), mask=ok)
    hr = (C.to_bf16_f32(C.to_bf16_f32(hn) * root_f32) * ws) if EXACT_RTR_ROUND else (hn * (root_f32 * ws))
    tl.store(h_router_ptr + m * stride_rtr_m + offs, hr.to(tl.bfloat16), mask=ok)


def gemma4_decode_post_attn_quad_norm(
    residual: torch.Tensor, attn_out: torch.Tensor, w_post_attn: torch.Tensor | None, w_pre1: torch.Tensor,
    w_pre2: torch.Tensor, router_scale: torch.Tensor, root_size: float, eps: float = 1e-6,
    exact_rtr_round: bool = False, num_warps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    m, h = residual.shape
    do_post = w_post_attn is not None
    root_arg = float(torch.tensor(root_size, dtype=torch.bfloat16).item()) if exact_rtr_round else float(root_size)
    h_out, h_mlp, h_moe, h_router = (torch.empty_like(residual) for _ in range(4))
    dep = C.pdl_kwargs(residual)
    _gemma4_post_attn_quad_norm_kernel[(m,)](
        residual, attn_out, w_post_attn if do_post else w_pre1, w_pre1, w_pre2, router_scale,
        h_out, h_mlp, h_moe, h_router,
        residual.stride(0), attn_out.stride(0), h_out.stride(0), h_mlp.stride(0), h_moe.stride(0), h_router.stride(0),
        root_arg, eps, H=h, BLOCK_H=triton.next_power_of_2(h),
        DO_POST_ATTN_NORM=do_post, EXACT_RTR_ROUND=exact_rtr_round, PDL=bool(dep), num_warps=num_warps, **dep,
    )  # fmt: skip
    return h_out, h_mlp, h_moe, h_router


@triton.jit
def _gemma4_post_ffn_dual_norm_scale_kernel(
    res_ptr, mlp_ptr, moe_ptr, w_ff1_ptr, w_ff2_ptr, w_ff_ptr, scalar_ptr, w_next_ptr, out_ptr, next_norm_ptr,
    stride_res_m, stride_mlp_m, stride_moe_m, stride_out_m, stride_next_m,
    eps, H: tl.constexpr, BLOCK_H: tl.constexpr, HAS_NEXT_NORM: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    C.gdc_launch(PDL)
    m = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    ok = offs < H

    # Preload read-only weights + pre-AR residual while FlashInfer packed AllReduce finishes.
    w1 = tl.load(w_ff1_ptr + offs, mask=ok, other=0.0, eviction_policy="evict_last").to(tl.float32)
    w2 = tl.load(w_ff2_ptr + offs, mask=ok, other=0.0, eviction_policy="evict_last").to(tl.float32)
    wf = tl.load(w_ff_ptr + offs, mask=ok, other=0.0, eviction_policy="evict_last").to(tl.float32)
    r = tl.load(res_ptr + m * stride_res_m + offs, mask=ok, other=0.0, eviction_policy="evict_first").to(tl.float32)
    scalar = tl.load(scalar_ptr, eviction_policy="evict_last").to(tl.float32)
    C.gdc_wait(PDL)

    x1 = tl.load(mlp_ptr + m * stride_mlp_m + offs, mask=ok, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x2 = tl.load(moe_ptr + m * stride_moe_m + offs, mask=ok, other=0.0, eviction_policy="evict_first").to(tl.float32)
    ff1 = C.to_bf16_f32(x1 * tl.math.rsqrt(tl.sum(x1 * x1, axis=0) * (1.0 / H) + eps) * w1)
    ff2 = C.to_bf16_f32(x2 * tl.math.rsqrt(tl.sum(x2 * x2, axis=0) * (1.0 / H) + eps) * w2)

    c = tl.where(ok, C.to_bf16_f32(ff1 + ff2), 0.0)
    ff = C.to_bf16_f32(c * tl.math.rsqrt(tl.sum(c * c, axis=0) * (1.0 / H) + eps) * wf)
    out_bf16 = (C.to_bf16_f32(ff + r) * scalar).to(tl.bfloat16)
    tl.store(out_ptr + m * stride_out_m + offs, out_bf16, mask=ok)

    if HAS_NEXT_NORM:
        wn = tl.load(w_next_ptr + offs, mask=ok, other=0.0, eviction_policy="evict_last").to(tl.float32)
        o = tl.where(ok, out_bf16.to(tl.float32), 0.0)
        tl.store(next_norm_ptr + m * stride_next_m + offs, (o * tl.math.rsqrt(tl.sum(o * o, axis=0) * (1.0 / H) + eps) * wn).to(tl.bfloat16), mask=ok)  # fmt: skip


def gemma4_decode_post_ffn_dual_norm_scale(
    residual: torch.Tensor, mlp_out: torch.Tensor, moe_out: torch.Tensor | None,
    w_ff1: torch.Tensor, w_ff2: torch.Tensor, w_ff: torch.Tensor, layer_scalar: torch.Tensor,
    eps: float = 1e-6, w_next_norm: torch.Tensor | None = None, num_warps: int = 4,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    m, h = residual.shape
    mlp_t, moe_t = (mlp_out[:m], mlp_out[m:]) if moe_out is None else (mlp_out, moe_out)
    has_next = w_next_norm is not None
    out = torch.empty_like(residual)
    next_norm = torch.empty_like(residual) if has_next else out
    dep = C.pdl_kwargs(residual)
    _gemma4_post_ffn_dual_norm_scale_kernel[(m,)](
        residual, mlp_t, moe_t, w_ff1, w_ff2, w_ff, layer_scalar, w_next_norm if has_next else w_ff, out, next_norm,
        residual.stride(0), mlp_t.stride(0), moe_t.stride(0), out.stride(0), next_norm.stride(0),
        eps, H=h, BLOCK_H=triton.next_power_of_2(h), HAS_NEXT_NORM=has_next, PDL=bool(dep), num_warps=num_warps, **dep,
    )  # fmt: skip
    return (out, next_norm) if has_next else out


def _can_use_router_tma(x: torch.Tensor, w: torch.Tensor, bn: int, bk: int) -> bool:
    return (
        not C.INTERPRETED.value and C.HAS_HOST_TD and 1 <= x.shape[0] <= 64
        and w.shape[0] % bn == 0 and x.shape[1] % bk == 0
        and C.tma_2d_aligned(x, bk) and C.tma_2d_aligned(w, bk) and C.is_sm90_plus(x.device.index or 0)
    )  # fmt: skip


@triton.jit(do_not_specialize=["M"])
def _router_splitk_tma_kernel(
    x_desc, w_desc, part_ptr, M, E, K, S, KB,
    BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr, STAGES: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    C.gdc_launch(PDL)
    pid_n, s = tl.program_id(0), tl.program_id(1)
    r0 = pid_n * BN
    k_lo = ((s * KB) // S) * BK
    k_hi = tl.minimum((((s + 1) * KB) // S) * BK, K)
    C.gdc_wait(PDL)
    acc = tl.zeros([BN, MP], dtype=tl.float32)
    for k0 in tl.range(k_lo, k_hi, BK, num_stages=STAGES):
        acc = tl.dot(w_desc.load([r0, k0]), tl.trans(x_desc.load([0, k0])), acc)
    offs_r, offs_m = r0 + tl.arange(0, BN), tl.arange(0, MP)
    p_ptrs = part_ptr + (s * M + offs_m[:, None]).to(tl.int64) * E + offs_r[None, :]
    tl.store(p_ptrs, tl.trans(acc), mask=(offs_m[:, None] < M), eviction_policy="evict_last")


@triton.jit(do_not_specialize=["M"])
def _router_splitk_gemm_kernel(
    x_ptr, w_ptr, part_ptr, M, E, K, S, KB, stride_xm, stride_we,
    BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr, STAGES: tl.constexpr, K_TAIL: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    C.gdc_launch(PDL)
    pid_n, s = tl.program_id(0).to(tl.int64), tl.program_id(1)
    r0 = pid_n * BN
    offs_r = tl.arange(0, BN)
    r_ok = r0 + offs_r < E
    safe_r = tl.minimum(r0 + offs_r, E - 1)
    offs_m = tl.arange(0, MP)
    m_ok = offs_m < M
    offs_m64 = offs_m.to(tl.int64)
    offs_k = tl.arange(0, BK)
    k_lo = ((s * KB) // S) * BK
    k_hi = tl.minimum((((s + 1) * KB) // S) * BK, K)
    a_ptrs = w_ptr + safe_r[:, None] * stride_we + offs_k[None, :]
    b_ptrs = x_ptr + offs_m64[None, :] * stride_xm + offs_k[:, None]
    C.gdc_wait(PDL)

    acc = tl.zeros([BN, MP], dtype=tl.float32)
    for k0 in tl.range(k_lo, k_hi, BK, num_stages=STAGES):
        if K_TAIL:
            k_ok = offs_k < K - k0
            a = tl.load(a_ptrs + k0, mask=k_ok[None, :], other=0.0, eviction_policy="evict_first")
            b = tl.load(b_ptrs + k0, mask=k_ok[:, None] & m_ok[None, :], other=0.0)
        else:
            a = tl.load(a_ptrs + k0, eviction_policy="evict_first")
            b = tl.load(b_ptrs + k0, mask=m_ok[None, :], other=0.0)
        acc = C.mma(a, b, acc)

    p_cols = offs_m64[None, :] * E + (r0 + offs_r)[:, None]
    tl.store(part_ptr + (s * M).to(tl.int64) * E + p_cols, acc, mask=r_ok[:, None] & m_ok[None, :])


@triton.jit(do_not_specialize=["M"])
def _router_reduce_topk_kernel(
    part_ptr, per_expert_scale_ptr, topk_weights_ptr, topk_ids_ptr, M,
    E: tl.constexpr, K: tl.constexpr, S: tl.constexpr, BLOCK_E: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    C.gdc_launch(PDL)
    pid = tl.program_id(0)
    offs_e = tl.arange(0, BLOCK_E)
    valid = offs_e < E
    C.gdc_wait(PDL)

    stride_s = (tl.zeros((), dtype=tl.int64) + M) * E
    base = pid.to(tl.int64) * E + offs_e
    logits = tl.load(part_ptr + base, mask=valid, other=0.0, eviction_policy="evict_first")
    for s in tl.static_range(1, S):
        logits += tl.load(part_ptr + s * stride_s + base, mask=valid, other=0.0, eviction_policy="evict_first")

    logits = tl.where(valid, logits, -float("inf"))
    max_l = tl.max(logits, axis=0)
    MIN32 = -2147483648
    bits = logits.to(tl.int32, bitcast=True)
    key = tl.where((bits >> 31) == 0, bits ^ -1, bits ^ MIN32)
    key = tl.where(valid, key, 0x7FFFFFFF)
    sorted_p = tl.sort(((key.to(tl.int64) & 0xFFFFFFFF) << 32) | offs_e.to(tl.int64), descending=False)

    all_keys = ((sorted_p >> 32) & 0xFFFFFFFF).to(tl.int32)
    all_ids = (sorted_p & 0xFFFFFFFF).to(tl.int32)
    all_logits = tl.where((all_keys >> 31) < 0, all_keys ^ -1, all_keys ^ MIN32).to(tl.float32, bitcast=True)
    all_exp = tl.math.exp2((all_logits - max_l) * C.LOG2E)

    top_mask = offs_e < K
    renorm = tl.sum(tl.where(top_mask, all_exp, 0.0), axis=0)
    inv_renorm = 1.0 / tl.where(renorm > 0.0, renorm, 1.0)
    scales = tl.load(per_expert_scale_ptr + all_ids.to(tl.int64), mask=top_mask, other=1.0).to(tl.float32)

    out_off = pid.to(tl.int64) * K + offs_e
    tl.store(topk_ids_ptr + out_off, all_ids, mask=top_mask, eviction_policy="evict_last")
    tl.store(topk_weights_ptr + out_off, (all_exp * inv_renorm * scales).to(tl.float32), mask=top_mask, eviction_policy="evict_last")  # fmt: skip


def gemma4_decode_router_gemm_topk(
    x: torch.Tensor, w: torch.Tensor, per_expert_scale: torch.Tensor, topk: int = 8,
    bn: int = 32, bk: int = 64, split_k: int = 11, stages: int = 4, warps1: int = 4, warps2: int = 1, pdl: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    if x.stride(1) != 1:
        x = x.contiguous()
    m, k_dim = x.shape
    e = w.shape[0]
    dep = C.pdl_kwargs(x, enabled=bool(pdl))
    use_gdc = bool(dep)
    weights = torch.empty((m, topk), dtype=torch.float32, device=x.device)
    ids = torch.empty((m, topk), dtype=torch.int32, device=x.device)
    mp = 16 if m <= 16 else (32 if m <= 32 else 64)

    if _can_use_router_tma(x, w, 64, 64):
        bn_tma, bk_tma, st_tma = 64, 64, 3
        kb = k_dim // bk_tma
        s = max(1, min(22, kb))
        part = torch.empty((s, m, e), dtype=torch.float32, device=x.device)
        x_td = C.TensorDescriptor.from_tensor(x, block_shape=[mp, bk_tma])
        w_td = C.get_tma_desc(w, (bn_tma, bk_tma))
        _router_splitk_tma_kernel[(e // bn_tma, s)](
            x_td, w_td, part, m, e, k_dim, s, kb,
            BN=bn_tma, BK=bk_tma, MP=mp, STAGES=st_tma, PDL=use_gdc, num_warps=warps1, num_stages=st_tma, **dep,
        )  # fmt: skip
    else:
        kb = triton.cdiv(k_dim, bk)
        s = max(1, min(split_k, kb))
        part = torch.empty((s, m, e), dtype=torch.float32, device=x.device)
        _router_splitk_gemm_kernel[(triton.cdiv(e, bn), s)](
            x, w, part, m, e, k_dim, s, kb, x.stride(0), w.stride(0),
            BN=bn, BK=bk, MP=mp, STAGES=stages, K_TAIL=(k_dim % bk) != 0, PDL=use_gdc,
            num_warps=warps1, num_stages=stages, **dep,
        )  # fmt: skip
    _router_reduce_topk_kernel[(m,)](
        part, per_expert_scale, weights, ids, m,
        E=e, K=topk, S=s, BLOCK_E=triton.next_power_of_2(e), PDL=use_gdc, num_warps=warps2, **dep,
    )  # fmt: skip
    return weights, ids


@C.custom_op("halo::gemma4_post_attn_quad_norm", lambda r, *_: tuple(torch.empty_like(r) for _ in range(4)))
def op_gemma4_post_attn_quad_norm(
    residual: torch.Tensor, attn_out: torch.Tensor, w_post_attn: torch.Tensor, w_pre1: torch.Tensor,
    w_pre2: torch.Tensor, router_scale: torch.Tensor, root_size: float, eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    return gemma4_decode_post_attn_quad_norm(
        residual, attn_out, w_post_attn, w_pre1, w_pre2, router_scale, root_size=root_size, eps=eps, exact_rtr_round=True
    )  # fmt: skip


@C.custom_op("halo::gemma4_post_ffn_dual_norm_scale", lambda r, *_: torch.empty_like(r))
def op_gemma4_post_ffn_dual_norm_scale(
    residual: torch.Tensor, packed_out: torch.Tensor, w_ff1: torch.Tensor, w_ff2: torch.Tensor,
    w_ff: torch.Tensor, layer_scalar: torch.Tensor, eps: float,
) -> torch.Tensor:  # fmt: skip
    return gemma4_decode_post_ffn_dual_norm_scale(
        residual, packed_out, None, w_ff1, w_ff2, w_ff, layer_scalar, eps=eps
    )


@C.custom_op("halo::gemma4_post_ffn_dual_norm_scale_next", lambda r, *_: (torch.empty_like(r), torch.empty_like(r)))
def op_gemma4_post_ffn_dual_norm_scale_next(
    residual: torch.Tensor, packed_out: torch.Tensor, w_ff1: torch.Tensor, w_ff2: torch.Tensor,
    w_ff: torch.Tensor, layer_scalar: torch.Tensor, w_next_norm: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    return gemma4_decode_post_ffn_dual_norm_scale(
        residual, packed_out, None, w_ff1, w_ff2, w_ff, layer_scalar, eps=eps, w_next_norm=w_next_norm
    )
