"""Fused Triton kernels for Gemma 4 RMSNorm, QK/V-norm + RoPE (including global ``w_k``-absorb), router top-k, and
MoE decoder-layer sandwich norms.

Replaces multi-pass eager norm/RoPE/router/residual/layer-scalar chains with single-load kernels on bf16 CUDA tensors
while keeping fp32 normalization/reduction precision and preserving weight dtypes on backward.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NORM_ROPE_FWD_ROWS, _NORM_ROPE_FWD_WARPS = 4, 4
_NORM_ROPE_BWD_ROWS, _NORM_ROPE_BWD_WARPS = 32, 4
_SANDWICH_FWD_WARPS, _SANDWICH_BWD_WARPS, _SANDWICH_BWD_ROWS = 4, 4, 64
_RMSNORM_WARPS, _RMSNORM_MAX_CTAS = 8, 264
_ROUTER_FWD_ROWS, _ROUTER_WARPS, _ROUTER_MAX_CTAS = 2, 2, 528

MAX_SANDWICH_HIDDEN_SIZE = 8192
MAX_ROUTER_EXPERTS = 256
SUPPORTED_NORM_ROPE_HEAD_DIMS = (128, 256, 512)
SUPPORTED_ROUTER_TOPK = (1, 2, 4, 8, 16)


@triton.jit
def _gemma4_rmsnorm_fwd_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    RSTD_ptr,
    T,
    EPS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_W: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= T:
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(X_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
    tl.store(RSTD_ptr + row, rstd)
    y = x * rstd
    if HAS_W:
        y = y * tl.load(W_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    tl.store(Y_ptr + row * D + offs, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _gemma4_rmsnorm_bwd_kernel(
    X_ptr,
    W_ptr,
    RSTD_ptr,
    DY_ptr,
    DX_ptr,
    DW_part_ptr,
    T,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_W: tl.constexpr,
    NEED_DW: tl.constexpr,
):
    pid, n_ctas = tl.program_id(0).to(tl.int64), tl.num_programs(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    if HAS_W:
        w = tl.load(W_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    if NEED_DW:
        dw = tl.zeros([BLOCK_D], dtype=tl.float32)
    for row in range(pid, T, n_ctas):
        x = tl.load(X_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD_ptr + row)
        xn = x * rstd
        if NEED_DW:
            dw += dy * xn
        dyw = dy * w if HAS_W else dy
        c = tl.sum(dyw * xn, axis=0) / D
        tl.store(DX_ptr + row * D + offs, ((dyw - xn * c) * rstd).to(tl.bfloat16), mask=mask)
    if NEED_DW:
        tl.store(DW_part_ptr + pid * D + offs, dw, mask=mask)


class _FusedGemma4RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
        orig_shape, dim = x.shape, x.shape[-1]
        x2 = x.reshape(-1, dim).contiguous()
        total, has_w = x2.shape[0], weight is not None
        y = torch.empty_like(x2)
        if total == 0:
            ctx.save_for_backward(x2, weight, x2)
            ctx.orig_shape, ctx.has_w = orig_shape, has_w
            return y.view(orig_shape)
        rstd = torch.empty(total, device=x2.device, dtype=torch.float32)
        _gemma4_rmsnorm_fwd_kernel[(total,)](
            x2,
            weight if has_w else x2,
            y,
            rstd,
            total,
            EPS=eps,
            D=dim,
            BLOCK_D=triton.next_power_of_2(dim),
            HAS_W=has_w,
            num_warps=_RMSNORM_WARPS,
        )
        if any(ctx.needs_input_grad[:2]):
            ctx.save_for_backward(x2, weight if has_w else None, rstd)
            ctx.orig_shape, ctx.has_w = orig_shape, has_w
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x2, weight, rstd = ctx.saved_tensors
        total, dim = x2.shape
        has_w, need_dx = ctx.has_w, ctx.needs_input_grad[0]
        need_dw = has_w and ctx.needs_input_grad[1]
        if total == 0:
            return (
                torch.empty(ctx.orig_shape, device=x2.device, dtype=x2.dtype) if need_dx else None,
                torch.zeros_like(weight) if need_dw else None,
                None,
            )
        dy2, dx = grad_output.reshape(total, dim).contiguous(), torch.empty_like(x2)
        n_ctas = min(total, _RMSNORM_MAX_CTAS)
        dw_part = torch.empty((n_ctas, dim), device=x2.device, dtype=torch.float32) if need_dw else dx
        _gemma4_rmsnorm_bwd_kernel[(n_ctas,)](
            x2,
            weight if has_w else x2,
            rstd,
            dy2,
            dx,
            dw_part,
            total,
            D=dim,
            BLOCK_D=triton.next_power_of_2(dim),
            HAS_W=has_w,
            NEED_DW=need_dw,
            num_warps=_RMSNORM_WARPS,
        )
        return (
            dx.view(ctx.orig_shape) if need_dx else None,
            dw_part.sum(dim=0).to(weight.dtype) if need_dw else None,
            None,
        )


@triton.jit
def _norm_rope_1load_fwd_kernel(
    X_ptr,
    W_ptr,
    COS_ptr,
    SIN_ptr,
    OUT_ptr,
    RSTD_ptr,
    T,
    H,
    EPS: tl.constexpr,
    D: tl.constexpr,
    HAS_W: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    ROWS: tl.constexpr,
):
    blk, h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    if not HAS_ROPE:
        offs = tl.arange(0, D)
        if HAS_W:
            w = tl.load(W_ptr + offs).to(tl.float32)
        for i in tl.static_range(ROWS):
            t = blk * ROWS + i
            if t < T:
                base = (t * H + h) * D
                x = tl.load(X_ptr + base + offs).to(tl.float32)
                rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
                tl.store(RSTD_ptr + t * H + h, rstd)
                y = x * rstd * w if HAS_W else x * rstd
                tl.store(OUT_ptr + base + offs, y.to(tl.bfloat16))
        return

    HALF: tl.constexpr = D // 2
    oh = tl.arange(0, HALF)
    if HAS_W:
        w1, w2 = tl.load(W_ptr + oh).to(tl.float32), tl.load(W_ptr + HALF + oh).to(tl.float32)
    for i in tl.static_range(ROWS):
        t = blk * ROWS + i
        if t < T:
            base = (t * H + h) * D
            xb, ob = X_ptr + base, OUT_ptr + base
            x1, x2 = tl.load(xb + oh).to(tl.float32), tl.load(xb + HALF + oh).to(tl.float32)
            rstd = tl.math.rsqrt(tl.sum(x1 * x1 + x2 * x2, axis=0) / D + EPS)
            tl.store(RSTD_ptr + t * H + h, rstd)
            y1, y2 = (x1 * rstd * w1, x2 * rstd * w2) if HAS_W else (x1 * rstd, x2 * rstd)
            cb, sb = COS_ptr + t * D, SIN_ptr + t * D
            c1, s1 = tl.load(cb + oh).to(tl.float32), tl.load(sb + oh).to(tl.float32)
            c2, s2 = tl.load(cb + HALF + oh).to(tl.float32), tl.load(sb + HALF + oh).to(tl.float32)
            tl.store(ob + oh, (y1 * c1 - y2 * s1).to(tl.bfloat16))
            tl.store(ob + HALF + oh, (y2 * c2 + y1 * s2).to(tl.bfloat16))


@triton.jit
def _norm_rope_1load_bwd_kernel(
    X_ptr,
    W_ptr,
    COS_ptr,
    SIN_ptr,
    RSTD_ptr,
    dO_ptr,
    dX_ptr,
    dW_part_ptr,
    T,
    H,
    D: tl.constexpr,
    HAS_W: tl.constexpr,
    NEED_DW: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    blk, h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    t_start, t_end = blk * ROWS_PER_CTA, tl.minimum((blk + 1) * ROWS_PER_CTA, T)
    if not HAS_ROPE:
        offs = tl.arange(0, D)
        if HAS_W:
            w = tl.load(W_ptr + offs).to(tl.float32)
        if NEED_DW:
            dw = tl.zeros([D], dtype=tl.float32)
        for t in range(t_start, t_end):
            base = (t * H + h) * D
            rstd = tl.load(RSTD_ptr + t * H + h)
            yn = tl.load(X_ptr + base + offs).to(tl.float32) * rstd
            dy = tl.load(dO_ptr + base + offs).to(tl.float32)
            if NEED_DW:
                dw += dy * yn
            dyw = dy * w if HAS_W else dy
            tl.store(dX_ptr + base + offs, ((dyw - yn * (tl.sum(dyw * yn, axis=0) / D)) * rstd).to(tl.bfloat16))
        if NEED_DW:
            tl.store(dW_part_ptr + (h * tl.num_programs(0) + blk) * D + offs, dw)
        return

    HALF: tl.constexpr = D // 2
    oh = tl.arange(0, HALF)
    if HAS_W:
        w1, w2 = tl.load(W_ptr + oh).to(tl.float32), tl.load(W_ptr + HALF + oh).to(tl.float32)
    if NEED_DW:
        dw1, dw2 = tl.zeros([HALF], dtype=tl.float32), tl.zeros([HALF], dtype=tl.float32)
    for t in range(t_start, t_end):
        base = (t * H + h) * D
        rstd = tl.load(RSTD_ptr + t * H + h)
        xb, dob, dxb = X_ptr + base, dO_ptr + base, dX_ptr + base
        cb, sb = COS_ptr + t * D, SIN_ptr + t * D
        do1, do2 = tl.load(dob + oh).to(tl.float32), tl.load(dob + HALF + oh).to(tl.float32)
        c1, s1 = tl.load(cb + oh).to(tl.float32), tl.load(sb + oh).to(tl.float32)
        c2, s2 = tl.load(cb + HALF + oh).to(tl.float32), tl.load(sb + HALF + oh).to(tl.float32)
        dy1, dy2 = do1 * c1 + do2 * s2, do2 * c2 - do1 * s1
        yn1, yn2 = tl.load(xb + oh).to(tl.float32) * rstd, tl.load(xb + HALF + oh).to(tl.float32) * rstd
        if NEED_DW:
            dw1 += dy1 * yn1
            dw2 += dy2 * yn2
        dyw1, dyw2 = (dy1 * w1, dy2 * w2) if HAS_W else (dy1, dy2)
        dot = tl.sum(dyw1 * yn1 + dyw2 * yn2, axis=0) / D
        tl.store(dxb + oh, ((dyw1 - yn1 * dot) * rstd).to(tl.bfloat16))
        tl.store(dxb + HALF + oh, ((dyw2 - yn2 * dot) * rstd).to(tl.bfloat16))
    if NEED_DW:
        out_dw = dW_part_ptr + (h * tl.num_programs(0) + blk) * D
        tl.store(out_dw + oh, dw1)
        tl.store(out_dw + HALF + oh, dw2)


class _FusedGemma4NormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, cos, sin, eps: float):
        orig_shape, heads, dim = x.shape, x.shape[-2], x.shape[-1]
        x3 = x.reshape(-1, heads, dim).contiguous()
        total, has_w, has_rope = x3.shape[0], weight is not None, cos is not None and sin is not None
        out = torch.empty_like(x3)
        if total == 0:
            ctx.save_for_backward(x3, weight, cos, sin, x3)
            ctx.orig_shape, ctx.meta = orig_shape, (has_w, has_rope)
            return out.view(orig_shape)
        rstd = torch.empty((total, heads), device=x.device, dtype=torch.float32)
        cos2 = cos.reshape(total, dim).contiguous() if has_rope else x3
        sin2 = sin.reshape(total, dim).contiguous() if has_rope else x3
        _norm_rope_1load_fwd_kernel[(triton.cdiv(total, _NORM_ROPE_FWD_ROWS), heads)](
            x3,
            weight if has_w else x3,
            cos2,
            sin2,
            out,
            rstd,
            total,
            heads,
            EPS=eps,
            D=dim,
            HAS_W=has_w,
            HAS_ROPE=has_rope,
            ROWS=_NORM_ROPE_FWD_ROWS,
            num_warps=_NORM_ROPE_FWD_WARPS,
        )
        if any(ctx.needs_input_grad[:2]):
            ctx.save_for_backward(
                x3, weight if has_w else None, cos2 if has_rope else None, sin2 if has_rope else None, rstd
            )
            ctx.orig_shape, ctx.meta = orig_shape, (has_w, has_rope)
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x3, weight, cos2, sin2, rstd = ctx.saved_tensors
        has_w, has_rope = ctx.meta
        total, heads, dim = x3.shape
        need_dx, need_dw = ctx.needs_input_grad[0], has_w and ctx.needs_input_grad[1]
        if total == 0:
            return (
                torch.empty(ctx.orig_shape, device=x3.device, dtype=x3.dtype) if need_dx else None,
                torch.zeros_like(weight) if need_dw else None,
                None,
                None,
                None,
            )
        do3, dx3 = grad_output.reshape(total, heads, dim).contiguous(), torch.empty_like(x3)
        n_blks = triton.cdiv(total, _NORM_ROPE_BWD_ROWS)
        dw_part = torch.empty((heads * n_blks, dim), device=x3.device, dtype=torch.float32) if need_dw else dx3
        _norm_rope_1load_bwd_kernel[(n_blks, heads)](
            x3,
            weight if has_w else x3,
            cos2 if has_rope else x3,
            sin2 if has_rope else x3,
            rstd,
            do3,
            dx3,
            dw_part,
            total,
            heads,
            D=dim,
            HAS_W=has_w,
            NEED_DW=need_dw,
            HAS_ROPE=has_rope,
            ROWS_PER_CTA=_NORM_ROPE_BWD_ROWS,
            num_warps=_NORM_ROPE_BWD_WARPS,
        )
        return (
            dx3.view(ctx.orig_shape) if need_dx else None,
            dw_part.sum(dim=0).to(weight.dtype) if need_dw else None,
            None,
            None,
            None,
        )


# Global d=512 proportional-0.25 k_eq_v w_k-absorb: involution pi swaps [64:128] <-> [256:320] so Slot 0 [0:128]
# packs all 128 rotated dims ([0:64] || [256:320]) and Slots 1..3 [128:512] hold all 384 unrotated dims.
@triton.jit
def _keqv_norm_rope_fwd_kernel(
    X_ptr,
    WQ_ptr,
    WK_ptr,
    COS_ptr,
    SIN_ptr,
    OUT_ptr,
    KROT_ptr,
    RSTD_ptr,
    T,
    H,
    EPS: tl.constexpr,
    ROWS: tl.constexpr,
    IS_Q: tl.constexpr,
):
    blk, h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    o64, o512 = tl.arange(0, 64), tl.arange(0, 512)
    p512 = tl.where((o512 >= 64) & (o512 < 128), o512 + 192, tl.where((o512 >= 256) & (o512 < 320), o512 - 192, o512))
    w_rot = WQ_ptr if IS_Q else WK_ptr
    w_r0, w_r1 = tl.load(w_rot + o64).to(tl.float32), tl.load(w_rot + 256 + o64).to(tl.float32)
    if IS_Q:
        we_p = tl.load(WQ_ptr + p512).to(tl.float32) * tl.load(WK_ptr + p512).to(tl.float32)
    for i in tl.static_range(ROWS):
        t = blk * ROWS + i
        if t < T:
            base = (t * H + h) * 512
            xp = X_ptr + base
            x = tl.load(xp + p512).to(tl.float32)
            rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 512.0) + EPS)
            tl.store(RSTD_ptr + t * H + h, rstd)
            xn = x * rstd
            r0 = tl.load(xp + o64).to(tl.float32) * rstd * w_r0
            r1 = tl.load(xp + 256 + o64).to(tl.float32) * rstd * w_r1
            cp, sp = COS_ptr + t * 512, SIN_ptr + t * 512
            c0, s0 = tl.load(cp + o64).to(tl.float32), tl.load(sp + o64).to(tl.float32)
            c1, s1 = tl.load(cp + 256 + o64).to(tl.float32), tl.load(sp + 256 + o64).to(tl.float32)
            rot0, rot1 = (r0 * c0 - r1 * s0).to(tl.bfloat16), (r1 * c1 + r0 * s1).to(tl.bfloat16)
            if IS_Q:
                op = OUT_ptr + base
                tl.store(op + o64, rot0)
                tl.store(op + 64 + o64, rot1)
                tl.store(op + o512, (xn * we_p).to(tl.bfloat16), mask=o512 >= 128)
            else:
                krp = KROT_ptr + (t * H + h) * 128
                tl.store(krp + o64, rot0)
                tl.store(krp + 64 + o64, rot1)
                tl.store(OUT_ptr + base + o512, xn.to(tl.bfloat16))


@triton.jit
def _keqv_norm_rope_bwd_kernel(
    X_ptr,
    WQ_ptr,
    WK_ptr,
    COS_ptr,
    SIN_ptr,
    RSTD_ptr,
    dOUT_ptr,
    dKROT_ptr,
    dX_ptr,
    dW1_part,
    dW2_part,
    T,
    H,
    NEED_DW1: tl.constexpr,
    NEED_DW2: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    IS_Q: tl.constexpr,
):
    blk, h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    t_start, t_end = blk * ROWS_PER_CTA, tl.minimum((blk + 1) * ROWS_PER_CTA, T)
    o64, o512 = tl.arange(0, 64), tl.arange(0, 512)
    p512 = tl.where((o512 >= 64) & (o512 < 128), o512 + 192, tl.where((o512 >= 256) & (o512 < 320), o512 - 192, o512))
    w_rot = WQ_ptr if IS_Q else WK_ptr
    w_r0, w_r1 = tl.load(w_rot + o64).to(tl.float32), tl.load(w_rot + 256 + o64).to(tl.float32)
    if IS_Q:
        wq_p, wk_p = tl.load(WQ_ptr + p512).to(tl.float32), tl.load(WK_ptr + p512).to(tl.float32)
        we_p = wq_p * wk_p
    if NEED_DW1:
        dw1_r0, dw1_r1 = tl.zeros([64], dtype=tl.float32), tl.zeros([64], dtype=tl.float32)
        if IS_Q:
            dw1_u = tl.zeros([512], dtype=tl.float32)
    if IS_Q and NEED_DW2:
        dw2_u = tl.zeros([512], dtype=tl.float32)

    for t in range(t_start, t_end):
        base = (t * H + h) * 512
        rstd = tl.load(RSTD_ptr + t * H + h)
        xp = X_ptr + base
        xn = tl.load(xp + p512).to(tl.float32) * rstd
        nr0, nr1 = tl.load(xp + o64).to(tl.float32) * rstd, tl.load(xp + 256 + o64).to(tl.float32) * rstd
        rp = (dOUT_ptr + base) if IS_Q else (dKROT_ptr + (t * H + h) * 128)
        dr0, dr1 = tl.load(rp + o64).to(tl.float32), tl.load(rp + 64 + o64).to(tl.float32)
        cp, sp = COS_ptr + t * 512, SIN_ptr + t * 512
        c0, s0 = tl.load(cp + o64).to(tl.float32), tl.load(sp + o64).to(tl.float32)
        c1, s1 = tl.load(cp + 256 + o64).to(tl.float32), tl.load(sp + 256 + o64).to(tl.float32)
        dy_r0, dy_r1 = dr0 * c0 + dr1 * s1, dr1 * c1 - dr0 * s0
        do_p = tl.load(dOUT_ptr + base + o512).to(tl.float32)
        if NEED_DW1:
            dw1_r0 += dy_r0 * nr0
            dw1_r1 += dy_r1 * nr1
            if IS_Q:
                dw1_u += do_p * xn * wk_p
        if IS_Q and NEED_DW2:
            dw2_u += do_p * xn * wq_p
        if IS_Q:
            g_r0, g_r1, g_p = dy_r0 * w_r0, dy_r1 * w_r1, do_p * we_p
        else:
            g_r0 = dy_r0 * w_r0 + tl.load(dOUT_ptr + base + o64).to(tl.float32)
            g_r1 = dy_r1 * w_r1 + tl.load(dOUT_ptr + base + 64 + o64).to(tl.float32)
            g_p = do_p
        dot = (tl.sum(g_r0 * nr0 + g_r1 * nr1, axis=0) + tl.sum(tl.where(o512 >= 128, g_p * xn, 0.0), axis=0)) * (
            1.0 / 512.0
        )
        dxp = dX_ptr + base
        tl.store(dxp + p512, ((g_p - xn * dot) * rstd).to(tl.bfloat16), mask=o512 >= 128)
        tl.store(dxp + o64, ((g_r0 - nr0 * dot) * rstd).to(tl.bfloat16))
        tl.store(dxp + 256 + o64, ((g_r1 - nr1 * dot) * rstd).to(tl.bfloat16))

    slot = h * tl.num_programs(0) + blk
    if NEED_DW1:
        if IS_Q:
            p1 = dW1_part + slot * 512
            tl.store(p1 + p512, dw1_u, mask=o512 >= 128)
            tl.store(p1 + o64, dw1_r0)
            tl.store(p1 + 256 + o64, dw1_r1)
        else:
            p1 = dW1_part + slot * 128
            tl.store(p1 + o64, dw1_r0)
            tl.store(p1 + 64 + o64, dw1_r1)
    if IS_Q and NEED_DW2:
        tl.store(dW2_part + slot * 512 + p512, tl.where(o512 >= 128, dw2_u, 0.0))


class _FusedGemma4QNormRoPEWk(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, w_q, w_k, cos, sin, eps: float):
        orig_shape, heads = q.shape, q.shape[-2]
        q3 = q.reshape(-1, heads, 512).contiguous()
        total, qw = q3.shape[0], torch.empty_like(q3)
        if total == 0:
            ctx.save_for_backward(q3, w_q, w_k, q3, q3, q3)
            ctx.orig_shape = orig_shape
            return qw.view(orig_shape)
        rstd = torch.empty((total, heads), device=q.device, dtype=torch.float32)
        cos2, sin2 = cos.reshape(total, 512).contiguous(), sin.reshape(total, 512).contiguous()
        _keqv_norm_rope_fwd_kernel[(triton.cdiv(total, _NORM_ROPE_FWD_ROWS), heads)](
            q3,
            w_q,
            w_k,
            cos2,
            sin2,
            qw,
            qw,
            rstd,
            total,
            heads,
            EPS=eps,
            ROWS=_NORM_ROPE_FWD_ROWS,
            IS_Q=True,
            num_warps=_NORM_ROPE_FWD_WARPS,
        )
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(q3, w_q, w_k, cos2, sin2, rstd)
            ctx.orig_shape = orig_shape
        return qw.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_qw: torch.Tensor):
        q3, w_q, w_k, cos2, sin2, rstd = ctx.saved_tensors
        total, heads, _ = q3.shape
        need_dq, need_dwq, need_dwk = ctx.needs_input_grad[:3]
        if total == 0:
            return (
                torch.empty(ctx.orig_shape, device=q3.device, dtype=q3.dtype) if need_dq else None,
                torch.zeros_like(w_q) if need_dwq else None,
                torch.zeros_like(w_k) if need_dwk else None,
                None,
                None,
                None,
            )
        dqw3, dq3 = grad_qw.reshape(total, heads, 512).contiguous(), torch.empty_like(q3)
        nb = triton.cdiv(total, _NORM_ROPE_BWD_ROWS)
        dwq_p = torch.empty((heads * nb, 512), device=q3.device, dtype=torch.float32) if need_dwq else dq3
        dwk_p = torch.empty((heads * nb, 512), device=q3.device, dtype=torch.float32) if need_dwk else dq3
        _keqv_norm_rope_bwd_kernel[(nb, heads)](
            q3,
            w_q,
            w_k,
            cos2,
            sin2,
            rstd,
            dqw3,
            dqw3,
            dq3,
            dwq_p,
            dwk_p,
            total,
            heads,
            NEED_DW1=need_dwq,
            NEED_DW2=need_dwk,
            ROWS_PER_CTA=_NORM_ROPE_BWD_ROWS,
            IS_Q=True,
            num_warps=_NORM_ROPE_BWD_WARPS,
        )
        return (
            dq3.view(ctx.orig_shape) if need_dq else None,
            dwq_p.sum(dim=0).to(w_q.dtype) if need_dwq else None,
            dwk_p.sum(dim=0).to(w_k.dtype) if need_dwk else None,
            None,
            None,
            None,
        )


class _FusedGemma4KVEqNormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, w_k, cos, sin, eps: float):
        orig_shape, heads = k.shape, k.shape[-2]
        krot_shape = (*orig_shape[:-1], 128)
        k3 = k.reshape(-1, heads, 512).contiguous()
        total = k3.shape[0]
        krot, vperm = torch.empty((total, heads, 128), device=k.device, dtype=k.dtype), torch.empty_like(k3)
        if total == 0:
            ctx.save_for_backward(k3, w_k, k3, k3, k3)
            ctx.orig_shape = orig_shape
            return krot.view(krot_shape), vperm.view(orig_shape)
        rstd = torch.empty((total, heads), device=k.device, dtype=torch.float32)
        cos2, sin2 = cos.reshape(total, 512).contiguous(), sin.reshape(total, 512).contiguous()
        _keqv_norm_rope_fwd_kernel[(triton.cdiv(total, _NORM_ROPE_FWD_ROWS), heads)](
            k3,
            w_k,
            w_k,
            cos2,
            sin2,
            vperm,
            krot,
            rstd,
            total,
            heads,
            EPS=eps,
            ROWS=_NORM_ROPE_FWD_ROWS,
            IS_Q=False,
            num_warps=_NORM_ROPE_FWD_WARPS,
        )
        if any(ctx.needs_input_grad[:2]):
            ctx.save_for_backward(k3, w_k, cos2, sin2, rstd)
            ctx.orig_shape = orig_shape
        return krot.view(krot_shape), vperm.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_krot: torch.Tensor | None, grad_vperm: torch.Tensor | None):
        k3, w_k, cos2, sin2, rstd = ctx.saved_tensors
        total, heads, _ = k3.shape
        need_dk, need_dwk = ctx.needs_input_grad[:2]
        if total == 0:
            return (
                torch.empty(ctx.orig_shape, device=k3.device, dtype=k3.dtype) if need_dk else None,
                torch.zeros_like(w_k) if need_dwk else None,
                None,
                None,
                None,
            )
        dkrot3 = (
            grad_krot.reshape(total, heads, 128).contiguous()
            if grad_krot is not None
            else torch.zeros((total, heads, 128), device=k3.device, dtype=k3.dtype)
        )
        dvp3 = grad_vperm.reshape(total, heads, 512).contiguous() if grad_vperm is not None else torch.zeros_like(k3)
        dk3 = torch.empty_like(k3)
        nb = triton.cdiv(total, _NORM_ROPE_BWD_ROWS)
        dwk_r = torch.empty((heads * nb, 128), device=k3.device, dtype=torch.float32) if need_dwk else dk3
        _keqv_norm_rope_bwd_kernel[(nb, heads)](
            k3,
            w_k,
            w_k,
            cos2,
            sin2,
            rstd,
            dvp3,
            dkrot3,
            dk3,
            dwk_r,
            dk3,
            total,
            heads,
            NEED_DW1=need_dwk,
            NEED_DW2=False,
            ROWS_PER_CTA=_NORM_ROPE_BWD_ROWS,
            IS_Q=False,
            num_warps=_NORM_ROPE_BWD_WARPS,
        )
        dwk = None
        if need_dwk:
            rot_sum = dwk_r.sum(dim=0)
            dwk = torch.zeros(512, device=k3.device, dtype=torch.float32)
            dwk[:64], dwk[256:320] = rot_sum[:64], rot_sum[64:128]
            dwk = dwk.to(w_k.dtype)
        return dk3.view(ctx.orig_shape) if need_dk else None, dwk, None, None, None


# Fused Gemma 4 Router: fp32 softmax + top-k + renorm + per_expert_scale (zero bf16 atomic scatter on backward).
@triton.jit
def _gemma4_router_topk_fwd_kernel(
    SCORES_ptr,
    SCALE_ptr,
    PROBS_ptr,
    WEIGHTS_ptr,
    INDICES_ptr,
    SUMP_ptr,
    T,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    TOP_K: tl.constexpr,
    ROWS: tl.constexpr,
):
    blk = tl.program_id(0).to(tl.int64)
    offs, k_offs = tl.arange(0, E_PAD), tl.arange(0, TOP_K)
    mask = offs < E
    scale = tl.load(SCALE_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    for r in tl.static_range(ROWS):
        t = blk * ROWS + r
        if t < T:
            s = tl.load(SCORES_ptr + t * E + offs, mask=mask, other=-float("inf")).to(tl.float32)
            ex = tl.where(mask, tl.exp(s - tl.max(s, axis=0)), 0.0)
            p = ex / tl.sum(ex, axis=0)
            tl.store(PROBS_ptr + t * E + offs, p, mask=mask)
            rem, sump = tl.where(mask, p, -1.0), 0.0
            out_idx = tl.zeros([TOP_K], dtype=tl.int64)
            out_val = tl.zeros([TOP_K], dtype=tl.float32)
            for k in tl.static_range(TOP_K):
                val, idx = tl.max(rem, axis=0, return_indices=True)
                sump += val
                hit = offs == idx
                ks = tl.sum(tl.where(hit, scale, 0.0), axis=0)
                out_idx = tl.where(k_offs == k, idx.to(tl.int64), out_idx)
                out_val = tl.where(k_offs == k, val * ks, out_val)
                rem = tl.where(hit, -1.0, rem)
            tl.store(SUMP_ptr + t, sump)
            tl.store(INDICES_ptr + t * TOP_K + k_offs, out_idx)
            tl.store(WEIGHTS_ptr + t * TOP_K + k_offs, out_val * (1.0 / sump))


@triton.jit
def _gemma4_router_topk_bwd_kernel(
    PROBS_ptr,
    SCALE_ptr,
    INDICES_ptr,
    SUMP_ptr,
    GPROBS_ptr,
    GWEIGHTS_ptr,
    GSCORES_ptr,
    GSCALE_part_ptr,
    T,
    HAS_GPROBS: tl.constexpr,
    HAS_GW: tl.constexpr,
    NEED_GSC: tl.constexpr,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    TOP_K: tl.constexpr,
):
    pid, n_ctas = tl.program_id(0).to(tl.int64), tl.num_programs(0)
    offs = tl.arange(0, E_PAD)
    mask = offs < E
    if HAS_GW:
        scale = tl.load(SCALE_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    if NEED_GSC:
        gscale_acc = tl.zeros([E_PAD], dtype=tl.float32)
    for t in range(pid, T, n_ctas):
        p = tl.load(PROBS_ptr + t * E + offs, mask=mask, other=0.0)
        gp = (
            tl.load(GPROBS_ptr + t * E + offs, mask=mask, other=0.0)
            if HAS_GPROBS
            else tl.zeros([E_PAD], dtype=tl.float32)
        )
        if HAS_GW:
            inv_sump = 1.0 / tl.load(SUMP_ptr + t)
            gw_sel = tl.zeros([E_PAD], dtype=tl.float32)
            in_topk = tl.zeros([E_PAD], dtype=tl.int32)
            for k in tl.static_range(TOP_K):
                hit = offs == tl.load(INDICES_ptr + t * TOP_K + k)
                in_topk = tl.where(hit, 1, in_topk)
                gw_sel = tl.where(hit, tl.load(GWEIGHTS_ptr + t * TOP_K + k), gw_sel)
            p_norm, is_sel = p * inv_sump, in_topk != 0
            if NEED_GSC:
                gscale_acc += tl.where(is_sel, gw_sel * p_norm, 0.0)
            gs = tl.where(is_sel, gw_sel * scale, 0.0)
            gp = gp + tl.where(is_sel, (gs - tl.sum(gs * p_norm, axis=0)) * inv_sump, 0.0)
        tl.store(GSCORES_ptr + t * E + offs, (p * (gp - tl.sum(gp * p, axis=0))).to(tl.bfloat16), mask=mask)
    if NEED_GSC:
        tl.store(GSCALE_part_ptr + pid * E + offs, gscale_acc, mask=mask)


class _FusedGemma4RouterTopKScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int):
        orig_shape, num_experts = scores.shape, scores.shape[-1]
        s2 = scores.reshape(-1, num_experts).contiguous()
        total, out_prefix = s2.shape[0], orig_shape[:-1]
        probs = torch.empty((total, num_experts), device=s2.device, dtype=torch.float32)
        weights = torch.empty((total, top_k), device=s2.device, dtype=torch.float32)
        indices = torch.empty((total, top_k), device=s2.device, dtype=torch.int64)
        ctx.meta = (orig_shape, top_k)
        ctx.mark_non_differentiable(indices)
        ctx.set_materialize_grads(False)
        if total == 0:
            ctx.save_for_backward(probs, per_expert_scale, indices, probs)
            return (
                probs.view(*out_prefix, num_experts),
                weights.view(*out_prefix, top_k),
                indices.view(*out_prefix, top_k),
            )
        sump = torch.empty((total,), device=s2.device, dtype=torch.float32)
        _gemma4_router_topk_fwd_kernel[(triton.cdiv(total, _ROUTER_FWD_ROWS),)](
            s2,
            per_expert_scale,
            probs,
            weights,
            indices,
            sump,
            total,
            E=num_experts,
            E_PAD=triton.next_power_of_2(num_experts),
            TOP_K=top_k,
            ROWS=_ROUTER_FWD_ROWS,
            num_warps=_ROUTER_WARPS,
        )
        ctx.save_for_backward(probs, per_expert_scale, indices, sump)
        return probs.view(*out_prefix, num_experts), weights.view(*out_prefix, top_k), indices.view(*out_prefix, top_k)

    @staticmethod
    def backward(ctx, grad_probs: torch.Tensor | None, grad_weights: torch.Tensor | None, _grad_indices):
        probs, scale, indices, sump = ctx.saved_tensors
        orig_shape, top_k = ctx.meta
        total, num_experts = probs.shape
        has_gp, has_gw = grad_probs is not None, grad_weights is not None
        need_gs = ctx.needs_input_grad[0] and (has_gp or has_gw)
        need_gsc = ctx.needs_input_grad[1] and has_gw
        if total == 0 or (not need_gs and not need_gsc):
            return (
                torch.zeros(orig_shape, device=probs.device, dtype=torch.bfloat16) if need_gs else None,
                torch.zeros_like(scale) if need_gsc else None,
                None,
            )
        gp2 = grad_probs.reshape(total, num_experts).to(torch.float32).contiguous() if has_gp else probs
        gw2 = grad_weights.reshape(total, top_k).to(torch.float32).contiguous() if has_gw else probs
        gscores = torch.empty((total, num_experts), device=probs.device, dtype=torch.bfloat16)
        n_ctas = min(total, _ROUTER_MAX_CTAS)
        gscale_p = (
            torch.empty((n_ctas, num_experts), device=probs.device, dtype=torch.float32) if need_gsc else gscores
        )
        _gemma4_router_topk_bwd_kernel[(n_ctas,)](
            probs,
            scale,
            indices,
            sump,
            gp2,
            gw2,
            gscores,
            gscale_p,
            total,
            HAS_GPROBS=has_gp,
            HAS_GW=has_gw,
            NEED_GSC=need_gsc,
            E=num_experts,
            E_PAD=triton.next_power_of_2(num_experts),
            TOP_K=top_k,
            num_warps=_ROUTER_WARPS,
        )
        return (
            gscores.view(orig_shape) if need_gs else None,
            gscale_p.sum(dim=0).to(scale.dtype) if need_gsc else None,
            None,
        )


# Fused Gemma 4 MoE decoder-layer sandwich norms (post-attn & post-FFN).
@triton.jit
def _post_attn_add_dual_prenorm_fwd_kernel(
    RES_ptr,
    X_ptr,
    W_POST_ptr,
    W_PRE1_ptr,
    W_PRE2_ptr,
    W_RTR_ptr,
    H_ptr,
    H1_ptr,
    H2_ptr,
    HR_ptr,
    RSTD_X_ptr,
    RSTD_H_ptr,
    T,
    ROOT_SIZE,
    EPS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_ROUTER: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= T:
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(X_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    rstd_x = tl.math.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
    w_post = tl.load(W_POST_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    res = tl.load(RES_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    h = (res + (x * rstd_x * w_post).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    tl.store(H_ptr + row * D + offs, h, mask=mask)
    tl.store(RSTD_X_ptr + row, rstd_x)

    hf = h.to(tl.float32)
    rstd_h = tl.math.rsqrt(tl.sum(hf * hf, axis=0) / D + EPS)
    tl.store(RSTD_H_ptr + row, rstd_h)
    hn = hf * rstd_h
    w1 = tl.load(W_PRE1_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    w2 = tl.load(W_PRE2_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    tl.store(H1_ptr + row * D + offs, (hn * w1).to(tl.bfloat16), mask=mask)
    tl.store(H2_ptr + row * D + offs, (hn * w2).to(tl.bfloat16), mask=mask)
    if HAS_ROUTER:
        wr = tl.load(W_RTR_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        tl.store(
            HR_ptr + row * D + offs, (hn.to(tl.bfloat16).to(tl.float32) * wr * ROOT_SIZE).to(tl.bfloat16), mask=mask
        )


@triton.jit
def _post_attn_add_dual_prenorm_bwd_kernel(
    X_ptr,
    H_ptr,
    W_POST_ptr,
    W_PRE1_ptr,
    W_PRE2_ptr,
    W_RTR_ptr,
    RSTD_X_ptr,
    RSTD_H_ptr,
    DH_ptr,
    DH1_ptr,
    DH2_ptr,
    DHR_ptr,
    DRES_ptr,
    DX_ptr,
    DW_POST_part,
    DW_PRE1_part,
    DW_PRE2_part,
    DW_RTR_part,
    T,
    ROOT_SIZE,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    HAS_ROUTER: tl.constexpr,
):
    blk = tl.program_id(0).to(tl.int64)
    t_start, t_end = blk * ROWS_PER_CTA, tl.minimum((blk + 1) * ROWS_PER_CTA, T)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    w_post = tl.load(W_POST_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    w1 = tl.load(W_PRE1_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    w2 = tl.load(W_PRE2_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    dw_post = tl.zeros([BLOCK_D], dtype=tl.float32)
    dw1, dw2 = tl.zeros([BLOCK_D], dtype=tl.float32), tl.zeros([BLOCK_D], dtype=tl.float32)
    if HAS_ROUTER:
        wr_eff = (
            tl.load(W_RTR_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32) * ROOT_SIZE
        )
        dwr = tl.zeros([BLOCK_D], dtype=tl.float32)

    for t in range(t_start, t_end):
        rstd_h = tl.load(RSTD_H_ptr + t)
        hn = tl.load(H_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32) * rstd_h
        dh1 = tl.load(DH1_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
        dh2 = tl.load(DH2_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
        dw1 += dh1 * hn
        dw2 += dh2 * hn
        dyw_h = dh1 * w1 + dh2 * w2
        if HAS_ROUTER:
            dhr = tl.load(DHR_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
            dwr += dhr * (hn * ROOT_SIZE)
            dyw_h += dhr * wr_eff
        dh_total = (
            tl.load(DH_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
            + (dyw_h - hn * (tl.sum(dyw_h * hn, axis=0) / D)) * rstd_h
        )
        tl.store(DRES_ptr + t * D + offs, dh_total.to(tl.bfloat16), mask=mask)

        rstd_x = tl.load(RSTD_X_ptr + t)
        xn = tl.load(X_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32) * rstd_x
        dw_post += dh_total * xn
        dyw_x = dh_total * w_post
        tl.store(
            DX_ptr + t * D + offs,
            ((dyw_x - xn * (tl.sum(dyw_x * xn, axis=0) / D)) * rstd_x).to(tl.bfloat16),
            mask=mask,
        )

    tl.store(DW_POST_part + blk * D + offs, dw_post, mask=mask)
    tl.store(DW_PRE1_part + blk * D + offs, dw1, mask=mask)
    tl.store(DW_PRE2_part + blk * D + offs, dw2, mask=mask)
    if HAS_ROUTER:
        tl.store(DW_RTR_part + blk * D + offs, dwr, mask=mask)


@triton.jit
def _post_ffn_dual_norm_add_scale_fwd_kernel(
    RES_ptr,
    X1_ptr,
    X2_ptr,
    W1_ptr,
    W2_ptr,
    W_OUT_ptr,
    SCALAR_ptr,
    OUT_ptr,
    R1_ptr,
    R2_ptr,
    R3_ptr,
    T,
    EPS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= T:
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x1 = tl.load(X1_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(X2_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(W1_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    w2 = tl.load(W2_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    w3 = tl.load(W_OUT_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    scalar = tl.load(SCALAR_ptr).to(tl.float32)

    r1 = tl.math.rsqrt(tl.sum(x1 * x1, axis=0) / D + EPS)
    r2 = tl.math.rsqrt(tl.sum(x2 * x2, axis=0) / D + EPS)
    hsum = (
        ((x1 * r1 * w1).to(tl.bfloat16).to(tl.float32) + (x2 * r2 * w2).to(tl.bfloat16).to(tl.float32))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    r3 = tl.math.rsqrt(tl.sum(hsum * hsum, axis=0) / D + EPS)
    h3 = (hsum * r3 * w3).to(tl.bfloat16).to(tl.float32)
    res = tl.load(RES_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(OUT_ptr + row * D + offs, ((res + h3).to(tl.bfloat16).to(tl.float32) * scalar).to(tl.bfloat16), mask=mask)
    tl.store(R1_ptr + row, r1)
    tl.store(R2_ptr + row, r2)
    tl.store(R3_ptr + row, r3)


@triton.jit
def _post_ffn_dual_norm_add_scale_bwd_kernel(
    RES_ptr,
    X1_ptr,
    X2_ptr,
    W1_ptr,
    W2_ptr,
    W3_ptr,
    SCALAR_ptr,
    R1_ptr,
    R2_ptr,
    R3_ptr,
    DO_ptr,
    DRES_ptr,
    DX1_ptr,
    DX2_ptr,
    DW1_part,
    DW2_part,
    DW3_part,
    DSCALAR_part,
    T,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    blk = tl.program_id(0).to(tl.int64)
    t_start, t_end = blk * ROWS_PER_CTA, tl.minimum((blk + 1) * ROWS_PER_CTA, T)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    w1 = tl.load(W1_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    w2 = tl.load(W2_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    w3 = tl.load(W3_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    scalar = tl.load(SCALAR_ptr).to(tl.float32)
    dw1, dw2, dw3 = (
        tl.zeros([BLOCK_D], dtype=tl.float32),
        tl.zeros([BLOCK_D], dtype=tl.float32),
        tl.zeros([BLOCK_D], dtype=tl.float32),
    )
    dscalar = 0.0

    for t in range(t_start, t_end):
        do = tl.load(DO_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
        res = tl.load(RES_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(X1_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(X2_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
        r1, r2, r3 = tl.load(R1_ptr + t), tl.load(R2_ptr + t), tl.load(R3_ptr + t)
        x1n, x2n = x1 * r1, x2 * r2
        hsum = (
            ((x1n * w1).to(tl.bfloat16).to(tl.float32) + (x2n * w2).to(tl.bfloat16).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        h3n = hsum * r3
        h3 = (h3n * w3).to(tl.bfloat16).to(tl.float32)
        dscalar += tl.sum(do * (res + h3).to(tl.bfloat16).to(tl.float32), axis=0)
        dpre = do * scalar
        tl.store(DRES_ptr + t * D + offs, dpre.to(tl.bfloat16), mask=mask)

        dw3 += dpre * h3n
        dyw3 = dpre * w3
        dhsum = (dyw3 - h3n * (tl.sum(dyw3 * h3n, axis=0) / D)) * r3
        dw1 += dhsum * x1n
        dyw1 = dhsum * w1
        tl.store(
            DX1_ptr + t * D + offs, ((dyw1 - x1n * (tl.sum(dyw1 * x1n, axis=0) / D)) * r1).to(tl.bfloat16), mask=mask
        )
        dw2 += dhsum * x2n
        dyw2 = dhsum * w2
        tl.store(
            DX2_ptr + t * D + offs, ((dyw2 - x2n * (tl.sum(dyw2 * x2n, axis=0) / D)) * r2).to(tl.bfloat16), mask=mask
        )

    tl.store(DW1_part + blk * D + offs, dw1, mask=mask)
    tl.store(DW2_part + blk * D + offs, dw2, mask=mask)
    tl.store(DW3_part + blk * D + offs, dw3, mask=mask)
    tl.store(DSCALAR_part + blk, dscalar)


class _FusedPostAttnPrenorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, attn_out, w_post, w_pre1, w_pre2, w_router, root_size: float, eps: float):
        orig_shape, dim = residual.shape, residual.shape[-1]
        res2, x2 = residual.reshape(-1, dim).contiguous(), attn_out.reshape(-1, dim).contiguous()
        total, has_router = res2.shape[0], w_router is not None
        h, h1, h2 = torch.empty_like(res2), torch.empty_like(res2), torch.empty_like(res2)
        hr = torch.empty_like(res2) if has_router else h2
        outs = (h.view(orig_shape), h1.view(orig_shape), h2.view(orig_shape))
        if total == 0:
            ctx.save_for_backward(x2, h, w_post, w_pre1, w_pre2, w_router, x2, x2)
            ctx.meta = (orig_shape, root_size, has_router)
            return (*outs, hr.view(orig_shape)) if has_router else outs
        rstd_x = torch.empty(total, device=res2.device, dtype=torch.float32)
        rstd_h = torch.empty(total, device=res2.device, dtype=torch.float32)
        _post_attn_add_dual_prenorm_fwd_kernel[(total,)](
            res2,
            x2,
            w_post,
            w_pre1,
            w_pre2,
            w_router if has_router else w_pre1,
            h,
            h1,
            h2,
            hr,
            rstd_x,
            rstd_h,
            total,
            root_size,
            EPS=eps,
            D=dim,
            BLOCK_D=triton.next_power_of_2(dim),
            HAS_ROUTER=has_router,
            num_warps=_SANDWICH_FWD_WARPS,
        )
        if any(ctx.needs_input_grad[:6]):
            ctx.save_for_backward(x2, h, w_post, w_pre1, w_pre2, w_router, rstd_x, rstd_h)
            ctx.meta = (orig_shape, root_size, has_router)
        return (*outs, hr.view(orig_shape)) if has_router else outs

    @staticmethod
    def backward(ctx, *grads):
        x2, h, w_post, w_pre1, w_pre2, w_router, rstd_x, rstd_h = ctx.saved_tensors
        orig_shape, root_size, has_router = ctx.meta
        total, dim = x2.shape
        need = ctx.needs_input_grad[:6]
        if total == 0:
            return (
                torch.empty(orig_shape, device=x2.device, dtype=x2.dtype) if need[0] else None,
                torch.empty(orig_shape, device=x2.device, dtype=x2.dtype) if need[1] else None,
                torch.zeros_like(w_post) if need[2] else None,
                torch.zeros_like(w_pre1) if need[3] else None,
                torch.zeros_like(w_pre2) if need[4] else None,
                torch.zeros_like(w_router) if (has_router and need[5]) else None,
                None,
                None,
            )
        dh, dh1, dh2 = (
            g.reshape(total, dim).contiguous() if g is not None else torch.zeros_like(x2) for g in grads[:3]
        )
        dhr = (
            (grads[3].reshape(total, dim).contiguous() if grads[3] is not None else torch.zeros_like(x2))
            if has_router
            else dh2
        )
        dres, dx = torch.empty_like(x2), torch.empty_like(x2)
        n_blks = triton.cdiv(total, _SANDWICH_BWD_ROWS)
        dw_post_p, dw_pre1_p, dw_pre2_p = (
            torch.empty((n_blks, dim), device=x2.device, dtype=torch.float32) for _ in range(3)
        )
        dw_rtr_p = torch.empty((n_blks, dim), device=x2.device, dtype=torch.float32) if has_router else dw_pre2_p
        _post_attn_add_dual_prenorm_bwd_kernel[(n_blks,)](
            x2,
            h,
            w_post,
            w_pre1,
            w_pre2,
            w_router if has_router else w_pre1,
            rstd_x,
            rstd_h,
            dh,
            dh1,
            dh2,
            dhr,
            dres,
            dx,
            dw_post_p,
            dw_pre1_p,
            dw_pre2_p,
            dw_rtr_p,
            total,
            root_size,
            D=dim,
            BLOCK_D=triton.next_power_of_2(dim),
            ROWS_PER_CTA=_SANDWICH_BWD_ROWS,
            HAS_ROUTER=has_router,
            num_warps=_SANDWICH_BWD_WARPS,
        )
        return (
            dres.view(orig_shape) if need[0] else None,
            dx.view(orig_shape) if need[1] else None,
            dw_post_p.sum(dim=0).to(w_post.dtype) if need[2] else None,
            dw_pre1_p.sum(dim=0).to(w_pre1.dtype) if need[3] else None,
            dw_pre2_p.sum(dim=0).to(w_pre2.dtype) if need[4] else None,
            dw_rtr_p.sum(dim=0).to(w_router.dtype) if (has_router and need[5]) else None,
            None,
            None,
        )


class _FusedPostFfnDualNormScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, mlp_out, moe_out, w_ff1, w_ff2, w_ff_out, layer_scalar, eps: float):
        orig_shape, dim = residual.shape, residual.shape[-1]
        res2 = residual.reshape(-1, dim).contiguous()
        x1, x2 = mlp_out.reshape(-1, dim).contiguous(), moe_out.reshape(-1, dim).contiguous()
        total, out = res2.shape[0], torch.empty_like(res2)
        if total == 0:
            ctx.save_for_backward(res2, x1, x2, w_ff1, w_ff2, w_ff_out, layer_scalar, res2, res2, res2)
            ctx.orig_shape = orig_shape
            return out.view(orig_shape)
        r1, r2, r3 = (torch.empty(total, device=res2.device, dtype=torch.float32) for _ in range(3))
        _post_ffn_dual_norm_add_scale_fwd_kernel[(total,)](
            res2,
            x1,
            x2,
            w_ff1,
            w_ff2,
            w_ff_out,
            layer_scalar,
            out,
            r1,
            r2,
            r3,
            total,
            EPS=eps,
            D=dim,
            BLOCK_D=triton.next_power_of_2(dim),
            num_warps=_SANDWICH_FWD_WARPS,
        )
        if any(ctx.needs_input_grad[:7]):
            ctx.save_for_backward(res2, x1, x2, w_ff1, w_ff2, w_ff_out, layer_scalar, r1, r2, r3)
            ctx.orig_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        res2, x1, x2, w1, w2, w3, scalar, r1, r2, r3 = ctx.saved_tensors
        total, dim = res2.shape
        need = ctx.needs_input_grad[:7]
        if total == 0:
            return (
                torch.empty(ctx.orig_shape, device=res2.device, dtype=res2.dtype) if need[0] else None,
                torch.empty(ctx.orig_shape, device=x1.device, dtype=x1.dtype) if need[1] else None,
                torch.empty(ctx.orig_shape, device=x2.device, dtype=x2.dtype) if need[2] else None,
                torch.zeros_like(w1) if need[3] else None,
                torch.zeros_like(w2) if need[4] else None,
                torch.zeros_like(w3) if need[5] else None,
                torch.zeros_like(scalar) if need[6] else None,
                None,
            )
        do = grad_output.reshape(total, dim).contiguous()
        dres, dx1, dx2 = torch.empty_like(res2), torch.empty_like(x1), torch.empty_like(x2)
        n_blks = triton.cdiv(total, _SANDWICH_BWD_ROWS)
        dw1_p, dw2_p, dw3_p = (torch.empty((n_blks, dim), device=res2.device, dtype=torch.float32) for _ in range(3))
        dscalar_p = torch.empty(n_blks, device=res2.device, dtype=torch.float32)
        _post_ffn_dual_norm_add_scale_bwd_kernel[(n_blks,)](
            res2,
            x1,
            x2,
            w1,
            w2,
            w3,
            scalar,
            r1,
            r2,
            r3,
            do,
            dres,
            dx1,
            dx2,
            dw1_p,
            dw2_p,
            dw3_p,
            dscalar_p,
            total,
            D=dim,
            BLOCK_D=triton.next_power_of_2(dim),
            ROWS_PER_CTA=_SANDWICH_BWD_ROWS,
            num_warps=_SANDWICH_BWD_WARPS,
        )
        return (
            dres.view(ctx.orig_shape) if need[0] else None,
            dx1.view(ctx.orig_shape) if need[1] else None,
            dx2.view(ctx.orig_shape) if need[2] else None,
            dw1_p.sum(dim=0).to(w1.dtype) if need[3] else None,
            dw2_p.sum(dim=0).to(w2.dtype) if need[4] else None,
            dw3_p.sum(dim=0).to(w3.dtype) if need[5] else None,
            dscalar_p.sum().reshape_as(scalar).to(scalar.dtype) if need[6] else None,
            None,
        )


def fused_gemma4_rmsnorm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """Single-load Triton RMSNorm for Gemma 4 bf16 hidden states (with or without scale weight)."""
    return _FusedGemma4RMSNorm.apply(x, weight, float(eps))


def fused_gemma4_norm_rope(
    x: torch.Tensor, weight: torch.Tensor | None, cos: torch.Tensor | None, sin: torch.Tensor | None, eps: float
) -> torch.Tensor:
    """Single-load RMSNorm (+ full/proportional RoPE when ``cos``/``sin`` are given) over ``[..., H, D]`` bf16."""
    return _FusedGemma4NormRoPE.apply(x, weight, cos, sin, float(eps))


def fused_gemma4_q_norm_rope_wk(
    q: torch.Tensor, w_q: torch.Tensor, w_k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float
) -> torch.Tensor:
    """Fused Q-norm + proportional-0.25 RoPE + ``w_k`` absorb into pi-permuted ``[..., H, 512]``."""
    return _FusedGemma4QNormRoPEWk.apply(q, w_q, w_k, cos, sin, float(eps))


def fused_gemma4_kv_eq_norm_rope(
    k: torch.Tensor, w_k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-load ``k_raw -> (K_rot [..., Hk, 128], V_perm [..., Hk, 512])`` for global ``k_eq_v``."""
    return _FusedGemma4KVEqNormRoPE.apply(k, w_k, cos, sin, float(eps))


def fused_gemma4_router_topk_scale(
    scores: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused fp32 softmax + top-k + renorm + ``per_expert_scale`` gather with atomic-free backward."""
    return _FusedGemma4RouterTopKScale.apply(scores, per_expert_scale, int(top_k))


def fused_gemma4_post_attn_dual_prenorm(
    residual: torch.Tensor,
    attn_out: torch.Tensor,
    w_post_attn: torch.Tensor,
    w_pre_ff1: torch.Tensor,
    w_pre_ff2: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused ``h = res + rms_norm(attn_out, w_post)`` and dual pre-norms ``(h, rms_norm(h, w1), rms_norm(h, w2))``."""
    return _FusedPostAttnPrenorm.apply(residual, attn_out, w_post_attn, w_pre_ff1, w_pre_ff2, None, 1.0, float(eps))


def fused_gemma4_post_attn_quad_prenorm(
    residual: torch.Tensor,
    attn_out: torch.Tensor,
    w_post_attn: torch.Tensor,
    w_pre_ff1: torch.Tensor,
    w_pre_ff2: torch.Tensor,
    w_router: torch.Tensor,
    root_size: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused ``h = res + rms_norm(attn_out, w_post)`` plus ``(h, h_mlp, h_moe, h_router)`` in one pass."""
    return _FusedPostAttnPrenorm.apply(
        residual, attn_out, w_post_attn, w_pre_ff1, w_pre_ff2, w_router, float(root_size), float(eps)
    )


def fused_gemma4_post_ffn_dual_norm_scale(
    residual: torch.Tensor,
    mlp_out: torch.Tensor,
    moe_out: torch.Tensor,
    w_post_ff1: torch.Tensor,
    w_post_ff2: torch.Tensor,
    w_post_ff: torch.Tensor,
    layer_scalar: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fused ``(res + rms_norm(rms_norm(mlp, w1) + rms_norm(moe, w2), w_out)) * layer_scalar``."""
    return _FusedPostFfnDualNormScale.apply(
        residual, mlp_out, moe_out, w_post_ff1, w_post_ff2, w_post_ff, layer_scalar, float(eps)
    )
