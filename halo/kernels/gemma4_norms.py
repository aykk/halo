"""Fused Triton kernels for Gemma 4 QK/V-norm + RoPE and MoE decoder-layer sandwich norms.

Replaces multi-pass eager norm/RoPE/residual/layer-scalar chains with single-load multi-row kernels on bf16 CUDA
tensors while keeping fp32 normalization/reduction precision and preserving weight dtypes on backward.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NORM_ROPE_FWD_ROWS = 4
_NORM_ROPE_FWD_WARPS = 4
_NORM_ROPE_BWD_ROWS = 32
_NORM_ROPE_BWD_WARPS = 4

_SANDWICH_FWD_WARPS = 4
_SANDWICH_BWD_WARPS = 4
_SANDWICH_BWD_ROWS = 64
_RMSNORM_WARPS = 8
_RMSNORM_MAX_CTAS = 264

MAX_SANDWICH_HIDDEN_SIZE = 8192
SUPPORTED_NORM_ROPE_HEAD_DIMS = (128, 256, 512)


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
        w = tl.load(W_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        y = y * w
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
    pid = tl.program_id(0).to(tl.int64)
    n_ctas = tl.num_programs(0)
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
        orig_shape = x.shape
        dim = orig_shape[-1]
        x2 = x.reshape(-1, dim).contiguous()
        total = x2.shape[0]
        y = torch.empty_like(x2)
        has_w = weight is not None
        if total == 0:
            ctx.save_for_backward(x2, weight, x2)
            ctx.orig_shape = orig_shape
            ctx.has_w = has_w
            return y.view(orig_shape)

        rstd = torch.empty(total, device=x2.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(dim)
        _gemma4_rmsnorm_fwd_kernel[(total,)](
            x2,
            weight if has_w else x2,
            y,
            rstd,
            total,
            EPS=eps,
            D=dim,
            BLOCK_D=block_d,
            HAS_W=has_w,
            num_warps=_RMSNORM_WARPS,
        )
        if any(ctx.needs_input_grad[:2]):
            ctx.save_for_backward(x2, weight if has_w else None, rstd)
            ctx.orig_shape = orig_shape
            ctx.has_w = has_w
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x2, weight, rstd = ctx.saved_tensors
        total, dim = x2.shape
        has_w = ctx.has_w
        need_dx = ctx.needs_input_grad[0]
        need_dw = has_w and ctx.needs_input_grad[1]
        if total == 0:
            return (
                torch.empty(ctx.orig_shape, device=x2.device, dtype=x2.dtype) if need_dx else None,
                torch.zeros_like(weight) if need_dw else None,
                None,
            )

        dy2 = grad_output.reshape(total, dim).contiguous()
        dx = torch.empty_like(x2)
        n_ctas = min(total, _RMSNORM_MAX_CTAS)
        dw_part = torch.empty((n_ctas, dim), device=x2.device, dtype=torch.float32) if need_dw else dx
        block_d = triton.next_power_of_2(dim)
        _gemma4_rmsnorm_bwd_kernel[(n_ctas,)](
            x2,
            weight if has_w else x2,
            rstd,
            dy2,
            dx,
            dw_part,
            total,
            D=dim,
            BLOCK_D=block_d,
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
    stride_xt,
    stride_xh,
    stride_ot,
    stride_oh,
    stride_ct,
    EPS: tl.constexpr,
    D: tl.constexpr,
    HAS_W: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    ROWS: tl.constexpr,
):
    blk = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    t_base = blk * ROWS

    if not HAS_ROPE:
        offs_d = tl.arange(0, D)
        if HAS_W:
            w = tl.load(W_ptr + offs_d).to(tl.float32)
        for i in tl.static_range(ROWS):
            t = t_base + i
            if t < T:
                x = tl.load(X_ptr + t * stride_xt + h * stride_xh + offs_d).to(tl.float32)
                rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
                tl.store(RSTD_ptr + t * H + h, rstd)
                y = x * rstd
                if HAS_W:
                    y = y * w
                tl.store(OUT_ptr + t * stride_ot + h * stride_oh + offs_d, y.to(tl.bfloat16))
        return

    if D <= 256:
        HALF: tl.constexpr = D // 2
        offs_h = tl.arange(0, HALF)
        if HAS_W:
            w1 = tl.load(W_ptr + offs_h).to(tl.float32)
            w2 = tl.load(W_ptr + HALF + offs_h).to(tl.float32)
        for i in tl.static_range(ROWS):
            t = t_base + i
            if t < T:
                x_base = X_ptr + t * stride_xt + h * stride_xh
                x1 = tl.load(x_base + offs_h).to(tl.float32)
                x2 = tl.load(x_base + HALF + offs_h).to(tl.float32)
                rstd = tl.math.rsqrt((tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D + EPS)
                tl.store(RSTD_ptr + t * H + h, rstd)
                y1 = x1 * rstd
                y2 = x2 * rstd
                if HAS_W:
                    y1 = y1 * w1
                    y2 = y2 * w2
                c_base = COS_ptr + t * stride_ct
                s_base = SIN_ptr + t * stride_ct
                c1 = tl.load(c_base + offs_h).to(tl.float32)
                s1 = tl.load(s_base + offs_h).to(tl.float32)
                c2 = tl.load(c_base + HALF + offs_h).to(tl.float32)
                s2 = tl.load(s_base + HALF + offs_h).to(tl.float32)
                o_base = OUT_ptr + t * stride_ot + h * stride_oh
                tl.store(o_base + offs_h, (y1 * c1 - y2 * s1).to(tl.bfloat16))
                tl.store(o_base + HALF + offs_h, (y2 * c2 + y1 * s2).to(tl.bfloat16))
        return

    # D == 512: four 128-wide quarters [a0, a1 | b0, b1] rotating a0<->b0 and a1<->b1 (exact full-D rotate_half,
    # covering any proportional partial_rotary_factor since cos==1, sin==0 on unrotated channels).
    Q: tl.constexpr = D // 4
    offs_q = tl.arange(0, Q)
    if HAS_W:
        wa0 = tl.load(W_ptr + offs_q).to(tl.float32)
        wa1 = tl.load(W_ptr + Q + offs_q).to(tl.float32)
        wb0 = tl.load(W_ptr + 2 * Q + offs_q).to(tl.float32)
        wb1 = tl.load(W_ptr + 3 * Q + offs_q).to(tl.float32)
    for i in tl.static_range(ROWS):
        t = t_base + i
        if t < T:
            x_base = X_ptr + t * stride_xt + h * stride_xh
            a0 = tl.load(x_base + offs_q).to(tl.float32)
            a1 = tl.load(x_base + Q + offs_q).to(tl.float32)
            b0 = tl.load(x_base + 2 * Q + offs_q).to(tl.float32)
            b1 = tl.load(x_base + 3 * Q + offs_q).to(tl.float32)
            ss = tl.sum(a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1, axis=0)
            rstd = tl.math.rsqrt(ss / D + EPS)
            tl.store(RSTD_ptr + t * H + h, rstd)
            ya0, ya1, yb0, yb1 = a0 * rstd, a1 * rstd, b0 * rstd, b1 * rstd
            if HAS_W:
                ya0, ya1, yb0, yb1 = ya0 * wa0, ya1 * wa1, yb0 * wb0, yb1 * wb1
            c_base = COS_ptr + t * stride_ct
            s_base = SIN_ptr + t * stride_ct
            o_base = OUT_ptr + t * stride_ot + h * stride_oh
            ca0 = tl.load(c_base + offs_q).to(tl.float32)
            sa0 = tl.load(s_base + offs_q).to(tl.float32)
            cb0 = tl.load(c_base + 2 * Q + offs_q).to(tl.float32)
            sb0 = tl.load(s_base + 2 * Q + offs_q).to(tl.float32)
            tl.store(o_base + offs_q, (ya0 * ca0 - yb0 * sa0).to(tl.bfloat16))
            tl.store(o_base + 2 * Q + offs_q, (yb0 * cb0 + ya0 * sb0).to(tl.bfloat16))
            ca1 = tl.load(c_base + Q + offs_q).to(tl.float32)
            sa1 = tl.load(s_base + Q + offs_q).to(tl.float32)
            cb1 = tl.load(c_base + 3 * Q + offs_q).to(tl.float32)
            sb1 = tl.load(s_base + 3 * Q + offs_q).to(tl.float32)
            tl.store(o_base + Q + offs_q, (ya1 * ca1 - yb1 * sa1).to(tl.bfloat16))
            tl.store(o_base + 3 * Q + offs_q, (yb1 * cb1 + ya1 * sb1).to(tl.bfloat16))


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
    stride_xt,
    stride_xh,
    stride_dot,
    stride_doh,
    stride_dxt,
    stride_dxh,
    stride_ct,
    D: tl.constexpr,
    HAS_W: tl.constexpr,
    NEED_DW: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    blk = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    t_start = blk * ROWS_PER_CTA
    t_end = tl.minimum(t_start + ROWS_PER_CTA, T)

    if not HAS_ROPE:
        offs_d = tl.arange(0, D)
        if HAS_W:
            w = tl.load(W_ptr + offs_d).to(tl.float32)
        if NEED_DW:
            dw = tl.zeros([D], dtype=tl.float32)
        for t in range(t_start, t_end):
            rstd = tl.load(RSTD_ptr + t * H + h)
            x = tl.load(X_ptr + t * stride_xt + h * stride_xh + offs_d).to(tl.float32)
            dy = tl.load(dO_ptr + t * stride_dot + h * stride_doh + offs_d).to(tl.float32)
            yn = x * rstd
            if NEED_DW:
                dw += dy * yn
            dyw = dy * w if HAS_W else dy
            c = tl.sum(dyw * yn, axis=0) / D
            tl.store(dX_ptr + t * stride_dxt + h * stride_dxh + offs_d, ((dyw - yn * c) * rstd).to(tl.bfloat16))
        if NEED_DW:
            tl.store(dW_part_ptr + (h * tl.num_programs(0) + blk) * D + offs_d, dw)
        return

    if D <= 256:
        HALF: tl.constexpr = D // 2
        offs_h = tl.arange(0, HALF)
        if HAS_W:
            w1 = tl.load(W_ptr + offs_h).to(tl.float32)
            w2 = tl.load(W_ptr + HALF + offs_h).to(tl.float32)
        if NEED_DW:
            dw1 = tl.zeros([HALF], dtype=tl.float32)
            dw2 = tl.zeros([HALF], dtype=tl.float32)
        for t in range(t_start, t_end):
            rstd = tl.load(RSTD_ptr + t * H + h)
            x_base = X_ptr + t * stride_xt + h * stride_xh
            do_base = dO_ptr + t * stride_dot + h * stride_doh
            dx_base = dX_ptr + t * stride_dxt + h * stride_dxh
            c_base = COS_ptr + t * stride_ct
            s_base = SIN_ptr + t * stride_ct
            do1 = tl.load(do_base + offs_h).to(tl.float32)
            do2 = tl.load(do_base + HALF + offs_h).to(tl.float32)
            c1 = tl.load(c_base + offs_h).to(tl.float32)
            s1 = tl.load(s_base + offs_h).to(tl.float32)
            c2 = tl.load(c_base + HALF + offs_h).to(tl.float32)
            s2 = tl.load(s_base + HALF + offs_h).to(tl.float32)
            dy1 = do1 * c1 + do2 * s2
            dy2 = do2 * c2 - do1 * s1
            yn1 = tl.load(x_base + offs_h).to(tl.float32) * rstd
            yn2 = tl.load(x_base + HALF + offs_h).to(tl.float32) * rstd
            if NEED_DW:
                dw1 += dy1 * yn1
                dw2 += dy2 * yn2
            if HAS_W:
                dyw1, dyw2 = dy1 * w1, dy2 * w2
            else:
                dyw1, dyw2 = dy1, dy2
            dot = tl.sum(dyw1 * yn1 + dyw2 * yn2, axis=0) / D
            tl.store(dx_base + offs_h, ((dyw1 - yn1 * dot) * rstd).to(tl.bfloat16))
            tl.store(dx_base + HALF + offs_h, ((dyw2 - yn2 * dot) * rstd).to(tl.bfloat16))
        if NEED_DW:
            out_dw = dW_part_ptr + (h * tl.num_programs(0) + blk) * D
            tl.store(out_dw + offs_h, dw1)
            tl.store(out_dw + HALF + offs_h, dw2)
        return

    Q: tl.constexpr = D // 4
    offs_q = tl.arange(0, Q)
    if HAS_W:
        wa0 = tl.load(W_ptr + offs_q).to(tl.float32)
        wa1 = tl.load(W_ptr + Q + offs_q).to(tl.float32)
        wb0 = tl.load(W_ptr + 2 * Q + offs_q).to(tl.float32)
        wb1 = tl.load(W_ptr + 3 * Q + offs_q).to(tl.float32)
    if NEED_DW:
        dwa0 = tl.zeros([Q], dtype=tl.float32)
        dwa1 = tl.zeros([Q], dtype=tl.float32)
        dwb0 = tl.zeros([Q], dtype=tl.float32)
        dwb1 = tl.zeros([Q], dtype=tl.float32)
    for t in range(t_start, t_end):
        rstd = tl.load(RSTD_ptr + t * H + h)
        x_base = X_ptr + t * stride_xt + h * stride_xh
        do_base = dO_ptr + t * stride_dot + h * stride_doh
        dx_base = dX_ptr + t * stride_dxt + h * stride_dxh
        c_base = COS_ptr + t * stride_ct
        s_base = SIN_ptr + t * stride_ct

        doa0 = tl.load(do_base + offs_q).to(tl.float32)
        dob0 = tl.load(do_base + 2 * Q + offs_q).to(tl.float32)
        ca0 = tl.load(c_base + offs_q).to(tl.float32)
        sa0 = tl.load(s_base + offs_q).to(tl.float32)
        cb0 = tl.load(c_base + 2 * Q + offs_q).to(tl.float32)
        sb0 = tl.load(s_base + 2 * Q + offs_q).to(tl.float32)
        dya0 = doa0 * ca0 + dob0 * sb0
        dyb0 = dob0 * cb0 - doa0 * sa0

        doa1 = tl.load(do_base + Q + offs_q).to(tl.float32)
        dob1 = tl.load(do_base + 3 * Q + offs_q).to(tl.float32)
        ca1 = tl.load(c_base + Q + offs_q).to(tl.float32)
        sa1 = tl.load(s_base + Q + offs_q).to(tl.float32)
        cb1 = tl.load(c_base + 3 * Q + offs_q).to(tl.float32)
        sb1 = tl.load(s_base + 3 * Q + offs_q).to(tl.float32)
        dya1 = doa1 * ca1 + dob1 * sb1
        dyb1 = dob1 * cb1 - doa1 * sa1

        yna0 = tl.load(x_base + offs_q).to(tl.float32) * rstd
        yna1 = tl.load(x_base + Q + offs_q).to(tl.float32) * rstd
        ynb0 = tl.load(x_base + 2 * Q + offs_q).to(tl.float32) * rstd
        ynb1 = tl.load(x_base + 3 * Q + offs_q).to(tl.float32) * rstd

        if NEED_DW:
            dwa0 += dya0 * yna0
            dwa1 += dya1 * yna1
            dwb0 += dyb0 * ynb0
            dwb1 += dyb1 * ynb1
        if HAS_W:
            dywa0, dywa1, dywb0, dywb1 = dya0 * wa0, dya1 * wa1, dyb0 * wb0, dyb1 * wb1
        else:
            dywa0, dywa1, dywb0, dywb1 = dya0, dya1, dyb0, dyb1

        dot = tl.sum(dywa0 * yna0 + dywa1 * yna1 + dywb0 * ynb0 + dywb1 * ynb1, axis=0) / D
        tl.store(dx_base + offs_q, ((dywa0 - yna0 * dot) * rstd).to(tl.bfloat16))
        tl.store(dx_base + Q + offs_q, ((dywa1 - yna1 * dot) * rstd).to(tl.bfloat16))
        tl.store(dx_base + 2 * Q + offs_q, ((dywb0 - ynb0 * dot) * rstd).to(tl.bfloat16))
        tl.store(dx_base + 3 * Q + offs_q, ((dywb1 - ynb1 * dot) * rstd).to(tl.bfloat16))

    if NEED_DW:
        out_dw = dW_part_ptr + (h * tl.num_programs(0) + blk) * D
        tl.store(out_dw + offs_q, dwa0)
        tl.store(out_dw + Q + offs_q, dwa1)
        tl.store(out_dw + 2 * Q + offs_q, dwb0)
        tl.store(out_dw + 3 * Q + offs_q, dwb1)


class _FusedGemma4NormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        dim = orig_shape[-1]
        heads = orig_shape[-2]
        x3 = x.reshape(-1, heads, dim)
        if not x3.is_contiguous():
            x3 = x3.contiguous()
        total = x3.shape[0]
        out = torch.empty_like(x3)
        if total == 0:
            ctx.save_for_backward(x3, weight, cos, sin, x3)
            ctx.orig_shape = orig_shape
            ctx.meta = (weight is not None, cos is not None)
            return out.view(orig_shape)

        rstd = torch.empty((total, heads), device=x.device, dtype=torch.float32)
        has_w = weight is not None
        has_rope = cos is not None and sin is not None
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
            x3.stride(0),
            x3.stride(1),
            out.stride(0),
            out.stride(1),
            cos2.stride(0) if has_rope else 0,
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
            ctx.orig_shape = orig_shape
            ctx.meta = (has_w, has_rope)
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x3, weight, cos2, sin2, rstd = ctx.saved_tensors
        has_w, has_rope = ctx.meta
        total, heads, dim = x3.shape
        need_dx, need_dw = ctx.needs_input_grad[0], has_w and ctx.needs_input_grad[1]
        if total == 0:
            dx = torch.empty(ctx.orig_shape, device=x3.device, dtype=x3.dtype) if need_dx else None
            dw = torch.zeros_like(weight) if need_dw else None
            return dx, dw, None, None, None

        do3 = grad_output.reshape(total, heads, dim)
        if not do3.is_contiguous():
            do3 = do3.contiguous()
        dx3 = torch.empty_like(x3)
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
            x3.stride(0),
            x3.stride(1),
            do3.stride(0),
            do3.stride(1),
            dx3.stride(0),
            dx3.stride(1),
            cos2.stride(0) if has_rope else 0,
            D=dim,
            HAS_W=has_w,
            NEED_DW=need_dw,
            HAS_ROPE=has_rope,
            ROWS_PER_CTA=_NORM_ROPE_BWD_ROWS,
            num_warps=_NORM_ROPE_BWD_WARPS,
        )
        dx = dx3.view(ctx.orig_shape) if need_dx else None
        dw = dw_part.sum(dim=0).to(weight.dtype) if need_dw else None
        return dx, dw, None, None, None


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
    post = (x * rstd_x * w_post).to(tl.bfloat16).to(tl.float32)
    res = tl.load(RES_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    h = (res + post).to(tl.bfloat16)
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
        hr = (hn.to(tl.bfloat16).to(tl.float32) * wr * ROOT_SIZE).to(tl.bfloat16)
        tl.store(HR_ptr + row * D + offs, hr, mask=mask)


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
    t_start = blk * ROWS_PER_CTA
    t_end = tl.minimum(t_start + ROWS_PER_CTA, T)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    w_post = tl.load(W_POST_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    w1 = tl.load(W_PRE1_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    w2 = tl.load(W_PRE2_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    dw_post = tl.zeros([BLOCK_D], dtype=tl.float32)
    dw1 = tl.zeros([BLOCK_D], dtype=tl.float32)
    dw2 = tl.zeros([BLOCK_D], dtype=tl.float32)
    if HAS_ROUTER:
        wr_eff = (
            tl.load(W_RTR_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32) * ROOT_SIZE
        )
        dwr = tl.zeros([BLOCK_D], dtype=tl.float32)

    for t in range(t_start, t_end):
        h = tl.load(H_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
        rstd_h = tl.load(RSTD_H_ptr + t)
        hn = h * rstd_h
        dh1 = tl.load(DH1_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
        dh2 = tl.load(DH2_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
        dw1 += dh1 * hn
        dw2 += dh2 * hn
        dyw_h = dh1 * w1 + dh2 * w2
        if HAS_ROUTER:
            dhr = tl.load(DHR_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
            dwr += dhr * (hn * ROOT_SIZE)
            dyw_h += dhr * wr_eff
        c_h = tl.sum(dyw_h * hn, axis=0) / D
        dh_from_pre = (dyw_h - hn * c_h) * rstd_h
        dh_total = tl.load(DH_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32) + dh_from_pre
        tl.store(DRES_ptr + t * D + offs, dh_total.to(tl.bfloat16), mask=mask)

        x = tl.load(X_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
        rstd_x = tl.load(RSTD_X_ptr + t)
        xn = x * rstd_x
        dw_post += dh_total * xn
        dyw_x = dh_total * w_post
        c_x = tl.sum(dyw_x * xn, axis=0) / D
        dx = (dyw_x - xn * c_x) * rstd_x
        tl.store(DX_ptr + t * D + offs, dx.to(tl.bfloat16), mask=mask)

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
    w1 = tl.load(W1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(W2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(W_OUT_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    scalar = tl.load(SCALAR_ptr).to(tl.float32)

    r1 = tl.math.rsqrt(tl.sum(x1 * x1, axis=0) / D + EPS)
    r2 = tl.math.rsqrt(tl.sum(x2 * x2, axis=0) / D + EPS)
    h1 = (x1 * r1 * w1).to(tl.bfloat16).to(tl.float32)
    h2 = (x2 * r2 * w2).to(tl.bfloat16).to(tl.float32)
    hsum = (h1 + h2).to(tl.bfloat16).to(tl.float32)
    r3 = tl.math.rsqrt(tl.sum(hsum * hsum, axis=0) / D + EPS)
    h3 = (hsum * r3 * w3).to(tl.bfloat16).to(tl.float32)
    res = tl.load(RES_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    out = ((res + h3).to(tl.bfloat16).to(tl.float32) * scalar).to(tl.bfloat16)

    tl.store(OUT_ptr + row * D + offs, out, mask=mask)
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
    t_start = blk * ROWS_PER_CTA
    t_end = tl.minimum(t_start + ROWS_PER_CTA, T)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    w1 = tl.load(W1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(W2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(W3_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    scalar = tl.load(SCALAR_ptr).to(tl.float32)

    dw1 = tl.zeros([BLOCK_D], dtype=tl.float32)
    dw2 = tl.zeros([BLOCK_D], dtype=tl.float32)
    dw3 = tl.zeros([BLOCK_D], dtype=tl.float32)
    dscalar = 0.0

    for t in range(t_start, t_end):
        do = tl.load(DO_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
        res = tl.load(RES_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(X1_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(X2_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
        r1 = tl.load(R1_ptr + t)
        r2 = tl.load(R2_ptr + t)
        r3 = tl.load(R3_ptr + t)

        x1n = x1 * r1
        x2n = x2 * r2
        h1 = (x1n * w1).to(tl.bfloat16).to(tl.float32)
        h2 = (x2n * w2).to(tl.bfloat16).to(tl.float32)
        hsum = (h1 + h2).to(tl.bfloat16).to(tl.float32)
        h3n = hsum * r3
        h3 = (h3n * w3).to(tl.bfloat16).to(tl.float32)
        pre_scale = (res + h3).to(tl.bfloat16).to(tl.float32)

        dscalar += tl.sum(do * pre_scale, axis=0)
        dpre = do * scalar
        tl.store(DRES_ptr + t * D + offs, dpre.to(tl.bfloat16), mask=mask)

        dw3 += dpre * h3n
        dyw3 = dpre * w3
        c3 = tl.sum(dyw3 * h3n, axis=0) / D
        dhsum = (dyw3 - h3n * c3) * r3

        dw1 += dhsum * x1n
        dyw1 = dhsum * w1
        c1 = tl.sum(dyw1 * x1n, axis=0) / D
        tl.store(DX1_ptr + t * D + offs, ((dyw1 - x1n * c1) * r1).to(tl.bfloat16), mask=mask)

        dw2 += dhsum * x2n
        dyw2 = dhsum * w2
        c2 = tl.sum(dyw2 * x2n, axis=0) / D
        tl.store(DX2_ptr + t * D + offs, ((dyw2 - x2n * c2) * r2).to(tl.bfloat16), mask=mask)

    tl.store(DW1_part + blk * D + offs, dw1, mask=mask)
    tl.store(DW2_part + blk * D + offs, dw2, mask=mask)
    tl.store(DW3_part + blk * D + offs, dw3, mask=mask)
    tl.store(DSCALAR_part + blk, dscalar)


class _FusedPostAttnDualPrenorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        attn_out: torch.Tensor,
        w_post: torch.Tensor,
        w_pre1: torch.Tensor,
        w_pre2: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = residual.shape
        dim = orig_shape[-1]
        res2 = residual.reshape(-1, dim).contiguous()
        x2 = attn_out.reshape(-1, dim).contiguous()
        total = res2.shape[0]
        h = torch.empty_like(res2)
        h1 = torch.empty_like(res2)
        h2 = torch.empty_like(res2)
        if total == 0:
            ctx.save_for_backward(x2, h, w_post, w_pre1, w_pre2, x2, x2)
            ctx.orig_shape = orig_shape
            return h.view(orig_shape), h1.view(orig_shape), h2.view(orig_shape)

        rstd_x = torch.empty(total, device=res2.device, dtype=torch.float32)
        rstd_h = torch.empty(total, device=res2.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(dim)
        _post_attn_add_dual_prenorm_fwd_kernel[(total,)](
            res2,
            x2,
            w_post,
            w_pre1,
            w_pre2,
            w_pre1,
            h,
            h1,
            h2,
            h2,
            rstd_x,
            rstd_h,
            total,
            1.0,
            EPS=eps,
            D=dim,
            BLOCK_D=block_d,
            HAS_ROUTER=False,
            num_warps=_SANDWICH_FWD_WARPS,
        )
        if any(ctx.needs_input_grad[:5]):
            ctx.save_for_backward(x2, h, w_post, w_pre1, w_pre2, rstd_x, rstd_h)
            ctx.orig_shape = orig_shape
        return h.view(orig_shape), h1.view(orig_shape), h2.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_h: torch.Tensor, grad_h1: torch.Tensor, grad_h2: torch.Tensor):
        x2, h, w_post, w_pre1, w_pre2, rstd_x, rstd_h = ctx.saved_tensors
        total, dim = x2.shape
        need = ctx.needs_input_grad[:5]
        if total == 0:
            return (
                torch.empty(ctx.orig_shape, device=x2.device, dtype=x2.dtype) if need[0] else None,
                torch.empty(ctx.orig_shape, device=x2.device, dtype=x2.dtype) if need[1] else None,
                torch.zeros_like(w_post) if need[2] else None,
                torch.zeros_like(w_pre1) if need[3] else None,
                torch.zeros_like(w_pre2) if need[4] else None,
                None,
            )

        dh = grad_h.reshape(total, dim).contiguous() if grad_h is not None else torch.zeros_like(x2)
        dh1 = grad_h1.reshape(total, dim).contiguous() if grad_h1 is not None else torch.zeros_like(x2)
        dh2 = grad_h2.reshape(total, dim).contiguous() if grad_h2 is not None else torch.zeros_like(x2)
        dres = torch.empty_like(x2)
        dx = torch.empty_like(x2)
        n_blks = triton.cdiv(total, _SANDWICH_BWD_ROWS)
        dw_post_part = torch.empty((n_blks, dim), device=x2.device, dtype=torch.float32)
        dw_pre1_part = torch.empty((n_blks, dim), device=x2.device, dtype=torch.float32)
        dw_pre2_part = torch.empty((n_blks, dim), device=x2.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(dim)
        _post_attn_add_dual_prenorm_bwd_kernel[(n_blks,)](
            x2,
            h,
            w_post,
            w_pre1,
            w_pre2,
            w_pre1,
            rstd_x,
            rstd_h,
            dh,
            dh1,
            dh2,
            dh2,
            dres,
            dx,
            dw_post_part,
            dw_pre1_part,
            dw_pre2_part,
            dw_pre2_part,
            total,
            1.0,
            D=dim,
            BLOCK_D=block_d,
            ROWS_PER_CTA=_SANDWICH_BWD_ROWS,
            HAS_ROUTER=False,
            num_warps=_SANDWICH_BWD_WARPS,
        )
        return (
            dres.view(ctx.orig_shape) if need[0] else None,
            dx.view(ctx.orig_shape) if need[1] else None,
            dw_post_part.sum(dim=0).to(w_post.dtype) if need[2] else None,
            dw_pre1_part.sum(dim=0).to(w_pre1.dtype) if need[3] else None,
            dw_pre2_part.sum(dim=0).to(w_pre2.dtype) if need[4] else None,
            None,
        )


class _FusedPostAttnQuadPrenorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        attn_out: torch.Tensor,
        w_post: torch.Tensor,
        w_pre1: torch.Tensor,
        w_pre2: torch.Tensor,
        w_router: torch.Tensor,
        root_size: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = residual.shape
        dim = orig_shape[-1]
        res2 = residual.reshape(-1, dim).contiguous()
        x2 = attn_out.reshape(-1, dim).contiguous()
        total = res2.shape[0]
        h = torch.empty_like(res2)
        h1 = torch.empty_like(res2)
        h2 = torch.empty_like(res2)
        hr = torch.empty_like(res2)
        if total == 0:
            ctx.save_for_backward(x2, h, w_post, w_pre1, w_pre2, w_router, x2, x2)
            ctx.orig_shape = orig_shape
            ctx.root_size = root_size
            return h.view(orig_shape), h1.view(orig_shape), h2.view(orig_shape), hr.view(orig_shape)

        rstd_x = torch.empty(total, device=res2.device, dtype=torch.float32)
        rstd_h = torch.empty(total, device=res2.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(dim)
        _post_attn_add_dual_prenorm_fwd_kernel[(total,)](
            res2,
            x2,
            w_post,
            w_pre1,
            w_pre2,
            w_router,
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
            BLOCK_D=block_d,
            HAS_ROUTER=True,
            num_warps=_SANDWICH_FWD_WARPS,
        )
        if any(ctx.needs_input_grad[:6]):
            ctx.save_for_backward(x2, h, w_post, w_pre1, w_pre2, w_router, rstd_x, rstd_h)
            ctx.orig_shape = orig_shape
            ctx.root_size = root_size
        return h.view(orig_shape), h1.view(orig_shape), h2.view(orig_shape), hr.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_h: torch.Tensor, grad_h1: torch.Tensor, grad_h2: torch.Tensor, grad_hr: torch.Tensor):
        x2, h, w_post, w_pre1, w_pre2, w_router, rstd_x, rstd_h = ctx.saved_tensors
        total, dim = x2.shape
        need = ctx.needs_input_grad[:6]
        if total == 0:
            return (
                torch.empty(ctx.orig_shape, device=x2.device, dtype=x2.dtype) if need[0] else None,
                torch.empty(ctx.orig_shape, device=x2.device, dtype=x2.dtype) if need[1] else None,
                torch.zeros_like(w_post) if need[2] else None,
                torch.zeros_like(w_pre1) if need[3] else None,
                torch.zeros_like(w_pre2) if need[4] else None,
                torch.zeros_like(w_router) if need[5] else None,
                None,
                None,
            )

        dh = grad_h.reshape(total, dim).contiguous() if grad_h is not None else torch.zeros_like(x2)
        dh1 = grad_h1.reshape(total, dim).contiguous() if grad_h1 is not None else torch.zeros_like(x2)
        dh2 = grad_h2.reshape(total, dim).contiguous() if grad_h2 is not None else torch.zeros_like(x2)
        dhr = grad_hr.reshape(total, dim).contiguous() if grad_hr is not None else torch.zeros_like(x2)
        dres = torch.empty_like(x2)
        dx = torch.empty_like(x2)
        n_blks = triton.cdiv(total, _SANDWICH_BWD_ROWS)
        dw_post_part = torch.empty((n_blks, dim), device=x2.device, dtype=torch.float32)
        dw_pre1_part = torch.empty((n_blks, dim), device=x2.device, dtype=torch.float32)
        dw_pre2_part = torch.empty((n_blks, dim), device=x2.device, dtype=torch.float32)
        dw_rtr_part = torch.empty((n_blks, dim), device=x2.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(dim)
        _post_attn_add_dual_prenorm_bwd_kernel[(n_blks,)](
            x2,
            h,
            w_post,
            w_pre1,
            w_pre2,
            w_router,
            rstd_x,
            rstd_h,
            dh,
            dh1,
            dh2,
            dhr,
            dres,
            dx,
            dw_post_part,
            dw_pre1_part,
            dw_pre2_part,
            dw_rtr_part,
            total,
            ctx.root_size,
            D=dim,
            BLOCK_D=block_d,
            ROWS_PER_CTA=_SANDWICH_BWD_ROWS,
            HAS_ROUTER=True,
            num_warps=_SANDWICH_BWD_WARPS,
        )
        return (
            dres.view(ctx.orig_shape) if need[0] else None,
            dx.view(ctx.orig_shape) if need[1] else None,
            dw_post_part.sum(dim=0).to(w_post.dtype) if need[2] else None,
            dw_pre1_part.sum(dim=0).to(w_pre1.dtype) if need[3] else None,
            dw_pre2_part.sum(dim=0).to(w_pre2.dtype) if need[4] else None,
            dw_rtr_part.sum(dim=0).to(w_router.dtype) if need[5] else None,
            None,
            None,
        )


class _FusedPostFfnDualNormScale(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        mlp_out: torch.Tensor,
        moe_out: torch.Tensor,
        w_ff1: torch.Tensor,
        w_ff2: torch.Tensor,
        w_ff_out: torch.Tensor,
        layer_scalar: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = residual.shape
        dim = orig_shape[-1]
        res2 = residual.reshape(-1, dim).contiguous()
        x1 = mlp_out.reshape(-1, dim).contiguous()
        x2 = moe_out.reshape(-1, dim).contiguous()
        total = res2.shape[0]
        out = torch.empty_like(res2)
        if total == 0:
            ctx.save_for_backward(res2, x1, x2, w_ff1, w_ff2, w_ff_out, layer_scalar, res2, res2, res2)
            ctx.orig_shape = orig_shape
            return out.view(orig_shape)

        r1 = torch.empty(total, device=res2.device, dtype=torch.float32)
        r2 = torch.empty(total, device=res2.device, dtype=torch.float32)
        r3 = torch.empty(total, device=res2.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(dim)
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
            BLOCK_D=block_d,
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
        dres = torch.empty_like(res2)
        dx1 = torch.empty_like(x1)
        dx2 = torch.empty_like(x2)
        n_blks = triton.cdiv(total, _SANDWICH_BWD_ROWS)
        dw1_part = torch.empty((n_blks, dim), device=res2.device, dtype=torch.float32)
        dw2_part = torch.empty((n_blks, dim), device=res2.device, dtype=torch.float32)
        dw3_part = torch.empty((n_blks, dim), device=res2.device, dtype=torch.float32)
        dscalar_part = torch.empty(n_blks, device=res2.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(dim)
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
            dw1_part,
            dw2_part,
            dw3_part,
            dscalar_part,
            total,
            D=dim,
            BLOCK_D=block_d,
            ROWS_PER_CTA=_SANDWICH_BWD_ROWS,
            num_warps=_SANDWICH_BWD_WARPS,
        )
        return (
            dres.view(ctx.orig_shape) if need[0] else None,
            dx1.view(ctx.orig_shape) if need[1] else None,
            dx2.view(ctx.orig_shape) if need[2] else None,
            dw1_part.sum(dim=0).to(w1.dtype) if need[3] else None,
            dw2_part.sum(dim=0).to(w2.dtype) if need[4] else None,
            dw3_part.sum(dim=0).to(w3.dtype) if need[5] else None,
            dscalar_part.sum().reshape_as(scalar).to(scalar.dtype) if need[6] else None,
            None,
        )


def fused_gemma4_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    """Single-load Triton RMSNorm for Gemma 4 bf16 hidden states (with or without scale weight)."""
    return _FusedGemma4RMSNorm.apply(x, weight, float(eps))


def fused_gemma4_norm_rope(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    """Single-load RMSNorm (+ full/proportional RoPE when ``cos``/``sin`` are given) over ``[..., H, D]`` bf16."""
    return _FusedGemma4NormRoPE.apply(x, weight, cos, sin, float(eps))


def fused_gemma4_post_attn_dual_prenorm(
    residual: torch.Tensor,
    attn_out: torch.Tensor,
    w_post_attn: torch.Tensor,
    w_pre_ff1: torch.Tensor,
    w_pre_ff2: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused ``h = res + rms_norm(attn_out, w_post)`` and dual pre-norms ``(h, rms_norm(h, w1), rms_norm(h, w2))``."""
    return _FusedPostAttnDualPrenorm.apply(residual, attn_out, w_post_attn, w_pre_ff1, w_pre_ff2, float(eps))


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
    return _FusedPostAttnQuadPrenorm.apply(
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
