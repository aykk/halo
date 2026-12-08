"""Fused Triton kernels for Gemma 4 RMSNorm, token-major QKV norm+RoPE (sliding and global ``k_eq_v`` ``w_k``-absorb),
zero-barrier router top-k, and MoE decoder-layer sandwich norms. All reductions run in fp32 on bf16 CUDA tensors.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_QKV_BWD_CTAS, _ROUTER_BWD_CTAS, _RMS_CTAS, _RMS_WARPS = 2048, 2048, 264, 8
_SANDWICH_FWD_WARPS, _PA_BWD_CTAS, _PA_BWD_WARPS, _PF_BWD_CTAS, _PF_BWD_WARPS = 4, 264, 16, 264, 4

MAX_SANDWICH_HIDDEN_SIZE = 8192
MAX_ROUTER_EXPERTS = 256
SUPPORTED_NORM_ROPE_HEAD_DIMS = (128, 256, 512)
SUPPORTED_ROUTER_TOPK = (1, 2, 4, 8, 16)


@triton.jit
def _ld(p, o, m):
    return tl.load(p + o, mask=m, other=0.0).to(tl.float32)


@triton.jit
def _ldf(p, o, m):
    return tl.load(p + o, mask=m, other=0.0, eviction_policy="evict_first").to(tl.float32)


@triton.jit
def _ldw(p, o, m):
    return tl.load(p + o, mask=m, other=0.0, eviction_policy="evict_last").to(tl.float32)


def _reduce_dw(dw_part: torch.Tensor, weights: tuple[torch.Tensor | None, ...], needs: tuple[bool, ...]):
    s = dw_part.sum(dim=1)
    if all(w is not None and w.dtype == weights[0].dtype for w, n in zip(weights, needs, strict=True) if n):
        c = s.to(weights[0].dtype)
        return tuple(
            c[i] if (w is not None and n) else None for i, (w, n) in enumerate(zip(weights, needs, strict=True))
        )
    return tuple(
        s[i].to(w.dtype) if (w is not None and n) else None
        for i, (w, n) in enumerate(zip(weights, needs, strict=True))
    )


def _empty_grads(needs, acts, ws, n_none: int):
    ga = [torch.empty(sh, device=t.device, dtype=t.dtype) if needs[i] else None for i, (sh, t) in enumerate(acts)]
    gw = [torch.zeros_like(w) if (w is not None and needs[len(acts) + i]) else None for i, w in enumerate(ws)]
    return (*ga, *gw, *((None,) * n_none))


@triton.jit
def _rmsnorm_fwd(X, W, Y, R, T, EPS: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, HAS_W: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row >= T:
        return
    o = tl.arange(0, BD)
    m = o < D
    x = _ld(X + row * D, o, m)
    r = tl.math.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
    tl.store(R + row, r)
    y = x * r * _ldw(W, o, m) if HAS_W else x * r
    tl.store(Y + row * D + o, y.to(tl.bfloat16), mask=m)


@triton.jit
def _rmsnorm_bwd(
    X, W, R, DY, DX, DW, T, D: tl.constexpr, BD: tl.constexpr, HAS_W: tl.constexpr, NEED_DW: tl.constexpr
):
    pid, nc = tl.program_id(0).to(tl.int64), tl.num_programs(0)
    o = tl.arange(0, BD)
    m = o < D
    if HAS_W:
        w = _ldw(W, o, m)
    if NEED_DW:
        dw = tl.zeros([BD], dtype=tl.float32)
    for row in range(pid, T, nc):
        x, dy, r = _ldf(X + row * D, o, m), _ldf(DY + row * D, o, m), tl.load(R + row)
        xn = x * r
        if NEED_DW:
            dw += dy * xn
        dyw = dy * w if HAS_W else dy
        dx = (dyw - xn * (tl.sum(dyw * xn, axis=0) / D)) * r
        tl.store(DX + row * D + o, dx.to(tl.bfloat16), mask=m, eviction_policy="evict_first")
    if NEED_DW:
        tl.store(DW + pid * D + o, dw, mask=m)


class _FusedGemma4RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
        sh, dim = x.shape, x.shape[-1]
        x2, has_w = x.reshape(-1, dim).contiguous(), weight is not None
        total, y = x2.shape[0], torch.empty_like(x2)
        if total == 0:
            ctx.save_for_backward(x2, weight, x2)
            ctx.meta = (sh, has_w)
            return y.view(sh)
        r = torch.empty(total, device=x2.device, dtype=torch.float32)
        _rmsnorm_fwd[(total,)](
            x2,
            weight if has_w else x2,
            y,
            r,
            total,
            float(eps),
            dim,
            triton.next_power_of_2(dim),
            has_w,
            num_warps=_RMS_WARPS,
        )
        if any(ctx.needs_input_grad[:2]):
            ctx.save_for_backward(x2, weight if has_w else None, r)
            ctx.meta = (sh, has_w)
        return y.view(sh)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x2, w, r = ctx.saved_tensors
        sh, has_w = ctx.meta
        total, dim = x2.shape
        need_dx, need_dw = ctx.needs_input_grad[0], has_w and ctx.needs_input_grad[1]
        if total == 0:
            return _empty_grads(ctx.needs_input_grad, ((sh, x2),), (w,), 1)
        dy2, dx, nc = grad_output.reshape(total, dim).contiguous(), torch.empty_like(x2), min(total, _RMS_CTAS)
        dw_p = torch.empty((nc, dim), device=x2.device, dtype=torch.float32) if need_dw else dx
        _rmsnorm_bwd[(nc,)](
            x2,
            w if has_w else x2,
            r,
            dy2,
            dx,
            dw_p,
            total,
            dim,
            triton.next_power_of_2(dim),
            has_w,
            need_dw,
            num_warps=_RMS_WARPS,
        )
        return dx.view(sh) if need_dx else None, dw_p.sum(dim=0).to(w.dtype) if need_dw else None, None


@triton.jit
def _rope_heads_fwd(X, W, OUT, R, r_off, t, H, c1, s1, c2, s2, eps, oh, D: tl.constexpr, HALF: tl.constexpr):
    w1 = tl.load(W + oh, eviction_policy="evict_last").to(tl.float32)
    w2 = tl.load(W + HALF + oh, eviction_policy="evict_last").to(tl.float32)
    for h in range(H):
        off = (t * H + h) * D
        x1, x2 = tl.load(X + off + oh).to(tl.float32), tl.load(X + off + HALF + oh).to(tl.float32)
        r = tl.math.rsqrt(tl.sum(x1 * x1 + x2 * x2, axis=0) / D + eps)
        tl.store(R + r_off + h, r)
        y1, y2 = x1 * r * w1, x2 * r * w2
        tl.store(OUT + off + oh, (y1 * c1 - y2 * s1).to(tl.bfloat16))
        tl.store(OUT + off + HALF + oh, (y2 * c2 + y1 * s2).to(tl.bfloat16))


@triton.jit(do_not_specialize=["T", "HQ", "HK"])
def _qkv_fwd(Q, K, V, WQ, WK, COS, SIN, OQ, OK, OV, R, T, HQ, HK, EQ, EK, EV, D: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    HALF: tl.constexpr = D // 2
    oh, od, r_row = tl.arange(0, HALF), tl.arange(0, D), t * (HQ + 2 * HK)
    cb, sb = COS + t * D, SIN + t * D
    c1, s1 = tl.load(cb + oh).to(tl.float32), tl.load(sb + oh).to(tl.float32)
    c2, s2 = tl.load(cb + HALF + oh).to(tl.float32), tl.load(sb + HALF + oh).to(tl.float32)
    _rope_heads_fwd(Q, WQ, OQ, R, r_row, t, HQ, c1, s1, c2, s2, EQ, oh, D, HALF)
    _rope_heads_fwd(K, WK, OK, R, r_row + HQ, t, HK, c1, s1, c2, s2, EK, oh, D, HALF)
    for h in range(HK):
        off = (t * HK + h) * D
        x = tl.load(V + off + od).to(tl.float32)
        r = tl.math.rsqrt(tl.sum(x * x, axis=0) / D + EV)
        tl.store(R + r_row + HQ + HK + h, r)
        tl.store(OV + off + od, (x * r).to(tl.bfloat16))


@triton.jit
def _rope_heads_bwd(
    X,
    DO,
    DX,
    R,
    r_off,
    t,
    H,
    w1,
    w2,
    c1,
    s1,
    c2,
    s2,
    dw1,
    dw2,
    oh,
    D: tl.constexpr,
    HALF: tl.constexpr,
    NW: tl.constexpr,
):
    for h in range(H):
        off, r = (t * H + h) * D, tl.load(R + r_off + h)
        do1, do2 = tl.load(DO + off + oh).to(tl.float32), tl.load(DO + off + HALF + oh).to(tl.float32)
        dy1, dy2 = do1 * c1 + do2 * s2, do2 * c2 - do1 * s1
        yn1, yn2 = tl.load(X + off + oh).to(tl.float32) * r, tl.load(X + off + HALF + oh).to(tl.float32) * r
        if NW:
            dw1, dw2 = dw1 + dy1 * yn1, dw2 + dy2 * yn2
        g1, g2 = dy1 * w1, dy2 * w2
        dot = tl.sum(g1 * yn1 + g2 * yn2, axis=0) / D
        tl.store(DX + off + oh, ((g1 - yn1 * dot) * r).to(tl.bfloat16))
        tl.store(DX + off + HALF + oh, ((g2 - yn2 * dot) * r).to(tl.bfloat16))
    return dw1, dw2


@triton.jit(do_not_specialize=["T", "HQ", "HK"])
def _qkv_bwd(
    Q,
    K,
    V,
    WQ,
    WK,
    COS,
    SIN,
    R,
    DOQ,
    DOK,
    DOV,
    DQ,
    DK,
    DV,
    DW,
    T,
    HQ,
    HK,
    D: tl.constexpr,
    NWQ: tl.constexpr,
    NWK: tl.constexpr,
):
    pid, nc = tl.program_id(0).to(tl.int64), tl.num_programs(0)
    HALF: tl.constexpr = D // 2
    oh, od = tl.arange(0, HALF), tl.arange(0, D)
    wq1, wq2 = (
        tl.load(WQ + oh, eviction_policy="evict_last").to(tl.float32),
        tl.load(WQ + HALF + oh, eviction_policy="evict_last").to(tl.float32),
    )
    wk1, wk2 = (
        tl.load(WK + oh, eviction_policy="evict_last").to(tl.float32),
        tl.load(WK + HALF + oh, eviction_policy="evict_last").to(tl.float32),
    )
    dwq1, dwq2 = tl.zeros([HALF], dtype=tl.float32), tl.zeros([HALF], dtype=tl.float32)
    dwk1, dwk2 = tl.zeros([HALF], dtype=tl.float32), tl.zeros([HALF], dtype=tl.float32)
    for t in range(pid, T, nc):
        cb, sb, r_row = COS + t * D, SIN + t * D, t * (HQ + 2 * HK)
        c1, s1 = tl.load(cb + oh).to(tl.float32), tl.load(sb + oh).to(tl.float32)
        c2, s2 = tl.load(cb + HALF + oh).to(tl.float32), tl.load(sb + HALF + oh).to(tl.float32)
        dwq1, dwq2 = _rope_heads_bwd(
            Q, DOQ, DQ, R, r_row, t, HQ, wq1, wq2, c1, s1, c2, s2, dwq1, dwq2, oh, D, HALF, NWQ
        )
        dwk1, dwk2 = _rope_heads_bwd(
            K, DOK, DK, R, r_row + HQ, t, HK, wk1, wk2, c1, s1, c2, s2, dwk1, dwk2, oh, D, HALF, NWK
        )
        for h in range(HK):
            off, r = (t * HK + h) * D, tl.load(R + r_row + HQ + HK + h)
            yn, dy = tl.load(V + off + od).to(tl.float32) * r, tl.load(DOV + off + od).to(tl.float32)
            tl.store(DV + off + od, ((dy - yn * (tl.sum(dy * yn, axis=0) / D)) * r).to(tl.bfloat16))
    if NWQ:
        tl.store(DW + pid * D + oh, dwq1)
        tl.store(DW + pid * D + HALF + oh, dwq2)
    if NWK:
        tl.store(DW + (nc + pid) * D + oh, dwk1)
        tl.store(DW + (nc + pid) * D + HALF + oh, dwk2)


class _FusedGemma4QKVNormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, w_q, w_k, cos, sin, eps_q: float, eps_k: float, eps_v: float):
        q_sh, k_sh = q.shape, k.shape
        hq, hk, dim = q_sh[-2], k_sh[-2], q_sh[-1]
        q3, k3, v3 = (
            q.reshape(-1, hq, dim).contiguous(),
            k.reshape(-1, hk, dim).contiguous(),
            v.reshape(-1, hk, dim).contiguous(),
        )
        total, oq, ok, ov = q3.shape[0], torch.empty_like(q3), torch.empty_like(k3), torch.empty_like(v3)
        if total == 0:
            ctx.save_for_backward(q3, k3, v3, w_q, w_k, q3, q3, q3)
            ctx.shapes = (q_sh, k_sh)
            return oq.view(q_sh), ok.view(k_sh), ov.view(k_sh)
        r_all = torch.empty((total, hq + 2 * hk), device=q.device, dtype=torch.float32)
        cos2, sin2 = cos.reshape(total, dim).contiguous(), sin.reshape(total, dim).contiguous()
        _qkv_fwd[(total,)](
            q3,
            k3,
            v3,
            w_q,
            w_k,
            cos2,
            sin2,
            oq,
            ok,
            ov,
            r_all,
            total,
            hq,
            hk,
            float(eps_q),
            float(eps_k),
            float(eps_v),
            dim,
            num_warps=1,
        )
        if any(ctx.needs_input_grad[:5]):
            ctx.save_for_backward(q3, k3, v3, w_q, w_k, cos2, sin2, r_all)
            ctx.shapes = (q_sh, k_sh)
        return oq.view(q_sh), ok.view(k_sh), ov.view(k_sh)

    @staticmethod
    def backward(ctx, grad_q, grad_k, grad_v):
        q3, k3, v3, w_q, w_k, cos2, sin2, r_all = ctx.saved_tensors
        q_sh, k_sh = ctx.shapes
        total, hq, dim = q3.shape
        hk, need = k3.shape[1], ctx.needs_input_grad[:5]
        if total == 0:
            return _empty_grads(ctx.needs_input_grad, ((q_sh, q3), (k_sh, k3), (k_sh, v3)), (w_q, w_k), 5)
        doq = grad_q.reshape(total, hq, dim).contiguous() if grad_q is not None else torch.zeros_like(q3)
        dok = grad_k.reshape(total, hk, dim).contiguous() if grad_k is not None else torch.zeros_like(k3)
        dov = grad_v.reshape(total, hk, dim).contiguous() if grad_v is not None else torch.zeros_like(v3)
        dq, dk, dv, nc = torch.empty_like(q3), torch.empty_like(k3), torch.empty_like(v3), min(total, _QKV_BWD_CTAS)
        dw_p = torch.empty((2, nc, dim), device=q3.device, dtype=torch.float32) if (need[3] or need[4]) else dq
        _qkv_bwd[(nc,)](
            q3,
            k3,
            v3,
            w_q,
            w_k,
            cos2,
            sin2,
            r_all,
            doq,
            dok,
            dov,
            dq,
            dk,
            dv,
            dw_p,
            total,
            hq,
            hk,
            dim,
            need[3],
            need[4],
            num_warps=1,
        )
        dwq, dwk = _reduce_dw(dw_p, (w_q, w_k), (need[3], need[4])) if (need[3] or need[4]) else (None, None)
        return (
            dq.view(q_sh) if need[0] else None,
            dk.view(k_sh) if need[1] else None,
            dv.view(k_sh) if need[2] else None,
            dwq,
            dwk,
            None,
            None,
            None,
            None,
            None,
        )


@triton.jit(do_not_specialize=["T", "HQ", "HK"])
def _keqv_fwd(Q, K, WQ, WK, COS, SIN, QW, KR, VP, R, T, HQ, HK, EQ, EK):
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    o64, o512, r_row = tl.arange(0, 64), tl.arange(0, 512), t * (HQ + HK)
    p512 = tl.where((o512 >= 64) & (o512 < 128), o512 + 192, tl.where((o512 >= 256) & (o512 < 320), o512 - 192, o512))
    wq0, wq1 = (
        tl.load(WQ + o64, eviction_policy="evict_last").to(tl.float32),
        tl.load(WQ + 256 + o64, eviction_policy="evict_last").to(tl.float32),
    )
    wk0, wk1 = (
        tl.load(WK + o64, eviction_policy="evict_last").to(tl.float32),
        tl.load(WK + 256 + o64, eviction_policy="evict_last").to(tl.float32),
    )
    we_p = tl.load(WQ + p512, eviction_policy="evict_last").to(tl.float32) * tl.load(
        WK + p512, eviction_policy="evict_last"
    ).to(tl.float32)
    cp, sp = COS + t * 512, SIN + t * 512
    c0, s0 = tl.load(cp + o64).to(tl.float32), tl.load(sp + o64).to(tl.float32)
    c1, s1 = tl.load(cp + 256 + o64).to(tl.float32), tl.load(sp + 256 + o64).to(tl.float32)
    for h in range(HQ):
        base = (t * HQ + h) * 512
        qp, op = Q + base, QW + base
        x = tl.load(qp + p512).to(tl.float32)
        r = tl.math.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 512.0) + EQ)
        tl.store(R + r_row + h, r)
        r0, r1 = tl.load(qp + o64).to(tl.float32) * r * wq0, tl.load(qp + 256 + o64).to(tl.float32) * r * wq1
        tl.store(op + o64, (r0 * c0 - r1 * s0).to(tl.bfloat16))
        tl.store(op + 64 + o64, (r1 * c1 + r0 * s1).to(tl.bfloat16))
        tl.store(op + o512, (x * r * we_p).to(tl.bfloat16), mask=o512 >= 128)
    for h in range(HK):
        base = (t * HK + h) * 512
        kp, krp = K + base, KR + (t * HK + h) * 128
        x = tl.load(kp + p512).to(tl.float32)
        r = tl.math.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 512.0) + EK)
        tl.store(R + r_row + HQ + h, r)
        r0, r1 = tl.load(kp + o64).to(tl.float32) * r * wk0, tl.load(kp + 256 + o64).to(tl.float32) * r * wk1
        tl.store(krp + o64, (r0 * c0 - r1 * s0).to(tl.bfloat16))
        tl.store(krp + 64 + o64, (r1 * c1 + r0 * s1).to(tl.bfloat16))
        tl.store(VP + base + o512, (x * r).to(tl.bfloat16))


@triton.jit
def _keqv_store_dx(dxp, g0, g1, gp, nr0, nr1, xn, r, o64, o512, p512):
    dot = (tl.sum(g0 * nr0 + g1 * nr1, axis=0) + tl.sum(tl.where(o512 >= 128, gp * xn, 0.0), axis=0)) * (1.0 / 512.0)
    tl.store(dxp + p512, ((gp - xn * dot) * r).to(tl.bfloat16), mask=o512 >= 128)
    tl.store(dxp + o64, ((g0 - nr0 * dot) * r).to(tl.bfloat16))
    tl.store(dxp + 256 + o64, ((g1 - nr1 * dot) * r).to(tl.bfloat16))


@triton.jit(do_not_specialize=["T", "HQ", "HK"])
def _keqv_bwd(Q, K, WQ, WK, COS, SIN, R, dQW, dKR, dVP, dQ, dK, DW, T, HQ, HK, NWQ: tl.constexpr, NWK: tl.constexpr):
    pid, nc = tl.program_id(0).to(tl.int64), tl.num_programs(0)
    o64, o512 = tl.arange(0, 64), tl.arange(0, 512)
    p512 = tl.where((o512 >= 64) & (o512 < 128), o512 + 192, tl.where((o512 >= 256) & (o512 < 320), o512 - 192, o512))
    wq0, wq1 = (
        tl.load(WQ + o64, eviction_policy="evict_last").to(tl.float32),
        tl.load(WQ + 256 + o64, eviction_policy="evict_last").to(tl.float32),
    )
    wk0, wk1 = (
        tl.load(WK + o64, eviction_policy="evict_last").to(tl.float32),
        tl.load(WK + 256 + o64, eviction_policy="evict_last").to(tl.float32),
    )
    wq_p, wk_p = (
        tl.load(WQ + p512, eviction_policy="evict_last").to(tl.float32),
        tl.load(WK + p512, eviction_policy="evict_last").to(tl.float32),
    )
    we_p = wq_p * wk_p
    dwq0, dwq1, dwq_u = (
        tl.zeros([64], dtype=tl.float32),
        tl.zeros([64], dtype=tl.float32),
        tl.zeros([512], dtype=tl.float32),
    )
    dwk0, dwk1, dwk_u = (
        tl.zeros([64], dtype=tl.float32),
        tl.zeros([64], dtype=tl.float32),
        tl.zeros([512], dtype=tl.float32),
    )
    for t in range(pid, T, nc):
        cp, sp, r_row = COS + t * 512, SIN + t * 512, t * (HQ + HK)
        c0, s0 = tl.load(cp + o64).to(tl.float32), tl.load(sp + o64).to(tl.float32)
        c1, s1 = tl.load(cp + 256 + o64).to(tl.float32), tl.load(sp + 256 + o64).to(tl.float32)
        for h in range(HQ):
            base, r = (t * HQ + h) * 512, tl.load(R + r_row + h)
            qp, dop = Q + base, dQW + base
            xn = tl.load(qp + p512).to(tl.float32) * r
            nr0, nr1 = tl.load(qp + o64).to(tl.float32) * r, tl.load(qp + 256 + o64).to(tl.float32) * r
            dr0, dr1 = tl.load(dop + o64).to(tl.float32), tl.load(dop + 64 + o64).to(tl.float32)
            dy0, dy1, do_p = dr0 * c0 + dr1 * s1, dr1 * c1 - dr0 * s0, tl.load(dop + o512).to(tl.float32)
            if NWQ:
                dwq0, dwq1, dwq_u = dwq0 + dy0 * nr0, dwq1 + dy1 * nr1, dwq_u + do_p * xn * wk_p
            if NWK:
                dwk_u += do_p * xn * wq_p
            _keqv_store_dx(dQ + base, dy0 * wq0, dy1 * wq1, do_p * we_p, nr0, nr1, xn, r, o64, o512, p512)
        for h in range(HK):
            base, r = (t * HK + h) * 512, tl.load(R + r_row + HQ + h)
            kp, dkrp, dvpp = K + base, dKR + (t * HK + h) * 128, dVP + base
            xn = tl.load(kp + p512).to(tl.float32) * r
            nr0, nr1 = tl.load(kp + o64).to(tl.float32) * r, tl.load(kp + 256 + o64).to(tl.float32) * r
            dr0, dr1 = tl.load(dkrp + o64).to(tl.float32), tl.load(dkrp + 64 + o64).to(tl.float32)
            dy0, dy1 = dr0 * c0 + dr1 * s1, dr1 * c1 - dr0 * s0
            if NWK:
                dwk0, dwk1 = dwk0 + dy0 * nr0, dwk1 + dy1 * nr1
            g0, g1 = (
                dy0 * wk0 + tl.load(dvpp + o64).to(tl.float32),
                dy1 * wk1 + tl.load(dvpp + 64 + o64).to(tl.float32),
            )
            _keqv_store_dx(dK + base, g0, g1, tl.load(dvpp + o512).to(tl.float32), nr0, nr1, xn, r, o64, o512, p512)
    if NWQ:
        p0 = DW + pid * 512
        tl.store(p0 + p512, dwq_u, mask=o512 >= 128)
        tl.store(p0 + o64, dwq0)
        tl.store(p0 + 256 + o64, dwq1)
    if NWK:
        p1 = DW + (nc + pid) * 512
        tl.store(p1 + p512, dwk_u, mask=o512 >= 128)
        tl.store(p1 + o64, dwk0)
        tl.store(p1 + 256 + o64, dwk1)


class _FusedGemma4KeqvQKVNormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, w_q, w_k, cos, sin, eps_q: float, eps_k: float):
        q_sh, k_sh = q.shape, k.shape
        hq, hk = q_sh[-2], k_sh[-2]
        q3, k3 = q.reshape(-1, hq, 512).contiguous(), k.reshape(-1, hk, 512).contiguous()
        total, kr_sh = q3.shape[0], (*k_sh[:-1], 128)
        qw, kr, vp = (
            torch.empty_like(q3),
            torch.empty((total, hk, 128), device=k.device, dtype=k.dtype),
            torch.empty_like(k3),
        )
        if total == 0:
            ctx.save_for_backward(q3, k3, w_q, w_k, q3, q3, q3)
            ctx.shapes = (q_sh, k_sh)
            return qw.view(q_sh), kr.view(kr_sh), vp.view(k_sh)
        r_all = torch.empty((total, hq + hk), device=q.device, dtype=torch.float32)
        cos2, sin2 = cos.reshape(total, 512).contiguous(), sin.reshape(total, 512).contiguous()
        _keqv_fwd[(total,)](
            q3, k3, w_q, w_k, cos2, sin2, qw, kr, vp, r_all, total, hq, hk, float(eps_q), float(eps_k), num_warps=1
        )
        if any(ctx.needs_input_grad[:4]):
            ctx.save_for_backward(q3, k3, w_q, w_k, cos2, sin2, r_all)
            ctx.shapes = (q_sh, k_sh)
        return qw.view(q_sh), kr.view(kr_sh), vp.view(k_sh)

    @staticmethod
    def backward(ctx, grad_qw, grad_kr, grad_vp):
        q3, k3, w_q, w_k, cos2, sin2, r_all = ctx.saved_tensors
        q_sh, k_sh = ctx.shapes
        total, hq, _ = q3.shape
        hk, need = k3.shape[1], ctx.needs_input_grad[:4]
        if total == 0:
            return _empty_grads(ctx.needs_input_grad, ((q_sh, q3), (k_sh, k3)), (w_q, w_k), 4)
        dqw = grad_qw.reshape(total, hq, 512).contiguous() if grad_qw is not None else torch.zeros_like(q3)
        dkr = (
            grad_kr.reshape(total, hk, 128).contiguous()
            if grad_kr is not None
            else torch.zeros((total, hk, 128), device=k3.device, dtype=k3.dtype)
        )
        dvp = grad_vp.reshape(total, hk, 512).contiguous() if grad_vp is not None else torch.zeros_like(k3)
        dq, dk, nc = torch.empty_like(q3), torch.empty_like(k3), min(total, _QKV_BWD_CTAS)
        dw_p = torch.empty((2, nc, 512), device=q3.device, dtype=torch.float32) if (need[2] or need[3]) else dq
        _keqv_bwd[(nc,)](
            q3,
            k3,
            w_q,
            w_k,
            cos2,
            sin2,
            r_all,
            dqw,
            dkr,
            dvp,
            dq,
            dk,
            dw_p,
            total,
            hq,
            hk,
            need[2],
            need[3],
            num_warps=1,
        )
        dwq, dwk = _reduce_dw(dw_p, (w_q, w_k), (need[2], need[3])) if (need[2] or need[3]) else (None, None)
        return dq.view(q_sh) if need[0] else None, dk.view(k_sh) if need[1] else None, dwq, dwk, None, None, None, None


@triton.jit
def _router_fwd(SC, SCALE, PR, WT, IDX, SUMP, T, E: tl.constexpr, EP: tl.constexpr, K: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    o, ko = tl.arange(0, EP), tl.arange(0, K)
    m = o < E
    scale = _ldw(SCALE, o, m)
    s = tl.load(SC + t * E + o, mask=m, other=-float("inf")).to(tl.float32)
    ex = tl.where(m, tl.exp(s - tl.max(s, axis=0)), 0.0)
    p = ex / tl.sum(ex, axis=0)
    tl.store(PR + t * E + o, p, mask=m)
    rem, sump, oi, ov = tl.where(m, p, -1.0), 0.0, tl.zeros([K], dtype=tl.int64), tl.zeros([K], dtype=tl.float32)
    for k in tl.static_range(K):
        val, idx = tl.max(rem, axis=0, return_indices=True)
        sump += val
        hit = o == idx
        oi = tl.where(ko == k, idx.to(tl.int64), oi)
        ov = tl.where(ko == k, val * tl.sum(tl.where(hit, scale, 0.0), axis=0), ov)
        rem = tl.where(hit, -1.0, rem)
    tl.store(SUMP + t, sump)
    tl.store(IDX + t * K + ko, oi)
    tl.store(WT + t * K + ko, ov * (1.0 / sump))


@triton.jit
def _router_bwd(
    PR,
    SCALE,
    IDX,
    SUMP,
    GP,
    GW,
    GSC,
    GSCALE,
    T,
    HGP: tl.constexpr,
    HGW: tl.constexpr,
    NGSC: tl.constexpr,
    E: tl.constexpr,
    EP: tl.constexpr,
    K: tl.constexpr,
):
    pid, nc = tl.program_id(0).to(tl.int64), tl.num_programs(0)
    o = tl.arange(0, EP)
    m = o < E
    if HGW:
        scale = _ldw(SCALE, o, m)
    if NGSC:
        gsc_acc = tl.zeros([EP], dtype=tl.float32)
    for t in range(pid, T, nc):
        p = tl.load(PR + t * E + o, mask=m, other=0.0)
        gp = tl.load(GP + t * E + o, mask=m, other=0.0) if HGP else tl.zeros([EP], dtype=tl.float32)
        if HGW:
            inv_s, gw_sel, in_k = (
                1.0 / tl.load(SUMP + t),
                tl.zeros([EP], dtype=tl.float32),
                tl.zeros([EP], dtype=tl.int32),
            )
            for k in tl.static_range(K):
                hit = o == tl.load(IDX + t * K + k)
                in_k, gw_sel = tl.where(hit, 1, in_k), tl.where(hit, tl.load(GW + t * K + k), gw_sel)
            pn, sel = p * inv_s, in_k != 0
            if NGSC:
                gsc_acc += tl.where(sel, gw_sel * pn, 0.0)
            gs = tl.where(sel, gw_sel * scale, 0.0)
            gp = gp + tl.where(sel, (gs - tl.sum(gs * pn, axis=0)) * inv_s, 0.0)
        tl.store(GSC + t * E + o, (p * (gp - tl.sum(gp * p, axis=0))).to(tl.bfloat16), mask=m)
    if NGSC:
        tl.store(GSCALE + pid * E + o, gsc_acc, mask=m)


class _FusedGemma4RouterTopKScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int):
        sh, n_exp, top_k = scores.shape, scores.shape[-1], int(top_k)
        s2, prefix = scores.reshape(-1, n_exp).contiguous(), sh[:-1]
        total = s2.shape[0]
        probs = torch.empty((total, n_exp), device=s2.device, dtype=torch.float32)
        weights = torch.empty((total, top_k), device=s2.device, dtype=torch.float32)
        indices = torch.empty((total, top_k), device=s2.device, dtype=torch.int64)
        ctx.meta = (sh, top_k)
        ctx.mark_non_differentiable(indices)
        ctx.set_materialize_grads(False)
        if total == 0:
            ctx.save_for_backward(probs, per_expert_scale, indices, probs)
            return probs.view(*prefix, n_exp), weights.view(*prefix, top_k), indices.view(*prefix, top_k)
        sump = torch.empty((total,), device=s2.device, dtype=torch.float32)
        _router_fwd[(total,)](
            s2,
            per_expert_scale,
            probs,
            weights,
            indices,
            sump,
            total,
            n_exp,
            triton.next_power_of_2(n_exp),
            top_k,
            num_warps=1,
        )
        ctx.save_for_backward(probs, per_expert_scale, indices, sump)
        return probs.view(*prefix, n_exp), weights.view(*prefix, top_k), indices.view(*prefix, top_k)

    @staticmethod
    def backward(ctx, grad_probs, grad_weights, _grad_indices):
        probs, scale, indices, sump = ctx.saved_tensors
        sh, top_k = ctx.meta
        total, n_exp = probs.shape
        has_gp, has_gw = grad_probs is not None, grad_weights is not None
        need_gs, need_gsc = ctx.needs_input_grad[0] and (has_gp or has_gw), ctx.needs_input_grad[1] and has_gw
        if total == 0 or (not need_gs and not need_gsc):
            return (
                torch.zeros(sh, device=probs.device, dtype=torch.bfloat16) if need_gs else None,
                torch.zeros_like(scale) if need_gsc else None,
                None,
            )
        gp2 = grad_probs.reshape(total, n_exp).to(torch.float32).contiguous() if has_gp else probs
        gw2 = grad_weights.reshape(total, top_k).to(torch.float32).contiguous() if has_gw else probs
        gsc, nc = torch.empty((total, n_exp), device=probs.device, dtype=torch.bfloat16), min(total, _ROUTER_BWD_CTAS)
        gsc_p = torch.empty((nc, n_exp), device=probs.device, dtype=torch.float32) if need_gsc else gsc
        _router_bwd[(nc,)](
            probs,
            scale,
            indices,
            sump,
            gp2,
            gw2,
            gsc,
            gsc_p,
            total,
            has_gp,
            has_gw,
            need_gsc,
            n_exp,
            triton.next_power_of_2(n_exp),
            top_k,
            num_warps=1,
        )
        return gsc.view(sh) if need_gs else None, gsc_p.sum(dim=0).to(scale.dtype) if need_gsc else None, None


@triton.jit
def _post_attn_fwd(
    RES,
    X,
    WP,
    W1,
    W2,
    WR,
    H,
    H1,
    H2,
    HR,
    R,
    T,
    ROOT,
    EPS: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    HAS_R: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= T:
        return
    o = tl.arange(0, BD)
    m = o < D
    x = _ld(X + row * D, o, m)
    rx = tl.math.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
    h = (_ld(RES + row * D, o, m) + (x * rx * _ldw(WP, o, m)).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    tl.store(H + row * D + o, h, mask=m)
    tl.store(R + row, rx)
    hf = h.to(tl.float32)
    rh = tl.math.rsqrt(tl.sum(hf * hf, axis=0) / D + EPS)
    tl.store(R + T + row, rh)
    hn = hf * rh
    tl.store(H1 + row * D + o, (hn * _ldw(W1, o, m)).to(tl.bfloat16), mask=m)
    tl.store(H2 + row * D + o, (hn * _ldw(W2, o, m)).to(tl.bfloat16), mask=m)
    if HAS_R:
        tl.store(HR + row * D + o, (hn.to(tl.bfloat16).to(tl.float32) * _ldw(WR, o, m) * ROOT).to(tl.bfloat16), mask=m)


@triton.jit
def _post_attn_bwd(
    X,
    H,
    WP,
    W1,
    W2,
    WR,
    R,
    DH,
    DH1,
    DH2,
    DHR,
    DRES,
    DX,
    DW,
    T,
    ROOT,
    D: tl.constexpr,
    BD: tl.constexpr,
    HAS_R: tl.constexpr,
):
    pid, nc = tl.program_id(0).to(tl.int64), tl.num_programs(0)
    o = tl.arange(0, BD)
    m = o < D
    wp, w1, w2 = _ldw(WP, o, m), _ldw(W1, o, m), _ldw(W2, o, m)
    dwp, dw1, dw2 = (
        tl.zeros([BD], dtype=tl.float32),
        tl.zeros([BD], dtype=tl.float32),
        tl.zeros([BD], dtype=tl.float32),
    )
    if HAS_R:
        wr_eff, dwr = _ldw(WR, o, m) * ROOT, tl.zeros([BD], dtype=tl.float32)
    for t in range(pid, T, nc):
        rh = tl.load(R + T + t)
        hn, dh1, dh2 = _ldf(H + t * D, o, m) * rh, _ldf(DH1 + t * D, o, m), _ldf(DH2 + t * D, o, m)
        dw1, dw2, dyw = dw1 + dh1 * hn, dw2 + dh2 * hn, dh1 * w1 + dh2 * w2
        if HAS_R:
            dhr = _ldf(DHR + t * D, o, m)
            dwr, dyw = dwr + dhr * (hn * ROOT), dyw + dhr * wr_eff
        dh_tot = _ldf(DH + t * D, o, m) + (dyw - hn * (tl.sum(dyw * hn, axis=0) / D)) * rh
        tl.store(DRES + t * D + o, dh_tot.to(tl.bfloat16), mask=m, eviction_policy="evict_first")
        rx = tl.load(R + t)
        xn = _ldf(X + t * D, o, m) * rx
        dwp, dyw_x = dwp + dh_tot * xn, dh_tot * wp
        dx = (dyw_x - xn * (tl.sum(dyw_x * xn, axis=0) / D)) * rx
        tl.store(DX + t * D + o, dx.to(tl.bfloat16), mask=m, eviction_policy="evict_first")
    tl.store(DW + pid * D + o, dwp, mask=m)
    tl.store(DW + (nc + pid) * D + o, dw1, mask=m)
    tl.store(DW + (2 * nc + pid) * D + o, dw2, mask=m)
    if HAS_R:
        tl.store(DW + (3 * nc + pid) * D + o, dwr, mask=m)


@triton.jit
def _post_ffn_fwd(RES, X1, X2, W1, W2, W3, SC, OUT, R, T, EPS: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row >= T:
        return
    o = tl.arange(0, BD)
    m = o < D
    x1, x2 = _ld(X1 + row * D, o, m), _ld(X2 + row * D, o, m)
    r1, r2 = tl.math.rsqrt(tl.sum(x1 * x1, axis=0) / D + EPS), tl.math.rsqrt(tl.sum(x2 * x2, axis=0) / D + EPS)
    hsum = (
        (
            (x1 * r1 * _ldw(W1, o, m)).to(tl.bfloat16).to(tl.float32)
            + (x2 * r2 * _ldw(W2, o, m)).to(tl.bfloat16).to(tl.float32)
        )
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    r3 = tl.math.rsqrt(tl.sum(hsum * hsum, axis=0) / D + EPS)
    h3 = (hsum * r3 * _ldw(W3, o, m)).to(tl.bfloat16).to(tl.float32)
    out = (_ld(RES + row * D, o, m) + h3).to(tl.bfloat16).to(tl.float32) * tl.load(SC).to(tl.float32)
    tl.store(OUT + row * D + o, out.to(tl.bfloat16), mask=m)
    tl.store(R + row, r1)
    tl.store(R + T + row, r2)
    tl.store(R + 2 * T + row, r3)


@triton.jit
def _post_ffn_bwd(RES, X1, X2, W1, W2, W3, SC, R, DO, DRES, DX1, DX2, DW, DSC, T, D: tl.constexpr, BD: tl.constexpr):
    pid, nc = tl.program_id(0).to(tl.int64), tl.num_programs(0)
    o = tl.arange(0, BD)
    m = o < D
    w1, w2, w3, sc = _ldw(W1, o, m), _ldw(W2, o, m), _ldw(W3, o, m), tl.load(SC).to(tl.float32)
    dw1, dw2, dw3 = (
        tl.zeros([BD], dtype=tl.float32),
        tl.zeros([BD], dtype=tl.float32),
        tl.zeros([BD], dtype=tl.float32),
    )
    dsc = 0.0
    for t in range(pid, T, nc):
        do, res, x1, x2 = _ld(DO + t * D, o, m), _ld(RES + t * D, o, m), _ld(X1 + t * D, o, m), _ld(X2 + t * D, o, m)
        r1, r2, r3 = tl.load(R + t), tl.load(R + T + t), tl.load(R + 2 * T + t)
        x1n, x2n = x1 * r1, x2 * r2
        hsum = (
            ((x1n * w1).to(tl.bfloat16).to(tl.float32) + (x2n * w2).to(tl.bfloat16).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        h3n = hsum * r3
        h3 = (h3n * w3).to(tl.bfloat16).to(tl.float32)
        dsc += tl.sum(do * (res + h3).to(tl.bfloat16).to(tl.float32), axis=0)
        dpre = do * sc
        tl.store(DRES + t * D + o, dpre.to(tl.bfloat16), mask=m)
        dw3, dyw3 = dw3 + dpre * h3n, dpre * w3
        dhsum = (dyw3 - h3n * (tl.sum(dyw3 * h3n, axis=0) / D)) * r3
        dw1, dyw1 = dw1 + dhsum * x1n, dhsum * w1
        tl.store(DX1 + t * D + o, ((dyw1 - x1n * (tl.sum(dyw1 * x1n, axis=0) / D)) * r1).to(tl.bfloat16), mask=m)
        dw2, dyw2 = dw2 + dhsum * x2n, dhsum * w2
        tl.store(DX2 + t * D + o, ((dyw2 - x2n * (tl.sum(dyw2 * x2n, axis=0) / D)) * r2).to(tl.bfloat16), mask=m)
    tl.store(DW + pid * D + o, dw1, mask=m)
    tl.store(DW + (nc + pid) * D + o, dw2, mask=m)
    tl.store(DW + (2 * nc + pid) * D + o, dw3, mask=m)
    tl.store(DSC + pid, dsc)


class _FusedPostAttnPrenorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, attn_out, w_post, w_pre1, w_pre2, w_router, root_size: float, eps: float):
        sh, dim = residual.shape, residual.shape[-1]
        res2, x2 = residual.reshape(-1, dim).contiguous(), attn_out.reshape(-1, dim).contiguous()
        total, has_r = res2.shape[0], w_router is not None
        h, h1, h2 = torch.empty_like(res2), torch.empty_like(res2), torch.empty_like(res2)
        hr = torch.empty_like(res2) if has_r else h2
        outs = (h.view(sh), h1.view(sh), h2.view(sh))
        if total == 0:
            ctx.save_for_backward(x2, h, w_post, w_pre1, w_pre2, w_router, x2)
            ctx.meta = (sh, float(root_size), has_r)
            return (*outs, hr.view(sh)) if has_r else outs
        r_all = torch.empty((2, total), device=res2.device, dtype=torch.float32)
        _post_attn_fwd[(total,)](
            res2,
            x2,
            w_post,
            w_pre1,
            w_pre2,
            w_router if has_r else w_pre1,
            h,
            h1,
            h2,
            hr,
            r_all,
            total,
            float(root_size),
            float(eps),
            dim,
            triton.next_power_of_2(dim),
            has_r,
            num_warps=_SANDWICH_FWD_WARPS,
        )
        if any(ctx.needs_input_grad[:6]):
            ctx.save_for_backward(x2, h, w_post, w_pre1, w_pre2, w_router, r_all)
            ctx.meta = (sh, float(root_size), has_r)
        return (*outs, hr.view(sh)) if has_r else outs

    @staticmethod
    def backward(ctx, *grads):
        x2, h, w_post, w_pre1, w_pre2, w_router, r_all = ctx.saved_tensors
        sh, root_size, has_r = ctx.meta
        total, dim = x2.shape
        need = ctx.needs_input_grad[:6]
        if total == 0:
            return _empty_grads(
                ctx.needs_input_grad, ((sh, x2), (sh, x2)), (w_post, w_pre1, w_pre2, w_router if has_r else None), 2
            )
        dh, dh1, dh2 = (
            g.reshape(total, dim).contiguous() if g is not None else torch.zeros_like(x2) for g in grads[:3]
        )
        dhr = (
            (grads[3].reshape(total, dim).contiguous() if grads[3] is not None else torch.zeros_like(x2))
            if has_r
            else dh2
        )
        dres, dx, nc = torch.empty_like(x2), torch.empty_like(x2), min(total, _PA_BWD_CTAS)
        dw_p = torch.empty((4 if has_r else 3, nc, dim), device=x2.device, dtype=torch.float32)
        _post_attn_bwd[(nc,)](
            x2,
            h,
            w_post,
            w_pre1,
            w_pre2,
            w_router if has_r else w_pre1,
            r_all,
            dh,
            dh1,
            dh2,
            dhr,
            dres,
            dx,
            dw_p,
            total,
            root_size,
            dim,
            triton.next_power_of_2(dim),
            has_r,
            num_warps=_PA_BWD_WARPS,
        )
        ws = (w_post, w_pre1, w_pre2, w_router) if has_r else (w_post, w_pre1, w_pre2)
        dws = _reduce_dw(dw_p, ws, need[2 : 2 + len(ws)])
        return (
            dres.view(sh) if need[0] else None,
            dx.view(sh) if need[1] else None,
            *dws,
            *((None,) if not has_r else ()),
            None,
            None,
        )


class _FusedPostFfnDualNormScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, mlp_out, moe_out, w_ff1, w_ff2, w_ff_out, layer_scalar, eps: float):
        sh, dim = residual.shape, residual.shape[-1]
        res2, x1, x2 = (t.reshape(-1, dim).contiguous() for t in (residual, mlp_out, moe_out))
        total, out = res2.shape[0], torch.empty_like(res2)
        if total == 0:
            ctx.save_for_backward(res2, x1, x2, w_ff1, w_ff2, w_ff_out, layer_scalar, res2)
            ctx.sh = sh
            return out.view(sh)
        r_all = torch.empty((3, total), device=res2.device, dtype=torch.float32)
        _post_ffn_fwd[(total,)](
            res2,
            x1,
            x2,
            w_ff1,
            w_ff2,
            w_ff_out,
            layer_scalar,
            out,
            r_all,
            total,
            float(eps),
            dim,
            triton.next_power_of_2(dim),
            num_warps=_SANDWICH_FWD_WARPS,
        )
        if any(ctx.needs_input_grad[:7]):
            ctx.save_for_backward(res2, x1, x2, w_ff1, w_ff2, w_ff_out, layer_scalar, r_all)
            ctx.sh = sh
        return out.view(sh)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        res2, x1, x2, w1, w2, w3, sc, r_all = ctx.saved_tensors
        total, dim = res2.shape
        need = ctx.needs_input_grad[:7]
        if total == 0:
            return _empty_grads(
                ctx.needs_input_grad, ((ctx.sh, res2), (ctx.sh, x1), (ctx.sh, x2)), (w1, w2, w3, sc), 1
            )
        do, dres, dx1, dx2 = (
            grad_output.reshape(total, dim).contiguous(),
            torch.empty_like(res2),
            torch.empty_like(x1),
            torch.empty_like(x2),
        )
        nc = min(total, _PF_BWD_CTAS)
        dw_p, dsc_p = (
            torch.empty((3, nc, dim), device=res2.device, dtype=torch.float32),
            torch.empty(nc, device=res2.device, dtype=torch.float32),
        )
        _post_ffn_bwd[(nc,)](
            res2,
            x1,
            x2,
            w1,
            w2,
            w3,
            sc,
            r_all,
            do,
            dres,
            dx1,
            dx2,
            dw_p,
            dsc_p,
            total,
            dim,
            triton.next_power_of_2(dim),
            num_warps=_PF_BWD_WARPS,
        )
        dw1, dw2, dw3 = _reduce_dw(dw_p, (w1, w2, w3), need[3:6])
        return (
            dres.view(ctx.sh) if need[0] else None,
            dx1.view(ctx.sh) if need[1] else None,
            dx2.view(ctx.sh) if need[2] else None,
            dw1,
            dw2,
            dw3,
            dsc_p.sum().reshape_as(sc).to(sc.dtype) if need[6] else None,
            None,
        )


fused_gemma4_rmsnorm = _FusedGemma4RMSNorm.apply
fused_gemma4_qkv_norm_rope = _FusedGemma4QKVNormRoPE.apply
fused_gemma4_keqv_qkv_norm_rope = _FusedGemma4KeqvQKVNormRoPE.apply
fused_gemma4_router_topk_scale = _FusedGemma4RouterTopKScale.apply
fused_gemma4_post_ffn_dual_norm_scale = _FusedPostFfnDualNormScale.apply


def fused_gemma4_post_attn_dual_prenorm(res, attn, wp, w1, w2, eps: float):
    return _FusedPostAttnPrenorm.apply(res, attn, wp, w1, w2, None, 1.0, float(eps))


def fused_gemma4_post_attn_quad_prenorm(res, attn, wp, w1, w2, wr, root: float, eps: float):
    return _FusedPostAttnPrenorm.apply(res, attn, wp, w1, w2, wr, float(root), float(eps))
