"""Hopper SM90 Dense MLP Decode Champion (p10d_hopper) for Gemma 4 26B-A4B TP=2 (K=2816, N=1056)."""

from __future__ import annotations

from typing import Optional

import _common as C
import torch
import triton
import triton.language as tl

TARGET = "dense_mlp"
NAME = "p10d-hopper-tma-3launch"
PREFETCH_BLOCK = 128

CONFIGS: list[dict] = [{"bn1": 64, "bk": 128, "s_up": 4, "pf": 3, "pdl": True}]
OVERLAP_CONFIG: dict = {"bn1": 64, "bk": 128, "s_up": 1, "pf": 0, "pdl": False}
# Per-M-band TMA schedules: (mp, st1, ba, bo, br, st3, maxnreg)
_BANDS = ((16, 5, 64, 64, 128, 5, None), (32, 4, 256, 64, 128, 4, 64), (64, 4, 256, 64, 128, 4, None))


def _can_use_tma(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, bk: int) -> bool:
    if C.INTERPRETED.value or not C.HAS_HOST_TD:
        return False
    return (
        1 <= x.shape[0] <= 64 and C.tma_2d_aligned(x, bk) and C.tma_2d_aligned(w13, bk)
        and C.tma_2d_aligned(w2, 8) and C.is_sm90_plus(x.device.index or 0)
    )  # fmt: skip


@triton.jit
def _gelu_tanh_f32(gate, BETA: tl.constexpr, KAPPA: tl.constexpr):
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    if not C.INTERPRETED:
        t = tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [inner], dtype=tl.float32, is_pure=True, pack=1)  # fmt: skip
        return C.to_bf16_f32(0.5 * gate * (1.0 + t))
    return C.to_bf16_f32(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))


@triton.jit
def _prefetch_l2(base_ptr, start, count, BLOCK: tl.constexpr):
    if not C.INTERPRETED and count > 0:
        for e0 in range(0, count, 64 * BLOCK):
            offs = tl.minimum(e0 + tl.arange(0, BLOCK) * 64, count - 1)
            tl.inline_asm_elementwise("prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;", "=r,l", [base_ptr + (start + offs)], dtype=tl.int32, is_pure=False, pack=1)  # fmt: skip


@triton.jit(do_not_specialize=["M"])
def _p10d_fused_gate_up_act_tma_kernel(
    x_desc, w13_desc, act_ptr, M, N, K, stride_am,
    BETA: tl.constexpr, KAPPA: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr,
    MP: tl.constexpr, STAGES: tl.constexpr, X_FIRST: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    C.gdc_launch(PDL)
    rg = tl.program_id(0) * BH
    ru = rg + N
    if X_FIRST:
        ag = tl.zeros([MP, BH], dtype=tl.float32)
        au = tl.zeros([MP, BH], dtype=tl.float32)
        for k0 in tl.range(0, K, BK, num_stages=STAGES):
            x = x_desc.load([0, k0])
            ag = tl.dot(x, tl.trans(w13_desc.load([rg, k0])), ag)
            au = tl.dot(x, tl.trans(w13_desc.load([ru, k0])), au)
        act = (_gelu_tanh_f32(C.to_bf16_f32(ag), BETA, KAPPA) * C.to_bf16_f32(au)).to(tl.bfloat16)
        offs_m, offs_r = tl.arange(0, MP), rg + tl.arange(0, BH)
        tl.store(act_ptr + offs_m[:, None].to(tl.int64) * stride_am + offs_r[None, :], act, mask=(offs_m[:, None] < M) & (offs_r[None, :] < N), eviction_policy="evict_last")  # fmt: skip
    else:
        ag = tl.zeros([BH, MP], dtype=tl.float32)
        au = tl.zeros([BH, MP], dtype=tl.float32)
        for k0 in tl.range(0, K, BK, num_stages=STAGES):
            xt = tl.trans(x_desc.load([0, k0]))
            ag = tl.dot(w13_desc.load([rg, k0]), xt, ag)
            au = tl.dot(w13_desc.load([ru, k0]), xt, au)
        act = (_gelu_tanh_f32(C.to_bf16_f32(ag), BETA, KAPPA) * C.to_bf16_f32(au)).to(tl.bfloat16)
        offs_r, offs_m = rg + tl.arange(0, BH), tl.arange(0, MP)
        tl.store(act_ptr + offs_m[:, None].to(tl.int64) * stride_am + offs_r[None, :], tl.trans(act), mask=(offs_m[:, None] < M) & (offs_r[None, :] < N), eviction_policy="evict_last")  # fmt: skip


@triton.jit(do_not_specialize=["M"])
def _p10d_gate_up_tma_kernel(
    x_desc, w13_desc, w2_ptr, part_ptr, M, TWO_N, K, S, KB, pf_share, pf_total,
    BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr, STAGES: tl.constexpr,
    N_DIV: tl.constexpr, PF: tl.constexpr, PF_BLOCK: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    C.gdc_launch(PDL)
    pid, s = tl.program_id(0), tl.program_id(1)
    r0 = pid * BN
    k_lo = ((s * KB) // S) * BK
    k_hi = tl.minimum((((s + 1) * KB) // S) * BK, K)

    acc = tl.zeros([BN, MP], dtype=tl.float32)
    for k0 in tl.range(k_lo, k_hi, BK, num_stages=STAGES):
        acc = tl.dot(w13_desc.load([r0, k0]), tl.trans(x_desc.load([0, k0])), acc)

    offs_r, offs_m = r0 + tl.arange(0, BN), tl.arange(0, MP)
    p_ptrs = part_ptr + (s * M + offs_m[:, None]).to(tl.int64) * TWO_N + offs_r[None, :]
    sm = (offs_m[:, None] < M) if N_DIV else ((offs_m[:, None] < M) & (offs_r[None, :] < TWO_N))
    tl.store(p_ptrs, tl.trans(acc), mask=sm, eviction_policy="evict_last")

    if PF == 3:
        pf_start = (pid * S + s) * pf_share
        _prefetch_l2(w2_ptr, pf_start, tl.maximum(0, tl.minimum(pf_share, pf_total - pf_start)), PF_BLOCK)


@triton.jit
def _p10d_gate_up_cp_fallback_kernel(
    x_ptr, w13_ptr, part_ptr, M, TWO_N, K, S, KB, stride_xm, stride_wn,
    BN: tl.constexpr, BK: tl.constexpr, BT: tl.constexpr, STAGES: tl.constexpr, K_TAIL: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    C.gdc_launch(PDL)
    pid, s, tid = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    offs_r = pid * BN + tl.arange(0, BN)
    r_ok = offs_r < TWO_N
    offs_k = tl.arange(0, BK)
    offs_t = tid * BT + tl.arange(0, BT)
    t_ok = offs_t < M
    w_ptrs = w13_ptr + tl.minimum(offs_r, TWO_N - 1)[:, None] * stride_wn + offs_k[None, :]
    x_ptrs = x_ptr + offs_t[:, None] * stride_xm + offs_k[None, :]
    k_lo = ((s * KB) // S) * BK
    k_hi = tl.minimum((((s + 1) * KB) // S) * BK, K)

    acc = tl.zeros([BN, BT], dtype=tl.float32)
    for k0 in tl.range(k_lo, k_hi, BK, num_stages=STAGES):
        if K_TAIL:
            k_ok = offs_k < K - k0
            w = tl.load(w_ptrs + k0, mask=k_ok[None, :], other=0.0, eviction_policy="evict_first")
            x = tl.load(x_ptrs + k0, mask=t_ok[:, None] & k_ok[None, :], other=0.0, eviction_policy="evict_last")
        else:
            w = tl.load(w_ptrs + k0, eviction_policy="evict_first")
            x = tl.load(x_ptrs + k0, mask=t_ok[:, None], other=0.0, eviction_policy="evict_last")
        acc = C.mma(w, tl.trans(x), acc)
    tl.store(part_ptr + (s * M + offs_t[:, None]) * TWO_N + offs_r[None, :], tl.trans(acc), mask=t_ok[:, None] & r_ok[None, :])  # fmt: skip


@triton.jit(do_not_specialize=["M"])
def _p10d_act_kernel(
    part_ptr, act_ptr, M, N, stride_am,
    S: tl.constexpr, BETA: tl.constexpr, KAPPA: tl.constexpr, BA: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    C.gdc_launch(PDL)
    q, t = tl.program_id(0), tl.program_id(1)
    offs = q * BA + tl.arange(0, BA)
    ok = offs < N
    C.gdc_wait(PDL)

    stride_s = M * (2 * N)
    base = part_ptr + t * (2 * N)
    gate = tl.load(base + offs, mask=ok, other=0.0, eviction_policy="evict_first")
    up = tl.load(base + N + offs, mask=ok, other=0.0, eviction_policy="evict_first")
    for s in tl.static_range(1, S):
        sb = base + s * stride_s
        gate += tl.load(sb + offs, mask=ok, other=0.0, eviction_policy="evict_first")
        up += tl.load(sb + N + offs, mask=ok, other=0.0, eviction_policy="evict_first")

    act = (_gelu_tanh_f32(C.to_bf16_f32(gate), BETA, KAPPA) * C.to_bf16_f32(up)).to(tl.bfloat16)
    tl.store(act_ptr + t * stride_am + offs, act, mask=ok, eviction_policy="evict_last")


@triton.jit(do_not_specialize=["M"])
def _p10d_down_tma_kernel(
    a_desc, w2_desc, out_ptr, M, N, K, stride_om,
    BO: tl.constexpr, BR: tl.constexpr, MP: tl.constexpr, STAGES: tl.constexpr, O_DIV: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    C.gdc_launch(PDL)
    o0 = tl.program_id(0) * BO
    offs_o, offs_m = o0 + tl.arange(0, BO), tl.arange(0, MP)
    C.gdc_wait(PDL)

    acc = tl.zeros([BO, MP], dtype=tl.float32)
    for n0 in tl.range(0, N, BR, num_stages=STAGES):
        acc = tl.dot(w2_desc.load([o0, n0]), tl.trans(a_desc.load([0, n0])), acc)
    o_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_o[None, :]
    sm = (offs_m[:, None] < M) if O_DIV else ((offs_m[:, None] < M) & (offs_o[None, :] < K))
    tl.store(o_ptrs, tl.trans(acc.to(tl.bfloat16)), mask=sm)


@triton.jit
def _p10d_down_cp_fallback_kernel(
    act_ptr, w2_ptr, out_ptr, M, N, K, stride_am, stride_wk, stride_om,
    BO: tl.constexpr, BR: tl.constexpr, BT: tl.constexpr, STAGES: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    pid, tid = tl.program_id(0), tl.program_id(1)
    offs_o = pid * BO + tl.arange(0, BO)
    o_ok = offs_o < K
    offs_t = tid * BT + tl.arange(0, BT)
    t_ok = offs_t < M
    offs_r = tl.arange(0, BR)
    w_ptrs = w2_ptr + tl.minimum(offs_o, K - 1)[:, None] * stride_wk + offs_r[None, :]
    a_ptrs = act_ptr + offs_t[:, None] * stride_am + offs_r[None, :]
    C.gdc_wait(PDL)

    acc = tl.zeros([BO, BT], dtype=tl.float32)
    for n0 in tl.range(0, N, BR, num_stages=STAGES):
        r_ok = offs_r < N - n0
        w = tl.load(w_ptrs + n0, mask=r_ok[None, :], other=0.0, eviction_policy="evict_first")
        a = tl.load(a_ptrs + n0, mask=t_ok[:, None] & r_ok[None, :], other=0.0, eviction_policy="evict_last")
        acc = C.mma(w, tl.trans(a), acc)

    out = C.to_bf16_f32(acc).to(tl.bfloat16) if C.INTERPRETED else acc.to(tl.bfloat16)
    tl.store(out_ptr + offs_t[:, None] * stride_om + offs_o[None, :], tl.trans(out), mask=t_ok[:, None] & o_ok[None, :])  # fmt: skip


def run(
    inputs: dict, state=None, bn1: int = 64, bk: int = 128, s_up: int = 4, pf: int = 3, pdl: bool = True,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:  # fmt: skip
    x = inputs["x"]
    if x.stride(1) != 1:
        x = x.contiguous()
    w13, w2 = inputs["w13"], inputs["w2"]
    m, k = x.shape
    n = w2.shape[1]
    two_n = 2 * n
    assert w13.shape == (two_n, k) and w2.shape == (k, n) and w13.stride(1) == 1 and w2.stride(1) == 1

    kb = triton.cdiv(k, bk)
    s = max(1, min(s_up, kb))
    dep = C.pdl_kwargs(x, enabled=bool(pdl))
    use_gdc = bool(dep)
    mp, st1, ba, bo, br, st3, maxnreg = _BANDS[0 if m <= 16 else (1 if m <= 32 else 2)]

    act = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if out is None:
        out = torch.empty((m, k), dtype=torch.bfloat16, device=x.device)
    else:
        assert out.shape == (m, k) and out.dtype == torch.bfloat16 and out.stride(1) == 1

    slabs = triton.cdiv(two_n, bn1)
    extra = {"maxnreg": maxnreg} if maxnreg is not None else {}

    if _can_use_tma(x, w13, w2, bk):
        x_td = C.TensorDescriptor.from_tensor(x, block_shape=[mp, bk])
        if s == 1 and pf == 0 and n % 8 == 0:
            st_ov = 4
            use_xf = mp >= 64 and n % 32 == 0
            bh = 32 if use_xf else bn1
            w13_td = C.get_tma_desc(w13, (bh, bk))
            _p10d_fused_gate_up_act_tma_kernel[(triton.cdiv(n, bh),)](
                x_td, w13_td, act, m, n, k, act.stride(0),
                BETA=C.GELU_BETA, KAPPA=C.GELU_KAPPA, BH=bh, BK=bk, MP=mp, STAGES=st_ov,
                X_FIRST=use_xf, PDL=use_gdc, num_warps=4, num_stages=st_ov,
            )  # fmt: skip
            a_td = C.TensorDescriptor.from_tensor(act, block_shape=[mp, br])
            w2_td = C.get_tma_desc(w2, (bo, br))
            _p10d_down_tma_kernel[(triton.cdiv(k, bo),)](
                a_td, w2_td, out, m, n, k, out.stride(0),
                BO=bo, BR=br, MP=mp, STAGES=st_ov, O_DIV=(k % bo) == 0, PDL=use_gdc,
                num_warps=4, num_stages=st_ov, **dep,
            )  # fmt: skip
            return out
        w13_td = C.get_tma_desc(w13, (bn1, bk))
        part = torch.empty((s, m, two_n), dtype=torch.float32, device=x.device)
        total = w2.numel()
        share = triton.cdiv(triton.cdiv(total, 64), slabs * s) * 64
        _p10d_gate_up_tma_kernel[(slabs, s)](
            x_td, w13_td, w2, part, m, two_n, k, s, kb, share, total,
            BN=bn1, BK=bk, MP=mp, STAGES=st1, N_DIV=(two_n % bn1) == 0,
            PF=pf if w2.is_contiguous() else 0, PF_BLOCK=PREFETCH_BLOCK, PDL=use_gdc,
            num_warps=4, num_stages=st1, **extra,
        )  # fmt: skip
        _p10d_act_kernel[(triton.cdiv(n, ba), m)](
            part, act, m, n, act.stride(0), S=s, BETA=C.GELU_BETA, KAPPA=C.GELU_KAPPA, BA=ba,
            PDL=use_gdc, num_warps=4, **dep,
        )  # fmt: skip
        a_td = C.TensorDescriptor.from_tensor(act, block_shape=[mp, br])
        w2_td = C.get_tma_desc(w2, (bo, br))
        _p10d_down_tma_kernel[(triton.cdiv(k, bo),)](
            a_td, w2_td, out, m, n, k, out.stride(0),
            BO=bo, BR=br, MP=mp, STAGES=st3, O_DIV=(k % bo) == 0, PDL=use_gdc,
            num_warps=4, num_stages=st3, **extra, **dep,
        )  # fmt: skip
    else:
        part = torch.empty((s, m, two_n), dtype=torch.float32, device=x.device)
        token_tiles = triton.cdiv(m, mp)
        st1_fb, st3_fb = min(st1, 4), min(st3, 3)
        _p10d_gate_up_cp_fallback_kernel[(slabs, s, token_tiles)](
            x, w13, part, m, two_n, k, s, kb, x.stride(0), w13.stride(0),
            BN=bn1, BK=bk, BT=mp, STAGES=st1_fb, K_TAIL=(k % bk) != 0, PDL=use_gdc, num_warps=4, num_stages=st1_fb,
        )  # fmt: skip
        _p10d_act_kernel[(triton.cdiv(n, ba), m)](
            part, act, m, n, act.stride(0), S=s, BETA=C.GELU_BETA, KAPPA=C.GELU_KAPPA, BA=ba,
            PDL=use_gdc, num_warps=4, **dep,
        )  # fmt: skip
        _p10d_down_cp_fallback_kernel[(triton.cdiv(k, 64), token_tiles)](
            act, w2, out, m, n, k, act.stride(0), w2.stride(0), out.stride(0),
            BO=64, BR=64, BT=mp, STAGES=st3_fb, PDL=use_gdc, num_warps=4, num_stages=st3_fb, **dep,
        )  # fmt: skip
    return out
