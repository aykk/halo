"""Hopper SM90 Dense MLP Decode Champion (p10d_hopper) for Gemma 4 26B-A4B TP=2 (K=2816, N=1056)."""

from __future__ import annotations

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


@triton.jit
def _prefetch_l2(base_ptr, start, count, BLOCK: tl.constexpr):
    if not C.INTERPRETED and count > 0:
        for e0 in range(0, count, 64 * BLOCK):
            offs = tl.minimum(e0 + tl.arange(0, BLOCK) * 64, count - 1)
            tl.inline_asm_elementwise("prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;", "=r,l", [base_ptr + (start + offs)], dtype=tl.int32, is_pure=False, pack=1)  # fmt: skip


@triton.jit(do_not_specialize=["M"])
def _p10d_fused_gate_up_act_tma_kernel(
    x_desc, w13_desc, act_ptr, M, N, K, stride_am,
    BH: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr, STAGES: tl.constexpr, X_FIRST: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    C.gdc_launch(PDL)
    rg = tl.program_id(0) * BH
    m0 = tl.program_id(1) * MP
    ru = rg + N
    if X_FIRST:
        ag = tl.zeros([MP, BH], dtype=tl.float32)
        au = tl.zeros([MP, BH], dtype=tl.float32)
        for k0 in tl.range(0, K, BK, num_stages=STAGES):
            x = x_desc.load([m0, k0])
            ag = tl.dot(x, tl.trans(w13_desc.load([rg, k0])), ag)
            au = tl.dot(x, tl.trans(w13_desc.load([ru, k0])), au)
        act = (C.gelu_tanh_f32(C.to_bf16_f32(ag)) * C.to_bf16_f32(au)).to(tl.bfloat16)
        offs_m, offs_r = m0 + tl.arange(0, MP), rg + tl.arange(0, BH)
        tl.store(act_ptr + offs_m[:, None].to(tl.int64) * stride_am + offs_r[None, :], act, mask=(offs_m[:, None] < M) & (offs_r[None, :] < N), eviction_policy="evict_last")  # fmt: skip
    else:
        ag = tl.zeros([BH, MP], dtype=tl.float32)
        au = tl.zeros([BH, MP], dtype=tl.float32)
        for k0 in tl.range(0, K, BK, num_stages=STAGES):
            xt = tl.trans(x_desc.load([m0, k0]))
            ag = tl.dot(w13_desc.load([rg, k0]), xt, ag)
            au = tl.dot(w13_desc.load([ru, k0]), xt, au)
        act = (C.gelu_tanh_f32(C.to_bf16_f32(ag)) * C.to_bf16_f32(au)).to(tl.bfloat16)
        offs_r, offs_m = rg + tl.arange(0, BH), m0 + tl.arange(0, MP)
        tl.store(act_ptr + offs_m[:, None].to(tl.int64) * stride_am + offs_r[None, :], tl.trans(act), mask=(offs_m[:, None] < M) & (offs_r[None, :] < N), eviction_policy="evict_last")  # fmt: skip


@triton.jit(do_not_specialize=["M"])
def _p10d_gate_up_tma_kernel(
    x_desc, w13_desc, w2_ptr, part_ptr, M, TWO_N, K, S, KB, pf_share, pf_total,
    BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr, STAGES: tl.constexpr,
    N_DIV: tl.constexpr, PF: tl.constexpr, PF_BLOCK: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    C.gdc_launch(PDL)
    pid, s, pid_m = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    r0, m0 = pid * BN, pid_m * MP
    k_lo = ((s * KB) // S) * BK
    k_hi = tl.minimum((((s + 1) * KB) // S) * BK, K)

    acc = tl.zeros([BN, MP], dtype=tl.float32)
    for k0 in tl.range(k_lo, k_hi, BK, num_stages=STAGES):
        acc = tl.dot(w13_desc.load([r0, k0]), tl.trans(x_desc.load([m0, k0])), acc)

    offs_r, offs_m = r0 + tl.arange(0, BN), m0 + tl.arange(0, MP)
    p_ptrs = part_ptr + (s * M + offs_m[:, None]).to(tl.int64) * TWO_N + offs_r[None, :]
    sm = (offs_m[:, None] < M) if N_DIV else ((offs_m[:, None] < M) & (offs_r[None, :] < TWO_N))
    tl.store(p_ptrs, tl.trans(acc), mask=sm, eviction_policy="evict_last")

    if PF == 3 and pid_m == 0:
        pf_start = (pid * S + s) * pf_share
        _prefetch_l2(w2_ptr, pf_start, tl.maximum(0, tl.minimum(pf_share, pf_total - pf_start)), PF_BLOCK)


@triton.jit(do_not_specialize=["M"])
def _p10d_act_kernel(part_ptr, act_ptr, M, N, stride_am, S: tl.constexpr, BA: tl.constexpr, PDL: tl.constexpr):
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

    act = (C.gelu_tanh_f32(C.to_bf16_f32(gate)) * C.to_bf16_f32(up)).to(tl.bfloat16)
    tl.store(act_ptr + t * stride_am + offs, act, mask=ok, eviction_policy="evict_last")


@triton.jit(do_not_specialize=["M"])
def _p10d_down_tma_kernel(
    a_desc, w2_desc, out_ptr, M, N, K, stride_om,
    BO: tl.constexpr, BR: tl.constexpr, MP: tl.constexpr, STAGES: tl.constexpr, O_DIV: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    C.gdc_launch(PDL)
    o0, m0 = tl.program_id(0) * BO, tl.program_id(1) * MP
    offs_o, offs_m = o0 + tl.arange(0, BO), m0 + tl.arange(0, MP)
    C.gdc_wait(PDL)

    acc = tl.zeros([BO, MP], dtype=tl.float32)
    for n0 in tl.range(0, N, BR, num_stages=STAGES):
        acc = tl.dot(w2_desc.load([o0, n0]), tl.trans(a_desc.load([m0, n0])), acc)
    o_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_o[None, :]
    sm = (offs_m[:, None] < M) if O_DIV else ((offs_m[:, None] < M) & (offs_o[None, :] < K))
    tl.store(o_ptrs, tl.trans(acc.to(tl.bfloat16)), mask=sm)


def run(
    inputs: dict, state=None, bn1: int = 64, bk: int = 128, s_up: int = 4, pf: int = 3, pdl: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:  # fmt: skip
    del state
    x, w13, w2 = inputs["x"], inputs["w13"], inputs["w2"]
    x = x.contiguous() if x.stride(1) != 1 else x
    m, k, n = x.shape[0], x.shape[1], w2.shape[1]
    two_n = 2 * n
    assert w13.shape == (two_n, k) and w2.shape == (k, n) and w13.stride(1) == 1 and w2.stride(1) == 1
    if not (C.can_use_tma_2d(x, w13, bk) and C.tma_2d_aligned(w2, 8)):
        return C.stock_dense_mlp(x, w13, w2, out=out)

    kb = triton.cdiv(k, bk)
    s = max(1, min(s_up, kb))
    dep = C.pdl_kwargs(x, enabled=bool(pdl))
    use_gdc = bool(dep)
    mp, st1, ba, bo, br, st3, maxnreg = _BANDS[0 if m <= 16 else (1 if m <= 32 else 2)]
    act = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    out = torch.empty((m, k), dtype=torch.bfloat16, device=x.device) if out is None else out
    assert out.shape == (m, k) and out.dtype == torch.bfloat16 and out.stride(1) == 1

    slabs = triton.cdiv(two_n, bn1)
    extra = {"maxnreg": maxnreg} if maxnreg is not None else {}
    x_td = C.TensorDescriptor.from_tensor(x, block_shape=[mp, bk])
    m_tiles = triton.cdiv(m, mp)
    if s == 1 and pf == 0 and n % 8 == 0:
        use_xf = mp >= 64 and n % 32 == 0
        bh = 32 if use_xf else bn1
        _p10d_fused_gate_up_act_tma_kernel[(triton.cdiv(n, bh), m_tiles)](
            x_td, C.get_tma_desc(w13, (bh, bk)), act, m, n, k, act.stride(0),
            BH=bh, BK=bk, MP=mp, STAGES=4, X_FIRST=use_xf, PDL=use_gdc, num_warps=4, num_stages=4,
        )  # fmt: skip
        _p10d_down_tma_kernel[(triton.cdiv(k, bo), m_tiles)](
            C.TensorDescriptor.from_tensor(act, block_shape=[mp, br]), C.get_tma_desc(w2, (bo, br)), out, m, n, k, out.stride(0),
            BO=bo, BR=br, MP=mp, STAGES=4, O_DIV=(k % bo) == 0, PDL=use_gdc, num_warps=4, num_stages=4, **dep,
        )  # fmt: skip
        return out

    part = torch.empty((s, m, two_n), dtype=torch.float32, device=x.device)
    total = w2.numel()
    share = triton.cdiv(triton.cdiv(total, 64), slabs * s) * 64
    _p10d_gate_up_tma_kernel[(slabs, s, m_tiles)](
        x_td, C.get_tma_desc(w13, (bn1, bk)), w2, part, m, two_n, k, s, kb, share, total,
        BN=bn1, BK=bk, MP=mp, STAGES=st1, N_DIV=(two_n % bn1) == 0,
        PF=pf if w2.is_contiguous() else 0, PF_BLOCK=PREFETCH_BLOCK, PDL=use_gdc,
        num_warps=4, num_stages=st1, **extra,
    )  # fmt: skip
    _p10d_act_kernel[(triton.cdiv(n, ba), m)](
        part, act, m, n, act.stride(0), S=s, BA=ba, PDL=use_gdc, num_warps=4, **dep,
    )  # fmt: skip
    _p10d_down_tma_kernel[(triton.cdiv(k, bo), m_tiles)](
        C.TensorDescriptor.from_tensor(act, block_shape=[mp, br]), C.get_tma_desc(w2, (bo, br)), out, m, n, k, out.stride(0),
        BO=bo, BR=br, MP=mp, STAGES=st3, O_DIV=(k % bo) == 0, PDL=use_gdc, num_warps=4, num_stages=st3, **extra, **dep,
    )  # fmt: skip
    return out
