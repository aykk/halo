"""Wave-2 Hopper (SM90) Dense MLP Decode Champion (p9d_hopper_final) for Gemma 4 26B-A4B (TP=2: K=2816, N=1056).

Key improvements over p8d_bo64 CONFIGS[2]:
1. Contiguous BN1=64 gate_up slabs over w13 [2N, K] (2112 = 33*64 exact, zero N-jump, single 128-bit
   coalesced [BT, 64] store of part) with BK=128 (256-byte bursts, half the loop iterations) and s1=5/4.
2. Coalesced [BT, BK] x loads and [BT, BR] act loads with native Hopper WGMMA TN layout tl.dot(w, tl.trans(x)),
   evict_first on weights & dead partials, evict_last on x & act.
3. Hardware SM90 cvt.rn.bf16.f32 + hardware SFU tanh.approx.f32 for GeLU-tanh in Launch 2.
4. All-132-SM Split-K=3 Down GEMM (44*3 = 132 CTAs saturating 100% of H200 SMs) combined with PF=3 L2
   prefetch of w2 and unmasked BC=256 (11*256=2816) fixed-order PDL reduction.
5. 100% bit-deterministic, zero atomics, zero prepare() state, zero-copy out=, CUDA-graph & PDL safe.
"""

from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "dense_mlp"
NAME = "p9d-hopper-sd3-bk128"

CONFIGS: list[dict] = [
    # c0: All-M champion — BK=128 + s1=5/4 + S_DOWN=3 (132 CTAs, BR=64) + PF=3
    {"bn1": 64, "bk": 128, "s_up": 4, "s1": 5, "s1_big": 4, "warps1": 4, "ba": 256, "ba_small": 64, "warps2": 4,
     "bo": 64, "br": 64, "s_down": 3, "s3": 4, "s3_big": 3, "warps3": 4, "bc_red": 256, "warps_red": 4, "pf": 3,
     "pdl": True},
    # c1: s1=4 variant (same S_DOWN=3 + BK=128 + PF=3, s1_big=4)
    {"bn1": 64, "bk": 128, "s_up": 4, "s1": 4, "s1_big": 4, "warps1": 4, "ba": 256, "ba_small": 64, "warps2": 4,
     "bo": 64, "br": 64, "s_down": 3, "s3": 4, "s3_big": 3, "warps3": 4, "bc_red": 256, "warps_red": 4, "pf": 3,
     "pdl": True},
    # c2: 3-launch single-down champion (S_DOWN=1, BK=128, s1=5/4, BR=128, PF=3)
    {"bn1": 64, "bk": 128, "s_up": 4, "s1": 5, "s1_big": 4, "warps1": 4, "ba": 256, "ba_small": 64, "warps2": 4,
     "bo": 64, "br": 128, "s_down": 1, "s3": 4, "s3_big": 3, "warps3": 4, "bc_red": 256, "warps_red": 4, "pf": 3,
     "pdl": True},
]  # fmt: skip

GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
PREFETCH_BLOCK = 128

_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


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
    if _INTERPRETED:
        bits = v.to(tl.int32, bitcast=True)
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
        return bits.to(tl.float32, bitcast=True)
    return v.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _gelu_tanh_f32(gate, BETA: tl.constexpr, KAPPA: tl.constexpr):
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    if not _INTERPRETED:
        t = tl.inline_asm_elementwise(
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            [inner],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        return _to_bf16_f32(0.5 * gate * (1.0 + t))
    return _to_bf16_f32(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))


@triton.jit
def _mma(a, b, acc):
    if _INTERPRETED:
        return tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    return tl.dot(a, b, acc)


@triton.jit
def _prefetch_l2(base_ptr, start, count, BLOCK: tl.constexpr):
    if not _INTERPRETED:
        if count > 0:
            for e0 in range(0, count, 64 * BLOCK):
                offs = tl.minimum(e0 + tl.arange(0, BLOCK) * 64, count - 1)
                ptrs = base_ptr + (start + offs)
                tl.inline_asm_elementwise(
                    "prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;",
                    "=r,l",
                    [ptrs],
                    dtype=tl.int32,
                    is_pure=False,
                    pack=1,
                )


@triton.jit
def _p9df_gate_up_kernel(
    x_ptr,
    w13_ptr,
    w2_ptr,
    part_ptr,
    M,
    TWO_N,
    K,
    S,
    KB,
    stride_xm,
    stride_wn,
    pf_share,
    pf_total,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BT: tl.constexpr,
    STAGES: tl.constexpr,
    MASK_M: tl.constexpr,
    K_TAIL: tl.constexpr,
    N_DIV: tl.constexpr,
    PF: tl.constexpr,
    PF_BLOCK: tl.constexpr,
    PDL: tl.constexpr,
):
    _launch_dependents(PDL)
    pid = tl.program_id(0)
    s = tl.program_id(1)
    tid = tl.program_id(2)

    offs_r = pid * BN + tl.arange(0, BN)
    r_ok = offs_r < TWO_N
    safe_r = offs_r if N_DIV else tl.minimum(offs_r, TWO_N - 1)

    offs_k = tl.arange(0, BK)
    offs_t = tid * BT + tl.arange(0, BT)
    t_ok = offs_t < M

    w_ptrs = w13_ptr + safe_r[:, None] * stride_wn + offs_k[None, :]
    x_ptrs = x_ptr + offs_t[:, None] * stride_xm + offs_k[None, :]

    kb_lo = (s * KB) // S
    kb_hi = ((s + 1) * KB) // S
    k_lo = kb_lo * BK
    k_hi = tl.minimum(kb_hi * BK, K)

    acc = tl.zeros([BN, BT], dtype=tl.float32)
    if not K_TAIL:
        for k0 in tl.range(k_lo, k_hi, BK, num_stages=STAGES):
            w = tl.load(w_ptrs + k0, eviction_policy="evict_first")
            if MASK_M:
                x = tl.load(x_ptrs + k0, mask=t_ok[:, None], other=0.0, eviction_policy="evict_last")
            else:
                x = tl.load(x_ptrs + k0, eviction_policy="evict_last")
            acc = _mma(w, tl.trans(x), acc)
    else:
        for k0 in tl.range(k_lo, k_hi, BK, num_stages=STAGES):
            k_ok = offs_k < K - k0
            w = tl.load(w_ptrs + k0, mask=k_ok[None, :], other=0.0, eviction_policy="evict_first")
            if MASK_M:
                x = tl.load(x_ptrs + k0, mask=t_ok[:, None] & k_ok[None, :], other=0.0, eviction_policy="evict_last")
            else:
                x = tl.load(x_ptrs + k0, mask=k_ok[None, :], other=0.0, eviction_policy="evict_last")
            acc = _mma(w, tl.trans(x), acc)

    p_ptrs = part_ptr + (s * M + offs_t[:, None]) * TWO_N + offs_r[None, :]
    if N_DIV and not MASK_M:
        tl.store(p_ptrs, tl.trans(acc))
    elif N_DIV:
        tl.store(p_ptrs, tl.trans(acc), mask=t_ok[:, None])
    elif not MASK_M:
        tl.store(p_ptrs, tl.trans(acc), mask=r_ok[None, :])
    else:
        tl.store(p_ptrs, tl.trans(acc), mask=t_ok[:, None] & r_ok[None, :])

    if PF == 3:
        if tid == 0:
            pf_start = (pid * S + s) * pf_share
            pf_rem = tl.maximum(0, tl.minimum(pf_share, pf_total - pf_start))
            _prefetch_l2(w2_ptr, pf_start, pf_rem, PF_BLOCK)


@triton.jit
def _p9df_act_kernel(
    part_ptr,
    act_ptr,
    M,
    N,
    stride_am,
    S: tl.constexpr,
    BETA: tl.constexpr,
    KAPPA: tl.constexpr,
    BA: tl.constexpr,
    PDL: tl.constexpr,
):
    _launch_dependents(PDL)
    q = tl.program_id(0)
    t = tl.program_id(1)
    offs = q * BA + tl.arange(0, BA)
    ok = offs < N
    _gdc_wait(PDL)

    stride_s = M * (2 * N)
    base = part_ptr + t * (2 * N)
    gate = tl.load(base + offs, mask=ok, other=0.0, eviction_policy="evict_first")
    up = tl.load(base + N + offs, mask=ok, other=0.0, eviction_policy="evict_first")
    for s in tl.static_range(1, S):
        sb = base + s * stride_s
        gate += tl.load(sb + offs, mask=ok, other=0.0, eviction_policy="evict_first")
        up += tl.load(sb + N + offs, mask=ok, other=0.0, eviction_policy="evict_first")

    gate = _to_bf16_f32(gate)
    up = _to_bf16_f32(up)
    gelu = _gelu_tanh_f32(gate, BETA, KAPPA)
    act = (gelu * up).to(tl.bfloat16)
    tl.store(act_ptr + t * stride_am + offs, act, mask=ok)


@triton.jit
def _p9df_down_single_kernel(
    act_ptr,
    w2_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_am,
    stride_wk,
    stride_om,
    BO: tl.constexpr,
    BR: tl.constexpr,
    BT: tl.constexpr,
    STAGES: tl.constexpr,
    MASK_M: tl.constexpr,
    O_DIV: tl.constexpr,
    PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    tid = tl.program_id(1)
    offs_o = pid * BO + tl.arange(0, BO)
    o_ok = offs_o < K
    safe_o = offs_o if O_DIV else tl.minimum(offs_o, K - 1)
    offs_t = tid * BT + tl.arange(0, BT)
    t_ok = offs_t < M
    offs_r = tl.arange(0, BR)

    w_ptrs = w2_ptr + safe_o[:, None] * stride_wk + offs_r[None, :]
    a_ptrs = act_ptr + offs_t[:, None] * stride_am + offs_r[None, :]
    _gdc_wait(PDL)

    acc = tl.zeros([BO, BT], dtype=tl.float32)
    for n0 in tl.range(0, N, BR, num_stages=STAGES):
        r_ok = offs_r < N - n0
        w = tl.load(w_ptrs + n0, mask=r_ok[None, :], other=0.0, eviction_policy="evict_first")
        if MASK_M:
            a = tl.load(a_ptrs + n0, mask=t_ok[:, None] & r_ok[None, :], other=0.0, eviction_policy="evict_last")
        else:
            a = tl.load(a_ptrs + n0, mask=r_ok[None, :], other=0.0, eviction_policy="evict_last")
        acc = _mma(w, tl.trans(a), acc)

    out = _to_bf16_f32(acc).to(tl.bfloat16) if _INTERPRETED else acc.to(tl.bfloat16)
    out_ptrs = out_ptr + offs_t[:, None] * stride_om + offs_o[None, :]
    if O_DIV and not MASK_M:
        tl.store(out_ptrs, tl.trans(out))
    elif O_DIV:
        tl.store(out_ptrs, tl.trans(out), mask=t_ok[:, None])
    elif not MASK_M:
        tl.store(out_ptrs, tl.trans(out), mask=o_ok[None, :])
    else:
        tl.store(out_ptrs, tl.trans(out), mask=t_ok[:, None] & o_ok[None, :])


@triton.jit
def _p9df_down_split_kernel(
    act_ptr,
    w2_ptr,
    part_ptr,
    M,
    N,
    K,
    SD,
    NB,
    stride_am,
    stride_wk,
    BO: tl.constexpr,
    BR: tl.constexpr,
    BT: tl.constexpr,
    STAGES: tl.constexpr,
    MASK_M: tl.constexpr,
    O_DIV: tl.constexpr,
    PDL: tl.constexpr,
):
    _launch_dependents(PDL)
    pid = tl.program_id(0)
    sd = tl.program_id(1)
    tid = tl.program_id(2)

    offs_o = pid * BO + tl.arange(0, BO)
    o_ok = offs_o < K
    safe_o = offs_o if O_DIV else tl.minimum(offs_o, K - 1)
    offs_t = tid * BT + tl.arange(0, BT)
    t_ok = offs_t < M
    offs_r = tl.arange(0, BR)

    nb_lo = (sd * NB) // SD
    nb_hi = ((sd + 1) * NB) // SD
    n_lo = nb_lo * BR
    n_hi = tl.minimum(nb_hi * BR, N)

    w_ptrs = w2_ptr + safe_o[:, None] * stride_wk + offs_r[None, :]
    a_ptrs = act_ptr + offs_t[:, None] * stride_am + offs_r[None, :]
    _gdc_wait(PDL)

    acc = tl.zeros([BO, BT], dtype=tl.float32)
    for n0 in tl.range(n_lo, n_hi, BR, num_stages=STAGES):
        r_ok = offs_r < N - n0
        w = tl.load(w_ptrs + n0, mask=r_ok[None, :], other=0.0, eviction_policy="evict_first")
        if MASK_M:
            a = tl.load(a_ptrs + n0, mask=t_ok[:, None] & r_ok[None, :], other=0.0, eviction_policy="evict_last")
        else:
            a = tl.load(a_ptrs + n0, mask=r_ok[None, :], other=0.0, eviction_policy="evict_last")
        acc = _mma(w, tl.trans(a), acc)

    p_ptrs = part_ptr + (sd * M + offs_t[:, None]) * K + offs_o[None, :]
    if O_DIV and not MASK_M:
        tl.store(p_ptrs, tl.trans(acc))
    elif O_DIV:
        tl.store(p_ptrs, tl.trans(acc), mask=t_ok[:, None])
    elif not MASK_M:
        tl.store(p_ptrs, tl.trans(acc), mask=o_ok[None, :])
    else:
        tl.store(p_ptrs, tl.trans(acc), mask=t_ok[:, None] & o_ok[None, :])


@triton.jit
def _p9df_down_reduce_kernel(
    part_ptr,
    out_ptr,
    M,
    K,
    stride_om,
    SD: tl.constexpr,
    BC: tl.constexpr,
    K_DIV: tl.constexpr,
    PDL: tl.constexpr,
):
    pid_k = tl.program_id(0)
    t = tl.program_id(1)
    offs = pid_k * BC + tl.arange(0, BC)
    _gdc_wait(PDL)

    stride_s = M * K
    base = part_ptr + t * K + offs
    if K_DIV:
        acc = tl.load(base, eviction_policy="evict_first")
        for sd in tl.static_range(1, SD):
            acc += tl.load(base + sd * stride_s, eviction_policy="evict_first")
        tl.store(out_ptr + t * stride_om + offs, acc.to(tl.bfloat16))
    else:
        ok = offs < K
        acc = tl.load(base, mask=ok, other=0.0, eviction_policy="evict_first")
        for sd in tl.static_range(1, SD):
            acc += tl.load(base + sd * stride_s, mask=ok, other=0.0, eviction_policy="evict_first")
        tl.store(out_ptr + t * stride_om + offs, acc.to(tl.bfloat16), mask=ok)


def run(
    inputs: dict,
    state=None,
    bn1: int = 64,
    bk: int = 128,
    s_up: int = 4,
    s1: int = 5,
    s1_big: int = 4,
    warps1: int = 4,
    ba: int = 256,
    ba_small: int = 64,
    warps2: int = 4,
    bo: int = 64,
    br: int = 64,
    s_down: int = 3,
    s3: int = 4,
    s3_big: int = 3,
    warps3: int = 4,
    bc_red: int = 256,
    warps_red: int = 4,
    pf: int = 3,
    pdl: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    x = inputs["x"]
    if x.stride(1) != 1:
        x = x.contiguous()
    w13, w2 = inputs["w13"], inputs["w2"]
    m, k = x.shape
    n = w2.shape[1]
    two_n = 2 * n
    assert w13.shape == (two_n, k) and w2.shape == (k, n)
    assert w13.stride(1) == 1 and w2.stride(1) == 1

    kb = triton.cdiv(k, bk)
    s = max(1, min(s_up, kb))
    pf_eff = pf if w2.is_contiguous() else 0
    use_gdc = bool(pdl) and _HAS_GDC
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _pdl_ready(x.device.index or 0) else {}

    bt = 16 if m <= 16 else 32 if m <= 32 else 64
    mask_m = (m % bt) != 0
    k_tail = (k % bk) != 0
    n_div1 = (two_n % bn1) == 0
    slabs = triton.cdiv(two_n, bn1)
    token_tiles = triton.cdiv(m, bt)
    act_cols = ba_small if m <= 16 else ba
    act_grid = (triton.cdiv(n, act_cols), m)

    stages1 = s1_big if bt > 32 else s1
    stages3 = s3_big if bt > 32 else s3
    o_div = (k % bo) == 0

    total = w2.numel()
    lines = triton.cdiv(total, 64)
    share1 = triton.cdiv(lines, slabs * s) * 64

    part = torch.empty((s, m, two_n), dtype=torch.float32, device=x.device)
    act = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if out is None:
        out = torch.empty((m, k), dtype=torch.bfloat16, device=x.device)
    else:
        assert out.shape == (m, k) and out.dtype == torch.bfloat16 and out.stride(1) == 1

    _p9df_gate_up_kernel[(slabs, s, token_tiles)](
        x, w13, w2, part, m, two_n, k, s, kb, x.stride(0), w13.stride(0), share1, total,
        BN=bn1, BK=bk, BT=bt, STAGES=stages1, MASK_M=mask_m, K_TAIL=k_tail, N_DIV=n_div1,
        PF=pf_eff, PF_BLOCK=PREFETCH_BLOCK, PDL=use_gdc, num_warps=warps1, num_stages=stages1,
    )
    _p9df_act_kernel[act_grid](
        part, act, m, n, act.stride(0), S=s, BETA=GELU_BETA, KAPPA=GELU_KAPPA, BA=act_cols,
        PDL=use_gdc, num_warps=warps2, **dependent,
    )

    nb = triton.cdiv(n, br)
    sd = min(s_down, nb)
    if sd <= 1:
        _p9df_down_single_kernel[(triton.cdiv(k, bo), token_tiles)](
            act, w2, out, m, n, k, act.stride(0), w2.stride(0), out.stride(0),
            BO=bo, BR=br, BT=bt, STAGES=stages3, MASK_M=mask_m, O_DIV=o_div, PDL=use_gdc,
            num_warps=warps3, num_stages=stages3, **dependent,
        )
    else:
        part_dn = torch.empty((sd, m, k), dtype=torch.float32, device=x.device)
        _p9df_down_split_kernel[(triton.cdiv(k, bo), sd, token_tiles)](
            act, w2, part_dn, m, n, k, sd, nb, act.stride(0), w2.stride(0),
            BO=bo, BR=br, BT=bt, STAGES=stages3, MASK_M=mask_m, O_DIV=o_div, PDL=use_gdc,
            num_warps=warps3, num_stages=stages3, **dependent,
        )
        _p9df_down_reduce_kernel[(triton.cdiv(k, bc_red), m)](
            part_dn, out, m, k, out.stride(0), SD=sd, BC=bc_red, K_DIV=(k % bc_red) == 0,
            PDL=use_gdc, num_warps=warps_red, **dependent,
        )
    return out
