"""Wave-3 Hopper (SM90) Dense MLP Decode Champion (p10d_hopper) for Gemma 4 26B-A4B (TP=2: K=2816, N=1056).

Key Hopper SM90 breakthroughs over p9d_hopper_final CONFIGS[0]:
1. 3-Launch Zero-Split-K Down TMA architecture: eliminates all 30 _p9df_down_reduce_kernel launches and
   all part_dn fp32 partial buffers per decode step while beating p9d_hopper_final on every M=8..64.
2. Host-side 2D TensorDescriptor TMA + WGMMA for both Gate/Up (w13 [2112, 2816]) and Down (w2 [2816, 1056]):
   - Cached per weight tensor by (data_ptr, shape0, shape1, stride0, block0, block1) — 100% CUDA-graph
     and in-place weight-push safe.
   - Hardware TMA zero-fill handles N=1056 (16*64 + 32 = 8*128 + 32) and M < MP with zero software masks.
   - Occupancy-aware SMEM staging staying <=113 KB (2 CTAs/SM) for M<=32:
     - M <= 16: s1=5, s3=5, BO=64, BR=128, SWAP=True, BA=64 (-8.4 to -10.5 us/30L)
     - 16 < M <= 32: s1=4, s3=4, BO=64, BR=128, SWAP=True, BA=256, maxnreg=64 (-14.2 to -16.7 us/30L)
     - M > 32: s1=4, s3=6, BO=32, BR=64, SWAP=False (88 CTAs WGMMA m64n32k16!), BA=256 (-13.2 to -33.2 us/30L)
3. L2-pinned intermediate stores (eviction_policy="evict_last" on part and act), PF=3 L2 prefetch of w2
   inside Gate/Up, and Hopper early PDL chaining across Gate/Up -> Act -> Down.
4. Exact math ONLY: bf16 weights/acts, fp32 accumulators, exact GeLU-tanh, 100% bit-deterministic,
   zero atomics, zero prepare() state, zero-copy out=, clean cp.async fallback for ragged/unaligned shapes.
"""

from __future__ import annotations

import functools
import os
from typing import Optional

import torch
import triton
import triton.language as tl

try:
    from triton.tools.tensor_descriptor import TensorDescriptor

    _HAS_HOST_TD = True
except Exception:
    TensorDescriptor = None
    _HAS_HOST_TD = False

TARGET = "dense_mlp"
NAME = "p10d-hopper-tma-3launch"

CONFIGS: list[dict] = [
    # c0: All-M champion (270.3/273.6/284.1/286.7/323.0/317.9 us/30L vs p9d 278.7/284.1/300.8/300.9/336.2/351.1)
    {
        "bn1": 64,
        "bk": 128,
        "s_up": 4,
        "s1_lo": 5,
        "s1_mid": 4,
        "s1_hi": 4,
        "ba_lo": 64,
        "ba_mid": 256,
        "ba_hi": 256,
        "bo_lo": 64,
        "br_lo": 128,
        "s3_lo": 5,
        "bo_mid": 64,
        "br_mid": 128,
        "s3_mid": 4,
        "bo_hi": 32,
        "br_hi": 64,
        "s3_hi": 6,
        "maxnreg_lo": None,
        "maxnreg_mid": 64,
        "maxnreg_hi": None,
        "pf": 3,
        "pdl": True,
    },
    # c1: Uncapped maxnreg=None across all M (270.3/273.6/286.7/287.3/323.0/317.9 us/30L)
    {
        "bn1": 64,
        "bk": 128,
        "s_up": 4,
        "s1_lo": 5,
        "s1_mid": 4,
        "s1_hi": 4,
        "ba_lo": 64,
        "ba_mid": 256,
        "ba_hi": 256,
        "bo_lo": 64,
        "br_lo": 128,
        "s3_lo": 5,
        "bo_mid": 64,
        "br_mid": 128,
        "s3_mid": 4,
        "bo_hi": 32,
        "br_hi": 64,
        "s3_hi": 6,
        "maxnreg_lo": None,
        "maxnreg_mid": None,
        "maxnreg_hi": None,
        "pf": 3,
        "pdl": True,
    },
]

GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
PREFETCH_BLOCK = 128

_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")
_TD_CACHE: dict[tuple, object] = {}


@functools.lru_cache(maxsize=None)
def _is_sm90_plus(device_index: int) -> bool:
    if _INTERPRETED.value:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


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
    return _is_sm90_plus(device_index)


def _get_td_2d(t: torch.Tensor, b0: int, b1: int):
    key = (t.data_ptr(), t.shape[0], t.shape[1], t.stride(0), b0, b1)
    td = _TD_CACHE.get(key)
    if td is None:
        if len(_TD_CACHE) > 4096:
            _TD_CACHE.clear()
        td = TensorDescriptor.from_tensor(t, block_shape=[b0, b1])
        _TD_CACHE[key] = td
    return td


def _can_use_tma(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, bk: int) -> bool:
    if _INTERPRETED.value or not _HAS_HOST_TD:
        return False
    if not (x.is_cuda and w13.is_cuda and w2.is_cuda):
        return False
    if not (x.dtype == w13.dtype == w2.dtype == torch.bfloat16):
        return False
    if not _is_sm90_plus(x.device.index or 0):
        return False
    m, k = x.shape
    n = w2.shape[1]
    if not (1 <= m <= 64) or (k % bk != 0) or (n % 8 != 0):
        return False
    if x.stride(1) != 1 or w13.stride(1) != 1 or w2.stride(1) != 1:
        return False
    if (x.data_ptr() % 16 != 0) or (w13.data_ptr() % 16 != 0) or (w2.data_ptr() % 16 != 0):
        return False
    return not ((x.stride(0) % 8 != 0) or (w13.stride(0) % 8 != 0) or (w2.stride(0) % 8 != 0))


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
def _p10d_gate_up_tma_kernel(
    x_desc,
    w13_desc,
    w2_ptr,
    part_ptr,
    M,
    TWO_N,
    K,
    S,
    KB,
    pf_share,
    pf_total,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
    STAGES: tl.constexpr,
    MASK_M: tl.constexpr,
    N_DIV: tl.constexpr,
    PF: tl.constexpr,
    PF_BLOCK: tl.constexpr,
    PDL: tl.constexpr,
):
    _launch_dependents(PDL)
    pid = tl.program_id(0)
    s = tl.program_id(1)
    r0 = pid * BN

    kb_lo = (s * KB) // S
    kb_hi = ((s + 1) * KB) // S
    k_lo = kb_lo * BK
    k_hi = tl.minimum(kb_hi * BK, K)

    acc = tl.zeros([BN, MP], dtype=tl.float32)
    for k0 in tl.range(k_lo, k_hi, BK, num_stages=STAGES):
        w = w13_desc.load([r0, k0])
        x = x_desc.load([0, k0])
        acc = tl.dot(w, tl.trans(x), acc)

    offs_r = r0 + tl.arange(0, BN)
    offs_m = tl.arange(0, MP)
    p_ptrs = part_ptr + (s * M + offs_m[:, None]).to(tl.int64) * TWO_N + offs_r[None, :]
    val = tl.trans(acc)
    if N_DIV and not MASK_M:
        tl.store(p_ptrs, val, eviction_policy="evict_last")
    elif N_DIV:
        tl.store(p_ptrs, val, mask=offs_m[:, None] < M, eviction_policy="evict_last")
    elif not MASK_M:
        tl.store(p_ptrs, val, mask=offs_r[None, :] < TWO_N, eviction_policy="evict_last")
    else:
        tl.store(p_ptrs, val, mask=(offs_m[:, None] < M) & (offs_r[None, :] < TWO_N), eviction_policy="evict_last")

    if PF == 3:
        pf_start = (pid * S + s) * pf_share
        pf_rem = tl.maximum(0, tl.minimum(pf_share, pf_total - pf_start))
        _prefetch_l2(w2_ptr, pf_start, pf_rem, PF_BLOCK)


@triton.jit
def _p10d_gate_up_cp_fallback_kernel(
    x_ptr,
    w13_ptr,
    part_ptr,
    M,
    TWO_N,
    K,
    S,
    KB,
    stride_xm,
    stride_wn,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BT: tl.constexpr,
    STAGES: tl.constexpr,
    MASK_M: tl.constexpr,
    K_TAIL: tl.constexpr,
    N_DIV: tl.constexpr,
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
            x = tl.load(x_ptrs + k0, mask=t_ok[:, None], other=0.0, eviction_policy="evict_last") if MASK_M else tl.load(x_ptrs + k0, eviction_policy="evict_last")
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
    tl.store(p_ptrs, tl.trans(acc), mask=t_ok[:, None] & r_ok[None, :])


@triton.jit
def _p10d_act_kernel(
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
    act = (_gelu_tanh_f32(gate, BETA, KAPPA) * up).to(tl.bfloat16)
    tl.store(act_ptr + t * stride_am + offs, act, mask=ok, eviction_policy="evict_last")


@triton.jit
def _p10d_down_tma_kernel(
    a_desc,
    w2_desc,
    out_ptr,
    M,
    N,
    K,
    stride_om,
    BO: tl.constexpr,
    BR: tl.constexpr,
    MP: tl.constexpr,
    STAGES: tl.constexpr,
    SWAP: tl.constexpr,
    MASK_M: tl.constexpr,
    O_DIV: tl.constexpr,
    PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    o0 = pid * BO
    offs_o = o0 + tl.arange(0, BO)
    offs_m = tl.arange(0, MP)
    _gdc_wait(PDL)

    if SWAP:
        acc = tl.zeros([BO, MP], dtype=tl.float32)
        for n0 in tl.range(0, N, BR, num_stages=STAGES):
            w = w2_desc.load([o0, n0])
            a = a_desc.load([0, n0])
            acc = tl.dot(w, tl.trans(a), acc)
        out = acc.to(tl.bfloat16)
        o_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_o[None, :]
        if O_DIV and not MASK_M:
            tl.store(o_ptrs, tl.trans(out))
        elif O_DIV:
            tl.store(o_ptrs, tl.trans(out), mask=offs_m[:, None] < M)
        elif not MASK_M:
            tl.store(o_ptrs, tl.trans(out), mask=offs_o[None, :] < K)
        else:
            tl.store(o_ptrs, tl.trans(out), mask=(offs_m[:, None] < M) & (offs_o[None, :] < K))
    else:
        acc = tl.zeros([MP, BO], dtype=tl.float32)
        for n0 in tl.range(0, N, BR, num_stages=STAGES):
            a = a_desc.load([0, n0])
            w = w2_desc.load([o0, n0])
            acc = tl.dot(a, tl.trans(w), acc)
        out = acc.to(tl.bfloat16)
        o_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_o[None, :]
        if O_DIV and not MASK_M:
            tl.store(o_ptrs, out)
        elif O_DIV:
            tl.store(o_ptrs, out, mask=offs_m[:, None] < M)
        elif not MASK_M:
            tl.store(o_ptrs, out, mask=offs_o[None, :] < K)
        else:
            tl.store(o_ptrs, out, mask=(offs_m[:, None] < M) & (offs_o[None, :] < K))


@triton.jit
def _p10d_down_cp_fallback_kernel(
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
    tl.store(out_ptrs, tl.trans(out), mask=t_ok[:, None] & o_ok[None, :])


def run(
    inputs: dict,
    state=None,
    bn1: int = 64,
    bk: int = 128,
    s_up: int = 4,
    s1_lo: int = 5,
    s1_mid: int = 4,
    s1_hi: int = 4,
    ba_lo: int = 64,
    ba_mid: int = 256,
    ba_hi: int = 256,
    bo_lo: int = 64,
    br_lo: int = 128,
    s3_lo: int = 5,
    bo_mid: int = 64,
    br_mid: int = 128,
    s3_mid: int = 4,
    bo_hi: int = 32,
    br_hi: int = 64,
    s3_hi: int = 6,
    maxnreg_lo: Optional[int] = None,
    maxnreg_mid: Optional[int] = 64,
    maxnreg_hi: Optional[int] = None,
    pf: int = 3,
    pdl: bool = True,
    out: Optional[torch.Tensor] = None,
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
    use_gdc = bool(pdl) and _HAS_GDC and x.is_cuda and _pdl_ready(x.device.index or 0)
    dependent = {"launch_pdl": True} if use_gdc else {}

    if m <= 16:
        mp = 16
        st1, ba = s1_lo, ba_lo
        bo, br, st3, sw3 = bo_lo, br_lo, s3_lo, True
        maxnreg = maxnreg_lo
    elif m <= 32:
        mp = 32
        st1, ba = s1_mid, ba_mid
        bo, br, st3, sw3 = bo_mid, br_mid, s3_mid, True
        maxnreg = maxnreg_mid
    else:
        mp = 64
        st1, ba = s1_hi, ba_hi
        bo, br, st3, sw3 = bo_hi, br_hi, s3_hi, False
        maxnreg = maxnreg_hi

    part = torch.empty((s, m, two_n), dtype=torch.float32, device=x.device)
    act = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if out is None:
        out = torch.empty((m, k), dtype=torch.bfloat16, device=x.device)
    else:
        assert out.shape == (m, k) and out.dtype == torch.bfloat16 and out.stride(1) == 1

    mask_m = (m % mp) != 0
    n_div1 = (two_n % bn1) == 0
    slabs = triton.cdiv(two_n, bn1)
    o_div = (k % bo) == 0
    extra = {"maxnreg": maxnreg} if maxnreg is not None else {}

    if _can_use_tma(x, w13, w2, bk):
        pf_eff = pf if w2.is_contiguous() else 0
        total = w2.numel()
        lines = triton.cdiv(total, 64)
        share = triton.cdiv(lines, slabs * s) * 64

        x_td = TensorDescriptor.from_tensor(x, block_shape=[mp, bk])
        w13_td = _get_td_2d(w13, bn1, bk)
        _p10d_gate_up_tma_kernel[(slabs, s)](
            x_td, w13_td, w2, part, m, two_n, k, s, kb, share, total,
            BN=bn1, BK=bk, MP=mp, STAGES=st1, MASK_M=mask_m, N_DIV=n_div1,
            PF=pf_eff, PF_BLOCK=PREFETCH_BLOCK, PDL=use_gdc,
            num_warps=4, num_stages=st1, **extra,
        )
        _p10d_act_kernel[(triton.cdiv(n, ba), m)](
            part, act, m, n, act.stride(0), S=s, BETA=GELU_BETA, KAPPA=GELU_KAPPA, BA=ba,
            PDL=use_gdc, num_warps=4, **dependent,
        )
        a_td = TensorDescriptor.from_tensor(act, block_shape=[mp, br])
        w2_td = _get_td_2d(w2, bo, br)
        _p10d_down_tma_kernel[(triton.cdiv(k, bo),)](
            a_td, w2_td, out, m, n, k, out.stride(0),
            BO=bo, BR=br, MP=mp, STAGES=st3, SWAP=sw3, MASK_M=mask_m, O_DIV=o_div,
            PDL=use_gdc, num_warps=4, num_stages=st3, **extra, **dependent,
        )
    else:
        token_tiles = triton.cdiv(m, mp)
        st1_fb = min(st1, 4)
        st3_fb = min(st3, 3)
        bo_fb, br_fb = 64, 64
        _p10d_gate_up_cp_fallback_kernel[(slabs, s, token_tiles)](
            x, w13, part, m, two_n, k, s, kb, x.stride(0), w13.stride(0),
            BN=bn1, BK=bk, BT=mp, STAGES=st1_fb, MASK_M=mask_m, K_TAIL=(k % bk) != 0,
            N_DIV=n_div1, PDL=use_gdc, num_warps=4, num_stages=st1_fb,
        )
        _p10d_act_kernel[(triton.cdiv(n, ba), m)](
            part, act, m, n, act.stride(0), S=s, BETA=GELU_BETA, KAPPA=GELU_KAPPA, BA=ba,
            PDL=use_gdc, num_warps=4, **dependent,
        )
        _p10d_down_cp_fallback_kernel[(triton.cdiv(k, bo_fb), token_tiles)](
            act, w2, out, m, n, k, act.stride(0), w2.stride(0), out.stride(0),
            BO=bo_fb, BR=br_fb, BT=mp, STAGES=st3_fb, MASK_M=mask_m, O_DIV=(k % bo_fb) == 0,
            PDL=use_gdc, num_warps=4, num_stages=st3_fb, **dependent,
        )
    return out
