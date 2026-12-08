"""dense_mlp in three launches: Wave-3 synthesis combining p3c_splitk_bands' fast M=8 path with p6d_wgmma_pf4's M=30/32/64
wins (unmasked K-loop in Launch 1, Hopper WGMMA bo_big=64 in Launch 3, vectorized warps2=4 Launch 2, pf=4/pf=3 sweep).

out [m, k] = w2 @ (gelu_tanh(w13[:n] @ x) * (w13[n:] @ x)) at decode m (1 to 64), k = 2816 and n = 1056 per rank.

Root-cause fixes from round6d (resolving p6d c2's +30.2 us M=8 regression while keeping its -6.9 us / -24.7 us hot
M=64 win and testing warps2=4 + pf=4 together for the first time):
1. MASK_M: tl.constexpr = (m < bt): at M = 8 (BT = 16), safe_t = min(offs_t, 7) clamped 8 of 16 rows onto row 7,
   doubling L2 reads and causing an 8x L2 bank hotspot on row 7 across 132 + 88 CTAs (+41.4 us hot). Masking t_ok
   only when m < bt eliminates all OOB L2 traffic at M = 8 (and M = 30) while staying 100% unmasked at M = 16, 32, 64.
2. Pipelined Launch 3 N-loop (peel_n_big knob): at N = 1056, BR = 128 has 8 full tiles + 1 32-element tail. Keeping
   all 9 tiles inside tl.range(0, N, BR, num_stages=STAGES) (with safe_o eliminating o_ok) avoids draining the
   6-stage cp.async pipeline before an unpipelined synchronous 9th tile. Launch 1 still uses a 100% unmasked w load
   whenever K % BK == 0 (K_TAIL = False at K = 2816).
3. Lean single-path Launch 2 with warps2 = 4 (26-32 regs, zero code duplication, unrolled tl.static_range(1, S)),
   combining warps2 = 4 with pf = 4 (and A/B pf = 3, ba = 128/256, bo = 32/64, evict3 = True/False).

Math and roundings match stock exactly (bf16 MMA compiled for GPU, TRITON_INTERPRET tf32 switch for CPU check, exact
RNE bit roundings, fixed split-order reduction). Deterministic, no atomics, no host syncs, zero prepare() state,
CUDA-graph safe.
"""

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "dense_mlp"
NAME = "p8d-bo64-pf4-w4"
BUILDS_ON = [
    "kernel swarm pass 3, candidates/p3c_splitk_bands.py (P3C): three-launch split-K dense MLP baseline, vectorized "
    "warps2=4 Launch 2 with pf=4/pf=3 w2 L2 prefetch, M-band token tiles, and pipelined down loop",
    "kernel swarm pass 6, candidates/p6d_wgmma_pf4.py: unmasked Launch 1 K-loop, Hopper WGMMA bo_big=64 Launch 3, "
    "evict3 knob, and round6d H200 measurements",
    "kernel swarm pass 2, candidates/d2_splitk3.py (D2): split-K dense MLP with fp32 partials and swap-AB down",
    "vLLM v0.32.0 Gemma4MLP decode path: MergedColumnParallelLinear gate_up, GeluAndMul(approximate='tanh') "
    "(csrc/activation_kernels.cu), down F.linear",
    "kernel swarm pass 1, candidates/s2_splitk.py (S2) and s5_nosort_stream.py (S5): fixed-order split-K partials, "
    "RNE-on-bits rounding, and g / (1 + exp(-2u)) tanh-GELU",
    "kernel swarm pass 2, candidates/s4_swapab.py (S4) and s5_swapscan_pdl.py (S5): bf16 MMA compiled with "
    "TRITON_INTERPRET tf32 switch and triton.language.extra.cuda gdc_launch_dependents / gdc_wait with launch_pdl",
    "PTX ISA prefetch.global.L2 and griddepcontrol (NVIDIA); Triton tutorial 03-matrix-multiplication",
]

# CONFIGS[0] is timed first. Single-config dominance across M=8, 30, 32, 64 with clean 1-knob A/Bs.
CONFIGS: list[dict] = [
    # c0: All-M champion combine — p7d c5 (bo=64, s3=4, warps2=4, pf=4, 321.8 us @ M=30/32) + p7d c0/c2 (peel_n_big=False, 364.4 us @ M=64)
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 256, "ba_small": 64, "warps2": 4, "bo": 64,
     "bo_big": 64, "br": 128, "s3": 4, "s3_big": 3, "warps3": 4, "pf": 4, "evict3": True, "peel_n_big": False,
     "pdl": True},
    # c1: ba=128 + bo=64 + s3=4 + pf=4 + peel_n_big=False
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 128, "ba_small": 64, "warps2": 4, "bo": 64,
     "bo_big": 64, "br": 128, "s3": 4, "s3_big": 3, "warps3": 4, "pf": 4, "evict3": True, "peel_n_big": False,
     "pdl": True},
    # c2: ba=128 + bo=64 + s3=4 + pf=3 + peel_n_big=False (tests pf=3 M=8 297 us with bo=64)
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 128, "ba_small": 64, "warps2": 4, "bo": 64,
     "bo_big": 64, "br": 128, "s3": 4, "s3_big": 3, "warps3": 4, "pf": 3, "evict3": True, "peel_n_big": False,
     "pdl": True},
    # c3: bo=64 + s3=5 (extra stage on BT<=32) + ba=256 + pf=4 + peel_n_big=False
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 256, "ba_small": 64, "warps2": 4, "bo": 64,
     "bo_big": 64, "br": 128, "s3": 5, "s3_big": 3, "warps3": 4, "pf": 4, "evict3": True, "peel_n_big": False,
     "pdl": True},
    # c4: bo=64 + s3=4 + s3_big=4 (extra stage at M=64) + ba=128 + pf=4 + peel_n_big=False
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 128, "ba_small": 64, "warps2": 4, "bo": 64,
     "bo_big": 64, "br": 128, "s3": 4, "s3_big": 4, "warps3": 4, "pf": 4, "evict3": True, "peel_n_big": False,
     "pdl": True},
    # c5: bo=64 + s3=4 + evict3=False + ba=128 + pf=4 + peel_n_big=False
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 128, "ba_small": 64, "warps2": 4, "bo": 64,
     "bo_big": 64, "br": 128, "s3": 4, "s3_big": 3, "warps3": 4, "pf": 4, "evict3": False, "peel_n_big": False,
     "pdl": True},
]  # fmt: skip

GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
PREFETCH_BLOCK = 128
_P7D_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
_P7D_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _p7d_pdl_ready(device_index: int) -> bool:
    if _P7D_INTERPRETED.value or not _P7D_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _p7d_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _P7D_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _p7d_wait(PDL: tl.constexpr):
    if PDL:
        if not _P7D_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _p7d_rne(v):
    """Round fp32 to nearest bf16, ties to even, kept as fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _p7d_mma(a, b, acc):
    """acc + a @ b for bf16 tiles: bf16 MMA on GPU, tf32-widened exact dot under CPU interpreter only."""
    if _P7D_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _p7d_prefetch_l2(base_ptr, start, count, BLOCK: tl.constexpr):
    """Issue L2 prefetch hints for bf16 range [start, start + count), one per 128-byte line (64 bf16)."""
    if not _P7D_INTERPRETED:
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
def _p7d_gate_up_split_kernel(x_ptr, w13_ptr, w2_ptr, part_ptr, M, N, K, S, blocks, stride_xm, stride_wn, pf_share,
                              pf_total, BH: tl.constexpr, BK: tl.constexpr, BT: tl.constexpr, STAGES: tl.constexpr,
                              MASK_M: tl.constexpr, K_TAIL: tl.constexpr, PF: tl.constexpr, PF_BLOCK: tl.constexpr,
                              PDL: tl.constexpr):  # fmt: skip
    _p7d_launch_dependents(PDL)
    pid = tl.program_id(0)
    s = tl.program_id(1)
    tid = tl.program_id(2)

    offs_r = tl.arange(0, 2 * BH)
    col = pid * BH + (offs_r % BH)
    r_ok = col < N
    safe_col = tl.minimum(col, N - 1)
    safe_row = tl.where(offs_r < BH, safe_col, safe_col + N)
    row = tl.where(offs_r < BH, col, col + N)

    offs_k = tl.arange(0, BK)
    offs_t = tid * BT + tl.arange(0, BT)
    t_ok = offs_t < M

    w_ptrs = w13_ptr + safe_row[:, None] * stride_wn + offs_k[None, :]
    x_ptrs = x_ptr + offs_t[None, :] * stride_xm + offs_k[:, None]

    k_lo = s * blocks * BK
    k_hi = tl.minimum(k_lo + blocks * BK, K)

    acc = tl.zeros([2 * BH, BT], dtype=tl.float32)
    if not K_TAIL:
        # K is an exact multiple of BK (e.g. K=2816, BK=64): zero k_ok mask, zero tail branch.
        for k0 in tl.range(k_lo, k_hi, BK, num_stages=STAGES):
            w = tl.load(w_ptrs + k0, eviction_policy="evict_first")
            if MASK_M:
                xt = tl.load(x_ptrs + k0, mask=t_ok[None, :], other=0.0)
            else:
                xt = tl.load(x_ptrs + k0)
            acc = _p7d_mma(w, xt, acc)
    else:
        for k0 in tl.range(k_lo, k_hi, BK, num_stages=STAGES):
            k_ok = offs_k < K - k0
            w = tl.load(w_ptrs + k0, mask=k_ok[None, :], other=0.0, eviction_policy="evict_first")
            if MASK_M:
                xt = tl.load(x_ptrs + k0, mask=k_ok[:, None] & t_ok[None, :], other=0.0)
            else:
                xt = tl.load(x_ptrs + k0, mask=k_ok[:, None], other=0.0)
            acc = _p7d_mma(w, xt, acc)

    p_ptrs = part_ptr + (s * M + offs_t[None, :]) * (2 * N) + row[:, None]
    tl.store(p_ptrs, acc, mask=r_ok[:, None] & t_ok[None, :])

    if PF == 3:
        if tid == 0:
            pf_start = (pid * S + s) * pf_share
            pf_rem = tl.maximum(0, tl.minimum(pf_share, pf_total - pf_start))
            _p7d_prefetch_l2(w2_ptr, pf_start, pf_rem, PF_BLOCK)


@triton.jit
def _p7d_act_kernel(part_ptr, act_ptr, w2_ptr, M, N, stride_am, pf_share, pf_total, S: tl.constexpr,
                    BETA: tl.constexpr, KAPPA: tl.constexpr, BA: tl.constexpr, PF: tl.constexpr,
                    PF_BLOCK: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    _p7d_launch_dependents(PDL)
    q = tl.program_id(0)
    t = tl.program_id(1)
    offs = q * BA + tl.arange(0, BA)
    ok = offs < N
    _p7d_wait(PDL)
    base = part_ptr + t * (2 * N)
    gate = tl.load(base + offs, mask=ok, other=0.0)
    up = tl.load(base + N + offs, mask=ok, other=0.0)
    for s in tl.static_range(1, S):
        sb = base + s * M * (2 * N)
        gate += tl.load(sb + offs, mask=ok, other=0.0)
        up += tl.load(sb + N + offs, mask=ok, other=0.0)
    if PF == 4:
        pf_start = (t * tl.num_programs(0) + q) * pf_share
        pf_rem = tl.maximum(0, tl.minimum(pf_share, pf_total - pf_start))
        _p7d_prefetch_l2(w2_ptr, pf_start, pf_rem, PF_BLOCK)
    gate = _p7d_rne(gate)
    up = _p7d_rne(up)
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    gelu = _p7d_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
    act = _p7d_rne(gelu * up).to(tl.bfloat16)
    tl.store(act_ptr + t * stride_am + offs, act, mask=ok)


@triton.jit
def _p7d_down_kernel(act_ptr, w2_ptr, out_ptr, M, N, K, stride_am, stride_wk, stride_om, BO: tl.constexpr,
                     BR: tl.constexpr, BT: tl.constexpr, STAGES: tl.constexpr, MASK_M: tl.constexpr,
                     PEEL_N: tl.constexpr, EVICT3: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    pid = tl.program_id(0)
    tid = tl.program_id(1)
    offs_o = pid * BO + tl.arange(0, BO)
    o_ok = offs_o < K
    safe_o = tl.minimum(offs_o, K - 1)
    offs_t = tid * BT + tl.arange(0, BT)
    t_ok = offs_t < M
    offs_r = tl.arange(0, BR)

    w_ptrs = w2_ptr + safe_o[:, None] * stride_wk + offs_r[None, :]
    a_ptrs = act_ptr + offs_t[None, :] * stride_am + offs_r[:, None]

    _p7d_wait(PDL)

    acc = tl.zeros([BO, BT], dtype=tl.float32)
    if PEEL_N:
        n_full = (N // BR) * BR
        for n0 in tl.range(0, n_full, BR, num_stages=STAGES):
            if EVICT3:
                w = tl.load(w_ptrs + n0, eviction_policy="evict_first")
            else:
                w = tl.load(w_ptrs + n0)
            if MASK_M:
                a = tl.load(a_ptrs + n0, mask=t_ok[None, :], other=0.0)
            else:
                a = tl.load(a_ptrs + n0)
            acc = _p7d_mma(w, a, acc)
        if n_full < N:
            r_ok = offs_r < N - n_full
            if EVICT3:
                w = tl.load(w_ptrs + n_full, mask=r_ok[None, :], other=0.0, eviction_policy="evict_first")
            else:
                w = tl.load(w_ptrs + n_full, mask=r_ok[None, :], other=0.0)
            if MASK_M:
                a = tl.load(a_ptrs + n_full, mask=r_ok[:, None] & t_ok[None, :], other=0.0)
            else:
                a = tl.load(a_ptrs + n_full, mask=r_ok[:, None], other=0.0)
            acc = _p7d_mma(w, a, acc)
    else:
        for n0 in tl.range(0, N, BR, num_stages=STAGES):
            r_ok = offs_r < N - n0
            if EVICT3:
                w = tl.load(w_ptrs + n0, mask=r_ok[None, :], other=0.0, eviction_policy="evict_first")
            else:
                w = tl.load(w_ptrs + n0, mask=r_ok[None, :], other=0.0)
            if MASK_M:
                a = tl.load(a_ptrs + n0, mask=r_ok[:, None] & t_ok[None, :], other=0.0)
            else:
                a = tl.load(a_ptrs + n0, mask=r_ok[:, None], other=0.0)
            acc = _p7d_mma(w, a, acc)

    out = _p7d_rne(acc).to(tl.bfloat16)
    tl.store(out_ptr + offs_t[None, :] * stride_om + offs_o[:, None], out, mask=o_ok[:, None] & t_ok[None, :])


def run(inputs: dict, state, bh: int = 32, bk: int = 64, split: int = 4, s1: int = 6, warps1: int = 4, ba: int = 256,
        ba_small: int = 64, warps2: int = 4, bo: int = 32, bo_big: int = 64, br: int = 128, s3: int = 6,
        s3_big: int = 3, warps3: int = 4, pf: int = 4, evict3: bool = True, peel_n_big: bool = False,
        pdl: bool = True, out: torch.Tensor | None = None) -> torch.Tensor:  # fmt: skip
    x = inputs["x"]
    if x.stride(1) != 1:
        x = x.contiguous()
    w13, w2 = inputs["w13"], inputs["w2"]
    m, k = x.shape
    n = w2.shape[1]
    assert w13.shape == (2 * n, k) and w2.shape == (k, n), "w13 [2n, k], w2 [k, n]"
    assert w13.stride(1) == 1 and w2.stride(1) == 1, "weights last dimension must be contiguous"
    blocks_total = triton.cdiv(k, bk)
    s = max(1, min(split, blocks_total))
    blocks = triton.cdiv(blocks_total, s)
    assert 2 * n * w13.stride(0) < 2**31 and k * w2.stride(0) < 2**31, "int32 weight offsets"
    assert m * max(k, n) < 2**31 and s * m * 2 * n < 2**31, "int32 activation and partial offsets"

    pf_eff = pf if w2.is_contiguous() else 0
    use_gdc = bool(pdl) and _P7D_HAS_GDC
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _p7d_pdl_ready(x.device.index or 0) else {}

    bt = 16 if m <= 16 else 32 if m <= 32 else 64
    mask_m = (m % bt) != 0
    k_tail = (k % bk) != 0
    peel_n = bool(peel_n_big) and (bt > 32)
    act_cols = ba_small if m <= 16 else ba
    out_cols = bo_big if bt > 32 else bo
    stages3 = s3_big if bt > 32 else s3

    slabs = triton.cdiv(n, bh)
    token_tiles = triton.cdiv(m, bt)
    act_grid = (triton.cdiv(n, act_cols), m)

    total = w2.numel()
    lines = triton.cdiv(total, 64)
    share1 = triton.cdiv(lines, slabs * s) * 64
    share2 = triton.cdiv(lines, act_grid[0] * act_grid[1]) * 64

    part = torch.empty((s, m, 2 * n), dtype=torch.float32, device=x.device)
    act = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if out is None:
        out = torch.empty((m, k), dtype=torch.bfloat16, device=x.device)
    else:
        assert out.shape == (m, k) and out.dtype == torch.bfloat16 and out.stride(1) == 1
        assert m * out.stride(0) < 2**31, "int32 output offsets"

    _p7d_gate_up_split_kernel[(slabs, s, token_tiles)](
        x, w13, w2, part, m, n, k, s, blocks, x.stride(0), w13.stride(0), share1, total, BH=bh, BK=bk, BT=bt,
        STAGES=s1, MASK_M=mask_m, K_TAIL=k_tail, PF=pf_eff, PF_BLOCK=PREFETCH_BLOCK, PDL=use_gdc, num_warps=warps1,
        num_stages=s1,
    )  # fmt: skip
    _p7d_act_kernel[act_grid](
        part, act, w2, m, n, act.stride(0), share2, total, S=s, BETA=GELU_BETA, KAPPA=GELU_KAPPA, BA=act_cols,
        PF=pf_eff, PF_BLOCK=PREFETCH_BLOCK, PDL=use_gdc, num_warps=warps2, **dependent,
    )  # fmt: skip
    _p7d_down_kernel[(triton.cdiv(k, out_cols), token_tiles)](
        act, w2, out, m, n, k, act.stride(0), w2.stride(0), out.stride(0), BO=out_cols, BR=br, BT=bt, STAGES=stages3,
        MASK_M=mask_m, PEEL_N=peel_n, EVICT3=bool(evict3), PDL=use_gdc, num_warps=warps3, num_stages=stages3,
        **dependent,
    )  # fmt: skip
    return out
