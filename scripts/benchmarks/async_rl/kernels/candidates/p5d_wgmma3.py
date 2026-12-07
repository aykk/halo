"""dense_mlp in three launches: systematic upgrade of p3c_splitk_bands c1 with unmasked interior K/N loops (safe_t and
safe_col clamping plus peeled full-tile loops), an exact 1-wave Launch 2 activation combine (BA = 32 dividing N = 1056
with zero wasted tail CTAs, 33 * 4 = 132 CTAs at M = 30/32 and M = 64), Hopper WGMMA BO = 64 in Launch 3 at BT = 32
as well as BT = 64 (plus A/B configs for BR = 256 5-step down, 132-CTA equal-slab down, and S = 2 BK = 128), and
interleaved late-K w2 L2 prefetch.

out [m, k] = w2 @ (gelu_tanh(w13[:n] @ x) * (w13[n:] @ x)) at decode m (1 to 64), k = 2816 and n = 1056 per rank.

Data flow:
- Launch 1, grid (cdiv(n, BH), S, cdiv(m, BT)): stacks gate and up rows [2 * BH, BK], streams over its k split with
  unmasked interior tiles (only a K % BK tail is masked), writes fp32 partials part [S, m, 2 * n], and prefetches w2
  into L2 (PF = 3 post-store or PF = 5 interleaved across the final two full K tiles before tl.store(part)). Calls
  griddepcontrol.launch_dependents at start; never carries launch_pdl.
- Launch 2 (PDL), grid (cdiv(n, BA), cdiv(m, TM)): BA = 32 (33 exact tiles for N = 1056), TM = 8 for M <= 32 (132 CTAs
  at M = 30/32) and TM = 16 for M > 32 (132 CTAs at M = 64). Unrolled tl.static_range(1, S) partial loads issue
  together in one L2 round-trip, apply stock's exact RNE roundings and tanh-GELU, and store bf16 act [m, n].
- Launch 3 (PDL), grid (P_out, cdiv(m, BT)): either fixed WGMMA tiles (BO = 64 -> 44 CTAs or BO = 32 -> 88 CTAs) or
  132-CTA equal-slab down (P_out = 132, 21-22 rows/CTA, BO = 32). Unmasked interior N-loop over [0, (N // BR) * BR)
  followed by one masked N % BR tail, then exact RNE store to bf16 out [m, k].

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
NAME = "p5d-wgmma3-1wave"
BUILDS_ON = [
    "kernel swarm pass 3, candidates/p3c_splitk_bands.py (P3C): three-launch split-K dense MLP baseline (c1 winner), "
    "stacked gate/up tile, unrolled split combine, w2 L2 prefetch (pf = 3), within-call PDL and M-band token tiles",
    "kernel swarm pass 2, candidates/d2_splitk3.py (D2) and d1_slab.py (D1): split-K dense MLP, swap-AB down, and "
    "equal-slab row partitioning",
    "vLLM v0.32.0 Gemma4MLP decode path: MergedColumnParallelLinear gate_up, GeluAndMul(approximate='tanh') "
    "(csrc/activation_kernels.cu), down F.linear",
    "kernel swarm pass 1, candidates/s2_splitk.py (S2) and s5_nosort_stream.py (S5): fixed-order split-K partials, "
    "RNE-on-bits rounding, and g / (1 + exp(-2u)) tanh-GELU",
    "kernel swarm pass 2, candidates/s4_swapab.py (S4) and s5_swapscan_pdl.py (S5): bf16 MMA compiled with "
    "TRITON_INTERPRET tf32 switch and triton.language.extra.cuda gdc_launch_dependents / gdc_wait with launch_pdl",
    "PTX ISA prefetch.global.L2 and griddepcontrol (NVIDIA); Triton tutorial 03-matrix-multiplication",
]

# CONFIGS[0] is timed first. Systematic A/B sweep over p3c_splitk_bands c1.
CONFIGS: list[dict] = [
    # c0: WGMMA BO=64 at ALL M (44 CTAs, s3=4 at BT<=32, s3_big=3 at BT=64) + 1-wave L2 (BA=32) + unmasked + pf=3
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 32, "bo": 64, "bo_big": 64, "br": 128, "br_big": 128,
     "s3": 4, "s3_big": 3, "warps3": 4, "pf": 3, "equal_slab": False, "pdl": True},
    # c1: A/B of interleaved late-K w2 prefetch (pf=5) vs c0 (pf=3)
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 32, "bo": 64, "bo_big": 64, "br": 128, "br_big": 128,
     "s3": 4, "s3_big": 3, "warps3": 4, "pf": 5, "equal_slab": False, "pdl": True},
    # c2: A/B of BO=32 (88 CTAs, s3=6) at BT<=32 vs c0 BO=64 (direct upgrade of p3c c1 + 1-wave L2 + unmasked + bo_big=64)
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 32, "bo": 32, "bo_big": 64, "br": 128, "br_big": 128,
     "s3": 6, "s3_big": 3, "warps3": 4, "pf": 3, "equal_slab": False, "pdl": True},
    # c3: A/B of BO=32 BR=256 (5-step down: 4 unmasked + 1 tail, s3=4 -> 96 KB) vs c2 BR=128
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 32, "bo": 32, "bo_big": 64, "br": 256, "br_big": 128,
     "s3": 4, "s3_big": 3, "warps3": 4, "pf": 3, "equal_slab": False, "pdl": True},
    # c4: A/B of 132-CTA equal-slab down (P=132, BO=32, s3=6 -> 82 KB, 100% SM fill) vs 88-CTA (c2) and 44-CTA WGMMA (c0)
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 32, "bo": 32, "bo_big": 32, "br": 128, "br_big": 128,
     "s3": 6, "s3_big": 4, "warps3": 4, "pf": 3, "equal_slab": True, "pdl": True},
    # c5: A/B of S=2 BH=16 BK=128 (132 CTAs, 256B bursts, half partials) in Launch 1 + 1-wave L2 + WGMMA BO=64 Down
    {"bh": 16, "bk": 128, "split": 2, "s1": 4, "warps1": 4, "ba": 32, "bo": 64, "bo_big": 64, "br": 128, "br_big": 128,
     "s3": 4, "s3_big": 3, "warps3": 4, "pf": 3, "equal_slab": False, "pdl": True},
]  # fmt: skip

DEFAULT_SMS = 132
GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
PREFETCH_BLOCK = 128
_P5W_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
_P5W_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _p5w_pdl_ready(device_index: int) -> bool:
    if _P5W_INTERPRETED.value or not _P5W_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


def _sm_count(device: torch.device) -> int:
    if device.type == "cuda":
        return torch.cuda.get_device_properties(device).multi_processor_count
    return DEFAULT_SMS


@triton.jit
def _p5w_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _P5W_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _p5w_wait(PDL: tl.constexpr):
    if PDL:
        if not _P5W_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _p5w_rne(v):
    """Round fp32 to nearest bf16, ties to even, kept as fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _p5w_mma(a, b, acc):
    """acc + a @ b for bf16 tiles: bf16 MMA on GPU, tf32-widened exact dot under CPU interpreter only."""
    if _P5W_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _p5w_prefetch_l2(base_ptr, start, count, BLOCK: tl.constexpr):
    """Issue L2 prefetch hints for bf16 range [start, start + count), one per 128-byte line (64 bf16)."""
    if not _P5W_INTERPRETED:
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
def _p5w_gate_up_split_kernel(x_ptr, w13_ptr, w2_ptr, part_ptr, M, N, K, S, blocks, stride_xm, stride_wn, pf_share,
                              pf_total, BH: tl.constexpr, BK: tl.constexpr, BT: tl.constexpr, STAGES: tl.constexpr,
                              PF: tl.constexpr, PF_BLOCK: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    _p5w_launch_dependents(PDL)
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
    safe_t = tl.minimum(offs_t, M - 1)

    w_ptrs = w13_ptr + safe_row[:, None] * stride_wn + offs_k[None, :]
    x_ptrs = x_ptr + safe_t[None, :] * stride_xm + offs_k[:, None]

    k_lo = s * blocks * BK
    k_hi = tl.minimum(k_lo + blocks * BK, K)
    k_full_end = (K // BK) * BK
    k_full_lo = tl.minimum(k_lo, k_full_end)
    k_full_hi = tl.maximum(k_full_lo, tl.minimum(k_hi, k_full_end))

    acc = tl.zeros([2 * BH, BT], dtype=tl.float32)

    if PF == 5:
        k_pipe_hi = tl.maximum(k_full_lo, k_full_hi - 2 * BK)
        for k0 in tl.range(k_full_lo, k_pipe_hi, BK, num_stages=STAGES):
            w = tl.load(w_ptrs + k0, eviction_policy="evict_first")
            xt = tl.load(x_ptrs + k0)
            acc = _p5w_mma(w, xt, acc)
        pf_start = (pid * S + s) * pf_share
        pf_rem = tl.maximum(0, tl.minimum(pf_share, pf_total - pf_start))
        pf_half = tl.minimum(((pf_rem // 2 + 63) // 64) * 64, pf_rem)
        if k_pipe_hi < k_full_hi:
            w = tl.load(w_ptrs + k_pipe_hi, eviction_policy="evict_first")
            xt = tl.load(x_ptrs + k_pipe_hi)
            if tid == 0:
                _p5w_prefetch_l2(w2_ptr, pf_start, pf_half, PF_BLOCK)
            acc = _p5w_mma(w, xt, acc)
        k_last = k_pipe_hi + BK
        if k_last < k_full_hi:
            w = tl.load(w_ptrs + k_last, eviction_policy="evict_first")
            xt = tl.load(x_ptrs + k_last)
            if tid == 0:
                _p5w_prefetch_l2(w2_ptr, pf_start + pf_half, pf_rem - pf_half, PF_BLOCK)
            acc = _p5w_mma(w, xt, acc)
        elif k_pipe_hi >= k_full_hi:
            if tid == 0:
                _p5w_prefetch_l2(w2_ptr, pf_start, pf_rem, PF_BLOCK)
        elif k_last >= k_full_hi:
            if tid == 0:
                _p5w_prefetch_l2(w2_ptr, pf_start + pf_half, pf_rem - pf_half, PF_BLOCK)
    else:
        for k0 in tl.range(k_full_lo, k_full_hi, BK, num_stages=STAGES):
            w = tl.load(w_ptrs + k0, eviction_policy="evict_first")
            xt = tl.load(x_ptrs + k0)
            acc = _p5w_mma(w, xt, acc)

    if tl.maximum(k_lo, k_full_end) < k_hi:
        k_ok = offs_k < K - k_full_end
        w = tl.load(w_ptrs + k_full_end, mask=k_ok[None, :], other=0.0, eviction_policy="evict_first")
        xt = tl.load(x_ptrs + k_full_end, mask=k_ok[:, None], other=0.0)
        acc = _p5w_mma(w, xt, acc)

    p_ptrs = part_ptr + (s * M + offs_t[None, :]) * (2 * N) + row[:, None]
    tl.store(p_ptrs, acc, mask=r_ok[:, None] & t_ok[None, :])

    if PF == 3:
        if tid == 0:
            pf_start = (pid * S + s) * pf_share
            pf_rem = tl.maximum(0, tl.minimum(pf_share, pf_total - pf_start))
            _p5w_prefetch_l2(w2_ptr, pf_start, pf_rem, PF_BLOCK)


@triton.jit
def _p5w_act_1wave_kernel(part_ptr, act_ptr, M, N, stride_am, S: tl.constexpr, BETA: tl.constexpr,
                          KAPPA: tl.constexpr, BA: tl.constexpr, TM: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    _p5w_launch_dependents(PDL)
    q = tl.program_id(0)
    tm = tl.program_id(1)
    offs_n = q * BA + tl.arange(0, BA)
    offs_t = tm * TM + tl.arange(0, TM)
    ok = (offs_t[:, None] < M) & (offs_n[None, :] < N)
    _p5w_wait(PDL)
    base = part_ptr + offs_t[:, None] * (2 * N)
    gate = tl.load(base + offs_n[None, :], mask=ok, other=0.0)
    up = tl.load(base + N + offs_n[None, :], mask=ok, other=0.0)
    for s in tl.static_range(1, S):
        sb = base + s * M * (2 * N)
        gate += tl.load(sb + offs_n[None, :], mask=ok, other=0.0)
        up += tl.load(sb + N + offs_n[None, :], mask=ok, other=0.0)
    gate = _p5w_rne(gate)
    up = _p5w_rne(up)
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    gelu = _p5w_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
    act = _p5w_rne(gelu * up).to(tl.bfloat16)
    tl.store(act_ptr + offs_t[:, None] * stride_am + offs_n[None, :], act, mask=ok)


@triton.jit
def _p5w_down_kernel(act_ptr, w2_ptr, out_ptr, M, N, K, P, stride_am, stride_wk, stride_om, BO: tl.constexpr,
                     BR: tl.constexpr, BT: tl.constexpr, STAGES: tl.constexpr, EQUAL_SLAB: tl.constexpr,
                     PDL: tl.constexpr):  # fmt: skip
    pid = tl.program_id(0)
    tid = tl.program_id(1)
    if EQUAL_SLAB:
        r0 = pid * K // P
        rows = (pid + 1) * K // P - r0
    else:
        r0 = pid * BO
        rows = tl.minimum(BO, K - r0)
    offs_o = tl.arange(0, BO)
    o_ok = offs_o < rows
    safe_o = r0 + tl.minimum(offs_o, tl.maximum(rows - 1, 0))

    offs_t = tid * BT + tl.arange(0, BT)
    t_ok = offs_t < M
    safe_t = tl.minimum(offs_t, M - 1)

    offs_r = tl.arange(0, BR)
    w_ptrs = w2_ptr + safe_o[:, None] * stride_wk + offs_r[None, :]
    a_ptrs = act_ptr + safe_t[None, :] * stride_am + offs_r[:, None]
    n_full = (N // BR) * BR

    _p5w_wait(PDL)

    acc = tl.zeros([BO, BT], dtype=tl.float32)
    for n0 in tl.range(0, n_full, BR, num_stages=STAGES):
        w = tl.load(w_ptrs + n0, eviction_policy="evict_first")
        a = tl.load(a_ptrs + n0)
        acc = _p5w_mma(w, a, acc)

    if n_full < N:
        r_ok = offs_r < N - n_full
        w = tl.load(w_ptrs + n_full, mask=r_ok[None, :], other=0.0, eviction_policy="evict_first")
        a = tl.load(a_ptrs + n_full, mask=r_ok[:, None], other=0.0)
        acc = _p5w_mma(w, a, acc)

    out = _p5w_rne(acc).to(tl.bfloat16)
    tl.store(out_ptr + offs_t[None, :] * stride_om + (r0 + offs_o)[:, None], out, mask=o_ok[:, None] & t_ok[None, :])


def run(inputs: dict, state, bh: int = 32, bk: int = 64, split: int = 4, s1: int = 6, warps1: int = 4, ba: int = 32,
        bo: int = 64, bo_big: int = 64, br: int = 128, br_big: int = 128, s3: int = 4, s3_big: int = 3,
        warps3: int = 4, pf: int = 3, equal_slab: bool = False, pdl: bool = True) -> torch.Tensor:  # fmt: skip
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
    use_gdc = bool(pdl) and _P5W_HAS_GDC
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _p5w_pdl_ready(x.device.index or 0) else {}

    bt = 16 if m <= 16 else 32 if m <= 32 else 64
    out_cols = bo_big if bt > 32 else bo
    down_br = br_big if bt > 32 else br
    stages3 = s3_big if bt > 32 else s3
    tm = 8 if m <= 32 else 16

    slabs = triton.cdiv(n, bh)
    token_tiles = triton.cdiv(m, bt)
    total = w2.numel()
    lines = triton.cdiv(total, 64)
    share1 = triton.cdiv(lines, slabs * s) * 64

    if equal_slab:
        sms = _sm_count(x.device)
        p_out = max(triton.cdiv(k, out_cols), min(sms, triton.cdiv(k, 16)))
    else:
        p_out = triton.cdiv(k, out_cols)

    part = torch.empty((s, m, 2 * n), dtype=torch.float32, device=x.device)
    act = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    out = torch.empty((m, k), dtype=torch.bfloat16, device=x.device)

    _p5w_gate_up_split_kernel[(slabs, s, token_tiles)](
        x, w13, w2, part, m, n, k, s, blocks, x.stride(0), w13.stride(0), share1, total, BH=bh, BK=bk, BT=bt,
        STAGES=s1, PF=pf_eff, PF_BLOCK=PREFETCH_BLOCK, PDL=use_gdc, num_warps=warps1, num_stages=s1,
    )  # fmt: skip
    _p5w_act_1wave_kernel[(triton.cdiv(n, ba), triton.cdiv(m, tm))](
        part, act, m, n, act.stride(0), S=s, BETA=GELU_BETA, KAPPA=GELU_KAPPA, BA=ba, TM=tm, PDL=use_gdc, num_warps=4,
        **dependent,
    )  # fmt: skip
    _p5w_down_kernel[(p_out, token_tiles)](
        act, w2, out, m, n, k, p_out, act.stride(0), w2.stride(0), out.stride(0), BO=out_cols, BR=down_br, BT=bt,
        STAGES=stages3, EQUAL_SLAB=bool(equal_slab), PDL=use_gdc, num_warps=warps3, num_stages=stages3, **dependent,
    )  # fmt: skip
    return out
