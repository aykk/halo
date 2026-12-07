"""dense_mlp in three launches: grafts round5d's proven wins onto p3c_splitk_bands — Launch 2 w2 L2 prefetch (pf = 4),
wide vectorized 1D Launch 2 (ba_small = 64, ba = 128/256 with unmasked fast path for full tiles and warps2 = 2/4),
unmasked interior K/N loops (safe_t and safe_col clamping plus peeled full-tile loops) in Launches 1 and 3, Hopper
WGMMA BO = 64 at BT = 64 (and swept at BT <= 32), plus clean A/B configs for pf = 3/4/0, end-of-L1 PDL, BR = 64/128,
and Launch 3 w2 eviction policy.

out [m, k] = w2 @ (gelu_tanh(w13[:n] @ x) * (w13[n:] @ x)) at decode m (1 to 64), k = 2816 and n = 1056 per rank.

Data flow:
- Launch 1, grid (cdiv(n, BH), S, cdiv(m, BT)) = 132 CTAs: stacks gate and up rows [2 * BH, BK], streams over its k
  split with unmasked interior cp.async.cg tiles (only a ragged K % BK tail is masked), writes fp32 partials
  part [S, m, 2 * n]. Emits gdc_launch_dependents at kernel start (or after K-loop when pdl_late1 = True); never
  carries launch_pdl. When pf = 3, issues post-store w2 L2 prefetches.
- Launch 2 (PDL), grid (cdiv(n, act_cols), m): wide 1D row tiles (ba_small = 64 at m <= 16, ba = 128 or 256 at
  m > 16) with an unmasked fast path when col0 + BA <= N (80-94% of CTAs) for full 128-bit coalesced loads/stores.
  Unrolls tl.static_range(1, S) partial loads, issues pf = 4 w2 L2 prefetches right after gdc_wait so w2 streams
  through Launch 2 without contending with Launch 1's w13 stream, applies exact stock RNE roundings and tanh-GELU,
  and stores bf16 act [m, n].
- Launch 3 (PDL), grid (cdiv(k, out_cols), cdiv(m, BT)): unmasked interior N-loop over [0, (N // BR) * BR) plus one
  masked N % BR tail; BO = 64 (44 CTAs, Hopper WGMMA) or BO = 32 (88 CTAs) at BT <= 32, and WGMMA BO = 64 (s3_big = 3,
  98 KB smem) at BT = 64.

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
NAME = "p6d-wgmma-pf4"
BUILDS_ON = [
    "kernel swarm pass 3, candidates/p3c_splitk_bands.py (P3C): three-launch split-K dense MLP baseline, vectorized "
    "1D Launch 2 with pf = 4 w2 L2 prefetch, M-band token tiles, and round5d H200 measurements",
    "kernel swarm pass 5, candidates/p5d_wgmma3.py: unmasked safe_t / safe_col + peeled full-K / full-N interior "
    "loops and WGMMA BO = 64 Launch 3 (measured -15 us hot / -300 us flush at M = 64)",
    "kernel swarm pass 2, candidates/d2_splitk3.py (D2): split-K dense MLP with fp32 partials and swap-AB down",
    "vLLM v0.32.0 Gemma4MLP decode path: MergedColumnParallelLinear gate_up, GeluAndMul(approximate='tanh') "
    "(csrc/activation_kernels.cu), down F.linear",
    "kernel swarm pass 1, candidates/s2_splitk.py (S2) and s5_nosort_stream.py (S5): fixed-order split-K partials, "
    "RNE-on-bits rounding, and g / (1 + exp(-2u)) tanh-GELU",
    "kernel swarm pass 2, candidates/s4_swapab.py (S4) and s5_swapscan_pdl.py (S5): bf16 MMA compiled with "
    "TRITON_INTERPRET tf32 switch and triton.language.extra.cuda gdc_launch_dependents / gdc_wait with launch_pdl",
    "PTX ISA prefetch.global.L2 and griddepcontrol (NVIDIA); Triton tutorial 03-matrix-multiplication",
]

# CONFIGS[0] is timed first. Systematic A/B sweep grafting unmasked WGMMA onto p3c's pf=4 + vectorized Launch 2.
CONFIGS: list[dict] = [
    # c0: WGMMA BO=64 at ALL M (s3=4, s3_big=3 -> 98 KB) + pf=4 + vectorized L2 (ba=256, ba_small=64, warps2=2 -> 128b)
    #     + unmasked safe_t/full-K/full-N in L1 & L3
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 256, "ba_small": 64, "warps2": 2, "bo": 64,
     "bo_big": 64, "br": 128, "s3": 4, "s3_big": 3, "warps3": 4, "pf": 4, "pdl_late1": False, "evict3": True,
     "pdl": True},
    # c1: A/B BO=32 (88 CTAs, s3=6) at BT<=32 + BO=64 (s3_big=3) at BT=64 + pf=4 + vectorized L2 (warps2=2) + unmasked
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 256, "ba_small": 64, "warps2": 2, "bo": 32,
     "bo_big": 64, "br": 128, "s3": 6, "s3_big": 3, "warps3": 4, "pf": 4, "pdl_late1": False, "evict3": True,
     "pdl": True},
    # c2: A/B pf=3 (post-store L1 w2 prefetch, p3c M=8 winner) + ba=128 warps2=4 + BO=32/64 + unmasked
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 128, "ba_small": 64, "warps2": 4, "bo": 32,
     "bo_big": 64, "br": 128, "s3": 6, "s3_big": 3, "warps3": 4, "pf": 3, "pdl_late1": False, "evict3": True,
     "pdl": True},
    # c3: Clean 1-knob A/B of end-of-L1 PDL (pdl_late1=True: gdc_launch_dependents after K-loop) vs c0
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 256, "ba_small": 64, "warps2": 2, "bo": 64,
     "bo_big": 64, "br": 128, "s3": 4, "s3_big": 3, "warps3": 4, "pf": 4, "pdl_late1": True, "evict3": True,
     "pdl": True},
    # c4: A/B BR=64 (s3=6, s3_big=4, 65-73 KB compact smem) + evict3=False vs c0 (BR=128, evict3=True)
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 256, "ba_small": 64, "warps2": 2, "bo": 64,
     "bo_big": 64, "br": 64, "s3": 6, "s3_big": 4, "warps3": 4, "pf": 4, "pdl_late1": False, "evict3": False,
     "pdl": True},
    # c5: A/B pf=0 (no w2 prefetch) + warps2=4 vs c1 (pf=4, warps2=2)
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 256, "ba_small": 64, "warps2": 4, "bo": 32,
     "bo_big": 64, "br": 128, "s3": 6, "s3_big": 3, "warps3": 4, "pf": 0, "pdl_late1": False, "evict3": True,
     "pdl": True},
]  # fmt: skip

GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
PREFETCH_BLOCK = 128
_P6D_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
_P6D_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _p6d_pdl_ready(device_index: int) -> bool:
    if _P6D_INTERPRETED.value or not _P6D_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _p6d_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _P6D_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _p6d_wait(PDL: tl.constexpr):
    if PDL:
        if not _P6D_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _p6d_rne(v):
    """Round fp32 to nearest bf16, ties to even, kept as fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _p6d_mma(a, b, acc):
    """acc + a @ b for bf16 tiles: bf16 MMA on GPU, tf32-widened exact dot under CPU interpreter only."""
    if _P6D_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _p6d_prefetch_l2(base_ptr, start, count, BLOCK: tl.constexpr):
    """Issue L2 prefetch hints for bf16 range [start, start + count), one per 128-byte line (64 bf16)."""
    if not _P6D_INTERPRETED:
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
def _p6d_wload_down(ptrs, mask, USE_MASK: tl.constexpr, EVICT: tl.constexpr):
    if USE_MASK:
        if EVICT:
            v = tl.load(ptrs, mask=mask, other=0.0, eviction_policy="evict_first")
        else:
            v = tl.load(ptrs, mask=mask, other=0.0)
    else:
        if EVICT:
            v = tl.load(ptrs, eviction_policy="evict_first")
        else:
            v = tl.load(ptrs)
    return v


@triton.jit
def _p6d_gate_up_split_kernel(x_ptr, w13_ptr, w2_ptr, part_ptr, M, N, K, S, blocks, stride_xm, stride_wn, pf_share,
                              pf_total, BH: tl.constexpr, BK: tl.constexpr, BT: tl.constexpr, STAGES: tl.constexpr,
                              PF: tl.constexpr, PF_BLOCK: tl.constexpr, PDL: tl.constexpr,
                              PDL_LATE: tl.constexpr):  # fmt: skip
    if not PDL_LATE:
        _p6d_launch_dependents(PDL)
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
    for k0 in tl.range(k_full_lo, k_full_hi, BK, num_stages=STAGES):
        w = tl.load(w_ptrs + k0, eviction_policy="evict_first")
        xt = tl.load(x_ptrs + k0)
        acc = _p6d_mma(w, xt, acc)

    if tl.maximum(k_lo, k_full_end) < k_hi:
        k_ok = offs_k < K - k_full_end
        w = tl.load(w_ptrs + k_full_end, mask=k_ok[None, :], other=0.0, eviction_policy="evict_first")
        xt = tl.load(x_ptrs + k_full_end, mask=k_ok[:, None], other=0.0)
        acc = _p6d_mma(w, xt, acc)

    if PDL_LATE:
        _p6d_launch_dependents(PDL)

    p_ptrs = part_ptr + (s * M + offs_t[None, :]) * (2 * N) + row[:, None]
    tl.store(p_ptrs, acc, mask=r_ok[:, None] & t_ok[None, :])

    if PF == 3:
        if tid == 0:
            pf_start = (pid * S + s) * pf_share
            pf_rem = tl.maximum(0, tl.minimum(pf_share, pf_total - pf_start))
            _p6d_prefetch_l2(w2_ptr, pf_start, pf_rem, PF_BLOCK)


@triton.jit
def _p6d_act_kernel(part_ptr, act_ptr, w2_ptr, M, N, stride_am, pf_share, pf_total, S: tl.constexpr,
                    BETA: tl.constexpr, KAPPA: tl.constexpr, BA: tl.constexpr, PF: tl.constexpr,
                    PF_BLOCK: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    _p6d_launch_dependents(PDL)
    q = tl.program_id(0)
    t = tl.program_id(1)
    col0 = q * BA
    offs = col0 + tl.arange(0, BA)
    base = part_ptr + t * (2 * N)
    _p6d_wait(PDL)

    if col0 + BA <= N:
        # Unmasked vectorized fast path (80-94% of CTAs at N=1056)
        gate = tl.load(base + offs)
        up = tl.load(base + N + offs)
        for s in tl.static_range(1, S):
            sb = base + s * M * (2 * N)
            gate += tl.load(sb + offs)
            up += tl.load(sb + N + offs)
        if PF == 4:
            pf_start = (t * tl.num_programs(0) + q) * pf_share
            pf_rem = tl.maximum(0, tl.minimum(pf_share, pf_total - pf_start))
            _p6d_prefetch_l2(w2_ptr, pf_start, pf_rem, PF_BLOCK)
        gate = _p6d_rne(gate)
        up = _p6d_rne(up)
        inner = BETA * (gate + KAPPA * (gate * gate * gate))
        gelu = _p6d_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
        act = _p6d_rne(gelu * up).to(tl.bfloat16)
        tl.store(act_ptr + t * stride_am + offs, act)
    else:
        ok = offs < N
        gate = tl.load(base + offs, mask=ok, other=0.0)
        up = tl.load(base + N + offs, mask=ok, other=0.0)
        for s in tl.static_range(1, S):
            sb = base + s * M * (2 * N)
            gate += tl.load(sb + offs, mask=ok, other=0.0)
            up += tl.load(sb + N + offs, mask=ok, other=0.0)
        if PF == 4:
            pf_start = (t * tl.num_programs(0) + q) * pf_share
            pf_rem = tl.maximum(0, tl.minimum(pf_share, pf_total - pf_start))
            _p6d_prefetch_l2(w2_ptr, pf_start, pf_rem, PF_BLOCK)
        gate = _p6d_rne(gate)
        up = _p6d_rne(up)
        inner = BETA * (gate + KAPPA * (gate * gate * gate))
        gelu = _p6d_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
        act = _p6d_rne(gelu * up).to(tl.bfloat16)
        tl.store(act_ptr + t * stride_am + offs, act, mask=ok)


@triton.jit
def _p6d_down_kernel(act_ptr, w2_ptr, out_ptr, M, N, K, stride_am, stride_wk, stride_om, BO: tl.constexpr,
                     BR: tl.constexpr, BT: tl.constexpr, STAGES: tl.constexpr, EVICT3: tl.constexpr,
                     PDL: tl.constexpr):  # fmt: skip
    pid = tl.program_id(0)
    tid = tl.program_id(1)
    offs_o = pid * BO + tl.arange(0, BO)
    o_ok = offs_o < K
    safe_o = tl.minimum(offs_o, K - 1)
    offs_t = tid * BT + tl.arange(0, BT)
    t_ok = offs_t < M
    safe_t = tl.minimum(offs_t, M - 1)
    offs_r = tl.arange(0, BR)

    w_ptrs = w2_ptr + safe_o[:, None] * stride_wk + offs_r[None, :]
    a_ptrs = act_ptr + safe_t[None, :] * stride_am + offs_r[:, None]
    n_full = (N // BR) * BR

    _p6d_wait(PDL)

    acc = tl.zeros([BO, BT], dtype=tl.float32)
    for n0 in tl.range(0, n_full, BR, num_stages=STAGES):
        w = _p6d_wload_down(w_ptrs + n0, None, False, EVICT3)
        a = tl.load(a_ptrs + n0)
        acc = _p6d_mma(w, a, acc)

    if n_full < N:
        r_ok = offs_r < N - n_full
        w = _p6d_wload_down(w_ptrs + n_full, r_ok[None, :], True, EVICT3)
        a = tl.load(a_ptrs + n_full, mask=r_ok[:, None], other=0.0)
        acc = _p6d_mma(w, a, acc)

    out = _p6d_rne(acc).to(tl.bfloat16)
    tl.store(out_ptr + offs_t[None, :] * stride_om + offs_o[:, None], out, mask=o_ok[:, None] & t_ok[None, :])


def run(inputs: dict, state, bh: int = 32, bk: int = 64, split: int = 4, s1: int = 6, warps1: int = 4, ba: int = 256,
        ba_small: int = 64, warps2: int = 2, bo: int = 64, bo_big: int = 64, br: int = 128, s3: int = 4,
        s3_big: int = 3, warps3: int = 4, pf: int = 4, pdl_late1: bool = False, evict3: bool = True,
        pdl: bool = True) -> torch.Tensor:  # fmt: skip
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
    use_gdc = bool(pdl) and _P6D_HAS_GDC
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _p6d_pdl_ready(x.device.index or 0) else {}

    bt = 16 if m <= 16 else 32 if m <= 32 else 64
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
    out = torch.empty((m, k), dtype=torch.bfloat16, device=x.device)

    _p6d_gate_up_split_kernel[(slabs, s, token_tiles)](
        x, w13, w2, part, m, n, k, s, blocks, x.stride(0), w13.stride(0), share1, total, BH=bh, BK=bk, BT=bt,
        STAGES=s1, PF=pf_eff, PF_BLOCK=PREFETCH_BLOCK, PDL=use_gdc, PDL_LATE=bool(pdl_late1), num_warps=warps1,
        num_stages=s1,
    )  # fmt: skip
    _p6d_act_kernel[act_grid](
        part, act, w2, m, n, act.stride(0), share2, total, S=s, BETA=GELU_BETA, KAPPA=GELU_KAPPA, BA=act_cols,
        PF=pf_eff, PF_BLOCK=PREFETCH_BLOCK, PDL=use_gdc, num_warps=warps2, **dependent,
    )  # fmt: skip
    _p6d_down_kernel[(triton.cdiv(k, out_cols), token_tiles)](
        act, w2, out, m, n, k, act.stride(0), w2.stride(0), out.stride(0), BO=out_cols, BR=br, BT=bt, STAGES=stages3,
        EVICT3=bool(evict3), PDL=use_gdc, num_warps=warps3, num_stages=stages3, **dependent,
    )  # fmt: skip
    return out
