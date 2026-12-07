"""dense_mlp in two launches at decode M <= fuse_max_m: split-K gate/up into L2 partials, then fused combine +
gelu_tanh_and_mul + WGMMA down in a single PDL launch (eliminating the activation kernel and second grid barrier).
For M > fuse_max_m (such as M = 64), dispatches on static shape M to an upgraded three-launch WGMMA path with a
1-wave activation launch so L2 traffic stays bounded.

out [m, k] = w2 @ (gelu_tanh(w13[:n] @ x) * (w13[n:] @ x)) at decode m (1 to 64), k = 2816 and n = 1056 per rank.

Data flow at M <= 32 (two-launch path):
- Launch 1, grid (cdiv(n, BH), S, cdiv(m, BT)): stacks gate rows [pid * BH, pid * BH + BH) and matching up rows into
  one [2 * BH, BK] tile, streams over its k split with unmasked interior loads (safe_t and safe_col clamping plus a
  peeled full-K loop; only a ragged K tail is masked), writes fp32 partials part [S, m, 2 * n] into L2, and issues
  this program's share of w2 L2 prefetches (either post-store PF = 3 or interleaved with the final two K tiles PF = 5).
  Calls griddepcontrol.launch_dependents at start; never carries launch_pdl.
- Launch 2 (PDL), grid (cdiv(k, BO), cdiv(m, BT)): waits in griddepcontrol.wait, then loops over n in BR steps
  (unmasked on full BR tiles, masked only on the final N % BR tail). Each step streams w2 [BO, BR] (evict_first),
  loads all S fp32 gate and up partial tiles [BR, BT] from L2 via an unrolled tl.static_range(S) loop, sums partials in
  fixed split order 0..S-1, applies stock's exact RNE roundings and tanh-GELU directly in registers to form bf16
  act [BR, BT], and accumulates w2 @ act with Hopper WGMMA (at BO = 64). Stores bf16 out [m, k] once.

Data flow at M > fuse_max_m (three-launch fallback, e.g. M = 64):
- Launch 1: same split-K gate/up kernel with BT = 64 and unmasked full-K loop (132 CTAs).
- Launch 2 (PDL): 1-wave activation combine, grid (cdiv(n, 32), cdiv(m, TM)) = 33 * 4 = 132 CTAs at M = 64 (TM = 16).
- Launch 3 (PDL): WGMMA down kernel (BO = 64, 44 CTAs, unmasked full-N loop, s3_big = 3 -> 96 KB smem).

Math and roundings match stock exactly (F.linear -> gelu_tanh_and_mul -> F.linear): bf16 MMA into fp32 accumulator
compiled for GPU (widened to fp32/tf32 only under Triton's CPU interpreter where bf16 dot is raw uint16), split-order
fp32 partial sum, round-to-nearest-even on fp32 bits at gate, up, gelu, gelu * up, and down output. Deterministic,
no atomics, no host syncs, zero prepare() state, CUDA-graph safe.
"""

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "dense_mlp"
NAME = "p5d-fuse2-splitk-wgmma"
BUILDS_ON = [
    "kernel swarm pass 3, candidates/p3c_splitk_bands.py (P3C): three-launch split-K dense MLP baseline, stacked "
    "gate/up tile, unrolled split combine, w2 L2 prefetch (pf = 3), within-call PDL and M-band token tiles",
    "kernel swarm pass 2, candidates/d2_splitk3.py (D2): split-K dense MLP with fp32 partials and swap-AB down",
    "vLLM v0.32.0 Gemma4MLP decode path: MergedColumnParallelLinear gate_up (cuBLASLt fp32 accumulation, one bf16 "
    "store), GeluAndMul(approximate='tanh') (csrc/activation_kernels.cu: bf16 gelu times up rounded to bf16), down",
    "kernel swarm pass 1, candidates/s2_splitk.py (S2) and s5_nosort_stream.py (S5): fixed-order split-K partials, "
    "RNE-on-bits rounding, and g / (1 + exp(-2u)) tanh-GELU",
    "kernel swarm pass 2, candidates/s4_swapab.py (S4) and s5_swapscan_pdl.py (S5): bf16 MMA compiled with "
    "TRITON_INTERPRET tf32 switch and triton.language.extra.cuda gdc_launch_dependents / gdc_wait with launch_pdl",
    "PTX ISA prefetch.global.L2 and griddepcontrol (NVIDIA); Triton tutorial 03-matrix-multiplication",
]

# CONFIGS[0] is timed first.
# bh, bk, split, s1, warps1: Launch 1 tile/split for the fused 2-launch path (M <= fuse_max_m).
# bo, br, s2, warps2: Fused Launch 2 tile/stages (M <= fuse_max_m).
# pf: 3 = post-store w2 L2 prefetch, 5 = interleaved late-K w2 L2 prefetch on final two K tiles, 0 = none.
# fuse_max_m: max M using 2-launch fused path; M > fuse_max_m uses 3-launch WGMMA fallback (bh_big..s3_big).
CONFIGS: list[dict] = [
    # c0: S=2, BH=16, BK=128 (132 CTAs, 0.50 MB part, 256B bursts) + fused WGMMA BO=64 BR=128 s2=2 (106 KB), pf=3
    {"bh": 16, "bk": 128, "split": 2, "s1": 4, "warps1": 4, "bo": 64, "br": 128, "s2": 2, "warps2": 4, "pf": 3,
     "fuse_max_m": 32, "bh_big": 32, "bk_big": 64, "split_big": 4, "s1_big": 6, "bo_big": 64, "br_big": 128,
     "s3_big": 3, "pdl": True},
    # c1: S=4, BH=32, BK=64 (132 CTAs WGMMA L1, 49 KB) + fused WGMMA BO=64 BR=128 s2=2 (172 KB; co-resident!), pf=3
    {"bh": 32, "bk": 64, "split": 4, "s1": 4, "warps1": 4, "bo": 64, "br": 128, "s2": 2, "warps2": 4, "pf": 3,
     "fuse_max_m": 32, "bh_big": 32, "bk_big": 64, "split_big": 4, "s1_big": 6, "bo_big": 64, "br_big": 128,
     "s3_big": 3, "pdl": True},
    # c2: c0 with BR=64 s2=3 (94 KB smem, 3-deep pipeline, lower register pressure in fused Launch 2)
    {"bh": 16, "bk": 128, "split": 2, "s1": 4, "warps1": 4, "bo": 64, "br": 64, "s2": 3, "warps2": 4, "pf": 3,
     "fuse_max_m": 32, "bh_big": 32, "bk_big": 64, "split_big": 4, "s1_big": 6, "bo_big": 64, "br_big": 128,
     "s3_big": 3, "pdl": True},
    # c3: S=4, BH=32, BK=64 (s1=6, 73 KB) + fused WGMMA BO=64 BR=64 s2=2 (86 KB smem; 2 CTAs/SM & co-resident!)
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "bo": 64, "br": 64, "s2": 2, "warps2": 4, "pf": 3,
     "fuse_max_m": 32, "bh_big": 32, "bk_big": 64, "split_big": 4, "s1_big": 6, "bo_big": 64, "br_big": 128,
     "s3_big": 3, "pdl": True},
    # c4: c0 with BO=32 s2=3 (88 CTAs, 147 KB smem, A/B vs BO=64)
    {"bh": 16, "bk": 128, "split": 2, "s1": 4, "warps1": 4, "bo": 32, "br": 128, "s2": 3, "warps2": 4, "pf": 3,
     "fuse_max_m": 32, "bh_big": 32, "bk_big": 64, "split_big": 4, "s1_big": 6, "bo_big": 64, "br_big": 128,
     "s3_big": 3, "pdl": True},
    # c5: c0 with late-K interleaved w2 prefetch (pf=5, A/B vs c0 pf=3)
    {"bh": 16, "bk": 128, "split": 2, "s1": 4, "warps1": 4, "bo": 64, "br": 128, "s2": 2, "warps2": 4, "pf": 5,
     "fuse_max_m": 32, "bh_big": 32, "bk_big": 64, "split_big": 4, "s1_big": 6, "bo_big": 64, "br_big": 128,
     "s3_big": 3, "pdl": True},
]  # fmt: skip

GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
PREFETCH_BLOCK = 128
_P5F_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
_P5F_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _p5f_pdl_ready(device_index: int) -> bool:
    if _P5F_INTERPRETED.value or not _P5F_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _p5f_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _P5F_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _p5f_wait(PDL: tl.constexpr):
    if PDL:
        if not _P5F_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _p5f_rne(v):
    """Round fp32 to nearest bf16, ties to even, kept as fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _p5f_mma(a, b, acc):
    """acc + a @ b for bf16 tiles: bf16 MMA on GPU, tf32-widened exact dot under CPU interpreter only."""
    if _P5F_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _p5f_prefetch_l2(base_ptr, start, count, BLOCK: tl.constexpr):
    """Issue L2 prefetch hints for bf16 range [start, start + count), one per 128-byte line (64 bf16)."""
    if not _P5F_INTERPRETED:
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
def _p5f_gate_up_split_kernel(x_ptr, w13_ptr, w2_ptr, part_ptr, M, N, K, S, blocks, stride_xm, stride_wn, pf_share,
                              pf_total, BH: tl.constexpr, BK: tl.constexpr, BT: tl.constexpr, STAGES: tl.constexpr,
                              PF: tl.constexpr, PF_BLOCK: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    _p5f_launch_dependents(PDL)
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
        # Run the pipelined K-loop up to the last two full K-steps, then interleave w2 L2 prefetches with the
        # final two full K-steps so w2 HBM requests start before tl.store(part) and CTAs retire immediately.
        k_pipe_hi = tl.maximum(k_full_lo, k_full_hi - 2 * BK)
        for k0 in tl.range(k_full_lo, k_pipe_hi, BK, num_stages=STAGES):
            w = tl.load(w_ptrs + k0, eviction_policy="evict_first")
            xt = tl.load(x_ptrs + k0)
            acc = _p5f_mma(w, xt, acc)
        pf_start = (pid * S + s) * pf_share
        pf_rem = tl.maximum(0, tl.minimum(pf_share, pf_total - pf_start))
        pf_half = ((pf_rem // 2 + 63) // 64) * 64
        pf_half = tl.minimum(pf_half, pf_rem)
        if k_pipe_hi < k_full_hi:
            w = tl.load(w_ptrs + k_pipe_hi, eviction_policy="evict_first")
            xt = tl.load(x_ptrs + k_pipe_hi)
            if tid == 0:
                _p5f_prefetch_l2(w2_ptr, pf_start, pf_half, PF_BLOCK)
            acc = _p5f_mma(w, xt, acc)
        k_last = k_pipe_hi + BK
        if k_last < k_full_hi:
            w = tl.load(w_ptrs + k_last, eviction_policy="evict_first")
            xt = tl.load(x_ptrs + k_last)
            if tid == 0:
                _p5f_prefetch_l2(w2_ptr, pf_start + pf_half, pf_rem - pf_half, PF_BLOCK)
            acc = _p5f_mma(w, xt, acc)
        elif k_pipe_hi >= k_full_hi:
            if tid == 0:
                _p5f_prefetch_l2(w2_ptr, pf_start, pf_rem, PF_BLOCK)
        elif k_last >= k_full_hi:
            if tid == 0:
                _p5f_prefetch_l2(w2_ptr, pf_start + pf_half, pf_rem - pf_half, PF_BLOCK)
    else:
        for k0 in tl.range(k_full_lo, k_full_hi, BK, num_stages=STAGES):
            w = tl.load(w_ptrs + k0, eviction_policy="evict_first")
            xt = tl.load(x_ptrs + k0)
            acc = _p5f_mma(w, xt, acc)

    if tl.maximum(k_lo, k_full_end) < k_hi:
        k_ok = offs_k < K - k_full_end
        w = tl.load(w_ptrs + k_full_end, mask=k_ok[None, :], other=0.0, eviction_policy="evict_first")
        xt = tl.load(x_ptrs + k_full_end, mask=k_ok[:, None], other=0.0)
        acc = _p5f_mma(w, xt, acc)

    p_ptrs = part_ptr + (s * M + offs_t[None, :]) * (2 * N) + row[:, None]
    tl.store(p_ptrs, acc, mask=r_ok[:, None] & t_ok[None, :])

    if PF == 3:
        if tid == 0:
            pf_start = (pid * S + s) * pf_share
            pf_rem = tl.maximum(0, tl.minimum(pf_share, pf_total - pf_start))
            _p5f_prefetch_l2(w2_ptr, pf_start, pf_rem, PF_BLOCK)


@triton.jit
def _p5f_fused_down_kernel(part_ptr, w2_ptr, out_ptr, M, N, K, stride_wk, stride_om, S: tl.constexpr,
                           BETA: tl.constexpr, KAPPA: tl.constexpr, BO: tl.constexpr, BR: tl.constexpr,
                           BT: tl.constexpr, STAGES: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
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
    p_base = part_ptr + safe_t[None, :] * (2 * N) + offs_r[:, None]
    n_full = (N // BR) * BR

    _p5f_wait(PDL)

    acc = tl.zeros([BO, BT], dtype=tl.float32)
    for n0 in tl.range(0, n_full, BR, num_stages=STAGES):
        w = tl.load(w_ptrs + n0, eviction_policy="evict_first")
        pb = p_base + n0
        gate = tl.load(pb)
        up = tl.load(pb + N)
        for s in tl.static_range(1, S):
            sb = pb + s * M * (2 * N)
            gate += tl.load(sb)
            up += tl.load(sb + N)
        gate = _p5f_rne(gate)
        up = _p5f_rne(up)
        inner = BETA * (gate + KAPPA * (gate * gate * gate))
        gelu = _p5f_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
        act = _p5f_rne(gelu * up).to(tl.bfloat16)
        acc = _p5f_mma(w, act, acc)

    if n_full < N:
        r_ok = offs_r < N - n_full
        w = tl.load(w_ptrs + n_full, mask=r_ok[None, :], other=0.0, eviction_policy="evict_first")
        pb = p_base + n_full
        gate = tl.load(pb, mask=r_ok[:, None], other=0.0)
        up = tl.load(pb + N, mask=r_ok[:, None], other=0.0)
        for s in tl.static_range(1, S):
            sb = pb + s * M * (2 * N)
            gate += tl.load(sb, mask=r_ok[:, None], other=0.0)
            up += tl.load(sb + N, mask=r_ok[:, None], other=0.0)
        gate = _p5f_rne(gate)
        up = _p5f_rne(up)
        inner = BETA * (gate + KAPPA * (gate * gate * gate))
        gelu = _p5f_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
        act = tl.where(r_ok[:, None], _p5f_rne(gelu * up), 0.0).to(tl.bfloat16)
        acc = _p5f_mma(w, act, acc)

    out = _p5f_rne(acc).to(tl.bfloat16)
    tl.store(out_ptr + offs_t[None, :] * stride_om + offs_o[:, None], out, mask=o_ok[:, None] & t_ok[None, :])


@triton.jit
def _p5f_act_1wave_kernel(part_ptr, act_ptr, M, N, stride_am, S: tl.constexpr, BETA: tl.constexpr,
                          KAPPA: tl.constexpr, BA: tl.constexpr, TM: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    _p5f_launch_dependents(PDL)
    q = tl.program_id(0)
    tm = tl.program_id(1)
    offs_n = q * BA + tl.arange(0, BA)
    offs_t = tm * TM + tl.arange(0, TM)
    ok = (offs_t[:, None] < M) & (offs_n[None, :] < N)
    _p5f_wait(PDL)
    base = part_ptr + offs_t[:, None] * (2 * N)
    gate = tl.load(base + offs_n[None, :], mask=ok, other=0.0)
    up = tl.load(base + N + offs_n[None, :], mask=ok, other=0.0)
    for s in tl.static_range(1, S):
        sb = base + s * M * (2 * N)
        gate += tl.load(sb + offs_n[None, :], mask=ok, other=0.0)
        up += tl.load(sb + N + offs_n[None, :], mask=ok, other=0.0)
    gate = _p5f_rne(gate)
    up = _p5f_rne(up)
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    gelu = _p5f_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
    act = _p5f_rne(gelu * up).to(tl.bfloat16)
    tl.store(act_ptr + offs_t[:, None] * stride_am + offs_n[None, :], act, mask=ok)


@triton.jit
def _p5f_down_kernel(act_ptr, w2_ptr, out_ptr, M, N, K, stride_am, stride_wk, stride_om, BO: tl.constexpr,
                     BR: tl.constexpr, BT: tl.constexpr, STAGES: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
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
    _p5f_wait(PDL)
    acc = tl.zeros([BO, BT], dtype=tl.float32)
    for n0 in tl.range(0, n_full, BR, num_stages=STAGES):
        w = tl.load(w_ptrs + n0, eviction_policy="evict_first")
        a = tl.load(a_ptrs + n0)
        acc = _p5f_mma(w, a, acc)
    if n_full < N:
        r_ok = offs_r < N - n_full
        w = tl.load(w_ptrs + n_full, mask=r_ok[None, :], other=0.0, eviction_policy="evict_first")
        a = tl.load(a_ptrs + n_full, mask=r_ok[:, None], other=0.0)
        acc = _p5f_mma(w, a, acc)
    out = _p5f_rne(acc).to(tl.bfloat16)
    tl.store(out_ptr + offs_t[None, :] * stride_om + offs_o[:, None], out, mask=o_ok[:, None] & t_ok[None, :])


def run(inputs: dict, state, bh: int = 16, bk: int = 128, split: int = 2, s1: int = 4, warps1: int = 4, bo: int = 64,
        br: int = 128, s2: int = 2, warps2: int = 4, pf: int = 3, fuse_max_m: int = 32, bh_big: int = 32,
        bk_big: int = 64, split_big: int = 4, s1_big: int = 6, bo_big: int = 64, br_big: int = 128, s3_big: int = 3,
        pdl: bool = True) -> torch.Tensor:  # fmt: skip
    x = inputs["x"]
    if x.stride(1) != 1:
        x = x.contiguous()
    w13, w2 = inputs["w13"], inputs["w2"]
    m, k = x.shape
    n = w2.shape[1]
    assert w13.shape == (2 * n, k) and w2.shape == (k, n), "w13 [2n, k], w2 [k, n]"
    assert w13.stride(1) == 1 and w2.stride(1) == 1, "weights last dimension must be contiguous"
    assert 2 * n * w13.stride(0) < 2**31 and k * w2.stride(0) < 2**31, "int32 weight offsets"

    pf_eff = pf if w2.is_contiguous() else 0
    use_gdc = bool(pdl) and _P5F_HAS_GDC
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _p5f_pdl_ready(x.device.index or 0) else {}

    out = torch.empty((m, k), dtype=torch.bfloat16, device=x.device)
    total = w2.numel()
    lines = triton.cdiv(total, 64)

    if m <= fuse_max_m:
        bt = 16 if m <= 16 else 32
        blocks_total = triton.cdiv(k, bk)
        s = max(1, min(split, blocks_total))
        blocks = triton.cdiv(blocks_total, s)
        assert m * max(k, n) < 2**31 and s * m * 2 * n < 2**31, "int32 partial offsets"
        slabs = triton.cdiv(n, bh)
        token_tiles = triton.cdiv(m, bt)
        share1 = triton.cdiv(lines, slabs * s) * 64
        part = torch.empty((s, m, 2 * n), dtype=torch.float32, device=x.device)
        _p5f_gate_up_split_kernel[(slabs, s, token_tiles)](
            x, w13, w2, part, m, n, k, s, blocks, x.stride(0), w13.stride(0), share1, total, BH=bh, BK=bk, BT=bt,
            STAGES=s1, PF=pf_eff, PF_BLOCK=PREFETCH_BLOCK, PDL=use_gdc, num_warps=warps1, num_stages=s1,
        )  # fmt: skip
        _p5f_fused_down_kernel[(triton.cdiv(k, bo), token_tiles)](
            part, w2, out, m, n, k, w2.stride(0), out.stride(0), S=s, BETA=GELU_BETA, KAPPA=GELU_KAPPA, BO=bo, BR=br,
            BT=bt, STAGES=s2, PDL=use_gdc, num_warps=warps2, num_stages=s2, **dependent,
        )  # fmt: skip
        return out

    # Fallback for M > fuse_max_m (e.g. M = 64): 3-launch WGMMA with 1-wave Launch 2.
    bt = 64
    blocks_total = triton.cdiv(k, bk_big)
    s = max(1, min(split_big, blocks_total))
    blocks = triton.cdiv(blocks_total, s)
    assert m * max(k, n) < 2**31 and s * m * 2 * n < 2**31, "int32 activation and partial offsets"
    slabs = triton.cdiv(n, bh_big)
    token_tiles = triton.cdiv(m, bt)
    share1 = triton.cdiv(lines, slabs * s) * 64
    part = torch.empty((s, m, 2 * n), dtype=torch.float32, device=x.device)
    act = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _p5f_gate_up_split_kernel[(slabs, s, token_tiles)](
        x, w13, w2, part, m, n, k, s, blocks, x.stride(0), w13.stride(0), share1, total, BH=bh_big, BK=bk_big, BT=bt,
        STAGES=s1_big, PF=pf_eff, PF_BLOCK=PREFETCH_BLOCK, PDL=use_gdc, num_warps=warps1, num_stages=s1_big,
    )  # fmt: skip
    tm = 8 if m <= 32 else 16
    ba = 32
    _p5f_act_1wave_kernel[(triton.cdiv(n, ba), triton.cdiv(m, tm))](
        part, act, m, n, act.stride(0), S=s, BETA=GELU_BETA, KAPPA=GELU_KAPPA, BA=ba, TM=tm, PDL=use_gdc, num_warps=4,
        **dependent,
    )  # fmt: skip
    _p5f_down_kernel[(triton.cdiv(k, bo_big), token_tiles)](
        act, w2, out, m, n, k, act.stride(0), w2.stride(0), out.stride(0), BO=bo_big, BR=br_big, BT=bt, STAGES=s3_big,
        PDL=use_gdc, num_warps=warps2, num_stages=s3_big, **dependent,
    )  # fmt: skip
    return out
