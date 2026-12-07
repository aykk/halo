"""dense_decode with shape-aware exact-tile WGMMA dispatch: 1-launch deep-pipeline WGMMA for wide-N shapes
(cdiv(N, BN) >= wide_n_ctas, such as qk_global and qkv_sliding) and unrolled-S 1-wave PDL split-K for narrower-N
shapes (o_sliding, o_global, gate_up, down), with unmasked interior K-loops and non-swapped WGMMA (swap=False,
coalesced epilogue stores, optional BN=128) at M > 32.

out [m, n] = x [m, k] @ w [n, k]^T at decode m (1 to 64).

Built from round5g H200 measurements of p5g_wgmma_hyb:
1. Wide-N shapes (cdiv(N, 64) >= 64: qkv_sliding 64 CTAs, qk_global 72-96 CTAs) run fastest as 1-launch S = 1 with
   exact BN = 64, BK = 128, and deep smem pipelining (smem_s1 = 160 KB -> 5-6 stages), eliminating partials and the
   sum launch (measured 9.35 us on qk_global and 8.88 us on qkv_sliding at M = 30).
2. Narrower-N shapes (33-44 CTAs at BN = 64: o_sliding, o_global, gate_up, down) run fastest with split-K S = 2..4
   at exact BN = 64, BK = 64 (filling 132 SMs with unrolled-S 1-wave PDL sum: measured 6.11 / 8.88 / 6.30 / 5.82 us).
3. At M > 32 (MP = 64), non-swapped WGMMA (SWAP = False: tl.dot(x [64, BK], w^T [BK, BN]) -> acc [64, BN]) runs
   native Hopper WGMMA (m64n64k16 or m64n128k16) and aligns the accumulator's fast axis with contiguous output/partial
   columns, eliminating the epilogue transpose while supporting split-K S = 2..6 and optional BN = 128 when N % 128 == 0
   (halving x L2 reads on 5 of 6 Gemma shapes).
4. A/B tests start-of-L1 vs end-of-L1 PDL (gdc_launch_dependents before vs after the K-loop) and short-K split counts
   S = 2 / 3 / 4 (e.g. down K = 1056).

Math matches stock F.linear (cuBLASLt) exactly: bf16 MMA into fp32 accumulator on GPU (widened to fp32/tf32 only
under Triton's CPU interpreter), fixed split-order fp32 partial sum when S > 1, one exact RNE rounding to bf16.
Deterministic, no atomics, no host syncs, zero prepare() state, CUDA-graph safe.
"""

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "dense_decode"
NAME = "p6g-shape-opt-wgmma"
BUILDS_ON = [
    "kernel swarm pass 5, candidates/p5g_wgmma_hyb.py: exact-BN=64 WGMMA hybrid for dense_decode, unmasked safe_m / "
    "safe_r + full-K peel, unrolled constexpr-S 1-wave PDL sum, and round5g H200 per-shape measurements",
    "torch.nn.functional.linear (vLLM v0.32.0 UnquantizedLinearMethod, cuBLASLt): exact fp32 accumulation, split-K "
    "fp32 workspace reduction, and single bf16 RNE store",
    "kernel swarm pass 2, candidates/d3_splitk.py (D3) and d1_slab.py (D1): split-K dense_decode, swap-AB / non-swap "
    "WGMMA orientations, evict_first weight streaming, and PDL sum launch",
    "kernel swarm pass 1, candidates/s5_nosort_stream.py (S5): RNE-on-bits rounding to bf16",
    "kernel swarm pass 2, candidates/s4_swapab.py (S4) and s5_swapscan_pdl.py (S5): bf16 MMA compiled with "
    "TRITON_INTERPRET tf32 switch and triton.language.extra.cuda gdc_launch_dependents / gdc_wait with launch_pdl",
    "Triton tutorial 03-matrix-multiplication: pipelined K-loop into tl.dot",
]

# CONFIGS[0] is timed first.
# wide_n_ctas / wide_n_big: shapes with cdiv(N, bn) >= threshold run 1-launch S=1 with deep pipeline (smem_s1).
# bn / bn_big: tile rows at M<=32 / M>32 (bn_big=128 used whenever N % 128 == 0, else bn).
# bk_s1 / bk_s2 / bk_s3: K block sizes for S=1 / S=2 / S>=3.
# short_k / short_k_s: split target for short-K narrower-N shapes (e.g. down K=1056).
# max_s / max_s_big: max splits at M<=32 / M>32; smem_s1 / smem_split: per-CTA smem caps.
# swap_big: False uses non-swapped WGMMA (x [64, BK] @ w^T [BK, BN]) with coalesced stores at M>32.
# pdl_late: True emits gdc_launch_dependents after the K-loop (before store) instead of at kernel start.
CONFIGS: list[dict] = [
    # c0: Per-shape Wave-1 bests combined + swap_big=False WGMMA at M=64: wide-N (qk_global, qkv_sliding) 1-launch
    #     BN=64 BK=128 160KB; narrower-N (o_sl, o_gl, gate_up, down) split-K S=3..4 BN=64 BK=64 160KB
    {"bn": 64, "bn_big": 64, "wide_n_ctas": 64, "wide_n_big": 64, "bk_s1": 128, "bk_s2": 64, "bk_s3": 64,
     "short_k": 1056, "short_k_s": 3, "max_s": 4, "max_s_big": 4, "smem_s1": 163840, "smem_split": 163840,
     "max_stages": 10, "warps": 4, "swap_big": False, "pdl_late": False, "pdl": True},
    # c1: A/B smem_split=98304 (2 CTAs/SM on split-K shapes, 160KB preserved on 1-launch wide-N) vs c0
    {"bn": 64, "bn_big": 64, "wide_n_ctas": 64, "wide_n_big": 64, "bk_s1": 128, "bk_s2": 64, "bk_s3": 64,
     "short_k": 1056, "short_k_s": 3, "max_s": 4, "max_s_big": 4, "smem_s1": 163840, "smem_split": 98304,
     "max_stages": 8, "warps": 4, "swap_big": False, "pdl_late": False, "pdl": True},
    # c2: A/B M=64 WGMMA m64n128k16 (bn_big=128, swap_big=False, max_s_big=6, half x L2 reads) + down S=4 (2 CTA/SM)
    {"bn": 64, "bn_big": 128, "wide_n_ctas": 64, "wide_n_big": 72, "bk_s1": 128, "bk_s2": 64, "bk_s3": 64,
     "short_k": 1056, "short_k_s": 4, "max_s": 4, "max_s_big": 6, "smem_s1": 163840, "smem_split": 98304,
     "max_stages": 8, "warps": 4, "swap_big": False, "pdl_late": False, "pdl": True},
    # c3: A/B swap_big=True at M=64 (vs c0 swap_big=False) + short_k_s=2 on down (88 CTAs, half partials vs S=3)
    {"bn": 64, "bn_big": 64, "wide_n_ctas": 64, "wide_n_big": 64, "bk_s1": 128, "bk_s2": 64, "bk_s3": 64,
     "short_k": 1056, "short_k_s": 2, "max_s": 4, "max_s_big": 4, "smem_s1": 163840, "smem_split": 163840,
     "max_stages": 10, "warps": 4, "swap_big": True, "pdl_late": False, "pdl": True},
    # c4: Clean 1-knob A/B of end-of-L1 PDL (pdl_late=True: gdc_launch_dependents after K-loop) vs c0
    {"bn": 64, "bn_big": 64, "wide_n_ctas": 64, "wide_n_big": 64, "bk_s1": 128, "bk_s2": 64, "bk_s3": 64,
     "short_k": 1056, "short_k_s": 3, "max_s": 4, "max_s_big": 4, "smem_s1": 163840, "smem_split": 163840,
     "max_stages": 10, "warps": 4, "swap_big": False, "pdl_late": True, "pdl": True},
    # c5: A/B qkv_sliding S=2 BK=128 (wide_n_ctas=72 so only qk_global is S=1) + M=64 bn_big=128 160KB deep pipeline
    {"bn": 64, "bn_big": 128, "wide_n_ctas": 72, "wide_n_big": 72, "bk_s1": 128, "bk_s2": 128, "bk_s3": 64,
     "short_k": 1056, "short_k_s": 3, "max_s": 4, "max_s_big": 4, "smem_s1": 163840, "smem_split": 163840,
     "max_stages": 10, "warps": 4, "swap_big": False, "pdl_late": False, "pdl": True},
]  # fmt: skip

DEFAULT_SMS = 132
_P6G_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
_P6G_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _p6g_pdl_ready(device_index: int) -> bool:
    if _P6G_INTERPRETED.value or not _P6G_HAS_GDC:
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
def _p6g_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _P6G_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _p6g_wait(PDL: tl.constexpr):
    if PDL:
        if not _P6G_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _p6g_rne(v):
    """Round fp32 to nearest bf16, ties to even, kept as fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _p6g_mma(a, b, acc):
    """acc + a @ b for bf16 tiles: bf16 MMA on GPU, tf32-widened exact dot under CPU interpreter only."""
    if _P6G_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _p6g_gemm_kernel(x_ptr, w_ptr, out_ptr, part_ptr, M, N, K, S, KB, stride_xm, stride_wn, stride_om,
                     BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr, STAGES: tl.constexpr, SPLIT: tl.constexpr,
                     SWAP: tl.constexpr, PDL: tl.constexpr, PDL_LATE: tl.constexpr):  # fmt: skip
    if not PDL_LATE:
        _p6g_launch_dependents(PDL)
    pid_n = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1)

    r0 = pid_n * BN
    offs_r = tl.arange(0, BN)
    r_ok = r0 + offs_r < N
    safe_r = tl.minimum(r0 + offs_r, N - 1)

    offs_m = tl.arange(0, MP)
    m_ok = offs_m < M
    safe_m = tl.minimum(offs_m, M - 1).to(tl.int64)

    offs_k = tl.arange(0, BK)

    kb_lo = s * KB // S
    kb_hi = (s + 1) * KB // S
    k_lo = kb_lo * BK
    k_hi = tl.minimum(kb_hi * BK, K)
    k_full_end = (K // BK) * BK
    k_full_lo = tl.minimum(k_lo, k_full_end)
    k_full_hi = tl.maximum(k_full_lo, tl.minimum(k_hi, k_full_end))

    if SWAP:
        a_ptrs = w_ptr + safe_r[:, None] * stride_wn + offs_k[None, :]
        b_ptrs = x_ptr + safe_m[None, :] * stride_xm + offs_k[:, None]
        acc = tl.zeros([BN, MP], dtype=tl.float32)
        for k0 in tl.range(k_full_lo, k_full_hi, BK, num_stages=STAGES):
            a = tl.load(a_ptrs + k0, eviction_policy="evict_first")
            b = tl.load(b_ptrs + k0)
            acc = _p6g_mma(a, b, acc)
        if tl.maximum(k_lo, k_full_end) < k_hi:
            k_ok = offs_k < K - k_full_end
            a = tl.load(a_ptrs + k_full_end, mask=k_ok[None, :], other=0.0, eviction_policy="evict_first")
            b = tl.load(b_ptrs + k_full_end, mask=k_ok[:, None], other=0.0)
            acc = _p6g_mma(a, b, acc)
        if PDL_LATE:
            _p6g_launch_dependents(PDL)
        keep = r_ok[:, None] & m_ok[None, :]
        if SPLIT:
            p_cols = offs_m[None, :].to(tl.int64) * N + (r0 + offs_r)[:, None]
            tl.store(part_ptr + (s * M).to(tl.int64) * N + p_cols, acc, mask=keep)
        else:
            o_cols = offs_m[None, :].to(tl.int64) * stride_om + (r0 + offs_r)[:, None]
            tl.store(out_ptr + o_cols, _p6g_rne(acc).to(tl.bfloat16), mask=keep)
    else:
        a_ptrs = x_ptr + safe_m[:, None] * stride_xm + offs_k[None, :]
        b_ptrs = w_ptr + safe_r[None, :] * stride_wn + offs_k[:, None]
        acc = tl.zeros([MP, BN], dtype=tl.float32)
        for k0 in tl.range(k_full_lo, k_full_hi, BK, num_stages=STAGES):
            a = tl.load(a_ptrs + k0)
            b = tl.load(b_ptrs + k0, eviction_policy="evict_first")
            acc = _p6g_mma(a, b, acc)
        if tl.maximum(k_lo, k_full_end) < k_hi:
            k_ok = offs_k < K - k_full_end
            a = tl.load(a_ptrs + k_full_end, mask=k_ok[None, :], other=0.0)
            b = tl.load(b_ptrs + k_full_end, mask=k_ok[:, None], other=0.0, eviction_policy="evict_first")
            acc = _p6g_mma(a, b, acc)
        if PDL_LATE:
            _p6g_launch_dependents(PDL)
        keep = m_ok[:, None] & r_ok[None, :]
        if SPLIT:
            p_cols = offs_m[:, None].to(tl.int64) * N + (r0 + offs_r)[None, :]
            tl.store(part_ptr + (s * M).to(tl.int64) * N + p_cols, acc, mask=keep)
        else:
            o_cols = offs_m[:, None].to(tl.int64) * stride_om + (r0 + offs_r)[None, :]
            tl.store(out_ptr + o_cols, _p6g_rne(acc).to(tl.bfloat16), mask=keep)


@triton.jit
def _p6g_sum_kernel(part_ptr, out_ptr, total, S: tl.constexpr, BLOCK: tl.constexpr, PDL: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < total
    _p6g_wait(PDL)
    acc = tl.load(part_ptr + offs, mask=ok, other=0.0)
    for s in tl.static_range(1, S):
        acc += tl.load(part_ptr + s * total + offs, mask=ok, other=0.0)
    tl.store(out_ptr + offs, _p6g_rne(acc).to(tl.bfloat16), mask=ok)


def _plan_p6g(m: int, n: int, k: int, sms: int, bn: int, bn_big: int, wide_n_ctas: int, wide_n_big: int, bk_s1: int,
              bk_s2: int, bk_s3: int, short_k: int, short_k_s: int, max_s: int,
              max_s_big: int) -> tuple[int, int, int, int, int]:  # fmt: skip
    """Return (R, S, use_bn, use_bk, KB) purely from static shapes and config."""
    is_big = m > 32
    wide_thresh = wide_n_big if is_big else wide_n_ctas
    r_ref = triton.cdiv(n, bn)
    # Wide-N shapes (e.g. qk_global 72-96 CTAs, qkv_sliding 64 CTAs) run 1-launch S=1 with deep pipelining.
    if r_ref >= wide_thresh:
        use_bn = bn
        use_bk = bk_s1
        kb = triton.cdiv(k, use_bk)
        return r_ref, 1, use_bn, use_bk, kb

    # Narrower-N shapes run split-K filling the SMs; at M > 32 allow bn_big (e.g. 128) when N divides it cleanly.
    use_bn = bn_big if (is_big and bn_big > bn and n % bn_big == 0) else bn
    r = triton.cdiv(n, use_bn)
    s_cap = max_s_big if is_big else max_s
    if k <= short_k:
        # Short-K narrower-N (e.g. down K=1056): explicit short_k_s target (S=2, 3, or 4)
        s = max(1, min(short_k_s, s_cap))
    else:
        s = max(1, min(s_cap, sms // max(1, r)))

    use_bk = bk_s1 if s == 1 else bk_s2 if s == 2 else bk_s3
    kb = triton.cdiv(k, use_bk)
    s = max(1, min(s, kb))
    if s == 1:
        use_bk = bk_s1
        kb = triton.cdiv(k, use_bk)
    elif s == 2 and use_bk != bk_s2:
        use_bk = bk_s2
        kb = triton.cdiv(k, use_bk)
        s = max(1, min(s, kb))
    return r, s, use_bn, use_bk, kb


def run(inputs: dict, state, bn: int = 64, bn_big: int = 64, wide_n_ctas: int = 64, wide_n_big: int = 64,
        bk_s1: int = 128, bk_s2: int = 64, bk_s3: int = 64, short_k: int = 1056, short_k_s: int = 3, max_s: int = 4,
        max_s_big: int = 4, smem_s1: int = 163840, smem_split: int = 163840, max_stages: int = 10, warps: int = 4,
        swap_big: bool = False, pdl_late: bool = False, pdl: bool = True) -> torch.Tensor:  # fmt: skip
    x, w = inputs["x"], inputs["w"]
    if x.stride(1) != 1:
        x = x.contiguous()
    m, k = x.shape
    n = w.shape[0]
    assert 1 <= m <= 64, "decode batches only (m <= 64)"
    assert w.stride(1) == 1 and w.shape[1] == k, "w [n, k] with contiguous last dimension"

    sms = _sm_count(x.device)
    r, s, use_bn, use_bk, kb = _plan_p6g(
        m, n, k, sms, bn, bn_big, wide_n_ctas, wide_n_big, bk_s1, bk_s2, bk_s3, short_k, short_k_s, max_s, max_s_big
    )
    mp = 16 if m <= 16 else 32 if m <= 32 else 64
    swap = True if m <= 32 else bool(swap_big)
    smem_cap = smem_s1 if s == 1 else smem_split
    stage_bytes = (use_bn + mp) * use_bk * 2
    depth = max(2, min(max_stages, smem_cap // stage_bytes))

    use_gdc = bool(pdl) and _P6G_HAS_GDC and s > 1
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _p6g_pdl_ready(x.device.index or 0) else {}

    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    part = torch.empty((s, m, n), dtype=torch.float32, device=x.device) if s > 1 else out

    _p6g_gemm_kernel[(r, s)](
        x, w, out, part, m, n, k, s, kb, x.stride(0), w.stride(0), out.stride(0), BN=use_bn, BK=use_bk, MP=mp,
        STAGES=depth, SPLIT=s > 1, SWAP=swap, PDL=use_gdc, PDL_LATE=bool(pdl_late), num_warps=warps, num_stages=depth,
    )  # fmt: skip

    if s > 1:
        total = m * n
        sum_block = 1024 if total <= sms * 1024 else 2048 if total <= sms * 2048 else 4096
        sum_warps = 4 if sum_block == 1024 else 8
        _p6g_sum_kernel[(triton.cdiv(total, sum_block),)](
            part, out, total, S=s, BLOCK=sum_block, PDL=use_gdc, num_warps=sum_warps, **dependent,
        )  # fmt: skip
    return out
