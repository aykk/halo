"""dense_decode as an exact-BN=64 Hopper WGMMA hybrid: 1-launch for short-K (or pure 1-launch configs) and unrolled-S
1-wave PDL split-K for large-K shapes, with unmasked interior K-loops (safe_m and safe_r clamping plus full-K peeling).

out [m, n] = x [m, k] @ w [n, k]^T at decode m (1 to 64) across all six Gemma 4 per-rank shapes:
  qkv_sliding (4096 x 2816, x25), o_sliding (2816 x 2048, x25), qk_global (4608 x 2816, x5),
  o_global (2816 x 4096, x5), gate_up (2112 x 2816, x30), down (2816 x 1056, x30).

Fixes all four root causes of pass 2's d1_slab and d3_splitk:
1. Unmasked interior K-loop: safe_m = min(offs_m, M - 1) and safe_r = min(r0 + offs_r, N - 1) plus a peeled full-K
   loop [k_full_lo, k_full_hi) remove per-element masks from every interior cp.async weight and x load (only a ragged
   K % BK tail is masked), eliminating the M = 30 vs M = 32 masking regression.
2. Exact BN = 64 (or BN = 32): every Gemma 4 N (4096, 2816, 4608, 2112) is an exact multiple of 64 (64, 44, 72, 33
   tiles), eliminating BN = 128 padding waste and 204 KB 1-CTA/SM shared-memory cliffs at M = 30, 32, and 64 while
   keeping Hopper WGMMA (m64n16k16 / m64n32k16 / m64n64k16) active on every shape.
3. Unrolled 1-wave PDL sum kernel: S is a tl.constexpr (tl.static_range(1, S)) so all S partial loads issue in one
   L2 round-trip, and BLOCK is selected from (1024, 2048, 4096) so cdiv(M * N, BLOCK) <= 132 CTAs (exact 1 wave).
4. Shape-aware hybrid dispatch: S = 1 (single launch, zero partials) for short K (such as down K = 1056) and/or when
   R * 2 would exceed the SM budget; S = 2..4 for large-K shapes with compact smem (<= 96 KB for 2 CTAs/SM); at M > 32
   caps S <= max_s_big while preserving exact BN = 64.

Math matches stock F.linear (cuBLASLt) exactly: bf16 MMA into fp32 accumulator compiled for GPU (widened to fp32/tf32
only under Triton's CPU interpreter), fixed split-order fp32 partial sum when S > 1, one exact RNE rounding to bf16.
Deterministic, no atomics, no host syncs, zero prepare() state, CUDA-graph safe.
"""

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "dense_decode"
NAME = "p5g-wgmma-hyb-splitk"
BUILDS_ON = [
    "torch.nn.functional.linear (vLLM v0.32.0 UnquantizedLinearMethod, cuBLASLt): exact fp32 accumulation and one "
    "bf16 RNE store (and cuBLAS split-K fp32 workspace reduction)",
    "kernel swarm pass 2, candidates/d3_splitk.py (D3) and d1_slab.py (D1): split-K dense_decode, swap-AB orientation, "
    "evict_first weight streaming, PDL sum launch, and smem-bounded pipeline depth",
    "kernel swarm pass 3, candidates/p3c_splitk_bands.py (P3C): constexpr-S unrolled partial combine",
    "kernel swarm pass 1, candidates/s5_nosort_stream.py (S5): RNE-on-bits rounding to bf16",
    "kernel swarm pass 2, candidates/s4_swapab.py (S4) and s5_swapscan_pdl.py (S5): bf16 MMA compiled with "
    "TRITON_INTERPRET tf32 switch and triton.language.extra.cuda gdc_launch_dependents / gdc_wait with launch_pdl",
    "Triton tutorial 03-matrix-multiplication: pipelined K-loop into tl.dot",
]

# CONFIGS[0] is timed first.
# bn: tile rows for split-K (64 divides all 6 Gemma N exactly); bn_s1: tile rows when S=1.
# bk: K step for S<=2; bk_s3: K step for S>=3 (64 gives exact 11-block splits for gate_up S=4 and <=96 KB at 8 stages).
# s1_max_k: shapes with K <= s1_max_k run 1-launch (S=1); max_s / max_s_big: split cap for M<=32 / M>32.
# allow_oversub: allow R*S up to sms+12 (lets qk_global 72*2=144 run S=2 at 2 CTAs/SM); smem_target: per-CTA smem cap.
# swap_big: True keeps swap-AB ([BN, BK] @ [BK, MP]) at M>32; False puts MP=64 on WGMMA M-side at M>32.
CONFIGS: list[dict] = [
    # c0: Shape-tuned WGMMA Hybrid: down & qk_global S=1; qkv S=2 BK=128; o_sl/o_gl S=3 BK=64; gate_up S=4 BK=64;
    #     M=64 capped at S<=2 BN=64; <=96 KB smem (2 CTAs/SM)
    {"bn": 64, "bn_s1": 64, "bk": 128, "bk_s3": 64, "s1_max_k": 1056, "s1_max_m": 0, "max_s": 4, "max_s_big": 2,
     "allow_oversub": False, "smem_target": 98304, "max_stages": 8, "warps": 4, "swap_big": True, "pdl": True},
    # c1: Uniform BK=128 S=2 WGMMA hybrid across all shapes (exact integer BK=128 splits on all K>=2048, <=96 KB smem)
    {"bn": 64, "bn_s1": 64, "bk": 128, "bk_s3": 128, "s1_max_k": 0, "s1_max_m": 0, "max_s": 2, "max_s_big": 2,
     "allow_oversub": True, "smem_target": 98304, "max_stages": 6, "warps": 4, "swap_big": True, "pdl": True},
    # c2: Full split-K S=2/3/4 WGMMA BN=64 at ALL M (incl. M=64) with deeper pipeline (<=160 KB smem)
    {"bn": 64, "bn_s1": 64, "bk": 128, "bk_s3": 64, "s1_max_k": 0, "s1_max_m": 0, "max_s": 4, "max_s_big": 4,
     "allow_oversub": True, "smem_target": 163840, "max_stages": 10, "warps": 4, "swap_big": True, "pdl": True},
    # c3: Hybrid 1-launch BN=32 for down & o_sliding (s1_max_k=2048, 88 CTAs) + WGMMA BN=64 split-K for K>=2816
    {"bn": 64, "bn_s1": 32, "bk": 128, "bk_s3": 64, "s1_max_k": 2048, "s1_max_m": 0, "max_s": 4, "max_s_big": 2,
     "allow_oversub": False, "smem_target": 98304, "max_stages": 8, "warps": 4, "swap_big": True, "pdl": True},
    # c4: Pure 1-launch WGMMA BN=64 BK=128 (zero partials, zero sum launches, unmasked K-loop, deep pipeline)
    {"bn": 64, "bn_s1": 64, "bk": 128, "bk_s3": 128, "s1_max_k": 999999, "s1_max_m": 64, "max_s": 1, "max_s_big": 1,
     "allow_oversub": False, "smem_target": 163840, "max_stages": 6, "warps": 4, "swap_big": True, "pdl": False},
    # c5: Pure 1-launch BN=32 BK=128 (128/88/144/88/66/88 CTAs, zero partials) with swap=False WGMMA at M>32
    {"bn": 32, "bn_s1": 32, "bk": 128, "bk_s3": 128, "s1_max_k": 999999, "s1_max_m": 64, "max_s": 1, "max_s_big": 1,
     "allow_oversub": False, "smem_target": 163840, "max_stages": 8, "warps": 4, "swap_big": False, "pdl": False},
]  # fmt: skip

DEFAULT_SMS = 132
_P5G_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
_P5G_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _p5g_pdl_ready(device_index: int) -> bool:
    if _P5G_INTERPRETED.value or not _P5G_HAS_GDC:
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
def _p5g_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _P5G_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _p5g_wait(PDL: tl.constexpr):
    if PDL:
        if not _P5G_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _p5g_rne(v):
    """Round fp32 to nearest bf16, ties to even, kept as fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _p5g_mma(a, b, acc):
    """acc + a @ b for bf16 tiles: bf16 MMA on GPU, tf32-widened exact dot under CPU interpreter only."""
    if _P5G_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _p5g_gemm_kernel(x_ptr, w_ptr, out_ptr, part_ptr, M, N, K, S, KB, stride_xm, stride_wn, stride_om,
                     BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr, STAGES: tl.constexpr, SPLIT: tl.constexpr,
                     SWAP: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    _p5g_launch_dependents(PDL)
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
            acc = _p5g_mma(a, b, acc)
        if tl.maximum(k_lo, k_full_end) < k_hi:
            k_ok = offs_k < K - k_full_end
            a = tl.load(a_ptrs + k_full_end, mask=k_ok[None, :], other=0.0, eviction_policy="evict_first")
            b = tl.load(b_ptrs + k_full_end, mask=k_ok[:, None], other=0.0)
            acc = _p5g_mma(a, b, acc)
        keep = r_ok[:, None] & m_ok[None, :]
        if SPLIT:
            p_cols = offs_m[None, :].to(tl.int64) * N + (r0 + offs_r)[:, None]
            tl.store(part_ptr + (s * M).to(tl.int64) * N + p_cols, acc, mask=keep)
        else:
            o_cols = offs_m[None, :].to(tl.int64) * stride_om + (r0 + offs_r)[:, None]
            tl.store(out_ptr + o_cols, _p5g_rne(acc).to(tl.bfloat16), mask=keep)
    else:
        a_ptrs = x_ptr + safe_m[:, None] * stride_xm + offs_k[None, :]
        b_ptrs = w_ptr + safe_r[None, :] * stride_wn + offs_k[:, None]
        acc = tl.zeros([MP, BN], dtype=tl.float32)
        for k0 in tl.range(k_full_lo, k_full_hi, BK, num_stages=STAGES):
            a = tl.load(a_ptrs + k0)
            b = tl.load(b_ptrs + k0, eviction_policy="evict_first")
            acc = _p5g_mma(a, b, acc)
        if tl.maximum(k_lo, k_full_end) < k_hi:
            k_ok = offs_k < K - k_full_end
            a = tl.load(a_ptrs + k_full_end, mask=k_ok[None, :], other=0.0)
            b = tl.load(b_ptrs + k_full_end, mask=k_ok[:, None], other=0.0, eviction_policy="evict_first")
            acc = _p5g_mma(a, b, acc)
        keep = m_ok[:, None] & r_ok[None, :]
        if SPLIT:
            p_cols = offs_m[:, None].to(tl.int64) * N + (r0 + offs_r)[None, :]
            tl.store(part_ptr + (s * M).to(tl.int64) * N + p_cols, acc, mask=keep)
        else:
            o_cols = offs_m[:, None].to(tl.int64) * stride_om + (r0 + offs_r)[None, :]
            tl.store(out_ptr + o_cols, _p5g_rne(acc).to(tl.bfloat16), mask=keep)


@triton.jit
def _p5g_sum_kernel(part_ptr, out_ptr, total, S: tl.constexpr, BLOCK: tl.constexpr, PDL: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < total
    _p5g_wait(PDL)
    acc = tl.load(part_ptr + offs, mask=ok, other=0.0)
    for s in tl.static_range(1, S):
        acc += tl.load(part_ptr + s * total + offs, mask=ok, other=0.0)
    tl.store(out_ptr + offs, _p5g_rne(acc).to(tl.bfloat16), mask=ok)


def _plan_p5g(m: int, n: int, k: int, sms: int, bn: int, bn_s1: int, bk: int, bk_s3: int, s1_max_k: int,
              s1_max_m: int, max_s: int, max_s_big: int, allow_oversub: bool) -> tuple[int, int, int, int, int]:  # fmt: skip
    """Return (R, S, use_bn, use_bk, KB) purely from static shapes and config."""
    s_cap = max_s_big if m > 32 else max_s
    if k <= s1_max_k or m <= s1_max_m or s_cap <= 1:
        s = 1
    else:
        r_base = triton.cdiv(n, bn)
        limit = (sms + 12) if allow_oversub else sms
        s = max(1, min(s_cap, limit // max(1, r_base)))
    use_bn = bn_s1 if s == 1 else bn
    use_bk = bk_s3 if s >= 3 else bk
    kb = triton.cdiv(k, use_bk)
    s = max(1, min(s, kb))
    if s == 1:
        use_bn = bn_s1
        use_bk = bk
        kb = triton.cdiv(k, use_bk)
    r = triton.cdiv(n, use_bn)
    return r, s, use_bn, use_bk, kb


def run(inputs: dict, state, bn: int = 64, bn_s1: int = 64, bk: int = 128, bk_s3: int = 64, s1_max_k: int = 1056,
        s1_max_m: int = 0, max_s: int = 4, max_s_big: int = 2, allow_oversub: bool = False, smem_target: int = 98304,
        max_stages: int = 8, warps: int = 4, swap_big: bool = True, pdl: bool = True) -> torch.Tensor:  # fmt: skip
    x, w = inputs["x"], inputs["w"]
    if x.stride(1) != 1:
        x = x.contiguous()
    m, k = x.shape
    n = w.shape[0]
    assert 1 <= m <= 64, "decode batches only (m <= 64)"
    assert w.stride(1) == 1 and w.shape[1] == k, "w [n, k] with contiguous last dimension"

    sms = _sm_count(x.device)
    r, s, use_bn, use_bk, kb = _plan_p5g(
        m, n, k, sms, bn, bn_s1, bk, bk_s3, s1_max_k, s1_max_m, max_s, max_s_big, allow_oversub
    )
    mp = 16 if m <= 16 else 32 if m <= 32 else 64
    swap = True if m <= 32 else bool(swap_big)
    stage_bytes = (use_bn + mp) * use_bk * 2
    depth = max(2, min(max_stages, smem_target // stage_bytes))

    use_gdc = bool(pdl) and _P5G_HAS_GDC and s > 1
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _p5g_pdl_ready(x.device.index or 0) else {}

    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    part = torch.empty((s, m, n), dtype=torch.float32, device=x.device) if s > 1 else out

    _p5g_gemm_kernel[(r, s)](
        x, w, out, part, m, n, k, s, kb, x.stride(0), w.stride(0), out.stride(0), BN=use_bn, BK=use_bk, MP=mp,
        STAGES=depth, SPLIT=s > 1, SWAP=swap, PDL=use_gdc, num_warps=warps, num_stages=depth,
    )  # fmt: skip

    if s > 1:
        total = m * n
        sum_block = 1024 if total <= sms * 1024 else 2048 if total <= sms * 2048 else 4096
        sum_warps = 4 if sum_block == 1024 else 8
        _p5g_sum_kernel[(triton.cdiv(total, sum_block),)](
            part, out, total, S=s, BLOCK=sum_block, PDL=use_gdc, num_warps=sum_warps, **dependent,
        )  # fmt: skip
    return out
