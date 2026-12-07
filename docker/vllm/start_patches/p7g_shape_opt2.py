"""dense_decode Wave-3 polish on p6g_shape_opt: eliminates the M=8 row-7 L2 bank hotspot (MASK_M = (m < mp)), keeps
short-K tails (such as down K=1056) inside the cp.async pipeline via K_TAIL = (k % bk != 0) while leaving exact-K
shapes 100% unmasked, combines p6g c1's winning smem_split=98304 (2 CTAs/SM) with wide-N 1-launch tuning (BK=128/256,
smem_s1=160-192 KB) and wide_n_ctas=72 bk_s2=128, and tests 2-warpgroup WGMMA (warps_big=8, bn_big=128, swap_big=False)
at M=64 to target cuBLASLt across all four batch sizes (M=8, 30, 32, 64).

out [m, n] = x [m, k] @ w [n, k]^T at decode m (1 to 64).

Upgrades over p6g_shape_opt (round6g: 817.9 / 833.4 / 831.1 us = 1.058x / 1.083x / 1.113x at M=8/30/32):
1. MASK_M: tl.constexpr = (m < mp): at M = 8 (MP = 16), safe_m = min(offs_m, 7) caused 8 of 16 columns of every CTA
   to read row 7 simultaneously across 132 SMs. Masking m_ok when m < mp eliminates all duplicate OOB L2 traffic at
   M = 8 (and M = 30) while staying 100% unmasked at M = 16, 32, 64 (weights stay 100% unmasked via safe_r).
2. K_TAIL: tl.constexpr = (k % use_bk != 0): for the 5 exact-K shapes (qkv_sliding, o_sliding, qk_global, o_global,
   gate_up), K_TAIL = False emits a completely unmasked K-loop with zero tail branch; for down (K = 1056 = 16*64 + 32),
   K_TAIL = True keeps split 2's final 32-element tile inside the pipelined cp.async loop, avoiding a synchronous
   pipeline drain before the last tile.
3. Combines smem_split = 98304 (2 CTAs/SM, -6 to -7 us in round6g) with wide_n_ctas = 72 bk_s2 = 128 (p6g c5's 813 us
   M=8 / 643 us hot M=32) and wide-N S=1 pipeline tuning (smem_s1 = 196608, bk_s1 = 128/256).
4. M=64 2-warpgroup WGMMA: warps_big = 8 with bn_big = 128, swap_big = False cuts per-thread accumulator registers in
   half (32 vs 64 regs/thread for [64, 128]) and runs 2 concurrent WGMMA warpgroups per CTA with coalesced stores.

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
NAME = "p7g-shape-opt2-wgmma"
BUILDS_ON = [
    "kernel swarm pass 6, candidates/p6g_shape_opt.py: per-shape exact-tile WGMMA dispatch (round6g H200: 1.058x M=8, "
    "1.083x M=30, 1.113x M=32)",
    "kernel swarm pass 5, candidates/p5g_wgmma_hyb.py: exact-BN=64 WGMMA hybrid, unrolled constexpr-S 1-wave PDL sum",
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
CONFIGS: list[dict] = [
    # c0: Predicted best — p6g c1 (smem_split=98304, max_stages=8, wide_n=64) + MASK_M + pipelined K_TAIL +
    #     M=64 2-warpgroup WGMMA (warps_big=8, bn_big=128, wide_n_big=72, max_s_big=4, smem_split_big=147456)
    {"bn": 64, "bn_big": 128, "wide_n_ctas": 64, "wide_n_big": 72, "bk_s1": 128, "bk_s2": 64, "bk_s3": 64,
     "bk_big": 64, "short_k": 1056, "short_k_s": 3, "max_s": 4, "max_s_big": 4, "smem_s1": 163840,
     "smem_split": 98304, "smem_split_big": 147456, "max_stages": 8, "warps": 4, "warps_big": 8, "swap_big": False,
     "pdl": True},
    # c1: Combines p6g c1 (smem_split=98304, max_stages=8) + p6g c5 (wide_n_ctas=72, bk_s2=128) + M=64 warps_big=8
    #     bn_big=128 max_s_big=6 (132 CTAs on o_sl/o_gl, 128 on qkv_s, 132 on gate_up)
    {"bn": 64, "bn_big": 128, "wide_n_ctas": 72, "wide_n_big": 72, "bk_s1": 128, "bk_s2": 128, "bk_s3": 64,
     "bk_big": 64, "short_k": 1056, "short_k_s": 3, "max_s": 4, "max_s_big": 6, "smem_s1": 163840,
     "smem_split": 98304, "smem_split_big": 147456, "max_stages": 8, "warps": 4, "warps_big": 8, "swap_big": False,
     "pdl": True},
    # c2: A/B wide-N S=1 BK=256 (512B bursts, 11 K steps, smem_s1=196608 -> 4 stages) + c0 split-K + M=64 warps_big=8
    {"bn": 64, "bn_big": 128, "wide_n_ctas": 64, "wide_n_big": 72, "bk_s1": 256, "bk_s2": 64, "bk_s3": 64,
     "bk_big": 64, "short_k": 1056, "short_k_s": 3, "max_s": 4, "max_s_big": 4, "smem_s1": 196608,
     "smem_split": 98304, "smem_split_big": 147456, "max_stages": 8, "warps": 4, "warps_big": 8, "swap_big": False,
     "pdl": True},
    # c3: A/B deeper wide-N S=1 (smem_s1=196608 -> 7-8 stages at BK=128) + M=64 warps_big=8 bn_big=128 bk_big=128
    #     max_s_big=2 (low partial traffic, 256B bursts at M=64!)
    {"bn": 64, "bn_big": 128, "wide_n_ctas": 64, "wide_n_big": 72, "bk_s1": 128, "bk_s2": 64, "bk_s3": 64,
     "bk_big": 128, "short_k": 1056, "short_k_s": 3, "max_s": 4, "max_s_big": 2, "smem_s1": 196608,
     "smem_split": 98304, "smem_split_big": 196608, "max_stages": 8, "warps": 4, "warps_big": 8, "swap_big": False,
     "pdl": True},
    # c4: A/B M=64 warps_big=8 bn_big=128 smem_split_big=98304 (2 CTAs/SM at M=64!) + wide_n_ctas=72 bk_s2=128
    {"bn": 64, "bn_big": 128, "wide_n_ctas": 72, "wide_n_big": 72, "bk_s1": 128, "bk_s2": 128, "bk_s3": 64,
     "bk_big": 64, "short_k": 1056, "short_k_s": 3, "max_s": 4, "max_s_big": 4, "smem_s1": 196608,
     "smem_split": 98304, "smem_split_big": 98304, "max_stages": 8, "warps": 4, "warps_big": 8, "swap_big": False,
     "pdl": True},
    # c5: Clean control isolating MASK_M + pipelined K_TAIL directly against p6g c1 (bn_big=64, warps_big=4)
    {"bn": 64, "bn_big": 64, "wide_n_ctas": 64, "wide_n_big": 64, "bk_s1": 128, "bk_s2": 64, "bk_s3": 64,
     "bk_big": 64, "short_k": 1056, "short_k_s": 3, "max_s": 4, "max_s_big": 4, "smem_s1": 163840,
     "smem_split": 98304, "smem_split_big": 98304, "max_stages": 8, "warps": 4, "warps_big": 4, "swap_big": False,
     "pdl": True},
]  # fmt: skip

DEFAULT_SMS = 132
_P7G_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
_P7G_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _p7g_pdl_ready(device_index: int) -> bool:
    if _P7G_INTERPRETED.value or not _P7G_HAS_GDC:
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
def _p7g_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _P7G_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _p7g_wait(PDL: tl.constexpr):
    if PDL:
        if not _P7G_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _p7g_rne(v):
    """Round fp32 to nearest bf16, ties to even, kept as fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _p7g_mma(a, b, acc):
    """acc + a @ b for bf16 tiles: bf16 MMA on GPU, tf32-widened exact dot under CPU interpreter only."""
    if _P7G_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _p7g_gemm_kernel(x_ptr, w_ptr, out_ptr, part_ptr, M, N, K, S, KB, stride_xm, stride_wn, stride_om,
                     BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr, STAGES: tl.constexpr,
                     MASK_M: tl.constexpr, K_TAIL: tl.constexpr, SPLIT: tl.constexpr, SWAP: tl.constexpr,
                     PDL: tl.constexpr):  # fmt: skip
    _p7g_launch_dependents(PDL)
    pid_n = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1)

    r0 = pid_n * BN
    offs_r = tl.arange(0, BN)
    r_ok = r0 + offs_r < N
    safe_r = tl.minimum(r0 + offs_r, N - 1)

    offs_m = tl.arange(0, MP)
    m_ok = offs_m < M
    offs_m64 = offs_m.to(tl.int64)
    offs_k = tl.arange(0, BK)

    kb_lo = s * KB // S
    kb_hi = (s + 1) * KB // S
    k_lo = kb_lo * BK
    k_hi = tl.minimum(kb_hi * BK, K)

    if SWAP:
        a_ptrs = w_ptr + safe_r[:, None] * stride_wn + offs_k[None, :]
        b_ptrs = x_ptr + offs_m64[None, :] * stride_xm + offs_k[:, None]
        acc = tl.zeros([BN, MP], dtype=tl.float32)
        if not K_TAIL:
            for k0 in tl.range(k_lo, k_hi, BK, num_stages=STAGES):
                a = tl.load(a_ptrs + k0, eviction_policy="evict_first")
                if MASK_M:
                    b = tl.load(b_ptrs + k0, mask=m_ok[None, :], other=0.0)
                else:
                    b = tl.load(b_ptrs + k0)
                acc = _p7g_mma(a, b, acc)
        else:
            for k0 in tl.range(k_lo, k_hi, BK, num_stages=STAGES):
                k_ok = offs_k < K - k0
                a = tl.load(a_ptrs + k0, mask=k_ok[None, :], other=0.0, eviction_policy="evict_first")
                if MASK_M:
                    b = tl.load(b_ptrs + k0, mask=k_ok[:, None] & m_ok[None, :], other=0.0)
                else:
                    b = tl.load(b_ptrs + k0, mask=k_ok[:, None], other=0.0)
                acc = _p7g_mma(a, b, acc)
        keep = r_ok[:, None] & m_ok[None, :]
        if SPLIT:
            p_cols = offs_m64[None, :] * N + (r0 + offs_r)[:, None]
            tl.store(part_ptr + (s * M).to(tl.int64) * N + p_cols, acc, mask=keep)
        else:
            o_cols = offs_m64[None, :] * stride_om + (r0 + offs_r)[:, None]
            tl.store(out_ptr + o_cols, _p7g_rne(acc).to(tl.bfloat16), mask=keep)
    else:
        a_ptrs = x_ptr + offs_m64[:, None] * stride_xm + offs_k[None, :]
        b_ptrs = w_ptr + safe_r[None, :] * stride_wn + offs_k[:, None]
        acc = tl.zeros([MP, BN], dtype=tl.float32)
        if not K_TAIL:
            for k0 in tl.range(k_lo, k_hi, BK, num_stages=STAGES):
                if MASK_M:
                    a = tl.load(a_ptrs + k0, mask=m_ok[:, None], other=0.0)
                else:
                    a = tl.load(a_ptrs + k0)
                b = tl.load(b_ptrs + k0, eviction_policy="evict_first")
                acc = _p7g_mma(a, b, acc)
        else:
            for k0 in tl.range(k_lo, k_hi, BK, num_stages=STAGES):
                k_ok = offs_k < K - k0
                if MASK_M:
                    a = tl.load(a_ptrs + k0, mask=m_ok[:, None] & k_ok[None, :], other=0.0)
                else:
                    a = tl.load(a_ptrs + k0, mask=k_ok[None, :], other=0.0)
                b = tl.load(b_ptrs + k0, mask=k_ok[:, None], other=0.0, eviction_policy="evict_first")
                acc = _p7g_mma(a, b, acc)
        keep = m_ok[:, None] & r_ok[None, :]
        if SPLIT:
            p_cols = offs_m64[:, None] * N + (r0 + offs_r)[None, :]
            tl.store(part_ptr + (s * M).to(tl.int64) * N + p_cols, acc, mask=keep)
        else:
            o_cols = offs_m64[:, None] * stride_om + (r0 + offs_r)[None, :]
            tl.store(out_ptr + o_cols, _p7g_rne(acc).to(tl.bfloat16), mask=keep)


@triton.jit
def _p7g_sum_kernel(part_ptr, out_ptr, total, S: tl.constexpr, BLOCK: tl.constexpr, PDL: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < total
    _p7g_wait(PDL)
    acc = tl.load(part_ptr + offs, mask=ok, other=0.0)
    for s in tl.static_range(1, S):
        acc += tl.load(part_ptr + s * total + offs, mask=ok, other=0.0)
    tl.store(out_ptr + offs, _p7g_rne(acc).to(tl.bfloat16), mask=ok)


def _plan_p7g(m: int, n: int, k: int, sms: int, bn: int, bn_big: int, wide_n_ctas: int, wide_n_big: int, bk_s1: int,
              bk_s2: int, bk_s3: int, bk_big: int, short_k: int, short_k_s: int, max_s: int,
              max_s_big: int) -> tuple[int, int, int, int, int]:  # fmt: skip
    """Return (R, S, use_bn, use_bk, KB) purely from static shapes and config."""
    is_big = m > 32
    wide_thresh = wide_n_big if is_big else wide_n_ctas
    r_ref = triton.cdiv(n, bn)
    if r_ref >= wide_thresh:
        use_bn = bn
        # At M > 32, keep BK <= 128 on wide-N S=1 so smem holds >= 5 stages within 227 KB.
        use_bk = min(bk_s1, 128) if is_big else bk_s1
        kb = triton.cdiv(k, use_bk)
        return r_ref, 1, use_bn, use_bk, kb

    use_bn = bn_big if (is_big and bn_big > bn and n % bn_big == 0) else bn
    r = triton.cdiv(n, use_bn)
    s_cap = max_s_big if is_big else max_s
    if k <= short_k:
        s = max(1, min(short_k_s, s_cap))
    else:
        s = max(1, min(s_cap, sms // max(1, r)))

    if is_big and s > 1:
        use_bk = bk_big
    else:
        use_bk = bk_s1 if s == 1 else bk_s2 if s == 2 else bk_s3
    kb = triton.cdiv(k, use_bk)
    s = max(1, min(s, kb))
    if s == 1:
        use_bk = min(bk_s1, 128) if is_big else bk_s1
        kb = triton.cdiv(k, use_bk)
    elif (not is_big) and s == 2 and use_bk != bk_s2:
        use_bk = bk_s2
        kb = triton.cdiv(k, use_bk)
        s = max(1, min(s, kb))
    return r, s, use_bn, use_bk, kb


def run(inputs: dict, state, bn: int = 64, bn_big: int = 128, wide_n_ctas: int = 64, wide_n_big: int = 72,
        bk_s1: int = 128, bk_s2: int = 64, bk_s3: int = 64, bk_big: int = 64, short_k: int = 1056, short_k_s: int = 3,
        max_s: int = 4, max_s_big: int = 4, smem_s1: int = 163840, smem_split: int = 98304,
        smem_split_big: int = 147456, max_stages: int = 8, warps: int = 4, warps_big: int = 8,
        swap_big: bool = False, pdl: bool = True) -> torch.Tensor:  # fmt: skip
    x, w = inputs["x"], inputs["w"]
    if x.stride(1) != 1:
        x = x.contiguous()
    m, k = x.shape
    n = w.shape[0]
    assert 1 <= m <= 64, "decode batches only (m <= 64)"
    assert w.stride(1) == 1 and w.shape[1] == k, "w [n, k] with contiguous last dimension"

    sms = _sm_count(x.device)
    is_big = m > 32
    r, s, use_bn, use_bk, kb = _plan_p7g(
        m, n, k, sms, bn, bn_big, wide_n_ctas, wide_n_big, bk_s1, bk_s2, bk_s3, bk_big, short_k, short_k_s, max_s,
        max_s_big,
    )  # fmt: skip
    mp = 16 if m <= 16 else 32 if m <= 32 else 64
    mask_m = m < mp
    k_tail = (k % use_bk) != 0
    swap = True if m <= 32 else bool(swap_big)
    smem_cap = smem_s1 if s == 1 else (smem_split_big if is_big else smem_split)
    stage_bytes = (use_bn + mp) * use_bk * 2
    depth = max(2, min(max_stages, smem_cap // stage_bytes))
    use_warps = warps_big if (is_big and use_bn >= 128) else warps

    use_gdc = bool(pdl) and _P7G_HAS_GDC and s > 1
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _p7g_pdl_ready(x.device.index or 0) else {}

    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    part = torch.empty((s, m, n), dtype=torch.float32, device=x.device) if s > 1 else out

    _p7g_gemm_kernel[(r, s)](
        x, w, out, part, m, n, k, s, kb, x.stride(0), w.stride(0), out.stride(0), BN=use_bn, BK=use_bk, MP=mp,
        STAGES=depth, MASK_M=mask_m, K_TAIL=k_tail, SPLIT=s > 1, SWAP=swap, PDL=use_gdc, num_warps=use_warps,
        num_stages=depth,
    )  # fmt: skip

    if s > 1:
        total = m * n
        sum_block = 1024 if total <= sms * 1024 else 2048 if total <= sms * 2048 else 4096
        sum_warps = 4 if sum_block == 1024 else 8
        _p7g_sum_kernel[(triton.cdiv(total, sum_block),)](
            part, out, total, S=s, BLOCK=sum_block, PDL=use_gdc, num_warps=sum_warps, **dependent,
        )  # fmt: skip
    return out
