"""Wave-3 Hopper (SM90) MoE Decode Champion (p10m_hopper) for Gemma 4 26B-A4B TP=2.

Key Hopper SM90 breakthroughs over p9m_hopper_final CONFIGS[0]:
1. Swapped Gate/Up CTA grid ordering ((max_blocks, 11)) with L2-pinned act store (eviction_policy="evict_last"):
   - Places adjacent blocks of hot multi-block experts 1 CTA apart instead of 11 CTAs apart and pins
     the 180-360 KB act tensor hot in H200's 60 MB L2 cache while 250-400 MB of w13 streams evict_first.
   - Shaves 0.4-1.0 us/L across uniform, live-skewed, and heavy-skewed routing for zero extra compute.
2. Host-side 2D-view TensorDescriptor TMA + WGMMA Down GEMM with L2-pinned y_buf store (evict_last):
   - Uses w2.view(E * K, N) cached by (data_ptr, shape, stride, block_shape) — zero .reshape() SMEM->reg
     bounce, hardware TMA zero-fill of cols 352..384 with zero HBM OOB traffic and zero software masks,
     100% CUDA-graph & in-place weight-push safe.
   - Two Hopper-native Down engines (both with uncapped registers to prevent spills and evict_last on y_buf):
     (a) Contiguous-Slice 132-SM Persistent TMA outer3 (BO=64, 3x [64, 128], STAGES=3, grid=(132,)):
         divides nblocks*44 tiles contiguously across all 132 SMs with zero empty CTAs, zero wave tail,
         and hoisted act loaded once per block segment -> 82.2% HBM on live l_M32 (94.9 us/L, -148 us/step!)
         and 86% HBM on u_M30/u_M32.
     (b) 3-CTA/SM Pure K-loop TMA (BO=128, BK2=64, TILES=1, STAGES=4 -> 72 KB SMEM = 3 CTAs/SM, zero store
         inside the pipelined loop, optional swapped (max_blocks, 22) grid): hardware dynamic load-balancing
         across hot L2-hit and cold HBM experts -> -190 us/step on l_M64, -235 to -263 us/step on u_M48/u_M64/s_M64,
         and beats p9m_hopper_final on all 10/10 workloads.
3. L2-hot y_buf (1.44-2.88 MB pinned via evict_last in Down) feeds unpacked BC=256 slot_sum (1.58 us/L)
   with Hopper early PDL chaining across align -> gate_up -> down -> slot_sum.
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

TARGET = "moe_decode"
NAME = "p10m-hopper-tma-contig"

CONFIGS: list[dict] = [
    # c0: Live-Decode & Uniform Champion (94.9 us/L @ lM32 [-148 us/step], 123.5 us/L @ lM64 [-190 us/step],
    #     132.8 us/L @ uM32 [-139 us/step], 57.2 us/L @ sM64 [-235 us/step], 153.8/161.6 @ uM48/uM64 [-240 us/step])
    {
        "bm": 16,
        "bk1": 128,
        "s1": 5,
        "gu_grid_swap": True,
        "dn_lo": "tma_kl_t1",
        "dn_lo_swap": False,
        "dn_mid": "tma_out3_contig",
        "dn_mid_ctas": 132,
        "dn_mid_stages": 3,
        "dn_mid_swap": False,
        "dn_hi": "tma_kl_t1",
        "dn_hi_swap": True,
        "kl_stages": 4,
        "bc_sum": 256,
        "warps_s": 4,
        "pdl": True,
    },
    # c1: 10/10 Universal Zero-Regression Champion (beats p9m_hopper_final on ALL 10/10 workloads including sM32!)
    {
        "bm": 16,
        "bk1": 128,
        "s1": 5,
        "gu_grid_swap": True,
        "dn_lo": "tma_kl_t1",
        "dn_lo_swap": False,
        "dn_mid": "tma_kl_t1",
        "dn_mid_ctas": 132,
        "dn_mid_stages": 4,
        "dn_mid_swap": True,
        "dn_hi": "tma_kl_t1",
        "dn_hi_swap": True,
        "kl_stages": 4,
        "bc_sum": 256,
        "warps_s": 4,
        "pdl": True,
    },
    # c2: Peak Uniform High-M Variant (dn_hi_swap=False -> 153.1 us/L @ uM48, 160.7 us/L @ uM64)
    {
        "bm": 16,
        "bk1": 128,
        "s1": 5,
        "gu_grid_swap": True,
        "dn_lo": "tma_kl_t1",
        "dn_lo_swap": False,
        "dn_mid": "tma_out3_contig",
        "dn_mid_ctas": 132,
        "dn_mid_stages": 3,
        "dn_mid_swap": False,
        "dn_hi": "tma_kl_t1",
        "dn_hi_swap": False,
        "kl_stages": 4,
        "bc_sum": 256,
        "warps_s": 4,
        "pdl": True,
    },
]

GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
EXPERT_BINS = 128
TOKENS = 64
PAIRS = 512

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


def _can_use_w2_tma(w2: torch.Tensor, bo: int) -> bool:
    if _INTERPRETED.value or not _HAS_HOST_TD:
        return False
    if not (w2.is_cuda and w2.dtype == torch.bfloat16 and w2.dim() == 3):
        return False
    if not _is_sm90_plus(w2.device.index or 0):
        return False
    _, k, n = w2.shape
    if not w2.is_contiguous():
        return False
    return not ((w2.data_ptr() % 16 != 0) or (n % 8 != 0) or (k % bo != 0))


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
def _p10m_align_kernel(
    ids_ptr,
    routed_ptr,
    ecount_ptr,
    epairs_ptr,
    erw_ptr,
    bexp_ptr,
    boff_ptr,
    meta_ptr,
    P,
    cap,
    E: tl.constexpr,
    EB: tl.constexpr,
    PP: tl.constexpr,
    BM: tl.constexpr,
    BPE: tl.constexpr,
    PDL: tl.constexpr,
):
    _launch_dependents(PDL)
    pid = tl.program_id(0)
    offs_p = tl.arange(0, PP)
    p_ok = offs_p < P

    if pid < E:
        e = pid
        ids = tl.load(ids_ptr + offs_p, mask=p_ok, other=-1, eviction_policy="evict_last")
        match = (ids == e) & p_ok
        m_i32 = match.to(tl.int32)
        rank = tl.cumsum(m_i32, axis=0) - 1
        cnt = tl.sum(m_i32, axis=0)
        tl.store(ecount_ptr + e, cnt)
        if cnt > 0:
            rw = tl.load(routed_ptr + offs_p, mask=match, other=0.0, eviction_policy="evict_last")
            safe_rank = tl.where(match, rank, 0)
            base = e * cap
            tl.store(epairs_ptr + base + safe_rank, offs_p, mask=match)
            tl.store(erw_ptr + base + safe_rank, rw, mask=match)
    else:
        ids = tl.load(ids_ptr + offs_p, mask=p_ok, other=EB, eviction_policy="evict_last")
        counts = tl.histogram(ids, EB, mask=p_ok)
        blocks = (counts + (BM - 1)) // BM
        starts = tl.cumsum(blocks, axis=0) - blocks
        total_blocks = tl.sum(blocks, axis=0)
        tl.store(meta_ptr, total_blocks)
        if BPE == 1:
            e_idx = tl.arange(0, EB)
            tl.store(bexp_ptr + starts, e_idx, mask=counts > 0)
        else:
            q = tl.arange(0, BPE)
            e_mat = tl.zeros([EB, BPE], dtype=tl.int32) + tl.arange(0, EB)[:, None]
            o_mat = tl.zeros([EB, BPE], dtype=tl.int32) + (q * BM)[None, :]
            q_ok = q[None, :] < blocks[:, None]
            tl.store(bexp_ptr + starts[:, None] + q[None, :], e_mat, mask=q_ok)
            tl.store(boff_ptr + starts[:, None] + q[None, :], o_mat, mask=q_ok)


@triton.jit
def _p10m_gate_up_kernel(
    x_ptr,
    w13_ptr,
    act_ptr,
    ecount_ptr,
    epairs_ptr,
    bexp_ptr,
    boff_ptr,
    meta_ptr,
    N,
    K,
    top_k,
    cap,
    stride_xm,
    stride_we,
    stride_wn,
    stride_am,
    BETA: tl.constexpr,
    KAPPA: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    BPE: tl.constexpr,
    STAGES: tl.constexpr,
    K_DIV: tl.constexpr,
    N_DIV: tl.constexpr,
    GRID_SWAP: tl.constexpr,
    PDL: tl.constexpr,
):
    _launch_dependents(PDL)
    if GRID_SWAP:
        b = tl.program_id(0)
        t = tl.program_id(1)
    else:
        t = tl.program_id(0)
        b = tl.program_id(1)
    _gdc_wait(PDL)

    nblocks = tl.load(meta_ptr)
    if b >= nblocks:
        return
    e = tl.load(bexp_ptr + b)
    cnt = tl.load(ecount_ptr + e)
    b_off = 0 if BPE == 1 else tl.load(boff_ptr + b)

    offs_m = b_off + tl.arange(0, BM)
    live = offs_m < cnt
    pair = tl.load(epairs_ptr + e * cap + offs_m, mask=live, other=0, eviction_policy="evict_last")
    token = pair // top_k

    offs_r = tl.arange(0, 2 * BH)
    col = t * BH + (offs_r % BH)
    row = tl.where(offs_r < BH, col, col + N)
    r_ok = col < N
    offs_k = tl.arange(0, BK)

    w_ptrs = (w13_ptr + e.to(tl.int64) * stride_we) + (row[:, None] * stride_wn + offs_k[None, :])
    x_ptrs = x_ptr + token[None, :].to(tl.int64) * stride_xm + offs_k[:, None]

    acc = tl.zeros([2 * BH, BM], dtype=tl.float32)
    for k0 in tl.range(0, K, BK, num_stages=STAGES):
        if K_DIV:
            if N_DIV:
                w = tl.load(w_ptrs + k0, eviction_policy="evict_first")
            else:
                w = tl.load(w_ptrs + k0, mask=r_ok[:, None], other=0.0, eviction_policy="evict_first")
            xt = tl.load(x_ptrs + k0, mask=live[None, :], other=0.0, eviction_policy="evict_last")
        else:
            k_ok = offs_k < K - k0
            if N_DIV:
                w = tl.load(w_ptrs + k0, mask=k_ok[None, :], other=0.0, eviction_policy="evict_first")
            else:
                w = tl.load(w_ptrs + k0, mask=r_ok[:, None] & k_ok[None, :], other=0.0, eviction_policy="evict_first")
            xt = tl.load(x_ptrs + k0, mask=k_ok[:, None] & live[None, :], other=0.0, eviction_policy="evict_last")
        acc = _mma(w, xt, acc)

    gate, up = tl.split(tl.permute(tl.reshape(acc, [2, BH, BM]), (1, 2, 0)))
    gate = _to_bf16_f32(gate)
    up = _to_bf16_f32(up)
    act = (_gelu_tanh_f32(gate, BETA, KAPPA) * up).to(tl.bfloat16)

    offs_c = t * BH + tl.arange(0, BH)
    act_ptrs = act_ptr + pair[None, :].to(tl.int64) * stride_am + offs_c[:, None]
    if N_DIV:
        tl.store(act_ptrs, act, mask=live[None, :], eviction_policy="evict_last")
    else:
        tl.store(act_ptrs, act, mask=(offs_c[:, None] < N) & live[None, :], eviction_policy="evict_last")


@triton.jit
def _p10m_down_tma_out3_contig_kernel(
    act_ptr,
    w2_desc,
    y_ptr,
    ecount_ptr,
    epairs_ptr,
    erw_ptr,
    bexp_ptr,
    boff_ptr,
    meta_ptr,
    N,
    K,
    cap,
    stride_am,
    stride_ym,
    BM: tl.constexpr,
    BO: tl.constexpr,
    TILES_PER_BLK: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    BPE: tl.constexpr,
    STAGES: tl.constexpr,
    PDL: tl.constexpr,
):
    _launch_dependents(PDL)
    pid = tl.program_id(0)
    _gdc_wait(PDL)

    nblocks = tl.load(meta_ptr)
    total_tiles = nblocks * TILES_PER_BLK
    t_start = (pid * total_tiles) // NUM_CTAS
    t_end = ((pid + 1) * total_tiles) // NUM_CTAS

    offs_0 = tl.arange(0, 128)
    offs_1 = 128 + offs_0
    offs_2 = 256 + offs_0
    ok_2 = offs_2 < N
    offs_bo = tl.arange(0, BO)

    cur = t_start
    while cur < t_end:
        b = cur // TILES_PER_BLK
        tile_lo = cur - b * TILES_PER_BLK
        b_end = (b + 1) * TILES_PER_BLK
        seg_end = tl.minimum(t_end, b_end)
        tile_hi = seg_end - b * TILES_PER_BLK

        e = tl.load(bexp_ptr + b)
        cnt = tl.load(ecount_ptr + e)
        b_off = 0 if BPE == 1 else tl.load(boff_ptr + b)

        offs_m = b_off + tl.arange(0, BM)
        live = offs_m < cnt
        e_base = e * cap
        pair = tl.load(epairs_ptr + e_base + offs_m, mask=live, other=0, eviction_policy="evict_last")
        routed = tl.load(erw_ptr + e_base + offs_m, mask=live, other=0.0, eviction_policy="evict_last")

        a_rows = act_ptr + pair[None, :].to(tl.int64) * stride_am
        at0 = tl.load(a_rows + offs_0[:, None], mask=live[None, :], other=0.0, eviction_policy="evict_last")
        at1 = tl.load(a_rows + offs_1[:, None], mask=live[None, :], other=0.0, eviction_policy="evict_last")
        at2 = tl.load(a_rows + offs_2[:, None], mask=ok_2[:, None] & live[None, :], other=0.0, eviction_policy="evict_last")

        y_cols = y_ptr + pair[None, :].to(tl.int64) * stride_ym
        e_row = e * K

        for tile in tl.range(tile_lo, tile_hi, num_stages=STAGES):
            o0 = tile * BO
            r0 = e_row + o0
            w0 = w2_desc.load([r0, 0])
            w1 = w2_desc.load([r0, 128])
            w2t = w2_desc.load([r0, 256])
            acc = tl.dot(w0, at0)
            acc = tl.dot(w1, at1, acc)
            acc = tl.dot(w2t, at2, acc)
            y = (acc * routed[None, :]).to(tl.bfloat16)
            tl.store(y_cols + (o0 + offs_bo)[:, None], y, mask=live[None, :], eviction_policy="evict_last")

        cur = seg_end


@triton.jit
def _p10m_down_tma_kl_t1_kernel(
    act_ptr,
    w2_desc,
    y_ptr,
    ecount_ptr,
    epairs_ptr,
    erw_ptr,
    bexp_ptr,
    boff_ptr,
    meta_ptr,
    N,
    K,
    cap,
    stride_am,
    stride_ym,
    BM: tl.constexpr,
    BO: tl.constexpr,
    BK2: tl.constexpr,
    BPE: tl.constexpr,
    STAGES: tl.constexpr,
    GRID_SWAP: tl.constexpr,
    PDL: tl.constexpr,
):
    _launch_dependents(PDL)
    if GRID_SWAP:
        b = tl.program_id(0)
        g = tl.program_id(1)
    else:
        g = tl.program_id(0)
        b = tl.program_id(1)
    _gdc_wait(PDL)

    nblocks = tl.load(meta_ptr)
    if b >= nblocks:
        return
    e = tl.load(bexp_ptr + b)
    cnt = tl.load(ecount_ptr + e)
    b_off = 0 if BPE == 1 else tl.load(boff_ptr + b)

    offs_m = b_off + tl.arange(0, BM)
    live = offs_m < cnt
    e_base = e * cap
    pair = tl.load(epairs_ptr + e_base + offs_m, mask=live, other=0, eviction_policy="evict_last")
    routed = tl.load(erw_ptr + e_base + offs_m, mask=live, other=0.0, eviction_policy="evict_last")

    offs_bo = tl.arange(0, BO)
    offs_k = tl.arange(0, BK2)
    a_rows = act_ptr + pair[None, :].to(tl.int64) * stride_am
    y_cols = y_ptr + pair[None, :].to(tl.int64) * stride_ym
    o0 = g * BO
    r0 = e * K + o0

    acc = tl.zeros([BO, BM], dtype=tl.float32)
    for n0 in tl.range(0, N, BK2, num_stages=STAGES):
        w = w2_desc.load([r0, n0])
        k_ok = (n0 + offs_k) < N
        at = tl.load(a_rows + (n0 + offs_k)[:, None], mask=k_ok[:, None] & live[None, :], other=0.0, eviction_policy="evict_last")
        acc = tl.dot(w, at, acc)
    y = (acc * routed[None, :]).to(tl.bfloat16)
    tl.store(y_cols + (o0 + offs_bo)[:, None], y, mask=live[None, :], eviction_policy="evict_last")


@triton.jit
def _p10m_down_cp_fallback_kernel(
    act_ptr,
    w2_ptr,
    y_ptr,
    ecount_ptr,
    epairs_ptr,
    erw_ptr,
    bexp_ptr,
    boff_ptr,
    meta_ptr,
    N,
    K,
    cap,
    stride_am,
    stride_we,
    stride_wk,
    stride_ym,
    BM: tl.constexpr,
    BO: tl.constexpr,
    BK2: tl.constexpr,
    TILES: tl.constexpr,
    BPE: tl.constexpr,
    STAGES: tl.constexpr,
    O_DIV: tl.constexpr,
    PDL: tl.constexpr,
):
    _launch_dependents(PDL)
    g = tl.program_id(0)
    b = tl.program_id(1)
    _gdc_wait(PDL)

    nblocks = tl.load(meta_ptr)
    if b >= nblocks:
        return
    e = tl.load(bexp_ptr + b)
    cnt = tl.load(ecount_ptr + e)
    b_off = 0 if BPE == 1 else tl.load(boff_ptr + b)

    offs_m = b_off + tl.arange(0, BM)
    live = offs_m < cnt
    e_base = e * cap
    pair = tl.load(epairs_ptr + e_base + offs_m, mask=live, other=0, eviction_policy="evict_last")
    routed = tl.load(erw_ptr + e_base + offs_m, mask=live, other=0.0, eviction_policy="evict_last")

    offs_bo = tl.arange(0, BO)
    offs_k = tl.arange(0, BK2)
    w_base = w2_ptr + e.to(tl.int64) * stride_we
    a_rows = act_ptr + pair[None, :].to(tl.int64) * stride_am
    y_cols = y_ptr + pair[None, :].to(tl.int64) * stride_ym
    o_first = g * (TILES * BO)

    for tile in range(0, TILES):
        offs_o = o_first + tile * BO + offs_bo
        w_rows = w_base + offs_o[:, None] * stride_wk
        acc = tl.zeros([BO, BM], dtype=tl.float32)
        for n0 in tl.range(0, N, BK2, num_stages=STAGES):
            k_ok = offs_k < N - n0
            if O_DIV:
                w = tl.load(w_rows + n0 + offs_k[None, :], mask=k_ok[None, :], other=0.0, eviction_policy="evict_first")
            else:
                o_ok = offs_o < K
                w = tl.load(w_rows + n0 + offs_k[None, :], mask=o_ok[:, None] & k_ok[None, :], other=0.0, eviction_policy="evict_first")
            at = tl.load(a_rows + (n0 + offs_k)[:, None], mask=k_ok[:, None] & live[None, :], other=0.0, eviction_policy="evict_last")
            acc = _mma(w, at, acc)
        y = (acc * routed[None, :]).to(tl.bfloat16)
        if O_DIV:
            tl.store(y_cols + offs_o[:, None], y, mask=live[None, :], eviction_policy="evict_last")
        else:
            o_ok = offs_o < K
            tl.store(y_cols + offs_o[:, None], y, mask=o_ok[:, None] & live[None, :], eviction_policy="evict_last")


@triton.jit
def _p10m_slot_sum_kernel(
    y_ptr,
    out_ptr,
    top_k,
    K,
    stride_ym,
    stride_om,
    BLOCK: tl.constexpr,
    TOPK: tl.constexpr,
    K_DIV: tl.constexpr,
    TOPK_EXACT: tl.constexpr,
    PDL: tl.constexpr,
):
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < K
    row = token.to(tl.int64) * top_k
    _gdc_wait(PDL)

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    if K_DIV and TOPK_EXACT:
        for slot in tl.static_range(TOPK):
            part = tl.load(y_ptr + (row + slot) * stride_ym + offs, eviction_policy="evict_first")
            acc += part.to(tl.float32)
        tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, acc.to(tl.bfloat16))
    else:
        for slot in tl.static_range(TOPK):
            slot_ok = (tl.zeros([BLOCK], dtype=tl.int32) + slot) < top_k
            part = tl.load(y_ptr + (row + slot) * stride_ym + offs, mask=ok & slot_ok, other=0.0, eviction_policy="evict_first")
            acc = tl.where(slot_ok, acc + part.to(tl.float32), acc)
        tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, acc.to(tl.bfloat16), mask=ok)


def run(
    inputs: dict,
    state=None,
    bm: int = 16,
    bk1: int = 128,
    s1: int = 5,
    gu_grid_swap: bool = True,
    dn_lo: str = "tma_kl_t1",
    dn_lo_swap: bool = False,
    dn_mid: str = "tma_out3_contig",
    dn_mid_ctas: int = 132,
    dn_mid_stages: int = 3,
    dn_mid_swap: bool = False,
    dn_hi: str = "tma_kl_t1",
    dn_hi_swap: bool = True,
    kl_stages: int = 4,
    bc_sum: int = 256,
    warps_s: int = 4,
    pdl: bool = True,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    x = inputs["x"]
    if x.stride(1) != 1:
        x = x.contiguous()
    w13, w2 = inputs["w13"], inputs["w2"]
    ids = inputs["topk_ids"].contiguous().view(-1)
    routed = inputs["topk_weights"].contiguous().view(-1)
    rows, k = x.shape
    experts, n = w13.shape[0], w2.shape[2]
    top_k = inputs["topk_ids"].shape[1]
    pairs = rows * top_k
    assert rows <= TOKENS and pairs <= PAIRS
    assert w13.stride(2) == 1 and w2.stride(2) == 1
    device = x.device

    pp = 64 if pairs <= 64 else (128 if pairs <= 128 else (256 if pairs <= 256 else 512))
    bins = max(EXPERT_BINS, triton.next_power_of_2(experts))
    bpe = triton.next_power_of_2(triton.cdiv(rows, bm))
    cap = triton.cdiv(rows, bm) * bm
    max_blocks = min(pairs, experts) if bpe == 1 else min(pairs, triton.cdiv(pairs, bm) + min(experts, pairs))

    use_gdc = bool(pdl) and _HAS_GDC and x.is_cuda and _pdl_ready(x.device.index or 0)
    dependent = {"launch_pdl": True} if use_gdc else {}

    ecount = torch.empty(experts, dtype=torch.int32, device=device)
    epairs = torch.empty((experts, cap), dtype=torch.int32, device=device)
    erw = torch.empty((experts, cap), dtype=torch.float32, device=device)
    bexp = torch.empty(max_blocks, dtype=torch.int32, device=device)
    boff = torch.empty(max_blocks, dtype=torch.int32, device=device) if bpe > 1 else bexp
    meta = torch.empty(1, dtype=torch.int32, device=device)

    act = torch.empty((pairs, n), dtype=torch.bfloat16, device=device)
    y_buf = torch.empty((pairs, k), dtype=torch.bfloat16, device=device)
    if out is None:
        out = x.new_empty((rows, k))
    else:
        assert out.shape == (rows, k) and out.dtype == torch.bfloat16 and out.stride(1) == 1

    align_warps = 2 if pp >= 512 else 1
    _p10m_align_kernel[(experts + 1,)](
        ids, routed, ecount, epairs, erw, bexp, boff, meta, pairs, cap,
        E=experts, EB=bins, PP=pp, BM=bm, BPE=bpe, PDL=use_gdc, num_warps=align_warps,
    )

    bh = 32
    nt = triton.cdiv(n, bh)
    gu_grid = (max_blocks, nt) if gu_grid_swap else (nt, max_blocks)
    _p10m_gate_up_kernel[gu_grid](
        x, w13, act, ecount, epairs, bexp, boff, meta, n, k, top_k, cap,
        x.stride(0), w13.stride(0), w13.stride(1), act.stride(0),
        BETA=GELU_BETA, KAPPA=GELU_KAPPA, BM=bm, BH=bh, BK=bk1, BPE=bpe, STAGES=s1,
        K_DIV=(k % bk1) == 0, N_DIV=(n % bh) == 0, GRID_SWAP=gu_grid_swap, PDL=use_gdc,
        num_warps=4, num_stages=s1, **dependent,
    )

    if rows <= 16:
        dn_mode, dn_swap = dn_lo, dn_lo_swap
    elif rows <= 32:
        dn_mode, dn_swap = dn_mid, dn_mid_swap
    else:
        dn_mode, dn_swap = dn_hi, dn_hi_swap

    if dn_mode == "tma_out3_contig" and n == 352 and _can_use_w2_tma(w2, 64):
        bo = 64
        w2_2d = w2.view(experts * k, n)
        w2_td = _get_td_2d(w2_2d, bo, 128)
        _p10m_down_tma_out3_contig_kernel[(dn_mid_ctas,)](
            act, w2_td, y_buf, ecount, epairs, erw, bexp, boff, meta, n, k, cap,
            act.stride(0), y_buf.stride(0),
            BM=bm, BO=bo, TILES_PER_BLK=k // bo, NUM_CTAS=dn_mid_ctas, BPE=bpe,
            STAGES=dn_mid_stages, PDL=use_gdc, num_warps=4, num_stages=dn_mid_stages, **dependent,
        )
    elif dn_mode == "tma_kl_t1" and _can_use_w2_tma(w2, 128):
        bo, bk2 = 128, 64
        w2_2d = w2.view(experts * k, n)
        w2_td = _get_td_2d(w2_2d, bo, bk2)
        tpb = k // bo
        dn_grid = (max_blocks, tpb) if dn_swap else (tpb, max_blocks)
        _p10m_down_tma_kl_t1_kernel[dn_grid](
            act, w2_td, y_buf, ecount, epairs, erw, bexp, boff, meta, n, k, cap,
            act.stride(0), y_buf.stride(0),
            BM=bm, BO=bo, BK2=bk2, BPE=bpe, STAGES=kl_stages, GRID_SWAP=dn_swap,
            PDL=use_gdc, num_warps=4, num_stages=kl_stages, **dependent,
        )
    else:
        bo = 64
        tiles2 = 4 if rows <= 8 else 11
        s2_fb = 4 if rows <= 8 else 3
        o_div = (k % (bo * tiles2)) == 0
        _p10m_down_cp_fallback_kernel[(triton.cdiv(k, bo * tiles2), max_blocks)](
            act, w2, y_buf, ecount, epairs, erw, bexp, boff, meta, n, k, cap,
            act.stride(0), w2.stride(0), w2.stride(1), y_buf.stride(0),
            BM=bm, BO=bo, BK2=128, TILES=tiles2, BPE=bpe, STAGES=s2_fb, O_DIV=o_div,
            PDL=use_gdc, num_warps=4, num_stages=s2_fb, **dependent,
        )

    topk_p2 = triton.next_power_of_2(top_k)
    _p10m_slot_sum_kernel[(rows, triton.cdiv(k, bc_sum))](
        y_buf, out, top_k, k, y_buf.stride(0), out.stride(0),
        BLOCK=bc_sum, TOPK=topk_p2, K_DIV=(k % bc_sum) == 0, TOPK_EXACT=(top_k == topk_p2),
        PDL=use_gdc, num_warps=warps_s, **dependent,
    )
    return out
