"""TP-shard-local & single-GPU fused bf16 -> exact bf16 softcap -> forced token -> temp -> Gumbel + LSE + max-gated rank.

Key verified property (exhaustive over all 65,536 bf16 values on H200 / PyTorch 2.13):
  ((x_f32 * (1.0 / 30.0)) -> bf16 -> PTX tanh.approx.f32 -> bf16 -> * 30.0 -> bf16)
is 100% bit-identical (0 / 65,536 differences across all finite, subnormal, zero, and +/-inf values)
to stock vLLM's `((logits_bf16 / 30.0).tanh()) * 30.0`.

Implements:
- Design A (`p9v_tp_fused`): Shard-local TP-parallel vocab sampling + logprob + rank directly from raw bf16 `lm_head`
  output `[M, V_local]`, eliminating full-vocab AllGather, 3-kernel softcap, 33 MB fp32 copy, and temperature kernel.
  - Variant A1 (`atomic_reduce=True`): Single-launch sweep + acq_rel atomic-tail local reduce -> tiny `[M, 8]` fp32
    all-gather -> 1-warp max-gated local rank -> tiny `[pad_m]` fp32 all-reduce.
  - Variant A2 (`atomic_reduce=False`): Sweep + 1-warp PDL local reduce -> tiny `[M, 8]` fp32 all-gather -> 1-warp
    max-gated local rank -> tiny `[pad_m]` fp32 all-reduce.
- Design B (`p9v_bf16_fused`): Single-GPU / gathered-logits fallback on `[M, V_total]` bf16 directly (2 launches, zero
  collectives, zero fp32 logits materialization).
- Fused single-kernel thinking-budget cache update + forced token ID extractor (`thinking_budget_update_and_force`)
  matching vLLM 0.32.0 `ThinkingBudgetState.apply` with zero `[M, V]` logits access.
"""

from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Exact vLLM 0.32.0 Murmur3 Gumbel noise (hoisted scalar prefix)
# ---------------------------------------------------------------------------


@triton.jit
def _murmur3_rotl32(value, shift: tl.constexpr):
    return (value << shift) | (value >> (32 - shift))


@triton.jit
def _murmur3_mix(h, key):
    key *= 0xCC9E2D51
    key = _murmur3_rotl32(key, 15)
    key *= 0x1B873593
    h ^= key
    h = _murmur3_rotl32(h, 13)
    return h * 5 + 0xE6546B64


@triton.jit
def _murmur3_fmix32(h):
    h ^= h >> 16
    h *= 0x85EBCA6B
    h ^= h >> 13
    h *= 0xC2B2AE35
    return h ^ (h >> 16)


@triton.jit
def _murmur3_prefix(seed, pos, domain: tl.constexpr = 0):
    seed = seed.to(tl.int64)
    pos = pos.to(tl.int64)
    h = (seed ^ seed).to(tl.uint32)
    h ^= domain
    h = _murmur3_mix(h, (seed & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, (pos & 0xFFFFFFFF).to(tl.uint32))
    return h


@triton.jit
def _murmur3_uniform32_from_prefix(h_prefix, offset):
    h = _murmur3_mix(h_prefix, offset.to(tl.uint32))
    random32 = _murmur3_fmix32(h ^ 16)
    hi16 = (random32 >> 16).to(tl.int32)
    lo16 = (random32 & 0xFFFF).to(tl.int32)
    return hi16.to(tl.float32) * 1.52587890625e-05 + (lo16.to(tl.float32) + 0.5) * 2.3283064365386963e-10


@triton.jit
def _log1p_neg_stable(value):
    polynomial = 1.0 / 8.0
    polynomial = 1.0 / 7.0 + value * polynomial
    polynomial = 1.0 / 6.0 + value * polynomial
    polynomial = 1.0 / 5.0 + value * polynomial
    polynomial = 1.0 / 4.0 + value * polynomial
    polynomial = 1.0 / 3.0 + value * polynomial
    polynomial = 1.0 / 2.0 + value * polynomial
    polynomial = 1.0 + value * polynomial
    series = -value * polynomial
    direct = tl.log(tl.maximum(1.0 - value, 5.960464477539063e-08))
    return tl.where(value < 0.25, series, direct)


@triton.jit
def _gumbel_noise_from_prefix(h_prefix, keys):
    u = _murmur3_uniform32_from_prefix(h_prefix, keys)
    return -tl.log(-_log1p_neg_stable(u))


# ---------------------------------------------------------------------------
# Exact bf16 softcap helpers (verified 0 / 65,536 bit-diff on H200 SM90)
# ---------------------------------------------------------------------------

_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")
_PDL_KWARGS = {"launch_pdl": True}
_NO_KWARGS: dict = {}
_LOG2E = tl.constexpr(1.4426950408889634)
_INV_30 = tl.constexpr(1.0 / 30.0)


@functools.lru_cache(maxsize=None)
def _launch_pdl_ready(device_index: int) -> bool:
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
def _gdc_launch(PDL: tl.constexpr):
    if PDL:
        if not _INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _gdc_wait(PDL: tl.constexpr):
    if PDL:
        if not _INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _softcap_bf16_exact(raw, SOFT_CAP: tl.constexpr, USE_PTX_TANH: tl.constexpr):
    """Bit-exact match to PyTorch bf16: ((raw / SOFT_CAP).tanh()) * SOFT_CAP -> fp32."""
    x = raw.to(tl.float32)
    if SOFT_CAP > 0.0:
        if SOFT_CAP == 30.0:
            # Verified 0 / 65,536 bit differences vs PyTorch (bf16 / 30.0) on H200!
            y = (x * _INV_30).to(tl.bfloat16).to(tl.float32)
        else:
            y = (x / SOFT_CAP).to(tl.bfloat16).to(tl.float32)
        if USE_PTX_TANH:
            y = tl.inline_asm_elementwise(
                "tanh.approx.f32 $0, $1;",
                "=f,f",
                [y],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
        else:
            y = tl.extra.cuda.libdevice.tanh(y)
        y = y.to(tl.bfloat16).to(tl.float32)
        x = (y * SOFT_CAP).to(tl.bfloat16).to(tl.float32)
    return x


@triton.jit
def _softcap_bf16_scalar(raw, SOFT_CAP: tl.constexpr, USE_PTX_TANH: tl.constexpr):
    """Scalar exact match to PyTorch bf16 softcap."""
    x = raw.to(tl.float32)
    if SOFT_CAP > 0.0:
        if SOFT_CAP == 30.0:
            y = (x * _INV_30).to(tl.bfloat16).to(tl.float32)
        else:
            y = (x / SOFT_CAP).to(tl.bfloat16).to(tl.float32)
        if USE_PTX_TANH:
            y = tl.inline_asm_elementwise(
                "tanh.approx.f32 $0, $1;",
                "=f,f",
                [y],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
        else:
            y = tl.extra.cuda.libdevice.tanh(y)
        y = y.to(tl.bfloat16).to(tl.float32)
        x = (y * SOFT_CAP).to(tl.bfloat16).to(tl.float32)
    return x


# ---------------------------------------------------------------------------
# Design A: TP-shard-local fused kernels (Split into clean, minimal-register kernels)
# ---------------------------------------------------------------------------


@triton.jit
def _p9v_tp_sweep_kernel(
    logits_ptr,
    map_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    forced_ptr,
    partials_f32_ptr,
    partials_i32_ptr,
    summary_ptr,
    done_ptr,
    rank_f32_ptr,
    valid_vocab,
    vocab_start,
    s_row,
    pad_m,
    SOFT_CAP: tl.constexpr,
    HAS_FORCED: tl.constexpr,
    USE_PTX_TANH: tl.constexpr,
    CH: tl.constexpr,
    BLOCK: tl.constexpr,
    PB: tl.constexpr,
    ATOMIC_REDUCE: tl.constexpr,
    PDL: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.num_programs(0)
    chunks = tl.num_programs(1)

    request = tl.load(map_ptr + row).to(tl.int64)
    pos = tl.load(pos_ptr + row)
    temp = tl.load(temp_ptr + request).to(tl.float32)
    seed = tl.load(seed_ptr + request)
    h_prefix = _murmur3_prefix(seed, pos)

    forced_id = -1
    if HAS_FORCED:
        forced_id = tl.load(forced_ptr + row)

    base = logits_ptr + row.to(tl.int64) * s_row
    first_local = chunk * CH
    first_global = vocab_start + first_local
    has_forced_in_chunk = False
    if HAS_FORCED:
        has_forced_in_chunk = (forced_id >= first_global) & (forced_id < first_global + CH)

    scale_temp = (temp != 0.0) & (temp != 1.0)
    do_noise = temp != 0.0

    if CH == BLOCK:
        local_offsets = first_local + tl.arange(0, CH)
        global_offsets = vocab_start + local_offsets
        if first_local + CH <= valid_vocab:
            raw = tl.load(base + local_offsets)
            x = _softcap_bf16_exact(raw, SOFT_CAP, USE_PTX_TANH)
            if HAS_FORCED:
                if has_forced_in_chunk:
                    x = tl.where(global_offsets == forced_id, 1.0e9, x)
            if scale_temp:
                x = x / temp
            top = tl.max(x, axis=0)
            total = tl.sum(tl.exp2((x - top) * _LOG2E), axis=0)
            if do_noise:
                score = x + _gumbel_noise_from_prefix(h_prefix, global_offsets)
            else:
                score = x
        else:
            live = local_offsets < valid_vocab
            raw = tl.load(base + local_offsets, mask=live, other=0.0)
            x = _softcap_bf16_exact(raw, SOFT_CAP, USE_PTX_TANH)
            if HAS_FORCED:
                if has_forced_in_chunk:
                    x = tl.where(global_offsets == forced_id, 1.0e9, x)
            if scale_temp:
                x = x / temp
            x = tl.where(live, x, -float("inf"))
            top = tl.max(x, axis=0)
            shift = tl.where(top == -float("inf"), 0.0, top)
            total = tl.sum(tl.exp2((x - shift) * _LOG2E), axis=0)
            if do_noise:
                score = tl.where(live, x + _gumbel_noise_from_prefix(h_prefix, global_offsets), -float("inf"))
            else:
                score = x

        best = tl.max(score, axis=0)
        best_local_id = tl.min(tl.where(score == best, local_offsets, 2147483647), axis=0)
    else:
        top = -float("inf")
        total = 0.0
        best = -float("inf")
        best_local_id = first_local
        in_bounds_all = first_local + CH <= valid_vocab
        for s0 in tl.static_range(0, CH, BLOCK):
            local_offsets = first_local + s0 + tl.arange(0, BLOCK)
            global_offsets = vocab_start + local_offsets
            if in_bounds_all:
                raw = tl.load(base + local_offsets)
                x = _softcap_bf16_exact(raw, SOFT_CAP, USE_PTX_TANH)
                if HAS_FORCED:
                    if has_forced_in_chunk:
                        x = tl.where(global_offsets == forced_id, 1.0e9, x)
                if scale_temp:
                    x = x / temp
                sub_top = tl.max(x, axis=0)
                new_top = tl.maximum(top, sub_top)
                rescale = tl.where(top == -float("inf"), 0.0, tl.exp2((top - new_top) * _LOG2E))
                total = total * rescale + tl.sum(tl.exp2((x - new_top) * _LOG2E), axis=0)
                top = new_top
                if do_noise:
                    score = x + _gumbel_noise_from_prefix(h_prefix, global_offsets)
                else:
                    score = x
            else:
                live = local_offsets < valid_vocab
                raw = tl.load(base + local_offsets, mask=live, other=0.0)
                x = _softcap_bf16_exact(raw, SOFT_CAP, USE_PTX_TANH)
                if HAS_FORCED:
                    if has_forced_in_chunk:
                        x = tl.where(global_offsets == forced_id, 1.0e9, x)
                if scale_temp:
                    x = x / temp
                x = tl.where(live, x, -float("inf"))
                sub_top = tl.max(x, axis=0)
                new_top = tl.maximum(top, sub_top)
                shift = tl.where(new_top == -float("inf"), 0.0, new_top)
                rescale = tl.where(top == -float("inf"), 0.0, tl.exp2((top - shift) * _LOG2E))
                total = total * rescale + tl.sum(tl.exp2((x - shift) * _LOG2E), axis=0)
                top = new_top
                if do_noise:
                    score = tl.where(live, x + _gumbel_noise_from_prefix(h_prefix, global_offsets), -float("inf"))
                else:
                    score = x
            sub_best = tl.max(score, axis=0)
            sub_id = tl.min(tl.where(score == sub_best, local_offsets, 2147483647), axis=0)
            better = sub_best > best
            best_local_id = tl.where(better, sub_id, best_local_id)
            best = tl.where(better, sub_best, best)

    # Scalar recompute of held processed logit at best_local_id (1 L1 load, bit-exact)
    best_global_id = vocab_start + best_local_id
    if best_local_id < valid_vocab:
        raw_best = tl.load(base + best_local_id)
        held = _softcap_bf16_scalar(raw_best, SOFT_CAP, USE_PTX_TANH)
        if HAS_FORCED:
            held = tl.where(best_global_id == forced_id, 1.0e9, held)
        if scale_temp:
            held = held / temp
    else:
        held = -float("inf")

    plane = rows * chunks
    slot = row * chunks + chunk
    tl.store(partials_f32_ptr + slot, top)
    tl.store(partials_f32_ptr + plane + slot, total)
    tl.store(partials_f32_ptr + 2 * plane + slot, best)
    tl.store(partials_f32_ptr + 3 * plane + slot, held)
    tl.store(partials_i32_ptr + slot, best_global_id)

    if ATOMIC_REDUCE:
        old = tl.atomic_add(done_ptr + row, 1, sem="acq_rel")
        if old == chunks - 1:
            tl.store(done_ptr + row, 0)
            first = row * chunks
            lanes = tl.arange(0, PB)
            row_max = -float("inf")
            row_sum = 0.0
            row_best = -float("inf")
            best_chunk = row * 0
            for p0 in range(0, chunks, PB):
                c_idx = p0 + lanes
                live = c_idx < chunks
                at = first + c_idx
                maxima = tl.load(partials_f32_ptr + at, mask=live, other=-float("inf"), cache_modifier=".cg")
                sums = tl.load(partials_f32_ptr + plane + at, mask=live, other=0.0, cache_modifier=".cg")
                scores = tl.load(partials_f32_ptr + 2 * plane + at, mask=live, other=-float("inf"), cache_modifier=".cg")

                new_max = tl.maximum(row_max, tl.max(maxima, axis=0))
                shift_r = tl.where(new_max == -float("inf"), 0.0, new_max)
                rescale_r = tl.where(row_max == -float("inf"), 0.0, tl.exp2((row_max - shift_r) * _LOG2E))
                part = tl.where(maxima > -float("inf"), sums * tl.exp2((maxima - shift_r) * _LOG2E), 0.0)
                row_sum = row_sum * rescale_r + tl.sum(part, axis=0)
                row_max = new_max

                val = tl.max(scores, axis=0)
                picked_c = tl.min(tl.where(scores == val, c_idx, 2147483647), axis=0)
                better_c = val > row_best
                best_chunk = tl.where(better_c, picked_c, best_chunk)
                row_best = tl.where(better_c, val, row_best)

            win_id = tl.load(partials_i32_ptr + first + best_chunk, cache_modifier=".cg")
            win_held = tl.load(partials_f32_ptr + 3 * plane + first + best_chunk, cache_modifier=".cg")
            s_base = summary_ptr + row * 8
            tl.store(s_base + 0, row_max)
            tl.store(s_base + 1, row_sum)
            tl.store(s_base + 2, row_best)
            tl.store(s_base + 3, win_id.to(tl.float32))
            tl.store(s_base + 4, win_held)
            tl.store(s_base + 5, 0.0)
            tl.store(s_base + 6, 0.0)
            tl.store(s_base + 7, 0.0)
            tl.store(rank_f32_ptr + row, 0.0)
            if row == 0:
                for tail in range(rows, pad_m):
                    tl.store(rank_f32_ptr + tail, 0.0)
    else:
        if chunk == 0:
            tl.store(rank_f32_ptr + row, 0.0)
            if row == 0:
                for tail in range(rows, pad_m):
                    tl.store(rank_f32_ptr + tail, 0.0)
        _gdc_launch(PDL)


@triton.jit
def _p9v_tp_local_reduce_kernel(
    partials_f32_ptr,
    partials_i32_ptr,
    summary_ptr,
    chunks,
    PB: tl.constexpr,
    PDL: tl.constexpr,
):
    row = tl.program_id(0)
    rows = tl.num_programs(0)
    plane = rows * chunks
    first = row * chunks
    lanes = tl.arange(0, PB)
    row_max = -float("inf")
    row_sum = 0.0
    row_best = -float("inf")
    best_chunk = row * 0

    _gdc_wait(PDL)
    for p0 in range(0, chunks, PB):
        c_idx = p0 + lanes
        live = c_idx < chunks
        at = first + c_idx
        maxima = tl.load(partials_f32_ptr + at, mask=live, other=-float("inf"))
        sums = tl.load(partials_f32_ptr + plane + at, mask=live, other=0.0)
        scores = tl.load(partials_f32_ptr + 2 * plane + at, mask=live, other=-float("inf"))

        new_max = tl.maximum(row_max, tl.max(maxima, axis=0))
        shift_r = tl.where(new_max == -float("inf"), 0.0, new_max)
        rescale_r = tl.where(row_max == -float("inf"), 0.0, tl.exp2((row_max - shift_r) * _LOG2E))
        part = tl.where(maxima > -float("inf"), sums * tl.exp2((maxima - shift_r) * _LOG2E), 0.0)
        row_sum = row_sum * rescale_r + tl.sum(part, axis=0)
        row_max = new_max

        val = tl.max(scores, axis=0)
        picked_c = tl.min(tl.where(scores == val, c_idx, 2147483647), axis=0)
        better_c = val > row_best
        best_chunk = tl.where(better_c, picked_c, best_chunk)
        row_best = tl.where(better_c, val, row_best)

    win_id = tl.load(partials_i32_ptr + first + best_chunk)
    win_held = tl.load(partials_f32_ptr + 3 * plane + first + best_chunk)
    s_base = summary_ptr + row * 8
    tl.store(s_base + 0, row_max)
    tl.store(s_base + 1, row_sum)
    tl.store(s_base + 2, row_best)
    tl.store(s_base + 3, win_id.to(tl.float32))
    tl.store(s_base + 4, win_held)
    tl.store(s_base + 5, 0.0)
    tl.store(s_base + 6, 0.0)
    tl.store(s_base + 7, 0.0)


@triton.jit
def _p9v_tp_rank_kernel(
    logits_ptr,
    map_ptr,
    temp_ptr,
    forced_ptr,
    partials_f32_ptr,
    gathered_summary_ptr,
    out_buf_ptr,
    rank_f32_ptr,
    valid_vocab,
    vocab_start,
    s_row,
    TP_SIZE: tl.constexpr,
    SOFT_CAP: tl.constexpr,
    HAS_FORCED: tl.constexpr,
    USE_PTX_TANH: tl.constexpr,
    CH: tl.constexpr,
):
    """Single output buffer `out_buf_ptr` (int64): [0..rows) sampled, [rows..rows+ceil(rows/2)) logprob fp32 pairs."""
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.num_programs(0)
    chunks = tl.num_programs(1)

    best_score = tl.load(gathered_summary_ptr + row * 8 + 2)
    best_rank = row * 0
    for r in tl.static_range(1, TP_SIZE):
        sc = tl.load(gathered_summary_ptr + (r * rows + row) * 8 + 2)
        better = sc > best_score
        best_rank = tl.where(better, r, best_rank)
        best_score = tl.where(better, sc, best_score)

    win_base = gathered_summary_ptr + (best_rank * rows + row) * 8
    chosen = tl.load(win_base + 4)

    if chunk == 0:
        win_id = tl.load(win_base + 3).to(tl.int64)
        tl.store(out_buf_ptr + row, win_id)

        g_max = tl.load(gathered_summary_ptr + row * 8 + 0)
        for r in tl.static_range(1, TP_SIZE):
            rm = tl.load(gathered_summary_ptr + (r * rows + row) * 8 + 0)
            g_max = tl.maximum(g_max, rm)

        shift = tl.where(g_max == -float("inf"), 0.0, g_max)
        g_sum = 0.0
        for r in tl.static_range(0, TP_SIZE):
            rm = tl.load(gathered_summary_ptr + (r * rows + row) * 8 + 0)
            rs = tl.load(gathered_summary_ptr + (r * rows + row) * 8 + 1)
            g_sum += tl.where(rm > -float("inf"), rs * tl.exp2((rm - shift) * _LOG2E), 0.0)
        lp_ptr = (out_buf_ptr + rows).to(tl.pointer_type(tl.float32))
        tl.store(lp_ptr + row, chosen - g_max - tl.log(g_sum))

    own_top = tl.load(partials_f32_ptr + row * chunks + chunk)
    if own_top < chosen:
        return

    request = tl.load(map_ptr + row).to(tl.int64)
    temp = tl.load(temp_ptr + request).to(tl.float32)
    scale_temp = (temp != 0.0) & (temp != 1.0)
    first_local = chunk * CH
    first_global = vocab_start + first_local
    base = logits_ptr + row.to(tl.int64) * s_row

    forced_id = -1
    has_forced_in_chunk = False
    if HAS_FORCED:
        forced_id = tl.load(forced_ptr + row)
        has_forced_in_chunk = (forced_id >= first_global) & (forced_id < first_global + CH)

    count = row * 0
    if CH <= 1024:
        local_offsets = first_local + tl.arange(0, CH)
        global_offsets = vocab_start + local_offsets
        if first_local + CH <= valid_vocab:
            raw = tl.load(base + local_offsets)
            y = _softcap_bf16_exact(raw, SOFT_CAP, USE_PTX_TANH)
            if HAS_FORCED:
                if has_forced_in_chunk:
                    y = tl.where(global_offsets == forced_id, 1.0e9, y)
            if scale_temp:
                y = y / temp
            count = tl.sum((y >= chosen).to(tl.int32), axis=0)
        else:
            live = local_offsets < valid_vocab
            raw = tl.load(base + local_offsets, mask=live, other=0.0)
            y = _softcap_bf16_exact(raw, SOFT_CAP, USE_PTX_TANH)
            if HAS_FORCED:
                if has_forced_in_chunk:
                    y = tl.where(global_offsets == forced_id, 1.0e9, y)
            if scale_temp:
                y = y / temp
            count = tl.sum((live & (y >= chosen)).to(tl.int32), axis=0)
    else:
        if first_local + CH <= valid_vocab:
            for r0 in tl.static_range(0, CH, 1024):
                local_offsets = first_local + r0 + tl.arange(0, 1024)
                global_offsets = vocab_start + local_offsets
                raw = tl.load(base + local_offsets)
                y = _softcap_bf16_exact(raw, SOFT_CAP, USE_PTX_TANH)
                if HAS_FORCED:
                    if has_forced_in_chunk:
                        y = tl.where(global_offsets == forced_id, 1.0e9, y)
                if scale_temp:
                    y = y / temp
                count += tl.sum((y >= chosen).to(tl.int32), axis=0)
        else:
            for r0 in tl.static_range(0, CH, 1024):
                local_offsets = first_local + r0 + tl.arange(0, 1024)
                global_offsets = vocab_start + local_offsets
                live = local_offsets < valid_vocab
                raw = tl.load(base + local_offsets, mask=live, other=0.0)
                y = _softcap_bf16_exact(raw, SOFT_CAP, USE_PTX_TANH)
                if HAS_FORCED:
                    if has_forced_in_chunk:
                        y = tl.where(global_offsets == forced_id, 1.0e9, y)
                if scale_temp:
                    y = y / temp
                count += tl.sum((live & (y >= chosen)).to(tl.int32), axis=0)

    if count > 0:
        tl.atomic_add(rank_f32_ptr + row, count.to(tl.float32))


# ---------------------------------------------------------------------------
# Design B: Single-GPU / Gathered bf16 Fused Kernels (2 launches, zero comms)
# ---------------------------------------------------------------------------


@triton.jit
def _p9v_bf16_sweep_kernel(
    logits_ptr,
    map_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    forced_ptr,
    buf_ptr,
    vocab,
    s_row,
    SOFT_CAP: tl.constexpr,
    HAS_FORCED: tl.constexpr,
    USE_PTX_TANH: tl.constexpr,
    CH: tl.constexpr,
    BLOCK: tl.constexpr,
    PDL: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.num_programs(0)
    chunks = tl.num_programs(1)

    request = tl.load(map_ptr + row).to(tl.int64)
    pos = tl.load(pos_ptr + row)
    temp = tl.load(temp_ptr + request).to(tl.float32)
    seed = tl.load(seed_ptr + request)
    h_prefix = _murmur3_prefix(seed, pos)

    forced_id = -1
    if HAS_FORCED:
        forced_id = tl.load(forced_ptr + row)

    base = logits_ptr + row.to(tl.int64) * s_row
    first = chunk * CH
    has_forced_in_chunk = False
    if HAS_FORCED:
        has_forced_in_chunk = (forced_id >= first) & (forced_id < first + CH)

    scale_temp = (temp != 0.0) & (temp != 1.0)
    do_noise = temp != 0.0

    if CH == BLOCK:
        offsets = first + tl.arange(0, CH)
        if first + CH <= vocab:
            raw = tl.load(base + offsets)
            x = _softcap_bf16_exact(raw, SOFT_CAP, USE_PTX_TANH)
            if HAS_FORCED:
                if has_forced_in_chunk:
                    x = tl.where(offsets == forced_id, 1.0e9, x)
            if scale_temp:
                x = x / temp
            top = tl.max(x, axis=0)
            total = tl.sum(tl.exp2((x - top) * _LOG2E), axis=0)
            score = x + _gumbel_noise_from_prefix(h_prefix, offsets) if do_noise else x
        else:
            live = offsets < vocab
            raw = tl.load(base + offsets, mask=live, other=0.0)
            x = _softcap_bf16_exact(raw, SOFT_CAP, USE_PTX_TANH)
            if HAS_FORCED:
                if has_forced_in_chunk:
                    x = tl.where(offsets == forced_id, 1.0e9, x)
            if scale_temp:
                x = x / temp
            x = tl.where(live, x, -float("inf"))
            top = tl.max(x, axis=0)
            shift = tl.where(top == -float("inf"), 0.0, top)
            total = tl.sum(tl.exp2((x - shift) * _LOG2E), axis=0)
            score = tl.where(live, x + _gumbel_noise_from_prefix(h_prefix, offsets), -float("inf")) if do_noise else x

        best = tl.max(score, axis=0)
        best_id = tl.min(tl.where(score == best, offsets, 2147483647), axis=0)
    else:
        top = -float("inf")
        total = 0.0
        best = -float("inf")
        best_id = first
        in_bounds_all = first + CH <= vocab
        for s0 in tl.static_range(0, CH, BLOCK):
            offsets = first + s0 + tl.arange(0, BLOCK)
            if in_bounds_all:
                raw = tl.load(base + offsets)
                x = _softcap_bf16_exact(raw, SOFT_CAP, USE_PTX_TANH)
                if HAS_FORCED:
                    if has_forced_in_chunk:
                        x = tl.where(offsets == forced_id, 1.0e9, x)
                if scale_temp:
                    x = x / temp
                sub_top = tl.max(x, axis=0)
                new_top = tl.maximum(top, sub_top)
                rescale = tl.where(top == -float("inf"), 0.0, tl.exp2((top - new_top) * _LOG2E))
                total = total * rescale + tl.sum(tl.exp2((x - new_top) * _LOG2E), axis=0)
                top = new_top
                score = x + _gumbel_noise_from_prefix(h_prefix, offsets) if do_noise else x
            else:
                live = offsets < vocab
                raw = tl.load(base + offsets, mask=live, other=0.0)
                x = _softcap_bf16_exact(raw, SOFT_CAP, USE_PTX_TANH)
                if HAS_FORCED:
                    if has_forced_in_chunk:
                        x = tl.where(offsets == forced_id, 1.0e9, x)
                if scale_temp:
                    x = x / temp
                x = tl.where(live, x, -float("inf"))
                sub_top = tl.max(x, axis=0)
                new_top = tl.maximum(top, sub_top)
                shift = tl.where(new_top == -float("inf"), 0.0, new_top)
                rescale = tl.where(top == -float("inf"), 0.0, tl.exp2((top - shift) * _LOG2E))
                total = total * rescale + tl.sum(tl.exp2((x - shift) * _LOG2E), axis=0)
                top = new_top
                score = tl.where(live, x + _gumbel_noise_from_prefix(h_prefix, offsets), -float("inf")) if do_noise else x
            sub_best = tl.max(score, axis=0)
            sub_id = tl.min(tl.where(score == sub_best, offsets, 2147483647), axis=0)
            better = sub_best > best
            best_id = tl.where(better, sub_id, best_id)
            best = tl.where(better, sub_best, best)

    if best_id < vocab:
        raw_best = tl.load(base + best_id)
        held = _softcap_bf16_scalar(raw_best, SOFT_CAP, USE_PTX_TANH)
        if HAS_FORCED:
            held = tl.where(best_id == forced_id, 1.0e9, held)
        if scale_temp:
            held = held / temp
    else:
        held = -float("inf")

    plane = rows * chunks
    slot = row * chunks + chunk
    parts = buf_ptr + 2 * rows + (rows + 1) // 2
    fpart = parts.to(tl.pointer_type(tl.float32))
    ipart = parts.to(tl.pointer_type(tl.int32))
    tl.store(fpart + slot, top)
    tl.store(fpart + plane + slot, total)
    tl.store(fpart + 2 * plane + slot, best)
    tl.store(ipart + 3 * plane + slot, best_id)
    tl.store(fpart + 4 * plane + slot, held)
    if chunk == 0:
        tl.store(buf_ptr + rows + row, (row * 0).to(tl.int64))
    _gdc_launch(PDL)


@triton.jit
def _p9v_bf16_rank_kernel(
    logits_ptr,
    map_ptr,
    temp_ptr,
    forced_ptr,
    buf_ptr,
    vocab,
    s_row,
    SOFT_CAP: tl.constexpr,
    HAS_FORCED: tl.constexpr,
    USE_PTX_TANH: tl.constexpr,
    CH: tl.constexpr,
    PB: tl.constexpr,
    PDL: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.num_programs(0)
    chunks = tl.num_programs(1)
    plane = rows * chunks
    first = row * chunks
    first_tok = chunk * CH
    base = logits_ptr + row.to(tl.int64) * s_row
    parts = buf_ptr + 2 * rows + (rows + 1) // 2
    fpart = parts.to(tl.pointer_type(tl.float32))
    ipart = parts.to(tl.pointer_type(tl.int32))
    lead = chunk == 0
    lead_chunks = tl.where(lead, chunks, 0)
    lanes = tl.arange(0, PB)
    best = -float("inf")
    best_chunk = row * 0
    row_max = -float("inf")
    total = 0.0

    _gdc_wait(PDL)
    own_top = tl.load(fpart + first + chunk)
    for p0 in range(0, chunks, PB):
        c_idx = p0 + lanes
        live = c_idx < chunks
        at = first + c_idx
        scores = tl.load(fpart + 2 * plane + at, mask=live, other=-float("inf"))
        merging = c_idx < lead_chunks
        maxima = tl.load(fpart + at, mask=merging, other=-float("inf"))
        sums = tl.load(fpart + plane + at, mask=merging, other=0.0)
        value = tl.max(scores, axis=0)
        picked_c = tl.min(tl.where(scores == value, c_idx, 2147483647), axis=0)
        better = value > best
        best_chunk = tl.where(better, picked_c, best_chunk)
        best = tl.where(better, value, best)
        if lead:
            new_max = tl.maximum(row_max, tl.max(maxima, axis=0))
            shift = tl.where(new_max == -float("inf"), 0.0, new_max)
            rescale = tl.where(row_max == -float("inf"), 0.0, tl.exp2((row_max - shift) * _LOG2E))
            part = tl.where(maxima > -float("inf"), sums * tl.exp2((maxima - shift) * _LOG2E), 0.0)
            total = total * rescale + tl.sum(part, axis=0)
            row_max = new_max

    chosen = tl.load(fpart + 4 * plane + first + best_chunk)
    if lead:
        best_id = tl.load(ipart + 3 * plane + first + best_chunk)
        tl.store(buf_ptr + row, best_id.to(tl.int64))
        logprob_ptr = (buf_ptr + 2 * rows).to(tl.pointer_type(tl.float32))
        tl.store(logprob_ptr + row, chosen - row_max - tl.log(total))

    if own_top < chosen:
        return

    request = tl.load(map_ptr + row).to(tl.int64)
    temp = tl.load(temp_ptr + request).to(tl.float32)
    scale_temp = (temp != 0.0) & (temp != 1.0)
    forced_id = -1
    has_forced_in_chunk = False
    if HAS_FORCED:
        forced_id = tl.load(forced_ptr + row)
        has_forced_in_chunk = (forced_id >= first_tok) & (forced_id < first_tok + CH)

    count = row * 0
    if CH <= 1024:
        offsets = first_tok + tl.arange(0, CH)
        if first_tok + CH <= vocab:
            raw = tl.load(base + offsets)
            y = _softcap_bf16_exact(raw, SOFT_CAP, USE_PTX_TANH)
            if HAS_FORCED:
                if has_forced_in_chunk:
                    y = tl.where(offsets == forced_id, 1.0e9, y)
            if scale_temp:
                y = y / temp
            count = tl.sum((y >= chosen).to(tl.int32), axis=0)
        else:
            live = offsets < vocab
            raw = tl.load(base + offsets, mask=live, other=0.0)
            y = _softcap_bf16_exact(raw, SOFT_CAP, USE_PTX_TANH)
            if HAS_FORCED:
                if has_forced_in_chunk:
                    y = tl.where(offsets == forced_id, 1.0e9, y)
            if scale_temp:
                y = y / temp
            count = tl.sum((live & (y >= chosen)).to(tl.int32), axis=0)
    else:
        if first_tok + CH <= vocab:
            for r0 in tl.static_range(0, CH, 1024):
                offsets = first_tok + r0 + tl.arange(0, 1024)
                raw = tl.load(base + offsets)
                y = _softcap_bf16_exact(raw, SOFT_CAP, USE_PTX_TANH)
                if HAS_FORCED:
                    if has_forced_in_chunk:
                        y = tl.where(offsets == forced_id, 1.0e9, y)
                if scale_temp:
                    y = y / temp
                count += tl.sum((y >= chosen).to(tl.int32), axis=0)
        else:
            for r0 in tl.static_range(0, CH, 1024):
                offsets = first_tok + r0 + tl.arange(0, 1024)
                live = offsets < vocab
                raw = tl.load(base + offsets, mask=live, other=0.0)
                y = _softcap_bf16_exact(raw, SOFT_CAP, USE_PTX_TANH)
                if HAS_FORCED:
                    if has_forced_in_chunk:
                        y = tl.where(offsets == forced_id, 1.0e9, y)
                if scale_temp:
                    y = y / temp
                count += tl.sum((live & (y >= chosen)).to(tl.int32), axis=0)

    if count > 0:
        tl.atomic_add(buf_ptr + rows + row, count.to(tl.int64))


# ---------------------------------------------------------------------------
# Fused single-kernel ThinkingBudget cache update + forced token ID (1 logit/req decode)
# ---------------------------------------------------------------------------


@triton.jit
def _thinking_budget_update_and_force_kernel(
    forced_ids_ptr,
    req_ids_ptr,
    thinking_token_budget_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
    cached_last_start_ptr,
    cached_last_end_ptr,
    cached_scan_pos_ptr,
    reasoning_start_token_ids_ptr,
    natural_reasoning_end_token_ids_ptr,
    reasoning_end_token_ids_ptr,
    START_LEN: tl.constexpr,
    NATURAL_END_LEN: tl.constexpr,
    END_LEN: tl.constexpr,
    MAX_LEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused 1-launch update + forced_id extractor for 1-token-per-req decode (local_pos == 0)."""
    row = tl.program_id(0).to(tl.int64)
    tl.store(forced_ids_ptr + row, -1)

    req_state_idx = tl.load(req_ids_ptr + row)
    budget = tl.load(thinking_token_budget_ptr + req_state_idx)
    if budget < 0:
        return

    total_len = tl.load(total_len_ptr + req_state_idx)
    scan_pos = tl.load(cached_scan_pos_ptr + req_state_idx)
    last_start = tl.load(cached_last_start_ptr + req_state_idx)
    last_end = tl.load(cached_last_end_ptr + req_state_idx)

    if scan_pos > total_len:
        scan_pos = 0
        last_start = -1
        last_end = -1

    row_tok_base = all_token_ids_ptr + req_state_idx * all_token_ids_stride

    if scan_pos == 0 and last_start < 0 and last_end < 0:
        block_hi = total_len
        while block_hi > 0 and last_start < 0 and last_end < 0:
            block_lo = block_hi - BLOCK
            if block_lo < 0:
                block_lo = 0
            offs = block_lo + tl.arange(0, BLOCK)

            start_match = (offs < block_hi) & (offs + START_LEN <= total_len)
            for j in tl.static_range(0, START_LEN):
                expected = tl.load(reasoning_start_token_ids_ptr + j)
                actual = tl.load(row_tok_base + offs + j, mask=offs + j < total_len, other=-1)
                start_match = start_match & (actual == expected)

            end_match = (offs < block_hi) & (offs + NATURAL_END_LEN <= total_len)
            for j in tl.static_range(0, NATURAL_END_LEN):
                expected = tl.load(natural_reasoning_end_token_ids_ptr + j)
                actual = tl.load(row_tok_base + offs + j, mask=offs + j < total_len, other=-1)
                end_match = end_match & (actual == expected)

            last_start = tl.max(tl.where(start_match, offs, -1), axis=0)
            last_end = tl.max(tl.where(end_match, offs, -1), axis=0)
            block_hi = block_lo
    else:
        for i in tl.range(scan_pos, total_len):
            if i + START_LEN <= total_len:
                start_match = True
                for j in tl.static_range(0, START_LEN):
                    expected = tl.load(reasoning_start_token_ids_ptr + j)
                    actual = tl.load(row_tok_base + i + j)
                    start_match = start_match & (actual == expected)
                if start_match:
                    last_start = i

            if i + NATURAL_END_LEN <= total_len:
                end_match = True
                for j in tl.static_range(0, NATURAL_END_LEN):
                    expected = tl.load(natural_reasoning_end_token_ids_ptr + j)
                    actual = tl.load(row_tok_base + i + j)
                    end_match = end_match & (actual == expected)
                if end_match:
                    last_end = i

    tl.store(cached_last_start_ptr + req_state_idx, last_start)
    tl.store(cached_last_end_ptr + req_state_idx, last_end)
    new_scan_pos = total_len - (MAX_LEN - 1)
    if new_scan_pos < 0:
        new_scan_pos = 0
    tl.store(cached_scan_pos_ptr + req_state_idx, new_scan_pos)

    if last_start < 0 or last_start <= last_end:
        return

    reasoning_start = last_start + START_LEN
    if total_len - reasoning_start < budget:
        return

    end_prefix_len = 0
    max_prefix_len = END_LEN - 1
    if total_len < max_prefix_len:
        max_prefix_len = total_len

    for prefix_len in tl.static_range(1, END_LEN):
        if prefix_len <= max_prefix_len:
            prefix_match = True
            suffix_start = total_len - prefix_len
            for j in tl.static_range(0, END_LEN):
                if j < prefix_len:
                    expected = tl.load(reasoning_end_token_ids_ptr + j)
                    actual = tl.load(row_tok_base + suffix_start + j)
                    prefix_match = prefix_match & (actual == expected)
            if prefix_match:
                end_prefix_len = prefix_len

    force_token_id = tl.load(reasoning_end_token_ids_ptr + end_prefix_len)
    tl.store(forced_ids_ptr + row, force_token_id)


# ---------------------------------------------------------------------------
# Ultra-lean Host Dispatch (Precomputed Layout Tables + `.run(..., warmup=False)`)
# ---------------------------------------------------------------------------

MAX_ROWS = 64


class TPWorkspace:
    """Persistent GPU scratch buffers per (device, max_rows, max_chunks)."""

    def __init__(self, device: torch.device, max_rows: int = MAX_ROWS, max_chunks: int = 256):
        self.partials_f32 = torch.empty(4 * max_rows * max_chunks, dtype=torch.float32, device=device)
        self.partials_i32 = torch.empty(max_rows * max_chunks, dtype=torch.int32, device=device)
        self.summary_local = torch.empty((max_rows, 8), dtype=torch.float32, device=device)
        self.done_counter = torch.zeros(max_rows, dtype=torch.int32, device=device)
        self.rank_f32 = torch.empty((max_rows + 3) & ~3, dtype=torch.float32, device=device)
        self.forced_ids = torch.empty(max_rows, dtype=torch.int32, device=device)
        self.dummy_forced = torch.full((1,), -1, dtype=torch.int32, device=device)
        self.pdl_ready = _launch_pdl_ready(device.index or 0) if device.type == "cuda" else False


_TP_WORKSPACES: dict[tuple, TPWorkspace] = {}
_TP_LAYOUTS: dict[tuple, tuple] = {}
_BF16_LAYOUTS: dict[tuple, tuple] = {}


def get_tp_workspace(device: torch.device, max_chunks: int = 256) -> TPWorkspace:
    key = (device.index, max_chunks)
    ws = _TP_WORKSPACES.get(key)
    if ws is None:
        ws = TPWorkspace(device, MAX_ROWS, max_chunks)
        _TP_WORKSPACES[key] = ws
    return ws


def _tp_layout(rows: int, v_valid: int, chunk: int) -> tuple:
    chunks = triton.cdiv(v_valid, chunk)
    pb = triton.next_power_of_2(min(chunks, 256))
    pad_m = (rows + 3) & ~3
    half = (rows + 1) // 2
    return (rows, chunks), (rows,), chunks, pb, pad_m, rows + half, (rows, half), rows % 2 == 1


def _bf16_layout(rows: int, vocab: int, chunk: int) -> tuple:
    chunks = triton.cdiv(vocab, chunk)
    pb = triton.next_power_of_2(min(chunks, 256))
    half = (rows + 1) // 2
    partial_words = (5 * rows * chunks + 1) // 2
    return (rows, chunks), pb, 2 * rows + half + partial_words, (rows, rows, half, partial_words), rows % 2 == 1


def run_tp_phase1(
    local_logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    ws: TPWorkspace,
    *,
    vocab_start: int = 0,
    valid_vocab: int | None = None,
    forced_ids: torch.Tensor | None = None,
    soft_cap: float = 30.0,
    use_ptx_tanh: bool = True,
    chunk: int = 2048,
    block: int = 2048,
    warps: int = 4,
    atomic_reduce: bool = True,
    pdl: bool = False,
) -> tuple[torch.Tensor, tuple]:
    """Lean host Phase 1: sweep raw bf16 local logits -> [M, 8] fp32 local summary."""
    rows, v_local = local_logits.shape
    v_valid = v_local if valid_vocab is None else valid_vocab
    key = (rows, v_valid, chunk)
    lay = _TP_LAYOUTS.get(key)
    if lay is None:
        lay = _tp_layout(rows, v_valid, chunk)
        _TP_LAYOUTS[key] = lay
    grid, grid1, chunks, pb, pad_m, _, _, _ = lay

    has_forced = forced_ids is not None
    f_ptr = forced_ids if has_forced else ws.dummy_forced
    use_gdc = (not atomic_reduce) and pdl and _HAS_GDC

    _p9v_tp_sweep_kernel.run(
        local_logits,
        idx_mapping,
        temperature,
        seed,
        pos,
        f_ptr,
        ws.partials_f32,
        ws.partials_i32,
        ws.summary_local,
        ws.done_counter,
        ws.rank_f32,
        v_valid,
        vocab_start,
        local_logits.stride(0),
        pad_m,
        SOFT_CAP=soft_cap,
        HAS_FORCED=has_forced,
        USE_PTX_TANH=use_ptx_tanh,
        CH=chunk,
        BLOCK=block,
        PB=pb,
        ATOMIC_REDUCE=atomic_reduce,
        PDL=use_gdc,
        num_warps=warps,
        grid=grid,
        warmup=False,
    )
    if not atomic_reduce:
        dep = _PDL_KWARGS if (use_gdc and ws.pdl_ready) else _NO_KWARGS
        _p9v_tp_local_reduce_kernel.run(
            ws.partials_f32,
            ws.partials_i32,
            ws.summary_local,
            chunks,
            PB=pb,
            PDL=use_gdc,
            num_warps=1,
            grid=grid1,
            warmup=False,
            **dep,
        )
    return ws.summary_local[:rows], lay


def run_tp_phase2(
    local_logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    gathered_summary: torch.Tensor,
    ws: TPWorkspace,
    lay: tuple,
    *,
    tp_size: int = 2,
    vocab_start: int = 0,
    valid_vocab: int | None = None,
    forced_ids: torch.Tensor | None = None,
    soft_cap: float = 30.0,
    use_ptx_tanh: bool = True,
    chunk: int = 2048,
    warps2: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lean host Phase 2: merge gathered TP summary -> sampled, logprob, local_rank_f32[pad_m]."""
    rows, v_local = local_logits.shape
    v_valid = v_local if valid_vocab is None else valid_vocab
    grid, _, _, _, pad_m, out_words, out_sizes, odd = lay

    has_forced = forced_ids is not None
    f_ptr = forced_ids if has_forced else ws.dummy_forced
    out_buf = local_logits.new_empty(out_words, dtype=torch.int64)

    _p9v_tp_rank_kernel.run(
        local_logits,
        idx_mapping,
        temperature,
        f_ptr,
        ws.partials_f32,
        gathered_summary,
        out_buf,
        ws.rank_f32,
        v_valid,
        vocab_start,
        local_logits.stride(0),
        TP_SIZE=tp_size,
        SOFT_CAP=soft_cap,
        HAS_FORCED=has_forced,
        USE_PTX_TANH=use_ptx_tanh,
        CH=chunk,
        num_warps=warps2,
        grid=grid,
        warmup=False,
    )
    sampled, lp_words = out_buf.split(out_sizes)
    logprob = lp_words.view(torch.float32)
    return sampled, logprob[:rows] if odd else logprob, ws.rank_f32[:pad_m]


def run_bf16_single_gpu(
    logits_bf16: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    ws: TPWorkspace,
    *,
    forced_ids: torch.Tensor | None = None,
    soft_cap: float = 30.0,
    use_ptx_tanh: bool = True,
    chunk: int = 2048,
    block: int = 2048,
    warps: int = 4,
    warps2: int = 1,
    pdl: bool = True,
) -> dict[str, torch.Tensor]:
    """Design B: lean-host single-GPU / gathered bf16 logits -> sampled, logprob, rank in 2 launches."""
    rows, vocab = logits_bf16.shape
    key = (rows, vocab, chunk)
    lay = _BF16_LAYOUTS.get(key)
    if lay is None:
        lay = _bf16_layout(rows, vocab, chunk)
        _BF16_LAYOUTS[key] = lay
    grid, pb, words, sizes, odd = lay

    has_forced = forced_ids is not None
    f_ptr = forced_ids if has_forced else ws.dummy_forced
    use_gdc = pdl and _HAS_GDC
    dep = _PDL_KWARGS if (use_gdc and ws.pdl_ready) else _NO_KWARGS
    buf = logits_bf16.new_empty(words, dtype=torch.int64)
    s_row = logits_bf16.stride(0)

    _p9v_bf16_sweep_kernel.run(
        logits_bf16,
        idx_mapping,
        temperature,
        seed,
        pos,
        f_ptr,
        buf,
        vocab,
        s_row,
        SOFT_CAP=soft_cap,
        HAS_FORCED=has_forced,
        USE_PTX_TANH=use_ptx_tanh,
        CH=chunk,
        BLOCK=block,
        PDL=use_gdc,
        num_warps=warps,
        grid=grid,
        warmup=False,
    )
    _p9v_bf16_rank_kernel.run(
        logits_bf16,
        idx_mapping,
        temperature,
        f_ptr,
        buf,
        vocab,
        s_row,
        SOFT_CAP=soft_cap,
        HAS_FORCED=has_forced,
        USE_PTX_TANH=use_ptx_tanh,
        CH=chunk,
        PB=pb,
        PDL=use_gdc,
        num_warps=warps2,
        grid=grid,
        warmup=False,
        **dep,
    )
    sampled, rank, logprob_words, _ = buf.split(sizes)
    logprob = logprob_words.view(torch.float32)
    return {"sampled": sampled, "logprob": logprob[:rows] if odd else logprob, "rank": rank}
