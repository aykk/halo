"""TP-shard-local & single-GPU fused vocab softcap + forced token + temp + Gumbel + LSE + max-gated rank.

Verified 0 / 65,536 bf16 softcap diffs vs PyTorch `((logits_bf16 / 30.0).tanh()) * 30.0`, 0 sampled-id/rank diffs,
and <3e-6 log-prob gap. Serves both `halo_vocab_tp_patch` (raw bf16, TP>=1) and `halo_vocab_patch` (processed fp32).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from _common import HAS_GDC, LOG2E, NO_KWARGS, PDL_KWARGS, gdc_launch, gdc_wait, pdl_ready
from triton_noise import gumbel_noise_from_prefix, murmur3_prefix

# Re-exports consumed by p9lm_head.py
_LOG2E = LOG2E
_PDL_KWARGS, _NO_KWARGS = PDL_KWARGS, NO_KWARGS
_murmur3_prefix = murmur3_prefix
_gumbel_noise_from_prefix = gumbel_noise_from_prefix
_INV_30 = tl.constexpr(1.0 / 30.0)
MAX_ROWS = 64


@triton.jit
def _softcap_bf16_exact(raw, SOFT_CAP: tl.constexpr, USE_PTX_TANH: tl.constexpr):
    """Bit-exact match to PyTorch bf16: ((raw / SOFT_CAP).tanh()) * SOFT_CAP -> fp32."""
    x = raw.to(tl.float32)
    if SOFT_CAP > 0.0:
        if SOFT_CAP == 30.0:
            y = (x * _INV_30).to(tl.bfloat16).to(tl.float32)
        else:
            y = (x / SOFT_CAP).to(tl.bfloat16).to(tl.float32)
        if USE_PTX_TANH:
            y = tl.inline_asm_elementwise(
                "tanh.approx.f32 $0, $1;", "=f,f", [y], dtype=tl.float32, is_pure=True, pack=1
            )
        else:
            y = tl.extra.cuda.libdevice.tanh(y)
        x = (y.to(tl.bfloat16).to(tl.float32) * SOFT_CAP).to(tl.bfloat16).to(tl.float32)
    return x


_softcap_bf16_scalar = _softcap_bf16_exact


@triton.jit
def _proc(raw, g_offs, forced_id, has_f, temp, scale_t, SC: tl.constexpr, HF: tl.constexpr, PTX: tl.constexpr, AT: tl.constexpr):  # fmt: skip
    x = _softcap_bf16_exact(raw, SC, PTX)
    if HF:
        if has_f:
            x = tl.where(g_offs == forced_id, 1.0e9, x)
    if AT:
        if scale_t:
            x = x / temp
    return x


@triton.jit
def _sweep_chunk(
    logits_ptr, map_ptr, temp_ptr, seed_ptr, pos_ptr, forced_ptr, valid_vocab, vocab_start, s_row, row, chunk,
    SOFT_CAP: tl.constexpr, HAS_FORCED: tl.constexpr, USE_PTX_TANH: tl.constexpr, APPLY_TEMP: tl.constexpr, CH: tl.constexpr,
):  # fmt: skip
    request = tl.load(map_ptr + row).to(tl.int64)
    pos = tl.load(pos_ptr + row)
    temp = tl.load(temp_ptr + request).to(tl.float32)
    seed = tl.load(seed_ptr + request)
    h_prefix = murmur3_prefix(seed, pos)
    forced_id = -1
    if HAS_FORCED:
        forced_id = tl.load(forced_ptr + row)

    base = logits_ptr + row.to(tl.int64) * s_row
    first_local = chunk * CH
    first_global = vocab_start + first_local
    has_f = False
    if HAS_FORCED:
        has_f = (forced_id >= first_global) & (forced_id < first_global + CH)
    scale_t = (temp != 0.0) & (temp != 1.0)
    do_noise = temp != 0.0
    in_bounds = first_local + CH <= valid_vocab

    local_offs = first_local + tl.arange(0, CH)
    g_offs = vocab_start + local_offs
    if in_bounds:
        raw = tl.load(base + local_offs)
    else:
        raw = tl.load(base + local_offs, mask=local_offs < valid_vocab, other=0.0)
    x = _proc(raw, g_offs, forced_id, has_f, temp, scale_t, SOFT_CAP, HAS_FORCED, USE_PTX_TANH, APPLY_TEMP)
    if not in_bounds:
        x = tl.where(local_offs < valid_vocab, x, -float("inf"))
    top = tl.max(x, axis=0)
    shift = tl.where(top == -float("inf"), 0.0, top)
    total = tl.sum(tl.exp2((x - shift) * LOG2E), axis=0)
    if do_noise:
        score = x + gumbel_noise_from_prefix(h_prefix, g_offs)
        if not in_bounds:
            score = tl.where(local_offs < valid_vocab, score, -float("inf"))
    else:
        score = x
    best = tl.max(score, axis=0)
    best_local = tl.min(tl.where(score == best, local_offs, 2147483647), axis=0)
    best_global = vocab_start + best_local
    if best_local < valid_vocab:
        held = _proc(
            tl.load(base + best_local), best_global, forced_id, True, temp, scale_t,
            SOFT_CAP, HAS_FORCED, USE_PTX_TANH, APPLY_TEMP,
        )  # fmt: skip
    else:
        held = -float("inf")
    return top, total, best, best_global, held


@triton.jit
def _reduce_row_to_summary(
    partials_f32_ptr, partials_i32_ptr, summary_ptr, row, rows, chunks, PB: tl.constexpr, USE_CG: tl.constexpr
):
    plane = rows * chunks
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
        if USE_CG:
            maxima = tl.load(partials_f32_ptr + at, mask=live, other=-float("inf"), cache_modifier=".cg")
            sums = tl.load(partials_f32_ptr + plane + at, mask=live, other=0.0, cache_modifier=".cg")
            scores = tl.load(partials_f32_ptr + 2 * plane + at, mask=live, other=-float("inf"), cache_modifier=".cg")
        else:
            maxima = tl.load(partials_f32_ptr + at, mask=live, other=-float("inf"))
            sums = tl.load(partials_f32_ptr + plane + at, mask=live, other=0.0)
            scores = tl.load(partials_f32_ptr + 2 * plane + at, mask=live, other=-float("inf"))
        new_max = tl.maximum(row_max, tl.max(maxima, axis=0))
        shift_r = tl.where(new_max == -float("inf"), 0.0, new_max)
        rescale_r = tl.where(row_max == -float("inf"), 0.0, tl.exp2((row_max - shift_r) * LOG2E))
        part = tl.where(maxima > -float("inf"), sums * tl.exp2((maxima - shift_r) * LOG2E), 0.0)
        row_sum = row_sum * rescale_r + tl.sum(part, axis=0)
        row_max = new_max
        val = tl.max(scores, axis=0)
        picked_c = tl.min(tl.where(scores == val, c_idx, 2147483647), axis=0)
        better_c = val > row_best
        best_chunk = tl.where(better_c, picked_c, best_chunk)
        row_best = tl.where(better_c, val, row_best)

    if USE_CG:
        win_id = tl.load(partials_i32_ptr + first + best_chunk, cache_modifier=".cg")
        win_held = tl.load(partials_f32_ptr + 3 * plane + first + best_chunk, cache_modifier=".cg")
    else:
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
def _count_rank_chunk(
    logits_ptr, map_ptr, temp_ptr, forced_ptr, valid_vocab, vocab_start, s_row, row, chunk, chosen,
    SOFT_CAP: tl.constexpr, HAS_FORCED: tl.constexpr, USE_PTX_TANH: tl.constexpr, APPLY_TEMP: tl.constexpr,
    CH: tl.constexpr, SUB: tl.constexpr,
):  # fmt: skip
    temp = 1.0
    scale_t = False
    if APPLY_TEMP:
        request = tl.load(map_ptr + row).to(tl.int64)
        temp = tl.load(temp_ptr + request).to(tl.float32)
        scale_t = (temp != 0.0) & (temp != 1.0)
    first_local = chunk * CH
    first_global = vocab_start + first_local
    base = logits_ptr + row.to(tl.int64) * s_row
    forced_id = -1
    has_f = False
    if HAS_FORCED:
        forced_id = tl.load(forced_ptr + row)
        has_f = (forced_id >= first_global) & (forced_id < first_global + CH)

    count = row * 0
    in_bounds = first_local + CH <= valid_vocab
    for r0 in tl.static_range(0, CH, SUB):
        local_offs = first_local + r0 + tl.arange(0, SUB)
        if in_bounds:
            raw = tl.load(base + local_offs)
        else:
            raw = tl.load(base + local_offs, mask=local_offs < valid_vocab, other=0.0)
        y = _proc(
            raw,
            vocab_start + local_offs,
            forced_id,
            has_f,
            temp,
            scale_t,
            SOFT_CAP,
            HAS_FORCED,
            USE_PTX_TANH,
            APPLY_TEMP,
        )
        if in_bounds:
            count += tl.sum((y >= chosen).to(tl.int32), axis=0)
        else:
            count += tl.sum(((local_offs < valid_vocab) & (y >= chosen)).to(tl.int32), axis=0)
    return count


@triton.jit
def _p9v_tp_sweep_kernel(
    logits_ptr, map_ptr, temp_ptr, seed_ptr, pos_ptr, forced_ptr, partials_f32_ptr, partials_i32_ptr,
    summary_ptr, done_ptr, rank_f32_ptr, valid_vocab, vocab_start, s_row, pad_m,
    SOFT_CAP: tl.constexpr, HAS_FORCED: tl.constexpr, USE_PTX_TANH: tl.constexpr, CH: tl.constexpr,
    PB: tl.constexpr, ATOMIC_REDUCE: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.num_programs(0)
    chunks = tl.num_programs(1)
    top, total, best, best_global, held = _sweep_chunk(
        logits_ptr, map_ptr, temp_ptr, seed_ptr, pos_ptr, forced_ptr, valid_vocab, vocab_start, s_row, row, chunk,
        SOFT_CAP, HAS_FORCED, USE_PTX_TANH, True, CH,
    )  # fmt: skip
    plane = rows * chunks
    slot = row * chunks + chunk
    tl.store(partials_f32_ptr + slot, top)
    tl.store(partials_f32_ptr + plane + slot, total)
    tl.store(partials_f32_ptr + 2 * plane + slot, best)
    tl.store(partials_f32_ptr + 3 * plane + slot, held)
    tl.store(partials_i32_ptr + slot, best_global)

    if ATOMIC_REDUCE:
        if tl.atomic_add(done_ptr + row, 1, sem="acq_rel") == chunks - 1:
            tl.store(done_ptr + row, 0)
            _reduce_row_to_summary(partials_f32_ptr, partials_i32_ptr, summary_ptr, row, rows, chunks, PB, True)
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
        gdc_launch(PDL)


@triton.jit
def _p9v_tp_local_reduce_kernel(
    partials_f32_ptr, partials_i32_ptr, summary_ptr, chunks, PB: tl.constexpr, PDL: tl.constexpr
):
    gdc_wait(PDL)
    _reduce_row_to_summary(
        partials_f32_ptr, partials_i32_ptr, summary_ptr, tl.program_id(0), tl.num_programs(0), chunks, PB, False
    )


@triton.jit
def _p9v_tp_rank_kernel(
    logits_ptr, map_ptr, temp_ptr, forced_ptr, partials_f32_ptr, gathered_summary_ptr, out_buf_ptr, rank_f32_ptr,
    valid_vocab, vocab_start, s_row, TP_SIZE: tl.constexpr, SOFT_CAP: tl.constexpr, HAS_FORCED: tl.constexpr,
    USE_PTX_TANH: tl.constexpr, CH: tl.constexpr, SUB: tl.constexpr,
):  # fmt: skip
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
        tl.store(out_buf_ptr + row, tl.load(win_base + 3).to(tl.int64))
        g_max = tl.load(gathered_summary_ptr + row * 8)
        for r in tl.static_range(1, TP_SIZE):
            g_max = tl.maximum(g_max, tl.load(gathered_summary_ptr + (r * rows + row) * 8))
        shift = tl.where(g_max == -float("inf"), 0.0, g_max)
        g_sum = 0.0
        for r in tl.static_range(0, TP_SIZE):
            rm = tl.load(gathered_summary_ptr + (r * rows + row) * 8)
            rs = tl.load(gathered_summary_ptr + (r * rows + row) * 8 + 1)
            g_sum += tl.where(rm > -float("inf"), rs * tl.exp2((rm - shift) * LOG2E), 0.0)
        tl.store((out_buf_ptr + rows).to(tl.pointer_type(tl.float32)) + row, chosen - g_max - tl.log(g_sum))

    if tl.load(partials_f32_ptr + row * chunks + chunk) < chosen:
        return
    count = _count_rank_chunk(
        logits_ptr, map_ptr, temp_ptr, forced_ptr, valid_vocab, vocab_start, s_row, row, chunk, chosen,
        SOFT_CAP, HAS_FORCED, USE_PTX_TANH, True, CH, SUB,
    )  # fmt: skip
    if count > 0:
        tl.atomic_add(rank_f32_ptr + row, count.to(tl.float32))


@triton.jit
def _p9v_bf16_sweep_kernel(
    logits_ptr, map_ptr, temp_ptr, seed_ptr, pos_ptr, forced_ptr, buf_ptr, vocab, s_row,
    SOFT_CAP: tl.constexpr, HAS_FORCED: tl.constexpr, USE_PTX_TANH: tl.constexpr, APPLY_TEMP: tl.constexpr,
    CH: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.num_programs(0)
    chunks = tl.num_programs(1)
    top, total, best, best_id, held = _sweep_chunk(
        logits_ptr, map_ptr, temp_ptr, seed_ptr, pos_ptr, forced_ptr, vocab, 0, s_row, row, chunk,
        SOFT_CAP, HAS_FORCED, USE_PTX_TANH, APPLY_TEMP, CH,
    )  # fmt: skip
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
    gdc_launch(PDL)


@triton.jit
def _p9v_bf16_rank_kernel(
    logits_ptr, map_ptr, temp_ptr, forced_ptr, buf_ptr, vocab, s_row,
    SOFT_CAP: tl.constexpr, HAS_FORCED: tl.constexpr, USE_PTX_TANH: tl.constexpr, APPLY_TEMP: tl.constexpr,
    CH: tl.constexpr, SUB: tl.constexpr, PB: tl.constexpr, PDL: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.num_programs(0)
    chunks = tl.num_programs(1)
    plane = rows * chunks
    first = row * chunks
    lead = chunk == 0
    parts = buf_ptr + 2 * rows + (rows + 1) // 2
    fpart = parts.to(tl.pointer_type(tl.float32))
    ipart = parts.to(tl.pointer_type(tl.int32))
    lead_chunks = tl.where(lead, chunks, 0)
    lanes = tl.arange(0, PB)
    best = -float("inf")
    best_chunk = row * 0
    row_max = -float("inf")
    total = 0.0

    gdc_wait(PDL)
    own_top = tl.load(fpart + first + chunk)
    for p0 in range(0, chunks, PB):
        c_idx = p0 + lanes
        at = first + c_idx
        scores = tl.load(fpart + 2 * plane + at, mask=c_idx < chunks, other=-float("inf"))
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
            rescale = tl.where(row_max == -float("inf"), 0.0, tl.exp2((row_max - shift) * LOG2E))
            part = tl.where(maxima > -float("inf"), sums * tl.exp2((maxima - shift) * LOG2E), 0.0)
            total = total * rescale + tl.sum(part, axis=0)
            row_max = new_max

    chosen = tl.load(fpart + 4 * plane + first + best_chunk)
    if lead:
        tl.store(buf_ptr + row, tl.load(ipart + 3 * plane + first + best_chunk).to(tl.int64))
        tl.store((buf_ptr + 2 * rows).to(tl.pointer_type(tl.float32)) + row, chosen - row_max - tl.log(total))
    if own_top < chosen:
        return
    count = _count_rank_chunk(
        logits_ptr, map_ptr, temp_ptr, forced_ptr, vocab, 0, s_row, row, chunk, chosen,
        SOFT_CAP, HAS_FORCED, USE_PTX_TANH, APPLY_TEMP, CH, SUB,
    )  # fmt: skip
    if count > 0:
        tl.atomic_add(buf_ptr + rows + row, count.to(tl.int64))


@triton.jit
def _thinking_budget_update_and_force_kernel(
    forced_ids_ptr, req_ids_ptr, thinking_token_budget_ptr, all_token_ids_ptr, all_token_ids_stride, total_len_ptr,
    cached_last_start_ptr, cached_last_end_ptr, cached_scan_pos_ptr, reasoning_start_token_ids_ptr,
    natural_reasoning_end_token_ids_ptr, reasoning_end_token_ids_ptr,
    START_LEN: tl.constexpr, NATURAL_END_LEN: tl.constexpr, END_LEN: tl.constexpr, MAX_LEN: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """Fused 1-launch update + forced_id extractor for 1-token-per-req decode (local_pos == 0)."""
    row = tl.program_id(0).to(tl.int64)
    tl.store(forced_ids_ptr + row, -1)
    req_idx = tl.load(req_ids_ptr + row)
    budget = tl.load(thinking_token_budget_ptr + req_idx)
    if budget < 0:
        return

    total_len = tl.load(total_len_ptr + req_idx)
    scan_pos = tl.load(cached_scan_pos_ptr + req_idx)
    last_start = tl.load(cached_last_start_ptr + req_idx)
    last_end = tl.load(cached_last_end_ptr + req_idx)
    if scan_pos > total_len:
        scan_pos = 0
        last_start = -1
        last_end = -1

    row_tok_base = all_token_ids_ptr + req_idx * all_token_ids_stride
    if scan_pos == 0 and last_start < 0 and last_end < 0:
        block_hi = total_len
        while block_hi > 0 and last_start < 0 and last_end < 0:
            block_lo = block_hi - BLOCK
            if block_lo < 0:
                block_lo = 0
            offs = block_lo + tl.arange(0, BLOCK)
            start_m = (offs < block_hi) & (offs + START_LEN <= total_len)
            for j in tl.static_range(0, START_LEN):
                actual = tl.load(row_tok_base + offs + j, mask=offs + j < total_len, other=-1)
                start_m = start_m & (actual == tl.load(reasoning_start_token_ids_ptr + j))
            end_m = (offs < block_hi) & (offs + NATURAL_END_LEN <= total_len)
            for j in tl.static_range(0, NATURAL_END_LEN):
                actual = tl.load(row_tok_base + offs + j, mask=offs + j < total_len, other=-1)
                end_m = end_m & (actual == tl.load(natural_reasoning_end_token_ids_ptr + j))
            last_start = tl.max(tl.where(start_m, offs, -1), axis=0)
            last_end = tl.max(tl.where(end_m, offs, -1), axis=0)
            block_hi = block_lo
    else:
        for i in tl.range(scan_pos, total_len):
            if i + START_LEN <= total_len:
                start_m = True
                for j in tl.static_range(0, START_LEN):
                    start_m = start_m & (tl.load(row_tok_base + i + j) == tl.load(reasoning_start_token_ids_ptr + j))
                if start_m:
                    last_start = i
            if i + NATURAL_END_LEN <= total_len:
                end_m = True
                for j in tl.static_range(0, NATURAL_END_LEN):
                    end_m = end_m & (tl.load(row_tok_base + i + j) == tl.load(natural_reasoning_end_token_ids_ptr + j))
                if end_m:
                    last_end = i

    tl.store(cached_last_start_ptr + req_idx, last_start)
    tl.store(cached_last_end_ptr + req_idx, last_end)
    new_scan_pos = total_len - (MAX_LEN - 1)
    if new_scan_pos < 0:
        new_scan_pos = 0
    tl.store(cached_scan_pos_ptr + req_idx, new_scan_pos)
    if last_start < 0 or last_start <= last_end or total_len - (last_start + START_LEN) < budget:
        return

    end_prefix_len = 0
    max_prefix = END_LEN - 1
    if total_len < max_prefix:
        max_prefix = total_len
    for prefix_len in tl.static_range(1, END_LEN):
        if prefix_len <= max_prefix:
            pm = True
            for j in tl.static_range(0, END_LEN):
                if j < prefix_len:
                    pm = pm & (
                        tl.load(row_tok_base + total_len - prefix_len + j) == tl.load(reasoning_end_token_ids_ptr + j)
                    )
            if pm:
                end_prefix_len = prefix_len
    tl.store(forced_ids_ptr + row, tl.load(reasoning_end_token_ids_ptr + end_prefix_len))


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
        self.pdl_ready = pdl_ready(device.index or 0) if device.type == "cuda" else False


_TP_WORKSPACES: dict[tuple, TPWorkspace] = {}
_TP_LAYOUTS: dict[tuple, tuple] = {}
_BF16_LAYOUTS: dict[tuple, tuple] = {}


def get_tp_workspace(device: torch.device, max_chunks: int = 256) -> TPWorkspace:
    key = (device.index, max_chunks)
    if (ws := _TP_WORKSPACES.get(key)) is None:
        ws = _TP_WORKSPACES[key] = TPWorkspace(device, MAX_ROWS, max_chunks)
    return ws


def _tp_layout(rows: int, v_valid: int, chunk: int) -> tuple:
    chunks = triton.cdiv(v_valid, chunk)
    pb = triton.next_power_of_2(min(chunks, 256))
    pad_m, half = (rows + 3) & ~3, (rows + 1) // 2
    return (rows, chunks), (rows,), chunks, pb, pad_m, rows + half, (rows, half), rows % 2 == 1


def _bf16_layout(rows: int, vocab: int, chunk: int) -> tuple:
    chunks = triton.cdiv(vocab, chunk)
    pb, half = triton.next_power_of_2(min(chunks, 256)), (rows + 1) // 2
    pw = (5 * rows * chunks + 1) // 2
    return (rows, chunks), pb, 2 * rows + half + pw, (rows, rows, half, pw), rows % 2 == 1


def run_tp_phase1(
    local_logits: torch.Tensor, idx_mapping: torch.Tensor, temperature: torch.Tensor, seed: torch.Tensor,
    pos: torch.Tensor, ws: TPWorkspace, *, vocab_start: int = 0, valid_vocab: int | None = None,
    forced_ids: torch.Tensor | None = None, soft_cap: float = 30.0, use_ptx_tanh: bool = True,
    chunk: int = 2048, block: int = 2048, warps: int = 4, atomic_reduce: bool = True, pdl: bool = False,
) -> tuple[torch.Tensor, tuple]:  # fmt: skip
    del block  # CH == BLOCK == chunk
    rows, v_valid = local_logits.shape[0], local_logits.shape[1] if valid_vocab is None else valid_vocab
    key = (rows, v_valid, chunk)
    if (lay := _TP_LAYOUTS.get(key)) is None:
        lay = _TP_LAYOUTS[key] = _tp_layout(rows, v_valid, chunk)
    grid, grid1, chunks, pb, pad_m, _, _, _ = lay
    has_forced, use_gdc = forced_ids is not None, (not atomic_reduce) and pdl and HAS_GDC
    _p9v_tp_sweep_kernel.run(
        local_logits, idx_mapping, temperature, seed, pos, forced_ids if has_forced else ws.dummy_forced,
        ws.partials_f32, ws.partials_i32, ws.summary_local, ws.done_counter, ws.rank_f32,
        v_valid, vocab_start, local_logits.stride(0), pad_m,
        SOFT_CAP=soft_cap, HAS_FORCED=has_forced, USE_PTX_TANH=use_ptx_tanh,
        CH=chunk, PB=pb, ATOMIC_REDUCE=atomic_reduce, PDL=use_gdc, num_warps=warps, grid=grid, warmup=False,
    )  # fmt: skip
    if not atomic_reduce:
        dep = PDL_KWARGS if (use_gdc and ws.pdl_ready) else NO_KWARGS
        _p9v_tp_local_reduce_kernel.run(
            ws.partials_f32, ws.partials_i32, ws.summary_local, chunks,
            PB=pb, PDL=use_gdc, num_warps=1, grid=grid1, warmup=False, **dep,
        )  # fmt: skip
    return ws.summary_local[:rows], lay


def run_tp_phase2(
    local_logits: torch.Tensor, idx_mapping: torch.Tensor, temperature: torch.Tensor, gathered_summary: torch.Tensor,
    ws: TPWorkspace, lay: tuple, *, tp_size: int = 2, vocab_start: int = 0, valid_vocab: int | None = None,
    forced_ids: torch.Tensor | None = None, soft_cap: float = 30.0, use_ptx_tanh: bool = True,
    chunk: int = 2048, warps2: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    rows, v_valid = local_logits.shape[0], local_logits.shape[1] if valid_vocab is None else valid_vocab
    grid, _, _, _, pad_m, out_words, out_sizes, odd = lay
    has_forced = forced_ids is not None
    out_buf = local_logits.new_empty(out_words, dtype=torch.int64)
    _p9v_tp_rank_kernel.run(
        local_logits, idx_mapping, temperature, forced_ids if has_forced else ws.dummy_forced,
        ws.partials_f32, gathered_summary, out_buf, ws.rank_f32, v_valid, vocab_start, local_logits.stride(0),
        TP_SIZE=tp_size, SOFT_CAP=soft_cap, HAS_FORCED=has_forced, USE_PTX_TANH=use_ptx_tanh,
        CH=chunk, SUB=min(chunk, 1024), num_warps=warps2, grid=grid, warmup=False,
    )  # fmt: skip
    sampled, lp_words = out_buf.split(out_sizes)
    logprob = lp_words.view(torch.float32)
    return sampled, logprob[:rows] if odd else logprob, ws.rank_f32[:pad_m]


def run_bf16_single_gpu(
    logits: torch.Tensor, idx_mapping: torch.Tensor, temperature: torch.Tensor, seed: torch.Tensor,
    pos: torch.Tensor, ws: TPWorkspace, *, forced_ids: torch.Tensor | None = None, soft_cap: float = 30.0,
    use_ptx_tanh: bool = True, apply_temp: bool = True, chunk: int = 2048, block: int = 2048,
    warps: int = 4, warps2: int = 1, pdl: bool = True,
) -> dict[str, torch.Tensor]:  # fmt: skip
    del block  # CH == BLOCK == chunk
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    if idx_mapping.stride(0) != 1 or temperature.stride(0) != 1 or seed.stride(0) != 1 or pos.stride(0) != 1:
        idx_mapping, temperature, seed, pos = (t.contiguous() for t in (idx_mapping, temperature, seed, pos))
    rows, vocab = logits.shape
    key = (rows, vocab, chunk)
    if (lay := _BF16_LAYOUTS.get(key)) is None:
        lay = _BF16_LAYOUTS[key] = _bf16_layout(rows, vocab, chunk)
    grid, pb, words, sizes, odd = lay
    has_forced, f_ptr = forced_ids is not None, forced_ids if forced_ids is not None else ws.dummy_forced
    use_gdc = pdl and HAS_GDC
    dep = PDL_KWARGS if (use_gdc and ws.pdl_ready) else NO_KWARGS
    buf = logits.new_empty(words, dtype=torch.int64)
    s_row = logits.stride(0)
    _p9v_bf16_sweep_kernel.run(
        logits, idx_mapping, temperature, seed, pos, f_ptr, buf, vocab, s_row,
        SOFT_CAP=soft_cap, HAS_FORCED=has_forced, USE_PTX_TANH=use_ptx_tanh, APPLY_TEMP=apply_temp,
        CH=chunk, PDL=use_gdc, num_warps=warps, grid=grid, warmup=False,
    )  # fmt: skip
    _p9v_bf16_rank_kernel.run(
        logits, idx_mapping, temperature, f_ptr, buf, vocab, s_row,
        SOFT_CAP=soft_cap, HAS_FORCED=has_forced, USE_PTX_TANH=use_ptx_tanh, APPLY_TEMP=apply_temp,
        CH=chunk, SUB=min(chunk, 1024), PB=pb, PDL=use_gdc, num_warps=warps2, grid=grid, warmup=False, **dep,
    )  # fmt: skip
    sampled, rank, logprob_words, _ = buf.split(sizes)
    logprob = logprob_words.view(torch.float32)
    return {"sampled": sampled, "logprob": logprob[:rows] if odd else logprob, "rank": rank}
