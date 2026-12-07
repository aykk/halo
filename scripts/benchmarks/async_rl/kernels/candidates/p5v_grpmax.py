"""vocab_pass in two launches: high-occupancy chunk sweep, then a grouped 1-wave max-gated rank overlapped via PDL.

launch 1, grid (rows, chunks), plain stream order (never launch_pdl): calls griddepcontrol.launch_dependents at entry
so launch 2 may begin scheduling as launch 1 drains. each program reads one chunk of CH logits in sub-blocks of BLOCK
(unmasked when a sub-block lies inside vocab) and writes five 32-bit partials: chunk max, chunk sum of exp(x - max) via
exp2((x - shift) * log2(e)), best gumbel score (plain logit when temperature == 0), lowest token id holding that best
score, and that token's logit read back from L1. program (row, 0) also zeroes the row's int64 rank word.

launch 2, grid (rows, min(G, chunks)), launched with launch_pdl=True on sm_90+: computes its assigned chunk range
[c_lo, c_hi) and addresses before calling griddepcontrol.wait, then loads its row's partials once across the group
(G times per row instead of chunks times). every program reduces the winning (best_id, chosen) in chunk order with
lowest-id tie-breaking and tracks grp_max = max_{c in [c_lo, c_hi)} chunk_max[c]. program (row, 0) also merges the row's
split log-sum-exp in chunk order and stores sampled and logprob = chosen - row_max - log(total). if grp_max < chosen,
the program exits immediately with zero logit reads and zero atomics; otherwise it loops over c in [c_lo, c_hi),
rescans only chunks with chunk_max[c] >= chosen (unmasked when full-chunk) at warps2=4, accumulates a local rank count,
and issues at most one int64 atomic_add to the row's rank word.

buffer layout, int64 words: [0, m) sampled; [m, 2m) rank; [2m, 2m + h) logprob as fp32 pairs, h = ceil(m / 2); then
five 32-bit planes of m * chunks words each: chunk max, chunk sum, chunk best score (fp32), chunk best token id (int32),
and held logit of that token (fp32).
"""

import functools
import os

import torch
import triton
import triton.language as tl
from triton_noise import gumbel_noise

TARGET = "vocab_pass"
NAME = "p5v-grpmax"
BUILDS_ON = [
    "vLLM v0.32.0 gumbel noise (vllm/v1/worker/gpu/sample/gumbel.py), through triton_noise.py",
    "vLLM v0.32.0 gumbel_sample (sample/gumbel.py): block-local noised argmax with the first index, then the first "
    "maximal block",
    "vLLM v0.32.0 _topk_log_softmax_kernel and _ranks_kernel (sample/logprob.py): logit - max - log(sum exp(logit - "
    "max)), rank = count(logits >= logit of the sampled token)",
    "split-softmax partials (max, sum-exp) merged by rescaling: Milakov and Gimelshein, 'Online normalizer calculation "
    "for softmax' (arXiv:1805.02867)",
    "s4_hostlean (this swarm, pass 1): single int64 allocation addressed from the grid, prepare() layout tables",
    "s7_redundant / s9_maxgate (this swarm, pass 1-2): 5-plane partials with held logit, exp2 chunk sum, chunk-max gate",
    "s5_swapscan_pdl (this swarm, pass 2) and Triton triton.language.extra.cuda gdc_wait / gdc_launch_dependents with "
    "launch_pdl (CUDA programmatic dependent launch, PTX griddepcontrol)",
]

# chunk: vocab entries per launch-1 CTA (and per launch-2 chunk unit); block: sub-block loaded per step in launch 1;
# g_lo / g_hi: launch-2 groups per row for M <= 16 and M > 16; warps / warps2: num_warps of launch 1 / launch 2;
# pb: partials read per step in launch 2; pdl: overlap launch 2 onto launch 1's draining tail via Hopper PDL.
CONFIGS: list[dict] = [
    {"chunk": 4096, "block": 4096, "g_lo": 16, "g_hi": 8, "warps": 8, "warps2": 4, "pb": 64, "pdl": True},
    {"chunk": 4096, "block": 4096, "g_lo": 16, "g_hi": 16, "warps": 8, "warps2": 4, "pb": 64, "pdl": True},
    {"chunk": 4096, "block": 2048, "g_lo": 16, "g_hi": 8, "warps": 8, "warps2": 4, "pb": 64, "pdl": True},
    {"chunk": 2048, "block": 2048, "g_lo": 16, "g_hi": 8, "warps": 8, "warps2": 4, "pb": 128, "pdl": True},
    {"chunk": 2048, "block": 2048, "g_lo": 16, "g_hi": 8, "warps": 4, "warps2": 4, "pb": 128, "pdl": True},
    {"chunk": 4096, "block": 4096, "g_lo": 16, "g_hi": 8, "warps": 8, "warps2": 4, "pb": 64, "pdl": False},
]

MAX_ROWS = 64
G_SPLIT_M = 16

_P5V_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
_P5V_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")
_PDL_KWARGS = {"launch_pdl": True}
_NO_KWARGS: dict = {}


@functools.lru_cache(maxsize=None)
def _launch_pdl_ready(device_index: int) -> bool:
    """True when Triton accepts launch_pdl and the CUDA device supports sm_90 grid dependency control."""
    if _P5V_INTERPRETED.value or not _P5V_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _p5v_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _P5V_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _p5v_wait(PDL: tl.constexpr):
    if PDL:
        if not _P5V_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _p5v_sweep(logits_ptr, map_ptr, temp_ptr, seed_ptr, pos_ptr, buf_ptr, vocab, s_row,
               CH: tl.constexpr, BLOCK: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    _p5v_launch_dependents(PDL)
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.num_programs(0)
    chunks = tl.num_programs(1)
    first = chunk * CH
    base = logits_ptr + row.to(tl.int64) * s_row
    if BLOCK == CH:
        offsets = first + tl.arange(0, CH)
        if first + CH <= vocab:
            x = tl.load(base + offsets)
        else:
            x = tl.load(base + offsets, mask=offsets < vocab, other=-float("inf"))
        request = tl.load(map_ptr + row).to(tl.int64)
        pos = tl.load(pos_ptr + row)
        temp = tl.load(temp_ptr + request)
        seed = tl.load(seed_ptr + request)
        top = tl.max(x, axis=0)
        shift = tl.where(top == -float("inf"), 0.0, top)
        total = tl.sum(tl.exp2((x - shift) * 1.4426950408889634), axis=0)
        if temp != 0.0:
            score = x + gumbel_noise(seed, pos, offsets)
        else:
            score = x
        best = tl.max(score, axis=0)
        best_id = tl.min(tl.where(score == best, offsets, 2147483647), axis=0)
    else:
        request = tl.load(map_ptr + row).to(tl.int64)
        pos = tl.load(pos_ptr + row)
        temp = tl.load(temp_ptr + request)
        seed = tl.load(seed_ptr + request)
        run_max = -float("inf")
        run_sum = 0.0
        best = -float("inf")
        best_id = first
        for start in tl.static_range(0, CH, BLOCK):
            blk_first = first + start
            offsets = blk_first + tl.arange(0, BLOCK)
            if blk_first + BLOCK <= vocab:
                x = tl.load(base + offsets)
            else:
                x = tl.load(base + offsets, mask=offsets < vocab, other=-float("inf"))
            b_top = tl.max(x, axis=0)
            if start == 0:
                run_max = b_top
                shift = tl.where(run_max == -float("inf"), 0.0, run_max)
                run_sum = tl.sum(tl.exp2((x - shift) * 1.4426950408889634), axis=0)
            else:
                new_max = tl.maximum(run_max, b_top)
                shift = tl.where(new_max == -float("inf"), 0.0, new_max)
                rescale = tl.where(run_max == -float("inf"), 0.0, tl.exp(run_max - shift))
                run_sum = run_sum * rescale + tl.sum(tl.exp2((x - shift) * 1.4426950408889634), axis=0)
                run_max = new_max
            if temp != 0.0:
                score = x + gumbel_noise(seed, pos, offsets)
            else:
                score = x
            b_best = tl.max(score, axis=0)
            b_id = tl.min(tl.where(score == b_best, offsets, 2147483647), axis=0)
            if start == 0:
                best = b_best
                best_id = b_id
            else:
                better = b_best > best
                best_id = tl.where(better, b_id, best_id)
                best = tl.where(better, b_best, best)
        top = run_max
        total = run_sum
    held = tl.load(base + best_id)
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


@triton.jit
def _p5v_grp_rank(logits_ptr, buf_ptr, vocab, s_row, CH: tl.constexpr, PB: tl.constexpr, PDL: tl.constexpr):
    row = tl.program_id(0)
    grp = tl.program_id(1)
    rows = tl.num_programs(0)
    g_eff = tl.num_programs(1)
    chunks = (vocab + CH - 1) // CH
    c_lo = (grp * chunks) // g_eff
    c_hi = ((grp + 1) * chunks) // g_eff
    plane = rows * chunks
    first = row * chunks
    parts = buf_ptr + 2 * rows + (rows + 1) // 2
    fpart = parts.to(tl.pointer_type(tl.float32))
    ipart = parts.to(tl.pointer_type(tl.int32))
    base = logits_ptr + row.to(tl.int64) * s_row
    lead = grp == 0
    lead_chunks = tl.where(lead, chunks, 0)
    lanes = tl.arange(0, PB)
    best = -float("inf")
    best_id = row * 0
    chosen = -float("inf")
    grp_max = -float("inf")
    row_max = -float("inf")
    total = 0.0
    _p5v_wait(PDL)
    for p0 in range(0, chunks, PB):
        c_idx = p0 + lanes
        live = c_idx < chunks
        at = first + c_idx
        maxima = tl.load(fpart + at, mask=live, other=-float("inf"))
        scores = tl.load(fpart + 2 * plane + at, mask=live, other=-float("inf"))
        ids = tl.load(ipart + 3 * plane + at, mask=live, other=2147483647)
        helds = tl.load(fpart + 4 * plane + at, mask=live, other=-float("inf"))
        sums = tl.load(fpart + plane + at, mask=c_idx < lead_chunks, other=0.0)
        in_grp = (c_idx >= c_lo) & (c_idx < c_hi)
        grp_max = tl.maximum(grp_max, tl.max(tl.where(in_grp, maxima, -float("inf")), axis=0))
        value = tl.max(scores, axis=0)
        picked = tl.min(tl.where(scores == value, ids, 2147483647), axis=0)
        logit = tl.max(tl.where(ids == picked, helds, -float("inf")), axis=0)
        better = value > best
        best_id = tl.where(better, picked, best_id)
        chosen = tl.where(better, logit, chosen)
        best = tl.where(better, value, best)
        if lead:
            new_max = tl.maximum(row_max, tl.max(maxima, axis=0))
            shift = tl.where(new_max == -float("inf"), 0.0, new_max)
            rescale = tl.where(row_max == -float("inf"), 0.0, tl.exp(row_max - shift))
            part = tl.where(maxima > -float("inf"), sums * tl.exp(maxima - shift), 0.0)
            total = total * rescale + tl.sum(part, axis=0)
            row_max = new_max
    if lead:
        tl.store(buf_ptr + row, best_id.to(tl.int64))
        logprob_ptr = (buf_ptr + 2 * rows).to(tl.pointer_type(tl.float32))
        tl.store(logprob_ptr + row, chosen - row_max - tl.log(total))
    if grp_max >= chosen:
        c_offs = tl.arange(0, CH)
        rank_acc = row * 0
        for c in range(c_lo, c_hi):
            c_max = tl.load(fpart + first + c)
            if c_max >= chosen:
                c_first = c * CH
                if c_first + CH <= vocab:
                    y = tl.load(base + c_first + c_offs)
                else:
                    offs = c_first + c_offs
                    y = tl.load(base + offs, mask=offs < vocab, other=-float("inf"))
                rank_acc += tl.sum((y >= chosen).to(tl.int32), axis=0)
        if rank_acc > 0:
            tl.atomic_add(buf_ptr + rows + row, rank_acc.to(tl.int64))


def _layout(rows: int, vocab: int, chunk: int, g_lo: int, g_hi: int) -> tuple:
    """Launch grids, int64 buffer words, output split sizes, and odd-row flag derived from shapes only."""
    chunks = triton.cdiv(vocab, chunk)
    g_eff = min(g_lo if rows <= G_SPLIT_M else g_hi, chunks)
    half = (rows + 1) // 2
    partial_words = (5 * rows * chunks + 1) // 2
    return (
        (rows, chunks),
        (rows, g_eff),
        2 * rows + half + partial_words,
        (rows, rows, half, partial_words),
        rows % 2 == 1,
    )


def prepare(view: dict) -> dict:
    vocab = view["vocab"]
    keys = {(cfg["chunk"], cfg["g_lo"], cfg["g_hi"]) for cfg in CONFIGS}
    return {
        k: {(rows, vocab): _layout(rows, vocab, k[0], k[1], k[2]) for rows in range(1, MAX_ROWS + 1)} for k in keys
    }


def run(inputs: dict, state, chunk: int = 4096, block: int = 4096, g_lo: int = 16, g_hi: int = 8, warps: int = 8,
        warps2: int = 4, pb: int = 64, pdl: bool = True) -> dict:  # fmt: skip
    logits = inputs["logits"]
    rows, vocab = logits.shape
    try:
        grid1, grid2, words, sizes, odd = state[(chunk, g_lo, g_hi)][rows, vocab]
    except (TypeError, KeyError):
        grid1, grid2, words, sizes, odd = _layout(rows, vocab, chunk, g_lo, g_hi)
    mapping, temperature, seed, pos = inputs["idx_mapping"], inputs["temperature"], inputs["seed"], inputs["pos"]
    s_row, s_col = logits.stride()
    if s_col != 1:
        logits = logits.contiguous()
        s_row = vocab
    if mapping.stride(0) != 1 or temperature.stride(0) != 1 or seed.stride(0) != 1 or pos.stride(0) != 1:
        mapping, temperature, seed, pos = (t.contiguous() for t in (mapping, temperature, seed, pos))
    use_gdc = bool(pdl) and _P5V_HAS_GDC
    dep = _PDL_KWARGS if (use_gdc and logits.is_cuda and _launch_pdl_ready(logits.device.index or 0)) else _NO_KWARGS
    buf = logits.new_empty(words, dtype=torch.int64)
    _p5v_sweep.run(
        logits, mapping, temperature, seed, pos, buf, vocab, s_row,
        CH=chunk, BLOCK=block, PDL=use_gdc, num_warps=warps, grid=grid1, warmup=False,
    )  # fmt: skip
    _p5v_grp_rank.run(
        logits, buf, vocab, s_row,
        CH=chunk, PB=pb, PDL=use_gdc, num_warps=warps2, grid=grid2, warmup=False, **dep,
    )  # fmt: skip
    sampled, rank, logprob_words, _ = buf.split(sizes)
    logprob = logprob_words.view(torch.float32)
    return {"sampled": sampled, "logprob": logprob[:rows] if odd else logprob, "rank": rank}
