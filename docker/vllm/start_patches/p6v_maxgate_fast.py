"""vocab_pass in two launches: lean chunk sweep with optional end-of-sweep PDL, then 1-warp scores-only max-gated rank.

launch 1, grid (rows, chunks), plain stream order (never launch_pdl): each program loads one chunk of CH logits once
(unmasked unless the chunk crosses vocab) and stores five 32-bit partials: chunk max, chunk sum of exp(x - max) via
exp2((x - shift) * log2(e)), best gumbel score (plain logit when temperature == 0), lowest token id holding that best
score, and that token's logit read back from L1. program (row, 0) zeroes the row's int64 rank word. when PDL=True on
sm_90+, griddepcontrol.launch_dependents is called at the very end after all stores so launch 2 never steals SM slots
while launch 1 is active.

launch 2, same grid, 1 warp per CTA (optional launch_pdl=True on sm_90+): computes grid/pointer offsets before calling
griddepcontrol.wait, then loads only the row's chunk best scores (cutting L2 partial reads by 67% vs reading scores,
ids and held logits across every CTA). because chunk c owns token ids [c * CH, (c + 1) * CH), the lowest token id
holding the row's winning score is guaranteed to reside in the lowest chunk index best_chunk holding that score. every
CTA reduces only (best, best_chunk) in chunk order (strict > across steps, min chunk index within a step) and reads
chosen = held[best_chunk] with one uniform scalar load. only program (row, 0) loads chunk maxima/sums, merges the
split log-sum-exp via exp2, loads best_id = ids[best_chunk] with one scalar load, and stores sampled and logprob =
chosen - row_max - log(total). any chunk with own_top < chosen exits without touching logits; chunks with
own_top >= chosen rescan with an unmasked fast path when first_tok + CH <= vocab and issue one int64 atomic_add.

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
NAME = "p6v-maxgate-fast"
BUILDS_ON = [
    "vLLM v0.32.0 gumbel noise (vllm/v1/worker/gpu/sample/gumbel.py), through triton_noise.py",
    "vLLM v0.32.0 gumbel_sample (sample/gumbel.py): block-local noised argmax with the first index, then the first "
    "maximal block",
    "vLLM v0.32.0 _topk_log_softmax_kernel and _ranks_kernel (sample/logprob.py): logit - max - log(sum exp(logit - "
    "max)), rank = count(logits >= logit of the sampled token)",
    "split-softmax partials (max, sum-exp) merged by rescaling: Milakov and Gimelshein, 'Online normalizer calculation "
    "for softmax' (arXiv:1805.02867)",
    "s4_hostlean (this swarm, pass 1): single int64 allocation addressed from the grid, prepare() layout tables",
    "s7_redundant / s9_maxgate (this swarm, pass 1-2): 5-plane partials with held logit, exp2 chunk sum, 1-warp "
    "max-gated rank",
    "s5_swapscan_pdl (this swarm, pass 2) and Triton triton.language.extra.cuda gdc_wait / gdc_launch_dependents with "
    "launch_pdl (CUDA programmatic dependent launch, PTX griddepcontrol)",
]

# chunk: vocab entries per program in both launches; warps / warps2: num_warps of launch 1 / launch 2;
# pb: chunk partials read per step in launch 2 (covers all chunks of V=262144 in one step);
# pdl: end-of-launch-1 griddepcontrol.launch_dependents + launch_pdl=True on launch 2.
CONFIGS: list[dict] = [
    {"chunk": 2048, "warps": 4, "warps2": 1, "pb": 128, "pdl": False},
    {"chunk": 2048, "warps": 4, "warps2": 1, "pb": 128, "pdl": True},
    {"chunk": 1024, "warps": 2, "warps2": 1, "pb": 256, "pdl": False},
    {"chunk": 1024, "warps": 4, "warps2": 1, "pb": 256, "pdl": True},
    {"chunk": 2048, "warps": 8, "warps2": 1, "pb": 128, "pdl": False},
    {"chunk": 4096, "warps": 8, "warps2": 1, "pb": 64, "pdl": True},
]

MAX_ROWS = 64

_P6V_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
_P6V_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")
_PDL_KWARGS = {"launch_pdl": True}
_NO_KWARGS: dict = {}


@functools.lru_cache(maxsize=None)
def _launch_pdl_ready(device_index: int) -> bool:
    """True when Triton accepts launch_pdl and the CUDA device supports sm_90 grid dependency control."""
    if _P6V_INTERPRETED.value or not _P6V_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _p6v_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _P6V_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _p6v_wait(PDL: tl.constexpr):
    if PDL:
        if not _P6V_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _p6v_sweep(logits_ptr, map_ptr, temp_ptr, seed_ptr, pos_ptr, buf_ptr, vocab, s_row,
               CH: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.num_programs(0)
    chunks = tl.num_programs(1)
    first = chunk * CH
    offsets = first + tl.arange(0, CH)
    base = logits_ptr + row.to(tl.int64) * s_row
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
    # signal dependent grid only after all stores so launch 2 never steals SM slots from active launch-1 work
    _p6v_launch_dependents(PDL)


@triton.jit
def _p6v_rank(logits_ptr, buf_ptr, vocab, s_row, CH: tl.constexpr, PB: tl.constexpr, PDL: tl.constexpr):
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
    _p6v_wait(PDL)
    own_top = tl.load(fpart + first + chunk)
    for p0 in range(0, chunks, PB):
        c_idx = p0 + lanes
        live = c_idx < chunks
        at = first + c_idx
        scores = tl.load(fpart + 2 * plane + at, mask=live, other=-float("inf"))
        merging = c_idx < lead_chunks
        maxima = tl.load(fpart + at, mask=merging, other=-float("inf"))
        sums = tl.load(fpart + plane + at, mask=merging, other=0.0)
        # chunk token ranges are strictly increasing with c_idx, so the lowest chunk holding the max score holds the
        # lowest winning token id; strict > across steps keeps the earliest step on ties
        value = tl.max(scores, axis=0)
        picked_c = tl.min(tl.where(scores == value, c_idx, 2147483647), axis=0)
        better = value > best
        best_chunk = tl.where(better, picked_c, best_chunk)
        best = tl.where(better, value, best)
        if lead:
            new_max = tl.maximum(row_max, tl.max(maxima, axis=0))
            shift = tl.where(new_max == -float("inf"), 0.0, new_max)
            rescale = tl.where(row_max == -float("inf"), 0.0, tl.exp2((row_max - shift) * 1.4426950408889634))
            part = tl.where(maxima > -float("inf"), sums * tl.exp2((maxima - shift) * 1.4426950408889634), 0.0)
            total = total * rescale + tl.sum(part, axis=0)
            row_max = new_max
    chosen = tl.load(fpart + 4 * plane + first + best_chunk)
    if lead:
        best_id = tl.load(ipart + 3 * plane + first + best_chunk)
        tl.store(buf_ptr + row, best_id.to(tl.int64))
        logprob_ptr = (buf_ptr + 2 * rows).to(tl.pointer_type(tl.float32))
        tl.store(logprob_ptr + row, chosen - row_max - tl.log(total))
    if own_top >= chosen:
        if CH <= 1024:
            offsets = first_tok + tl.arange(0, CH)
            if first_tok + CH <= vocab:
                y = tl.load(base + offsets)
                count = tl.sum((y >= chosen).to(tl.int32), axis=0)
            else:
                y = tl.load(base + offsets, mask=offsets < vocab, other=-float("inf"))
                count = tl.sum((y >= chosen).to(tl.int32), axis=0)
        else:
            count = row * 0
            if first_tok + CH <= vocab:
                for r0 in range(0, CH, 1024):
                    y = tl.load(base + first_tok + r0 + tl.arange(0, 1024))
                    count += tl.sum((y >= chosen).to(tl.int32), axis=0)
            else:
                for r0 in range(0, CH, 1024):
                    offsets = first_tok + r0 + tl.arange(0, 1024)
                    y = tl.load(base + offsets, mask=offsets < vocab, other=-float("inf"))
                    count += tl.sum((y >= chosen).to(tl.int32), axis=0)
        tl.atomic_add(buf_ptr + rows + row, count.to(tl.int64))


def _layout(rows: int, vocab: int, chunk: int) -> tuple:
    """Grid, int64 buffer words, output split sizes, and odd-row flag derived from shapes only."""
    chunks = triton.cdiv(vocab, chunk)
    half = (rows + 1) // 2
    partial_words = (5 * rows * chunks + 1) // 2
    return (rows, chunks), 2 * rows + half + partial_words, (rows, rows, half, partial_words), rows % 2 == 1


def prepare(view: dict) -> dict:
    vocab = view["vocab"]
    return {cfg["chunk"]: {(rows, vocab): _layout(rows, vocab, cfg["chunk"]) for rows in range(1, MAX_ROWS + 1)}
            for cfg in CONFIGS}  # fmt: skip


def run(inputs: dict, state, chunk: int = 2048, warps: int = 4, warps2: int = 1, pb: int = 128,
        pdl: bool = False) -> dict:  # fmt: skip
    logits = inputs["logits"]
    rows, vocab = logits.shape
    try:
        grid, words, sizes, odd = state[chunk][rows, vocab]
    except (TypeError, KeyError):
        grid, words, sizes, odd = _layout(rows, vocab, chunk)
    mapping, temperature, seed, pos = inputs["idx_mapping"], inputs["temperature"], inputs["seed"], inputs["pos"]
    s_row, s_col = logits.stride()
    if s_col != 1:
        logits = logits.contiguous()
        s_row = vocab
    if mapping.stride(0) != 1 or temperature.stride(0) != 1 or seed.stride(0) != 1 or pos.stride(0) != 1:
        mapping, temperature, seed, pos = (t.contiguous() for t in (mapping, temperature, seed, pos))
    use_gdc = bool(pdl) and _P6V_HAS_GDC
    dep = _PDL_KWARGS if (use_gdc and logits.is_cuda and _launch_pdl_ready(logits.device.index or 0)) else _NO_KWARGS
    buf = logits.new_empty(words, dtype=torch.int64)
    _p6v_sweep.run(
        logits, mapping, temperature, seed, pos, buf, vocab, s_row,
        CH=chunk, PDL=use_gdc, num_warps=warps, grid=grid, warmup=False,
    )  # fmt: skip
    _p6v_rank.run(
        logits, buf, vocab, s_row,
        CH=chunk, PB=pb, PDL=use_gdc, num_warps=warps2, grid=grid, warmup=False, **dep,
    )  # fmt: skip
    sampled, rank, logprob_words, _ = buf.split(sizes)
    logprob = logprob_words.view(torch.float32)
    return {"sampled": sampled, "logprob": logprob[:rows] if odd else logprob, "rank": rank}
