"""vocab_pass with a lean host path: two split-row launches and one allocation per call.

launch 1, grid (rows, chunks): each program reads one chunk of its row once and writes the chunk's max, its sum of
exp(x - max), and its gumbel argmax (score and token id; the plain argmax on a temperature-0 row) to a partials area.
program (row, 0) also zeroes the row's rank word.
launch 2, same grid: each program combines its row's partials in chunk order (max, rescaled sum, argmax with the lowest
token id on ties, which is what stock's block argmax followed by torch argmax picks), reads the sampled token's logit,
counts its own chunk's entries >= that logit and adds the count to the row's rank word with an integer atomic add
(integer addition, so the total does not depend on arrival order). program (row, 0) stores the sampled id and its
log-prob, logit - max - log(sum), as stock's log-softmax kernel forms it.

host path: one tensor allocation holds sampled, rank, logprob and the partials. the kernels address its regions from
the grid alone (rows = num_programs(0), chunks = num_programs(1)), so no sizes, views or extra tensors are built before
the launches, and the output views are cut after both launches are queued. prepare() keeps a table of grids, word counts
and split sizes for every row count 1..64 and every chunk size in CONFIGS, derived from the vocabulary size only; run()
does no torch math, only one allocation, two launches and the views.

buffer layout, int64 words: [0, m) sampled; [m, 2m) rank; [2m, 2m + h) logprob as fp32 pairs, h = ceil(m / 2);
then four fp32/int32 planes of m * chunks words each: chunk max, chunk sum, chunk best score, chunk best token id.
"""

import torch
import triton
import triton.language as tl
from triton_noise import gumbel_noise

TARGET = "vocab_pass"
NAME = "s4-hostlean"
BUILDS_ON = [
    "vLLM v0.32.0 gumbel noise (vllm/v1/worker/gpu/sample/gumbel.py), through triton_noise.py",
    "vLLM v0.32.0 gumbel_sample (sample/gumbel.py): block-local noised argmax, then the first maximal block",
    "vLLM v0.32.0 _topk_log_softmax_kernel and _ranks_kernel (sample/logprob.py): logit - max - log(sum exp), "
    "rank = count(logits >= logit of the sampled token)",
]

# chunk: vocab entries per program in both launches (launch 2 loads its chunk in one go); block: entries per load in
# launch 1 (chunk / block loads, unrolled); warps / warps2: num_warps of the two launches
CONFIGS: list[dict] = [
    {"chunk": 4096, "block": 4096, "warps": 8, "warps2": 8},
    {"chunk": 2048, "block": 2048, "warps": 4, "warps2": 4},
    {"chunk": 8192, "block": 2048, "warps": 4, "warps2": 8},
    {"chunk": 4096, "block": 1024, "warps": 4, "warps2": 4},
]

MAX_ROWS = 64


@triton.jit
def _s4_chunk_kernel(logits_ptr, map_ptr, temp_ptr, seed_ptr, pos_ptr, buf_ptr, vocab, s_row, s_col,
                     s_map, s_temp, s_seed, s_pos, CH: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.num_programs(0)
    chunks = tl.num_programs(1)
    request = tl.load(map_ptr + row * s_map).to(tl.int64)
    temp = tl.load(temp_ptr + request * s_temp)
    seed = tl.load(seed_ptr + request * s_seed)
    pos = tl.load(pos_ptr + row * s_pos)
    base = logits_ptr + row.to(tl.int64) * s_row
    run_max = -float("inf")
    run_sum = 0.0
    best = -float("inf")
    best_id = chunk * 0
    for start in tl.static_range(0, CH, BLOCK):
        offsets = chunk * CH + start + tl.arange(0, BLOCK)
        live = offsets < vocab
        x = tl.load(base + offsets * s_col, mask=live, other=-float("inf"))
        new_max = tl.maximum(run_max, tl.max(x, axis=0))
        rescale = tl.where(new_max == -float("inf"), 0.0, tl.exp(run_max - new_max))
        run_sum = run_sum * rescale + tl.sum(tl.where(x > -float("inf"), tl.exp(x - new_max), 0.0), axis=0)
        run_max = new_max
        # gumbel_sample at apply_temperature=False: noise on rows of nonzero temperature, the plain argmax otherwise
        if temp != 0.0:
            score = tl.where(live, x + gumbel_noise(seed, pos, offsets), -float("inf"))
        else:
            score = x
        value, index = tl.max(score, axis=0, return_indices=True)
        better = value > best
        best_id = tl.where(better, chunk * CH + start + index, best_id)
        best = tl.where(better, value, best)
    plane = rows * chunks
    slot = row * chunks + chunk
    partials = buf_ptr + 2 * rows + (rows + 1) // 2
    fpart = partials.to(tl.pointer_type(tl.float32))
    ipart = partials.to(tl.pointer_type(tl.int32))
    tl.store(fpart + slot, run_max)
    tl.store(fpart + plane + slot, run_sum)
    tl.store(fpart + 2 * plane + slot, best)
    tl.store(ipart + 3 * plane + slot, best_id)
    if chunk == 0:
        tl.store(buf_ptr + rows + row, (row * 0).to(tl.int64))


@triton.jit
def _s4_finish_kernel(logits_ptr, buf_ptr, vocab, s_row, s_col, CH: tl.constexpr, CMAX: tl.constexpr = 128):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.num_programs(0)
    chunks = tl.num_programs(1)
    # the chunk's logits are loaded first: they do not depend on the combine, so their latency hides behind it
    base = logits_ptr + row.to(tl.int64) * s_row
    offsets = chunk * CH + tl.arange(0, CH)
    x = tl.load(base + offsets * s_col, mask=offsets < vocab, other=-float("inf"))
    plane = rows * chunks
    first = row * chunks
    partials = buf_ptr + 2 * rows + (rows + 1) // 2
    fpart = partials.to(tl.pointer_type(tl.float32))
    ipart = partials.to(tl.pointer_type(tl.int32))
    lanes = tl.arange(0, CMAX)
    row_max = -float("inf")
    total = 0.0
    best = -float("inf")
    best_id = row * 0
    for p0 in range(0, chunks, CMAX):
        live = p0 + lanes < chunks
        maxima = tl.load(fpart + first + p0 + lanes, mask=live, other=-float("inf"))
        sums = tl.load(fpart + plane + first + p0 + lanes, mask=live, other=0.0)
        scores = tl.load(fpart + 2 * plane + first + p0 + lanes, mask=live, other=-float("inf"))
        ids = tl.load(ipart + 3 * plane + first + p0 + lanes, mask=live, other=0)
        new_max = tl.maximum(row_max, tl.max(maxima, axis=0))
        rescale = tl.where(new_max == -float("inf"), 0.0, tl.exp(row_max - new_max))
        total = total * rescale + tl.sum(
            tl.where(maxima > -float("inf"), sums * tl.exp(maxima - new_max), 0.0), axis=0
        )
        row_max = new_max
        value, index = tl.max(scores, axis=0, return_indices=True)
        picked = tl.sum(tl.where(lanes == index, ids, 0), axis=0)
        better = value > best
        best_id = tl.where(better, picked, best_id)
        best = tl.where(better, value, best)
    chosen = tl.load(base + best_id.to(tl.int64) * s_col)
    count = tl.sum((x >= chosen).to(tl.int32), axis=0)
    tl.atomic_add(buf_ptr + rows + row, count.to(tl.int64))
    if chunk == 0:
        tl.store(buf_ptr + row, best_id.to(tl.int64))
        logprob_ptr = (buf_ptr + 2 * rows).to(tl.pointer_type(tl.float32))
        tl.store(logprob_ptr + row, chosen - row_max - tl.log(total))


def _layout(rows: int, vocab: int, chunk: int) -> tuple:
    """grid, int64 words of the buffer, split sizes (sampled, rank, logprob words, partials) and whether the logprob
    view needs trimming (odd row count): all from the shapes."""
    chunks = triton.cdiv(vocab, chunk)
    half = (rows + 1) // 2
    partial_words = 2 * rows * chunks
    return (rows, chunks), 2 * rows + half + partial_words, (rows, rows, half, partial_words), rows % 2 == 1


def prepare(view: dict) -> dict:
    vocab = view["vocab"]
    return {cfg["chunk"]: {(rows, vocab): _layout(rows, vocab, cfg["chunk"]) for rows in range(1, MAX_ROWS + 1)}
            for cfg in CONFIGS}  # fmt: skip


def run(inputs: dict, state, chunk: int = 4096, block: int = 4096, warps: int = 8, warps2: int = 8) -> dict:
    logits = inputs["logits"]
    rows, vocab = logits.shape
    try:
        grid, words, sizes, odd = state[chunk][rows, vocab]
    except (TypeError, KeyError):
        grid, words, sizes, odd = _layout(rows, vocab, chunk)
    buf = logits.new_empty(words, dtype=torch.int64)
    mapping, temperature, seed, pos = inputs["idx_mapping"], inputs["temperature"], inputs["seed"], inputs["pos"]
    s_row, s_col = logits.stride()
    _s4_chunk_kernel[grid](
        logits, mapping, temperature, seed, pos, buf, vocab, s_row, s_col,
        mapping.stride(0), temperature.stride(0), seed.stride(0), pos.stride(0),
        CH=chunk, BLOCK=block, num_warps=warps,
    )  # fmt: skip
    _s4_finish_kernel[grid](logits, buf, vocab, s_row, s_col, CH=chunk, num_warps=warps2)
    sampled, rank, logprob_words, _ = buf.split(sizes)
    logprob = logprob_words.view(torch.float32)
    return {"sampled": sampled, "logprob": logprob[:rows] if odd else logprob, "rank": rank}
