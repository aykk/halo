"""vocab_pass in two launches with no combine launch: every program of the second launch re-reduces its own row.

launch 1, grid (row, chunk): a program reads one chunk of its row's processed fp32 logits once and writes four
partials: the chunk's max, its sum of exp(logit - max), and its best noised value with that value's token id (the
first id among ties, as tl.max's left tie-break gives). gumbel_sample's noise comes from triton_noise.gumbel_noise
keyed by (seed[idx_mapping[row]], pos[row], token id); a row whose request temperature is 0 takes the plain logits,
as stock's `if temp != 0.0` does. the chunk-0 program also zeroes the row's rank.

launch 2, same grid: a program re-reduces its row's partials in chunk order (64 chunks at v = 262144), so it knows
the sampled token (the earliest chunk holding the row's best noised value, hence the row's first maximal id, as
stock's per-block argmax followed by torch.argmax gives) and the row's max and sum-exp. it loads the sampled
token's logit, counts logits >= it in its own chunk and adds the count to the row's rank with an integer atomic
add; integer addition is exact and commutative, so the rank does not depend on the order the adds land. the chunk-0
program writes sampled and logprob = logit - max - log(sum-exp), stock's formula. every program of a row runs the
same code on the same partials, so all of them pick the same token.
"""

import torch
import triton
import triton.language as tl
from triton_noise import gumbel_noise

TARGET = "vocab_pass"
NAME = "s7-redundant"
BUILDS_ON = [
    "vLLM v0.32.0 gumbel_sample (vllm/v1/worker/gpu/sample/gumbel.py): murmur3 gumbel noise through triton_noise.py, "
    "per-block noised argmax with the left tie-break, plain argmax at temperature 0",
    "vLLM v0.32.0 _topk_log_softmax_kernel and _ranks_kernel (vllm/v1/worker/gpu/sample/logprob.py): logprob as "
    "logit - max - log(sum exp(logit - max)) in fp32, rank as count(logits >= sampled logit)",
    "split-softmax partials (max, sum-exp) merged by rescaling, as in Milakov and Gimelshein, 'Online normalizer "
    "calculation for softmax' (arXiv:1805.02867)",
]

# block: vocab entries per program (one chunk); warps1/warps2: warps of launch 1 and 2; pb: partials one step of
# launch 2's row re-reduce reads (64 = the 64 chunks of v = 262144 at block 4096, so one step); skip: launch 2 reads
# its chunk only when the chunk's max (a launch-1 partial) reaches the sampled logit, else its count is 0
CONFIGS: list[dict] = [
    {"block": 4096, "warps1": 8, "warps2": 4, "pb": 64, "skip": False},
    {"block": 2048, "warps1": 4, "warps2": 4, "pb": 128, "skip": False},
    {"block": 8192, "warps1": 8, "warps2": 8, "pb": 32, "skip": False},
    {"block": 4096, "warps1": 4, "warps2": 4, "pb": 64, "skip": False},
    {"block": 4096, "warps1": 8, "warps2": 4, "pb": 64, "skip": True},
    {"block": 2048, "warps1": 8, "warps2": 4, "pb": 128, "skip": True},
]


@triton.jit
def _s7_partials(logits_ptr, stride, mapping_ptr, temp_ptr, seed_ptr, pos_ptr, fbuf_ptr, ibuf_ptr, vocab,
                 BLOCK: tl.constexpr):  # fmt: skip
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.num_programs(0)
    n_chunks = tl.num_programs(1)
    offs = chunk * BLOCK + tl.arange(0, BLOCK)
    live = offs < vocab
    x = tl.load(logits_ptr + row.to(tl.int64) * stride + offs, mask=live, other=-float("inf"))
    request = tl.load(mapping_ptr + row).to(tl.int64)
    temp = tl.load(temp_ptr + request).to(tl.float32)
    seed = tl.load(seed_ptr + request)
    pos = tl.load(pos_ptr + row)
    if temp != 0.0:
        noised = tl.where(live, x + gumbel_noise(seed, pos, offs), float("-inf"))
    else:
        noised = x
    best, where = tl.max(noised, axis=0, return_indices=True)
    top = tl.max(x, axis=0)
    total = tl.sum(tl.where(x > float("-inf"), tl.exp(x - top), 0.0), axis=0)
    slot = row * n_chunks + chunk
    plane = rows * n_chunks
    tl.store(fbuf_ptr + rows + slot, top)
    tl.store(fbuf_ptr + rows + plane + slot, total)
    tl.store(fbuf_ptr + rows + 2 * plane + slot, best)
    tl.store(ibuf_ptr + 2 * rows + slot, chunk.to(tl.int64) * BLOCK + where)
    if chunk == 0:
        tl.store(ibuf_ptr + rows + row, row.to(tl.int64) * 0)


@triton.jit
def _s7_row(fbuf_ptr, ibuf_ptr, row, rows, n_chunks, PB: tl.constexpr):
    """the row's sampled token id, max and sum-exp, re-reduced from its partials in chunk order."""
    plane = rows * n_chunks
    lanes = tl.arange(0, PB)
    run_best = -float("inf")
    run_index = row.to(tl.int64) * 0
    run_top = -float("inf")
    run_sum = 0.0
    for p0 in range(0, n_chunks, PB):
        p = p0 + lanes
        ok = p < n_chunks
        slot = row * n_chunks + p
        tops = tl.load(fbuf_ptr + rows + slot, mask=ok, other=-float("inf"))
        sums = tl.load(fbuf_ptr + rows + plane + slot, mask=ok, other=0.0)
        bests = tl.load(fbuf_ptr + rows + 2 * plane + slot, mask=ok, other=-float("inf"))
        indices = tl.load(ibuf_ptr + 2 * rows + slot, mask=ok, other=0)
        value, lane = tl.max(bests, axis=0, return_indices=True)
        index = tl.sum(tl.where(lanes == lane, indices, 0), axis=0)
        better = value > run_best
        run_index = tl.where(better, index, run_index)
        run_best = tl.where(better, value, run_best)
        new_top = tl.maximum(run_top, tl.max(tops, axis=0))
        rescale = tl.where(new_top == -float("inf"), 0.0, tl.exp(run_top - new_top))
        part = tl.where(tops > -float("inf"), sums * tl.exp(tops - new_top), 0.0)
        run_sum = run_sum * rescale + tl.sum(part, axis=0)
        run_top = new_top
    return run_index, run_top, run_sum


@triton.jit
def _s7_finish(logits_ptr, stride, fbuf_ptr, ibuf_ptr, vocab, BLOCK: tl.constexpr, PB: tl.constexpr,
               SKIP: tl.constexpr):  # fmt: skip
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.num_programs(0)
    n_chunks = tl.num_programs(1)
    base = logits_ptr + row.to(tl.int64) * stride
    offs = chunk * BLOCK + tl.arange(0, BLOCK)
    if SKIP:
        # the chunk's own max from launch 1: when it is below the sampled logit, no entry of the chunk counts
        own_top = tl.load(fbuf_ptr + rows + row * n_chunks + chunk)
        index, top, total = _s7_row(fbuf_ptr, ibuf_ptr, row, rows, n_chunks, PB)
        chosen = tl.load(base + index)
        if own_top >= chosen:
            x = tl.load(base + offs, mask=offs < vocab, other=-float("inf"))
            count = tl.sum((x >= chosen).to(tl.int32), axis=0)
            tl.atomic_add(ibuf_ptr + rows + row, count.to(tl.int64))
    else:
        x = tl.load(base + offs, mask=offs < vocab, other=-float("inf"))
        index, top, total = _s7_row(fbuf_ptr, ibuf_ptr, row, rows, n_chunks, PB)
        chosen = tl.load(base + index)
        count = tl.sum((x >= chosen).to(tl.int32), axis=0)
        tl.atomic_add(ibuf_ptr + rows + row, count.to(tl.int64))
    if chunk == 0:
        tl.store(ibuf_ptr + row, index)
        tl.store(fbuf_ptr + row, chosen - top - tl.log(total))


def run(inputs: dict, state, block: int = 4096, warps1: int = 8, warps2: int = 4, pb: int = 64,
        skip: bool = False) -> dict:  # fmt: skip
    logits = inputs["logits"]
    rows, vocab = logits.shape
    assert logits.stride(1) == 1, "the vocabulary dimension is contiguous"
    n_chunks = triton.cdiv(vocab, block)
    # fp32: logprob [rows], then the max, sum-exp and best-noised planes [rows, n_chunks] each
    fbuf = torch.empty(rows * (1 + 3 * n_chunks), dtype=torch.float32, device=logits.device)
    # int64: sampled [rows], rank [rows], then the best-noised token ids [rows, n_chunks]
    ibuf = torch.empty(rows * (2 + n_chunks), dtype=torch.int64, device=logits.device)
    grid = (rows, n_chunks)
    _s7_partials[grid](
        logits, logits.stride(0), inputs["idx_mapping"], inputs["temperature"], inputs["seed"], inputs["pos"],
        fbuf, ibuf, vocab, BLOCK=block, num_warps=warps1,
    )  # fmt: skip
    _s7_finish[grid](logits, logits.stride(0), fbuf, ibuf, vocab, BLOCK=block, PB=pb, SKIP=skip, num_warps=warps2)
    return {"sampled": ibuf[:rows], "logprob": fbuf[:rows], "rank": ibuf[rows : 2 * rows]}
