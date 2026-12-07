"""vocab pass with the rank read from per-chunk histograms instead of a second sweep of the row. two launches.

launch 1, grid (rows, chunks): each program owns CHUNK logits of a row and reads them twice from the same program (the
second read hits l1/l2). pass a keeps the chunk's max and its gumbel argmax (value, first index), the noise drawn by
vllm's murmur3 functions exactly as stock's gumbel kernel draws it. pass b, with the chunk's max now final, keeps the
sum of exp(x - max) and a histogram of how far each logit sits below the chunk's max, in BINS bins of width 1 / SCALE
(the last bin takes everything farther down, -inf included); it stores the histogram as inclusive prefix counts. the
chunk-0 program of each row zeroes the row's rank.

launch 2, grid (rows, chunks): each program combines the row's chunk argmaxes (largest value, earliest chunk on a tie:
stock's first-index rule) and reads the sampled logit x. its share of the rank, count(chunk >= x), is then:
  - 0 when the chunk's max is below x, read from the chunk's max alone;
  - else, with b = the bin of x below that max: the prefix count of bins before b (every logit there is > x), plus
    nothing when bin b is empty, plus 1 when the chunk holds the sampled token and bin b holds only it, and otherwise
    an exact count of the chunk's logits >= x (the only rescan).
the shares are integers added into the rank with integer atomics, so their order cannot change the sum. the chunk-0
program also combines the split log-sum-exp in chunk order and writes sampled and logprob.

the bin of a logit v below a chunk max t is floor(min((t - v) * SCALE, BINS - 1)), computed by one helper in both
launches on the same fp32 operands, so x lands in the bin the histogram counted it in. the map never increases as v
grows, so a logit in a lower bin than x is > x and one in a higher bin is < x; only bin b needs exact comparisons.
"""

import torch
import triton
import triton.language as tl
from triton_noise import gumbel_noise

TARGET = "vocab_pass"
NAME = "s6-histrank"
BUILDS_ON = [
    "vLLM v0.32.0 gumbel noise and its per-block first-index argmax (vllm/v1/worker/gpu/sample/gumbel.py), through "
    "triton_noise.py",
    "vLLM v0.32.0 log-softmax and rank kernels (vllm/v1/worker/gpu/sample/logprob.py): the formulas reproduced",
    "Dao et al. 2023, Flash-Decoding: split partial log-sum-exp combined in a second step",
    "radix-select / histogram top-k selection (e.g. Alabi et al. 2012, Fast k-selection algorithms for graphics "
    "processing units): counting above a bucket and resolving only the bucket that holds the target",
]
# chunk: logits per program; block: logits per tile inside a program (chunk is a multiple of block); bins and scale:
# the histogram below each chunk's max (bins of width 1 / scale); group: chunk partials read per combine step (64 covers
# every chunk of the real vocabulary at chunk 4096); warps: num_warps of both launches.
CONFIGS: list[dict] = [
    {"chunk": 4096, "block": 1024, "bins": 32, "scale": 2.0, "group": 64, "warps": 4},
    {"chunk": 4096, "block": 2048, "bins": 64, "scale": 8.0, "group": 64, "warps": 8},
    {"chunk": 8192, "block": 2048, "bins": 32, "scale": 2.0, "group": 32, "warps": 8},
    {"chunk": 2048, "block": 1024, "bins": 32, "scale": 4.0, "group": 128, "warps": 4},
]
# int32 bits of fp32 -inf, the fill of a masked chunk-partial load
NEG_INF_BITS = -8388608


@triton.jit
def _s6_bin(top, value, BINS: tl.constexpr, SCALE: tl.constexpr):
    """bin of `value` below the chunk max `top`: 0 holds the max, BINS - 1 everything from (BINS - 1) / SCALE down."""
    gap = tl.where(value > -float("inf"), top - value, float("inf"))
    return tl.floor(tl.minimum(gap * SCALE, BINS - 1.0)).to(tl.int32)


@triton.jit
def _s6_sweep_kernel(logits_ptr, stride, mapping_ptr, temp_ptr, seed_ptr, pos_ptr, work_ptr, hist_offset, rank_ptr,
                     vocab, n_chunks, CHUNK: tl.constexpr, BLOCK: tl.constexpr, BINS: tl.constexpr,
                     SCALE: tl.constexpr):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    base = logits_ptr + row * stride
    request = tl.load(mapping_ptr + row).to(tl.int64)
    seed = tl.load(seed_ptr + request)
    temp = tl.load(temp_ptr + request)
    pos = tl.load(pos_ptr + row)
    first = chunk * CHUNK
    # pass a: the chunk's max and its gumbel argmax (first index among equal values)
    top = -float("inf")
    best_value = -float("inf")
    best_index = first
    for sub in range(0, CHUNK, BLOCK):
        offsets = first + sub + tl.arange(0, BLOCK)
        live = offsets < vocab
        x = tl.load(base + offsets, mask=live, other=-float("inf"))
        top = tl.maximum(top, tl.max(x, axis=0))
        noised = x
        # gumbel_sample at apply_temperature=False: noise on rows of nonzero temperature, the plain argmax otherwise
        if temp != 0.0:
            noised = tl.where(live, x + gumbel_noise(seed, pos, offsets), -float("inf"))
        value, index = tl.max(noised, axis=0, return_indices=True)
        better = value > best_value
        best_index = tl.where(better, first + sub + index, best_index)
        best_value = tl.where(better, value, best_value)
    # pass b: sum of exp(x - max) and the histogram below the max, both against the chunk's final max
    total = 0.0
    counts = tl.zeros([BINS], dtype=tl.int32)
    for sub in range(0, CHUNK, BLOCK):
        offsets = first + sub + tl.arange(0, BLOCK)
        live = offsets < vocab
        x = tl.load(base + offsets, mask=live, other=-float("inf"))
        total += tl.sum(tl.where(x > -float("inf"), tl.exp(x - top), 0.0), axis=0)
        counts += tl.histogram(_s6_bin(top, x, BINS, SCALE), BINS, mask=live)
    slot = row * n_chunks + chunk
    tl.store(work_ptr + slot * 4, top.to(tl.int32, bitcast=True))
    tl.store(work_ptr + slot * 4 + 1, total.to(tl.int32, bitcast=True))
    tl.store(work_ptr + slot * 4 + 2, best_value.to(tl.int32, bitcast=True))
    tl.store(work_ptr + slot * 4 + 3, best_index)
    tl.store(work_ptr + hist_offset + slot * BINS + tl.arange(0, BINS), tl.cumsum(counts, axis=0))
    if chunk == 0:
        tl.store(rank_ptr + row, row * 0)


@triton.jit
def _s6_rank_kernel(logits_ptr, stride, work_ptr, hist_offset, sampled_ptr, logprob_ptr, rank_ptr, vocab, n_chunks,
                    CHUNK: tl.constexpr, BLOCK: tl.constexpr, BINS: tl.constexpr, SCALE: tl.constexpr,
                    GROUP: tl.constexpr, NEG_INF: tl.constexpr):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    base = logits_ptr + row * stride
    parts = work_ptr + row * n_chunks * 4
    # the row's winner: the largest chunk gumbel max, the earliest chunk among equal ones
    best_value = -float("inf")
    best_chunk = chunk * 0
    for c0 in range(0, n_chunks, GROUP):
        chunks = c0 + tl.arange(0, GROUP)
        known = chunks < n_chunks
        noised = tl.load(parts + chunks * 4 + 2, mask=known, other=NEG_INF).to(tl.float32, bitcast=True)
        value, index = tl.max(noised, axis=0, return_indices=True)
        better = value > best_value
        best_chunk = tl.where(better, c0 + index, best_chunk)
        best_value = tl.where(better, value, best_value)
    sampled = tl.load(parts + best_chunk * 4 + 3)
    chosen = tl.load(base + sampled)
    if chunk == 0:
        # split log-sum-exp combined in chunk order; a chunk of nothing but -inf adds nothing
        top = -float("inf")
        for c0 in range(0, n_chunks, GROUP):
            chunks = c0 + tl.arange(0, GROUP)
            peak = tl.load(parts + chunks * 4, mask=chunks < n_chunks, other=NEG_INF).to(tl.float32, bitcast=True)
            top = tl.maximum(top, tl.max(peak, axis=0))
        total = 0.0
        for c0 in range(0, n_chunks, GROUP):
            chunks = c0 + tl.arange(0, GROUP)
            known = chunks < n_chunks
            peak = tl.load(parts + chunks * 4, mask=known, other=NEG_INF).to(tl.float32, bitcast=True)
            mass = tl.load(parts + chunks * 4 + 1, mask=known, other=0).to(tl.float32, bitcast=True)
            total += tl.sum(tl.where(peak > -float("inf"), mass * tl.exp(peak - top), 0.0), axis=0)
        tl.store(sampled_ptr + row, sampled.to(tl.int64))
        tl.store(logprob_ptr + row, chosen - top - tl.log(total))
    # this chunk's share of count(row >= chosen)
    peak = tl.load(parts + chunk * 4).to(tl.float32, bitcast=True)
    if peak >= chosen:
        b = _s6_bin(peak, chosen, BINS, SCALE)
        prefix = work_ptr + hist_offset + (row * n_chunks + chunk) * BINS
        upto = tl.load(prefix + b)
        above = tl.load(prefix + b - 1, mask=b > 0, other=0)
        inside = upto - above
        share = above
        if inside > 0:
            if (best_chunk == chunk) & (inside == 1):
                # bin b of the sampled token's chunk holds that token alone
                share = above + 1
            else:
                share = above * 0
                for sub in range(0, CHUNK, BLOCK):
                    offsets = chunk * CHUNK + sub + tl.arange(0, BLOCK)
                    y = tl.load(base + offsets, mask=offsets < vocab, other=-float("inf"))
                    share += tl.sum((y >= chosen).to(tl.int32), axis=0)
        tl.atomic_add(rank_ptr + row, share.to(tl.int64))


def run(inputs: dict, state, chunk: int = 4096, block: int = 1024, bins: int = 32, scale: float = 2.0,
        group: int = 64, warps: int = 4) -> dict:  # fmt: skip
    logits = inputs["logits"]
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    rows, vocab = logits.shape
    device = logits.device
    n_chunks = triton.cdiv(vocab, chunk)
    hist_offset = rows * n_chunks * 4
    work = torch.empty(hist_offset + rows * n_chunks * bins, dtype=torch.int32, device=device)
    sampled = torch.empty(rows, dtype=torch.int64, device=device)
    logprob = torch.empty(rows, dtype=torch.float32, device=device)
    rank = torch.empty(rows, dtype=torch.int64, device=device)
    grid = (rows, n_chunks)
    _s6_sweep_kernel[grid](
        logits, logits.stride(0), inputs["idx_mapping"], inputs["temperature"], inputs["seed"], inputs["pos"], work,
        hist_offset, rank, vocab, n_chunks, CHUNK=chunk, BLOCK=block, BINS=bins, SCALE=scale, num_warps=warps,
    )  # fmt: skip
    _s6_rank_kernel[grid](
        logits, logits.stride(0), work, hist_offset, sampled, logprob, rank, vocab, n_chunks, CHUNK=chunk, BLOCK=block,
        BINS=bins, SCALE=scale, GROUP=group, NEG_INF=NEG_INF_BITS, num_warps=warps,
    )  # fmt: skip
    return {"sampled": sampled, "logprob": logprob, "rank": rank}
