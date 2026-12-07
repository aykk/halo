"""harness example, not a contender: one program per row, an online log-sum-exp and the gumbel argmax in one sweep
of the vocabulary, then a second sweep for the rank. it shows the noise import and the output contract."""

import torch
import triton
import triton.language as tl
from triton_noise import gumbel_noise

TARGET = "vocab_pass"
NAME = "example-triton-vocab"
BUILDS_ON = ["vLLM v0.32.0 gumbel noise (vllm/v1/worker/gpu/sample/gumbel.py), through triton_noise.py"]
CONFIGS: list[dict] = [{"block": 1024}]


@triton.jit
def _row_kernel(logits_ptr, stride, mapping_ptr, temp_ptr, seed_ptr, pos_ptr, sampled_ptr, logprob_ptr, rank_ptr,
                vocab, BLOCK: tl.constexpr):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    base = logits_ptr + row * stride
    request = tl.load(mapping_ptr + row).to(tl.int64)
    seed = tl.load(seed_ptr + request)
    temp = tl.load(temp_ptr + request)
    pos = tl.load(pos_ptr + row)
    running_max = -float("inf")
    running_sum = 0.0
    best_value = -float("inf")
    best_index = row * 0
    for start in range(0, vocab, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        live = offsets < vocab
        x = tl.load(base + offsets, mask=live, other=-float("inf"))
        new_max = tl.maximum(running_max, tl.max(x, axis=0))
        rescale = tl.where(new_max == -float("inf"), 0.0, tl.exp(running_max - new_max))
        running_sum = running_sum * rescale + tl.sum(tl.where(x > -float("inf"), tl.exp(x - new_max), 0.0), axis=0)
        running_max = new_max
        # gumbel_sample at apply_temperature=False: noise on rows of nonzero temperature, the plain argmax otherwise
        noised = tl.where(temp != 0.0, x + gumbel_noise(seed, pos, offsets), x)
        noised = tl.where(live, noised, -float("inf"))
        value, index = tl.max(noised, axis=0, return_indices=True)
        better = value > best_value
        best_index = tl.where(better, (start + index).to(tl.int64), best_index)
        best_value = tl.where(better, value, best_value)
    chosen = tl.load(base + best_index)
    logprob = chosen - running_max - tl.log(running_sum)
    count = 0
    for start in range(0, vocab, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        x = tl.load(base + offsets, mask=offsets < vocab, other=-float("inf"))
        count += tl.sum((x >= chosen).to(tl.int32), axis=0)
    tl.store(sampled_ptr + row, best_index)
    tl.store(logprob_ptr + row, logprob)
    tl.store(rank_ptr + row, count.to(tl.int64))


def run(inputs: dict, state, block: int = 1024) -> dict:
    logits = inputs["logits"]
    rows, vocab = logits.shape
    sampled = torch.empty(rows, dtype=torch.int64, device=logits.device)
    logprob = torch.empty(rows, dtype=torch.float32, device=logits.device)
    rank = torch.empty(rows, dtype=torch.int64, device=logits.device)
    _row_kernel[(rows,)](
        logits, logits.stride(0), inputs["idx_mapping"], inputs["temperature"], inputs["seed"], inputs["pos"],
        sampled, logprob, rank, vocab, BLOCK=block,
    )  # fmt: skip
    return {"sampled": sampled, "logprob": logprob, "rank": rank}
