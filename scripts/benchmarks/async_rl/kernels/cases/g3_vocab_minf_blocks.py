"""-inf over whole blocks of a row, so a split kernel meets chunks and tiles holding nothing but -inf.

v = 8200: blocks of 1024, 2048, 4096 or 8192 leave a ragged last block (8 entries past 8192).
  row 0: one finite token, the last one (8199); sampled at temperature 1. logprob 0, rank 1.
  row 1: one finite token, the first one (0); greedy.
  row 2: -inf on [0, 8192), finite only in the 8-entry tail; sampled.
  row 3: -inf on [0, 2048) and [4096, 6144); greedy.
  row 4: two finite tokens of equal value at 4095 and 4096, across a block edge, the rest -inf; greedy (rank 2).
  row 5: -inf on [2048, 8192) and a forced 1e9 at 8199; sampled.
  row 6: finite but for -inf at 0 and 8199; sampled.
  row 7: three finite tokens (4097, and an equal pair at 6000 and 6001); sampled.
request slots are shuffled; seeds are signed.
"""

import torch

TARGET = "vocab_pass"
NAME = "g3-vocab-minf-blocks"

ROWS, VOCAB, SLOTS = 8, 8200, 64
GREEDY_ROWS = (1, 3, 4)


def build(device: str) -> dict:
    g = torch.Generator().manual_seed(301)
    inf = float("inf")
    logits = torch.randn(ROWS, VOCAB, generator=g) * 2.5
    logits[0] = -inf
    logits[0, VOCAB - 1] = 3.0
    logits[1] = -inf
    logits[1, 0] = -2.0
    logits[2, :8192] = -inf
    logits[3, :2048] = -inf
    logits[3, 4096:6144] = -inf
    logits[4] = -inf
    logits[4, 4095] = 7.25
    logits[4, 4096] = 7.25
    logits[5, 2048:8192] = -inf
    logits[5, VOCAB - 1] = 1.0e9
    logits[6, 0] = -inf
    logits[6, VOCAB - 1] = -inf
    logits[7] = -inf
    logits[7, 4097] = 1.5
    logits[7, 6000] = 2.0
    logits[7, 6001] = 2.0
    mapping = torch.randperm(SLOTS, generator=g)[:ROWS].to(torch.int32)
    temperature = torch.ones(SLOTS, dtype=torch.float32)
    temperature[mapping[list(GREEDY_ROWS)].long()] = 0.0
    seed = torch.randint(-(2**62), 2**62, (SLOTS,), generator=g, dtype=torch.int64)
    pos = torch.randint(0, 2**20, (ROWS,), generator=g, dtype=torch.int64)
    inputs = {"logits": logits, "idx_mapping": mapping, "temperature": temperature, "seed": seed, "pos": pos}
    return {key: value.to(device) for key, value in inputs.items()}
