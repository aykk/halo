"""logit magnitudes far from the softcapped range, and processors that mask with fp32's lowest finite value.

v = 4100 (a 4-entry tail past 4096).
  row 0: logits near +5000 (a spread of 2); sampled. exp without the max shift overflows.
  row 1: logits near -5000; greedy. a finite sentinel such as -1e4 for the running max breaks.
  row 2: every logit at torch.finfo(float32).min (a mask written as the lowest finite value instead of -inf) but 5
         tokens (7, 2048, 4095, 4096, 4099); sampled. a -1e30 sentinel for masked lanes beats the masked entries.
  row 3: every logit at torch.finfo(float32).min but two equal ones at 0 and 4099 (rank 2, logprob -log 2); sampled.
  row 4: logits of order 1e38 with one largest value (logit - max overflows fp32 to -inf for the lowest); greedy.
  row 5: finfo.min over the first half, -inf over the second, a few finite tokens and a forced 1e9 at 4099; sampled.
"""

import torch

TARGET = "vocab_pass"
NAME = "g3-vocab-magnitudes"

ROWS, VOCAB, SLOTS = 6, 4100, 64
GREEDY_ROWS = (1, 4)


def build(device: str) -> dict:
    g = torch.Generator().manual_seed(304)
    lowest = torch.finfo(torch.float32).min
    noise = torch.randn(ROWS, VOCAB, generator=g)
    logits = torch.empty(ROWS, VOCAB)
    logits[0] = 5000.0 + 2.0 * noise[0]
    logits[1] = -5000.0 + 2.0 * noise[1]
    logits[2] = lowest
    kept = torch.tensor([7, 2048, 4095, 4096, 4099])
    logits[2, kept] = 3.0 * noise[2, kept]
    logits[3] = lowest
    logits[3, 0] = 0.75
    logits[3, VOCAB - 1] = 0.75
    logits[4] = noise[4] * 6.0e37
    assert int((logits[4] == logits[4].max()).sum()) == 1 and float(logits[4].min() - logits[4].max()) == float("-inf")
    logits[5, : VOCAB // 2] = lowest
    logits[5, VOCAB // 2 :] = float("-inf")
    few = torch.tensor([3, 1000, 2051, 3000])
    logits[5, few] = noise[5, few]
    logits[5, VOCAB - 1] = 1.0e9
    mapping = torch.randperm(SLOTS, generator=g)[:ROWS].to(torch.int32)
    temperature = torch.ones(SLOTS, dtype=torch.float32)
    temperature[mapping[list(GREEDY_ROWS)].long()] = 0.0
    seed = torch.randint(-(2**62), 2**62, (SLOTS,), generator=g, dtype=torch.int64)
    pos = torch.randint(0, 2**20, (ROWS,), generator=g, dtype=torch.int64)
    inputs = {"logits": logits, "idx_mapping": mapping, "temperature": temperature, "seed": seed, "pos": pos}
    return {key: value.to(device) for key, value in inputs.items()}
