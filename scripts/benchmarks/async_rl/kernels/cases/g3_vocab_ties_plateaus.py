"""exact ties by the thousand: constant rows, plateaus across blocks, two forced tokens, quantized logits.

v = 4500.
  row 0: every logit 0.5; sampled (rank 4500, logprob -log 4500).
  row 1: every logit -1.25; greedy (token 0, rank 4500).
  row 2: 1750 entries share the top value 7 (every even index from 1000 on); sampled (rank 1750).
  row 3: row 2's plateau, greedy (token 1000, rank 1750).
  row 4: two forced 1e9 tokens (10 and 4490); 1e9 plus any gumbel draw rounds to 1e9 in fp32, so they tie (token 10,
         rank 2, logprob -log 2); sampled.
  row 5: logits on a 0.5 grid, many equal values; sampled.
  row 6: one top token 9.0 (4400) above a plateau of 3000 equal values 8.99; sampled.
  row 7: logits on a 0.25 grid, the largest value held by many tokens; greedy.
"""

import torch

TARGET = "vocab_pass"
NAME = "g3-vocab-ties-plateaus"

ROWS, VOCAB, SLOTS = 8, 4500, 64
GREEDY_ROWS = (1, 3, 7)


def build(device: str) -> dict:
    g = torch.Generator().manual_seed(303)
    logits = torch.randn(ROWS, VOCAB, generator=g)
    logits[0] = 0.5
    logits[1] = -1.25
    plateau = torch.arange(1000, VOCAB, 2)
    logits[2, plateau] = 7.0
    logits[3] = logits[2]
    logits[4, 10] = 1.0e9
    logits[4, 4490] = 1.0e9
    logits[5] = torch.round(logits[5] * 4.0) / 2.0
    shelf = torch.randperm(VOCAB, generator=g)[:3000]
    logits[6, shelf] = 8.99
    logits[6, 4400] = 9.0
    logits[7] = torch.round(logits[7] * 4.0).clamp(max=8.0) / 4.0
    mapping = torch.randperm(SLOTS, generator=g)[:ROWS].to(torch.int32)
    temperature = torch.ones(SLOTS, dtype=torch.float32)
    temperature[mapping[list(GREEDY_ROWS)].long()] = 0.0
    seed = torch.randint(-(2**62), 2**62, (SLOTS,), generator=g, dtype=torch.int64)
    pos = torch.randint(0, 2**20, (ROWS,), generator=g, dtype=torch.int64)
    inputs = {"logits": logits, "idx_mapping": mapping, "temperature": temperature, "seed": seed, "pos": pos}
    return {key: value.to(device) for key, value in inputs.items()}
