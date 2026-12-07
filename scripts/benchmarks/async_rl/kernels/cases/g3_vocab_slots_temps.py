"""request tables, temperatures, seeds and positions at their edges.

#0: m = 10 rows reach a 300-slot table through a sparse idx_mapping (299, 0, 150, 64, 255, 1, 77, 200, 128, 63).
the slots' temperatures are 0.25, 1, 2, 1e-6, 100, 0.7, -0.0, 0, 1.5 and 3e-3: every nonzero one draws noise on the
unscaled logits (the logits arrive processed), so a kernel that divides by the temperature, or treats a small one as
greedy, picks other tokens; -0.0 and 0 take the plain argmax. seeds 0, -1, -2^63, 2^63 - 1, 2^32, -2^32, 2^31, 1,
-12345 and 25214903917; positions 0, 2^31 - 1, 2^31, 2^32 + 7, 2^40 + 3, 2^62, 1, 8191, 123456789 and 2^63 - 1.
the logits have a spread of 1.5, so the noise decides most samples.
#1: m = 64 rows, the most the contract allows, on a 64-slot table in shuffled order: every third row greedy, the
others at temperature 1 or 0.5; a forced 1e9 in row 63, -inf over half of row 62.
#2: m = 1 on a one-slot table, v = 3: two equal logits and a -inf.
"""

import torch

TARGET = "vocab_pass"
NAME = "g3-vocab-slots-temps"


def tables(g: torch.Generator, slots: int) -> tuple[torch.Tensor, torch.Tensor]:
    temperature = torch.rand(slots, generator=g) + 0.5
    seed = torch.randint(-(2**62), 2**62, (slots,), generator=g, dtype=torch.int64)
    return temperature.float(), seed


def build(device: str) -> list[dict]:
    g = torch.Generator().manual_seed(302)
    sets = []

    mapping = torch.tensor([299, 0, 150, 64, 255, 1, 77, 200, 128, 63], dtype=torch.int32)
    temperature, seed = tables(g, 300)
    picked = mapping.long()
    temperature[picked] = torch.tensor([0.25, 1.0, 2.0, 1e-6, 100.0, 0.7, -0.0, 0.0, 1.5, 3e-3])
    seed[picked] = torch.tensor(
        [0, -1, -(2**63), 2**63 - 1, 2**32, -(2**32), 2**31, 1, -12345, 25214903917], dtype=torch.int64
    )
    pos = torch.tensor(
        [0, 2**31 - 1, 2**31, 2**32 + 7, 2**40 + 3, 2**62, 1, 8191, 123456789, 2**63 - 1], dtype=torch.int64
    )
    logits = torch.randn(10, 3001, generator=g) * 1.5
    sets.append({"logits": logits, "idx_mapping": mapping, "temperature": temperature, "seed": seed, "pos": pos})

    rows = 64
    mapping = torch.randperm(rows, generator=g).to(torch.int32)
    temperature, seed = tables(g, rows)
    for row in range(rows):
        temperature[int(mapping[row])] = (0.0, 1.0, 0.5)[row % 3]
    logits = torch.randn(rows, 600, generator=g) * 2.0
    logits[63, 17] = 1.0e9
    logits[62, :300] = float("-inf")
    pos = torch.randint(0, 2**40, (rows,), generator=g, dtype=torch.int64)
    sets.append({"logits": logits, "idx_mapping": mapping, "temperature": temperature, "seed": seed, "pos": pos})

    sets.append({
        "logits": torch.tensor([[0.5, 0.5, float("-inf")]]),
        "idx_mapping": torch.zeros(1, dtype=torch.int32),
        "temperature": torch.ones(1),
        "seed": torch.tensor([-7], dtype=torch.int64),
        "pos": torch.tensor([2**33], dtype=torch.int64),
    })  # fmt: skip
    return [{key: value.to(device) for key, value in inputs.items()} for inputs in sets]
