"""ragged weight tiles: hidden width k = 184 (8 x 23: not a multiple of 16, 32, 64 or 128) and intermediate width
n = 36 (4 x 9: a 32-wide tile leaves 4 live columns), with all 128 experts.

m = 1 with the tail routing (experts 0 and 127 in the row, 120 experts idle), m = 17 with the trained routing, and
m = 40 with every token on the same 8 experts. a kernel that drops the last partial k or n tile, or assumes k is a
multiple of 16, gets these wrong.
"""

from inputs import moe_inputs, moe_weights
from shapes import MoeShape

TARGET = "moe_decode"
NAME = "g3-moe-ragged-k184-n36"


def build(device: str) -> list[dict]:
    sets = []
    for m, seed, routing in ((1, 4, "tail"), (17, 5, "trained"), (40, 6, "concentrated")):
        shape = MoeShape(m=m, k=184, n=36, experts=128, top_k=8)
        sets.append(moe_inputs(shape, seed=seed, device=device, weights=moe_weights(shape, 50 + seed, device),
                               routing=routing))  # fmt: skip
    assert (sets[0]["topk_ids"] == 127).any() and (sets[0]["topk_ids"] == 0).any()
    return sets
