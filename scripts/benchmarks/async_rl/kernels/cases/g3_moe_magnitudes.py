"""activation and routing magnitudes the fixtures never reach.

#0: x scaled by 64, so gate values reach about +-60 and the tanh of the gelu saturates on both sides; a tanh written
as (e^2z - 1) / (e^2z + 1) overflows to nan there.
#1: two tokens' x scaled by 2^18, so the gemm1 outputs pass 65504: an fp16 intermediate overflows to inf (bf16 and
fp32 do not); the other tokens stay at unit scale.
#2: routed weights with zeros: one token with all 8 weights 0 (its output row is exactly 0), one with a single
nonzero slot, one whose weights sum to 3; one token's x is all zeros.
#3: every x is zero, so every output element must be exactly 0 (an unwritten output element fails).
the scalings are powers of two, exact in bf16.
"""

import torch
from inputs import moe_inputs, moe_weights
from shapes import MoeShape

TARGET = "moe_decode"
NAME = "g3-moe-magnitudes"


def build(device: str) -> list[dict]:
    shape = MoeShape(m=6, k=176, n=44, experts=16, top_k=8)
    weights = moe_weights(shape, 61, device)
    base = moe_inputs(shape, seed=7, device=device, weights=weights)
    x = base["x"]

    wide = base | {"x": x * 64.0}

    huge_x = x.clone()
    huge_x[1:3] = huge_x[1:3] * 2.0**18
    huge = moe_inputs(shape, seed=8, device=device, weights=weights) | {"x": huge_x}

    routed = base["topk_weights"].clone()
    routed[0] = 0.0
    routed[1] = 0.0
    routed[1, 3] = 1.0
    routed[2] = routed[2] / routed[2].sum() * 3.0
    zero_row = x.clone()
    zero_row[4] = 0.0
    zeros = base | {"x": zero_row, "topk_weights": routed}

    silent = base | {"x": torch.zeros_like(x)}
    return [wide, huge, zeros, silent]
