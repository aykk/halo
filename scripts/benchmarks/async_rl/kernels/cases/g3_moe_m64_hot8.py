"""decode batches at the top of the contract: m = 64, 63 and 33.

m = 64 and m = 33 send every token to the same 8 experts (0, 1, 2, 63, 64, 125, 126 and 127), each token's slots a
rotation of them, so every hot expert draws 64 (or 33) tokens and shows up in every slot position, while 120 experts
stay idle. m * top_k is 512 and 264 (pairs), past 256; an expert's token count is past 32 and is not a multiple of
16 at m = 33. m = 63 uses the trained routing, a ragged last token tile.
"""

import torch
from inputs import moe_inputs, moe_weights
from shapes import MoeShape

TARGET = "moe_decode"
NAME = "g3-moe-m64-hot8"

HOT = (127, 0, 64, 1, 126, 63, 2, 125)


def hot_routing(inputs: dict, seed: int) -> dict:
    """every token on the HOT experts, slots rotated per token; positive routed weights summing to one per token."""
    m, top_k = inputs["topk_ids"].shape
    g = torch.Generator().manual_seed(seed)
    hot = torch.tensor(HOT, dtype=torch.int32)
    ids = torch.stack([hot.roll(t % top_k) for t in range(m)])
    weights = torch.rand(m, top_k, generator=g) + 0.05
    weights = weights / weights.sum(dim=1, keepdim=True)
    device = inputs["x"].device
    return inputs | {"topk_ids": ids.to(device), "topk_weights": weights.float().to(device)}


def build(device: str) -> list[dict]:
    sets = []
    for m, seed, routing in ((64, 1, "hot"), (63, 2, "trained"), (33, 3, "hot")):
        shape = MoeShape(m=m, k=128, n=32, experts=128, top_k=8)
        inputs = moe_inputs(shape, seed=seed, device=device, weights=moe_weights(shape, 40 + seed, device))
        sets.append(hot_routing(inputs, seed) if routing == "hot" else inputs)
    return sets
