"""template for a breaker case (files starting with _ are skipped). copy it to cases/<name>.py.

a case is inputs the server can send that a careless kernel gets wrong. the harness validates every case against the
contract first (validate() in harness.py) and refuses one that breaks it, so a case can only fail a kernel that is
wrong. keep cases small: check runs them through triton's cpu interpreter.
"""

import torch
from inputs import moe_inputs, moe_weights
from shapes import MoeShape

TARGET = "moe_decode"  # or "vocab_pass"
NAME = "template-every-token-on-expert-127"


def build(device: str) -> list[dict]:
    shape = MoeShape(m=5, k=176, n=44, experts=128, top_k=8)
    inputs = moe_inputs(shape, seed=1, device=device, weights=moe_weights(shape, 2, device), routing="tail")
    assert (inputs["topk_ids"] == 127).any(dim=1).all()
    return [inputs, inputs | {"x": torch.zeros_like(inputs["x"])}]
