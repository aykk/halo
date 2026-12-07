"""example for dense_decode: stock's own call, torch.nn.functional.linear. a starting point and a check that the harness
takes a dense candidate, not a contender."""

import torch

TARGET = "dense_decode"
NAME = "example-torch-dense"
BUILDS_ON = ["torch.nn.functional.linear, which vLLM v0.32.0's UnquantizedLinearMethod calls"]


def run(inputs: dict, state) -> torch.Tensor:
    return torch.nn.functional.linear(inputs["x"], inputs["w"])
