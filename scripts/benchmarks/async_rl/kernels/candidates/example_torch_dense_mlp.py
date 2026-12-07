"""example for dense_mlp: gate_up, gelu_tanh(gate) * up and down in torch with stock's bf16 roundings. a starting point
and a check that the harness takes a dense mlp candidate, not a contender."""

import torch

TARGET = "dense_mlp"
NAME = "example-torch-dense-mlp"
BUILDS_ON = ["vLLM v0.32.0's Gemma4MLP: MergedColumnParallelLinear gate_up, GeluAndMul(approximate='tanh'), down"]


def run(inputs: dict, state) -> torch.Tensor:
    x, w13, w2 = inputs["x"], inputs["w13"], inputs["w2"]
    n = w2.shape[1]
    h = torch.nn.functional.linear(x, w13)
    gate = torch.nn.functional.gelu(h[:, :n].float(), approximate="tanh").to(torch.bfloat16).float()
    a = (gate * h[:, n:].float()).to(torch.bfloat16)
    return torch.nn.functional.linear(a, w2)
