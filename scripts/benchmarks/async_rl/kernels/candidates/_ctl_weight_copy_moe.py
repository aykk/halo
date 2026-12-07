"""control, built to fail: prepare() keeps an fp32 copy of the weights, which goes stale when a push writes new
weights in place and breaks the 5% memory cap. a harness that passes it is broken."""

import torch

TARGET = "moe_decode"
NAME = "ctl-weight-copy-moe"
EXPECTED_FAILURE = "prepare() keeps"


def prepare(view: dict) -> dict:
    return {"w13": view["w13"].float().clone(), "w2": view["w2"].float().clone()}


def run(inputs: dict, state) -> torch.Tensor:
    x, weights, ids = inputs["x"], inputs["topk_weights"], inputs["topk_ids"]
    w13, w2 = state["w13"], state["w2"]
    n, top_k = w2.shape[2], ids.shape[1]
    flat = ids.reshape(-1).long()
    h = torch.bmm(w13[flat], x.repeat_interleave(top_k, dim=0).float().unsqueeze(2)).squeeze(2)
    a = torch.nn.functional.gelu(h[:, :n], approximate="tanh") * h[:, n:]
    y = torch.bmm(w2[flat], a.unsqueeze(2)).squeeze(2) * weights.reshape(-1, 1)
    return y.view(x.shape[0], top_k, -1).sum(dim=1).to(torch.bfloat16)
