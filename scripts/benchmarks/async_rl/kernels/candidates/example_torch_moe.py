"""harness example, not a contender: the expert block in plain torch, gathering each (token, slot)'s expert weights."""

import torch

TARGET = "moe_decode"
NAME = "example-torch-moe"
BUILDS_ON: list[str] = []
CONFIGS: list[dict] = [{}]


def run(inputs: dict, state) -> torch.Tensor:
    x, w13, w2 = inputs["x"], inputs["w13"], inputs["w2"]
    weights, ids = inputs["topk_weights"], inputs["topk_ids"]
    rows, width = x.shape
    n, top_k = w2.shape[2], ids.shape[1]
    flat = ids.reshape(-1).long()
    repeated = x.repeat_interleave(top_k, dim=0).unsqueeze(2)
    h = torch.bmm(w13[flat].float(), repeated.float()).squeeze(2).to(torch.bfloat16).float()
    a = (torch.nn.functional.gelu(h[:, :n], approximate="tanh") * h[:, n:]).to(torch.bfloat16)
    y = torch.bmm(w2[flat].float(), a.float().unsqueeze(2)).squeeze(2) * weights.reshape(-1, 1)
    return y.to(torch.bfloat16).float().view(rows, top_k, width).sum(dim=1).to(torch.bfloat16)
