"""control, built to fail: SiLU in place of GELU-tanh. a harness that passes it is broken."""

import torch

TARGET = "moe_decode"
NAME = "ctl-silu-moe"
EXPECTED_FAILURE = "rel_l2"


def run(inputs: dict, state) -> torch.Tensor:
    x, w13, w2 = inputs["x"], inputs["w13"], inputs["w2"]
    weights, ids = inputs["topk_weights"], inputs["topk_ids"]
    n, top_k = w2.shape[2], ids.shape[1]
    flat = ids.reshape(-1).long()
    h = torch.bmm(w13[flat].float(), x.repeat_interleave(top_k, dim=0).float().unsqueeze(2)).squeeze(2)
    a = torch.nn.functional.silu(h[:, :n]) * h[:, n:]
    y = torch.bmm(w2[flat].float(), a.unsqueeze(2)).squeeze(2) * weights.reshape(-1, 1)
    return y.view(x.shape[0], top_k, -1).sum(dim=1).to(torch.bfloat16)
