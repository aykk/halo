"""control, built to fail: the plain argmax on every row, no gumbel noise. a harness that passes it is broken."""

import torch

TARGET = "vocab_pass"
NAME = "ctl-noise-free-vocab"
EXPECTED_FAILURE = "ids"


def run(inputs: dict, state) -> dict:
    logits = inputs["logits"]
    sampled = logits.argmax(dim=-1)
    chosen = logits.gather(1, sampled.unsqueeze(1))
    logprob = (chosen.double() - torch.logsumexp(logits.double(), dim=-1, keepdim=True)).squeeze(1).float()
    return {"sampled": sampled, "logprob": logprob, "rank": (logits >= chosen).sum(dim=-1)}
