"""the read ceiling for the expert block's access pattern: how fast this gpu can read each hit expert's weights once.

a triton kernel reads w13 and then w2 of every expert the step's routing hits, each in large coalesced chunks, and sums
what it reads so nothing is skipped. the best of a small sweep of chunk shapes is the ceiling a decode moe kernel can
approach; a contiguous read of the same bytes is reported beside it. this replaces an assumed fraction of hbm with a
measured one in SWARM.md's round 0 decision rule.
"""

import torch
import triton
import triton.language as tl

SWEEP = [{"BLOCK": b, "ITERS": i, "num_warps": w} for b in (1024, 2048, 4096) for i in (4, 8, 16) for w in (4, 8)]


@triton.jit
def _read_experts(w_ptr, ids_ptr, out_ptr, expert_elems, chunks, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    slot = tl.program_id(0)
    chunk = tl.program_id(1)
    expert = tl.load(ids_ptr + slot).to(tl.int64)
    base = w_ptr + expert * expert_elems
    start = chunk.to(tl.int64) * BLOCK * ITERS
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for step in range(ITERS):
        offsets = start + step * BLOCK + tl.arange(0, BLOCK)
        acc += tl.load(base + offsets, mask=offsets < expert_elems, other=0.0).to(tl.float32)
    tl.store(out_ptr + slot * chunks + chunk, tl.sum(acc, axis=0))


def read_experts(weights: torch.Tensor, ids: torch.Tensor, BLOCK: int, ITERS: int, num_warps: int) -> torch.Tensor:
    """the sum of each listed expert's slice of weights [E, ...], read once in chunks of BLOCK x ITERS elements."""
    expert_elems = weights[0].numel()
    chunks = triton.cdiv(expert_elems, BLOCK * ITERS)
    out = torch.empty(ids.numel() * chunks, dtype=torch.float32, device=weights.device)
    _read_experts[(ids.numel(), chunks)](weights, ids, out, expert_elems, chunks, BLOCK=BLOCK, ITERS=ITERS,
                                         num_warps=num_warps)  # fmt: skip
    return out


def read_step(
    w13: torch.Tensor, w2: torch.Tensor, ids: torch.Tensor, config: dict
) -> tuple[torch.Tensor, torch.Tensor]:
    return read_experts(w13, ids, **config), read_experts(w2, ids, **config)


def check(w13: torch.Tensor, w2: torch.Tensor, ids: torch.Tensor, config: dict) -> bool:
    """the kernel read every byte: its sums equal torch's over the same experts."""
    first, second = read_step(w13, w2, ids, config)
    want = w13[ids.long()].float().sum() + w2[ids.long()].float().sum()
    got = first.double().sum() + second.double().sum()
    return bool(torch.isclose(got, want.double(), rtol=1e-4, atol=1e-2))
