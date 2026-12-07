"""triton kernels the harness's selftest runs, kept at module level as triton's jit needs."""

import torch
import triton
import triton.language as tl
from triton_noise import murmur3_uniform32


@triton.jit
def _uniform_kernel(seed_ptr, pos_ptr, out_ptr, vocab, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    u = murmur3_uniform32(tl.load(seed_ptr + row), tl.load(pos_ptr + row), offsets)
    tl.store(out_ptr + row * vocab + offsets, u, mask=offsets < vocab)


def triton_uniform(seeds: torch.Tensor, pos: torch.Tensor, vocab: int, block: int = 512) -> torch.Tensor:
    """vllm's murmur3 uniforms for every (row, token id), through triton_noise."""
    out = torch.empty(seeds.shape[0], vocab, dtype=torch.float32, device=seeds.device)
    _uniform_kernel[(seeds.shape[0], triton.cdiv(vocab, block))](seeds, pos, out, vocab, BLOCK=block)
    return out
