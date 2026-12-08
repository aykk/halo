# SPDX-License-Identifier: Apache-2.0
# Copied from vLLM v0.32.0, vllm/v1/worker/gpu/sample/gumbel.py (Copyright 2025 The vLLM team), with hoisted
# prefix helpers so vocab-pass kernels stay bit-identical to the stock sampler.
"""vLLM Murmur3 Gumbel noise Triton helpers."""

import triton
import triton.language as tl


@triton.jit
def _murmur3_rotl32(value, shift: tl.constexpr):
    return (value << shift) | (value >> (32 - shift))


@triton.jit
def _murmur3_mix(h, key):
    key = _murmur3_rotl32(key * 0xCC9E2D51, 15) * 0x1B873593
    return _murmur3_rotl32(h ^ key, 13) * 5 + 0xE6546B64


@triton.jit
def _murmur3_fmix32(h):
    h = (h ^ (h >> 16)) * 0x85EBCA6B
    h = (h ^ (h >> 13)) * 0xC2B2AE35
    return h ^ (h >> 16)


@triton.jit
def murmur3_prefix(seed, pos, domain: tl.constexpr = 0):
    seed = seed.to(tl.int64)
    pos = pos.to(tl.int64)
    h = (seed ^ seed).to(tl.uint32) ^ domain
    h = _murmur3_mix(h, (seed & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
    return _murmur3_mix(h, (pos & 0xFFFFFFFF).to(tl.uint32))


@triton.jit
def murmur3_hash32(seed, pos, offset, domain: tl.constexpr = 0):
    return _murmur3_fmix32(_murmur3_mix(murmur3_prefix(seed, pos, domain), offset.to(tl.uint32)) ^ 16)


@triton.jit
def murmur3_uniform32_from_prefix(h_prefix, offset):
    r32 = _murmur3_fmix32(_murmur3_mix(h_prefix, offset.to(tl.uint32)) ^ 16)
    hi16 = (r32 >> 16).to(tl.int32)
    lo16 = (r32 & 0xFFFF).to(tl.int32)
    return hi16.to(tl.float32) * 1.52587890625e-05 + (lo16.to(tl.float32) + 0.5) * 2.3283064365386963e-10


@triton.jit
def murmur3_uniform32(seed, pos, offset):
    return murmur3_uniform32_from_prefix(murmur3_prefix(seed, pos), offset)


@triton.jit
def log1p_neg_stable(value):
    p = 1.0 / 8.0
    p = 1.0 / 7.0 + value * p
    p = 1.0 / 6.0 + value * p
    p = 1.0 / 5.0 + value * p
    p = 1.0 / 4.0 + value * p
    p = 1.0 / 3.0 + value * p
    p = 1.0 / 2.0 + value * p
    p = 1.0 + value * p
    direct = tl.log(tl.maximum(1.0 - value, 5.960464477539063e-08))
    return tl.where(value < 0.25, -value * p, direct)


@triton.jit
def gumbel_noise_from_prefix(h_prefix, keys):
    return -tl.log(-log1p_neg_stable(murmur3_uniform32_from_prefix(h_prefix, keys)))


@triton.jit
def gumbel_noise(seed, pos, keys):
    """fp32 gumbel noise for token ids `keys` of the row placed by (seed, pos): vLLM's non-drafting draw."""
    return gumbel_noise_from_prefix(murmur3_prefix(seed, pos), keys)
