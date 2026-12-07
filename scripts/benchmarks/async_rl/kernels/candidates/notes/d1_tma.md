# d1_tma: d1_slab's row slabs with the tiles moved by tma boxes (D1 dense-skinny, run 20261206-224230 pass 2)

Key: `dense_decode|row-slab|tma-boxes`. File `candidates/d1_tma.py`, NAME `d1-row-slab-tma`.

## What changes from d1_slab

Same grid (P = 132 equal row slabs, full k, one launch), same bf16 mma into a [BN, MP] fp32 accumulator (weight rows on
the mma's wide side), same single rne bf16 store. The tiles reach shared memory differently: each program builds two
device-side descriptors (256 B of scratch per program, from a torch allocator set per launch):

- over its own slab, shape [rows, k]: the [BN, BK] box's rows past the slab are out of bounds, so the hardware
  zero-fills them and fetches nothing (a descriptor over all of w would fetch BN - rows rows of the next slab: 45% more
  bytes at n = 2816, where slabs hold 21-22 rows of a 32-row box);
- over x, shape [m, k]: rows past m likewise.

Each k step is one bulk tensor copy per tile, issued by one thread and completed on an mbarrier, num_stages deep. The
sm_90 build drops from 119 registers (d1_slab, cp.async with per-thread addresses and masks) to 40 at the qkv slab.

The descriptor path runs only where it is exact on hopper: 16-byte aligned bases and strides (k % 8 == 0) and a whole
number of k boxes (k % BK == 0; vllm's fused_moe drops descriptors otherwise, since tl.dot on a partial box
miscompiles). At BK = 256 that is five of the six bench shapes; down (k = 1056 = 4.125 x 256) and any other shape run the
same kernel with masked cp.async pointer loads.

## Arithmetic (m = 30, CONFIGS[0])

Bytes, programs and launches are d1_slab's: 1,683,249,920 B a step (350.7 us at 4.8 TB/s), 132 programs per call, 1
launch per call, 120 a step. Same model: 240 us of per-launch cost + 412.6 us at 85% = 653 us = 1.38x stock's 902 us;
783 us = 1.15x if the l2 caps weights plus x (2,156,774,400 B of x a step) at ~7 TB/s. Expected 1.15x to 1.38x. What
it measures beside d1_slab: whether bulk copies keep more bytes in flight per sm than cp.async at the same depth.

| shape | descriptor | BN | depth | regs | bulk copies in the build |
|---|---|---|---|---|---|
| qkv_sliding, o_sliding, o_global | yes | 32 | 6 | 40 | 12 |
| qk_global | yes | 64 | 4 | 42 (wgmma) | 8 |
| gate_up | yes | 16 | 8 | 32 | 16 |
| down | no (cp.async) | 32 | 6 | 119 | 0 |

## Checks

- harness check: all 3 configs PASS (the cpu fixtures reach the descriptor path at k = 128 with bk 128).
- By hand under the interpreter at the six real shapes, m = 1, 30, 64, every config: rel_l2 to fp32 truth equals the
  rne-rounded exact product's to 2e-5, the descriptor path included (slabs of 16-35 rows in 16/32/64-row boxes).
- By hand for sm_90 with the bench's 16-divisibility, every specialization of m = 1..64 x six shapes x three configs
  (25): at most 204,880 B shared, spills at most 12 B (two pointer-path specializations).

## Risks

- triton.set_allocator inside run() sets the process's allocator (s6_tma_* do the same).
- The box's inner extent is 512 B at BK = 256; the build's choice of shared layout for it (swizzle or not) decides bank
  conflicts on the mma reads, which only the gpu shows.
- The gpu image's Triton must support device-side descriptors on sm_90 (vllm 0.32.0's own fused_moe uses them).
