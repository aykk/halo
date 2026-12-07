# d3_splitk_tma: d3_splitk's split-k with the tiles moved by tma boxes (D3 dense-splitk, run 20261206-224230 pass 2)

Key: `dense_decode|split-k|tma-boxes-pdl-sum`. File `candidates/d3_splitk_tma.py`, NAME `d3-split-k-tma`. Seam:
d3_splitk's grid and sum launch with d1_tma's per-slab descriptors.

## What changes from d3_splitk

Same plan (R row slabs x S k splits <= 132 programs, S from x_cap / split / min_k / bn_max), same fp32 partials and
fixed-order sum launch with pdl, same CONFIGS keys and values (minus evict: a bulk tensor copy takes no eviction hint),
so each config compares one to one with d3_splitk's. The tiles reach shared memory as d1_tma's do: each program builds a
device-side descriptor over its own slab ([rows, k]: box rows past the slab are zero-filled, never fetched) and one over
x ([m, k]), 256 B of scratch per program from a torch allocator set per launch; each k step is one bulk copy per
operand, issued by one thread, completed on an mbarrier.

A descriptor runs only where it is exact on hopper (16-byte aligned bases and strides, k a whole number of boxes). BK
is bk, bk / 2 or bk / 4 (at least 32), the widest that divides k, with the depth scaled by bk / BK to keep the bytes in
flight: down (k = 1056 = 33 x 32) streams 32-wide boxes, 20 deep; the other five shapes stream 64-wide boxes (128 in
config 5). Any shape with no exact box (k % 32 != 0) takes the masked pointer path.

## Arithmetic (m = 30, CONFIGS[0])

Bytes, programs and launches are d3_splitk's: 1,683,249,920 B moved a step, 774.8 MB of x from l2 (d1_slab
2,156.8 MB), 121.3 MB of fp32 partials each way, 240 launches a step (120 at m = 8). Same model: 713-742 us =
1.22x-1.27x stock with a 0.5 us pdl sum, 0.98x-1.01x if the sum costs 2 us. What it adds: whether bulk copies hold more bytes in flight than
cp.async at the same depth once x traffic is cut (registers 44-62 at m = 30 against d3_splitk's 56-92).

| shape | BK | depth | regs (m = 30) | shared | bulk copies in the build |
|---|---|---|---|---|---|
| qkv_sliding, o_sliding, o_global, gate_up | 64 | 10 | 44 (qkv, o) / 45 | 122,960 | 20 |
| qk_global | 64 | 10 | 62 | 204,880 | 20 |
| down | 32 | 20 | 44 | 123,040 | 40 |

## Checks

- harness check: all 6 configs PASS; the cpu fixtures reach the descriptor path at k = 352 (BK 32) and k = 128
  (BK 64 / 128) and the pointer path at k = 176.
- By hand under the interpreter at the six real shapes, m = 1, 30 and 64, configs 0 and 5: rel_l2 to fp32 truth equals
  the rne-rounded fp32 product's to 1e-6, descriptor path at every shape (down at BK 32).
- By hand for sm_90 with the bench's 16-divisibility, every specialization of m = 1..64 x six shapes x six configs:
  81 kernels, 0 errors, 0 spills, at most 204,960 B shared.

## Risks

- d3_splitk's (sum launch cost, partial write-back, launch_pdl under capture).
- triton.set_allocator inside run() sets the process's allocator (d1_tma and s6_tma_* do the same).
- Device-side descriptor creation (a 128 B global write and a fence per descriptor) adds a fixed cost at each program's
  start.
