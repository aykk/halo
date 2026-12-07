# p5m_bh64: affine BH=64 dual-WGMMA gate/up (6 slabs/expert, exact 2.00 waves at M=30)

Key: `moe_decode|padded-swap-ab|bh64-dualwgmma-pdl`. File: `candidates/p5m_bh64.py`. Base: `p3a_padpdl.py`
(CONFIRMED CONFIGS[1]: 79.49 / 137.44 / 141.91 / 167.66 us, 1.004 / 1.054 / 1.059 / 1.035x tuned stock at
M = 8 / 30 / 32 / 64, 79.38% HBM at M = 30).

## Changes over p3a_padpdl

1. **Affine `BH=64` dual-WGMMA gate/up (`_p5h_gate_up_sort_kernel` / `_p5h_gate_up_bkt_kernel`).**
   Instead of stacking `[32 gate; 32 up]` via `tl.where` row indirection (`cdiv(352, 32) = 11` slabs/expert -> 968 live
   CTAs = 2.44 waves at M=30 with a 44%-full tail wave), each CTA processes 64 gate rows (`t*64..t*64+63`) and 64
   matching up rows (`N + t*64..N + t*64+63`) as two pure-affine contiguous weight streams (`wg_ptrs`, `wu_ptrs =
   wg_ptrs + N * stride_wn`) into separate fp32 accumulators `acc_g [64, 16]` and `acc_u [64, 16]`:
   - **Exact wave alignment:** `cdiv(352, 64) = 6` slabs/expert. At 2 CTAs/SM (`264` resident on H200's 132 SMs):
     M=30 (~88 hit experts) -> `6 * 88 = 528` CTAs = **2.00 exact waves**; M=8 (~43 hit experts) -> `6 * 43 = 258` CTAs
     = **0.98 exact waves (single wave!)**.
   - **-45% `x` L2 traffic:** each expert's `x` columns are read 6 times instead of 11, and each `[BK, 16]` `xt` tile
     loaded into shared memory is reused across two Hopper `wgmma.mma_async` (`m64n16k16`) operations.
   - **Zero `tl.where` row-index indirection and zero `reshape/permute/split` epilogue:** `acc_g` and `acc_u` feed
     directly into `_p5h_rne` and `gelu_tanh(gate) * up`.
   - **Unmasked-K interior loop:** splits `K` at `k_full = (K // BK) * BK` with loop-invariant `h_ok` mask on `wg/wu`
     and completely unmasked `xt` (dead slots clamped to `token = 0`), pipelining all 6 slabs identically with zero
     shared-memory duplication and zero `C7515` WGMMA serialization warnings.
2. **M-adaptive sort align (`c0..c4`) and parallel 128-CTA bucket-align (`c5`).**
   `c0..c4` adapt `PP` in `{64, 128, 256, 512}`; `c5` combines `BH=64` dual-WGMMA with 128-CTA parallel bucket-align.
3. **1-wave slot sum (`bc=1024, warps_s=8`)** paired with fast `BO=64` down (`tiles2=4` in `c0..c3, c5`; `tiles2=2` in `c4`).

## Data flow at M = 30 (K = 2816, N = 352, E = 128, top-8, ~88 hit experts = 523.7 MB)

1. Align (`c0..c4`): 1 CTA, `PP=256`, plain stream order (no `launch_pdl`). (`c5`: `grid=(128,)`, 1 warp/CTA.)
2. Gate/up: `grid=(6, 143)` = 858 CTAs (~528 live; `c5`: `grid=(6, 128, 1)` = 768 CTAs). Each live CTA streams 64 gate +
   64 up rows (720 KB of `w13[e]`) against `[K, 16]` `x` (90 KB from L2, shared across gate & up), writes `act[pair, 64]`.
   At `BK=128, s1=3`: 108 KB smem -> 2 CTAs/SM -> 264 resident -> **2.00 exact waves**.
3. Down: `grid=(11, 143)` (`c4`: `(22, 143)`), `BO=64, na=256, nb=128, s2=2`, 180 KB `w2[e]` per CTA, writes `y`.
4. Slot sum: `grid=(30, 3)` = 90 CTAs (8 warps, 0.68 waves), slot-ordered fp32 sum, 1 RNE store.

## Compiled for sm_90a (triton.compile with 16-divisibility, ptxas-blackwell 13.4 -v, 0 spills, 0 C7515 warnings)

| kernel | shared | regs | CTAs/SM |
|---|---:|---:|---:|
| gate_up sort BH=64 BK=128 s1=3 | 108 KB | 96 | 2 (2.00 waves @ M=30) |
| gate_up sort BH=64 BK=128 s1=2 | 72 KB | 126 | 3 |
| gate_up sort BH=64 BK=64 s1=5 | 90 KB | 64 | 2 (4 steps ahead) |
| gate_up sort BH=64 BK=64 s1=4 | 72 KB | 64 | 3 (3 steps ahead) |
| gate_up bkt BH=64 BK=128 s1=3 | 108 KB | 158 | 2 |
| down sort BO=64 s2=2 | 110 KB | 80 | 2 |
| slot_sum bc=1024 w=8 | 0 KB | 28 | 1 wave (90 CTAs) |

## Configs

- `c0`: `BH=64 BK=128 s1=3` (108 KB, 2 CTAs/SM -> exact 2.00 / 0.98 waves) + `BO=64x4` down + M-adaptive sort align
- `c1`: `BH=64 BK=128 s1=2` (72 KB, 3 CTAs/SM) + `BO=64x4` down + M-adaptive sort align
- `c2`: `BH=64 BK=64 s1=5` (90 KB, 2 CTAs/SM, 4 steps ahead, 64 regs) + `BO=64x4` down + M-adaptive sort align
- `c3`: `BH=64 BK=64 s1=4` (72 KB, 3 CTAs/SM, 3 steps ahead, 64 regs) + `BO=64x4` down + M-adaptive sort align
- `c4`: `BH=64 BK=128 s1=3` + shorter `BO=64x2` down (22 row groups for smaller launch-3 tail)
- `c5`: `BH=64 BK=128 s1=3` + parallel 128-CTA bucket-align (`grid=(6, 128, 1)` at M<=32, `n_blk=2` at M>32)

## Expected H200 arithmetic

Base: `p3a_padpdl c1` at 137.44 us (M=30, 79.38% HBM, 1.054x tuned stock 144.89 us) and 141.91 us (M=32, 1.059x).
- Eliminating gate/up's 0.44-wave tail (2.44 -> 2.00 waves) + 45% less `x` L2 traffic + zero `tl.where`/permute:
  -4.5 to -6.5 us on gate/up (and -7 us at M=8 via 0.98 single-wave quantization).
- M-adaptive align (`c0`: -1.5 to -2.0 us) or parallel bucket-align (`c5`: -3.0 to -3.5 us).
- 1-wave `bc=1024` slot sum: -0.5 to -1.0 us.
- Total at M=30: ~127.5-131.0 us (**83.3-85.6% HBM**, **1.106-1.136x tuned stock**); M=32: ~132.0-135.5 us
  (**1.109-1.139x**); M=8: ~70.0-72.0 us (**~1.11-1.14x**); M=64: ~160.5-162.5 us (**~1.068-1.081x**).

## Exactness & risks

- Exact stock math, bf16 MMA (tf32-widened under `TRITON_INTERPRET`), bit-exact RNE at stock's four points,
  deterministic fp32 slot sum, zero host syncs, CUDA-graph safe, `prepare()` absent (0 state bytes).
- Risk: the 6th slab (`t = 5`, rows `320..351`) has 32 live rows out of 64 (50% masked), representing 8.3% of gate/up
  compute (still fully pipelined at `STAGES`, so it finishes ahead of slabs `0..4`).
