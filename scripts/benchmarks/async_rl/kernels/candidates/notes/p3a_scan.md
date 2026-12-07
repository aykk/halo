# p3a_scan: no-sort scan under pdl, one-pass wide branch, w2 prefetch before the wait, tiles from m

Key: `moe_decode|no-sort-scan|pdl-prefetch-mtiles`. File: `candidates/p3a_scan.py`. Agent: P3A (moe-tune), pass 3 of
run 20261206-224230. Base: `s5_swapscan_pdl.py` (pass 2's fastest at m = 8 / 30 / 32: config 2 measured 1.047 / 1.021 /
1.029, but 0.948 at m = 64).

## What changed against s5_swapscan_pdl, and why each should move the number

1. **One pass for a heavy expert (the m = 64 fix).** The bench's trained routing gives 2 or 3 experts 17 to 32 routes at
   m = 64 (CPU draw of the same generator: max count 21 / 32 / 32 / 29 / 21 / 23 over six seeds; 0 above 16 at m = 30
   and 32). s5_swapscan_pdl's down kernel looped over 16-route tiles, so such an expert's program streamed its 180 KB of
   w2 rows twice, one after the other: a straggler of about one extra program time. Measured, s5_swapscan_pdl config 2
   sits 14.7 us above its own m = 8 -> 30 line at m = 64 (178.6 us against 163.9); s4_swapab, which splits a heavy
   expert into adjacent 16-pair blocks, sits 5.2 us above its line. Here both gemms send a count above `bm` (16) to a
   branch of `bm_l` = 32 route columns that streams the weights once; a loop of 32-route passes is left only for counts
   above 32 (only contrived routings: the hot8 and concentrated cases). The branch's tiles (gate/up `bk_l` 128 at
   `s1l` stages, down `bo_l` 32 rows at `s2l` stages) are chosen per config so its shared memory stays inside the main
   branch's occupancy step (table below).
2. **Tiles from m.** run() takes the lo keys for m <= `m_split` (32) and the `_hi` keys above, from x's shape only. Each
   set names gate/up `bh, bk, s1, warps1` and down `bo, tiles2, s2, warps2`. Both are compiled by the check: the CPU
   fixtures run m = 1, 8, 31 (lo) and the breaker cases m = 17 (lo) and 33, 40, 63, 64 (hi). The six configs list the
   same set for both regimes, each a different hypothesis, so the round ranks six sets at m <= 32 and the same six at
   m = 48 / 64 separately; since the two regimes run disjoint code paths, the best lo set and the best hi set combine
   into one config whose every row the round has already timed.
3. **The k mask is always applied** (s5's `EVEN_K` constexpr is gone). With a constexpr that depends on k, a bk = 256 set
   would compile only the masked variant in the hi regime (the hi cases run k = 128 and 184), while the bench runs the
   unmasked one. Without it every specialization the bench runs is one the check built. At k = 2816 (a multiple of 16)
   the mask is constant over 16 elements, so the loads stay 16 bytes wide.
4. **w2 prefetch before the wait (`pre` = 1).** In the down kernel the expert is the program id and the routes and routed
   weights come from the inputs, so a program knows its first w2 tile before launch 1 finishes; w2 is not written in the
   call. The first step's [bo, 384] rows load into registers before `griddepcontrol.wait`; only the activation load and
   the first mma wait. The programs launch 2 places during launch 1's tail (all launch-1 programs have started by then)
   therefore stream about one tile each while launch 1 drains: at 2 programs per SM, 264 x 45 KB = 11.9 MB, about 3 us of
   the weight stream moved into the tail.
5. **Slot sum unrolled** over `TOPK` = 8 (`tl.static_range`): the eight y loads of a token's row segment do not depend
   on the sum and are issued together; s5's runtime loop over `top_k` waited out one L2 round trip per slot. The fp32
   adds keep slot order; a slot at or past top_k adds nothing (`tl.where`, so no -0.0 + 0.0 change).

## Data flow at m = 30 (k = 2816, n = 352, e = 128, top-8; the bench's m = 30 draw hits 85 experts, 506.3 MB)

1. `_p3a_gate_up_kernel`, grid (cdiv(352, bh), 128): bh 32 -> 1408 programs, 935 live (85 x 11), 473 idle that end after
   the scan (one masked [64, 8] int32 load of the ids, 2 KB from L2). A live program streams 32 gate rows and the
   matching 32 up rows: 64 x 5632 B = 360,448 B, 22 steps of a [64, 128] tile (16 KB, 256 B per row) against the
   [128, 16] gathered x columns (only live columns are fetched: 240 routes x 5.6 KB x 11 = 14.9 MB of L2 reads over the
   launch). One wgmma m64 n16 per step; the epilogue rounds gate and up, takes the gelu, multiplies, stores bf16 act.
   bh 16 (configs 2, 5): 22 programs an expert, 180 KB each, mma.sync m16.
2. `_p3a_down_kernel`, grid (cdiv(2816, bo x tiles2), 128): bo 64 x 4 -> 1408 programs, 935 live, each 256 whole rows of
   w2[e] (180,224 B) in 4 steps of one contiguous 45 KB run, against the [384, 16] activation columns loaded once.
   Launched with launch_pdl: launch_dependents, the scan, the routed weights and (pre) the first tile run before the
   wait.
3. `_p3a_slot_sum_kernel`, grid (30, 6): eight y rows per token summed in fp32, rounded once. launch_pdl; waits first.

Extra HBM traffic: act 0.17 MB and y 1.35 MB written and read (L2-resident), out 0.17 MB: about 0.6%.

At m = 64 (601 MB, 101 experts): 1111 live programs a gemm, 297 idle; 2 or 3 experts on the wide branch.

## Compiled for sm_90 (triton.compile with the bench's 16-divisibility on pointers, n, k and strides; ptxas 13.4 -v)

| config | gate/up shared, regs, per SM | down shared, regs, per SM |
|---|---|---|
| 0: bh 32 bk 128 s1 5 / bo 64 t 4 s2 2 | 100 KB, 141, 2 | 110 KB, 189, 2 |
| 1: bh 32 bk 128 s1 3 / bo 64 t 4 s2 2 | 72 KB, 139, 3 | 110 KB, 189, 2 |
| 2: bh 16 bk 256 s1 3 / bo 64 t 4 s2 2 | 48 KB, 126, 4 | 110 KB, 189, 2 |
| 3: bh 32 bk 128 s1 3 / bo 64 t 2 s2 2 | 72 KB, 139, 3 | 74 KB, 193, 2 |
| 4: bh 32 bk 128 s1 3 / bo 32 t 8 s2 2 | 72 KB, 139, 3 | 74 KB, 168, 3 |
| 5: bh 16 bk 128 s1 4 / bo 64 t 4 s2 2 | 48 KB, 124, 4 | 110 KB, 189, 2 |

0 spills everywhere. The wide branch sets the gate/up figure in configs 1, 3, 4 (72 KB, still 3 per SM) and 5; the
two branches share one allocation (the larger). Without the prefetch config 0's down takes 153 registers (same 2 per
SM, shared memory binds). The harness's own compile check passes no divisibility hints, so its figures are lower.

## Why each config is there

- 0: s5_swapscan_pdl config 2's tiles everywhere. At m <= 32 it measures the prefetch and the unrolled slot sum on the
  measured winner; at m = 48 / 64 it measures the wide branch against s5_swapscan_pdl config 2's 0.948.
- 1: gate/up at 3 stages, 3 programs per SM. Stock's tuned table (BLOCK_N 64, BLOCK_K 128, 3 stages) and s4_swapab's
  best both run this tile shape at 3 stages; s4_swapab's stages 4/3 -> 3/2 gained 3.1% at m = 30. s5 never measured
  s1 < 5 at bk 128. Fits: s4_swapab streams at 4.03 TB/s at the margin, s5_swapscan_pdl at 3.94.
- 2: 512-byte row segments: bh 16, bk 256, 4 per SM. The read ceiling (91%) is measured on contiguous runs; gate/up
  reads 256 B per row per step, and bk 64 (128 B) lost 2% to bk 128 in s5_swapscan.
- 5: bh 16 at bk 128, 4 per SM: with 1 and 2 it separates segment length from program size and occupancy.
- 3: 2-step down programs (22 an expert): a shorter launch-2 tail at 2 per SM, and the prefetched tile is half of each
  first-wave program.
- 4: s4_swapab config 2's down (32-row steps, 8 steps, 2 stages: 3 per SM here), the set that held 0.990 at m = 64.

## Arithmetic (tuned stock 86.3 / 142.8 / 152.9 / 169.3 us at m = 8 / 30 / 32 / 64; the cut needs 136.0 / 145.6 us at
m = 30 / 32 and, weighted as much, about 161 us at m = 64)

Fits through the measured m = 8 and m = 30 rows (us = fixed + bytes / marginal bandwidth):
- s5_swapscan_pdl config 2: 11.5 us + bytes / 3.94 TB/s (82% of HBM at the margin); it predicts 150.2 us at m = 32
  (148.6 measured) and 163.9 at m = 64 (178.6 measured).
- s4_swapab config 2: 16.9 us + bytes / 4.03 TB/s (84%).

Expected, config 0: the prefetch and the slot sum take 1 to 4 us off the fixed part (2.5 central); the wide branch
takes m = 64 back to its line: 137.4 / 146.1 / 163.5 us at m = 30 / 32 / 64 (1.039 / 1.047 / 1.035; 76.7%, 78.1%,
76.5% of HBM).
Config 1 if gate/up at 3 per SM reaches s4_swapab's marginal 4.03 TB/s: 9.0 + 125.6 = 134.6 us at m = 30 (1.061,
78.4% of HBM), 144.8 at m = 32 (1.056), 158.1 at m = 64 (1.071, 79.2%), 78.4 at m = 8 (1.10). The read ceiling bounds
any config at 506.3 MB / 4.37 TB/s + 9 = 124.9 us at m = 30 (1.14x) and 146.5 at m = 64 (1.16x).

## Exactness

- Same arithmetic as s5_swapscan_pdl: bf16 mma with fp32 sums compiled (tf32 on widened tiles under the interpreter,
  exact for bf16), stock's four roundings (RNE on the fp32 bits), slot sum in fp32 in slot order. bk 256 and bh 16
  change only the order of fp32 partial sums inside a k step.
- CPU against `moe_decode_stock_roundings` (configs 0, 2, 4): max |diff| 0 at m = 8 trained, 7.6e-6 / 6.1e-5 / 0 at
  m = 31 trained (largest |ref| 0.056), 0 at m = 40 concentrated (count 40: the gate/up and down 32-route loops) and 0
  at m = 24 trained (count 20: one wide pass).
- Every (token, slot) is written once to act and y on every call, whichever branch its expert takes (the wide branch's
  route tiles partition ranks 0 .. count - 1). Nothing persists between calls; prepare() is absent (state 0 bytes).
- Graph safety: grids and allocations from shapes; the idle exit, the count branch and the route loops are device
  control flow; the tile set is a host choice on x.shape[0]. No atomics, no host sync, no waiting between programs
  beyond griddepcontrol.wait on the previous grid.
- int32: expert bases int64; offsets inside one expert below 2n x k = 1,982,464 and k x n = 991,232 (asserted).

## Risks

- The prefetch holds a [64, 384] bf16 tile in registers across the wait (189 registers, no spill); if the GPU shows
  no gain, config 0 against s5_swapscan_pdl config 2 says so at m <= 32.
- PDL is GPU-only; the CPU check runs the kernels without the instructions (as in s5_swapscan_pdl).
- The scan and the two branches cost registers (gate/up 124-141, down 168-193 against s4-style kernels' 48 / 76), so
  the down kernel stays at 2 programs per SM in most configs.
