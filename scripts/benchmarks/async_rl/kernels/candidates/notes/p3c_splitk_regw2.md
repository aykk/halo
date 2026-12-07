# p3c_splitk_regw2: three-launch split-k dense MLP whose down programs hold their w2 rows in registers

Key: `dense_mlp|split-k|w2-in-registers`. File: `candidates/p3c_splitk_regw2.py`. Agent: P3C `dense-mlp-climb`, pass 3
of run 20261206-224230. Launches 1 and 2 are `p3c_splitk_bands.py`'s without a prefetch (d2_splitk3's split-k gate/up
with token tiles from m; the combine with its S partial loads issued together). See that file's notes for what
round-pass-2d.json says about d2_splitk3.

## Why

After its wait, d2_splitk3's launch 3 streams 67,584 B of w2 (from l2 when prefetched, else hbm) and the activation
(m n 2 bytes) per program. Here a launch-3 program loads its w2 rows into registers before the wait, so after the wait
it reads only the activation:
- M = 30: 63,360 B a program after the wait, not 130,944; launch 3's reads after the wait 5.6 MB, not 11.5.
- M = 64: 135,168 B a program after the wait, not 202,752 (p3c_splitk_bands) or 2 x 135,168 over two token tiles
  (d2); 11.9 MB, not 17.8 or 23.8. The program loops over its token tiles with the same registers, so w2 is read once
  at any m. The bytes crossing l2 are the same as with a w2 prefetch; what moves is when w2 crosses (before the wait).

With `late`, launch 3's programs take their slots after launch 1 ends (launch 2 calls launch_dependents after its
wait), so their 5.9 MB of w2 loads come from hbm under launch 2 and the 2 -> 3 wait, not beside launch 1's w13 stream.

## Data flow (CONFIGS[0]: bh 32, bk 64, S 4, bo 32, np 1024, nt 64, 8 warps, late)

- Launch 1: grid (33, 4, cdiv(m, BT)), BT 16 / 32 / 64 from m (big_from 33), 90,112 B of w13 a program, fp32
  partials [4, m, 2112]. 48 / 64 / 38 registers, 73,728 / 98,304 / 61,440 B shared at BT 32 / 64 / 16.
- Launch 2: grid (cdiv(1056, BA), m), BA 256 (64 at m <= 16), eight partial loads at once, stock's roundings and the
  gelu, bf16 act [m, 1056]. 30 registers.
- Launch 3: grid (88,). Before the wait: w2 rows [32 o, 32 o + 32) over columns [0, 1024) as one [32, 1024] tile and
  [1024, 1088) as one [32, 64] tile (the 32 past n masked, never fetched): 67,584 B a program. After the wait, per token
  tile of BT3 (16 at m <= 16, else 32): one [1024, BT3] and one [64, BT3] activation load, two bf16 mma (mma.sync, 32
  rows), any columns past np + nt in a pipelined loop (none at n 1056 with np 1024), one rne bf16 store.
- sm_90 build with the bench's 16-divisibility (my own compile, CPU only, ptxas log), launch 3:
  - BO 32, 8 warps: 122 registers at BT3 32, 96 at 16; 139,264 / 104,448 B shared; no spills.
  - BO 32, 4 warps: 194 registers, no spills. BO 16, 8 warps: 114 registers, 104,448 B.
  - np 512, nt 32, 8 warps: 110 registers, 83,968 B; 78 and 71,680 at BT3 16.
  - In the PTX the w2 loads (17 ld.global, 16 of them v4) come before griddepcontrol.wait, the activation loads after.
- Without late (config 1) launch 3 sits beside launch 1 on every sm: 73,728 + 139,264 B shared, 6 K + 31 K registers.

## Arithmetic

Same bytes from hbm as p3c_splitk_bands (18,180,096 B at M = 30, 18,563,072 at 64) and the same l2-to-sm bytes (~31 MB
at M = 30, ~46 MB at M = 64; d2: ~64 MB at M = 64), but 5.9 MB of them (w2) cross before launch 3's wait.
- After launch 1 ends: the 1 -> 2 wait, launch 3's programs take slots, w2 lands in registers (5.9 MB, ~1.45 us at
  4.1 TB/s) under launch 2 and the 2 -> 3 wait, then 63 KB of activation a program (~0.6 us). Against p3c_splitk_bands
  config 0 that is about 0.3-0.5 us less at M = 30 and 0.6-1 us less at M = 64.
- M = 30 / 32: 10.4-12.0 us a call, 312-360 us a step, 1.65-1.90x stock, 31.6-36.4% of hbm.
- M = 64: 10.8-12.0 us a call, 324-360 us a step, 1.71-1.90x stock, 32-36% of hbm.

## Why each config

0. late, BO 32, 8 warps: the design.
1. Early: w2 loads into registers beside launch 1's stream (d2's timing for w2), so 0 against 1 measures whether w2
   in launch 1's window costs.
2. BO 16 (176 programs, 33.8 KB of w2 each): more sms in launch 3, the activation read twice as often.
3. BO 32, 4 warps (194 registers): one warpgroup, fewer programs' worth of registers.
4. Config 0 with launch 1's BT 64 from m = 17: under the check's m = 31 fixture it compiles that kernel.
5. np 512, nt 32: half of w2 in registers, the rest (columns 544..1055) streamed after the wait in a 4-deep loop of
   [32, 128] tiles from hbm. This is the only config whose streamed loop runs at n 1056, so it was run under the
   interpreter at the real shape (below).

## Exactness and breakage

- Products, sums and roundings as d2_splitk3: bf16 x bf16 into fp32 (tf32-widened tiles under the interpreter only),
  partials in split order, stock's three roundings with rne on the fp32 bits, one fixed order per output (columns
  [0, np), then [np, np + nt), then the streamed rest in order).
- CPU, outside the harness, at the real k 2816 and n 1056 (interpreter): m 64 (configs 0 and 5), 33 (config 2), 30
  (config 5), 1 (config 0). rel_l2 to fp32 truth equals the stock-roundings stand-in's to 1e-6 relative (0.0038604 vs
  0.0038604 at m 64, 0.0039249 vs 0.0039249 at m 30 with the streamed loop).
- The check's fixtures (n 44 and 66) never reach the streamed loop; the real-shape run above does.
- w2 loads before the wait read only the weight; the activation loads and the store follow the wait.
- Offsets int32 (asserted as in d2_splitk3). No prepare(), no atomics, no host sync; grids and constexprs from shapes.

## Risks

- Register-held tiles: the compiler's choices (layout conversion through 139 KB of shared memory, 122 registers) are
  from a CPU build; the GPU JIT may differ slightly.
- With late, launch 3's slot-taking and its w2 loads start after launch 1 ends; if that start is slow, w2's 1.45 us
  shows on the critical path. Config 1 is the early form.
- An n above np + nt streams the rest from hbm after the wait with no prefetch.
