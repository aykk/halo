# p3c_splitk_bands: d2_splitk3 with token tiles from m, an unrolled combine, and w2's hbm stream out of launch 1

Key: `dense_mlp|split-k|m-bands-w2-gap-prefetch`. File: `candidates/p3c_splitk_bands.py`. Agent: P3C
`dense-mlp-climb`, pass 3 of run 20261206-224230. Starts from `candidates/d2_splitk3.py` (frozen, CONFIRMED).

## What the pass-2 numbers say (round-pass-2d.json, per call = per step / 30)

| d2_splitk3 config | M = 8 | M = 30 | M = 32 | M = 64 | hot M = 30 | hot M = 64 |
|---|---|---|---|---|---|---|
| 3: bo 32, br 128, s3 6, pf 2, pdl | 12.71 us | 12.89 | 12.77 | 15.29 | 10.11 | 14.37 |
| 0: bo 16, br 256, s3 4, pf 2, pdl | 13.25 | 14.01 | 14.01 | 17.00 | 11.44 | 15.97 |
| 1: pf 1 (w2 prefetched at launch 1's start), no pdl | 15.70 | 16.20 | 16.14 | 19.65 | 13.11 | 17.63 |
| 5: no prefetch, no pdl | 14.39 | 14.70 | 14.83 | 18.27 | 12.45 | 16.78 |
| stock (F.linear, gelu_tanh_and_mul, F.linear) | 18.78 | 19.76 | 19.79 | 20.47 | 16.1 | 16.7 |

- At M <= 32 hot is only 2.8 us under cold: with every weight in l2 a call still takes 10 us. Most of a call is the
  chain of three launches (fill, drain, the two dependency waits, the plain launch at the call's start), not bytes.
- Prefetching w2 at launch 1's start (config 1) costs 1.5 us a call against no prefetch at all (config 5), about w2's
  5.9 mb at 4 TB/s: launch 1 is bound by hbm, and w2 in its window lengthens it. d2's pf 2 issues the same prefetch
  from launch-3 programs that sit resident during launch 1, so it puts w2 in launch 1's window too.
- At M = 64 hot is only 0.9 us under cold: the call is bound by l2 traffic. BT = 32 makes two token tiles, so launch
  1 runs 264 programs that stream w13 through l2 twice and launch 3 runs 176 that read w2 twice.
- bo 16 to bo 32 (config 0 to 3) saved 1.1 us at M = 30 and 1.7 us at M = 64: launch 3's activation reads (programs x
  m n 2 bytes) are a large share.
- Launch 2 adds S = 4 partials in a runtime loop: each load waits for the one before it, four l2 round trips.

## Changes (each is a config knob, the kernels' math is d2_splitk3's)

1. Token tiles from m (`token_tile`): BT 16 at m <= 16, 32 below `big_from`, 64 from `big_from` (33). Launch 3 at
   BT 64 takes `bo_big` columns and depth `s3_big`.
2. Launch 2's S is a constexpr, its loop `tl.static_range`: the 2S loads of a program issue together.
3. `pf` places w2's hbm stream: 2 launch-3 programs before their wait (d2's); 3 each launch-1 program after its k loop
   and partial store, a 1 / (slabs S) share; 4 each launch-2 program after its wait, a 1 / (cdiv(n, BA) m) share. With
   3 and 4 the stream runs after the w13 stream, under launch 1's tail, the 1 -> 2 wait, launch 2 and the 2 -> 3 wait.
4. `late`: launch 2 calls launch_dependents after its wait, so launch 3's programs take their slots after launch 1.
5. `ba_small` = 64 at m <= 16 keeps launch 2 at 17 m programs (136 at m = 8), so a pf 4 share stays small.

## Data flow (CONFIGS[0]: bh 32, bk 64, S 4, s1 6, bo 32, br 128, s3 6, pf 4)

K = 2816, N = 1056. w13 11,894,784 B, w2 5,947,392 B. harness moved_bytes: 18,180,096 B at M = 30, 18,563,072 at 64.

| | M = 30 (BT 32) | M = 32 (BT 32) | M = 64 (BT 64) |
|---|---|---|---|
| launch 1 grid | (33, 4, 1) = 132 | 132 | 132 (d2: 264) |
| w13 per program (hbm) | 90,112 B | 90,112 | 90,112 |
| x per program (l2) | 42,240 B | 45,056 | 90,112 |
| x l2 total | 5.58 MB | 5.95 | 11.9 |
| partials written, read | 1.01 MB | 1.08 | 2.16 |
| launch 2 grid | (5, 30) = 150 | 160 | 320 |
| pf 4 share a program | 39,680 B | 37,248 | 18,688 |
| launch 3 grid | 88 | 88 | 88 (d2: 176) |
| launch 3 l2 a program | 67,584 w2 + 63,360 act | 67,584 + 67,584 | 67,584 + 135,168 |
| l2 bytes through the call | ~31 MB | ~32 MB | ~46 MB (d2: ~64 MB) |

- Launch 1: wgmma m64n32k16 (m64n64k16 at BT 64), weight rows on the wide side. sm_90 build with the bench's
  16-divisibility (my own compile, CPU only, ptxas log): 48 registers and 73,728 B shared at BT 32, 64 and 98,304 at
  BT 64, 38 and 61,440 at BT 16; no spills.
- Launch 2: 32 registers, no shared memory; the eight partial loads per program issue together.
- Launch 3: 62 registers and 81,920 B at BT 32 (s3 6), 80 and 73,728 at BT 64 (s3_big 4), 94 and 131,072 at BO 64 BT 64
  depth 4 (config 5 uses depth 3, 96 KB). Launch 1 and launch 3 fit one sm together in every config (156-194 KB).

## Arithmetic

Model, calibrated on d2_splitk3 config 3 (12.89 us at M = 30): hbm phase in launch 1 with w2 beside w13 at 4.1 TB/s
(4.35 us), launch 2 about 1.0 us with four serial l2 round trips, launch 3 after its wait about 1.5 us, and about 6 us of
launch chain. Config 0 removes w2 from launch 1's window (11.9 MB alone: 2.9 us, w2's 1.45 us stream then fits the
1 -> 2 and 2 -> 3 waits plus launch 2) and three of launch 2's four round trips (0.6 us).
- M = 30 / 32: 10.8-12.3 us a call, 324-369 us a step, 1.61-1.83x stock (592.7 / 593.8), 30.8-35.0% of hbm. The low
  end is the unrolled combine alone (if w2 in launch 1's window turned out free).
- M = 64: l2 bytes per call fall from ~64 MB to ~46 MB (launch 1 23.8 MB not 35.7, launch 3 17.8 MB not 23.8). At the
  ~6 TB/s the hot rows imply, 3 us less, plus the two changes above: 11.5-12.5 us a call, 345-375 us a step,
  1.64-1.78x stock (614.1), 31-34% of hbm. Config 5 (bo_big 64) cuts launch 3's activation reads to 5.9 MB at 270 KB a
  program on 44 sms: better if aggregate l2 bandwidth binds, worse if per-sm bandwidth does.
- M = 8: BT 16 changes little in bytes; 10.7-12.1 us.

## Why each config

0. pf 4: w2 streamed by launch 2 after launch 1 ends. Predicted best.
1. pf 3: w2 streamed by launch 1's programs after their k loop: earlier start, under launch 1's tail.
2. pf 2 + late: launch 3's own prefetch, but its programs take slots only after launch 1 ends.
3. pf 2, early: d2_splitk3 config 3 plus changes 1, 2, 5 only, so 0-2 read against it.
4. config 0 with BT 64 from m = 17: BT 64 at m = 30 / 32; at m = 64 it repeats config 0 (the spread). Under the
   check's m = 31 fixture it compiles the BT 64 kernels with pf 4.
5. config 4 with bo_big 64 (44 launch-3 programs at BT 64), depth 3: activation reads halved at m >= 17.

## Exactness and breakage

- Same math as d2_splitk3: bf16 x bf16 products into fp32 (tf32-widened tiles under the interpreter only, exact
  either way), fp32 partials added in split order 0..S-1, stock's three roundings with rne on the fp32 bits, the gelu as
  g / (1 + exp(-2u)), one fp32 sum per output rounded once. The k splits group products differently, as cublas's own
  split-k does.
- CPU, outside the harness, at the real k 2816 and n 1056 (interpreter): m 64 / 48 / 33 / 32 / 30 / 16 / 8 / 1 over
  configs 0-5. rel_l2 to fp32 truth equals the stock-roundings stand-in's to 1e-6 relative (for example 0.0038559 vs
  0.0038572 at m 64, 0.0039080 vs 0.0039079 at m 64 config 5).
- Ragged n, k and m are masked and never fetched or stored; a split past k stores zeros. M > 64 takes another token
  tile (grid row), unchanged math.
- Offsets int32 with 2n k, k n, m max(k, n) and S m 2n < 2^31 asserted. Prefetch addresses are clamped inside w2; a
  non-contiguous w2 runs without prefetch.
- Graph safety: grids, constexprs and allocations come from shapes only. No host sync, no prepare() (0 state bytes),
  no atomics. Every write in launches 2 and 3 follows their wait; launch 1 runs in plain stream order.
- Deterministic: each partial has one writer and a fixed k order, each output one fixed order.

## Risks

- pf 3 / pf 4 assume a program's exit and its grid's completion do not wait for its L2 prefetches. If they do, pf 3
  holds launch 1's completion until w2 is in l2 (worse than pf 2) and pf 4 holds launch 2's (about neutral, since
  launch 3 needs w2 anyway). Configs 2 and 3 do not depend on it.
- At m <= 4, pf 4 spreads w2 over 17 m programs: 2,730 prefetch lines a program at m = 1.
- BT 64 at m = 64 has 64-register launch-1 programs with 98 KB of shared memory; the GPU's JIT sees cp.async with the
  bench's divisibility, the harness's check compiles without it.
