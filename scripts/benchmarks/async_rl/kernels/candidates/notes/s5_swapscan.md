# s5_swapscan: no token-sorting step, swap-ab bf16 tiles, route-count dispatch

Key: `moe_decode|no-sort-scan|bf16-swapab-count-dispatch`. File: `candidates/s5_swapscan.py`. Agent: S5, pass 2.

Changed against the measured `moe_decode|no-sort-scan|streamed-down-tiles` (s5_nosort_stream, 0.9346 at M = 30,
69.6% of HBM) and why each change should move the number:
- bf16 mma on the compiled path (the tf32-widened dot stays for the interpreter only, S4's switch). Pass 1 widened every
  weight element to fp32 and ran tf32 mma.sync at half the bf16 rate, at 148 registers.
- Swap-ab with a stacked [gate; up] tile (S4): one [64, BK] weight tile per k step is the m side of one warpgroup mma
  (wgmma m64 n16) against the [BK, 16] gathered token columns. Pass 1 ran two [16, 32] mma.sync dots per step.
- Down gemm on full-row steps (S4's idea; here two chunks of 256 + 128 columns, 384 >= 352, instead of one 512-wide
  chunk): each step reads BO whole rows of w2[e], BO x 704 B in one contiguous run, with the activation columns loaded
  once per program. Pass 1 split each row into three 256 B / 192 B pieces read in separate steps.
- Route-count dispatch in gate/up (S7's device branch, on the route count): up to 16 routes run the 16-wide tile with a
  5-deep pipeline; 17 to 64 routes run one 64-wide pass with a 3-deep pipeline (per-loop `tl.range(num_stages=...)`).
  Pass 1 looped over 16-route tiles and re-streamed the 360 KB slab per tile, which costs at M = 64 where the bench's
  popular experts draw 14 to 20 routes.
- int32 offsets inside an expert (int64 expert base), which took the down kernel from 168 registers with a 16 B spill
  to 200 without one.

## Data flow at M = 30 (K = 2816, N = 352, E = 128, top-8; 240 routes, 88 experts hit in roofline.json, 90 in the
pass-1 round)

1. `_s5_gate_up_kernel`, grid (cdiv(352, 32) = 11, 128) = 1408 programs, axis 1 the expert, so one expert's 11 slabs
   are adjacent in launch order and share their x rows in L2.
   - Every program: one masked [64, 8] int32 load of topk_ids (2 KB, L2), compare with its expert, per-token hit and
     slot, cumsum over the 64 tokens, a [16, 64] select that compacts the first 16 routes in token order. 440 programs
     (40 idle experts) end there.
   - 968 live programs each stream 32 gate rows and the matching 32 up rows of w13[e]: 64 x 2816 x 2 B = 360,448 B in
     22 steps of a [64, 128] tile (16 KB, 256 B per row), plus the [128, 16] token columns (4 KB, L2, masked columns not
     fetched). One wgmma per step, accumulator [64, 16] fp32.
   - Epilogue: reshape/permute/split into gate [32, 16] and up [32, 16], RNE to bf16, gelu (tanh form) RNE, times up
     RNE, store bf16 act[token * 8 + slot, 32 columns]. act is 240 x 352 x 2 = 168,960 B.
2. `_s5_down_kernel`, grid (cdiv(2816, 32 x 8) = 11, 128): the same scan; per route tile the act columns [256, 16] and
   [128, 16] (352 live rows) and the routed weights are loaded once; then 8 steps, each [32, 256] + [32, 128] of w2[e]:
   32 whole rows, 22,528 B live in one contiguous run. Two mma.sync dots per step, then routed weight x fp32 sum, RNE,
   store bf16 y[token * 8 + slot, 32 rows]. 968 live programs x 180,224 B. y is 240 x 2816 x 2 = 1,351,680 B.
3. `_s5_slot_sum_kernel`, grid (30, cdiv(2816, 512) = 6) = 180 programs: y's 8 slot rows per token summed in fp32 in slot
   order, rounded to bf16 once.

Launches: 3 (stock: moe_align_block_size, gemm1, gelu_tanh_and_mul, gemm2, moe_sum = 5). No buffer passes between
launches except act and y; no block table.

## Compiled for sm_90 (Triton 3.9, triton.compile with the bench's 16-divisibility on pointers, N, K and strides;
ptxas -v, sm_90a)

| config | gate/up shared, regs, per SM | gate/up weights ahead per program | down shared, regs, per SM | down mma |
|---|---|---|---|---|
| 0: bk 128 s1 5 / bo 32 t 8 s2 5 | 100 KB, 165, 2 | 4 x 16 KB | 109 KB, 226, 2 | mma.sync, 3 x 22.5 KB ahead |
| 1: bk 64 s1 6 / bo 32 t 8 s2 5 | 60 KB, 156, 3 | 5 x 8 KB | 109 KB, 226, 2 | mma.sync |
| 2: bk 128 s1 5 / bo 64 t 4 s2 2 | 100 KB, 165, 2 | 4 x 16 KB | 110 KB, 179, 2 | wgmma m64 n16 |
| 3: bk 128 s1 4 / bo 32 t 4 s2 4 | 80 KB, 164, 2 | 3 x 16 KB | 85 KB, 200, 2 | mma.sync, 90 KB programs |
| 4: bk 64 s1 8 / bo 16 t 16 s2 6 | 80 KB, 156, 2 | 7 x 8 KB | 73 KB, 167, 3 | mma.sync |
| 5: config 0, bm_l 16 | 100 KB, 106, 2 | 4 x 16 KB | as config 0 | mma.sync |

Every gate/up build shows two `ttng.warp_group_dot` (the 16-wide and the 64-wide branch) fed by
`async_copy_global_to_local` rings; the two branches share one shared-memory allocation (the larger of the two). 0
spills everywhere. harness.py's own compile check builds without divisibility hints, so its shared-memory figures are
lower than these.

## Arithmetic

- Weights: 88 x 5,947,392 B = 523.4 MB (w13 348.9 MB, w2 174.4 MB). Extra HBM traffic: act written and read
  (0.34 MB), y written and read (2.7 MB), out (0.17 MB): about 3.0 MB, 0.6%. x is re-read from L2 (11 programs per
  expert).
- Gate 3 model, (B + extra) / (0.85 x 4.8 TB/s) + 2 us per launch after the first: 129.0 + 4 = 133.0 us at M = 30,
  1.126x tuned stock (149.79 us); M = 32 (93 experts, 553.1 MB): 140.4 us, 1.108x (155.59 us); M = 8 (44 experts,
  261.7 MB): 68.3 us, 1.21x (82.69 us); M = 64 (111 experts, 660.2 MB): 167 us, 1.08x (180.91 us).
- On stock's own fit (S4's notes: t = 18.2 us + bytes / 4.06 TB/s from tuned stock's M = 8 and 64 rows): the same
  marginal bandwidth with two kernels fewer (align, activation) and a fixed part of about 12 us gives 141 us at M = 30,
  1.06x; at 90% marginal, 134 us, 1.12x.
- Bytes in flight per SM in steady state (config 0): gate/up 2 x 64 KB, down 2 x 67 KB; Little's law at 33 GB/s per SM
  and 1 to 2 us loaded latency needs 33 to 66 KB.
- MMA work at M = 30: 968 x 22 x 2 x 64 x 128 x 16 = 5.6 GFLOP (gate/up) + 968 x 8 x 2 x 32 x 384 x 16 = 3.0 GFLOP
  (down), bf16: a few us of tensor time spread over the run.

## Exactness

- Products: bf16 x bf16 into fp32 (stock's own mma) compiled; widened to fp32 at tf32 under the interpreter, exact for
  bf16 values. Sums fp32. The down reduction adds columns [0, 256) then [256, 352) inside one accumulator; stock adds
  [0, 128), [128, 256), [256, 352): the same fp32 terms in another fixed order.
- Roundings at stock's four points, RNE on the fp32 bits; the slot sum fp32 in slot order, rounded once.
- CPU, before the harness check: max |out - moe_decode_stock_roundings| = 0 (m 1 tail), 3.1e-5 (m 8 concentrated),
  1.5e-5 (m 31 trained), 4.8e-7 (m 40 concentrated, the 64-wide branch), 0 (m 64 trained); rel_l2 equal to the
  stand-in's to 5 digits.
- Routes: a token routes to an expert at most once (ids distinct within a row), so a route column is unique. Every
  (token, slot) is written once into act and y, so every output element is written every call. Nothing is kept between
  calls; prepare() is absent (state 0 bytes).
- Graph safety: grids and allocations come from shapes; the idle exit, the route-count branch and the route-tile loops
  are device control flow. No atomics, no host sync.
- int32: the expert base is int64; offsets inside one expert are below 2n x k = 1,982,464 and k x n = 991,232
  (asserted on the host); route rows are below 512.
- Ragged: N = 44 / 88 / 36 leave masked gate/up rows and masked down columns; K = 176 / 184 / 352 take the masked k
  step (EVEN_K false); K past the last down tile is masked. M = 1 to 64 (asserted <= 64).

## Risks

- The bf16 path runs only on the GPU; CPU parity runs the widened path. The compile check builds the bf16 path.
- 440 idle programs per gemm launch each pay a 2 KB L2 load before exiting (S4's padded-block grid puts its idle
  programs at the end instead).
- The 64-wide branch raises gate/up registers from 106 to 165; occupancy stays 2 per SM (shared memory binds), and
  config 5 measures the kernel without it.
- An expert with more than 16 routes re-streams its down slab once per 16 routes (L2 hits only partly).
