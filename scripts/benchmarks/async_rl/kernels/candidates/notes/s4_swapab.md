# s4_swapab: stock's two gemms rebuilt for decode (padded blocks found in-kernel, swap-ab, three launches)

Key: `moe_decode|padded-swap-ab|inkernel-align-fullrow-down`. File: `candidates/s4_swapab.py`. Agent: S4 (moe-sched),
pass 2 of run 20261206-224230. The pass-1 IDEA `moe_decode|padded-swap-ab|fused-act-4-launch` (no file) is the
starting point; this variant drops the align launch (config 0) or keeps it as one program (config 1), and replaces
stock's down gemm tiles with full-row tiles.

## What round 1 says about stock

Tuned stock (BLOCK_M 16, BLOCK_N 64, BLOCK_K 128, 4 warps, 3 stages), round-pass-1.json:

| m | experts hit | weight bytes | us | % of HBM |
|---|---|---|---|---|
| 8 | 44 | 261.7 MB | 82.69 | 65.9 |
| 30 | 90 | 535.3 MB | 149.79 | 74.5 |
| 32 | 93 | 553.1 MB | 155.59 | 74.1 |
| 64 | 111 | 660.2 MB | 180.91 | 76.0 |

A straight line through m = 8 and m = 64 gives t = 18.2 us + bytes / 4.06 TB/s; it predicts 150.2 us at m = 30 and
154.5 us at m = 32. So stock streams the weights at ~84.5% of HBM at the margin (the read ceiling is 91.0-91.6%), and
~18 us does not scale with the experts hit: five kernels (moe_align_block_size, gemm1, gelu_tanh_and_mul, gemm2,
moe_sum), their launch gaps, and each gemm's ramp and drain. The same fit for s5_nosort_scan (100.52 / 204.49 us) gives
32.2 us + bytes / 3.83 TB/s: three launches, yet 14 us more fixed time and 5.6% less marginal bandwidth than stock.
Its gemm programs scan the ids before the weight stream starts, every expert's programs run (idle ones too), and
its dots take fp32-widened operands at tf32.

## Data flow at m = 30 (K = 2816, N = 352, E = 128, top-8, 240 pairs, ~90 experts hit)

1. `_s4_gate_up_kernel`, grid (11 gate tiles, 143 padded blocks) = 1573 programs; `max_blocks = min(P, cdiv(P, 16) +
   min(E, P))` = 143 bounds sum_e cdiv(count_e, 16) from the shapes alone.
   - Config 0 (`align: fused`): a program loads the 240 ids (one masked 512-wide load), histograms them into 128 bins,
     rounds each count up to whole 16-pair blocks and prefix-sums them. That is moe_align_block_size's padded layout.
     Program b's expert is the number of prefix ends <= b. Its 16 pairs are the expert's pairs of rank 16 (b - first)
     .. +15 in flat order ([16, 512] select). A block past the count ends after the histogram (583 programs at
     m = 30, all at the end of the grid).
   - Config 1 (`align: launch`): `_s4_align_kernel` (1 program) writes the table first. It sorts (expert, flat index)
     keys, scatters each pair to `start[e] * 16 + rank`, writes -1 into each expert's unused slots and the expert id
     of every block, and launch 1 reads 3 words per program.
   - Live program (990): one [64, 128] bf16 tile per k step stacks 32 gate rows and the matching 32 up rows of
     w13[e] (16 KB, 256 B per row), and the [128, 16] gathered x columns (4 KB, L2). One bf16 wgmma with m = 64 and
     n = 16 per step, 22 steps, 360 KB per program. The epilogue splits the [64, 16] fp32 accumulator into gate and
     up, rounds both to bf16, takes the gelu (rounded), multiplies by up (rounded) and stores the bf16 act[pair, 32
     columns]. The 704-wide gemm1 output never reaches memory. The t = 0 program of each block writes the block
     table; program (0, 0) writes the block count.
   - Shared memory: 4 stages x 20 KB = 80 KB, so 2 programs per SM, 3 x 16 KB of weights in flight each, 96 KB per SM.
2. `_s4_down_kernel`, grid (11 groups of 256 rows, 143 blocks): reads the block count, expert and 16 pair ids (no
   scan), the routed weights, and the [512, 16] activation columns once (352 live rows, 11 KB). It then runs 8 steps,
   each one [32, 512] tile of w2[e] with 352 live columns: 32 whole rows, 22.5 KB from one contiguous run. There is
   one mma.sync dot per step against the whole reduction, then routed weight x fp32 sum, rounded to bf16, stored as
   y[pair, 32 rows]. A program streams 256 consecutive rows (180 KB contiguous), 990 live programs. Stock's gemm2 at
   these tiles reads 64 rows x 128 columns per step, 3 steps of 256 B row segments per 45 KB program (3,960
   programs).
   - Shared memory: 81 KB (2 programs per SM).
3. `_s4_slot_sum_kernel`, grid (30, 6): y's 8 slot rows per token summed in fp32 in slot order, rounded once.

Launches: 3 (config 1: 4). Stock: 5.

Bytes at m = 30:
- Weights once: 535.3 MB (w13 356.8 MB, w2 178.4 MB).
- Extra HBM traffic: act 0.17 MB written and read, y 1.35 MB written and read, out 0.17 MB. That is 3.2 MB (0.6%),
  likely L2-resident.
- L2 to SM: x columns 990 x 22 x 4 KB = 89 MB, act columns 990 x 16 KB = 16 MB.

## Expected time

Using the stock fit: config 0 removes two kernels (align, activation) and their gaps, about 5-6 us. It adds the
in-program block search, which is about 1 us per live program and is hidden by the other program on the SM. Fixed
part ~13.5 us.
- Marginal bandwidth equal to stock's (84.5%): 13.5 + 132.0 = 145.5 us, 1.03x, 77% of HBM.
- Down gemm from ~80% to ~88% (full-row contiguous steps, no per-program reduction ramp), gate/up at stock's ~87%:
  13.5 + 85.4 + 42.2 = 141.1 us, 1.06x, 79% of HBM. This is the central estimate.
- Both gemms at the measured ceiling (91%): 13.5 + 122.6 = 136.1 us, 1.10x.
- M = 8 central: 13.5 + 62.0 = 75.5 us against 82.7 (1.10x); M = 64: 170 us against 180.9 (1.06x).

The central estimate is under the 1.10x cut. What is new against pass 1 is that the compiled path runs the same bf16
mma as stock (wgmma for gate/up). Every pass-1 MoE kernel widened to fp32 at tf32. Config 5 is config 0 with tf32 on
the GPU: the pair isolates what the operand path costs (s5 lost 5.6% marginal bandwidth to stock). Config 1 against
config 0 isolates the in-kernel block search against a one-program align launch.

The server profile at 32 sequences supports the fixed part:
- MoE is 46% of ~8.2 ms (3.77 ms), and fused_moe_kernel is 60 calls x 55 us = 3.3 ms.
- The other MoE kernels therefore take ~0.47 ms over 30 layers, ~16 us a layer.
- Two of those (align, activation) are gone in config 0.

## Check

`harness.py check --candidates s4_swapab` passes all 6 configs (rel_l2=0.004619 on each, every fixture and the 3
g3 MoE cases). The file sha256 is f64b2ceece7f7303dfefbd3c3b6b50fe5c7613ac34952cb35043b25fcdb7871b.

## Exactness

- Products: bf16 x bf16 into fp32 (stock's own mma) on the GPU. Under the interpreter, the same tiles are widened to
  fp32 at tf32, which is exact for bf16 values. Sums are fp32 either way.
- Roundings at stock's four points (gemm1 output, gelu, act x up, routed weight x gemm2 sum), RNE on the fp32 bits.
  The slot sum is fp32, rounded once (stock's moe_sum at top-8 is torch's sum over the slot dim, fp32 accumulation).
- CPU: bit-equal to `reference.moe_decode_stock_roundings` on m = 1 tail, m = 8 trained, m = 17 / k = 184 / n = 36
  concentrated, m = 31 trained and m = 64 concentrated for configs 0, 1 and 3. Config 3 (16-row tiles) differs in one
  element by 7.6e-6 at m = 64, from fp32 sum order.
- Pairs: every (token, slot) lands in exactly one block, so every act row, y row and output element is written each
  call. An expert with more than 16 pairs takes several adjacent blocks, and their weight reads land in L2 together.
  The block table is rebuilt every call, so refilled buffers and in-place pushes see nothing stale. prepare() is
  absent and state is 0 bytes.
- Graph safety: grids and allocations come from shapes only. Data-dependent exits run on the device (`b >= nblocks`).
  There are no atomics: tl.histogram's counts are integers, so two runs agree bit for bit.
- int32: expert bases and row offsets are widened to int64 before the stride product. The largest product left in
  int32 is (2N) x K = 1.98 M.

## Risks

- The interpreter cannot run a bf16 dot, so the CPU parity runs the widened path while the GPU runs the bf16 one.
  The switch is `_S4_INTERPRETED` (TRITON_INTERPRET at import). harness.py's sm_90 compile-check process has no
  TRITON_INTERPRET, so it builds the bf16 path; GPU parity covers the rest.
- harness.py's compile check passes no `tt.divisibility` hints. Its sm_90 build of any candidate therefore has scalar
  `ld.global.b16` loads and no cp.async pipeline. For this file, launch 1 builds at 20 KB of shared memory there,
  against 80 KB with the 16-divisible strides a real launch specializes on. Its 227 KB check can pass a kernel that
  needs more on the GPU. The shared-memory figures in CONFIGS come from a build with those hints (config 4: 210 KB,
  under 227 KB).
- tl.histogram, tl.sort and tl.gather build for sm_90 but have not run on a GPU here.
- Launch-1 programs past the block count (583 at m = 30, config 0) each pay a histogram before exiting.
- Config 4 (64-row gemm2 wgmma, 8 warps, 1 program per SM in both gemms) bets on depth over occupancy.
