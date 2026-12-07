# p3a_padpdl: s4_swapab's padded swap-ab blocks with pdl inside the call, tiles from m

Key: `moe_decode|padded-swap-ab|align-launch-pdl`. File: `candidates/p3a_padpdl.py`. Agent: P3A (moe-tune), pass 3 of
run 20261206-224230. Base: `s4_swapab.py` (pass 2: config 2 measured 1.001 / 1.004 / 1.022 / 0.990 at m = 8 / 30 / 32 /
64, config 1, the align launch, 1.030 / 0.999 / 1.014 / 0.983). s4_swapab holds m = 64 because a heavy expert's pairs
fill adjacent 16-pair blocks, so its weights stream in parallel programs (and once from HBM, the rest from L2).

## What changed against s4_swapab

1. **Programmatic dependent launch inside the call** (s5_swapscan_pdl's mechanism, worth about +2% there: config 2
   with and without it, 139.9 against 142.6 us at m = 30). Four launches: the one-program align runs in plain stream
   order (the kernel before the call is a stock kernel in the server) and calls `griddepcontrol.launch_dependents` at
   its start; gate/up, down and the slot sum carry `launch_pdl`, call launch_dependents at their start and
   `griddepcontrol.wait` before their first read of a buffer the call writes (the block table, act, y). So the three
   launch gaps and the grids' placement overlap the launch before, and the align launch (s4_swapab config 1 beat its
   in-kernel align by 3.9 us at m = 30 and 5.3 at m = 64 at the same tiles) no longer costs a gap.
2. **Down reduction split at na + nb = 384** (s5_swapscan's split) instead of one 512-wide step: a [32, 384] weight tile
   instead of [32, 512] with 160 masked columns; shared memory per stage 24 KB instead of 32 KB.
3. **Slot sum unrolled** over `TOPK` = 8, so a token's eight y loads are in flight together (s4's runtime loop waited
   one L2 round trip per slot); fp32 adds in slot order, a slot past top_k adds nothing.
4. **Tiles from m**: lo keys for m <= `m_split` (32), `_hi` keys above, chosen from x's shape; both compiled by the check
   (fixtures m = 1, 8, 31; cases m = 17, 33, 40, 63, 64). The k mask is always applied (no constexpr depends on k), so
   the check builds what the bench runs at every bk. Each config lists one set for both regimes, so the round ranks the
   six sets at m <= 32 and at m = 48 / 64 separately, and any lo set combines with any hi set without a new timing.
5. int32 offsets inside an expert (int64 expert base), as s5_swapscan does.

The align kernel, the gate/up kernel and the roundings are s4_swapab's.

## Data flow at m = 30 (bench draw: 85 experts hit, 506.3 MB)

1. Align, 1 program: the 240 flat ids, a 128-bin histogram, counts padded to 16-pair blocks and prefix-summed, the
   (expert, flat index) keys sorted, each pair scattered to its slot, -1 in unused slots, every block's expert, the
   block count. max_blocks = min(240, 15 + 128) = 143 sized from shapes.
2. Gate/up, grid (11, 143) = 1573 programs: about 935 live (85 experts with up to 16 pairs each: one block each, 11
   tiles), the rest end after the wait and one load. A live program waits, reads 18 words of the table, then streams
   32 gate + 32 up rows (360,448 B) in 22 [64, 128] steps against the block's [128, 16] gathered x columns; wgmma m64
   n16; epilogue as s4_swapab.
3. Down, grid (cdiv(2816, bo x tiles2), 143): bo 32 x 8 -> 11 x 143; a live program waits, reads the table and the
   [384, 16] activation columns, then 8 steps of 32 whole rows of w2[e] (22.5 KB contiguous each), 180,224 B.
4. Slot sum, grid (30, 6).

At m = 64 (601 MB, 101 experts): max_blocks = min(512, 32 + 128) = 160, about 104 live blocks (the 2 or 3 experts with
17 to 32 pairs take two adjacent blocks each), about 1144 live programs a gemm.

## Compiled for sm_90 (triton.compile with the bench's 16-divisibility; ptxas 13.4 -v), 0 spills

| piece | shared | regs | per SM |
|---|---|---|---|
| align | 4 KB | 72 | - |
| gate/up bh 32 bk 128 s1 3 (configs 0, 1, 3) | 60 KB | 48 | 3 |
| gate/up bh 32 bk 128 s1 2 (config 2) | 40 KB | 48 | 5 |
| gate/up bh 16 bk 256 s1 3 (config 4) | 48 KB | 56 | 4 |
| gate/up bh 32 bk 128 s1 4 (config 5) | 80 KB | 48 | 2 |
| down bo 32 s2 2 (configs 0, 2, 3, 4) | 37 KB | 76 | 6 |
| down bo 64 s2 2 (config 1) | 110 KB | 80 | 2 |
| down bo 32 s2 3 (config 5) | 61 KB | 72 | 3 |

The padded-block kernels need far fewer registers than the scan kernels of p3a_scan (48 / 76 against 139 / 189), so
shared memory alone sets their occupancy.

## Why each config is there

- 0: s4_swapab config 2's tiles (its best at every m), now with the align launch and pdl.
- 1: s5_swapscan config 2's down (64-row steps, 4 steps, 2 stages), +4.4% over 32-row steps there.
- 2: gate/up at 2 stages, 5 programs per SM: s4_swapab's 4 -> 3 stage step gained 3.1%; this is the next step.
- 3: 4-step down programs (128 rows, 22 programs a block): a shorter launch-3 tail.
- 4: 512-byte row segments in gate/up (bh 16, bk 256, 4 per SM): the read ceiling is measured on contiguous runs.
- 5: s4_swapab config 1's tiles and align launch exactly (measured 143.0 / 150.9 / 83.8 / 172.2 us at m = 30 / 32 /
  8 / 64): this row minus that one is the pdl (and slot-sum) gain on s4's own kernel.

## Arithmetic (tuned stock 86.3 / 142.8 / 152.9 / 169.3 us; the cut needs 136.0 / 145.6 us at m = 30 / 32, about 161
at m = 64)

s4_swapab config 2's measured rows fit 16.9 us + bytes / 4.03 TB/s (84% of HBM at the margin). Config 0 expected: the
align launch at these tiles about -3.9 us at m = 30 (-3.2 at 32, -5.3 at 64, as config 1 against config 0 measured),
pdl on three boundaries about -3 us, the slot sum -1 to -3 us (-2 central):
- m = 30: 142.3 - 8.9 = 133.4 us, 1.070x, 79.1% of HBM;
- m = 32: 149.7 - 8.2 = 141.5 us, 1.081x, 80.5%;
- m = 64: 171.1 - 10.3 = 160.8 us, 1.053x, 77.8%;
- m = 8: 86.2 - 5.2 = 81.0 us, 1.065x.
The read ceiling (91%, 4.37 TB/s) bounds a kernel with this fixed part at about 124 us at m = 30.

## Exactness

- s4_swapab's arithmetic: bf16 mma, fp32 sums (tf32 on widened tiles under the interpreter), stock's four roundings
  (RNE on the fp32 bits), fp32 slot sum in slot order. The na/nb split changes only the order of fp32 partial sums in
  the down step; bk 256 / bh 16 likewise in gate/up.
- CPU against `moe_decode_stock_roundings` (configs 0, 1, 4): max |diff| 0 at m = 8, 0 / 7.6e-6 / 6.1e-5 at m = 31
  (largest |ref| 0.056), 0 at m = 40 concentrated (40 pairs on each of 8 experts: 3 blocks each) and m = 24.
- Every pair lands in exactly one block, so every act row, y row and output element is written each call; the table is
  rebuilt every call; prepare() is absent.
- Graph safety: grids and allocations from shapes; block exits on the device; the tile set a host choice on x.shape[0].
  No atomics, no host sync.
- Ordering: every read of the table, act or y follows the reader's own griddepcontrol.wait. The down kernel reads the
  table the align launch wrote; the align grid completed before any gate/up program passed its wait, and the down
  kernel's wait returns after the gate/up grid completed.

## Risks

- The align launch's own run time stays on the critical path (the gate/up programs wait on it with nothing to stream);
  pdl removes only its launch gap.
- PDL is GPU-only; the CPU check runs without the instructions.
- tl.histogram / tl.sort / tl.gather ran on the GPU in s4_swapab config 1 (measured), unchanged here.
