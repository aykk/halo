# p4m_lean: p3a_padpdl with a sort-free align, one-round-trip prologues and tiles from three m bands

Key: `moe_decode|padded-swap-ab|lean-align-mbands`. File: `candidates/p4m_lean.py`. Agent: P4M (moe-climb-2), pass 4 of
run 20261206-224230. Base: `p3a_padpdl.py` (frozen; CONFIRMED on CONFIGS[1]: 79.49 / 137.44 / 141.91 / 167.66 us,
1.004 / 1.054 / 1.059 / 1.035x tuned stock at M = 8 / 30 / 32 / 64 in `round-pass-3m.json`).

## What changes against p3a_padpdl, and why it should move the number

1. **Sort-free align** (`p4m_lean.py:159-201`). p3a_padpdl's one-program align sorts 512 (expert, flat index) keys
   with `tl.sort` (a bitonic network: 45 compare-exchange steps over 512 keys in one CTA) and places them with two
   `tl.gather`; every gate/up program sits at its `griddepcontrol.wait` with nothing to stream until this program has
   completed, so its run time is on the critical path of every call. Here the program builds `hit[t, e]` ([64, 128],
   16 warps: 16 values a thread) from eight unrolled loads of the ids (one per slot, all in flight together), takes
   `counts = sum(hit, 0)`, the block prefix sum, and `rank = cumsum(hit, 0) - hit`: token t's place among the expert's
   tokens. A row's top-k ids are distinct, so a token routes to an expert at most once, and token order is flat-index
   order: the layout is moe_align_block_size's, the one p3a_padpdl built (each expert's pairs in flat order, whole
   16-pair blocks, -1 in the unused slots). No sort, no gather, one scan over 64 rows.
2. **The align writes what the consumers need in one load.** Every block slot's routed weight (`brw`, 0 in padding),
   and expert -1 for every block past the count (all `max_blocks` entries are written each call), so no block-count
   word exists.
3. **One table round trip before the first weight load** (`:214-218`, `:260-265`). A gate/up program loads its block's
   expert and pair list together and returns on expert -1; p3a_padpdl loaded the block count, branched, then loaded the
   expert and pairs (two dependent L2 round trips before the weight address existed). A down program loads expert,
   pairs and routed weights together (p3a: three round trips: count, then table, then `topk_weights[pair]`).
4. **evict_first on the w13 and w2 streams**: each weight line is read once; x, act and y stay in L2.
5. **Three m bands** (`run`: `bands`, `gu`, `dn`): m <= 16 small, m <= 40 mid, above large; each band has its own
   gate/up `[bh, bk, stages, warps]` and down `[bo, steps, stages, warps]`. m = 8 reads the small entry, m = 30 / 32 the
   mid one, m = 48 / 64 the large one. The CPU fixtures and cases cover every band (m = 1, 8 small; 17, 31, 33, 40 mid;
   63, 64 large), so the sm_90 compile check builds every tile the bench runs. The k mask is always applied (no
   constexpr depends on k or m).

The gate/up, down and slot-sum arithmetic and roundings are p3a_padpdl's, unchanged.

## Data flow at M = 30 (K = 2816, N = 352, E = 128, top-8; the pass-3 round's draw hits 88 experts)

1. Align, 1 program, 16 warps: 8 loads of 30 ids (L2), a [64, 128] compare per slot, column sums and scans, masked
   scatter of 240 pairs and weights (`bpair`, `brw`), 16-wide padding per expert, `bexp` for 143 entries.
2. Gate/up, grid (11 slabs, max_blocks = min(240, 15 + 128) = 143) = 1573 programs, about 968 live (88 blocks x 11).
   A live program: one round trip for its table row, then 22 k steps of a [64, 128] bf16 tile (32 gate + 32 up rows of
   w13[e]; 16 KB) against the block's [128, 16] gathered x columns (4 KB, L2), one wgmma m64 n16 each: 360,448 B of
   w13. Mid band: 3 stages (60 KB shared, 3 per SM, 396 resident, 2.4 waves). Epilogue: rne gate and up, gelu (tanh
   form, ieee division) rne, times up rne, bf16 store of act[pair, 32 columns]. 638 programs past the count exit after
   the round trip, at the end of the grid.
3. Down, grid (11 row groups of 256, 143): after its wait, one round trip (expert, 16 pairs, 16 routed weights), the
   [384, 16] activation columns once (L2), then 4 steps of 64 whole rows of w2[e] ([64, 384] masked to 352 columns:
   45 KB contiguous each), two dots a step, `acc * routed` rne to bf16 y. 180,224 B of w2 a live program. Mid band:
   110 KB shared, 2 per SM, 264 resident, 3.7 waves.
4. Slot sum, grid (30, 6): after its wait, a token's 8 y rows of 512 columns in flight together, fp32 adds in slot
   order, one rne.

HBM: 523.4 MB of weights (88 x 5,947,392 B) + 0.34 MB of x and out = 523.7 MB, the harness's moved bytes. L2 traffic
beside it: act 0.17 MB and y 1.35 MB written and read, tables under 30 KB.

## Arithmetic

Base: p3a_padpdl CONFIGS[1] in `round-pass-3m.json`, 79.49 / 137.44 / 141.91 / 167.66 us at M = 8 / 30 / 32 / 64
(tuned stock 79.84 / 144.89 / 150.32 / 173.47). The read ceiling is 91% of HBM (4.37 TB/s): 119.8 us for the M = 30
bytes, so p3a_padpdl leaves 17.6 us of fixed cost and tails at M = 30.

- Align: a 512-key bitonic sort and two gathers in one CTA against 8 loads and a 64-row scan: 1.5 to 3 us off the
  critical path (estimate; the first gate/up wave and everything after it start that much earlier).
- Prologues: one L2 round trip (about 0.5 us) less before the first weight byte of every gate/up and down program;
  co-resident programs hide most of it, so 0.5 to 1 us a call.
- Small band: p3b_balpre measured the 5-stage gate/up 4.4 us faster than the 3-stage one at M = 8 (75.0 against
  79.4 us, same kernels): 473 live gate/up programs fill 264 slots 1.8 times at 2 per SM, but 396 slots 1.2 times at
  3 per SM, a second wave of 77 programs with 2.5 MB in flight.

Expected, CONFIGS[0]: M = 30 133.5 to 135.5 us = 1.07 to 1.085x tuned stock (81-82% of HBM); M = 32 138 to 140 us =
1.075 to 1.09x; M = 64 164 to 165.5 us = 1.05 to 1.06x; M = 8 73 to 75.5 us = 1.06 to 1.09x. CONFIGS[5] (p3a's tiles
everywhere) against p3a_padpdl CONFIGS[1]'s rows measures changes 1 to 4 alone.

Launches: 4 (align in plain stream order; gate/up, down and slot sum with launch_pdl).

## Configs: each varies all three bands, so one round ranks six choices per band

| # | gate/up small / mid / large (stages) | down (bo x steps, stages) | question |
|---|---|---|---|
| 0 | 5 / 3 / 3 | 64 x 4, 2 | central: p3a's tiles above 16, the deep gate/up at M = 8 |
| 1 | 4 / 4 / 4 | 64 x 4, 2 | 3 tiles ahead at 2 per SM in every band |
| 2 | 5 / 5 / 5 | 64 x 4, 2 | 4 tiles ahead at 2 per SM in every band |
| 3 | 5 / 3 / 3 | 32 x 4, 3 | down at 3 per SM, 2 steps ahead, 1936 live programs (p3a: 32 x 4 at 2 stages was 1 us behind 64 x 4) |
| 4 | 5 / 3 / 3 | 64 x 2, 2 | down programs half as long: p3a measured 32 x 8 -> 32 x 4 worth 10 us at M = 30 |
| 5 | 3 / 3 / 3 | 64 x 4, 2 | p3a_padpdl CONFIGS[1]'s tiles: the control for changes 1 to 4 |

Shared memory on sm_90 (from p3a_padpdl's compile table; the kernels' tiles are unchanged): gate/up bh 32 bk 128 at 3 /
4 / 5 stages 60 / 80 / 100 KB (3 / 2 / 2 per SM); down bo 64 at 2 stages 110 KB (2 per SM), bo 32 at 3 stages 61 KB
(3 per SM).

## Exactness

- Same products, sums and roundings as p3a_padpdl: bf16 x bf16 into fp32 (tf32-widened dot under the interpreter,
  exact for bf16), gate/up over k in ascending BK steps, the down reduction over [0, 256) then [256, 352) in one
  accumulator, rne at stock's four points, the slot sum in fp32 in slot order.
- The layout equals p3a's: each expert's pairs in flat (= token) order, so a block holds the same pairs in the same
  columns; the routed weight a down program multiplies is `topk_weights[pair]`, copied by the align with no arithmetic.
- Every pair lands in exactly one block slot (rank is unique within an expert's column), so every act row, y row and
  output element is written each call; tables are rebuilt each call; `prepare()` is absent (0 state bytes).
- Graph-safe: grids and allocations from shapes, the band from `x.shape[0]`, block exits on the device. No atomics,
  no host sync, no inter-program waiting; deterministic (one writer per element, fixed sum orders).
- Ordering: every read of the table, act or y follows the reading program's own `griddepcontrol.wait`. Every gate/up
  program waits on the align grid before its table read, so the gate/up grid completes after the align; a down
  program's wait returns after the gate/up grid completes. The call's first launch carries no launch_pdl.

## Risks

- The align's [64, 128] scans at 16 warps are new on the GPU; if they cost more than the sort, every config loses it
  (CONFIGS[5] against p3a_padpdl CONFIGS[1] shows it).
- Moving the align's cost assumes the align was on the critical path; with PDL the gate/up programs are resident and
  waiting, so its run time is.
- evict_first is a cache hint whose effect on the gate/up stream is not measured separately.
