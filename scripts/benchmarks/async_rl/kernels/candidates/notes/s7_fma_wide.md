# s7_fma_wide: s7_fma_gemv plus a 16-token loop for crowded experts

Key: `moe_decode|fma-gemv|count-dispatch-wide16`. File: `candidates/s7_fma_wide.py`. Agent: S7 (moe-fma), pass 2.
Same three launches, tiles, roundings and route scan as `s7_fma_gemv` (see `notes/s7_fma_gemv.md`). The change is
what an expert with more than 8 routes runs.

## Why

In `s7_fma_gemv` an expert with 9 or more routes repeats the 8-token loop per group of 8, and each repeat reads that
expert's slab again: by the time a 180 KB slab comes round again the GPU has streamed about 90 MB, more than the
50 MB L2, so the repeat is an HBM read. Route counts on the bench's seeds (`inputs.moe_inputs`, seeds 1000 + m to
3000 + m):

- M = 30: 1 to 4 hit experts of 84 to 93 hold 9 or more routes (largest 10 to 14): about +3% bytes.
- M = 64: 15 to 18 hit experts of 103 to 110 hold 9 or more (largest 16 to 28): about +15% bytes at M = 64, where
  tuned stock already runs at 75% of HBM (180.9 us, round-pass-1.json). That alone can put M = 64 under the 0.95x
  floor of gate 4.

## What changes (`s7_fma_wide.py`)

- Dispatch (`_gate_up_fma_kernel`, `_down_fma_kernel`): 1, 2, 4 tokens on four tiles as before; 5 to 8 tokens on two
  tiles in two passes; 9 or more go to `_gate_up_crowded` / `_down_crowded` with TB = tbmax = 16.
- The crowded loop keeps registers flat: tiles are [*, rows, k / 8, 4] (64-bit loads, 4 values per thread per row,
  steps of bk / 2 or bn / 2, the same thread layout as the 8-wide tiles), one weight tile at a time (gate-a, up-a,
  gate-b, up-b; four w2 row tiles), weights one step ahead, and the activation addressed by int32 offsets plus one
  base pointer (`_stream1`), which halves the per-token address registers.
- Only experts with more than 16 routes still repeat (5 of about 110 at the worst M = 64 seed, about +5% bytes).

## Compile facts (sm_90, ptxas -v, the bench's divisibility)

- No shared memory or layout conversion in any loop; crowded loads are `ld.global.cg.v2` for weights.
- Registers: depth 1 (CONFIGS[0]): gemm1 124, gemm2 124, 0 spills: 4 CTAs of 4 warps per SM. Depth 2: 138 / 146
  (3 CTAs). The first crowded draft (static unroll, pointer tiles, depth 2) took 163 / 168 with 272 B of spills.

## Arithmetic at M = 30

- Bytes as `s7_fma_gemv`: 523.4 MB minimum (88 experts) + about 3 MB scratch; the crowded loop saves the +1-3%
  repeat reads at M = 30 and about +10% at M = 64.
- Crowded programs are issue-heavier: 16 fmas per weight plus one convert per activation value (each activation value
  serves one tile), about 25 instructions per weight against about 6 for the 1-2 token loops, so a crowded program
  streams at about half the rate of the others; with 1-4% of programs crowded at M = 30 and 14-16% at M = 64, other
  CTAs on the SM keep HBM busy.
- Expected at M = 30: as `s7_fma_gemv` at its depth-1 occupancy (4 CTAs, 16 warps, 32 KB in flight per SM): 85% of HBM
  gives 132 us (1.13x tuned stock 149.8 us); at M = 64 it removes the repeat reads that make s7_fma_gemv's M = 64 row
  the risk.

## Exactness and breakage

- Same products and roundings as `s7_fma_gemv` (fp32 fma of exact bf16 products, fp32 sums in a fixed order, RNE at
  stock's four points). CPU: equal to `moe_decode_stock_roundings` bit for bit on m = 1 tail and m = 24 trained (19
  routes on one expert); largest difference 1.5e-5 on m = 20 concentrated and 7.6e-6 on m = 40 trained (38 routes).
- More than 16 routes repeat the 16-token loop per group (correct, slower). int32 activation offsets: token * K + k <
  64 * K, below 2^31 for any K under 33 M.

## Risks

- Five copies of the loop (1, 2, 4, 8, 16 tokens) in each gemv kernel: a large kernel.
- The crowded loop's 64-bit loads keep half as many bytes in flight per load as the 128-bit ones.
