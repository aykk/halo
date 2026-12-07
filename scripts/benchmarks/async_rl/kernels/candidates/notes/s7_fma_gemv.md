# s7_fma_gemv: the expert block on plain fp32 fma, token-count specialized loops

Key: `moe_decode|fma-gemv|count-dispatch-prefetch`. File: `candidates/s7_fma_gemv.py`. Agent: S7 (moe-fma), pass 2.
Pass 1 raised the mechanism as the IDEA `moe_decode|fma-gemv|three-launch-fp32` (no file). This variant keeps stock's
four roundings (that IDEA kept the intermediates fp32), dispatches on the expert's route count, and prefetches weights.

## Data flow at M = 30 (K = 2816, N = 352, E = 128, top-8; bench routing hits 84 to 93 experts, 88 in roofline.json)

1. `_gate_up_fma_kernel`, grid (128, N / 16 = 22) = 2816 programs, 4 warps.
   - Every program loads topk_ids as one masked [64, 8] int32 tile (2 KB, L2), counts its expert's routes and ranks
     them in token order (`_route_scan`, `s7_fma_gemv.py:71-84`). About 840 programs (idle experts) stop there.
   - A live program owns 16 gate rows and the matching 16 up rows: 2 x 16 x 2816 bf16 = 180 KB, streamed once in 22
     steps of 128 k. Per step a thread loads one 128-bit piece of each of its 4 weight tiles (2 gate rows, 2 up rows)
     and one 128-bit x piece per token; 4 x 8 x TB fp32 fmas per thread per step.
   - The route count picks the loop copy (`:262-275`): TB = 1, 2 or 4 tokens with four tiles, or TB = 8 with two
     tiles in two passes (fewer registers for the [8, rows, 16, 8] x tile). At M = 30 about 35% of hit experts hold 1
     token, 25% hold 2, 25% hold 3 to 4 and 15% hold 5 or more (counted on the bench's seeds), so most programs run 1
     to 4 fmas per weight instead of 8.
   - Epilogue (`_act_store`, `:209-218`): gate and up rounded to bf16, gelu of the gate rounded to bf16, times up,
     rounded to bf16, stored to `act[token * 8 + slot, row]` (240 x 352 bf16 = 169 KB total).
2. `_down_fma_kernel`, grid (128, K / 128 = 22), 4 warps. A live program owns 128 rows of w2[e] (128 x 352 bf16 = 90
   KB) as four 32-row tiles, 11 steps of 32 n (exact at N = 352). The act tile (TB tokens) comes from L2. Epilogue
   (`_y_store`): the fp32 sum times the routed weight, rounded to bf16, stored to `y[token * 8 + slot, :]` (1.35 MB).
3. `_slot_sum_kernel`, grid (30, 6): the 8 slots of each token added in slot order in fp32, rounded to bf16 once.

Launches: 3 (stock: align, gemm1, activation, gemm2, moe_sum).

## Arithmetic

- Weight bytes: 88 x 5,947,392 B = 523.4 MB (the minimum). Extra traffic: act 0.17 MB written and read from L2, y
  1.35 MB written and read, out 0.17 MB: about 3 MB, 0.6%.
- Programs: gemm1 about 1,980 live of 2,816; gemm2 about 1,980 live of 2,816; at 125 to 128 registers (4 warps) 4
  CTAs per SM, so 528 resident slots and 3.75 waves per gemm.
- Loads in flight: depth 2 keeps 2 steps x 4 tiles x 16 B = 128 B per thread ahead, 16 warps x 32 x 128 B = 64 KB per
  SM, about twice what 4.4 TB/s needs at about 0.8 us of loaded latency (33 GB/s per SM x 0.8 us = 26 KB).
- fma work: 240 routes x 2.97 M products = 714 M useful fp32 fmas at M = 30; with the count padding (3 tokens run the
  4-token loop, 5 to 8 run the 8-token loop) about 0.9 G, 30 us of the H200's fp32 issue (132 SMs x 128 lanes x 1.75
  GHz), plus one convert per weight and per x value: about half of the issue slots over a 125 us run.
- Expected: at 85% of HBM, 523.4 MB / (0.85 x 4.8 TB/s) = 128 us + about 4 us for the two extra kernel boundaries =
  132 us at M = 30, 1.13x tuned stock (149.8 us in round-pass-1.json, 146.5 us in roofline.json); 1.20x at the 91.1%
  read ceiling; at 75% it only ties.

## Compile facts (sm_90, Triton 3.9, ptxas with -v, through `triton.compile` with the bench's divisibility)

- No layout conversion and no shared memory inside the k loops: the weight and activation tiles share one blocked
  layout (sizePerThread [1, 1, 1, 8], threadsPerWarp [1, 2, 16, 1], warpsPerCTA [1, 4, 1, 1]); every load in the loop
  is `ld.global.v4` (`.cg` for weights); the products are `fma.rn.f32` (32 per token per step); the x tile is loaded
  once per thread, not once per row.
- Registers: gemm1 125 (depth 2) or 128 (depth 1), gemm2 142 (depth 2) or 126 (depth 1), 0 spills at 4 warps. The
  8-warp gemm1 at depth 2 spills 48 B, so the 8-warp config runs depth 1.
- Triton's software pipeliner does not touch these loops (no dot): `num_stages` 2 or 3 adds no async copies, so the
  prefetch is written by hand (`_stream4`, `_stream2`).

## Exactness and breakage

- Products: bf16 x bf16 in fp32 fma is exact; sums are fp32 in a fixed order (per thread j = 0..7 per step, then a
  tree over the 16 k-threads once). No lower precision anywhere; every rounding RNE on the fp32 bits.
- CPU: equals `moe_decode_stock_roundings` bit for bit on the m = 1 tail and m = 31 trained sets tried; on m = 8
  concentrated the largest difference is 7.6e-6 (fp32 sum order).
- Ragged: rows past N or columns past K are masked tiles; steps past K or N load nothing (the prefetch of the step
  after the last is fully masked). M = 1 takes the 1-token loop; an idle expert runs no loop; more than 8 tokens on one
  expert repeat the 8-token loop per group of 8 (it re-reads that expert's slab from HBM, correct but slower: at M = 64
  the bench routing puts 9 to 28 tokens on 14 to 16% of hit experts, about +15% bytes; `s7_fma_wide` adds a 16-token
  loop for them).
- int32: expert bases, rows and tokens are widened to int64 before multiplying by a stride; in-row offsets stay below K.
- Graph safety: no host syncs, every grid and allocation from shapes; the count dispatch is a device branch.

## Risks

- The 4 copies of the loop make a large kernel (instruction cache), and the 8-token copy sets the register count for
  all four.
- If 64 KB in flight per SM is not reached (warps stall on x loads, which hit L1 or L2), the stream falls toward the
  60-70% of pass 1's best kernels.
- 3.75 waves per gemm leave a partial last wave.
- M = 64: the repeat reads above (+15% bytes) can put the M = 64 row under gate 4's 0.95x floor (tuned stock is at
  75% of HBM there).
