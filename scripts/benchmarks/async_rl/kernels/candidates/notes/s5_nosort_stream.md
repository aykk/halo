# s5_nosort_stream: no token-sorting step, the down gemm streamed in long per-program runs

Key: `moe_decode|no-sort-scan|streamed-down-tiles`. File: `candidates/s5_nosort_stream.py`.
Same route scan, gate/up kernel and slot sum as `s5_nosort_scan` (see its notes); only the down gemm differs.

## Data flow at M = 30 (bench shape: K = 2816, N = 352, E = 128, top-8)

1. `_gate_up_kernel`, grid (128, 11): one masked [64, 8] load of topk_ids gives the expert's route count and its first
   16 routes in token order; an idle expert's program ends there. Live program streams gate and up rows (2 x 32) x 2816
   of w13[e] = 360 KB in 22 k-steps, fused gelu-tanh x up epilogue, bf16 act[token * 8 + slot].
2. `_down_stream_kernel`, grid (E, cdiv(K, bo2 x tiles2)) = (128, 11) at bo2 = 64, tiles2 = 4: a program owns 256
   consecutive rows of w2[e] (180 KB) and walks (tile, reduction step) as one flattened loop of 4 x 3 = 12 steps of
   [128 n x 64 rows] (16 KB, 256 B contiguous per row); the last step of a tile multiplies the fp32 accumulator by the
   routed weight, rounds to bf16, stores y and restarts the sum at zero. The software pipeline keeps the next tile's
   loads in flight across the boundary, and one route scan serves 180 KB instead of 90 KB (s5_nosort_scan) or 45 KB
   (stock's gemm2 tile).
3. `_slot_sum_kernel`, grid (30, 6): fp32 slot-order sum of y, rounded to bf16 once.

Launches: 3 (stock: 5).

## Arithmetic

- 88 hit experts at M = 30 (bench), 5.95 MB each: 523 MB; 93 at M = 32: 553 MB. Tuned stock 146.5 us (74.5%) at
  M = 30, 154.2 us (74.9%) at M = 32; read ceiling 91.1% / 91.7%.
- Live programs at M = 30: gemm1 968 x 360 KB, gemm2 968 x 180 KB (s5_nosort_scan: 1936 x 90 KB), slot sum 180.
- Shared memory: gemm1 80 KB, gemm2 4 stages x (act 4 KB + w 16 KB) = 80 KB: 2 programs per SM.
- Extra traffic ~3 MB (act, y, out), 0.6%. MMA work 8.4 GFLOP tf32, as in s5_nosort_scan.
- Expected: 85% of HBM -> 128 us at M = 30 (1.14x tuned stock). The A/B against s5_nosort_scan isolates the down
  gemm's program length (180 KB flattened against 90 KB per tile).

## Exactness and breakage

As in s5_nosort_scan: widened bf16 operands at tf32 (exact products, fp32 sums), RNE roundings at stock's four points,
the slot sum in fp32 rounded once, gelu as g / (1 + exp(-2u)). Tiles past K in a program's last slab (K not a
multiple of 256) load and store nothing. CPU output equals the stock-roundings stand-in bit for bit on the sets tried.

## Risks

- tf32 at half the bf16 mma rate plus one convert per weight element (shared with s5_nosort_scan).
- The flattened loop computes its tile index with an integer divide per step and stores under a branch; if Triton's
  pipeliner declines to pipeline the loop with the conditional store, the stream degrades to one load in flight.
- 968 gemm2 programs over 264 resident slots is 3.7 waves; the last wave runs with fewer programs in flight.
