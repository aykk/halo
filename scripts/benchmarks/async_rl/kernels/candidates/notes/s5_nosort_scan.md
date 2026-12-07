# s5_nosort_scan: moe_decode with no token-sorting step

Key: `moe_decode|no-sort-scan|per-tile-programs`. File: `candidates/s5_nosort_scan.py`.

## Data flow at M = 30 (bench shape: K = 2816, N = 352, E = 128, top-8)

1. `_gate_up_kernel`, grid (E, cdiv(N, bn1)) = (128, 11) at bn1 = 32: 1408 programs, fixed by E and the shapes.
   - Each program loads topk_ids once as a masked [64, 8] int32 tile (one load covers M <= 64), compares with its
     expert id, and in the same pass gets the route count, a cumsum rank per token and the compacted (token, slot) of
     its first BLOCK_M = 16 routes (pick matrix [16, 64]). Count 0: the route loop never runs and the program ends.
   - Live program: streams 2 x 32 rows (gate rows n, up rows N + n) x 2816 of w13[e] = 360 KB in 22 k-steps of 128
     (16 KB of weights per step), gathers the live x rows (masked rows move no bytes), two fp32 accumulators [16, 32].
   - Epilogue: gate and up rounded to bf16 (RNE), gelu-tanh of the bf16 gate rounded to bf16, times up in fp32,
     rounded to bf16, stored to act[token * 8 + slot, n] (bf16 [240, 352] = 169 KB).
2. `_down_kernel`, grid (E, cdiv(K, bo2)) = (128, 22) at bo2 = 128: same scan, then streams 128 rows x 352 of w2[e]
   = 90 KB in 6 reduction steps of 64 (5 x 64 + 32), reads the live act rows, fp32 accumulator [16, 128] times the fp32
   routed weight, rounded to bf16, stored to y[token * 8 + slot] (bf16 [240, 2816] = 1.35 MB).
3. `_slot_sum_kernel`, grid (M, cdiv(K, 512)) = (30, 6): out[t] = bf16(sum over slots 0..7 of y[t, slot]) in fp32, slot order.

Launches: 3 (stock: moe_align_block_size, gemm1, gelu_tanh_and_mul, gemm2, moe_sum = 5).

## Arithmetic

- Weights per hit expert: w13 2 x 352 x 2816 x 2 B = 3.96 MB, w2 2816 x 352 x 2 B = 1.98 MB, total 5.95 MB.
- Bench round (round0b-tune.json / roofline.json): 88 experts hit at M = 30, 93 at M = 32. Fewest bytes: 523 MB at
  M = 30, 553 MB at M = 32. Tuned stock: 146.5 us (74.5% of HBM) at M = 30, 154.2 us (74.9%) at M = 32. Measured
  read ceiling: 91.1% / 91.7%.
- Extra traffic of this kernel: act 169 KB written and read, y 1.35 MB written and read, out 169 KB: ~3 MB, 0.6%.
- Live programs at M = 30: gemm1 88 x 11 = 968 (360 KB each), gemm2 88 x 22 = 1936 (90 KB each), slot sum 180.
- Shared memory (sm_90 compile passes): gemm1 4 stages x (x 4 KB + w 16 KB) = 80 KB, gemm2 4 x (2 KB + 16 KB) = 72 KB,
  so 2 programs per SM, 3 stages x 16-20 KB in flight each, ~100 KB in flight per SM.
- MMA work (block_m 16, tf32): gemm1 88 x 16 x 704 x 2816 x 2 = 5.6 GFLOP, gemm2 2.8 GFLOP: 8.4 GFLOP, 16 flop per
  weight byte; at 85% of HBM that is ~65 TFLOP/s of tf32 mma.sync, a fraction of what an H200 issues.
- Expected: 85% of HBM -> 128 us at M = 30 (1.14x tuned stock); 80% -> 136 us (1.08x). What it removes from stock:
  two launches (the alignment and the activation), the cache1 round trip, the padded sorted-id buffers.

## Exactness

- Products: bf16 tiles widened to fp32, tl.dot at input_precision "tf32": tf32 keeps 10 mantissa bits, a bf16 value
  has 7, so the mma sees the bf16 values unchanged; products exact, sums fp32, as stock's bf16 mma with fp32 acc.
- Roundings: RNE on the fp32 bits (`_bf16_rne`), the same as cvt.rn.bf16.f32, at the four points stock rounds:
  gemm1 output, gelu of the gate, gelu x up, gemm2 output after the routed weight; then the fp32 slot sum rounded once.
- GELU: g / (1 + exp(-2u)), u = sqrt(2/pi)(g + 0.044715 g^3): equal to 0.5 g (1 + tanh u) in real arithmetic,
  without the fp32 cancellation of 1 + tanh u at negative u. Saturates to g or -0.0, never NaN for finite g.
- On CPU the output equals the stock-roundings stand-in bit for bit on the sets tried (max diff 0.0).

## How it breaks, checked

- Idle expert: count 0, no loop iteration, nothing stored; every (token, slot) has exactly one expert, so act and y
  are fully written by the experts that are hit.
- More than 16 routes on one expert (concentrated routing, M up to 64): the route loop takes the next 16-row tile and
  re-streams that expert's weight slab (from L2 when it stayed there). Correct; slower only on that expert.
- M = 1: 8 routes, each expert count <= 1. Ragged K, N, output tiles: masked loads (no traffic) and masked stores.
- int32 overflow: expert, row and token offsets are widened to int64 before the stride multiply.
- Graph safety: no host sync, grid from shapes only, three torch.empty workspaces, no state, nothing per buffer.
- Determinism: fixed tile order and fixed reduction order, no atomics.

## Risks

- tf32 mma.sync runs at half the bf16 rate and the widening adds one convert per weight element; if Triton routes the
  widened operand through shared memory again or spills, the gemms fall below the stock kernel's bandwidth.
- Each gemm2 program (90 KB) starts with a route scan (one 2 KB load, a cumsum, a [16, 64] reduction) before its
  first weight load; with ~1936 live programs that latency is hidden only by the co-resident program.
