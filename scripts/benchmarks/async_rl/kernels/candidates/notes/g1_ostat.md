# g1_ostat: no-sort gate/up + output-stationary down gemm with the top-k combine fused

seam: S5+S4+S1 (no-sort pair scan, swap-ab decode tiles, deterministic combine folded into the second gemm)

key: `moe_decode|out-stationary-combine|two-launch-tf32`

## Data flow at M = 30 (K = 2816, N = 352, E = 128, top-8, 240 pairs, 88 experts hit in the bench's routing)

Launch 1, `_g1_gate_up_kernel`, grid (128 experts, 11 gate tiles of 32 columns) = 1408 programs.
- Every program scans the 240 flat pair ids (two 128-wide steps), compacts its expert's pairs in pair order into a
  16-wide tile. 40 idle experts: 440 programs end after the scan.
- 968 active programs each stream 32 gate rows and the matching 32 up rows over the full hidden width:
  2 x 32 x 2816 x 2 B = 360 KB, 22 steps of BK = 128, 4 stages. x rows of the expert's tokens come from L2
  (about 2.7 rows x 5.6 KB per program, 14.7 MB of L2 reads in total).
- Swap-ab dots: [32, 128] weight x [128, 16] token columns, fp32 accumulators [32, 16] for gate and up.
- Epilogue: gate, up rounded to bf16; gelu_tanh(gate) rounded to bf16; times up in fp32, rounded to bf16; one bf16 row
  slice per pair stored to `act[pair, n]` (240 x 352 x 2 B = 169 KB in total).
- Program (e, 0) also writes the expert's work items: it counts every expert's pairs (4 x 2 steps of a [32, 128]
  compare), takes the number of 16-pair blocks the lower experts own as its first item index, stores its pair ids from
  there in pair order (padding the last block with -1) and its expert id per item; expert 0 stores the item count.
  Items at M = 30: about 88 to 92 (one per hit expert, two for an expert with more than 16 tokens).

Launch 2, `_g1_down_combine_kernel`, grid (2816 / 16 = 176 output tiles).
- Every program walks every item, so every program streams the same bytes: each hit expert's 16 rows of w2 for its
  columns, 16 x 352 x 2 B = 11 KB per expert, about 991 KB per program, 174 MB in total (each byte of w2 read once).
- One flattened loop over (item, 128-wide chunk of N): 3 chunks per item (128, 128, 96), about 270 iterations; the
  next item's tile loads are issued by the software pipeline while the current item's dot runs (8 stages in
  CONFIGS[0]).
- Per chunk: [16, 128] w2 tile x [128, 16] activation columns gathered by pair id (L2, masked to the item's pairs;
  29.7 MB of L2 reads over all programs), fp32 accumulator y [16, 16].
- On the item's last chunk: y times the routed weight in fp32, rounded to bf16 per pair (stock's second-gemm store),
  then added into the [16, 64-token] fp32 accumulator through a [16, 16] x [16, 64] dot with a 0/1 token-selection
  matrix at ieee precision. Each output gets exactly one nonzero product, so this is one exact fp32 addition per
  (pair, column); a token's slots are added in item order, i.e. expert order.
- After the loop: rounded to bf16 once and stored for the M real tokens (30 x 16 x 2 B per program).

No moe_align_block_size, no activation kernel, no [240, 2816] slot buffer and no moe_sum: 2 launches against stock's 5.

## Arithmetic

| | bytes (HBM) | programs | notes |
|---|---|---|---|
| launch 1 | 348.9 MB w13 + 0.2 MB act | 1408 (968 active) | 360 KB per active program |
| launch 2 | 174.4 MB w2 + 0.2 MB out | 176 | 991 KB per program, equal for all |
| total | 523.6 MB | | minimum the work must move: 523.4 MB |

At 85% of 4.8 TB/s the weight bytes take 128 us; with the one kernel boundary about 130 us against tuned stock's
146.5 us (74.5% of HBM): about 1.12x. At 80%: 136 us, 1.08x.

Compute that has to hide under the memory time: launch 1 tf32 mma 968 x 22 x 2 x (2 x 32 x 128 x 16) = 5.6 GFLOP;
launch 2 tf32 mma 176 x 270 x (2 x 16 x 128 x 16) = 3.1 GFLOP plus the selection dots 176 x 90 x 16 x 16 x 64 =
259 M fp32 fma (about 2 M fma per SM, 8 us of one SM's fma pipe, spread over a 43 us phase).

## Exactness

- gemm1 and gemm2 products: bf16 values widened to fp32 enter the tf32 mma unchanged (8 significant bits fit in 11), so
  every product is exact and the sums are fp32, as in stock's bf16 mma.
- Roundings: stock's, written as round-to-nearest-even on the fp32 bits.
- The combine: the same bf16 per-pair values as stock's moe_sum input, summed in fp32 in expert order instead of slot
  order; the selection dot adds exactly one nonzero product per output, so it is the plain fp32 addition.
- Deterministic: fixed item order, fixed chunk order, no atomics, no cross-program communication inside a launch.

## How it breaks, and what guards it

- Ragged tiles (K = 176, 184, N = 44, 36, 88): every load and store is masked on both dimensions.
- Idle expert: launch 1 runs no gemm iteration; it owns no items, so launch 2 never visits it.
- An expert with more than 16 tokens (concentrated routing, M = 64 on 8 experts): it owns several items, both launches
  loop over them.
- M = 1: 8 items of one pair each; the 64-token accumulator stores only row 0.
- Any top_k and any E: the scan runs over flat pair ids and expert chunks of 32, no constexpr derived from them.
- int32 overflow: every pointer offset that scales with an expert, a pair or a token is formed in int64.
- Graph safety: allocations and two launches; the item count is read on the device.

## Risks

- Launch 2 has 176 programs (1.33 per SM) with 4 KB of w2 per pipeline stage: if the pipeline does not keep about
  30 KB per SM in flight, launch 2 runs below HBM speed. bn2 = 256 and 512 (one chunk per item) are in CONFIGS.
- The per-item selection dot converts layouts through shared memory; 90 times per program.
- Program (e, 0) of launch 1 does the item prefix count (a few us of scan) before its gemm.
