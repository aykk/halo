# s3_fused2_splitn: GEMM1 -> gelu_tanh * up -> GEMM2 in one kernel, split along the intermediate width

Key: `moe_decode|fused-gemm1-gemm2|split-n-fp32-partials`. File: `candidates/s3_fused2_splitn.py`.

## Data flow at M = 30 (bench: 88 experts hit, K = 2816, N = 352, E = 128, top-8, P = 240 pairs)

Launch 1, `_s3_split_expert_kernel`, grid E x cdiv(M, BLOCK_T) x cdiv(N, BLOCK_N) = 128 x 2 x 3 = 768 programs.
- Each program loads the 240 routed ids (one 2 KB read, L2), counts its expert's matches and exits at once when its
  token block is empty: 264 programs stay (88 experts x 3 slices), plus 3 per expert holding more than 16 tokens.
- The r-th match is the pair whose inclusive cumsum equals r + 1: `pair`, `token = pair // top_k`, no sort.
- GEMM1: gate rows [s*128, s*128+128) and the matching up rows of w13[e] (2 x 128 x 2816 bf16 = 1.44 MB; the third
  slice holds 96 rows, 1.08 MB) stream once in [128, 32] tiles, 88 steps, against [32, 16] gathered token columns of x
  (L2). Weight rows beyond N are masked, so they cost no traffic.
- Activation in registers: bf16 RNE of both accumulators, gelu_tanh of the bf16 gate rounded to bf16, times up in fp32,
  rounded to bf16 (stock's gelu_tanh_and_mul). Nothing goes to memory.
- GEMM2: w2[e, :, slice] (2816 x 128 bf16 = 0.72 MB, rows of 256 contiguous bytes) streams once in [32, 128] tiles
  against the [128, 16] activation; the fp32 [32, tokens] result goes to `part[slice, pair, k]`.
- Weight bytes: 88 x 5.95 MB = 523.4 MB, each byte read once (two token blocks of one expert re-read it from L2).

Launch 2, `_s3_split_combine_kernel`, grid M x cdiv(K, 256) = 330 programs: per token and 256 columns, one [8, 256]
fp32 tile per slice (3 loads), slices added in slice order, times the routed weight in fp32, RNE to bf16 per slot,
slots added in slot order in fp32, RNE, bf16 store.

Extra traffic: partials 3 x 240 x 2816 x 4 = 8.1 MB written and read (3.1% of the weights each way, written while
w2 streams, so much of it is read back from the 50 MB L2). Stock writes and re-reads its two intermediate caches
(cache1 [240, 704] bf16, cache2 [240, 352] bf16) and cache3 [240, 2816] bf16: 1.9 MB each way, in five launches
(align, gemm1, activation, gemm2, sum).

## Roundings against stock
- GEMM1 / GEMM2 products: bf16 tiles widened to fp32 into tl.dot at tf32. tf32 keeps 10 mantissa bits, bf16 has 7, so
  each product is exact and the sum is fp32, as stock's bf16 mma with an fp32 accumulator. The widening exists because
  Triton 3.9's interpreter runs a bf16 tl.dot as np.matmul on the raw uint16 bits (`interpreter.py` create_dot).
- bf16 rounding is done on the fp32 bits (`(b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000`), which is cvt.rn.bf16.f32 for
  finite values; the interpreter's own fp32 -> bf16 cast truncates (`cast_impl` passes no rounding mode).
- gelu: `h / (1 + exp(-2u))`, u = sqrt(2/pi) (h + 0.044715 h^3), equal to 0.5 h (1 + tanh u) without the cancellation
  of 1 + tanh u at negative u. Same function as stock's gelu_tanh_and_mul.
- GEMM2: the fp32 sum over the slices replaces stock's single fp32 accumulator; one fp32 sum either way, then the
  routed weight in fp32 and one bf16 rounding.
- CPU check: bit-equal to `moe_decode_stock_roundings` on the m = 31 fixture (max |diff| 0.0), rel_l2 4.531e-3 worst
  over every set, equal to the stock stand-in's own error.

## Occupancy (sm_90 compile with 16-divisibility hints, as the GPU launch specializes)
| config | regs | smem | CTAs/SM | programs at M = 30 / 32 / 64 |
|---|---|---|---|---|
| BN128 BK32 BK2 32 w4 s3 (CONFIGS[0]) | 165 | 36.9 KB | 3 (396 slots) | ~264 / ~279 / ~330+ |
| BN64 BK32 BK2 32 w4 s4 | 91 | 29.7 KB | 5 (660) | ~528 / ~558 / ~654 |
| BN128 BK16 BK2 32 w4 s4 | 125 | 27.1 KB | 4 (528) | as CONFIGS[0] |
| BN128 BK16 BK2 64 w4 s6 | 144 | 44.5 KB | 3 (396) | as CONFIGS[0] |
| BN256 BK16 BK2 32 w8 s4 | 122 | 50.2 KB | 2 (264) | ~176 / ~186 / ~218 |

Every active program is resident at once at M = 30 and 32 (one wave). The fp32 widening costs registers: the first
version with BK = 64 took 255 registers and spilled (2 CTAs/SM, 264 slots, a second wave at M = 32).

## Arithmetic against tuned stock (roofline.json: 146.5 us = 74.5% of HBM at M = 30, 154.2 us = 74.9% at M = 32)
- Floor for the weights at 4.8 TB/s: 109.1 us at M = 30 (523.7 MB). Measured read ceiling 91.1% = 119.8 us.
- With the 16 MB of partials at HBM cost: 85% of HBM = 132 us (1.11x), 88% = 128 us (1.15x), 80% = 141 us (1.04x).
- MMA at tf32 with 16 token columns: ~35 MFLOP per program, ~3.7 TFLOPS per SM, ~23 us per SM at 2-3 programs per SM,
  overlapped with the streams.

## Risks
- tf32 mma runs at half the bf16 rate and needs the fp32-widened tiles in registers (165 regs); a compiler that does not
  overlap the conversion with the cp.async stream would leave the SM issue-bound.
- Partials (16 MB round trip) are 3% of the weight bytes; if L2 evicts them it is HBM traffic.
- M = 64 with more than ~45 extra token blocks would overflow 396 slots into a short second wave.
- Breaks checked by reading: ragged K and N tiles (masked), idle experts (early exit), M = 1 (8 programs per slice),
  an expert with all 64 tokens (4 token blocks), int32 offsets (largest w13 offset 2.5e8 elements, cast to int64 anyway).
