# s3_fused2_whole: GEMM1 -> gelu_tanh * up -> GEMM2 in one program per (expert, token block)

Key: `moe_decode|fused-gemm1-gemm2|whole-expert-on-chip`. File: `candidates/s3_fused2_whole.py`.

## Data flow at M = 30 (bench: 88 experts hit, K = 2816, N = 352, E = 128, top-8, P = 240 pairs)

Launch 1, `_s3_whole_expert_kernel`, grid E x cdiv(M, BLOCK_T) = 128 x 2 = 256 programs; 88 stay after the id scan
(plus one per expert holding more than 16 tokens), one per SM, 44 SMs idle at M = 30.
- Token selection as in s3_fused2_splitn: inclusive cumsum over the 240 ids, the r-th match is the pair, no sort.
- GEMM1: all 352 gate rows and 352 up rows of w13[e] (3.96 MB) stream once in [512, 16] tiles (rows 352..511 masked,
  no traffic), 176 steps, against [16, 16] token columns of x. Accumulators [512, 16] x 2 fp32 in registers.
- Activation in registers with stock's bf16 roundings (RNE on the fp32 bits).
- GEMM2 in the same program: w2[e] (1.98 MB) streams once in [16, 512] tiles against the [512, 16] activation; each
  [16, tokens] fp32 result takes the routed weight and is stored bf16 into `slot_rows[pair, k]`: stock's second-gemm
  store (cache3), with the gemm1 output and the activation never written anywhere.
- When N > BLOCK_N (never at the bench's size with BLOCK_N = 512) the program walks the intermediate in chunks; the
  earlier chunks' fp32 GEMM2 sums go to this program's own rows of a carry buffer, read back by the next chunk after a
  CTA barrier (`tl.debug_barrier`, no cross-program waiting). The carry is a 1-element dummy when one chunk covers N.

Launch 2, `_s3_whole_combine_kernel`, grid M x cdiv(K, 256) = 330 programs: one [8, 256] bf16 tile of the token's
slots, added in slot order in fp32, RNE, bf16 store (stock's moe_sum).

Traffic: weights 523.4 MB once; slot rows 240 x 2816 x 2 = 1.35 MB written and read (stock's cache3 alone); x via L2.
Stock adds cache1 and cache2 round trips (0.5 MB) and three more launches.

## Roundings against stock
Identical recipe to s3_fused2_splitn (tf32 on fp32-widened bf16 tiles, exact products and fp32 sums; RNE bf16 on the
fp32 bits; gelu as h / (1 + exp(-2u))), except the GEMM2 sum is one fp32 accumulator per output, as stock's. CPU: max
|diff| 0.0 against the stock stand-in on the m = 31 fixture with BLOCK_N = 512 and with BLOCK_N = 64 (two chunks).

## Occupancy (sm_90 compile with 16-divisibility hints)
| config | regs | smem | CTAs/SM |
|---|---|---|---|
| BN512 BK16 BK2 16 w8 s4 (CONFIGS[0]) | 195 | 99.3 KB | 1 |
| BN512 BK16 BK2 16 w8 s6 | 195 | 164.9 KB | 1 |
| BN512 BK16 BK2 32 w8 s4 | 191 | 99.3 KB | 1 |
| BN512 BK16 BK2 16 w16 s4 | 124 | 99.3 KB | 1 |
| BN256 BK32 BK2 32 w8 s3 (two chunks + carry at N = 352) | 189 | 69.6 KB | 1 |
| BN64 BK32 BK2 32 w4 s3 (CPU coverage of the carry path) | 114 | 20.5 KB | 4 |
BK = 32 at BN = 512 took 255 registers and spilled; dropped.

## Arithmetic against tuned stock (roofline.json: 146.5 us = 74.5% of HBM at M = 30, 154.2 us = 74.9% at M = 32)
- 88 programs of 5.95 MB each. At 85% of HBM (4.08 TB/s) each SM must pull 46 GB/s; at the measured read ceiling
  (91.1%) 50 GB/s. In flight per SM: 3 stages x 32.5 KB = 98 KB, enough for ~1 us of loaded latency at that rate.
- 85% = 128 us (1.14x), 80% = 136 us (1.08x). Extra traffic 2.7 MB (0.5%).
- MMA: N padded 352 -> 512 (31% of the tensor work on zero rows), ~138 MFLOP per program at tf32, ~37 us per SM,
  overlapped with the 115+ us stream only if the wgmma waits stay off the load path.

## Risks
- One CTA per SM must sustain ~46-50 GB/s; if a single SM cannot, the kernel is SM-bound well below stock.
- M = 8 (41 experts, stock tuned 77.4 us): 41 SMs would need ~73 GB/s each just to stay within 0.95x of stock; likely
  slower than stock at M = 8. M = 64 (109 experts + extra token blocks) can exceed 132 SMs and start a second wave.
- 44 idle SMs at M = 30.
