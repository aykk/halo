# s1_stream: one program per hit expert streams w13, then w2

Key `moe_decode|stream-experts|flat-chunked`. Files: `candidates/s1_stream.py`; sibling `candidates/s1_streamk.py`
(notes in `s1_streamk.md`).

## Data flow at M = 30 (K = 2816, N = 352, E = 128, top-8)

- Grid: 128 programs, one per expert id. Each loads the 240 ids (P_PAD = 512, masked), counts its matches and ranks
  them with a cumsum. About 92 experts are hit (round 0: 92 at M = 30); the other ~36 programs end after the scan.
  Hit programs take one SM each: 92 of 132 SMs stream, one CTA per SM (shared memory ~108 to 116 KB).
- Pairs: a program holds up to BLOCK_T = 16 of its (token, slot) pairs, in ascending pair order (about 2.6 at
  M = 30). An expert with more than 16 pairs loops over blocks of 16 and streams its weights again for each block:
  at M = 30 that does not happen with trained routing; at M = 64 a popular expert can pass 16 (config 2 has
  BLOCK_T = 32).
- Phase 1 (w13, 3.96 MB per expert): one flattened loop over 6 chunks of 64 intermediate rows x 22 steps of 128 hidden
  columns. Each step loads gate [64, 128] and up [64, 128] bf16 (32 KB, rows of 256 contiguous bytes) and the
  pairs' x columns [128, 16] (4 KB, from L2). Both tf32 wgmma m64n16k8 accumulate in fp32. At a chunk's last step the
  epilogue rounds gate and up to bf16, computes the gelu, rounds it, multiplies by up and rounds again, and stores
  [64, 16] bf16 into the scratch row of each pair (cache 2: 240 x 352 bf16 = 169 KB). The loop keeps loading the
  next chunk while the epilogue runs (Triton pipelines across the branch: 20 async copies, cp.async, 3 stages
  in flight, ~96 KB per SM).
- Barrier inside the program (bar.sync): phase 2 reads columns other threads of the same CTA wrote.
- Phase 2 (w2, 1.98 MB per expert): one flattened loop over 11 blocks of 256 hidden rows x 6 chunks. Each step loads
  w2 [256, 64] (rows of 128 contiguous bytes; the 256 x 704 B block is contiguous over the 6 chunks) and the
  activation [64, 16] (L1/L2). At a block's last chunk the fp32 sum is multiplied by the routed weight, rounded to
  bf16 and stored per pair (cache 3: 240 x 2816 bf16 = 1.35 MB).
- Slot sum: 30 x 11 programs; each adds a token's 8 bf16 slot rows in slot order in fp32, rounds once.

## Roundings against stock (vLLM v0.32.0)

| step | stock | here |
|---|---|---|
| gemm1 | bf16 tl.dot, fp32 accumulate, bf16 store | bf16 values in tf32 wgmma (exact products), fp32 accumulate, RNE to bf16 |
| gelu | fp32 tanh form, bf16 result | fp32 g / (1 + exp(-2z)) (the same function), RNE to bf16 |
| act x up | bf16 x bf16, bf16 | fp32 product of the two bf16 values, RNE to bf16 |
| gemm2 | bf16 tl.dot, fp32 acc x routed weight, bf16 store | same values, tf32, fp32 acc x weight, RNE to bf16 |
| moe_sum | slots in slot order | fp32 in slot order, RNE once |

Only the order of fp32 additions inside a gemm differs. CPU check (fixtures and the g3_moe breaker cases): worst
rel_l2 0.004619 against fp32 truth, every config.

## Arithmetic (best stock row is tuned stock, round0b-tune.json)

- Minimum bytes at M = 30: 92 x 5,947,392 + 337,920 = 547.5 MB. Tuned stock: 152.99 us = 74.55% of HBM.
- Extra traffic: cache 3 written and read (2.7 MB), cache 2 (0.17 MB), out (0.17 MB): +0.6%.
- Launches: 2 (stock 5: align, gemm1, activation, gemm2, moe_sum).
- Time: 547.5 MB at 85% of 4.8 TB/s is 134 us, plus ~2 us of slot sum: ~136 us, 1.12x tuned stock. At the measured
  read ceiling (91.1% at M = 30) ~127 us, 1.20x; at 80% ~145 us, 1.06x.

## Risks

- Only ~92 SMs stream. Whether one CTA per SM with ~96 KB in flight reaches 85% of HBM is the open question;
  `s1_streamk` keeps all 132 SMs busy at the cost of fp32 partials.
- Weight tiles load as 8-byte cp.async (sizePerThread 4 in the compiled layout), x and activation tiles as 16-byte.
- One pipeline drain per pair block between the phases (barrier), ~1 us per program.
- An expert with more than BLOCK_T pairs streams its weights once per block (M = 64 hot routing: 4 times).
- The interpreter cannot show whether Triton pipelines the flattened loop's branch well; config 3 is the nested
  form.
