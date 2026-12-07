# s1_streamk: a fixed grid of persistent programs takes equal shares of the hit experts' streams

Key `moe_decode|stream-experts|balanced-units`. File: `candidates/s1_streamk.py`. Same per-segment kernel body as
`s1_stream` (notes in `s1_stream.md`); what changes is who streams what.

## Data flow at M = 30 (K = 2816, N = 352, E = 128, top-8)

- Units: each hit expert is cut into U = 11 units of BLOCK_N = 32 intermediate rows. A unit is gate rows [32, 2816],
  up rows [32, 2816] and w2 columns [2816, 32]: 540,672 bytes, the same for every unit (352 = 11 x 32).
- Schedule: every program loads the 240 ids and takes a histogram of them (tl.histogram, 128 bins, masked), so every
  program knows A, the number of hit experts, and the a-th hit expert in id order. T = 11 A units (~1012 at A = 92).
  Program p of 132 takes units [p T // 132, (p + 1) T // 132): 7 or 8 units, 3.8 to 4.3 MB each, whatever the
  routing. All 132 SMs stream, one CTA each (~121 KB shared memory; config 2 runs 264 CTAs, two per SM).
- Segments: a program walks its range one expert at a time. An expert spans 11 units and a program 7.7, so an expert
  is split across 2 or 3 programs (~2.4 segments per expert on average). For a segment (expert e, chunks [c0, c1)):
  scan ids for e's pairs, then phase 1 over (chunk, 256-column step) with tiles gate [32, 256] + up [32, 256]
  (32 KB, rows of 512 contiguous bytes), activation stored in the pairs' scratch rows for these columns only; a
  barrier inside the program; phase 2 over (256-row block, chunk) with w2 tiles [256, 32] (rows of 64 contiguous
  bytes, the block's [256, (c1 - c0) x 32] span read in consecutive steps), fp32 sum over the segment's chunks stored
  in the pair's partial row for segment start c0.
- Combine: 30 x 11 programs. Each recomputes the schedule from the ids, so for each slot it knows which chunks start
  a segment (chunk 0, or a chunk where some program's range starts); it adds those partials in chunk order in fp32,
  multiplies by the routed weight, rounds to bf16 (stock's cache 3), adds the 8 slots in slot order in fp32, rounds
  once. Rows of the partial buffer that start no segment are never written and never read (masked loads).

## Roundings

As `s1_stream` up to gemm2. Gemm2's fp32 sum is split into 2 or 3 segment sums added in fp32 in chunk order before
the routed weight and the bf16 rounding: fp32 throughout, so no rounding stock does not do. CPU check against the
stock stand-in: rel_l2 equal to 4 digits on the fixtures; max |out - stock| one bf16 ulp on two sets.

## Arithmetic (best stock row is tuned stock, round0b-tune.json)

- Minimum bytes at M = 30: 547.5 MB; tuned stock 152.99 us (74.55% of HBM).
- Extra traffic: fp32 partials 240 pairs x ~2.43 segments x 11,264 B = 6.6 MB written and read (13.1 MB), activation
  and out 0.34 MB: +2.5%.
- Launches: 2.
- Time: 561 MB at 88% of 4.8 TB/s (all SMs, the shape of the measured 91.1% read ceiling) is 133 us, plus ~3 us of
  combine: ~136 us, 1.12x tuned stock. At 85%: ~141 us, 1.09x.

## Risks

- The partial buffer is allocated as [pairs, U, K] fp32 (29.7 MB at M = 30, 63 MB at M = 64) though only ~2.4 of
  the U rows per pair are touched.
- Every program and every combine program recomputes the histogram (512 ids, 128 bins); tl.histogram lowers to
  integer shared-memory atomic adds inside one CTA: counts, no ordering, nothing shared between programs.
- ~2.4 segments per program, each with two pipeline fills and drains and a barrier: more bubbles than `s1_stream`.
- BLOCK_N = 32 puts the weight rows on the mma's M side at 32, below wgmma's 64: phase 1 runs mma.sync (tf32),
  phase 2 wgmma.
- w2 rows of 64 contiguous bytes per unit (two sectors); consecutive units of a segment read the rest of each row in
  the following steps.
- The balance assumes all units cost the same; PROGRAMS = 132 matches H200's SM count, not other GPUs.
