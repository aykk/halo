# s2_splitk_fusedact: split-K expert block, split combine and activation folded into gemm2

Key: `moe_decode|split-k|fused-act-gemm2`. Kernel: `candidates/s2_splitk_fusedact.py`. The route kernel, the split-K
gemm1 and the slot sum are the same as in `s2_splitk` (see `notes/s2_splitk.md`). The change: launch 3 (combine +
activation) is gone. Gemm2 reads the fp32 partials itself and builds each bf16 activation chunk just before its dot.
The `act` buffer is gone too.

## Data flow at M = 30 (K = 2816, N = 352, E = 128, top-8, P = 240 pairs, 88 experts hit)

| launch | grid (CONFIGS[0]) | active programs | HBM reads | other traffic |
|---|---|---|---|---|
| 1 route | 128 | 128 | none | ids from L2; count and list, 16 KB |
| 2 gemm1 split-K | 128 x 11 x 4 = 5632 | 3872 | w13, 90,112 B each, 349 MB | writes fp32 partials, 2.70 MB |
| 3 gemm2 + combine + act | 22 x 128 = 2816 | 1936 | w2, 90,112 B each, 174 MB | reads partials: SPLIT x 2 x count x N x 4 B per program, 59.5 MB in total (22 tiles x 240 pairs x 4 x 704 x 4 B), from L2; writes y, 1.35 MB |
| 4 slot sum | 30 x 6 = 180 | 180 | none | reads y 1.35 MB; writes out 169 KB |

- Minimum bytes: 523.7 MB, as for s2_splitk.
- The gemm2 grid is (output tile, expert): the 22 tiles of one expert are adjacent program ids. They re-read the
  same partial rows close together in time, while the 2.70 MB of partials still sit in L2, and they read w2[e] as one
  contiguous 1.98 MB block.
- Each w2 tile's activation chunk is recomputed by each of the expert's 22 output tiles from the same partials, in
  the same order, with the same roundings, so all tiles see bit-identical activations. The cost is about 4 elements
  per thread per chunk at 4 warps for the gelu (one exp, one division), and 8 gathered [16, 32] fp32 loads per chunk
  at SPLIT = 4. Only the count live rows fetch, about 3 at M = 30.

## Roundings

These are the same as s2_splitk, in stock's order:
1. fp32 split partials are added in order 0..SPLIT-1.
2. Gate and up are rounded to bf16.
3. gelu_tanh(gate) is rounded to bf16, multiplied by up in fp32, and rounded to bf16.
4. Gemm2 runs in fp32 and takes the routed weight in fp32 before the bf16 store.
5. The slot sum runs in fp32 in slot order, then rounds to bf16.

The dots use bf16 values widened to fp32 at input_precision "tf32", which is exact for bf16 values. Rounding goes
through `_rne_bf16`, ties to even.

## How it breaks

- Gemm2 reads partial rows only for live list slots (masked by `slot < count`). Every pair's partials exist for
  every split, because gemm1 writes all SPLIT partial rows of every pair of a hit expert, zero rows included when
  k_lo >= K.
- Masked lanes load 0 and gelu(0) * 0 = 0. Dead rows contribute nothing, and their y rows are not stored.
- The partial buffer index (s x P + p) x 2N is computed in int64. At M = 64 it is at most 3 x 512 x 704 + 511 x 704.

## Speed case

- One fewer launch and one fewer buffer round trip than s2_splitk. Gemm2 adds about 59.5 MB of L2 reads at SPLIT = 4
  (29.7 MB at SPLIT = 2, config 1), against 174 MB of w2 from HBM.
- Expected time: about 127 to 133 µs, against stock's 146.5 µs (tuned, roofline round) or 153.0 µs (round 0b). That
  is about 1.08 to 1.15x, if the L2 reads stay hidden under the w2 stream. If they do not, config 1 (SPLIT = 2,
  BLOCK_K 128) halves them.
