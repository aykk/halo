# s2_splitk: split-K expert block, five fixed-grid launches

Key: `moe_decode|split-k|five-launch`. Kernel: `candidates/s2_splitk.py`.

## Data flow at M = 30 (K = 2816, N = 352, E = 128, top-8, P = 240 pairs)

Round 0 found 88 to 92 experts hit at M = 30 under the harness routing. The numbers below use 88, as `roofline.json` does.

| launch | grid (CONFIGS[0]) | active programs | reads | writes |
|---|---|---|---|---|
| 1 route | 128 | 128 | ids, 960 B per program (L2) | count[128], list[128 x 30] int32 |
| 2 gemm1 split-K | 128 x 11 x 4 = 5632 | 88 x 44 = 3872 | w13: 64 rows (32 gate + 32 up) x 704 K x 2 B = 90,112 B each, 349 MB total (HBM); x rows of the expert's tokens (L2) | fp32 partials, 4 x 240 x 704 x 4 B = 2.70 MB |
| 3 combine + act | 240 x 3 = 720 | 720 | 2.70 MB partials | act, 240 x 352 bf16 = 169 KB |
| 4 gemm2 | 128 x 22 = 2816 | 88 x 22 = 1936 | w2: 128 rows x 352 x 2 B = 90,112 B each, 174 MB total (HBM); act rows (L2) | y, 240 x 2816 bf16 = 1.35 MB |
| 5 slot sum | 30 x 6 = 180 | 180 | y, 1.35 MB | out, 169 KB |

- Minimum bytes (harness `moved_bytes`): 88 x 5,947,392 + 337,920 = 523.7 MB. The extra traffic (partials, act, y,
  each written once and read once) is about 8.5 MB, 1.6 % of the minimum, and most of it stays in L2.
- Each weight byte of a hit expert is read once from HBM. The one exception is an expert with more than 16 tokens: it
  loops over token blocks of 16 inside the same program, and later blocks re-read the program's own 90 KB slice, which
  is likely still in L2.
- Idle experts: the program loads `count[e]`, the `range(0, 0, 16)` loop does not run, and the program exits. That is
  1760 of the 5632 gemm1 programs and 880 of the 2816 gemm2 programs.
- Split-K: k_chunk = cdiv(cdiv(K, BLOCK_K), SPLIT) x BLOCK_K = 11 x 64 = 704, so the four splits are equal. Every gemm1
  program streams the same 90 KB, which keeps the tail of the last wave short. Stock's gemm1 programs stream 360 KB
  each (64 x 2816 x 2).
- Gemm2 programs stream 90 KB each (11 iterations of 32 x 128). Stock's default and tuned gemm2 tiles (BLOCK_N 64,
  BLOCK_K 128) give 3 K iterations of 45 KB per program, which is mostly pipeline fill.
- Occupancy: gemm1 needs about 10 KB of shared memory per stage (x 2 KB, gate 4 KB, up 4 KB) and two [16, 32] fp32
  accumulators. Gemm2 needs about 9 KB per stage. At 3 stages several CTAs fit on one SM.

## Roundings, in stock's order

1. Gemm1: fp32 products of bf16 values, fp32 accumulation. Stock keeps one accumulator over K; here SPLIT accumulators
   are added in split order 0..SPLIT-1 by one program per (pair, column block). The order is fixed, so the result is
   deterministic, and the error is fp32 summation error in a different order, far below the bf16 rounding that
   follows.
2. Gate and up are rounded to bf16 (stock's bf16 store of intermediate_cache1).
3. gelu_tanh(gate) in fp32, rounded to bf16, times up in fp32, rounded to bf16 (gelu_tanh_and_mul, out = (T)gelu(x)
   * y). The gelu is written g / (1 + exp(-2 inner)) with inner = sqrt(2/pi) (g + 0.044715 g^3). That is the same
   function as 0.5 g (1 + tanh(inner)), it is evaluated in fp32, and it saturates without NaN.
4. Gemm2: fp32 accumulation, then the routed weight multiplies the fp32 accumulator, then the bf16 store (stock's
   MUL_ROUTED_WEIGHT path).
5. moe_sum: the 8 slots are added in slot order in fp32, then rounded to bf16.

- Dots: the bf16 tiles are widened to fp32 and multiplied at input_precision "tf32". tf32 keeps 11 significant bits
  and bf16 values have 8, so the widening is exact, the tf32 operand conversion is exact, the products are exact in
  fp32, and the sum runs in fp32, as in a bf16 MMA. A direct bf16 `tl.dot` returns garbage under the CPU interpreter
  (raw bits, errors around 1e10), so this widening is also what lets `check` judge the kernel.
- fp32 to bf16: `_rne_bf16` adds 0x7FFF plus the lowest kept bit and masks. This is round to nearest, ties to even,
  which is what `cvt.rn.bf16.f32` does for finite values. The interpreter's `.to(tl.bfloat16)` truncates, so a plain
  cast would add a biased error on CPU only.

## How it breaks, and what guards it

- Ragged tiles: N = 352 = 11 x 32, so block_n1 = 32 has no ragged tile at the real size. The CPU fixtures' N = 44 and
  N = 88 give a ragged last tile, which is masked. K = 2816 = 44 x 64. A short K (176) leaves split programs with
  k_lo >= K: they run no iteration and store zero partials, so the combine never reads garbage.
- M = 1: P = 8 pairs and 8 active experts. The route kernel needs one chunk.
- One expert with every token (the concentrated routing): count = M, up to 4 token blocks at M = 64, and the list
  holds up to M entries because ids are distinct within a row.
- int32: the largest offsets are cast to int64 (expert x stride, token x stride, partial and y rows). The list index
  e x M is at most 128 x 64.
- Graph safety: the grids depend only on shapes. Loop bounds read `count` on device. Nothing is synced to the host.
  The buffers are allocated per call and fully written before they are read.
- Determinism: no atomics. Every sum runs in a fixed order (k in order, splits 0..SPLIT-1, slots 0..7).

## Speed case

- Expected time: the gemm streams at 85 to 90 % of 4.8 TB/s give 523.7 MB / 4.1 to 4.3 TB/s = 122 to 128 µs. The
  three small kernels and the launch boundaries add about 8 µs. That is about 130 to 136 µs against stock's 146.5 µs
  (tuned, roofline round) or 153.0 µs (tuned, round 0b), so about 1.05 to 1.12x.
- Risks to speed: 1760 idle gemm1 programs (cheap, but not free); the extra traffic for the tf32 operand conversion
  (registers and shared memory, not HBM); BLOCK_M = 16 rows of MMA for about 2.7 tokens per expert (compute is cheap
  here).
