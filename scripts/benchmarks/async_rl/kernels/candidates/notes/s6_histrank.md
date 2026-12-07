# s6_histrank: the rank from per-chunk histograms

Key: `vocab_pass|histrank|below-max-bins`. File: `candidates/s6_histrank.py`. Two launches, no state.

## Data flow at M = 30 (V = 262,144, CONFIGS[0]: chunk 4096, block 1024, 32 bins of width 0.5, 4 warps)

- Grid (30, 64) for both launches: 1,920 programs, about 14.5 per SM over 132 SMs.
- Launch 1, program (row, chunk), 4096 logits = 16 KB:
  - pass a reads the chunk once (31.5 MB over the batch): chunk max; Gumbel argmax with the noise from
    `triton_noise.gumbel_noise(seed[idx_mapping[row]], pos[row], token)`, skipped as a whole on a temperature-0 row
    (plain argmax), first index on ties (strict `>` across tiles, `tl.max` first index inside a tile).
  - pass b re-reads the same 16 KB from the same program (L1/L2): sum of exp(x - max) against the final chunk max (no
    online rescaling), and a 32-bin `tl.histogram` of the bin `floor(min((max - x) * 2, 31))` (-inf to bin 31),
    masked to the live tail. It stores the inclusive prefix counts.
  - writes 4 + 32 int32 per program: 276 KB for the batch. The chunk-0 program zeroes `rank[row]`.
- Launch 2, program (row, chunk):
  - reads the row's 64 chunk Gumbel maxima (256 B), takes the largest, earliest chunk on a tie: with the first-index
    rule inside each chunk this is stock's global first index (stock: first index per 1024-block, then `argmax`
    over blocks, which takes the first block).
  - reads the winner's index and its logit x.
  - chunk 0 only: combines the split log-sum-exp in chunk order (a chunk of only -inf adds 0) and writes `sampled`
    (int64) and `logprob = x - max - log(sum)`.
  - its share of `count(row >= x)`:
    - chunk max < x: 0, nothing read;
    - else b = bin of x below this chunk's max (same helper, same fp32 operands as launch 1). Bins before b hold only
      logits > x, bins after b only logits < x (the bin map never increases with the value). Share = prefix count
      before b, plus 0 when bin b is empty, plus 1 when this chunk holds the sampled token and bin b holds only it,
      else an exact recount of the chunk's logits >= x (the only rescan, 16 KB from L2).
  - adds the share with an int64 `atomic_add`. Integer addition does not depend on order, so two runs agree bit for bit.

## Arithmetic

- Bytes: 31.5 MB read once from where the processors left it (L2 when hot), 31.5 MB re-read from L1/L2 in pass b,
  0.28 MB written, about 0.6 MB of chunk partials read in launch 2, plus the rescans.
- Rescans on the round's synthetic rows at M = 30:
  - 7 forced rows (x = 1e9): 63 chunks stopped by the max test, the owner's bin 0 holds only x, so no rescan;
  - 15 peaked rows (x is a boosted logit, about 8 to 20): only chunks whose max reaches x get past the test;
  - 8 flat rows (x in the bulk): every chunk recounts, 8.4 MB from L2.
- Compute: launch 1 is compute-bound. Per logit, about 45 lane-ops for the noise (one murmur mix of the token id,
  fmix, uniform, the 8-term series, two logs; the seed and position mixes are per-row scalars) plus about 25 for pass b
  (exp, the bin, a 32-bin ballot histogram). That is about 70 x 7.86 M = 550 M lane-ops, or about 19 us at
  132 SM x 128 lanes x 1.755 GHz. Expected 25 to 35 us for launch 1 and 3 to 6 us for launch 2.
- Launches: 2 Triton kernels, plus 4 `torch.empty` (no kernels). Stock runs gumbel, argmax, gather, log-softmax and
  rank kernels.
- Expected host wall clock at M = 30 is 45 to 65 us, against stock's 328 us (round 0), so 5x to 7x. HBM is not the
  bound: one read of 31.5 MB is 6.6 us at 4.8 TB/s.

## Exactness

- `sampled`: the same noise expression as stock (`x + gumbel_noise`, -inf off the row) and the same global
  first-index rule. Temperature 0 gives the plain argmax, never divided by the temperature.
- `rank`: integer counts only. Exact for any input, for these reasons:
  - logits in bins before b are strictly greater than x, and logits in bins after b are strictly smaller;
  - inside bin b the comparison is exact `>=` on fp32, so -0.0 and +0.0 count as equal;
  - -inf sits in the last bin and never compares >= a finite x;
  - the live mask keeps the ragged tail out of the histogram.
- `logprob`: fp32 split log-sum-exp, and about 1e-6 from fp64 truth on the CPU sets (limit 2e-5).
- Off the round's fixtures, checked in the interpreter on every config: ties for the max across chunks, a constant
  row (rank V), whole -inf chunks, a row near -1e5 with many duplicates and -inf, rounded logits, two 1e9 entries, a
  row of mixed +-0.0, one live token, and half a row tied at the max. Each was tried with and without greedy slots,
  and the ids, ranks and logprobs all matched the reference.

## Risks

- The histogram pays only where the max test does not already decide: bin b empty or held by the sampled token alone.
  With the logits hot in L2, a full chunk-parallel recount costs about 4 us. The histogram's own cost in launch 1 is
  about 20% of that launch, so with hot logits it roughly breaks even with a recount. It wins when the logits are
  flushed, or when x sits high in a peaked row.
- The ids equal stock's only if Triton contracts `x + gumbel_noise` the same way in both kernels. It is the same
  expression in the same order.
- `tl.histogram` and the int64 atomics compile for sm_90, but the interpreter does not run their GPU code paths.
- Bins agree across the two launches because both use one helper with sub, mul, min and floor on the same fp32
  operands. There is no multiply-add pattern for the compiler to contract.
