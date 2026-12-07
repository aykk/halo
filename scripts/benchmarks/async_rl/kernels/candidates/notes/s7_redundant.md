# s7_redundant: vocab_pass in two launches, the row combine redone by every program

Key: `vocab_pass|vocab-redundant-combine|chunk-partials-int-atomic-rank`. File: `candidates/s7_redundant.py`.

## Data flow at M = 30, V = 262,144, CONFIGS[0] (block 4096)

- **Launch 1, `_s7_partials`, grid (30, 64) = 1920 programs, 8 warps.** A program loads one 4096-entry chunk of its
  row (16 KB, sixteen fp32 per thread, four 128-bit loads) and four row scalars (idx_mapping, then temperature and
  seed of the request, pos). It computes, all in fp32:
  - noised = logits + gumbel_noise(seed, pos, token id) through `triton_noise.py` (vLLM's code), masked lanes -inf;
    at temperature 0 the plain logits (stock's `if temp != 0.0` branch, so greedy rows skip the hash);
  - the chunk's best noised value and its id, `tl.max(..., return_indices=True)` (left tie-break, as stock's block
    argmax);
  - the chunk's max and sum of exp(x - max), -inf entries contributing 0 (a chunk of only -inf gives 0, not NaN).
  It writes 3 fp32 + 1 int64 partials (38.4 KB for the batch). The chunk-0 program writes 0 into the row's rank.
- **Launch 2, `_s7_finish`, same grid, 4 warps.** Every program re-reduces its own row's 64 partials in chunk order
  (`_s7_row`): the best noised value with the strict `>` across steps and the left tie-break inside a step gives the
  earliest chunk, so the row's first maximal id, exactly what stock's per-block argmax + `torch.argmax` returns; the
  max and sum-exp merge by rescaling with exp(max_c - max). All programs of a row run the same code on the same
  partials, so they agree on the token. Each loads the sampled logit, counts `logits >= it` in its chunk (16 KB, hot in
  L2 after launch 1) and `tl.atomic_add`s the count into the int64 rank. The chunk-0 program stores sampled and
  logprob = logit - max - log(sum-exp) (stock's `logits - max_val - lse`).
- With `skip` (CONFIGS[4] and [5]) a program first reads its chunk's max from the partials and loads the chunk only when
  that max reaches the sampled logit; otherwise its count is 0 exactly and it adds nothing.

## Arithmetic

- Bytes: one read of the logits, 31.46 MB, in launch 1; launch 2 re-reads them from L2 (31.5 MB fits H200's 50 MB L2)
  plus 1.25 KB of partials per program. Writes: 38.4 KB partials, 720 B outputs.
- Programs: 1920 per launch at M = 30 (14.5 per SM). Launch 1: 1056 resident slots (8 CTAs of 256 threads per SM), 1.8
  waves. Launch 2: 2112 slots (16 CTAs of 128 threads), one wave.
- Launch 1 is compute-bound on the noise: per entry about 16 integer ops for the token mix and fmix, 6 for the uniform,
  12 plus 2 MUFU for the log1p series and the logs, 6 for max/argmax/exp-sum: about 45 ALU + 3 MUFU. 7.86 M entries:
  about 14 µs of ALU and 5.6 µs of MUFU across 132 SMs, so 15-25 µs; the HBM floor of one read is 6.6 µs.
- Launch 2: two dependent L2 round trips (partials, then the sampled logit) per program, one wave: 3-6 µs.
- Host: 2 `torch.empty`, 2 Triton launches, 3 slice views; no sync. Stock at M = 30 runs the gumbel kernel, argmax,
  gather, the log-softmax kernel (one program per row, 2 x 256 serial blocks) and the rank kernel (one program per row):
  328 µs hot in round 0.
- Expected hot wall clock: 35-60 µs (5-9x stock). It is launch- and latency-bound: 31.46 MB in 45 µs is 15% of HBM.

## How it breaks, and what holds

- Ties: left tie-break within a chunk, strict `>` across chunks, chunks in id order: the first maximal id, as stock.
- Forced rows (1e9): 1e9 + noise rounds to 1e9 (noise is below 32, half an ulp); max = 1e9, sum-exp = 1, logprob 0,
  rank 1. Chunks without the forced id get weight exp(max_c - 1e9) = 0.
- -inf entries: excluded from sum-exp by `where`; a chunk or a whole re-reduce step of only -inf gives sum 0 and a
  rescale of 0 (guarded `new_top == -inf`), never NaN. Checked by hand with a row whose first 6000 of 9000 entries are
  -inf and a re-reduce step of 2 chunks.
- Greedy rows: no noise, first maximal logit; a tie split across chunks picks the earlier id (checked: ids 100 and
  8999 at 7.0, sampled 100, rank 2).
- int32: row offsets are int64; partial offsets stay below 64 x (2 + 3 x 128). Token ids stay int64 end to end.
- Determinism: every float result comes from one program in a fixed order; the rank is an integer sum, exact in any
  order. Inputs are only read.
- Risks: the noise must equal stock's bit for bit on the GPU. The same `triton_noise` functions and the same
  `logits + noise` expression make the same code, but only the GPU round shows it. The log-sum-exp merge differs from
  stock's serial sum by fp32 rounding only (below 1e-6 against the 2e-5 bound).
