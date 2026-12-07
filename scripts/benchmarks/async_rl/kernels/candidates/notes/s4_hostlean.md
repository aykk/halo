# s4_hostlean: vocab_pass with two split-row launches and one allocation

Key: `vocab_pass|vocab-hostlean|two-launch-one-alloc`. File: `candidates/s4_hostlean.py`.

## What the time is made of

The primary time is host wall clock around one eager call (`harness.py` `wall_time`: synchronize, start, `run()`,
synchronize, stop), logits hot in L2. So it is: host time until the first kernel is queued, plus the device chain from
then on, plus the final synchronize. Host work queued after the first launch hides behind device time as long as the
device is still busy.

Round 0 stock: 316 / 328 / 337.5 / 535 us at M = 8 / 30 / 32 / 64, nearly flat in M up to 32. Stock's time is device
latency, not bandwidth: `_topk_log_softmax_kernel` runs one program per row with two sweeps of 256 loads of 1024
(`logprob.py`), and `_ranks_kernel` one program per row with 32 loads of 8192. One SM per row walks 1 MB serially.
Its host side is 3 Triton launches, `argmax` + `gather`, 4 allocations and 2 `.contiguous()` calls, all hidden behind
that device time.

## Data flow at M = 30, V = 262,144, CONFIGS[0] (chunk 4096)

Launch 1 `_s4_chunk_kernel`, grid (30, 64) = 1,920 programs of 8 warps (~14.5 per SM over 132 SMs):
- each program loads 4096 fp32 logits (16 KB, 16 per thread, one masked vector load), the row's request slot, its
  temperature, seed and pos;
- chunk max; chunk sum of exp(x - max) (0 for an all -inf chunk);
- on a nonzero-temperature row, x + `triton_noise.gumbel_noise(seed, pos, token)` on live lanes (-inf elsewhere),
  else x; first-index argmax of that score (`tl.max(..., return_indices=True)`, tie_break_left);
- writes 4 x 4 B partials; program (row, 0) writes 0 into the row's rank word.
- Reads: 31.5 MB of logits once. Writes: 30 KB.

Launch 2 `_s4_finish_kernel`, same grid:
- each program loads its 16 KB chunk first (independent of the combine, so the load overlaps it), then its row's 64 x
  4 partials (1 KB, L2);
- combine in chunk order: row max, sum = Σ s_c · exp(m_c - max), argmax over chunk scores with the lowest chunk on a
  tie, which gives the lowest token id on a tie (the same pick as stock's per-block argmax then `torch.argmax`);
- loads the sampled token's logit, counts its chunk's entries >= it, `tl.atomic_add` (int64) into the row's rank word;
- program (row, 0) stores the sampled id and logprob = logit - max - log(sum), the order stock forms it.
- Reads: 31.5 MB of logits again + 1,920 KB of partials. Writes: 30 x 24 B.

Every program of a row computes the same combine in the same order, so all agree; the rank total is an integer sum,
equal whatever order the adds land in. No float atomics, no program waits on another, order only by the kernel
boundary between launch 1 (zeroes the rank word) and launch 2 (adds to it).

## Host path

- One `new_empty` of 2M + ceil(M/2) + 2·M·C int64 words (M = 30, C = 64: 3,915 words, 31 KB). Kernels find the
  regions from `tl.num_programs`, so no sizes, views or extra tensors exist before launch 1.
- No torch math in `run()`. After both launches are queued: one `split` (4 views), one `view(torch.float32)` and,
  for odd M only, one slice.
- `prepare(view)` keeps, per chunk size in CONFIGS and per M in 1..64, the grid, the word count, the split sizes and
  the odd flag, all from V. `run()` does one dict lookup instead of computing them; a missing entry falls back to the
  same function.
- Launch arguments: tensors, ints and the CONFIGS constexprs only, the same kinds and values every call, so the launch
  cache hits every call after the first. No kernel reads a module global (Triton checks each one at every launch).

Estimates (H200 host, Triton 3.x JIT launch path), M = 30:

| item | host us | on the critical path |
|---|---|---|
| harness lambda + `run()` prologue + table lookup | ~1.5 | yes |
| `new_empty` (caching allocator hit) | ~2 | yes |
| launch 1 (13 runtime args, 2 constexprs) | ~6-10 | yes |
| launch 2 (5 runtime args, 1 constexpr) | ~5-8 | no, behind launch 1 on the device |
| `split` + `view` + dict | ~1.5 | no |

| device item | us |
|---|---|
| launch latency to first program | ~3 |
| launch 1: 7.9 M elements x (murmur3 mix + fmix, 2 int-to-float, 2 logs, 1 exp) on 132 SMs, MUFU/ALU bound | ~15-18 |
| gap between dependent kernels | ~1-2 |
| launch 2: 31.5 MB from L2 + two dependent short loads per program | ~5-7 |
| final synchronize return | ~3-5 |

Expected wall clock ~42-50 us at M = 30 against stock's 328 us (6.5-7.8x); 63 MB of logits traffic over ~45 us is
~29% of HBM if it came from HBM (it is L2-hot). At M = 8 the device chain shrinks (512 programs) and host time is most
of the total; at M = 64 the logits (67 MB) no longer fit L2, launch 2's re-read comes from HBM (~14 us more).

## How it breaks, checked

- Ragged last chunk (V = 3000, 8195 on CPU): masked loads with -inf; -inf never counts toward the rank (the sampled
  logit is finite) and never adds to the sum.
- All -inf chunk: max -inf, sum 0 (no exp(-inf - -inf)); the combine's rescale is guarded the same way.
- Forced 1e9 rows: noise is below 23 and fp32 spacing at 1e9 is 64, so the forced token wins; sum = 1, logprob 0,
  rank 1.
- Exact ties (greedy tied row): lowest token id, inside a chunk (tie_break_left) and across chunks (strict `>` in
  chunk order).
- Greedy rows: no noise, plain argmax, as stock's `temp != 0.0` branch.
- Signed seeds and shuffled slots: seed and temperature are read through `idx_mapping`, as int64 / fp32, and handed to
  `gumbel_noise` unchanged.
- Strided 1-D tables or a strided logits view: every stride is passed (stride 1 specializes to a constant on GPU).
- int32 offsets: row offset is int64; in-row offsets < V; partial offsets < 64 x C.
- Odd M: logprob view trimmed to M.

## Risks

- `tl.atomic_add` on int64 for the rank: exact and order-free, but it is an atomic; a rank kept as per-chunk counts
  would need a third launch.
- Device time is bounded by the noise math (the same per-element work stock's gumbel kernel does); host savings only
  show when host time exceeds the device chain, mostly at M <= 16.
- CPU checks cover the interpreter and an sm_90 compile; speed and L2 behavior are estimates until a GPU round.
