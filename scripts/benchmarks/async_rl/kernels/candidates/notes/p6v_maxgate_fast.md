# p6v_maxgate_fast: scores-only 1-warp max-gated rank with end-of-sweep PDL

Key: `vocab_pass|vocab-norescan|scores-only-1warp-endpdl`. File: `candidates/p6v_maxgate_fast.py`. Two launches, one `int64` allocation, `state_bytes = 0`.

## Motivation from round5v H200 measurements

- `s9_maxgate c3` (`chunk=2048, warps=4, warps2=1, pb=128`) measured 43.02 / 59.83 / 61.73 / 94.04 us at M = 8 / 30 / 32 / 64 (5.57–7.21x stock; 17–20% faster than `s4_hostlean`'s 46.99 / 71.7 / 75.0 / 118.0 us).
- `p5v_grpmax` showed two Hopper hardware constraints: (1) calling `gdc_launch_dependents()` at the start of Launch 1 let Launch 2 CTAs sit on `gdc_wait()` stealing SM slots from Launch 1 (+2.5 us); (2) 1-warp `(rows, chunks)` Launch 2 with instant exit on non-rescanning chunks outperforms 4-warp grouped serial loops.

## Upgrades over s9_maxgate

1. **67% lower Launch 2 L2 partial traffic & 33% fewer reductions (`scores`-only reduction):**
   - Chunk `c` covers token IDs `[c * CH, min((c + 1) * CH, vocab))`, strictly increasing in `c`. Therefore the globally smallest token ID holding the winning score always resides in `best_chunk = min { c : best[c] == max(best) }`.
   - Every Launch 2 CTA loads only `scores` (not `ids` and `held` vectors), runs 2 warp reductions (`value = max(scores)`, `picked_c = min(c_idx where scores == value)`) instead of 3, and reads `chosen = held[best_chunk]` via one uniform scalar load (L2-broadcast across all CTAs of the row). Only `lead` (`chunk == 0`) reads `best_id = ids[best_chunk]` via one scalar load.
   - L2 partial read volume drops from 12.6 MB to 4.2 MB at `CH=2048, M=64` (8,192 CTAs), and from 50.3 MB to 16.8 MB at `CH=1024, M=64` (16,384 CTAs, keeping partials inside H200's 50 MB L2).
2. **64-register 1-wave Launch 2 across every config (0 spills, 0 smem):**
   - Sinking `count = tl.sum(...)` inside both branches of `if first_tok + CH <= vocab:` eliminates vector PHI-merging, and rescanning `CH > 1024` in dynamic `range(0, CH, 1024)` sub-steps caps `_p6v_rank` at **64 registers** (32 CTAs/SM = 4,224 CTAs/wave on 132 SMs — the hardware ceiling).
   - Compared to `s9_rank` at `CH=2048 PB=128 w=1` (80 regs -> 25 CTAs/SM = 3,300 CTAs/wave, spilling M=30/32 into wave 2), `p6v_rank` fits **both M=30 (3,840 CTAs = 0.91 waves) and M=32 (4,096 CTAs = 0.97 waves) in one single wave**.
   - Unmasked fast-path `LDG.128` load runs for all full chunks (`first_tok + CH <= vocab`), with masked `-inf` fallback for ragged tails.
   - `lead`'s LSE merge uses `tl.exp2((...) * LOG2E)` (1 `ex2.approx.ftz` vs non-ftz `tl.exp`), trimming the chunk-0 straggler path.
3. **End-of-Launch-1 PDL (`pdl: bool` A/B):**
   - Launch 1 runs in plain stream order (never `launch_pdl=True`) and calls `tl.extra.cuda.gdc_launch_dependents()` strictly after all 5 partial stores and chunk-0's rank zero store (`ptxas` verified `ld@2690` after `last_st@2681` at `CH=2048`). Launch 2 never steals SM slots during Launch 1 compute, and overlaps its launch/dispatch + prologue with Launch 1 store retirement while waiting at `gdc_wait()` before reading `buf`.

## sm_90a register, spill, and occupancy audit (`ptxas-blackwell`)

| Config | Launch 1 (`_p6v_sweep`) | Launch 2 (`_p6v_rank`, `warps2=1`) |
|---|---|---|
| `c0` `CH=2048 w=4 pb=128 pdl=F` | 56 regs, 0 spills, 16 B smem (9 CTAs/SM, 36 w/SM) | 64 regs, 0 spills, 0 B smem (32 CTAs/SM, 4,224/wave) |
| `c1` `CH=2048 w=4 pb=128 pdl=T` | 56 regs, 0 spills, 16 B smem (`ld@2690 > last_st@2681`) | 64 regs, 0 spills, 0 B smem (32 CTAs/SM, `wt@74`) |
| `c2` `CH=1024 w=2 pb=256 pdl=F` | 56 regs, 0 spills, 8 B smem (18 CTAs/SM, 36 w/SM) | 64 regs, 0 spills, 0 B smem (32 CTAs/SM, 4,224/wave) |
| `c3` `CH=1024 w=4 pb=256 pdl=T` | 32 regs, 0 spills, 16 B smem (16 CTAs/SM, 64 w/SM = 100% occ) | 64 regs, 0 spills, 0 B smem (32 CTAs/SM, `wt@78`) |
| `c4` `CH=2048 w=8 pb=128 pdl=F` | 32 regs, 0 spills, 32 B smem (8 CTAs/SM, 64 w/SM = 100% occ) | 64 regs, 0 spills, 0 B smem (32 CTAs/SM, 4,224/wave) |
| `c5` `CH=4096 w=8 pb=64  pdl=T` | 63 regs, 0 spills, 32 B smem (4 CTAs/SM, 32 w/SM, `ld@2706`) | 64 regs, 0 spills, 0 B smem (32 CTAs/SM, `wt@72`) |

## Expected H200 speedup arithmetic (vs `s9_maxgate c3`: 43.02 / 59.83 / 61.73 / 94.04 us)

- `c0` vs `s9 c3` (Launch 2 only): eliminates wave-2 spill at M=30/32 (64 vs 80 regs -> 1.0 wave), cuts Launch 2 L2 partial traffic by 67% (8.4 MB saved at M=64), drops 1 warp reduction per CTA, adds unmasked `LDG.128` rescan and `exp2` lead LSE -> expected **-1.5 to -3.0 us at M=30/32** (~57–58.5 us) and **-4 to -7 us at M=64** (~87–90 us).
- `c1` vs `c0` (end-of-L1 PDL): overlaps Launch 2 CTA dispatch/prologue with Launch 1 store retirement with zero SM theft -> expected **-0.5 to -1.5 us** (~56–57.5 us at M=30, ~41–42 us at M=8).
- `c2/c3` (`CH=1024`, 256 chunks) and `c4` (`CH=2048, warps=8`, 32 regs / 100% occ): probe whether 2x finer chunking (half-length Launch 1 tail + 2x finer max-gate skip) or 100% SM occupancy pushes Launch 1 another 1–3 us lower (~54–57 us at M=30, ~6.0x stock).

## Verification

- `harness.py check --candidates p6v_maxgate_fast`: **6/6 PASS**, `logprob_err = 6.6988e-7`, `state_bytes = 0`, `sm90_kernels = 48` (all CPU fixtures + all 7 G3 breaker cases).
- Extra CPU stress suite: `chunks > PB` (`11 > 4`, `6 > 2`, `3 > 2`) with ties across chunk and PB boundaries, `-inf` prefixes spanning entire early `p0` steps, `finfo.min`, `1e38`, dual `1e9`, `-0.0` temp, column-major `logits` (`s_col != 1`), row-padded `logits` (`s_row > V`), and strided 1D tables — all passed deterministically (`near_ties = 0`, `logprob_err <= 2.42e-7`).
