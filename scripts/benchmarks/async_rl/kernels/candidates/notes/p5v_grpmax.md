# p5v_grpmax: grouped 1-wave max-gated rank with high-occupancy sweep and PDL launch 2

Key: `vocab_pass|vocab-norescan|grpmax-pdl`. File: `candidates/p5v_grpmax.py`. Two launches, one `int64` allocation, `state_bytes = 0`.

## Design changes over s4_hostlean and s9_maxgate

Baseline (`s4_hostlean c0`, measured on H200): 47.2 / 71.71 / 74.97 / 120.92 us at M = 8 / 30 / 32 / 64 (4.569x stock at M = 30).

`p5v_grpmax` combines three orthogonal mechanisms:
1. **Lean + high-occupancy Launch 1 (`_p5v_sweep`, plain stream order, no `launch_pdl`):**
   - Keeps `s9_maxgate`'s lean single-sweep math (`tl.exp2((x - shift) * LOG2E)`, scalar-branched unmasked load when `blk_first + BLOCK <= vocab`, `tl.min(tl.where(score == best, offsets, 2147483647))` lowest-id tie-break, L1 `held` logit load into 5 partial planes).
   - Calls `tl.extra.cuda.gdc_launch_dependents()` at entry (gated by `PDL` and `not _P5V_INTERPRETED`) so Launch 2 can begin placing CTAs on freed SMs as Launch 1 drains.
   - Adds constexpr `BLOCK <= CH` (`tl.static_range(0, CH, BLOCK)` with zero-overhead compile-time specialization for `BLOCK == CH` and iteration 0).
   - Real `ptxas-blackwell` (`sm_90a`, Triton 3.9) register/spill audit drove the sweep:
     - `CH=4096, BLOCK=4096, warps=8`: 63 regs, 0 spills, 32 B smem -> 4 CTAs/SM = 32 warps/SM (50% occ), leanest instruction count.
     - `CH=4096, BLOCK=2048, warps=8`: 40 regs, 0 spills, 32 B smem -> 6 CTAs/SM = 48 warps/SM (75% occ, +50% active warps to hide MUFU `lg2`/`ex2` latency).
     - `CH=2048, BLOCK=2048, warps=8`: 32 regs, 0 spills, 32 B smem -> 8 CTAs/SM = 64 warps/SM (100% occ), zero sub-block rescale overhead, half-length CTAs (2x shorter straggler tail and earlier PDL trigger).
     - `CH=2048, BLOCK=2048, warps=4`: 56 regs, 0 spills, 16 B smem -> 9 CTAs/SM = 36 warps/SM (56% occ), 1,188 CTAs/wave.
2. **Grouped 1-wave max-gated Launch 2 (`_p5v_grp_rank`, `launch_pdl=True` on sm_90+):**
   - Replaces `s9_maxgate`'s `(rows, chunks)` = 1,920-CTA `warps2=1` grid with `(rows, min(G, chunks))` at `warps2=4` (`G=16` for `M <= 16`, `G=8` or `16` for `M > 16`).
   - At `CH=4096, PB=64, warps2=4`: 48 regs, 0 spills, 16 B smem -> 10 CTAs/SM = 1,320 CTAs/wave (1 single wave across all M <= 64, even at M=64 with G=16 -> 1,024 CTAs). At `CH=2048, PB=128, warps2=4`: 40 regs, 0 spills, 16 B smem -> 12 CTAs/SM = 1,584 CTAs/wave.
   - Pre-computes `[c_lo, c_hi)` = `[(grp * chunks) // g_eff, ((grp + 1) * chunks) // g_eff)` and pointers before `gdc_wait()`, overlapping prologue setup with Launch 1's drain.
   - Loads each row's partials only `G` times per row (8x fewer redundant partial reads & CTA dispatches than `chunks=64` at `G=8`), computes `grp_max = max_{c in [c_lo, c_hi)} chunk_max[c]` concurrently with the `(best_id, chosen)` reduction, and exits immediately if `grp_max < chosen` (no second L2 round trip, no loop, no atomic).
   - When `grp_max >= chosen`, scans only chunks in `[c_lo, c_hi)` with `chunk_max[c] >= chosen` (guaranteed L1 hit on `fpart`) using an unmasked fast-path `LDG.128` load at `warps2=4` (128 threads), accumulates `rank_acc` locally, and issues at most one `int64` `tl.atomic_add` per CTA (4-8x less atomic contention on flat rows).
   - Program `(row, 0)` merges split log-sum-exp in chunk order and writes `sampled` and `logprob = chosen - row_max - tl.log(total)`.
3. **Lean host path:**
   - Precomputed `(grid1, grid2, words, sizes, odd)` tables in `prepare(view)` for M = 1..64 (0 tensor bytes), `.run(..., grid=..., warmup=False)` dispatch, single `new_empty`, non-stride-1 inputs copied contiguous only on stride mismatch.

## Data flow and expected H200 timing

At M = 30, V = 262,144 (`vocab_inputs`: 7 forced, 15 peaked, 8 flat rows):
- **Launch 1:** reads 31.46 MB logits once (L2-hot), writes 38.4 KB (`CH=4096`) or 76.8 KB (`CH=2048`) partials.
  - `c0/c1` (`CH=4096, B=4096, w=8`, 63 regs): ~27.1 us (vs `s4` ~29.7 us).
  - `c2` (`CH=4096, B=2048, w=8`, 40 regs, 75% occ) and `c3` (`CH=2048, B=2048, w=8`, 32 regs, 100% occ): expected ~24.5-27.0 us from improved MUFU latency hiding and halved straggler tail (`c3`).
- **Inter-kernel gap + Launch 2:**
  - `s4_hostlean`: ~2 us gap + ~5-7 us Launch 2 (1,920 CTAs, 31.5 MB full rescan + dependent `chosen` load) = ~8 us.
  - `s9_maxgate`: ~2 us gap + ~2-3 us Launch 2 (1,920 CTAs at `warps2=1`, 8.8 MB rescan, 64x redundant partial reads & 64 atomics/flat row) = ~4.5 us.
  - `p5v_grpmax` (`c0`: 240 CTAs `G=8`, `c1`: 480 CTAs `G=16`, `warps2=4`, PDL): PDL eliminates ~1.5-2.0 us launch gap; `grp_max` fast-exit drops ~70% of CTAs after 1 L2 read; 8.8 MB rescan runs at 4 warps/CTA (`c1`: 128 flat-row CTAs across 132 SMs, 64 KB/CTA -> ~0.6 us L2 scan) with 8-16 atomics/flat row -> ~1.0-1.8 us net Launch 2 critical path.
- **Expected wall clock (host + device + sync):**
  - M = 8: ~41-44 us (vs `s4` 47.2 us, ~1.10x `s4`, ~7.4x stock)
  - M = 30: ~60-65 us (vs `s4` 71.71 us, ~1.10-1.19x `s4`, ~5.0-5.5x stock)
  - M = 32: ~63-68 us (vs `s4` 74.97 us, ~1.10-1.19x `s4`, ~5.0-5.4x stock)
  - M = 64: ~98-106 us (vs `s4` 120.92 us, ~1.14-1.23x `s4`, ~5.1-5.5x stock; rescans ~17 MB from HBM at full 4-warp `LDG.128` vs `s4`'s 67 MB)

## Verification

- `harness.py check --candidates p5v_grpmax`: all 6 configs `PASS` (`logprob_err = 6.6988e-7`, `state_bytes = 0`, `sm90_kernels = 48`, smem <= 32 B << 227 KB; covers all CPU fixtures and all 7 G3 breaker cases including ties, `-inf` blocks, `1e9`, `finfo.min`, `1e38`, `-0.0` temp, sparse slots, ragged V).
- Additional CPU interpreter edge-case tests: `chunks > G` (even and uneven partitions), `chunks > PB` with ties across PB steps and `-inf` prefix, `BLOCK < CH` with `V < BLOCK < CH` and sub-block boundary ties, column-major `logits` (`s_col != 1`), row-padded `logits` (`s_row > V`), and strided 1D `idx_mapping/temperature/seed/pos` (`stride == 2`) — all passed bit-exact deterministically (`near_ties = 0`, `logprob_err <= 3.63e-7`).
- `ptxas-blackwell` (`sm_90a`) verified `griddepcontrol.launch_dependents` in `_p5v_sweep` (only when `PDL=True`), `griddepcontrol.wait` in `_p5v_grp_rank` (only when `PDL=True`), 0 stack/spill bytes across all 6 configs.

## Risks

- `ex2.approx.ftz` in Launch 1's chunk sum matches `s9_maxgate` (differs from non-ftz `tl.exp` only below 2^-126, negligible next to max term 1.0).
- Whether `CH=4096 B=2048` (75% occ) or `CH=2048 B=2048` (100% occ) beats `CH=4096 B=4096` (50% occ, fewest PTX lines) and whether `G=16` (`c1`) beats `G=8` (`c0`) on flat-row tail latency at M=30/32 requires H200 measurement (`c5` provides a direct `pdl=False` control).
