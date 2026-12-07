# p6m_hybrid: regime-adaptive Wave-2 champion (128-CTA bucket-split BH=32 for M<=32, affine BH=64 dual-WGMMA for M>32)

Key: `moe_decode|bucket-bh64-hybrid|unmasked-split-pdl`. File: `candidates/p6m_hybrid.py`. Base: Wave-1 H200 winners
`p5m_bktpdl` (M=8 77.30 us / 1.088x tuned, M=30 130.47 us / 78.87% HBM, M=32 141.58 us / 81.44% HBM on `mode='split'`)
and `p5m_bh64` (M=64 171.89 us / 79.38% HBM on `align='sort'`, `bh=64, bk=128, s1=3`).

## What combines and upgrades Wave-1

1. **Regime-adaptive M-hybrid (`m_hi = 32`).**
   - **`M <= 32` (`M=8, 30, 32`):** uses `p5m_bktpdl`'s `mode='split'` 128-CTA parallel bucket-align + no-loop 3D split
     `BH=32, BK=128` gate/up + `split_ab` (`NA=256, NB=128, BO=64, s2=2`) down. Combines `mode='split'` (48 regs) with
     **`s1=4`** (which saved `-0.72 us` over `s1=3` on `mode='loop'` at M=30, not yet paired with `mode='split'`).
   - **`M > 32` (`M=48, 64`):** switches to `p5m_bh64`'s affine **`BH=64, BK=128` dual-WGMMA** (6 slabs/expert, -45% `x`
     L2 traffic), testing BOTH `hi_align="split"` (no-loop 3D bucket-align, **72 regs** vs Wave-1's 158-reg loop!) and
     `hi_align="sort"` (M-adaptive sort align, also **72 regs** vs Wave-1's 96 regs!), plus `s1_hi=3` vs `s1_hi=4`.
2. **Compile-time `K_DIV`, `N_DIV`, `O_DIV` unmasked fast paths (zero smem doubling, zero register inflation).**
   - `K_DIV = (k % 128 == 0)`, `N_DIV = (n % bh == 0)`, `O_DIV = (k % (64 * tiles2) == 0)` — all exact Gemma 4
     specializations (`(True, True)` for `bh=32`, `(True, False)` for `bh=64`, `O_DIV=True` for `tiles2 in {2, 4}`) are
     hit and sm_90-compiled by CPU fixtures/G3 cases.
   - `gu32` (`K_DIV=1, N_DIV=1`): **48 regs**, **30/40/50 unpredicated `cp.async.cg`, 0 predicated**, 0 masks in hot K loop.
   - `gu64` (`K_DIV=1, N_DIV=0`): **72 regs** (down from 96/158 in Wave-1), **54/72 unpredicated `cp.async.cg`, 0 predicated**, 0 `C7515`.
   - `dn_bkt`/`dn_sort` (`O_DIV=1, tiles2=4`): **64 regs** (down from 80 in Wave-1; `tiles2=2` is **38 regs**), 48/0 `cp.async.cg`.
3. **Single-wave small-M down (`tiles2_lo=8` at `M <= 16`).**
   At M=8 (~43 active experts), `cdiv(2816, 64 * 8) = 6` row groups -> `6 * 43 = 258` live CTAs vs `264` resident
   (2 CTAs/SM) = **0.98 exact single wave** on down! Swept against `tiles2_lo=4` and `tiles2_lo=2`.
4. **End-of-launch vs start-of-launch PDL (`pdl_late` A/B).**
   A/B tests `gdc_launch_dependents()` at launch start (`pdl_late=False`) vs launch end (`pdl_late=True`, avoiding SM
   slot contention during Launch 1/2 startup while still overlapping dependent grid setup). Launch 1 never carries
   `launch_pdl=True`.
5. **128-bit `BC=2048` vs `BC=1024` 1-wave slot sum + optional zero-copy `out=` kwarg.**
   - `BC=2048, warps_s=8` (34 regs, 0 smem): 8 bf16/thread/slot = exact 128-bit coalesced loads, `60` CTAs at M=30,
     `128` CTAs = **0.97 single wave even at M=64** (vs 192 CTAs = 1.45 waves for `BC=1024`).
   - `run(inputs, state, ..., out=None)` writes directly into a pre-allocated `[M, K]` bf16 `out` buffer when supplied
     (eliminating vLLM's 30x `output.copy_()` = ~45-60 us/step in server integration).

## Compiled for sm_90a (triton.compile with 16-divisibility, ptxas-blackwell 13.4 -v, 0 spills, 0 warnings)

| kernel | shared | regs | wgmma | cp.async (u/p) | CTAs/SM |
|---|---:|---:|---:|---:|---:|
| bucket_align PP=64/256/512 (w=1) | 0 / 2 / 2 KB | 26 / 64 / 96 | 0 | 0/0 | 1 wave (128 CTAs) |
| bucket_align PP=512 (w=2) | 4 KB | 56 | 0 | 0/0 | 1 wave (128 CTAs) |
| sort_align PP=512 | 4 KB | 72 | 0 | 0/0 | 1 CTA |
| gu32 s=3 / 4 / 5 (`K_DIV=1,N_DIV=1`) | 60 / 80 / 100 KB | 48 / 48 / 48 | 8 | 30/0, 40/0, 50/0 | 3 / 2 / 2 |
| gu64_bkt & gu64_sort s=3 (`K_DIV=1,N_DIV=0`) | 108 KB | 72 | 16 | 54/0 | 2 |
| gu64_bkt & gu64_sort s=4 (`K_DIV=1,N_DIV=0`) | 144 KB | 72 | 16 | 72/0 | 1 |
| dn_bkt & dn_sort t=4 (`O_DIV=1`) | 110 KB | 64 | 24 | 48/0 | 2 |
| dn_bkt t=8 (`O_DIV=0`) / t=2 (`O_DIV=1`) | 110 / 110 KB | 80 / 38 | 24 | 48/0 | 2 |
| slot_sum bc=1024 / bc=2048 (w=8) | 0 / 0 KB | 28 / 34 | 0 | 0/0 | 1 wave (90 / 60 @ M=30) |

## Configs (6 orthogonal A/B designs)

- `c0`: Hero hybrid — `hi_align="split"`, `s1_lo=5, s1=4, s1_hi=3`, `tiles2_lo=4, tiles2=4`, `bc=1024`, `aw=1`, `pdl_late=False`
- `c1`: Single-wave M=8 down (`tiles2_lo=8`) + `s1=4` (M=30/32) + proven `hi_align="sort"` BH=64 (M=64)
- `c2`: `tiles2_lo=2` (M=8) + 128-bit `bc=2048` 1-wave slot sum (all M) + `hi_align="split"` (M=64)
- `c3`: End-of-launch PDL (`pdl_late=True`) pure A/B against `c0`/`c1` across all M
- `c4`: `s1=3` control at M=30/32 (isolating unmasked K/N vs `s1=4`) + `s1_hi=4` on BH=64 at M=64
- `c5`: 2-warp bucket-align (`aw=2`) + `bc=2048` + `pdl_late=True` + `tiles2_lo=8` + `hi_align="split"`

## Expected H200 arithmetic

Base: Wave-1 H200 best (`p5m_bktpdl` 77.30 / 130.47 / 141.58 us at M=8/30/32; `p5m_bh64` 171.89 us at M=64).
- M=8: single-wave `tiles2_lo=8` + unmasked `gu32`/`dn_bkt` + `bc=2048`: **~75.0-76.0 us** (**~1.11-1.12x tuned stock**).
- M=30: `mode='split'` (48 regs) + `s1=4` (-0.7 us) + unmasked `K_DIV`/`N_DIV`/`O_DIV` (-0.5 to -1.0 us) + `bc=2048`/`pdl_late` (-0.5 us): **~128.5-129.5 us** (**~80.0-81.0% HBM**, **~1.065-1.073x vs 137.91 us tuned**).
- M=32: **~139.0-140.2 us** (**~82.3-83.0% HBM**, **~1.094-1.103x vs 153.33 us tuned**).
- M=64: `bh=64` 72-reg no-loop bucket-align (`hi_align="split"`, saving ~3 us align + 24 fewer regs vs Wave-1) + single-wave `bc=2048` slot sum: **~167.5-169.5 us** (**~80.5-81.5% HBM**, **~1.051-1.064x vs 178.15 us tuned**).
