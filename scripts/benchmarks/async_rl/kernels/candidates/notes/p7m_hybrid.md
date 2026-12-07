# p7m_hybrid: final Wave-3 hybrid champion (exact p5m_bktpdl c2 for M<=32 + exact p6m_hybrid c1 for M>32)

Key: `moe_decode|bucket-bh64-hybrid|live-masked-champion`. File: `candidates/p7m_hybrid.py`. Base: H200 `round6m`
winners `p5m_bktpdl c2` (M=8 76.58 us / 76.07% HBM, M=30 128.55 us / 80.05% HBM, M=32 139.28 us / 82.78% HBM) and
`p6m_hybrid c1` (M=64 169.04 us / 1.039x vs stock-tuned / 80.72% HBM).

## Root cause of p6m_hybrid's ~2.5 us gap at M=8/30/32 (PTX-verified)

Inspecting `ptxas-blackwell` sm_90a PTX for `p5m_bktpdl c2` vs `p6m_hybrid c4` revealed two compounding causes:
1. **Unmasked dead-column `cp.async.cg` hotspot on `x[0]` and `act[0]` (~2.0-2.5 us at M=8, ~1.5 us at M=30/32).**
   In `p6m_hybrid`, `K_DIV=True` dropped `mask=live[None, :]` on `xt` (`tl.load(x_ptrs + k0)`) and `at_lo`/`at_hi`.
   In PTX, `p5m_bktpdl` emitted per-column `src-size` (`%r114`, `%r116` = `0x10` when live, `0` when dead) on
   `cp.async.cg.shared.global`, so the 13-14.5 dead columns of every `BM=16` tile (83% at M=30, 91% at M=8) issued
   **zero L2 memory traffic** (in-place shared-memory zero-fill). Dropping `live[None, :]` forced `src-size = 0x10` on
   all 16 columns, causing all 13-14.5 dead columns (pointing at `token=0` / `pair=0`) across all 132 SMs to hammer
   the exact same `x[0]` and `act[0]` L2 cache lines via L1-bypassing `cp.async.cg`!
2. **Occupancy (`s1=4` vs `s1=3` at M=30/32) and `tiles2_lo=8` tail at M=8.**
   On no-loop 48-reg `mode="split"`, `s1=3` (60 KB, **3 CTAs/SM = 396 resident**) beat `s1=4` (80 KB, 2 CTAs/SM) at
   M=30/32 (`128.55 / 139.28` vs `129.87 / 142.28 us`), and `tiles2_lo=4` (256-row balanced tiles, `O_DIV=1`) beat
   `tiles2_lo=8` (512-row tiles with half-empty `g=5` straggler, `84.72` vs `76.58 us`).

## Design of p7m_hybrid

- **For `M <= m_hi` (`32` default; `48` in `c4`):** exact `p5m_bktpdl c2` architecture (128-CTA parallel bucket-align +
  no-loop 3D split `BH=32, BK=128`, `s1_lo=5` for `M <= 16`, `s1=3` for `16 < M <= m_hi`, `split_ab` `BO=64, tiles2=4,
  s2=2` down), **with `mask=live[None, :]` ALWAYS restored on `xt` and `at_lo`/`at_hi`** while keeping `K_DIV`/`N_DIV`/
  `O_DIV` unmasked `w13`/`w2` loads (`c0`, 48/64 regs) and offering a verbatim `p5_p6_exact` zero-regression stitch (`c1`).
- **For `M > m_hi` (`M = 64`):** exact `p6m_hybrid c1` architecture (M-adaptive sort align + affine `BH=64` dual-WGMMA,
  `s1_hi=3`, 72 regs, 108 KB = 2 CTAs/SM + `split_ab` `BO=64, tiles2=4, s2=2` down, 64 regs), testing both restored
  `live` masking (`c0`, 72/64 regs) and verbatim `p6m_hybrid c1` (`c1`).
- **Zero-copy `out: torch.Tensor | None = None` kwarg** preserved on `run()` (writes directly into `out` when provided).

## Compiled for sm_90a (triton.compile with 16-divisibility, ptxas-blackwell 13.4 -v, 0 spills, 0 warnings)

| kernel | shared | regs | `cp.async.cg` | CTAs/SM |
|---|---:|---:|---:|---:|
| `gu32` `s=3 / 4 / 5 / 6` (`K_DIV=1,N_DIV=1`, live-masked `xt`) | 60 / 80 / 100 / 120 KB | 48 | 30 / 40 / 50 / 60 | 3 / 2 / 2 / 1 |
| `gu32` `s=3 / 5` (`K_DIV=0,N_DIV=0`, exact `p5m_bktpdl c2`) | 60 / 100 KB | 48 | 30 / 50 | 3 / 2 |
| `gu64_sort` `s=3` (`live=1` and `live=0`, `late=0/1`) | 108 KB | 72 | 54 | 2 |
| `dn_bkt` `O_DIV=1` / `O_DIV=0` (live-masked `act`) | 110 / 110 KB | 64 / 80 | 48 | 2 |
| `dn_sort` `O_DIV=1` (`live=1` and `live=0`, `late=0/1`) | 110 KB | 64 | 48 | 2 |
| `slot_sum` `bc=1024` / `bc=2048` (`w=8`) | 0 / 0 KB | 28 / 34 | 0 | 1 wave |

## Configs (6 clean confirm-round configs)

- `c0`: Hero champion — `m_hi=32, s1_lo=5, s1=3, s1_hi=3, mask_mode="exact_live", bc=1024, pdl_late_hi=False`
- `c1`: Zero-regression exact stitch — `mask_mode="p5_p6_exact"` (verbatim `p5m_bktpdl c2` M<=32 + verbatim `p6m_hybrid c1` M>32)
- `c2`: Small-M `s1_lo=6` (120 KB, 5 steps ahead) vs `s1_lo=5` at M=8
- `c3`: `s1=4` (with `live` mask fixed!) at M=30/32 + `pdl_late_hi=True` at M=64
- `c4`: `m_hi=48` regime boundary (keeps `bkt split BH=32` through M=48)
- `c5`: 128-bit `bc=2048` 1-wave slot sum (60 CTAs @ M=30, 0.97 single wave @ M=64) vs `c0`'s `bc=1024`
