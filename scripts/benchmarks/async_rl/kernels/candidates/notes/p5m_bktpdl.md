# p5m_bktpdl: parallel 128-CTA bucket-align with padded swap-ab GEMMs and 1-wave slot sum

Key: `moe_decode|bucket-align-swap-ab|parallel-pdl`. File: `candidates/p5m_bktpdl.py`. Base: `p3a_padpdl.py`
(CONFIRMED CONFIGS[1]: 79.49 / 137.44 / 141.91 / 167.66 us, 1.004 / 1.054 / 1.059 / 1.035x tuned stock at
M = 8 / 30 / 32 / 64, 79.38% HBM at M = 30).

## Changes over p3a_padpdl

1. **Parallel per-expert bucket-align (`_p5b_bucket_align_kernel`, `grid=(experts,)`, plain stream order).**
   Replaces `p3a_padpdl`'s serial 1-CTA 512-key bitonic sort (`tl.histogram` + `tl.sort` + `tl.gather`, ~4-5 us on the
   critical path at 0% HBM) with one CTA per expert (`128` CTAs = 1 wave across 132 SMs at Gemma 4). Each CTA loads the
   flat `topk_ids` (`PP` in `{64, 128, 256, 512}` adapted to `pairs`, 1 KB at M=30 broadcast from L2), computes
   `rank = tl.cumsum((ids == e) & p_ok) - 1`, writes `ecount[e]`, and scatters its matched pair indices (`epairs`) and
   pre-gathered routed weights (`erw`) in ascending flat order. Calls `gdc_launch_dependents()` at launch start.
2. **Direct expert-indexed GEMM grids with multi-block handling.**
   Launches `gate_up` on `(cdiv(N, BH), experts, n_blk)` and `down` on `(cdiv(K, BO * TILES), experts, n_blk)` with
   `launch_pdl=True`:
   - `mode="loop"` (`n_blk=1`): only `11 * 128 = 1,408` CTAs at every M (165 fewer empty CTAs than `p3a`'s 1,573 at
     M=30 and 352 fewer than 1,760 at M=64). Loops over `b_off in range(0, cnt, BM)` when an expert has `> 16` pairs
     (handles concentrated / `hot8` routing up to 64 pairs/expert with 100% exactness).
   - `mode="split_hi"`: `n_blk=1` for `M <= 32` (1,408 CTAs), `n_blk=2` for `M > 32` so heavy M=64 experts split across
     two parallel CTAs without tail stretch.
   - `mode="split"`: pure no-loop 3D grid `n_blk = cdiv(M, BM)` keeping the minimum 48/80-register kernels at every M.
   Idle CTAs exit after a single 32-bit L2 load (`ecount[e]`). Down reads pre-gathered `erw[e]` in parallel with
   `epairs[e]`, removing the dependent `topk_weights[pair]` gather.
3. **1-wave slot sum (`bc=1024, warps_s=8`).**
   Reduces launch 4 from `30 * 6 = 180` CTAs (2 waves / uneven SM load at M=30) to `30 * 3 = 90` CTAs (0.68 waves, at
   most 1 CTA/SM at M=30 and M=32).
4. **M-adaptive gate/up depth (`s1_lo=5` for `M <= 16`).**
   Matches `p3b_balpre`'s 5-stage gate/up depth at M=8 while keeping `s1` (`3`, `4`, or `5`) for `M > 16`.
   No `evict_first` hints, no TMA, no persistent CTAs; exact `p3a_padpdl` bf16 MMA and bit-RNE roundings.

## Data flow at M = 30 (K = 2816, N = 352, E = 128, top-8, ~88 hit experts = 523.7 MB)

1. Align: `grid=(128,)`, 1 warp/CTA, `PP=256`. 1 KB L2 broadcast of `topk_ids`, prefix rank, writes `ecount[128]`
   (512 B), `epairs[128, 32]` (16 KB), `erw[128, 32]` (16 KB). Plain stream order (no `launch_pdl`).
2. Gate/up: `grid=(11, 128, 1)` = 1,408 CTAs (~968 live, ~440 idle exiting in 1 L2 load). Each live CTA streams 360 KB
   of `w13[e]` in 22 `[64, 128]` steps against `[128, 16]` `x` (L2), writes `act[pair, 32]`.
3. Down: `grid=(11, 128, 1)` = 1,408 CTAs (~968 live). Each live CTA loads `epairs[e]`, `erw[e]`, and `[384, 16]` `act`
   once (L2), then 4 steps of 64 rows of `w2[e]` (180 KB), writes `y[pair, 256]`.
4. Slot sum: `grid=(30, 3)` = 90 CTAs (8 warps), sums 8 slots of 1,024 bf16 columns in fp32 in slot order, 1 RNE store.

## Compiled for sm_90a (triton.compile with 16-divisibility, ptxas-blackwell 13.4 -v, 0 spills)

| kernel | shared | regs | CTAs/SM |
|---|---:|---:|---:|
| bucket_align PP=64 / 256 / 512 (w=1) | 0 / 2 / 2 KB | 26 / 64 / 96 | 1 wave (128 CTAs) |
| bucket_align PP=64 / 256 / 512 (w=2) | 8 B / 2 / 4 KB | 13 / 40 / 62 | 1 wave (128 CTAs) |
| gate_up noloop bh=32 bk=128 s1=3 / 4 / 5 | 60 / 80 / 100 KB | 48 / 48 / 48 | 3 / 2 / 2 |
| gate_up loop bh=32 bk=128 s1=3 / 4 / 5 | 60 / 80 / 100 KB | 70 / 72 / 78 | 3 / 2 / 2 |
| down noloop bo=64 s2=2 / bo=32 s2=3 | 110 / 61 KB | 80 / 80 | 2 / 3 |
| down loop bo=64 s2=2 / bo=32 s2=3 | 110 / 61 KB | 156 / 154 | 2 / 3 |
| slot_sum bc=1024 w=8 / bc=512 w=4 | 0 / 0 KB | 28 / 28 | 1 wave (90 CTAs) |

## Configs

- `c0`: `mode="loop"`, `s1_lo=5, s1=3`, `bo=64, tiles2=4, s2=2`, `bc=1024, warps_s=8`, `aw=1`
- `c1`: `mode="split_hi"` (`n_blk=2` for `M > 32`), `s1_lo=5, s1=3`, `bo=64, tiles2=4, s2=2`, `bc=1024, warps_s=8`, `aw=1`
- `c2`: `mode="split"` (no-loop 48/80-reg kernels), `s1_lo=5, s1=3`, `bo=64, tiles2=4, s2=2`, `bc=1024, warps_s=8`, `aw=1`
- `c3`: `mode="loop"`, `s1_lo=5, s1=4`, `bo=64, tiles2=4, s2=2`, `bc=1024, warps_s=8`, `aw=1`
- `c4`: `mode="loop"`, `s1_lo=5, s1=5`, `bo=32, tiles2=4, s2=3`, `bc=1024, warps_s=8`, `aw=1`
- `c5`: control matching `p3a_padpdl c1` tiles (`s1_lo=3, s1=3, bc=512, warps_s=4`) with 2-warp parallel bucket-align

## Expected H200 arithmetic

Base: `p3a_padpdl c1` at 137.44 us (M=30, 79.38% HBM, 1.054x tuned stock 144.89 us) and 141.91 us (M=32, 1.059x).
- Parallel 128-CTA bucket-align vs 1-CTA 512-key bitonic sort: -3.0 to -3.5 us on critical path.
- Pre-gathered `erw` + fewer empty CTAs (`1408` vs `1573`): -0.5 to -1.0 us.
- 1-wave `bc=1024` slot sum (`90` vs `180` CTAs): -0.5 to -1.0 us.
- Total at M=30: ~131.9-133.4 us (**81.8-82.7% HBM**, **1.086-1.098x tuned stock**); M=32: ~136.4-137.9 us
  (**1.090-1.102x**); M=8 (with `s1_lo=5`): ~72.0 us (**~1.11x**); M=64 (`split_hi`): ~163.2 us (**~1.063x**).

## Exactness & risks

- Exact stock math, bf16 MMA (tf32-widened under `TRITON_INTERPRET`), bit-exact RNE at stock's four rounding points,
  deterministic slot-ordered fp32 sum, zero host syncs, CUDA-graph safe, `prepare()` absent (0 state bytes).
- Risk: `down loop` uses 156 regs (still 2 CTAs/SM at 110 KB, 0 spills); `c2` (`mode="split"`) isolates whether the
  no-loop 80-reg kernel beats the looped 1,408-CTA grid on H200.
