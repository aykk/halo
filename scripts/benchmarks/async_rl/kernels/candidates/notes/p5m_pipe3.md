# p5m_pipe3: M-adaptive align, unmasked full-K gate/up, flattened 3-CTA/SM pipelined down, 1-wave slot sum

Key: `moe_decode|padded-swap-ab|unmasked-pipe3-pdl`. File: `candidates/p5m_pipe3.py`. Base: `p3a_padpdl.py`
(CONFIRMED CONFIGS[1]: 79.49 / 137.44 / 141.91 / 167.66 us, 1.004 / 1.054 / 1.059 / 1.035x tuned stock at
M = 8 / 30 / 32 / 64, 79.38% HBM at M = 30).

## Changes over p3a_padpdl

1. **M-adaptive sort width in `_p5p_align_kernel`.**
   Sets `PP` to `64` (`pairs <= 64`), `128` (`<= 128`), `256` (`<= 256`), or `512` (`<= 512`), halving the bitonic sort
   width at M=30/32 (256 vs 512 keys, 36 vs 45 stages) and cutting it 8x at M=8 (64 keys, 21 stages, 0.5 KB smem).
2. **Unmasked interior full-K gate/up (`_p5p_gate_up_kernel`).**
   Clamps dead slots to `token = 0` so interior `x` loads need no `live` mask, and splits `K` at `k_full = (K // BK) * BK`:
   when `t * BH + BH <= N` (all 11 slabs at Gemma 4's `N = 352, K = 2816, BH = 32, BK = 128`), the entire 22-step K loop
   issues **30 unpredicated `cp.async.cg` and 0 predicated `cp.async.cg`** loads. Ragged `N` or `K` fixtures take the
   1-stage `r_ok`-masked branch and/or the optional `k_full < K` tail with zero constexpr dependence on `K` or `N`.
3. **Flattened 3-CTA/SM pipelined down (`_p5p_down_pipe_kernel`).**
   Replaces `p3a_padpdl`'s 110 KB `NA=256+NB=128, s2=2` down (2 CTAs/SM, 1 step ahead, 25% masked `w_hi`, 80 regs) with
   a single flattened loop over `TILES * cdiv(N, BR)` steps using `BO=64, BR=128` (`s2=3`: **62 KB -> 3 CTAs/SM, 2 steps
   ahead, 40 regs**) or `BR=64` (`s2=5`: **52 KB -> 4 CTAs/SM, 4 steps ahead, 34 regs**). Flattening keeps `w2[e]`
   tiles continuously in flight across output-row tile boundaries with zero inter-tile pipeline drains. `c5` keeps the
   `na+nb` down path as a pure control isolating launches 1, 2, and 4.
4. **1-wave slot sum (`bc=1024, warps_s=8`)** and `s1_lo=5` for `M <= 16`.

## Data flow at M = 30 (K = 2816, N = 352, E = 128, top-8, ~88 hit experts = 523.7 MB)

1. Align: 1 CTA, `PP=256`, plain stream order (no `launch_pdl`), writes `bexp`, `bpair`, `meta`.
2. Gate/up: `grid=(11, 143)` = 1,573 CTAs (~968 live), 22 completely unmasked `[64, 128] x [128, 16]` steps per live
   CTA (360 KB `w13[e]`), 3 CTAs/SM (60 KB smem), writes `act[pair, 32]`.
3. Down (`c0`): `grid=(11, 143)` = 1,573 CTAs (~968 live). Flattened 12-step pipelined loop (`4 tiles x 3 BR=128 chunks`)
   streaming 180 KB of `w2[e]` + L2-resident `act` at **62 KB smem (3 CTAs/SM, 396 resident, 2.44 waves vs `p3a`'s
   3.67 waves)**, writes `y[pair, 256]`.
4. Slot sum: `grid=(30, 3)` = 90 CTAs (8 warps, 0.68 waves), slot-ordered fp32 sum, 1 RNE store.

## Compiled for sm_90a (triton.compile with 16-divisibility, ptxas-blackwell 13.4 -v, 0 spills, 0 warnings)

| kernel | shared | regs | CTAs/SM |
|---|---:|---:|---:|
| align PP=64 / 128 / 256 / 512 | 0.5 / 0.5 / 2 / 4 KB | 48 / 56 / 64 / 72 | 1 CTA |
| gate_up unmasked s1=3 / 4 / 5 | 60 / 80 / 100 KB | 95 / 95 / 95 | 3 / 2 / 2 |
| down pipe bo=64 br=128 t=4 s2=3 | 62 KB | 40 | 3 |
| down pipe bo=64 br=128 t=4 s2=4 | 82 KB | 40 | 2 |
| down pipe bo=64 br=64 t=4 s2=5 | 52 KB | 34 | 4 |
| down pipe bo=64 br=128 t=2 s2=3 | 62 KB | 40 | 3 |
| slot_sum bc=1024 w=8 | 0 KB | 28 | 1 wave (90 CTAs) |

## Configs

- `c0`: flattened `BO=64 BR=128 tiles2=4 s2=3` (62 KB, 3 CTAs/SM, 2 ahead) + unmasked gate/up (`s1_lo=5, s1=3`) + `bc=1024`
- `c1`: flattened `BO=64 BR=128 tiles2=4 s2=4` (82 KB, 2 CTAs/SM, 3 ahead)
- `c2`: flattened `BO=64 BR=64 tiles2=4 s2=5` (52 KB, 4 CTAs/SM, 4 ahead)
- `c3`: flattened `BO=64 BR=128 tiles2=2 s2=3` (shorter 22-group down programs, 3 CTAs/SM)
- `c4`: flattened `BO=64 BR=128 tiles2=4 s2=3` + deeper gate/up `s1=4`
- `c5`: control keeping `p3a`'s `na+nb=256+128` down and `s1=3` everywhere (isolates align + unmasked gate/up + `bc=1024`)

## Expected H200 arithmetic

Base: `p3a_padpdl c1` at 137.44 us (M=30, 79.38% HBM, 1.054x tuned stock 144.89 us) and 141.91 us (M=32, 1.059x).
- M-adaptive align (`PP=256` vs `512`): -1.5 to -2.0 us at M=30/32 (-3 us at M=8).
- Unmasked interior gate/up (0 predicated `cp.async.cg`): -1.5 to -2.5 us.
- Flattened 3-CTA/SM 2-ahead 40-reg down (vs 2-CTA/SM 1-ahead 80-reg): -2.5 to -4.0 us.
- 1-wave `bc=1024` slot sum: -0.5 to -1.0 us.
- Total at M=30: ~128.0-131.5 us (**83.0-85.2% HBM**, **1.102-1.132x tuned stock**); M=32: ~132.4-135.9 us
  (**1.106-1.135x**); M=8: ~71.5 us (**~1.12x**); M=64: ~161.7 us (**~1.073x**).

## Exactness & risks

- Exact stock math, bf16 MMA (tf32-widened under `TRITON_INTERPRET`), bit-exact RNE at stock's four points,
  deterministic fp32 slot sum, zero host syncs, CUDA-graph safe, `prepare()` absent (0 state bytes).
- Risk: `BR=128` reloads `[128, 16]` `act` slices from L2 per output tile instead of holding `[384, 16]` in registers;
  total `act` at M=30 is 169 KB (0.3% of H200's 50 MB L2), and `c5` directly isolates this trade-off.
