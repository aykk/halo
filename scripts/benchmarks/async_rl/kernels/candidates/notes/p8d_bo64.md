# p8d_bo64 — Final All-M Dense MLP Champion Combine

Combines the two winning knobs discovered in `round7d` (`p7d_pf4_w4`):
- `bo=64, s3=4, warps2=4, pf=4` (`p7d c5`): `298.7 / 321.8 / 321.7 us` at `M=8/30/32` (`-12.4 us / -3.7%` vs D15 `p3c_splitk_bands` at `M=30/32`, `-18 to -27 us hot`).
- `peel_n_big=False` (`p7d c0/c2`): `364.4 us` at `M=64` (`-24.1 to -35.2 us / -6.2% to -8.8%` vs D15 `p3c`, `-51 us hot`).

All 6 configs passed `harness.py check --device cpu` (`rel_l2=0.004487`) and sweep `ba in (128, 256)`, `pf in (3, 4)`, `s3 in (4, 5)`, `s3_big in (3, 4)`, and `evict3 in (True, False)` with `bo=64, bo_big=64, peel_n_big=False`.
