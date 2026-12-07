# s6_tma_onebox: one TMA box carries a tile's gate and up rows; every weight tile pipelined

Key: `moe_decode|tma-pipeline|gate-up-one-box`. File: `candidates/s6_tma_onebox.py`. Agent: S6 (moe-tma), pass 2.
Same three launches, down gemm and slot sum as `s6_tma_stream` (see its notes); only the gate/up gemm differs, so the
pair is an A/B of that change.

## The change

w13 [E, 2N, K] is described as the 4-d tensor [E, 2, N, K] (strides 2NK, NK, K, 1). One box [1, 2, BH, BK] at
[expert, 0, n0, k0] holds gate rows [n0, n0 + BH) and up rows [n0, n0 + BH); reshaped to [2 BH, BK] it is the A
operand of one warpgroup mma whose output rows [0, BH) are gate and [BH, 2 BH) up (each still its own fp32 dot over
k). The epilogue splits them (reshape [2, BH, 16], permute, split). Per k step: one bulk copy, one barrier wait, one
8-instruction wgmma chain, against two of each in s6_tma_stream. Rows past N in either half are out of the
descriptor's bounds: zero-filled, never fetched. The TTGIR shows the reshape folding into the dot-operand layout
(`tt.reshape tensor<1x2x32x64xbf16, #linear> -> tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, ...}>>`).

## Data flow at M = 30 (bench shape, 88 hit experts)

- gate/up, grid (128, 11) at BH = 32: 968 streaming programs (stock's gemm1 count), each 32 gate + 32 up rows x 2816
  = 360 KB in 44 steps of 8 KB boxes. 440 idle-expert programs end after the scan.
- down, grid (128, 11): 968 programs x 180 KB, [128, 32] boxes, flattened (tile, n step) loop.
- slot sum, grid (30, 6).
- Bytes: 523.4 MB of weights + ~3 MB act/y/out.

## Compiled for sm_90 (Triton 3.9, divisibility hints, ptxas 13.4 -v, sm_90a)

| gate/up config | shared mem | registers | spills | programs/SM |
|---|---|---|---|---|
| bh32 bk64 w4 s4 (C0) | 34,840 B | 95 | 0 | 5 |
| bh32 bk64 w4 s6 (C1) | 55,336 B | 97 | 0 | 4 |
| bh32 bk128 w4 s3 (C2) | 49,168 B | 128 | 0 | 4 |
| bh64 bk64 w8 s4 (C3) | 59,416 B | 114 | 0 | 2 |
| bh32 bk32 w4 s8 (C4) | 37,944 B | 95 | 0 | 5 |
| bh32 bk64 w4 s4, pointer path | 34,816 B | 126 | 0 | 4 |

Down configs as in s6_tma_stream's notes (bo128 br32 t2 w4 s6: 48 KB, 94 registers, 4 per SM).

## Arithmetic

- Measured (pass-1 round): tuned stock 149.79 us at M = 30, 155.59 us at M = 32; s5_nosort_stream (same schedule,
  pointer loads, 148 registers, 3 per SM, mma.sync) 160.28 us, 69.6% of HBM.
- Gate/up C0: 968 programs on 660 resident slots (1.47 waves), 2 boxes (16 KB) in flight per program, 80 KB per SM in
  the first wave; C1: 528 slots, 4 boxes (32 KB) in flight per program, 128 KB per SM.
- Expected: 80-85% of HBM: 132-140 us at M = 30 including the slot sum and two launch gaps, 1.07-1.13x tuned
  stock; 124 us (1.21x) at the 91% read ceiling.

## Exactness and breakage

As s6_tma_stream: stock's roundings, exact products, fp32 sums; descriptor only when k % BK == 0, k % 8 == 0,
n % BR == 0, n % 8 == 0 and the base is 16-B aligned; the pointer path loads the same stacked [2 BH, BK] tile with
masks. CPU rel_l2 equals the stock-roundings stand-in's on m 1/31/8/64/5, k 176/352/256/128/184, trained,
concentrated and tail routing, for bh 32/bk 64 and bh 64/bk 32.

## Risks

- Same tf32 widening cost as s6_tma_stream. A 4-d descriptor box is two 2-d boxes of the same shape in hardware
  terms; a TMA unit that serializes the two halves gains nothing over two copies.
- One global descriptor per program (created device-side) rather than per-expert ones: its expert coordinate is a
  runtime value, which TMA accepts.
