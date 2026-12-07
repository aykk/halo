# s6_tma_stream: every weight tile through a tensor descriptor (TMA), deep per-program pipelines

Key: `moe_decode|tma-pipeline|two-desc-gate-up`. File: `candidates/s6_tma_stream.py`. Agent: S6 (moe-tma), pass 2.

## Data flow at M = 30 (bench shape K = 2816, N = 352, E = 128, top-8; 88 hit experts)

1. `_s6_gate_up_kernel`, grid (128, cdiv(352, 64) = 6) = 768 programs. Each program scans topk_ids ([64, 8] masked
   load, cumsum, compaction into 16 route columns; the scan is s5_nosort_stream's). The 40 idle experts' 240
   programs end after the scan. The other 528 create two per-expert descriptors (gate half and up half of w13[e],
   shape [352, 2816]) and stream rows [n0, n0 + 64) of each half over K in 64-wide boxes: 2 x 8 KB bulk copies per
   k step, 44 steps, 720 KB per program (the sixth tile holds 32 live rows; its other 32 rows are outside the
   descriptor and are never fetched). Swap-AB: the widened weight box is the warpgroup mma's register A operand
   [64, 64], the x columns [64, 16] (cp.async ring, L2-resident) are B in shared memory. Epilogue: stock's four
   roundings and the gelu, bf16 act [240, 352] (169 KB).
2. `_s6_down_kernel`, grid (128, cdiv(2816, 256) = 11): 968 streaming programs, each owns 256 rows of w2[e] and walks
   (tile, n step) as one flattened loop of 2 x 11 steps over [128, 32] boxes (8 KB, 64 B per row, a whole number of
   boxes over n = 352): 180 KB per program. The last step of a tile scales by the routed weight, rounds to bf16 and
   stores y [240, 2816] (1.35 MB).
3. `_s6_slot_sum_kernel`, grid (30, 6): y summed in slot order in fp32, rounded to bf16 once.

Bytes: w13 348.9 MB + w2 174.4 MB = 523.4 MB of weights (moved_bytes 523.7 MB with x and out); extra HBM traffic is
act + y written and read back and out, about 3 MB (0.6%). x and act re-reads stay in L2.

## Compiled for sm_90 (Triton 3.9, divisibility hints as the GPU JIT sees K = 2816; ptxas 13.4 -v, sm_90a)

| kernel, config | shared mem | registers | spills | programs/SM | weight path |
|---|---|---|---|---|---|
| gate/up bn64 bk64 w4 s4 (C0) | 59,448 B | 126 | 0 | 3 | 3-deep rings of [64,64] gate and up boxes, cp.async.bulk.tensor, wgmma |
| gate/up bn64 bk64 w4 s3 (C1) | 40,992 B | 122 | 0 | 4 | 2-deep rings |
| gate/up bn64 bk64 w4 s5 (C2) | 77,888 B | 125 | 0 | 2 | 4-deep rings |
| gate/up bn64 bk128 w4 s3 (C3) | 81,952 B | 234 | 0 | 2 | [64,128] boxes |
| gate/up bn64 bk32 w4 s8 (C4) | 66,680 B | 100 | 0 | 3 | 7-deep rings of [64,32] |
| same kernel, pointer path (USE_TD false) bn64 bk64 s6 | 96,256 B | 201 | 0 | 2 | cp.async |
| down bo128 br32 t2 w4 s6 (C0) | 48,168 B | 94 | 0 | 4 | 5-deep ring of [128,32] |
| down bo256 br32 t1 w8 s5 (C2) | 73,760 B | 108 | 0 | 2 | [256,32] boxes (16 KB) |
| s5_nosort_stream gate/up cfg0, same probe | 61,440 B | 148 | 0 | 3 | cp.async, mma.sync |
| s5_nosort_stream down cfg0, same probe | 63,488 B | 128 | 8 B | 3 | cp.async, mma.sync |

The TTGIR shows the pipeliner turning both descriptor loads into `ttng.async_tma_copy_global_to_local` with
mbarrier waits, stages - 1 boxes issued in the prologue, and `ttng.warp_group_dot` taking the widened box as a
register operand (`dot_op<{opIdx = 0, kWidth = 1}>`), so no fp32 copy of the weight goes back to shared memory.
The descriptor path takes 75 fewer registers than the same kernel with pointer loads (126 against 201).

## Arithmetic

- Measured (pass-1 round): tuned stock 149.79 us at M = 30, 155.59 us at M = 32; s5_nosort_stream, the same
  three-launch schedule with pointer loads, mma.sync and the token tile as the mma's m side, 160.28 us (69.6% of HBM).
- Gate/up at C1: 528 streaming programs on 528 resident slots, one wave; C0: 3 per SM, 1.33 waves. Down: 968 programs
  on 528 slots (C0), 1.8 waves.
- Bytes in flight per SM in steady state: gate/up C0 3 programs x 2 boxes-pairs x 16 KB = 96 KB; down C0
  4 x 5 x 8 KB = 160 KB. Little's law at 33 GB/s per SM (91% of HBM over 132 SMs) and ~1-2 us loaded latency needs
  33-66 KB.
- Expected: 80-85% of HBM on the weight stream, 128-136 us + ~2 us slot sum + 2 launch gaps, i.e. 132-140 us at
  M = 30: 1.07-1.13x tuned stock (1.10x needs about 82%). At the read ceiling (91%): 124 us, 1.21x.

## Exactness and breakage

- Same roundings as stock at the four points (gate and up bf16, gelu bf16, act bf16, y bf16 after the routed weight),
  fp32 slot sum in slot order rounded once; products exact (bf16 widened to tf32), sums fp32. CPU rel_l2 equals the
  stock-roundings stand-in's on every fixture tried; output equals it bit for bit on several.
- A descriptor feeds tl.dot only when the reduction is a whole number of boxes (k % BK, n % BR) and strides are 16-B
  aligned (k % 8, n % 8, data_ptr % 16); otherwise the masked pointer path runs. CPU coverage of the descriptor path:
  fixture (m 8, k 256, n 64) and the hot8 case (m 64/33/63, k 128, n 32), plus k = 352 for C4 (bk 32); the pointer
  path: k 176/184/352 fixtures and cases.
- Idle expert: its programs end after the scan. Experts with more than 16 routes loop over route tiles and re-stream
  their slice (L2 hits). M = 1..64 (asserted <= 64). Offsets: expert, row and pair bases are widened to int64;
  descriptor coordinates are at most 2816.
- Graph safety: no host sync; the descriptor choice reads shapes, strides and the weights' data_ptr only. The
  device-side descriptors need Triton's scratch allocator: run() registers a torch allocator (vLLM's
  set_triton_allocator), so a capture allocates from the graph pool. No state (prepare() absent).

## Risks

- The tf32 widening (one cvt per weight element) is still there; if the MMA chain per k step, not the loads, bounds a
  program, the gain over s5 is only the register and occupancy headroom.
- The miscompile vLLM reports for descriptor + tl.dot with a partial K box is avoided by the shape rule, not tested
  on a GPU here. Device-side descriptor creation adds a tensormap write and fence per program.
