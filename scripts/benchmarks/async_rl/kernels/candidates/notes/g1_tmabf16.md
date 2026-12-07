# g1_tmabf16: descriptor boxes multiplied as bf16 (swap-ab), no-sort grid, three launches

Key: `moe_decode|bf16-operands|tma-swap-ab-nosort`. File: `candidates/g1_tmabf16.py`. Agent: G1 (moe-seam), pass 2
of run 20261206-224230. It completes the ledger IDEA `moe_decode|bf16-operands` (S3, S5, pass 1) on the descriptor path.

seam: S6+S4+S5
- S6 (`s6_tma_onebox`, pass 2): w13 described as [E, 2, N, K], so one box [1, 2, BH, BK] carries a gate tile's gate
  rows and its up rows; per-expert w2 boxes; the descriptor shape rules; the allocator hook.
- S4 (`s4_swapab`, pass 2): bf16 operands into the mma on the GPU, with the tf32-widened path only under the
  interpreter (TRITON_INTERPRET read at import).
- S5 (`s5_nosort_stream`, pass 1): the (expert, slab) grids, the in-program route scan, the flattened down loop.

What changes against the parents:
- Against s6_tma_onebox: no `.to(tl.float32)` on the box. The tile enters the mma as bf16: half the mma k-steps of
  tf32, no convert per weight element, and the box need not pass through registers. Both kernels also build their
  descriptor before the route scan (the scan does not feed it), so the tensormap write overlaps the id load.
- Against s4_swapab: TMA boxes instead of masked pointer tiles (one bulk copy per box, no per-thread addresses,
  rows past N zero-filled and never fetched), and the per-expert grid with a 2 KB id scan instead of a 512-wide
  histogram and block search in every program.

## Data flow at M = 30 (K = 2816, N = 352, E = 128, top-8, 240 pairs; 88 hit experts in roofline.json's routing)

1. `_g1t_gate_up_kernel`, grid (128, 11) = 1,408 programs.
   - Each program builds its descriptor, then loads topk_ids as one masked [64, 8] tile (2 KB, L2). It counts its
     expert's routes and compacts the first 16 in token order. 440 idle-expert programs end there.
   - 968 live programs each stream 32 gate + 32 up rows x 2816 = 360,448 B as 44 boxes of [1, 2, 32, 64] (8 KB), with
     4 boxes in flight (stages 5).
   - Per step, one bf16 mma: [64, 64] box x [64, 16] gathered x columns (cp.async, L2), fp32 accumulator [64, 16].
   - Epilogue: split gate/up, rne, gelu, rne, x up, rne. bf16 act[token * 8 + slot, 32 columns] (169 KB in total).
2. `_g1t_down_kernel`, grid (128, cdiv(2816, 256) = 11) = 1,408 programs, 968 live.
   - Each live program owns 256 rows of w2[e] (180,224 B) and walks 2 tiles x 11 n-steps of [128, 32] boxes (8 KB)
     against [32, 16] act columns.
   - The last step of a tile multiplies by the routed weight, rounds with rne and stores bf16 y (1.35 MB in total).
3. `_g1t_slot_sum_kernel`, grid (30, 6) = 180 programs: y's 8 slot rows per token summed in fp32 in slot order,
   rounded once.

Bytes:
- Weights: w13 348.9 MB + w2 174.5 MB = 523.4 MB, each byte read once.
- Extra: act 0.17 MB written and read, y 1.35 MB written and read, out 0.17 MB. About 3.2 MB (0.6%), mostly L2.

Launches: 3 (stock: align, gemm1, gelu_tanh_and_mul, gemm2, moe_sum = 5).

Shared memory per program (box + token tile per stage):
- Config 0: gate/up 5 x (8 + 2) KB = 50 KB, down 6 x (8 + 1) KB = 54 KB. That is 4 programs per SM (528 slots),
  with 128-160 KB of boxes in flight per SM.
- Config 1: gate/up 4 x 20 KB = 80 KB (2 per SM), down 8 x 9 KB = 72 KB (3 per SM).
- Config 2: gate/up bh 64 at 8 warps, [128, 64] stacked box, 5 x 18 KB = 90 KB (2 per SM); down [64, 32] boxes,
  8 x 5 KB = 40 KB (5 per SM).
- Registers: the accumulator is [64, 16] fp32, 8 per thread. No fp32 copy of a weight tile exists on the bf16 path.

## Arithmetic

Measured, pass-1 round: tuned stock 149.79 us at M = 30 (74.5% of HBM). A fit through tuned stock's M = 8 and 64 rows
gives t = 18.2 us + bytes / 4.06 TB/s (S4's notes). s5_nosort_stream, the same schedule with tf32 pointer tiles,
measured 160.28 us; S4 fits it as 32.2 us + bytes / 3.83 TB/s.

This kernel:
- Fixed part: 3 launches, one 2 KB scan per program before its first box. Estimate about 13 us.
- At stock's marginal 84.5% of HBM: 13 + 128.9 = 142 us, 1.055x.
- At 87%: 13 + 125.3 = 138 us, 1.08x.
- At the 91.1% read ceiling: 13 + 119.7 = 133 us, 1.13x.

What has to hide under the stream, per SM: 2,816 bf16 mma k-steps of m64n16k16 for gate/up per live program, half
of tf32's. A box is consumed in place or after one shared-memory read, never widened.

## Check

`harness.py check --candidates g1_tmabf16 --config-index i`, one process per config:
- `PASS | g1-tma-bf16 | moe_decode | {"tb": 16, "bh": 32, "bk1": 64, "warps1": 4, "stages1": 5, "bo2": 128, "br2": 32, "tiles2": 2, "warps2": 4, "stages2": 6, "bc": 512} | rel_l2=0.004619`
- `PASS | g1-tma-bf16 | moe_decode | {"tb": 16, "bh": 32, "bk1": 128, "warps1": 4, "stages1": 4, "bo2": 128, "br2": 32, "tiles2": 2, "warps2": 4, "stages2": 8, "bc": 512} | rel_l2=0.004619`
- `PASS | g1-tma-bf16 | moe_decode | {"tb": 16, "bh": 64, "bk1": 64, "warps1": 8, "stages1": 5, "bo2": 64, "br2": 32, "tiles2": 4, "warps2": 4, "stages2": 8, "bc": 512} | rel_l2=0.004619`

The sm_90 compile in check builds the bf16 path, since its process has no TRITON_INTERPRET.

## Exactness and breakage

- Products: bf16 x bf16 into fp32 on the GPU (stock's product). Under the interpreter, the same tiles are widened to
  tf32, where a bf16 value enters unchanged. Sums are fp32 either way.
- Roundings: stock's four (gemm1 output, gelu, act x up, routed weight x gemm2 sum), rne on the fp32 bits. The slot sum
  is fp32 in slot order, rounded once.
- Descriptor only when k % BK == 0 and n % BR == 0 (vLLM's partial-box miscompile), with k % 8 == 0, n % 8 == 0 and a
  16-B aligned contiguous base. Otherwise masked pointer tiles run, which covers the k 176/184/352 fixtures and cases.
- Idle expert: its programs end after the scan. More than 16 routes on one expert (hot8 case, m = 64): route tiles
  loop and re-stream the slab, with L2 hits. M = 1 to 64, asserted.
- Offsets: expert, row and pair bases are widened to int64. Descriptor coordinates are at most 2816.
- Graph safety: no host sync, and grids and allocations come from shapes. The descriptor choice reads shapes, strides
  and data_ptr only. The descriptor scratch comes from a torch allocator, so a capture draws it from the graph pool.
  prepare() is absent: 0 state bytes. No atomics, deterministic.

## Risks

- The bf16 path runs for the first time on the GPU. The CPU interpreter checks the widened path, and the bf16 build
  only compiles.
- Triton may route the reshaped 4-d box through registers rather than feed wgmma from shared memory. That is correct
  either way; the register route costs registers.
- The route scan still precedes each program's first box (S5's dead time). Only the descriptor write overlaps it.
