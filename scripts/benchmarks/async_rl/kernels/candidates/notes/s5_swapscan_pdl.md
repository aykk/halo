# s5_swapscan_pdl: s5_swapscan's three launches overlapped by programmatic dependent launch

Key: `moe_decode|no-sort-scan|pdl-overlap`. File: `candidates/s5_swapscan_pdl.py`. Agent: S5, pass 2.
Kernels, tiles, roundings and data flow are s5_swapscan's (see `notes/s5_swapscan.md`); config 3 is s5_swapscan's
config 0 with the dependent launch off, so one process times the pair.

## The change

With three launches, two kernel boundaries sit on the critical path. At each one the GPU drains the last programs of
one grid, then launches the next grid, whose programs start with a dependent chain (launch 2: a 2 KB route-id load from
L2, the scan, the routed-weight load, then the first weight tiles). Stock's fit (S4's notes) puts about 18 us of tuned
stock's time outside the weight stream, about 3.6 us per launch.

sm_90's grid dependency control lets a grid start before the one it depends on has finished:
- launch 1 (gate/up) runs in plain stream order and executes `griddepcontrol.launch_dependents` at its start;
- launch 2 (down) is launched with the programmatic-serialization attribute (Triton's `launch_pdl`), so it may be
  scheduled once every launch-1 program has started. Its programs run launch_dependents, the route scan and the
  routed-weight load (topk_ids and topk_weights were written before launch 1 began, and launch 1 began only after its
  own predecessors completed), then `griddepcontrol.wait` before the first activation load. A program whose expert drew
  no route ends after the scan without waiting (440 of 1408 at M = 30);
- launch 3 (slot sum), launched the same way, waits before it reads y.

`griddepcontrol.wait` returns when the prior grid has completed and its memory operations are visible. Every read of a
buffer written by another launch (act by launch 1, y by launch 2) follows that wait, so the order of writes and reads is
the order of the kernel boundaries, as in plain stream order. The next call's launch 1 is in plain stream order after
launch 3, and launch 3 cannot complete before launch 2 (every launch-3 program waits), so act and y are never
overwritten while being read.

The dependent programs are scheduled only once every program of the prior grid has started and executed
launch_dependents, so they only fill slots the prior grid no longer needs: no program waits for a program that cannot
be scheduled.

## Arithmetic at M = 30

- Bytes and programs as s5_swapscan config 0: 523.4 MB of weights + 3.0 MB; gate/up 968 live of 1408 programs
  (360 KB each), down 968 live of 1408 (180 KB each), slot sum 180.
- What leaves the critical path per boundary: the launch latency of the next grid, its rasterization, and for launch 2
  the route scan and routed-weight load (one L2 round trip and a few hundred instructions) of every program, plus the
  440 idle programs, which finish during launch 1's tail.
- Gate 3 model: 129.0 us of weight stream (85% of HBM) + about 1 us per boundary instead of 2: 131 us, 1.14x tuned
  stock (149.79 us). Against s5_swapscan config 0 the expected difference is 2 to 4 us (config 3 is that control).

## Compiled for sm_90

Down config 0 with launch_pdl and PDL: 109 KB shared, one `griddepcontrol.wait` and one `griddepcontrol.launch_dependents`
in the PTX, `launch_pdl` set in the kernel metadata; slot sum: one `griddepcontrol.wait`. The interpreter has no grid
dependency control, so the instructions are compiled out there (`_S5_INTERPRETED`); harness.py's compile check imports
the file without TRITON_INTERPRET and builds them.

## Exactness

Identical arithmetic to s5_swapscan: same kernels, same order of every fp32 sum, same roundings. On CPU,
max |out - moe_decode_stock_roundings| = 0 (m 1 tail) and 4.8e-7 (m 40 concentrated, the 64-wide branch).

## Risks

- GPU-only mechanism: the CPU check runs the kernels without the instructions. If the installed Triton lacks
  `launch_pdl` (the server image's version is not known here) the launches fall back to plain stream order, and without
  `gdc_wait` in triton.language.extra.cuda the instructions are not compiled at all (host checks of the installed
  modules, not of tensor values).
- CUDA graph capture of programmatic edges needs a CUDA 12.3+ driver; the round's graph replay parity checks the
  captured graph against an eager run after an in-place push.
- A program of launch 2 that waits holds its shared memory (109 KB) and registers while launch 1's last programs run.
