# Kernel swarm: exact decode math for Gemma 4 in vLLM 0.32.0

Brief for the orchestrator. You run up to three passes of a 12-agent swarm. Each pass proposes, writes and CPU-tests
kernels; you deduplicate them, judge them through gates, and get them measured on one GPU. A ledger carries every
result into the next pass. The human is Ted. GPU rounds are run only by the **Forge tab**,
`tab:t_mxckr04i_162t0e50433x_1`; reach it with `link send`.

The process is adapted from Pashov Audit Group's `solidity-auditor` skill: nine specialists plus three gap hunters a
pass, structured output blocks, deduplication by key, sequential gates, lead promotion, a ledger carried between
passes, and a report assembled from records rather than from memory.

## Vocabulary

- **Pass**: the 12 agents run, then dedup, CPU gates, one GPU round, the measured gate and a ledger update. A **scan**
  is all passes, at most 3.
- **Candidate**: a kernel file that passes `check`. **Idea**: a design without a passing kernel (the auditor's "lead").
  **Break**: a contract-valid input that a candidate gets wrong.
- **Key**: `target|mechanism|variant`, kebab-case, for example `moe_decode|stream-experts|two-pass-reduce`. Dedup and
  the ledger match on it.

## Goal

Make the rollout server's decode step faster without changing its math. Our competition entry trains
`google/gemma-4-26B-A4B-it` (mixture of experts: 128 experts, top-8) with async RL. Its training step waits on
generation, and the base side's step waits on its own update. So any decode kernel that both sides run makes our step
shorter and widens the measured gain. Patches to vLLM applied at server start are allowed, but only if the math is
exactly the stock math.

## What the server does (verified against vLLM v0.32.0's source)

- **The server:** vLLM 0.32.0 in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, `--moe-backend triton`
  (modular `TritonExperts`), tensor-parallel 2, Model Runner V2.
  - The model's forward runs as a CUDA graph. The sampler runs after it, eager, so its kernel launches cost time.
  - During rollouts an engine holds 29 to 31 of its 32 sequences, so the decode batch is **M = 30 to 32**.
- **Expert block:** the server logs `Using default MoE config. Performance might be sub-optimal!`. At M = 30, top-8 of
  128 hits about 110 experts a layer. One expert on one rank is 3 x 352 x 2816 bf16 values, 5.95 MB. That is ~650 MB a
  layer and ~19.6 GB over 30 layers: **~4.1 ms at H200's 4.8 TB/s** just to read the weights once. This is the biggest
  piece; round 1 measures how far stock sits above that floor.
- **Sampler input:** every rollout request carries a thinking-token budget. So the sampler copies the batch's softcapped
  bf16 logits to **fp32** and runs the logits processors. When a row's budget runs out, the thinking budget writes
  **1e9** into that row's forced end token (`sample/thinking_budget.py:365`).
- **Sampler work:** on those processed fp32 logits it runs:
  1. `gumbel_sample` at `apply_temperature=False`, keyed through `idx_mapping` to per-request seed and temperature
     tables;
  2. a log-softmax kernel, one program per row and two sweeps;
  3. a rank kernel, one program per row.

  30 rows x 262,144 fp32 logits = 31.5 MB. One-program-per-row kernels use 30 of 132 SMs, so they are bound by latency,
  not bandwidth. This target is the smaller one.
- **What earlier numbers can't tell us:** an earlier probe measured a decode step at about 7.9 ms, but its requests
  differ from the trainer's (an inherited top_k of 64, no thinking budget). Treat it as a rough scale, not a budget.

## Hard rules (breaking one rejects the candidate; some can disqualify the entry)

1. **Exact math.** Compute the stock formula, with error against fp32 truth no worse than stock's. Not allowed:
   FP8/INT8 or any lower precision; an approximated activation (it is `gelu(gate, approximate="tanh") * up`); skipping
   experts, tokens or vocabulary entries; caching outputs across calls; anything that is only right for the harness's
   synthetic data.
2. **Vocab pass: identical to stock.** On the GPU every sampled id and every rank must equal stock's, and every
   log-prob must be within 2e-5 of stock's.
   - Draw noise with `triton_noise.gumbel_noise(seed, pos, token_id)`, using the row's request seed via `idx_mapping`.
   - Rows whose request temperature is 0 take the plain argmax. Never divide by the temperature: the logits arrive
     processed.
3. **MoE: CUDA-graph safe.** No host syncs in `run()` (`.item()`, `.tolist()`, `nonzero`, `torch.unique`, printing
   tensors). No shapes that depend on data, no Python branches on tensor values. The harness captures `run()`, refills
   the input buffers with the next step and replays; the replay must equal an eager run. The vocab pass runs eager, so
   count its launches as cost.
4. **Triton and torch only.** Nothing to install, no CUDA C++. No `triton.autotune`: every config goes in `CONFIGS`,
   where the round's budget can see it.
5. **General shapes, M from 1 to 64.** A kernel reads its sizes from the tensors and must pass the reduced CPU fixtures
   (ragged dims such as 176, 44 and 88, M = 1 and 31). Specialize to Gemma 4 only through constexpr tile choices.
   Outside M ≤ 64 the server will keep calling stock.
6. **`prepare(view)` runs once, at load, and may keep only views and shape-derived tables.**
   - It sees MoE `{"w13", "w2"}` or vocab `{"vocab"}`.
   - The server's weight sync writes each push **into the same parameter tensors in place**, and the CUDA graphs
     captured before it stay in use (Halo's `agent-docs/infrastructure/rollout-servers.md`). So nothing in the state
     may be computed from weight values: no re-laid-out copy, no cached norm or slice.
   - The harness checks this. It pushes new weights in place with the same state, and on GPU replays a graph captured
     before the push against an eager run.
   - Extra memory is capped at 5% of the expert weights (16 MB for the vocab pass), enforced.
7. **No waiting between programs.** No spin-waits or barriers across programs and no cooperative grid sync: they can
   deadlock when waiting programs fill the SMs. Order work only by kernel boundaries.
8. **Deterministic.** Two runs on the same inputs must agree bit for bit.
9. **Credit sources.** Write from scratch. Anything ported or adapted (vLLM, SGLang, an open PR, a paper, a blog) goes
   in `BUILDS_ON`. Never use another team's private code.
10. **Read-only everywhere else.**
    - Write only `candidates/<your_stem>.py` and `candidates/notes/<your_stem>.md`; the breaker also writes
      `cases/<name>.py`. Nothing else: not a scratch file, not a file you mean to delete after, not a harness file.
    - No `git commit` or `git push`.
    - Never run `hf jobs`, `modal`, `launch_round.py` or any cloud GPU command.
11. **No text aimed at reviewers or judges** in code, comments, notes or cases. The competition treats it as prompt
    injection.

## Roles: 12 agents a pass

Nine **specialists**, one mechanism each:

| Agent | Target | Mechanism |
|---|---|---|
| S1 `moe-stream` | moe_decode | Persistent programs that each stream an active expert's `w13` then `w2` once for all its tokens (about 2 at M = 30), the few tokens in registers, GELU-tanh × up fused, a deterministic slot-ordered combine |
| S2 `moe-splitk` | moe_decode | Split-K matrix-vector products: split K = 2816 for the first GEMM so ~110 experts × tiles fill 132 SMs, then the second GEMM; reduction order fixed |
| S3 `moe-fused2` | moe_decode | GEMM1 → activation → GEMM2 per expert in one kernel; the [tokens, 352] intermediate never goes to HBM (stock writes and re-reads two caches) |
| S4 `moe-sched` | moe_decode | Stock's two-GEMM shape rebuilt for decode: BLOCK_M padding (~2 tokens per expert padded to 16), swap-AB (the weight dimension as the MMA's large side), fewer launches. Tile, warp and stage choices alone are stock's own tuned table, which the bench times as a stock row: S4 must beat tuned stock, not default stock |
| S5 `moe-nosort` | moe_decode | No token-sorting step: each program takes one expert, finds its tokens by scanning the 240 (token, slot) ids, and exits at once if the expert is idle |
| S6 `moe-tma` | moe_decode | Saturate HBM: Triton tensor descriptors (TMA) and deep pipelining for the weight tiles, loads kept in flight while the math runs. Two upstream facts the interpreter cannot show: vLLM's tensor-descriptor gather needs sm_100, and ptxas rejects it on Hopper (`fused_moe/utils.py`, `moe_use_td_hw_supported`); a descriptor with `tl.dot` miscompiles when K is not a multiple of BLOCK_SIZE_K (`fused_moe.py:844-853`; K = 2816 = 11 x 256) |
| S7 `moe-fma` | moe_decode | No tensor cores: at ~2 tokens per expert an MMA wastes most of its width, so plain FMA with the widest coalesced 128-bit weight loads |
| S8 `vocab-split` | vocab_pass | Each row split across many programs (16 to 64 chunks): per-chunk max, sum-exp and Gumbel argmax, then a small combine; as few launches as the math allows |
| S9 `vocab-norescan` | vocab_pass | The rank without a second sweep: chunks keep enough of their largest values for the final rank, and only a chunk that cannot decide is rescanned. Exact for every input, forced and tied rows included |

Three **gap hunters**, at the seams:

| Agent | Works on |
|---|---|
| G1 `moe-seam` | Designs that exist only where two or three specialist mechanisms combine, for example no-sort scheduling + streamed weights + a fused second GEMM. Every block names its seam. From pass 2 it starts from the ledger's measured winners |
| G2 `vocab-seam` | The fewest eager launches for gumbel + log-sum-exp + rank, with the most SMs busy: the seam between S8's split and S9's no-rescan, and where launch overhead beats bandwidth at M = 30 |
| G3 `breaker` | Red team. Writes breaker cases in `cases/<name>.py` (see `cases/_template.py`; write `cases/_name.py` first and rename it when done, so a half-written case never fails someone else's check): contract-valid inputs a careless kernel gets wrong, such as ragged tiles, M = 1/63/64, every token on the same 8 experts, expert 127, zero activations, 1e9 forced rows, `-inf` entries, exact ties, greedy rows, negative seeds, large positions. It also reads every candidate for rule breaks: precision shortcuts, host syncs, spin-waits, input writes, hidden configs. Every case runs against every candidate in every later check |

## What every agent reads

Before writing anything:
1. This file: the rules and the contract.
2. `reference.py`, `inputs.py`, and `harness.py`'s `validate`, `evaluate` and verdict functions.
3. Its role row above.
4. The stock source for its target, at tag v0.32.0:
   - `https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/model_executor/layers/fused_moe/fused_moe.py`
     and `.../fused_moe/experts/triton_moe.py`;
   - `.../vllm/v1/worker/gpu/sample/gumbel.py`, `logprob.py`, `sampler.py`, `thinking_budget.py`.
5. From pass 2, `candidates/runs/<stamp>/known.md`: **ground already walked** (below).

**How to think, in this order:**
1. **Explain the data flow.** Explain where every byte of weights or logits goes through your kernel at M = 30, and
   how many programs share 132 SMs. Where the explanation gets fuzzy is where the bug or the slowness is.
2. **Question every step.** For each load, cast and store, ask why it is there and what rounding stock does at that
   point.
3. **Ask how it breaks.** Correctness: ragged tile, idle expert, M = 1, a tie, a forced row, `-inf`, a greedy row,
   int32 index overflow. Speed: occupancy, spills, uncoalesced loads, too few programs, extra launches.
4. **Push what works.** Once a mechanism wins on paper, push it (more loads in flight, fewer launches) until bandwidth
   or correctness stops it.

## Output blocks (each agent's reply, one block per item)

```
CANDIDATE | key: moe_decode|stream-experts|two-pass-reduce | file: candidates/s1_stream.py | agent: S1
mechanism: one sentence, 25 words or fewer, active voice
arithmetic: bytes moved and programs at M = 30; launches; expected µs or % of HBM
proof: the check line for every config (PASS), and the arithmetic above
risks: one line
builds_on: sources, or none

IDEA | key: vocab_pass|single-launch|cooperative | agent: G2
mechanism: one sentence
blocked_by: what kept it from a passing kernel
next: the smallest step that would unblock it

BREAK | case: cases/tail_expert.py | breaks: s4_sched, s7_fma | agent: G3
inputs: what the case sends (validate() accepts it)
failure: the failing check line
```

An idea is calibration, not failure: emit it rather than dropping it. Without a passing `check`, a design is an IDEA.
Reuse the ledger's mechanism label for the same mechanism; the same idea under a new word is matched never.

## Each pass, turn by turn

**Round 0, before pass 1 (the Forge tab, stock only).** One cheap GPU round with no swarm candidates:
- the cuda selftest;
- stock's own tile search (`harness.py tune-stock`), which writes `stock_tuned.json`;
- the two examples and the `_ctl_*` controls (built to fail; the bench inverts them, so a control that passes fails
  the round).

It proves the GPU path works and gives stock's % of HBM at M = 30 and 32, with default and tuned tiles. Agents may work
on CPU while it runs; Gate 3 waits for it.

**Round 0 decision rule, fixed before its numbers arrive.** Let *s* be the best stock row's % of HBM at M = 32
(default or tuned tiles). Let *c* be the most a decode MoE kernel can reach: 80% of HBM as first assumed, replaced by
the measured read ceiling once `harness.py roofline` has run (a kernel that only reads the same hit experts' weights
once, best of a sweep). The bound on any MoE kernel's gain is then *c* / *s*.
- Bound 1.20x or more: the MoE assignments stand.
- 1.10x to 1.20x: keep S1, S3, S5 and G1 on MoE, and give the other MoE roles' slots to the vocab pass.
- Below 1.10x: drop the MoE target, since it cannot clear the cut. The swarm works on the vocab pass only.

The vocab pass has no such bound: its cost is launches and one-program-per-row latency, not bandwidth.

**Turn 0, once per scan.**
- Take a stamp (`yyyymmdd-hhmmss`) and create `candidates/runs/<stamp>/`. You may write there and to
  `candidates/ledger.tsv`.
- Create the ledger with its header if it is absent:
  `key  status  passes_seen  best_speedup_m30  best_config  file  sha256  note`.
- Run `docker start halo-cpu-test` and the CPU selftest.

**Turn 1, brief.** From pass 2, write `runs/<stamp>/known.md` from the ledger: every measured key with its numbers,
status and failure reason, grouped by target. Its opening paragraph tells the agents:
- put their effort into mechanisms the list does not name;
- resubmit a listed key only under a new variant label, with the change stated;
- still report any bug they see in a listed candidate.

**Turn 2, spawn.**
- Start all 12 agents at once, in the background, each with its role row and the reading list. Do not poll; wait for
  all 12.
- If an agent dies, carry on with the rest and never respawn it: the next pass covers the role again. Record the loss
  in the pass report.

**Turn 3, dedup.**
1. Group blocks by `target|mechanism`.
2. Canonicalize the mechanism label: the ledger's label first, else the most used, else the shortest that names the
   mechanism.
3. Within a group:
   - identical kernels merge, and every agent is credited (convergence);
   - different code paths stay, as separate variants;
   - keep at most two candidates a group, the ones with the best arithmetic.
4. **Completeness gate:** every distinct mechanism raised, candidate or idea, appears in the pass report. Print
   `Completeness: N mechanisms raised, N listed`.

**Turn 4, gates 1 to 3 (CPU, before any money).** Gates run in order. Failing one rejects the candidate, or demotes it
to an IDEA when the defect is fixable. Later gates are not run.
- **Gate 1, exactness.**
  - `check` passes every config on every fixture and every breaker case.
  - Reading the code finds no break of rules 1–2: precision, approximation, special-casing.
- **Gate 2, server fit.** By reading (the memory cap only sees tensors the state holds; one kept in a closure or a
  module global is a rule-6 break too):
  - graph-safe (MoE);
  - no host sync, no spin-wait, no autotune;
  - deterministic;
  - `prepare()` within rule 6;
  - general for M from 1 to 64.
- **Gate 3, speed case.** The arithmetic predicts at least 1.10x the best stock row at M = 30 (round 0's numbers,
  default or tuned tiles). A candidate that fails is demoted to an IDEA and gets no GPU slot. In pass 1 this gate only
  ranks: with 12 slots for 12 agents, it removes candidates only when more than 12 survive gates 1-2.
- **Round size:**
  - pass 1: `CONFIGS[0]` of every survivor (`--configs first`), 12 or fewer;
  - pass 2: up to 6 configs for the best 8 or fewer (`--configs all`, 48 or fewer);
  - pass 3: the full sweep `--m 1,8,16,24,30,32,48,64` for the best 3 or fewer;
  - never more than 72 configs in a round.

**Turn 5, ask for the round.**
1. Run `harness.py check --candidates <stems> --out /w/scripts/benchmarks/async_rl/kernels/candidates/runs/<stamp>/check-pass-<K>.json`.
   To spread one candidate's configs over cores, run `check --candidates <stem> --config-index <i>` once per config
   (each process writes its own `--out`) and concatenate the JSON lists unmodified. Rows keep the real `config_index`
   and `n_configs`, and `launch_round.py` refuses a check JSON that misses any config of a named candidate.
2. `link send` to the Forge tab:
   `ROUND READY pass <K>: <stems>; check: candidates/runs/<stamp>/check-pass-<K>.json; configs: first|all; m: <list>`.
3. Wait for `ROUND DONE` with the round's JSON path. The Forge tab runs it after Ted approves; it costs about $1 to
   $1.50 for pass 1 and up to $3.33 (the 40-minute cap) for passes 2 and 3. Each candidate gets its own process with a
   time limit, and stock is timed before and after the candidates, with default and with tuned tiles, so its spread
   shows the noise.

**Turn 6, gate 4 and the ledger.**
- **Gate 4, measured.**
  - GPU parity fails (ids, ranks, log-probs, graph replay, determinism, cases) → **REJECTED**, with the reason.
  - Speedup over the **best stock row** (default or tuned tiles) at both M = 30 and 32 is at least
    `max(1.05, 1 + 2 x stock_spread)`, and no batch size in the round is slower than 0.95x → **CONFIRMED**.
    Otherwise **DEMOTED** (measured, not better). A kernel that beats default stock but not tuned stock is a tile
    table, not a kernel.
  - The primary time is graph replay for MoE, and host wall clock around one eager call for the vocab pass (launches
    included, logits hot in L2 as the processors leave them; the flushed time is reported too).
- **Confidence.** Start at 100 and deduct:
  - −20 if the speedup clears the cut by less than half the cut's margin;
  - −15 if the speedup varies more than 15% across M;
  - −10 if `prepare()` keeps more than 1% of the expert weights (`state_bytes`);
  - −10 if `vs_stock_max_rel` is more than twice `stock_max_rel` (stock's own max error against fp32).

  Only 75 or more is recommended for integration.
- **Promotion.**
  - **Convergence:** two or more agents reached the same key, it was demoted, not rejected, and it comes back as a
    changed variant → it gets a GPU slot next pass. An unchanged kernel never gets a second slot.
  - **Echo:** a technique confirmed in one target or one GEMM → G1/G2 must try it in the other next pass.
  - **Partial completion:** an IDEA blocked only by a fixable correctness bug → one more pass.
- **Ledger.**
  - Merge by key: `passes_seen` +1 and the best numbers kept. Write `ledger.tsv.tmp` and rename it, so a crash never
    leaves half a ledger.
  - Write `runs/<stamp>/pass-<K>.md`: the dedup table, every gate verdict, and the round's rows pasted verbatim.
    Never retype or round a number.

**Stop** after 3 passes, or when a pass yields nothing that clears gates 1–3 (spend nothing on it), or when the GPU
selftest fails. That last one is a harness problem: report it to the Forge tab and do not retry.

**Turn 7, the report, once.** Built from the ledger and the round JSONs, numbers copied verbatim.
- **Main table:** one row per confirmed or demoted key: key, best config, primary µs at M = 30 and 32, speedup, stock
  spread, % of HBM (minimum bytes), parity metrics, deterministic, `prepare()` cost, confidence, `BUILDS_ON`.
- **Recommendations:** the two best at 75+ for integration as a start-time server patch, with their risks.
- **Also:** every IDEA and every BREAK, with "seen in k/N passes" for each key.

## Harness

Directory: `halo-skip/scripts/benchmarks/async_rl/kernels/` (in the container: `/w/scripts/benchmarks/async_rl/kernels`).

```bat
docker start halo-cpu-test
docker exec -e OMP_NUM_THREADS=2 -w /w/scripts/benchmarks/async_rl/kernels halo-cpu-test python harness.py selftest --device cpu
docker exec -e OMP_NUM_THREADS=2 -w /w/scripts/benchmarks/async_rl/kernels halo-cpu-test python harness.py check --candidates <stem>
```

- **Container:** torch 2.11 (CPU) and Triton 3.9, with `halo-skip` mounted at `/w`. It is capped at 10 CPUs and
  12 GB so Ted's machine stays usable. Keep `OMP_NUM_THREADS=2` and never raise the limits.
- **What `check` runs**, on CPU through Triton's interpreter, for each config of a candidate:
  - reduced fixtures with trained, concentrated and tail routing, and a step after a weight push;
  - for the vocab pass, forced, tied, flat and greedy rows, signed seeds and shuffled request slots;
  - every breaker case.

  Each set runs twice: both runs must agree bit for bit and leave the inputs untouched. Every candidate config gets
  fresh sets. `prepare()` runs once per weights tensor and keeps its state through an in-place weight push, as the
  server does. One set refills an earlier set's buffers in place with the next step, as the server reuses its input
  buffers, so anything kept per buffer goes stale and fails.
- **`check` also compiles your kernels for sm_90** (H200), with no GPU. It records every launch the interpreter ran
  (argument types, constexprs, num_warps, num_stages) and builds each with Triton's compiler for sm_90 in a process
  without the interpreter. A compile error, or shared memory above 227 KB, fails the config. The interpreter alone
  never type-checks: a loop-carried int that becomes a float runs there and fails to compile.
  - Keep kernels at module level and pass plain values (tensors, ints, floats, bools, `tl` dtypes).
  - The compile sees the specializations the CPU fixtures launch. A constexpr computed from K, N, E, M or V is a
    different specialization at the real sizes (V = 262,144 against 3,000 and 8,195), so keep constexprs independent
    of the shapes, or list them in `CONFIGS`.
  - Compiling is not running: a kernel can build and still be wrong on the GPU, which is what the GPU round checks.
- **The interpreter shows correctness only, never speed.** It orders raw bf16 values wrongly, so cast to fp32 before
  comparing (exact for bf16).
- **What `bench` adds on the GPU:**
  - exact equality with stock for the vocab pass;
  - for MoE, a graph captured before an in-place push and replayed after it, on refilled buffers, is judged against
    stock and fp32 truth for what the buffers then hold, and must equal an eager run;
  - timing: graph replay for MoE; host wall clock, hot and flushed, for the vocab pass;
  - stock rows with default and tuned tiles, before and after the candidates;
  - each candidate in its own process, its rows streamed as they land, a failing row on a timeout or crash.
- **Known limits of the measurement:**
  - The MoE baseline is `fused_experts`: the same Triton kernels, default config, activation and `moe_sum` as
    `TritonExperts`, but it allocates where `TritonExperts` reuses workspaces. Graph timing does not see that
    difference.
  - Not measured here: the router, the dense MLP beside the experts, the TP all-reduce, API serialization, prefill.
  - % of HBM counts the fewest bytes the work must move, not real traffic. A hot replay can beat it when data sits in
    L2.
- **Examples and controls:** `candidates/example_torch_moe.py` and `example_triton_vocab.py` show the contract. The
  `candidates/_ctl_*.py` files are controls built to fail, for harness checks: never edit them. Both run only when
  named. The controls cover:
  - SiLU in place of GELU;
  - a weight copy kept in `prepare()`;
  - sampling with no noise;
  - a write into the inputs;
  - a kernel that runs in the interpreter but does not compile;
  - an output cache kept per input buffer;
  - a stale answer returned only while a CUDA graph is captured (GPU only).

  Each control names its `EXPECTED_FAILURE`; one that fails for another reason (a timeout, an import error) fails
  the round like one that passes. A crash counts only for a control that sets `EXPECTS_RAISE`. Control rows carry
  no speedup.

## Candidate contract

One file `candidates/<stem>.py`, stem in lower case. Files starting with `_` or `example_` are skipped unless named.

```python
TARGET = "moe_decode"            # or "vocab_pass", "dense_decode", "dense_mlp"
NAME = "s1-stream"               # unique, kebab-case
BUILDS_ON: list[str] = []        # every published source used
CONFIGS: list[dict] = [{...}]    # at most 6; the first is the one pass 1 times; passed to run() as keywords
def prepare(view: dict): ...     # optional: MoE and dense_mlp get {"w13", "w2"}, dense_decode {"w"}, vocab {"vocab"}
def run(inputs: dict, state, **config): ...
```

**`moe_decode`** (one tensor-parallel rank's expert block for one decode step)
- Inputs:
  - `x` [M, K] bf16
  - `w13` [E, 2N, K] bf16: gate on rows [0, N), up on rows [N, 2N)
  - `w2` [E, K, N] bf16
  - `topk_weights` [M, 8] fp32: already renormalized and scaled
  - `topk_ids` [M, 8] int32: distinct within a row
- Return: `out` [M, K] bf16 = Σ_j w[m, j] · w2[e] @ (gelu_tanh(w13[e, :N] @ x[m]) * (w13[e, N:] @ x[m])),
  with e = ids[m, j]. This is the rank's partial sum before the all-reduce. The bench runs K = 2816, N = 352, E = 128.

**`vocab_pass`** (the sampler's work for one decode step)
- Inputs:
  - `logits` [M, V] fp32: processed, may hold 1e9 forced entries and `-inf`
  - `idx_mapping` [M] int32: row → request slot
  - `temperature` [R] fp32: per slot
  - `seed` [R] int64: per slot, signed
  - `pos` [M] int64
- Return a dict:
  - `sampled` [M] int64 = argmax over tokens of (logits + gumbel_noise(seed[slot], pos, token)) when
    temperature[slot] ≠ 0, else argmax(logits)
  - `logprob` [M] fp32 = fp32 log-softmax of `logits` at `sampled`
  - `rank` [M] int64 = count(logits >= logits[sampled])

**`dense_decode`** (one projection of one tensor-parallel rank in a decode step; added Dec 7 from the server profile:
the dense GEMMs are 18% of decode kernel time at roughly 40-55% of HBM)
- Inputs: `x` [M, K] bf16, `w` [N, K] bf16. `prepare` gets `{"w"}`, once per weight tensor, as each layer keeps its own.
- Return: `out` [M, N] bf16 = x @ w^T (fp32 accumulation, one bf16 store, as cuBLAS does).
- Stock is `torch.nn.functional.linear` (vLLM's UnquantizedLinearMethod, cuBLASLt's nvjet kernels).
- The bench runs every per-rank shape of a step at TP 2 and sums their graph replays, each weighted by how often a step
  runs it (`shapes.dense_shapes`). These are `qkv_sliding` N 4096 x K 2816 (25 a step), `o_sliding` 2816 x 2048 (25),
  `qk_global` 4608 x 2816 (5), `o_global` 2816 x 4096 (5), `gate_up` 2112 x 2816 (30) and `down` 2816 x 1056 (30).
  `us_by_shape` in each row gives the split. lm_head is left out: it already runs at ~83% of HBM.
- One kernel must handle every shape (dispatching on the shape inside `run` is fine). Error bands are MoE's against
  fp32 truth.
- Timing for both dense targets is cold. One graph replays the call over enough copies of the weights to fill 256 MB,
  well past the H200's L2, as the server's 30 layers do. The time per call is the primary number, and `us_graph_hot`
  keeps the single-weight replay. A hot replay keeps a 6-23 MB weight in L2 and would flatter it about 2x: the server
  profile's dense kernels take about twice the hot replay's time.

**`dense_mlp`** (the dense MLP beside the experts, one rank, one decode step)
- Inputs: `x` [M, K] bf16, `w13` [2N, K] bf16 (gate on rows [0, N), up on rows [N, 2N)), `w2` [K, N] bf16.
- Return: `out` [M, K] bf16 = w2 @ (gelu_tanh(w13[:N] @ x) * (w13[N:] @ x)), the rank's partial sum before the
  all-reduce. The bench runs K = 2816, N = 1056, weighted 30 a step.
- Stock: gate_up `F.linear`, vLLM's `gelu_tanh_and_mul` op, down `F.linear`. This is a one-expert `moe_decode` with no
  routing, so the MoE kernels' fused designs carry over.
- Both dense targets replay as CUDA graphs and are judged after an in-place weight push and refilled buffers, as
  `moe_decode` is.
