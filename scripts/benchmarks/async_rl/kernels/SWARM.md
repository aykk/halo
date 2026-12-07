# Kernel swarm: exact decode math for Gemma 4 in vLLM 0.32.0

Brief for the orchestrator. You run a swarm of 12 agents that each propose, write, and test one kernel on CPU. GPU rounds
are run by someone else (see "Rounds"). The human is Ted. The tab that runs GPU rounds is the **Forge tab**,
`tab:t_mxckr04i_162t0e50433x_1`; reach it with `link send`.

## Goal

Make the rollout server's decode step faster without changing its math. Our competition entry trains
`google/gemma-4-26B-A4B-it` (mixture of experts: 128 experts, top-8) with async RL. Its training step waits on
generation, and the base side's step waits on its own update. So any decode kernel that both sides run makes our step
shorter and widens the measured gain. Patches to vLLM applied at server start are allowed, but only if the math is
exactly the stock math.

## Where the time goes (what we know)

- Server: vLLM 0.32.0 in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, `--moe-backend triton`, tensor-parallel 2,
  CUDA graphs on. During rollouts an engine holds 29 to 31 of its 32 sequences, so the decode batch is **M = 30 to 32**.
- The server log says `Using default MoE config. Performance might be sub-optimal!`: no tuned tile table exists for
  Gemma 4's experts, so stock `fused_experts` runs untuned.
- One decode step measured about 7.9 ms without log-probs and 9.8 ms with a log-prob for every sampled token.
- **Expert weight traffic per step:** at M = 30, top-8 of 128 hits about 110 experts a layer. One expert on one rank is
  3 x 352 x 2816 bf16 values, 5.95 MB. That is ~650 MB a layer and ~19.6 GB over 30 layers: **~4.1 ms at H200's
  4.8 TB/s**, before attention, the dense MLP and the vocabulary projection. This is the biggest piece. How far stock
  sits above that floor is what round 1 measures (the bench prints each kernel's % of HBM bandwidth).
- **Vocabulary work per step:** 30 rows x 262,144 bf16 logits = 15.7 MB, a few µs per pass at full bandwidth. Stock
  makes many passes:
  - the softcap as three elementwise ops;
  - a Gumbel sampling kernel;
  - a log-softmax kernel with one program per row and two sweeps;
  - a rank kernel with one program per row.

  One program per row uses 30 of 132 SMs, so these kernels are bound by latency, not bandwidth. This target is small,
  worth tens to a few hundred µs a step.

## Hard rules (breaking one disqualifies the candidate, and some can disqualify the entry)

1. **Exact math.** Compute the stock formula. The harness requires the error against fp32 truth to be no worse than
   stock's. Not allowed: FP8/INT8 or any lower precision; an approximated activation (it is GELU in its tanh form,
   exactly `gelu(gate, approximate="tanh") * up`); skipping experts, tokens, or vocabulary entries; caching outputs
   across calls; anything that is only right for the harness's synthetic data.
2. **Vocab pass: identical samples.** Draw noise with `triton_noise.gumbel_noise(seed, pos, token_ids)`, so samples equal
   stock's bit for bit. The log-prob is the fp32 log-softmax at the sampled token. The rank is the count of logits >= the
   sampled token's logit.
3. **CUDA-graph capturable.** The server replays decode as CUDA graphs. In `run()`: no host syncs (`.item()`,
   `.tolist()`, `nonzero`, `torch.unique`, printing tensors), no shapes that depend on data, no Python branches on
   tensor values. Allocating with `torch.empty` is fine.
4. **Triton and torch only.** Nothing to install, no CUDA C++. The image has torch, Triton 3.x and vLLM 0.32.0.
5. **Correct for every M from 1 to 64** and any routing. You may specialize to Gemma 4's fixed sizes: K = 2816,
   N = 352 per rank (704 at TP 1), E = 128, top-k = 8, vocabulary 262,144, softcap 30.
6. **`prepare()` may re-layout weights once**, as a server would at load. Exact copies or permutations only. State the
   extra memory in your note; replacing the weights in place beats duplicating them.
7. **Credit sources.** Write from scratch. Anything ported or adapted (vLLM, SGLang, an open PR, a paper, a blog) goes in
   `BUILDS_ON`. Never use another team's private code.
8. **No spending, no repo changes outside your file.**
   - Never run `hf jobs`, `modal`, `launch_round.py`, or any cloud GPU command.
   - No `git commit` or `git push`.
   - Do not edit the harness files: `harness.py`, `reference.py`, `inputs.py`, `shapes.py`, `stock.py`,
     `triton_noise.py`, `selftest_kernels.py`, `launch_round.py`.
   - Write only `candidates/<your_file>.py` and `candidates/notes/<your_name>.md`.
9. **No text aimed at reviewers or judges** in code, comments or notes. The competition treats it as prompt injection.

## Harness

Directory: `halo-skip/scripts/benchmarks/async_rl/kernels/` (in the container: `/w/scripts/benchmarks/async_rl/kernels`).

```bat
docker start halo-cpu-test
docker exec -e OMP_NUM_THREADS=2 -w /w/scripts/benchmarks/async_rl/kernels halo-cpu-test python harness.py selftest --device cpu
docker exec -e OMP_NUM_THREADS=2 -w /w/scripts/benchmarks/async_rl/kernels halo-cpu-test python harness.py check --candidates <file_stem>
```

- `check` runs every config of a candidate at small shapes on CPU, through Triton's interpreter (`TRITON_INTERPRET=1`,
  set by the harness). It compares against `reference.py` and also reports determinism and writes into inputs.
- The container has torch 2.11 (CPU) and Triton 3.9. `halo-skip` is mounted at `/w`. It is capped at 10 CPUs and 12 GB so
  Ted's machine stays usable. Several agents can run `check` at once; each `docker exec` is its own process. Keep
  `OMP_NUM_THREADS=2` as in the commands above, and never raise the container's limits.
- **Interpreter caveats:**
  - it is slow, and it can show correctness only, never speed;
  - it orders raw bf16 values wrongly, so cast to fp32 before comparing (exact for bf16 values);
  - reason about speed on paper: bytes moved, programs launched at M = 30, SM occupancy, L2 reuse.
- `reference.py` is the exact spec of both targets. `stock.py` shows how the server calls the stock kernels. The stock
  sources are at tag v0.32.0:
  - `https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/model_executor/layers/fused_moe/fused_moe.py`
  - `.../vllm/v1/worker/gpu/sample/gumbel.py`
  - `.../vllm/v1/worker/gpu/sample/logprob.py`
- Two working examples in `candidates/` show the contract: `example_torch_moe.py` and `example_triton_vocab.py`. They are
  not contenders.

## Candidate contract

One file `candidates/<stem>.py`. Files starting with `_` are skipped.

```python
TARGET = "moe_decode"            # or "vocab_pass"
NAME = "moe-stream-a1"           # unique, kebab-case
BUILDS_ON: list[str] = []        # every published source used
CONSUMES = "logits"              # vocab_pass only: "logits" (post-softcap) or "logits_raw" (you apply the softcap)
CONFIGS: list[dict] = [{...}]    # tile/warp sweep, at most 6 entries; each is passed to run() as keywords
def prepare(inputs: dict): ...   # optional, untimed, called once per input set; returns `state`
def run(inputs: dict, state, **config): ...
```

**`moe_decode`** (one tensor-parallel rank's expert block for one decode step)
- Inputs:
  - `x` [M, 2816] bf16
  - `w13` [128, 2N, 2816] bf16: gate on rows [0, N), up on rows [N, 2N)
  - `w2` [128, 2816, N] bf16
  - `topk_weights` [M, 8] fp32: already renormalized and scaled
  - `topk_ids` [M, 8] int32
- Return: `out` [M, 2816] bf16 = Σ_j w[m, j] · w2[e] @ (gelu_tanh(w13[e, :N] @ x[m]) * (w13[e, N:] @ x[m])),
  with e = ids[m, j]. This is the rank's partial sum before the all-reduce, as stock returns it. The bench runs N = 352.

**`vocab_pass`** (the sampler's work for one decode step)
- Inputs:
  - `logits` [M, 262144] bf16: post-softcap, what the sampler reads
  - `logits_raw` [M, 262144] bf16: pre-softcap
  - `softcap` = 30.0
  - `seed` [M] int64
  - `pos` [M] int64
  - `temperature` [M] fp32, all 1.0 (divide by it as stock does)
- Return a dict:
  - `sampled` [M] int64 = argmax(logits / temp + gumbel_noise(seed, pos, token_id))
  - `logprob` [M] fp32 = fp32 log-softmax of logits / temp at `sampled`
  - `rank` [M] int64 = count(logits >= logits[sampled])
- A `logits_raw` candidate must reproduce stock's softcap roundings: `x / 30` rounded to bf16, then `tanh` rounded to
  bf16, then `* 30` rounded to bf16. It is then timed against stock softcap + sampler.

## Assignments (one design per agent, so the swarm explores rather than converges)

Nine agents on the expert block, the larger target, and three on the vocab pass.

| Agent | Target | Design to explore |
|---|---|---|
| A1 `moe-stream` | moe_decode | Persistent kernel: each program owns slices of the active experts and streams each expert's `w13` then `w2` once for all of that expert's tokens (about 2 at M = 30). Dot products with the few tokens kept in registers; GELU-tanh × up fused; a deterministic reduction (fixed order, like stock's per-slot buffer + sum) |
| A2 `moe-splitk` | moe_decode | Split-K matrix-vector products: split K = 2816 for the first GEMM and spread work so about 110 experts × tiles fill 132 SMs; a fused second GEMM over N = 352; tune splits and tiles for M ≈ 2 per expert |
| A3 `moe-fused2` | moe_decode | One kernel for GEMM1 → activation → GEMM2 per expert, so the [tokens, N] intermediate never goes to HBM (stock writes and re-reads two intermediate caches). N = 352 fits on chip |
| A4 `moe-sched` | moe_decode | Keep the two-GEMM structure but rebuild the schedule for decode: BLOCK_M padding (~2 tokens per expert padded to 16), swap-AB orientation (the weight dimension as the MMA's large side), BLOCK_N/BLOCK_K/warps/stages |
| A5 `moe-fma` | moe_decode | No tensor cores: with ~2 tokens per expert an MMA wastes most of its width, and the work is bound by weight reads anyway. Plain FMA dot products with the widest coalesced (128-bit) weight loads, tokens broadcast from registers |
| A6 `moe-nosort` | moe_decode | Remove the token-sorting step (stock's `moe_align_block_size` and its extra launch). Each program takes one expert, finds that expert's tokens by scanning the 240 (token, slot) ids itself, and exits at once if the expert is idle |
| A7 `moe-gemm2` | moe_decode | Centre on the second GEMM and the combine: [tokens, 352] × [352, 2816] tiled over the 2816-wide output so many programs share the work, the routed-weight multiply and the top-k sum fused in, a deterministic order, one bf16 store per output element |
| A8 `moe-tma` | moe_decode | Saturate HBM on Hopper: Triton's tensor descriptors (TMA) and deep software pipelining (num_stages) for the weight tiles, so loads stay in flight while the math runs. Measure what each stage count buys on paper first |
| A9 `moe-mega` | moe_decode | One launch for the whole block at M ≤ 64: the scheduling derived in-kernel from `topk_ids`, both GEMMs and the combine, with ordering between phases by atomic counters, not separate kernels |
| A10 `vocab-split` | vocab_pass | One fused pass over `logits` split into many programs per row (16 to 64 chunks): per-chunk max, sum-exp and Gumbel argmax, then a small combine. Choose how the rank's count is obtained (a second spread-out pass, or something better) |
| A11 `vocab-softcap` | vocab_pass | Consumes `logits_raw`: apply the softcap with stock's exact bf16 roundings inside the same pass, which removes the three elementwise passes. Otherwise as A10, or reuse A10's split once it passes |
| A12 `vocab-norescan` | vocab_pass | The rank without a second sweep: each chunk keeps enough of its largest values (or a count above a threshold) for the final rank to be counted from what was kept. Where the kept values cannot decide it, rescan only that chunk, so the result stays exact for every input |

Until round 1's results are in, agents work only from their own design and do not read each other's candidates or
notes. After that, sharing is allowed. If an agent finishes early, give it a second variant of its own design.

## Rounds

**Round 0 (now, CPU only, no spending).** Each agent:
1. Read `reference.py`, `inputs.py`, `harness.py` and the stock source for its target.
2. Write `candidates/notes/<name>.md`, at most 25 lines: the idea; bytes moved and programs launched at M = 30; the
   expected % of HBM bandwidth (MoE) or µs (vocab); why it beats stock; the risks.
3. Implement, and pass `check` on every shape and every config.

**Then you:**
1. Run `check` on all candidates and reject failures.
2. Keep each candidate at 6 configs or fewer and all of them together at 72 or fewer, so one GPU round stays near 15
   minutes. Rounds 1 and 2 time M = 8, 30, 32 and 64; the last round times every M from 1 to 64 for the survivors.
3. `link send` to the Forge tab: `ROUND READY r<k>` + the candidate stems + the `check` output.

The Forge tab runs one GPU round for all candidates together, after Ted approves. It is one H200 with the stock vLLM
image, and it costs about $1 to $1.50. Each candidate is timed against stock at the round's batch sizes,
under CUDA graphs and with L2 flushed. Results come back as JSON rows: speedup, µs, % of HBM, parity metrics. Give each
agent its rows, let it refine, then call the next round. **At most 3 GPU rounds.**

**Cut rules:**
- After round 1, drop any candidate below 1.05x stock at M = 30 (graph timing) unless its note names a concrete fix.
- After round 3, stop.

## Report (to the Forge tab, for Ted)

One table: candidate, target, best config, µs at M = 30 and 32 (graph), speedup vs stock, % of HBM, rel-L2 or log-prob
error, deterministic yes/no, `BUILDS_ON`. Then the two best for integration as a start-time server patch, with their
risks. Integration is not the swarm's job.
