# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: @aykk
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Halo's on-policy GRPO trainers can pack a round's rows into bins of up to a token budget and run one backbone call
per bin (`packed_microbatch_tokens`), but refused Gemma 4, whose attention builds a dense mask. Gemma 4's mask keeps
every query of a flattened row inside its own document, so a family-spec flag admits it
(`halo/models/moe/family_specs.py`, `halo/trainers/grpo/rounds/`), held by a packed-row test. Rows with no loss token
leave the loss bins and stay in the scoring passes (`halo/trainers/grpo/environmental/step_batch.py`). The environment
actors start while the model loads (`halo/environments/rollouts/ray_actors.py`). `HALO_PACKED_MICROBATCH_TOKENS` gives
the budget to a config that sets none, so one command runs per row on the base commit and packed on ours.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

Nothing outside Halo. The packing is Halo's own packed micro-batches, which the base commit already runs for families
on varlen attention. This submission admits Gemma 4 to it.

## Limits

- The judged comparison is one model, one config, one node. No other family was measured with these changes.
- Generation bounds our step, so the gain moves with the rollout servers' speed.
- Rounds that can carry images are refused under packing for Gemma 4: the mask is held on text rows alone.
- The judged comparison ran in one container holding both images' files. Nothing ran through
  `docker-compose.vllm.yml`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @aykk, 2026-12-02
