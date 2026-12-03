"""per-launch table of one a/a comparison, from the AA_STEP lines of its trainer job log.

usage: python aa_table.py <trainer.log> [samples per step, default 48]
"""

import json
import statistics
import sys
from collections import defaultdict
from itertools import pairwise

UPDATE = ["build", "no_grad", "loss_forward", "micro_step", "post_backward_finish", "reduce", "optimizer"]


def scalar(step: dict, key: str) -> float:
    return step.get(f"train/{key}", float("nan"))


def mean_scalar(steps: list[dict], key: str) -> float:
    return statistics.fmean(scalar(step, key) for step in steps)


def step_walls(steps: list[dict]) -> list[float]:
    return [after["wall_time"] - before["wall_time"] for before, after in pairwise(steps)]


def main(path: str, samples_per_step: int = 48) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    launches = defaultdict(list)
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("AA_STEP "):
                _, tag, payload = line.split(" ", 2)
                launches[tag].append(json.loads(payload))
    print("launch   samples/s  step_mean  step_min  step_max  wait   update  sync  gen_tok  turns  reward  hit")
    for tag in sorted(launches, key=lambda t: int(t.split("-")[0])):
        steps = sorted(launches[tag], key=lambda s: s["step"])
        # steps 3 on, as the kit's scorer measures: the wall at index i closes step i + 2
        window = step_walls(steps)[1:]
        measured = [s for s in steps if s["step"] >= 3]
        update = statistics.fmean(sum(scalar(s, f"phase_time/{p}_s") for p in UPDATE) for s in measured)
        columns = [
            f"{samples_per_step * len(window) / sum(window):9.3f}",
            f"{statistics.fmean(window):10.1f}",
            f"{min(window):9.1f}",
            f"{max(window):9.1f}",
            f"{mean_scalar(measured, 'phase_time/rollout_s'):5.1f}",
            f"{update:8.1f}",
            f"{mean_scalar(measured, 'phase_time/sync_s'):5.1f}",
            f"{mean_scalar(measured, 'episode/generation_tokens'):8.0f}",
            f"{mean_scalar(measured, 'episode/turns'):6.2f}",
            f"{mean_scalar(measured, 'reward'):7.3f}",
            f"{mean_scalar(measured, 'async/prefetch_hit_rate'):4.2f}",
        ]
        print(f"{tag:<8} " + " ".join(columns))
    print("\nstep times per launch (s), steps 2 to last:")
    for tag in sorted(launches, key=lambda t: int(t.split("-")[0])):
        steps = sorted(launches[tag], key=lambda s: s["step"])
        print(f"{tag:<8} " + " ".join(f"{w:5.1f}" for w in step_walls(steps)))
    print("\nupdate by phase (s), mean of steps 3 to last:")
    print("launch   " + " ".join(f"{phase:>12}" for phase in UPDATE) + "  logratio  grad_norm")
    for tag in sorted(launches, key=lambda t: int(t.split("-")[0])):
        measured = [s for s in launches[tag] if s["step"] >= 3]
        parts = " ".join(f"{mean_scalar(measured, f'phase_time/{phase}_s'):12.2f}" for phase in UPDATE)
        gap = mean_scalar(measured, "sampling/logratio_mean")
        print(f"{tag:<8} {parts}  {gap:8.5f}  {mean_scalar(measured, 'grad_norm'):9.3f}")


if __name__ == "__main__":
    main(sys.argv[1], *(int(arg) for arg in sys.argv[2:3]))
