"""per-launch tables of one comparison, from the AA_STEP lines of its trainer job log.

usage: python aa_table.py <trainer.log> [samples per step, default 48] [first measured step, default 3]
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


def print_table(headers: list[str], rows: list[list[str]]) -> None:
    """every column as wide as its widest cell: the first left-aligned, the others right-aligned."""
    widths = [max(len(row[at]) for row in [headers, *rows]) for at in range(len(headers))]
    for row in [headers, *rows]:
        cells = [
            row[0].ljust(widths[0]),
            *(cell.rjust(width) for cell, width in zip(row[1:], widths[1:], strict=True)),
        ]
        print("  ".join(cells).rstrip())


def main(path: str, samples_per_step: int = 48, from_step: int = 3) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    found = defaultdict(list)
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("AA_STEP "):
                _, tag, payload = line.split(" ", 2)
                found[tag].append(json.loads(payload))
    launches = {
        tag: sorted(found[tag], key=lambda step: step["step"])
        for tag in sorted(found, key=lambda tag: int(tag.split("-")[0]))
    }
    rows = []
    for tag, steps in launches.items():
        # the scorer's window: the wall at index i closes step i + 2
        window = step_walls(steps)[from_step - 2 :]
        measured = [step for step in steps if step["step"] >= from_step]
        update = statistics.fmean(sum(scalar(step, f"phase_time/{phase}_s") for phase in UPDATE) for step in measured)
        rows.append(
            [
                tag,
                f"{samples_per_step * len(window) / sum(window):.3f}",
                f"{statistics.fmean(window):.1f}",
                f"{min(window):.1f}",
                f"{max(window):.1f}",
                f"{mean_scalar(measured, 'phase_time/rollout_s'):.1f}",
                f"{update:.1f}",
                f"{mean_scalar(measured, 'phase_time/sync_s'):.1f}",
                f"{mean_scalar(measured, 'episode/generation_tokens'):.0f}",
                f"{mean_scalar(measured, 'episode/turns'):.2f}",
                f"{mean_scalar(measured, 'reward'):.3f}",
                f"{mean_scalar(measured, 'async/prefetch_hit_rate'):.2f}",
            ]
        )
    headers = ["launch", "samples/s", "step_mean", "step_min", "step_max", "wait", "update", "sync", "gen_tok"]
    print_table([*headers, "turns", "reward", "hit"], rows)

    print("\nstep times per launch (s), steps 2 to last:")
    most = max(len(steps) for steps in launches.values())
    rows = [
        [tag, *(f"{wall:.1f}" for wall in step_walls(steps)), *[""] * (most - len(steps))]
        for tag, steps in launches.items()
    ]
    print_table(["launch", *(f"step {number}" for number in range(2, most + 1))], rows)

    print(f"\nupdate by phase (s), mean of steps {from_step} to last:")
    rows = []
    for tag, steps in launches.items():
        measured = [step for step in steps if step["step"] >= from_step]
        rows.append(
            [
                tag,
                *(f"{mean_scalar(measured, f'phase_time/{phase}_s'):.2f}" for phase in UPDATE),
                f"{mean_scalar(measured, 'sampling/logratio_mean'):.5f}",
                f"{mean_scalar(measured, 'grad_norm'):.3f}",
            ]
        )
    print_table(["launch", *UPDATE, "logratio", "grad_norm"], rows)


if __name__ == "__main__":
    main(sys.argv[1], *(int(arg) for arg in sys.argv[2:4]))
