"""per-launch table of one a/a comparison, from the AA_STEP lines of its trainer job log.

usage: python aa_table.py <trainer.log>
"""
import json
import statistics
import sys
from collections import defaultdict

UPDATE = ["build", "no_grad", "loss_forward", "micro_step", "post_backward_finish", "reduce", "optimizer"]


def main(path: str) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    launches = defaultdict(list)
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("AA_STEP "):
                _, tag, payload = line.split(" ", 2)
                launches[tag].append(json.loads(payload))
    get = lambda s, key: s.get(f"train/{key}", float("nan"))
    print("launch   samples/s  step_mean  step_min  step_max  wait   update  sync  gen_tok  turns  reward  hit")
    for tag in sorted(launches, key=lambda t: int(t.split("-")[0])):
        steps = sorted(launches[tag], key=lambda s: s["step"])
        walls = [b["wall_time"] - a["wall_time"] for a, b in zip(steps, steps[1:])]
        # steps 3 on, as the kit's scorer measures: walls[i] closes step i + 2
        window = walls[1:]
        measured = [s for s in steps if s["step"] >= 3]
        mean = lambda key: statistics.fmean(get(s, key) for s in measured)
        update = statistics.fmean(sum(get(s, f"phase_time/{p}_s") for p in UPDATE) for s in measured)
        print(
            f"{tag:<8} {48 * len(window) / sum(window):9.3f} {statistics.fmean(window):10.1f} {min(window):9.1f} "
            f"{max(window):9.1f} {mean('phase_time/rollout_s'):5.1f} {update:8.1f} {mean('phase_time/sync_s'):5.1f} "
            f"{mean('episode/generation_tokens'):8.0f} {mean('episode/turns'):6.2f} {mean('reward'):7.3f} "
            f"{mean('async/prefetch_hit_rate'):4.2f}"
        )
    print("\nstep times per launch (s), steps 2 to last:")
    for tag in sorted(launches, key=lambda t: int(t.split("-")[0])):
        steps = sorted(launches[tag], key=lambda s: s["step"])
        walls = [b["wall_time"] - a["wall_time"] for a, b in zip(steps, steps[1:])]
        print(f"{tag:<8} " + " ".join(f"{w:5.1f}" for w in walls))


if __name__ == "__main__":
    main(sys.argv[1])
