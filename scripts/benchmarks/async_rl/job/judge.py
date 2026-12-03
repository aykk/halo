"""judge one comparison with the base checkout's own kit. run from the base tree's root.

usage: python judge.py <results dir>   (files named <n>-base.json and <n>-head.json, one per launch)
"""

import json
import sys
from pathlib import Path

from scripts.benchmarks.reference import judging

CHECKS = ["workload", "reward", "logprob_gap", "generation_length"]


def load(path: Path) -> dict:
    # compare.py adds this key when it reads a launch's result
    return json.loads(path.read_text()) | {"result_file": path.name}


def main(directory: str) -> None:
    files = sorted(Path(directory).glob("*.json"), key=lambda path: int(path.name.split("-")[0]))
    base = [load(path) for path in files if path.stem.endswith("-base")]
    head = [load(path) for path in files if path.stem.endswith("-head")]
    verdict = judging.judge_rl_point(base, head, "samples", CHECKS)
    print("AA_VERDICT " + json.dumps(verdict))
    print(f"base repeats {verdict['base_repeats']}")
    print(f"head repeats {verdict['head_repeats']}")
    margin, speedup = verdict["noise_margin"], verdict["speedup"]
    print(f"noise margin {margin:.3f}  within noise {verdict['within_noise']}  speedup {speedup:.3f}")
    for name, check in verdict["checks"].items():
        print(f"check {name}: {'pass' if check['pass'] else 'FAIL'}")


if __name__ == "__main__":
    main(sys.argv[1])
