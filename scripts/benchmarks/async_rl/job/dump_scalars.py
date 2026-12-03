"""print a finished run's logged scalars and per-episode records to stdout, so the job log carries the result."""
import json
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
from tensorboard.util.tensor_util import make_ndarray


def dump_scalars(output_dir: Path) -> None:
    steps: dict[int, dict[str, float]] = {}
    wall: dict[int, float] = {}
    for path in sorted(output_dir.glob("**/events.out.tfevents.*")):
        for event in EventFileLoader(str(path)).Load():
            if not event.HasField("summary"):
                continue
            for value in event.summary.value:
                if value.metadata.plugin_data.plugin_name != "scalars":
                    continue
                steps.setdefault(event.step, {})[value.tag] = float(make_ndarray(value.tensor).item())
                # first write of a step, the clock halo's own scorer uses
                wall[event.step] = min(wall.get(event.step, event.wall_time), event.wall_time)
    for step in sorted(steps):
        print("BASELINE_STEP " + json.dumps({"step": step, "wall_time": wall[step], **steps[step]}))


def dump_completions(output_dir: Path) -> None:
    import pandas as pd

    for path in sorted(output_dir.glob("completions/*.parquet")):
        frame = pd.read_parquet(path)
        print("BASELINE_COMPLETIONS_COLUMNS " + json.dumps({"file": path.name, "columns": list(frame.columns)}))
        # text columns would flood the log; numbers are enough to size each episode
        numeric = frame.select_dtypes(include=["number", "bool"])
        for row in numeric.to_dict(orient="records"):
            print("BASELINE_EPISODE " + json.dumps({"file": path.name, **row}, default=float))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    dump_scalars(out)
    try:
        dump_completions(out)
    except Exception as error:  # the scalars are the result; the episode records are extra
        print(f"BASELINE completions not dumped: {error!r}")
