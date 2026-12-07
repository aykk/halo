"""predicted h200 times and speedups from single-h100 rounds of the kernel swarm, and the fit that calibrates them.
H100_CALIBRATION.md is the plan that runs it.

the h100 sxm and the h200 are one gh100 die (132 sms, 50 mb of l2, the same sm clock) on different memory: hbm3 at
3.35 tb/s against hbm3e at 4.8 tb/s. a kernel's time is modelled as a fixed part both gpus share (launches, ramps,
latency, compute) plus a bandwidth part that scales with each gpu's measured read ceiling (harness.py roofline):

    h200 us = fixed + (h100 us - fixed) x (h100 ceiling / h200 ceiling) x (h200 bytes / h100 bytes)

the last factor only corrects for another routing (another seed) behind the two rows; it is 1 at equal bytes. the fixed
part is the intercept of a line through (bytes, us) over the kernel's own h100 m sweep where the bytes move with m
(moe_decode's hit experts, vocab_pass's rows). where they barely move (dense_decode and dense_mlp read their whole
weights at every m) it is the family's fixed share of the h100 time, fitted on the reference kernels timed on both
gpus. fit sets this model beside two simpler ones: the vendor ratio (h100 us x 3.35 / 4.8, which leaves every speedup
as it was on the h100) and speedup transfer (an h100 speedup is the h200 speedup).

bytes per row: since 11959ce5 pct_hbm divides by the peak of the gpu the round ran on (shapes.hbm_bytes_per_s, 3.35e12
on an h100 sxm), and before it every round divided by the h200's 4.8e12, so no row's bytes are read back through one
constant. dense and vocab rows take harness.moved_bytes' formula at the shapes the bench times (exact, the same on any
gpu), and their pct_hbm must agree with it at the file's peak. moe rows' bytes follow the experts the routing hit, which
only stock rows record (experts_hit), so they are recovered from pct_hbm at the file's peak and must come out as a whole
number of experts, which a wrong peak fails. a file's peak comes from --h100-peak or --h200-peak, else manifest.json
beside it (local_round.py writes one), else the harness's "pct_hbm against" line in round.log beside it; h200 files
fall back to 4.8e12, the figure every h200 round has divided by. the h100's read ceiling comes from roofline rows
(--h100-roofline, or the roofline.json local_round.py writes beside round.json), never from the vendor figure; the
h200's from --h200-roofline, else the round-0 job's measured ceiling at m 30 and 32. --h100-ceiling and --h200-ceiling
(bytes/s) override both, for checks such as one file on both sides.

usage, from this directory:
  python calibrate_h100.py fit --h100 R.json[,R2.json] --h200 S.json[,S2.json] [--h100-roofline F.json]
      [--h200-roofline F.json] [--h100-peak B] [--h200-peak B] [--h100-ceiling B] [--h200-ceiling B]
      [--out fit.json] [--report fit.md]
  python calibrate_h100.py predict --h100 R.json[,R2.json] --fit fit.json [--h100-roofline F.json] [--h100-peak B]
      [--out predicted.json] [--report predicted.md]
  python calibrate_h100.py selftest
"""

import argparse
import hashlib
import json
import math
import re
import statistics
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from shapes import (
    EXPERTS,
    H200_HBM_BYTES_PER_S,
    HIDDEN,
    MOE_INTERMEDIATE,
    PRIMARY_M,
    SWEEP_M,
    TP,
    VOCAB,
    dense_mlp_shape,
    dense_shapes,
    hbm_bytes_per_s,
)

HERE = Path(__file__).resolve().parent
H200_RUN = HERE / "candidates" / "runs" / "20261206-224230"
STOCK = ("stock-default", "stock-tuned")
# one hit expert on one tp rank: w13 [2n, k] and w2 [k, n] in bf16, 5,947,392 bytes
EXPERT_BYTES = 3 * (MOE_INTERMEDIATE // TP) * HIDDEN * 2
# the h200's measured read ceiling, 91.1% and 91.7% of 4.8e12 at m = 30 and 32: the roofline rows of the round-0 job's
# log (candidates/runs/20261206-224230/known.md:38); --h200-roofline replaces it with rows
H200_RECORDED_CEILING = {30: 0.911 * H200_HBM_BYTES_PER_S, 32: 0.917 * H200_HBM_BYTES_PER_S}
H200_RECORDED_SOURCE = "the round-0 h200 job's roofline at m 30 and 32 (candidates/runs/20261206-224230/known.md:38)"
SPEC_RATIO = hbm_bytes_per_s("NVIDIA H100 80GB HBM3") / hbm_bytes_per_s("NVIDIA H200")
# a line through the m sweep needs this many batch sizes and this spread of bytes (max / min) to name a fixed part
SWEEP_MIN_POINTS, SWEEP_MIN_SPAN = 3, 1.25
# predict's error band: a family's worst calibrated error, at least MIN_BAND; UNCALIBRATED_BAND where none was fitted
MIN_BAND, UNCALIBRATED_BAND = 0.01, 0.05
# SWARM.md's gate 4: the cut is max(1.05, 1 + 2 x stock_spread) at m = 30 and 32, and no m below 0.95x
CUT_FLOOR, SLOWEST = 1.05, 0.95
# acceptance, fixed before the h100 rounds run (H100_CALIBRATION.md, step 3): on the model's speedups at m = 30 and 32
ACCEPT = {"speedup_max_err": 0.03, "speedup_mape": 0.015, "spearman": 0.8, "spearman_min_kernels": 4}
PEAK_LINE = re.compile(r"pct_hbm against ([0-9.eE+-]+) bytes/s \((.*)\)")


@dataclass
class Obs:
    """one bench row: its file, primary time, bytes moved and recorded speedup."""

    file: str
    us: float
    bytes: float | None
    speedup: float | None


@dataclass
class Side:
    """every usable row of one gpu's round files, keyed (target, kernel, config json, m)."""

    name: str
    obs: dict[tuple, list[Obs]] = field(default_factory=dict)
    # (file, target, m) -> {stock kind: (us, stock_spread)}
    stock: dict[tuple, dict[str, tuple[float, float]]] = field(default_factory=dict)
    ceiling: float = 0.0
    ceiling_source: str = ""
    ceiling_by_m: dict[int, float] = field(default_factory=dict)
    files: list[dict] = field(default_factory=list)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paths_of(text: str) -> list[Path]:
    paths = list(dict.fromkeys(Path(p) for p in text.split(",") if p))
    for path in paths:
        if not path.is_file():
            raise SystemExit(f"refused: no file {path}")
    return paths


def rows_of(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise SystemExit(f"refused: {path} is not a list of rows")
    return [row for row in rows if isinstance(row, dict)]


def shape_bytes(target: str, m: int) -> int | None:
    """harness.moved_bytes at the shapes a bench row of this target and m times, summed over its groups as the bench
    sums them; None for moe_decode, whose bytes follow the experts the routing hit."""
    if target == "dense_decode":
        return sum((s.n * s.k + s.m * s.k + s.m * s.n) * 2 * s.count for s in dense_shapes(m, TP))
    if target == "dense_mlp":
        s = dense_mlp_shape(m, TP)
        return (3 * s.n * s.k + 2 * s.m * s.k) * 2 * s.count
    if target == "vocab_pass":
        return m * VOCAB * 4
    return None


def moe_bytes(experts: int, m: int) -> int:
    return experts * EXPERT_BYTES + 2 * m * HIDDEN * 2


def row_bytes(row: dict, peak: float, where: str) -> float | None:
    """the bytes a row moved, checked against its pct_hbm at the peak its file was divided by."""
    timed = row["runs"][0] if row.get("runs") else row
    target, m = row["target"], int(row["m"])
    pct, us = timed.get("pct_hbm"), timed.get("us_primary")
    measured = pct / 100 * peak * us * 1e-6 if pct and us else None
    label = f"{where}: {row.get('candidate')} {target} m={m}"
    if target != "moe_decode":
        expected = shape_bytes(target, m)
        if expected is None:
            return None
        if measured is not None and abs(measured / expected - 1) > 1e-4:
            raise SystemExit(
                f"refused: {label}: pct_hbm at {peak:.4g} bytes/s gives {measured:.6g} bytes, the shapes {expected}; "
                "the file was divided by another peak"
            )
        return expected
    if timed.get("experts_hit"):
        exact = moe_bytes(int(timed["experts_hit"]), m)
        if measured is not None and abs(measured / exact - 1) > 1e-4:
            raise SystemExit(
                f"refused: {label}: pct_hbm at {peak:.4g} bytes/s disagrees with its experts_hit; the file was divided "
                "by another peak"
            )
        return exact
    if measured is None:
        return None
    experts = (measured - 2 * m * HIDDEN * 2) / EXPERT_BYTES
    if abs(experts - round(experts)) > 0.02 or not 1 <= round(experts) <= EXPERTS:
        raise SystemExit(
            f"refused: {label}: pct_hbm at {peak:.4g} bytes/s gives {experts:.3f} experts, not a whole number; "
            "the file was divided by another peak"
        )
    return moe_bytes(round(experts), m)


def file_peak(path: Path, override: float | None, fallback: float | None) -> tuple[float, str]:
    """the bytes per second this file's pct_hbm was divided by, and where that figure came from."""
    if override:
        return override, "flag"
    manifest = path.parent / "manifest.json"
    if manifest.exists():
        recorded = json.loads(manifest.read_text(encoding="utf-8")).get("peak_hbm_bytes_per_s")
        if recorded:
            return float(recorded), str(manifest)
    log = path.parent / "round.log"
    if log.exists():
        found = PEAK_LINE.findall(log.read_text(encoding="utf-8", errors="replace"))
        values = {float(value) for value, _ in found}
        if len(values) > 1:
            raise SystemExit(f"refused: {log} names several peaks: {sorted(values)}")
        if values:
            return values.pop(), f"{log} ({found[0][1]})"
    if fallback:
        return fallback, "the h200's 4.8e12 (every round before 11959ce5, and an h200 round after it)"
    raise SystemExit(f"refused: no peak for {path}: no manifest.json or round.log beside it; pass --h100-peak")


def row_key(row: dict) -> tuple | None:
    """(target, kernel, config json, m) of a timed row; None for failures, controls, examples and probes."""
    if not row.get("pass") or row.get("control") or not row.get("us_primary") or "target" not in row:
        return None
    name = str(row.get("candidate", ""))
    if name in STOCK:
        return (row["target"], name, "", int(row["m"]))
    stem = str(row.get("stem") or name)
    if name in ("roofline", "tune-stock") or stem.startswith(("example_", "_")) or "m" not in row:
        return None
    return (row["target"], stem, json.dumps(row.get("config", {}), sort_keys=True), int(row["m"]))


def read_side(
    name: str,
    paths: list[Path],
    *,
    peak: float | None,
    peak_fallback: float | None,
    roofline: list[Path],
    ceiling: float | None,
    fallback: tuple[dict[int, float], str] | None,
) -> Side:
    side, roof_files = Side(name), dict.fromkeys(roofline)
    for path in paths:
        rows = rows_of(path)
        file_peak_value, source = file_peak(path, peak, peak_fallback)
        side.files.append({"path": str(path), "sha256": sha256(path), "peak_hbm_bytes_per_s": file_peak_value,
                           "peak_source": source})  # fmt: skip
        roof_files[path] = None
        if (path.parent / "roofline.json").exists():
            roof_files[path.parent / "roofline.json"] = None
        for row in rows:
            key = row_key(row)
            if key is None:
                continue
            us = float(row["us_primary"])
            side.obs.setdefault(key, []).append(
                Obs(str(path), us, row_bytes(row, file_peak_value, path.name), row.get("speedup"))
            )
            if key[1] in STOCK:
                slot = side.stock.setdefault((str(path), key[0], key[3]), {})
                slot[key[1]] = (us, float(row.get("stock_spread") or 0.0))
    rates: dict[int, list[float]] = {}
    for path in roof_files:
        for row in rows_of(path):
            if row.get("candidate") == "roofline" and row.get("pass") and row.get("bytes") and row.get("us_graph"):
                rates.setdefault(int(row["m"]), []).append(row["bytes"] / (row["us_graph"] * 1e-6))
    side.ceiling_by_m = {m: statistics.median(values) for m, values in sorted(rates.items())}
    side.ceiling_source = f"roofline rows at m {sorted(side.ceiling_by_m)}"
    if not side.ceiling_by_m and fallback:
        side.ceiling_by_m, side.ceiling_source = dict(fallback[0]), fallback[1]
    if ceiling:
        side.ceiling, side.ceiling_source = ceiling, "flag"
    elif side.ceiling_by_m:
        primary = [v for m, v in side.ceiling_by_m.items() if m in PRIMARY_M] or list(side.ceiling_by_m.values())
        side.ceiling = statistics.median(primary)
    else:
        raise SystemExit(
            f"refused: no roofline rows on the {name} side: its read ceiling is measured on that gpu (local_round.py "
            "--roofline or --round0 writes roofline.json beside round.json); the vendor figure is not used"
        )
    return side


def median_us(side: Side, key: tuple) -> float:
    return statistics.median(o.us for o in side.obs[key])


def median_bytes(side: Side, key: tuple) -> float | None:
    values = [o.bytes for o in side.obs[key] if o.bytes]
    return statistics.median(values) if values else None


def beta(h100: Side, h200: Side, key: tuple) -> float:
    """h200 bytes over h100 bytes for one key: 1 unless the two rows' routings differ."""
    low, high = median_bytes(h100, key), median_bytes(h200, key)
    return high / low if low and high else 1.0


def sweep_fixed(points: dict[int, tuple[float, float]]) -> float | None:
    """the intercept of a least-squares line through (bytes, us) over the m sweep, or None where it names nothing."""
    if len(points) < SWEEP_MIN_POINTS:
        return None
    xs, ys = zip(*points.values(), strict=True)
    if max(xs) < SWEEP_MIN_SPAN * min(xs):
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum((x - mx) ** 2 for x in xs)
    fixed = my - slope * mx
    if slope <= 0 or fixed >= min(ys):
        return None
    return max(fixed, 0.0)


def sweep_fits(side: Side) -> dict[tuple, float | None]:
    points: dict[tuple, dict[int, tuple[float, float]]] = {}
    for key in side.obs:
        moved = median_bytes(side, key)
        if moved:
            points.setdefault(key[:3], {})[key[3]] = (moved, median_us(side, key))
    return {kernel: sweep_fixed(p) for kernel, p in points.items()}


def joint_fixed(pairs: list[tuple[float, float, float]], ratio: float) -> float | None:
    """the fixed part that fits h200 = fixed + (h100 - fixed) x ratio x beta best over (h100 us, h200 us, beta)."""
    num = den = 0.0
    for t100, t200, b in pairs:
        weight = 1 - ratio * b
        num += weight * (t200 - ratio * b * t100)
        den += weight * weight
    return num / den if den > 1e-9 else None


def predict_us(t100: float, fixed: float, ratio: float, b: float = 1.0) -> float:
    return fixed + (t100 - fixed) * ratio * b


def score(pairs: list[tuple[float, float]]) -> dict:
    """mean and worst relative error of (predicted, actual) pairs."""
    errors = [p / a - 1 for p, a in pairs if a and p is not None]
    if not errors:
        return {"n": 0, "mape": None, "max": None, "bias": None}
    worst = max(errors, key=abs)
    return {"n": len(errors), "mape": statistics.fmean(abs(e) for e in errors), "max": abs(worst), "worst": worst,
            "bias": statistics.fmean(errors)}  # fmt: skip


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            result[order[k]] = (i + j) / 2
        i = j + 1
    return result


def spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.fmean(ra), statistics.fmean(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    var = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return cov / var if var else None


def kernel_id(kernel: tuple) -> str:
    return "|".join(kernel)


def stock_table(side: Side) -> dict[str, dict]:
    """per target and m: the largest spread of a file's best stock row, and tuned over default stock's time."""
    table: dict[str, dict] = {}
    for (_, target, m), kinds in side.stock.items():
        entry = table.setdefault(f"{target}|{m}", {"spreads": [], "tuned_over_default": []})
        entry["spreads"].append(kinds[min(kinds, key=lambda kind: kinds[kind][0])][1])
        if len(kinds) == 2:
            entry["tuned_over_default"].append(kinds["stock-tuned"][0] / kinds["stock-default"][0])
    return {
        key: {"h200_spread": max(e["spreads"]),
              "h200_tuned_over_default": statistics.median(e["tuned_over_default"]) if e["tuned_over_default"] else None}
        for key, e in table.items()
    }  # fmt: skip


def best_stock_us(side: Side, file: str, target: str, m: int, predict) -> tuple[float, str, float] | None:
    """the best predicted stock row of one file at (target, m): (us, kind, the h100 row's spread)."""
    kinds = side.stock.get((file, target, m))
    if not kinds:
        return None
    predicted = {kind: predict((target, kind, "", m), us) for kind, (us, _) in kinds.items()}
    kind = min(predicted, key=predicted.get)
    return predicted[kind], kind, kinds[kind][1]


def fit(h100: Side, h200: Side) -> tuple[dict, list[dict]]:
    """every matched (kernel, m) row under the three predictors, and the parameters predict needs."""
    ratio = h100.ceiling / h200.ceiling
    sweep = sweep_fits(h100)
    matched = sorted(key for key in h100.obs if key in h200.obs)
    by_kernel: dict[tuple, list[tuple]] = {}
    for key in matched:
        by_kernel.setdefault(key[:3], []).append(key)
    joint, phi = {}, {}
    for kernel, keys in by_kernel.items():
        pairs = [(median_us(h100, key), median_us(h200, key), beta(h100, h200, key)) for key in keys]
        joint[kernel] = joint_fixed(pairs, ratio)
        if joint[kernel] is not None:
            low = min(p[0] for p in pairs)
            phi[kernel] = min(max(joint[kernel], 0.0), low) / statistics.fmean(p[0] for p in pairs)

    def fixed_for(kernel: tuple, t100: float) -> tuple[float, str]:
        """the kernel's own sweep, else the median fixed share of the other kernels of its family (leave one out)."""
        if sweep.get(kernel) is not None:
            return min(sweep[kernel], t100), "sweep"
        others = [v for k, v in phi.items() if k[0] == kernel[0] and k != kernel]
        if others:
            return statistics.median(others) * t100, "family"
        return 0.0, "none"

    def model(key: tuple, t100: float) -> float:
        return predict_us(t100, fixed_for(key[:3], t100)[0], ratio, beta(h100, h200, key) if key in h200.obs else 1.0)

    stock = stock_table(h200)
    rows = []
    for key in matched:
        target, name, config, m = key
        t100, t200, b = median_us(h100, key), median_us(h200, key), beta(h100, h200, key)
        fixed, source = fixed_for(key[:3], t100)
        row = {"target": target, "kernel": name, "config": config, "m": m, "h100_us": t100, "h200_us": t200,
               "beta": b, "fixed_us": fixed, "fixed_source": source, "fixed_us_joint": joint.get(key[:3]),
               "model_us": predict_us(t100, fixed, ratio, b), "ceiling_us": t100 * ratio * b,
               "spec_us": t100 * SPEC_RATIO * b}  # fmt: skip
        if name not in STOCK:
            actual = []
            for o in h200.obs[key]:
                best = best_stock_us(h200, o.file, target, m, lambda _key, us: us)
                actual.append(o.speedup or (best[0] / o.us if best else None))
            predicted = []
            for o in h100.obs[key]:
                best = best_stock_us(h100, o.file, target, m, model)
                predicted.append(best[0] / model(key, o.us) if best else None)
            transfer = [o.speedup for o in h100.obs[key] if o.speedup]
            row |= {
                "h200_speedup": statistics.median(v for v in actual if v) if any(actual) else None,
                "model_speedup": statistics.median(v for v in predicted if v) if any(predicted) else None,
                "transfer_speedup": statistics.median(transfer) if transfer else None,
                "cut": max(CUT_FLOOR, 1 + 2 * stock.get(f"{target}|{m}", {}).get("h200_spread", 0.0)),
            }
        rows.append(row)
    families = {}
    for target in sorted({row["target"] for row in rows}):
        families[target] = family_summary(target, [row for row in rows if row["target"] == target], phi)
    kernels = {}
    for kernel in sorted(set(sweep) | set(joint)):
        kernels[kernel_id(kernel)] = {"fixed_us_sweep": sweep.get(kernel), "fixed_us_joint": joint.get(kernel),
                                      "phi": phi.get(kernel)}  # fmt: skip
    unmatched = sorted({kernel_id(key[:3]) for key in h100.obs} - {kernel_id(key[:3]) for key in matched})
    fitted = {
        "ceilings": {"h100": h100.ceiling, "h200": h200.ceiling, "ratio": ratio, "h100_source": h100.ceiling_source,
                     "h200_source": h200.ceiling_source, "h100_by_m": h100.ceiling_by_m,
                     "h200_by_m": h200.ceiling_by_m},
        "spec_ratio": SPEC_RATIO,
        "accept": ACCEPT,
        "families": families,
        "kernels": kernels,
        "stock": stock,
        "unmatched_h100_kernels": unmatched,
        "inputs": {"h100": h100.files, "h200": h200.files},
    }  # fmt: skip
    return fitted, rows


def verdicts(rows: list[dict], key: str) -> dict[tuple, bool]:
    """per candidate kernel with both primary m: does its speedup under `key` pass gate 4 (cut at m 30 and 32, no m
    below 0.95x)?"""
    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        if row.get(key) is not None:
            grouped.setdefault((row["kernel"], row["config"]), []).append(row)
    result = {}
    for kernel, mine in grouped.items():
        primary = [row for row in mine if row["m"] in PRIMARY_M]
        if {row["m"] for row in primary} == set(PRIMARY_M):
            cleared = all(row[key] >= row["cut"] for row in primary)
            result[kernel] = cleared and all(row[key] >= SLOWEST for row in mine)
    return result


def family_summary(target: str, rows: list[dict], phi: dict) -> dict:
    primary = [row for row in rows if row["m"] in PRIMARY_M]
    candidates = [row for row in primary if row.get("h200_speedup")]
    metrics = {}
    for p in ("model", "ceiling", "spec"):
        metrics[f"us_{p}"] = score([(row[f"{p}_us"], row["h200_us"]) for row in rows])
    for p in ("model", "transfer"):
        metrics[f"speedup_{p}"] = score([(row.get(f"{p}_speedup"), row["h200_speedup"]) for row in candidates])
        means: dict[tuple, dict[str, list[float]]] = {}
        for row in candidates:
            if row.get(f"{p}_speedup"):
                entry = means.setdefault((row["kernel"], row["config"]), {"p": [], "a": []})
                entry["p"].append(row[f"{p}_speedup"])
                entry["a"].append(row["h200_speedup"])
        pairs = [(statistics.fmean(e["p"]), statistics.fmean(e["a"])) for e in means.values() if len(e["p"]) == 2]
        metrics[f"spearman_{p}"] = spearman([x for x, _ in pairs], [y for _, y in pairs])
        metrics[f"ranked_kernels_{p}"] = len(pairs)
    actual, predicted = verdicts(rows, "h200_speedup"), verdicts(rows, "model_speedup")
    false = sorted(f"{k[0]} {k[1]}" for k in predicted if predicted[k] and not actual.get(k, False))
    missed = sorted(f"{k[0]} {k[1]}" for k in actual if actual[k] and not predicted.get(k, False))
    reasons, speed = [], metrics["speedup_model"]
    if not speed["n"]:
        reasons.append("no candidate matched at m 30 and 32")
    else:
        if speed["max"] > ACCEPT["speedup_max_err"]:
            reasons.append(f"worst speedup error {speed['max']:.2%} > {ACCEPT['speedup_max_err']:.0%}")
        if speed["mape"] > ACCEPT["speedup_mape"]:
            reasons.append(f"speedup mape {speed['mape']:.2%} > {ACCEPT['speedup_mape']:.1%}")
    rho = metrics["spearman_model"]
    if metrics["ranked_kernels_model"] >= ACCEPT["spearman_min_kernels"] and (rho is None or rho < ACCEPT["spearman"]):
        reasons.append(f"rank correlation {rho} < {ACCEPT['spearman']}")
    if false:
        reasons.append(f"predicted to clear gate 4 but did not on the h200: {', '.join(false)}")
    family_phi = [v for k, v in phi.items() if k[0] == target]
    us_primary = score([(row["model_us"], row["h200_us"]) for row in primary])
    return {
        "phi": statistics.median(family_phi) if family_phi else None,
        "kernels": len({(row["kernel"], row["config"]) for row in rows}),
        "speedup_band": max(MIN_BAND, speed["max"]) if speed["n"] else UNCALIBRATED_BAND,
        "us_band": max(MIN_BAND, us_primary["max"]) if us_primary["n"] else UNCALIBRATED_BAND,
        "accepted": not reasons,
        "reasons": reasons,
        "false_promotions": false,
        "missed": missed,
        "metrics": metrics,
    }


def predict(h100: Side, fitted: dict) -> tuple[list[dict], dict[str, str]]:
    """predicted h200 time and speedup with an error band for every candidate row of new h100 rounds."""
    ratio = h100.ceiling / fitted["ceilings"]["h200"]
    sweep, kernels, families = sweep_fits(h100), fitted["kernels"], fitted["families"]

    def fixed_for(kernel: tuple, t100: float) -> tuple[float, str]:
        if sweep.get(kernel) is not None:
            return min(sweep[kernel], t100), "sweep"
        known = kernels.get(kernel_id(kernel)) or {}
        if known.get("fixed_us_joint") is not None:
            return min(max(known["fixed_us_joint"], 0.0), t100), "fit, joint"
        if known.get("fixed_us_sweep") is not None:
            return min(known["fixed_us_sweep"], t100), "fit, sweep"
        if families.get(kernel[0], {}).get("phi") is not None:
            return families[kernel[0]]["phi"] * t100, "family"
        return 0.0, "none"

    def model(key: tuple, t100: float) -> float:
        return predict_us(t100, fixed_for(key[:3], t100)[0], ratio)

    rows = []
    for key, observations in sorted(h100.obs.items()):
        target, name, config, m = key
        if name in STOCK:
            continue
        family = families.get(target) or {}
        us_band = family.get("us_band", UNCALIBRATED_BAND)
        speed_band = family.get("speedup_band", UNCALIBRATED_BAND)
        stock = fitted["stock"].get(f"{target}|{m}", {})
        for o in observations:
            fixed, source = fixed_for(key[:3], o.us)
            t200 = predict_us(o.us, fixed, ratio)
            row = {"target": target, "kernel": name, "config": config, "m": m, "file": o.file, "h100_us": o.us,
                   "fixed_us": fixed, "fixed_source": source, "h200_us": t200, "h200_us_low": t200 * (1 - us_band),
                   "h200_us_high": t200 * (1 + us_band), "family_accepted": bool(family.get("accepted"))}  # fmt: skip
            best = best_stock_us(h100, o.file, target, m, model)
            if best:
                stock_us, kind, spread = best
                # a round that shipped no tuned table: the h200's best stock was tuned, at its recorded share
                tuned = stock.get("h200_tuned_over_default")
                untuned = kind == "stock-default" and "stock-tuned" not in h100.stock[(o.file, target, m)]
                if untuned and tuned and tuned < 1:
                    stock_us, kind = stock_us * tuned, "stock-default x the h200's tuned/default ratio"
                speedup = stock_us / t200
                row |= {"stock_h200_us": stock_us, "stock_kind": kind, "speedup": speedup,
                        "speedup_low": speedup * (1 - speed_band), "speedup_high": speedup * (1 + speed_band),
                        "cut": max(CUT_FLOOR, 1 + 2 * max(spread, stock.get("h200_spread", 0.0)))}  # fmt: skip
                row["clears"] = row["speedup_low"] >= row["cut"]
            rows.append(row)
    result = {}
    for target, name, config in sorted({(row["target"], row["kernel"], row["config"]) for row in rows}):
        mine = [row for row in rows if (row["target"], row["kernel"], row["config"]) == (target, name, config)]
        primary = [row for row in mine if row["m"] in PRIMARY_M and "speedup" in row]
        slow = any(row["speedup"] < SLOWEST for row in mine if "speedup" in row)
        label = f"{target} {name} {config_label(config)}"
        if {row["m"] for row in primary} != set(PRIMARY_M):
            result[label] = "INCOMPLETE: no predicted speedup at m 30 and 32"
        elif all(row["clears"] for row in primary) and not slow:
            result[label] = "PROMOTE: the lower bound clears the cut at m 30 and 32; confirm on one h200 round"
        elif all(row["speedup"] >= row["cut"] for row in primary) and not slow:
            result[label] = "HOLD: the central prediction clears the cut, its lower bound does not"
        else:
            result[label] = "HOLD"
    return rows, result


def fmt(value, spec: str = ".4g") -> str:
    return "-" if value is None else format(value, spec)


def signed(value) -> str:
    return "-" if value is None else f"{100 * value:+.2f}%"


def share(value) -> str:
    return "-" if value is None else f"{100 * value:.2f}%"


def table(headers: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def config_label(config: str) -> str:
    return hashlib.sha256(config.encode()).hexdigest()[:8] if config else "-"


def legend(rows: list[dict]) -> list[str]:
    configs = sorted({row["config"] for row in rows if row["config"]})
    return ["", "## Configs", ""] + [f"- `{config_label(c)}`: `{c}`" for c in configs] if configs else []


def fit_report(fitted: dict, rows: list[dict]) -> str:
    ceilings = fitted["ceilings"]
    lines = ["# H100 to H200 calibration", ""]
    for side in ("h100", "h200"):
        lines += [
            f"- {side} `{item['path']}` (sha256 {item['sha256'][:12]}): pct_hbm divided by "
            f"{item['peak_hbm_bytes_per_s']:.4g} bytes/s, from {item['peak_source']}"
            for item in fitted["inputs"][side]
        ]
    lines += [
        f"- read ceilings: h100 {ceilings['h100'] / 1e12:.4g} TB/s ({ceilings['h100_source']}), h200 "
        f"{ceilings['h200'] / 1e12:.4g} TB/s ({ceilings['h200_source']}); ratio {ceilings['ratio']:.4f}, the vendor "
        f"ratio {fitted['spec_ratio']:.4f}",
        f"- matched rows: {len(rows)}; h100 kernels with no h200 row: "
        + (", ".join(fitted["unmatched_h100_kernels"]) or "none"),
        "",
        "## Families",
        "",
        "Errors are predicted over actual h200, minus 1. us errors over every matched m; speedup errors and rank "
        "correlation over candidates at m = 30 and 32. Acceptance: " + json.dumps(fitted["accept"]) + ".",
        "",
    ]
    family_rows = []
    for target, family in fitted["families"].items():
        m = family["metrics"]
        family_rows.append([
            target, family["kernels"], share(family["phi"]),
            " / ".join(share(m[f"us_{p}"]["mape"]) for p in ("model", "ceiling", "spec")),
            " / ".join(signed(m[f"us_{p}"].get("worst")) for p in ("model", "ceiling", "spec")),
            " / ".join(share(m[f"speedup_{p}"]["mape"]) for p in ("model", "transfer")),
            " / ".join(signed(m[f"speedup_{p}"].get("worst")) for p in ("model", "transfer")),
            " / ".join(fmt(m[f"spearman_{p}"], ".3f") for p in ("model", "transfer")) + f" (n {m['ranked_kernels_model']})",
            "yes" if family["accepted"] else "NO: " + "; ".join(family["reasons"]),
        ])  # fmt: skip
    lines += table(["family", "kernels", "fixed share", "us MAPE model / ceiling / spec", "us worst model / ceiling / spec",
                    "speedup MAPE model / transfer", "speedup worst model / transfer", "rank corr. model / transfer",
                    "accepted"], family_rows)  # fmt: skip
    lines += ["", "## Rows", ""]
    kernel_rows = [
        [row["target"], row["kernel"], config_label(row["config"]), row["m"], fmt(row["h100_us"]),
         fmt(row["h200_us"]), fmt(row["model_us"]), signed(row["model_us"] / row["h200_us"] - 1),
         signed(row["ceiling_us"] / row["h200_us"] - 1), signed(row["spec_us"] / row["h200_us"] - 1),
         f"{fmt(row['fixed_us'])} ({row['fixed_source']})", fmt(row["fixed_us_joint"]), fmt(row.get("h200_speedup")),
         fmt(row.get("model_speedup")), fmt(row.get("transfer_speedup")), fmt(row.get("cut"))]
        for row in rows
    ]  # fmt: skip
    lines += table(["target", "kernel", "config", "m", "h100 us", "h200 us", "model us", "model err", "ceiling err",
                    "spec err", "fixed us", "joint fixed us", "h200 speedup", "model speedup", "transfer speedup",
                    "cut"], kernel_rows)  # fmt: skip
    return "\n".join(lines + legend(rows)) + "\n"


def predict_report(rows: list[dict], result: dict[str, str], fitted: dict, h100: Side) -> str:
    ceilings = fitted["ceilings"]
    lines = ["# Predicted H200 numbers", ""]
    lines += [
        f"- h100 `{item['path']}` (sha256 {item['sha256'][:12]}): pct_hbm divided by "
        f"{item['peak_hbm_bytes_per_s']:.4g} bytes/s, from {item['peak_source']}"
        for item in h100.files
    ]
    lines.append(
        f"- read ceilings: this h100 {h100.ceiling / 1e12:.4g} TB/s ({h100.ceiling_source}), the fit's h100 "
        f"{ceilings['h100'] / 1e12:.4g} TB/s, h200 {ceilings['h200'] / 1e12:.4g} TB/s"
    )
    if abs(h100.ceiling / ceilings["h100"] - 1) > 0.03:
        lines.append("- WARNING: this h100's read ceiling differs from the calibrated one by more than 3%")
    lines += ["", "## Verdicts", ""] + [f"- `{kernel}`: {verdict}" for kernel, verdict in result.items()]
    lines += ["", "## Rows", ""]
    body = [
        [row["target"], row["kernel"], config_label(row["config"]), row["m"], fmt(row["h100_us"]),
         f"{fmt(row['fixed_us'])} ({row['fixed_source']})", fmt(row["h200_us"]),
         f"{fmt(row['h200_us_low'])} to {fmt(row['h200_us_high'])}", fmt(row.get("speedup")),
         f"{fmt(row.get('speedup_low'))} to {fmt(row.get('speedup_high'))}", fmt(row.get("cut")),
         {True: "yes", False: "no"}.get(row.get("clears"), "-"), "yes" if row["family_accepted"] else "no"]
        for row in rows
    ]  # fmt: skip
    lines += table(["target", "kernel", "config", "m", "h100 us", "fixed us", "h200 us", "h200 us band", "speedup",
                    "speedup band", "cut", "lower bound clears", "family calibrated"], body)  # fmt: skip
    return "\n".join(lines + legend(rows)) + "\n"


def synthetic_rows(peak: float, ceiling: float, kernels: list[tuple], extra_experts: int = 0) -> list[dict]:
    """bench rows as harness.gpu_bench writes them, for kernels whose time is exactly fixed + bytes / (share x
    ceiling), at every m of the sweep; extra_experts moves the routing as another seed would."""
    rows, best = [], {}
    for target, name, fixed, fraction in kernels:
        for m in SWEEP_M:
            experts = min(EXPERTS, 8 + 103 * (m - 1) // 63 + extra_experts)
            moved = moe_bytes(experts, m) if target == "moe_decode" else shape_bytes(target, m)
            us = fixed + 1e6 * moved / (fraction * ceiling)
            pct = 100 * moved / (us * 1e-6) / peak
            if name in STOCK:
                run = {"us_primary": us, "pct_hbm": pct} | ({"experts_hit": experts} if target == "moe_decode" else {})
                rows.append({"candidate": name, "target": target, "m": m, "pass": True, "us_primary": us,
                             "stock_spread": 0.001, "runs": [run, run]})  # fmt: skip
                best[(target, m)] = min(best.get((target, m), us), us)
            else:
                rows.append({"candidate": name.replace("_", "-"), "stem": name, "target": target, "config": {"c": 0},
                             "m": m, "pass": True, "us_primary": us, "pct_hbm": pct})  # fmt: skip
    for row in rows:
        if "stem" in row:
            row["speedup"] = best[(row["target"], row["m"])] / row["us_primary"]
    return rows


def roofline_rows(ceiling: float) -> list[dict]:
    return [{"candidate": "roofline", "target": "moe_decode", "m": m, "pass": True, "bytes": moe_bytes(88, m),
             "us_graph": 1e6 * moe_bytes(88, m) / ceiling} for m in (8, 30, 32, 64)]  # fmt: skip


def write_round(directory: Path, rows: list[dict], roof: list[dict], peak: float | None) -> Path:
    directory.mkdir(parents=True)
    (directory / "round.json").write_text(json.dumps(rows), encoding="utf-8")
    (directory / "roofline.json").write_text(json.dumps(roof), encoding="utf-8")
    if peak:
        (directory / "manifest.json").write_text(json.dumps({"peak_hbm_bytes_per_s": peak}), encoding="utf-8")
    return directory / "round.json"


def selftest() -> list[str]:
    """the same h200 files on both sides predict themselves exactly; synthetic rounds built from a known fixed part
    and ceiling ratio give both back; a wrong peak is refused; predict promotes only what clears the cut."""
    failures = []

    def expect(ok: bool, what: str) -> None:
        print(("ok   " if ok else "FAIL ") + what)
        if not ok:
            failures.append(what)

    real = sorted(H200_RUN.glob("round*.json")) + sorted(H200_RUN.glob("roofline.json"))
    if real:
        recorded = (H200_RECORDED_CEILING, H200_RECORDED_SOURCE)
        h200 = read_side("h200", real, peak=None, peak_fallback=H200_HBM_BYTES_PER_S, roofline=[], ceiling=None,
                         fallback=recorded)  # fmt: skip
        same = read_side("h100", real, peak=H200_HBM_BYTES_PER_S, peak_fallback=None, roofline=[], ceiling=None,
                         fallback=recorded)  # fmt: skip
        fitted, rows = fit(same, h200)
        worst_us = max(abs(row[f"{p}_us"] / row["h200_us"] - 1) for row in rows for p in ("model", "ceiling"))
        speedups = [row for row in rows if row.get("h200_speedup")]
        worst_speedup = max(
            abs(row[f"{p}_speedup"] / row["h200_speedup"] - 1) for row in speedups for p in ("model", "transfer")
        )
        expect(fitted["ceilings"]["ratio"] == 1.0, f"{len(real)} h200 files on both sides: ceiling ratio 1")
        expect(worst_us < 1e-12, f"same files: {len(rows)} rows, worst us error {worst_us:.3g}")
        expect(worst_speedup < 1e-12, f"same files: {len(speedups)} speedups, worst error {worst_speedup:.3g}")
        rhos = [f["metrics"]["spearman_model"] for f in fitted["families"].values()]
        expect(all(rho in (None, 1.0) for rho in rhos), f"same files: rank correlations {rhos}")
        expect(all(f["accepted"] for f in fitted["families"].values()), "same files: every family accepted")
    else:
        print(f"skip the same-file check: no round*.json in {H200_RUN}")
    c100, c200 = 3.02e12, 4.39e12
    calibration = [
        ("moe_decode", "stock-default", 18.2, 0.845), ("moe_decode", "stock-tuned", 16.0, 0.86),
        ("moe_decode", "c_swapab", 13.5, 0.88), ("moe_decode", "c_scan", 32.2, 0.80), ("moe_decode", "c_pdl", 9.0, 0.87),
        ("dense_mlp", "stock-default", 60.0, 0.55), ("dense_mlp", "c_splitk", 40.0, 0.6), ("dense_mlp", "c_two", 50.0, 0.65),
        ("vocab_pass", "stock-default", 120.0, 0.3), ("vocab_pass", "c_lean", 40.0, 0.35),
    ]  # fmt: skip
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        rows100, rows200 = synthetic_rows(3.35e12, c100, calibration), synthetic_rows(4.8e12, c200, calibration, 2)
        h100_path = write_round(root / "h100", rows100, roofline_rows(c100), 3.35e12)
        h200_path = write_round(root / "h200", rows200, roofline_rows(c200), None)
        h100 = read_side("h100", [h100_path], peak=None, peak_fallback=None, roofline=[], ceiling=None, fallback=None)
        h200 = read_side("h200", [h200_path], peak=None, peak_fallback=H200_HBM_BYTES_PER_S, roofline=[], ceiling=None,
                         fallback=None)  # fmt: skip
        fitted, rows = fit(h100, h200)
        expect(abs(fitted["ceilings"]["ratio"] / (c100 / c200) - 1) < 1e-12, "synthetic: ceiling ratio recovered")
        for target, name, fixed, _ in calibration:
            kernel = fitted["kernels"][kernel_id((target, name, "" if name in STOCK else json.dumps({"c": 0})))]
            joint, label = kernel["fixed_us_joint"], f"synthetic: {target} {name}"
            expect(abs(joint / fixed - 1) < 1e-6, f"{label} joint fixed {joint:.6g} us = {fixed}")
            if target != "dense_mlp":
                swept = kernel["fixed_us_sweep"]
                expect(abs(swept / fixed - 1) < 1e-6, f"{label} sweep fixed {swept:.6g} us = {fixed}")
        swept_rows = [row for row in rows if row["target"] != "dense_mlp"]
        worst = max(abs(row["model_us"] / row["h200_us"] - 1) for row in swept_rows)
        expect(worst < 1e-9, f"synthetic: model us exact where the sweep names the fixed part ({worst:.3g})")
        worst = max(abs(r["model_speedup"] / r["h200_speedup"] - 1) for r in swept_rows if r.get("h200_speedup"))
        expect(worst < 1e-9, f"synthetic: model speedups exact there ({worst:.3g})")
        spec = max(abs(row["spec_us"] / row["h200_us"] - 1) for row in swept_rows)
        expect(spec > 0.01, f"synthetic: the vendor ratio misses by up to {spec:.2%}")
        wrong = "synthetic: an h100 file read at the h200's peak is refused"
        try:
            read_side("h100", [h100_path], peak=4.8e12, peak_fallback=None, roofline=[], ceiling=None, fallback=None)
            expect(False, wrong)
        except SystemExit as error:
            expect("another peak" in str(error), f"{wrong} ({error})")
        fresh = calibration[:2] + [("moe_decode", "n_fast", 6.0, 0.93), ("moe_decode", "n_slow", 30.0, 0.8)]
        new_path = write_round(root / "new", synthetic_rows(3.35e12, c100, fresh), roofline_rows(c100), 3.35e12)
        truth = {(r["stem"], r["m"]): r["speedup"] for r in synthetic_rows(4.8e12, c200, fresh) if "stem" in r}
        new = read_side("h100", [new_path], peak=None, peak_fallback=None, roofline=[], ceiling=None, fallback=None)
        predicted, result = predict(new, fitted)
        worst = max(abs(row["speedup"] / truth[(row["kernel"], row["m"])] - 1) for row in predicted)
        expect(worst < 1e-9, f"predict: speedups of new kernels exact ({worst:.3g})")
        verdict = {kernel.split(" ")[1]: text.split(":")[0] for kernel, text in result.items()}
        expect(verdict == {"n_fast": "PROMOTE", "n_slow": "HOLD"}, f"predict: verdicts {verdict}")
    return failures


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("fit", "predict", "selftest"))
    parser.add_argument("--h100", default="", help="comma-separated h100 round jsons")
    parser.add_argument("--h200", default="", help="fit: comma-separated h200 round jsons")
    parser.add_argument("--h100-roofline", default="", help="comma-separated jsons holding the h100's roofline rows")
    parser.add_argument("--h200-roofline", default="", help="comma-separated jsons holding the h200's roofline rows")
    parser.add_argument("--h100-peak", type=float, default=None, help="bytes/s every h100 file divided pct_hbm by")
    parser.add_argument("--h200-peak", type=float, default=None, help="bytes/s every h200 file divided pct_hbm by")
    parser.add_argument("--h100-ceiling", type=float, default=None, help="bytes/s, in place of the roofline rows")
    parser.add_argument("--h200-ceiling", type=float, default=None, help="bytes/s, in place of the roofline rows")
    parser.add_argument("--fit", default="", help="predict: the json that fit wrote")
    parser.add_argument("--out", default="", help="the json: fitted parameters and rows, or predicted rows")
    parser.add_argument("--report", default="", help="the markdown report; printed when not given")
    return parser.parse_args()


def main() -> None:
    args = parse()
    if args.command == "selftest":
        failures = selftest()
        print("selftest " + ("passed" if not failures else "FAILED:\n  " + "\n  ".join(failures)))
        raise SystemExit(1 if failures else 0)
    if not args.h100:
        raise SystemExit("refused: --h100 names the h100 round jsons")
    h100_paths, h100_roofline = paths_of(args.h100), paths_of(args.h100_roofline)
    if args.command == "fit":
        if not args.h200:
            raise SystemExit("refused: --h200 names the h200 round jsons")
        h100 = read_side("h100", h100_paths, peak=args.h100_peak, peak_fallback=None, roofline=h100_roofline,
                         ceiling=args.h100_ceiling, fallback=None)  # fmt: skip
        h200 = read_side("h200", paths_of(args.h200), peak=args.h200_peak, peak_fallback=H200_HBM_BYTES_PER_S,
                         roofline=paths_of(args.h200_roofline), ceiling=args.h200_ceiling,
                         fallback=(H200_RECORDED_CEILING, H200_RECORDED_SOURCE))  # fmt: skip
        fitted, rows = fit(h100, h200)
        output, report = fitted | {"rows": rows}, fit_report(fitted, rows)
    else:
        if not args.fit:
            raise SystemExit("refused: --fit names the json that fit wrote")
        fitted = json.loads(Path(args.fit).read_text(encoding="utf-8"))
        own = ({0: fitted["ceilings"]["h100"]}, "the fit's h100 ceiling: these rounds ran no roofline")
        h100 = read_side("h100", h100_paths, peak=args.h100_peak, peak_fallback=None, roofline=h100_roofline,
                         ceiling=args.h100_ceiling, fallback=own)  # fmt: skip
        rows, result = predict(h100, fitted)
        output = {"fit": args.fit, "h100": h100.files, "h100_ceiling": h100.ceiling, "verdicts": result, "rows": rows}
        report = predict_report(rows, result, fitted, h100)
    if args.out:
        Path(args.out).write_text(json.dumps(output, indent=1, default=str), encoding="utf-8")
    if args.report:
        Path(args.report).write_text(report, encoding="utf-8")
    print(report if not args.report else f"wrote {args.report}" + (f" and {args.out}" if args.out else ""))


if __name__ == "__main__":
    main()
