"""start the server-level a/b (server_ab.py) on hf jobs: one h200x2 in the stock vllm server image, the script, the
tuned tile table and the chat template shipped as one base64 payload. it spends money, so it refuses to start without
--confirm-spend.

usage: python launch.py <name> [--variants stock,tiles,fa4,both,stock] [--rounds 2] [--parity 4] [--profile stock]
    [--timeout 60m] [--dry-run] --confirm-spend

variants: stock, tiles, fa4, both, and the start-time patch bundle (docker/vllm/start_patches/, shipped whole) as
p-fa4, p-vocab, p-all. the log carries SERVER_AB_FA4 (whether the image needs the fix), SERVER_AB_MOE (the tile config
each server loaded), SERVER_AB_READY, SERVER_AB_PARITY and SERVER_AB_PATCH per server, SERVER_AB rows per round,
SERVER_AB_SUMMARY, and SERVER_AB_EXIT. read it with `hf jobs logs <id>`.
"""

import base64
import io
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
HF = [shutil.which("hf")] if shutil.which("hf") else [sys.executable, "-m", "huggingface_hub.cli.hf"]
SERVER_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
UNPACK = "mkdir -p /tmp/payload && echo $PAYLOAD_B64 | base64 -d | tar -xz -C /tmp/payload"
BUNDLE = REPO / "docker" / "vllm" / "start_patches"
KERNELS = HERE.parent / "kernels"
FILES = {
    "server_ab.py": HERE / "server_ab.py",
    "stock_tuned.json": KERNELS / "stock_tuned.json",
    "gemma4-reasoning-effort.jinja": REPO / "jinja-templates" / "gemma4" / "gemma4-reasoning-effort.jinja",
} | {f"start_patches/{path.name}": path for path in sorted(BUNDLE.glob("*.py"))}
# the bundle's kernels are copies of what the kernel rounds measured
COPIES = {BUNDLE / "s4_hostlean.py": KERNELS / "candidates" / "s4_hostlean.py",
          BUNDLE / "p6v_maxgate_fast.py": KERNELS / "candidates" / "p6v_maxgate_fast.py",
          BUNDLE / "d2_splitk3.py": KERNELS / "candidates" / "d2_splitk3.py",
          BUNDLE / "p3c_splitk_bands.py": KERNELS / "candidates" / "p3c_splitk_bands.py",
          BUNDLE / "p8d_bo64.py": KERNELS / "candidates" / "p8d_bo64.py",
          BUNDLE / "p9d_hopper_final.py": KERNELS / "candidates" / "p9d_hopper_final.py",
          BUNDLE / "p10d_hopper.py": KERNELS / "candidates" / "p10d_hopper.py",
          BUNDLE / "p3a_padpdl.py": KERNELS / "candidates" / "p3a_padpdl.py",
          BUNDLE / "p7m_hybrid.py": KERNELS / "candidates" / "p7m_hybrid.py",
          BUNDLE / "p9m_hopper_final.py": KERNELS / "candidates" / "p9m_hopper_final.py",
          BUNDLE / "p10m_hopper.py": KERNELS / "candidates" / "p10m_hopper.py",
          BUNDLE / "p7g_shape_opt2.py": KERNELS / "candidates" / "p7g_shape_opt2.py",
          BUNDLE / "p9g_hopper.py": KERNELS / "candidates" / "p9g_hopper.py",
          BUNDLE / "triton_noise.py": KERNELS / "triton_noise.py"}  # fmt: skip
VARIANT = r"(stock|tiles|fa4|both|p-fa4|p-vocab|p-vocab-tp|p-all|p-mlp|p-all3|p-moe|p-all4|p-gemm|p-all5|p-attn|p-layer|p-all8)(\+async|\+eager)?"


def option(flag: str, default: str) -> str:
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


def payload_b64() -> str:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, path in FILES.items():
            archive.add(path, arcname=name)
    return base64.b64encode(buffer.getvalue()).decode()


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1].startswith("--"):
        raise SystemExit(__doc__)
    dry_run = "--dry-run" in sys.argv
    if not dry_run and "--confirm-spend" not in sys.argv:
        raise SystemExit("refused: a run costs money; pass --confirm-spend (or --dry-run)")
    name = sys.argv[1]
    variants, rounds = option("--variants", "stock,tiles,fa4,both,stock"), option("--rounds", "2")
    parity, profile = option("--parity", "4"), option("--profile", "")
    if (not re.fullmatch(r"[a-z0-9-]+", name) or not re.fullmatch(f"{VARIANT}(,{VARIANT})*", variants)
            or not rounds.isdigit() or not parity.isdigit() or not re.fullmatch(f"({VARIANT}(,{VARIANT})*)?", profile)):  # fmt: skip
        raise SystemExit("refused: check the name, --variants, --rounds and --parity")
    stale = [str(copy) for copy, source in COPIES.items() if copy.read_bytes() != source.read_bytes()]
    if stale:
        raise SystemExit(f"refused: the bundle's kernel copies differ from the measured files: {stale}")
    run = [
        "python3",
        "server_ab.py",
        "--variants",
        variants,
        "--rounds",
        rounds,
        "--parity",
        parity,
        "--profile",
        profile,
    ]
    command = f'{UNPACK} || exit 4; cd /tmp/payload || exit 4; {shlex.join(run)}; status=$?; echo "SERVER_AB_EXIT $status"; exit $status'
    with tempfile.TemporaryDirectory() as scratch:
        env_file = Path(scratch) / "ab.env"
        env_file.write_text(f"PAYLOAD_B64={payload_b64()}", encoding="ascii")
        args = ["jobs", "run", "--detach", "--name", f"server-ab-{name}", "--flavor", "h200x2",
                "--timeout", option("--timeout", "60m"), "--env-file", str(env_file), SERVER_IMAGE, "--",
                "bash", "-c", command]  # fmt: skip
        if dry_run:
            print(f"dry run, nothing started; payload {env_file.stat().st_size} bytes\nhf {' '.join(args)}")
            return
        result = subprocess.run(HF + args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print("\n".join(line for line in result.stdout.splitlines() if "_B64" not in line))
    if result.returncode != 0:
        print("\n".join(line for line in result.stderr.splitlines() if "_B64" not in line), file=sys.stderr)
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
