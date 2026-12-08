"""Keep vLLM servers up and restart them on request, supporting per-side (base vs head) server patches/flags.

Usage: python3 server_loop.py <server command...>; GET :9000/restart[?side=base|head], :9000/stop, :9000/alive.
When HEAD_SERVER_PATCHES or HEAD_SERVER_FLAGS is set, only `side=head` gets the patches/plugin/flags and `side=base`
runs clean stock vLLM with flash_fwd_sm90.py restored from its pre-launch `.orig` backup.
"""

import http.server
import importlib.util
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path

COMMAND = sys.argv[1:]
CONTROL_PORT, FIRST_PORT = 9000, 8000
SERVER_COUNT = int(os.environ.get("SERVER_COUNT", "1"))
GPUS_PER_SERVER = int(os.environ.get("GPUS_PER_SERVER", "1"))
GPU_OFFSET = int(os.environ.get("GPU_OFFSET", "0"))
HEAD_PATCHES = os.environ.get("HEAD_SERVER_PATCHES", "").strip()
HEAD_PLUGIN = os.environ.get("HEAD_SERVER_PLUGIN", "").strip()
HEAD_FLAGS = shlex.split(os.environ.get("HEAD_SERVER_FLAGS", ""))
processes: list[subprocess.Popen] = []


def _find_fa4_file() -> Path | None:
    if raw := os.environ.get("FA4_FILE"):
        p = Path(raw)
        return p if p.is_file() else None
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        return None
    p = Path(spec.origin).parent / "vllm_flash_attn" / "cute" / "flash_fwd_sm90.py"
    return p if p.is_file() else None


FA4_FILE = _find_fa4_file()
FA4_ORIG = FA4_FILE.with_suffix(".py.orig") if FA4_FILE is not None else None
if FA4_FILE is not None and FA4_ORIG is not None and not FA4_ORIG.exists():
    FA4_ORIG.write_bytes(FA4_FILE.read_bytes())


def _restore_fa4() -> None:
    if FA4_FILE is None or FA4_ORIG is None or not FA4_ORIG.is_file():
        return
    tmp = FA4_FILE.with_name(f".{FA4_FILE.name}.{os.getpid()}.restore")
    tmp.write_bytes(FA4_ORIG.read_bytes())
    os.replace(tmp, FA4_FILE)
    pycache = FA4_FILE.parent / "__pycache__"
    if pycache.is_dir():
        for pyc in pycache.glob("flash_fwd_sm90*.pyc"):
            pyc.unlink(missing_ok=True)


def start(side: str = "") -> None:
    head_mode = bool(HEAD_PATCHES or HEAD_FLAGS)
    use_head = head_mode and side == "head"
    if head_mode and not use_head:
        _restore_fa4()
    extra_cmd: list[str] = []
    if use_head:
        if HEAD_PATCHES and HEAD_PLUGIN:
            extra_cmd += ["--reasoning-parser-plugin", HEAD_PLUGIN]
        extra_cmd += HEAD_FLAGS
    active_patches = HEAD_PATCHES if use_head else ("none" if head_mode else (os.environ.get("HALO_START_PATCHES") or "none"))  # fmt: skip
    print(f"SERVER_LOOP start side={side or 'default'} head={use_head} patches={active_patches} extra_flags={extra_cmd}", flush=True)  # fmt: skip
    for index in range(SERVER_COUNT):
        first = GPU_OFFSET + index * GPUS_PER_SERVER
        gpus = ",".join(str(gpu) for gpu in range(first, first + GPUS_PER_SERVER))
        command = [
            *COMMAND,
            *extra_cmd,
            "--port",
            str(FIRST_PORT + index),
            "--tensor-parallel-size",
            str(GPUS_PER_SERVER),
        ]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpus}
        if head_mode:
            env.pop("VLLM_DISABLE_COMPILE_CACHE", None)
            if use_head and HEAD_PATCHES:
                env["HALO_START_PATCHES"] = HEAD_PATCHES
            else:
                env.pop("HALO_START_PATCHES", None)
        processes.append(subprocess.Popen(command, start_new_session=True, env=env))


def stop() -> None:
    for process in processes:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
    for process in processes:
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    if processes:
        time.sleep(5)
    processes.clear()


class Control(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/restart":
            side = urllib.parse.parse_qs(parsed.query).get("side", [""])[0]
            stop()
            start(side)
        elif parsed.path == "/stop":
            stop()
            threading.Thread(target=self.server.shutdown).start()
        elif parsed.path == "/alive":
            if any(process.poll() is not None for process in processes):
                self.send_error(500)
                return
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok\n")

    def log_message(self, *args) -> None:
        print("SERVER_LOOP " + self.path, flush=True)


if __name__ == "__main__":
    http.server.HTTPServer(("0.0.0.0", CONTROL_PORT), Control).serve_forever()
