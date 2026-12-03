"""keep a job's vllm servers up and restart them on request, so every launch of a comparison gets fresh servers on
the same gpus. usage: python3 server_loop.py <server command...>; GET :9000/restart, :9000/stop or :9000/alive.

SERVER_COUNT servers (default 1) take GPUS_PER_SERVER gpus each (default 1), in order from gpu GPU_OFFSET (default 0),
on ports 8000, 8001, ...
the command carries no port and no tensor-parallel size: both are added per server.
"""

import http.server
import os
import signal
import subprocess
import sys
import threading
import time

COMMAND = sys.argv[1:]
CONTROL_PORT = 9000
FIRST_PORT = 8000
SERVER_COUNT = int(os.environ.get("SERVER_COUNT", "1"))
GPUS_PER_SERVER = int(os.environ.get("GPUS_PER_SERVER", "1"))
# on one node the trainer holds the first gpus
GPU_OFFSET = int(os.environ.get("GPU_OFFSET", "0"))
processes: list[subprocess.Popen] = []


def start() -> None:
    for index in range(SERVER_COUNT):
        first = GPU_OFFSET + index * GPUS_PER_SERVER
        gpus = ",".join(str(gpu) for gpu in range(first, first + GPUS_PER_SERVER))
        command = [*COMMAND, "--port", str(FIRST_PORT + index), "--tensor-parallel-size", str(GPUS_PER_SERVER)]
        # its own session, so the engine's child processes die with it
        processes.append(
            subprocess.Popen(command, start_new_session=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpus})
        )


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
        # the engine's workers hold the gpu a moment after the parent exits
        time.sleep(5)
    processes.clear()


class Control(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/restart":
            stop()
            start()
        elif self.path == "/stop":
            stop()
            # shutdown() blocks until serve_forever returns, so it cannot run on the serving thread
            threading.Thread(target=self.server.shutdown).start()
        elif self.path == "/alive":
            # a server that died at start never turns healthy: let the waiting side stop at once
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
    # no server until the first /restart: the trainer asks for fresh ones before every launch
    http.server.HTTPServer(("0.0.0.0", CONTROL_PORT), Control).serve_forever()
