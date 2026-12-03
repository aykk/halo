"""keep one vllm server up and restart it on request, so every launch of a comparison gets a fresh server on the
same gpu. usage: python3 server_loop.py <server command...>; GET :9000/restart or :9000/stop."""

import http.server
import os
import signal
import subprocess
import sys
import threading
import time

COMMAND = sys.argv[1:]
CONTROL_PORT = 9000
process = None


def start() -> None:
    global process
    # its own session, so the engine's child processes die with it
    process = subprocess.Popen(COMMAND, start_new_session=True)


def stop() -> None:
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    # the engine's workers hold the gpu a moment after the parent exits
    time.sleep(5)


class Control(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/restart":
            stop()
            start()
        elif self.path == "/stop":
            stop()
            # shutdown() blocks until serve_forever returns, so it cannot run on the serving thread
            threading.Thread(target=self.server.shutdown).start()
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok\n")

    def log_message(self, *args) -> None:
        print("SERVER_LOOP " + self.path, flush=True)


if __name__ == "__main__":
    # no server until the first /restart: the trainer asks for a fresh one before every launch
    http.server.HTTPServer(("0.0.0.0", CONTROL_PORT), Control).serve_forever()
