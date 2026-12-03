"""start this job's servers through server_loop, time them to healthy and send each one tool-bearing chat request:
a check of the serve command before a trainer job is paid for. usage: python3 server_check.py <server command...>"""

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from server_loop import CONTROL_PORT, FIRST_PORT, SERVER_COUNT

HEALTH_TIMEOUT_S = 1200
REQUEST = {
    "messages": [{"role": "user", "content": "Use the run tool to print the sum of 17 and 25."}],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "run",
                "description": "Run a Python program and return its output.",
                "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
            },
        }
    ],
    "max_tokens": 512,
    "temperature": 1.0,
    "logprobs": True,
}


def get(url: str, timeout: float = 10) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def healthy(port: int) -> bool:
    try:
        get(f"http://localhost:{port}/health", timeout=5)
    except OSError:
        return False
    return True


def chat(port: int) -> dict:
    model = json.loads(get(f"http://localhost:{port}/v1/models"))["data"][0]["id"]
    body = json.dumps({"model": model, **REQUEST}).encode()
    request = urllib.request.Request(
        f"http://localhost:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as response:
        reply = json.loads(response.read())
    choice = reply["choices"][0]
    message = choice["message"]
    return {
        "port": port,
        "seconds": round(time.perf_counter() - start, 2),
        "finish_reason": choice["finish_reason"],
        "tool_calls": [call["function"] for call in message.get("tool_calls") or []],
        "reasoning_chars": len(message.get("reasoning_content") or message.get("reasoning") or ""),
        "content": (message.get("content") or "")[:200],
        "usage": reply["usage"],
    }


def main() -> None:
    loop = subprocess.Popen([sys.executable, str(Path(__file__).with_name("server_loop.py")), *sys.argv[1:]])
    time.sleep(3)
    start = time.perf_counter()
    get(f"http://localhost:{CONTROL_PORT}/restart", timeout=120)
    ports = [FIRST_PORT + index for index in range(SERVER_COUNT)]
    while not all(healthy(port) for port in ports):
        if time.perf_counter() - start > HEALTH_TIMEOUT_S:
            print("SERVER_CHECK_FAILED not healthy", flush=True)
            break
        time.sleep(5)
    else:
        print(f"SERVER_CHECK healthy after {time.perf_counter() - start:.0f} s", flush=True)
        for port in ports:
            print("SERVER_CHECK " + json.dumps(chat(port)), flush=True)
    get(f"http://localhost:{CONTROL_PORT}/stop", timeout=180)
    loop.wait(timeout=120)
    print("SERVER_CHECK_DONE", flush=True)


if __name__ == "__main__":
    main()
