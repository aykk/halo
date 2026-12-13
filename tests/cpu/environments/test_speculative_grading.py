"""HALO_SANDBOX_SPECULATIVE_TESTS: a grade's later tests run ahead on sessions of their own, and the grade comes out as
the sequential one does, verdict, stop, budget stop and lost tests alike."""

import platform
import threading
import time

import pytest

from halo.environments.sandbox.base import SandboxExecutor, SandboxSession
from halo.environments.sandbox.local import LocalSubprocessSandbox
from halo.environments.sandbox.results import SandboxResult
from halo.environments.tasks.coding.grading import run_solution_against_tests

SPECULATIVE = "HALO_SANDBOX_SPECULATIVE_TESTS"


class _Session(SandboxSession):
    """Each stdin names what its run does: ``ok:<out>[:<seconds>]``, ``tle``, ``lost`` (a backend error), ``raise``
    (a host exception) or ``badreset:<out>`` (a run whose reset fails)."""

    def __init__(self, executor: "_Executor"):
        self.executor = executor
        self.closed = False
        self.ran = False
        self.last = ""

    def run(self, code, *, stdin="", timeout=15.0, language="python", files=None):
        with self.executor.lock:
            self.executor.started.append(stdin)
        self.ran = True
        self.last = stdin
        kind, _, rest = stdin.partition(":")
        if kind == "ok":
            out, _, seconds = rest.partition(":")
            time.sleep(float(seconds or 0))
            return SandboxResult(stdout=out + "\n", returncode=0)
        if kind == "badreset":
            return SandboxResult(stdout=rest + "\n", returncode=0)
        if kind == "tle":
            return SandboxResult(timed_out=True)
        if kind == "lost":
            return SandboxResult(error="backend went away")
        raise RuntimeError("host fault")

    def reset_to_prepared(self):
        if self.last.startswith("badreset"):
            raise OSError("cannot restore the working directory")

    def write_file(self, path, content):
        raise NotImplementedError

    def read_file(self, path):
        return None

    def list_files(self):
        return []

    def close(self):
        self.closed = True


class _Batching(_Session):
    def run_batch(self, code, stdins, *, timeout=15.0, language="python"):
        return super().run_batch(code, stdins, timeout=timeout, language=language)


class _Executor(SandboxExecutor):
    def __init__(self, session_type=_Session):
        self.session_type = session_type
        self.sessions: list[_Session] = []
        self.started: list[str] = []
        self.lock = threading.Lock()

    def open_session(self):
        session = self.session_type(self)
        self.sessions.append(session)
        return session


def _case(stdin: str, expected: str) -> dict[str, str]:
    return {"input": stdin, "output": expected}


def _grade(monkeypatch, width: int, cases, **kwargs):
    monkeypatch.setenv(SPECULATIVE, str(width))
    executor = kwargs.pop("executor", None) or _Executor()
    result = run_solution_against_tests("print(1)", cases, sandbox=executor, timeout_per_test=2.0, **kwargs)
    return result, executor


SCENARIOS = {
    "all pass": [_case(f"ok:{i}", str(i)) for i in range(9)],
    "wrong answer midway": [_case(f"ok:{i}", str(i if i != 4 else 99)) for i in range(9)],
    "time limit": [_case("ok:1", "1"), _case("tle", "2"), _case("ok:3", "3")],
    "lost test": [_case("ok:1", "1"), _case("lost", "2"), _case("ok:3", "3"), _case("ok:4", "5")],
    "host fault": [_case("ok:1", "1"), _case("raise", "2"), _case("ok:3", "3")],
    "failed reset": [_case("ok:1", "1"), _case("badreset:2", "2"), _case("ok:3", "3"), _case("ok:4", "4")],
}


@pytest.mark.parametrize("stop", [False, True])
@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_a_speculative_grade_is_the_sequential_grade(monkeypatch, scenario, stop):
    sequential, _ = _grade(monkeypatch, 1, SCENARIOS[scenario], stop_on_first_failure=stop)
    speculative, executor = _grade(monkeypatch, 4, SCENARIOS[scenario], stop_on_first_failure=stop)
    assert speculative == sequential
    assert len(executor.sessions) == min(4, len(SCENARIOS[scenario]))


def test_the_budget_stops_at_the_test_a_sequential_grade_stops_at(monkeypatch):
    cases = [_case(f"ok:{i}:0.2", str(i)) for i in range(12)]
    sequential, _ = _grade(monkeypatch, 1, cases, max_grading_seconds=0.5)
    started = time.monotonic()
    speculative, _ = _grade(monkeypatch, 6, cases, max_grading_seconds=0.5)
    elapsed = time.monotonic() - started
    assert sequential.budget_hit and sequential.graded == 3
    assert speculative == sequential
    # The runs past the budget ran ahead, yet none of them is judged.
    assert elapsed < 0.5


def test_tests_run_at_once_and_the_grade_ends_sooner(monkeypatch):
    cases = [_case(f"ok:{i}:0.2", str(i)) for i in range(8)]
    started = time.monotonic()
    sequential, _ = _grade(monkeypatch, 1, cases)
    sequential_seconds = time.monotonic() - started
    started = time.monotonic()
    speculative, _ = _grade(monkeypatch, 4, cases)
    speculative_seconds = time.monotonic() - started
    assert speculative == sequential and speculative.passed == 8
    assert sequential_seconds >= 1.6
    assert speculative_seconds < 0.9


def test_a_stop_starts_no_run_past_the_speculation_window(monkeypatch):
    cases = [_case("ok:0:0.05", "0"), _case("ok:1:0.05", "wrong")]
    cases += [_case(f"ok:{i}:0.05", str(i)) for i in range(2, 40)]
    result, executor = _grade(monkeypatch, 4, cases, stop_on_first_failure=True)
    assert result.graded == 2 and result.passed == 1
    time.sleep(0.3)
    assert len(executor.started) <= 2 + 4


def test_every_speculative_session_closes(monkeypatch):
    cases = [_case(f"ok:{i}:0.05", str(i if i != 1 else 7)) for i in range(10)]
    _, executor = _grade(monkeypatch, 3, cases, stop_on_first_failure=True)
    deadline = time.monotonic() + 2.0
    while not all(s.closed for s in executor.sessions) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert all(s.closed for s in executor.sessions)


def test_a_backend_serving_its_own_batch_grades_sequentially(monkeypatch):
    result, executor = _grade(monkeypatch, 4, SCENARIOS["all pass"], executor=_Executor(_Batching))
    assert result.passed == 9
    # The probe session is closed unused and one session runs every test.
    assert [s.ran for s in executor.sessions].count(True) == 1
    assert all(s.closed for s in executor.sessions if not s.ran)


def test_a_compiled_language_grades_sequentially(monkeypatch):
    result, executor = _grade(monkeypatch, 4, SCENARIOS["all pass"], language="cpp")
    assert result.passed == 9
    assert len(executor.sessions) == 1


def test_unset_grades_sequentially(monkeypatch):
    monkeypatch.delenv(SPECULATIVE, raising=False)
    executor = _Executor()
    result = run_solution_against_tests("print(1)", SCENARIOS["all pass"], sandbox=executor, timeout_per_test=2.0)
    assert result.passed == 9 and len(executor.sessions) == 1


def test_a_host_out_of_threads_grades_sequentially_and_closes_every_session(monkeypatch):
    real_start, calls = threading.Thread.start, []

    def failing_start(thread):
        if thread.name == "halo-grade-test":
            calls.append(thread)
            if len(calls) == 2:
                raise RuntimeError("can't start new thread")
        return real_start(thread)

    monkeypatch.setattr(threading.Thread, "start", failing_start)
    result, executor = _grade(monkeypatch, 4, SCENARIOS["wrong answer midway"])
    sequential, _ = _grade(monkeypatch, 1, SCENARIOS["wrong answer midway"])
    assert result == sequential
    deadline = time.monotonic() + 2.0
    while not all(s.closed for s in executor.sessions) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert all(s.closed for s in executor.sessions)
    assert [s.ran for s in executor.sessions].count(True) == 1


def test_the_width_is_capped(monkeypatch):
    cases = [_case(f"ok:{i}", str(i)) for i in range(40)]
    result, executor = _grade(monkeypatch, 64, cases)
    assert result.passed == 40 and len(executor.sessions) == 16


@pytest.mark.skipif(platform.system() != "Linux", reason="the local sandbox runs on Linux")
@pytest.mark.parametrize("stop", [False, True])
def test_the_local_sandbox_grades_alike_either_way(monkeypatch, stop):
    try:
        sandbox = LocalSubprocessSandbox()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    # Each test must start from the prepared state: the scratch file holds one write, never an earlier test's.
    code = (
        "import sys\nn = int(sys.stdin.read() or 0)\nopen('scratch', 'a').write('x')\n"
        "print(n * 2 if n != 5 else -1, len(open('scratch').read()))"
    )
    cases = [{"input": str(i), "output": f"{i * 2} 1"} for i in range(10)]
    grades = []
    for width in ("1", "4"):
        monkeypatch.setenv(SPECULATIVE, width)
        grades.append(
            run_solution_against_tests(code, cases, sandbox=sandbox, timeout_per_test=5.0, stop_on_first_failure=stop)
        )
    sequential, speculative = grades
    assert speculative == sequential
    assert sequential.passed == (5 if stop else 9)
