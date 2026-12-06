import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from emg_experiments import provider as adapter
from emg_experiments.evidence import digest
from emg_experiments.provider import GeminiProvider, ModelSpec, NO_USAGE, ProjectRequestGate, ProviderError


PROJECT = "offline-test-project"


def vertex_gate(tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", PROJECT)
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    return ProjectRequestGate(tmp_path, digest(PROJECT))


def vertex(gate, model="gemini-3.5-flash", *, client=None):
    spec = ModelSpec(model, api_version="v1", backend="vertex", thinking_level="LOW")
    return GeminiProvider(spec, enabled=True, client=client, infrastructure_retries=3, request_gate=gate)


def test_different_models_share_project_gate_and_wait_consumes_deadline(tmp_path, monkeypatch):
    gate = vertex_gate(tmp_path, monkeypatch)
    entered = threading.Event()
    release = threading.Event()

    def count_tokens(**_):
        entered.set()
        if not release.wait(5):
            raise AssertionError("The mock access probe was not released")
        return SimpleNamespace(total_tokens=3)

    first = vertex(gate, client=SimpleNamespace(models=SimpleNamespace(count_tokens=count_tokens)))
    second = vertex(ProjectRequestGate(tmp_path, digest(PROJECT)), "gemini-4-neon")
    events = []

    def dispatch(_):
        pytest.fail("Generation must not dispatch while the project gate is held")

    with ThreadPoolExecutor(max_workers=1) as pool:
        first_result = pool.submit(first.check_available, 100, 5)
        try:
            assert entered.wait(5)
            with pytest.raises(ProviderError) as caught:
                second._request_http("generate_content", dispatch, deadline=time.monotonic() + 0.1,
                                     retries=[], event=lambda name, facts: events.append((name, facts)))
            assert caught.value.status == "timeout"
            assert caught.value.usage == NO_USAGE
            assert [name for name, _ in events] == ["provider_local_rejection"]
            assert events[0][1]["reason"] == "project_api_gate"
            assert events[0][1]["gate_wait_s"] >= 0.05
        finally:
            release.set()
        assert first_result.result(timeout=5)["access_check"] == "countTokens"


def test_project_gate_is_released_by_process_exit(tmp_path):
    gate = ProjectRequestGate(tmp_path, digest(PROJECT))
    ready = tmp_path / "ready"
    code = """
import sys
import time
from pathlib import Path
from emg_experiments.provider import ProjectRequestGate

gate = ProjectRequestGate(Path(sys.argv[1]), sys.argv[2])
with gate.acquire(time.monotonic() + 10):
    Path(sys.argv[3]).touch()
    sys.stdin.read(1)
"""
    root = Path(__file__).resolve().parents[1]
    with subprocess.Popen([sys.executable, "-c", code, str(tmp_path), gate.project_sha256, str(ready)],
                          cwd=root, stdin=subprocess.PIPE) as child:
        try:
            deadline = time.monotonic() + 5
            while not ready.exists() and child.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            assert ready.is_file()
            with pytest.raises(TimeoutError):
                with gate.acquire(time.monotonic() + 0.1):
                    pytest.fail("A separate controller held the project API gate")
        finally:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)
    with gate.acquire(time.monotonic() + 1):
        pass


def test_429_retries_reacquire_gate_without_holding_it_during_backoff(tmp_path, monkeypatch):
    gate = vertex_gate(tmp_path, monkeypatch)
    gemini = vertex(gate)
    events = []
    dispatched = []
    backoff = []

    def dispatch(options):
        dispatched.append(options)
        if len(dispatched) < 4:
            error = RuntimeError("mocked HTTP rejection")
            error.code = 429
            error.response = SimpleNamespace(status_code=429, headers={})
            raise error
        return SimpleNamespace(total_tokens=10)

    def fake_sleep(seconds):
        if seconds < 0.1:
            time.sleep(seconds)
        else:
            with gate.acquire(time.monotonic() + 0.2):
                backoff.append(seconds)

    monkeypatch.setattr(adapter, "time", SimpleNamespace(monotonic=time.monotonic, sleep=fake_sleep))
    monkeypatch.setattr(adapter, "random", SimpleNamespace(uniform=lambda low, high: 0.25))
    response, _ = gemini._request_http("count_tokens", dispatch, deadline=time.monotonic() + 10,
                                       retries=[], event=lambda name, details: events.append(name))
    assert response.total_tokens == 10
    assert backoff == [1.25, 2.25, 4.25]
    assert events.count("provider_api_admission") == events.count("provider_http_dispatch") == 4


def test_provider_rejects_an_api_gate_for_a_different_project(tmp_path, monkeypatch):
    vertex_gate(tmp_path, monkeypatch)
    wrong_gate = ProjectRequestGate(tmp_path, digest("different-project"))
    gemini = vertex(wrong_gate, client=object())
    with pytest.raises(ProviderError) as caught:
        gemini.check_available(100, 1)
    assert caught.value.status == "project_mismatch"
    assert caught.value.usage == NO_USAGE
