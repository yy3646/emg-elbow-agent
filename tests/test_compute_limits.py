import os
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep

import pytest

from emg_experiments.adapters import FitRequest
from emg_experiments.compute import ComputeLimits
from emg_experiments.data import TrainingRecording
from emg_experiments.task1 import create_binding
from emg_experiments.worker import DockerWorker

ROOT = Path(__file__).resolve().parents[1]

NATIVE_TREE = """
import os
import subprocess
import sys
import time
from pathlib import Path

descendant = subprocess.Popen([sys._base_executable, "-B", "-c", "import time; time.sleep(40)"])
ready = Path(sys.argv[1])
pending = ready.with_suffix(".partial")
pending.write_text(f"{os.getpid()} {descendant.pid}")
pending.replace(ready)
time.sleep(40)
"""

SCHEDULER_OWNER = """
import ctypes
import os
import sys
from ctypes import wintypes
from dataclasses import asdict
from pathlib import Path

from emg_experiments import compute
from emg_experiments.evidence import RunEvidence, RunSlot
from emg_experiments.runner import schedule

output, lease, owner, ready = map(Path, sys.argv[1:5])
phase, worker = sys.argv[5:]
compute.NATIVE_LEASE = lease
limits = compute.ComputeLimits(30, 1, 512, 16)
slots = [RunSlot("first", "offline", "A2", 1, 1, 1), RunSlot("second", "offline", "B3", 1, 1, 2)]
metadata = {"stage": "development", "task1_compute": limits.identity()}

def execute(slot):
    if phase == "owner":
        assert slot == slots[0]
        evidence = RunEvidence(output / slot.run_id)
        evidence.start(asdict(slot))
        owner.write_text(str(os.getpid()))
        limits.run([sys.executable, "-B", "-c", worker, str(ready)], cwd=Path.cwd(), env=dict(os.environ),
                   timeout_s=30, lease=lease)
        raise AssertionError("The fixture controller should be terminated before a native exit")
    assert phase == "resume" and slot == slots[1]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    for pid in map(int, ready.read_text().split()):
        handle = kernel.OpenProcess(0x00100000, False, pid)
        assert handle
        try:
            assert kernel.WaitForSingleObject(handle, 0) == 0, "Native computation survived into a fresh B3 slot"
        finally:
            kernel.CloseHandle(handle)
    evidence = RunEvidence(output / slot.run_id)
    evidence.start(asdict(slot))
    return evidence.finish("succeeded")

results = schedule(output, slots, metadata, execute)
assert phase == "resume"
assert [item["status"] for item in results] == ["interrupted", "succeeded"], results
"""


def _wait_file(path):
    deadline = monotonic() + 10
    while not path.is_file() and monotonic() < deadline:
        sleep(0.025)
    assert path.is_file(), f"Missing process fixture marker {path.name}"


def _test_kernel():
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    return kernel


def test_shared_operation_and_slot_deadlines():
    worker = DockerWorker(timeout_seconds=3600, cpus=1, memory_mb=4096, pids=128)
    limits = ComputeLimits.from_worker(worker)
    assert (limits.cpus, limits.memory_mb, limits.pids) == (1, 4096, 128)
    for requested, expected in ((3660, 3600), (300, 300)):
        assert limits.deadline(requested) - monotonic() == pytest.approx(expected, abs=0.1)
        assert worker._deadline(requested) - monotonic() == pytest.approx(expected, abs=0.1)


@pytest.mark.skipif(os.name != "nt", reason="Formal Task 1 uses Windows Job Objects")
def test_windows_job_enforces_affinity_memory_and_process_limits():
    script = """
import ctypes
from ctypes import wintypes
import subprocess
import sys

from emg_experiments.compute import ComputeLimits

ComputeLimits(15, 1, 64, 1).enforce()
kernel = ctypes.WinDLL('kernel32', use_last_error=True)
word_pointer = ctypes.POINTER(ctypes.c_size_t)
kernel.GetCurrentProcess.restype = wintypes.HANDLE
kernel.GetProcessAffinityMask.argtypes = (wintypes.HANDLE, word_pointer, word_pointer)
mask, system = ctypes.c_size_t(), ctypes.c_size_t()
assert kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.byref(mask), ctypes.byref(system))
assert mask.value.bit_count() == 1
try:
    bytearray(128 * 1024 * 1024)
except MemoryError:
    pass
else:
    raise AssertionError('Allocation exceeding the job memory ceiling succeeded')
try:
    nested = subprocess.run([sys.executable, '-B', '-c', 'raise SystemExit(19)'], timeout=5)
except OSError:
    pass
else:
    assert nested.returncode != 19, 'Job allowed a second active process'
"""
    subprocess.run([sys.executable, "-B", "-c", script], timeout=15, check=True)


@pytest.mark.skipif(os.name != "nt", reason="Formal Task 1 uses Windows Job Objects")
def test_profiled_task1_fit_and_prediction_use_the_same_deadline(tmp_path):
    limits = ComputeLimits(120, 1, 4096, 128)
    binding = create_binding(compute=limits)
    assert binding.compute_preflight() == limits.identity()
    train = TrainingRecording(tuple(float(i) for i in range(528)), tuple(2.0 * i for i in range(528)))
    valid = TrainingRecording(train.emg, train.angles)
    steps = binding.registry.pipeline([
        {"id": "window", "tool": "windowing", "source": "train", "params": {"history": 64}},
        {"id": "ridge", "tool": "ridge", "source": "window", "params": {"alpha": 1.0}},
    ])
    request = FitRequest(1, 4205, "tools", steps=steps)
    with pytest.raises(TimeoutError):
        binding.fit(request, (train,), tmp_path / "timed-out", 0.001, validation=(valid,))
    checkpoint = binding.fit(request, (train,), tmp_path / "fit", 60, validation=(valid,))
    with pytest.raises(TimeoutError):
        binding.predict(checkpoint, valid.emg, start_index=511, max_history=512, timeout_s=0.001)
    profiled = binding.predict(checkpoint, valid.emg, start_index=511, max_history=512, timeout_s=30)
    reference = create_binding().predict(checkpoint, valid.emg, start_index=511, max_history=512, timeout_s=30)
    assert profiled == pytest.approx(reference, abs=1e-4)


@pytest.mark.skipif(os.name != "nt", reason="Formal Task 1 uses Windows Job Objects")
def test_native_tree_is_drained_before_fresh_scheduler_dispatch(tmp_path):
    out, lease = tmp_path / "matrix", tmp_path / "lease"
    owner, ready = tmp_path / "owner.txt", tmp_path / "ready.txt"
    base = [sys.executable, "-B", "-c", SCHEDULER_OWNER]
    tail = [str(lease), str(owner), str(ready)]
    controller = subprocess.Popen([*base, str(out), *tail, "owner", NATIVE_TREE], cwd=ROOT)
    kernel = _test_kernel()
    handles = []
    try:
        _wait_file(ready)
        _wait_file(owner)
        pids = [int(owner.read_text()), *(int(pid) for pid in ready.read_text().split())]
        for pid in pids:
            handle = kernel.OpenProcess(0x00100001, False, pid)  # Synchronize and terminate exact fixtures only.
            assert handle
            handles.append(handle)
        assert all(kernel.WaitForSingleObject(handle, 0) == 258 for handle in handles)

        for other in (out, tmp_path / "fresh-output"):
            contender = subprocess.run([*base, str(other), *tail, "blocked", ""], cwd=ROOT,
                                       capture_output=True, text=True, timeout=15)
            assert contender.returncode != 0
            assert "An experiment process already owns" in contender.stderr

        assert kernel.TerminateProcess(handles[0], 9)
        assert kernel.WaitForSingleObject(handles[0], 3000) == 0
        resumed = subprocess.run([*base, str(out), *tail, "resume", ""], cwd=ROOT,
                                 capture_output=True, text=True, timeout=15)
        assert resumed.returncode == 0, resumed.stderr
        assert all(kernel.WaitForSingleObject(handle, 0) == 0 for handle in handles)
    finally:
        for handle in handles:
            if kernel.WaitForSingleObject(handle, 0) == 258:
                kernel.TerminateProcess(handle, 1)
                kernel.WaitForSingleObject(handle, 3000)
            kernel.CloseHandle(handle)
        if controller.poll() is None:
            controller.kill()
            controller.wait(timeout=5)


@pytest.mark.skipif(os.name != "nt", reason="Formal Task 1 uses Windows Job Objects")
@pytest.mark.parametrize("interruption", ["timeout", "keyboard_interrupt"])
def test_native_tree_cleanup_on_timeout_and_keyboard_interrupt(tmp_path, monkeypatch, interruption):
    from emg_experiments import compute

    lease, ready = tmp_path / "lease", tmp_path / "ready.txt"
    monkeypatch.setattr(compute, "NATIVE_LEASE", lease)
    kernel = _test_kernel()
    limit = ComputeLimits(30, 1, 512, 16)
    handles = []
    original_wait = compute._wait_process

    def observe(*args):
        _wait_file(ready)
        for pid in map(int, ready.read_text().split()):
            handle = kernel.OpenProcess(0x00100000, False, pid)
            assert handle
            handles.append(handle)
        if interruption == "keyboard_interrupt":
            raise KeyboardInterrupt
        return original_wait(*args)

    monkeypatch.setattr(compute, "_wait_process", observe)
    error = KeyboardInterrupt if interruption == "keyboard_interrupt" else subprocess.TimeoutExpired
    try:
        with pytest.raises(error):
            limit.run([sys.executable, "-B", "-c", NATIVE_TREE, str(ready)], cwd=ROOT, env=dict(os.environ),
                      timeout_s=4, lease=lease)
        assert len(handles) == 2 and all(kernel.WaitForSingleObject(handle, 0) == 0 for handle in handles)
        compute.ensure_native_idle()
    finally:
        for handle in handles:
            kernel.CloseHandle(handle)
