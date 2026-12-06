import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from time import monotonic, sleep

import pytest

from emg_experiments import parallel_resources as resources, worker
from emg_experiments.compute import _kernel


ENDPOINT = "npipe:////./pipe/dockerDesktopLinuxEngine"


@pytest.fixture
def admission(monkeypatch):
    dataset = SimpleNamespace(recordings=lambda split: [SimpleNamespace(n_samples=50_000)])
    monkeypatch.setattr(resources, "host_memory", lambda: (14_000, 25_000))
    monkeypatch.setattr(resources, "native_cores", lambda: [
        resources.NativeCore(0b00000011, 5), resources.NativeCore(0b00001100, 5),
        resources.NativeCore(0b00110000, 5), resources.NativeCore(0b11000000, 5),
        resources.NativeCore(0b100000000, 0),
    ])
    monkeypatch.setattr(resources, "docker_capacity", lambda _: (12_000, 4, False))
    monkeypatch.setattr(resources, "docker_guest_available_mib", lambda _: 11_000)
    return resources.ResourceAdmission(dataset, {"cpus": 1, "memory_mb": 4096, "endpoint": ENDPOINT})


def _cohort(*conditions):
    return [SimpleNamespace(run_id=str(index), condition=condition) for index, condition in enumerate(conditions)]


def test_mixed_cohort_reserves_clamped_distinct_cores_and_memory(admission):
    leases = admission.admit(_cohort("A3", "A3", "B1", "B1"))
    assert [lease.affinity_mask for lease in leases] == [1, 4, 16, 64]
    assert [lease.docker_capable for lease in leases] == [True, True, False, False]
    assert leases[0].admission["host_required_physical_mib"] == 13568
    assert leases[0].admission["host_required_commit_mib"] == 24320
    assert leases[0].admission["docker_guest_required_mib"] == 10240
    assert leases[0].admission["docker_guest_available_mib"] == 11000
    assert leases[0].admission["docker_guest_required_available_mib"] == 10240


@pytest.mark.parametrize("what", ["ram", "commit", "guest_ram", "guest_cpu", "foreign_container", "topology"])
def test_capacity_closes_admission_without_reducing_limits(admission, monkeypatch, what):
    if what in ("ram", "commit"):
        monkeypatch.setattr(resources, "host_memory", lambda: (13_567, 25_000) if what == "ram" else (14_000, 24_319))
    elif what == "topology":
        monkeypatch.setattr(resources, "native_cores", lambda: [resources.NativeCore(1 << index, 0) for index in range(4)])
    else:
        monkeypatch.setattr(resources, "docker_capacity", lambda _: {
            "guest_ram": (9000, 4, False), "guest_cpu": (16000, 1, False), "foreign_container": (16000, 2, True),
        }[what])
    with pytest.raises(resources.ResourceBlocked):
        admission.admit(_cohort("A3", "A3", "B1", "B1"))


def test_controller_reserve_grows_with_public_sample_count(admission):
    dataset = SimpleNamespace(recordings=lambda split: [SimpleNamespace(n_samples=3_000_000)])
    small = resources.host_requirements(2, 0, admission.dataset_mib)
    large = resources.host_requirements(2, 0, resources.dataset_buffer_mib(dataset))
    assert all(actual > previous for actual, previous in zip(large, small, strict=True))


def test_physical_and_commit_use_separate_worker_reservations_without_double_counting():
    assert resources.host_requirements(2, 0, 502) == (8448, 14592)
    assert resources.host_requirements(2, 2, 502) == (9472, 16128)
    assert resources.host_requirements(4, 0, 502) == (12544, 22784)
    assert resources.host_requirements(4, 2, 502) == (13568, 24320)
    assert resources.SLOT_COMPUTE_MIB == 4096


def test_frozen_resource_policy_includes_live_pressure_floors():
    from emg_experiments.memory_pressure import memory_pressure_policy

    dataset = SimpleNamespace(recordings=lambda split: [SimpleNamespace(n_samples=50_000)])
    frozen = resources.resource_policy(dataset)
    pressure = frozen["live_memory_pressure"]
    assert pressure == memory_pressure_policy()
    assert pressure["physical_floor_mib"] == frozen["host_physical_headroom_mib"]
    assert pressure["commit_floor_mib"] == frozen["host_commit_headroom_mib"]


def test_stage_mount_and_container_cleanup_are_slot_scoped(tmp_path, monkeypatch):
    staging = tmp_path / "operation"
    staging.mkdir()
    for name in ("candidate.py", "state.json"):
        (staging / name).touch()
    docker = worker.DockerWorker(slot_owner="my-slot", staging_root=tmp_path)
    docker.identity = {"endpoint": ENDPOINT, "image_id": "sha256:example"}
    argv = docker._command("container-name", staging, "predict", 511)
    assert argv[:6] == ["docker", "--host", ENDPOINT, "create", "--label", f"{worker.SLOT_OWNER_LABEL}=my-slot"]
    assert [argv[i + 1] for i, flag in enumerate(argv) if flag == "--mount"] == [
        f"type=bind,source={staging},target=/input,readonly",
    ]
    (staging / "unexpected").touch()
    with pytest.raises(worker.WorkerError, match="allowlisted"):
        docker._command("container-name", staging, "predict", 511)

    inputs, answers = [], iter(["a" * 64, "", ""])

    def query(endpoint, arguments):
        inputs.append((endpoint, arguments))
        return next(answers)

    monkeypatch.setattr(worker, "docker_query", query)
    worker.DockerWorker.cleanup_owned(ENDPOINT, "my-slot")
    assert inputs[0] == inputs[2]
    assert inputs[0][1][-1] == f"label={worker.SLOT_OWNER_LABEL}=my-slot"
    assert inputs[1] == (ENDPOINT, ["rm", "--force", "a" * 64])


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects")
def test_slot_controller_job_drains_nested_native_job_and_descendants(tmp_path):
    marker, parent_marker = tmp_path / "native.pid", tmp_path / "controller.pid"
    python = str(Path(sys.executable).resolve())
    script = """
import os
import sys
from pathlib import Path
from emg_experiments.compute import ComputeLimits

root, marker, parent_marker = map(Path, sys.argv[1:4])
parent_marker.write_text(str(os.getpid()))
payload = 'import os,sys,time;from pathlib import Path;Path(sys.argv[1]).write_text(str(os.getpid()));time.sleep(30)'
ComputeLimits(20, 1, 512, 16).run([sys._base_executable, '-B', '-c', payload, str(marker)], cwd=root,
                                      env=dict(os.environ), timeout_s=20, lease=marker.with_name('native-lease'))
"""
    owner = tmp_path / "owner"
    root = Path(__file__).resolve().parents[1]
    process = resources.launch_slot_process([python, "-B", "-c", script, str(root), str(marker), str(parent_marker)],
                                             cwd=root, env=dict(os.environ), owner_dir=owner)
    kernel = _kernel()
    members = []
    try:
        deadline = monotonic() + 10
        while not (marker.exists() and marker.stat().st_size) and monotonic() < deadline and process.poll() is None:
            sleep(0.02)
        assert marker.is_file(), (owner / "worker.log").read_text()
        with pytest.raises(ValueError, match="already owns"):
            resources.recover_slot_process(owner)
        for path in (marker, parent_marker):
            handle = kernel.OpenProcess(0x00100000, False, int(path.read_text()))
            assert handle
            members.append(handle)
        process.stop()
        assert all(kernel.WaitForSingleObject(handle, 0) == 0 for handle in members)
        assert process.poll() is not None
    finally:
        process.close()
        for handle in members:
            kernel.CloseHandle(handle)
    resources.recover_slot_process(owner)


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects")
def test_slot_job_terminates_worker_when_its_coordinator_dies(tmp_path):
    root = Path(__file__).resolve().parents[1]
    owner_path, running, release = (tmp_path / name for name in ("owner", "worker.pid", "release"))
    coordinator = """
import os
import sys
from pathlib import Path
from time import monotonic, sleep
from emg_experiments.parallel_resources import launch_slot_process

owner, marker, release = map(Path, sys.argv[1:])
payload = 'import os,sys,time;from pathlib import Path;Path(sys.argv[1]).write_text(str(os.getpid()));time.sleep(30)'
process = launch_slot_process([sys._base_executable, '-B', '-c', payload, str(marker)],
                              cwd=Path.cwd(), env=dict(os.environ), owner_dir=owner)
deadline = monotonic() + 15
while not release.is_file() and monotonic() < deadline:
    sleep(0.02)
os._exit(0)
"""
    parent = subprocess.Popen([sys.executable, "-B", "-c", coordinator, str(owner_path), str(running), str(release)], cwd=root)
    kernel = _kernel()
    handle = None
    try:
        deadline = monotonic() + 10
        while not (running.exists() and running.stat().st_size) and monotonic() < deadline and parent.poll() is None:
            sleep(0.02)
        assert running.is_file()
        handle = kernel.OpenProcess(0x00100000, False, int(running.read_text()))
        assert handle and kernel.WaitForSingleObject(handle, 0) == 258
        release.touch()
        assert parent.wait(timeout=5) == 0
        resources.recover_slot_process(owner_path)
        assert kernel.WaitForSingleObject(handle, 5000) == 0
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        if handle:
            kernel.CloseHandle(handle)
