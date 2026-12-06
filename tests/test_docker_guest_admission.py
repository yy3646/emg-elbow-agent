import subprocess
from types import SimpleNamespace

import pytest

from emg_experiments import parallel_resources as resources


@pytest.fixture
def measured_resources(monkeypatch):
    order = []
    dataset = SimpleNamespace(recordings=lambda _: [SimpleNamespace(n_samples=50_000)])

    def cores():
        order.append("topology")
        return [resources.NativeCore(1 << index, 0) for index in range(5)]

    def capacity(endpoint):
        assert endpoint == resources.DOCKER_DESKTOP_ENDPOINT
        order.append("guest capacity")
        return 16_000, 4, False

    def host():
        order.append("host memory")
        return 14_000, 25_000

    monkeypatch.setattr(resources, "native_cores", cores)
    monkeypatch.setattr(resources, "docker_capacity", capacity)
    monkeypatch.setattr(resources, "host_memory", host)
    identity = {"cpus": 1, "memory_mb": 4096, "endpoint": resources.DOCKER_DESKTOP_ENDPOINT}
    return dataset, identity, order


def mock_meminfo(monkeypatch, contents, order):
    def query(command, **options):
        assert command == ["wsl.exe", "--distribution", "docker-desktop", "--exec", "cat", "/proc/meminfo"]
        assert options["capture_output"] and options["check"] and options["timeout"] > 0
        order.append("guest available")
        return SimpleNamespace(stdout=contents)

    monkeypatch.setattr(resources.subprocess, "run", query)


def test_docker_admission_rejects_available_memory_just_below_10_gib(monkeypatch, measured_resources):
    dataset, identity, order = measured_resources
    mock_meminfo(monkeypatch, "MemTotal: 16384000 kB\nMemAvailable: 10485759 kB\n", order)
    admission = resources.ResourceAdmission(dataset, identity, concurrency=4)
    cohort = [SimpleNamespace(run_id=str(index), condition=condition)
              for index, condition in enumerate(("A3", "A3", "B1", "B1"))]

    with pytest.raises(resources.ResourceBlocked, match="10240 MiB.*10239 MiB MemAvailable.*16000 MiB total"):
        admission.admit(cohort)
    assert order == ["topology", "guest capacity", "guest available"]


def test_docker_admission_uses_live_guest_and_then_host_memory(monkeypatch, measured_resources):
    dataset, identity, order = measured_resources
    mock_meminfo(monkeypatch, "MemAvailable: 10485760 kB\r\n", order)
    admission = resources.ResourceAdmission(dataset, identity, concurrency=4)
    lease, = admission.admit([SimpleNamespace(run_id="pending", condition="B3")])

    assert order == ["topology", "guest capacity", "guest available", "host memory"]
    assert lease.admission["docker_guest_required_available_mib"] == 10240
    assert lease.admission["docker_guest_available_mib"] == 10240


def test_partial_four_way_docker_cohort_keeps_10_gib_guest_floor(monkeypatch, measured_resources):
    dataset, identity, order = measured_resources
    mock_meminfo(monkeypatch, "MemAvailable: 9437184 kB\n", order)
    slot = SimpleNamespace(run_id="pending", condition="B3")

    with pytest.raises(resources.ResourceBlocked, match="10240 MiB.*9216 MiB MemAvailable"):
        resources.ResourceAdmission(dataset, identity, concurrency=4).admit([slot])
    lease, = resources.ResourceAdmission(dataset, identity, concurrency=2).admit([slot])
    assert lease.admission["docker_guest_required_available_mib"] == 6144


@pytest.mark.parametrize("contents", [
    "MemTotal: 16384000 kB\n",
    "MemAvailable: 10485760 bytes\n",
    "MemAvailable: 10485760 kB\nMemAvailable: 1024 kB\n",
])
def test_docker_guest_unavailable_values_fail_closed(monkeypatch, contents):
    mock_meminfo(monkeypatch, contents, [])
    with pytest.raises(resources.ResourceBlocked, match="valid MemAvailable"):
        resources.docker_guest_available_mib(resources.DOCKER_DESKTOP_ENDPOINT)


def test_docker_guest_query_timeout_fails_closed(monkeypatch):
    def query(command, **options):
        raise subprocess.TimeoutExpired(command, options["timeout"])

    monkeypatch.setattr(resources.subprocess, "run", query)
    with pytest.raises(resources.ResourceBlocked, match="Could not read MemAvailable"):
        resources.docker_guest_available_mib(resources.DOCKER_DESKTOP_ENDPOINT)
