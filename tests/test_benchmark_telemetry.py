import json
import os
import sys

import pytest

from emg_experiments import benchmark_telemetry as telemetry
from emg_experiments.parallel_resources import launch_slot_process


@pytest.mark.skipif(os.name != "nt", reason="requires Windows Job Objects and memory counters")
def test_sampler_reads_owned_process_without_double_counting(tmp_path):
    child = launch_slot_process([sys.executable, "-EB", "-c", "import time; time.sleep(15)"],
                                cwd=tmp_path, env=os.environ.copy(), owner_dir=tmp_path / "owner")
    try:
        roles = telemetry.process_tree(child, "slot")
        assert "slot/controller" in roles
        with telemetry.WindowsSampler() as sampler:
            report = sampler.sample({"parent": os.getpid(), **roles}, {"slot/job": tmp_path / "owner"})
        assert report["physical_available_mib"] > 0
        assert report["commit_available_mib"] == pytest.approx(report["commit_limit_mib"] - report["commit_total_mib"], abs=0.02)
        assert report["job_errors"] == {}
        assert len({item["pid"] for item in report["processes"]}) == len(report["processes"])
        worker = next(item for item in report["processes"] if item["pid"] == roles["slot/controller"])
        assert set(worker["roles"]) == {"slot/controller", "slot/job"}
        assert worker["peak_working_set_mib"] >= worker["working_set_mib"] > 0
        assert worker["peak_private_commit_mib"] >= worker["private_commit_mib"] > 0
    finally:
        child.close()


def test_docker_telemetry_limits_stats_to_owned_containers(monkeypatch):
    mine, other = "a" * 64, "b" * 64
    queries = []

    def query(endpoint, arguments, *, timeout):
        queries.append((endpoint, arguments, timeout))
        if arguments[0] == "ps":
            return f"{mine} bench\n{other} unrelated"
        return json.dumps({"ID": mine, "MemUsage": "256.25MiB / 4GiB", "CPUPerc": "99.3%"})

    monkeypatch.setattr(telemetry, "docker_query", query)
    result = telemetry.sample_docker("endpoint", {"bench"})
    assert result == [{"owner": "bench", "container_id": mine, "used_mib": 256.25, "limit_mib": 4096, "cpu_pct": 99.3}]
    assert queries[1][1][-1] == mine
    assert other not in queries[1][1]
