import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from emg_experiments import parallel_resources as resources
from emg_experiments.evidence import RunEvidence, digest, matrix, read_json
from emg_experiments.parallel import DISPATCHES, fixed_waves, schedule_parallel


SLOTS = matrix(["one", "two"], [4205, 7319, 10837], 69982026)
WAVES = fixed_waves(SLOTS)
HEALTHY_HOST = (16_000, 27_000)
REVIEWER_HOST = (12_500, 23_000)
HISTORICAL_SPEND = 0.251715


class FinishedWorker:
    def poll(self):
        return 0

    def close(self):
        pass

    def stop(self):
        pass


@pytest.fixture
def live_capacity(monkeypatch):
    state = SimpleNamespace(host=HEALTHY_HOST, guest=12_000)
    monkeypatch.setattr(resources, "host_memory", lambda: state.host)
    monkeypatch.setattr(resources, "native_cores", lambda: [
        resources.NativeCore(1 << index, 0) for index in range(5)
    ])
    monkeypatch.setattr(resources, "docker_capacity", lambda endpoint: (15_000, 4, False))
    monkeypatch.setattr(resources, "docker_guest_available_mib", lambda endpoint: state.guest)

    dataset = SimpleNamespace(recordings=lambda split: [SimpleNamespace(n_samples=50_000)])
    identity = {"cpus": 1, "memory_mb": 4096, "endpoint": "npipe:////./pipe/dockerDesktopLinuxEngine"}
    state.admission = resources.ResourceAdmission(dataset, identity, concurrency=4)
    return state


@pytest.fixture
def simulated_scheduler(tmp_path):
    started = []
    plan = {
        "stage": "formal",
        "effective_rates": {"one": {}, "two": {}},
        "configuration": {"accounting": {"compute_gross_usd_upper_per_run": 0}},
        "spending_plan": {
            "approved_gross_usd": 90,
            "prior_batches_known_gross_usd": HISTORICAL_SPEND,
            "reservations_gross_usd": {slot.run_id: 1 for slot in SLOTS},
        },
    }

    def launch(slot, dispatch):
        started.append(slot)
        evidence = RunEvidence(tmp_path / slot.run_id)
        evidence.start({**asdict(slot), "configuration_sha256": digest(plan), "parallel_dispatch": dispatch})
        evidence.event("offline_fixture_completed", {})
        evidence.finish("succeeded", cost={"gross_usd": 0})
        return FinishedWorker()

    def run(admit, *, pressure=None):
        return schedule_parallel(tmp_path, SLOTS, plan, concurrency=4, admit=admit, launch=launch,
                                 recover=lambda *args: None, pressure=pressure, poll_interval=0)

    return run, started


def assert_first_wave_preserved_and_second_refused(output):
    dispatches = read_json(output / DISPATCHES)
    assert set(dispatches) == {slot.run_id for slot in WAVES[0]}
    assert all(not (output / slot.run_id).exists() for slot in WAVES[1])
    ledger = read_json(output / "spending.json")
    assert ledger["next_run"] == WAVES[1][0].run_id
    assert ledger["active_reservations_gross_usd"] == {}
    assert ledger["total_committed_gross_usd"] == pytest.approx(HISTORICAL_SPEND)
    assert ledger["blocker"].startswith("Resource admission refused:")
    assert not ledger["draining"]
    return ledger


@pytest.mark.parametrize("decline", ["host", "guest"])
def test_mixed_wave_rechecks_after_the_final_pressure_probe(tmp_path, live_capacity, simulated_scheduler, decline):
    run, started = simulated_scheduler
    mixed_wave = WAVES[1]
    assert sum(map(resources.docker_capable, mixed_wave)) == 2
    assert len(live_capacity.admission.admit(mixed_wave)) == 4

    class Pressure:
        observation = None

        def check(self, *, force=False):
            if force and started == WAVES[0]:
                if decline == "host":
                    live_capacity.host = REVIEWER_HOST
                else:
                    live_capacity.guest = 10_239
            # This sample is above the runtime emergency floors, even when a wave cannot fit.
            return None

    result = run(live_capacity.admission.admit, pressure=Pressure())
    assert started == WAVES[0]
    assert [row["status"] for row in result] == ["succeeded"] * 4
    ledger = assert_first_wave_preserved_and_second_refused(tmp_path)
    if decline == "host":
        assert "13568 MiB" in ledger["blocker"] and "24320 MiB" in ledger["blocker"]
        assert "12500 MiB RAM" in ledger["blocker"] and "23000 MiB commit" in ledger["blocker"]
    else:
        assert "10240 MiB" in ledger["blocker"] and "10239 MiB" in ledger["blocker"]
    assert "memory_pressure" not in ledger


def test_resume_rechecks_the_next_wave_and_preserves_completed_evidence(tmp_path, live_capacity, simulated_scheduler):
    run, started = simulated_scheduler
    admission_attempts = []

    def admit(cohort):
        admission_attempts.append(list(cohort))
        if cohort == WAVES[1]:
            live_capacity.guest = 10_239
        return live_capacity.admission.admit(cohort)

    first = run(admit)
    assert started == WAVES[0]
    first_ledger = assert_first_wave_preserved_and_second_refused(tmp_path)
    assert "10239 MiB" in first_ledger["blocker"]
    prior_files = [tmp_path / DISPATCHES, tmp_path / "run_index.csv"]
    prior_files.extend(tmp_path / slot.run_id / name for slot in WAVES[0] for name in ("run.json", "events.jsonl"))
    before = {path: path.read_bytes() for path in prior_files}

    admission_attempts.clear()
    assert run(admit) == first
    assert admission_attempts and all(cohort == WAVES[1] for cohort in admission_attempts)
    assert started == WAVES[0]
    assert_first_wave_preserved_and_second_refused(tmp_path)
    assert all(path.read_bytes() == data for path, data in before.items())
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    refusals = [event for event in events if event["event"] == "cohort_resources_refused"]
    assert [event["runs"] for event in refusals] == [[slot.run_id for slot in WAVES[1]]] * 2

    live_capacity.guest = 10_240
    admitted = []

    def restored_admission(cohort):
        if not admitted or admitted[-1] != cohort:
            admitted.append(cohort)
        return live_capacity.admission.admit(cohort)

    all_results = run(restored_admission)
    assert admitted == WAVES[1:]
    assert started == SLOTS
    assert [row["status"] for row in all_results] == ["succeeded"] * 36
    final_dispatches = read_json(tmp_path / DISPATCHES)
    original_dispatches = json.loads(before[tmp_path / DISPATCHES])
    assert {run_id: final_dispatches[run_id] for run_id in original_dispatches} == original_dispatches
    assert all(path.read_bytes() == before[path] for path in prior_files[2:])
