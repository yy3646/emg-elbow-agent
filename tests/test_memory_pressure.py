import json
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import pytest

from emg_experiments import memory_pressure, parallel
from emg_experiments.evidence import RunEvidence, digest, matrix, read_json
from emg_experiments.parallel import DISPATCHES, DRAIN_REQUEST, MEMORY_PRESSURE, schedule_parallel


def reading(physical=10_000, commit=12_000, pages_in=0, pages_out=0, pagefile=0.25):
    return {"physical_available_mib": physical, "commit_available_mib": commit,
            "pages_in_per_s": pages_in, "pages_out_per_s": pages_out, "paging_file_used_pct": pagefile}


def setup_sampler(monkeypatch, *readings):
    clock = SimpleNamespace(seconds=10)
    clock.monotonic = lambda: clock.seconds

    def advance(seconds=memory_pressure.SAMPLE_SECONDS):
        clock.seconds += seconds

    clock.sleep = advance
    samples = iter(({}, *readings))
    monkeypatch.setattr(memory_pressure, "time", clock)

    class Sampler:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def sample(self):
            return next(samples)

    monkeypatch.setattr(memory_pressure, "WindowsSampler", Sampler)
    return advance


def test_isolated_output_and_high_headroom_paging_are_not_pressure(monkeypatch):
    high = reading(pages_in=1000, pages_out=1000)
    low = reading(physical=5000, pages_in=1000, pages_out=1000)
    quiet = reading(physical=5000, pages_out=1000)
    advance = setup_sampler(monkeypatch, high, low, *(quiet,) * 6)
    with memory_pressure.LiveMemoryPressure() as pressure:
        assert pressure.check() is None
        assert pressure.observation["consecutive_pressure_samples"] == 0
        advance()
        assert pressure.check() is None
        assert pressure.observation["consecutive_pressure_samples"] == 1
        for _ in range(6):
            advance()
            assert pressure.check() is None
            assert pressure.observation["consecutive_pressure_samples"] == 0


def test_sustained_paging_latches_once_only_with_spaced_samples(monkeypatch):
    low = reading(commit=7000, pages_in=1000, pages_out=1000)
    advance = setup_sampler(monkeypatch, *(low,) * 8, reading())
    with memory_pressure.LiveMemoryPressure() as pressure:
        assert pressure.check() is None
        for _ in range(3):
            assert pressure.check(force=True) is None
        assert pressure.observation["consecutive_pressure_samples"] == 1
        for count in range(2, 5):
            advance()
            assert pressure.check() is None
            assert pressure.observation["consecutive_pressure_samples"] == count
        advance()
        blocked = pressure.check()
        assert blocked["reason"].startswith("Sustained paging")
        assert blocked["sample"]["commit_available_mib"] == 7000
        advance()
        assert pressure.check() == blocked
        assert pressure.observation["sample"]["commit_available_mib"] == 12_000
        assert pressure.observation["reason"] == blocked["reason"]


@pytest.mark.parametrize("sample", [reading(physical=4095), reading(commit=6143)])
def test_hard_floor_refuses_fresh_admission_without_paging(monkeypatch, sample):
    setup_sampler(monkeypatch, reading(), sample)
    with memory_pressure.LiveMemoryPressure() as pressure:
        assert pressure.check() is None
        assert "hard floor" in pressure.check(force=True)["reason"]


def test_required_counters_unavailable_fails_closed(monkeypatch):
    setup_sampler(monkeypatch, reading(pages_out=None))
    with memory_pressure.LiveMemoryPressure() as pressure:
        blocked = pressure.check()
        assert blocked["status"] == "paused"
        assert "unavailable" in blocked["reason"]
        assert "pages_out_per_s" in blocked["error"]


@pytest.fixture
def coordinator_fixture():
    slots = matrix(["one", "two"], [4205, 7319, 10837], 69982026)
    metadata = {"stage": "formal", "effective_rates": {"one": {}, "two": {}},
                "configuration": {"accounting": {"compute_gross_usd_upper_per_run": 0}},
                "spending_plan": {"approved_gross_usd": 90,
                                  "reservations_gross_usd": {slot.run_id: 1 for slot in slots}}}
    return slots, metadata


@dataclass
class Resources:
    run_id: str


def test_fresh_sample_before_admission_refuses_dispatch(tmp_path, coordinator_fixture):
    slots, metadata = coordinator_fixture

    class Pressure:
        observation = {"status": "monitoring", "sample": reading()}

        def check(self, *, force=False):
            if force:
                self.observation = {"status": "paused", "reason": "Memory pressure detected.",
                                    "sample": reading(physical=4000)}
                return self.observation
            return None

    def launch(*args):
        pytest.fail("A fresh reading blocked admission")

    result = schedule_parallel(tmp_path, slots, metadata, concurrency=4,
                               admit=lambda cohort: [Resources(item.run_id) for item in cohort],
                               launch=launch, recover=lambda *args: None, pressure=Pressure())
    assert result == []
    assert read_json(tmp_path / DISPATCHES) == {}
    assert read_json(tmp_path / MEMORY_PRESSURE)["sample"]["physical_available_mib"] == 4000


@pytest.mark.parametrize("mode", ["sample_pressure", "sampler_failure", "telemetry_write_failure"])
def test_live_pause_allows_admitted_cohort_to_finish(tmp_path, coordinator_fixture, monkeypatch, mode):
    slots, metadata = coordinator_fixture
    launched = []
    completed = []
    started_under_pressure = []
    telemetry_failures = []

    if mode == "telemetry_write_failure":
        original_write_json = parallel.write_json

        def write_json(path, value):
            if path.name == MEMORY_PRESSURE and launched and not telemetry_failures:
                telemetry_failures.append(path)
                raise OSError("isolated telemetry write failure")
            original_write_json(path, value)

        monkeypatch.setattr(parallel, "write_json", write_json)

    class Pressure:
        observation = {"status": "monitoring", "sample": reading()}
        paused = None
        sampled_after_launch = 0

        def check(self, *, force=False):
            if not launched:
                return None
            self.sampled_after_launch += 1
            if not started_under_pressure:
                started_under_pressure.extend(launched)
            if mode == "sampler_failure" and self.sampled_after_launch == 1:
                raise RuntimeError("lost sampling")
            if mode == "sample_pressure" and self.paused is None:
                self.paused = {"status": "paused", "reason": "Memory pressure detected.",
                               "sample": reading(physical=4000)}
                self.observation = self.paused
            else:
                self.observation = {"status": "monitoring", "sample": reading(physical=13_000)}
            return self.paused

    class Child:
        def __init__(self, slot, dispatch):
            self.slot = slot
            self.polls = 0
            self.evidence = RunEvidence(tmp_path / slot.run_id)
            self.evidence.start({**asdict(slot), "configuration_sha256": digest(metadata), "parallel_dispatch": dispatch})

        def poll(self):
            self.polls += 1
            if self.polls == 1:
                return None
            self.evidence.finish("succeeded", cost={"gross_usd": 0})
            completed.append(self.slot)
            return 0

        def close(self):
            pass

        def stop(self):
            pytest.fail("Memory pressure interrupted an admitted worker")

    def launch(slot, dispatch):
        launched.append(slot)
        return Child(slot, dispatch)

    result = schedule_parallel(tmp_path, slots, metadata, concurrency=4,
                               admit=lambda cohort: [Resources(item.run_id) for item in cohort],
                               launch=launch, recover=lambda *args: None, poll_interval=0, pressure=Pressure())
    assert started_under_pressure == launched == completed == slots[:4]
    assert [item["status"] for item in result] == ["succeeded"] * 4
    assert not (tmp_path / DRAIN_REQUEST).exists()
    assert set(read_json(tmp_path / DISPATCHES)) == {item.run_id for item in slots[:4]}
    ledger = read_json(tmp_path / "spending.json")
    assert ledger["memory_pressure"]["status"] == "paused"
    if mode == "telemetry_write_failure":
        assert len(telemetry_failures) == 1
        assert "publish live memory telemetry" in ledger["memory_telemetry_write_error"]
    elif mode == "sample_pressure":
        assert ledger["memory_pressure"]["sample"]["physical_available_mib"] == 4000
    assert ledger["next_run"] == slots[4].run_id
    assert not ledger["active_reservations_gross_usd"]
    memory = read_json(tmp_path / MEMORY_PRESSURE)
    assert memory["active_runs"] == []
    assert memory["sample"]["physical_available_mib"] == 13_000
    assert memory["reason"] == ledger["memory_pressure"]["reason"]
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    pauses = [event for event in events if event["event"] == "coordinator_memory_paused"]
    assert len(pauses) == 1 and pauses[0]["active_runs"] == [item.run_id for item in slots[:4]]
