import csv
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from emg_experiments import parallel_cli, task1
from emg_experiments.data import file_hash
from emg_experiments.evidence import RunEvidence, digest, matrix, read_json, write_json
from emg_experiments.parallel import DISPATCHES, fixed_waves, request_drain, schedule_parallel
from emg_experiments.provider import NO_USAGE

ROOT = Path(__file__).resolve().parents[1]
SLOTS = matrix(["one", "two"], [4205, 7319, 10837], 69982026)
RATES = {"input_per_million": 1.5, "output_per_million": 9, "currency": "USD",
         "source": "fixture", "effective_date": "2026-12-05"}
START_TIMEOUT = 10


@dataclass
class Resources:
    run_id: str


class Child:
    def __init__(self, process):
        self.process = process

    def poll(self):
        return self.process.poll()

    def close(self):
        self.process.wait(timeout=5)

    def stop(self):
        self.process.terminate()


WORKER = """
import json
import sys
import time
from pathlib import Path
from emg_experiments.evidence import RunEvidence, read_json

output, key, threshold, phase = sys.argv[1:]
output = Path(output)
slot = next(item for item in read_json(output / 'matrix.json')['runs'] if item['run_id'] == key)
evidence = RunEvidence(output / key)
evidence.start({**slot, 'configuration_sha256': read_json(output / 'worker-test.json')['configuration'],
                'parallel_dispatch': read_json(output / 'parallel_dispatches.json')[key]})
evidence.event('barrier', {'phase': phase})
limit = time.monotonic() + 8
while sum(phase in path.read_text() for path in output.glob('*/events.jsonl')) < int(threshold):
    if time.monotonic() > limit:
        raise RuntimeError('Workers did not overlap')
    time.sleep(0.02)
evidence.finish('succeeded', cost={'gross_usd': 0.0})
"""


def metadata(cap=90, prior=0):
    return {"stage": "formal", "effective_rates": {model: RATES for model in ("one", "two")},
            "configuration": {"accounting": {"compute_gross_usd_upper_per_run": 0}},
            "spending_plan": {"approved_gross_usd": cap, "prior_batches_known_gross_usd": prior,
                              "reservations_gross_usd": {slot.run_id: 1 for slot in SLOTS}}}


def admission(slots):
    return [Resources(slot.run_id) for slot in slots]


def schedule(output, plan, launch, **kwargs):
    return schedule_parallel(output, SLOTS, plan, admit=kwargs.pop("admit", admission), launch=launch,
                             recover=kwargs.pop("recover", lambda *args: None), poll_interval=0.02, **kwargs)


def test_frozen_pairs_and_docker_slots():
    waves = fixed_waves(SLOTS)
    assert [[slot.order for slot in wave] for wave in waves] == [
        list(range(first, first + 4)) for first in range(1, 37, 4)]
    assert [sum(slot.condition.endswith("3") for slot in wave) for wave in waves] == [0, 2, 2, 2, 2, 0, 2, 2, 0]
    with pytest.raises(ValueError, match="ranked slots"):
        fixed_waves(SLOTS[::-1])


@pytest.mark.parametrize("width", [2, 4])
def test_admission_is_reserved_before_workers_overlap_and_resume_does_not_repeat(tmp_path, width):
    output = tmp_path / "parallel"
    output.mkdir()
    plan = metadata()
    (output / "worker-test.json").write_text(json.dumps({"configuration": digest(plan)}))
    starts = []

    def launch(slot, dispatch):
        ledger = read_json(output / "spending.json")
        assert len(ledger["active_reservations_gross_usd"]) == width
        assert ledger["total_committed_gross_usd"] == width
        assert read_json(output / DISPATCHES)[slot.run_id] == dispatch
        starts.append(slot)
        phase = "first" if len(starts) <= width else "second"
        if len(starts) in (width, width * 2):
            request_drain(output)
        return Child(subprocess.Popen([sys.executable, "-EB", "-c", WORKER, str(output), slot.run_id,
                                       str(width), phase], cwd=ROOT))

    first = schedule(output, plan, launch, concurrency=width)
    assert [item["status"] for item in first] == ["succeeded"] * width
    earlier = {slot.run_id: (output / slot.run_id / "run.json").read_bytes() for slot in starts}
    assert schedule(output, plan, launch, concurrency=width) == first
    final = schedule(output, plan, launch, concurrency=width, resume_drained=True)
    assert [item["status"] for item in final] == ["succeeded"] * (2 * width)
    assert starts == SLOTS[:2 * width]
    assert all((output / key / "run.json").read_bytes() == value for key, value in earlier.items())
    with (output / "run_index.csv").open(encoding="utf-8", newline="") as stream:
        assert [row["run_id"] for row in csv.DictReader(stream)] == [slot.run_id for slot in starts]
    assert not read_json(output / "spending.json")["active_reservations_gross_usd"]


def test_budget_can_afford_one_but_cannot_admit_fixed_four_slot_cohort(tmp_path):
    output = tmp_path / "parallel"

    def must_not_start(*_):
        pytest.fail("A reservation did not fit")

    assert schedule(output, metadata(cap=5, prior=2), must_not_start, concurrency=4) == []
    assert read_json(output / DISPATCHES) == {}
    ledger = read_json(output / "spending.json")
    assert ledger["remaining_uncommitted_gross_usd"] == 3
    assert "cohort" in ledger["blocker"]


@pytest.mark.parametrize("pending", [False, True])
def test_preserves_an_interrupted_run_and_reconciles_generation_receipts(tmp_path, pending):
    output = tmp_path / "parallel"
    plan = metadata()

    def launch(slot, dispatch):
        evidence = RunEvidence(output / slot.run_id)
        evidence.start({**asdict(slot), "configuration_sha256": digest(plan), "parallel_dispatch": dispatch})
        if slot == SLOTS[0]:
            evidence.event("provider_request", {"decision": 1, "http_observed": True})
            call = {"decision": 1, "attempt": 1, "operation": "generate_content"}
            evidence.event("provider_http_dispatch", call)
            evidence.event("provider_http_result", {**call, "http_status": 200,
                           "usage": {**NO_USAGE, "input_tokens": 1000, "total_tokens": 1000}})
            if pending:
                evidence.event("provider_request", {"decision": 2, "http_observed": True})
                evidence.event("provider_http_dispatch", {**call, "decision": 2})
        else:
            request_drain(output)
            evidence.finish("succeeded", cost={"gross_usd": 0})
        return Child(subprocess.Popen([sys.executable, "-EB", "-c", "pass"]))

    final = schedule(output, plan, launch, concurrency=1)
    assert final[0]["status"] == "interrupted"
    interrupted = output / SLOTS[0].run_id / "run.json"
    saved = interrupted.read_bytes()
    ledger = read_json(output / "spending.json")
    assert ledger["recorded_known_gross_usd"] == pytest.approx(0.0015)
    if pending:
        assert len(final) == 1
        assert ledger["unresolved_runs"] == [SLOTS[0].run_id]
        assert ledger["unresolved_reservations_gross_usd"][SLOTS[0].run_id] == pytest.approx(0.9985)
        assert "Unresolved" in ledger["blocker"]
    else:
        assert len(final) == 2 and final[0]["cost"]["gross_usd"] == pytest.approx(0.0015)
    assert schedule(output, plan, launch, concurrency=1) == final
    assert interrupted.read_bytes() == saved


def test_drain_during_resource_probe_leaves_cohort_undispatched(tmp_path):
    output = tmp_path / "parallel"

    def admit(slots):
        request_drain(output)
        return admission(slots)

    def must_not_start(*_):
        pytest.fail("The coordinator admitted work after accepting the drain command")

    assert schedule(output, metadata(), must_not_start, concurrency=4, admit=admit) == []
    assert read_json(output / DISPATCHES) == {}


def test_durable_admission_survives_loss_before_launch(tmp_path):
    output = tmp_path / "parallel"

    task = """
import os
import sys
from pathlib import Path
from tests.test_parallel_scheduler import schedule, metadata
def crash(*args):
    os._exit(23)
schedule(Path(sys.argv[1]), metadata(), crash, concurrency=2)
"""
    result = subprocess.run([sys.executable, "-EB", "-c", task, str(output)], cwd=ROOT,
                            capture_output=True, timeout=START_TIMEOUT)
    assert result.returncode == 23, result.stderr
    assert set(read_json(output / DISPATCHES)) == {item.run_id for item in SLOTS[:2]}
    request_drain(output)
    recovered = []
    results = schedule(output, metadata(), lambda *_: pytest.fail("Duplicated process launch"),
                       concurrency=2, recover=lambda slot, record: recovered.append(slot))
    assert recovered == SLOTS[:2]
    assert [item["status"] for item in results] == ["interrupted", "interrupted"]
    assert all(item["cost"]["gross_usd"] == 0 for item in results)


def test_a_second_coordinator_cannot_admit_the_same_batch(tmp_path):
    output = tmp_path / "parallel"
    plan = metadata()

    def launch(slot, dispatch):
        task = """
import sys
from pathlib import Path
from tests.test_parallel_scheduler import schedule, metadata
try:
    schedule(Path(sys.argv[1]), metadata(), lambda *args: None, concurrency=1)
except ValueError as error:
    assert 'already owns' in str(error)
    raise SystemExit(23)
"""
        result = subprocess.run([sys.executable, "-EB", "-c", task, str(output)], cwd=ROOT,
                                capture_output=True, timeout=START_TIMEOUT)
        assert result.returncode == 23, result.stderr
        request_drain(output)
        evidence = RunEvidence(output / slot.run_id)
        evidence.start({**asdict(slot), "configuration_sha256": digest(plan), "parallel_dispatch": dispatch})
        evidence.finish("succeeded", cost={"gross_usd": 0})
        return Child(subprocess.Popen([sys.executable, "-EB", "-c", "pass"]))

    assert [item["status"] for item in schedule(output, plan, launch, concurrency=1)] == ["succeeded"]
    assert set(read_json(output / DISPATCHES)) == {SLOTS[0].run_id}


def test_slot_entrypoint_requires_ownership_and_wires_a_private_backend(tmp_path, monkeypatch):
    output_root = tmp_path / "experiment-runs"
    output = output_root / "parallel"
    slot = SLOTS[2]
    owner = output / "_owners" / slot.run_id
    owner.mkdir(parents=True)
    dispatch = {"resources": {"affinity_mask": 4}}
    project = "a" * 64
    config = {"vertex_route": {"project_sha256": project}}
    manifest = {
        **metadata(), "configuration": config, "execution_freeze_sha256": "frozen",
        "model_settings": {slot.model_id: {}}, "provider_routes": {}, "worker_identity": {"image_id": "pinned"},
    }
    config_path = tmp_path / "config.json"
    write_json(config_path, config)
    write_json(output / "matrix.json", {"metadata": manifest, "runs": [asdict(slot)]})
    write_json(output / DISPATCHES, {slot.run_id: dispatch})
    job = owner / "job.json"
    write_json(job, {"output": str(output), "slot": asdict(slot), "dispatch": dispatch,
                     "metadata_sha256": digest(manifest), "token_sha256": digest("owner-secret"),
                     "config_path": str(config_path), "config_sha256": file_hash(config_path)})
    cli = SimpleNamespace(ROOT=tmp_path, DATA=tmp_path / "data", OUTPUT_ROOT=output_root,
                          output_dir=lambda path, **_: path, models=lambda _: [SimpleNamespace(model_id=slot.model_id)],
                          formal_settings=lambda _: ("coverage", [], "budget"), formal_infrastructure_retries=lambda _: 3,
                          FORMAL_COMPUTE_CEILING={"cpus": 1, "memory_mb": 4096, "pids": 128, "timeout_seconds": 3600})
    recorded = []
    monkeypatch.setattr(parallel_cli, "effective_rates", lambda *args: manifest["effective_rates"])
    monkeypatch.setattr(parallel_cli, "checked_provider_routes", lambda *args: {})
    monkeypatch.setattr(parallel_cli, "check_papers", lambda *args: "frozen-paper-index")
    monkeypatch.setattr(parallel_cli, "Dataset", lambda _: "slot-dataset")
    monkeypatch.setattr(parallel_cli, "GeminiProvider", lambda *args, **kwargs: kwargs)
    monkeypatch.setattr(parallel_cli, "record_run", lambda **kwargs: recorded.append(kwargs))
    monkeypatch.setattr(task1, "create_binding", lambda **kwargs: kwargs)
    monkeypatch.delenv(parallel_cli.TOKEN_ENV, raising=False)
    with pytest.raises(ValueError, match="owning coordinator"):
        parallel_cli._slot(SimpleNamespace(job=job), cli)
    monkeypatch.setenv(parallel_cli.TOKEN_ENV, "owner-secret")
    assert parallel_cli._slot(SimpleNamespace(job=job), cli) == 0
    (run,) = recorded
    assert run["slot"] == slot and run["retriever"] == "frozen-paper-index"
    assert run["worker"].staging_root == owner / "staging"
    assert run["binding"]["native_lease"] == owner / "native" and run["binding"]["affinity_mask"] == 4
    assert run["provider"]["request_gate"].project_sha256 == project
    assert run["provider"]["infrastructure_retries"] == 3
