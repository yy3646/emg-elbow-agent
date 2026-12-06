import shutil
import stat
import subprocess
import sys
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from emg_experiments import parallel_cli, parallel_resources
from emg_experiments.config import VERTEX_V4
from emg_experiments.data import file_hash
from emg_experiments.evidence import RunEvidence, RunSlot, digest, exclusive_directory, matrix, read_json, write_json
from emg_experiments.parallel_cli import _handoff, _serial_interlock, _serial_inventory, _tree_sha256
from emg_experiments.provider import NO_USAGE


FREEZE_SHA = "a" * 64
GROSS = 0.01
ROOT = Path(__file__).resolve().parents[1]
SHUFFLE_SEED = 69982026


def test_original_and_parallel_coordinators_share_one_process_lock(tmp_path):
    directory = tmp_path / "serial"
    code = """
import sys
from pathlib import Path
from emg_experiments.evidence import exclusive_directory
from emg_experiments.parallel_cli import _serial_interlock

acquire = _serial_interlock if sys.argv[2] == 'parallel' else exclusive_directory
try:
    with acquire(Path(sys.argv[1])):
        pass
except ValueError as exc:
    print(exc)
    raise SystemExit(2)
"""

    def contender(mode):
        return subprocess.run([sys.executable, "-B", "-c", code, str(directory), mode], cwd=ROOT,
                              capture_output=True, text=True, timeout=15)

    with exclusive_directory(directory):
        blocked = contender("parallel")
        assert blocked.returncode == 2 and "original serial coordinator" in blocked.stdout, blocked.stderr
    with _serial_interlock(directory):
        blocked = contender("serial")
        assert blocked.returncode == 2 and "already owns" in blocked.stdout, blocked.stderr
    released = contender("parallel")
    assert released.returncode == 0, released.stderr


def test_interlock_never_creates_or_changes_the_lock_file(tmp_path):
    directory = tmp_path / "serial"
    directory.mkdir()
    lock = directory / ".scheduler.lock"
    with pytest.raises(FileNotFoundError), _serial_interlock(directory):
        pytest.fail("A missing original scheduler lock must block parallel execution")
    assert not lock.exists()
    lock.write_bytes(b"\0old-lock-content")
    lock.chmod(stat.S_IREAD)
    try:
        previous = lock.stat()
        with _serial_interlock(directory):
            pass
        assert lock.read_bytes() == b"\0old-lock-content"
        assert lock.stat().st_mtime_ns == previous.st_mtime_ns
    finally:
        lock.chmod(stat.S_IREAD | stat.S_IWRITE)


def _generation(evidence, *, received=True):
    dispatch = {"decision": 1, "attempt": 1, "operation": "generate_content"}
    evidence.event("provider_request", {"decision": 1, "http_observed": True})
    evidence.event("provider_http_dispatch", dispatch)
    if received:
        usage = {**NO_USAGE, "input_tokens": 1000, "output_tokens": 1000, "total_tokens": 2000}
        evidence.event("provider_http_result", {**dispatch, "http_status": 200, "usage": usage})


@pytest.fixture
def serial_evidence(tmp_path):
    directory = tmp_path / "serial"
    with exclusive_directory(directory):
        pass
    slots = [asdict(slot) for slot in matrix(["model-a", "model-b"], [11, 12, 13], SHUFFLE_SEED)]
    rates = {model: {"currency": "USD", "source": "offline", "effective_date": "2026-12-05",
                     "input_per_million": 2, "output_per_million": 8} for model in ("model-a", "model-b")}
    baseline = {
        "two_model_schedule": slots, "configuration": {"rates": rates},
        "reservations_gross_usd": {slot["run_id"]: 2 for slot in slots}, "approved_gross_usd": 89.97,
        "development_inputs": {"train.csv": "dev-hash"}, "test_emg_input_hashes": {"emg.csv": "emg-hash"},
        "pilot_manifest_sha256": "pilot-hash", "source_hashes": {"workflow.py": "workflow-hash"},
    }
    meta = {
        "stage": "formal", "formal_freeze_sha256": FREEZE_SHA, "effective_rates": rates,
        "configuration": {"accounting": {"compute_gross_usd_upper_per_run": 0}},
        "dataset_inputs": baseline["development_inputs"] | baseline["test_emg_input_hashes"],
        "pilot_manifest_sha256": baseline["pilot_manifest_sha256"], "source_hashes": baseline["source_hashes"],
        "spending_plan": {key: baseline[key] for key in ("approved_gross_usd", "reservations_gross_usd")},
    }
    write_json(directory / "matrix.json", {"metadata": meta, "runs": slots})
    for slot, status, validation in zip(slots[:3], ("succeeded", "failed", "running"), (999, 0, 0.01), strict=True):
        evidence = RunEvidence(directory / slot["run_id"])
        evidence.start({**slot, "configuration_sha256": digest(meta), "validation_mae": validation})
        _generation(evidence)
        if status != "running":
            evidence.finish(status, cost={"gross_usd": GROSS})
    return directory, baseline


def test_serial_inventory_preserves_started_ranks_without_scoring(serial_evidence):
    directory, baseline = serial_evidence
    original = _tree_sha256(directory)
    succeeded, failed, running, undispatched = (slot["run_id"] for slot in baseline["two_model_schedule"][:4])

    charges, retained = _serial_inventory(directory, baseline, FREEZE_SHA)

    assert list(retained) == [succeeded, failed, running]
    assert undispatched not in retained and not (directory / undispatched).exists()
    assert charges == {run_id: pytest.approx(GROSS) for run_id in retained}
    assert [(result["status"], result["validation_mae"]) for result in retained.values()] == [
        ("succeeded", 999), ("failed", 0), ("interrupted", 0.01),
    ]
    provenance = retained[running]["serial_provenance"]
    assert provenance["original_status"] == "running" and provenance["formal_freeze_sha256"] == FREEZE_SHA
    assert read_json(directory / running / "run.json")["status"] == "running"
    assert _tree_sha256(directory) == original


@pytest.mark.parametrize(("scenario", "error"), [
    ("unknown", "Unresolved serial billing"), ("disagreement", "Serial manifest and journal billing disagree"),
])
def test_serial_inventory_blocks_unreconciled_spending(serial_evidence, scenario, error):
    directory, baseline = serial_evidence
    chargeable = RunEvidence(directory / baseline["two_model_schedule"][0]["run_id"])
    if scenario == "unknown":
        chargeable.event("provider_http_dispatch", {"decision": 1, "attempt": 2, "operation": "generate_content"})
    else:
        chargeable.update({**read_json(chargeable.manifest), "cost": {"gross_usd": 0}})
    original = _tree_sha256(directory)

    with pytest.raises(ValueError, match=error):
        _serial_inventory(directory, baseline, FREEZE_SHA)

    assert _tree_sha256(directory) == original


def test_handoff_checks_copy_and_carries_all_past_spending(serial_evidence, tmp_path):
    serial, baseline = serial_evidence
    isolated = tmp_path / "isolated"
    archive = isolated / "serial-copy"
    shutil.copytree(serial, archive)
    prior = isolated / "earlier"
    prior.mkdir()
    (prior / "earlier-evidence.txt").write_text("frozen historical receipts", encoding="utf-8")
    baseline["pre_amendment_spending"] = {"overall_approved_gross_usd": 90, "archived_gross_usd": 0.03,
                                         "evidence_tree_sha256": _tree_sha256(prior)}
    cli = SimpleNamespace(ROOT=isolated, output_dir=lambda path, **_: path.resolve())
    inputs = (baseline, {"freeze_sha256": FREEZE_SHA}, serial, archive, prior, "offline approval")
    original = _tree_sha256(serial)

    continuation = _handoff(cli, "continuation", *inputs)
    fresh = _handoff(cli, "fresh", *inputs)

    ranks = [slot["run_id"] for slot in baseline["two_model_schedule"]]
    assert continuation["scheduled_run_ids"] == ranks[3:] and list(continuation["retained_runs"]) == ranks[:3]
    assert fresh["scheduled_run_ids"] == ranks and fresh["retained_runs"] == {}
    assert continuation["serial_known_gross_by_run"] == fresh["serial_known_gross_by_run"]
    assert sum(fresh["serial_known_gross_by_run"].values()) == pytest.approx(0.03)
    assert fresh["earliest_archived_known_gross_usd"] == 0.03 and fresh["overall_approved_gross_usd"] == 90
    assert _tree_sha256(serial) == original
    baseline["pre_amendment_spending"]["overall_approved_gross_usd"] = 72.03
    with pytest.raises(ValueError, match="exceed the original overall approval"):
        _handoff(cli, "fresh", *inputs)
    (archive / "unreviewed-change.txt").write_text("changed copy", encoding="utf-8")
    with pytest.raises(ValueError, match="isolated archive differs"):
        _handoff(cli, "continuation", *inputs)


def test_fresh_proposal_binds_history_and_remains_non_executable(serial_evidence, tmp_path, monkeypatch):
    serial, baseline = serial_evidence
    isolated = tmp_path / "isolated"
    archive = isolated / "serial-copy"
    shutil.copytree(serial, archive)
    prior = isolated / "earlier"
    prior.mkdir()
    (prior / "receipts.txt").write_text("reconciled earlier charges", encoding="utf-8")
    baseline["pre_amendment_spending"] = {"overall_approved_gross_usd": 90, "archived_gross_usd": 0.03,
                                         "evidence_tree_sha256": _tree_sha256(prior)}
    baseline["environment"] = {"packages": {}, "python": "synthetic Python"}
    slots = [RunSlot(**row) for row in baseline["two_model_schedule"]]
    cli = SimpleNamespace(ROOT=isolated, DATA=isolated / "data", output_dir=lambda path, **_: path.resolve(),
                          show=lambda result: None)
    for key, value in {
        "_baseline": lambda *args: (baseline, None, None, slots, None, None),
        "Dataset": lambda path: SimpleNamespace(input_hashes=lambda: baseline["development_inputs"] |
                                                                     baseline["test_emg_input_hashes"]),
        "verify_no_test_targets": lambda *args: {},
        "environment": lambda root: baseline["environment"],
        "resource_policy": lambda dataset: {},
        "sys": SimpleNamespace(prefix=str(isolated / ".venv")),
    }.items():
        monkeypatch.setattr(parallel_cli, key, value)
    config, pilot, freeze, source, output = (isolated / name for name in
                                             ("config.json", "pilot.json", "proposal.json", "source.zip", "fresh"))
    write_json(config, {"formal": {"freeze_sha256": FREEZE_SHA}})
    write_json(pilot, {})
    parser = ArgumentParser()
    parallel_cli.add_arguments(parser.add_subparsers())
    args = parser.parse_args(["parallel-plan", "--draft-of", "fresh", "--concurrency", "2",
                              "--config", str(config), "--pilot-report", str(pilot), "--out", str(output),
                              "--freeze", str(freeze), "--source-archive", str(source), "--serial-out", str(serial),
                              "--serial-evidence", str(archive), "--prior-evidence", str(prior)])

    args.approval_ref = "approval belongs in a separately approved freeze"
    with pytest.raises(ValueError, match="without an approval reference"):
        parallel_cli._plan(args, cli)
    args.approval_ref = None
    assert parallel_cli._plan(args, cli) == 0
    frozen = read_json(freeze)
    assert frozen["mode"] == "draft" and frozen["draft_of"] == "fresh"
    assert len(frozen["handoff"]["scheduled_run_ids"]) == 36 and frozen["handoff"]["retained_runs"] == {}
    assert frozen["handoff"]["approval_ref"] is None
    assert sum(frozen["handoff"]["serial_known_gross_by_run"].values()) == pytest.approx(0.03)
    assert frozen["handoff"]["serial_evidence_sha256"] == _tree_sha256(archive, exclude_lock=True)
    with pytest.raises(ValueError, match="approved fresh or continuation execution freeze"):
        parallel_cli._load_execution(SimpleNamespace(freeze=freeze, freeze_sha256=file_hash(freeze),
                                                     allow_gemini=True), cli)
    assert not output.exists()


def test_capacity_reports_both_cohort_refusals_and_existing_docker_work(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    write_json(config, {"protocol": VERTEX_V4, "formal": {"shuffle_seed": SHUFFLE_SEED}})
    dataset = object()
    identity = {"endpoint": "local-test"}
    output = []
    checked = []

    class Admission:
        dataset_mib = 502

        def __init__(self, observed_dataset, observed_identity, *, concurrency):
            assert observed_dataset is dataset and observed_identity == identity and concurrency == 4

        def admit(self, cohort):
            checked.append(cohort)
            if any(map(parallel_cli.docker_capable, cohort)):
                raise RuntimeError("Other containers are active")
            raise RuntimeError("Available RAM is below reserve")

    cli = SimpleNamespace(ROOT=tmp_path, DATA=tmp_path / "data", show=output.append,
                          formal_settings=lambda config, *, draft: (None, [11, 12, 13], None),
                          models=lambda config: [SimpleNamespace(model_id=model) for model in ("model-a", "model-b")],
                          worker_for=lambda config, *, formal: SimpleNamespace(preflight=lambda: identity))
    monkeypatch.setattr(parallel_cli, "ResourceAdmission", Admission)
    monkeypatch.setattr(parallel_cli, "Dataset", lambda path: dataset)
    monkeypatch.setattr(parallel_cli, "docker_capacity", lambda endpoint: (16000, 12, True))
    monkeypatch.setattr(parallel_resources, "host_requirements", lambda count, containers, buffers:
                        (count * 4000 + containers * buffers, count * 6000), raising=False)
    assert parallel_cli._capacity(SimpleNamespace(config=config, concurrency=4), cli) == 2
    assert [len(cohort) for cohort in checked] == [4, 4]
    report, = output
    assert report["cohorts"]["all_native"]["blocker"] == "Available RAM is below reserve"
    assert report["cohorts"]["docker_capable"]["blocker"] == "Other containers are active"
    assert report["cohorts"]["docker_capable"]["docker_slots"] == 2
    assert report["cohorts"]["docker_capable"]["host_required_physical_mib"] == 17004
    assert report["cohorts"]["docker_capable"]["host_required_commit_mib"] == 24000
    assert report["docker_guest"]["active_containers"] and report["workers_started"] == report["generation_calls"] == 0
