from dataclasses import asdict
from pathlib import Path

import pytest

from emg_experiments.data import (Coverage, Dataset, Recording, check_keys, create_synthetic_dataset,
                                  validation_mae)
from emg_experiments.evidence import RunEvidence, atomic_text, matrix, read_json
from emg_experiments.provider import NO_USAGE
from emg_experiments.runner import _account, schedule
from emg_experiments.synthetic_worker import ReviewedSyntheticWorker


def test_manifest_keeps_official_whole_recording_split_and_never_opens_targets(monkeypatch, tmp_path):
    original_open = Path.open
    official_root = Path(__file__).resolve().parents[1] / "data"

    def guarded(self, *args, **kwargs):
        assert "test/targets" not in self.as_posix()
        assert not self.is_relative_to(official_root / "test")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    dataset = Dataset(official_root)
    assert [len(dataset.recordings(name)) for name in ("train", "validation", "test")] == [24, 6, 30]
    assert {row["split"] for row in dataset.dev_manifest()} == {"train", "validation"}
    assert all(not any("file" in key for key in row) for row in dataset.dev_manifest())
    with pytest.raises(ValueError, match="train split"):
        dataset.load_train(dataset.recordings("test")[0])
    synthetic = create_synthetic_dataset(tmp_path / "synthetic")
    rec = synthetic.recordings("test")[0]
    assert len(synthetic.load_test_emg(rec)) == rec.n_samples


def test_development_dataset_does_not_resolve_or_hash_any_test_path(monkeypatch):
    original = Dataset._input_path

    def guarded(self, recording):
        assert recording.split in ("train", "validation")
        return original(self, recording)

    monkeypatch.setattr(Dataset, "_input_path", guarded)
    dataset = Dataset(Path(__file__).resolve().parents[1] / "data", splits=("train", "validation"))
    assert len(dataset.input_hashes()) == 30
    with pytest.raises(ValueError, match="outside this dataset's allowlist"):
        dataset.recordings("test")


def test_formal_freeze_hashes_only_allowlisted_test_inputs(monkeypatch):
    official_root = Path(__file__).resolve().parents[1] / "data"
    original_open = Path.open

    def guarded(self, *args, **kwargs):
        assert self == official_root / "manifest.csv" or self.parent == official_root / "test" / "inputs"
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    dataset = Dataset(official_root, splits=("test",))
    hashes = dataset.input_hashes()
    assert len(hashes) == 30 and all(key.startswith("test/inputs/") for key in hashes)
    assert sum(record.n_samples - 511 for record in dataset.recordings("test")) == 800_910


def test_formal_billing_counts_logical_usage_once_after_http_retry(tmp_path):
    evidence = RunEvidence(tmp_path / "test-run")
    evidence.start({})
    usage = {**NO_USAGE, "input_tokens": 100, "output_tokens": 80, "reasoning_tokens": 20, "total_tokens": 200}
    evidence.event("provider_request", {"decision": 1})
    evidence.event("provider_http_result", {"decision": 1, "http_status": 429, "usage": NO_USAGE})
    evidence.event("provider_http_result", {"decision": 1, "http_status": 200, "usage": usage})
    evidence.event("provider_usage", {"decision": 1, "usage": usage})
    rates = {"currency": "USD", "source": "test", "effective_date": "2026-12-05",
             "input_per_million": 1.5, "output_per_million": 9.0}
    result = _account(evidence, {"stage": "formal", "configuration": {
        "accounting": {"compute_gross_usd_upper_per_run": 0}}}, rates)
    assert result["usage"] == usage
    assert result["cost"]["gross_usd"] == pytest.approx((100 * 1.5 + 100 * 9) / 1_000_000)


def record(name, length, load=0):
    return Recording(name, "validation", 1, load, length, "", "", "")


def test_validation_mae_weights_recordings_equally_within_load_and_overall():
    short = (record("short", 1), [10], [0])
    long = (record("long", 3), [0, 0, 0], [0, 0, 0])
    heavy = (record("heavy", 1, 2270), [2], [0])
    assert validation_mae([short, long, heavy], Coverage(0)) == {"mae": 4, "by_load": {"0": 5, "2270": 2}}


@pytest.mark.parametrize(("rows", "error"), [
    ([("unknown", 0, 1), ("id", 1, 2)], "Unexpected"),
    ([("id", 0, 1), ("id", 0, 2)], "Duplicate"),
    ([("id", 1, 1)], "Missing"),
    ([("id", 0, float("inf")), ("id", 1, 1)], "finite"),
    ([("id", -1, 1), ("id", 0, 2)], "Unexpected"),
])
def test_export_rejects_wrong_duplicate_missing_or_nonfinite_rows(rows, error):
    with pytest.raises(ValueError, match=error):
        check_keys(rows, [record("id", 2)], Coverage(0))


@pytest.mark.parametrize(("model_ids", "count"), [([], 0), (["first"], 18), (["first", "second"], 36)])
def test_matrix_preserves_condition_order_and_seed_parity(model_ids, count):
    slots = matrix(model_ids, [17, 27, 37], 51)
    assert len(slots) == count
    assert slots == matrix(model_ids, [17, 27, 37], 51)
    for repetition in range(1, 4):
        cell_orders = []
        for model in model_ids:
            runs = [item for item in slots if item.model_id == model and item.repetition == repetition]
            assert {item.seed for item in runs} == {7 + repetition * 10}
            assert {item.condition for item in runs} == {"A1", "A2", "A3", "B1", "B2", "B3"}
            cell_orders.append([item.condition for item in runs])
        assert len(set(map(tuple, cell_orders))) <= 1


def test_restart_preserves_interrupted_and_failed_slots_and_uses_frozen_identity(tmp_path):
    slots = matrix(["unit"], [9], 9)[:3]
    output = tmp_path / "runs"
    executed = []

    def fail_after_start(slot):
        executed.append(slot.run_id)
        evidence = RunEvidence(output / slot.run_id)
        evidence.start(asdict(slot))
        if slot == slots[1]:
            evidence.event("attempt_started", {"attempt": 1})
            raise KeyboardInterrupt
        return evidence.finish("failed", seconds=0.1, reason="test failure")

    with pytest.raises(KeyboardInterrupt):
        schedule(output, slots, {"fake": True}, fail_after_start)
    outcomes = schedule(output, slots, {"fake": True}, fail_after_start)
    assert [item["status"] for item in outcomes] == ["failed", "interrupted", "failed"]
    assert executed == [slot.run_id for slot in slots]
    assert read_json(output / slots[1].run_id / "run.json")["cost"]["status"] == "unknown_after_interruption"
    assert "attempt_started" in (output / slots[1].run_id / "events.jsonl").read_text()
    with pytest.raises(ValueError, match="different frozen identity"):
        schedule(output, slots, {"fake": False}, fail_after_start)


def test_paired_model_order_is_counterbalanced_without_changing_model_indices():
    slots = matrix(["first", "second"], [17, 27, 37], 51)
    for repetition in range(1, 4):
        runs = [slot for slot in slots if slot.repetition == repetition]
        assert {slot.model_id: sum(item.model_id == slot.model_id for item in runs[::2])
                for slot in runs[::2]} == {"first": 3, "second": 3}
        for first, second in zip(runs[::2], runs[1::2], strict=True):
            assert first.condition == second.condition and first.seed == second.seed
            assert first.model_id != second.model_id
        assert all(slot.run_id.split("-")[1] == ("1" if slot.model_id == "first" else "2") for slot in runs)


@pytest.mark.parametrize("outcome", ["known", "unknown", "interrupted"])
def test_cumulative_spending_survives_failed_slots_and_resume(tmp_path, outcome):
    slots = matrix(["unit"], [9], 9)[:2]
    output = tmp_path / "formal"
    metadata = {"spending_plan": {"approved_gross_usd": 1.0,
                                  "reservations_gross_usd": {slot.run_id: .75 for slot in slots}}}
    executed = []

    def execute(slot):
        executed.append(slot.run_id)
        evidence = RunEvidence(output / slot.run_id)
        evidence.start(asdict(slot))
        if outcome == "interrupted":
            raise KeyboardInterrupt
        return evidence.finish("failed", cost={"gross_usd": .5 if outcome == "known" else None})

    if outcome == "interrupted":
        with pytest.raises(KeyboardInterrupt):
            schedule(output, slots, metadata, execute)
    else:
        schedule(output, slots, metadata, execute)
    result = schedule(output, slots, metadata, execute)
    assert executed == [slots[0].run_id] and len(result) == 1
    ledger = read_json(output / "spending.json")
    assert ledger["next_run"] == slots[1].run_id
    assert ledger["recorded_known_gross_usd"] == (.5 if outcome == "known" else 0)
    assert ledger["unresolved_runs"] == ([] if outcome == "known" else [slots[0].run_id])
    assert ledger["blocker"]
    for changed in (
        {**metadata, "provider_routes": {"course": "changed"}},
        {**metadata, "effective_rates": {"unit": "changed"}},
        {"spending_plan": {**metadata["spending_plan"], "approved_gross_usd": 5.0}},
    ):
        with pytest.raises(ValueError, match="different frozen identity"):
            schedule(output, slots, changed, execute)


def test_finished_matrix_restart_leaves_the_complete_index_untouched(tmp_path, monkeypatch):
    slots = matrix(["unit"], [9], 9)[:2]
    output = tmp_path / "runs"

    def finish(slot):
        evidence = RunEvidence(output / slot.run_id)
        evidence.start(asdict(slot))
        return evidence.finish("succeeded")

    schedule(output, slots, {"fake": True}, finish)
    index = output / "run_index.csv"
    original = index.read_bytes()

    def fail_if_replaced(self, target):
        pytest.fail(f"Finished matrix attempted to replace {target}")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_if_replaced)
        schedule(output, slots, {"fake": True}, lambda slot: pytest.fail(f"Unexpected fit for {slot.run_id}"))
    assert index.read_bytes() == original


def test_atomic_publish_retries_a_windows_sharing_violation(tmp_path, monkeypatch):
    original_replace = Path.replace
    attempts = []

    def replace(self, target):
        attempts.append(target)
        if len(attempts) == 1:
            error = PermissionError("Temporary sharing violation")
            error.winerror = 32
            raise error
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    path = tmp_path / "index.csv"
    with atomic_text(path) as output:
        output.write("finished\n")
    assert attempts == [path, path]
    assert path.read_text(encoding="utf-8") == "finished\n"


def test_reviewed_worker_refuses_modified_model_source(tmp_path):
    data = create_synthetic_dataset(tmp_path / "data")
    item = data.load_train(data.recordings("train")[0])
    with pytest.raises(ValueError, match="exact reviewed offline source"):
        ReviewedSyntheticWorker().fit("def fit(data, seed): pass", [item], tmp_path / "out",
                                      seed=1, timeout_seconds=5)
    assert not (tmp_path / "out").exists()
