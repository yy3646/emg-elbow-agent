from pathlib import Path

import pytest

from emg_experiments import __main__ as cli
from emg_experiments.data import file_hash
from emg_experiments.evidence import RunEvidence, digest, write_json
from emg_experiments.provider import NO_USAGE


def _fingerprint(directory: Path) -> str:
    return digest({file.relative_to(directory).as_posix(): file_hash(file)
                   for file in directory.rglob("*") if file.is_file()})


@pytest.fixture
def old_batch(tmp_path, monkeypatch):
    root = tmp_path / "experiment-runs"
    old = root / "previous"
    old.mkdir(parents=True)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "OUTPUT_ROOT", root)
    meta = {"stage": "formal", "spending_plan": {"approved_gross_usd": 90},
            "configuration": {"accounting": {"compute_gross_usd_upper_per_run": 0}},
            "effective_rates": {"model": {"currency": "USD", "source": "test", "effective_date": "2026-12-05",
                                          "input_per_million": 2.0, "output_per_million": 8.0}}}
    write_json(old / "matrix.json", {"metadata": meta, "runs": [{"model_id": "model", "run_id": "first"}]})
    evidence = RunEvidence(old / "first")
    evidence.start({})
    evidence.event("provider_request", {"decision": 1, "http_observed": True})
    evidence.event("provider_http_dispatch", {"decision": 1, "operation": "generate_content", "attempt": 1})
    return old, evidence


def test_replacement_reconciles_receipts_without_touching_interrupted_batch(old_batch):
    old, evidence = old_batch
    usage = {**NO_USAGE, "input_tokens": 1000, "output_tokens": 1000, "total_tokens": 2000}
    evidence.event("provider_http_result", {"decision": 1, "operation": "generate_content", "attempt": 1,
                                            "http_status": 200, "usage": usage})
    fingerprint = _fingerprint(old)
    formal = {"approved_gross_usd": 89.99, "pre_amendment_batch": {"path": "experiment-runs/previous",
                                                                 "evidence_tree_sha256": fingerprint}}
    result = cli.reconciled_pre_amendment_spending(formal)
    assert result["archived_gross_by_run"] == {"first": pytest.approx(0.01)}
    assert result["overall_approved_gross_usd"] == 90 and _fingerprint(old) == fingerprint
    with pytest.raises(ValueError, match="deduct archived charges"):
        cli.reconciled_pre_amendment_spending({**formal, "approved_gross_usd": 90})
    evidence.event("irrelevant_extra_event", {})
    with pytest.raises(ValueError, match="evidence changed"):
        cli.reconciled_pre_amendment_spending(formal)


def test_replacement_blocks_when_an_archived_generation_has_no_receipt(old_batch):
    old, _ = old_batch
    formal = {"approved_gross_usd": 90, "pre_amendment_batch": {"path": "experiment-runs/previous",
                                                              "evidence_tree_sha256": _fingerprint(old)}}
    with pytest.raises(ValueError, match="Unresolved pre-amendment charges"):
        cli.reconciled_pre_amendment_spending(formal)
