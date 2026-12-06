import subprocess
import sys
from pathlib import Path

import pytest

from emg_experiments.evidence import RunEvidence, matrix, read_json
from emg_experiments.provider import NO_USAGE
from emg_experiments.runner import _account


ROOT = Path(__file__).resolve().parents[1]
SLOTS = matrix(["unit"], [9], 9)[:3]

SCHEDULER_PROCESS = """
import os
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from emg_experiments import __main__ as cli, runner
from emg_experiments.data import Coverage
from emg_experiments.evidence import RunEvidence, matrix, write_json
from emg_experiments.provider import ModelSpec, NO_USAGE

output = Path(sys.argv[1])
scenario, phase = sys.argv[2:]
slots = matrix(["unit"], [9], 9)[:3]
rates = {"unit": {"currency": "USD", "source": "test", "effective_date": "2026-12-05",
                  "input_per_million": 1.5, "output_per_million": 9.0}}
config_path = output.parent / "offline-formal-config.json"
if phase == "start":
    write_json(config_path, {"formal": {"approved_gross_usd": 0.50, "shuffle_seed": 9},
                             "accounting": {"compute_gross_usd_upper_per_run": 0}})

def execute(slot):
    if phase != "start":
        assert slot == slots[2] and phase == "resume"
    evidence = RunEvidence(output / slot.run_id)
    evidence.start(asdict(slot))
    if slot != slots[1]:
        return evidence.finish("succeeded", cost={"gross_usd": 0.10 if slot == slots[0] else 0.0})
    evidence.event("provider_request", {"decision": 1, "http_observed": True})
    dispatch = {"decision": 1, "attempt": 1,
                "operation": "count_tokens" if scenario == "pre_count" else "generate_content"}
    evidence.event("provider_http_dispatch", dispatch)
    if scenario == "rejected":
        evidence.event("provider_http_result", {**dispatch, "http_status": 429, "usage": NO_USAGE})
    elif scenario in ("response", "retry", "pending_after_response"):
        usage = {**NO_USAGE, "input_tokens": 100, "output_tokens": 50, "reasoning_tokens": 50, "total_tokens": 200}
        if scenario == "retry":
            evidence.event("provider_http_result", {**dispatch, "http_status": 429, "usage": NO_USAGE})
            dispatch["attempt"] = 2
            evidence.event("provider_http_dispatch", dispatch)
        evidence.event("provider_http_result", {**dispatch, "http_status": 200, "usage": usage})
        if scenario == "pending_after_response":
            evidence.event("provider_usage", {"decision": 1, "usage": usage})
            evidence.event("provider_request", {"decision": 2, "http_observed": True})
            evidence.event("provider_http_dispatch", {**dispatch, "decision": 2})
    os._exit(23)

# Run the production formal CLI, including parsing, the spending plan and scheduler.
# Inject only local fixtures and the simulated execution boundary before entering main.
cli.OUTPUT_ROOT = output.parent
cli.GeminiProvider = lambda *a, **k: object()
runner.record_run = lambda *, slot, **kwargs: execute(slot)
cli.preflight = lambda args, config: {"blockers": []}
cli.formal_settings = lambda config: (Coverage(511), [9], object())
cli.qualified = lambda *a, **k: ({"pilot_manifest_sha256": "offline",
    "models": {"unit": {"sessions": [{"status": "succeeded", "model_versions": ["unit"]}]}}}, [ModelSpec("unit")])
cli.Dataset = lambda *a, **k: SimpleNamespace(input_hashes=lambda: {})
cli.check_spend = lambda *a, **k: 0.50
cli.effective_rates = lambda *a, **k: rates
cli.checked_provider_routes = lambda *a, **k: {}
cli.check_papers = lambda *a, **k: SimpleNamespace(identity=ModelSpec("unit"))
cli.worker_for = lambda *a, **k: SimpleNamespace(preflight=lambda: {})
cli.task1_for = lambda *a, **k: SimpleNamespace(registry=ModelSpec("unit"))
cli.matrix = lambda *a, **k: slots
cli.run_reservation = lambda *a, **k: 0.20
cli.environment = lambda *a, **k: {}
cli.source_hashes = lambda: {}
sys.argv = ["emg_experiments", "formal", "--config", str(config_path),
            "--pilot-report", str(output.parent / "unused-report.json"), "--allow-gemini", "--out", str(output)]
raise SystemExit(cli.main())
"""


def _invoke_scheduler(output, scenario, phase):
    return subprocess.run([sys.executable, "-B", "-c", SCHEDULER_PROCESS, str(output), scenario, phase],
                          cwd=ROOT, text=True, capture_output=True, timeout=20)


@pytest.mark.parametrize(("scenario", "gross"), [
    ("pre_count", 0.0),
    ("rejected", 0.0),
    ("response", 0.00105),
    ("retry", 0.00105),
    ("pending", None),
    ("pending_after_response", None),
])
def test_resume_in_new_process_reconciles_durable_dispatches(tmp_path, scenario, gross):
    output = tmp_path / "resume"
    crash = _invoke_scheduler(output, scenario, "start")
    assert crash.returncode == 23, crash.stderr
    completed_path = output / SLOTS[0].run_id / "run.json"
    saved_completion = completed_path.read_bytes()
    interrupted_path = output / SLOTS[1].run_id / "run.json"
    assert read_json(interrupted_path)["status"] == "running"
    resume = _invoke_scheduler(output, scenario, "resume")
    assert resume.returncode == 1, resume.stderr
    interrupted = read_json(interrupted_path)
    assert interrupted["status"] == "interrupted"
    charge = interrupted["cost"]["gross_usd"]
    assert charge == (pytest.approx(gross) if gross is not None else None)
    if scenario == "pending_after_response":
        assert interrupted["cost"]["gemini"]["known_gross_usd_estimate"] == pytest.approx(0.00105)
    ledger = read_json(output / "spending.json")
    assert ledger["unresolved_runs"] == ([SLOTS[1].run_id] if gross is None else [])
    assert bool(ledger["blocker"]) == (gross is None)
    assert (output / SLOTS[2].run_id / "run.json").is_file() == (gross is not None)
    saved_interruption = interrupted_path.read_bytes()
    recheck = _invoke_scheduler(output, scenario, "recheck")
    assert recheck.returncode == 1, recheck.stderr
    assert interrupted_path.read_bytes() == saved_interruption
    assert completed_path.read_bytes() == saved_completion


def test_incomplete_receipt_still_blocks_generation_cost_reconciliation(tmp_path):
    evidence = RunEvidence(tmp_path / "incomplete")
    evidence.start({})
    evidence.event("provider_request", {"decision": 1, "http_observed": True})
    evidence.event("provider_http_dispatch", {"decision": 1, "attempt": 1, "operation": "generate_content"})
    with evidence.events.open("ab") as stream:
        stream.write(b'{"event":"provider_http_result","http_status":')
    metadata = {"stage": "formal", "configuration": {"accounting": {"compute_gross_usd_upper_per_run": 0}}}
    result = evidence.reconcile(account=lambda: _account(evidence, metadata, None))
    assert result["event_log_incomplete"] and result["billing_reconciliation"]["malformed_event_log"]
    assert result["billing_reconciliation"]["pending_generation_dispatches"] == [{"decision": 1, "attempt": 1}]
    assert result["status"] == "interrupted" and result["cost"]["gross_usd"] is None


def test_local_retrieval_timeout_keeps_formal_accounting_known(tmp_path):
    evidence = RunEvidence(tmp_path / "timeout")
    evidence.start({})
    evidence.event("provider_request", {"decision": 1, "http_observed": True})
    evidence.event("provider_usage", {"decision": 1, "usage": NO_USAGE})
    evidence.event("retrieval_failed", {"failure_class": "local_retrieval_timeout", "usage": {"gross_usd": 0.0}})
    metadata = {"stage": "formal", "configuration": {"accounting": {"compute_gross_usd_upper_per_run": 0}}}
    result = _account(evidence, metadata, None)
    assert result["cost"]["gross_usd"] == 0
    assert result["cost"]["retrieval_gross_usd"] == 0
