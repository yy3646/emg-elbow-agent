from copy import deepcopy
from dataclasses import asdict
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from emg_experiments import __main__ as cli
from emg_experiments import config as settings
from emg_experiments.evidence import matrix
from emg_experiments.provider import NO_USAGE, cost_from_usage
from emg_experiments.runner import _budget_state


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def sample(version):
    return settings.config_file(CONFIGS / f"emg-experiments.vertex-v{version}.example.json")


def test_v4_keeps_the_shared_pilot_and_formal_protocol():
    prior, replacement = sample(3), sample(4)
    assert replacement["pilot"] == prior["pilot"]
    assert cli.pilot_settings(replacement) == cli.pilot_settings(prior)
    assert settings.pilot_infrastructure_retries(replacement) == settings.pilot_infrastructure_retries(prior) == 3
    for key in ("papers", "worker", "vertex_route", "accounting"):
        assert replacement[key] == prior[key]
    assert replacement["models"][0] == prior["models"][0]
    _, seeds, limits = cli.formal_settings(replacement, draft=True)
    assert cli.formal_settings(replacement, draft=True) == cli.formal_settings(prior, draft=True)
    assert (limits.max_output_tokens, limits.max_total_tokens, limits.timeout_s) == (16_384, 262_144, 3_600)
    assert (limits.max_decisions, limits.max_attempts) == (12, 3)
    assert replacement["formal"]["approved_gross_usd"] is None
    assert replacement["formal"]["freeze_file"] is None
    assert replacement["formal"]["shuffle_seed"] == prior["formal"]["shuffle_seed"]

    def layout(config):
        slots = matrix([spec.model_id for spec in settings.models(config)], seeds, config["formal"]["shuffle_seed"])
        return [{k: v for k, v in asdict(slot).items() if k != "model_id"} for slot in slots]

    assert len(layout(replacement)) == 36
    assert layout(replacement) == layout(prior)


def test_v4_full_formal_token_reservations_fit_within_ninety_dollars(monkeypatch):
    effective_rates = settings.effective_rates
    rate_ceiling = settings.rate_ceiling
    reviewed = date(2026, 12, 5)
    monkeypatch.setattr(settings, "effective_rates",
                        lambda config, specs: effective_rates(config, specs, today=reviewed))
    monkeypatch.setattr(settings, "rate_ceiling",
                        lambda card, *, today=None, require_expiry=False:
                        rate_ceiling(card, today=today or reviewed, require_expiry=require_expiry))
    config = sample(4)
    specs = settings.models(config)
    rates = settings.effective_rates(config, specs)
    assert rates["gemini-3.8-flash"]["pricing_basis"] == "conservative_non_promotional_ceiling"
    config["pilot"]["approved_gross_usd"] = 10
    config["formal"]["approved_gross_usd"] = 90
    assert settings.check_spend(config, specs, stage="pilot") == pytest.approx(3.244032)
    assert settings.check_spend(config, specs, stage="formal") == pytest.approx(77.856768)
    _, seeds, budget = cli.formal_settings(config, draft=True)
    slots = matrix([spec.model_id for spec in specs], seeds, config["formal"]["shuffle_seed"])
    reservations = {slot.run_id: settings.run_reservation(config, rates[slot.model_id], slot.condition)
                    for slot in slots}
    assert set(reservations.values()) == {2.359296, 1.966080}
    assert max(reservations.values()) <= config["formal"]["max_gross_usd_per_run"]
    plan = {"approved_gross_usd": 90, "reservations_gross_usd": reservations}
    completed = {}
    for slot in slots:
        assert _budget_state(plan, completed, next_slot=slot.run_id)["blocker"] is None
        usage = {**NO_USAGE, "output_tokens": budget.max_total_tokens, "total_tokens": budget.max_total_tokens}
        cost = cost_from_usage(usage, rates[slot.model_id])
        completed[slot.run_id] = {"status": "succeeded", "cost": cost}
    final = _budget_state(plan, completed, next_slot=None)
    assert final["blocker"] is None
    assert final["recorded_known_gross_usd"] == pytest.approx(77.856768)


@pytest.mark.parametrize("archived", ["pilot-vertex", "pilot-vertex-v2", "pilot-vertex-v3"])
def test_v4_cannot_launch_into_archived_pilot_path(monkeypatch, archived):
    monkeypatch.setattr(cli, "preflight", lambda *args, **kw: pytest.fail("Archived path reached preflight"))
    with pytest.raises(ValueError, match="pilot-vertex-v4 exclusively"):
        cli.pilot(SimpleNamespace(out=cli.OUTPUT_ROOT / archived), sample(4))


def test_approved_formal_policy_requires_strict_limits_with_bounded_retries():
    config = sample(4)
    config["formal"]["infrastructure_retries"] = 3
    with pytest.raises(ValueError, match="strict output limits"):
        cli.formal_settings(config, draft=True)
    config["formal"]["limits"]["strict_output_limit"] = True
    coverage, seeds, budget = cli.formal_settings(config, draft=True)
    assert coverage.start_index == 511 and seeds == [4205, 7319, 10837]
    assert cli.formal_infrastructure_retries(config) == 3 and budget.max_output_tokens == 16_384
    assert budget.max_total_tokens - budget.max_decisions * budget.max_output_tokens == 65_536
    with pytest.raises(ValueError, match="Record approval"):
        cli.formal_settings(config)


@pytest.fixture
def owner_approval_config():
    config = sample(4)
    config["formal"]["scoring_agreement"] = {
        "approval_role": "tasks_4_5_owner",
        "approved_by": "Tasks 4–5 owner",
        "approval_ref": "Owner approval in project conversation",
        "contract": deepcopy(settings.SCORING_CONTRACT),
        "terms": deepcopy(settings.OWNER_SCORING_TERMS),
    }
    return config


def test_formal_accepts_owner_approval_with_pending_task6_metrics(owner_approval_config):
    assert cli.formal_settings(owner_approval_config) == cli.formal_settings(owner_approval_config, draft=True)


@pytest.mark.parametrize(("key", "value", "error"), [
    ("approval_role", "unrecognized", "Unknown scoring approval role"),
    ("approval_ref", " ", "approval reference"),
    ("contract", {**settings.SCORING_CONTRACT, "first_index": 0}, "exact frozen scoring contract"),
    ("terms", {**settings.OWNER_SCORING_TERMS, "expected_prediction_rows_per_run": 800_909}, "frozen test coverage"),
    ("terms", {**settings.OWNER_SCORING_TERMS, "test_recordings": 29}, "frozen test coverage"),
    ("terms", {**settings.OWNER_SCORING_TERMS, "checkpoint_selection": "test_mae"}, "validation-only"),
    ("terms", {**settings.OWNER_SCORING_TERMS, "task6_final_metrics": {"status": "approved"}}, "pending independent"),
    ("final_metric_spec_ref", "claimed Task 6 approval", "pending independent"),
])
def test_formal_rejects_incomplete_or_changed_owner_approval(owner_approval_config, key, value, error):
    owner_approval_config["formal"]["scoring_agreement"][key] = value
    with pytest.raises(ValueError, match=error):
        cli.formal_settings(owner_approval_config)


def test_legacy_task6_approval_still_requires_final_metric_reference(owner_approval_config):
    approval = owner_approval_config["formal"]["scoring_agreement"]
    del approval["approval_role"], approval["terms"]
    with pytest.raises(ValueError, match="final metric specification reference"):
        cli.formal_settings(owner_approval_config)
    approval["final_metric_spec_ref"] = "Task 6 metric specification"
    assert cli.formal_settings(owner_approval_config)[0].start_index == 511


def test_formal_v4_requires_shared_compute_and_leaves_archived_pilot_limits_intact(monkeypatch):
    from emg_experiments import worker

    monkeypatch.setattr(worker, "DockerWorker", lambda **kwargs: kwargs)
    config = sample(4)
    config["worker"]["formal_image_id"] = "sha256:" + "2" * 64
    pilot = cli.worker_for(config)
    with pytest.raises(ValueError, match="shared formal compute"):
        cli.worker_for(config, formal=True)
    config["formal"]["compute"] = {**cli.FORMAL_COMPUTE_CEILING, "docker_image_id": "sha256:" + "1" * 64}
    formal = cli.worker_for(config, formal=True)
    assert formal == {**cli.FORMAL_COMPUTE_CEILING, "image": "sha256:" + "1" * 64, "strict_compliance": True}
    assert cli.worker_for(config) == pilot
    assert pilot["timeout_seconds"] == 120 and pilot["memory_mb"] == 512
