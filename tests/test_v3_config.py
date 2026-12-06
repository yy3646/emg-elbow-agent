from datetime import date
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from emg_experiments import __main__ as cli
from emg_experiments import config as settings


ROOT = Path(__file__).resolve().parents[1]


def sample(version):
    return settings.config_file(ROOT / "configs" / f"emg-experiments.vertex-v{version}.example.json")


def test_v3_freezes_shared_pilot_limits_without_changing_the_fixture_or_worker():
    old, revised = sample(2), sample(3)
    proposed = cli.pilot_settings(revised)
    archived = cli.pilot_settings(old)
    assert (proposed.max_output_tokens, proposed.token_budget, proposed.timeout_s) == (16_384, 65_536, 600)
    assert proposed.token_budget - 3 * proposed.max_output_tokens == 16_384
    assert (proposed.fit_ids, proposed.holdout_ids, proposed.samples_per_recording, proposed.seed) == (
        archived.fit_ids, archived.holdout_ids, archived.samples_per_recording, archived.seed)
    assert revised["models"] == old["models"]
    assert revised["worker"] == old["worker"]
    assert revised["papers"] == old["papers"]
    assert settings.pilot_infrastructure_retries(revised) == 3
    assert settings.pilot_infrastructure_retries(old) == 0
    revised["pilot"]["infrastructure_retries"] = 4
    with pytest.raises(ValueError, match="3 additional"):
        settings.pilot_infrastructure_retries(revised)


def test_v3_pilot_and_unapproved_formal_draft_budget_at_frozen_rates(monkeypatch):
    effective_rates = settings.effective_rates
    rate_ceiling = settings.rate_ceiling
    day = date(2026, 12, 6)
    monkeypatch.setattr(settings, "effective_rates", lambda config, specs: effective_rates(config, specs, today=day))
    monkeypatch.setattr(settings, "rate_ceiling", lambda rates, *, today=None, require_expiry=False:
                        rate_ceiling(rates, today=today or day, require_expiry=require_expiry))
    config = sample(3)
    specs = settings.models(config)
    config["pilot"]["approved_gross_usd"] = 10
    assert settings.check_spend(config, specs, stage="pilot") == pytest.approx(4.718592)
    config["pilot"]["approved_gross_usd"] = 4.71
    with pytest.raises(ValueError, match="above the approved"):
        settings.check_spend(config, specs, stage="pilot")

    _, _, formal = cli.formal_settings(config, draft=True)
    assert (formal.max_output_tokens, formal.max_total_tokens, formal.timeout_s) == (16_384, 262_144, 3600)
    rates = settings.effective_rates(config, specs)
    assert [settings.run_reservation(config, rates[spec.model_id], "B2") for spec in specs] == pytest.approx(
        [2.359296, 3.932160]
    )
    assert settings.spending_upper_bound(config, specs, stage="formal") == pytest.approx(113.246208)
    with pytest.raises(ValueError, match="Approve"):
        settings.check_spend(config, specs, stage="formal")
    assert config["formal"]["freeze_file"] is None


@pytest.mark.parametrize("archived", ["pilot-vertex", "pilot-vertex-v2"])
def test_v3_pilot_rejects_archived_destinations_before_access(monkeypatch, archived):
    monkeypatch.setattr(cli, "preflight", lambda *args, **kw: pytest.fail("Archived path reached preflight"))
    with pytest.raises(ValueError, match="pilot-vertex-v3 exclusively"):
        cli.pilot(SimpleNamespace(out=cli.OUTPUT_ROOT / archived), sample(3))


def test_v3_cli_preserves_neon_throttling_and_the_fallback_recommendation(monkeypatch, capsys):
    from emg_experiments import pilot as controller

    config = sample(3)
    config["pilot"]["approved_gross_usd"] = 10
    config_path = ROOT / "configs" / "emg-experiments.vertex-v3.example.json"
    monkeypatch.setattr(cli, "Dataset", lambda *args, **kw: object())
    monkeypatch.setattr(controller, "build_fixture", lambda *args: object())
    monkeypatch.setattr(cli, "preflight", lambda *args: {"blockers": []})
    monkeypatch.setattr(cli, "_model_access", lambda *args: pytest.fail("Live adapter probed outside v3 evidence"))
    monkeypatch.setattr(cli, "checked_provider_routes", lambda *args: {"frozen": True})
    monkeypatch.setattr(cli, "worker_for", lambda *args: SimpleNamespace(preflight=lambda: {}))
    monkeypatch.setattr(cli, "check_papers", lambda *args: SimpleNamespace(identity=settings.check_papers(
        config, config_path.parent).identity))
    monkeypatch.setattr(cli, "environment", lambda *args: {})
    monkeypatch.setattr(cli, "source_hashes", lambda: {})

    def simulate(providers, *args, **kwargs):
        assert [provider.infrastructure_retries for provider in providers] == [3, 3]
        return {"qualification": {"formal_runs": 0}, "models": {
            "gemini-3.5-flash": {"availability": {"status": "available"}, "generation_status": "responded"},
            "gemini-4-neon": {"availability": {"status": "available"}, "generation_status": "generation_throttled",
                              "generation_error": "HTTP 429", "infrastructure_failures": [{"reason": "HTTP 429"}],
                              "fallback_recommendation": "Consider gemini-3.8-flash after approval."},
        }}

    monkeypatch.setattr(controller, "run_pilot", simulate)
    assert cli.pilot(SimpleNamespace(out=cli.PILOT_V3_OUTPUT, config=config_path), config) == 2
    output = json.loads(capsys.readouterr().out)
    assert output["generation_status"]["gemini-4-neon"] == "generation_throttled"
    assert output["infrastructure_failures"]["gemini-4-neon"] == [{"reason": "HTTP 429"}]
    assert "gemini-3.8-flash" in output["fallback_recommendation"]["gemini-4-neon"]
