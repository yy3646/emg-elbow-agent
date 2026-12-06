import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from emg_experiments.config import VERTEX_V3, VERTEX_V4
from emg_experiments.data import Recording, TrainingRecording
from emg_experiments.evidence import RunEvidence
from emg_experiments.pilot import PilotConfig, _reconcile_session, build_fixture, qualify_pilot, run_pilot
from emg_experiments.provider import (
    GeminiProvider, ModelDecision, ModelSpec, NO_USAGE, ProviderError, UNKNOWN_USAGE, cost_for_calls, cost_from_usage,
)


def test_sdk_function_generation_and_budget_use_local_mock_transport():
    from google import genai
    from httpx2 import Client, MockTransport, Response

    paths = []
    generations = []

    def stub(request):
        paths.append(request.url.path)
        if request.method == "GET":
            return Response(200, json={
                "name": "models/course-flash", "version": "001", "inputTokenLimit": 1000,
                "outputTokenLimit": 100, "supportedGenerationMethods": ["generateContent", "countTokens"],
                "maxTemperature": 2, "topP": 0.9, "thinking": True,
            })
        body = json.loads(request.content)
        if request.url.path.endswith(":countTokens"):
            nested = body["generateContentRequest"]
            assert nested["model"] == "models/course-flash"
            assert nested["tools"][0]["functionDeclarations"][0]["name"] == "inspect_training"
            assert nested["systemInstruction"]["parts"][0]["text"]
            return Response(200, json={"totalTokens": 20})
        generations.append(body)
        return Response(200, json={
            "candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": [
                {"functionCall": {"name": "inspect_training", "args": {"rationale": "Check signal scale"}}},
            ]}}],
            "modelVersion": "course-flash-001",
            "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 12, "totalTokenCount": 32},
        })

    transport = Client(transport=MockTransport(stub))
    with genai.Client(api_key="mock", enterprise=False, http_options={"httpx_client": transport, "api_version": "v1beta"}) as sdk:
        spec = ModelSpec("course-flash", temperature=0.4, thinking_level="LOW")
        unavailable = GeminiProvider(spec, client=sdk)
        with pytest.raises(ProviderError, match="disabled"):
            unavailable.check_available(30, 10)
        assert paths == []

        provider = GeminiProvider(spec, enabled=True, client=sdk)
        offered = {"inspect_training": {"type": "object", "properties": {}, "additionalProperties": False}}
        with pytest.raises(ProviderError, match="remaining token") as exhausted:
            provider.decide("Request inspection", offered, max_output_tokens=30, timeout_s=10, remaining_tokens=20)
        assert exhausted.value.usage == NO_USAGE
        decision = provider.decide("Request inspection", offered, max_output_tokens=30, timeout_s=10, remaining_tokens=35)

    assert [path.split(":")[-1] for path in paths] == ["/v1beta/models/course-flash", "countTokens", "countTokens", "generateContent"]
    [body] = generations
    assert body["toolConfig"]["functionCallingConfig"] == {"mode": "ANY", "allowedFunctionNames": ["inspect_training"]}
    assert body["generationConfig"]["maxOutputTokens"] == 15
    assert body["generationConfig"]["thinkingConfig"] == {"thinking_level": "LOW", "include_thoughts": False}
    declaration = body["tools"][0]["functionDeclarations"][0]
    assert declaration.get("parametersJsonSchema", declaration.get("parameters_json_schema", {})).get("required") == ["rationale"], declaration
    assert "googleSearch" not in body["tools"][0]
    assert (decision.action, decision.args, decision.rationale) == ("inspect_training", {}, "Check signal scale")
    assert decision.usage["total_tokens"] == 32
    assert decision.usage["reasoning_tokens"] == 0
    assert decision.model_version == "course-flash-001"


def test_http_metadata_never_surfaces_raw_api_errors():
    class ApiError(RuntimeError):
        code = 404

    def missing(**kwargs):
        raise ApiError("sensitive provider response body")

    provider = GeminiProvider(ModelSpec("course-flash"), enabled=True, client=SimpleNamespace(models=SimpleNamespace(get=missing)))
    with pytest.raises(ProviderError) as unavailable:
        provider.check_available(100, 4)
    assert unavailable.value.status == "unavailable"
    assert "sensitive" not in str(unavailable.value)
    assert unavailable.value.usage == NO_USAGE


def test_failed_generation_records_unknown_usage_without_sdk_retry():
    from google import genai
    from httpx2 import Client, MockTransport, Response

    generations = []

    def stub(request):
        if request.method == "GET":
            return Response(200, json={"name": "models/course-flash", "inputTokenLimit": 1000, "outputTokenLimit": 100,
                                       "supportedGenerationMethods": ["generateContent", "countTokens"]})
        if request.url.path.endswith(":countTokens"):
            return Response(200, json={"totalTokens": 20})
        generations.append(request)
        return Response(503, json={"error": {"code": 503, "status": "UNAVAILABLE", "message": "sensitive upstream body"}})

    transport = Client(transport=MockTransport(stub))
    with genai.Client(api_key="mock", enterprise=False, http_options={"httpx_client": transport}) as sdk:
        provider = GeminiProvider(ModelSpec("course-flash"), enabled=True, client=sdk)
        with pytest.raises(ProviderError) as error:
            provider.decide("Test", {"inspect_training": {"type": "object"}}, max_output_tokens=50,
                            timeout_s=10, remaining_tokens=100)
    assert len(generations) == 1
    assert error.value.retries == ()
    assert error.value.usage == UNKNOWN_USAGE
    assert "503" in str(error.value)
    assert "sensitive" not in str(error.value)


def test_estimates_bill_uncached_input_cached_input_and_reasoning_once():
    usage = {"input_tokens": 300, "cached_input_tokens": 100, "output_tokens": 120, "reasoning_tokens": 30,
             "tool_use_input_tokens": 0, "total_tokens": 450}
    rates = {"currency": "USD", "source": "fixture", "effective_date": "2026-12-05", "input_per_million": 2.5,
             "cached_input_per_million": 0.5, "output_per_million": 4}
    assert cost_from_usage(usage, rates)["gross_usd"] == pytest.approx((200 * 2.5 + 100 * 0.5 + 150 * 4) / 1e6)
    missing_cache = cost_from_usage({**usage, "cached_input_tokens": None}, rates)
    assert missing_cache["status"] == "estimated_without_cache_discount"
    assert missing_cache["gross_usd"] == pytest.approx((300 * 2.5 + 150 * 4) / 1e6)
    mixed = cost_for_calls([usage, {**usage, "cached_input_tokens": None}], rates)
    assert mixed["gross_usd"] == pytest.approx(cost_from_usage(usage, rates)["gross_usd"] + missing_cache["gross_usd"])
    stopped = cost_for_calls([usage, UNKNOWN_USAGE], rates)
    assert stopped["gross_usd"] is None
    assert stopped["known_gross_usd_estimate"] == cost_from_usage(usage, rates)["gross_usd"]


@pytest.fixture
def training():
    records = tuple(Recording(name, "train", subject, 0, 514, "", f"train/{name}.csv", f"train/{name}.csv")
                    for name, subject in [("fit", 1), ("holdout", 2)])
    data = {
        "fit": TrainingRecording((1.0, 2.0) + (3.0,) * 512, (2.0, 3.0) + (5.0,) * 512),
        "holdout": TrainingRecording((-8.0, 6.0) + (7.0,) * 512, (50.0, 100.0) + (7.0,) * 512),
    }

    def recordings(split):
        assert split == "train"
        return records

    config = PilotConfig(("fit",), ("holdout",), 513, 104, 60, 10000, 2000)
    dataset = SimpleNamespace(official=True, recordings=recordings, load_train=lambda record: data[record.recording_id])
    return dataset, config


def test_fixture_uses_disjoint_prespecified_training_prefixes(training):
    dataset, config = training
    result = build_fixture(dataset, config)
    assert result.fit[0].emg == (1.0, 2.0) + (3.0,) * 511
    assert result.holdout[0][1].emg == (-8.0, 6.0) + (7.0,) * 511
    assert len(result.sha256) == 64
    with pytest.raises(ValueError, match="disjoint"):
        PilotConfig(("fit",), ("fit",), 513, 104, 60, 10000, 2000)
    with pytest.raises(ValueError, match="outside official training"):
        build_fixture(dataset, PilotConfig(("fit",), ("test",), 513, 104, 60, 10000, 2000))


class FakeProvider:
    enabled = True

    def __init__(self, model_id, *, unavailable=False):
        self.model_id = model_id
        self.spec = ModelSpec(model_id)
        self.unavailable = unavailable
        self.prompts = []

    def check_available(self, max_output_tokens, timeout_s):
        if self.unavailable:
            raise ProviderError("No access", status="unavailable", usage=NO_USAGE)
        return {"version": "fixture-version"}

    def decide(self, prompt, actions, *, max_output_tokens, timeout_s, remaining_tokens):
        self.prompts.append(prompt)
        assert "100.0" not in prompt
        assert "-8.0" not in prompt
        action = next(iter(actions))
        args = {} if action == "inspect_training" else {"code": "def fit(recordings, seed): return {}"}
        return ModelDecision(action, args, "Fixture reason", {**NO_USAGE, "input_tokens": 45, "total_tokens": 45},
                             model_version=f"{self.model_id}-test-version")


class FakeWorker:
    def __init__(self, *, fails_first_fit=False):
        self.fails_first_fit = fails_first_fit
        self.calls = 0

    def preflight(self):
        pass

    def fit(self, code, training, artifact_dir, *, seed, timeout_seconds):
        self.calls += 1
        assert training == (TrainingRecording((1.0, 2.0) + (3.0,) * 511, (2.0, 3.0) + (5.0,) * 511),)
        assert seed == 104
        artifact_dir.mkdir()
        (artifact_dir / "state.json").write_text("{}", encoding="utf-8")

    def predict(self, artifact_dir: Path, emg, *, start_index, timeout_seconds):
        assert emg == (-8.0, 6.0) + (7.0,) * 511 and start_index == 511
        return [float("inf"), 3.0] if self.fails_first_fit and self.calls == 1 else [4.0, 3.0]


def test_pilot_runs_three_fresh_sessions_repairs_once_and_resumes(tmp_path, training):
    dataset, config = training
    fixture = build_fixture(dataset, config)
    available, unavailable = FakeProvider("course-flash"), FakeProvider("course-lite", unavailable=True)
    worker = FakeWorker(fails_first_fit=True)
    report = run_pilot([available, unavailable], fixture, worker, config, tmp_path, metadata={"paper_hash": "fixture"})
    sessions = report["models"][available.model_id]["sessions"]
    assert (sessions[0]["fit_attempts"], sessions[0]["repairs"], sessions[0]["expected_predictions"]) == (2, 1, 2)
    assert sessions[0]["first_failure"]
    assert sessions[1]["repairs"] == 0
    assert sum("Trusted inspection result" not in prompt for prompt in available.prompts) == 3
    assert any("One repair is available" in prompt for prompt in available.prompts)
    assert not unavailable.prompts
    assert report["qualification"]["qualifying_model_ids"] == [available.model_id]
    assert report["qualification"]["formal_runs"] == 18
    assert report["qualification"]["models"][unavailable.model_id]["status"] == "unavailable"
    assert (tmp_path / sessions[0]["predictions_file"]).read_text().splitlines() == [
        "recording_id,sample_index,predicted_angle", "holdout,511,4.0", "holdout,512,3.0",
    ]

    evidence = RunEvidence(tmp_path / sessions[0]["run_id"])
    evidence.update({**sessions[0], "status": "running"})
    resumed = run_pilot([available, unavailable], fixture, worker, config, tmp_path, metadata={"paper_hash": "fixture"})
    interrupted = resumed["models"][available.model_id]["sessions"][0]
    assert interrupted["status"] == "interrupted"
    assert interrupted["usage"]["total_tokens"] == 135
    assert interrupted["fit_attempts"] == 2
    assert resumed["qualification"]["formal_runs"] == 18
    assert worker.calls == 4


def test_revised_pilot_stops_before_further_sessions_with_unresolved_generation_charge(tmp_path, training, monkeypatch):
    from datetime import date
    from emg_experiments import pilot as controller
    from emg_experiments.config import rate_ceiling

    monkeypatch.setattr(controller, "rate_ceiling", lambda rates, **kw: rate_ceiling(rates, today=date(2026, 12, 5), **kw))
    dataset, config = training
    fixture = build_fixture(dataset, config)
    flash, neon = FakeProvider("course-flash"), FakeProvider("course-neon")
    sent = []

    def lost(*args, **kwargs):
        sent.append(True)
        raise ProviderError("No response", status="timeout")

    monkeypatch.setattr(flash, "decide", lost)
    rates = {"currency": "USD", "source": "fixture", "effective_date": "2026-12-05",
             "valid_through": "2027-01-11", "input_per_million": 1, "output_per_million": 15}
    args = ([flash, neon], fixture, FakeWorker(), config, tmp_path)
    settings = {"metadata": {"protocol": "vertex-flash-neon-v2", "approved_gross_usd": .75},
                "rates_by_model": {provider.model_id: rates for provider in (flash, neon)}}
    report = run_pilot(*args, **settings)
    assert report["billing_stop_reason"] and report["estimated_gross_usd"] is None
    assert report["models"][flash.model_id]["sessions"][0]["repairs"] == 0
    assert report["models"][neon.model_id]["sessions"] == []
    assert run_pilot(*args, **settings)["billing_stop_reason"] == report["billing_stop_reason"]
    assert sent == [True]


def test_revised_pilot_qualifies_two_models_in_six_fresh_sessions_and_resumes_no_fits(tmp_path, training, monkeypatch):
    from datetime import date
    from emg_experiments import pilot as controller
    from emg_experiments.config import rate_ceiling

    monkeypatch.setattr(controller, "rate_ceiling", lambda rates, **kw: rate_ceiling(rates, today=date(2026, 12, 5), **kw))
    dataset, config = training
    fixture = build_fixture(dataset, config)
    providers = [FakeProvider("course-flash"), FakeProvider("course-neon")]
    worker = FakeWorker(fails_first_fit=True)
    rates = {"currency": "USD", "source": "fixture", "effective_date": "2026-12-05",
             "valid_through": "2027-01-11", "input_per_million": 1, "output_per_million": 15}
    settings = {"metadata": {"protocol": "vertex-flash-neon-v2", "approved_gross_usd": .95},
                "rates_by_model": {provider.model_id: rates for provider in providers}}
    args = (providers, fixture, worker, config, tmp_path)
    report = run_pilot(*args, **settings)
    assert report["qualification"]["formal_runs"] == 36
    assert [item["generation_status"] for item in report["models"].values()] == ["responded", "responded"]
    assert [[run["repairs"] for run in item["sessions"]] for item in report["models"].values()] == [[1, 0, 0], [0, 0, 0]]
    assert sum(len(provider.prompts) for provider in providers) == 13
    assert run_pilot(*args, **settings) == report
    assert worker.calls == 7 and sum(len(provider.prompts) for provider in providers) == 13


def test_interrupted_pending_provider_call_preserves_known_usage(tmp_path):
    evidence = RunEvidence(tmp_path / "pilot-model-1-session-1")
    evidence.start({"stage": "pilot", "run_id": "pilot-model-1-session-1"})
    evidence.event("provider_request", {"repair": False})
    evidence.event("provider_decision", {"usage": {**NO_USAGE, "input_tokens": 30, "total_tokens": 30}})
    evidence.event("provider_request", {"repair": False})
    recovered = _reconcile_session(evidence, None)
    assert recovered["status"] == "interrupted"
    assert recovered["usage"]["total_tokens"] is None
    assert recovered["accounted_call_usage"]["total_tokens"] == 30
    assert recovered["cost"]["gross_usd"] is None
    assert _reconcile_session(evidence, None) == recovered


class ScriptedV3Provider(FakeProvider):
    infrastructure_retries = 3

    def __init__(self, model_id, script):
        super().__init__(model_id)
        self.script = iter(script)

    def check_available(self, max_output_tokens, timeout_s, *, event):
        event("provider_http_dispatch", {"operation": "access_count_tokens", "attempt": 1})
        event("provider_http_result", {"operation": "access_count_tokens", "attempt": 1, "http_status": 200,
                                       "pre_count_tokens": 4, "usage": NO_USAGE})
        return super().check_available(max_output_tokens, timeout_s)

    def decide(self, prompt, actions, *, max_output_tokens, timeout_s, remaining_tokens, event, strict_output_limit):
        assert strict_output_limit and max_output_tokens == 16_384
        assert 0 < timeout_s <= 600
        assert remaining_tokens >= max_output_tokens + 500
        script = next(self.script)
        action = next(iter(actions))
        stage = "count_tokens" if script == "pre_count_throttling" else "generate_content"
        if stage == "generate_content":
            event("provider_http_dispatch", {"operation": "count_tokens", "attempt": 1})
            event("provider_http_result", {"operation": "count_tokens", "attempt": 1, "http_status": 200,
                                          "pre_count_tokens": 500, "usage": NO_USAGE})
        if script in {"generation_throttling", "pre_count_throttling"}:
            for attempt in range(1, 5):
                fields = {"operation": stage, "attempt": attempt}
                event("provider_http_dispatch", fields)
                event("provider_http_result", {**fields, "http_status": 429, "usage": NO_USAGE})
                if attempt < 4:
                    event("provider_http_retry", {**fields, "wait_s": 2 ** (attempt - 1)})
            raise ProviderError("Vertex HTTP 429 retry limit reached.", status="quota_unavailable", usage=NO_USAGE,
                                stage=stage, failure_class=script)
        if script == "local_rejection":
            event("provider_local_rejection", {"operation": stage, "failure_class": "local_budget_rejection"})
            raise ProviderError("Full output limit does not fit.", status="usage_exhausted", usage=NO_USAGE,
                                stage="pre_dispatch", failure_class="local_budget_rejection")
        event("provider_http_dispatch", {"operation": stage, "attempt": 1,
                                         "effective_output_tokens": max_output_tokens})
        if script == "lost_response":
            event("provider_http_result", {"operation": stage, "attempt": 1, "usage": UNKNOWN_USAGE})
            raise ProviderError("Transport lost the generation response.", status="timeout", stage=stage)
        if script == "max_tokens":
            used = {**NO_USAGE, "input_tokens": 500, "reasoning_tokens": 16_384, "total_tokens": 16_884}
            fields = {"operation": stage, "attempt": 1, "http_status": 200, "finish_reason": "MAX_TOKENS", "usage": used}
            event("provider_http_result", fields)
            raise ProviderError("Truncated candidate.", status="invalid_action", usage=used,
                                stage=stage, failure_class="model_output_failure", response_evidence=fields)
        result = super().decide(prompt, actions, max_output_tokens=max_output_tokens, timeout_s=timeout_s,
                                remaining_tokens=remaining_tokens)
        event("provider_http_result", {"operation": stage, "attempt": 1, "http_status": 200,
                                      "action": action, "finish_reason": "STOP", "usage": result.usage})
        return result


@pytest.fixture
def v3(training, monkeypatch):
    from emg_experiments import pilot as controller
    from emg_experiments.config import rate_ceiling

    monkeypatch.setattr(controller, "rate_ceiling", lambda rates, **kw: rate_ceiling(rates, today=date(2026, 12, 5), **kw))
    dataset, v2_config = training
    config = replace(v2_config, max_output_tokens=16_384, token_budget=65_536, timeout_s=600)
    base = {"currency": "USD", "source": "fixture", "effective_date": "2026-12-05",
            "valid_through": "2027-01-11", "input_per_million": 1}
    rates = {
        "gemini-3.5-flash": {**base, "output_per_million": 9},
        "gemini-4-neon": {**base, "output_per_million": 15},
    }
    return build_fixture(dataset, config), config, rates


def test_v3_flash_truncation_repair_and_neon_retry_exhaustion(tmp_path, v3):
    fixture, config, rates = v3
    flash = ScriptedV3Provider("gemini-3.5-flash", ["ok", "max_tokens", "ok", "ok", "ok", "ok", "ok"])
    neon = ScriptedV3Provider("gemini-4-neon", ["generation_throttling"] * 3)
    worker = FakeWorker()
    settings = {"metadata": {"protocol": VERTEX_V3, "approved_gross_usd": 10}, "rates_by_model": rates}
    args = ([flash, neon], fixture, worker, config, tmp_path)
    report = run_pilot(*args, **settings)
    successful = report["models"][flash.model_id]["sessions"][0]
    assert successful["status"] == "succeeded" and successful["provider_status"] is None
    assert successful["last_provider_failure_status"] == "invalid_action"
    assert successful["repairs"] == 1 and successful["infrastructure_retries"] == 0
    assert successful["generation_dispatches"] == 3 and successful["usage"]["total_tokens"] == 16_974
    assert any("single offered function immediately" in prompt for prompt in flash.prompts)
    rejected = report["models"][neon.model_id]
    assert rejected["generation_status"] == "generation_throttled"
    assert rejected["generation_error"] and "gemini-3.8-flash" in rejected["fallback_recommendation"]
    assert rejected["infrastructure_retries"] == 9 and rejected["generation_dispatches"] == 12
    assert rejected["session_failure_counts"] == {"generation_throttling": 3}
    assert all(session["repairs"] == 0 and session["cost"]["gross_usd"] == 0 for session in rejected["sessions"])
    assert report["resource_policy"]["headroom_for_all_pre_counted_input_tokens"] == 16_384
    assert report["qualification"]["qualifying_model_ids"] == [flash.model_id]
    assert report["qualification"]["models"][neon.model_id]["status"] == "infrastructure_unavailable"
    assert run_pilot(*args, **settings) == report
    assert worker.calls == 3


def test_v3_pre_count_exhaustion_is_distinct_from_generation(tmp_path, v3):
    fixture, config, rates = v3
    flash = ScriptedV3Provider("gemini-3.5-flash", ["ok"] * 6)
    neon = ScriptedV3Provider("gemini-4-neon", ["pre_count_throttling"] * 3)
    report = run_pilot([flash, neon], fixture, FakeWorker(), config, tmp_path,
                       metadata={"protocol": VERTEX_V3, "approved_gross_usd": 10}, rates_by_model=rates)
    rejected = report["models"][neon.model_id]
    assert rejected["generation_status"] == "unverified" and rejected["generation_dispatches"] == 0
    assert rejected["infrastructure_retries"] == 9
    assert rejected["session_failure_counts"] == {"pre_count_throttling": 3}
    assert all(session["provider_status"] == "quota_unavailable" and session["repairs"] == 0
               for session in rejected["sessions"])


def test_v4_runs_fresh_sessions_with_bounded_tools_and_unchanged_qualification(tmp_path, v3):
    fixture, config, archived_rates = v3
    flash = ScriptedV3Provider("gemini-3.5-flash", ["ok"] * 6)
    fallback = ScriptedV3Provider("gemini-3.8-flash", ["ok", "max_tokens", "ok", "ok", "ok", "ok", "ok"])
    rates = {
        flash.model_id: archived_rates[flash.model_id],
        fallback.model_id: {**archived_rates[flash.model_id], "output_per_million": 7.5},
    }
    worker = FakeWorker()
    report = run_pilot([flash, fallback], fixture, worker, config, tmp_path,
                       metadata={"protocol": VERTEX_V4, "approved_gross_usd": 10}, rates_by_model=rates)

    assert report["protocol"] == VERTEX_V4
    assert report["qualification"]["qualifying_model_ids"] == [flash.model_id, fallback.model_id]
    assert report["qualification"]["formal_runs"] == 36
    assert report["resource_policy"]["require_full_output_limit"] is True
    assert report["resource_policy"]["headroom_for_all_pre_counted_input_tokens"] == 16_384
    assert report["models"][fallback.model_id]["sessions"][0]["repairs"] == 1
    assert worker.calls == 6


def test_v3_local_rejection_before_repair_generation_does_not_use_repair(tmp_path, v3):
    fixture, config, rates = v3
    flash = ScriptedV3Provider("gemini-3.5-flash", ["ok", "max_tokens", "local_rejection", "ok", "ok", "ok", "ok"])
    neon = ScriptedV3Provider("gemini-4-neon", ["ok"] * 6)
    report = run_pilot([flash, neon], fixture, FakeWorker(), config, tmp_path,
                       metadata={"protocol": VERTEX_V3, "approved_gross_usd": 10}, rates_by_model=rates)
    blocked = report["models"][flash.model_id]["sessions"][0]
    assert blocked["failure_category"] == "local_budget_rejection" and blocked["failure_stage"] == "pre_dispatch"
    assert blocked["generation_dispatches"] == 2 and blocked["repairs"] == 0
    assert report["estimated_gross_usd"] is not None


@pytest.mark.parametrize("script, cap, bucket", [
    ("lost_response", 10, "Unresolved generation charges"),
    ("ok", .7, "next session reservation"),
])
def test_v3_stops_before_dispatch_when_ledger_cannot_admit_next_session(tmp_path, v3, script, cap, bucket):
    fixture, config, rates = v3
    flash = ScriptedV3Provider("gemini-3.5-flash", [script] + ["ok"] * 5)
    neon = ScriptedV3Provider("gemini-4-neon", [])
    report = run_pilot([flash, neon], fixture, FakeWorker(), config, tmp_path,
                       metadata={"protocol": VERTEX_V3, "approved_gross_usd": cap}, rates_by_model=rates)
    assert bucket in report["billing_stop_reason"]
    assert report["models"][neon.model_id]["sessions"] == []
    if script == "lost_response":
        assert report["estimated_gross_usd"] is None
        assert report["models"][flash.model_id]["sessions"][0]["failure_category"] == "unresolved_usage"
        assert report["models"][flash.model_id]["generation_status"] == "billing_unresolved"
    else:
        assert len(report["models"][flash.model_id]["sessions"]) == 3


@pytest.mark.parametrize("completed", [False, True])
def test_v3_interruption_recovers_recorded_retry_usage_without_double_counting(tmp_path, completed):
    evidence = RunEvidence(tmp_path / "pilot-model-1-session-1")
    evidence.start({"stage": "pilot", "run_id": "pilot-model-1-session-1", "protocol": VERTEX_V3})
    evidence.event("provider_request", {"decision": 2, "repair": True})
    evidence.event("provider_http_dispatch", {"decision": 2, "operation": "generate_content", "attempt": 1})
    evidence.event("provider_http_result", {"decision": 2, "operation": "generate_content", "attempt": 1, "usage": NO_USAGE})
    evidence.event("provider_http_dispatch", {"decision": 2, "operation": "generate_content", "attempt": 2})
    if completed:
        usage = {**NO_USAGE, "input_tokens": 20, "output_tokens": 10, "total_tokens": 30}
        evidence.event("provider_http_result", {"decision": 2, "operation": "generate_content", "attempt": 2, "usage": usage})
        evidence.event("provider_decision", {"decision": 2, "usage": usage})
    recovered = _reconcile_session(evidence, None)
    assert recovered["usage"]["total_tokens"] == (30 if completed else None)
    assert recovered["generation_dispatches"] == 2
    assert recovered["infrastructure_retries"] == 1 and recovered["repairs"] == 1


@pytest.mark.parametrize("successes, expected", [((0, 1), 0), ((2, 1), 18), ((2, 3), 36)])
def test_qualification_matrix(successes, expected):
    good = {"status": "succeeded", "tool_called": True, "expected_predictions": 5, "fit_attempts": 1, "repairs": 0}
    report = {"models": {
        f"model-{index}": {"availability": {"status": "available"},
                            "sessions": [good] * successful + [{"status": "failed"}] * (3 - successful)}
        for index, successful in enumerate(successes)
    }}
    assert qualify_pilot(report)["formal_runs"] == expected
