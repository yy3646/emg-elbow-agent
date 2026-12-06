from pathlib import Path
from types import SimpleNamespace
import json
from datetime import date

import pytest

from emg_experiments.config import (check_spend, checked_provider_routes, config_file, credential_blockers,
                                    effective_rates, models, spending_upper_bound)
from emg_experiments.evidence import digest
from emg_experiments.provider import GeminiProvider, ModelSpec, NO_USAGE, ProviderError, UNKNOWN_USAGE, read_usage


def vertex_spec(model_id="gemini-3.5-flash"):
    return ModelSpec(model_id, backend="vertex", api_version="v1", thinking_level="LOW")


@pytest.fixture
def vertex_clock(monkeypatch):
    from emg_experiments import provider

    now = [100.0]
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    wall_start = 1_700_000_000.0
    monkeypatch.setattr(provider, "time", SimpleNamespace(
        monotonic=lambda: now[0], time=lambda: wall_start + now[0] - 100.0, sleep=sleep,
    ))
    monkeypatch.setattr(provider, "random", SimpleNamespace(uniform=lambda minimum, maximum: .25))
    return SimpleNamespace(waits=waits, now=now, wall_start=wall_start)


def queued_vertex(monkeypatch, responses, *, model="gemini-4-neon"):
    from google import genai
    from google.oauth2.credentials import Credentials
    from httpx2 import Client, MockTransport

    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "course-emg-123")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    requests = []
    queued = iter(responses)

    def transport(request):
        requests.append((request.url.path.rsplit(":", 1)[-1], json.loads(request.content)))
        response = next(queued)
        if isinstance(response, Exception):
            raise response
        return response

    client = genai.Client(enterprise=True, project="course-emg-123", location="global",
                          credentials=Credentials(token="offline-test-value", quota_project_id="course-emg-123"),
                          http_options={"api_version": "v1",
                                        "httpx_client": Client(transport=MockTransport(transport))})
    provider = GeminiProvider(vertex_spec(model), enabled=True, client=client, infrastructure_retries=3)
    return provider, requests, client


def _test_count(tokens=20):
    from httpx2 import Response

    return Response(200, json={"totalTokens": tokens}, headers={"x-goog-request-id": "count-request-1"})


def _test_generation(*, finish_reason="STOP"):
    from httpx2 import Response

    parts = [{"functionCall": {"name": "inspect_training", "args": {"rationale": "Inspect locally"}}}]
    if finish_reason == "MAX_TOKENS":
        parts = []
    return Response(200, json={
        "candidates": [{"finishReason": finish_reason, "content": {"role": "model", "parts": parts}}],
        "modelVersion": "recorded-version",
        "responseId": "response-0001",
        "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 1 if parts else 0,
                          "thoughtsTokenCount": 4, "totalTokenCount": 25 if parts else 24},
    }, headers={"x-vertex-ai-request-id": "generation-request-1"})


def _test_throttle(*, retry_after=None, retry_delay=None, extra=None):
    from httpx2 import Response

    details = [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "RATE_LIMIT_EXCEEDED",
                "metadata": {"credential": "secret-log-payload"}}]
    if retry_delay is not None:
        details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay})
    headers = {"x-request-id": "throttle-0001", "authorization": "secret-log-payload"}
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return Response(429, json={
        "error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "secret-log-payload",
                  "details": details, **(extra or {})},
    }, headers=headers)


def _strict_test_decision(adapter, event, *, remaining_tokens=65536, timeout_s=600):
    return adapter.decide("Inspect", {"inspect_training": {"type": "object", "additionalProperties": False}},
                          max_output_tokens=16384, remaining_tokens=remaining_tokens, timeout_s=timeout_s,
                          strict_output_limit=True, event=event)


@pytest.mark.parametrize("model", ["gemini-3.5-flash", "gemini-4-neon", "gemini-3.8-flash"])
def test_full_output_with_independent_count_and_generation_retries(monkeypatch, vertex_clock, model):
    responses = [_test_count(), _test_throttle(retry_delay="2.5s"), _test_count(), _test_throttle(),
                 _test_throttle(retry_after="5"), _test_generation()]
    provider, requests, client = queued_vertex(monkeypatch, responses, model=model)
    events = []
    with client:
        decision = _strict_test_decision(provider, lambda name, data: events.append((name, data)))

    assert [operation for operation, _ in requests] == ["countTokens"] * 3 + ["generateContent"] * 3
    assert [body["generationConfig"]["maxOutputTokens"] for operation, body in requests
            if operation == "generateContent"] == [16384] * 3
    for operation, body in requests:
        if operation == "generateContent":
            assert not (body["generationConfig"].keys() & {
                "candidateCount", "candidate_count", "temperature", "topP", "topK",
                "frequencyPenalty", "presencePenalty",
            })
    assert vertex_clock.waits == [2.5, 1.25, 5.0]
    assert [retry["operation"] for retry in decision.retries] == ["count_tokens", "generate_content", "generate_content"]
    assert [retry["actual_wait_s"] for retry in decision.retries] == vertex_clock.waits
    assert decision.usage["total_tokens"] == 25

    results = [data for name, data in events if name == "provider_http_result"]
    assert [data["http_status"] for data in results] == [200, 429, 200, 429, 429, 200]
    assert [data["attempt"] for data in results] == [1, 1, 2, 1, 2, 3]
    assert results[2]["pre_count_tokens"] == 20
    assert results[2]["request_id"] == "count-request-1"
    assert results[4]["usage"] == NO_USAGE
    assert results[4]["service_status"] == "RESOURCE_EXHAUSTED"
    assert results[4]["service_reason"] == "RATE_LIMIT_EXCEEDED"
    assert results[-1]["response_id"] == "response-0001"
    assert results[-1]["request_id"] == "generation-request-1"
    assert results[-1]["finish_reason"] == "STOP"
    assert "secret-log-payload" not in repr(events)


@pytest.mark.parametrize(("stage", "classification"), [("count_tokens", "pre_count_throttling"),
                                                        ("generate_content", "generation_throttling")])
def test_v3_429_retry_exhaustion_has_exactly_four_dispatches_and_known_zero_usage(monkeypatch, vertex_clock, stage, classification):
    responses = [_test_count()]
    if stage == "generate_content":
        responses.append(_test_count())
    responses.extend(_test_throttle() for _ in range(4))
    provider, requests, client = queued_vertex(monkeypatch, responses)
    events = []
    with client, pytest.raises(ProviderError) as failure:
        _strict_test_decision(provider, lambda name, data: events.append((name, data)))

    error = failure.value
    assert (error.failure_class, error.stage, error.status) == (classification, stage, "quota_unavailable")
    assert error.usage == NO_USAGE
    assert error.response_evidence["http_status"] == 429
    assert error.response_evidence["request_id"] == "throttle-0001"
    assert error.response_evidence["attempt"] == 4
    assert error.response_evidence["retry_exhausted"] is True
    assert len(error.retries) == 3 and vertex_clock.waits == [1.25, 2.25, 4.25]
    assert sum(name == "provider_http_dispatch" and data["operation"] == stage for name, data in events) == 4
    assert [operation for operation, _ in requests].count("generateContent") == (4 if stage == "generate_content" else 0)


def test_v3_retry_after_date_larger_than_session_time_blocks_retry(monkeypatch, vertex_clock):
    from email.utils import formatdate

    responses = [_test_count(), _test_count(),
                 _test_throttle(retry_after=formatdate(vertex_clock.wall_start + 120, usegmt=True))]
    provider, requests, client = queued_vertex(monkeypatch, responses)
    events = []
    with client, pytest.raises(ProviderError) as failure:
        _strict_test_decision(provider, lambda name, data: events.append((name, data)), timeout_s=10)

    assert failure.value.usage == NO_USAGE and failure.value.retries == ()
    assert vertex_clock.waits == []
    assert len(requests) == 3
    [stop] = [data for name, data in events if name == "provider_http_retry_blocked"]
    assert stop["retry_hint_s"] == 120
    assert stop["reason"] == "session_deadline"


@pytest.mark.parametrize("failure_type", ["usage_on_429", "malformed_usage_on_429", "no_response"])
def test_v3_ambiguous_generation_charges_stay_unknown_and_prevent_retry(monkeypatch, vertex_clock, failure_type):
    from httpx2 import ReadTimeout

    failures = {
        "usage_on_429": _test_throttle(extra={"usageMetadata": {"promptTokenCount": 5, "totalTokenCount": 5}}),
        "malformed_usage_on_429": _test_throttle(extra={"usage_metadata": {"total_token_count": "bad"}}),
        "no_response": ReadTimeout("secret-log-payload"),
    }
    provider, requests, client = queued_vertex(monkeypatch, [_test_count(), _test_count(), failures[failure_type]])
    events = []
    with client, pytest.raises(ProviderError) as failure:
        _strict_test_decision(provider, lambda name, data: events.append((name, data)))
    assert failure.value.usage == UNKNOWN_USAGE and failure.value.retries == ()
    assert vertex_clock.waits == []
    assert [operation for operation, _ in requests].count("generateContent") == 1
    assert "secret-log-payload" not in repr(events)


def test_v3_full_budget_rejection_precedes_any_generation_dispatch(monkeypatch, vertex_clock):
    provider, requests, client = queued_vertex(monkeypatch, [_test_count(), _test_count(tokens=21)])
    events = []
    with client, pytest.raises(ProviderError) as failure:
        _strict_test_decision(provider, lambda name, data: events.append((name, data)), remaining_tokens=16404)
    assert [operation for operation, _ in requests] == ["countTokens", "countTokens"]
    assert failure.value.usage == NO_USAGE
    assert failure.value.failure_class == "local_budget_rejection"
    [rejection] = [data for name, data in events if name == "provider_local_rejection"]
    assert rejection["pre_count_tokens"] == 21
    assert rejection["requested_max_output_tokens"] == 16384
    assert rejection["effective_max_output_tokens"] is None
    assert rejection["available_output_tokens"] == 16383


def test_v3_truncation_returns_actionable_model_error_and_never_retries_infrastructure(monkeypatch, vertex_clock):
    provider, requests, client = queued_vertex(monkeypatch, [_test_count(), _test_count(),
                                                           _test_generation(finish_reason="MAX_TOKENS")])
    with client, pytest.raises(ProviderError, match="short complete Python program") as failure:
        _strict_test_decision(provider, None)
    assert failure.value.failure_class == "model_output_failure"
    assert failure.value.response_evidence["finish_reason"] == "MAX_TOKENS"
    assert failure.value.response_evidence["function_call_count"] == 0
    assert failure.value.usage["total_tokens"] == 24
    assert len(requests) == 3 and vertex_clock.waits == []


@pytest.mark.parametrize("infrastructure_retries", [0, 3])
def test_vertex_adc_and_explicit_course_project_override_any_api_key(monkeypatch, infrastructure_retries):
    import google.auth
    from google import genai
    from emg_experiments import provider

    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "course-emg-123")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "eu")
    monkeypatch.setenv("GEMINI_API_KEY", "offline-test-value")
    monkeypatch.setattr(provider, "local_adc_present", lambda: True)
    credentials = object()
    observed = {}

    def adc(**kwargs):
        observed["adc"] = kwargs
        return credentials, "other-project"

    def client(**kwargs):
        observed["client"] = kwargs
        return object()

    monkeypatch.setattr(google.auth, "default", adc)
    monkeypatch.setattr(genai, "Client", client)
    GeminiProvider(vertex_spec(), enabled=True, infrastructure_retries=infrastructure_retries)._get_client()
    assert observed["adc"]["quota_project_id"] == "course-emg-123"
    selected = observed["client"]
    assert selected["enterprise"] is True and selected["credentials"] is credentials
    assert selected["project"] == "course-emg-123" and selected["location"] == "eu"
    assert selected["http_options"]["base_url"] == "https://aiplatform.eu.rep.googleapis.com"
    assert selected["http_options"]["headers"] == {"X-Vertex-AI-LLM-Request-Type": "shared"}
    assert selected["http_options"]["retry_options"] == {"attempts": 1}
    assert selected["http_options"].get("client_args") == ({"follow_redirects": False} if infrastructure_retries else None)
    assert "api_key" not in selected


@pytest.mark.parametrize(("location", "host"), [
    ("global", "aiplatform.googleapis.com"), ("eu", "aiplatform.eu.rep.googleapis.com"),
])
@pytest.mark.parametrize("model_id", ["gemini-3.5-flash", "gemini-4-neon"])
def test_vertex_sdk_count_and_generation_use_course_endpoint_and_budget(monkeypatch, location, host, model_id):
    from google import genai
    from google.oauth2.credentials import Credentials
    from httpx2 import Client, MockTransport, Response

    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "course-emg-123")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", location)
    paths, counts, generations = [], [], []

    def stub(request):
        assert request.url.host == host
        assert request.headers.get("x-goog-user-project") == "course-emg-123"
        path = request.url.path
        assert path.startswith(f"/v1/projects/course-emg-123/locations/{location}/publishers/google/models/{model_id}:")
        paths.append(path.split(":")[-1])
        body = json.loads(request.content)
        if path.endswith(":countTokens"):
            counts.append(body)
            return Response(200, json={"totalTokens": 20})
        generations.append(body)
        return Response(200, json={
            "candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": [{
                "thoughtSignature": "c2lnbmVk",
                "functionCall": {"name": "inspect_training", "args": {"rationale": "Inspect locally"}},
            }]}}],
            "modelVersion": model_id,
            "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 10, "thoughtsTokenCount": 3, "totalTokenCount": 33},
        })

    credentials = Credentials(token="offline-test-value", quota_project_id="course-emg-123")
    transport = Client(transport=MockTransport(stub))
    with genai.Client(enterprise=True, project="course-emg-123", location=location, credentials=credentials,
                      http_options={"base_url": f"https://{host}", "api_version": "v1", "httpx_client": transport}) as sdk:
        spec = vertex_spec(model_id)
        with pytest.raises(ProviderError, match="disabled"):
            GeminiProvider(spec, client=sdk).check_available(30, 10)
        assert paths == []
        provider = GeminiProvider(spec, client=sdk, enabled=True)
        metadata = provider.check_available(30, 10)
        assert metadata["access_check"] == "countTokens" and not metadata["generation_verified"]
        assert paths == ["countTokens"]
        actions = {"inspect_training": {"type": "object", "properties": {}, "additionalProperties": False}}
        with pytest.raises(ProviderError, match="remaining token") as budget:
            provider.decide("Inspect", actions, max_output_tokens=30, timeout_s=10, remaining_tokens=20)
        assert budget.value.usage == NO_USAGE and not generations
        result = provider.decide("Inspect", actions, max_output_tokens=30, timeout_s=10, remaining_tokens=35)
    assert paths == ["countTokens", "countTokens", "countTokens", "generateContent"]
    assert counts[-1]["tools"] == generations[0]["tools"]
    assert counts[-1]["systemInstruction"] == generations[0]["systemInstruction"]
    [body] = generations
    assert body["generationConfig"]["maxOutputTokens"] == 15
    assert "candidateCount" not in body["generationConfig"]
    assert body["generationConfig"]["thinkingConfig"] == {"thinking_level": "LOW", "include_thoughts": False}
    assert body["contents"] == [{"role": "user", "parts": [{"text": "Inspect"}]}]
    assert body["toolConfig"]["functionCallingConfig"] == {"mode": "ANY", "allowed_function_names": ["inspect_training"]}
    assert result.action == "inspect_training" and result.usage["reasoning_tokens"] == 3


@pytest.mark.parametrize("settings", [
    {"thinking_level": "MINIMAL"}, {"thinking_level": None}, {"thinking_budget": 0},
    {"temperature": 0.0}, {"top_p": 0.95}, {"top_k": 64}, {"api_version": "v1beta"},
])
def test_neon_rejects_unsupported_or_implicit_settings(settings):
    values = {"backend": "vertex", "api_version": "v1", "thinking_level": "LOW", **settings}
    with pytest.raises(ValueError):
        ModelSpec("gemini-4-neon", **values)


def test_flash_38_supported_thinking_without_ignored_inference_overrides():
    spec = {"model_id": "gemini-3.8-flash", "backend": "vertex", "api_version": "v1"}
    for level in ("LOW", "MEDIUM", "HIGH"):
        assert ModelSpec(**spec, thinking_level=level).thinking_level == level
    for level in ("MINIMAL", "XHIGH", None):
        with pytest.raises(ValueError, match="supported thinking level"):
            ModelSpec(**spec, thinking_level=level)
    for override in ({"temperature": 0}, {"top_p": .95}, {"top_k": 64}, {"thinking_budget": 100}):
        with pytest.raises(ValueError, match="omit sampling overrides"):
            ModelSpec(**spec, thinking_level="LOW", **override)


def test_neon_unified_context_and_single_foreground_limit(monkeypatch):
    from google.genai import types

    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "course-emg-123")
    config = []
    limit = 1_048_576

    def generate(**request):
        config.append(request["config"])
        return types.GenerateContentResponse.model_validate({
            "candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": [
                {"functionCall": {"name": "inspect_training", "args": {"rationale": "Inspect"}}},
            ]}}],
            "usageMetadata": {"promptTokenCount": limit - 4, "candidatesTokenCount": 2, "totalTokenCount": limit - 2},
        })

    api = SimpleNamespace(count_tokens=lambda **kw: SimpleNamespace(total_tokens=limit - 4), generate_content=generate)
    adapter = GeminiProvider(vertex_spec("gemini-4-neon"), enabled=True, client=SimpleNamespace(models=api))
    with pytest.raises(ProviderError, match="65,536"):
        adapter.check_available(65_537, 10)
    adapter.decide("test", {"inspect_training": {"type": "object"}}, max_output_tokens=200, timeout_s=10)
    assert config[0]["max_output_tokens"] == 4
    api.count_tokens = lambda **kw: SimpleNamespace(total_tokens=limit)
    with pytest.raises(ProviderError) as error:
        adapter.decide("test", {"inspect_training": {"type": "object"}}, max_output_tokens=200, timeout_s=10)
    assert error.value.usage == NO_USAGE and len(config) == 1


@pytest.mark.parametrize("fault", ["MAX_TOKENS", "CONTINUATION", "SAFETY", "missing_finish", "blocked",
                                  "multiple_candidates", "multiple_calls", "no_calls", "partial", "bad_args"])
def test_incomplete_or_ambiguous_neon_result_retains_cost_but_never_returns_a_decision(monkeypatch, fault):
    from google.genai import types

    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "course-emg-123")
    call = {"name": "submit_predictor", "args": {"code": "def fit(): pass", "rationale": "Attempt fit"}}
    part = {"functionCall": call}
    candidate = {"finishReason": "STOP", "content": {"role": "model", "parts": [part]}}
    body = {"candidates": [candidate], "modelVersion": "neon-version",
            "usageMetadata": {"promptTokenCount": 20, "thoughtsTokenCount": 4, "candidatesTokenCount": 5,
                              "cachedContentTokenCount": 10, "toolUsePromptTokenCount": 1, "totalTokenCount": 30}}
    if fault in {"MAX_TOKENS", "CONTINUATION", "SAFETY"}:
        candidate["finishReason"] = fault
    elif fault == "missing_finish":
        candidate.pop("finishReason")
    elif fault == "blocked":
        body["promptFeedback"] = {"blockReason": "SAFETY"}
    elif fault == "multiple_candidates":
        body["candidates"].append(candidate)
    elif fault == "multiple_calls":
        candidate["content"]["parts"].append(part)
    elif fault == "no_calls":
        candidate["content"]["parts"] = [{"text": "partial result"}]
    elif fault == "partial":
        call["willContinue"] = True
    elif fault == "bad_args":
        call["args"].pop("code")

    api = SimpleNamespace(count_tokens=lambda **kw: SimpleNamespace(total_tokens=20),
                          generate_content=lambda **kw: types.GenerateContentResponse.model_validate(body))
    adapter = GeminiProvider(vertex_spec("gemini-4-neon"), enabled=True, client=SimpleNamespace(models=api))
    action = {"type": "object", "properties": {"code": {"type": "string"}},
              "required": ["code"], "additionalProperties": False}
    with pytest.raises(ProviderError) as failure:
        adapter.decide("test", {"submit_predictor": action}, max_output_tokens=40, timeout_s=10)
    assert failure.value.status == "invalid_action"
    assert failure.value.model_version == "neon-version"
    assert failure.value.usage["total_tokens"] == 30
    assert failure.value.usage["cached_input_tokens"] == 10
    assert failure.value.usage["tool_use_input_tokens"] == 1
    assert failure.value.response_evidence is not None


@pytest.mark.parametrize("overrides", [
    {"total_token_count": None}, {"total_token_count": 100}, {"cached_content_token_count": 21},
    {"thoughts_token_count": -1},
])
def test_inconsistent_or_missing_usage_is_unknown(overrides):
    fields = {"prompt_token_count": 20, "candidates_token_count": 2, "total_token_count": 22, **overrides}
    assert read_usage(SimpleNamespace(usage_metadata=SimpleNamespace(**fields))) == UNKNOWN_USAGE


@pytest.mark.parametrize(("code", "status"), [(403, "access_denied"), (404, "model_unavailable")])
def test_vertex_access_errors_identify_model_and_location_without_upstream_contents(monkeypatch, code, status):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "course-emg-123")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us")

    def response(**kwargs):
        error = RuntimeError("private upstream body")
        error.code = code
        raise error

    client = SimpleNamespace(models=SimpleNamespace(count_tokens=response))
    with pytest.raises(ProviderError) as error:
        GeminiProvider(vertex_spec(), enabled=True, client=client).check_available(100, 10)
    assert error.value.status == status and error.value.usage == NO_USAGE
    assert f"gemini-3.5-flash in us returned HTTP {code}" in str(error.value)
    assert "private upstream body" not in str(error.value)


def test_vertex_preflight_checks_region_and_budget_without_credentials(monkeypatch):
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    monkeypatch.setattr("emg_experiments.config.local_adc_present", lambda: True)
    config = config_file(Path(__file__).resolve().parents[1] / "configs" / "emg-experiments.example.json")
    specs = models(config)
    blockers = credential_blockers(specs)
    assert len(blockers) == 1 and "GOOGLE_CLOUD_PROJECT" in blockers[0]
    assert spending_upper_bound(config, specs, stage="pilot") == pytest.approx(0.345)
    config["pilot"]["approved_gross_usd"] = 0.345
    assert check_spend(config, specs, stage="pilot") == pytest.approx(0.345)
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us")
    assert spending_upper_bound(config, specs, stage="pilot") == pytest.approx(0.3795)
    with pytest.raises(ValueError, match="above the approved"):
        check_spend(config, specs, stage="pilot")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    assert all("Standard PayGo in us-central1" in blocker for blocker in credential_blockers(specs))


def test_vertex_pilot_stops_before_any_session_when_a_model_is_unavailable(monkeypatch, capsys):
    from emg_experiments import __main__ as cli, pilot as pilot_module

    config = config_file(cli.EXAMPLE_CONFIG)
    monkeypatch.setattr(cli, "preflight", lambda *args, **kwargs: {"blockers": []})
    monkeypatch.setattr(cli, "Dataset", lambda *args, **kwargs: object())
    monkeypatch.setattr(pilot_module, "build_fixture", lambda *args: object())
    monkeypatch.setattr(pilot_module, "run_pilot", lambda *args, **kwargs: pytest.fail("Unexpected paid pilot dispatch"))

    def access(self, *args):
        if self.model_id == "gemini-3.5-flash-lite":
            raise ProviderError("Vertex publisher model not found in global", status="model_unavailable", usage=NO_USAGE)
        return {"model_id": self.model_id, "location": "global"}

    monkeypatch.setattr(GeminiProvider, "check_available", access)
    assert cli.pilot(SimpleNamespace(out=cli.OUTPUT_ROOT / "never-created"), config) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["generation_calls"] == 0
    assert result["model_access"]["gemini-3.5-flash-lite"]["status"] == "model_unavailable"


def test_v2_freezes_the_course_project_location_and_rate_window(monkeypatch):
    config = config_file(Path("configs/emg-experiments.vertex-v2.example.json"))
    config["vertex_route"]["project_sha256"] = digest("course-emg-123")
    specs = models(config)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "course-emg-123")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    assert {route["location"] for route in checked_provider_routes(config, specs).values()} == {"global"}
    rates = effective_rates(config, specs, today=date(2026, 12, 5))
    assert rates["gemini-4-neon"]["output_per_million"] == 15
    for when in (date(2026, 12, 4), date(2027, 1, 12)):
        with pytest.raises(ValueError, match="reviewed date range"):
            effective_rates(config, specs, today=when)
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "eu")
    with pytest.raises(ValueError, match="frozen Vertex location"):
        checked_provider_routes(config, specs)
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "wrong-project-123")
    with pytest.raises(ValueError, match="frozen course route"):
        checked_provider_routes(config, specs)


def test_v2_cannot_dispatch_to_the_archived_pilot(monkeypatch):
    from emg_experiments import __main__ as cli

    monkeypatch.setattr(cli, "preflight", lambda *args, **kw: pytest.fail("Preflight ran on an archived output"))
    config = config_file(Path("configs/emg-experiments.vertex-v2.example.json"))
    with pytest.raises(ValueError, match="exclusively"):
        cli.pilot(SimpleNamespace(out=cli.OUTPUT_ROOT / "pilot-vertex"), config)
