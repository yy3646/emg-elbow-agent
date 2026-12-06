from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from emg_experiments.adapters import Checkpoint, LocalRetrievalTimeout, MissingAdapterError
from emg_experiments.compliance import CodeComplianceError
from emg_experiments.data import checkpoint_hash
from emg_experiments.provider import NO_USAGE, ProviderError
from emg_experiments.synthetic import SyntheticRetriever, SyntheticToolBinding
from emg_experiments.workflow import RunBudget, run_workflow


class Script:
    def __init__(self, *decisions):
        self.decisions = iter(decisions)
        self.calls = []

    def decide(self, prompt, actions, **kwargs):
        self.calls.append((prompt, actions, kwargs))
        action, args, *usage = next(self.decisions)
        return SimpleNamespace(
            action=action,
            args=args,
            rationale="Test decision",
            usage={"total_tokens": usage[0] if usage else 10},
            retries=(),
            model_version="test-v1",
        )


def run(tmp_path, provider, *, condition="A1", budget=None, fit_faults=(), scores=(5, 3, 3), retriever=None,
        model_version=None, deadline=None, code_violation=False):
    events = []
    fit_requests = []
    saved = {}

    def event(kind, body):
        events.append((kind, body))

    def fit(request, timeout_s):
        assert events[-1][0] == "attempt_started"
        fit_requests.append(request)
        if code_violation and request.kind == "code":
            raise CodeComplianceError("Multiple independent fits")
        if request.attempt in fit_faults:
            raise TimeoutError("Test fit timeout")
        path = tmp_path / f"attempt-{request.attempt}.txt"
        path.write_text(str(request.attempt), encoding="utf-8")
        saved[path] = request.attempt
        return Checkpoint(path, checkpoint_hash(path))

    def validate(checkpoint, timeout_s):
        attempt = saved[checkpoint.path]
        return {"mae": scores[attempt - 1], "by_load": {"0": 8, "1360": 5, "2270": 2}}

    outcome = run_workflow(
        condition=condition,
        repetition=1,
        seed=42,
        model={"id": "test-model", "expected_model_version": model_version},
        budget=budget or RunBudget(),
        provider=provider,
        tools=SyntheticToolBinding.registry,
        fit=fit,
        validate=validate,
        event=event,
        retriever=retriever,
        deadline=deadline,
        strict_open_code=code_violation,
    )
    return outcome, fit_requests, events


def test_row_a_never_exposes_retrieval_and_fixed_mode_rejects_extra_knobs(tmp_path):
    provider = Script(
        ("consult", {"query": "papers"}),
        ("fit_fixed", {"history": 64, "learning_rate": 0.1}),
        ("fit_fixed", {"history": True}),
        ("fit_fixed", {"history": 64}),
        ("finish", {}),
    )
    outcome, requests, events = run(tmp_path, provider, retriever=SyntheticRetriever())
    assert outcome.status == "locked"
    assert len(requests) == 1 and requests[0].history == 64
    assert sum(kind == "action_failed" for kind, _ in events) == 3
    assert not any(kind.startswith("retrieval_") for kind, _ in events)
    assert all(set(actions) == {"fit_fixed", "finish"} for _, actions, _ in provider.calls)
    assert all("synthetic-passage" not in prompt for prompt, _, _ in provider.calls)


def test_row_b_requires_consultation_and_records_passage_use(tmp_path):
    provider = Script(
        ("fit_fixed", {"history": 64}),
        ("consult", {"query": "causal alignment"}),
        (
            "fit_fixed",
            {
                "history": 64,
                "evidence": [{"passage_id": "synthetic-passage-1", "disposition": "used", "reason": "Align at window end"}],
            },
        ),
        ("finish", {}),
    )
    outcome, requests, events = run(tmp_path, provider, condition="B1", retriever=SyntheticRetriever())
    assert "fit_fixed" not in provider.calls[0][1]
    assert "synthetic-passage-1" in provider.calls[2][0]
    assert outcome.status == "locked" and len(requests) == 1
    retrieval = next(body for kind, body in events if kind == "retrieval_returned")
    assert retrieval["query"] == "causal alignment"
    assert retrieval["passages"][0]["location"] == "fixture text"
    disposition = next(body for kind, body in events if kind == "evidence_disposition")
    assert disposition["action"] == "fit_fixed" and disposition["decision"] == 3
    assert disposition["disposition"] == "used"


def test_row_b_missing_or_failed_retriever_does_not_become_row_a(tmp_path):
    class BrokenRetriever(SyntheticRetriever):
        def retrieve(self, *args, **kwargs):
            raise RuntimeError("index unavailable")

    with pytest.raises(MissingAdapterError, match="Task 3"):
        run(tmp_path, Script(), condition="B2")
    provider = Script(("consult", {"query": "Try"}), ("finish", {}))
    outcome, requests, events = run(
        tmp_path, provider, condition="B2", budget=RunBudget(max_decisions=2), retriever=BrokenRetriever()
    )
    assert outcome.status == "failed" and "consultation unmet" in outcome.reason
    assert not requests
    assert any(kind == "retrieval_failed" for kind, _ in events)


@pytest.mark.parametrize("condition", ["B1", "B2", "B3"])
def test_row_b_does_not_invent_missing_passage_attribution(tmp_path, condition):
    provider = Script(("consult", {"query": "alignment"}), ("fit_fixed", {"history": 64}), ("finish", {}))
    outcome, requests, events = run(tmp_path, provider, condition=condition, retriever=SyntheticRetriever(),
                                    budget=RunBudget(max_decisions=3))
    assert len(requests) == 1 and outcome.checkpoint.path.exists()
    assert outcome.status == "failed" and "passage attribution unmet" in outcome.reason
    assert not any(kind == "evidence_disposition" for kind, _ in events)
    assert next(body for kind, body in events if kind == "unattributed_passages")["passage_ids"] == ["synthetic-passage-1"]


def test_row_b_accepts_explicit_non_use_on_finish(tmp_path):
    evidence = {"passage_id": "synthetic-passage-1", "disposition": "rejected",
                "reason": "This passage applies to noncausal filtering, outside the causal prediction constraint."}
    provider = Script(("consult", {"query": "alignment"}), ("fit_fixed", {"history": 64}),
                      ("finish", {}), ("finish", {"evidence": [evidence]}))
    outcome, _, events = run(tmp_path, provider, condition="B2", retriever=SyntheticRetriever())
    assert outcome.status == "locked"
    assert any(kind == "action_failed" and "synthetic-passage-1" in body["error"] for kind, body in events)
    assert [(body["decision"], body["reason"]) for kind, body in events if kind == "evidence_disposition"] == [(4, evidence["reason"])]


def test_local_retrieval_timeout_is_distinct_and_unbilled(tmp_path):
    class SearchTimeout(SyntheticRetriever):
        def retrieve(self, *args, **kwargs):
            raise LocalRetrievalTimeout("Local search deadline")

    outcome, requests, events = run(tmp_path, Script(("consult", {"query": "alignment"})), condition="B3",
                                    retriever=SearchTimeout(), budget=RunBudget(max_decisions=1))
    assert outcome.status == "failed" and not requests
    detail = next(body for kind, body in events if kind == "retrieval_failed")
    assert detail["failure_class"] == "local_retrieval_timeout"
    assert detail["usage"]["gross_usd"] == 0
    assert not any(kind == "provider_failed" for kind, _ in events)


def test_local_bm25_exception_has_zero_cost_without_masking_paid_dispatch(tmp_path, monkeypatch):
    from emg_experiments.evidence import RunEvidence
    from emg_experiments.runner import _account
    from emg_experiments.task3 import development_retriever

    def broken_search(*args, **kwargs):
        raise RuntimeError("Local BM25 test exception")

    retriever = development_retriever()
    monkeypatch.setattr(retriever._tool, "search_papers", broken_search)
    outcome, _, events = run(tmp_path, Script(("consult", {"query": "alignment"})), condition="B2",
                             retriever=retriever, budget=RunBudget(max_decisions=1))
    detail = next(body for kind, body in events if kind == "retrieval_failed")
    assert outcome.status == "failed" and detail["error_type"] == "RuntimeError"
    evidence = RunEvidence(tmp_path / "billing")
    evidence.start({})
    evidence.event("retrieval_failed", detail)
    metadata = {"stage": "formal", "configuration": {"accounting": {"compute_gross_usd_upper_per_run": 0}}}
    assert _account(evidence, metadata, None)["cost"]["gross_usd"] == 0
    assert detail["failure_class"] == "local_retrieval_failure"
    evidence.event("provider_request", {"decision": 2, "http_observed": True})
    evidence.event("provider_http_dispatch", {"decision": 2, "operation": "generate_content", "attempt": 1})
    assert _account(evidence, metadata, None)["cost"]["gross_usd"] is None


def test_tool_pipeline_rejects_validation_provenance_and_invalid_order(tmp_path):
    rms = {"id": "f", "tool": "rms", "source": "train", "params": {"rms_width": 16}}
    window = {"id": "w", "tool": "windowing", "source": "f", "params": {"history": 64}}
    ridge = {"id": "r", "tool": "ridge", "source": "w", "params": {"alpha": 0.25}}
    provider = Script(
        ("fit_tools", {"steps": [{**rms, "source": "validation"}, window, ridge]}),
        ("fit_tools", {"steps": [{**window, "source": "train"}, {**rms, "source": "w"}, {**ridge, "source": "f"}]}),
        ("fit_tools", {"steps": [rms, {**window, "params": {"history": 512}}, ridge]}),
        ("fit_tools", {"steps": [rms, window, ridge]}),
        ("validation_by_load", {"attempt": 1}),
        ("finish", {}),
    )
    outcome, requests, events = run(tmp_path, provider, condition="A2")
    assert outcome.status == "locked" and len(requests) == 1
    assert [step.tool for step in requests[0].steps] == ["rms", "windowing", "ridge"]
    assert "fit_fixed" in provider.calls[0][1] and "fit_code" not in provider.calls[0][1]
    assert next(body for kind, body in events if kind == "tool_returned")["validation"]["by_load"]["1360"] == 5


def test_failed_fits_consume_attempts_and_earliest_lowest_checkpoint_wins(tmp_path):
    provider = Script(
        ("fit_fixed", {"history": 512}),
        ("fit_fixed", {"history": 256}),
        ("fit_fixed", {"history": 128}),
        ("fit_fixed", {"history": 64}),
        ("finish", {}),
    )
    outcome, requests, events = run(tmp_path, provider, fit_faults=(1,))
    assert [request.attempt for request in requests] == [1, 2, 3]
    assert [attempt["status"] for attempt in outcome.attempts] == ["timeout", "valid", "valid"]
    assert outcome.selected_attempt == 2
    assert outcome.checkpoint.path.read_text(encoding="utf-8") == "2"
    assert checkpoint_hash(outcome.checkpoint.path) == outcome.checkpoint.sha256
    assert next(body for kind, body in events if kind == "checkpoint_locked")["attempt"] == 2
    assert "fit_fixed" not in provider.calls[3][1]


def test_finish_without_a_valid_checkpoint_records_the_fit_failure(tmp_path):
    provider = Script(("fit_fixed", {"history": 64}), ("finish", {}))
    outcome, requests, events = run(tmp_path, provider, fit_faults=(1,))
    assert outcome.status == "failed" and len(requests) == 1
    assert outcome.reason == "no valid checkpoint after attempt 1 reached the time limit during fit"
    assert outcome.attempts[0]["failure_phase"] == "fit"
    assert next(body for kind, body in events if kind == "no_valid_checkpoint")["reason"] == outcome.reason


@pytest.mark.parametrize("used, expected", [(21, "token budget exceeded"), (None, "provider usage unknown")])
def test_budget_exhaustion_stops_before_fit(tmp_path, used, expected):
    provider = Script(("fit_fixed", {"history": 64}, used))
    outcome, requests, events = run(tmp_path, provider, budget=RunBudget(max_total_tokens=20))
    assert outcome.status == "failed" and outcome.reason == expected
    assert not requests and len(provider.calls) == 1
    assert any(kind == "provider_usage" for kind, _ in events)
    assert provider.calls[0][2]["remaining_tokens"] == 20


@pytest.mark.parametrize("provider_raises", [False, True])
def test_100_token_cap_110_usage_disqualifies_prior_checkpoint(tmp_path, provider_raises):
    class Provider(Script):
        def decide(self, *args, **kwargs):
            reply = super().decide(*args, **kwargs)
            if provider_raises and len(self.calls) == 2:
                raise ProviderError("Actual usage exceeded allowance", status="usage_exhausted", usage=reply.usage,
                                    model_version=reply.model_version, stage="generate_content",
                                    failure_class="resource_limit_exceeded")
            return reply

    provider = Provider(("fit_fixed", {"history": 64}, 60), ("finish", {}, 50))
    outcome, requests, events = run(tmp_path, provider, budget=RunBudget(max_total_tokens=100))
    assert len(requests) == 1 and len(provider.calls) == 2
    assert outcome.status == "failed" and outcome.reason == "token budget exceeded"
    assert outcome.usage["total_tokens"] == 110
    assert outcome.checkpoint.path.exists() and outcome.validation["mae"] == 5
    assert [body["total_tokens"] for kind, body in events if kind == "token_protocol_violation"] == [110]
    assert any(kind == "checkpoint_preserved" for kind, _ in events)
    assert not any(kind == "checkpoint_locked" for kind, _ in events)


def test_exact_token_cap_is_exhaustion_without_protocol_violation(tmp_path):
    provider = Script(("fit_fixed", {"history": 64}, 100))
    outcome, _, events = run(tmp_path, provider, budget=RunBudget(max_total_tokens=100))
    assert outcome.status == "locked" and outcome.reason == "token budget exhausted"
    assert len(provider.calls) == 1
    assert not any(kind == "token_protocol_violation" for kind, _ in events)


def test_confirmed_code_violation_preserves_but_disqualifies_earlier_checkpoint(tmp_path):
    provider = Script(("fit_fixed", {"history": 64}), ("fit_code", {"code": "def fit(): pass"}), ("finish", {}))
    outcome, requests, events = run(tmp_path, provider, condition="A3", code_violation=True)
    assert [request.kind for request in requests] == ["fixed", "code"] and len(provider.calls) == 2
    assert outcome.status == "failed" and "open-code compliance violation" in outcome.reason
    assert outcome.attempts[-1]["status"] == "noncompliant" and outcome.checkpoint.path.exists()
    assert any(kind == "checkpoint_preserved" for kind, _ in events)
    assert any(kind == "code_compliance_violation" and body["attempt"] == 2 for kind, body in events)


def test_wall_clock_exhaustion_preserves_completed_attempt(tmp_path, monkeypatch):
    from emg_experiments import workflow

    wall = SimpleNamespace(now=0.0)
    monkeypatch.setattr(workflow, "time", SimpleNamespace(monotonic=lambda: wall.now))

    class TimedScript(Script):
        def decide(self, *args, **kwargs):
            decision = super().decide(*args, **kwargs)
            if len(self.calls) == 2:
                wall.now = 20.0
            return decision

    provider = TimedScript(("fit_fixed", {"history": 64}), ("fit_fixed", {"history": 128}))
    outcome, requests, _ = run(tmp_path, provider, budget=RunBudget(timeout_s=10))
    assert outcome.status == "locked" and outcome.reason == "time limit exhausted"
    assert len(requests) == 1 and outcome.remaining_s == 0


def test_provider_version_mismatch_preserves_artifact_as_failed_run(tmp_path):
    class ChangedVersion(Script):
        def decide(self, *args, **kwargs):
            decision = super().decide(*args, **kwargs)
            if len(self.calls) == 2:
                decision.model_version = "test-v2"
            return decision

    provider = ChangedVersion(("fit_fixed", {"history": 64}), ("fit_fixed", {"history": 128}))
    outcome, requests, events = run(tmp_path, provider, model_version="test-v1")
    assert outcome.status == "failed" and "model version" in outcome.reason
    assert len(requests) == 1 and outcome.checkpoint.path.exists()
    assert any(kind == "model_version_mismatch" for kind, _ in events)
    assert any(kind == "checkpoint_preserved" for kind, _ in events)
    assert not any(kind == "checkpoint_locked" for kind, _ in events)


def test_external_wall_clock_deadline_stops_before_provider_call(tmp_path, monkeypatch):
    from emg_experiments import workflow

    monkeypatch.setattr(workflow, "time", SimpleNamespace(monotonic=lambda: 10.0))
    provider = Script()
    outcome, requests, _ = run(tmp_path, provider, deadline=9.0)
    assert not requests and not provider.calls
    assert outcome.status == "failed" and outcome.reason == "time limit exhausted"


def test_formal_full_output_is_never_clipped_and_retries_are_audited(tmp_path):
    class BoundedScript(Script):
        def decide(self, prompt, actions, **kwargs):
            assert kwargs["strict_output_limit"] and kwargs["max_output_tokens"] == 16_384
            observe = kwargs["event"]
            if kwargs["remaining_tokens"] < 16_884:
                observe("provider_local_rejection", {"operation": "generate_content", "pre_count_tokens": 500})
                raise ProviderError("The full requested output limit does not fit within the remaining token allowance.",
                                    status="usage_exhausted", usage=NO_USAGE, stage="pre_dispatch",
                                    failure_class="local_budget_rejection")
            observe("provider_http_result", {"operation": "generate_content", "attempt": 1, "http_status": 429})
            observe("provider_http_result", {"operation": "generate_content", "attempt": 2, "http_status": 200})
            return super().decide(prompt, actions, **kwargs)

    provider = BoundedScript(("fit_fixed", {"history": 64}, 16_600))
    outcome, requests, events = run(tmp_path, provider, budget=RunBudget(
        max_total_tokens=32_768, max_output_tokens=16_384, strict_output_limit=True,
    ))
    assert outcome.status == "locked" and len(requests) == 1
    assert outcome.usage["total_tokens"] == 16_600
    assert "full requested output limit" in outcome.reason
    assert [(body["decision"], body["http_status"]) for kind, body in events if kind == "provider_http_result"] == [
        (1, 429), (1, 200),
    ]
    assert [body["decision"] for kind, body in events if kind == "provider_local_rejection"] == [2]


def test_fixture_scaler_uses_training_and_predictions_are_causal(tmp_path):
    import json

    from emg_experiments.adapters import FitRequest

    @dataclass
    class TrainingExample:
        emg: tuple[float, ...]
        angles: tuple[float, ...]

    adapter = SyntheticToolBinding()
    train = [TrainingExample(tuple(float(i) for i in range(100)), tuple(float(2 * i) for i in range(100)))]
    checkpoint = adapter.fit(FitRequest(1, 0, "fixed", history=64), train, tmp_path, 10)
    parameters = json.loads(Path(checkpoint.path).read_text(encoding="utf-8"))
    assert parameters["preprocessing"][0][1]["center"] == 49.5
    input_emg = (9000.0,) * 80
    changed_future = (*input_emg[:70], *((-7000.0,) * 10))
    original = adapter.predict(checkpoint, input_emg, start_index=63, max_history=512, timeout_s=10)
    changed = adapter.predict(checkpoint, changed_future, start_index=63, max_history=512, timeout_s=10)
    assert original[:7] == changed[:7]
    assert original[7:] != changed[7:]
    assert checkpoint_hash(checkpoint.path) == checkpoint.sha256
