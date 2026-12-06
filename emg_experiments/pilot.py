"""Training-only model qualification and resumable pilot evidence."""

from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from statistics import fmean
from typing import Any, Mapping, Sequence

from .data import (
    FIRST_SCORE, PREDICTION_FIELDS, Coverage, Dataset, Recording, TrainingRecording, check_keys,
    checkpoint_hash, file_hash, prediction_rows, validation_mae,
)
from .evidence import RunEvidence, atomic_text, digest, exclusive_directory, index_runs, now, read_json, write_json
from .provider import (GeminiProvider, ModelDecision, ProviderError, UNKNOWN_USAGE, V3_RETRY_POLICY,
                       cost_for_calls, cost_from_usage, summarize_usage)
from .config import BOUNDED_PILOT_PROTOCOLS, rate_ceiling


PILOT_SESSIONS = 3
MIN_SUCCESSES = 2
MAX_REPAIRS = 1
TERMINAL = {"succeeded", "failed", "interrupted", "timeout"}
INFRASTRUCTURE_FAILURES = {"generation_throttling", "pre_count_throttling", "infrastructure_failure", "provider_access"}
INSPECT_ACTION = {
    "inspect_training": {
        "type": "object", "properties": {}, "additionalProperties": False,
        "description": "Inspect bounded aggregate statistics from fit recordings.",
    },
}
SUBMIT_ACTION = {
    "submit_predictor": {
        "type": "object", "properties": {"code": {"type": "string", "minLength": 1, "maxLength": 12_000,
                                                "description": "Complete Python predictor source."}},
        "required": ["code"], "additionalProperties": False,
        "description": "Submit a short Python predictor for isolated fit and holdout prediction.",
    },
}
PILOT_SCHEMA_VERSION = 2
PILOT_PROMPT = """Complete a small execution pilot for elbow angle estimation from biceps EMG.
The fixture uses only official training recordings, with a separate whole-recording fit/holdout partition.
The only permitted signal is causal biceps_emg_raw history ending at the current sample. Fit preprocessing and model on fit recordings only.
The target is elbow_angle. Keep recording boundaries independent. Use no metadata, target history, future samples, web access or network.
Call the inspection tool before writing one short Python predictor. Fit one candidate per submission. Produce a finite prediction in degrees at every held-out index from zero-based sample 511 onward.
The controller attaches the original recording and sample keys. Keep all raw recordings local. The pilot measures execution, with no accuracy threshold.
"""


@dataclass(frozen=True)
class PilotConfig:
    fit_ids: tuple[str, ...]
    holdout_ids: tuple[str, ...]
    samples_per_recording: int
    seed: int
    timeout_s: float
    token_budget: int
    max_output_tokens: int

    def __post_init__(self) -> None:
        for name in ("fit_ids", "holdout_ids"):
            ids = getattr(self, name)
            if not isinstance(ids, (list, tuple)) or not ids or any(not isinstance(item, str) or not item for item in ids):
                raise ValueError(f"Pilot {name} must contain recording IDs.")
            object.__setattr__(self, name, tuple(ids))
        ids = self.fit_ids + self.holdout_ids
        if len(set(ids)) != len(ids):
            raise ValueError("Pilot fit and holdout must be disjoint, with unique recording IDs.")
        for name in ("samples_per_recording", "token_budget", "max_output_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"Pilot {name} must be a positive integer.")
        if self.samples_per_recording <= FIRST_SCORE:
            raise ValueError("Pilot recordings must include zero-based sample index 511.")
        if self.max_output_tokens >= self.token_budget:
            raise ValueError("Pilot token_budget must exceed the per-call output cap.")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Pilot seed must be a nonnegative integer.")
        if type(self.timeout_s) not in (int, float) or not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("Pilot timeout_s must be positive and finite.")


@dataclass(frozen=True)
class PilotFixture:
    fit: tuple[TrainingRecording, ...]
    holdout: tuple[tuple[Recording, TrainingRecording], ...]
    sha256: str


def build_fixture(dataset: Dataset, config: PilotConfig) -> PilotFixture:
    """Select contiguous prefixes of disjoint official training recordings."""
    if not dataset.official:
        raise ValueError("Live pilot requires the official training split.")
    allowed = {record.recording_id: record for record in dataset.recordings("train")}
    selected = {}
    for recording_id in config.fit_ids + config.holdout_ids:
        if recording_id not in allowed:
            raise ValueError(f"Pilot recording is outside official training: {recording_id}")
        record = allowed[recording_id]
        if record.n_samples < config.samples_per_recording:
            raise ValueError(f"Pilot prefix exceeds recording length: {recording_id}")
        item = dataset.load_train(record)
        length = config.samples_per_recording
        selected[recording_id] = (replace(record, n_samples=length), TrainingRecording(item.emg[:length], item.angles[:length]))
    fixture_hash = digest({name: asdict(item) for name, (_, item) in selected.items()})
    fit = tuple(selected[name][1] for name in config.fit_ids)
    holdout = tuple(selected[name] for name in config.holdout_ids)
    return PilotFixture(fit, holdout, fixture_hash)


def run_pilot(
    providers: Sequence[GeminiProvider], fixture: PilotFixture, worker: Any, config: PilotConfig,
    out_dir: Path, *, metadata: Mapping[str, Any], rates_by_model: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict:
    """Attempt three fresh sessions on each accessible model and preserve interrupted slots."""
    from .worker import WORKER_CONTRACT

    setup_started = time.monotonic()
    ids = [provider.model_id for provider in providers]
    if len(ids) != 2 or len(set(model.removeprefix("models/") for model in ids)) != 2:
        raise ValueError("Freeze two distinct course API models before running the pilot.")
    if not all(provider.enabled for provider in providers):
        raise ValueError("Pilot requires explicit live authorization for both model lookups.")
    worker.preflight()
    rate_cards = rates_by_model or {}
    prompt = PILOT_PROMPT + "\n" + WORKER_CONTRACT
    metadata = dict(metadata)
    protocol = metadata.get("protocol")
    bounded = protocol in BOUNDED_PILOT_PROTOCOLS
    if bounded:
        retry_limit = V3_RETRY_POLICY["max_additional_attempts_per_request"]
        if any(provider.infrastructure_retries != retry_limit for provider in providers):
            raise ValueError(f"The pilot requires exactly {retry_limit} additional infrastructure retries for both models.")
        maximum_output = (2 + MAX_REPAIRS) * config.max_output_tokens
        if maximum_output >= config.token_budget:
            raise ValueError("The session cap must leave input-token headroom for inspection, prediction and repair.")
        metadata["resource_policy"] = {
            "provider_retry_policy": V3_RETRY_POLICY, "maximum_model_requests": 2 + MAX_REPAIRS,
            "maximum_output_tokens_for_all_model_requests": maximum_output,
            "headroom_for_all_pre_counted_input_tokens": config.token_budget - maximum_output,
            "require_full_output_limit": True,
        }
    frozen = {
        "schema_version": PILOT_SCHEMA_VERSION, "stage": "pilot", "fixture_sha256": fixture.sha256,
        "coverage": asdict(Coverage(FIRST_SCORE)), "prediction_fields": PREDICTION_FIELDS,
        "config": asdict(config), "models": {provider.model_id: asdict(provider.spec) for provider in providers},
        "model_order": ids, "sessions_per_model": PILOT_SESSIONS, "minimum_successes": MIN_SUCCESSES,
        "max_repairs": MAX_REPAIRS, "prompt": prompt,
        "actions": {**INSPECT_ACTION, **SUBMIT_ACTION}, "rates": rate_cards, "metadata": metadata,
    }
    manifest_hash = digest(frozen)
    with exclusive_directory(out_dir):
        freeze_path = out_dir / "pilot_manifest.json"
        if freeze_path.exists():
            if digest(read_json(freeze_path)) != manifest_hash:
                raise ValueError("Pilot configuration changed. Use a new explicitly approved pilot directory.")
        else:
            write_json(freeze_path, frozen)
        setup_path = out_dir / "pilot_setup.json"
        if not setup_path.exists():
            write_json(setup_path, {"seconds": time.monotonic() - setup_started})
        report = {"schema_version": PILOT_SCHEMA_VERSION, "stage": "pilot", "pilot_manifest_sha256": manifest_hash,
                  "paper_selection_sha256": metadata.get("paper_selection_sha256"),
                  "provider_routes": metadata.get("provider_routes"),
                  "retrieval_identity": metadata.get("retrieval_identity"),
                  "approved_gross_usd": metadata.get("approved_gross_usd"),
                  "planned_maximum_gross_usd": metadata.get("planned_maximum_gross_usd"),
                  "shared_setup_seconds": read_json(setup_path)["seconds"], "models": {}}
        if protocol:
            report.update(protocol=protocol, effective_rates=rate_cards)
        if bounded:
            report["resource_policy"] = metadata["resource_policy"]
        all_sessions = []
        billing_stop = None
        for model_index, provider in enumerate(providers, 1):
            availability_path = out_dir / f"model-{model_index}-availability.json"
            if availability_path.exists():
                availability = read_json(availability_path)
            else:
                lookup_started = time.monotonic()
                lookup_events = []

                def observe_lookup(name, fields):
                    lookup_events.append({"event": name, "timestamp": now(), **fields})

                lookup_options = {"event": observe_lookup} if bounded else {}
                try:
                    availability = {
                        "status": "available", "metadata": provider.check_available(
                            config.max_output_tokens, config.timeout_s, **lookup_options),
                    }
                except ProviderError as exc:
                    availability = {"status": exc.status, "error": str(exc)}
                    if bounded:
                        availability.update(failure_category=_provider_failure_category(exc),
                                            failure_stage=exc.stage, response_evidence=exc.response_evidence)
                if bounded:
                    availability["events"] = lookup_events
                availability["lookup_seconds"] = time.monotonic() - lookup_started
                write_json(availability_path, availability)

            sessions = []
            generation = "unverified"
            generation_error = None
            if availability["status"] == "available":
                for number in range(1, PILOT_SESSIONS + 1):
                    slot = f"pilot-model-{model_index}-session-{number}"
                    evidence = RunEvidence(out_dir / slot)
                    rates = rate_cards.get(provider.model_id)
                    if evidence.manifest.exists():
                        session = _reconcile_session(evidence, rates)
                    else:
                        if protocol and (billing_stop or generation in {"access_denied", "model_unavailable"}):
                            break
                        if protocol:
                            reservation = config.token_budget * rate_ceiling(rates, require_expiry=True) / 1_000_000
                            spent = math.fsum(item["cost"]["gross_usd"] for item in all_sessions)
                            if spent + reservation > metadata["approved_gross_usd"] + 1e-12:
                                billing_stop = "The next session reservation exceeds the remaining approved pilot cap."
                                break
                        session = _run_session(
                            provider, fixture, worker, config, prompt, evidence,
                            {"run_id": slot, "model_id": provider.model_id, "repetition": number, "seed": config.seed,
                             "stage": "pilot", "model_settings": asdict(provider.spec), "model_metadata": availability["metadata"],
                             "pilot_manifest_sha256": manifest_hash, "human_interventions": [], "protocol": protocol},
                            rates,
                        )
                    sessions.append(session)
                    all_sessions.append(session)
                    index_runs(out_dir, all_sessions)
                    provider_status = session.get("provider_status")
                    if provider_status in {"access_denied", "model_unavailable"}:
                        generation = provider_status
                        generation_error = session.get("reason")
                    elif session.get("model_versions") and generation == "unverified":
                        generation = "responded"
                    if protocol:
                        charges = [item["cost"]["gross_usd"] for item in all_sessions]
                        if any(charge is None for charge in charges):
                            billing_stop = "Unresolved generation charges. Reconcile billing before further generation."
                        elif math.fsum(charges) > metadata["approved_gross_usd"] + 1e-12:
                            billing_stop = "Recorded gross charges exceeded the approved pilot cap."
            report["models"][provider.model_id] = {"spec": asdict(provider.spec), "availability": availability, "sessions": sessions}
            if protocol:
                report["models"][provider.model_id]["generation_status"] = generation
                report["models"][provider.model_id]["generation_error"] = generation_error
            if bounded:
                _report_provider_outcomes(report["models"][provider.model_id], provider.model_id)
        if protocol:
            report["billing_stop_reason"] = billing_stop
        report["usage"] = summarize_usage([session["usage"] for session in all_sessions])
        costs = [session["cost"]["gross_usd"] for session in all_sessions]
        report["estimated_gross_usd"] = None if any(cost is None for cost in costs) else math.fsum(costs)
        report["qualification"] = qualify_pilot(report)
        write_json(out_dir / "pilot_report.json", report)
        index_runs(out_dir, all_sessions)
    return report


def _provider_failure_category(error: ProviderError) -> str:
    if error.status in {"authentication_failed", "access_denied", "model_unavailable", "adc_unavailable"}:
        return "provider_access"
    if error.status == "unknown_usage" or (error.stage == "generate_content" and error.usage.get("total_tokens") is None):
        return "unresolved_usage"
    return getattr(error, "failure_class", None) or {
        "invalid_action": "model_output_failure",
        "usage_exhausted": "local_budget_rejection", "quota_unavailable": "infrastructure_failure",
    }.get(error.status, "infrastructure_failure")


def _report_provider_outcomes(model: dict, model_id: str) -> None:
    sessions = model["sessions"]
    infrastructure = [
        {key: session.get(key) for key in ("run_id", "failure_category", "failure_stage", "provider_status", "reason",
                                          "infrastructure_retries", "generation_dispatches")}
        for session in sessions if session.get("failure_category") in INFRASTRUCTURE_FAILURES
    ]
    if model["availability"].get("failure_category") in INFRASTRUCTURE_FAILURES:
        infrastructure.append({"failure_category": model["availability"]["failure_category"],
                               "failure_stage": model["availability"].get("failure_stage"),
                               "reason": model["availability"].get("error")})
    model["infrastructure_failures"] = infrastructure
    model["session_failure_counts"] = dict(Counter(
        session["failure_category"] for session in sessions if session.get("failure_category")))
    model["generation_dispatches"] = sum(session.get("generation_dispatches", 0) for session in sessions)
    lookup_retries = sum(item["event"] == "provider_http_dispatch" and item.get("attempt", 1) > 1
                         for item in model["availability"].get("events", []))
    model["infrastructure_retries"] = lookup_retries + sum(session.get("infrastructure_retries", 0) for session in sessions)
    if any(session["status"] == "succeeded" for session in sessions):
        return
    attempted = [session for session in sessions if session.get("generation_dispatches") and session.get("reason")]
    if model["generation_status"] == "unverified" and attempted:
        categories = {session.get("failure_category") for session in attempted}
        if "unresolved_usage" in categories:
            model["generation_status"] = "billing_unresolved"
        elif categories == {"generation_throttling"}:
            model["generation_status"] = "generation_throttled"
        elif categories <= INFRASTRUCTURE_FAILURES:
            model["generation_status"] = "infrastructure_unavailable"
        else:
            model["generation_status"] = "generation_failed"
        model["generation_error"] = attempted[-1]["reason"]
    if model_id == "gemini-4-neon" and infrastructure and (
        len(infrastructure) == PILOT_SESSIONS
        or model["availability"].get("failure_category") in INFRASTRUCTURE_FAILURES
        or model["generation_status"] in {"access_denied", "model_unavailable"}
    ):
        model["fallback_recommendation"] = (
            "Review the recorded Neon infrastructure or access failures. Consider the predetermined "
            "gemini-3.8-flash fallback only after explicit approval.")


def _reconcile_session(evidence: RunEvidence, rates: Mapping[str, Any] | None) -> dict:
    session = read_json(evidence.manifest)
    if session["status"] != "running":
        return session
    usage_calls = []
    pending = False
    incomplete_log = False
    fit_attempts = 0
    repairs = 0
    bounded = session.get("protocol") in BOUNDED_PILOT_PROTOCOLS
    decisions_with_repair = set()
    dispatched_repairs = set()
    generation_attempts = {}
    infrastructure_retries = 0
    if evidence.events.exists():
        with evidence.events.open("rb") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    incomplete_log = True
                    continue
                if not line.endswith(b"\n"):
                    incomplete_log = True
                kind = event["event"]
                if bounded and kind == "provider_request" and event["repair"]:
                    decisions_with_repair.add(event["decision"])
                if bounded and kind == "provider_http_dispatch":
                    infrastructure_retries += int(event["attempt"] > 1)
                    if event["operation"] == "generate_content":
                        key = event["decision"], event["attempt"]
                        generation_attempts[key] = dict(UNKNOWN_USAGE)
                        if event["decision"] in decisions_with_repair:
                            dispatched_repairs.add(event["decision"])
                if bounded and kind == "provider_http_result" and event["operation"] == "generate_content":
                    key = event["decision"], event["attempt"]
                    if key in generation_attempts:
                        generation_attempts[key] = event["usage"]
                    else:
                        incomplete_log = True
                if not bounded and kind == "provider_request":
                    pending = True
                    repairs += int(event["repair"])
                elif not bounded and kind in ("provider_decision", "provider_failure"):
                    usage_calls.append(event["usage"])
                    pending = False
                elif kind == "fit_started":
                    fit_attempts += 1
    transport = {}
    if bounded:
        repairs = len(dispatched_repairs)
        usage_calls = list(generation_attempts.values())
        pending = any(usage.get("total_tokens") is None for usage in usage_calls)
        transport = {"generation_dispatches": len(generation_attempts),
                     "infrastructure_retries": infrastructure_retries, "failure_category": "interrupted"}
    reason = "In-progress pilot session preserved without retry"
    if not incomplete_log:
        evidence.event("interrupted", {"reason": reason})
    elapsed = datetime.fromisoformat(now()) - datetime.fromisoformat(session["started_at"])
    known_usage = summarize_usage(usage_calls)
    usage = dict(UNKNOWN_USAGE) if pending or incomplete_log else known_usage
    return evidence.finish(
        "interrupted", reason=reason, usage=usage, accounted_call_usage=known_usage,
        cost=cost_from_usage(usage, rates) if pending or incomplete_log else cost_for_calls(usage_calls, rates),
        fit_attempts=fit_attempts, repairs=repairs,
        seconds=max(0.0, elapsed.total_seconds()), seconds_status="upper_bound_to_reconciliation", **transport,
    )


def _training_summary(fixture: PilotFixture) -> dict:
    points = [value for recording in fixture.fit for value in recording.emg]
    angles = [value for recording in fixture.fit for value in recording.angles]
    return {
        "recordings": len(fixture.fit), "samples": len(points),
        "mean_abs_emg": fmean(abs(value) for value in points), "mean_elbow_angle": fmean(angles),
    }


def _run_session(
    provider: GeminiProvider, fixture: PilotFixture, worker: Any, config: PilotConfig,
    base_prompt: str, evidence: RunEvidence, header: dict, rates: Mapping[str, Any] | None,
) -> dict:
    from .worker import PredictorError, WorkerError, WorkerUnavailable

    started = time.monotonic()
    usage_calls: list[Mapping[str, int | None]] = []
    provider_versions = set()
    repairs = 0
    fit_attempts = 0
    tool_called = False
    summary = None
    failure = None
    first_failure = None
    previous_source = None
    provider_status = None
    last_provider_failure_status = None
    failure_category = None
    failure_stage = None
    repair_hint = None
    generation_dispatches = 0
    infrastructure_retries = 0
    bounded = header.get("protocol") in BOUNDED_PILOT_PROTOCOLS
    status = "failed"
    output = {}
    evidence.start({**header, "usage": summarize_usage(usage_calls), "cost": cost_from_usage(UNKNOWN_USAGE, rates)})

    def remaining_time() -> float:
        available = config.timeout_s - (time.monotonic() - started)
        if available <= 0:
            raise TimeoutError("Pilot session reached its time cap.")
        return available

    for request_number in range(1, 3 + MAX_REPAIRS):
        phase = "predictor" if tool_called else "inspection"
        actions = SUBMIT_ACTION if tool_called else INSPECT_ACTION
        prompt = base_prompt
        if summary is not None:
            prompt += "\nTrusted inspection result: " + json.dumps(summary, sort_keys=True)
        if failure is not None:
            prompt += f"\nOne repair is available. The previous {phase} action failed: {repair_hint or failure}"
            if previous_source is not None:
                prompt += "\nPrevious model-written source:\n" + previous_source
        used = summarize_usage(usage_calls)["total_tokens"]
        if used is None or (bounded and cost_for_calls(usage_calls, rates)["gross_usd"] is None):
            failure = "Generation usage or charges could not be reconciled."
            failure_category, failure_stage = "unresolved_usage", "local"
            first_failure = first_failure or failure
            break
        remaining_tokens = config.token_budget - used
        if remaining_tokens <= 0:
            failure = "Pilot token allowance exhausted."
            failure_category, failure_stage = "local_budget_rejection", "local"
            first_failure = first_failure or failure
            break
        is_repair = failure is not None
        if is_repair and repairs >= MAX_REPAIRS:
            break
        try:
            timeout = remaining_time()
        except TimeoutError:
            status, failure = "timeout", "Pilot session reached its time cap."
            failure_category, failure_stage = "local_budget_rejection", "local"
            break
        repaired_this_request = False

        def observe(name, fields):
            nonlocal generation_dispatches, infrastructure_retries, repairs, repaired_this_request
            evidence.event(name, {**fields, "decision": request_number, "phase": phase})
            if name == "provider_http_dispatch":
                infrastructure_retries += int(fields["attempt"] > 1)
                if fields["operation"] == "generate_content":
                    generation_dispatches += 1
                    if is_repair and not repaired_this_request:
                        repairs += 1
                        repaired_this_request = True

        if not bounded:
            repairs += int(is_repair)
        provider_options = {"event": observe, "strict_output_limit": True} if bounded else {}
        evidence.event("provider_request", {"decision": request_number, "phase": phase, "prompt": prompt,
                                           "functions": list(actions),
                                           "remaining_tokens": remaining_tokens, "repair": is_repair})
        try:
            decision = provider.decide(prompt, actions, max_output_tokens=config.max_output_tokens,
                                       timeout_s=timeout, remaining_tokens=remaining_tokens, **provider_options)
        except ProviderError as exc:
            provider_status = exc.status
            last_provider_failure_status = exc.status
            failure_category, failure_stage = _provider_failure_category(exc), getattr(exc, "stage", None)
            usage_calls.append(exc.usage)
            if exc.model_version:
                provider_versions.add(exc.model_version)
            failure = str(exc)
            repair_hint = None
            if bounded and (exc.response_evidence or {}).get("finish_reason") == "MAX_TOKENS":
                repair_hint = (
                    "The previous response exhausted its output allowance before providing a complete tool call. "
                    "Return the single offered function immediately, with a short rationale. If submitting a "
                    "predictor, write a compact standard-library module with both fit and predict, and skip "
                    "extra explanation or complex modeling.")
            evidence.event("provider_failure", {"decision": request_number, "phase": phase, "status": exc.status,
                                                "failure_category": failure_category, "failure_stage": failure_stage,
                                                "error": failure, "repair_feedback": repair_hint,
                                                "usage": exc.usage, "retries": exc.retries,
                                                "model_version": exc.model_version,
                                                "response_evidence": exc.response_evidence})
            first_failure = first_failure or failure
            if len(provider_versions) > 1:
                failure = "Provider model version changed within the pilot session."
                failure_category, failure_stage = "infrastructure_failure", "generate_content"
                break
            if exc.status == "invalid_action" and exc.usage["total_tokens"] is not None and repairs < MAX_REPAIRS:
                continue
            status = "timeout" if exc.status == "timeout" else "failed"
            break
        except TimeoutError:
            status, failure = "timeout", "Pilot session reached its time cap."
            failure_category, failure_stage = "local_budget_rejection", "local"
            break

        provider_status = None
        failure_category = failure_stage = repair_hint = None
        usage_calls.append(decision.usage)
        if decision.model_version:
            provider_versions.add(decision.model_version)
        evidence.event("provider_decision", {"decision": request_number, "phase": phase, **asdict(decision)})
        if header.get("protocol") and (not decision.model_version or len(provider_versions) != 1):
            failure = "Provider model version is absent or changed within the pilot session."
            failure_category, failure_stage = "infrastructure_failure", "generate_content"
            first_failure = first_failure or failure
            break
        if decision.usage.get("total_tokens") is None:
            failure = "Gemini response did not report total token usage."
            failure_category, failure_stage = "unresolved_usage", "generate_content"
            first_failure = first_failure or failure
            break
        if decision.usage["total_tokens"] > remaining_tokens:
            failure = "Reported usage exceeded the remaining token allowance."
            failure_category, failure_stage = "local_budget_rejection", "generate_content"
            first_failure = first_failure or failure
            break

        if not tool_called and decision.action == "inspect_training" and not decision.args:
            summary = _training_summary(fixture)
            evidence.event("training_inspection", {"result": summary})
            tool_called = True
            failure = None
            continue

        code = _predictor_source(decision) if tool_called else None
        if code is None:
            failure = "The action must match the offered function and argument schema."
            failure_category, failure_stage = "model_output_failure", "generate_content"
        else:
            previous_source = code
            fit_attempts += 1
            attempt = evidence.directory / f"attempt-{fit_attempts}"
            attempt.mkdir()
            with atomic_text(attempt / "submitted.py") as stream:
                stream.write(code)
            evidence.event("fit_started", {"attempt": fit_attempts, "entrypoint": "fit(recordings, seed)",
                                           "source_sha256": file_hash(attempt / "submitted.py")})
            try:
                output = _execute_predictor(worker, fixture, attempt, code, config.seed, remaining_time)
            except TimeoutError:
                status, failure = "timeout", "Pilot session reached its time cap."
                failure_category, failure_stage = "model_execution_failure", "worker"
                evidence.event("fit_outcome", {"attempt": fit_attempts, "status": status, "error": failure})
                break
            except WorkerUnavailable:
                failure = "The isolated worker became unavailable. Recheck Docker Desktop and the worker image before a new pilot."
                failure_category, failure_stage = "infrastructure_failure", "worker"
                evidence.event("fit_outcome", {"attempt": fit_attempts, "status": "failed", "error": failure})
                break
            except (WorkerError, ValueError) as exc:
                failure = "The isolated fit or holdout prediction failed. Check the fit/predict signatures and full finite predictions."
                failure_category, failure_stage = "model_execution_failure", "worker"
                details = {}
                if isinstance(exc, PredictorError):
                    failure = str(exc)
                    details = {"worker_phase": exc.phase, "predictor_error_class": exc.error_class}
                evidence.event("fit_outcome", {"attempt": fit_attempts, "status": "failed", "error_type": type(exc).__name__,
                                               "error": failure, **details})
            else:
                evidence.event("fit_outcome", {"attempt": fit_attempts, "status": "succeeded", **output})
                status, failure = "succeeded", None
                break
        first_failure = first_failure or failure
        if repairs >= MAX_REPAIRS:
            break

    usage = summarize_usage(usage_calls)
    transport = {}
    if bounded:
        transport = {"failure_category": failure_category, "failure_stage": failure_stage,
                     "last_provider_failure_status": last_provider_failure_status,
                     "generation_dispatches": generation_dispatches, "infrastructure_retries": infrastructure_retries}
    return evidence.finish(
        status, reason=failure, first_failure=first_failure, tool_called=tool_called,
        fit_attempts=fit_attempts, repairs=repairs, model_versions=sorted(provider_versions), usage=usage,
        seconds=time.monotonic() - started, cost=cost_for_calls(usage_calls, rates),
        provider_status=provider_status, local_gpu_hours=0.0, **transport, **output,
    )


def _predictor_source(decision: ModelDecision) -> str | None:
    if decision.action != "submit_predictor" or set(decision.args) != {"code"}:
        return None
    code = decision.args["code"]
    return code if isinstance(code, str) and len(code) <= 12_000 and code.strip() else None


def _execute_predictor(worker: Any, fixture: PilotFixture, attempt: Path, code: str, seed: int, remaining_time) -> dict:
    artifact = attempt / "checkpoint"
    worker.fit(code, fixture.fit, artifact, seed=seed, timeout_seconds=remaining_time())
    predictions = []
    rows = []
    coverage = Coverage(FIRST_SCORE)
    for record, item in fixture.holdout:
        values = worker.predict(artifact, item.emg, start_index=coverage.start_index, timeout_seconds=remaining_time())
        predictions.append((record, values, item.angles))
        rows.extend(prediction_rows(record, values, coverage))
    count = check_keys(rows, [record for record, _ in fixture.holdout], coverage)
    score = validation_mae(predictions, coverage)
    checkpoint = checkpoint_hash(artifact)
    remaining_time()
    output_path = attempt / "holdout_predictions.csv"
    with atomic_text(output_path) as stream:
        writer = csv.writer(stream)
        writer.writerow(PREDICTION_FIELDS)
        writer.writerows(rows)
        remaining_time()
    return {
        "expected_predictions": count, "validation_mae": score["mae"], "validation_mae_by_load": score["by_load"],
        "checkpoint_sha256": checkpoint, "checkpoint": artifact.relative_to(attempt.parent).as_posix(),
        "predictions_file": output_path.relative_to(attempt.parent.parent).as_posix(), "predictions_sha256": file_hash(output_path),
    }


def qualify_pilot(report: Mapping[str, Any]) -> dict:
    """Apply the frozen two-of-three threshold without access to formal results."""
    models = {}
    qualifying = []
    for model_id, model in report["models"].items():
        sessions = model["sessions"]
        successes = sum(
            session.get("status") == "succeeded" and session.get("tool_called") is True
            and not session.get("human_interventions") and session.get("expected_predictions", 0) > 0
            and session.get("fit_attempts", 0) in (1, 2) and session.get("repairs", MAX_REPAIRS + 1) <= MAX_REPAIRS
            for session in sessions
        )
        availability = model["availability"]["status"]
        if availability != "available" or model.get("generation_status") in {"access_denied", "model_unavailable"}:
            status = "unavailable"
        elif len(sessions) != PILOT_SESSIONS or any(session.get("status") not in TERMINAL for session in sessions):
            status = "pending"
        elif report.get("protocol") in BOUNDED_PILOT_PROTOCOLS and all(
            session.get("failure_category") in INFRASTRUCTURE_FAILURES for session in sessions
        ):
            status = "infrastructure_unavailable"
        else:
            status = "qualified" if successes >= MIN_SUCCESSES else "failed"
        if status == "qualified":
            qualifying.append(model_id)
        models[model_id] = {"status": status, "availability": availability, "successes": successes, "sessions": len(sessions)}
    return {"qualifying_model_ids": qualifying, "formal_runs": len(qualifying) * 18, "models": models}
