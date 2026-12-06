"""Fit on training, choose on validation, then perform locked inference on EMG only."""

import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

from langsmith import tracing_context

from .adapters import Checkpoint
from .compliance import CodeComplianceError, fit_review_hints
from .compute import NATIVE_LIFETIME, ensure_native_idle
from .data import (PREDICTION_FIELDS, Dataset, Coverage, check_keys, checkpoint_hash, file_hash,
                   prediction_rows, validation_mae)
from .evidence import (RunEvidence, RunSlot, atomic_text, digest, exclusive_directory, index_runs,
                       read_json, write_json)
from .config import is_amount
from .provider import UNKNOWN_USAGE, USAGE_FIELDS, cost_for_calls, summarize_usage
from .workflow import run_workflow


def _verify_checkpoint(checkpoint: Checkpoint, attempt_dir: Path):
    path = checkpoint.path.resolve(strict=True)
    if not path.is_relative_to(attempt_dir.resolve(strict=True)) or checkpoint.path.is_symlink():
        raise ValueError("Checkpoint must stay inside the allocated attempt directory")
    if checkpoint_hash(path) != checkpoint.sha256:
        raise ValueError("Checkpoint SHA-256 does not match its recorded value")


def _usage_fields(value):
    if isinstance(value, dict) and all(item is None or type(item) is int and item >= 0 for item in value.values()):
        return {field: value.get(field) for field in USAGE_FIELDS}
    return dict(UNKNOWN_USAGE)


def _account(evidence: RunEvidence, metadata: dict, rates: dict | None) -> dict:
    decisions = {}
    logical_usage = {}
    generation = {}
    retrieval_calls = []
    versions = set()
    malformed = False
    if evidence.events.exists():
        with evidence.events.open("rb") as source:
            for line in source:
                try:
                    if not line.endswith(b"\n"):
                        raise ValueError("Incomplete event record")
                    item = json.loads(line)
                    name = item["event"]
                    if name in ("provider_request", "provider_usage") or (
                        name in ("provider_http_dispatch", "provider_http_result")
                        and item.get("operation") == "generate_content"
                    ):
                        decision = item["decision"]
                        if type(decision) is not int or decision < 1:
                            raise ValueError("Invalid decision number")
                    if name == "provider_request":
                        if decision in decisions:
                            raise ValueError("Duplicate decision request")
                        decisions[decision] = item.get("http_observed") is True
                    elif name == "provider_usage":
                        if decision in logical_usage:
                            raise ValueError("Duplicate decision usage")
                        logical_usage[decision] = _usage_fields(item["usage"])
                        if item.get("model_version"):
                            versions.add(item["model_version"])
                    elif name in ("provider_http_dispatch", "provider_http_result") and item.get("operation") == "generate_content":
                        attempt = item["attempt"]
                        if type(attempt) is not int or attempt < 1 or decision not in decisions:
                            raise ValueError("Unidentified generation dispatch")
                        calls = generation.setdefault(decision, {})
                        if name == "provider_http_dispatch" and attempt not in calls:
                            calls[attempt] = None
                        elif name == "provider_http_result" and attempt in calls and calls[attempt] is None:
                            status = item["http_status"]
                            usage = _usage_fields(item["usage"])
                            if status == 200 or (type(status) is int and 400 <= status < 500 and usage["total_tokens"] == 0):
                                calls[attempt] = usage
                            else:
                                calls[attempt] = dict(UNKNOWN_USAGE)
                        else:
                            raise ValueError("Generation result does not match one recorded dispatch")
                    elif name in ("retrieval_returned", "retrieval_failed"):
                        usage = item["usage"]
                        retrieval_calls.append(usage if isinstance(usage, dict) else {})
                except (ValueError, KeyError, TypeError, AttributeError):
                    malformed = True

    usage_calls = []
    pending_dispatches = []
    unresolved_decisions = []
    for decision in sorted(decisions.keys() | logical_usage.keys()):
        reported = logical_usage.get(decision)
        if decisions.get(decision) or decision in generation:
            # Each transport attempt is authoritative. A workflow usage event repeats the
            # completed decision and is useful only as a cross-check, never as another charge.
            calls = generation.get(decision, {})
            for attempt, usage in sorted(calls.items()):
                if usage is None:
                    pending_dispatches.append({"decision": decision, "attempt": attempt})
                usage_calls.append(usage if usage is not None else dict(UNKNOWN_USAGE))
            total = summarize_usage([usage if usage is not None else UNKNOWN_USAGE for usage in calls.values()])
            if (reported is not None and reported["total_tokens"] is not None and total["total_tokens"] is not None
                    and any(reported[key] is not None and total[key] is not None and reported[key] != total[key]
                            for key in USAGE_FIELDS)):
                unresolved_decisions.append(decision)
                usage_calls.append(dict(UNKNOWN_USAGE))
        elif reported is not None:
            usage_calls.append(reported)
        else:
            unresolved_decisions.append(decision)
            usage_calls.append(dict(UNKNOWN_USAGE))
    if malformed:
        usage_calls.append(dict(UNKNOWN_USAGE))
    usage = summarize_usage(usage_calls)
    if metadata["stage"] in ("synthetic", "development"):
        status = "synthetic" if metadata["stage"] == "synthetic" else "offline_development"
        return {"usage": usage, "model_versions": sorted(versions), "retrieval_usage": retrieval_calls,
                "cost": {"status": status, "gross_usd": 0, "actual_out_of_pocket_usd": 0, "local_gpu_hours": 0}}
    gemini = cost_for_calls(usage_calls, rates)
    charges = [call.get("gross_usd") for call in retrieval_calls]
    retrieval = sum(charges) if all(is_amount(charge) for charge in charges) else None
    approved = metadata.get("configuration", {}).get("accounting", {})
    compute = approved.get("compute_gross_usd_per_run")
    if approved.get("compute_gross_usd_upper_per_run") == 0:
        compute = 0
    amounts = (gemini["gross_usd"], retrieval, compute)
    gross = sum(amounts) if all(is_amount(value) for value in amounts) else None
    return {"usage": usage, "model_versions": sorted(versions), "retrieval_usage": retrieval_calls,
            "billing_reconciliation": {"pending_generation_dispatches": pending_dispatches,
                                       "unresolved_decisions": unresolved_decisions, "malformed_event_log": malformed},
            "cost": {"status": "estimated_from_usage" if gross is not None else "unknown",
                     "gross_usd": gross, "gemini": gemini, "retrieval_gross_usd": retrieval,
                     "compute_gross_usd": compute,
                     "actual_out_of_pocket_usd": approved.get("out_of_pocket_usd_per_run"),
                     "local_gpu_hours": approved.get("local_gpu_hours_per_run"),
                     "local_gpu_hours_status": "configured_estimate" if approved.get("local_gpu_hours_per_run") is not None else "unknown"}}


def record_run(
    *, slot: RunSlot, output: Path, dataset: Dataset, coverage: Coverage, budget,
    provider, binding, retriever, worker, metadata: dict, budget_rates: dict | None = None,
    parallel_dispatch: dict | None = None,
) -> dict:
    evidence = RunEvidence(output / slot.run_id)
    if evidence.manifest.exists():
        return evidence.reconcile(account=(lambda: _account(evidence, metadata, budget_rates))
                                  if metadata["stage"] == "formal" else None)
    started = time.monotonic()
    synthetic = not dataset.official
    development = metadata["stage"] == "development"
    strict_open_code = getattr(worker, "strict_compliance", False)
    if development and dataset.splits != {"train", "validation"}:
        raise ValueError("Development runs require a dataset view limited to train and validation")
    prediction_split = "validation" if development else "test"
    cost = {"status": "synthetic" if synthetic else "unknown", "gross_usd": 0 if synthetic else None,
            "actual_out_of_pocket_usd": 0 if synthetic else None, "local_gpu_hours": 0 if synthetic else None,
            "rates": budget_rates}
    current = {
        **asdict(slot), "synthetic": synthetic, "cost": cost, "human_interventions": [],
        "configuration_sha256": digest(metadata), "coverage": asdict(coverage),
        "retrieval_identity": asdict(retriever.identity) if retriever is not None else None,
        "tool_registry": asdict(binding.registry), "environment": metadata["environment"],
        "model_settings": metadata["model_settings"][slot.model_id],
        "worker_backend": metadata["worker_backend"],
        "worker_identity": metadata.get("worker_identity"),
        "prediction_split": prediction_split,
    }
    if parallel_dispatch is not None:
        current["parallel_dispatch"] = parallel_dispatch
    evidence.start(current)
    backend_by_checkpoint = {}
    validation_predictions = {}
    metrics = None
    outcome = None

    def remaining() -> float:
        seconds = budget.timeout_s - (time.monotonic() - started)
        if seconds <= 0:
            raise TimeoutError("Run wall-time allowance exhausted")
        return seconds

    try:
        train = tuple(dataset.load_train(recording) for recording in dataset.recordings("train"))
        validations = tuple((recording, dataset.load_validation(recording))
                            for recording in dataset.recordings("validation"))
        validation_data = tuple(data for _, data in validations)
        write_json(evidence.directory / "development_manifest.json", dataset.dev_manifest())

        def fit(request, timeout_s):
            attempt_dir = evidence.directory / f"attempt-{request.attempt:02}"
            attempt_dir.mkdir()
            binding_type = type(binding)
            entrypoint = "candidate.py:fit" if request.kind == "code" else f"{binding_type.__module__}.{binding_type.__qualname__}.fit"
            evidence.event("training_entrypoint", {"attempt": request.attempt, "seed": request.seed,
                           "entrypoint": entrypoint,
                           "artifact_path": attempt_dir.name})
            seconds = min(remaining(), timeout_s)
            if request.kind == "code":
                if request.code is None:
                    raise ValueError("Generated fit request does not contain source")
                source = attempt_dir / "submitted.py"
                source.write_text(request.code, encoding="utf-8")
                if strict_open_code:
                    evidence.event("code_source_review_pending", {"attempt": request.attempt,
                                   "source_file": source.relative_to(evidence.directory).as_posix(),
                                   "source_sha256": file_hash(source),
                                   "advisory_hints": fit_review_hints(request.code)})
                artifact = attempt_dir / "checkpoint"
                worker.fit(request.code, train, artifact, seed=request.seed, timeout_seconds=seconds)
                checkpoint = Checkpoint(artifact, checkpoint_hash(artifact), {"runtime": metadata["worker_backend"]})
            else:
                checkpoint = binding.fit(request, train, attempt_dir, seconds, validation=validation_data)
            _verify_checkpoint(checkpoint, attempt_dir)
            backend_by_checkpoint[checkpoint.path] = (request.kind, attempt_dir)
            return checkpoint

        def predict(checkpoint, emg, deadline):
            kind, attempt_dir = backend_by_checkpoint[checkpoint.path]
            _verify_checkpoint(checkpoint, attempt_dir)
            seconds = min(remaining(), deadline - time.monotonic())
            if seconds <= 0:
                raise TimeoutError("Prediction time allowance exhausted")
            if kind == "code":
                return worker.predict(checkpoint.path, emg, start_index=coverage.start_index, timeout_seconds=seconds)
            return binding.predict(checkpoint, emg, start_index=coverage.start_index,
                                   max_history=coverage.max_history, timeout_s=seconds)

        def validate(checkpoint, timeout_s):
            deadline = time.monotonic() + timeout_s
            predictions = ((rec, predict(checkpoint, data.emg, deadline), data.angles) for rec, data in validations)
            if development:
                predictions = tuple(predictions)
                validation_predictions[checkpoint.path] = predictions
            return validation_mae(predictions, coverage)

        with tracing_context(enabled=False):
            outcome = run_workflow(
                condition=slot.condition, repetition=slot.repetition, seed=slot.seed,
                model=current["model_settings"], budget=budget, provider=provider, tools=binding.registry,
                fit=fit, validate=validate, event=evidence.event, retriever=retriever,
                inspect=lambda seconds: binding.inspect(train, min(remaining(), seconds)),
                deadline=started + budget.timeout_s,
                coverage=coverage, warmup_policy=metadata.get("configuration", {}).get("formal", {}).get("warmup_policy"),
                strict_open_code=strict_open_code,
            )
        summary = {"attempts": outcome.attempts, "workflow_status": outcome.status, "selected_attempt": outcome.selected_attempt,
                   "model_version": outcome.model_version,
                   **_account(evidence, metadata, budget_rates)}
        if strict_open_code and any(attempt["kind"] == "code" for attempt in outcome.attempts):
            summary["open_code_source_review"] = "failed" if any(
                attempt["status"] == "noncompliant" for attempt in outcome.attempts) else "required_before_scoring"
        if outcome.checkpoint is None or outcome.status != "locked":
            status = "timeout" if any(detail in outcome.reason for detail in ("time limit", "(timeout)")) else "failed"
            return evidence.finish(status, reason=outcome.reason, seconds=time.monotonic() - started, **summary)
        checkpoint = outcome.checkpoint
        metrics = outcome.validation
        locked = {"checkpoint": checkpoint.path.relative_to(evidence.directory).as_posix(),
                  "sha256": checkpoint.sha256, "metadata": checkpoint.metadata,
                  "validation": metrics, "tie_rule": "earliest valid attempt at the lowest recording-averaged MAE"}
        write_json(evidence.directory / "locked_checkpoint.json", locked)
        evidence.event("validation_predictions_locked" if development else "locked_inference_started", locked)
        evidence.update({**read_json(evidence.manifest), **summary, "locked_checkpoint": locked,
                         "validation_mae": metrics["mae"]})
        recordings = dataset.recordings(prediction_split)
        rows = []
        if development:
            for recording, values, _ in validation_predictions[checkpoint.path]:
                rows.extend(prediction_rows(recording, values, coverage))
        else:
            deadline = time.monotonic() + remaining()
            for recording in recordings:
                emg = dataset.load_test_emg(recording)
                rows.extend(prediction_rows(recording, predict(checkpoint, emg, deadline), coverage))
        count = check_keys(rows, recordings, coverage)
        path = evidence.directory / "predictions.csv"
        with atomic_text(path) as stream:
            writer = csv.writer(stream)
            writer.writerow(PREDICTION_FIELDS)
            writer.writerows(rows)
            remaining()
        return evidence.finish("succeeded", seconds=time.monotonic() - started, reason=outcome.reason,
                               predictions_file=f"{slot.run_id}/predictions.csv", predictions_sha256=file_hash(path),
                               prediction_rows=count)
    except Exception as error:
        evidence.event("run_failure", {"error_type": type(error).__name__, "error": str(error)[:800]})
        status = "timeout" if isinstance(error, TimeoutError) else "failed"
        compliance = {}
        if isinstance(error, CodeComplianceError):
            evidence.event("code_compliance_violation", {"phase": "locked_inference", "reason": str(error)})
            compliance["open_code_source_review"] = "failed"
        return evidence.finish(status, seconds=time.monotonic() - started, reason=f"{type(error).__name__}: {error}"[:800],
                               validation_mae=metrics["mae"] if metrics is not None else None,
                               **compliance, **_account(evidence, metadata, budget_rates))


def schedule(output: Path, slots: list[RunSlot], metadata: dict, execute) -> list[dict]:
    with exclusive_directory(output):
        if metadata.get("task1_compute", {}).get("process_lifetime") == NATIVE_LIFETIME:
            ensure_native_idle()
        plan = {"metadata": metadata, "runs": [asdict(slot) for slot in slots]}
        path = output / "matrix.json"
        if path.exists():
            if digest(read_json(path)) != digest(plan):
                raise ValueError("Existing matrix has a different frozen identity. Use the original configuration.")
        else:
            write_json(path, plan)
        existing = {}
        for slot in slots:
            evidence = RunEvidence(output / slot.run_id)
            if evidence.manifest.exists():
                rates = metadata.get("effective_rates", {}).get(slot.model_id)
                existing[slot.run_id] = evidence.reconcile(account=(lambda: _account(evidence, metadata, rates))
                                                           if metadata.get("stage") == "formal" else None)
        budget = metadata.get("spending_plan")
        for slot in slots:
            if slot.run_id in existing:
                continue
            if budget:
                ledger = _budget_state(budget, existing, next_slot=slot.run_id)
                write_json(output / "spending.json", ledger)
                if ledger["blocker"]:
                    break
            evidence = RunEvidence(output / slot.run_id)
            started = time.monotonic()
            try:
                manifest = execute(slot)
            except Exception as error:
                if not evidence.manifest.exists():
                    evidence.start({**asdict(slot), "configuration_sha256": digest(metadata), "human_interventions": []})
                evidence.event("scheduler_failure", {"error_type": type(error).__name__})
                rates = metadata.get("effective_rates", {}).get(slot.model_id)
                accounting = _account(evidence, metadata, rates) if metadata.get("stage") == "formal" else {}
                manifest = evidence.finish("failed", seconds=time.monotonic() - started,
                                           reason=f"Scheduler error ({type(error).__name__}): {error}"[:800], **accounting)
            existing[slot.run_id] = manifest
            index_runs(output, [existing[item.run_id] for item in slots if item.run_id in existing])
        manifests = [existing[item.run_id] for item in slots if item.run_id in existing]
        if budget:
            next_slot = next((slot.run_id for slot in slots if slot.run_id not in existing), None)
            write_json(output / "spending.json", _budget_state(budget, existing, next_slot=next_slot))
        index_runs(output, manifests)
        return manifests


def _budget_state(plan: dict, manifests: dict, *, next_slot: str | None) -> dict:
    reservations = plan["reservations_gross_usd"]
    known = {}
    unresolved = []
    breached = []
    for run_id, manifest in manifests.items():
        charge = manifest.get("cost", {}).get("gross_usd")
        if not is_amount(charge):
            unresolved.append(run_id)
        else:
            known[run_id] = charge
            if charge > reservations[run_id] + 1e-12:
                breached.append(run_id)
    spent = math.fsum(known.values())
    cap = plan["approved_gross_usd"]
    reservation = reservations[next_slot] if next_slot is not None else 0
    blocker = None
    if unresolved:
        blocker = "Unresolved charges block further generation."
    elif breached:
        blocker = "Recorded charges exceeded a frozen run reservation."
    elif spent + reservation > cap + 1e-12:
        blocker = "The next slot would exceed the remaining approved gross budget."
    return {"approved_gross_usd": cap, "recorded_known_gross_usd": spent, "gross_by_run": known,
            "unresolved_runs": unresolved, "reservation_exceeded_runs": breached, "next_run": next_slot,
            "next_reservation_gross_usd": reservation, "blocker": blocker}
