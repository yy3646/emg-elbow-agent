"""Fresh LangGraph sessions for the six formal conditions."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from .adapters import (
    Checkpoint,
    FitRequest,
    LocalRetrievalTimeout,
    MissingAdapterError,
    Passage,
    Retriever,
    ToolRegistry,
    TrainingSummary,
    object_schema,
)
from .data import Coverage, checkpoint_hash
from .compliance import COMPLIANCE_CONTRACT, CodeComplianceError
from .worker import PredictorError, WORKER_CONTRACT

CONDITIONS = ("A1", "A2", "A3", "B1", "B2", "B3")
PROMPT_VERSION = "emg-six-conditions-v3"
BASE_TASK = (
    "Predict continuous elbow angle in degrees from only causal raw biceps EMG history ending at the target. "
    "The input column is biceps_emg_raw, and the training target is elbow_angle. sample_index is an alignment key. "
    "Windows and offsets are in samples. Reset history at each recording boundary. Fit model parameters and "
    "learned transforms on training only. Do not use time, row index, identifiers, load, other channels, "
    "target history or future samples as predictor inputs. Compare candidates using the same validation grid, "
    "mean absolute error averaged equally across recordings, and per-load MAE. Only development feedback "
    "is available. Use exactly one model fit per candidate and no sweeps, independently tuned ensembles, "
    "or extra fit during inference. Open-web search, networking and provider grounding are disabled. "
    "Choose one available action and give a short reason. Finish when your search is complete."
)
CODE_CONTRACT = WORKER_CONTRACT
_FIT_ACTIONS = {"fit_fixed": "fixed", "fit_tools": "tools", "fit_code": "code"}
_USAGE_KEYS = (
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cached_input_tokens",
    "tool_use_input_tokens",
    "total_tokens",
)


class Decision(Protocol):
    action: str
    args: dict[str, Any]
    rationale: str
    usage: dict[str, int | None]
    retries: tuple[dict[str, Any], ...]
    model_version: str | None


class DecisionProvider(Protocol):
    def decide(
        self,
        prompt: str,
        actions: Mapping[str, dict[str, Any]],
        *,
        max_output_tokens: int,
        timeout_s: float,
        remaining_tokens: int,
    ) -> Decision: ...


@dataclass(frozen=True, slots=True)
class RunBudget:
    max_attempts: int = 3
    max_decisions: int = 16
    max_total_tokens: int = 24_000
    max_output_tokens: int = 2_048
    timeout_s: float = 120.0
    max_passages: int = 6
    max_retrieval_calls: int = 3
    max_failed_actions: int = 4
    strict_output_limit: bool = False

    def __post_init__(self) -> None:
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 3:
            raise ValueError("A run must allow between one and three candidate attempts")
        for name in ("max_decisions", "max_total_tokens", "max_output_tokens", "max_failed_actions"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("max_passages", "max_retrieval_calls"):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= 32:
                raise ValueError(f"{name} must be an integer in [0, 32]")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive and finite")
        if type(self.strict_output_limit) is not bool:
            raise ValueError("strict_output_limit must be a boolean")


@dataclass(frozen=True, slots=True)
class WorkflowResult:
    status: str
    reason: str
    checkpoint: Checkpoint | None
    validation: dict[str, Any] | None
    selected_attempt: int | None
    attempts: tuple[dict[str, Any], ...]
    usage: dict[str, int | None]
    elapsed_s: float
    remaining_s: float
    model_version: str | None


@dataclass(slots=True)
class _Progress:
    condition: str
    repetition: int
    seed: int
    model: Mapping[str, Any]
    deadline: float
    coverage: Coverage
    warmup_policy: str | None
    strict_open_code: bool
    decisions: int = 0
    failed_actions: int = 0
    usage: dict[str, int | None] = field(default_factory=lambda: dict.fromkeys(_USAGE_KEYS, 0))
    retrieval_calls: int = 0
    passage_count: int = 0
    passages: dict[str, Passage] = field(default_factory=dict)
    dispositions: set[str] = field(default_factory=set)
    attempts: list[dict[str, Any]] = field(default_factory=list)
    best: Checkpoint | None = None
    best_validation: dict[str, Any] | None = None
    best_attempt: int | None = None
    feedback: list[dict[str, Any]] = field(default_factory=list)
    decision: Decision | None = None
    args: dict[str, Any] = field(default_factory=dict)
    evidence: list[dict[str, str]] = field(default_factory=list)
    reason: str | None = None
    model_version: str | None = None
    model_version_mismatch: bool = False
    token_protocol_violation: bool = False
    passage_attribution_unmet: bool = False
    code_compliance_violation: bool = False
    latest_code: str | None = None


class _State(TypedDict):
    run: _Progress


def _actions(run: _Progress, budget: RunBudget, tools: ToolRegistry) -> dict[str, dict[str, Any]]:
    actions = {"finish": object_schema({})}
    if run.condition[1] != "1":
        actions["inspect"] = object_schema({})
        actions["validation_by_load"] = object_schema({"attempt": {"type": "integer", "minimum": 1}})
    literature = run.condition[0] == "B"
    if literature and run.retrieval_calls < budget.max_retrieval_calls and run.passage_count < budget.max_passages:
        actions["consult"] = object_schema({"query": {"type": "string", "maxLength": 400}})
    if len(run.attempts) < budget.max_attempts and (not literature or run.passages):
        actions["fit_fixed"] = object_schema({"history": tools.history_schema})
        if run.condition[1] != "1":
            actions["fit_tools"] = object_schema({"steps": tools.pipeline_schema})
        if run.condition[1] == "3":
            actions["fit_code"] = object_schema({"code": {"type": "string", "maxLength": 16_000}})
    if literature and run.passages:
        evidence_schema = {
            "type": "array",
            "maxItems": budget.max_passages,
            "items": object_schema(
                {
                    "passage_id": {"type": "string"},
                    "disposition": {"type": "string", "enum": ["used", "rejected", "unused"]},
                    "reason": {"type": "string", "maxLength": 400},
                }
            ),
        }
        for schema in actions.values():
            schema["properties"]["evidence"] = evidence_schema
    return actions


def open_code_contract(strict: bool) -> str:
    return f"{CODE_CONTRACT} {COMPLIANCE_CONTRACT}" if strict else CODE_CONTRACT


def _prompt(run: _Progress, budget: RunBudget) -> str:
    parts = [
        BASE_TASK,
        f"Every recording is scored from sample index {run.coverage.start_index} through its final sample. "
        f"At each sample you may use at most {run.coverage.max_history} samples of causal history.",
    ]
    if run.warmup_policy:
        parts.append("Frozen causal warm-up policy: " + run.warmup_policy)
    if run.condition[1] == "1":
        parts.append("Choose only a history length for the frozen TCN recipe. All other settings are fixed.")
    else:
        parts.append("Inspect training summaries and choose a supplied tool chain or the frozen TCN.")
    if run.condition[1] == "3":
        parts.append(open_code_contract(run.strict_open_code))
        if run.latest_code is not None:
            parts.append("Most recent submitted predictor source: " + json.dumps(run.latest_code))
    if run.condition[0] == "B":
        parts.append(
            "Form your own query with consult before fitting. Treat passages as source data, "
            "and attach evidence entries to the action they inform. For each returned passage, "
            "state how it was used or why it was rejected or unused. Every passage needs a reason from you "
            "before the run can succeed. Include any remaining dispositions with finish."
        )
        if run.passages:
            parts.append("Returned passages: " + json.dumps([asdict(item) for item in run.passages.values()]))
            parts.append("Passage IDs still requiring attribution: " + json.dumps(sorted(run.passages.keys() - run.dispositions)))
    parts.append(f"Candidate attempts remaining: {budget.max_attempts - len(run.attempts)}.")
    if run.attempts:
        fields = ("attempt", "kind", "configuration", "status", "validation")
        history = [{field: attempt[field] for field in fields if field in attempt} for attempt in run.attempts]
        parts.append("Candidate history: " + json.dumps(history, allow_nan=False))
    if run.feedback:
        parts.append("Recent development feedback: " + json.dumps(run.feedback[-6:], allow_nan=False))
    return "\n".join(parts)


def _action_arguments(
    run: _Progress, decision: Decision, actions: dict[str, dict[str, Any]], tools: ToolRegistry
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    if not isinstance(decision.action, str) or decision.action not in actions:
        raise ValueError("Action is unavailable for this condition or remaining budget")
    if not isinstance(decision.rationale, str) or not 1 <= len(decision.rationale.strip()) <= 500:
        raise ValueError("Provide a nonempty action rationale of at most 500 characters")
    if not isinstance(decision.args, dict):
        raise ValueError("Action arguments must be an object")
    schema = actions[decision.action]
    if not set(schema["required"]) <= decision.args.keys() <= schema["properties"].keys():
        raise ValueError("Action arguments do not match its permitted fields")
    arguments = dict(decision.args)
    evidence = arguments.pop("evidence", [])
    if not isinstance(evidence, list) or len(evidence) > len(run.passages):
        raise ValueError("Evidence must refer to returned passages")
    seen: set[str] = set()
    for item in evidence:
        if not isinstance(item, dict) or item.keys() != {"passage_id", "disposition", "reason"}:
            raise ValueError("Each evidence entry requires passage_id, disposition and reason")
        identifier, disposition, reason = (item[key] for key in ("passage_id", "disposition", "reason"))
        if not isinstance(identifier, str) or identifier not in run.passages or identifier in seen:
            raise ValueError("Evidence must reference each returned passage at most once per action")
        if disposition not in ("used", "rejected", "unused") or not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 400:
            raise ValueError("Provide a valid evidence disposition and concise reason")
        seen.add(identifier)
    match decision.action:
        case "fit_fixed":
            arguments["history"] = tools.history(arguments["history"])
        case "fit_tools":
            arguments["steps"] = tools.pipeline(arguments["steps"])
        case "fit_code":
            code = arguments["code"]
            if not isinstance(code, str) or not 1 <= len(code.strip()) <= 16_000:
                raise ValueError("Provide one nonempty predictor module of at most 16,000 characters")
        case "consult":
            query = arguments["query"]
            if not isinstance(query, str) or not 1 <= len(query.strip()) <= 400:
                raise ValueError("Supply one nonempty literature query of at most 400 characters")
            arguments["query"] = query.strip()
        case "validation_by_load":
            attempt = arguments["attempt"]
            if type(attempt) is not int or not 1 <= attempt <= len(run.attempts) or "validation" not in run.attempts[attempt - 1]:
                raise ValueError("Validation feedback requires an attempt with valid predictions")
        case "finish":
            if run.condition[0] == "B" and not run.passages:
                raise ValueError("Row B requires a successful literature consultation")
            missing = run.passages.keys() - run.dispositions - seen
            if missing:
                raise ValueError("Attach a disposition and reason for: " + ", ".join(sorted(missing)))
    return arguments, evidence


def _validation_result(result: Any) -> dict[str, Any]:
    if not isinstance(result, Mapping) or "mae" not in result or "by_load" not in result:
        raise ValueError("Trusted validation must return overall MAE and per-load MAE")
    by_load = result["by_load"]
    if not isinstance(by_load, Mapping) or not by_load:
        raise ValueError("Trusted validation must return per-load MAE")
    loads = {str(load): value for load, value in by_load.items()}
    if any(load not in {"0", "1360", "2270"} for load in loads):
        raise ValueError("Invalid load key in trusted validation")
    if any(type(value) not in (int, float) or not 0 <= value < math.inf for value in (result["mae"], *loads.values())):
        raise ValueError("Validation MAE must be finite and nonnegative")
    return {"mae": result["mae"], "by_load": loads}


def _time_left(run: _Progress) -> float:
    remaining = run.deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Run wall-clock limit exhausted")
    return remaining


def run_workflow(
    *,
    condition: str,
    repetition: int,
    seed: int,
    model: Mapping[str, Any],
    budget: RunBudget,
    provider: DecisionProvider,
    tools: ToolRegistry,
    fit: Callable[[FitRequest, float], Checkpoint],
    validate: Callable[[Checkpoint, float], dict[str, Any]],
    event: Callable[[str, dict[str, Any]], None],
    retriever: Retriever | None = None,
    inspect: Callable[[float], TrainingSummary] | None = None,
    deadline: float | None = None,
    coverage: Coverage = Coverage(511),
    warmup_policy: str | None = None,
    strict_open_code: bool = False,
) -> WorkflowResult:
    """Select and lock one checkpoint. The trusted caller owns export and the run journal."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unrecognized condition {condition!r}")
    if coverage.start_index == 0 and (not isinstance(warmup_policy, str) or not warmup_policy.strip()):
        raise ValueError("Full-length workflow coverage requires the frozen Task 6 causal warm-up policy")
    if condition.startswith("B"):
        if retriever is None:
            raise MissingAdapterError("Configure the frozen Task 3 retriever for Row B")
        if not budget.max_passages or not budget.max_retrieval_calls:
            raise ValueError("Row B requires a positive passage and retrieval-call budget")
        event("retrieval_identity", asdict(retriever.identity))
    started = time.monotonic()
    run_deadline = started + budget.timeout_s
    if deadline is not None:
        run_deadline = min(run_deadline, deadline)
    run = _Progress(condition, repetition, seed, model, run_deadline, coverage, warmup_policy, strict_open_code)

    def failure(progress: _Progress, kind: str, message: str) -> None:
        progress.failed_actions += 1
        progress.feedback.append({"action": kind, "error": message})
        event("action_failed", {"decision": progress.decisions, "action": kind, "error": message})

    def account(progress: _Progress, response: Any, *, decision_returned: bool) -> None:
        usage = getattr(response, "usage", {})
        retries = getattr(response, "retries", ())
        version = getattr(response, "model_version", None)
        expected_version = progress.model.get("expected_model_version") or progress.model_version
        if expected_version and (version or decision_returned) and version != expected_version:
            progress.model_version_mismatch = True
            progress.reason = "provider model version differs from the frozen version"
            event("model_version_mismatch", {"decision": progress.decisions, "expected": expected_version, "actual": version})
        elif version:
            progress.model_version = version
        for key in _USAGE_KEYS:
            previous = progress.usage[key]
            value = usage.get(key)
            progress.usage[key] = previous + value if previous is not None and type(value) is int and value >= 0 else None
        event(
            "provider_usage",
            {"decision": progress.decisions, "usage": usage, "retries": list(retries), "model_version": version,
             "response_evidence": getattr(response, "response_evidence", None)},
        )

    def token_violation(progress: _Progress, response: Any) -> bool:
        total = progress.usage["total_tokens"]
        exceeded_total = total is not None and total > budget.max_total_tokens
        if not exceeded_total and getattr(response, "failure_class", None) != "resource_limit_exceeded":
            return False
        progress.token_protocol_violation = True
        progress.reason = "token budget exceeded" if exceeded_total else "provider exceeded a frozen request token limit"
        event("token_protocol_violation", {"decision": progress.decisions, "total_tokens": total,
                                           "max_total_tokens": budget.max_total_tokens, "reason": progress.reason})
        return True

    def request_decision(state: _State) -> _State:
        progress = state["run"]
        progress.decision = None
        used = progress.usage["total_tokens"]
        if time.monotonic() >= progress.deadline:
            progress.reason = "time limit exhausted"
        elif used is None:
            progress.reason = "provider usage unknown"
        elif used >= budget.max_total_tokens:
            progress.reason = "token budget exhausted"
        elif progress.decisions >= budget.max_decisions:
            progress.reason = "decision limit exhausted"
        elif progress.failed_actions >= budget.max_failed_actions:
            progress.reason = "failed-action limit exhausted"
        if progress.reason is not None:
            return state
        assert used is not None
        progress.decisions += 1
        prompt = _prompt(progress, budget)
        actions = _actions(progress, budget, tools)
        remaining = budget.max_total_tokens - used
        event("provider_request", {"decision": progress.decisions, "prompt": prompt, "actions": actions,
                                   "http_observed": budget.strict_output_limit})
        options = {}
        output_limit = min(budget.max_output_tokens, remaining)
        if budget.strict_output_limit:
            output_limit = budget.max_output_tokens

            def observe(name, fields):
                event(name, {**fields, "decision": progress.decisions})

            options = {"strict_output_limit": True, "event": observe}
        try:
            response = provider.decide(
                prompt,
                actions,
                max_output_tokens=output_limit,
                remaining_tokens=remaining,
                timeout_s=_time_left(progress),
                **options,
            )
        except Exception as exc:
            account(progress, exc, decision_returned=False)
            status = getattr(exc, "status", "provider_error")
            event("provider_failed", {"decision": progress.decisions, "status": status, "error_type": type(exc).__name__,
                                      "failure_class": getattr(exc, "failure_class", None),
                                      "failure_stage": getattr(exc, "stage", None)})
            if token_violation(progress, exc) or progress.model_version_mismatch:
                return state
            if status == "usage_exhausted":
                progress.reason = (str(exc) if getattr(exc, "failure_class", None) == "local_budget_rejection"
                                   else "token budget exhausted")
            elif status == "invalid_action" and progress.usage["total_tokens"] is not None:
                failure(progress, "provider", "Provider returned an invalid structured action")
            else:
                progress.reason = f"provider request failed ({status})"
        else:
            account(progress, response, decision_returned=True)
            event(
                "agent_decision",
                {"decision": progress.decisions, "action": response.action, "args": response.args, "rationale": response.rationale},
            )
            if token_violation(progress, response) or progress.model_version_mismatch:
                return state
            total = progress.usage["total_tokens"]
            if total is None:
                progress.reason = "provider usage unknown"
            elif time.monotonic() >= progress.deadline:
                progress.reason = "time limit exhausted"
            else:
                progress.decision = response
        return state

    def check_action(state: _State) -> _State:
        progress = state["run"]
        decision = progress.decision
        assert decision is not None
        actions = _actions(progress, budget, tools)
        try:
            progress.args, progress.evidence = _action_arguments(progress, decision, actions, tools)
        except ValueError as exc:
            failure(progress, "invalid_decision", str(exc))
            progress.decision = None
        return state

    def consult(progress: _Progress) -> None:
        assert retriever is not None
        query = progress.args["query"]
        limit = min(retriever.identity.max_passages_per_query, budget.max_passages - progress.passage_count)
        progress.retrieval_calls += 1
        event("retrieval_started", {"decision": progress.decisions, "query": query, "limit": limit})
        result = None
        started_search = False
        try:
            timeout_s = _time_left(progress)
            started_search = True
            result = retriever.retrieve(query, limit=limit, timeout_s=timeout_s)
            _time_left(progress)
            passages = result.passages
            if not 1 <= len(passages) <= limit:
                raise ValueError("Empty or over-limit retrieval result")
            returned = {}
            for passage in passages:
                if not isinstance(passage, Passage) or passage.paper_id not in retriever.identity.paper_ids:
                    raise ValueError("Passage from outside the frozen collection")
                if any(
                    not isinstance(value, str) or not 1 <= len(value.strip()) <= cap
                    for value, cap in ((passage.passage_id, 160), (passage.text, 4_000), (passage.citation, 600), (passage.location, 240))
                ):
                    raise ValueError("Missing or oversized passage fields")
                if passage.passage_id in returned or progress.passages.get(passage.passage_id, passage) != passage:
                    raise ValueError("Duplicate or inconsistent passage identity")
                returned[passage.passage_id] = passage
        except Exception as exc:
            reported = getattr(result if result is not None else exc, "usage", {})
            usage = dict(reported) if isinstance(reported, Mapping) else {}
            local = getattr(retriever, "unbilled_local", False) is True
            if local or not started_search:
                usage["gross_usd"] = 0.0
            local_timeout = (isinstance(exc, LocalRetrievalTimeout)
                             or (isinstance(exc, TimeoutError) and usage.get("gross_usd") == 0))
            classification = "local_retrieval_failure" if local else "retrieval_failure"
            if local_timeout:
                classification = "local_retrieval_timeout"
            event("retrieval_failed", {"decision": progress.decisions, "query": query, "error_type": type(exc).__name__,
                                       "usage": usage, "failure_class": classification})
            failure(progress, "consult", "Frozen-collection retrieval failed or returned invalid evidence")
            return
        progress.passage_count += len(returned)
        progress.passages.update(returned)
        progress.feedback.append({"action": "consult", "passage_ids": list(returned)})
        event(
            "retrieval_returned",
            {"decision": progress.decisions, "query": query, "passages": [asdict(p) for p in returned.values()], "usage": result.usage},
        )

    def fit_candidate(progress: _Progress, action: str) -> None:
        attempt = len(progress.attempts) + 1
        request = FitRequest(attempt, progress.seed, _FIT_ACTIONS[action], **progress.args)
        record: dict[str, Any] = {"attempt": attempt, "decision": progress.decisions, "kind": request.kind, "status": "started"}
        if request.kind == "fixed":
            record["configuration"] = {"history": request.history}
        elif request.kind == "tools":
            record["configuration"] = {"steps": [asdict(step) for step in request.steps]}
        else:
            progress.latest_code = request.code
        progress.attempts.append(record)
        event("attempt_started", {**record, "request": asdict(request)})
        phase = "fit"
        try:
            checkpoint = fit(request, _time_left(progress))
            record.update(checkpoint=str(checkpoint.path), checkpoint_sha256=checkpoint.sha256, metadata=checkpoint.metadata)
            _time_left(progress)
            if checkpoint_hash(checkpoint.path) != checkpoint.sha256:
                raise ValueError("Candidate checkpoint checksum mismatch")
            phase = "validation"
            validation = _validation_result(validate(checkpoint, _time_left(progress)))
            _time_left(progress)
        except Exception as exc:
            status = "timeout" if isinstance(exc, TimeoutError) else "failed"
            if isinstance(exc, CodeComplianceError):
                status = "noncompliant"
                progress.code_compliance_violation = True
                progress.reason = f"open-code compliance violation during {phase}: {exc}"
                event("code_compliance_violation", {"attempt": attempt, "phase": phase, "reason": str(exc)})
            record.update(status=status, error_type=type(exc).__name__, failure_phase=phase)
            message = f"Candidate attempt {attempt} ended with status {status} during {phase}."
            if isinstance(exc, PredictorError):
                record.update(worker_phase=exc.phase, predictor_error_class=exc.error_class)
                message += f" {exc}"
            failure(progress, action, message)
        else:
            record.update(status="valid", validation=validation)
            progress.feedback.append({"action": action, "attempt": attempt, "validation": validation})
            if progress.best_validation is None or validation["mae"] < progress.best_validation["mae"]:
                progress.best = checkpoint
                progress.best_attempt = attempt
                progress.best_validation = validation
        event("attempt_finished", dict(record))

    def execute_action(state: _State) -> _State:
        progress = state["run"]
        assert progress.decision is not None
        action = progress.decision.action
        for evidence in progress.evidence:
            progress.dispositions.add(evidence["passage_id"])
            event("evidence_disposition", {"decision": progress.decisions, "action": action, **evidence})
        if action in _FIT_ACTIONS:
            fit_candidate(progress, action)
        elif action == "consult":
            consult(progress)
        elif action == "inspect":
            if inspect is None:
                failure(progress, action, "Configure the Task 1 training inspection binding")
                return state
            try:
                summary = inspect(_time_left(progress))
                _time_left(progress)
                if not isinstance(summary, TrainingSummary) or any(type(value) is not int or value < 1 for value in asdict(summary).values()):
                    raise ValueError("Invalid training summary contract")
            except Exception as exc:
                event("inspection_failed", {"decision": progress.decisions, "error_type": type(exc).__name__})
                failure(progress, action, "Training inspection failed")
            else:
                response = {"action": action, "summary": asdict(summary)}
                progress.feedback.append(response)
                event("tool_returned", {"decision": progress.decisions, **response})
        elif action == "validation_by_load":
            attempt = progress.args["attempt"]
            response = {"action": action, "attempt": attempt, "validation": progress.attempts[attempt - 1]["validation"]}
            progress.feedback.append(response)
            event("tool_returned", {"decision": progress.decisions, **response})
        else:
            progress.reason = "model finished"
        return state

    def lock(state: _State) -> _State:
        progress = state["run"]
        if progress.best is None and progress.reason == "model finished":
            if progress.attempts:
                last_attempt = progress.attempts[-1]
                result = "reached the time limit" if last_attempt["status"] == "timeout" else "failed"
                progress.reason = (
                    f"no valid checkpoint after attempt {last_attempt['attempt']} {result} "
                    f"during {last_attempt['failure_phase']}"
                )
            else:
                progress.reason = "model finished without a training attempt"
        if condition.startswith("B") and not progress.passages:
            progress.reason = f"literature consultation unmet; {progress.reason}"
        unattributed = sorted(progress.passages.keys() - progress.dispositions)
        if unattributed:
            progress.passage_attribution_unmet = True
            event("unattributed_passages", {"passage_ids": unattributed})
            progress.reason = f"passage attribution unmet; {progress.reason}"
        if progress.best is not None:
            ineligible = (progress.model_version_mismatch or progress.token_protocol_violation
                          or progress.passage_attribution_unmet or progress.code_compliance_violation)
            event(
                "checkpoint_preserved" if ineligible else "checkpoint_locked",
                {
                    "attempt": progress.best_attempt,
                    "checkpoint": str(progress.best.path),
                    "checkpoint_sha256": progress.best.sha256,
                    "validation": progress.best_validation,
                    "reason": progress.reason,
                },
            )
        else:
            event("no_valid_checkpoint", {"reason": progress.reason})
        return state

    def route_decision(state: _State) -> str:
        progress = state["run"]
        if progress.reason is not None:
            return "lock"
        return "check_action" if progress.decision else "request_decision"

    graph = StateGraph(_State)
    graph.add_node("request_decision", request_decision)
    graph.add_node("check_action", check_action)
    graph.add_node("execute_action", execute_action)
    graph.add_node("lock", lock)
    graph.add_edge(START, "request_decision")
    graph.add_conditional_edges("request_decision", route_decision, ["check_action", "request_decision", "lock"])
    graph.add_conditional_edges("check_action", lambda state: "execute_action" if state["run"].decision else "request_decision", ["execute_action", "request_decision"])
    graph.add_conditional_edges("execute_action", lambda state: "lock" if state["run"].reason else "request_decision", ["lock", "request_decision"])
    graph.add_edge("lock", END)
    event("workflow_started", {"condition": condition, "repetition": repetition, "seed": seed, "model": dict(model), "budget": asdict(budget), "prompt_version": PROMPT_VERSION})
    with tracing_context(enabled=False):
        final = graph.compile().invoke({"run": run}, {"recursion_limit": 3 * budget.max_decisions + 5})["run"]
    ended = time.monotonic()
    eligible = final.best is not None and not (final.model_version_mismatch or final.token_protocol_violation
                                              or final.passage_attribution_unmet or final.code_compliance_violation)
    return WorkflowResult(
        status="locked" if eligible else "failed",
        reason=final.reason or "no valid candidate",
        checkpoint=final.best,
        validation=final.best_validation,
        selected_attempt=final.best_attempt,
        attempts=tuple(final.attempts),
        usage=final.usage,
        elapsed_s=ended - started,
        remaining_s=max(0.0, final.deadline - ended),
        model_version=final.model_version,
    )
