"""Resolve explicitly frozen settings and trusted teammate integrations."""

import math
import os
import re
from dataclasses import asdict
from datetime import date, datetime, timezone
from pathlib import Path

from .data import FIRST_SCORE, PREDICTION_FIELDS, Coverage
from .evidence import digest, read_json
from .provider import ModelSpec, ProviderError, local_adc_present, vertex_context, vertex_location

VERTEX_V2 = "vertex-flash-neon-v2"
VERTEX_V3 = "vertex-flash-neon-v3"
VERTEX_V4 = "vertex-flash-3-8-v4"
PAIRED_VERTEX_MODELS = {
    VERTEX_V2: ("gemini-3.5-flash", "gemini-4-neon"),
    VERTEX_V3: ("gemini-3.5-flash", "gemini-4-neon"),
    VERTEX_V4: ("gemini-3.5-flash", "gemini-3.8-flash"),
}
PAIRED_VERTEX_PROTOCOLS = tuple(PAIRED_VERTEX_MODELS)
BOUNDED_PILOT_PROTOCOLS = (VERTEX_V3, VERTEX_V4)


def is_digest(value) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def is_amount(value, *, positive=False) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and (value > 0 if positive else value >= 0)


def verify_worker_identity(image: str, expected_id: str):
    """Resolve an approved local image ID directly, so tag replacement cannot change a formal run."""
    if not isinstance(expected_id, str) or not expected_id.startswith("sha256:") or not is_digest(expected_id[7:]):
        raise ValueError(f"Freeze worker.formal_image_id for {image} using docker image inspect")
    return expected_id


def config_file(path: Path) -> dict:
    result = read_json(path)
    if not isinstance(result, dict):
        raise ValueError("Configuration must be a JSON object")
    return result


def models(config: dict) -> list[ModelSpec]:
    configured = config.get("models", [])
    if len(configured) != 2 or not all(entry.get("model_id") for entry in configured):
        raise ValueError("Configure exact API IDs for both planned course models")
    items = [ModelSpec(**{key: value for key, value in entry.items() if key != "label"}) for entry in configured]
    if len({entry.model_id.removeprefix("models/") for entry in items}) != 2:
        raise ValueError("The two course model IDs must be different")
    expected = PAIRED_VERTEX_MODELS.get(config.get("protocol"))
    if expected is not None:
        if tuple(item.model_id for item in items) != expected or any(
            item.backend != "vertex" or item.thinking_level != "LOW" or item.vertex_location != "global"
            for item in items
        ):
            raise ValueError(f"The selected protocol freezes {' and '.join(expected)} on global Vertex v1 with explicit LOW")
    return items


def pilot_infrastructure_retries(config: dict) -> int:
    expected = 3 if config.get("protocol") in BOUNDED_PILOT_PROTOCOLS else 0
    retries = config["pilot"].get("infrastructure_retries", 0)
    if type(retries) is not int or retries != expected:
        raise ValueError(f"The selected pilot protocol freezes {expected} additional infrastructure retries per request")
    return retries


def check_papers(config: dict, config_dir: Path):
    from .task3 import formal_retriever

    papers = config.get("papers", {})
    if (not papers.get("selection_file") or not is_digest(papers.get("selection_sha256"))
            or papers.get("count") not in (6, 7, 8, 9)):
        raise ValueError("Configure the approved Task 2 source IDs, count, and selection SHA-256")
    freeze = papers.get("freeze_file")
    freeze_sha256 = papers.get("freeze_sha256")
    if (freeze or papers["count"] == 9) and (not freeze or not is_digest(freeze_sha256)):
        raise ValueError("Configure the approved Task 3 index freeze file and its SHA-256")
    return formal_retriever(config_dir / papers["selection_file"],
                            expected_sha256=papers["selection_sha256"], expected_count=papers["count"],
                            freeze_file=config_dir / freeze if freeze else None, freeze_sha256=freeze_sha256)


SCORING_CONTRACT = {
    "columns": list(PREDICTION_FIELDS), "sample_index_base": 0, "first_index": FIRST_SCORE,
    "coverage": "every official recording from sample 511 through its last sample",
    "angle": "degrees in the original elbow_angle convention",
    "validation": "mean absolute error within each of the six recordings, then equally across recordings",
    "final_handoff": "one locked prediction CSV per run, with unique manifest recording IDs and sample indices",
}

OWNER_APPROVAL_ROLE = "tasks_4_5_owner"
OWNER_SCORING_TERMS = {
    "test_recordings": 30,
    "expected_prediction_rows_per_run": 800_910,
    "checkpoint_selection": "validation_mae_only",
    "task6_final_metrics": {
        "metrics": ["R2", "direction_agreement"],
        "status": "pending",
        "finalized_by": "task_6",
        "deadline": "before_inspecting_test_performance",
    },
}


def approved_coverage(formal: dict, *, revised=False) -> Coverage:
    approval = formal.get("scoring_agreement")
    if not approval:
        raise ValueError("Record approval of the frozen prediction and scoring interface")
    if revised:
        if (not isinstance(approval, dict) or approval.get("contract") != SCORING_CONTRACT
                or not all(isinstance(approval.get(key), str) and approval[key].strip()
                           for key in ("approved_by", "approval_ref"))):
            raise ValueError("Record the approver, approval reference, and exact frozen scoring contract")
        role = approval.get("approval_role", "task_6")
        if role == OWNER_APPROVAL_ROLE:
            if (approval.get("terms") != OWNER_SCORING_TERMS
                    or approval.get("final_metric_spec_ref") is not None):
                raise ValueError("Owner approval must include the frozen test coverage, validation-only selection, "
                                 "and pending independent Task 6 metric definitions")
        elif role == "task_6":
            metric_ref = approval.get("final_metric_spec_ref")
            if not isinstance(metric_ref, str) or not metric_ref.strip():
                raise ValueError("Task 6 approval requires a final metric specification reference")
        else:
            raise ValueError("Unknown scoring approval role")
    if formal.get("coverage_start", FIRST_SCORE) != FIRST_SCORE:
        raise ValueError("Task 1 requires scoring every recording from zero-based sample index 511")
    return Coverage(FIRST_SCORE)


def rate_ceiling(rates: dict, *, today: date | None = None, require_expiry=False) -> float:
    required = ("input_per_million", "output_per_million")
    optional = ("cached_input_per_million", "tool_input_per_million")
    all_rates = [rates.get(key) for key in required]
    all_rates.extend(rates[key] for key in optional if rates.get(key) is not None)
    if (rates.get("currency") != "USD" or not rates.get("source")
            or not all(is_amount(value) for value in all_rates)):
        raise ValueError("Freeze sourced USD rates and effective dates for each model")
    try:
        effective = date.fromisoformat(rates.get("effective_date", ""))
        expires = date.fromisoformat(rates["valid_through"]) if rates.get("valid_through") else None
    except (ValueError, TypeError):
        raise ValueError("Rate cards need ISO effective_date and valid_through dates") from None
    current = today or datetime.now(timezone.utc).date()
    if require_expiry and expires is None:
        raise ValueError("Freeze a review end date for each revised rate card")
    if effective > current or (expires is not None and (expires < effective or current > expires)):
        raise ValueError("The rate card is outside its reviewed date range. Review current prices before launch or resume.")
    return max(all_rates)


def effective_rates(config: dict, specs: list[ModelSpec], *, today: date | None = None) -> dict:
    rates = {}
    for spec in specs:
        card = config.get("rates_by_model", {}).get(spec.model_id, {})
        effective = {key: value for key, value in card.items() if key != "non_global"}
        if spec.backend == "vertex":
            location = vertex_location(spec)
            if location != "global":
                regional = card.get("non_global", {})
                if not all(key in regional for key in ("input_per_million", "output_per_million")):
                    raise ValueError(f"Freeze the non-global Vertex rates for {spec.model_id} in {location}")
                effective.update(regional)
            effective.update(backend="vertex", location=location, consumption="standard_paygo")
        revised = config.get("protocol") in PAIRED_VERTEX_PROTOCOLS
        if revised and (effective.get("source") != "https://cloud.google.com/model-garden/pricing"
                        or not all(is_amount(effective.get(k)) for k in
                                   ("cached_input_per_million", "tool_input_per_million"))):
            raise ValueError(f"Freeze the complete Google Standard PayGo rate card for {spec.model_id}")
        rate_ceiling(effective, today=today, require_expiry=revised)
        if (spec.model_id == "gemini-4-neon" and
                (today or datetime.now(timezone.utc).date()) >= date(2027, 1, 12)):
            raise ValueError("Review Neon cache-write accounting before generation on or after 2027-01-12")
        rates[spec.model_id] = effective
    return rates


def spending_upper_bound(config: dict, specs: list[ModelSpec], *, stage: str) -> float:
    selected = config[stage]
    budget = selected.get("token_budget") if stage == "pilot" else selected["limits"].get("max_total_tokens")
    if type(budget) is not int or budget <= 0:
        raise ValueError(f"Freeze the {stage} total token budget")
    rates = effective_rates(config, specs)
    upper = budget * sum(rate_ceiling(card) for card in rates.values()) / 1_000_000
    if stage == "pilot":
        return 3 * upper
    accounting = config.get("accounting", {})
    extra = [accounting.get(key) for key in ("retrieval_gross_usd_upper_per_run", "compute_gross_usd_upper_per_run")]
    if not all(is_amount(value) for value in extra):
        raise ValueError("Freeze per-run retrieval and compute USD ceilings, using zero when unbilled")
    retrieval, compute = extra
    if config.get("protocol") in PAIRED_VERTEX_PROTOCOLS:
        max_run = selected.get("max_gross_usd_per_run")
        if not is_amount(max_run, positive=True):
            raise ValueError("Freeze a positive per-run gross USD cap")
        if any(budget * rate_ceiling(card) / 1_000_000 + retrieval + compute > max_run + 1e-12
               for card in rates.values()):
            raise ValueError("A slot's worst-case reservation exceeds its formal per-run spending cap")
    return 18 * upper + len(specs) * (9 * retrieval + 18 * compute)


def run_reservation(config: dict, rate_card: dict, condition: str) -> float:
    accounting = config["accounting"]
    retrieval = accounting["retrieval_gross_usd_upper_per_run"] if condition.startswith("B") else 0
    return (config["formal"]["limits"]["max_total_tokens"] * rate_ceiling(rate_card) / 1_000_000
            + accounting["compute_gross_usd_upper_per_run"] + retrieval)


def check_spend(config: dict, specs: list[ModelSpec], *, stage: str) -> float:
    gross = config[stage].get("approved_gross_usd")
    if not is_amount(gross, positive=True):
        raise ValueError(f"Approve the {stage} gross USD spending limit")
    upper = spending_upper_bound(config, specs, stage=stage)
    if upper > gross and not math.isclose(upper, gross, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Frozen {stage} rates and caps can cost ${upper:.4f}, above the approved ${gross:.4f}")
    return upper


def credential_blockers(specs: list[ModelSpec]) -> list[str]:
    blockers = []
    if any(spec.backend == "vertex" for spec in specs):
        if not local_adc_present():
            blockers.append("Local ADC is missing. Run gcloud auth application-default login in your authenticated terminal.")
        for spec in specs:
            if spec.backend == "vertex":
                try:
                    vertex_context(spec)
                except ProviderError as error:
                    if str(error) not in blockers:
                        blockers.append(str(error))
    for key_name in sorted({spec.api_key_env for spec in specs if spec.backend == "developer"}):
        if not os.environ.get(key_name):
            blockers.append(f"Set approved Developer API credentials in this PowerShell session ({key_name})")
    return blockers


def provider_routes(specs: list[ModelSpec]) -> dict:
    routes = {}
    for spec in specs:
        route = {"backend": spec.backend}
        if spec.backend == "vertex":
            context = vertex_context(spec)
            route.update(location=context["location"], project_sha256=digest(context["project"]))
        routes[spec.model_id] = route
    return routes


def checked_provider_routes(config: dict, specs: list[ModelSpec]) -> dict:
    routes = provider_routes(specs)
    if config.get("protocol") in PAIRED_VERTEX_PROTOCOLS:
        expected = config.get("vertex_route", {})
        if not is_digest(expected.get("project_sha256")) or expected.get("location") != "global":
            raise ValueError("Freeze the course Vertex project fingerprint and global location")
        if os.environ.get("GOOGLE_CLOUD_LOCATION", "").strip() not in ("", expected["location"]):
            raise ValueError("GOOGLE_CLOUD_LOCATION differs from the frozen Vertex location")
        if any(route != {"backend": "vertex", **expected} for route in routes.values()):
            raise ValueError("Resolved Vertex project or location differs from the frozen course route")
    return routes


def local_live_blockers(config: dict, path: Path, stage: str, allow_gemini: bool) -> list[str]:
    blockers = []
    if config.get("gemini_enabled") is not True or not allow_gemini:
        blockers.append("Gemini calls are disabled. Future live commands require gemini_enabled=true and --allow-gemini.")
    specs = []
    try:
        specs = models(config)
    except (ValueError, TypeError) as error:
        blockers.append(str(error))
    if stage == "pilot":
        blockers.extend(credential_blockers(specs))
        checks = [lambda: check_papers(config, path.parent), lambda: check_spend(config, specs, stage=stage)]
        if config.get("protocol") in PAIRED_VERTEX_PROTOCOLS and specs and not blockers:
            checks.append(lambda: checked_provider_routes(config, specs))
        for check in checks:
            try:
                check()
            except (ValueError, OSError, KeyError, ProviderError) as error:
                blockers.append(str(error))
    return blockers


def assert_report_specs(report: dict, specs: list[ModelSpec]):
    expected = {spec.model_id: asdict(spec) for spec in specs}
    actual = {key: value.get("spec") for key, value in report.get("models", {}).items()}
    if actual != expected:
        raise ValueError("Pilot model IDs and inference settings differ from the formal configuration")
