"""PowerShell-friendly entry points for synthetic, development, pilot, and formal stages."""

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from time import monotonic

from .config import (BOUNDED_PILOT_PROTOCOLS, OWNER_APPROVAL_ROLE, PAIRED_VERTEX_PROTOCOLS, VERTEX_V2, VERTEX_V3, VERTEX_V4,
                     SCORING_CONTRACT, approved_coverage, assert_report_specs, check_papers, check_spend,
                     checked_provider_routes, config_file, credential_blockers, effective_rates, is_amount, is_digest,
                     local_live_blockers, models, pilot_infrastructure_retries, run_reservation,
                     spending_upper_bound, verify_worker_identity)
from .data import FIRST_SCORE, PREDICTION_FIELDS, Coverage, Dataset, checkpoint_hash, create_synthetic_dataset, file_hash, validate_export
from .evidence import digest, environment, matrix, read_json, write_json
from .provider import V3_RETRY_POLICY, VERTEX_OUTPUT_LIMIT, GeminiProvider, ProviderError

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = ROOT / "experiment-runs"
DEVELOPMENT_ROOT = OUTPUT_ROOT / "development"
EXAMPLE_CONFIG = ROOT / "configs" / "emg-experiments.example.json"
DATA = ROOT / "data"
PILOT_V2_OUTPUT = OUTPUT_ROOT / "pilot-vertex-v2"
PILOT_V3_OUTPUT = OUTPUT_ROOT / "pilot-vertex-v3"
PILOT_V4_OUTPUT = OUTPUT_ROOT / "pilot-vertex-v4"
PILOT_OUTPUTS = {VERTEX_V2: PILOT_V2_OUTPUT, VERTEX_V3: PILOT_V3_OUTPUT, VERTEX_V4: PILOT_V4_OUTPUT}
FORMAL_COMPUTE_CEILING = {"cpus": 1, "memory_mb": 4096, "pids": 128, "timeout_seconds": 3600}


def output_dir(path: Path, *, stage: str | None = None) -> Path:
    destination = path.resolve()
    if destination == OUTPUT_ROOT or not destination.is_relative_to(OUTPUT_ROOT):
        raise ValueError(f"Use a separate subdirectory under {OUTPUT_ROOT}")
    if stage == "development" and (destination == DEVELOPMENT_ROOT or not destination.is_relative_to(DEVELOPMENT_ROOT)):
        raise ValueError(f"Use a separate subdirectory under {DEVELOPMENT_ROOT} for development output")
    if stage in ("pilot", "formal") and destination.is_relative_to(DEVELOPMENT_ROOT):
        raise ValueError("Pilot and formal output require a directory outside the development output tree")
    if stage == "formal" and ((destination / "pilot_manifest.json").exists() or destination in PILOT_OUTPUTS.values()):
        raise ValueError("Use a formal directory separate from pilot evidence")
    return destination


def show(value):
    print(json.dumps(value, indent=2, ensure_ascii=True))


def worker_for(config: dict, *, formal=False):
    from .worker import DockerWorker

    options = dict(config["worker"])
    expected = options.pop("formal_image_id", None)
    if formal and config.get("protocol") == VERTEX_V4:
        compute = config["formal"].get("compute", {})
        if {key: compute.get(key) for key in FORMAL_COMPUTE_CEILING} != FORMAL_COMPUTE_CEILING:
            raise ValueError("Freeze the reviewed shared formal compute ceilings")
        options.update(FORMAL_COMPUTE_CEILING, strict_compliance=True)
        expected = compute.get("docker_image_id")
    if formal or config.get("protocol") in PAIRED_VERTEX_PROTOCOLS:
        options["image"] = verify_worker_identity(options["image"], expected)
    return DockerWorker(**options)


def task1_for(worker, *, shared_limits: bool):
    from .compute import ComputeLimits
    from .task1 import create_binding

    return create_binding(compute=ComputeLimits.from_worker(worker) if shared_limits else None)


def reviewed_source_snapshot(formal: dict) -> dict:
    from .source_snapshot import verify_source_snapshot

    path, expected = formal.get("source_archive"), formal.get("source_archive_sha256")
    if not path or not is_digest(expected):
        raise ValueError("Freeze the complete reviewed source archive and its SHA-256")
    archive = output_dir(ROOT / path, stage="development")
    return {"path": archive.relative_to(ROOT).as_posix(), **verify_source_snapshot(ROOT, archive, expected)}


def reconciled_pre_amendment_spending(formal: dict) -> dict | None:
    """Read durable receipts for an archived formal batch without changing any slot."""
    prior = formal.get("pre_amendment_batch")
    if prior is None:
        return None
    from .evidence import RunEvidence
    from .runner import _account

    directory = output_dir(ROOT / prior["path"], stage="formal")
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    if not files or any(path.resolve(strict=True) != path for path in files):
        raise ValueError("The pre-amendment batch must be a local archived evidence directory")
    tree_hash = digest({path.relative_to(directory).as_posix(): file_hash(path) for path in files})
    if tree_hash != prior["evidence_tree_sha256"]:
        raise ValueError("Pre-amendment evidence changed. Reconcile its charges before continuing.")
    plan = read_json(directory / "matrix.json")
    metadata = plan["metadata"]
    if metadata["stage"] != "formal":
        raise ValueError("Expected an archived formal batch for spending reconciliation")
    charges = {}
    for slot in plan["runs"]:
        evidence = RunEvidence(directory / slot["run_id"])
        if evidence.manifest.exists():
            rates = metadata["effective_rates"][slot["model_id"]]
            amount = _account(evidence, metadata, rates)["cost"]["gross_usd"]
            if not is_amount(amount):
                raise ValueError("Unresolved pre-amendment charges block a replacement batch")
            charges[slot["run_id"]] = amount
    total = math.fsum(charges.values())
    overall = metadata["spending_plan"]["approved_gross_usd"]
    remaining = formal["approved_gross_usd"]
    if not is_amount(remaining, positive=True) or not math.isclose(total + remaining, overall, rel_tol=0, abs_tol=1e-9):
        raise ValueError("The replacement spending cap must deduct archived charges from the overall approval")
    return {"path": prior["path"], "evidence_tree_sha256": tree_hash, "overall_approved_gross_usd": overall,
            "archived_gross_usd": total, "archived_gross_by_run": charges, "replacement_gross_cap_usd": remaining}


def source_hashes() -> dict:
    sources = list((ROOT / "emg_experiments").glob("*.py"))
    sources.extend(path for path in (ROOT / "worker").glob("*") if path.is_file())
    toolkit = ROOT / "EMG_Course_Toolkit" / "EMG_Course_Toolkit"
    sources.extend((toolkit / "emg_tools").glob("*.py"))
    sources.extend((ROOT / "paper_retrieval").glob("*.py"))
    sources.extend([ROOT / "requirements-experiments.txt", toolkit / "requirements.txt",
                    ROOT / "EMG_Literature_Pack" / "rag" / "search.py"])
    return {path.relative_to(ROOT).as_posix(): file_hash(path) for path in sorted(sources)}


def pilot_settings(config):
    from .pilot import MAX_REPAIRS, PilotConfig

    pilot_infrastructure_retries(config)
    settings = PilotConfig(**{key: value for key, value in config["pilot"].items()
                              if key not in ("approved_gross_usd", "infrastructure_retries")})
    if config.get("protocol") in BOUNDED_PILOT_PROTOCOLS:
        if settings.max_output_tokens > VERTEX_OUTPUT_LIMIT:
            raise ValueError("The pilot output cap exceeds the Vertex v1 foreground limit")
        if (2 + MAX_REPAIRS) * settings.max_output_tokens >= settings.token_budget:
            raise ValueError("The pilot cumulative cap must leave input headroom for inspection, submission and repair")
    return settings


def formal_settings(config, *, draft=False):
    from .workflow import RunBudget

    formal = config["formal"]
    coverage = Coverage(FIRST_SCORE) if draft else approved_coverage(formal, revised=config.get("protocol") in PAIRED_VERTEX_PROTOCOLS)
    if formal.get("coverage_start") != FIRST_SCORE:
        raise ValueError("Formal coverage must start at sample 511")
    seeds = formal.get("training_seeds")
    if (not isinstance(seeds, list) or len(seeds) != 3 or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != 3 or type(formal.get("shuffle_seed")) is not int):
        raise ValueError("Freeze three distinct training seeds and a shuffle seed")
    limits = RunBudget(**formal["limits"])
    if limits.max_retrieval_calls < 1 or limits.max_passages < 1:
        raise ValueError("Formal row B must have a positive retrieval budget")
    if limits.max_output_tokens > VERTEX_OUTPUT_LIMIT:
        raise ValueError("The formal output cap exceeds the Vertex v1 foreground limit")
    if limits.max_output_tokens >= limits.max_total_tokens:
        raise ValueError("Formal total token budget must exceed the per-call output cap")
    if limits.strict_output_limit and limits.max_output_tokens * limits.max_decisions >= limits.max_total_tokens:
        raise ValueError("Formal total token budget must leave input headroom for the full output allowances")
    if formal_infrastructure_retries(config) and not limits.strict_output_limit:
        raise ValueError("Freeze strict output limits with the bounded formal transport policy")
    return coverage, seeds, limits


def formal_infrastructure_retries(config: dict) -> int:
    retries = config["formal"].get("infrastructure_retries", 0)
    if type(retries) is not int or retries not in (0, V3_RETRY_POLICY["max_additional_attempts_per_request"]):
        raise ValueError("Formal infrastructure retries must be disabled or match the validated pilot policy")
    if retries and config.get("protocol") not in BOUNDED_PILOT_PROTOCOLS:
        raise ValueError("Bounded formal retries require a paired Vertex pilot with the validated retry policy")
    return retries


def formal_freeze(config: dict, config_path: Path, *, pilot_report: Path | None = None, execution_baseline=None) -> dict:
    """Capture an offline plan, binding it to the qualifying pilot when supplied."""
    from .pilot import PILOT_PROMPT
    from .provider import SYSTEM_INSTRUCTION
    from .task1 import FIXED_TCN_RECIPE
    from .worker import WORKER_CONTRACT
    from .workflow import BASE_TASK, PROMPT_VERSION, open_code_contract

    coverage, seeds, limits = formal_settings(config, draft=True)
    scoring_approval = config["formal"].get("scoring_agreement")
    revised = config.get("protocol") in PAIRED_VERTEX_PROTOCOLS
    if scoring_approval is not None:
        approved_coverage(config["formal"], revised=revised)
    dataset = Dataset(DATA, splits=("train", "validation"))
    manifest_sha = file_hash(dataset.manifest_path)
    if config["formal"].get("dataset_manifest_sha256") != manifest_sha:
        raise ValueError("The proposed formal dataset manifest fingerprint differs from the official manifest")
    approvals = {"scoring_agreement", "freeze_file", "source_archive", "source_archive_sha256",
                 "freeze_sha256", "dependencies_frozen", "prompt_reviewed", "model_settings_reviewed"}
    formal = {key: value for key, value in config["formal"].items() if key not in approvals}
    formal_worker = worker_for(config, formal=True)
    worker = formal_worker.preflight()
    retriever = check_papers(config, config_path.parent)
    specs = models(config)
    binding = {"scoring_approval": scoring_approval} if scoring_approval is not None else {}
    preceding_spending = (reconciled_pre_amendment_spending(config["formal"]) if execution_baseline is None
                          else execution_baseline["pre_amendment_spending"])
    if preceding_spending is not None:
        binding["pre_amendment_spending"] = preceding_spending
    if config.get("protocol") == VERTEX_V4:
        source_snapshot = (reviewed_source_snapshot(config["formal"]) if execution_baseline is None
                           else execution_baseline["source_snapshot"])
        binding.update(source_snapshot=source_snapshot,
                       task1_compute=task1_for(formal_worker, shared_limits=True).compute_preflight())
    if pilot_report is not None:
        report, specs = qualified(argparse.Namespace(config=config_path, pilot_report=pilot_report),
                                  config, verify_hash=True)
        _require_qualifiers(specs)
        routes = checked_provider_routes(config, specs)
        versions = _pilot_versions(report, specs)
        approved = formal["approved_gross_usd"]
        check_spend(config, specs, stage="formal")
        test_inputs = Dataset(DATA, splits=("test",))
        binding.update({
            "pilot_report_sha256": formal["pilot_report_sha256"],
            "pilot_manifest_sha256": report["pilot_manifest_sha256"],
            "observed_model_versions": versions, "resolved_vertex_routes": routes,
            "approved_gross_usd": approved,
            "test_emg_input_hashes": test_inputs.input_hashes(),
            "test_recordings": len(test_inputs.recordings("test")),
            "expected_prediction_rows_per_run": sum(
                item.n_samples - coverage.start_index for item in test_inputs.recordings("test")),
        })
        if revised and scoring_approval and scoring_approval.get("approval_role") == OWNER_APPROVAL_ROLE:
            for key in ("test_recordings", "expected_prediction_rows_per_run"):
                if binding[key] != scoring_approval["terms"][key]:
                    raise ValueError("Official test coverage differs from the owner's frozen scoring approval")
    elif formal.get("pilot_report_sha256"):
        raise ValueError("Supply --pilot-report to freeze the observed models and route")
    rates = effective_rates(config, specs)
    retries = formal_infrastructure_retries(config)
    retry_policy = {**V3_RETRY_POLICY, "max_additional_attempts_per_request": retries}
    if retries and binding and digest(report.get("resource_policy", {}).get("provider_retry_policy")) != digest(retry_policy):
        raise ValueError("The formal retry policy differs from the qualifying pilot")
    config_identity = {"protocol": config["protocol"], "models": [asdict(spec) for spec in specs],
                       "vertex_route": config["vertex_route"], "papers": config["papers"], "worker": config["worker"],
                       "formal": formal, "accounting": config["accounting"],
                       "rates": rates, "model_transport": retry_policy}
    slots = matrix([spec.model_id for spec in specs], seeds, formal["shuffle_seed"])
    return {
        "protocol": config["protocol"], "configuration_sha256": digest(config_identity),
        "configuration": config_identity, **binding,
        "coverage": asdict(coverage), "dataset_manifest_sha256": manifest_sha, "development_inputs": dataset.input_hashes(),
        "scoring_contract": SCORING_CONTRACT, "prediction_fields": PREDICTION_FIELDS,
        "retrieval_identity": asdict(retriever.identity), "worker": worker,
        "source_hashes": source_hashes(), "environment": environment(ROOT), "fixed_tcn_recipe": FIXED_TCN_RECIPE,
        "prompts": {"version": PROMPT_VERSION, "formal_base": BASE_TASK,
                    "open_code": open_code_contract(getattr(formal_worker, "strict_compliance", False)),
                    "pilot": PILOT_PROMPT, "worker": WORKER_CONTRACT, "provider": SYSTEM_INSTRUCTION},
        "two_model_schedule": [asdict(slot) for slot in slots],
        "formal_limits": asdict(limits),
        "reservations_gross_usd": {slot.run_id: run_reservation(config, rates[slot.model_id], slot.condition) for slot in slots},
        "resume_policy": {"completed": "skip", "interrupted": "preserve without retry; reconcile durable dispatch and usage",
                          "unresolved_charges": "block further generation", "matrix_identity": "must match"},
        "open_code_review": {"before_inspecting_test_performance": True,
                             "check": ["one fit without hidden sweeps or separately tuned ensembles",
                                       "only causal bounded EMG and fitted state at prediction time",
                                       "no clock, sample index, patient or load metadata, or target history",
                                       "no state retained across prediction calls"],
                             "review_record": ["source_sha256", "reviewer", "determination", "line_level_rationale"],
                             "violations": "Ineligible; preserve slot, outcome, artifacts, cost, and elapsed time",
                             "uncertain": "Withhold from scoring until resolved without test performance"},
        "proposed_maximum_gross_usd": spending_upper_bound(config, specs, stage="formal"),
    }


def qualified(args, config, *, verify_hash):
    from .pilot import PILOT_SCHEMA_VERSION, qualify_pilot

    if args.pilot_report is None:
        raise ValueError("Supply the real pilot_report.json with --pilot-report")
    if verify_hash and file_hash(args.pilot_report) != config["formal"].get("pilot_report_sha256"):
        raise ValueError("Freeze the approved pilot report's SHA-256 in formal.pilot_report_sha256")
    report = read_json(args.pilot_report)
    if report.get("stage") != "pilot" or report.get("schema_version") != PILOT_SCHEMA_VERSION:
        raise ValueError("Expected a pilot report produced with the sample-511 prediction contract")
    if verify_hash and report.get("paper_selection_sha256") != config["papers"].get("selection_sha256"):
        raise ValueError("The approved paper selection changed after the pilot")
    specs = models(config)
    assert_report_specs(report, specs)
    if config.get("protocol") in PAIRED_VERTEX_PROTOCOLS:
        if report.get("protocol") != config["protocol"]:
            raise ValueError("Supply the fresh paired pilot report for the selected protocol")
        if verify_hash:
            if report.get("protocol") in BOUNDED_PILOT_PROTOCOLS and report.get("billing_stop_reason"):
                raise ValueError("Resolve the pilot billing stop before formal execution")
            expected_routes = {spec.model_id: {"backend": "vertex", **config["vertex_route"]} for spec in specs}
            if report.get("provider_routes") != expected_routes:
                raise ValueError("Pilot Vertex route differs from the frozen course route")
            identity = asdict(check_papers(config, args.config.parent).identity)
            if digest(report.get("retrieval_identity")) != digest(identity):
                raise ValueError("The complete frozen paper index differs from the revised pilot")
    qualification = qualify_pilot(report)
    if any(entry["status"] == "pending" for entry in qualification["models"].values()):
        raise ValueError("Complete the pilot before freezing formal eligibility")
    return report, [spec for spec in specs if spec.model_id in qualification["qualifying_model_ids"]]


def _model_access(providers, settings, *, observe=False):
    results = {}
    for provider in providers:
        trace = []
        try:
            kwargs = {"event": lambda name, fields: trace.append({"event": name, **fields})} if observe else {}
            metadata = provider.check_available(settings.max_output_tokens, settings.timeout_s, **kwargs)
            results[provider.model_id] = {"status": "available", **metadata}
        except ProviderError as error:
            results[provider.model_id] = {"status": error.status, "error": str(error)}
        if observe:
            results[provider.model_id]["http_events"] = trace
    return results


def preflight(args, config, *, check_worker=True, execution_baseline=None):
    from .worker import WorkerUnavailable

    local = []
    facts = []

    def check(label, operation):
        try:
            result = operation()
            facts.append(label)
            return result
        except (ValueError, KeyError, RuntimeError, TypeError, OSError, ImportError) as error:
            local.append(f"{label}: {error}")

    if check_worker:
        check("Docker worker", lambda: worker_for(config, formal=args.stage == "formal").preflight())
    if args.stage == "offline":
        from .pilot import build_fixture

        def toolkit():
            from .task1 import create_binding

            return create_binding().registry.version

        check("Real Task 1 toolkit", toolkit)
        settings = check("Pilot resource limits", lambda: pilot_settings(config))
        if settings is not None:
            check("Training-only pilot fixture", lambda: build_fixture(Dataset(DATA, splits=("train",)), settings))
        search = check("Approved Task 3 index freeze", lambda: check_papers(config, args.config.parent))
        upper = check("Pilot model settings and published rate card",
                      lambda: spending_upper_bound(config, models(config), stage="pilot"))
        return {"stage": "offline", "passed": facts, "blockers": local,
                "paper_index": asdict(search.identity) if search else None,
                "pilot_limits": asdict(settings) if settings else None,
                "planned_maximum_gross_usd": upper, "gemini_calls": 0}
    local.extend(local_live_blockers(config, args.config, args.stage, args.allow_gemini))
    dataset = None
    try:
        splits = ("train",) if args.stage == "pilot" else ("train", "validation")
        dataset = Dataset(DATA, splits=splits)
        facts.append("Official training-only allowlist" if args.stage == "pilot" else "Official development allowlist")
    except (ValueError, OSError) as error:
        local.append(str(error))
    if args.stage == "pilot":
        from .pilot import build_fixture

        check("Freeze valid pilot settings", lambda: pilot_settings(config))
        if dataset is not None and not any(entry.startswith("Freeze valid pilot settings:") for entry in local):
            check("Official training-only pilot fixture", lambda: build_fixture(dataset, pilot_settings(config)))
    else:
        formal = config["formal"]
        for key, description in (
            ("hardware", "Record the agreed hardware and compute allocation"),
            ("dependencies_frozen", "Freeze the package environment"),
            ("prompt_reviewed", "Review and freeze the formal prompts"),
            ("model_settings_reviewed", "Freeze the model sampling and reasoning controls"),
        ):
            if not formal.get(key):
                local.append(description)
        if dataset is not None and file_hash(dataset.manifest_path) != formal.get("dataset_manifest_sha256"):
            local.append("Freeze the official dataset manifest SHA-256")
        check("Frozen prediction and scoring interface approval",
              lambda: approved_coverage(formal, revised=config.get("protocol") in PAIRED_VERTEX_PROTOCOLS))
        check("Frozen seeds and formal time, token and passage budgets", lambda: formal_settings(config, draft=True))
        def check_toolkit():
            shared = config.get("protocol") == VERTEX_V4
            if shared:
                binding = task1_for(worker_for(config, formal=True), shared_limits=True)
                return binding.compute_preflight()
            return task1_for(None, shared_limits=False)

        check("Task 1 production binding and fixed TCN", check_toolkit)
        check("Task 3 production retriever and frozen index", lambda: check_papers(config, args.config.parent))
        if config.get("protocol") in PAIRED_VERTEX_PROTOCOLS:
            check("Frozen Vertex route", lambda: checked_provider_routes(config, models(config)))

            def verify_freeze():
                if not formal.get("freeze_file") or not formal.get("freeze_sha256"):
                    raise ValueError("Review and freeze the formal plan before approval")
                path = output_dir(ROOT / formal["freeze_file"], stage="development")
                frozen = read_json(path)
                candidate = formal_freeze(config, args.config, pilot_report=args.pilot_report,
                                          execution_baseline=execution_baseline)
                if execution_baseline is not None:
                    for key in ("environment", "source_hashes"):
                        candidate[key] = frozen[key]
                if file_hash(path) != formal["freeze_sha256"] or digest(frozen) != digest(candidate):
                    raise ValueError("The frozen offline plan no longer matches this environment or protocol")

            check("Frozen formal environment, prompts and configuration",
                  verify_freeze)
        check("Passing pilot eligibility", lambda: _require_qualifiers(qualified(args, config, verify_hash=True)[1]))
        if args.pilot_report is not None:
            check("Freeze actual pilot model versions", lambda: _pilot_versions(*qualified(args, config, verify_hash=True)))
            check("Approved formal spending and rates", lambda: check_spend(
                config, qualified(args, config, verify_hash=True)[1], stage="formal"))
            try:
                _, qualifying = qualified(args, config, verify_hash=True)
                local.extend(credential_blockers(qualifying))
            except (ValueError, KeyError, RuntimeError, TypeError, OSError):
                pass  # The eligibility check reports the reason above.
        elif formal.get("approved_gross_usd") is None:
            local.append("Approve the formal gross USD spending limit and freeze model rates")
        if check_worker and config["worker"].get("formal_image_id") is None:
            try:
                worker_for(config).preflight()
            except (ValueError, WorkerUnavailable, OSError) as error:
                local.append(f"Docker installation: {error}")
    result = {"stage": args.stage, "passed": facts, "blockers": local, "generation_calls": 0}
    if getattr(args, "check_model_access", False):
        if args.stage != "pilot" or not (args.allow_gemini and config.get("gemini_enabled") is True):
            local.append("The no-generation model access check requires pilot preflight and explicit Gemini consent")
        else:
            settings = check("Model access settings", lambda: pilot_settings(config))
            specs = check("Exact model IDs for access check", lambda: models(config))
            if settings is not None and specs is not None:
                retries = pilot_infrastructure_retries(config)
                access = _model_access(
                    [GeminiProvider(spec, enabled=True, infrastructure_retries=retries) for spec in specs],
                    settings, observe=config.get("protocol") in BOUNDED_PILOT_PROTOCOLS,
                )
                result["model_access"] = access
                local.extend(f"{model}: {item['error']}" for model, item in access.items() if item["status"] != "available")
    return result


def _require_qualifiers(specs):
    if not specs:
        raise ValueError("Neither model passed the frozen two-of-three pilot rule. The formal matrix has zero runs.")


def _pilot_versions(report, specs):
    result = {}
    for spec in specs:
        sessions = report["models"][spec.model_id]["sessions"]
        successful = [item for item in sessions if item.get("status") == "succeeded"]
        versions = {version for item in successful for version in item.get("model_versions", []) if version}
        if report.get("protocol") in PAIRED_VERTEX_PROTOCOLS:
            versions.update(version for item in sessions for version in item.get("model_versions", []) if version)
        if len(versions) != 1 or any(not session.get("model_versions") for session in successful):
            raise ValueError(f"Pilot did not establish a single actual version for {spec.model_id}")
        result[spec.model_id] = versions.pop()
    return result


def demo(args, config):
    from .runner import record_run, schedule
    from .synthetic_worker import ReviewedSyntheticWorker
    from .workflow import RunBudget

    # Imported separately from the production adapters. Only this command constructs fakes.
    from .synthetic import SyntheticProvider, SyntheticRetriever, SyntheticToolBinding

    output = output_dir(args.out)
    started = monotonic()
    fallback_reason = None
    worker_identity = None
    if args.worker != "reviewed-synthetic":
        from .worker import WorkerUnavailable

        try:
            worker = worker_for(config)
            worker_identity = worker.preflight()
            backend = "docker"
        except WorkerUnavailable as error:
            if args.worker == "docker":
                raise
            fallback_reason = str(error)
    if args.worker == "reviewed-synthetic" or fallback_reason:
        worker = ReviewedSyntheticWorker()
        backend = "reviewed-synthetic-subprocess"
    output.mkdir(parents=True, exist_ok=True)
    # Create the dataset in an independently locked destination. Inputs are deterministic across resume.
    from .evidence import exclusive_directory

    with exclusive_directory(output / "synthetic_data"):
        data_root = output / "synthetic_data"
        dataset = Dataset(data_root, official=False) if (data_root / "manifest.csv").exists() else create_synthetic_dataset(data_root)
    budget = RunBudget()
    coverage = Coverage(FIRST_SCORE)
    slots = matrix(["synthetic-fake"], [4205], 4205)
    metadata = {"stage": "synthetic", "environment": environment(ROOT), "worker_backend": backend,
                "worker_identity": worker_identity,
                "model_settings": {"synthetic-fake": {"model_id": "synthetic-fake", "provider": "offline-fixture"}},
                "coverage": asdict(coverage), "limits": asdict(budget), "source_hashes": source_hashes(),
                "dataset_manifest_sha256": file_hash(dataset.manifest_path), "dataset_inputs": dataset.input_hashes(),
                "shuffle_seed": 4205}
    binding = SyntheticToolBinding()
    results = schedule(output, slots, metadata, lambda slot: record_run(
        slot=slot, output=output, dataset=dataset, coverage=coverage, budget=budget,
        provider=SyntheticProvider(slot.condition), binding=binding,
        retriever=SyntheticRetriever() if slot.condition.startswith("B") else None, worker=worker, metadata=metadata,
    ))
    show({"stage": "synthetic", "output": str(output), "worker_backend": backend, "docker_blocker": fallback_reason,
          "gemini_calls": 0, "command_seconds": round(monotonic() - started, 3),
          "runs": [{key: result.get(key) for key in ("condition", "status", "prediction_rows", "validation_mae", "reason")}
                   for result in results]})
    return 0 if all(result["status"] == "succeeded" for result in results) else 1


def pilot(args, config):
    from .pilot import build_fixture, run_pilot

    output = output_dir(args.out, stage="pilot")
    protocol = config.get("protocol")
    expected_output = PILOT_OUTPUTS.get(protocol)
    if (expected_output is not None or output in PILOT_OUTPUTS.values()) and output != expected_output:
        expected_name = expected_output.name if expected_output else "the matching archived pilot"
        raise ValueError(f"Use {expected_name} exclusively with its own pilot protocol")
    blockers = preflight(args, config)
    if blockers["blockers"]:
        show(blockers)
        return 2
    settings = pilot_settings(config)
    dataset = Dataset(DATA, splits=("train",))
    fixture = build_fixture(dataset, settings)
    specs = models(config)
    retries = pilot_infrastructure_retries(config)
    providers = [GeminiProvider(spec, enabled=True, infrastructure_retries=retries) for spec in specs]
    routes = checked_provider_routes(config, specs) if protocol in PAIRED_VERTEX_PROTOCOLS else None
    if protocol not in BOUNDED_PILOT_PROTOCOLS and all(spec.backend == "vertex" for spec in specs):
        access = _model_access(providers, settings)
        if any(item["status"] != "available" for item in access.values()):
            show({"stage": "pilot", "status": "blocked", "model_access": access, "generation_calls": 0})
            return 2
    worker = worker_for(config)
    papers = check_papers(config, args.config.parent)
    report = run_pilot(providers, fixture, worker, settings, output,
                       metadata={"environment": environment(ROOT), "sources": source_hashes(),
                                 "worker_identity": worker.preflight(),
                                 "provider_routes": routes or checked_provider_routes(config, specs),
                                 "protocol": config.get("protocol"),
                                 "paper_selection_sha256": config["papers"]["selection_sha256"],
                                 "retrieval_identity": asdict(papers.identity),
                                 "approved_gross_usd": config["pilot"]["approved_gross_usd"],
                                 "planned_maximum_gross_usd": check_spend(config, specs, stage="pilot"),
                                 "approved_configuration_sha256": digest(config)}, rates_by_model=effective_rates(config, specs))
    infrastructure = {key: model["infrastructure_failures"] for key, model in report["models"].items()
                      if model.get("infrastructure_failures")}
    fallback = {key: model["fallback_recommendation"] for key, model in report["models"].items()
                if model.get("fallback_recommendation")}
    show({"output": str(output), "qualification": report["qualification"],
          "generation_status": {key: model.get("generation_status") for key, model in report["models"].items()},
          "generation_errors": {key: model["generation_error"] for key, model in report["models"].items()
                                if model.get("generation_error")},
          "billing_stop_reason": report.get("billing_stop_reason"),
          "infrastructure_failures": infrastructure,
          "fallback_recommendation": fallback,
          "resource_policy": report.get("resource_policy"),
          "model_access": {key: model["availability"] for key, model in report["models"].items()}})
    return 2 if report.get("billing_stop_reason") or infrastructure or fallback or any(
        model.get("generation_error") for model in report["models"].values()
    ) else 0


def formal(args, config):
    from .runner import record_run, schedule
    from .task1 import FIXED_TCN_RECIPE

    blockers = preflight(args, config)
    if blockers["blockers"]:
        show(blockers)
        return 2
    coverage, seeds, budget = formal_settings(config)
    report, specs = qualified(args, config, verify_hash=True)
    versions = _pilot_versions(report, specs)
    check_spend(config, specs, stage="formal")
    rates = effective_rates(config, specs)
    routes = checked_provider_routes(config, specs)
    dataset = Dataset(DATA)
    output = output_dir(args.out, stage="formal")
    input_hashes = dataset.input_hashes()
    frozen_sha = config["formal"].get("freeze_sha256")
    if frozen_sha:
        frozen = read_json(ROOT / config["formal"]["freeze_file"])
        preceding_spending = frozen.get("pre_amendment_spending")
        if preceding_spending and output.is_relative_to((ROOT / preceding_spending["path"]).resolve()):
            raise ValueError("Use a separate output directory for the replacement formal batch")
        pinned = frozen["development_inputs"] | frozen.get("test_emg_input_hashes", {})
        if frozen.get("test_emg_input_hashes") and pinned != input_hashes:
            raise ValueError("The input files changed after the formal freeze")
    retriever = check_papers(config, args.config.parent)
    worker = worker_for(config, formal=True)
    shared_limits = config.get("protocol") == VERTEX_V4
    binding = task1_for(worker, shared_limits=shared_limits)
    slots = matrix([spec.model_id for spec in specs], seeds, config["formal"]["shuffle_seed"])
    metadata = {"stage": "formal", "configuration": config, "coverage": asdict(coverage),
                "environment": environment(ROOT), "source_hashes": source_hashes(), "dataset_inputs": input_hashes,
                "worker_identity": worker.preflight(),
                "provider_routes": routes, "effective_rates": rates,
                "worker_backend": "docker", "model_settings": {
                    spec.model_id: {**asdict(spec), "expected_model_version": versions[spec.model_id]} for spec in specs},
                "pilot_manifest_sha256": report["pilot_manifest_sha256"], "formal_freeze_sha256": frozen_sha}
    if shared_limits:
        metadata["task1_compute"] = binding.compute_preflight()
    metadata["spending_plan"] = {
        "approved_gross_usd": config["formal"]["approved_gross_usd"],
        "reservations_gross_usd": {slot.run_id: run_reservation(config, rates[slot.model_id], slot.condition) for slot in slots},
    }
    model_specs = {spec.model_id: spec for spec in specs}

    def execute(slot):
        if (effective_rates(config, specs) != rates or checked_provider_routes(config, specs) != routes):
            raise ValueError("Vertex route or dated rate card changed after formal planning")
        # Each run receives an empty provider context. Row B shares the frozen index.
        run_retriever = retriever if slot.condition.startswith("B") else None
        return record_run(slot=slot, output=output, dataset=dataset, coverage=coverage, budget=budget,
                          provider=GeminiProvider(model_specs[slot.model_id], enabled=True,
                                                  infrastructure_retries=formal_infrastructure_retries(config)), binding=binding,
                          retriever=run_retriever, worker=worker, metadata=metadata,
                          budget_rates=rates[slot.model_id])

    metadata["tool_registry"] = asdict(binding.registry)
    metadata["fixed_tcn_recipe"] = FIXED_TCN_RECIPE
    metadata["retrieval_identity"] = asdict(retriever.identity)
    results = schedule(output, slots, metadata, execute)
    spend = read_json(output / "spending.json")
    show({"output": str(output), "expected": len(slots),
          "succeeded": sum(result["status"] == "succeeded" for result in results),
          "terminal_failures": [result["run_id"] for result in results if result["status"] != "succeeded"],
          "spending": spend})
    return 0 if len(results) == len(slots) and all(result["status"] == "succeeded" for result in results) else 1


def smoke(args, config):
    from .development import run_development

    output = output_dir(args.out, stage="development")
    shared_limits = config.get("protocol") == VERTEX_V4 and bool(config.get("formal", {}).get("compute"))
    worker = worker_for(config, formal=shared_limits)
    metadata = {"environment": environment(ROOT), "source_hashes": source_hashes(),
                "worker_backend": "docker", "worker_identity": worker.preflight()}
    retriever = check_papers(config, args.config.parent)
    results = run_development(data_root=DATA, output=output, worker=worker, retriever=retriever,
                              timeout_s=args.timeout_seconds, metadata=metadata,
                              binding=task1_for(worker, shared_limits=shared_limits))
    show({"stage": "development", "output": str(output), "gemini_calls": 0,
          "prediction_split": "validation", "runs": [
              {key: result.get(key) for key in ("condition", "status", "prediction_rows", "validation_mae", "reason")}
              for result in results]})
    return 0 if all(result["status"] == "succeeded" for result in results) else 1


def artifacts(args):
    output = output_dir(args.out)
    plan = read_json(output / "matrix.json")
    metadata = plan["metadata"]
    synthetic = metadata["stage"] == "synthetic"
    development = metadata["stage"] == "development"
    split = "validation" if development else "test"
    dataset = Dataset(output / "synthetic_data" if synthetic else DATA, official=not synthetic, splits=(split,))
    coverage = Coverage(**metadata["coverage"])
    results = []
    retained = plan.get("parallel", {}).get("retained_runs", {})
    for slot in plan["runs"]:
        directory = output / slot["run_id"]
        if slot["run_id"] in retained or (getattr(args, "allow_incomplete", False) and not directory.exists()):
            results.append({"run_id": slot["run_id"], "condition": slot["condition"],
                            "status": "retained_serial" if slot["run_id"] in retained else "undispatched"})
            continue
        result = read_json(directory / "run.json")
        if result["configuration_sha256"] != digest(metadata) or result["run_id"] != slot["run_id"]:
            raise ValueError("Run identity differs from the frozen matrix")
        row = {"condition": slot["condition"], "status": result["status"]}
        if result["status"] == "succeeded":
            locked = read_json(directory / "locked_checkpoint.json")
            checkpoint_path = (directory / locked["checkpoint"]).resolve(strict=True)
            if (not checkpoint_path.is_relative_to(directory.resolve())
                    or checkpoint_hash(checkpoint_path) != locked["sha256"]):
                raise ValueError("Locked checkpoint checksum or path mismatch")
            path = directory / "predictions.csv"
            if file_hash(path) != result["predictions_sha256"]:
                raise ValueError("Prediction artifact checksum mismatch")
            if result.get("prediction_split", split) != split:
                raise ValueError("Prediction split differs from the frozen matrix stage")
            row["validated_rows"] = validate_export(path, dataset.recordings(split), coverage)
            if row["validated_rows"] != result["prediction_rows"]:
                raise ValueError("Prediction artifact row count differs from run evidence")
        results.append(row)
    show({"stage": metadata["stage"], "output": str(output), "runs": results})
    return 0 if getattr(args, "allow_incomplete", False) or all(result["status"] in ("succeeded", "retained_serial")
                                                             for result in results) else 1


def parser():
    top = argparse.ArgumentParser(prog="python -m emg_experiments")
    entries = top.add_subparsers(dest="command", required=True)
    for name in ("preflight", "demo", "pilot", "qualify", "matrix", "integration-smoke", "formal-plan", "formal", "validate-artifacts"):
        entry = entries.add_parser(name)
        if name not in ("qualify", "validate-artifacts"):
            entry.add_argument("--config", type=Path, default=EXAMPLE_CONFIG)
        if name in ("demo", "pilot", "integration-smoke", "formal-plan", "formal", "validate-artifacts"):
            entry.add_argument("--out", type=Path, required=True)
        if name in ("preflight", "pilot", "formal"):
            entry.add_argument("--allow-gemini", action="store_true")
        if name in ("preflight", "pilot"):
            entry.add_argument("--spending-cap-usd", type=float, help="Approved total gross USD for the training-only pilot")
        if name in ("qualify", "matrix", "formal-plan", "formal", "preflight"):
            entry.add_argument("--pilot-report", type=Path, required=name == "qualify")
        if name in ("pilot", "formal"):
            entry.set_defaults(stage=name)
        if name == "preflight":
            entry.add_argument("stage", choices=("offline", "pilot", "formal"))
            entry.add_argument("--check-model-access", action="store_true", help="Check publisher access without generation")
        if name == "demo":
            entry.add_argument("--worker", choices=("auto", "docker", "reviewed-synthetic"), default="auto")
        if name == "integration-smoke":
            entry.add_argument("--timeout-seconds", type=float, default=900,
                               help="Wall-time limit per scripted development condition")
        if name == "matrix":
            entry.add_argument("--synthetic", action="store_true")
        if name == "validate-artifacts":
            entry.add_argument("--allow-incomplete", action="store_true",
                               help="Report missing and terminal non-successful slots without requiring completion")
    from .parallel_cli import add_arguments

    add_arguments(entries)
    return top


def main():
    args = parser().parse_args()
    try:
        if args.command.startswith("parallel-"):
            from .parallel_cli import command

            return command(args, sys.modules[__name__])
        if args.command == "qualify":
            from .pilot import qualify_pilot

            show(qualify_pilot(read_json(args.pilot_report)))
            return 0
        if args.command == "validate-artifacts":
            return artifacts(args)
        config = config_file(args.config)
        if getattr(args, "spending_cap_usd", None) is not None:
            config["pilot"]["approved_gross_usd"] = args.spending_cap_usd
        if args.command == "preflight":
            result = preflight(args, config)
            show(result)
            return 2 if result["blockers"] else 0
        if args.command == "formal-plan":
            destination = output_dir(args.out, stage="development")
            if destination.exists():
                raise ValueError("Use a fresh offline formal-plan file to preserve the prior freeze")
            frozen = formal_freeze(config, args.config, pilot_report=args.pilot_report)
            destination.parent.mkdir(parents=True, exist_ok=True)
            write_json(destination, frozen)
            show({"stage": "offline formal planning", "file": str(destination), "sha256": file_hash(destination),
                  "configuration_sha256": frozen["configuration_sha256"], "runs": len(frozen["two_model_schedule"]),
                  "maximum_gross_usd": frozen["proposed_maximum_gross_usd"], "generation_calls": 0})
            return 0
        if args.command == "matrix":
            if args.synthetic:
                slots = matrix(["synthetic-fake"], [4205], 4205)
            else:
                _, specs = qualified(args, config, verify_hash=bool(config["formal"].get("pilot_report_sha256")))
                if specs:
                    _, seeds, _ = formal_settings(config, draft=True)
                    slots = matrix([spec.model_id for spec in specs], seeds, config["formal"]["shuffle_seed"])
                else:
                    slots = []
            show({"runs": len(slots), "matrix": [asdict(slot) for slot in slots]})
            return 0
        return {"demo": demo, "pilot": pilot, "integration-smoke": smoke, "formal": formal}[args.command](args, config)
    except (ValueError, OSError, KeyError, RuntimeError, TypeError, ImportError, ProviderError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
