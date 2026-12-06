"""Offline parallel freezes and the authorized coordinator and slot entry points."""

import csv
import hashlib
import json
import math
import os
import secrets
import sys
from argparse import Namespace
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

from .config import VERTEX_V4, check_papers, checked_provider_routes, config_file, effective_rates, is_amount
from .data import Dataset, file_hash
from .evidence import RunEvidence, RunSlot, digest, environment, exclusive_directory, matrix, read_json, write_json
from .parallel import CONCURRENCY, DISPATCHES, TERMINAL, fixed_waves, request_drain, schedule_parallel
from .parallel_resources import (ResourceAdmission, docker_capable, docker_capacity, launch_slot_process,
                                 recover_slot_process, resource_policy)
from .provider import GeminiProvider, ProjectRequestGate
from .runner import _account, record_run
from .source_snapshot import MANIFEST, create_source_snapshot, verify_source_snapshot

EXECUTION_SCHEMA = 1
TOKEN_ENV = "EMG_PARALLEL_SLOT_TOKEN"


def add_arguments(entries):
    plan = entries.add_parser("parallel-plan", help="Create an offline parallel execution freeze")
    for field in ("config", "pilot-report", "out", "freeze", "source-archive", "serial-out"):
        plan.add_argument(f"--{field}", type=Path, required=True)
    for field in ("serial-evidence", "prior-evidence"):
        plan.add_argument(f"--{field}", type=Path)
    plan.add_argument("--approval-ref")
    plan.add_argument("--mode", choices=("draft", "fresh", "continuation"), default="draft")
    plan.add_argument("--draft-of", choices=("fresh",),
                      help="Reconcile stopped evidence for a fresh proposal awaiting approval")
    plan.add_argument("--concurrency", choices=CONCURRENCY, type=int, default=1)
    capacity = entries.add_parser("parallel-capacity", help="Check live local capacity without starting workers")
    capacity.add_argument("--config", type=Path, required=True)
    capacity.add_argument("--concurrency", choices=CONCURRENCY, type=int, default=1)
    launch = entries.add_parser("parallel-formal", help="Run an approved parallel execution freeze")
    launch.add_argument("--freeze", type=Path, required=True)
    launch.add_argument("--freeze-sha256", required=True)
    launch.add_argument("--allow-gemini", action="store_true")
    launch.add_argument("--resume-drained", action="store_true")
    entries.add_parser("parallel-drain", help="Stop admitting cohorts and let active slots complete").add_argument(
        "--out", type=Path, required=True)
    entries.add_parser("parallel-slot").add_argument("--job", type=Path, required=True)


def _local(cli, path):
    resolved = path.resolve()
    if resolved == cli.ROOT or not resolved.is_relative_to(cli.ROOT):
        raise ValueError("This input or output must be inside the isolated checkout")
    return resolved


def _output(cli, path, *, stage):
    _local(cli, path)
    return cli.output_dir(path, stage=stage)


def verify_no_test_targets(root, dataset):
    """Check declared target paths and headers without opening any target data."""
    allowed = {}
    for recording in dataset.recordings("test"):
        target = dataset.root / recording.target_file
        if not target.resolve().is_relative_to(dataset.root) or target.exists() or target.is_symlink():
            raise ValueError("A held-out target path is present or unsafe in the isolated dataset")
        path = dataset.root / recording.input_file
        with path.open(newline="", encoding="utf-8-sig") as stream:
            if next(csv.reader(stream), None) != ["sample_index", "biceps_emg_raw"]:
                raise ValueError("A held-out input must contain only sample index and EMG columns")
        allowed[target.name.casefold()] = path
    for current, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [name for name in dirs if name != ".git"]
        for name in files:
            expected = allowed.get(name.casefold())
            if expected is not None and Path(current, name) != expected:
                raise ValueError("A held-out target filename occurs outside the isolated input allowlist")
    return {"test_input_headers_checked": len(allowed), "test_target_files_present": 0,
            "worker_mount_policy": "private read-only input staging with explicit per-operation filenames"}


def _baseline(cli, config, config_path, pilot_report):
    formal = config["formal"]
    if config.get("protocol") != VERTEX_V4:
        raise ValueError("The fixed parallel schedule requires the reviewed formal v4 protocol")
    path = _output(cli, cli.ROOT / formal["freeze_file"], stage="development")
    if file_hash(path) != formal["freeze_sha256"]:
        raise ValueError("The original formal freeze fingerprint changed")
    baseline = read_json(path)
    formal_approval_fields = {"scoring_agreement", "freeze_file", "source_archive", "source_archive_sha256",
                              "freeze_sha256", "dependencies_frozen", "prompt_reviewed", "model_settings_reviewed"}
    frozen_configuration = baseline["configuration"]
    if (frozen_configuration["formal"] != {key: value for key, value in formal.items() if key not in formal_approval_fields}
            or any(frozen_configuration[key] != config[key] for key in ("protocol", "vertex_route", "papers", "worker", "accounting"))
            or baseline["scoring_approval"] != formal["scoring_agreement"]):
        raise ValueError("Configuration differs from the original serial freeze")
    old_archive = _output(cli, cli.ROOT / formal["source_archive"], stage="development")
    if file_hash(old_archive) != formal["source_archive_sha256"]:
        raise ValueError("The original serial source archive fingerprint changed")
    with ZipFile(old_archive) as archive:
        source_manifest = archive.read(MANIFEST)
        archived = json.loads(source_manifest)
        identity = baseline["source_snapshot"]
        if (sorted(archive.namelist()) != sorted([*archived, MANIFEST])
                or identity["file_count"] != len(archived)
                or identity["sha256"] != formal["source_archive_sha256"]
                or identity["manifest_sha256"] != hashlib.sha256(source_manifest).hexdigest()
                or any(hashlib.sha256(archive.read(name)).hexdigest() != value for name, value in archived.items())):
            raise ValueError("The original serial archive has an invalid source manifest")
    args = Namespace(config=config_path, pilot_report=pilot_report)
    report, specs = cli.qualified(args, config, verify_hash=True)
    cli._require_qualifiers(specs)
    coverage, seeds, budget = cli.formal_settings(config)
    slots = matrix([spec.model_id for spec in specs], seeds, formal["shuffle_seed"])
    fixed_waves(slots)
    if ([asdict(slot) for slot in slots] != baseline["two_model_schedule"]
            or asdict(coverage) != baseline["coverage"] or asdict(budget) != baseline["formal_limits"]
            or cli._pilot_versions(report, specs) != baseline["observed_model_versions"]):
        raise ValueError("Scientific settings differ from the frozen serial plan")
    current_sources = cli.source_hashes()
    approved_execution_changes = {
        "emg_experiments/__main__.py", "emg_experiments/compute.py", "emg_experiments/provider.py",
        "emg_experiments/runner.py", "emg_experiments/source_snapshot.py", "emg_experiments/task1.py",
        "emg_experiments/worker.py",
    }
    if any(current_sources.get(key) != value for key, value in baseline["source_hashes"].items()
           if key not in approved_execution_changes):
        raise ValueError("A frozen scientific source file differs from the serial plan")
    return baseline, report, specs, slots, coverage, budget


def _tree_sha256(directory, *, exclude_lock=False):
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.resolve(strict=True) != path:
            raise ValueError("Evidence must stay inside a regular, link-free archive directory")
        if exclude_lock and path == directory / ".scheduler.lock":
            continue
        if path.is_file():
            files[path.relative_to(directory).as_posix()] = file_hash(path)
    if not files:
        raise ValueError("Empty serial evidence archive")
    return digest(files)


@contextmanager
def _serial_interlock(directory):
    """Share the original scheduler's existing OS-lock protocol using a read-only handle."""
    with (directory / ".scheduler.lock").open("rb", buffering=0) as stream:
        if os.name == "nt":
            import msvcrt

            def lock():
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)

            def unlock():
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def lock():
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def unlock():
                fcntl.flock(stream, fcntl.LOCK_UN)

        try:
            lock()
        except OSError as error:
            raise ValueError("The original serial coordinator still holds this logical batch") from error
        try:
            if stream.read(1) != b"\0":
                raise ValueError("The original serial scheduler lock is missing its lock byte")
            yield
        finally:
            stream.seek(0)
            unlock()


def _serial_inventory(directory, baseline, serial_freeze_sha):
    plan = read_json(directory / "matrix.json")
    metadata = plan["metadata"]
    if (plan["runs"] != baseline["two_model_schedule"] or metadata["stage"] != "formal"
            or metadata["formal_freeze_sha256"] != serial_freeze_sha
            or metadata["spending_plan"]["reservations_gross_usd"] != baseline["reservations_gross_usd"]
            or metadata["spending_plan"]["approved_gross_usd"] != baseline["approved_gross_usd"]
            or metadata["effective_rates"] != baseline["configuration"]["rates"]
            or metadata["dataset_inputs"] != baseline["development_inputs"] | baseline["test_emg_input_hashes"]
            or metadata["pilot_manifest_sha256"] != baseline["pilot_manifest_sha256"]
            or metadata["source_hashes"] != baseline["source_hashes"]):
        raise ValueError("Stopped serial evidence differs from the original freeze")
    charges = {}
    retained = {}
    for slot in plan["runs"]:
        run_id = slot["run_id"]
        evidence = RunEvidence(directory / run_id)
        if not evidence.directory.exists():
            continue
        result = read_json(evidence.manifest)
        if (any(result.get(key) != value for key, value in slot.items())
                or result["configuration_sha256"] != digest(metadata)
                or result["status"] not in TERMINAL | {"running"}):
            raise ValueError(f"Invalid serial manifest for {run_id}")
        accounting = _account(evidence, metadata, metadata["effective_rates"][slot["model_id"]])
        gross = accounting["cost"]["gross_usd"]
        if not is_amount(gross):
            raise ValueError(f"Unresolved serial billing for {run_id}")
        recorded = (result.get("cost") or {}).get("gross_usd")
        if result["status"] in TERMINAL and (not is_amount(recorded)
                                              or not math.isclose(recorded, gross, rel_tol=0, abs_tol=1e-12)):
            raise ValueError(f"Serial manifest and journal billing disagree for {run_id}")
        charges[run_id] = gross
        if gross > baseline["reservations_gross_usd"][run_id] + 1e-12:
            raise ValueError(f"Recorded serial charges exceed the original reservation for {run_id}")
        retained[run_id] = {
            **result, "status": "interrupted" if result["status"] == "running" else result["status"],
            "cost": accounting["cost"], "serial_provenance": {
                "manifest_sha256": file_hash(evidence.manifest), "formal_freeze_sha256": serial_freeze_sha,
                "original_status": result["status"], "evidence_path": str(evidence.directory),
            },
        }
    return charges, retained


def _handoff(cli, mode, baseline, formal, serial_out, serial_archive, prior_archive, approval, *, draft_of=None):
    if draft_of is not None and (mode != "draft" or draft_of != "fresh" or approval is not None):
        raise ValueError("--draft-of fresh requires draft mode without an approval reference")
    if mode == "draft" and draft_of is None:
        if any((serial_archive, prior_archive, approval)):
            raise ValueError("A draft uses frozen baseline facts without a migration inventory")
        return {}
    if draft_of is not None and (not serial_archive or not prior_archive):
        raise ValueError("A fresh proposal needs both stopped evidence archives")
    if draft_of is None and (not serial_archive or not prior_archive or not approval or not approval.strip()):
        raise ValueError("An approved execution needs both stopped evidence archives and an approval reference")
    mode = draft_of or mode
    serial_archive = _output(cli, serial_archive, stage="formal")
    prior_archive = _output(cli, prior_archive, stage="formal")
    previous = baseline["pre_amendment_spending"]
    if _tree_sha256(prior_archive) != previous["evidence_tree_sha256"]:
        raise ValueError("Earlier archived evidence differs from the already reconciled serial freeze")
    with _serial_interlock(serial_out):
        archive_hash = _tree_sha256(serial_archive, exclude_lock=True)
        if _tree_sha256(serial_out, exclude_lock=True) != archive_hash:
            raise ValueError("The isolated archive differs from the stopped serial evidence")
        charges, retained = _serial_inventory(serial_archive, baseline, formal["freeze_sha256"])
    cap = previous["overall_approved_gross_usd"]
    preceding = previous["archived_gross_usd"]
    scheduled = {run_id: amount for run_id, amount in baseline["reservations_gross_usd"].items()
                 if mode == "fresh" or run_id not in retained}
    if math.fsum((preceding, *charges.values(), *scheduled.values())) > cap + 1e-12:
        raise ValueError("Prior charges and frozen reservations exceed the original overall approval")
    return {
        "approval_ref": approval, "serial_evidence": str(serial_archive), "serial_evidence_sha256": archive_hash,
        "prior_evidence": str(prior_archive), "prior_evidence_sha256": previous["evidence_tree_sha256"],
        "earliest_archived_known_gross_usd": preceding, "serial_known_gross_by_run": charges,
        "overall_approved_gross_usd": cap, "retained_runs": retained if mode == "continuation" else {},
        "scheduled_run_ids": [slot["run_id"] for slot in baseline["two_model_schedule"] if slot["run_id"] in scheduled],
    }


def _plan(args, cli):
    config_path, pilot_report = (_local(cli, path) for path in (args.config, args.pilot_report))
    config = config_file(config_path)
    baseline, _, _, slots, _, _ = _baseline(cli, config, config_path, pilot_report)
    candidate, archive_path = (_output(cli, path, stage="development") for path in (args.freeze, args.source_archive))
    output = _output(cli, args.out, stage="formal")
    if output.exists() or candidate.exists() or candidate == archive_path:
        raise ValueError("Use fresh execution freeze and formal output paths")
    serial_out = args.serial_out.resolve(strict=True)
    if serial_out.is_relative_to(cli.ROOT) or not (serial_out / ".scheduler.lock").is_file():
        raise ValueError("Identify the original serial output and its existing scheduler lock")
    dataset = Dataset(cli.DATA)
    boundary = verify_no_test_targets(cli.ROOT, dataset)
    if dataset.input_hashes() != baseline["development_inputs"] | baseline["test_emg_input_hashes"]:
        raise ValueError("The isolated dataset differs from the serial freeze")
    execution_env = environment(cli.ROOT)
    if (execution_env["packages"] != baseline["environment"]["packages"]
            or execution_env["python"] != baseline["environment"]["python"]
            or Path(sys.prefix).resolve() != cli.ROOT / ".venv"):
        raise ValueError("Install the frozen serial package versions in the isolated Python environment")
    handoff = _handoff(cli, args.mode, baseline, config["formal"], serial_out, args.serial_evidence,
                        args.prior_evidence, args.approval_ref, draft_of=args.draft_of)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if not archive_path.exists():
        create_source_snapshot(cli.ROOT, archive_path, parallel=True)
    source_snapshot = verify_source_snapshot(cli.ROOT, archive_path, file_hash(archive_path), parallel=True)
    frozen = {
        "schema_version": EXECUTION_SCHEMA, "mode": args.mode, "config": str(config_path),
        "config_sha256": file_hash(config_path), "pilot_report": str(pilot_report),
        "pilot_report_sha256": file_hash(pilot_report), "output": str(output), "serial_output": str(serial_out),
        "serial_freeze_sha256": config["formal"]["freeze_sha256"], "source_archive": str(archive_path),
        "source_snapshot": source_snapshot, "environment": execution_env, "data_boundary": boundary,
        "concurrency": args.concurrency, "api_max_inflight_per_project": 1, "resource_policy": resource_policy(dataset),
        "waves": [[asdict(slot) for slot in wave] for wave in fixed_waves(slots)],
        "reservations_gross_usd": baseline["reservations_gross_usd"], "handoff": handoff,
    }
    if args.draft_of is not None:
        frozen["draft_of"] = args.draft_of
    candidate.parent.mkdir(parents=True, exist_ok=True)
    # An operator reviews and pins this file's digest before authorized execution.
    with exclusive_directory(candidate.parent / ".parallel-freeze-lock"):
        if candidate.exists():
            raise ValueError("An execution freeze already exists at this path")
        write_json(candidate, frozen)
    cli.show({"freeze": str(candidate), "freeze_sha256": file_hash(candidate), "mode": args.mode,
              "source_archive": str(archive_path), "source_archive_sha256": source_snapshot["sha256"],
              "slots": len(slots), "generation_calls": 0, "held_out_boundary": boundary})
    return 0


def _capacity_report(admission, slots, width, endpoint):
    from .parallel_resources import host_requirements

    cohorts = [wave[start:start + width] for wave in fixed_waves(slots) for start in range(0, len(wave), width)]
    native = next(group for group in cohorts if not any(map(docker_capable, group)))
    docker = max(cohorts, key=lambda group: sum(map(docker_capable, group)))
    results = {}
    for name, cohort in (("all_native", native), ("docker_capable", docker)):
        docker_slots = sum(map(docker_capable, cohort))
        required_physical, required_commit = host_requirements(len(cohort), docker_slots, admission.dataset_mib)
        result = {"slots": [slot.run_id for slot in cohort], "docker_slots": docker_slots,
                  "host_required_physical_mib": required_physical, "host_required_commit_mib": required_commit}
        try:
            resources = admission.admit(cohort)
        except (ValueError, OSError, RuntimeError) as error:
            result.update(admitted=False, blocker=str(error))
        else:
            result.update(admitted=True, resources=[asdict(item) for item in resources])
        results[name] = result
    # Report guest activity even when host capacity caused an earlier refusal.
    try:
        guest_mib, guest_cpus, guest_active = docker_capacity(endpoint)
        guest = {"reported_memory_mib": guest_mib, "reported_vcpus": guest_cpus, "active_containers": guest_active}
        if results["docker_capable"]["admitted"]:
            measured = results["docker_capable"]["resources"][0]["admission"]
            guest["available_memory_mib"] = measured["docker_guest_available_mib"]
            guest["required_available_memory_mib"] = measured["docker_guest_required_available_mib"]
    except (ValueError, OSError, RuntimeError) as error:
        guest = {"blocker": str(error)}
    return {"concurrency": width, "cohorts": results, "docker_guest": guest,
            "generation_calls": 0, "workers_started": 0}


def _capacity(args, cli):
    config = config_file(_local(cli, args.config))
    if config.get("protocol") != VERTEX_V4:
        raise ValueError("The capacity check requires the reviewed formal v4 protocol")
    _, seeds, _ = cli.formal_settings(config, draft=True)
    slots = matrix([spec.model_id for spec in cli.models(config)], seeds, config["formal"]["shuffle_seed"])
    width = args.concurrency
    identity = cli.worker_for(config, formal=True).preflight()
    admission = ResourceAdmission(Dataset(cli.DATA), identity, concurrency=width)
    report = _capacity_report(admission, slots, width, identity["endpoint"])
    cli.show(report)
    return 0 if all(item["admitted"] for item in report["cohorts"].values()) else 2


def _load_execution(args, cli):
    path = _output(cli, args.freeze, stage="development")
    if file_hash(path) != args.freeze_sha256:
        raise ValueError("Execution freeze hash differs from the reviewed SHA-256")
    frozen = read_json(path)
    if frozen["schema_version"] != EXECUTION_SCHEMA or frozen["mode"] not in ("fresh", "continuation"):
        raise ValueError("Dispatch requires an approved fresh or continuation execution freeze")
    if not args.allow_gemini:
        raise ValueError("Approved generation also requires --allow-gemini")
    args.config = _local(cli, Path(frozen["config"]))
    args.pilot_report = _local(cli, Path(frozen["pilot_report"]))
    args.stage = "formal"
    if (file_hash(args.config) != frozen["config_sha256"]
            or file_hash(args.pilot_report) != frozen["pilot_report_sha256"]):
        raise ValueError("Configuration or pilot report changed after freezing")
    archive = _output(cli, Path(frozen["source_archive"]), stage="development")
    if (verify_source_snapshot(cli.ROOT, archive, frozen["source_snapshot"]["sha256"], parallel=True)
            != frozen["source_snapshot"] or environment(cli.ROOT) != frozen["environment"]
            or Path(sys.prefix).resolve() != cli.ROOT / ".venv"):
        raise ValueError("The reviewed source or isolated runtime changed after freezing")
    return frozen


def _formal(args, cli):
    from .memory_pressure import LiveMemoryPressure
    from .task1 import FIXED_TCN_RECIPE
    from .worker import DockerWorker

    frozen = _load_execution(args, cli)
    config = config_file(args.config)
    baseline, report, specs, slots, coverage, _ = _baseline(cli, config, args.config, args.pilot_report)
    versions = cli._pilot_versions(report, specs)
    if (frozen["waves"] != [[asdict(slot) for slot in wave] for wave in fixed_waves(slots)]
            or frozen["reservations_gross_usd"] != baseline["reservations_gross_usd"]
            or frozen["serial_freeze_sha256"] != config["formal"]["freeze_sha256"]
            or frozen["api_max_inflight_per_project"] != 1 or frozen["concurrency"] not in CONCURRENCY):
        raise ValueError("Execution freeze differs from the original ranked matrix or spending plan")
    output = _output(cli, Path(frozen["output"]), stage="formal")
    handoff = frozen["handoff"]
    serial_out = Path(frozen["serial_output"]).resolve(strict=True)
    serial_archive, prior_archive = (Path(handoff[name]) for name in ("serial_evidence", "prior_evidence"))
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in (serial_archive, prior_archive)):
        raise ValueError("Parallel output and serial archives must have separate directory trees")
    if (_handoff(cli, frozen["mode"], baseline, config["formal"], serial_out, serial_archive, prior_archive,
                 handoff["approval_ref"]) != handoff):
        raise ValueError("Serial handoff evidence changed after freezing")
    guard = cli.OUTPUT_ROOT / ".parallel-host"
    with exclusive_directory(guard), _serial_interlock(serial_out):
        # Recheck under the long-lived original scheduler lock to close the preflight handoff race.
        if (_tree_sha256(serial_out, exclude_lock=True) != handoff["serial_evidence_sha256"]
                or _tree_sha256(serial_archive, exclude_lock=True) != handoff["serial_evidence_sha256"]
                or _tree_sha256(prior_archive) != handoff["prior_evidence_sha256"]):
            raise ValueError("The stopped serial evidence changed before acquiring exclusive execution")
        blockers = cli.preflight(args, config, execution_baseline=baseline)
        if blockers["blockers"]:
            cli.show(blockers)
            return 2
        dataset = Dataset(cli.DATA)
        inputs = dataset.input_hashes()
        if (verify_no_test_targets(cli.ROOT, dataset) != frozen["data_boundary"]
                or resource_policy(dataset) != frozen["resource_policy"]
                or inputs != baseline["development_inputs"] | baseline["test_emg_input_hashes"]):
            raise ValueError("The isolated dataset changed after freezing")
        rates = effective_rates(config, specs)
        routes = checked_provider_routes(config, specs)
        project = config["vertex_route"]["project_sha256"]
        claim_path = guard / f"{digest([project, frozen['serial_freeze_sha256']])}.json"
        claim = {"output": str(output), "execution_freeze_sha256": args.freeze_sha256}
        previous = read_json(claim_path) if claim_path.exists() else None
        if previous is not None and previous != claim:
            raise ValueError("This logical formal budget already has a frozen output or admitted slots")
        worker = cli.worker_for(config, formal=True)
        worker_identity = worker.preflight()
        binding = cli.task1_for(worker, shared_limits=True)
        retriever = check_papers(config, args.config.parent)
        retained = handoff["retained_runs"]
        prior = handoff["earliest_archived_known_gross_usd"]
        if frozen["mode"] == "fresh":
            prior = math.fsum((prior, *handoff["serial_known_gross_by_run"].values()))
        metadata = {
            "stage": "formal", "configuration": config, "coverage": asdict(coverage),
            "environment": frozen["environment"], "source_hashes": cli.source_hashes(), "dataset_inputs": inputs,
            "worker_identity": worker_identity, "provider_routes": routes, "effective_rates": rates,
            "worker_backend": "docker", "model_settings": {
                spec.model_id: {**asdict(spec), "expected_model_version": versions[spec.model_id]} for spec in specs
            },
            "pilot_manifest_sha256": report["pilot_manifest_sha256"],
            "formal_freeze_sha256": frozen["serial_freeze_sha256"],
            "execution_freeze_sha256": args.freeze_sha256, "task1_compute": binding.compute.identity(),
            "spending_plan": {
                "approved_gross_usd": handoff["overall_approved_gross_usd"], "prior_batches_known_gross_usd": prior,
                "reservations_gross_usd": frozen["reservations_gross_usd"],
            },
            "tool_registry": asdict(binding.registry), "fixed_tcn_recipe": FIXED_TCN_RECIPE,
            "retrieval_identity": asdict(retriever.identity),
            "retained_serial_archive": {"path": str(serial_archive), "sha256": handoff["serial_evidence_sha256"]},
        }
        resources = ResourceAdmission(dataset, worker_identity, concurrency=frozen["concurrency"])
        dispatches = output / DISPATCHES
        if frozen["mode"] == "fresh" and (not dispatches.exists() or not read_json(dispatches)):
            capacity = _capacity_report(resources, slots, frozen["concurrency"], worker_identity["endpoint"])
            if any(not item["admitted"] for item in capacity["cohorts"].values()):
                cli.show(capacity)
                return 2
        if previous is None:
            write_json(claim_path, claim)

        def launch(slot, dispatch):
            owner_dir = output / "_owners" / slot.run_id
            owner_dir.mkdir(parents=True, exist_ok=True)
            token = secrets.token_hex(32)
            path = owner_dir / "job.json"
            write_json(path, {
                "output": str(output), "slot": asdict(slot), "dispatch": dispatch,
                "metadata_sha256": digest(metadata), "token_sha256": digest(token),
                "config_path": str(args.config), "config_sha256": frozen["config_sha256"],
            })
            return launch_slot_process(
                [sys.executable, "-EB", "-m", "emg_experiments", "parallel-slot", "--job", str(path)],
                cwd=cli.ROOT, env={**os.environ, TOKEN_ENV: token}, owner_dir=owner_dir,
            )

        def recover(slot, dispatch):
            owner_dir = output / "_owners" / slot.run_id
            if owner_dir.exists():
                recover_slot_process(owner_dir)
                if dispatch["resources"]["docker_capable"]:
                    DockerWorker.cleanup_owned(worker_identity["endpoint"], _owner_id(output, slot))

        with LiveMemoryPressure() as pressure:
            results = schedule_parallel(output, slots, metadata, concurrency=frozen["concurrency"], admit=resources.admit,
                                        launch=launch, recover=recover, retained=retained,
                                        resume_drained=args.resume_drained, pressure=pressure)
        ledger = read_json(output / "spending.json")
    cli.show({"output": str(output), "expected": len(slots), "retained_serial": list(retained),
              "succeeded": sum(result["status"] == "succeeded" for result in results),
              "terminal_failures": [result["run_id"] for result in results if result["status"] != "succeeded"],
              "spending": ledger})
    return 0 if len(results) == len(slots) and all(result["status"] == "succeeded" for result in results) else 1


def _owner_id(output, slot):
    return digest([os.path.normcase(str(output)), slot.run_id])


def _slot(args, cli):
    from .compute import ComputeLimits
    from .task1 import create_binding
    from .worker import DockerWorker

    path = _local(cli, args.job)
    job = read_json(path)
    token = os.environ.pop(TOKEN_ENV, "")
    if not token or not secrets.compare_digest(digest(token), job["token_sha256"]):
        raise ValueError("The slot must be launched by its owning coordinator")
    output = _output(cli, Path(job["output"]), stage="formal")
    slot = RunSlot(**job["slot"])
    owner_dir = output / "_owners" / slot.run_id
    plan = read_json(output / "matrix.json")
    metadata = plan["metadata"]
    dispatch = read_json(output / DISPATCHES).get(slot.run_id)
    if (path != owner_dir / "job.json" or job["slot"] not in plan["runs"] or dispatch != job["dispatch"]
            or job["metadata_sha256"] != digest(metadata) or not metadata.get("execution_freeze_sha256")):
        raise ValueError("Slot ownership, dispatch, or scientific configuration changed")
    config_path = _local(cli, Path(job["config_path"]))
    config = config_file(config_path)
    if config != metadata["configuration"] or file_hash(config_path) != job["config_sha256"]:
        raise ValueError("Slot configuration differs from the execution freeze")
    with exclusive_directory(owner_dir / "lease"):
        if RunEvidence(output / slot.run_id).manifest.exists():
            raise ValueError("The coordinator already owns evidence for this slot")
        specs = [spec for spec in cli.models(config) if spec.model_id in metadata["model_settings"]]
        if effective_rates(config, specs) != metadata["effective_rates"] or checked_provider_routes(config, specs) != metadata["provider_routes"]:
            raise ValueError("Vertex route or dated rate card changed after formal planning")
        model = next(spec for spec in specs if spec.model_id == slot.model_id)
        coverage, _, budget = cli.formal_settings(config)
        staging = owner_dir / "staging"
        staging.mkdir(exist_ok=True)
        identity = metadata["worker_identity"]
        worker = DockerWorker(image=identity["image_id"], **cli.FORMAL_COMPUTE_CEILING, strict_compliance=True,
                              slot_owner=_owner_id(output, slot), staging_root=staging)
        worker.identity = identity
        binding = create_binding(compute=ComputeLimits.from_worker(worker), native_lease=owner_dir / "native",
                                 affinity_mask=dispatch["resources"]["affinity_mask"], staging_root=staging)
        gate = ProjectRequestGate(cli.OUTPUT_ROOT / ".project-api", config["vertex_route"]["project_sha256"])
        provider = GeminiProvider(model, enabled=True, infrastructure_retries=cli.formal_infrastructure_retries(config),
                                  request_gate=gate)
        retriever = check_papers(config, config_path.parent) if slot.condition.startswith("B") else None
        record_run(slot=slot, output=output, dataset=Dataset(cli.DATA), coverage=coverage, budget=budget,
                   provider=provider, binding=binding, retriever=retriever, worker=worker, metadata=metadata,
                   budget_rates=metadata["effective_rates"][slot.model_id], parallel_dispatch=dispatch)
    return 0


def command(args, cli):
    if args.command == "parallel-drain":
        output = _output(cli, args.out, stage="formal")
        request_drain(output)
        cli.show({"output": str(output), "drain_requested": True})
        return 0
    return {"parallel-plan": _plan, "parallel-capacity": _capacity,
            "parallel-formal": _formal, "parallel-slot": _slot}[args.command](args, cli)
