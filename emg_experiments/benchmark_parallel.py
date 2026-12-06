"""Measure one isolated offline cohort with held-in data and synthetic inference."""

import argparse
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

from .adapters import FitRequest
from .benchmark_compute import LIMITS, OVERHEAD, ROOT, SEED, measure_prediction, test_shape
from .data import FIRST_SCORE, Coverage, Dataset, Recording, check_keys, file_hash, prediction_rows
from .evidence import RunEvidence, digest, exclusive_directory, now, read_json, write_json
from .parallel_resources import host_memory, launch_slot_process, native_cores, recover_slot_process
from .task1 import create_binding
from .worker import DockerWorker, docker_query

DEVELOPMENT = ROOT / "experiment-runs" / "development"
PHYSICAL_GUARD_MIB = 4096
COMMIT_GUARD_MIB = 6144


def _development(path):
    path = path.resolve()
    if path == DEVELOPMENT or not path.is_relative_to(DEVELOPMENT):
        raise ValueError("Use a separate path inside the isolated experiment-runs/development tree")
    return path


def _backend(owner_dir, worker_identity, owner):
    return DockerWorker(image=worker_identity["image_id"], timeout_seconds=LIMITS.timeout_seconds, cpus=LIMITS.cpus,
                        memory_mb=LIMITS.memory_mb, pids=LIMITS.pids, strict_compliance=True,
                        staging_root=owner_dir / "staging", slot_owner=owner)


def _worker(job_path):
    from .benchmark_telemetry import WindowsSampler

    job_path = _development(job_path)
    directory = job_path.parent
    job = read_json(job_path)
    journal = RunEvidence(directory)
    staging = directory / "staging"
    staging.mkdir()
    started = time.monotonic()
    deadline = started + LIMITS.timeout_seconds
    result = {"family": job["family"], "trial": job["trial"], "generation_calls": 0,
              "synthetic_inference": True, "predictions": []}

    def remaining():
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("The offline slot reached the 60-minute workload ceiling")
        return seconds

    try:
        with WindowsSampler() as sampler:
            def mark(name):
                journal.event(name, sampler.sample({"controller": os.getpid()}))

            mark("controller_started")
            dataset = Dataset(ROOT / "data", splits=("train", "validation"))
            train = tuple(dataset.load_train(record) for record in dataset.recordings("train"))
            validation = tuple(dataset.load_validation(record) for record in dataset.recordings("validation"))
            result["training_samples"] = sum(len(recording.emg) for recording in train)
            result["validation_samples"] = sum(len(recording.emg) for recording in validation)
            mark("dataset_loaded")
            binding = create_binding(compute=LIMITS, native_lease=directory / "native",
                                     affinity_mask=job["affinity_mask"], staging_root=staging)
            mark("binding_ready")
            samples = test_shape(dataset.manifest_path)
            if job["trial"] == "probe":
                binding.compute_preflight()
            if job["family"] == "docker":
                worker = _backend(directory, job["worker_identity"], job["owner"])
                worker.identity = job["worker_identity"]
                source = _development(Path(job["source"])) if job["source"] else None
                if source is not None and file_hash(source) != job["source_sha256"]:
                    raise ValueError("Open-code fixture changed")
                code = source.read_text(encoding="utf-8") if source is not None else OVERHEAD
                result["open_code_sha256"] = job["source_sha256"]
            mark("fit_started")
            fit_started = time.monotonic()
            if job["family"] == "docker":
                artifact = directory / "checkpoint"
                worker.fit(code, train, artifact, seed=SEED, timeout_seconds=remaining())

                def predict(emg):
                    return worker.predict(artifact, emg, start_index=FIRST_SCORE, timeout_seconds=remaining())
            elif job["trial"] == "sample":
                artifact = binding.fit(FitRequest(1, SEED, "fixed", history=512), train, directory / "checkpoint",
                                       remaining(), validation=validation)

                def predict(emg):
                    return binding.predict(artifact, emg, start_index=FIRST_SCORE, max_history=512, timeout_s=remaining())
            else:
                predict = None
            result["fit_s"] = time.monotonic() - fit_started
            mark("fit_finished")
            if predict is not None:
                # Exercise the validation interface without recording any score.
                val_inputs = [validation[len(validation) // 2].emg] if job["trial"] == "sample" else []
                test_lengths = ([samples[0], samples[len(samples) // 2], samples[-1]]
                                if job["trial"] == "sample" else [FIRST_SCORE + 1])
                mark("inference_started")
                for index, length in enumerate(test_lengths):
                    emg = tuple(math.sin(i * 0.023 + index) + 0.37 * math.sin(i * 0.31) for i in range(length))
                    result["predictions"].append({"input": "synthetic", **measure_prediction(predict, emg)})
                for emg in val_inputs:
                    result["predictions"].append({"input": "validation", **measure_prediction(predict, emg)})
                mark("inference_finished")
            if job["trial"] == "probe" and job["family"] == "native":
                # Reproduce the formal controller's full result rows and uniqueness check without a held-out input.
                mark("export_buffer_started")
                records = [Recording(f"synthetic-{index:02}", "test", 0, 0, length, "", "", "")
                           for index, length in enumerate(samples)]
                rows = []
                coverage = Coverage(FIRST_SCORE)
                for record in records:
                    values = [float(index) for index in range(record.n_samples - FIRST_SCORE)]
                    rows.extend(prediction_rows(record, values, coverage))
                mark("export_rows_buffered")
                result["modeled_export_rows"] = check_keys(rows, records, coverage)
                mark("export_grid_checked")
                time.sleep(1)
            mark("controller_finished")
        result["status"] = "succeeded"
    except Exception as error:
        result.update(status="failed", reason=f"{type(error).__name__}: {error}")
    result["wall_s"] = time.monotonic() - started
    write_json(directory / "benchmark.json", result)
    return 0 if result["status"] == "succeeded" else 1


def _coordinator(args):
    from .benchmark_telemetry import WindowsSampler, process_tree, sample_docker

    output = _development(args.out)
    open_count = args.cohort.count("docker")
    width = len(args.cohort)
    if width not in (1, 2, 4) or open_count > 2:
        raise ValueError("Use one, two, or four slots with at most two Docker slots")
    if args.physical_mib < PHYSICAL_GUARD_MIB or args.commit_mib < COMMIT_GUARD_MIB:
        raise ValueError("Offline admission reserves must cover the abort floors")
    source = _development(args.open_code) if args.open_code is not None else None
    if open_count and args.trial == "sample" and source is None:
        raise ValueError("A representative Docker trial requires a reviewed offline source fixture")
    source_hash = file_hash(source) if source is not None else None
    cores = defaultdict(list)
    for core in native_cores():
        cores[core.efficiency_class].append(core.logical_mask & -core.logical_mask)
    similar = max((group for group in cores.values() if len(group) >= width), key=len, default=[])
    if not similar:
        raise RuntimeError("No comparable Windows native CPU allocation for this cohort")
    serial_class = native_cores()[0].efficiency_class
    if len(cores[serial_class]) >= width:
        similar = cores[serial_class]
    from .__main__ import worker_for
    from .config import config_file

    identity = None
    if open_count:
        config_path = ROOT / "configs" / "experiments.formal-v4-reaudit.local.json"
        identity = worker_for(config_file(config_path), formal=True).preflight()
        from .parallel_resources import docker_capacity

        memory, vcpus, _ = docker_capacity(identity["endpoint"])
        if memory < 2048 + 4096 * open_count or vcpus < open_count:
            raise RuntimeError("Docker cannot reserve the unchanged 4 GiB and one CPU per slot")
        # Offline trials tolerate unrelated containers and record them without changing their state.
        background = docker_query(identity["endpoint"], ["ps", "--format", "{{.ID}} {{.Names}}"]).splitlines()
    else:
        memory, vcpus, background = None, None, []
    roots = {}
    children = {}
    halt = None
    start = time.monotonic()
    with exclusive_directory(ROOT / "experiment-runs" / ".parallel-host"), WindowsSampler() as sampler:
        free, commit = host_memory()
        if free < args.physical_mib or commit < args.commit_mib:
            raise RuntimeError(f"Offline admission requires {args.physical_mib} MiB free and {args.commit_mib} MiB commit; "
                               f"observed {free} and {commit} MiB")
        output.mkdir(parents=True, exist_ok=False)
        journal = RunEvidence(output)
        details = {"trial": args.trial, "cohort": args.cohort, "affinity_masks": similar[:width],
                   "physical_admission_mib": args.physical_mib, "commit_admission_mib": args.commit_mib,
                   "docker_guest_mib": memory, "docker_guest_vcpus": vcpus, "docker_background": background,
                   "started_at": now(), "worker_identity": identity, "generation_calls": 0, "limits": LIMITS.identity()}
        write_json(output / "trial.json", details)
        journal.event("sample", sampler.sample({"coordinator": os.getpid()}))
        try:
            for number, (family, affinity) in enumerate(zip(args.cohort, similar[:width], strict=True), 1):
                key = f"slot-{number}-{family}"
                directory = output / key
                directory.mkdir()
                owner = digest([str(output), key])
                roots[key] = directory, family, owner
                path = directory / "job.json"
                write_json(path, {"family": family, "owner": owner, "worker_identity": identity,
                                  "trial": args.trial, "affinity_mask": affinity,
                                  "source": str(source) if source else None, "source_sha256": source_hash})
                children[key] = launch_slot_process(
                    [sys.executable, "-EB", "-m", "emg_experiments.benchmark_parallel", "--worker", str(path)],
                    cwd=ROOT, env=os.environ.copy(), owner_dir=directory,
                )
            next_docker = 0.0
            pressure_samples = 0
            while children:
                process_roles = {"coordinator": os.getpid()}
                for key, child in list(children.items()):
                    if child.poll() is not None:
                        child.close()
                        del children[key]
                    else:
                        process_roles.update(process_tree(child, key))
                native_jobs = {f"{key}/native": roots[key][0] / "native" for key in children}
                sample = sampler.sample(process_roles, jobs=native_jobs)
                journal.event("sample", sample)
                free, commit = host_memory()
                writing_pages = (sample.get("pages_out_per_s") or 0) > 256
                pressure_samples = pressure_samples + 1 if free < 6144 and writing_pages else 0
                if free < PHYSICAL_GUARD_MIB or commit < COMMIT_GUARD_MIB or pressure_samples >= 5:
                    halt = f"Memory pressure stop at {free} MiB available RAM and {commit} MiB commit"
                    break
                if identity is not None and time.monotonic() >= next_docker:
                    owners = {roots[key][2] for key in children if roots[key][1] == "docker"}
                    if owners:
                        try:
                            journal.event("docker_sample", {"containers": sample_docker(identity["endpoint"], owners)})
                        except (RuntimeError, OSError, ValueError) as error:
                            journal.event("docker_sample_unavailable", {"error": str(error)})
                    next_docker = time.monotonic() + 3
                if children:
                    time.sleep(1)
        finally:
            failures = []
            for key, (directory, family, owner) in roots.items():
                try:
                    if key in children:
                        children[key].close()
                    recover_slot_process(directory)
                    if family == "docker":
                        DockerWorker.cleanup_owned(identity["endpoint"], owner)
                except (RuntimeError, OSError, ValueError) as error:
                    failures.append(f"{key}: {error}")
            results = {key: (read_json(directory / "benchmark.json") if (directory / "benchmark.json").exists()
                             else {"status": "interrupted"}) for key, (directory, _, _) in roots.items()}
            wall = time.monotonic() - start
            write_json(output / "summary.json", {**details, "slots": results, "wall_s": wall, "safety_stop": halt,
                                                 "cleanup_failures": failures, "finished_at": now()})
    return 1 if halt or failures or any(row["status"] != "succeeded" for row in results.values()) else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cohort", nargs="+", choices=("native", "docker"))
    parser.add_argument("--trial", choices=("probe", "sample"), default="probe")
    parser.add_argument("--open-code", type=Path)
    parser.add_argument("--physical-mib", type=int)
    parser.add_argument("--commit-mib", type=int)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        return _worker(args.worker)
    if any(value is None for value in (args.out, args.cohort, args.physical_mib, args.commit_mib)):
        parser.error("Specify output, cohort, and measured physical and commit admission floors")
    return _coordinator(args)


if __name__ == "__main__":
    raise SystemExit(main())
