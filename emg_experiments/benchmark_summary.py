"""Summarize completed isolated benchmark trials without rerunning workloads."""

import argparse
import json
from pathlib import Path

from .evidence import read_json, write_json

DEVELOPMENT = Path(__file__).resolve().parents[1] / "experiment-runs" / "development"
PROCESS_FIELDS = ("private_working_set_mib", "private_commit_mib", "cpu_pct_of_one_core")
PROCESS_PEAK_FIELDS = ("peak_working_set_mib", "peak_private_commit_mib")
HOST_FIELDS = ("physical_available_mib", "physical_used_mib", "commit_available_mib", "commit_total_mib",
               "wsl_vm_private_working_set_mib", "wsl_vm_private_commit_mib")
RATE_FIELDS = ("cpu_pct", "processor_queue_length", "page_reads_per_s", "page_writes_per_s", "pages_in_per_s",
               "pages_out_per_s", "paging_file_used_pct")


def _events(directory):
    path = directory / "events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []


def _extrema(rows, fields, *, baseline=False):
    result = {}
    for field in fields:
        values = [row[field] for row in rows if row.get(field) is not None]
        bounds = {"min": min(values), "peak": max(values)} if values else {}
        if baseline and rows and rows[0].get(field) is not None:
            bounds.update(baseline=rows[0][field], peak_minus_baseline=round(max(values) - rows[0][field], 2))
        if bounds:
            result[field] = bounds
    return result


def _interval_rates(samples):
    result = _extrema(samples, RATE_FIELDS)
    pairs = list(zip(samples, samples[1:]))
    for key, bounds in result.items():
        durations = [(after["monotonic_s"] - before["monotonic_s"], after[key])
                     for before, after in pairs if after.get(key) is not None]
        seconds = sum(elapsed for elapsed, _ in durations)
        if seconds > 0:
            bounds["time_weighted_mean"] = round(sum(elapsed * reading for elapsed, reading in durations) / seconds, 3)
    return result


def _controller_milestones(events):
    return {event["event"]: next(sample for sample in event["processes"] if "controller" in sample["roles"])
            for event in events if any("controller" in sample["roles"] for sample in event.get("processes", []))}


def _sampled_roles(samples, events_by_slot):
    controller_pids = {}
    for slot, events in events_by_slot.items():
        started = events.get("controller_started")
        if started:
            controller_pids[started["pid"]] = slot
    role_samples = {}
    for sample in samples:
        groups = {}
        for process in sample["processes"]:
            roles = process["roles"]
            if "coordinator" in roles:
                key = "coordinator"
            elif native_job := next((role for role in roles if role.endswith("/native")), None):
                key = native_job
            elif process["pid"] in controller_pids:
                key = controller_pids[process["pid"]] + "/controller"
            else:
                key = roles[0].split("/", 1)[0] + "/host_helpers"
            groups.setdefault(key, []).append(process)
        for key, processes in groups.items():
            role_samples.setdefault(key, []).append(processes)
    for slot, events in events_by_slot.items():
        role_samples.setdefault(slot + "/controller", []).extend([process] for process in events.values())
    result = {}
    for role, samples_at_times in role_samples.items():
        if not samples_at_times:
            continue
        totals_by_sample = []
        for processes in samples_at_times:
            totals = {}
            for field in PROCESS_FIELDS:
                values = [process[field] for process in processes if process.get(field) is not None]
                if values:
                    totals[field] = round(sum(values), 2)
            totals_by_sample.append(totals)
        single_process_peaks = _extrema([process for processes in samples_at_times for process in processes], PROCESS_PEAK_FIELDS)
        result[role] = {"observations": len(samples_at_times), "simultaneous_samples": _extrema(totals_by_sample, PROCESS_FIELDS),
                        "single_process_lifetime_peaks_mib": {key: value["peak"] for key, value in single_process_peaks.items()}}
    return result


def _phase_delta(events, first, last):
    if first not in events or last not in events:
        return None
    before, after = events[first], events[last]
    return {key: round(after[key] - before[key], 2) for key in PROCESS_FIELDS[:2]
            if before.get(key) is not None and after.get(key) is not None}


def _slot_summary(result, milestones, roles, slot):
    predictions = result.get("predictions", [])
    row = {key: result[key] for key in ("status", "reason", "family", "wall_s", "fit_s", "modeled_export_rows") if key in result}
    row["inference_s"] = round(sum(item["wall_s"] for item in predictions), 3) if predictions else None
    row["inference_rows"] = sum(item["scored_rows"] for item in predictions)
    row["fit_plus_inference_s"] = round(row["fit_s"] + (row["inference_s"] or 0), 3) if "fit_s" in row else None
    row["dataset_delta_mib"] = _phase_delta(milestones, "controller_started", "dataset_loaded")
    row["binding_delta_mib"] = _phase_delta(milestones, "dataset_loaded", "binding_ready")
    row["export_buffer_delta_mib"] = _phase_delta(milestones, "export_buffer_started", "export_rows_buffered")
    row["role_peaks"] = {name.split("/", 1)[1]: metrics for name, metrics in roles.items() if name.startswith(slot + "/")}
    return row


def summarize_trial(directory):
    trial = read_json(directory / "summary.json")
    events = _events(directory)
    samples = [event for event in events if event["event"] == "sample"]
    milestones = {slot: _controller_milestones(_events(directory / slot)) for slot in trial["slots"]}
    roles = _sampled_roles(samples, milestones)
    slots = {slot: _slot_summary(result, milestones[slot], roles, slot) for slot, result in trial["slots"].items()}
    owner_stats = {}
    for event in events:
        for container in event.get("containers", []):
            owner_stats.setdefault(container["owner"], []).append(container)
    docker = {}
    for slot in slots:
        job = read_json(directory / slot / "job.json")
        readings = owner_stats.get(job["owner"], [])
        if job["family"] == "docker":
            docker[slot] = {"samples": len(readings), **_extrema(readings, ("used_mib", "limit_mib", "cpu_pct"))}
    successful = sum(result["status"] == "succeeded" for result in slots.values())
    wall = trial["wall_s"]
    longest = max((row.get("wall_s", 0) for row in slots.values()), default=0)
    gaps = [after["monotonic_s"] - before["monotonic_s"] for before, after in zip(samples, samples[1:])]
    return {
        "trial": trial["trial"], "cohort": trial["cohort"], "started_at": trial["started_at"], "finished_at": trial["finished_at"],
        "wall_s": round(wall, 3), "wall_beyond_longest_slot_s": round(max(0, wall - longest), 3),
        "successful_slots_per_hour": round(3600 * successful / wall, 2), "successful_slots": successful,
        "safety_stop": trial["safety_stop"], "cleanup_failures": trial["cleanup_failures"],
        "host_samples": len(samples), "largest_host_sample_gap_s": round(max(gaps), 3) if gaps else None,
        "host_memory_mib": _extrema(samples, HOST_FIELDS, baseline=True), "host_rates": _interval_rates(samples),
        "coordinator": roles.get("coordinator"), "slots": slots, "docker_cache_adjusted": docker,
        "docker_measurement_errors": sum(event["event"] == "docker_sample_unavailable" for event in events),
        "docker_guest_mib": trial["docker_guest_mib"], "docker_guest_vcpus": trial["docker_guest_vcpus"],
        "background_container_count": len(trial["docker_background"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = args.trials.resolve()
    destination = (args.out or root / "benchmark-summary.json").resolve()
    if root == DEVELOPMENT or not root.is_relative_to(DEVELOPMENT) or not destination.is_relative_to(root):
        parser.error("Use a benchmark trial parent inside isolated experiment-runs/development")
    if destination.parent != root or destination.name in {"summary.json", "trial.json"}:
        parser.error("Write a separate summary directly in the trial parent")
    completed = sorted(path for path in root.iterdir()
                       if path.is_dir() and path.resolve() == path and (path / "summary.json").is_file())
    report = {"completed_trials": {path.name: summarize_trial(path) for path in completed}}
    write_json(destination, report)
    print(f"Summarized {len(completed)} completed trials in {destination}")


if __name__ == "__main__":
    main()
