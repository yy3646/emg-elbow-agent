"""Verify the frozen handoff, use the common evaluator, and form matched contrasts."""
import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "EMG_Course_Toolkit" / "EMG_Course_Toolkit"))
from emg_tools.evaluation import score  # noqa: E402

METRICS = ("mae_deg", "r2", "direction_agreement")
RESOURCES = ("estimated_gross_usd", "run_seconds", "actual_out_of_pocket_usd", "local_gpu_hours")
CONDITIONS = ("A1", "A2", "A3", "B1", "B2", "B3")
KEYS = ["run_id", "model_id", "condition", "repetition", "seed"]
SPEC = REPO / "docs" / "task-6-metric-specification.md"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frozen_input_identity(path, expected):
    """Allow only transport newline changes that reproduce the exact frozen bytes."""
    raw = Path(path).read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    lf = raw.replace(b"\r\n", b"\n")
    for name, content in (("original", raw), ("LF", lf), ("CRLF", lf.replace(b"\n", b"\r\n"))):
        if hashlib.sha256(content).hexdigest() == expected:
            return {"local_sha256": actual, "frozen_sha256": expected, "matched_representation": name}
    raise ValueError(f"Evaluator EMG input differs from the frozen recording: {Path(path).name}")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def now():
    return datetime.now(ZoneInfo("America/New_York")).isoformat()


def preselection(grid):
    row = grid.set_index("recording_id").loc["1_flex_test_0"]
    start = 511 + (int(row.n_samples) - 511 - 2000) // 2
    if (start, start + 1999) != (28250, 30249):
        raise ValueError("Public grid differs from the OpenSim interval frozen in the specification")
    return {"recording_id": "1_flex_test_0", "first_sample_index": start,
            "last_sample_index": start + 1999, "samples": 2000,
            "selection_basis": "Public grid only; middle 2000 covered samples, first subject at zero load"}


def load_inputs(handoff, data):
    runs = pd.read_csv(handoff / "run-manifest.csv")
    grid = pd.read_csv(handoff / "evidence" / "test-input-grid.csv")
    manifest = pd.read_csv(data / "manifest.csv")
    expected = {f"model-{m}-rep-{r}-{c}" for m in (1, 2) for r in (1, 2, 3) for c in CONDITIONS}
    if len(runs) != 36 or set(runs.run_id) != expected or runs.order.duplicated().any():
        raise ValueError("Expected the complete unique 36-slot frozen matrix")
    if set(runs.order) != set(range(1, 37)):
        raise ValueError("Frozen matrix ranks must cover 1 through 36")
    for row in runs.itertuples():
        parts = row.run_id.split("-")
        if row.condition != parts[-1] or row.repetition != int(parts[3]):
            raise ValueError("Run identifiers disagree with condition or repetition")
        if row.seed != (4205, 7319, 10837)[row.repetition - 1]:
            raise ValueError("Repetition does not use its frozen seed")
        if row.model_id != {"1": "gemini-3.5-flash", "2": "gemini-3.8-flash"}[parts[1]]:
            raise ValueError("Model identity differs from the approved matrix")
    if grid.recording_id.duplicated().any() or len(grid) != 30:
        raise ValueError("Expected 30 unique public test recordings")
    if not ((grid.first_sample_index == 511).all()
            and (grid.last_sample_index == grid.n_samples - 1).all()
            and (grid.expected_prediction_rows == grid.n_samples - 511).all()
            and grid.expected_prediction_rows.sum() == 800910):
        raise ValueError("Public metadata differs from the frozen scoring grid")
    test = manifest.loc[manifest.split == "test"].set_index("recording_id", verify_integrity=True)
    public = grid.set_index("recording_id")
    if set(test.index) != set(public.index):
        raise ValueError("Evaluator and public test recording IDs differ")
    input_identities = {}
    for key in public.index:
        for field in ("n_samples", "load_g", "subject_id"):
            if test.loc[key, field] != public.loc[key, field]:
                raise ValueError(f"Evaluator metadata differs for {key}: {field}")
        input_path = (data / test.loc[key, "input_file"]).resolve()
        target_path = (data / test.loc[key, "target_file"]).resolve()
        if not input_path.is_relative_to(data) or not target_path.is_relative_to(data):
            raise ValueError("Dataset paths must remain inside the evaluator dataset")
        input_identities[key] = frozen_input_identity(input_path, public.loc[key, "test_emg_sha256"])
        if not target_path.is_file():
            raise ValueError(f"Missing evaluator reference for {key}")
    test.attrs["input_identities"] = input_identities
    return runs.sort_values("order"), grid, test


def validate_targets(data, test):
    """A reference defect stops the batch; it is not a model failure."""
    hashes = {}
    for key, row in test.iterrows():
        path = data / row.target_file
        y = pd.read_csv(path)
        if (list(y.columns) != ["sample_index", "elbow_angle"]
                or not np.array_equal(y.sample_index, np.arange(row.n_samples))
                or not np.isfinite(y.elbow_angle.to_numpy(dtype=float)).all()):
            raise ValueError(f"Malformed evaluator reference: {key}")
        hashes[key] = sha256(path)
    return hashes


def summarize(frame, group_keys, *, resources=False):
    """Summarize independent agent runs; preserve planned and metric-specific counts."""
    rows = []
    for values, group in frame.groupby(group_keys, sort=True, dropna=False):
        values = values if isinstance(values, tuple) else (values,)
        result = dict(zip(group_keys, values))
        result.update(planned_runs=len(group), completed_runs=int(group.completed.sum()),
                      completion_rate=float(group.completed.mean()))
        for metric in METRICS + (RESOURCES if resources else ()):
            series = pd.to_numeric(group[metric], errors="raise")
            result[metric + "_n_runs"] = int(series.count())
            result[metric + "_mean"] = float(series.mean())
            result[metric + "_sd"] = float(series.std(ddof=1))
        result["fixed_tcn_reference"] = result.get("condition") in ("A1", "B1")
        rows.append(result)
    return pd.DataFrame(rows)


def contrasts(run_scores, load_scores):
    """Comparison minus reference, matched on API/condition, repetition and seed."""
    models = ["gemini-3.5-flash", "gemini-3.8-flash"]
    specifications = []
    for model in models:
        for row in "AB":
            for level in (2, 3):
                specifications.append(("autonomy", model, row + str(level), model, row + "1"))
        for level in (1, 2, 3):
            specifications.append(("retrieval", model, "B" + str(level), model, "A" + str(level)))
    for condition in CONDITIONS:
        specifications.append(("api", models[1], condition, models[0], condition))
    overall = run_scores.copy()
    overall["scope"] = "overall"
    overall["load_g"] = -1
    by_load = load_scores.copy()
    by_load["scope"] = "per_load"
    population = pd.concat([overall, by_load], ignore_index=True)
    pairs = []
    for kind, comp_model, comp_condition, ref_model, ref_condition in specifications:
        comp = population.loc[(population.model_id == comp_model) & (population.condition == comp_condition)]
        ref = population.loc[(population.model_id == ref_model) & (population.condition == ref_condition)]
        paired = comp.merge(ref, on=["scope", "load_g", "repetition", "seed"],
                            suffixes=("_comparison", "_reference"), validate="one_to_one")
        for _, p in paired.iterrows():
            item = {"contrast_type": kind, "comparison_model": comp_model, "comparison_condition": comp_condition,
                    "reference_model": ref_model, "reference_condition": ref_condition,
                    **{k: p[k] for k in ("scope", "load_g", "repetition", "seed")},
                    "comparison_run_id": p.run_id_comparison, "reference_run_id": p.run_id_reference,
                    "complete_pair": bool(p.completed_comparison and p.completed_reference)}
            for metric in METRICS + RESOURCES:
                # Resource comparisons include failed slots when their costs/times are known.
                valid = item["complete_pair"] if metric in METRICS else p.scope == "overall"
                item[metric + "_difference"] = p.get(metric + "_comparison", np.nan) - p.get(metric + "_reference", np.nan) if valid else np.nan
            pairs.append(item)
    keys = ["contrast_type", "comparison_model", "comparison_condition", "reference_model", "reference_condition", "scope", "load_g"]
    pair_columns = keys + ["repetition", "seed", "comparison_run_id", "reference_run_id", "complete_pair"] + [m + "_difference" for m in METRICS + RESOURCES]
    pairs = pd.DataFrame(pairs, columns=pair_columns)
    summaries = []
    for values, group in pairs.groupby(keys, sort=True):
        item = dict(zip(keys, values))
        item.update(planned_pairs=len(group), complete_pairs=int(group.complete_pair.sum()))
        for metric in METRICS + RESOURCES:
            series = group[metric + "_difference"]
            item[metric + "_difference_mean"] = series.mean()
            item[metric + "_difference_sd"] = series.std(ddof=1)
            item[metric + "_n_pairs"] = int(series.count())
        summaries.append(item)
    return pairs, pd.DataFrame(summaries)


def evaluate(handoff, data, out):
    handoff, data, out = (Path(p).resolve() for p in (handoff, data, out))
    if out.is_relative_to(REPO) or out.is_relative_to(handoff) or out.is_relative_to(data):
        raise ValueError("Keep generated results outside source and immutable input directories")
    runs, grid, test = load_inputs(handoff, data)
    example = preselection(grid)
    specification = SPEC.read_text(encoding="utf-8")
    out.mkdir(parents=True, exist_ok=False)
    provenance = {
        "state": "prepared_before_test_target_access", "prepared_at_eastern": now(),
        "specification": specification, "specification_sha256": sha256(SPEC), "opensim_preselection": example,
        "handoff_manifest_sha256": sha256(handoff / "run-manifest.csv"),
        "public_grid_sha256": sha256(handoff / "evidence" / "test-input-grid.csv"),
        "dataset_manifest_sha256": sha256(data / "manifest.csv"),
        "test_input_identities": test.attrs["input_identities"],
        "source_sha256": {str(p.relative_to(REPO)): sha256(p) for p in
                          [*Path(__file__).parent.glob("*.py"),
                           REPO / "EMG_Course_Toolkit/EMG_Course_Toolkit/emg_tools/evaluation.py",
                           REPO / "EMG_Course_Toolkit/EMG_Course_Toolkit/emg_tools/features.py"]},
        "python": platform.python_version(), "packages": {p: importlib.metadata.version(p) for p in
                  ("numpy", "pandas", "scikit-learn", "matplotlib")},
    }
    # Persist the complete metric specification and the example before reading any target file.
    write_json(out / "analysis_metadata.json", provenance)
    provenance["test_target_access_started_at_eastern"] = now()
    provenance["state"] = "scoring"
    write_json(out / "analysis_metadata.json", provenance)
    provenance["target_sha256"] = validate_targets(data, test)
    records, details, loads = [], [], []
    for row in runs.itertuples(index=False):
        entry = row._asdict()
        entry.update(completed=False, scoring_status="not_eligible", scoring_error="")
        entry.update({m: np.nan for m in METRICS})
        entry.update({m + "_n_recordings": 0 for m in METRICS})
        cost = json.loads((handoff / "evidence" / "runs" / row.run_id / "run.json").read_text())["cost"]
        for field in ("actual_out_of_pocket_usd", "local_gpu_hours"):
            entry[field] = cost.get(field) if cost.get(field) is not None else np.nan
        entry["local_gpu_hours_status"] = cost.get("local_gpu_hours_status", "unreported")
        if row.eligibility == "eligible" and row.status == "succeeded":
            try:
                path = (handoff / str(row.predictions_file)).resolve()
                if not path.is_relative_to(handoff) or sha256(path) != row.predictions_sha256:
                    raise ValueError("Prediction file differs from the validation-locked export")
                predictions = pd.read_csv(path)
                if list(predictions.columns) != ["recording_id", "sample_index", "predicted_angle"] or row.angle_unit != "degrees":
                    raise ValueError("Unexpected prediction schema or angle unit")
                detail, by_load, overall = score(data, "test", predictions)
                entry.update(overall.iloc[0].to_dict())
                entry.update({m + "_n_recordings": int(detail[m].count()) for m in METRICS})
                entry.update(completed=True, scoring_status="scored")
                for key in KEYS:
                    detail[key] = getattr(row, key)
                    by_load[key] = getattr(row, key)
                for m in METRICS:
                    by_load[m + "_n_recordings"] = by_load.load_g.map(detail.groupby("load_g")[m].count())
                details.append(detail)
                loads.append(by_load)
            except (ValueError, OSError, KeyError) as error:
                entry.update(scoring_status="failed", scoring_error=str(error))
        records.append(entry)
        print(f"{len(records):02d}/36 {row.run_id}: {entry['scoring_status']}", flush=True)
    run_scores = pd.DataFrame(records)
    detail_scores = pd.concat(details, ignore_index=True) if details else pd.DataFrame(columns=KEYS + ["load_g", *METRICS])
    load_scores = pd.concat(loads, ignore_index=True) if loads else pd.DataFrame(columns=KEYS + ["load_g", *METRICS])
    # Every planned run appears at each load even if it has no valid predictions.
    planned_loads = pd.MultiIndex.from_product([run_scores.run_id, sorted(grid.load_g.unique())], names=["run_id", "load_g"]).to_frame(index=False)
    planned_loads = planned_loads.merge(run_scores[KEYS + ["completed"]], on="run_id", validate="many_to_one")
    load_scores = planned_loads.merge(load_scores.drop(columns=KEYS[1:]), on=["run_id", "load_g"], how="left", validate="one_to_one")
    summary = summarize(run_scores, ["model_id", "condition"], resources=True)
    load_summary = summarize(load_scores, ["model_id", "condition", "load_g"])
    paired, contrast_summary = contrasts(run_scores, load_scores)
    tables = {"run_scores": run_scores, "per_recording_scores": detail_scores, "per_load_scores": load_scores,
              "condition_summary": summary, "per_load_summary": load_summary,
              "paired_differences": paired, "contrast_summary": contrast_summary}
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False, na_rep="NA", float_format="%.12g")
    provenance.update(state="scored", finished_at_eastern=now(), planned=len(runs),
                      expected_eligible=int(((runs.eligibility == "eligible") & (runs.status == "succeeded")).sum()),
                      completed=int(run_scores.completed.sum()))
    spending = json.loads((handoff / "evidence" / "runtime-token-spending.json").read_text())
    provenance["batch_accounting"] = {key: spending.get(key) for key in
        ("fresh_estimated_gross_usd", "historical_estimated_gross_usd", "total_estimated_gross_usd",
         "batch_wall_seconds_from_first_admission", "run_seconds_sum", "concurrency")}
    from .report import write_report
    write_report(out, tables, provenance)
    provenance["state"] = "complete"
    write_json(out / "analysis_metadata.json", provenance)
    return provenance
