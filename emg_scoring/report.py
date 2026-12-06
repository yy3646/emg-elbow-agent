"""The checklist's comparison tables and figures, packaged as a local results page."""
import html
import math
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "emg-task6-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from .analysis import CONDITIONS, METRICS, now, sha256

COLORS = {"A": "#276999", "B": "#c26319"}
LABELS = {"mae_deg": "MAE (degrees; lower is better)", "r2": "R² (higher is better)",
          "direction_agreement": "Direction agreement (higher is better)"}


def model_name(model):
    return "Gemini " + model.split("-")[1] + " Flash"


def number(value, digits=2):
    return f"{value:.{digits}f}" if math.isfinite(value) else "NA"


def mean_sd(row, metric, *, difference=False):
    prefix = metric + ("_difference" if difference else "")
    mean, sd = row[prefix + "_mean"], row[prefix + "_sd"]
    scale = 100 if metric == "direction_agreement" else 1
    digits = 4 if "usd" in metric else 3 if metric == "r2" else 2
    return number(mean * scale, digits) + " ± " + number(sd * scale, digits)


def comparison_table(summary, *, per_load=False):
    rows = []
    for _, row in summary.iterrows():
        item = {"API": model_name(row.model_id), "Condition": row.condition + (" (TCN reference)" if row.fixed_tcn_reference else "")}
        if per_load:
            item["Load (g)"] = int(row.load_g)
        item.update({"Completed": f"{row.completed_runs}/{row.planned_runs}",
                     "MAE (°)": mean_sd(row, "mae_deg"), "R²": mean_sd(row, "r2"),
                     "Direction (%)": mean_sd(row, "direction_agreement"),
                     "Runs: MAE / R² / direction": " / ".join(str(int(row[m + "_n_runs"])) for m in METRICS)})
        if not per_load:
            item["Gross USD / run"] = mean_sd(row, "estimated_gross_usd")
            item["Minutes / run"] = number(row.run_seconds_mean / 60) + " ± " + number(row.run_seconds_sd / 60)
            item["Runs: cost / time"] = f"{row.estimated_gross_usd_n_runs} / {row.run_seconds_n_runs}"
        rows.append(item)
    return pd.DataFrame(rows).to_html(index=False, border=0, classes="comparison", escape=True)


def contrast_table(summary):
    rows = []
    for _, row in summary.loc[summary.scope == "overall"].iterrows():
        if row.contrast_type == "api":
            comparison = f"3.8 − 3.5 Flash, {row.comparison_condition}"
        else:
            comparison = f"{model_name(row.comparison_model)}: {row.comparison_condition} − {row.reference_condition}"
        rows.append({"Comparison minus reference": comparison, "Type": row.contrast_type,
                     "Pairs": f"{row.complete_pairs}/{row.planned_pairs}",
                     "Δ MAE (°)": mean_sd(row, "mae_deg", difference=True),
                     "Δ R²": mean_sd(row, "r2", difference=True),
                     "Δ direction (percentage points)": mean_sd(row, "direction_agreement", difference=True),
                     "Pairs: MAE / R² / direction": " / ".join(str(int(row[m + "_n_pairs"])) for m in METRICS)})
    return pd.DataFrame(rows).to_html(index=False, border=0, classes="comparison", escape=True)


def findings(tables):
    """Describe the complete predeclared comparisons without selecting new analyses."""
    summary = tables["condition_summary"]
    best = summary.sort_values("mae_deg_mean").iloc[0]
    reference = summary.loc[(summary.model_id == best.model_id) & (summary.condition == best.condition[0] + "1")].iloc[0]
    run_scores = tables["run_scores"]
    values = run_scores.loc[(run_scores.model_id == best.model_id) & (run_scores.condition == best.condition)].sort_values("repetition").mae_deg
    effects = tables["contrast_summary"].loc[lambda x: x.scope == "overall"]
    retrieval = effects.loc[effects.contrast_type == "retrieval", "mae_deg_difference_mean"]
    api = effects.loc[effects.contrast_type == "api", "mae_deg_difference_mean"]
    fixed = run_scores.loc[run_scores.condition.isin(("A1", "B1"))]
    identical = fixed.groupby("seed").predictions_sha256.nunique().eq(1).all()
    fixed_note = ("Within each seed, the A1/B1 prediction exports are byte-identical across both APIs. "
                  "Their fixed-TCN quality scores therefore coincide, although API cost and elapsed time differ.") if identical else ""
    cheaper = summary.pivot(index="condition", columns="model_id", values="estimated_gross_usd_mean")
    cost_wins = int((cheaper["gemini-3.8-flash"] < cheaper["gemini-3.5-flash"]).sum())
    return f'''<h2>Findings</h2>
<p>The lowest mean MAE is <strong>{model_name(best.model_id)} {best.condition}: {mean_sd(best, 'mae_deg')}°</strong>,
compared with {mean_sd(reference, 'mae_deg')}° for its {reference.condition} fixed-TCN reference.
Its individual repetition MAEs are {', '.join(number(v) + '°' for v in values)}.
The large spread and three-run sample limit support a descriptive advantage rather than a claim of consistent superiority.
The fixed-TCN reference's mean R² is {number(reference.r2_mean, 3)}, indicating little average squared-error reduction
relative to each recording's mean-angle predictor.</p>
<p>Retrieval's mean MAE effect is mixed: it is lower in {int((retrieval < 0).sum())} of six API/autonomy comparisons,
higher in {int((retrieval > 0).sum())}, and unchanged in {int((retrieval == 0).sum())}. {fixed_note}</p>
<p>Gemini 3.8 Flash has lower mean MAE in {int((api < 0).sum())} of six matched conditions,
equal MAE in {int((api == 0).sum())}, and higher MAE in {int((api > 0).sum())}.
Its mean estimated gross API cost is lower in {cost_wins} of six conditions.
The lowest-MAE cell averages ${best.estimated_gross_usd_mean:.4f} and {best.run_seconds_mean / 60:.2f} minutes per run;
its fixed-TCN reference averages ${reference.estimated_gross_usd_mean:.4f} and {reference.run_seconds_mean / 60:.2f} minutes.</p>'''


def style_axis(ax, metric):
    ax.set_xticks(range(6), CONDITIONS)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if metric == "direction_agreement":
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    if metric == "r2":
        ax.axhline(0, color="#8a8a8a", linewidth=.8, linestyle="--")


def quality_figures(out, tables):
    models = sorted(tables["run_scores"].model_id.unique())
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "figure.dpi": 160})
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharey="row", layout="constrained")
    for col, model in enumerate(models):
        data = tables["run_scores"].loc[lambda x: x.model_id == model]
        for row, metric in enumerate(METRICS):
            ax = axes[row, col]
            for x, condition in enumerate(CONDITIONS):
                values = data.loc[data.condition == condition].sort_values("repetition")[metric]
                ax.scatter(x + np.linspace(-.07, .07, len(values)), values, color=COLORS[condition[0]], s=25, alpha=.75)
                if values.count():
                    ax.errorbar(x, values.mean(), yerr=values.std(ddof=1) if values.count() > 1 else None,
                                fmt="D", color="#222222", markersize=5, capsize=4)
            style_axis(ax, metric)
            if row == 0:
                ax.set_title(model_name(model))
            if col == 0:
                ax.set_ylabel(LABELS[metric])
    fig.suptitle("Held-out prediction quality\nDots: individual runs; diamonds and bars: mean ± sample SD (3 planned runs per cell)", fontsize=14)
    fig.savefig(out / "overall_quality.png")
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharey="row", layout="constrained")
    load_colors = ["#276999", "#c26319", "#35816c"]
    for col, model in enumerate(models):
        data = tables["per_load_summary"].loc[lambda x: x.model_id == model]
        for row, metric in enumerate(METRICS):
            ax = axes[row, col]
            for offset, load, color in zip((-.19, 0, .19), (0, 1360, 2270), load_colors):
                points = data.loc[data.load_g == load].set_index("condition").reindex(CONDITIONS)
                ax.errorbar(np.arange(6) + offset, points[metric + "_mean"], yerr=points[metric + "_sd"],
                            fmt="o", color=color, capsize=3, markersize=4, label=f"{load:,} g")
            style_axis(ax, metric)
            if row == 0:
                ax.set_title(model_name(model))
                ax.legend(fontsize=9)
            if col == 0:
                ax.set_ylabel(LABELS[metric])
    fig.suptitle("Held-out quality by load\nEqual recording weights; mean ± sample SD across agent runs", fontsize=14)
    fig.savefig(out / "per_load_quality.png")
    plt.close(fig)


def resource_figure(out, tables):
    models = sorted(tables["run_scores"].model_id.unique())
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharey="row", layout="constrained")
    for col, model in enumerate(models):
        data = tables["run_scores"].loc[lambda x: x.model_id == model]
        for row, metric, scale, label in ((0, "estimated_gross_usd", 1, "Estimated gross USD / run"),
                                          (1, "run_seconds", 1 / 60, "Wall-clock minutes / run")):
            ax = axes[row, col]
            for x, condition in enumerate(CONDITIONS):
                values = data.loc[data.condition == condition].sort_values("repetition")[metric] * scale
                ax.scatter(x + np.linspace(-.07, .07, len(values)), values, color=COLORS[condition[0]], s=25, alpha=.75)
                if values.count():
                    ax.errorbar(x, values.mean(), yerr=values.std(ddof=1) if values.count() > 1 else None,
                                fmt="D", color="#222222", markersize=5, capsize=4)
            style_axis(ax, metric)
            ax.set_ylim(bottom=0)
            if col == 0:
                ax.set_ylabel(label)
        ax = axes[2, col]
        summary = tables["condition_summary"].loc[lambda x: x.model_id == model].set_index("condition").reindex(CONDITIONS)
        ax.bar(range(6), summary.completion_rate, color=[COLORS[c[0]] for c in CONDITIONS], width=.6)
        for x, (_, item) in enumerate(summary.iterrows()):
            ax.text(x, item.completion_rate + .025, f"{item.completed_runs}/{item.planned_runs}", ha="center")
        style_axis(ax, "completion_rate")
        ax.set_ylim(0, 1.15)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        if col == 0:
            ax.set_ylabel("Eligible full-export completion")
        axes[0, col].set_title(model_name(model))
    fig.suptitle("Cost, runtime, and completion\nResource summaries retain every planned slot; dots: runs; diamonds and bars: mean ± sample SD", fontsize=14)
    fig.savefig(out / "resources_completion.png")
    plt.close(fig)


def write_report(out, tables, provenance):
    plots = out / "plots"
    plots.mkdir(exist_ok=True)
    provenance["report_source_sha256"] = sha256(Path(__file__))
    provenance["report_generated_at_eastern"] = now()
    quality_figures(plots, tables)
    resource_figure(plots, tables)
    account = provenance["batch_accounting"]
    fresh = account["fresh_estimated_gross_usd"]
    history = account["historical_estimated_gross_usd"]
    combined = account["total_estimated_gross_usd"]
    batch_hours = account["batch_wall_seconds_from_first_admission"] / 3600
    slot_hours = account["run_seconds_sum"] / 3600
    extras = []
    for metric, label in (("actual_out_of_pocket_usd", "Actual out-of-pocket USD"), ("local_gpu_hours", "Local GPU hours (configured estimate)")):
        values = tables["run_scores"][metric]
        extras.append(f"{label}: {number(values.sum(), 6) if values.count() == len(values) else 'unreported or incomplete'} ({values.count()}/36 runs recorded).")
    links = " · ".join(f'<a href="{name}.csv">{html.escape(name.replace("_", " "))}</a>' for name in tables)
    errors = tables["run_scores"].loc[lambda x: ~x.completed, ["run_id", "status", "eligibility", "scoring_status", "scoring_error"]]
    failures = "<p>Every planned slot produced an eligible, valid full export.</p>" if errors.empty else errors.to_html(index=False, border=0)
    text = f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>EMG Task 6 results</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;color:#202b36;max-width:1320px;margin:36px auto;padding:0 24px}}
h1,h2,h3{{line-height:1.2}}h2{{margin-top:40px}}a{{color:#175d8d}}img{{width:100%;height:auto}}
.table{{overflow-x:auto}}table{{border-collapse:collapse;font-size:13px;width:100%}}th,td{{padding:9px 11px;border-bottom:1px solid #dce2e7;text-align:right;white-space:nowrap}}th{{background:#eef2f5}}td:first-child,th:first-child{{text-align:left}}tr:nth-child(even){{background:#f8fafb}}pre{{white-space:pre-wrap;font-size:13px}}.note{{color:#53616d}}
</style>
<h1>EMG elbow-angle estimation: Task 6</h1>
<p><strong>{provenance['completed']} of {provenance['planned']} planned runs scored.</strong>
Two APIs × six conditions × three independent runs, evaluated on the same 30 test recordings.
MAE is primary. All comparisons are descriptive for these models, settings, and this dataset.</p>
<p>A: retrieval disabled. B: frozen literature retrieval enabled. 1: fixed TCN; 2: registered tool selection;
3: open coding permitted. A1 and B1 are the fixed-TCN references within their respective rows.
Open coding being available does not imply that a run selected generated code.</p>
{findings(tables)}
<h2>Overall comparison</h2>
<p>Mean ± sample SD across agent runs. First compute each recording's metric, then give recordings equal weight.
Direction is displayed as a percentage. Lower MAE, cost, and time are better; higher R² and direction agreement are better.</p>
<div class="table">{comparison_table(tables['condition_summary'])}</div>
<img src="plots/overall_quality.png" alt="Overall MAE, R squared, and direction agreement for both APIs and all conditions">
<h2>Comparison by load</h2>
<div class="table">{comparison_table(tables['per_load_summary'], per_load=True)}</div>
<img src="plots/per_load_quality.png" alt="Prediction quality at zero, 1360, and 2270 grams">
<h2>Matched comparisons</h2>
<p>Every difference is comparison minus reference, paired on repetition and seed.
Negative Δ MAE favors the comparison; positive Δ R² and Δ direction favor it.
SD describes variation between the three paired differences. Per-load contrasts and resource differences are in the downloadable CSV tables.</p>
<div class="table">{contrast_table(tables['contrast_summary'])}</div>
<h2>Completion, cost, and elapsed time</h2>
{failures}
<p>Estimated gross cost before credits: <strong>${fresh:.7f}</strong> for the fresh formal batch;
${history:.7f} for historical aborted batches; ${combined:.7f} combined.
These are frozen-rate estimates reconciled from receipts, not a cloud billing statement.</p>
<p>Fresh batch wall time from first admission: {batch_hours:.4f} hours at concurrency {account['concurrency']}.
Summed slot time: {slot_hours:.4f} hours. Per-run elapsed times include provider, retrieval, training,
validation, retry, and prediction work.</p>
<p>{html.escape(' '.join(extras))} Shared setup and OpenSim rendering durations are unreported here.
Pilot sessions are excluded from these formal summaries.</p>
<img src="plots/resources_completion.png" alt="Per-run gross cost, elapsed time, and completion by condition and API">
<h2>Interpretation limits and evaluation rules</h2>
<p>There are three agent repetitions per cell. The 30 recordings are repeated evaluation cases, not additional
independent agent repetitions. Exact one-sample direction agreement can be affected by small fluctuations and
flat stretches; use it alongside MAE and R². Preserve negative R². Undefined constant-reference R² values are
NA and excluded consistently for every method, with contributing counts retained in the detailed tables.</p>
<p>The reference is the existing fixed TCN under agent-selected history, as agreed for Task 6.
There is no separately trained historical hand-designed model in this analysis. The official test split
contains additional recordings from the same participants; these scores do not establish generalization to entirely unseen people.</p>
<p>Before target access, the OpenSim interval was fixed to <strong>1_flex_test_0, samples 28250–30249</strong>,
using only public recording metadata. Task 7 should use this interval consistently.</p>
<h2>Tables and provenance</h2><p>{links}</p>
<p><a href="analysis_metadata.json">Analysis metadata and input/source hashes</a>.
CSV direction values are fractions and runtime values are seconds; NA denotes unavailable values.</p>
<details><summary>Frozen metric specification</summary><pre>{html.escape(provenance['specification'])}</pre></details>
</html>'''
    (out / "results.html").write_text(text, encoding="utf-8")
