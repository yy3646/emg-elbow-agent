"""Evaluator for a locked prediction file, separate from fitting and inference."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from .features import scored_indices


def score(root, split, predictions):
    """Require every recording and every common timestamp exactly once."""
    if split not in {"validation", "test"}:
        raise ValueError("Scoring requires validation or test")
    root = Path(root)
    manifest = pd.read_csv(root / "manifest.csv")
    rows = manifest.loc[manifest.split == split]
    groups = predictions.groupby("recording_id", dropna=False)
    if rows.empty or set(groups.groups) != set(rows.recording_id):
        raise ValueError("Prediction recording IDs do not match the split")
    results = []
    for r in rows.itertuples():
        p = groups.get_group(r.recording_id).sort_values("sample_index")
        reference = pd.read_csv(root / r.target_file, usecols=["sample_index", "elbow_angle"])
        idx = scored_indices(r.n_samples)
        if not np.array_equal(reference.sample_index, np.arange(r.n_samples)):
            raise ValueError(f"Invalid reference indices for {r.recording_id}")
        if not np.array_equal(p.sample_index, idx):
            raise ValueError(f"Missing, extra or duplicate timestamps for {r.recording_id}")
        y = reference.elbow_angle.to_numpy()[idx]
        pred = p.predicted_angle.to_numpy(dtype=float)
        if not np.isfinite(pred).all() or not np.isfinite(y).all():
            raise ValueError("Nonfinite targets or predictions")
        delta = np.diff(y)
        direction = float(np.mean(np.sign(delta) == np.sign(np.diff(pred)))) if len(delta) else np.nan
        r2 = r2_score(y, pred) if len(y) > 1 and np.ptp(y) > 0 else np.nan
        results.append(dict(recording_id=r.recording_id, load_g=r.load_g, n_scored=len(idx),
                            mae_deg=np.abs(y - pred).mean(), r2=r2, direction_agreement=direction))
    detail = pd.DataFrame(results)
    metrics = ["mae_deg", "r2", "direction_agreement"]
    by_load = detail.groupby("load_g")[metrics].mean().reset_index()
    return detail, by_load, detail[metrics].mean().to_frame().T
