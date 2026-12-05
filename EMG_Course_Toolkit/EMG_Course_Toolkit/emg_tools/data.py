"""Read prepared recordings. The prediction loader never opens test targets."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Recording:
    name: str
    load_g: int
    x: np.ndarray
    y: np.ndarray | None


def read_split(root, split, *, include_targets=None):
    """Read EMG and, by default, the labels available for this development split."""
    if split not in {"train", "validation", "test"}:
        raise ValueError("Unknown split")
    if include_targets is None:
        include_targets = split != "test"
    if split == "test" and include_targets:
        raise ValueError("Test references are read only by the evaluator")
    root = Path(root)
    manifest = pd.read_csv(root / "manifest.csv")
    rows = manifest.loc[manifest.split == split]
    if rows.empty or rows.recording_id.duplicated().any():
        raise ValueError(f"Missing or duplicate recordings in {split}")
    recordings = []
    for row in rows.itertuples():
        cols = ["sample_index", "biceps_emg_raw"]
        if include_targets:
            cols.append("elbow_angle")
        frame = pd.read_csv(root / row.input_file, usecols=cols)
        if len(frame) != row.n_samples or not np.array_equal(frame.sample_index, np.arange(len(frame))):
            raise ValueError(f"Invalid sample indices or length in {row.recording_id}")
        if not np.isfinite(frame[cols].to_numpy()).all():
            raise ValueError(f"Nonfinite samples in {row.recording_id}")
        x = frame.biceps_emg_raw.to_numpy(dtype=np.float32)
        y = frame.elbow_angle.to_numpy(dtype=np.float32) if include_targets else None
        recordings.append(Recording(row.recording_id, int(row.load_g), x, y))
    return recordings


def inspect_recordings(records):
    return pd.DataFrame([dict(recording_id=r.name, load_g=r.load_g, samples=len(r.x),
                              emg_min=float(r.x.min()), emg_max=float(r.x.max()),
                              emg_std=float(r.x.std()), has_target=r.y is not None)
                         for r in records])
