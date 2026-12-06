"""Trusted recording loading, validation, and export. Never open test targets."""

import csv
import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from statistics import fmean
from typing import Iterable, Sequence

MANIFEST_FIELDS = (
    "recording_id", "split", "subject_id", "load_g", "n_samples",
    "source_file", "input_file", "target_file",
)
PREDICTION_FIELDS = ("recording_id", "sample_index", "predicted_angle")
FIRST_SCORE = 511
LOADS = (0, 1360, 2270)
SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class Recording:
    recording_id: str
    split: str
    subject_id: int
    load_g: int
    n_samples: int
    source_file: str
    input_file: str
    target_file: str


@dataclass(frozen=True)
class TrainingRecording:
    emg: tuple[float, ...]
    angles: tuple[float, ...]


@dataclass(frozen=True)
class Coverage:
    start_index: int
    max_history: int = 512

    def __post_init__(self):
        if (type(self.start_index) is not int or type(self.max_history) is not int
                or self.max_history != 512 or self.start_index not in (0, FIRST_SCORE)):
            raise ValueError("Freeze either common index 511 or an agreed full-length causal warm-up policy")


def _official_grid() -> set[tuple[str, int, int, str]]:
    return {
        (split, subject, load, f"{subject}_flex_{source}_{load}")
        for split, subjects, source in (
            ("train", range(1, 9), "train"),
            ("validation", range(9, 11), "train"),
            ("test", range(1, 11), "test"),
        )
        for subject in subjects for load in LOADS
    }


class Dataset:
    def __init__(self, root: Path, *, official: bool = True, splits: tuple[str, ...] = SPLITS):
        if not splits or any(split not in SPLITS for split in splits):
            raise ValueError("Dataset requires an allowlist of splits")
        self.splits = frozenset(splits)
        self.root = root.resolve(strict=True)
        self.official = official
        self.manifest_path = self.root / "manifest.csv"
        records = {}
        with self.manifest_path.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            if tuple(reader.fieldnames or ()) != MANIFEST_FIELDS:
                raise ValueError("Unexpected recording manifest columns")
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("Malformed recording manifest row")
                if row["split"] not in SPLITS:
                    raise ValueError(f"Unknown split {row['split']!r}")
                if row["split"] not in self.splits:
                    continue
                for field in ("subject_id", "load_g", "n_samples"):
                    row[field] = int(row[field])
                record = Recording(**row)
                if (record.load_g not in LOADS or record.n_samples < 1
                        or record.recording_id in records or not record.recording_id):
                    raise ValueError(f"Invalid recording entry {record.recording_id!r}")
                # Resolve only the input path. The private target paths stay in the trusted manifest.
                self._input_path(record)
                if record.split != "test" and record.target_file != record.input_file:
                    raise ValueError("Expected combined train/validation inputs and targets")
                records[record.recording_id] = record
        if official:
            expected = {row for row in _official_grid() if row[0] in self.splits}
            observed = {(r.split, r.subject_id, r.load_g, r.recording_id) for r in records.values()}
            if observed != expected:
                raise ValueError("Manifest does not match the official whole-recording split")
        self._records = records

    def _input_path(self, recording: Recording) -> Path:
        relative = PurePosixPath(recording.input_file)
        directory = "test/inputs" if recording.split == "test" else recording.split
        if (relative.parent.as_posix() != directory or relative.suffix != ".csv"
                or relative.stem != recording.recording_id or "\\" in str(relative) or ":" in str(relative)):
            raise ValueError(f"Input path is outside the allowlist for {recording.recording_id!r}")
        path = (self.root / relative).resolve(strict=True)
        if path != self.root / relative or not path.is_file():
            raise ValueError(f"Input path must be a regular file inside {directory}")
        return path

    def recordings(self, split: str) -> tuple[Recording, ...]:
        if split not in self.splits:
            raise ValueError(f"Split {split!r} is outside this dataset's allowlist")
        return tuple(record for record in self._records.values() if record.split == split)

    def _load(self, recording: Recording, split: str) -> TrainingRecording:
        if recording.split != split or self._records.get(recording.recording_id) != recording:
            raise ValueError(f"Recording is not in this dataset's {split} split")
        emg, angles = [], []
        columns = ["sample_index", "biceps_emg_raw"]
        if split != "test":
            columns.append("elbow_angle")
        with self._input_path(recording).open(newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames != columns:
                raise ValueError(f"Unexpected input columns for {recording.recording_id!r}")
            for index, row in enumerate(reader):
                if None in row or int(row["sample_index"]) != index:
                    raise ValueError(f"Misaligned input row for {recording.recording_id!r}")
                emg.append(finite(row["biceps_emg_raw"]))
                if split != "test":
                    angles.append(finite(row["elbow_angle"]))
        if len(emg) != recording.n_samples:
            raise ValueError(f"Input sample count mismatch for {recording.recording_id!r}")
        return TrainingRecording(tuple(emg), tuple(angles))

    def load_train(self, recording: Recording) -> TrainingRecording:
        return self._load(recording, "train")

    def load_validation(self, recording: Recording) -> TrainingRecording:
        return self._load(recording, "validation")

    def load_test_emg(self, recording: Recording) -> tuple[float, ...]:
        return self._load(recording, "test").emg

    def dev_manifest(self) -> list[dict]:
        return [
            {"recording_id": item.recording_id, "split": item.split, "n_samples": item.n_samples,
             "load_g": item.load_g, "subject_id": item.subject_id}
            for split in ("train", "validation") if split in self.splits for item in self.recordings(split)
        ]

    def input_hashes(self) -> dict[str, str]:
        return {r.input_file: file_hash(self._input_path(r)) for r in self._records.values()}


def finite(value) -> float:
    if isinstance(value, bool):
        raise ValueError("Expected a numeric value")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Expected a finite value")
    return number


def file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def checkpoint_hash(path: Path) -> str:
    if path.is_symlink():
        raise ValueError("Checkpoint cannot be a symlink")
    if path.is_file():
        return file_hash(path)
    if not path.is_dir():
        raise ValueError("Checkpoint is missing")
    digest = hashlib.sha256()
    files = sorted(path.rglob("*"))
    if not any(item.is_file() for item in files):
        raise ValueError("Checkpoint has no files")
    for item in files:
        if item.is_symlink() or item.is_junction():
            raise ValueError("Checkpoint cannot contain links")
        if item.is_file():
            digest.update(item.relative_to(path).as_posix().encode() + b"\0" + bytes.fromhex(file_hash(item)))
    return digest.hexdigest()


def prediction_rows(recording: Recording, values: Sequence[float], coverage: Coverage):
    count = len(values)
    if count == 0 or count != recording.n_samples - coverage.start_index:
        raise ValueError(f"Prediction coverage mismatch for {recording.recording_id!r}")
    return [
        (recording.recording_id, i, finite(value))
        for i, value in enumerate(values, coverage.start_index)
    ]


def check_keys(rows: Iterable[tuple[str, int, float]], records: Sequence[Recording], coverage: Coverage) -> int:
    expected = {record.recording_id: record.n_samples for record in records}
    seen = set()
    required = sum(n - coverage.start_index for n in expected.values())
    if not expected or any(n <= coverage.start_index for n in expected.values()):
        raise ValueError("Coverage leaves an empty recording")
    for recording_id, index, value in rows:
        if (recording_id not in expected or type(index) is not int
                or not coverage.start_index <= index < expected[recording_id]):
            raise ValueError("Unexpected prediction key")
        key = (recording_id, index)
        if key in seen:
            raise ValueError("Duplicate prediction key")
        finite(value)
        seen.add(key)
    if len(seen) != required:
        raise ValueError(f"Missing prediction keys ({len(seen)} of {required})")
    return required


def validation_mae(items, coverage: Coverage) -> dict:
    means = []
    by_load = {}
    for recording, values, angles in items:
        rows = prediction_rows(recording, values, coverage)
        if len(angles) != recording.n_samples:
            raise ValueError("Incorrect validation target length")
        result = fmean(abs(prediction - finite(angles[index])) for _, index, prediction in rows)
        means.append(result)
        by_load.setdefault(str(recording.load_g), []).append(result)
    if not means:
        raise ValueError("Validation has no recordings")
    return {"mae": fmean(means), "by_load": {load: fmean(values) for load, values in by_load.items()}}


def validate_export(path: Path, recordings: Sequence[Recording], coverage: Coverage) -> int:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        if tuple(next(reader, ())) != PREDICTION_FIELDS:
            raise ValueError("Unexpected prediction CSV columns")
        rows = ((recording_id, int(index), value) for recording_id, index, value in reader)
        return check_keys(rows, recordings, coverage)


def create_synthetic_dataset(root: Path) -> Dataset:
    """Generate deterministic, separately labeled recordings with no test targets."""
    root.mkdir(parents=True, exist_ok=True)
    records = []
    random_source = random.Random(4205)
    for split, subjects in (("train", (1, 2)), ("validation", (3, 4)), ("test", (5,))):
        directory = "test/inputs" if split == "test" else split
        (root / directory).mkdir(parents=True, exist_ok=True)
        for subject in subjects:
            for load in LOADS:
                name = f"synthetic_{subject}_{split}_{load}"
                relative = f"{directory}/{name}.csv"
                count = 544 + 8 * subject
                target = relative if split != "test" else ""
                records.append((name, split, subject, load, count, "synthetic", relative, target))
                with (root / relative).open("w", newline="", encoding="utf-8") as destination:
                    writer = csv.writer(destination)
                    columns = ["sample_index", "biceps_emg_raw"]
                    if target:
                        columns.append("elbow_angle")
                    writer.writerow(columns)
                    history = []
                    for index in range(count):
                        value = math.sin(index / 26 + subject) + random_source.uniform(-0.20, 0.20)
                        history.append(value)
                        row = [index, value]
                        if target:
                            row.append(40 + 12 * fmean(history[-64:]) + load / 7000)
                        writer.writerow(row)
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as manifest:
        writer = csv.writer(manifest)
        writer.writerow(MANIFEST_FIELDS)
        writer.writerows(records)
    return Dataset(root, official=False)
