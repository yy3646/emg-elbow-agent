"""Bind the vendored Task 1 toolkit to the runner's trusted model interface."""

from __future__ import annotations

import importlib
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from functools import cache
from pathlib import Path
from typing import Sequence

from .adapters import Checkpoint, FitRequest, MissingAdapterError, ToolRegistry, TrainingRecording, TrainingSummary
from .compute import NATIVE_LEASE, ComputeLimits
from .data import checkpoint_hash
from .evidence import digest, read_json, write_json

_ROOT = Path(__file__).resolve().parents[1]
_TOOLKIT_ROOT = _ROOT / "EMG_Course_Toolkit" / "EMG_Course_Toolkit"
_TUNE_THREADS = 1
_FIRST_SCORE = 511
_MAX_RAW_HISTORY = 512

FIXED_TCN_RECIPE = {
    "entrypoint": "emg_tools.models.fit_fixed",
    "architecture": {"channels": [16, 16, 16, 16], "kernel_size": 3, "dilations": [1, 2, 4, 8],
                     "pooling": "concatenate mean and final local features inside each window"},
    "feature_order": "scale",
    "history_choices": [64, 128, 256, 512],
    "training": {"stride_samples": 16, "optimizer": "Adam", "learning_rate": 0.001,
                 "batch_size": 128, "max_epochs": 12, "patience": 3,
                 "loss": "MSE on training-standardized angle labels",
                 "model_selection": "lowest equally recording-weighted validation MAE",
                 "device": "cpu", "threads": _TUNE_THREADS},
    "validation_grid": {"first_index": _FIRST_SCORE, "sample_index_base": 0, "angle_unit": "degrees"},
}
FIXED_TCN_RATIONALE = (
    "The Task 1 reference model holds the causal dilated TCN, training-set scaling, "
    "and validation checkpoint policy fixed so the agent selects only a history length."
)


@cache
def _toolkit():
    package_path = _TOOLKIT_ROOT / "emg_tools" / "__init__.py"
    if not package_path.is_file():
        raise MissingAdapterError(f"Task 1 toolkit is missing at {package_path.parent}")
    # Use the teammate's public module name so its own CLI can reload the saved joblib artifact.
    if str(_TOOLKIT_ROOT) not in sys.path:
        sys.path.insert(0, str(_TOOLKIT_ROOT))
    try:
        package = importlib.import_module("emg_tools")
        if Path(package.__file__).resolve() != package_path:
            raise MissingAdapterError("emg_tools resolves outside the bundled Task 1 toolkit")
        return tuple(importlib.import_module(name) for name in (
            "emg_tools.data", "emg_tools.models", "numpy", "joblib", "torch",
        ))
    except (ImportError, OSError) as error:
        raise MissingAdapterError(
            "Task 1 requires its numerical dependencies. Install "
            "EMG_Course_Toolkit/EMG_Course_Toolkit/requirements.txt in the runner environment."
        ) from error


def _records(samples: Sequence[TrainingRecording], split: str):
    toolkit_data, _, np, _, _ = _toolkit()
    recordings = []
    for number, sample in enumerate(samples):
        x = np.asarray(sample.emg, dtype=np.float32)
        y = np.asarray(sample.angles, dtype=np.float32)
        if x.ndim != 1 or len(x) <= _FIRST_SCORE or x.shape != y.shape:
            raise ValueError(f"Task 1 requires one paired angle per {split} sample and coverage starting at 511")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"Nonfinite Task 1 {split} values")
        # The runner retains provenance and load. The toolkit needs unique disjoint names for fitting.
        recordings.append(toolkit_data.Recording(f"{split}-{number}", 0, x, y))
    return recordings


def _remaining(deadline: float) -> float:
    seconds = deadline - time.monotonic()
    if not math.isfinite(seconds) or seconds <= 0:
        raise TimeoutError("Task 1 time allowance exhausted")
    return seconds


class Task1Binding:
    def __init__(self, compute: ComputeLimits | None = None, *, native_lease: Path | None = None,
                 affinity_mask: int | None = None, staging_root: Path | None = None):
        self.compute = compute
        self.native_lease = native_lease if native_lease is not None else NATIVE_LEASE
        self.affinity_mask = affinity_mask
        self.staging_root = staging_root
        _, models, _, _, _ = _toolkit()
        sources = {
            file.name: checkpoint_hash(file)
            for file in sorted((_TOOLKIT_ROOT / "emg_tools").glob("*.py"))
        }
        self.registry = ToolRegistry(
            version=f"task1-toolkit-v1+{digest(sources)}",
            fixed_recipe_sha256=digest(FIXED_TCN_RECIPE),
            fixed_recipe_rationale=FIXED_TCN_RATIONALE,
            histories=models.HISTORY_MENU,
        )

    def compute_preflight(self) -> dict:
        if self.compute is None:
            raise ValueError("Formal Task 1 requires an enforced resource ceiling")
        with tempfile.TemporaryDirectory(prefix="task1-resources-", dir=self.staging_root) as directory:
            self._run_worker(Path(directory), "check", self.compute.deadline(15))
        return self.compute.identity()

    def _deadline(self, seconds: float) -> float:
        return self.compute.deadline(seconds) if self.compute is not None else time.monotonic() + seconds

    def _run_worker(self, staging: Path, operation: str, deadline: float) -> None:
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "-1",
            "OMP_NUM_THREADS": str(_TUNE_THREADS),
            "MKL_NUM_THREADS": str(_TUNE_THREADS),
            "OPENBLAS_NUM_THREADS": str(_TUNE_THREADS),
        }
        args = [sys.executable, "-B", "-m", "emg_experiments.task1", str(staging), operation]
        try:
            if self.compute is not None:
                self.compute.run(args, cwd=_ROOT, env=env, timeout_s=_remaining(deadline), lease=self.native_lease,
                                 affinity_mask=self.affinity_mask, staging_root=self.staging_root)
            else:
                subprocess.run(args, cwd=_ROOT, env=env, capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=_remaining(deadline), check=True)
        except subprocess.TimeoutExpired as error:
            raise TimeoutError(f"Task 1 {operation} reached its time limit") from error
        except subprocess.CalledProcessError as error:
            lines = error.stderr.strip().splitlines()
            detail = lines[-1][:400] if lines else f"exit code {error.returncode}"
            raise RuntimeError(f"Task 1 {operation} failed: {detail}") from error
        _remaining(deadline)

    def inspect(self, train: Sequence[TrainingRecording], timeout_s: float) -> TrainingSummary:
        deadline = self._deadline(timeout_s)
        toolkit_data, _, _, _, _ = _toolkit()
        lengths = toolkit_data.inspect_recordings(_records(train, "train"))["samples"]
        _remaining(deadline)
        return TrainingSummary(len(lengths), int(lengths.sum()), int(lengths.min()), int(lengths.max()))

    def _model_options(self, request: FitRequest) -> dict:
        if request.kind == "fixed" and not request.steps and request.code is None:
            return {"history": self.registry.history(request.history)}
        if request.kind != "tools" or request.history is not None or request.code is not None:
            raise ValueError("Task 1 accepts only the fixed reference or its registered tool pipeline")
        steps = self.registry.pipeline([asdict(step) for step in request.steps])
        preprocess = steps[:-2]
        order = "-".join("scale" if step.tool == "scaling" else step.tool for step in preprocess) or "raw"
        width = next((step.params["rms_width"] for step in preprocess if step.tool == "rms"), None)
        return {"kind": steps[-1].tool, "history": steps[-2].params["history"],
                "rms_width": width, "order": order, "alpha": steps[-1].params.get("alpha")}

    def fit(
        self,
        request: FitRequest,
        train: Sequence[TrainingRecording],
        artifact_dir: Path,
        timeout_s: float,
        *,
        validation: Sequence[TrainingRecording] = (),
    ) -> Checkpoint:
        deadline = self._deadline(timeout_s)
        options = self._model_options(request)
        if not train or not validation:
            raise ValueError("Task 1 requires separate labeled training and validation recordings")
        _, _, np, _, _ = _toolkit()
        training_records = _records(train, "train")
        validation_records = _records(validation, "validation")
        artifact_dir.mkdir(parents=True, exist_ok=True)
        path = artifact_dir / "model.joblib"
        if path.exists():
            raise FileExistsError(f"Task 1 checkpoint already exists at {path}")
        with tempfile.TemporaryDirectory(prefix="task1-fit-", dir=self.staging_root) as directory:
            staging = Path(directory)
            arrays = {}
            for split, records in (("train", training_records), ("validation", validation_records)):
                for number, record in enumerate(records):
                    arrays[f"{split}_{number}_x"] = record.x
                    arrays[f"{split}_{number}_y"] = record.y
            np.savez(staging / "development.npz", **arrays)
            write_json(staging / "request.json", {
                "kind": request.kind, "seed": request.seed, "options": options,
                "train_count": len(train), "validation_count": len(validation),
            })
            self._run_worker(staging, "fit", deadline)
            # Copy across volumes when the system temporary directory is on a different drive.
            with (staging / "model.joblib").open("rb") as source, path.open("xb") as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
        history = options["history"]
        entrypoint = "fit_fixed" if request.kind == "fixed" else "fit_candidate"
        return Checkpoint(path, checkpoint_hash(path), {
            "entrypoint": f"emg_tools.models.{entrypoint}",
            "model": "tcn" if request.kind == "fixed" else options["kind"],
            "configuration": options,
            "training_recordings": len(train),
            "validation_recordings": len(validation),
            "raw_history_samples": history + (options.get("rms_width") or 1) - 1,
            "prediction_first_index": _FIRST_SCORE,
            "angle_unit": "degrees",
            "checkpoint_format": "joblib",
            "device": "cpu",
        })

    def predict(
        self,
        checkpoint: Checkpoint,
        emg: Sequence[float],
        *,
        start_index: int,
        max_history: int,
        timeout_s: float,
    ) -> Sequence[float]:
        deadline = self._deadline(timeout_s)
        if start_index != _FIRST_SCORE or max_history != _MAX_RAW_HISTORY:
            raise ValueError("Task 1 predicts degrees on the common zero-based index-511 grid")
        if not checkpoint.path.is_file() or checkpoint_hash(checkpoint.path) != checkpoint.sha256:
            raise ValueError("Task 1 checkpoint checksum mismatch")
        if self.compute is None:
            values = _predict_record(checkpoint.path, emg)
        else:
            _, _, np, _, _ = _toolkit()
            with tempfile.TemporaryDirectory(prefix="task1-predict-", dir=self.staging_root) as directory:
                staging = Path(directory)
                write_json(staging / "request.json", {"checkpoint": str(checkpoint.path.resolve())})
                np.save(staging / "emg.npy", np.asarray(emg, dtype=np.float32), allow_pickle=False)
                self._run_worker(staging, "predict", deadline)
                values = np.load(staging / "predictions.npy", allow_pickle=False)
        _remaining(deadline)
        return values


def create_binding(*, compute: ComputeLimits | None = None, native_lease: Path | None = None,
                   affinity_mask: int | None = None, staging_root: Path | None = None) -> Task1Binding:
    """Construct the production adapter for formal and development runner stages."""
    return Task1Binding(compute, native_lease=native_lease, affinity_mask=affinity_mask, staging_root=staging_root)


def _predict_record(path: Path, emg: Sequence[float]):
    _, models, np, joblib, torch = _toolkit()
    if torch.get_num_threads() != _TUNE_THREADS:
        torch.set_num_threads(_TUNE_THREADS)
    model = joblib.load(path)
    if not isinstance(model, models.AngleModel):
        raise ValueError("Checkpoint does not contain a Task 1 angle model")
    width = next((value for name, value in model.steps if name == "rms"), 1)
    if model.history + width - 1 > _MAX_RAW_HISTORY:
        raise ValueError("Task 1 checkpoint exceeds the common causal history cap")
    x = np.asarray(emg, dtype=np.float32)
    if x.ndim != 1 or len(x) <= _FIRST_SCORE or not np.isfinite(x).all():
        raise ValueError("Task 1 inference requires a finite recording covering the common grid")
    indices, values = models.predict_record(model, x)
    if not np.array_equal(indices, np.arange(_FIRST_SCORE, len(emg))) or not np.isfinite(values).all():
        raise ValueError("Task 1 prediction missed the common validation grid")
    return values


def _fit_staged(directory: Path):
    """Trusted subprocess entry point. Local NumPy arrays are the whole fit payload."""
    toolkit_data, models, np, joblib, torch = _toolkit()
    request = read_json(directory / "request.json")
    torch.set_num_threads(_TUNE_THREADS)
    with np.load(directory / "development.npz", allow_pickle=False) as arrays:
        train, validation = (
            [toolkit_data.Recording(
                f"{split}-{number}", 0, arrays[f"{split}_{number}_x"], arrays[f"{split}_{number}_y"],
            ) for number in range(request[f"{split}_count"])]
            for split in ("train", "validation")
        )
    model = (models.fit_fixed if request["kind"] == "fixed" else models.fit_candidate)(
        train, validation, seed=request["seed"], **request["options"],
    )
    joblib.dump(model, directory / "model.joblib")


def _worker(staging: Path, operation: str) -> None:
    limits = staging / "compute.json"
    if limits.exists():
        ComputeLimits(**read_json(limits)).enforce()
    if operation == "fit":
        _fit_staged(staging)
    elif operation == "predict":
        _, _, np, _, _ = _toolkit()
        request = read_json(staging / "request.json")
        emg = np.load(staging / "emg.npy", allow_pickle=False)
        values = _predict_record(Path(request["checkpoint"]), emg)
        np.save(staging / "predictions.npy", values, allow_pickle=False)
    elif operation != "check":
        raise ValueError("Unknown trusted Task 1 worker operation")


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), sys.argv[2])
