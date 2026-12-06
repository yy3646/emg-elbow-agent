"""Time real offline validation and synthetic test-shaped inference under shared limits."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

from .adapters import Checkpoint, FitRequest
from .compute import ComputeLimits
from .data import FIRST_SCORE, Dataset, checkpoint_hash, file_hash
from .evidence import write_json
from .task1 import create_binding
from .worker import DockerWorker

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "experiment-runs" / "pilot-vertex-v4"
GENERATED = {
    "generated-closed-form": PILOT / "pilot-model-2-session-1" / "attempt-1" / "submitted.py",
    "generated-sgd": PILOT / "pilot-model-1-session-3" / "attempt-1" / "submitted.py",
}
LIMITS = ComputeLimits(timeout_seconds=3600, cpus=1, memory_mb=4096, pids=128)
SEED = 4205
OVERHEAD = "def fit(recordings, seed): return 0.0\ndef predict(history, state): return state\n"


def measure(action):
    started = time.monotonic()
    value = action()
    return value, time.monotonic() - started


def measure_prediction(predict, emg):
    values, duration = measure(lambda: predict(emg))
    expected = len(emg) - FIRST_SCORE
    if len(values) != expected or not all(math.isfinite(value) for value in values):
        raise ValueError("Benchmark predictor missed the common finite prediction grid")
    return {"samples": len(emg), "scored_rows": expected, "wall_s": duration}


def test_shape(manifest_path):
    # The shape comes from the public manifest. No test data file is opened.
    with manifest_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        return sorted(int(row["n_samples"]) for row in reader if row["split"] == "test")


def cases(family, worker_image):
    if family == "native":
        binding = create_binding(compute=LIMITS)
        identity = binding.compute_preflight()

        def make(request):
            def fit(train, validation, path):
                checkpoint = binding.fit(request, train, path, LIMITS.timeout_seconds, validation=validation)
                return lambda emg: binding.predict(checkpoint, emg, start_index=FIRST_SCORE, max_history=512,
                                                   timeout_s=LIMITS.timeout_seconds)

            return fit

        yield "native-fixed-tcn-512", identity, {}, make(FitRequest(1, SEED, "fixed", history=512))
        steps = binding.registry.pipeline([
            {"id": "scale", "tool": "scaling", "source": "train", "params": {}},
            {"id": "rms", "tool": "rms", "source": "scale", "params": {"rms_width": 16}},
            {"id": "window", "tool": "windowing", "source": "rms", "params": {"history": 128}},
            {"id": "ridge", "tool": "ridge", "source": "window", "params": {"alpha": 1.0}},
        ])
        yield "native-tool-ridge-128", identity, {}, make(FitRequest(1, SEED, "tools", steps=steps))
    else:
        worker = open_worker(worker_image)
        identity = worker.preflight()
        yield "docker-protocol-overhead", identity, {}, open_fit(worker, OVERHEAD)
        for name, path in GENERATED.items():
            yield name, identity, {"source": path.relative_to(ROOT).as_posix(), "sha256": file_hash(path)}, open_fit(
                worker, path.read_text(encoding="utf-8"),
            )


def open_fit(worker, code):
    def fit(train, _validation, path):
        worker.fit(code, train, path, seed=SEED, timeout_seconds=LIMITS.timeout_seconds)
        return lambda emg: worker.predict(path, emg, start_index=FIRST_SCORE, timeout_seconds=LIMITS.timeout_seconds)

    return fit


def open_worker(image):
    return DockerWorker(image=image, timeout_seconds=LIMITS.timeout_seconds, cpus=LIMITS.cpus,
                        memory_mb=LIMITS.memory_mb, pids=LIMITS.pids, strict_compliance=True)


def synthetic_test_scale(family, image, output, checkpoint, sizes):
    fingerprint = checkpoint_hash(checkpoint)
    if family == "native":
        binding = create_binding(compute=LIMITS)
        identity = binding.compute_preflight()
        artifact = Checkpoint(checkpoint, fingerprint, {})

        def predict(emg):
            return binding.predict(artifact, emg, start_index=FIRST_SCORE, max_history=512,
                                   timeout_s=LIMITS.timeout_seconds)
    else:
        worker = open_worker(image)
        identity = worker.preflight()

        def predict(emg):
            return worker.predict(checkpoint, emg, start_index=FIRST_SCORE, timeout_seconds=LIMITS.timeout_seconds)

    result = {"family": family, "limits": identity, "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
              "checkpoint_sha256": fingerprint, "synthetic": True, "generation_calls": 0, "recordings": []}
    started = time.monotonic()
    for index, length in enumerate(sizes, 1):
        signal = tuple(math.sin(sample * 0.023 + index) + 0.37 * math.sin(sample * 0.31) for sample in range(length))
        observed = measure_prediction(predict, signal)
        result["recordings"].append(observed)
        print(f"{family} synthetic recording {index}/{len(sizes)}: {observed['scored_rows']} rows, "
              f"{observed['wall_s']:.3f}s", flush=True)
    result["total_wall_s"] = time.monotonic() - started
    result["scored_rows"] = sum(recording["scored_rows"] for recording in result["recordings"])
    write_json(output / "benchmark.json", result)
    print(f"{family} synthetic test scale: {result['scored_rows']} scored rows in {result['total_wall_s']:.3f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("native", "open"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--worker-image")
    parser.add_argument("--test-shape-checkpoint", type=Path,
                        help="Time 30 fully synthetic recordings using a trusted checkpoint from an earlier benchmark")
    args = parser.parse_args()
    if args.family == "open" and not args.worker_image:
        parser.error("Supply the revised worker image ID with --worker-image")
    output = args.out.resolve()
    allowed = ROOT / "experiment-runs" / "development"
    if output == allowed or not output.is_relative_to(allowed):
        parser.error("Use a fresh subdirectory under experiment-runs/development")
    sizes = test_shape(ROOT / "data" / "manifest.csv")
    if args.test_shape_checkpoint is not None:
        checkpoint = args.test_shape_checkpoint.resolve(strict=True)
        if not checkpoint.is_relative_to(allowed):
            parser.error("Reuse a checkpoint from a local development benchmark")
        output.mkdir(parents=True, exist_ok=False)
        synthetic_test_scale(args.family, args.worker_image, output, checkpoint, sizes)
        return
    output.mkdir(parents=True, exist_ok=False)
    dataset = Dataset(ROOT / "data", splits=("train", "validation"))
    train = tuple(dataset.load_train(record) for record in dataset.recordings("train"))
    validation = tuple(dataset.load_validation(record) for record in dataset.recordings("validation"))
    synthetic_size = sizes[len(sizes) // 2]
    # Repeat one held-in EMG stream to match the median official test length. Validate all six held-in recordings too.
    prefix = validation[0].emg
    synthetic = (prefix * (1 + synthetic_size // len(prefix)))[:synthetic_size]
    for name, identity, provenance, fit in cases(args.family, args.worker_image):
        directory = output / name
        directory.mkdir()
        result = {"case": name, "limits": identity, "provenance": provenance, "training_recordings": len(train),
                  "training_samples": sum(len(item.emg) for item in train), "generation_calls": 0}
        started = time.monotonic()
        try:
            predict, result["fit_wall_s"] = measure(lambda: fit(train, validation, directory / "checkpoint"))
            print(f"{name} fit {result['fit_wall_s']:.3f}s", flush=True)
            result["startup_probe"] = measure_prediction(predict, synthetic[:FIRST_SCORE + 1])
            result["validation"] = [measure_prediction(predict, item.emg) for item in validation]
            result["synthetic_median_test_shape"] = measure_prediction(predict, synthetic)
            validation_seconds = sum(item["wall_s"] for item in result["validation"])
            validation_samples = sum(item["samples"] for item in result["validation"])
            startup_s = result["startup_probe"]["wall_s"]
            sample_seconds = max(0, validation_seconds - startup_s * len(validation)) / validation_samples
            result["projected_test_prediction_s"] = startup_s * len(sizes) + sum(sizes) * sample_seconds
            result["test_shape"] = {"recordings": len(sizes), "scored_rows": sum(length - FIRST_SCORE for length in sizes)}
            result["status"] = "succeeded"
        except Exception as error:
            result.update(status="failed", reason=f"{type(error).__name__}: {error}")
        result["total_wall_s"] = time.monotonic() - started
        write_json(directory / "benchmark.json", result)
        print(json.dumps(result, ensure_ascii=True), flush=True)
        if result["status"] != "succeeded":
            raise SystemExit(2)


if __name__ == "__main__":
    main()
