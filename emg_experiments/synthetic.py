"""Deterministic fixtures for the explicitly synthetic six-cell demonstration."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .adapters import (
    Checkpoint,
    FitRequest,
    Passage,
    RetrievalIdentity,
    RetrievalResult,
    ToolRegistry,
    TrainingRecording,
    TrainingSummary,
)
from .data import checkpoint_hash

SYNTHETIC_PREDICTOR = """def fit(recordings, seed):
    return sum(sum(record['angles']) for record in recordings) / sum(len(record['angles']) for record in recordings)


def predict(history, state):
    return state
"""
_PASSAGE = Passage(
    passage_id="synthetic-passage-1",
    paper_id="synthetic-fixture",
    text="This synthetic fixture recommends causal windows that end at the target sample.",
    citation="Synthetic demonstration fixture (no publication)",
    location="fixture text",
)


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class SyntheticRetriever:
    identity = RetrievalIdentity(
        corpus_sha256=_sha256(_PASSAGE.text),
        index_version="synthetic-index-v1",
        index_sha256=_sha256("synthetic-index-v1"),
        settings={"fixture": True},
        paper_ids=(_PASSAGE.paper_id,),
        max_passages_per_query=1,
        synthetic=True,
    )

    def retrieve(self, query: str, *, limit: int, timeout_s: float) -> RetrievalResult:
        return RetrievalResult((_PASSAGE,), {"synthetic": True, "gross_usd": 0.0})


@dataclass(slots=True)
class _SyntheticDecision:
    action: str
    args: dict[str, Any]
    rationale: str
    usage: dict[str, int | None]
    retries: tuple[dict[str, Any], ...] = ()
    model_version: str = "synthetic-provider-v1"


class SyntheticProvider:
    def __init__(self, condition: str) -> None:
        evidence = {}
        self._actions: list[tuple[str, dict[str, Any], str]] = []
        if condition.startswith("B"):
            self._actions.append(("consult", {"query": "causal EMG window alignment"}, "Check the synthetic literature fixture."))
            evidence = {
                "evidence": [
                    {"passage_id": _PASSAGE.passage_id, "disposition": "used", "reason": "Use its causal alignment rule."}
                ]
            }
        if condition.endswith("1"):
            self._actions.append(("fit_fixed", {"history": 64, **evidence}, "Use the shortest history in the fixture menu."))
        elif condition.endswith("2"):
            self._actions.extend(
                [
                    ("inspect", {}, "Check the size of the synthetic training recordings."),
                    (
                        "fit_tools",
                        {
                            "steps": [
                                {"id": "scaled", "tool": "scaling", "source": "train", "params": {}},
                                {"id": "features", "tool": "rms", "source": "scaled", "params": {"rms_width": 16}},
                                {"id": "windows", "tool": "windowing", "source": "features", "params": {"history": 64}},
                                {"id": "model", "tool": "ridge", "source": "windows", "params": {"alpha": 1.0}},
                            ],
                            **evidence,
                        },
                        "Compare a train-scaled causal RMS and ridge pipeline.",
                    ),
                    ("validation_by_load", {"attempt": 1}, "Read the common per-load development metrics."),
                ]
            )
        else:
            self._actions.append(("fit_code", {"code": SYNTHETIC_PREDICTOR, **evidence}, "Exercise source execution and reload with a train-mean predictor."))
        self._actions.append(("finish", {}, "Complete the synthetic workflow demonstration."))
        self._next = 0

    def decide(
        self,
        prompt: str,
        actions: Mapping[str, dict[str, Any]],
        *,
        max_output_tokens: int,
        timeout_s: float,
        remaining_tokens: int,
    ) -> _SyntheticDecision:
        action, args, rationale = self._actions[min(self._next, len(self._actions) - 1)]
        self._next += 1
        return _SyntheticDecision(
            action,
            args,
            rationale,
            {
                "input_tokens": 20,
                "output_tokens": 10,
                "reasoning_tokens": 0,
                "cached_input_tokens": 0,
                "tool_use_input_tokens": 0,
                "total_tokens": 30,
            },
        )


class SyntheticToolBinding:
    registry = ToolRegistry(
        version="synthetic-tools-v2",
        fixed_recipe_sha256=_sha256("synthetic training-only scaled window mean and linear fit"),
        fixed_recipe_rationale="Exercise the frozen-recipe handoff with a deterministic synthetic linear fixture.",
        synthetic=True,
    )

    def inspect(self, train: Sequence[TrainingRecording], timeout_s: float) -> TrainingSummary:
        lengths = [len(recording.emg) for recording in train]
        return TrainingSummary(len(lengths), sum(lengths), min(lengths), max(lengths))

    def fit(
        self,
        request: FitRequest,
        train: Sequence[TrainingRecording],
        artifact_dir: Path,
        timeout_s: float,
        *,
        validation: Sequence[TrainingRecording] = (),
    ) -> Checkpoint:
        deadline = time.monotonic() + timeout_s
        if request.kind == "fixed":
            history, alpha = request.history, 1.0
            preprocess = [("scaling", {})]
        elif request.kind == "tools":
            history = request.steps[-2].params["history"]
            alpha = request.steps[-1].params.get("alpha", 1.0)
            preprocess = [(step.tool, step.params) for step in request.steps[:-2]]
        else:
            raise ValueError("The synthetic tool fixture handles supplied tools only")
        if history is None:
            raise ValueError("The synthetic fit requires a history length")
        signals = [recording.emg for recording in train]
        fitted = []
        for tool, params in preprocess:
            if tool == "scaling":
                values = [value for signal in signals for value in signal]
                params = {"center": statistics.fmean(values), "spread": statistics.pstdev(values) or 1.0}
            signals = [_apply(signal, tool, params) for signal in signals]
            fitted.append((tool, params))
        features, targets = [], []
        for signal, recording in zip(signals, train, strict=True):
            if time.monotonic() >= deadline:
                raise TimeoutError("Synthetic fixture fit timed out")
            features.extend(_features(signal, history, history - 1))
            targets.extend(recording.angles[history - 1 :])
        feature_mean, target_mean = statistics.fmean(features), statistics.fmean(targets)
        numerator = math.fsum((x - feature_mean) * (y - target_mean) for x, y in zip(features, targets, strict=True))
        denominator = math.fsum((x - feature_mean) ** 2 for x in features) + alpha
        weight = numerator / denominator if denominator else 0.0
        parameters = {
            "synthetic": True,
            "history": history,
            "preprocessing": fitted,
            "weight": weight,
            "bias": target_mean - feature_mean * weight,
        }
        artifact_dir.mkdir(parents=True, exist_ok=True)
        path = artifact_dir / "synthetic-linear.json"
        with path.open("x", encoding="utf-8") as output:
            json.dump(parameters, output, allow_nan=False)
        return Checkpoint(path, checkpoint_hash(path), {"synthetic": True, "engine": "synthetic-linear-fixture"})

    def predict(
        self,
        checkpoint: Checkpoint,
        emg: Sequence[float],
        *,
        start_index: int,
        max_history: int,
        timeout_s: float,
    ) -> Sequence[float]:
        if checkpoint_hash(checkpoint.path) != checkpoint.sha256:
            raise ValueError("Synthetic checkpoint checksum mismatch")
        parameters = json.loads(checkpoint.path.read_text(encoding="utf-8"))
        history = parameters["history"]
        width = next((params["rms_width"] for tool, params in parameters["preprocessing"] if tool == "rms"), 1)
        if history + width - 1 > max_history or start_index < history - 1:
            raise ValueError("Coverage does not allow the synthetic predictor's history")
        for tool, params in parameters["preprocessing"]:
            emg = _apply(emg, tool, params)
        features = _features(emg, history, start_index)
        return [parameters["weight"] * feature + parameters["bias"] for feature in features]


def _apply(emg: Sequence[float], tool: str, params: dict) -> list[float]:
    if tool == "scaling":
        return [(value - params["center"]) / params["spread"] for value in emg]
    width = params["rms_width"]
    return [math.sqrt(statistics.fmean(value * value for value in emg[max(0, end - width):end]))
            for end in range(1, len(emg) + 1)]


def _features(emg: Sequence[float], history: int, start_index: int) -> list[float]:
    return [statistics.fmean(emg[end - history:end]) for end in range(start_index + 1, len(emg) + 1)]
