"""Contracts for trusted teammate tools and the frozen paper retriever."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, Sequence

HISTORY_LENGTHS = (64, 128, 256, 512)


class MissingAdapterError(RuntimeError):
    """The required production binding has not been supplied."""


class TrainingRecording(Protocol):
    emg: tuple[float, ...]
    angles: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class TrainingSummary:
    recording_count: int
    sample_count: int
    min_recording_samples: int
    max_recording_samples: int


@dataclass(frozen=True, slots=True)
class ToolStep:
    id: str
    tool: str
    source: str
    params: dict[str, Any]


@dataclass(frozen=True, slots=True)
class FitRequest:
    attempt: int
    seed: int
    kind: Literal["fixed", "tools", "code"]
    history: int | None = None
    steps: tuple[ToolStep, ...] = ()
    code: str | None = None


@dataclass(frozen=True, slots=True)
class Checkpoint:
    path: Path
    sha256: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ToolRegistry:
    version: str
    fixed_recipe_sha256: str
    fixed_recipe_rationale: str
    histories: tuple[int, ...] = HISTORY_LENGTHS
    ridge_alpha_max: float = 10_000.0
    synthetic: bool = False

    def __post_init__(self) -> None:
        if not self.version.strip() or not self.fixed_recipe_rationale.strip():
            raise ValueError("Tool registry version and fixed recipe rationale are required")
        if len(self.fixed_recipe_sha256) != 64 or any(
            char not in "0123456789abcdef" for char in self.fixed_recipe_sha256
        ):
            raise ValueError("Provide a lowercase SHA-256 for the frozen fixed recipe")
        if not self.histories or self.histories != tuple(sorted(set(self.histories))) or any(
            type(history) is not int or not 1 <= history <= 512 for history in self.histories
        ):
            raise ValueError("History lengths must be unique ordered integers in [1, 512]")
        if not math.isfinite(self.ridge_alpha_max) or self.ridge_alpha_max < 0:
            raise ValueError("Maximum ridge penalty must be finite and nonnegative")

    @property
    def history_schema(self) -> dict[str, Any]:
        return {"type": "integer", "enum": list(self.histories)}

    @property
    def pipeline_schema(self) -> dict[str, Any]:
        return {
            "type": "array",
            "minItems": 2,
            "maxItems": 4,
            "description": (
                "One chain rooted at train. Optionally apply scaling and trailing rms before windowing, "
                "in either order, at most once each. rms needs rms_width and windowing needs history. "
                "history + rms_width - 1 must not exceed 512 samples. End with ridge (alpha) or tcn. "
                "Use an empty params object for scaling and tcn."
            ),
            "items": object_schema(
                {
                    "id": {"type": "string", "maxLength": 32},
                    "tool": {"type": "string", "enum": list(_TOOLS)},
                    "source": {"type": "string", "maxLength": 32},
                    "params": object_schema(
                        {
                            "history": self.history_schema,
                            "rms_width": {"type": "integer", "minimum": 1, "maximum": 512},
                            "alpha": {"type": "number", "minimum": 0, "maximum": self.ridge_alpha_max},
                        },
                        required=(),
                    ),
                }
            ),
        }

    def history(self, value: Any) -> int:
        if type(value) is not int or value not in self.histories:
            raise ValueError(f"history must be one of {self.histories} samples")
        return value

    def pipeline(self, value: Any) -> tuple[ToolStep, ...]:
        if not isinstance(value, list) or not 2 <= len(value) <= 4:
            raise ValueError("Submit two to four ordered tool steps with one final fit")
        steps: list[ToolStep] = []
        source_id = "train"
        used_ids = {source_id}
        for item in value:
            if not isinstance(item, dict) or item.keys() != {"id", "tool", "source", "params"}:
                raise ValueError("Each tool step requires id, tool, source and params")
            identifier, tool, source, params = (item[key] for key in ("id", "tool", "source", "params"))
            if (
                not isinstance(identifier, str)
                or not 1 <= len(identifier) <= 32
                or not identifier.isascii()
                or not identifier.replace("_", "").isalnum()
                or identifier in used_ids
            ):
                raise ValueError("Use each short ASCII step identifier once")
            if not isinstance(tool, str) or tool not in _TOOLS:
                raise ValueError("Unknown tool in pipeline")
            parameter_names = _TOOLS[tool]
            if source != source_id:
                raise ValueError(f"{tool} must use the preceding step or start at train")
            if not isinstance(params, dict) or params.keys() != parameter_names:
                raise ValueError(f"{tool} requires exactly these parameters: {', '.join(parameter_names) or 'none'}")
            if tool == "windowing":
                self.history(params["history"])
            if tool == "rms" and (type(params["rms_width"]) is not int or not 1 <= params["rms_width"] <= 512):
                raise ValueError("rms_width must be an integer from 1 to 512 samples")
            if tool == "ridge":
                alpha = params["alpha"]
                if type(alpha) not in (int, float) or not 0 <= alpha <= self.ridge_alpha_max:
                    raise ValueError("ridge alpha is outside the frozen finite range")
            steps.append(ToolStep(identifier, tool, source, dict(params)))
            source_id = identifier
            used_ids.add(identifier)
        order = tuple(step.tool for step in steps)
        if order[:-2] not in _FEATURE_ORDERS or order[-2] != "windowing" or order[-1] not in ("ridge", "tcn"):
            raise ValueError("Put optional scaling and rms before windowing, followed by one ridge or tcn fit")
        width = next((step.params["rms_width"] for step in steps if step.tool == "rms"), 1)
        if steps[-2].params["history"] + width - 1 > 512:
            raise ValueError("history + rms_width - 1 must not exceed 512 raw EMG samples")
        return tuple(steps)


# All intermediate values are derived from training. Validation is a separate
# trusted operation and never supplies an input to a trainable tool.
_TOOLS = {
    "scaling": set(),
    "rms": {"rms_width"},
    "windowing": {"history"},
    "ridge": {"alpha"},
    "tcn": set(),
}
_FEATURE_ORDERS = ((), ("scaling",), ("rms",), ("scaling", "rms"), ("rms", "scaling"))


def object_schema(properties: dict[str, Any], *, required: Sequence[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties if required is None else required),
        "additionalProperties": False,
    }


class ToolBinding(Protocol):
    registry: ToolRegistry

    def inspect(self, train: Sequence[TrainingRecording], timeout_s: float) -> TrainingSummary: ...

    def fit(
        self,
        request: FitRequest,
        train: Sequence[TrainingRecording],
        artifact_dir: Path,
        timeout_s: float,
        *,
        validation: Sequence[TrainingRecording] = (),
    ) -> Checkpoint: ...

    def predict(
        self,
        checkpoint: Checkpoint,
        emg: Sequence[float],
        *,
        start_index: int,
        max_history: int,
        timeout_s: float,
    ) -> Sequence[float]: ...


@dataclass(frozen=True, slots=True)
class RetrievalIdentity:
    corpus_sha256: str
    index_version: str
    index_sha256: str
    settings: dict[str, Any]
    paper_ids: tuple[str, ...]
    max_passages_per_query: int
    synthetic: bool = False
    development: bool = False
    chunk_count: int | None = None

    def __post_init__(self) -> None:
        if not self.index_version.strip() or any(
            len(value) != 64 or any(char not in "0123456789abcdef" for char in value)
            for value in (self.corpus_sha256, self.index_sha256)
        ):
            raise ValueError("Retriever index version and lowercase corpus/index SHA-256 are required")
        if len(set(self.paper_ids)) != len(self.paper_ids) or any(not item.strip() for item in self.paper_ids):
            raise ValueError("Frozen paper IDs must be unique nonempty strings")
        if not self.synthetic and not self.development:
            if not (6 <= len(self.paper_ids) <= 8 or (len(self.paper_ids) == 9 and self.chunk_count == 279)):
                raise ValueError("Freeze 6–8 eligible full-text papers or the approved nine-source, 279-chunk corpus")
        if type(self.max_passages_per_query) is not int or not 1 <= self.max_passages_per_query <= 32:
            raise ValueError("Per-query passage limit must be an integer in [1, 32]")
        json.dumps(self.settings, allow_nan=False)


@dataclass(frozen=True, slots=True)
class Passage:
    passage_id: str
    paper_id: str
    text: str
    citation: str
    location: str


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    passages: tuple[Passage, ...]
    usage: dict[str, Any] = field(default_factory=dict)


class LocalRetrievalTimeout(TimeoutError):
    """The in-process, unbilled search did not complete within the allowance."""

    usage = {"gross_usd": 0.0}


class Retriever(Protocol):
    identity: RetrievalIdentity

    def retrieve(self, query: str, *, limit: int, timeout_s: float) -> RetrievalResult: ...
