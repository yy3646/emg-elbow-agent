"""Scripted checks of the real adapters, with no provider or official test data."""

import json
from dataclasses import asdict
from pathlib import Path

from .data import FIRST_SCORE, Coverage, Dataset, file_hash
from .evidence import RunSlot
from .provider import ModelDecision, NO_USAGE
from .runner import record_run, schedule
from .workflow import RunBudget

MODEL_ID = "local-development-script"
CONDITIONS = ("A1", "B1", "A2", "B2", "A3", "B3")
SEED = 4205
RIDGE_PIPELINE = [
    {"id": "scaled", "tool": "scaling", "source": "train", "params": {}},
    {"id": "rms", "tool": "rms", "source": "scaled", "params": {"rms_width": 16}},
    {"id": "windows", "tool": "windowing", "source": "rms", "params": {"history": 64}},
    {"id": "model", "tool": "ridge", "source": "windows", "params": {"alpha": 1.0}},
]
LINEAR_PREDICTOR = """def fit(recordings, seed):
    count = sum(len(record['emg']) for record in recordings)
    x_sum = sum(sum(record['emg']) for record in recordings)
    y_sum = sum(sum(record['angles']) for record in recordings)
    xx = xy = 0.0
    for record in recordings:
        for x, y in zip(record['emg'], record['angles'], strict=True):
            xx += x * x
            xy += x * y
    slope = (xy - x_sum * y_sum / count) / (xx - x_sum * x_sum / count + 1.0)
    return {'slope': slope, 'intercept': (y_sum - slope * x_sum) / count,
            'training_samples': count}


def predict(history, state):
    return state['slope'] * history[-1] + state['intercept']
"""


class DevelopmentDecisions:
    """Exercise actual fit, search and worker calls on a fixed development script."""

    def __init__(self, condition: str):
        self.condition = condition
        self.steps = iter({
            "A1": ("fit_fixed", "finish"),
            "B1": ("consult", "fit_fixed", "finish"),
            "A2": ("inspect", "fit_tools", "validation_by_load", "finish"),
            "B2": ("consult", "inspect", "fit_tools", "validation_by_load", "finish"),
            "A3": ("fit_code", "finish"),
            "B3": ("consult", "fit_code", "finish"),
        }[condition])

    def decide(self, prompt, actions, *, max_output_tokens, timeout_s, remaining_tokens):
        action = next(self.steps)
        if action not in actions:
            raise ValueError(f"Development action {action} is unavailable")
        args = {
            "fit_fixed": {"history": 64},
            "consult": {"query": "RMS features for elbow angle estimation"},
            "fit_tools": {"steps": RIDGE_PIPELINE},
            "validation_by_load": {"attempt": 1},
            "fit_code": {"code": LINEAR_PREDICTOR},
        }.get(action, {})
        if self.condition.startswith("B") and action in {"fit_fixed", "fit_tools", "fit_code"}:
            line = next(line for line in prompt.splitlines() if line.startswith("Returned passages: "))
            passage = json.loads(line.removeprefix("Returned passages: "))[0]
            args["evidence"] = [{"passage_id": passage["passage_id"], "disposition": "unused",
                                 "reason": "This offline integration check uses a preselected candidate. Search verifies the frozen index."}]
        return ModelDecision(action, args, "Execute the scripted development integration check.",
                             dict(NO_USAGE), model_version="offline-development-v1")


def run_development(*, data_root: Path, output: Path, worker, retriever, timeout_s: float, metadata: dict, binding):
    dataset = Dataset(data_root, splits=("train", "validation"))
    coverage = Coverage(FIRST_SCORE)
    budget = RunBudget(max_attempts=1, max_passages=1, max_retrieval_calls=1, timeout_s=timeout_s)
    slots = [RunSlot(f"development-{cell}", MODEL_ID, cell, 1, SEED, order)
             for order, cell in enumerate(CONDITIONS, 1)]
    metadata = {
        **metadata, "stage": "development", "prediction_split": "validation", "gemini_calls": 0,
        "coverage": asdict(coverage), "limits": asdict(budget),
        "dataset_manifest_sha256": file_hash(dataset.manifest_path), "dataset_inputs": dataset.input_hashes(),
        "tool_registry": asdict(binding.registry), "retrieval_identity": asdict(retriever.identity),
        "model_settings": {MODEL_ID: {"model_id": MODEL_ID, "provider": "scripted-offline-development"}},
    }
    return schedule(output, slots, metadata, lambda slot: record_run(
        slot=slot, output=output, dataset=dataset, coverage=coverage, budget=budget,
        provider=DevelopmentDecisions(slot.condition), binding=binding,
        retriever=retriever if slot.condition.startswith("B") else None, worker=worker, metadata=metadata,
    ))
