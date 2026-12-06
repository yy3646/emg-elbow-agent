"""Execute the exact repository-owned synthetic source when Docker is unavailable."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from .data import TrainingRecording
from .evidence import read_json, write_json
from .synthetic import SYNTHETIC_PREDICTOR


_FIXTURE_DRIVER = """
import json
import sys

payload = json.load(sys.stdin)
if payload['operation'] == 'fit':
    result = fit(tuple(payload['recordings']), payload['seed'])
else:
    emg = payload['emg']
    result = [predict(tuple(emg[max(0, end - 512):end]), payload['state'])
              for end in range(payload['start_index'] + 1, len(emg) + 1)]
print(json.dumps(result, allow_nan=False))
"""


class ReviewedSyntheticWorker:
    """Reject other source strings and execute only the literal shipped fixture."""

    def _run(self, payload: dict, timeout_seconds: float):
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-c", SYNTHETIC_PREDICTOR + "\n" + _FIXTURE_DRIVER],
            input=json.dumps(payload, allow_nan=False), capture_output=True, text=True,
            timeout=timeout_seconds, check=True,
        )
        return json.loads(result.stdout)

    def fit(self, code: str, training: Sequence[TrainingRecording], artifact_dir: Path, *, seed: int,
            timeout_seconds: float):
        if code != SYNTHETIC_PREDICTOR:
            raise ValueError("The synthetic fixture process accepts only the exact reviewed offline source")
        artifact_dir.mkdir(parents=True, exist_ok=True)
        (artifact_dir / "candidate.py").write_text(code, encoding="utf-8")
        state = self._run({
            "operation": "fit", "recordings": [{"emg": rec.emg, "angles": rec.angles} for rec in training],
            "seed": seed,
        }, timeout_seconds)
        write_json(artifact_dir / "state.json", state)

    def predict(self, artifact_dir: Path, emg: Sequence[float], *, start_index: int = 0, timeout_seconds: float):
        if (artifact_dir / "candidate.py").read_text(encoding="utf-8") != SYNTHETIC_PREDICTOR:
            raise ValueError("The synthetic predictor source differs from the reviewed offline source")
        return self._run({"operation": "predict", "emg": list(emg), "start_index": start_index,
                          "state": read_json(artifact_dir / "state.json")}, timeout_seconds)
