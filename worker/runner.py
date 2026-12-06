"""Container entry point. The host sends exactly one sample before each reply."""

import json
import math
import os
import runpy
import sys
from collections import deque
from pathlib import Path

INPUT = Path("/input")
MAX_HISTORY = 512
MAX_STATE_BYTES = 8 * 1024 * 1024
COMPLIANCE_VERSION = "single-fit-causal-v1"
PROBE_INTERVAL = 1024


class PredictionDependsOnEarlierCall(ValueError):
    pass


class PredictionStateWrite(ValueError):
    pass


def reject_state_write(*args, **kwargs):
    raise PredictionStateWrite


class ReadOnlyStateDict(dict):
    __setitem__ = __delitem__ = __ior__ = reject_state_write
    clear = pop = popitem = setdefault = update = reject_state_write


class ReadOnlyStateList(list):
    __setitem__ = __delitem__ = __iadd__ = __imul__ = reject_state_write
    append = clear = extend = insert = pop = remove = reverse = sort = reject_state_write


def read_only(value):
    if isinstance(value, dict):
        return ReadOnlyStateDict((key, read_only(item)) for key, item in value.items())
    if isinstance(value, list):
        return ReadOnlyStateList(read_only(item) for item in value)
    return value


def emit(output, value):
    frame = json.dumps(value, allow_nan=False, separators=(",", ":"))
    if len(frame.encode("utf-8")) > MAX_STATE_BYTES:
        raise ValueError("Frame exceeds the worker output limit")
    output.write(frame + "\n")
    output.flush()


def load(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def finite(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError("Expected a finite scalar from the predictor")
    return float(value)


def audited_predict(predict, new_predict, history, state, *, probe):
    value = finite(predict(history, state))
    if probe:
        repeated = finite(predict(history, state))
        alternate = (*history[:-1], 1.0 if history[-1] == 0.0 else 0.0)
        finite(predict(alternate, state))
        interleaved = finite(predict(history, state))
        fresh = finite(new_predict()(history, state))
        if not value == repeated == interleaved == fresh:
            raise PredictionDependsOnEarlierCall
    return value


def main(output):
    operation = sys.argv[1]
    start_index = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    flags = sys.argv[3:]
    if flags and flags != [COMPLIANCE_VERSION]:
        raise ValueError("Unknown worker contract version")
    strict = bool(flags)
    version = {"compliance": COMPLIANCE_VERSION} if strict else {}
    def load_candidate():
        return runpy.run_path(str(INPUT / "candidate.py"))

    def new_predict():
        return load_candidate()["predict"]

    candidate = load_candidate()
    if not callable(candidate.get("fit")) or not callable(candidate.get("predict")):
        raise ValueError("Candidate must define fit and predict")
    if operation == "fit":
        request = load(INPUT / "training.json")
        state = candidate["fit"](tuple(request["recordings"]), request["seed"])
        emit(output, {"state": state, **version})
    else:
        predict = candidate["predict"]
        state = load(INPUT / "state.json")
        if strict:
            state = read_only(state)
        history = deque(maxlen=MAX_HISTORY)
        emit(output, {"ready": True, **version})
        for index, frame in enumerate(sys.stdin):
            history.append(finite(json.loads(frame)))
            if index < start_index:
                emit(output, {"primed": True})
            else:
                if strict:
                    value = audited_predict(predict, new_predict, tuple(history), state,
                                            probe=(index - start_index) % PROBE_INTERVAL == 0)
                else:
                    value = finite(predict(tuple(history), state))
                emit(output, {"value": value})


if __name__ == "__main__":
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1) as protocol:
        with open(os.devnull, "w", encoding="utf-8") as discard:
            os.dup2(discard.fileno(), sys.stdout.fileno())
            os.dup2(discard.fileno(), sys.stderr.fileno())
            try:
                main(protocol)
            except BaseException as error:
                emit(protocol, {"error": type(error).__name__})
                raise SystemExit(1) from None
