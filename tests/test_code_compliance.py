import pytest

from emg_experiments.compliance import CodeComplianceError, check_source, fit_review_hints
from emg_experiments.data import TrainingRecording
from emg_experiments.evidence import read_json
from emg_experiments.worker import DockerWorker, WorkerUnavailable
from worker.runner import PredictionDependsOnEarlierCall, audited_predict


EIGHT_FITS = """
def fit_one(recordings, alpha):
    return sum(recordings[0]['angles']) / (3 + alpha)

def fit(recordings, seed):
    options = [fit_one(recordings, alpha) for alpha in range(8)]
    return {'value': max(options), 'internal_fits': len(options)}

def predict(history, state):
    return state['value']
"""

COUNTER = """
def fit(recordings, seed):
    return {'counter': 0}

def predict(history, state):
    state['counter'] += 1
    return state['counter']
"""

SINGLE_MODEL = """
import random

def optimizer_step(weights, xs, ys):
    for x, y in zip(xs, ys):
        weights[0] += 0.03 * x * (y - weights[0] * x)

def fit(recordings, seed):
    rng = random.Random(seed)
    weights = [rng.random()]
    for epoch in range(8):
        for row in recordings:
            optimizer_step(weights, row['emg'], row['angles'])
    return {'weights': weights}

def predict(history, state):
    return state['weights'][0] * history[-1]
"""

TRAINING = (TrainingRecording((1.0, 2.0, 3.0), (5.0, 6.0, 7.0)),)


def test_eight_epoch_sgd_eligibility_is_independent_of_helper_name():
    update = SINGLE_MODEL.replace("optimizer_step", "update_record")
    train = SINGLE_MODEL.replace("optimizer_step", "train_record")
    check_source(update)
    check_source(train)
    assert not fit_review_hints(update)
    assert any("training-style helper call" in hint for hint in fit_review_hints(train))


@pytest.fixture(scope="module")
def compliance_worker():
    worker = DockerWorker(image="emg-experiment-worker:formal-audit", timeout_seconds=30, strict_compliance=True)
    try:
        worker.preflight()
    except WorkerUnavailable as error:
        pytest.skip(str(error))
    return worker


def test_one_submission_cannot_run_eight_fits(compliance_worker, tmp_path):
    for code in (EIGHT_FITS, EIGHT_FITS.replace("fit_one", "candidate")):
        with pytest.raises(CodeComplianceError, match="Independent candidate selection"):
            compliance_worker.fit(code, TRAINING, tmp_path / "model", seed=4205)
    assert not (tmp_path / "model").exists()


def test_three_identical_histories_never_return_a_stateful_counter(compliance_worker, tmp_path):
    artifact = tmp_path / "model"
    compliance_worker.fit(COUNTER, TRAINING, artifact, seed=4205)
    with pytest.raises(CodeComplianceError, match="read-only fitted state"):
        compliance_worker.predict(artifact, [0.0] * 514, start_index=511)
    assert read_json(artifact / "state.json") == {"counter": 0}


def test_seeded_epochs_remain_one_model_and_identical_predictions_are_stable(compliance_worker, tmp_path):
    results = []
    for name in ("update_record", "train_record"):
        artifact = tmp_path / name
        compliance_worker.fit(SINGLE_MODEL.replace("optimizer_step", name), TRAINING, artifact, seed=4205)
        state = read_json(artifact / "state.json")
        values = compliance_worker.predict(artifact, [2.0] * 514, start_index=511)
        assert values[0] == values[1] == values[2] > 0.0
        results.append((state, values))
    assert results[0] == results[1]


@pytest.mark.parametrize(("snippet", "reason"), [
    ("global counter\n    counter += 1\n    return counter", "Global and nonlocal"),
    ("predict.counter = 1\n    return predict.counter", "Persistent namespace"),
    ("return math.__dict__['sin'](0)", "introspection"),
    ("import math\n    return math._internal", "introspection"),
    ("import statistics\n    return statistics.sys", "external state"),
    ("from statistics import sys\n    return 0.0", "allowlist"),
    ("import time\n    return time.monotonic()", "allowlist"),
    ("import random as rnd\n    return rnd.random()", "randomness"),
])
def test_source_gate_rejects_known_impure_patterns(snippet, reason):
    code = f"def fit(recordings, seed): return {{}}\ndef predict(history, state):\n    {snippet}"
    with pytest.raises(CodeComplianceError, match=reason):
        check_source(code)


def test_parameter_and_selection_names_alone_are_advisory():
    code = """
def fit(recordings, seed):
    best_loss = float('inf')
    for alpha in (0.1, 0.2):
        weights = [0.0]
        loss = abs(sum(weights) - alpha)
        if loss < best_loss:
            best_loss = loss
    return {'weights': weights}

def predict(history, state): return 0.0
"""
    check_source(code)
    assert any("parameter-like names and selection signals" in hint for hint in fit_review_hints(code))


def test_aggregating_recording_statistics_before_one_fit_is_not_a_sweep():
    check_source("""
def per_record_label_max(recordings, index):
    return max(recordings[index + 1]['angles'])

def fit(recordings, seed):
    limits = [per_record_label_max(recordings, index) for index in range(len(recordings) - 1)]
    return {'upper_bound': max(limits)}

def predict(history, state):
    return state['upper_bound']
""")


def test_runtime_probe_checks_independence_from_prior_history():
    def new_predict():
        prior = None

        def value(history, state):
            nonlocal prior
            output = history[-1] if prior in (None, history) else prior[-1]
            prior = history
            return output

        return value

    history = (1.0,) * 512
    inference = new_predict()
    assert inference(history, {}) == inference(history, {})
    with pytest.raises(PredictionDependsOnEarlierCall):
        audited_predict(inference, new_predict, history, {}, probe=True)


def test_runtime_probe_compares_to_fresh_module_without_previous_calls():
    with pytest.raises(PredictionDependsOnEarlierCall):
        audited_predict(lambda history, state: 2.0, lambda: (lambda history, state: 1.0), (0.0,) * 512, {}, probe=True)
