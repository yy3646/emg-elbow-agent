import subprocess

import pytest

from emg_experiments.data import TrainingRecording
from emg_experiments.worker import DockerWorker, WorkerError, WorkerTimeout, WorkerUnavailable


@pytest.fixture(scope="module")
def worker():
    worker = DockerWorker(timeout_seconds=30)
    try:
        worker.preflight()
    except WorkerUnavailable as error:
        pytest.skip(str(error))
    return worker


TRAINING = (TrainingRecording((1.0, 2.0, 3.0), (5.0, 6.0, 7.0)),)


def test_container_exposes_only_staged_read_only_data_and_no_network(worker, tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-test-environment-value")
    monkeypatch.setenv("HTTPS_PROXY", "http://synthetic-test-environment-value.invalid:80")
    artifact = tmp_path / "selected"
    source = '''
import os
import socket
from pathlib import Path

def verify(files):
    assert set(os.listdir('/input')) == files
    assert not Path('/workspace').exists()
    assert not Path('/repo').exists()
    assert not Path('/var/run/docker.sock').exists()
    assert not Path('/input/test/targets').exists()
    assert not os.environ.get('GEMINI_API_KEY')
    assert not os.environ.get('HTTPS_PROXY')
    assert {name for _, name in socket.if_nameindex()} == {'lo'}
    try:
        with socket.create_connection(('192.0.2.1', 9), timeout=0.2):
            raise AssertionError('Network connection succeeded')
    except OSError:
        pass
    for path in ('/input/created', '/created'):
        try:
            Path(path).write_text('probe')
        except OSError:
            pass
        else:
            raise AssertionError('Read-only mount accepted a write')
    Path('/tmp/probe').write_text('scratch only')

def fit(recordings, seed):
    verify({'candidate.py', 'training.json'})
    assert type(recordings) is tuple and len(recordings) == 1
    assert set(recordings[0]) == {'emg', 'angles'}
    assert all(type(samples) is list for samples in recordings[0].values())
    return {'intercept': sum(recordings[0]['angles']) / 3}

def predict(history, state):
    verify({'candidate.py', 'state.json'})
    assert type(history) is tuple
    return state['intercept'] + history[-1]
'''
    worker.fit(source, TRAINING, artifact, seed=99)
    assert worker.predict(artifact, [1.0, 7.0]) == [7.0, 13.0]


def test_container_primes_history_to_coverage_and_resets_for_each_recording(worker, tmp_path):
    source = '''
def fit(recordings, seed):
    return {'window': 512}

def predict(history, state):
    assert len(history) == state['window']
    return history[0] + history[-1]
'''
    artifact = tmp_path / "selected"
    worker.fit(source, TRAINING, artifact, seed=99)
    prefix = [float(sample) for sample in range(512)]
    assert worker.predict(artifact, [*prefix, 11.0], start_index=511) == [511.0, 12.0]
    assert worker.predict(artifact, [*prefix, -4.0], start_index=511) == [511.0, -3.0]


def test_container_rejects_nonfinite_predictions(worker, tmp_path):
    source = "def fit(recordings, seed): return None\ndef predict(history, state): return float('nan')\n"
    artifact = tmp_path / "selected"
    worker.fit(source, TRAINING, artifact, seed=99)
    with pytest.raises(WorkerError, match="inside the container"):
        worker.predict(artifact, [1.0])


@pytest.mark.parametrize(("source", "kind", "hint"), [
    ("recordings[0]['angles'].sum()", "AttributeError", "sum(values)"),
    ("import emg_package_that_does_not_exist", "ModuleNotFoundError", "standard-library"),
    ("raise type('PrivateRawData', (Exception,), {})('private message')", "PredictorException", "signatures"),
])
def test_worker_reports_only_allowlisted_exception_class_and_phase(worker, tmp_path, source, kind, hint):
    from emg_experiments.worker import PredictorError

    code = f"def fit(recordings, seed):\n    {source}\ndef predict(history, state): return 0.0\n"
    with pytest.raises(PredictorError) as failure:
        worker.fit(code, TRAINING, tmp_path / "selected", seed=99)
    assert (failure.value.phase, failure.value.error_class) == ("fit", kind)
    assert hint in str(failure.value)
    assert "PrivateRawData" not in str(failure.value) and "private message" not in str(failure.value)


def test_container_timeout_stops_the_worker(worker, tmp_path, monkeypatch):
    source = '''
import time

def fit(recordings, seed):
    time.sleep(30)

def predict(history, state):
    return 0.0
'''

    names = []
    command = worker._command

    def capture_container(name, *args):
        names.append(name)
        return command(name, *args)

    monkeypatch.setattr(worker, "_command", capture_container)
    with pytest.raises(WorkerTimeout, match="time allowance"):
        worker.fit(source, TRAINING, tmp_path / "failed", seed=99, timeout_seconds=2)
    assert not (tmp_path / "failed").exists()
    running = subprocess.check_output(["docker", "ps", "-a", "--format", "{{.Names}}"], text=True).splitlines()
    assert names and set(names).isdisjoint(running)
