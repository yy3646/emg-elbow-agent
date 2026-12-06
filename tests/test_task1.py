import math

import pytest

from emg_experiments.adapters import FitRequest
from emg_experiments.data import TrainingRecording, checkpoint_hash
from emg_experiments.task1 import create_binding


def _recording(length, phase):
    emg = tuple(math.sin(index / 20 + phase) for index in range(length))
    return TrainingRecording(emg, tuple(25 + value * 12 for value in emg))


@pytest.mark.parametrize(("kind", "model"), [("fixed", "tcn"), ("tools", "ridge")])
def test_real_toolkit_binding_saves_and_reloads_on_common_grid(tmp_path, kind, model):
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    binding = create_binding()
    train = [_recording(530, 0)]
    validation = [_recording(540, 1)]
    if kind == "fixed":
        request = FitRequest(1, 42, kind, history=64)
    else:
        steps = binding.registry.pipeline([
            {"id": "rms", "tool": "rms", "source": "train", "params": {"rms_width": 16}},
            {"id": "scaled", "tool": "scaling", "source": "rms", "params": {}},
            {"id": "windows", "tool": "windowing", "source": "scaled", "params": {"history": 64}},
            {"id": "model", "tool": "ridge", "source": "windows", "params": {"alpha": 1.0}},
        ])
        request = FitRequest(1, 42, kind, steps=steps)
    assert binding.inspect(train, 5).sample_count == 530
    checkpoint = binding.fit(request, train, tmp_path, 60, validation=validation)
    assert checkpoint.path.name == "model.joblib"
    assert checkpoint_hash(checkpoint.path) == checkpoint.sha256
    assert checkpoint.metadata["model"] == model
    assert checkpoint.metadata["angle_unit"] == "degrees"
    assert checkpoint.metadata["raw_history_samples"] == (64 if kind == "fixed" else 79)
    if kind == "tools":
        assert checkpoint.metadata["configuration"]["order"] == "rms-scale"

    restored = create_binding().predict(checkpoint, validation[0].emg, start_index=511, max_history=512, timeout_s=20)
    assert restored.shape == (29,)
    assert np.isfinite(restored).all()
    with pytest.raises(ValueError, match="index-511"):
        binding.predict(checkpoint, validation[0].emg, start_index=0, max_history=512, timeout_s=20)
