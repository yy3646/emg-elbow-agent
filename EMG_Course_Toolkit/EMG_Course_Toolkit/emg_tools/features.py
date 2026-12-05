"""Sample-index features. Each function operates on a single recording."""
import numpy as np
from sklearn.preprocessing import StandardScaler

MAX_HISTORY = 512
FIRST_SCORE = MAX_HISTORY - 1


def trailing_rms(x, width):
    if isinstance(width, (bool, np.bool_)) or not isinstance(width, (int, np.integer)):
        raise ValueError("RMS width must be an integer number of samples")
    if not 1 <= width <= len(x):
        raise ValueError("RMS width must fit the recording")
    power = np.r_[0.0, np.cumsum(np.square(x, dtype=np.float64))]
    stop = np.arange(1, len(x) + 1)
    start = np.maximum(0, stop - width)
    return np.sqrt(np.maximum(0, power[stop] - power[start]) / (stop - start)).astype(np.float32)


def fit_scaler(training_arrays):
    scaler = StandardScaler()
    for x in training_arrays:
        scaler.partial_fit(np.asarray(x).reshape(-1, 1))
    return scaler


def standardize(x, scaler):
    return scaler.transform(x.reshape(-1, 1)).ravel().astype(np.float32)


def window_view(x, history):
    if not 1 <= history <= min(MAX_HISTORY, len(x)):
        raise ValueError("Invalid history or recording too short")
    return np.lib.stride_tricks.sliding_window_view(x, history)


def scored_indices(length):
    if length <= FIRST_SCORE:
        raise ValueError("Recording too short for the common evaluation grid")
    return np.arange(FIRST_SCORE, length)


def apply_steps(x, fitted_steps):
    for name, parameter in fitted_steps:
        if name == "scale":
            x = standardize(x, parameter)
        elif name == "rms":
            x = trailing_rms(x, parameter)
        else:
            raise ValueError(f"Unknown fitted step: {name}")
    return x


def fit_steps(training_arrays, order, rms_width):
    """Fit an ordered feature pipeline using only training recordings."""
    if order not in {"raw", "scale", "rms", "rms-scale", "scale-rms"}:
        raise ValueError("Unknown feature order")
    names = [] if order == "raw" else order.split("-")
    if ("rms" in names) != (rms_width is not None):
        raise ValueError("Specify an RMS width exactly when the pipeline includes RMS")
    arrays = list(training_arrays)
    steps = []
    for name in names:
        parameter = fit_scaler(arrays) if name == "scale" else rms_width
        step = (name, parameter)
        arrays = [apply_steps(x, [step]) for x in arrays]
        steps.append(step)
    return steps
