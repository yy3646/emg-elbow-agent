"""Fit course models on training data and select checkpoints on validation data."""
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .features import apply_steps, fit_steps, scored_indices, window_view

HISTORY_MENU = (64, 128, 256, 512)


@dataclass
class AngleModel:
    kind: str
    history: int
    steps: list
    estimator: object
    target_mean: float = 0.0
    target_std: float = 1.0


def training_windows(records, steps, history, stride=16):
    windows, angles = [], []
    for r in records:
        if r.y is None:
            raise ValueError("Training requires angle labels")
        signal = apply_steps(r.x, steps)
        windows.append(window_view(signal, history)[::stride])
        angles.append(r.y[history - 1::stride])
    return np.concatenate(windows), np.concatenate(angles)


def predict_record(model, x):
    indices = scored_indices(len(x))
    signal = apply_steps(x, model.steps)
    if model.kind == "ridge":
        windows = window_view(signal, model.history)
        values = np.concatenate([model.estimator.predict(windows[group - model.history + 1])
                                 for group in np.array_split(indices, (len(indices) + 4095) // 4096)])
    else:
        import torch
        device = next(model.estimator.parameters()).device
        model.estimator.eval()
        with torch.no_grad():
            series = torch.as_tensor(signal, device=device)[None, :]
            values = model.estimator(series)[0, indices[0] - model.history + 1:].cpu().numpy()
        values = values * model.target_std + model.target_mean
    if len(values) != len(indices) or not np.isfinite(values).all():
        raise ValueError("Invalid predictions")
    return indices, values


def predictions(model, records):
    frames = []
    for r in records:
        idx, values = predict_record(model, r.x)
        frames.append(pd.DataFrame(dict(recording_id=r.name, sample_index=idx, predicted_angle=values)))
    return pd.concat(frames, ignore_index=True)


def fit_candidate(training, validation, *, kind="tcn", history=128, rms_width=None,
                  order=None, alpha=None, seed=42):
    """Fit one candidate. Both sets contain complete, disjoint labeled recordings."""
    if kind not in {"tcn", "ridge"} or history not in HISTORY_MENU:
        raise ValueError("Unknown model or history")
    if not training or not validation or {r.name for r in training} & {r.name for r in validation}:
        raise ValueError("Separate training and validation recordings are required")
    if any(r.y is None or len(r.y) != len(r.x) for r in [*training, *validation]):
        raise ValueError("Each development recording requires one angle per EMG sample")
    if alpha is not None:
        if kind != "ridge":
            raise ValueError("Only ridge accepts alpha")
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("Ridge alpha must be finite and nonnegative")
    if order is None:
        order = "scale" if rms_width is None else "rms-scale"
    steps = fit_steps((r.x for r in training), order, rms_width)
    x, y = training_windows(training, steps, history)
    if kind == "ridge":
        return AngleModel(kind, history, steps, Ridge(alpha=1.0 if alpha is None else alpha).fit(x, y))
    import torch
    from .tcn import AngleTCN
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    net = AngleTCN(history).to(device)
    model = AngleModel(kind, history, steps, net, float(y.mean()), max(float(y.std()), 1e-6))
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    x = torch.from_numpy(x)
    target = torch.from_numpy((y - model.target_mean) / model.target_std)
    rng = torch.Generator().manual_seed(seed)
    best_mae, best_state, stale = float("inf"), None, 0
    for _ in range(12):
        net.train()
        for batch in torch.randperm(len(x), generator=rng).split(128):
            opt.zero_grad()
            estimate = net(x[batch].to(device))[:, 0]
            loss = torch.nn.functional.mse_loss(estimate, target[batch].to(device))
            loss.backward()
            opt.step()
        errors = []
        for r in validation:
            idx, values = predict_record(model, r.x)
            errors.append(np.abs(values - r.y[idx]).mean())
        mae = float(np.mean(errors))
        if mae < best_mae:
            best_mae, best_state, stale = mae, deepcopy(net.state_dict()), 0
        else:
            stale += 1
            if stale >= 3:
                break
    if best_state is None:
        raise ValueError("No finite validation checkpoint")
    net.load_state_dict(best_state)
    net.cpu().eval()
    return model


def fit_fixed(training, validation, history, *, seed=42):
    """Scheme 1. The runner supplies the seed. The agent selects only history."""
    return fit_candidate(training, validation, kind="tcn", history=history, seed=seed)
