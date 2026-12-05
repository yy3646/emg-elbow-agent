"""Offline QC utilities extracted from emg_imu_relation_processor_v4.py.

Use physical timestamps in seconds for filtering and artifact detection.
The zero-phase filter, full-trial thresholds and interpolation can use future samples.
These utilities are separate from the course prediction path.
"""

import numpy as np
from scipy import signal


def fs_from_t(t):
    d = np.diff(t)
    d = d[np.isfinite(d) & (d > 0)]
    if len(d) == 0:
        raise ValueError("Cannot estimate sampling rate")
    return 1.0 / np.median(d)


def dilate_mask(mask, n):
    if n <= 0:
        return mask.copy()
    ker = np.ones(2*n + 1)
    return signal.fftconvolve(mask.astype(float), ker, mode="same") > 0.5


def interpolate_masked(t, x, mask):
    x = np.asarray(x, float).copy()
    good = (~mask) & np.isfinite(x)
    if np.sum(good) < 2:
        return x
    x[mask] = np.interp(t[mask], t[good], x[good])
    return x


def bandpass_emg(t, raw, line_hz=60.0):
    fs = fs_from_t(t)
    x = raw - np.median(raw)
    hi = min(450.0, 0.45*fs)
    sos = signal.butter(4,[20/(fs/2),hi/(fs/2)],btype="band",output="sos")
    y = signal.sosfiltfilt(sos,x)
    if 0 < line_hz < fs/2:
        b,a = signal.iirnotch(line_hz,30.0,fs)
        y = signal.filtfilt(b,a,y)
    return y, fs


def detect_emg_artifact(t, filtered):
    """
    Conservative detector for isolated, very large transients only.

    A legitimate slow contraction may be sustained and large, so amplitude alone
    is not enough. We flag only samples that are extreme relative to the trial's
    own normal amplitude distribution, then expand the mask by +/-150 ms.
    """
    fs = fs_from_t(t)
    rect = np.abs(filtered)

    p95 = float(np.percentile(rect, 95))
    amp_threshold = max(8.0 * p95, 1e-12)

    jump = np.r_[0.0, np.abs(np.diff(filtered))]
    jump_p995 = float(np.percentile(jump, 99.5))
    jump_threshold = max(4.0 * jump_p995, 1e-12)

    raw_flag = (rect > amp_threshold) | (jump > jump_threshold)

    # Keep only short transient clusters (<0.5 s). Sustained high activation is
    # treated as physiology, not automatically as artifact.
    d = np.diff(np.r_[False, raw_flag, False].astype(int))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    transient = np.zeros_like(raw_flag)

    max_n = max(1, int(round(0.50 * fs)))
    for a, b in zip(starts, ends):
        if b - a <= max_n:
            transient[a:b] = True

    # Protect the 100 ms RMS and filtering neighborhood.
    transient = dilate_mask(transient, int(round(0.15 * fs)))
    return transient
