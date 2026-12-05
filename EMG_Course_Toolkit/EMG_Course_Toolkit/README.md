# EMG Course Toolkit

Estimate elbow angle from biceps electromyography (EMG) using ridge regression or a temporal convolutional network (TCN). This package plugs into the prepared course data directory containing `manifest.csv`, `train/`, `validation/`, and `test/`. It contains the Python tools for the agents and evaluator. All angles use degrees. History and RMS width use samples.

Install Python 3.10 or newer and run `python -m pip install -r requirements.txt` from this directory.

## Tool inventory

| Module | Origin | Tools and intended use |
| --- | --- | --- |
| `legacy_qc.py` | Extracted verbatim from `emg_imu_relation_processor_v4.py` | `fs_from_t`, `bandpass_emg`, `detect_emg_artifact`, `dilate_mask`, `interpolate_masked`. Offline quality control (QC) for signals with known timestamps in seconds. The filter expects sufficiently long, regularly sampled signals with a usable band above 20 Hz. |
| `features.py` | Adapted root-mean-square (RMS) features and scaling from the original processor and the scaler in `shadow_arm_agent_v2.py` | `trailing_rms`, `fit_scaler`, `standardize`, `window_view`, `fit_steps`, `apply_steps`. Fit the scaler on training samples. RMS uses current and past samples, with a shorter denominator at the start of a recording. |
| `data.py` | Added for the course CSV format | `read_split`, `inspect_recordings`. Check IDs, row counts, contiguous sample indices, finite values and per-recording EMG statistics. Prediction reads only EMG and sample indices on both validation and test splits. |
| `models.py`, `tcn.py` | Added for single-channel direct angle prediction | `fit_fixed`, `fit_candidate`, `predict_record`, `predictions`. Train a Ridge model or a causal dilated TCN and save the fitted feature pipeline together with the estimator. |
| `evaluation.py` | Added for the project comparison | `score`. Validate complete timestamp coverage, then report MAE, R² and direction agreement per recording, per load and overall. |

## Agent entry points

| Condition | Entry point | Choices |
| --- | --- | --- |
| A1 / B1 | `fit_fixed(train, validation, history, seed=seed)` | History of 64, 128, 256 or 512 samples. The experiment runner supplies the seed. |
| A2 / B2 | `fit_candidate(..., kind=..., history=..., order=..., rms_width=..., alpha=..., seed=...)` | Ridge or TCN, history, optional trailing RMS, and ordered preprocessing. Choose raw, scale, RMS, RMS then scale, or scale then RMS. Supply an RMS width in samples whenever RMS is selected. Supply alpha only for Ridge (default 1.0). |
| A3 / B3 | Custom code producing the same predictions table | Return `recording_id,sample_index,predicted_angle`. The official scorer enforces the common evaluation grid. |

A and B use the same numerical tools. The separate experiment runner controls paper access, enforces the training-attempt limit, locks the winning validation configuration and tracks API costs and elapsed time. Keep the official test-target directory accessible only to the final evaluator during formal runs.

## Run a candidate

Replace `../data` below with the path to the prepared dataset. Supply a fresh output directory per candidate.

```bash
python -m emg_tools --data ../data inspect --split train
python -m emg_tools --data ../data fit --model fixed --history 128 --seed 42 --out runs/fixed/model.joblib
python -m emg_tools --data ../data predict --split validation --checkpoint runs/fixed/model.joblib --out runs/fixed/validation.csv
python -m emg_tools --data ../data score --split validation --predictions runs/fixed/validation.csv --out-dir runs/fixed/validation_scores
```

One option for A2 and B2 uses a training-set scaler followed by a trailing RMS feature and Ridge regression.

```bash
python -m emg_tools --data ../data fit --model ridge --order scale-rms --rms-width 16 --history 64 --alpha 1 --out runs/ridge/model.joblib
```

After locking a checkpoint, the evaluator can repeat the predict and score commands with `--split test` and fresh output paths. Load only checkpoints produced by your own runs. The score directory contains `overall.csv`, `per_load.csv`, and `per_recording.csv`.

## Fixed implementation choices

- Each input window belongs to one recording. Its label is the angle at the final sample. The training stride is 16 samples. For an RMS width of W and a feature history of H, a full prediction can depend on H + W − 1 raw samples. Both predictors generate a value at every common evaluation timestamp, starting at zero-based index 511. This aligns all four history lengths.
- The TCN uses four 16-channel convolutions with kernel size 3 and dilations 1, 2, 4, 8. The model combines the last local feature with the mean of the local features inside the window. Training standardizes angle labels with training-window statistics and converts predictions back to degrees. Adam uses a learning rate of 0.001 and batches of 128 for up to 12 epochs. Stop after three consecutive epochs without improvement and restore the lowest recording-averaged validation MAE checkpoint.
- Ridge uses the lagged samples of the selected feature as predictors. Only training recordings determine fitted parameters. Load, participant ID and test angles are excluded from inference.
- Each recording has equal weight in the overall and per-load means. Direction agreement compares the signs of consecutive one-sample angle changes, including zero as a third category. Undefined per-recording R² is reported as missing and excluded from the R² mean. Direction agreement is a fraction from 0 to 1. Use the same rule across all six conditions.
- The prepared data do not specify a sampling frequency. The official pipeline measures history and RMS width in samples. Keep the historical zero-phase filtering, trial-wide transient thresholds and two-sided interpolation in offline QC.

## Verification

Run `python -m unittest discover -s tests -v` from this directory. The tests cover causal RMS and window alignment, dense TCN inference at every supported history, prediction grid validation, label-free inference, and invalid model arguments. Both Ridge and the fixed TCN have completed training on all 24 training recordings, checkpoint reload, prediction and scoring on all 6 validation recordings.
