# Estimating elbow angle from biceps EMG

Use a single channel of raw biceps surface EMG to predict elbow flexion and extension angle throughout a movement. The dataset contains 60 recordings from 10 participants. Each participant performed the movement under three loads (0, 1360, and 2270 g). Each CSV contains one recording or, for the test set, one part of a recording.

## Files and splits

| Folder | Recordings | Contents |
| --- | ---: | --- |
| `train/` | 24 | Official training recordings for participants 1 through 8, with EMG and angle in the same file. |
| `validation/` | 6 | Official training recordings for participants 9 and 10, with EMG and angle in the same file. Use these to select models and settings. |
| `test/inputs/` | 30 | Official test recordings for all 10 participants. Each file contains the sample index and EMG input. |
| `test/targets/` | 30 | Reference angles for those same 30 test recordings. Each file has the same name, sample indices, and row count as its input file. |

Use `manifest.csv` to look up each recording's participant ID, load in grams, sample count, original file path, and paths to the input and target files.

## Columns

| Column | Meaning |
| --- | --- |
| `biceps_emg_raw` | Model input. Raw biceps EMG from column 1 of the original recording. |
| `elbow_angle` | Prediction target. Reference elbow angle estimated from inertial measurement units (IMUs), from column 5 of the original recording. |
| `sample_index` | Zero-based sample number within a recording. Use it with the recording ID to align predictions and targets. The source record does not specify a sampling rate, so this package uses sample indices as its time base. |

## Loading and evaluating a model

Extract the archive and run the following from the directory that contains `manifest.csv`.

```python
import pandas as pd

recording = pd.read_csv("train/1_flex_train_0.csv")
X = recording[["biceps_emg_raw"]]
y = recording["elbow_angle"]
```

Build each EMG window within a single recording. For a model that estimates angle at the end of a window, use the reference angle at its final sample as the training target.

Fit preprocessing and model parameters on the training split, and select settings on the validation split. Once the settings are fixed, you may refit on both splits. Generate final predictions from `test/inputs/`, then score them against the matching files in `test/targets/`. The official test split measures performance on additional recordings from the same participants. For an OpenSim comparison, align the reference, baseline, and revised predictions by recording ID and sample index.

## Source and preparation

Toro-Ossaba, A., and Tejada, J. C. (2023). *EMG elbow dataset* (version 1.0). [Zenodo](https://doi.org/10.5281/zenodo.7946782).

The source dataset is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original ZIP has MD5 checksum `4e947502b311de4ccc3999f082a79051`.

This package selects the raw biceps channel and reference elbow angle from the flexion and extension recordings. It preserves the original sample order, decimal precision, and angle convention, adds CSV headers and sample indices, creates a validation split from the official training recordings, and separates the official test inputs from their targets. The original archive also includes additional EMG channels, forearm rotation recordings, and participant metadata.
