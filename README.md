# EMG Elbow Angle Estimation

Course project for Columbia University COMS E6998-007. We compare three levels of agent autonomy with and without literature retrieval for continuous elbow-angle estimation from biceps EMG.

## Project materials

- [Project plan (PDF)](docs/EMG_Agent_Project_Plan.pdf) and [editable Word version](docs/EMG_Agent_Project_Plan.docx)
- [Final Project Proposal (PDF)](docs/Original_Project_Proposal.pdf) — research objectives, agent workflow, and evaluation plan.
- [Seven-task project checklist](docs/EMG_Project_Checklist.png)
- [Dataset guide, split definitions, and source attribution](data/README.md)
- [Recording manifest](data/manifest.csv)

## Paper retrieval (step three)

The [paper retrieval package](paper_retrieval/README.md) uses the supplied
[literature pack](EMG_Literature_Pack/README.md)'s primary-source chunks and shared
BM25 search code. It saves a corpus snapshot for shared experimental runs and
provides an agent-facing search function with citation/provenance metadata and
query logs. See its README for build/search commands and the development corpus's
relationship to the externally chosen formal paper subset.

## Using the data

The prepared CSVs are available under `data/`. Use the 24 training recordings and 6 validation recordings for development. Reserve the 30 test recordings for final evaluation. The agent receives EMG history as input. Supply test targets only to the evaluator after predictions are finalized. The loading example in the dataset guide assumes that the working directory is `data/`.

The prepared data derive from [Toro-Ossaba and Tejada's EMG elbow dataset](https://doi.org/10.5281/zenodo.7946782), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the dataset guide for the transformations.

## Tasks 4 and 5 · agent experiments

Tasks 4 and 5 implement the agent-controlled fitting loop, training-only model qualification, validation-based checkpoint selection, and locked prediction export. The approved fresh four-way v2 batch compared Gemini 3.5 Flash (`gemini-3.5-flash`) and Gemini 3.8 Flash (`gemini-3.8-flash`) at seeds 4205, 7319, and 10837. Both models passed all three sessions of the training-only v4 pilot, meeting the two-of-three qualification rule. [Model qualification and pilot history](docs/model-selection.md)

| Conditions | Fitting options |
| --- | --- |
| A1 / B1 | Fixed temporal convolutional network with agent-selected history |
| A2 / B2 | Fixed TCN or registered training tools |
| A3 / B3 | Fixed TCN, registered tools, or submitted Python in a restricted Docker worker |

A conditions have no retrieval. B conditions use the same frozen nine-source BM25 index and record passage attribution. The controller chooses the checkpoint with the lowest recording-averaged validation MAE, with the earliest attempt breaking ties. It supplies only test EMG to the locked predictor. [Open-code review rules](docs/open-code-review.md)

All **36 of 36 formal runs were eligible** after a score-blind audit of run evidence, prediction coverage, and all 11 open-code submissions. The scheduler used nine fixed waves of four with up to two Docker-capable slots per wave. Each locked CSV has 800,910 rows over 30 recordings, starting at zero-based sample 511, with columns `recording_id,sample_index,predicted_angle`. Predictions are in degrees. Task 6 receives the locked files and joins them to evaluator-held targets by recording and sample to compute the predeclared metrics.

### Offline check on Windows

Run from the repository root in PowerShell. The demo uses generated inputs and a scripted provider. It requires no cloud credentials, formal data, or Docker. The reviewed Python subprocess exercises the fit and reload contract on those generated inputs. The Docker integration tests require a reachable Linux engine and an existing local worker image.

```powershell
py -3.13 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r .\requirements-experiments.txt
& $py -m pip install --index-url https://download.pytorch.org/whl/cpu torch
& $py -m pip install -r .\EMG_Course_Toolkit\EMG_Course_Toolkit\requirements.txt
$env:PYTHONPATH = (Resolve-Path -LiteralPath '.\EMG_Course_Toolkit\EMG_Course_Toolkit').Path
& $py -B -m pytest -q -rs -p no:cacheprovider tests .\EMG_Course_Toolkit\EMG_Course_Toolkit\tests `
    --deselect=tests/test_data_and_scheduler.py::test_manifest_keeps_official_whole_recording_split_and_never_opens_targets `
    --deselect=tests/test_data_and_scheduler.py::test_development_dataset_does_not_resolve_or_hash_any_test_path `
    --deselect=tests/test_data_and_scheduler.py::test_formal_freeze_hashes_only_allowlisted_test_inputs
$demoOut = '.\experiment-runs\synthetic-six-cell'
& $py -EB -m emg_experiments demo --worker reviewed-synthetic --out $demoOut
& $py -EB -m emg_experiments validate-artifacts --out $demoOut
```

### Reproduce the approved formal execution

Use a separate execution checkout extracted from the approved v2 source archive. Source verification covers the original documentation bytes as well as the code. The integration branch includes public documentation edits. Obtain the approved execution freeze, matching local configuration, qualification report, pinned worker image and environment, frozen retrieval index, authorized training and validation data, and test EMG inputs from the team. Keep evaluator targets outside the execution checkout and worker mounts. A new paid run requires separate spending approval and a fresh output directory.

| Approved artifact | SHA-256 |
| --- | --- |
| `vertex-v4-parallel-fresh-4-approved-v2.json` | `159e68c9beef1672ee38405303e87a31870c27e70ab27771e55ad91514975453` |
| `vertex-v4-parallel-fresh-4-source-v2.zip` | `0a2bc8c67ff8ddf28c4caabcf7bbdfc25e25c9b9d7cf0a5276a5959714a81f6f` |

Use the template to see the configuration schema. Run the four-way live preflight in an independent PowerShell terminal with Docker Desktop’s Linux engine. Resume an existing batch with the same approved freeze, digest, and output directory. [Sanitized configuration template](configs/emg-experiments.vertex-v4.example.json) · [Four-way preflight, launch and resume](docs/formal-parallel-launch.md)

## Task 6 · scoring and comparisons

The shared batch scorer evaluates the Tasks 4–5 locked exports against
evaluator-held targets using the existing toolkit evaluator. The
[metric specification](docs/task-6-metric-specification.md) records the agreed
MAE, R², three-way direction rule, equal recording weights, failure handling,
matched contrasts, and the OpenSim interval selected before scoring. The
existing A1/B1 fixed TCNs serve as references, as agreed for Task 6.

Run in an evaluator checkout with the authorized test targets present. Keep
the private handoff and fresh scoring output outside the source checkout. The command
requires a new output directory and makes no model API or training calls.

```bash
python -m pip install -r requirements-scoring.txt
python -B -m emg_scoring --handoff ../data --data data --out ../results/task6
python -B -m unittest discover -s tests -p 'test_task6_scoring.py' -v
```

Open `results.html` in the output directory for the comparison tables and
three figures. Seven CSV tables preserve individual runs, recording and load
scores, condition summaries, and paired differences with their sample SDs and
contributing counts. CSV direction values are fractions and runtimes are
seconds; the page and figures show percentages and minutes. All differences
are comparison minus reference. Negative MAE/cost/runtime differences favor
the comparison; positive R²/direction differences favor it.

`analysis_metadata.json` stores the metric specification and OpenSim
preselection before the first target read, and records target, prediction
manifest, dataset, and scorer identities with runtime package versions. The
scorer requires the frozen EMG input hashes and full prediction grid to
match. Failed slots remain in completion, cost, and runtime reporting; quality
comparisons use only complete matched pairs. Three repetitions support
descriptive comparisons for these two APIs and this dataset.

The completed [results snapshot](results/task6/results.html) includes the
comparison tables, figures, interpretation, and scoring provenance. This is
a copy of the original evaluator output, published with the Task 6 source at
the user's request. The raw handoff, prediction exports, and local environment
are not part of this snapshot. GitHub shows the HTML source; download the
results directory and open `results.html` locally to view the formatted page.
