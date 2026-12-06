# Task 6 scoring specification

Agreed in the project chat on December 6, 2026. This specification and the
OpenSim example below were recorded before opening test targets or computing
held-out scores. The basis is the project plan's measures and comparisons,
the Tasks 4–5 handoff's scoring contract, and the user's approval of the
definitions discussed in this chat.

## Population and alignment

Use the 36 ranks in the fresh four-way v2 handoff: two APIs, six conditions,
and three repetitions. Join predictions and evaluator-held angles by
`recording_id,sample_index`. Score all 30 official test recordings from
zero-based sample 511 through the last sample, inclusive. Angles are in
degrees. Require unique, complete keys and finite values. A malformed export
fails the whole run; do not silently drop samples or recordings.

For EMG input identity only, LF/CRLF transport conversion is permitted if
converting line endings reproduces the exact frozen SHA-256. Record the local
byte hash, frozen hash, and matching representation. Do not change any values.

## Metrics

For each recording, let `y` be the reference angles, `p` the predicted angles,
and `n` the number of scored samples.

- **MAE (primary):** `mean(abs(y - p))`, in degrees.
- **R²:** `1 - sum((y - p)**2) / sum((y - mean(y))**2)`. Use the reference
  mean from that recording's scored samples. Preserve negative values. If
  there are fewer than two samples or the reference is exactly constant,
  report NA for every method on that recording. Do not replace undefined
  values with zero or one.
- **Direction agreement:**
  `mean(sign(diff(y)) == sign(diff(p)))`. The signs are decreasing (-1),
  unchanged (0), and increasing (+1). Both unchanged is a match; unchanged
  versus movement is a mismatch. Include every adjacent pair within the
  covered interval: the first is sample 512 versus 511. The denominator is
  `n - 1`; there are no comparisons across recording boundaries. Use the
  exported angles, one-sample differences, and an exact zero threshold.
  Apply no smoothing, tolerance, rounding, or lag adjustment. Fewer than two
  samples gives NA. Save fractions in CSVs and display percentages in figures
  and comparison tables.

Average recording-level metrics equally across recordings, overall and
separately at 0, 1360, and 2270 g. Exclude only mathematically undefined metric
values and report their contributing recording counts. Do not pool samples
across recordings or compute R² after concatenating recordings.

## References and comparisons

The user selected the existing fixed TCN as the reference in place of a
separately evaluated historical hand-designed model. A1 is the reference for
A2 and A3; B1 is the reference for B2 and B3. These remain agent-selected
history lengths under a fixed TCN architecture. Do not add a duplicate
independent-baseline row or choose a reference based on held-out scores.

Within each API and matched repetition/seed, compare A2 and A3 with A1, B2
and B3 with B1, and B with A at each autonomy level. Compare the second API
minus the first API within each matched condition and repetition/seed.
Define every contrast as comparison minus reference. Negative MAE, cost,
and runtime differences favor the comparison; positive R² and direction
differences favor the comparison.

Show all individual runs. Summarize run scores and paired differences using
the arithmetic mean and sample standard deviation (`ddof=1`). One available
run gives an undefined standard deviation. Use only available matched pairs
for each contrast and report the pair count. With three repetitions, results
are descriptive; do not add significance tests or treat the 30 recordings as
30 independent agent repetitions.

## Completion, cost, and time

Retain all planned slots, including failed, ineligible, and pending ones, in
completion, cost, and time reporting. Completion means an eligible succeeded
run with a valid full prediction export. Failed runs have NA quality scores,
not invented zero scores. Each API/condition denominator is three.

Use the handoff's reconciled per-run gross USD estimates and wall-clock
seconds, including decisions, retrieval, training, validation, retries, and
locked inference. Do not substitute the sum of concurrent slot times for
batch wall time. Report historical aborted-batch cost separately from fresh
formal cost. Show actual out-of-pocket charges, local GPU hours, and shared
setup/rendering time only when recorded; otherwise label them unreported.
Keep pilot sessions separate from formal results.

## OpenSim example selected before scoring

To satisfy the plan's requirement to choose an example before reviewing
performance, select the first subject at zero load, `1_flex_test_0`, using
only the public test-input grid. Select the middle 2000 covered samples:
**28250 through 30249 inclusive**. The deterministic rule is
`start = 511 + (n_samples - 511 - 2000) // 2`, `end = start + 1999`.
The grid lists 57989 samples for this recording. Use this same interval for
every Task 7 comparison; do not select the model, seed, or interval by test
performance. Sampling frequency is unspecified, so the interval is defined
in samples. Rendering the OpenSim demonstration remains Task 7.

## Implementation and outputs

The batch scorer reuses `emg_tools.evaluation.score`. The required outputs
are run-, recording-, load-, and condition-level comparison tables; matched
contrast tables; figures showing quality, completion, cost, and runtime; and
the input/specification provenance needed to reproduce them. Keep generated
results and private handoff artifacts outside the source repository.
