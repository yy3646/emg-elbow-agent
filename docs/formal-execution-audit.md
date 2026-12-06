# Formal v4 execution audit

The audit amendment preserves the two qualified model IDs, three seeds, counterbalanced 36-slot order, 60-minute slot budget, decision and fit counts, retrieval limits, $90 approval, and Tasks 4–5 owner approval. It changes execution enforcement and accounting. Use a new audited freeze and retain the preceding freezes and every pilot archive.

## Compute and data boundaries

Formal training and prediction share a one-CPU, 4 GiB, 128-process/task ceiling and the same remaining wall-clock allowance. The operation ceiling is 3,600 seconds and no operation can extend the slot deadline. Trusted Task 1 fit and per-recording inference run in killable Windows Job Object subprocesses with one-core affinity and one numerical thread. Generated Python runs in a Linux Docker container. Docker counts threads toward its PID limit, whereas Windows counts processes and limits CPU affinity. Host serialization, process startup, and Docker VM and pipe overhead remain part of measured wall time. The official dataset split, predictor inputs, and checkpoints are unchanged. Open code receives training inputs and targets for fit and only causal EMG for prediction. The container retains its non-root user, no network, read-only staged input, read-only root, and memory and process limits. There is no credential or data-directory mount.

The benchmark module uses all 24 training and six validation recordings. It uses the public recording lengths to generate synthetic test-shaped inputs and opens no official test data files. The native cases exercise the fixed TCN and the tool-selected ridge pipeline. The Docker cases include a negligible-compute protocol probe and the archived v4 closed-form and iterative SGD submissions. Timings cover startup, fit data marshaling, prediction communication, and compliance probes. Raw evidence lives under `experiment-runs/development/vertex-v4-resource-audit-*`. [Windows Job Object memory limits](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_extended_limit_information) · [Docker resource limits](https://docs.docker.com/engine/containers/resource_constraints/)

```powershell
$py = '.\.venv\Scripts\python.exe'
$image = 'sha256:1b8bb213bee4c37415faca47ba74144ac33b8f1ca5c014e86ab9547f1f9ff490'
& $py -B -m emg_experiments.benchmark_compute native --out .\experiment-runs\development\vertex-v4-resource-audit-native
& $py -B -m emg_experiments.benchmark_compute open --worker-image $image --out .\experiment-runs\development\vertex-v4-resource-audit-open
```

Choose fresh output directories when repeating these checks. The 60-minute cap is per slot. Larger predictors, additional decisions, and provider latency still consume that same deadline.

## Eligibility and review

- The controller counts each candidate submission against the three allowed fits. A detected hidden search, prohibited inference state or predictor input is a protocol violation. Preserve the submitted source, attempt journal, checkpoints if available, and costs. Mark the slot ineligible and stop it. Ordinary syntax, runtime, and finite-output failures remain failed attempts under the existing rules.
- Review every submitted open-code attempt in matrix and attempt order. Save the source hash, eligibility verdict, and a line-level rationale before seeing any held-out scores. Static inspection and sampled repeated-history checks cannot prove arbitrary Python does exactly one fit or is pure on every possible history. Task 6 scores after the eligibility record and the independent metric definitions are fixed. [Review procedure](open-code-review.md)
- Recorded use over a frozen request or cumulative token cap makes the slot ineligible. A pre-dispatch budget rejection or reaching the exact cap stops generation and may keep an otherwise eligible prior checkpoint. Retain actual usage and cost for both outcomes.

## Retrieval and billing

The original plan proposed six to eight full-text papers. The team-approved amendment adopted the entire nine-paper, 279-primary-source-chunk collection before the paired pilots. Index bytes, selection, and budgets remain pinned. A conditions have zero retrieval. B conditions must explicitly attribute every returned passage to a decision, or explain why it was rejected or unused. The runner records missing IDs and marks the slot ineligible if it ends with missing attribution. It never supplies a reason on the model's behalf.

Interrupted slots remain terminal. Reconciliation uses the recorded generation dispatch and receipt for each attempt, cross-checks the logical usage record, and avoids billing a retry or receipt twice. A known-zero or known nonzero cost can admit the next undispatched slot if the remaining cap permits. A generation dispatch without a matching usable receipt, mismatched usage, or malformed journal blocks further paid work. The local BM25 search is unbilled, including a Task 3 timeout. Keep the same config, report, working source and output directory when invoking the resume command.

## Targeted re-audit amendment

The old batch at `experiment-runs/formal-vertex-v4` started one slot, `model-2-rep-1-A2`. It was interrupted during locked inference and produced no final prediction CSV. The manifest still says `running`, and the external inventory records the interruption without changing that manifest. The other 35 slots were undispatched. The proposed replacement keeps all 36 original slots in their original order. The choice follows from completion status, before any assessment of performance.

The five old generation dispatches all have durable receipts. Their estimated gross charge is USD 0.01110. The replacement cap is USD 89.98890 under the same USD 90 overall approval. The corrected freeze checks the old evidence tree and recalculates its spending. The operator inventory is `experiment-runs/development/vertex-v4-pre-amendment-batch-inventory.json`.

The amendment corrects false positives based on fit-helper names and treats exceptions from the frozen local BM25 adapter as unbilled. For native work, Windows assigns the child and its descendants to a controller-owned job at process creation. The scheduler checks that job under the batch lock before dispatch. It blocks while another controller owns the native lease and drains any surviving job before proceeding after an interruption. The runtime, token, compute, scoring and model settings remain as previously approved. [Open-code review procedure](open-code-review.md) · [Windows Job Objects](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects)
