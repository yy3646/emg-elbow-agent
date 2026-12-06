# Parallel formal execution amendment

Set `$env:EMG_FROZEN_CHECKOUT` to the absolute path of the reviewed execution checkout before using these examples. Use the matching archive and execution bindings for historical reproduction. For historical archive examples, set `$env:EMG_ORIGINAL_CHECKOUT` to the path of the preserved serial checkout.

The general execution and migration rules below document the earlier policy. Use the current four-way guide for calibrated admission thresholds, continuous monitoring, and launch commands. [Four-way preflight and launch](formal-parallel-launch.md)

The scheduler uses the original formal v4 design and dispatch ranks. Each wave contains two adjacent pairs matched on condition, seed, and repetition. Concurrency defaults to one. At concurrency two, the two model slots of each pair can run together. At concurrency four, both pairs in the wave can run together. Once a wave starts, subsequent waves wait until it finishes. A continuation keeps the same wave membership and skips previously dispatched ranks.

| Wave | Original ranks | First pair | Second pair | Docker-capable slots |
| ---: | --- | --- | --- | ---: |
| 1 | 1–4 | A2, rep 1 | B1, rep 1 | 0 |
| 2 | 5–8 | B3, rep 1 | A1, rep 1 | 2 |
| 3 | 9–12 | A3, rep 1 | B2, rep 1 | 2 |
| 4 | 13–16 | A1, rep 2 | A3, rep 2 | 2 |
| 5 | 17–20 | B2, rep 2 | B3, rep 2 | 2 |
| 6 | 21–24 | A2, rep 2 | B1, rep 2 | 0 |
| 7 | 25–28 | B3, rep 3 | A1, rep 3 | 2 |
| 8 | 29–32 | A3, rep 3 | A2, rep 3 | 2 |
| 9 | 33–36 | B2, rep 3 | B1, rep 3 | 0 |

Record concurrency, execution mode, wave and rank, actual starts and elapsed times, native core assignments, admitted host and Docker capacity, provider queue and 429 events, and terminal status. `parallel_dispatches.json` is the coordinator's durable record of admissions and reservations. The root `events.jsonl` records drains and refused cohorts. The conditional tool set, frozen prompts, seeds, model IDs, training bounds, access to the pinned literature index, inference interface, and code-review rules carry forward from the serial experiment. The worker still has one CPU, 4 GiB and a 128-process or task ceiling. The 3,600-second slot clock continues through provider waits and compute. Admission waits happen before dispatch.

## Capacity and planning estimates

Admission checks separate Windows physical memory and commit. It reserves the full 4 GiB compute ceiling on both axes, plus 1,024 MiB physical and 2,304 MiB commit per controller, including the measured frozen dataset and export buffers. Host reserves are 4 GiB physical and 6 GiB commit. The already-loaded coordinator and WSL VM reduce live availability, so admission adds only 256 MiB for coordinator growth and, on Docker-capable waves, 512 MiB physical and 768 MiB commit for additional VM overhead. Docker independently needs 2 GiB guest headroom plus 4 GiB per Docker-capable slot, sufficient guest vCPUs, and an idle container set. Run the local check after background activity settles.

| Concurrency | Host admission floor, native physical / commit | Host admission floor, Docker physical / commit | Docker guest requirement |
| ---: | --- | --- | --- |
| 1 | 9,472 / 12,800 MiB | 9,984 / 13,568 MiB | 6 GiB and 1 vCPU |
| 2 | 14,592 / 19,200 MiB | 15,104 / 19,968 MiB | 10 GiB and 2 vCPUs |
| 4 | 24,832 / 32,000 MiB | 25,344 / 32,768 MiB | 10 GiB and 2 vCPUs |

The historical audit measured roughly 8.1 minutes for fixed TCN locked inference and 19.1 minutes for Docker closed-form locked inference using synthetic test-shaped inputs. Representative staged measurements, their limits, and the funded execution alternatives are in the [capacity report](formal-parallel-capacity.md). Additional attempts, provider waits, and resource contention can increase elapsed time. At two and four slots, the per-slot deadline permits up to 18 and nine hours of cumulative cohort time, respectively, plus time between cohorts. [Formal v4 execution audit](formal-execution-audit.md)

On Windows the native compute workers use distinct physical cores of a common efficiency class when the topology can be verified. The allocator prefers the class of the lowest available logical CPU used by the serial controller, subject to the same-core-class and spare-core admission checks. Multislot admission leaves a physical core available to the host. The Docker quota limits each Linux container to one guest CPU. The hypervisor and Windows can still schedule that guest CPU, controller work and system services on the native cores. CPU cache, memory bandwidth, VM and pipe throughput, and disk contention also remain shared. Nominal system RAM and a larger page file cannot establish the live physical-memory gate. Resource refusal stops admission for a later resume. Keep resource settings as recorded in the reviewed execution freeze.

The isolated scheduler admits at most one Vertex model RPC at a time for the frozen project fingerprint. This covers token counting, generation, access probes and individual retries by participating isolated processes. A wait for admission consumes the applicable request and slot deadlines. The gate releases before retry backoff. Each confirmed HTTP 429 still permits up to three additional attempts at 1, 2 and 4 seconds with the frozen jitter and server-hint rules. The local project gate cannot coordinate clients outside the isolated lock root or on another machine. Coordinate the project usage window before formal launch.

## Scientific decision before scoring

Treat serial and parallel as execution regimes in an amendment approved before any held-out scores are inspected. Pairing and frozen ranks protect the design against changing slot membership or choosing on performance. They cannot randomize the serial-to-parallel cutoff. Early repetitions, conditions, time of day, and model versions can be correlated with execution regime. Simultaneous provider requests can make one model wait longer or exhaust its deadline selectively. Native and guest load can alter the number of attempts completed, even with identical compute ceilings. A model's chosen candidate can change if it gets fewer decisions or fits.

Evaluate the amendment with execution evidence only before scoring. Examine resource and admission logs, API queue waits, 429s, missing receipts, timeouts, successful fit and decision counts, and matched-pair completion by condition, model, repetition and regime. Record all 36 dispositions in the planned denominator. Track a pair split across the switch as mixed. Keep the frozen open-code review and Task 6 metric-definition sequence. Predefine the pooled analysis and sensitivity reports for same-regime complete pairs and regime-specific summaries, with the planned missingness treatment. The regime comparison is observational and may be underpowered. Preserve all eligible serial successes and all failed or interrupted evidence irrespective of either validation or test performance. [Open-code review procedure](open-code-review.md)

Use a continuation only if the owner and evaluator accept those limits and approve the amendment before scoring. Predefine the operational criteria for a pause or fresh run. Repeated resource violations, sustained provider throttling that changes effective opportunity, or regime-associated attrition that undermines the planned matched comparisons warrant a halt and review. A single regime on a fresh batch is the alternative if these issues cannot be resolved or if the serial-to-parallel cutoff is too confounded to support the intended claims. Use a single approved concurrency for that batch and publish the serial evidence separately. A fresh protocol requires separate approval, verified available credit and explicit accounting for all earlier charges covered by the $90 approval. Keeping the current serial batch to completion remains the direct way to finish the original protocol.

## Held-out boundary

The isolated manifest has 30 test recordings. All 30 corresponding inputs have exactly the header `sample_index,biceps_emg_raw`. None of the 30 manifest-declared test target paths exists in this checkout. The workspace filename scan found the inputs as the only matches to the target basenames. The data tree had no reparse points. The inspection used manifest metadata, file existence and EMG headers. The worker binds a separate read-only staging directory at `/input`, with training recordings for fit or candidate and fitted state for inference. Prediction EMG arrives over the worker protocol. The data tree and evaluator files are outside the worker mount.

## Prepare an approved continuation

These steps are for a future approved changeover. The currently running serial batch is independent of the isolated preparation.

1. Have the owner approve the execution amendment, chosen concurrency, stop rule, paired analysis and missingness treatment. Record the approval reference and confirm available course credit. Lock the eligibility and analysis rules before inspecting test scores. Check that the rate card still covers the intended execution dates.
2. Let the original batch complete if the owner elects to finish the original protocol. To switch mid-batch, the original operator must explicitly authorize an interruption and stop dispatch from the original foreground console. The current serial coordinator has no drain command and offers no guaranteed gap between slots. A console interruption can therefore leave one slot started. Preserve its evidence and treat that slot as terminal interrupted after its process and owned workers have stopped. Verify release of the original scheduler lock, confirm no native job or named worker from that run is still active, and reserve the original output path against a serial restart. Do not remove lock files or kill all Python or Docker workloads.
3. Copy the stopped serial batch and earlier archived batch evidence into fresh isolated directories. Preserve the original prior and serial freezes, run manifests, event journals, checkpoints, predictions, rank order, and billing records. Leave the original directories in place. The copy must exclude private evaluator materials and stay separate from the new output directory.
4. Reconcile every started slot from its durable generation dispatch and receipt pairs. Confirm closed attempts and distinguish known zero from unknown. Include all earlier billable events, including failed and interrupted runs and the earlier amended-out batch. Verify outstanding records against course Cloud Billing. An unresolved, malformed, or contradictory receipt blocks authorization. Preserve any signed billing reconciliation alongside the archive and retain the underlying events. If the planner still blocks, resolve the discrepancy before planning further. Do not edit prior manifests, guess a zero charge, or remove events.
5. Run the offline planner with an explicit approval reference. Compare its retained, interrupted and undispatched ranks to the stopped serial artifacts. Confirm future reservations plus reconciled gross spend fit within the original $90. The execution freeze binds the plan inputs and archive provenance. The separate source archive binds the isolated implementation. Keep both alongside the original serial freeze and snapshot.
6. Launch with the reviewed execution freeze and its SHA-256. The coordinator holds the lock of the named original output while it runs. An unmodified legacy controller pointed at a different output cannot participate in that lock. The operator must keep the original logical batch stopped on every other system and serial output path.

## Windows PowerShell

Run from the isolated checkout root in the Windows session with the frozen isolated environment, course ADC and access to the already pinned Linux worker image. In the examples, `$serialEvidence` and `$priorEvidence` are reserved destinations for future approved migration, and the config and qualification report are verified inputs. Use fresh paths for each reviewed execution freeze and proposed formal output.

```powershell
Set-Location -LiteralPath $env:EMG_FROZEN_CHECKOUT
$py = '.\.venv\Scripts\python.exe'
$cfg = '.\configs\experiments.formal-v4-reaudit.local.json'
$pilotReport = '.\experiment-runs\pilot-vertex-v4\pilot_report.json'
$original = (Resolve-Path -LiteralPath $env:EMG_ORIGINAL_CHECKOUT).Path
$originalSerial = Join-Path $original 'experiment-runs\formal-vertex-v4-reaudit'
$serialEvidence = '.\experiment-runs\formal-vertex-v4-serial-archive'
$priorEvidence = '.\experiment-runs\formal-vertex-v4'
$out = '.\experiment-runs\formal-vertex-v4-parallel-continuation'
$executionFreeze = '.\experiment-runs\development\vertex-v4-parallel-continuation-freeze.json'
$sourceArchive = '.\experiment-runs\development\vertex-v4-parallel-continuation-source.zip'
```

The default draft planner prepares a separate offline execution proposal and source snapshot. It makes no paid calls. A draft freeze cannot authorize a formal launch.

```powershell
$draftFreeze = '.\experiment-runs\development\vertex-v4-parallel-draft-freeze.json'
$draftSource = '.\experiment-runs\development\vertex-v4-parallel-draft-source.zip'
& $py -EB -m emg_experiments parallel-plan --config $cfg --pilot-report $pilotReport `
    --out $out --freeze $draftFreeze --source-archive $draftSource --serial-out $originalSerial --mode draft
```

After explicit migration approval and confirmation that the original coordinator and workers have stopped, take the evidence copies. Review the source archive contents to confirm that the paths contain experiment evidence and no evaluator files before copying them.

```powershell
if ((Test-Path -LiteralPath $serialEvidence) -or (Test-Path -LiteralPath $priorEvidence)) {
    throw 'Use new archive destinations or verify and reuse an existing immutable evidence copy.'
}
Copy-Item -LiteralPath $originalSerial -Destination $serialEvidence -Recurse -ErrorAction Stop
Copy-Item -LiteralPath (Join-Path $original 'experiment-runs\formal-vertex-v4') `
    -Destination $priorEvidence -Recurse -ErrorAction Stop
```

Set `$approvalRef` to the recorded approval and choose 1, 2 or 4 as approved. The example selects two. Verify that the planner's printed SHA-256 agrees with the file hash and archive the verified hash in the approval record.

```powershell
$approvalRef = Read-Host 'Recorded approval reference'
& $py -EB -m emg_experiments parallel-plan --config $cfg --pilot-report $pilotReport `
    --out $out --freeze $executionFreeze --source-archive $sourceArchive --serial-out $originalSerial `
    --serial-evidence $serialEvidence --prior-evidence $priorEvidence --concurrency 2 `
    --mode continuation --approval-ref $approvalRef
if ($LASTEXITCODE -ne 0) { throw 'Parallel execution plan did not pass verification.' }
Get-FileHash -Algorithm SHA256 -LiteralPath $executionFreeze
```

When authorized to make paid requests, set the recorded course project for ADC and the global Vertex route. Enter the pre-reviewed hash separately from the file under review. The freeze binds the exact paths, concurrency, original matrix, and execution type.

```powershell
$env:GOOGLE_CLOUD_LOCATION = 'global'
if (-not $env:GOOGLE_CLOUD_PROJECT) {
    $courseProject = gcloud.cmd config get-value project 2>$null
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($courseProject) -or $courseProject -eq '(unset)') {
        throw 'Set GOOGLE_CLOUD_PROJECT to the course-billed project.'
    }
    $env:GOOGLE_CLOUD_PROJECT = $courseProject.Trim()
}
$sha = (Read-Host 'Approved parallel execution freeze SHA-256').Trim().ToLowerInvariant()
& $py -EB -m emg_experiments parallel-formal --freeze $executionFreeze --freeze-sha256 $sha --allow-gemini
```

Use the drain command from a second isolated terminal to close admission while active slots finish. One Ctrl+C requests the same drain. A second Ctrl+C or Windows Ctrl+Break interrupts owned work and preserves its evidence. Repeat the launch command with the same approved freeze to resume. Add `--resume-drained` after an intentional drain. An interruption remains terminal. Pending billing blocks more dispatch.

```powershell
& $py -EB -m emg_experiments parallel-drain --out $out
& $py -EB -m emg_experiments parallel-formal --freeze $executionFreeze --freeze-sha256 $sha `
    --allow-gemini --resume-drained
```

Validate newly generated artifacts and the available serial artifacts independently. The continuation freeze identifies each retained manifest and its evidence origin. Use it to combine the two audit records and account for each original rank once. Score only eligible locked predictions under the predeclared rules.

```powershell
& $py -EB -m emg_experiments validate-artifacts --out $serialEvidence --allow-incomplete
& $py -EB -m emg_experiments validate-artifacts --out $out --allow-incomplete
```

For a fresh batch under the same $90 approval, use the verified evidence copies to reconcile the same historical gross charges. Plan with one fixed concurrency for all 36 ranks. Keep the archived serial design and results as a prior exercise in this case. After a fresh approval, use the same verified launch procedure with this execution freeze and its independently recorded SHA-256.

```powershell
$out = '.\experiment-runs\formal-vertex-v4-parallel-fresh'
$executionFreeze = '.\experiment-runs\development\vertex-v4-parallel-fresh-freeze.json'
$sourceArchive = '.\experiment-runs\development\vertex-v4-parallel-fresh-source.zip'
$approvalRef = Read-Host 'Recorded fresh-batch approval reference'
& $py -EB -m emg_experiments parallel-plan --config $cfg --pilot-report $pilotReport `
    --out $out --freeze $executionFreeze --source-archive $sourceArchive --serial-out $originalSerial `
    --serial-evidence $serialEvidence --prior-evidence $priorEvidence --concurrency 2 `
    --mode fresh --approval-ref $approvalRef
if ($LASTEXITCODE -ne 0) { throw 'Fresh parallel execution plan did not pass verification.' }
Get-FileHash -Algorithm SHA256 -LiteralPath $executionFreeze
```
