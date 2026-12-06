# Formal v4 capacity and fresh two-way proposal

Set `$env:EMG_FROZEN_CHECKOUT` to the absolute path of the reviewed execution checkout before using these examples. Use the matching archive and execution bindings for historical reproduction. For historical archive examples, set `$env:EMG_ORIGINAL_CHECKOUT` to the path of the preserved serial checkout.

This page records the earlier capacity review. Use the current four-way guide for its calibrated gates, preflight, and execution procedure. [Four-way preflight and launch](formal-parallel-launch.md)

The proposal uses one fixed concurrency level for all 36 slots and preserves the original ranks, matched pairs, models, seeds, limits, and scoring interface. The five completed serial slots and the interrupted sixth slot remain archived as a separate execution regime. The draft is for review. A launch requires a separately approved freeze and passing live capacity checks. [Parallel execution amendment](formal-parallel-runbook.md)

## Staged offline results

Windows applied the 16–32 GiB page-file setting. The active file was 16 GiB and the commit limit was 48,837 MiB. The host exposed 20 logical CPUs across six performance cores and eight efficiency cores. Docker's Linux engine reported 15,838 MiB and 20 vCPUs. The WSL guest had about 14.3 GiB available and all 4 GiB of swap free before and after the larger trials, with zero guest swap-ins and swap-outs.

| Offline cohort | Wall time | Per-slot time | Completed slots/hour | Peak host RAM used / committed |
| --- | ---: | ---: | ---: | ---: |
| 1 native | 130 s | 129 s | 27.6 | 21,614 / 24,785 MiB |
| 1 Docker | 183 s | 181 s | 19.7 | 21,170 / 24,886 MiB |
| 2 native | 206 s | 195–204 s | 35.0 | 20,080 / 25,156 MiB |
| 2 Docker | 166 s | 164 s | 43.3 | 18,349 / 24,388 MiB |
| 4 native | 136 s | 122–134 s | 106.2 | 20,373 / 30,141 MiB |
| 2 native + 2 Docker | 193 s | 123–191 s | 74.6 | 19,354 / 29,105 MiB |

All 14 representative slots and both lightweight probes completed without a worker failure, timeout, or memory stop. Together the eight trials took 18 minutes. Windows host CPU averaged about 40–51% across the representative cohorts, with background activity and ready-queue spikes. Native fits ranged from 80 to 99 seconds. Simultaneous binding initialization took about 73 seconds in the two-native trial versus 8–9 seconds in the adjacent trials. Most of that cohort's slowdown occurred before fitting. The Docker pair ran faster than the one-slot trial under different background conditions. The mixed cohort's Docker inference took about 178 seconds per slot versus 169 seconds in the one-slot trial.

The Windows page file peaked at a reported 0.36% used. The mixed trial saw a brief page-output spike of about 8,280 pages per second. Disk paging counters can include file-backed activity. The lowest sampled headroom in that trial was 13,099 MiB physical and 19,732 MiB commit, above the 4 GiB physical and 6 GiB commit abort floors. The larger trial nevertheless exposed memory and CPU contention that can vary with background load.

The loaded formal coordinator peaked at about 358 MiB working set and used 1,544 MiB private commit. Held-in dataset loading added about 65 MiB per slot, and buffering the full synthetic export added about 104 MiB resident and 105 MiB of private commit. The controller's observed lifetime peaks were 569 MiB working set and 1,759 MiB private commit. Native workers peaked at about 522 MiB working set and 547 MiB private commit. The closed-form Docker containers reached about 13 MiB in Docker's sampled, cache-adjusted memory counter. Short fit allocations can escape those samples. Incremental WSL VM memory across trial baselines and peaks reached about 185 MiB resident and 234 MiB private commit.

The Docker fixture exercised one reviewed closed-form implementation. The archived SGD case took about 385 seconds per fit and 198 seconds per validation pass. Three such attempts plus projected locked inference can take about 46 minutes before provider waits and startup. The 60-minute ceiling still applies. Admission reserves the full worker limits for possible candidates outside the sampled workload.

The workload samples exercised all 24 training and six validation recordings for dataset loading. Representative slots used one full native fixed-TCN or Docker open-code fit, one validation prediction, and three synthetic inference recordings at the smallest, median, and largest manifest lengths. The native probe also built the full 800,910-row synthetic export and checked its keys. The existing audit supplied the full 30-recording inference reference, approximately 8.1 minutes for TCN and 19.1 minutes for Docker closed form. The offline trials used no model API calls and measured no held-out performance. [Historical execution audit](formal-execution-audit.md)

## Admission

The revised gate checks available physical RAM and commit separately. It reserves the full 4 GiB compute envelope for each slot, 1,024 MiB physical and 2,304 MiB commit for each controller, plus 4 GiB physical and 6 GiB commit of host headroom. The controller allowance covers the measured frozen dataset and export buffers once. Because observed host availability already reflects the resident coordinator and WSL VM, the reservation adds 256 MiB for coordinator growth and an additional 512 MiB physical and 768 MiB commit for a Docker-capable cohort.

| Fixed concurrency | All native, required physical / commit | Docker-capable, required physical / commit | Docker guest floor |
| ---: | ---: | ---: | ---: |
| 1 | 9,472 / 12,800 MiB | 9,984 / 13,568 MiB | 6 GiB and 1 vCPU |
| 2 | 14,592 / 19,200 MiB | 15,104 / 19,968 MiB | 10 GiB and 2 vCPUs |
| 4 | 24,832 / 32,000 MiB | 25,344 / 32,768 MiB | 10 GiB and 2 vCPUs |

The initial host snapshot showed about 12.2 GiB available physical RAM and 26 GiB available commit. After the benchmarks, a preflight with the real coordinator bindings loaded observed about 14,918 MiB available RAM and 25,401 MiB commit. Two native slots passed, but a Docker pair was 186 MiB short of the physical floor. The formal Docker gate also requires an idle container set. An unrelated workload remained running, and all benchmark-owned containers were gone. Four-way failed both live memory limits even after the controlled fixtures finished. Recheck two-way admission in the planned execution window.

## Funded alternatives

The stopped re-audit batch has five successful slots, an interrupted sixth slot, and 30 undispatched slots. All six started slots have reconciled generation receipts. Their recorded gross charge is $0.240615, which includes $0.1068525 for the interrupted slot. The earlier amended-out batch adds $0.011100. The running label in the sixth slot's original manifest is preserved as historical evidence. Its terminal disposition for a future resume is interrupted.

| Option | Future work | Estimated workload time | Future gross reservation | Cap remaining after prior charges and reservations |
| --- | --- | ---: | ---: | ---: |
| Resume original serial | 30 undispatched slots | 8.2–8.8 hours | $64.880640 | $24.867645 |
| Fresh fixed two-way | 36 slots, 18 two-slot cohorts | 5.2–5.5 hours | $77.856768 | $11.891517 |
| Fresh fixed four-way | 36 slots, nine four-slot waves | 3.3–3.7 hours if capacity were available | $77.856768 | $11.891517 |

The original $90 approval has $89.748285 remaining before future reservations. The estimates use the archived full-scale single-fit durations for fixed TCN, ridge, closed-form open code, and iterative SGD. For parallel alternatives, they add observed cohort setup and apply observed fit and inference slowdowns by workload family. The Docker fixture's temporarily faster timings in the pair are treated as a one-slot rate. The native TCN ratios serve as a proxy for ridge contention. The estimates exclude the 18 minutes already spent benchmarking, extra fits, API delays, and idle time between cohorts. The five early serial successes took about 5.7–8.3 minutes each, so the actual candidate mix can materially change the comparison.

Fresh fixed two-way is the preferred plan once the RAM gate and idle Docker requirement both pass. It avoids a regime cutoff across conditions and repetitions and has the shorter audit-based workload estimate. With current blockers, original serial resume is the available alternative after approval and its established preflight. It preserves five completed predictions and one missing interrupted rank. Keep score-blind review of timeouts, completed fits and decisions, API queue waits, 429 receipts, and matched-pair completion. The project gate serializes Vertex requests. CPU, memory, and Docker I/O remain shared across slots.

## PowerShell setup and approval-pending proposal

Use the isolated PowerShell session, frozen Python environment, existing pinned config and pilot report, and the named stopped serial output. The archive copy commands recreate the isolated historical copies if absent. Verify that the two original directories contain experiment evidence before copying. The planner checks the earlier archive hash, verifies the stopped serial copy under the original serial lock, and recomputes the charges. Keep private evaluator material outside the checkout and the archive copies.

```powershell
Set-Location -LiteralPath $env:EMG_FROZEN_CHECKOUT
$py = '.\.venv\Scripts\python.exe'
$cfg = '.\configs\experiments.formal-v4-reaudit.local.json'
$pilotReport = '.\experiment-runs\pilot-vertex-v4\pilot_report.json'
$original = (Resolve-Path -LiteralPath $env:EMG_ORIGINAL_CHECKOUT).Path
$originalSerial = Join-Path $original 'experiment-runs\formal-vertex-v4-reaudit'
$originalPrior = Join-Path $original 'experiment-runs\formal-vertex-v4'
$serialEvidence = '.\experiment-runs\formal-vertex-v4-serial-archive'
$priorEvidence = '.\experiment-runs\formal-vertex-v4'
$out = '.\experiment-runs\formal-vertex-v4-parallel-fresh-2'
$proposalFreeze = '.\experiment-runs\development\vertex-v4-parallel-fresh-2-proposal.json'
$sourceArchive = '.\experiment-runs\development\vertex-v4-parallel-fresh-2-source.zip'
$approvedFreeze = '.\experiment-runs\development\vertex-v4-parallel-fresh-2-approved.json'
$env:DOCKER_HOST = 'npipe:////./pipe/dockerDesktopLinuxEngine'
Remove-Item Env:DOCKER_CONTEXT -ErrorAction SilentlyContinue
```

```powershell
if (-not (Test-Path -LiteralPath $serialEvidence)) {
    Copy-Item -LiteralPath $originalSerial -Destination $serialEvidence -Recurse -ErrorAction Stop
}
if (-not (Test-Path -LiteralPath $priorEvidence)) {
    Copy-Item -LiteralPath $originalPrior -Destination $priorEvidence -Recurse -ErrorAction Stop
}
if (-not (Test-Path -LiteralPath $proposalFreeze)) {
    & $py -EB -m emg_experiments parallel-plan --config $cfg --pilot-report $pilotReport `
        --out $out --freeze $proposalFreeze --source-archive $sourceArchive --serial-out $originalSerial `
        --serial-evidence $serialEvidence --prior-evidence $priorEvidence --concurrency 2 --mode draft --draft-of fresh
    if ($LASTEXITCODE -ne 0) { throw 'The fresh proposal did not pass verification.' }
}
Get-FileHash -Algorithm SHA256 -LiteralPath $proposalFreeze, $sourceArchive
```

Use the capacity command while reviewing the proposal and immediately before any future launch. It reports both cohort types, host thresholds, and Docker guest activity without starting workers. On this WSL 2 host, also check that Docker's guest has at least 10 GiB available and inspect swap usage.

```powershell
& $py -EB -m emg_experiments parallel-capacity --config $cfg --concurrency 2
if ($LASTEXITCODE -ne 0) { throw 'Two-way formal capacity is currently blocked.' }
wsl.exe -d docker-desktop -- cat /proc/meminfo |
    Select-String -Pattern '^(MemAvailable|SwapFree):'
```

## After explicit approval

Obtain the recorded course owner approval for the fresh two-way protocol and confirm current account credit, route, and rate validity. Keep the original logical batch stopped across all output paths throughout the fresh batch. Freeze the approved plan using the same source snapshot and stopped evidence, then give the resulting SHA-256 to the approver for independent review.

```powershell
$approvalRef = Read-Host 'Recorded approval reference for the fresh two-way batch'
& $py -EB -m emg_experiments parallel-plan --config $cfg --pilot-report $pilotReport `
    --out $out --freeze $approvedFreeze --source-archive $sourceArchive --serial-out $originalSerial `
    --serial-evidence $serialEvidence --prior-evidence $priorEvidence --concurrency 2 `
    --mode fresh --approval-ref $approvalRef
if ($LASTEXITCODE -ne 0) { throw 'The approved execution freeze did not pass verification.' }
Get-FileHash -Algorithm SHA256 -LiteralPath $approvedFreeze
```

Once the approved digest is recorded and the two-way capacity command passes, launch in the isolated session.

```powershell
$env:GOOGLE_CLOUD_LOCATION = 'global'
if (-not $env:GOOGLE_CLOUD_PROJECT) {
    $courseProject = gcloud.cmd config get-value project 2>$null
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($courseProject) -or $courseProject -eq '(unset)') {
        throw 'Set GOOGLE_CLOUD_PROJECT to the course-billed project.'
    }
    $env:GOOGLE_CLOUD_PROJECT = $courseProject.Trim()
}
$sha = (Read-Host 'Independently reviewed SHA-256 of the approved execution freeze').Trim().ToLowerInvariant()
& $py -EB -m emg_experiments parallel-formal --freeze $approvedFreeze --freeze-sha256 $sha --allow-gemini
```

Resume with the same environment, approved freeze, SHA-256, and output after the capacity check passes. The coordinator reconciles durable charges and skips terminal slots. To stop admitting new cohorts while active slots finish, request a drain from a second isolated terminal. After an intentional drain, pass `--resume-drained` explicitly.

```powershell
& $py -EB -m emg_experiments parallel-formal --freeze $approvedFreeze --freeze-sha256 $sha --allow-gemini
```

```powershell
& $py -EB -m emg_experiments parallel-drain --out $out
& $py -EB -m emg_experiments parallel-formal --freeze $approvedFreeze --freeze-sha256 $sha `
    --allow-gemini --resume-drained
```
