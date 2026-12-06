# Formal v4 launch and audit

Set `$env:EMG_FROZEN_CHECKOUT` to the absolute path of the reviewed execution checkout before using these examples. Use the matching archive and execution bindings for historical reproduction.

The final pair is `gemini-3.5-flash` and `gemini-3.8-flash` on the verified course Vertex project, global route, API v1, and LOW thinking. Both qualified in v4. The proposed replacement uses `configs/experiments.formal-v4-reaudit.local.json`, the paired v4 report, and `experiment-runs/development/vertex-v4-formal-freeze-reaudited.json`. The original formal batch, freezes, prior local configs, and pilot evidence remain archived. [Execution audit](formal-execution-audit.md)

## Before launch

- Obtain owner approval for the replacement before dispatch. Confirm remaining course credit for the replacement cap of USD 89.98890. The frozen 36-slot reservation is USD 77.856768 and the archived batch incurred an estimated USD 0.01110. Together these use USD 77.867868 of the USD 90 overall approval. The preflight checks the old evidence fingerprint and reconciles its receipts before admitting the replacement. Check rates again if the reviewed rate window expires.
- The Tasks 4–5 owner approved the frozen prediction and evaluation interface on December 5, 2026. The local config records the approval role, conversation reference, and exact coverage and checkpoint selection terms. The freeze binds that record. Task 6 independently finalizes R² and direction agreement before inspecting test performance, including aggregation and the treatment of missing runs, ties, and undefined metrics. The project plan assigns scoring to a separate evaluator and allows the formal prediction runs to proceed while those definitions are pending.
- Use the same local ADC, Windows Python environment, checkout, and Docker Desktop Linux engine as the freeze. The preflight verifies the project fingerprint, archived source and package hashes, worker image, native resource enforcement, schedule evidence, and approved scoring contract.

The formal output is one validation-selected, locked test prediction CSV per successful run. The columns are `recording_id,sample_index,predicted_angle`. Each of the 30 test recordings starts at zero-based sample 511 and runs through its last sample. The controller expects 800,910 unique scored rows per run and finite angles in the original degree convention. Select by MAE within each of the six validation recordings and then equally across recordings. Apply the earliest-attempt tie rule.

## Windows PowerShell

Run from a fresh terminal. The project ID is assigned without printing it. The matrix and preflight commands make no generation requests.

```powershell
Set-Location -LiteralPath $env:EMG_FROZEN_CHECKOUT
$py = '.\.venv\Scripts\python.exe'
$cfg = '.\configs\experiments.formal-v4-reaudit.local.json'
$pilotReport = '.\experiment-runs\pilot-vertex-v4\pilot_report.json'
$out = '.\experiment-runs\formal-vertex-v4-reaudit'
$env:GOOGLE_CLOUD_LOCATION = 'global'
if (-not $env:GOOGLE_CLOUD_PROJECT) {
    $courseProject = gcloud.cmd config get-value project 2>$null
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($courseProject) -or $courseProject -eq '(unset)') {
        throw 'Set GOOGLE_CLOUD_PROJECT to the course-billed project.'
    }
    $env:GOOGLE_CLOUD_PROJECT = $courseProject.Trim()
}
& $py -B -m emg_experiments matrix --config $cfg --pilot-report $pilotReport
& $py -B -m emg_experiments preflight formal --config $cfg --pilot-report $pilotReport --allow-gemini
```

With owner approval, confirmed course credit, and a passing preflight, launch with the following command. Resume the replacement batch by repeating this exact command with the same config, report, environment, and output path.

```powershell
& $py -B -m emg_experiments formal --config $cfg --pilot-report $pilotReport --allow-gemini --out $out
```

Resume skips terminal slots. A started slot whose process stopped is preserved as interrupted. Known charges from durable receipts count toward the cap and permit remaining slots to proceed when the next reservation fits. Unresolved billing stops further dispatch. Preserve `matrix.json`, `run_index.csv`, `spending.json`, and each run directory.

Monitor from a second terminal.

```powershell
$out = Join-Path $env:EMG_FROZEN_CHECKOUT 'experiment-runs\formal-vertex-v4-reaudit'
while ($true) {
    $index = Join-Path $out 'run_index.csv'
    $ledger = Join-Path $out 'spending.json'
    if (Test-Path -LiteralPath $index) {
        Import-Csv -LiteralPath $index | Group-Object status | Select-Object Name,Count
    }
    if (Test-Path -LiteralPath $ledger) {
        Get-Content -Raw -LiteralPath $ledger | ConvertFrom-Json |
            Select-Object next_run,recorded_known_gross_usd,blocker
    }
    Start-Sleep -Seconds 15
}
```

After completion, run `& $py -B -m emg_experiments validate-artifacts --out $out` to check prediction alignment and checkpoint and CSV hashes.

## Open-code review

The isolated worker receives training rows for fitting and only bounded causal EMG histories for inference. Source checks and deterministic inference probes reject known violations. Review every open-code submission and its attempt record before inspecting test performance. Preserve all slots, statuses, artifacts, timings, and costs. Record confirmed violations as ineligible for predictive comparisons and resolve uncertain cases independently of scores. [Review procedure](open-code-review.md)
