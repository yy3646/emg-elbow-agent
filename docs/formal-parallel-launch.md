# Fresh four-way formal batch

Set `$env:EMG_FROZEN_CHECKOUT` to the absolute path of the reviewed execution checkout before using these examples. Use the matching archive and execution bindings for historical reproduction.

The approved v2 plan schedules all 36 original ranks at fixed concurrency four, with nine waves and up to two Docker-capable slots per wave. The archived formal runs remain separate. Their reconciled $0.251715 reduces the original $90 cap to $89.748285 before the new $77.856768 reservation, leaving $11.891517 unreserved.

Keep the original serial batch paused. Use the reviewed source snapshot and preserve the exact approved freeze, SHA-256, and output directory for every launch or resume. [Historical measurements and spending](formal-parallel-capacity.md)

## Independent PowerShell

Open PowerShell from Start or Windows Terminal. Run the coordinator in the foreground there. VS Code may be closed while the independent PowerShell terminal remains open. Keep Windows and Docker Desktop available throughout the batch.

```powershell
Set-Location -LiteralPath $env:EMG_FROZEN_CHECKOUT
$py = '.\.venv\Scripts\python.exe'
$cfg = '.\configs\experiments.formal-v4-reaudit.local.json'
$dev = '.\experiment-runs\development'
$sourceArchive = Join-Path $dev 'vertex-v4-parallel-fresh-4-source-v2.zip'
$freeze = Join-Path $dev 'vertex-v4-parallel-fresh-4-approved-v2.json'
$out = '.\experiment-runs\formal-vertex-v4-parallel-fresh-4'
$env:DOCKER_HOST = 'npipe:////./pipe/dockerDesktopLinuxEngine'
Remove-Item Env:DOCKER_CONTEXT -ErrorAction SilentlyContinue
$env:GOOGLE_CLOUD_LOCATION = 'global'
if (-not $env:GOOGLE_CLOUD_PROJECT) {
    $courseProject = gcloud.cmd config get-value project 2>$null
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($courseProject) -or $courseProject -eq '(unset)') {
        throw 'Set GOOGLE_CLOUD_PROJECT to the course-billed project.'
    }
    $env:GOOGLE_CLOUD_PROJECT = $courseProject.Trim()
}
```

## Readiness and approval

Check the local host and Docker resources for both four-slot wave types. Both have to pass. Each Docker-capable wave requires a fresh reading of at least 10 GiB of `MemAvailable` from the Docker Desktop WSL guest. A wave with two Docker slots also needs two guest vCPUs. The idle-engine check includes unrelated Docker containers. Recheck the running container set after a Docker Desktop restart and coordinate changes to unrelated services with their owners.

Host admission uses measured incremental memory estimates. Each worker retains its one-CPU, 4 GiB and 60-minute limits. For each wave, including those reached after resume, the coordinator checks runtime pressure and then samples the full host requirements immediately before recording the reservation. A refusal pauses new dispatches and preserves completed evidence.

| Four-slot wave | Available host RAM | Available host commit |
| --- | ---: | ---: |
| Four native | 12,544 MiB | 22,784 MiB |
| Two native, two Docker | 13,568 MiB | 24,320 MiB |

The host admission thresholds include headroom for estimated allocations. The 4 GiB RAM and 6 GiB commit emergency floors also apply to runtime pressure monitoring. The per-slot controller allowance includes dataset and export buffers. Docker VM overhead is incremental to its resident footprint.

The offline stress wave ran two native TCNs and two archived iterative-SGD Docker candidates. All four finished in 500.701 seconds with no failure, timeout, or memory stop. Host RAM and commit grew by up to 3,191 and 8,265 MiB. The lowest observed available RAM and commit were 12,079 and 17,920 MiB. Sampled Docker worker memory reached 454.6 MiB and CPU reached about 101% of one core. The guest recorded zero swap-in and swap-out. Windows page-outs briefly reached 6,107 pages per second, and its page-file use peaked at 0.617%.

The loaded-coordinator preflight passed both wave types with 14,993 MiB available RAM and 24,406 MiB commit. The mixed commit margin was only 86 MiB. The native probe and full local formal checks passed, the memory monitor was healthy, and the Docker engine was idle with no remaining experiment containers.

For additional physical headroom, start the independent terminal, save work, and close VS Code and Chrome if you can do so safely. They accounted for about 915 and 533 MiB of private resident memory at inspection, about 1.4 GiB combined. Recheck both RAM and commit after closing them and immediately before launch or resume.

```powershell
docker.exe ps --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}'
if ($LASTEXITCODE -ne 0) { throw 'Docker Linux engine is unavailable.' }
$guestMemory = @(wsl.exe -d docker-desktop -- cat /proc/meminfo)
if ($LASTEXITCODE -ne 0) { throw 'Cannot read Docker guest memory.' }
$guestMemory | Select-String -Pattern '^(MemAvailable|SwapFree):'
$guestAvailable = $guestMemory | Select-String -Pattern '^MemAvailable:\s+(\d+)' | Select-Object -First 1
if (-not $guestAvailable -or [long]$guestAvailable.Matches[0].Groups[1].Value -lt 10485760) {
    throw 'Docker guest needs at least 10 GiB available.'
}
& $py -EB -m emg_experiments parallel-capacity --config $cfg --concurrency 4
if ($LASTEXITCODE -ne 0) { throw 'Four-way capacity check blocked.' }
```

The v2 execution freeze and source archive are prepared. Compare their hashes with the independent verification record before launch. The earlier artifacts remain available for audit.

## Final preflight and launch

Run this final gate with the same environment as launch. It verifies the approved hash and frozen inputs, checks local Vertex configuration, runs the native enforcement probe, and checks both wave types after loading the formal coordinator bindings. It exits before dispatch and makes zero generation requests.

```powershell
$sha = (Read-Host 'Independently reviewed SHA-256 of the approved execution freeze').Trim().ToLowerInvariant()
if ($sha -notmatch '^[0-9a-f]{64}$' -or
    (Get-FileHash -Algorithm SHA256 -LiteralPath $freeze).Hash.ToLowerInvariant() -ne $sha) {
    throw 'The reviewed execution freeze SHA-256 did not match.'
}
@'
from argparse import Namespace
from pathlib import Path
import sys

from emg_experiments import __main__ as cli, parallel_cli
from emg_experiments.memory_pressure import LiveMemoryPressure

args = Namespace(freeze=Path(sys.argv[1]), freeze_sha256=sys.argv[2], allow_gemini=True)
plan = parallel_cli._load_execution(args, cli)
if plan["mode"] != "fresh" or plan["concurrency"] != 4:
    raise SystemExit("Expected the approved fresh four-way freeze.")
config = cli.config_file(args.config)
baseline, *_ = parallel_cli._baseline(cli, config, args.config, args.pilot_report)
checks = cli.preflight(args, config, execution_baseline=baseline)
cli.show(checks)
if checks["blockers"]:
    raise SystemExit(2)
worker = cli.worker_for(config, formal=True)
binding = cli.task1_for(worker, shared_limits=True)
retriever = cli.check_papers(config, args.config.parent)
dataset = cli.Dataset(cli.DATA)
with LiveMemoryPressure() as memory:
    paused = memory.check(force=True)
    cli.show(memory.observation)
    if paused:
        raise SystemExit(2)
raise SystemExit(parallel_cli._capacity(Namespace(config=args.config, concurrency=4), cli))
'@ | & $py -EB - $freeze $sha
if ($LASTEXITCODE -ne 0) { throw 'Formal preflight blocked. Review its output before dispatch.' }
```

Once the gate passes and you are ready to spend under the approved freeze, start the coordinator in the same foreground terminal.

```powershell
& $py -EB -m emg_experiments parallel-formal --freeze $freeze --freeze-sha256 $sha --allow-gemini
```

## Monitor, drain, and resume

In a second independent PowerShell terminal, read the run index, spending ledger and memory-pressure record. A useful progress indication is terminal slots plus currently reserved slots. Ctrl+C in this monitoring terminal stops the display.

```powershell
Set-Location -LiteralPath $env:EMG_FROZEN_CHECKOUT
$out = '.\experiment-runs\formal-vertex-v4-parallel-fresh-4'
$indexPath = Join-Path $out 'run_index.csv'
$ledgerPath = Join-Path $out 'spending.json'
$memoryPath = Join-Path $out 'memory_pressure.json'
while ($true) {
    try {
        if (Test-Path -LiteralPath $ledgerPath -PathType Leaf) {
            $ledger = Get-Content -Raw -LiteralPath $ledgerPath -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop
            $terminal = if (Test-Path -LiteralPath $indexPath -PathType Leaf) {
                @(Import-Csv -LiteralPath $indexPath -ErrorAction Stop)
            } else { @() }
            [pscustomobject]@{
                Time = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
                Terminal = @($terminal | Where-Object { $_ }).Count
                Succeeded = @($terminal | Where-Object { $_.status -eq 'succeeded' }).Count
                Active = ($ledger.active_reservations_gross_usd.PSObject.Properties.Name -join ', ')
                Next = $ledger.next_run
                HistoricalUSD = $ledger.prior_batches_known_gross_usd
                NewKnownUSD = $ledger.recorded_known_gross_usd
                CommittedUSD = $ledger.total_committed_gross_usd
                UncommittedUSD = $ledger.remaining_uncommitted_gross_usd
                Unresolved = ($ledger.unresolved_runs -join ', ')
                Draining = $ledger.draining
                Blocker = $ledger.blocker
            } | Format-List
            if (Test-Path -LiteralPath $memoryPath -PathType Leaf) {
                $memory = Get-Content -Raw -LiteralPath $memoryPath -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop
                [pscustomobject]@{
                    MemoryStatus = $memory.status
                    MemoryUpdated = $memory.updated_at
                    AvailableRAMMiB = $memory.sample.physical_available_mib
                    AvailableCommitMiB = $memory.sample.commit_available_mib
                    PagesInPerSecond = $memory.sample.pages_in_per_s
                    PagesOutPerSecond = $memory.sample.pages_out_per_s
                    PressureSamples = $memory.consecutive_pressure_samples
                    MemoryReason = $memory.reason
                } | Format-List
            }
        } else {
            'Waiting for the coordinator to initialize the ledger.'
        }
    } catch {
        Write-Warning $_.Exception.Message
    }
    Start-Sleep -Seconds 20
}
```

From a second terminal, request a drain to finish admitted slots while pausing future waves. Wait for the foreground coordinator to exit.

```powershell
Set-Location -LiteralPath $env:EMG_FROZEN_CHECKOUT
& .\.venv\Scripts\python.exe -EB -m emg_experiments parallel-drain `
    --out '.\experiment-runs\formal-vertex-v4-parallel-fresh-4'
```

The coordinator pauses future admissions if available host RAM falls below 4 GiB, available commit falls below 6 GiB, sustained paging coincides with low headroom, or telemetry becomes unavailable. After an ordinary resource refusal or memory-pressure pause, wait until admitted slots finish and the coordinator exits. Restore capacity, rerun setup and preflight, and repeat the ordinary launch command with the same digest.

```powershell
& $py -EB -m emg_experiments parallel-formal --freeze $freeze --freeze-sha256 $sha --allow-gemini
```

After an intentional drain, rerun setup and preflight and explicitly resume the drained run.

```powershell
& $py -EB -m emg_experiments parallel-formal --freeze $freeze --freeze-sha256 $sha `
    --allow-gemini --resume-drained
```

The coordinator skips terminal slots and reconciles durable charges. An unresolved charge blocks further dispatch. Preserve the ledger and original freeze if the coordinator reports a blocker.
