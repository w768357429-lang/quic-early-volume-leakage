#Requires -Version 5.1
<#
.SYNOPSIS
  Reproduce the canonical manuscript results from the shipped traces.

.DESCRIPTION
  Default outputs go to results/ (or $env:QUIC_CT_WS/results if QUIC_CT_WS is set),
  and manuscript table CSVs + verification report go to results/tables/.
  Scripts whose raw traces are not shipped (canonical_sessions.py,
  canonical_crossbatch.py, canonical_volume_shift.py -> Table 13) are skipped
  unless -WithExternalTraces is passed; their committed JSONs are in results/.
  canonical_cnn.py (requires torch) is skipped unless -WithCnn is passed;
  results/canonical_cnn.json is already shipped.
  repro_extras.py is an earlier non-canonical pipeline and is only run with
  -IncludeLegacy.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File run_all.ps1
  pwsh -File run_all.ps1 -Perm 100 -WithCnn
#>
[CmdletBinding()]
param(
    [int]$Perm = 100,
    [switch]$ForceUnpack,
    [switch]$WithCnn,
    [switch]$IncludeLegacy,
    [switch]$WithExternalTraces
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Py = if ($env:PYTHON) { $env:PYTHON } else { "python" }
$Ws = if ($env:QUIC_CT_WS) { $env:QUIC_CT_WS } else { $Root }
$ResDir = Join-Path $Ws "results"
New-Item -ItemType Directory -Force -Path $ResDir | Out-Null

function Invoke-Step {
    param([string]$Label, [scriptblock]$Action)
    Write-Host ">> $Label"
    & $Action
    if ($LASTEXITCODE -ne 0) { throw "$Label failed with exit code $LASTEXITCODE" }
}

Write-Host "=== [1/3] Unpacking trace archives ==="
if ($ForceUnpack) {
    Invoke-Step "unpack_traces.py --force" { & $Py "code/unpack_traces.py" --force }
} else {
    Invoke-Step "unpack_traces.py" { & $Py "code/unpack_traces.py" }
}

Write-Host "=== [2/3] Running canonical analyses on shipped traces ==="
$scripts = @(
    "canonical_pipeline.py",
    "canonical_window.py",
    "canonical_probe_budget.py",
    "make_fillable_numbers.py",
    "make_truncation_table.py",
    "measure_class_bytes.py",
    "canonical_tables.py",
    "canonical_adapt.py",
    "canonical_adapt_pairs.py",
    "canonical_c1.py",
    "canonical_c1_cvsafe.py",
    "canonical_ci.py",
    "canonical_grouped.py",
    "canonical_grouped_second.py"
)
foreach ($s in $scripts) {
    Invoke-Step $s { & $Py (Join-Path "code" $s) }
}

Invoke-Step "canonical_lossy.py" {
    & $Py "code/canonical_lossy.py" --out (Join-Path $ResDir "canonical_lossy.json")
}
Invoke-Step "perclass_ci.py" {
    & $Py "code/perclass_ci.py" (Join-Path $Ws "data/controlled") --out (Join-Path $ResDir "perclass_ci.json")
}
Invoke-Step "compare_netem.py" {
    & $Py "code/netem/compare_netem.py" `
        --base (Join-Path $Ws "data/netem/base") `
        --delay "$(Join-Path $Ws 'data/netem/d5'):5" "$(Join-Path $Ws 'data/netem/d10'):10" "$(Join-Path $Ws 'data/netem/d20'):20" "$(Join-Path $Ws 'data/netem/d30'):30" `
        --json (Join-Path $ResDir "results_netem.json")
}
Invoke-Step "compute_table_extras.py" {
    & $Py "code/compute_table_extras.py" --ws $Ws --perm $Perm --out (Join-Path $ResDir "table_extras.json")
}

if ($WithCnn) {
    Invoke-Step "canonical_cnn.py" { & $Py "code/canonical_cnn.py" }
} else {
    Write-Host "[skip] canonical_cnn.py (pass -WithCnn with torch installed; canonical_cnn.json is shipped)"
}

if ($IncludeLegacy) {
    Invoke-Step "repro_extras.py (legacy)" {
        $env:DATA_LEAKED = Join-Path $Ws "data/leaked"
        $env:DATA_CONTROLLED = Join-Path $Ws "data/controlled"
        & $Py "code/repro_extras.py" --perm $Perm
    }
} else {
    Write-Host "[skip] repro_extras.py (legacy non-canonical pipeline; pass -IncludeLegacy to run)"
}

Write-Host "--- Session-transfer / volume-shift scripts ---"
if ($WithExternalTraces) {
    foreach ($s in @("canonical_sessions.py", "canonical_crossbatch.py", "canonical_volume_shift.py")) {
        Invoke-Step $s { & $Py (Join-Path "code" $s) }
    }
} else {
    Write-Host "[skip] canonical_sessions.py, canonical_crossbatch.py, canonical_volume_shift.py"
    Write-Host "       (raw traces for batch2/batch3/scale05/scale20 are not shipped; committed JSONs are used)"
}

Write-Host "=== [3/3] Exporting manuscript table CSVs and verification report ==="
Invoke-Step "export_manuscript_tables.py" {
    & $Py "code/export_manuscript_tables.py" --results-dir $ResDir --out-dir (Join-Path $ResDir "tables")
}
Write-Host "All done. Table CSVs are in $ResDir\tables\."
