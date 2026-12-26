param(
    [switch]$SkipNeural,
    [int]$Threads = 6
)

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root

python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "pytest failed" }

python -m ecore_lite.spectral_audit
if ($LASTEXITCODE -ne 0) { throw "spectral audit failed" }

python -m ecore_lite.memory_poison --output results\memory_poison.json
if ($LASTEXITCODE -ne 0) { throw "memory poison run failed" }

python -m ecore_lite.make_figures
if ($LASTEXITCODE -ne 0) { throw "memory figure failed" }

if (-not $SkipNeural) {
    $common = @(
        "--steps", "2500",
        "--batch-size", "128",
        "--d-model", "64",
        "--d-ff", "128",
        "--loops", "8",
        "--threads", "$Threads"
    )
    foreach ($seed in 0, 1, 2) {
        foreach ($kind in "ffn", "looped", "looped_moe", "rlt") {
            $cliArgs = @(
                "-m", "ecore_lite.train_permutation",
                "--kind", $kind
            ) + $common + @(
                "--seed", "$seed",
                "--out", "results\permutation\main\${kind}_seed${seed}.json"
            )
            if ($kind -eq "looped_moe") {
                $cliArgs += @("--n-experts", "4", "--aux-coef", "0.01")
            }
            & python @cliArgs
            if ($LASTEXITCODE -ne 0) { throw "training failed: $kind seed=$seed" }
        }
    }
}

python -m ecore_lite.analyze_permutation
if ($LASTEXITCODE -ne 0) { throw "aggregation failed" }

if (Test-Path (Join-Path $root "results\permutation_gpu\w128")) {
    python -m ecore_lite.analyze_scaling
    if ($LASTEXITCODE -ne 0) { throw "GPU scaling aggregation failed" }
}

Write-Host "Done. Results are in $root\results"
