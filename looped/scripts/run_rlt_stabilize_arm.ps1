param(
    [Parameter(Mandatory = $true)][string]$Arm,
    [string[]]$ExtraArgs = @(),
    [int[]]$Seeds = @(0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    [string]$OutRoot = "results\rlt_stabilize\interventions",
    [string]$Python = ".venv-rocm\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
$armDir = Join-Path $OutRoot $Arm
New-Item -ItemType Directory -Force -Path $armDir | Out-Null
foreach ($seed in $Seeds) {
    $out = Join-Path $armDir "rlt_${Arm}_seed${seed}.json"
    $log = Join-Path $armDir "rlt_${Arm}_seed${seed}.log"
    if (Test-Path $out) {
        Write-Output "SKIP existing $out"
        continue
    }
    & $Python -m ecore_lite.train_rlt_diag `
        --steps 2500 --batch-size 128 --d-model 128 --d-ff 256 --max-pos 64 `
        --seed $seed --device cuda --out $out @ExtraArgs *> $log
    if ($LASTEXITCODE -ne 0) {
        Write-Output "FAILED arm=$Arm seed=$seed exit=$LASTEXITCODE log=$log"
        exit $LASTEXITCODE
    }
    Write-Output "DONE arm=$Arm seed=$seed"
}
exit 0
