<#
.SYNOPSIS
    Build or update the Windows teleop environment (conda + uv.lock), README "Windows".

.DESCRIPTION
    1. Creates the conda environment from environment.yml (pinocchio from conda-forge),
       or updates it when it exists.
    2. Installs every other package at uv.lock's version (extras teleop, manus, test),
       without the PyPI pinocchio packages, which have no Windows build.
    3. Installs this repository into the environment in editable mode.
    4. Stores the optional folders in the environment's variables, so they are set on
       every `conda activate`.
    Run it again after a pull that changes uv.lock or environment.yml.

.PARAMETER DescriptionDir
    The orcahand_description checkout; stored as ORCAHAND_DESCRIPTION_DIR. Without it,
    teleop looks in ~/Documents/orcahand_description.

.PARAMETER ManusSdkDir
    The unpacked MANUS SDK for Windows (the folder with Python\manus_sdk); its Python
    folder is stored as PYTHONPATH, so the glove bridge finds the SDK.

.EXAMPLE
    .\scripts\setup_windows.ps1 -DescriptionDir C:\code\orcahand_description -ManusSdkDir C:\MANUS_SDK
#>
param(
    [string]$Name = "orca-teleop",
    [string]$DescriptionDir,
    [string]$ManusSdkDir
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot

function Invoke-Checked {
    # The exit code decides: native commands don't stop the script on failure by
    # themselves, and in Windows PowerShell 5.1 a captured stderr line (conda's tips)
    # would stop it under "Stop".
    $ErrorActionPreference = "Continue"
    & $args[0] @($args | Select-Object -Skip 1)
    if ($LASTEXITCODE -ne 0) { throw "failed (exit $LASTEXITCODE): $($args -join ' ')" }
}

function Get-PlainPath([string]$Path) {
    # The file system path Python can read: Convert-Path gives \\server\share, not
    # PowerShell's provider form, for a network folder. No trailing backslash except on a
    # drive root, so the value stays a plain path when conda quotes it.
    $full = Convert-Path -LiteralPath $Path
    if ($full -match '^[A-Za-z]:\\$') { return $full }
    return $full.TrimEnd('\')
}

$conda = if ($env:CONDA_EXE) { $env:CONDA_EXE } else { (Get-Command conda.exe -ErrorAction SilentlyContinue).Source }
if (-not $conda) {
    $conda = Join-Path $HOME "miniforge3\Scripts\conda.exe"
    if (-not (Test-Path -LiteralPath $conda)) { throw "conda not found: install Miniforge (README, Windows)" }
}
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw "uv not found: install uv (README, Windows)" }
if ($ManusSdkDir -and -not (Test-Path -LiteralPath (Join-Path $ManusSdkDir "Python\manus_sdk"))) {
    throw "no Python\manus_sdk in ${ManusSdkDir}: give the unpacked MANUS SDK folder"
}
if ($DescriptionDir -and -not (Test-Path -LiteralPath (Join-Path $DescriptionDir "v2"))) {
    throw "no v2 folder in ${DescriptionDir}: give the orcahand_description checkout"
}

$envs = (Invoke-Checked $conda env list --json | ConvertFrom-Json).envs
if ($envs | Where-Object { (Split-Path -Leaf $_) -eq $Name }) {
    Write-Host "Updating the conda environment $Name"
    Invoke-Checked $conda env update -n $Name -f (Join-Path $repo "environment.yml")
} else {
    Write-Host "Creating the conda environment $Name"
    Invoke-Checked $conda env create -n $Name -f (Join-Path $repo "environment.yml")
}

# uv.lock's versions; pinocchio and the packages only PyPI's build of it needs come from
# conda (environment.yml). pip evaluates each line's markers (Python version, OS).
$requirements = Join-Path ([IO.Path]::GetTempPath()) "orca_teleop_windows_requirements.txt"
$fromConda = '^(pin|libpinocchio|eigenpy|coal|libcoal|cmeel|cmeel-[a-z0-9-]+)=='
Push-Location $repo
try {
    $locked = Invoke-Checked uv export --frozen --extra teleop --extra manus --extra test `
        --no-hashes --no-emit-project --no-header --no-annotate
} finally {
    Pop-Location
}
$locked | Where-Object { $_ -notmatch $fromConda } | Set-Content -Encoding ascii $requirements

Write-Host "Installing uv.lock's packages"
Invoke-Checked $conda run -n $Name --no-capture-output python -m pip install --no-deps -r $requirements
Invoke-Checked $conda run -n $Name --no-capture-output python -m pip install --no-deps -e $repo

if ($DescriptionDir) {
    Invoke-Checked $conda env config vars set -n $Name "ORCAHAND_DESCRIPTION_DIR=$(Get-PlainPath $DescriptionDir)"
}
if ($ManusSdkDir) {
    Invoke-Checked $conda env config vars set -n $Name "PYTHONPATH=$(Get-PlainPath (Join-Path $ManusSdkDir 'Python'))"
}

Invoke-Checked $conda run -n $Name python -c "import torch, pinocchio, nlopt, zmq, orca_teleop; print('orca-teleop environment ready')"
Write-Host "Done. Open a new terminal, then: conda activate $Name"
