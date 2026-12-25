param([Parameter(Mandatory=$true)][string]$Model,[Parameter(Mandatory=$true)][string]$Venv)
$ErrorActionPreference="Stop"
$rt=Join-Path $Venv 'Lib/site-packages/nvidia/cuda_runtime'
$env:CUPY_COMPILE_WITH_PTX="1"
$env:LIB=$null
$env:LDFLAGS=$null
$work=Join-Path $env:TEMP ("ndcuda-"+[guid]::NewGuid().ToString("N"))
Push-Location $PSScriptRoot
try {
    & "$Venv/Scripts/python.exe" prepare.py $Model
    if($LASTEXITCODE){throw "CUDA validation failed"}
    New-Item -ItemType Directory -Path $work | Out-Null
    Copy-Item -Path src,package.blood,bridge.c -Destination $work -Recurse
    New-Item -ItemType Directory "$work/build" | Out-Null
    Copy-Item build/weights.h "$work/build"
    Copy-Item "$rt/include" "$work/cuda_headers" -Recurse
    Copy-Item "$rt/lib/x64/cuda.lib" $work
    Set-Location $work
    blood build --release -o ndcuda.exe
    if($LASTEXITCODE){throw "Blood build failed"}
    Copy-Item ndcuda.exe "$PSScriptRoot/build/ndcuda.exe"
} finally {Pop-Location}
