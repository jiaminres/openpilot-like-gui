param(
    [string]$CausalConv1dDir,
    [string]$PythonExe,
    [string]$CudaPath,
    [string]$VisualStudioDir,
    [string]$CudaArchs = "120",
    [string]$LocalVersion = "win120",
    [int]$MaxJobs = 4,
    [switch]$Clean,
    [switch]$Install
)

$ErrorActionPreference = "Stop"

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
if (-not $CausalConv1dDir) {
    $CausalConv1dDir = Join-Path $repoRoot "third_party\causal-conv1d"
}
if (-not $PythonExe) {
    $PythonExe = Join-Path $repoRoot ".venv\Scripts\python.exe"
}
if (-not $CudaPath) {
    $CudaPath = if ($env:CUDA_PATH) { $env:CUDA_PATH } else { "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1" }
}

$causalDir = (Resolve-Path $CausalConv1dDir).Path
$python = (Resolve-Path $PythonExe).Path
$cuda = (Resolve-Path $CudaPath).Path
$venvScripts = Split-Path $python -Parent
$patchPath = Join-Path $repoRoot "third_party\patches\causal-conv1d-windows-build.patch"

$setupPath = Join-Path $causalDir "setup.py"
$setupText = Get-Content -LiteralPath $setupPath -Raw
if ($setupText -notmatch "CAUSAL_CONV1D_CUDA_ARCHS") {
    if (-not (Test-Path -LiteralPath $patchPath)) {
        throw "Required causal-conv1d Windows patch was not found at $patchPath"
    }
    git -C $causalDir apply $patchPath
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to apply causal-conv1d Windows patch: $patchPath"
    }
}

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path -LiteralPath $vswhere) {
    $vsInstall = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
} else {
    $vsInstall = $null
}
if (-not $vsInstall -and $VisualStudioDir) {
    $vsInstall = (Resolve-Path -LiteralPath $VisualStudioDir).Path
}
if (-not $vsInstall) {
    throw "Visual Studio Build Tools with MSVC x64 tools was not found. Pass -VisualStudioDir when vswhere cannot locate it."
}

$vcvars = Join-Path $vsInstall "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path -LiteralPath $vcvars)) {
    throw "vcvars64.bat was not found at $vcvars"
}

if ($Clean) {
    foreach ($name in @("build", "dist", "causal_conv1d.egg-info")) {
        $target = Join-Path $causalDir $name
        if (Test-Path -LiteralPath $target) {
            $resolved = (Resolve-Path -LiteralPath $target).Path
            if (-not $resolved.StartsWith($causalDir)) {
                throw "Refusing to remove path outside causal-conv1d: $resolved"
            }
            Remove-Item -LiteralPath $resolved -Recurse -Force
        }
    }
}

$cmdParts = @(
    "set `"PATH=$venvScripts;%PATH%`"",
    "set `"VSLANG=1033`"",
    "call `"$vcvars`"",
    "set `"DISTUTILS_USE_SDK=1`"",
    "set `"MSSdk=1`"",
    "set `"TORCH_DONT_CHECK_COMPILER_ABI=1`"",
    "set `"CAUSAL_CONV1D_FORCE_BUILD=TRUE`"",
    "set `"CAUSAL_CONV1D_CUDA_ARCHS=$CudaArchs`"",
    "set `"CAUSAL_CONV1D_LOCAL_VERSION=$LocalVersion`"",
    "set `"MAX_JOBS=$MaxJobs`"",
    "set `"CUDA_HOME=$cuda`"",
    "set `"CUDA_PATH=$cuda`"",
    "`"$python`" setup.py bdist_wheel"
)

Push-Location $causalDir
try {
    cmd.exe /d /s /c ($cmdParts -join " && ")
    if ($LASTEXITCODE -ne 0) {
        throw "causal-conv1d build failed with exit code $LASTEXITCODE"
    }

    if ($Install) {
        $wheel = Get-ChildItem -LiteralPath (Join-Path $causalDir "dist") -Filter "*.whl" |
            Sort-Object LastWriteTime -Descending |
            Select-Object -First 1
        if (-not $wheel) {
            throw "No causal-conv1d wheel was produced."
        }
        & $python -m pip install --force-reinstall --no-deps $wheel.FullName
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to install causal-conv1d wheel: $($wheel.FullName)"
        }
    }
} finally {
    Pop-Location
}
