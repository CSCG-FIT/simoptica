# SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
# SPDX-License-Identifier: Apache-2.0

param(
  [ValidateSet("ON", "OFF")] [string]$EnableDlss = "ON",
  [ValidateSet("ON", "OFF")] [string]$EnableCuda = "ON",
  [string]$DlssSdkDir = "",
  [string]$BuildDir = "build",
  [string]$OutputDir = "",
  [switch]$AllCombos,
  [switch]$Clean
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonExe = (Get-Command python).Source
$Pybind11Dir = (& $PythonExe -c "import pybind11; print(pybind11.get_cmake_dir())").Trim()

if (-not $DlssSdkDir) {
  if ($env:DLSS_SDK_DIR -and (Test-Path $env:DLSS_SDK_DIR)) {
    $DlssSdkDir = $env:DLSS_SDK_DIR
  } elseif ($env:SIMOPTICA_DLSS_SDK_DIR -and (Test-Path $env:SIMOPTICA_DLSS_SDK_DIR)) {
    $DlssSdkDir = $env:SIMOPTICA_DLSS_SDK_DIR
  }
}

function Invoke-SimOpticaBuild {
  param([string]$Dlss, [string]$Cuda, [string]$BDir, [string]$ODir)
  $FullBDir = if ([System.IO.Path]::IsPathRooted($BDir)) { $BDir } else { Join-Path $RepoRoot $BDir }
  $FullODir = if ($ODir) {
    if ([System.IO.Path]::IsPathRooted($ODir)) { $ODir } else { Join-Path $RepoRoot $ODir }
  } else {
    Join-Path $RepoRoot "_bin/Release"
  }

  if ($Clean -and (Test-Path $FullBDir)) {
    $canonBuild = [System.IO.Path]::GetFullPath($FullBDir).TrimEnd('\', '/')
    $canonRepo = [System.IO.Path]::GetFullPath($RepoRoot).TrimEnd('\', '/')
    $rootPath = [System.IO.Path]::GetPathRoot($canonBuild).TrimEnd('\', '/')
    if ($canonBuild -ieq $rootPath -or $canonBuild -ieq $canonRepo -or $canonRepo.StartsWith($canonBuild + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
      throw "Refusing to clean unsafe directory: $canonBuild"
    }
    Remove-Item -Recurse -Force $canonBuild
  }

  $cmakeArgs = @(
    "-S", $RepoRoot,
    "-B", $FullBDir,
    "-DENABLE_DLSS=$Dlss",
    "-DENABLE_CUDA_INTEROP=$Cuda",
    "-DBUILD_PYTHON_MODULE=ON",
    "-DPython_EXECUTABLE=$PythonExe",
    "-DCMAKE_PREFIX_PATH=$Pybind11Dir",
    "-DSIMOPTICA_OUTPUT_DIR=$FullODir"
  )
  if ($Dlss -eq "ON") {
    $cmakeArgs += "-DDLSS_SDK_DIR=$DlssSdkDir"
  }

  Write-Host "=== SimOptica Windows Build: ENABLE_DLSS=$Dlss ENABLE_CUDA_INTEROP=$Cuda ==="
  & cmake @cmakeArgs
  if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($Dlss/$Cuda)" }
  & cmake --build $FullBDir --config Release --parallel
  if ($LASTEXITCODE -ne 0) { throw "CMake build failed ($Dlss/$Cuda)" }

  & $PythonExe -c "import sys; sys.path.insert(0, r'$FullODir'); import simoptica; print('IMPORTED:', simoptica.__file__, 'DLSS=', simoptica.BUILD_ENABLE_DLSS, 'CUDA=', simoptica.BUILD_ENABLE_CUDA_INTEROP)"
  if ($LASTEXITCODE -ne 0) { throw "Python import check failed ($Dlss/$Cuda)" }
}

if ($AllCombos) {
  $combos = @(
    @{ d="OFF"; c="OFF"; tag="dlss0-cuda0" },
    @{ d="ON";  c="OFF"; tag="dlss1-cuda0" },
    @{ d="OFF"; c="ON";  tag="dlss0-cuda1" },
    @{ d="ON";  c="ON";  tag="dlss1-cuda1" }
  )
  foreach ($combo in $combos) {
    $b = "build-combo-$($combo.tag)"
    $o = if ($combo.d -eq "ON" -and $combo.c -eq "ON") { "_bin/Release" } else { "_bin/$($combo.tag)" }
    Invoke-SimOpticaBuild -Dlss $combo.d -Cuda $combo.c -BDir $b -ODir $o
  }
} else {
  Invoke-SimOpticaBuild -Dlss $EnableDlss -Cuda $EnableCuda -BDir $BuildDir -ODir $OutputDir
}
