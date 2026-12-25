param(
    [string]$DatasetRoot = "E:\Multi-Fusion_EvaluateMetric\dataset\lytro-20-20260526-105959-baseline",
    [string]$InputDir = "",
    [string]$OutputDir = "",
    [string]$DatasetName = "",
    [ValidateSet("DATFuse", "DenseFuse", "RFN-Nest", "SwinFusion", "U2Fusion", "LRRNet")]
    [string[]]$Methods = @("DATFuse", "DenseFuse", "RFN-Nest", "SwinFusion", "U2Fusion", "LRRNet"),
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$TorchDevice = "auto",
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$TensorFlowDevice = "cpu",
    [ValidateSet("addition", "l1")]
    [string]$DenseFuseStrategy = "addition",
    [int]$ExpectedCount = 0,
    [string]$PyTorchPython = "E:\Anaconda_envs\envs\CellDetecting\python.exe",
    [string]$TensorFlowPython = "E:\Anaconda_envs\envs\U2fusion\python.exe",
    [switch]$PrepareOnly,
    [switch]$SkipPrepare,
    [switch]$SkipValidation,
    [switch]$CleanOutput
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$BaselineRoot = $PSScriptRoot
$SupportedMethods = @("DATFuse", "DenseFuse", "RFN-Nest", "SwinFusion", "U2Fusion", "LRRNet")

function Convert-ToFullPath {
    param([Parameter(Mandatory = $true)][string]$Path)
    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }
    return [System.IO.Path]::GetFullPath((Join-Path (Get-Location) $Path))
}

function Run-Checked {
    param([string]$Python, [string[]]$Arguments)
    Write-Host ">>> $Python $($Arguments -join ' ')"
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Baseline command failed: $Python $($Arguments -join ' ')"
    }
}

if ($PrepareOnly -and $SkipPrepare) {
    throw "-PrepareOnly and -SkipPrepare cannot be used together."
}
if ($ExpectedCount -lt 0) {
    throw "-ExpectedCount must be zero (automatic) or a positive integer."
}
if (-not (Test-Path -LiteralPath $PyTorchPython -PathType Leaf)) {
    throw "PyTorch Python executable not found: $PyTorchPython"
}
$DatasetRootPath = Convert-ToFullPath $DatasetRoot
if ([string]::IsNullOrWhiteSpace($InputDir)) {
    $InputRoot = Join-Path $DatasetRootPath "input"
} else {
    $InputRoot = Convert-ToFullPath $InputDir
}
if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    if ([string]::IsNullOrWhiteSpace($InputDir)) {
        $OutputRoot = Join-Path $DatasetRootPath "output"
    } else {
        $OutputRoot = Join-Path (Split-Path -Parent $InputRoot) "output"
    }
} else {
    $OutputRoot = Convert-ToFullPath $OutputDir
}
if (-not (Test-Path -LiteralPath $InputRoot -PathType Container)) {
    throw "Input directory not found: $InputRoot"
}

if ([string]::IsNullOrWhiteSpace($DatasetName)) {
    $inputLeaf = Split-Path -Leaf $InputRoot
    if ($inputLeaf -ieq "input") {
        $EffectiveDatasetName = Split-Path -Leaf (Split-Path -Parent $InputRoot)
    } else {
        $EffectiveDatasetName = $inputLeaf
    }
} else {
    $EffectiveDatasetName = $DatasetName
}
$EffectiveDatasetName = [regex]::Replace($EffectiveDatasetName, '[\x00-\x1F<>:"/\\|?*]', '_').Trim()
if ([string]::IsNullOrWhiteSpace($EffectiveDatasetName) -or $EffectiveDatasetName -in @(".", "..")) {
    throw "Dataset name is empty or invalid. Pass a safe value with -DatasetName."
}

$SelectedMethods = @($SupportedMethods | Where-Object { $Methods -contains $_ })
if ($SelectedMethods.Count -eq 0) {
    throw "At least one baseline method must be selected."
}
$NeedsTensorFlow = ($SelectedMethods -contains "DenseFuse") -or ($SelectedMethods -contains "U2Fusion")
if ($NeedsTensorFlow -and -not $PrepareOnly -and -not (Test-Path -LiteralPath $TensorFlowPython -PathType Leaf)) {
    throw "TensorFlow Python executable not found: $TensorFlowPython"
}

Write-Host "Dataset name : $EffectiveDatasetName"
Write-Host "Input         : $InputRoot"
Write-Host "Output        : $OutputRoot"
Write-Host "Methods       : $($SelectedMethods -join ', ')"
Write-Host "Torch device  : $TorchDevice"
Write-Host "TF device     : $TensorFlowDevice"

if (-not $SkipPrepare) {
    $prepareArguments = @(
        (Join-Path $BaselineRoot "prepare_lytro_inputs.py"),
        "--input-dir", $InputRoot,
        "--name", $EffectiveDatasetName,
        "--methods"
    ) + $SelectedMethods
    Run-Checked $PyTorchPython $prepareArguments
} else {
    Write-Host "Skipping input preparation; existing prepared manifests will be used."
}

$PreparedCounts = @()
foreach ($method in $SelectedMethods) {
    $manifestPath = Join-Path $BaselineRoot "official\$method\evaluation\$EffectiveDatasetName\pairs.json"
    if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
        throw "Prepared pair manifest not found for ${method}: $manifestPath"
    }
    $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
    $PreparedCounts += [int]$manifest.count
}
$UniqueCounts = @($PreparedCounts | Select-Object -Unique)
if ($UniqueCounts.Count -ne 1 -or $UniqueCounts[0] -le 0) {
    throw "Prepared manifests do not contain one consistent positive pair count."
}
$PreparedCount = [int]$UniqueCounts[0]
$EffectiveExpectedCount = if ($ExpectedCount -gt 0) { $ExpectedCount } else { $PreparedCount }
Write-Host "Prepared pairs : $PreparedCount"
Write-Host "Expected output: $EffectiveExpectedCount per method"

if ($PrepareOnly) {
    Write-Host "Input preparation completed. Model inference was not started."
    return
}

New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null
$OutputRootFull = [System.IO.Path]::GetFullPath($OutputRoot).TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
foreach ($method in $SelectedMethods) {
    $methodOutput = [System.IO.Path]::GetFullPath((Join-Path $OutputRoot $method))
    if (-not $methodOutput.StartsWith($OutputRootFull, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Unsafe method output path outside output root: $methodOutput"
    }
    if ($CleanOutput -and (Test-Path -LiteralPath $methodOutput)) {
        Remove-Item -LiteralPath $methodOutput -Recurse -Force
    } elseif (Test-Path -LiteralPath $methodOutput) {
        $existingImages = @(Get-ChildItem -LiteralPath $methodOutput -Filter "pair*.png" -File -ErrorAction SilentlyContinue)
        if ($existingImages.Count -gt 0) {
            Write-Warning "$methodOutput already contains $($existingImages.Count) pair images. Use -CleanOutput when replacing a dataset."
        }
    }
}

$MethodConfigs = @{
    "DATFuse" = @{ Runtime = "torch"; Script = "infer_datfuse.py"; Extra = @() }
    "DenseFuse" = @{ Runtime = "tensorflow"; Script = "infer_densefuse.py"; Extra = @("--strategy", $DenseFuseStrategy) }
    "RFN-Nest" = @{ Runtime = "torch"; Script = "infer_rfn_nest.py"; Extra = @() }
    "SwinFusion" = @{ Runtime = "torch"; Script = "infer_swinfusion.py"; Extra = @() }
    "U2Fusion" = @{ Runtime = "tensorflow"; Script = "infer_u2fusion.py"; Extra = @() }
    "LRRNet" = @{ Runtime = "torch"; Script = "infer_lrrnet.py"; Extra = @() }
}

foreach ($method in $SelectedMethods) {
    $config = $MethodConfigs[$method]
    $python = if ($config.Runtime -eq "torch") { $PyTorchPython } else { $TensorFlowPython }
    $device = if ($config.Runtime -eq "torch") { $TorchDevice } else { $TensorFlowDevice }
    $arguments = @(
        (Join-Path $BaselineRoot "runners\$($config.Script)"),
        "--input-dir", (Join-Path $BaselineRoot "official\$method\evaluation\$EffectiveDatasetName"),
        "--output-dir", (Join-Path $OutputRoot $method),
        "--device", $device
    ) + @($config.Extra)
    Run-Checked $python $arguments
}

if (-not $SkipValidation) {
    $validationArguments = @(
        (Join-Path $BaselineRoot "validate_outputs.py"),
        "--output-root", $OutputRoot,
        "--expected-count", [string]$EffectiveExpectedCount,
        "--methods"
    ) + $SelectedMethods
    Run-Checked $PyTorchPython $validationArguments
} else {
    Write-Host "Output validation was skipped."
}

Write-Host "Completed. Results: $OutputRoot"
