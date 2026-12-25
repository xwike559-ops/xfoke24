param(
    [string]$OutputRoot = (Join-Path $PSScriptRoot "official"),
    [switch]$SourceOnly,
    [switch]$WeightsOnly
)

$ErrorActionPreference = "Stop"

$repositories = @(
    @{
        Name = "DeepM2CDL"
        Repo = "JingyiXu404/TPAMI-DeepM2CDL"
        Tree = "80136711c5dd1a8bda7980cc7356e8f861d7a860"
        Source = @(
            '^README\.md$',
            '^Multi-Focus_Fusion/code/MMIF_test_mf\.py$',
            '^Multi-Focus_Fusion/code/freeze\.py$',
            '^Multi-Focus_Fusion/code/data/.*\.py$',
            '^Multi-Focus_Fusion/code/models/.*\.py$',
            '^Multi-Focus_Fusion/code/utils/.*\.py$',
            '^Multi-Focus_Fusion/code/options/MMIF_test_mf\.json$'
        )
        Weights = @()
    },
    @{
        Name = "DenseFuse"
        Repo = "hli1221/imagefusion_densefuse"
        Tree = "ef23f0f06c4fce7a6c2c04c9d20119e3d96507b9"
        Source = @('^README\.md$', '^(?!__pycache__/).*\.py$')
        Weights = @('^models/densefuse_gray\.zip$')
    },
    @{
        Name = "RFN-Nest"
        Repo = "hli1221/imagefusion-rfn-nest"
        Tree = "76e4e0500a3d818068f31942d7d5ed874c36c37b"
        Source = @('^README\.md$', '^(?!__pycache__/).*\.py$')
        Weights = @('^models/.*\.zip$')
    },
    @{
        Name = "SwinFusion"
        Repo = "Linfeng-Tang/SwinFusion"
        Tree = "ab8c9ee46a4111527b9b55b6d0e77715f2593ada"
        Source = @(
            '^README\.md$',
            '^test_swinfusion\.py$',
            '^models/(?!__pycache__/).*\.(py|cpp|cu)$',
            '^utils/(?!__pycache__/).*\.py$',
            '^options/swinir/train_swinfusion_mff\.json$',
            '^Model/Multi_Focus_Fusion/Multi_Focus_Fusion/options/.*\.json$'
        )
        Weights = @('^Model/Multi_Focus_Fusion/Multi_Focus_Fusion/models/10000_E\.pth$')
    },
    @{
        Name = "DATFuse"
        Repo = "tthinking/DATFuse"
        Tree = "0cd93f15fb5552c7aef79b7be56726c863d6c5ba"
        Source = @('^README\.md$', '^Test\.py$', '^Networks/.*\.py$', '^losses/.*\.py$')
        Weights = @('^model_10\.pth$')
    },
    @{
        Name = "U2Fusion"
        Repo = "hanna-xu/U2Fusion"
        Tree = "0a5882140df67b3e0b588e1f2233e18cf944f1a4"
        Source = @('^README\.md$', '^(?!.*__pycache__/).*\.py$')
        Weights = @('^model/model\.ckpt\.(data-00000-of-00001|index|meta)$')
    },
    @{
        Name = "LRRNet"
        Repo = "hli1221/imagefusion-LRRNet"
        Tree = "e489fc325ea6acb9b7327b1de2c0cc4a09172ba4"
        Source = @('^README\.md$', '^.*\.py$', '^model/vgg/README\.md$')
        Weights = @('^model/.*\.model$')
    }
)

function Test-AnyPattern {
    param([string]$Path, [string[]]$Patterns)
    foreach ($pattern in $Patterns) {
        if ($Path -match $pattern) { return $true }
    }
    return $false
}

function Download-Blob {
    param([object]$Blob, [string]$Destination)

    if ((Test-Path -LiteralPath $Destination) -and
        ((Get-Item -LiteralPath $Destination).Length -eq $Blob.size)) {
        Write-Host "  exists  $($Blob.path)"
        return
    }

    $parent = Split-Path -Parent $Destination
    New-Item -ItemType Directory -Force -Path $parent | Out-Null
    $temp = "$Destination.part"
    & curl.exe -sS -L --retry 5 --retry-all-errors `
        -H "Accept: application/vnd.github.raw+json" `
        -H "User-Agent: Codex-baseline-deployer" `
        $Blob.url -o $temp
    if ($LASTEXITCODE -ne 0) {
        throw "Download failed: $($Blob.path)"
    }
    if ((Get-Item -LiteralPath $temp).Length -ne $Blob.size) {
        throw "Size mismatch: $($Blob.path)"
    }
    Move-Item -LiteralPath $temp -Destination $Destination -Force
    Write-Host "  saved   $($Blob.path)"
}

New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null

foreach ($repository in $repositories) {
    Write-Host "[$($repository.Name)]"
    $treeUrl = "https://api.github.com/repos/$($repository.Repo)/git/trees/$($repository.Tree)?recursive=1"
    $treeFile = Join-Path $env:TEMP "$($repository.Name)-tree.json"
    & curl.exe -sS -L --retry 5 --retry-all-errors `
        -H "Accept: application/vnd.github+json" `
        -H "User-Agent: Codex-baseline-deployer" `
        $treeUrl -o $treeFile
    if ($LASTEXITCODE -ne 0) { throw "Tree download failed: $($repository.Repo)" }

    $tree = Get-Content -LiteralPath $treeFile -Raw | ConvertFrom-Json
    if ($tree.truncated) { throw "Truncated GitHub tree: $($repository.Repo)" }

    foreach ($blob in $tree.tree) {
        if ($blob.type -ne "blob") { continue }
        $isSource = Test-AnyPattern -Path $blob.path -Patterns $repository.Source
        $isWeight = Test-AnyPattern -Path $blob.path -Patterns $repository.Weights
        if ($SourceOnly -and -not $isSource) { continue }
        if ($WeightsOnly -and -not $isWeight) { continue }
        if (-not $SourceOnly -and -not $WeightsOnly -and -not ($isSource -or $isWeight)) { continue }

        $destination = Join-Path (Join-Path $OutputRoot $repository.Name) $blob.path
        Download-Blob -Blob $blob -Destination $destination
    }
}

Write-Host "Official baseline files are available in: $OutputRoot"
