#!/usr/bin/env pwsh
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# RDNA 1 "not covered by ROCm" wording; Polaris (gfx803) exercises it, since RDNA 1 routes.

$ErrorActionPreference = "Stop"
$root = (Resolve-Path ([System.IO.Path]::Combine($PSScriptRoot, "..", ".."))).Path

$failures = 0
function Check($name, $cond) {
    if ($cond) { Write-Host "  PASS  $name" }
    else { Write-Host "  FAIL  $name" -ForegroundColor Red; $script:failures++ }
}

# Invoke-Expression must run at script scope; inside a function the value is lost.
function Get-AssignmentSource($path, $varName) {
    $errors = $null
    $ast = [System.Management.Automation.Language.Parser]::ParseFile($path, [ref]$null, [ref]$errors)
    if ($errors) { $errors | ForEach-Object { $_.ToString() }; throw "$path has parse errors" }
    $hits = $ast.FindAll({ param($n)
        $n -is [System.Management.Automation.Language.AssignmentStatementAst] -and
        $n.Left.Extent.Text -eq $varName
    }, $true)
    if ($hits.Count -lt 1) { throw "expected $varName in $path, found none" }
    return $hits[0].Extent.Text
}

foreach ($file in @("install.ps1", "studio/setup.ps1")) {
    $path = Join-Path $root $file
    Write-Host ""
    Write-Host "=== $file ==="

    Invoke-Expression (Get-AssignmentSource $path '$unsupportedNameArchTable')

    function Resolve-Unsupported($name) {
        foreach ($row in $unsupportedNameArchTable) {
            if ($name -match $row.P) { return $row.A }
        }
        return $null
    }

    Check "RX 5700 XT no longer unsupported (routes on Windows, #11614)" ($null -eq (Resolve-Unsupported "AMD Radeon RX 5700 XT"))
    Check "RX 5700 no longer unsupported (routes on Windows, #11614)" ($null -eq (Resolve-Unsupported "AMD Radeon RX 5700"))
    Check "RX 5600 XT no longer unsupported (routes on Windows, #11614)" ($null -eq (Resolve-Unsupported "AMD Radeon RX 5600 XT"))
    Check "Radeon Pro 5600 XT no longer unsupported (routes on Windows, #11614)" ($null -eq (Resolve-Unsupported "AMD Radeon Pro 5600 XT"))
    Check "Radeon Pro V520 no longer unsupported (routes on Windows, #11614)" ($null -eq (Resolve-Unsupported "AMD Radeon Pro V520"))
    Check "Radeon Pro 5600M no longer unsupported (routes on Windows, #11614)" ($null -eq (Resolve-Unsupported "AMD Radeon Pro 5600M"))
    Check "RX 5500 XT no longer unsupported (routes on Windows, #11614)" ($null -eq (Resolve-Unsupported "AMD Radeon RX 5500 XT"))
    Check "Radeon Pro W5700 no longer unsupported (routes on Windows, #11614)" ($null -eq (Resolve-Unsupported "AMD Radeon Pro W5700"))
    Check "Radeon Pro W5700X no longer unsupported (routes on Windows, #11614)" ($null -eq (Resolve-Unsupported "AMD Radeon Pro W5700X"))
    Check "Radeon Pro W5500 no longer unsupported (routes on Windows, #11614)" ($null -eq (Resolve-Unsupported "AMD Radeon Pro W5500"))
    Check "Radeon Pro W5500M no longer unsupported (routes on Windows, #11614)" ($null -eq (Resolve-Unsupported "AMD Radeon Pro W5500M"))
    Check "Radeon Pro W5300M no longer unsupported (routes on Windows, #11614)" ($null -eq (Resolve-Unsupported "AMD Radeon Pro W5300M"))
    Check "RX 5300 no longer unsupported (routes on Windows, #11614)" ($null -eq (Resolve-Unsupported "AMD Radeon RX 5300"))
    Check "RX 5300M no longer unsupported (routes on Windows, #11614)" ($null -eq (Resolve-Unsupported "AMD Radeon RX 5300M"))
    Check "Radeon Pro 5700 XT no longer unsupported (routes on Windows, #11614)" ($null -eq (Resolve-Unsupported "AMD Radeon Pro 5700 XT"))
    Check "Radeon Pro 5700 no longer unsupported (routes on Windows, #11614)" ($null -eq (Resolve-Unsupported "AMD Radeon Pro 5700"))
    # "W5700" must not be read out of "W7500".
    Check "PRO W7500 unclaimed"            ($null -eq (Resolve-Unsupported "AMD Radeon PRO W7500"))
    Check "PRO W6500 unclaimed"            ($null -eq (Resolve-Unsupported "AMD Radeon PRO W6500"))
    Check "PRO W6400 unclaimed"            ($null -eq (Resolve-Unsupported "AMD Radeon PRO W6400"))

    Check "RX 580 -> gfx803"               ((Resolve-Unsupported "AMD Radeon RX 580") -eq 'gfx803')
    Check "RX 580 Series -> gfx803"        ((Resolve-Unsupported "AMD Radeon RX 580 Series") -eq 'gfx803')
    Check "RX 570 -> gfx803"               ((Resolve-Unsupported "AMD Radeon RX 570") -eq 'gfx803')
    Check "RX 590 -> gfx803"               ((Resolve-Unsupported "AMD Radeon RX 590") -eq 'gfx803')
    Check "RX 480 -> gfx803"               ((Resolve-Unsupported "AMD Radeon RX 480") -eq 'gfx803')
    Check "RX 470 -> gfx803"               ((Resolve-Unsupported "AMD Radeon RX 470") -eq 'gfx803')
    Check "Radeon Pro WX 7100 -> gfx803"   ((Resolve-Unsupported "AMD Radeon Pro WX 7100") -eq 'gfx803')
    Check "Radeon Pro WX 5100 -> gfx803"   ((Resolve-Unsupported "AMD Radeon Pro WX 5100") -eq 'gfx803')

    # Polaris 11/12 is a different die, deliberately absent: never guess an arch.
    Check "RX 560 unclaimed"               ($null -eq (Resolve-Unsupported "AMD Radeon RX 560"))
    Check "RX 550 unclaimed"               ($null -eq (Resolve-Unsupported "AMD Radeon RX 550"))
    Check "RX 460 unclaimed"               ($null -eq (Resolve-Unsupported "AMD Radeon RX 460"))

    # "RX 570" prefixes "RX 5700": matched ALONE, since table order hides a dropped (?!0).
    $polarisPattern = @($unsupportedNameArchTable | Where-Object { $_.A -eq 'gfx803' })[0].P
    foreach ($rdna1 in @("AMD Radeon RX 5700 XT", "AMD Radeon RX 5700", "AMD Radeon RX 5500 XT")) {
        Check "Polaris pattern alone does not claim '$rdna1'" (-not ($rdna1 -match $polarisPattern))
    }

    # A hit here would print "ROCm does not cover this" at a card that has wheels.
    Check "RX 9070 XT unclaimed"           ($null -eq (Resolve-Unsupported "AMD Radeon RX 9070 XT"))
    Check "RX 9060 XT unclaimed"           ($null -eq (Resolve-Unsupported "AMD Radeon RX 9060 XT"))
    Check "RX 7900 XTX unclaimed"          ($null -eq (Resolve-Unsupported "AMD Radeon RX 7900 XTX"))
    Check "RX 6800 XT unclaimed"           ($null -eq (Resolve-Unsupported "AMD Radeon RX 6800 XT"))
    Check "8060S Graphics unclaimed"       ($null -eq (Resolve-Unsupported "AMD Radeon 8060S Graphics"))
    Check "RTX 4090 unclaimed"             ($null -eq (Resolve-Unsupported "NVIDIA GeForce RTX 4090"))

    Invoke-Expression (Get-AssignmentSource $path '$nameArchTable')
    function Resolve-Supported($name) {
        foreach ($row in $nameArchTable) {
            if ($name -match $row.P) { return $row.A }
        }
        return $null
    }
    Check "RX 5700 XT -> gfx1010 (supported)"      ((Resolve-Supported "AMD Radeon RX 5700 XT") -eq 'gfx1010')
    Check "RX 5600 XT -> gfx1010 (supported)"      ((Resolve-Supported "AMD Radeon RX 5600 XT") -eq 'gfx1010')
    Check "Radeon Pro W5700 -> gfx1010 (supported)" ((Resolve-Supported "AMD Radeon Pro W5700") -eq 'gfx1010')
    Check "Radeon Pro V520 -> gfx1011 (supported)" ((Resolve-Supported "AMD Radeon Pro V520") -eq 'gfx1011')
    Check "RX 5500 XT -> gfx1012 (supported)"      ((Resolve-Supported "AMD Radeon RX 5500 XT") -eq 'gfx1012')
    Check "RX 570 still gets no supported arch"   ($null -eq (Resolve-Supported "AMD Radeon RX 570"))
    Check "RX 580 still gets no supported arch"   ($null -eq (Resolve-Supported "AMD Radeon RX 580"))
    Check "RX 9070 XT still maps to gfx1201"  ((Resolve-Supported "AMD Radeon RX 9070 XT") -eq 'gfx1201')

    $bothTables = @($unsupportedNameArchTable | ForEach-Object { $_.A }) |
        Where-Object { @($nameArchTable | ForEach-Object { $_.A }) -contains $_ }
    Check "the two tables share no arch"   ($bothTables.Count -eq 0)

    $src = (Get-Content -Raw $path) -replace "`r`n", "`n"

    $unsupArm = 'step "gpu" "AMD GPU detected ($'
    $unknownArm = 'step "gpu" "AMD GPU detected -- arch unknown"'
    Check "unsupported gpu arm is present"  ($src.Contains($unsupArm))
    Check "arch-unknown gpu arm is present" ($src.Contains($unknownArm))
    Check "unsupported arm precedes arch-unknown arm" `
        ($src.IndexOf($unsupArm) -ge 0 -and $src.IndexOf($unknownArm) -ge 0 -and
         $src.IndexOf($unsupArm) -lt $src.IndexOf($unknownArm))

    $disclaimer = "setting UNSLOTH_ROCM_GFX_ARCH will not change that for it."
    Check "unsupported arm says the override cannot help" ($src.Contains($disclaimer))

    $sdkAdvice = 'substep "Could not determine the GPU arch'
    Check "HIP SDK advice still exists for genuinely unknown cards" ($src.Contains($sdkAdvice))
    Check "HIP SDK advice comes after the unsupported arm" `
        ($src.IndexOf($sdkAdvice) -ge 0 -and $src.IndexOf($unsupArm) -ge 0 -and
         $src.IndexOf($unsupArm) -lt $src.IndexOf($sdkAdvice))

    # PRINTING lines only: the same phrases appear in comments explaining the branch.
    $emitted = @(($src -split "`n") | Where-Object {
        $_ -match 'substep\s+["'']' -and $_.TrimStart() -notmatch '^#'
    })
    Check "the emitted advice offers Vulkan" `
        (($emitted -join "`n").Contains("through Vulkan"))
    $setter = '$env:UNSLOTH_LLAMA_CPP_BACKEND = "vulkan"'
    Check "the emitted advice teaches the current spelling" `
        (($emitted -join "`n").Contains($setter))
    $posix = @($emitted | Where-Object { $_ -match 'UNSLOTH_LLAMA_CPP_BACKEND=vulkan' })
    Check "no emitted line gives a POSIX assignment" ($posix.Count -eq 0)
    $setterAst = [System.Management.Automation.Language.Parser]::ParseInput(
        $setter, [ref]$null, [ref]$null)
    Check "the taught setter parses as an assignment, not a command" `
        (@($setterAst.FindAll({ param($n)
            $n -is [System.Management.Automation.Language.AssignmentStatementAst] }, $true)).Count -eq 1)

    $teachesLegacy = @($emitted | Where-Object { $_ -match 'UNSLOTH_FORCE_VULKAN' })
    Check "the legacy spelling is not taught" ($teachesLegacy.Count -eq 0)

    $mentions = @(0..($emitted.Count - 1) | Where-Object {
        $emitted[$_].Contains($setter)
    })
    Check "at least one site names the Vulkan variable" ($mentions.Count -ge 1)
    foreach ($i in $mentions) {
        $window = ($emitted[$i..([Math]::Min($i + 3, $emitted.Count - 1))]) -join "`n"
        Check "the advice at emitted line $($i + 1) says it applies at install time" `
            ($window.Contains("install time"))
    }

    $chainAst = [System.Management.Automation.Language.Parser]::ParseFile(
        $path, [ref]$null, [ref]$null)
    $chains = @($chainAst.FindAll({ param($n)
        $n -is [System.Management.Automation.Language.IfStatementAst] -and
        ($n.Clauses | Where-Object { $_.Item1.Extent.Text -match 'ROCmUnsupportedGfxArch' }) -and
        ($n.Clauses | Where-Object { $_.Item2.Extent.Text -match 'step "gpu"' })
    }, $true))
    Check "the gpu report chain was found" ($chains.Count -eq 1)
    if ($chains.Count -eq 1) {
        $HasNvidiaSmi = $false
        $script:IsIntelXpu = $false
        $HasROCm = $false
        $HipSdkInstalled = $true
        $ROCmGpuLabel = "AMD Radeon RX 5700 XT"
        $ROCmGfxArch = $null
        $script:ROCmGfxArch = $null
        $ROCmUnsupportedGfxArch = "gfx1010"
        $script:ROCmUnsupportedGfxArch = "gfx1010"
        $winner = -1
        $unsupIdx = -1
        for ($c = 0; $c -lt $chains[0].Clauses.Count; $c++) {
            $cond = $chains[0].Clauses[$c].Item1.Extent.Text
            if ($cond -match 'ROCmUnsupportedGfxArch' -and $cond -notmatch '-not') { $unsupIdx = $c }
            if ($winner -lt 0 -and [bool](& ([scriptblock]::Create($cond)))) { $winner = $c }
        }
        Check "the unsupported arm exists in the chain" ($unsupIdx -ge 0)
        Check "an RDNA 1 host with the HIP SDK installed reaches the unsupported arm" `
            ($winner -eq $unsupIdx)
    }

    $tableSrc = Get-AssignmentSource $path '$unsupportedNameArchTable'
    Check "the table assigns no routable arch" (-not ($tableSrc -match 'gfx1(0[3-9]|1|2)'))

    $consumer = if ($file -eq "install.ps1") {
        'foreach ($row in $unsupportedNameArchTable) {'
    } else {
        '-Table $unsupportedNameArchTable'
    }
    Check "the table is consumed by the arch resolver" ($src.Contains($consumer))
    Check "the resolver feeds the variable the arms read" ($src -match 'ROCmUnsupportedGfxArch\s*=\s*(\$row\.A|Get-GfxArchFromGpuName)')
}

# Initialised OUTSIDE the `-not $HasNvidiaSmi` block, or Set-StrictMode aborts on NVIDIA.
$setupSrc = (Get-Content -Raw (Join-Path $root "studio/setup.ps1")) -replace "`r`n", "`n"
# Ask the parser: three `-not $HasNvidiaSmi` blocks exist and strings hold braces.
$setupAst = [System.Management.Automation.Language.Parser]::ParseFile(
    (Join-Path $root "studio/setup.ps1"), [ref]$null, [ref]$null)
$assignments = $setupAst.FindAll({
    param($n)
    $n -is [System.Management.Automation.Language.AssignmentStatementAst] -and
    $n.Left.Extent.Text -eq '$script:ROCmUnsupportedGfxArch'
}, $true)
Check "the unsupported-arch assignments were found" ($assignments.Count -gt 0)
$unconditional = @($assignments | Where-Object {
    $p = $_.Parent
    $nested = $false
    while ($null -ne $p) {
        if ($p -is [System.Management.Automation.Language.IfStatementAst]) { $nested = $true; break }
        $p = $p.Parent
    }
    -not $nested
})
Check "the unsupported-arch state is initialised outside every conditional" ($unconditional.Count -gt 0)

Write-Host ""
Write-Host "=== install.ps1 mixed-adapter guard ==="
$installPath = Join-Path $root "install.ps1"
$installAst = [System.Management.Automation.Language.Parser]::ParseFile($installPath, [ref]$null, [ref]$null)
$guardBlocks = @($installAst.FindAll({
    param($n)
    $n -is [System.Management.Automation.Language.IfStatementAst] -and
    $n.Extent.Text.Contains('$unsupportedNameArchTable') -and
    $n.Extent.Text.Contains('$ROCmUnsupportedGfxArch') -and
    $n.Extent.Text.Contains('$wmiAmdNames')
}, $true) | Sort-Object { $_.Extent.Text.Length })
Check "the unsupported lookup block consults the peer list" ($guardBlocks.Count -gt 0)

$peerAssign = @($installAst.FindAll({
    param($n)
    $n -is [System.Management.Automation.Language.AssignmentStatementAst] -and
    $n.Left.Extent.Text -eq '$wmiAmdNames' -and
    $n.Right.Extent.Text.Contains('$usePeers')
}, $true))
Check "install.ps1 fills the peer list from every adapter" ($peerAssign.Count -eq 1)

$peerBlock = $null
foreach ($assign in $peerAssign) {
    $node = $assign.Parent
    while ($node) {
        if ($node -is [System.Management.Automation.Language.IfStatementAst]) {
            $peerBlock = $node
            break
        }
        $node = $node.Parent
    }
}
Check "install.ps1's peer scan writes neither the label nor the arch" (
    $peerBlock -and
    -not $peerBlock.Extent.Text.Contains('$ROCmGpuLabel =') -and
    -not $peerBlock.Extent.Text.Contains('$ROCmGfxArch =')
)

$setupPath = Join-Path $root "studio/setup.ps1"
$setupAst = [System.Management.Automation.Language.Parser]::ParseFile($setupPath, [ref]$null, [ref]$null)
$setupPeer = @($setupAst.FindAll({
    param($n)
    $n -is [System.Management.Automation.Language.AssignmentStatementAst] -and
    $n.Left.Extent.Text -eq '$script:ROCmPeerLabels' -and
    $n.Right.Extent.Text.Contains('$usePeers')
}, $true))
Check "setup.ps1 keeps a separate report-only peer list" ($setupPeer.Count -eq 1)
$setupPeerBlock = $null
foreach ($assign in $setupPeer) {
    $node = $assign.Parent
    while ($node) {
        if ($node -is [System.Management.Automation.Language.IfStatementAst]) { $setupPeerBlock = $node; break }
        $node = $node.Parent
    }
}
Check "setup.ps1's peer scan writes neither the label nor the inference list" (
    $setupPeerBlock -and
    -not $setupPeerBlock.Extent.Text.Contains('$ROCmGpuLabel =') -and
    -not $setupPeerBlock.Extent.Text.Contains('$script:ROCmGpuLabels =')
)

# Suppression yields to HIP/ROCR_VISIBLE_DEVICES; CUDA_VISIBLE_DEVICES must NOT count.
foreach ($pair in @(
    @{ F = "install.ps1";      P = $installPath },
    @{ F = "studio/setup.ps1"; P = (Join-Path $root "studio/setup.ps1") }
)) {
    $text = (Get-Content -Raw $pair.P) -replace "`r`n", "`n"
    $i = $text.IndexOf('$unsupMasked = @(')
    Check "$($pair.F) yields the peer suppression to an AMD visible-device mask" ($i -ge 0)
    if ($i -ge 0) {
        $decl = $text.Substring($i, [Math]::Min(240, $text.Length - $i))
        Check "$($pair.F) counts HIP and ROCR in that mask" (
            $decl.Contains('HIP_VISIBLE_DEVICES') -and $decl.Contains('ROCR_VISIBLE_DEVICES')
        )
        Check "$($pair.F) does not count CUDA_VISIBLE_DEVICES" (
            -not $decl.Contains('CUDA_VISIBLE_DEVICES')
        )
        $window = $text.Substring($i, [Math]::Min(1200, $text.Length - $i))
        Check "$($pair.F) drops the verdict when the mask may name another adapter" (
            $window -match '(ROCmPeerLabels|wmiAmdNames)\.Count -gt (1|\$gpuNames\.Count)'
        )
    }
}

# Get-WmiObject is gone from PowerShell 7 and the scans catch silently.
foreach ($pair in @(
    @{ F = "install.ps1";      A = $installAst },
    @{ F = "studio/setup.ps1"; A = $setupAst }
)) {
    $wmiCalls = @($pair.A.FindAll({
        param($n)
        $n -is [System.Management.Automation.Language.CommandAst] -and
        $n.GetCommandName() -eq 'Get-WmiObject'
    }, $true))
    Check "$($pair.F) scans adapters with Get-CimInstance, not Get-WmiObject" ($wmiCalls.Count -eq 0)
}

Invoke-Expression (Get-AssignmentSource $installPath '$nameArchTable')
Invoke-Expression (Get-AssignmentSource $installPath '$unsupportedNameArchTable')

# Script scope: a function-local assignment lets "claims nothing" cases pass vacuously.
$guardCases = @(
    @{ N = "lone RX 580 is still named gfx803"
       L = "AMD Radeon RX 580"; A = @("AMD Radeon RX 580"); E = 'gfx803' }
    @{ N = "RX 580 beside an RX 7900 XTX claims nothing"
       L = "AMD Radeon RX 580"; A = @("AMD Radeon RX 580", "AMD Radeon RX 7900 XTX"); E = $null }
    @{ N = "RX 580 beside an RX 9070 XT claims nothing"
       L = "AMD Radeon RX 580"; A = @("AMD Radeon RX 580", "AMD Radeon RX 9070 XT"); E = $null }
    @{ N = "RX 580 beside an RX 5700 XT claims nothing (RDNA 1 routes, #11614)"
       L = "AMD Radeon RX 580"; A = @("AMD Radeon RX 580", "AMD Radeon RX 5700 XT"); E = $null }
    @{ N = "lone RX 5700 XT is not called unsupported"
       L = "AMD Radeon RX 5700 XT"; A = @("AMD Radeon RX 5700 XT"); E = $null }
    @{ N = "RX 580 beside an unmappable Radeon is still named"
       L = "AMD Radeon RX 580"; A = @("AMD Radeon RX 580", "AMD Radeon Graphics"); E = 'gfx803' }
    @{ N = "an empty peer list does not suppress the verdict"
       L = "AMD Radeon RX 580"; A = @(); E = 'gfx803' }
    @{ N = "a masked lone RX 580 is still named"
       L = "AMD Radeon RX 580"; A = @("AMD Radeon RX 580"); M = "0"; E = 'gfx803' }
    @{ N = "a mask beside a second adapter claims nothing"
       L = "AMD Radeon RX 580"; A = @("AMD Radeon RX 580", "AMD Radeon RX 7900 XTX"); M = "1"; E = $null }
    @{ N = "a mask beside a second uncovered adapter claims nothing"
       L = "AMD Radeon RX 580"; A = @("AMD Radeon RX 580", "AMD Radeon RX 570"); M = "1"; E = $null }
)
$guardSource = $guardBlocks[0].Extent.Text
foreach ($case in $guardCases) {
    $ROCmGfxArch = $null
    $ROCmUnsupportedGfxArch = $null
    $ROCmGpuLabel = $case.L
    $wmiAmdNames = @($case.A)
    if ($case.M) { $env:HIP_VISIBLE_DEVICES = $case.M } else { Remove-Item Env:HIP_VISIBLE_DEVICES -ErrorAction SilentlyContinue }
    Invoke-Expression $guardSource
    Remove-Item Env:HIP_VISIBLE_DEVICES -ErrorAction SilentlyContinue
    Check $case.N ($ROCmUnsupportedGfxArch -eq $case.E)
}

Write-Host ""
if ($failures -gt 0) { Write-Host "$failures check(s) FAILED" -ForegroundColor Red; exit 1 }
Write-Host "All checks passed" -ForegroundColor Green
