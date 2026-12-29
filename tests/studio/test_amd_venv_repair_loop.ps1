#!/usr/bin/env pwsh
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Single-AMD-GPU hosts looped (#8335): on PS 5.1 a lone CimInstance's .Count is $null.

$ErrorActionPreference = "Stop"
$root = (Resolve-Path ([System.IO.Path]::Combine($PSScriptRoot, "..", ".."))).Path
$setup = Join-Path $root "studio/setup.ps1"

$failures = 0
function Check($name, $cond) {
    if ($cond) { Write-Host "  PASS  $name" }
    else { Write-Host "  FAIL  $name" -ForegroundColor Red; $script:failures++ }
}

function Get-HelperSources($path, $names) {
    $tokens = $null; $errors = $null
    $ast = [System.Management.Automation.Language.Parser]::ParseFile($path, [ref]$tokens, [ref]$errors)
    if ($errors) { $errors | ForEach-Object { $_.ToString() }; throw "$path has parse errors" }
    $out = @()
    foreach ($name in $names) {
        $fn = $ast.FindAll({ param($n)
            $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name
        }, $true)
        if ($fn.Count -lt 1) { throw "expected $name in $path, found none" }
        $out += $fn[0].Extent.Text
    }
    return $out
}

function substep { param([string]$Message, [string]$Color = "DarkGray") }
function Write-StudioStdoutMirror { param([string]$Line) }

Write-Host ""
Write-Host "=== the unroll, and what this host does with it ==="
$psMajor = $PSVersionTable.PSVersion.Major
$is51 = ($psMajor -lt 6)
Write-Host "  host: PowerShell $($PSVersionTable.PSVersion) ($($PSVersionTable.PSEdition))"

$oneGpu = @("AMD Radeon PRO W7900")
$unwrapped = if ($oneGpu.Count -gt 0) { $oneGpu } else { @() }
$wrapped = @(if ($oneGpu.Count -gt 0) { $oneGpu } else { @() })
Check "an if-expression unrolls a one-element array" (-not ($unwrapped -is [array]))
Check "the @() wrap keeps it an array"               ($wrapped -is [array])
Check "the wrapped value still counts one GPU"       ($wrapped.Count -eq 1)

Check "a String scalar answers 1 on every PowerShell" ((("x")).Count -eq 1)
Check "so does the unrolled string array"             ($unwrapped.Count -eq 1)

$_countless = ([pscustomobject]@{ Name = "AMD Radeon PRO W7900" }).Count
if ($is51) {
    Check "5.1: a Count-less scalar answers `$null"   ($null -eq $_countless)
} else {
    Check "7: a Count-less scalar answers 1"          ($_countless -eq 1)
}

Write-Host ""
Write-Host "=== #8335 itself, against a real CIM instance ==="
if ($is51 -or $IsWindows) {
    $_cim = @(Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue)
    Check "exactly one CIM instance to work with" ($_cim.Count -eq 1)
    if ($_cim.Count -eq 1) {
        $_old = if ($_cim.Count -gt 0) { $_cim } else { @() }
        $_new = @(if ($_cim.Count -gt 0) { $_cim } else { @() })
        Check "the unwrapped form is a bare CimInstance" (
            $_old -is [Microsoft.Management.Infrastructure.CimInstance])
        Check "the @() wrapped form stays an array"      ($_new -is [array])
        Check "the @() wrap makes the GPU-label branch fire" ($_new.Count -gt 0)
        if ($is51) {
            Check "5.1: the OLD form loses the only adapter (#8335)" (-not ($_old.Count -gt 0))
        } else {
            Check "7: the OLD form survives, so 7 cannot see #8335"  ($_old.Count -gt 0)
        }
    }
} else {
    Write-Host "  SKIP  not Windows, Get-CimInstance unavailable (source shapes below still run)"
}

Write-Host ""
Write-Host "=== Test-VenvTorchIsRocm reads the wheel off disk ==="
foreach ($srcText in (Get-HelperSources $setup @("Test-VenvTorchIsRocm"))) { Invoke-Expression $srcText }
# @() then [0]: a lone String unrolls, and [0] would take its first char.
$isRocmFn = @(Get-HelperSources $setup @("Test-VenvTorchIsRocm"))[0]
Check "extraction kept the version file" ($isRocmFn -match 'version\.py')

function Invoke-IsRocm {
    param([string] $VenvPath, [string] $VersionPyBody, [switch] $Missing, [switch] $Throws)
    $sb = [scriptblock]::Create(@"
param(`$Body, `$Missing, `$Throws)
function Join-Path {
    [CmdletBinding()] param([Parameter(Position=0)] [string] `$Path, [Parameter(Position=1)] [string] `$ChildPath)
    # Shadowed: the real cmdlet validates the drive qualifier, so "C:\..." throws on Linux CI.
    if (-not `$ChildPath) { return `$Path }
    return (`$Path.TrimEnd('\', '/') + '\' + `$ChildPath.TrimStart('\', '/'))
}
function Test-Path {
    [CmdletBinding()] param([string] `$LiteralPath, [Parameter(ValueFromRemainingArguments = `$true)] `$Rest)
    return (-not `$Missing)
}
function Get-Content {
    [CmdletBinding()] param([string] `$LiteralPath, [Parameter(ValueFromRemainingArguments = `$true)] `$Rest)
    if (`$Throws) { throw "access denied" }
    return (`$Body -split "``n")
}
$isRocmFn
Test-VenvTorchIsRocm -VenvPath '$VenvPath'
"@)
    return (& $sb $VersionPyBody ([bool]$Missing) ([bool]$Throws))
}

$XPU  = "__version__ = '2.9.1+xpu'`ndebug = False"
$CU   = "__version__ = '2.9.1+cu128'`ncuda: Optional[str] = '12.8'"
$BARE = "__version__ = '2.9.1'"
# "+rocm" is what matters; the "+gfx" arm is defensive.
Check "rocm6.4 wheel"        (Invoke-IsRocm "C:\v" "__version__ = '2.8.0+rocm6.4'")
Check "rocm7.0 wheel"        (Invoke-IsRocm "C:\v" "__version__ = '2.9.0+rocm7.0'")
Check "rocm7.13.0 wheel (#8335)" (Invoke-IsRocm "C:\v" "__version__ = '2.11.0+rocm7.13.0'")
Check "gfx1151 wheel"        (Invoke-IsRocm "C:\v" "__version__ = '2.9.0+gfx1151'")
Check "gfx110X-all wheel"    (Invoke-IsRocm "C:\v" "__version__ = '2.7.1+gfx110X.all'")
Check "nightly rocm wheel"   (Invoke-IsRocm "C:\v" "__version__ = '2.12.0.dev20260801+rocm7.2'")
Check "nightly cuda wheel"   (-not (Invoke-IsRocm "C:\v" "__version__ = '2.12.0.dev20260801+cu130'"))
Check "source build"         (-not (Invoke-IsRocm "C:\v" "__version__ = '2.9.0a0+git1a2b3c'"))
Check "cuda wheel"           (-not (Invoke-IsRocm "C:\v" $CU))
Check "xpu wheel"            (-not (Invoke-IsRocm "C:\v" $XPU))
Check "untagged wheel"       (-not (Invoke-IsRocm "C:\v" $BARE))
Check "cpu wheel"            (-not (Invoke-IsRocm "C:\v" "__version__ = '2.10.0+cpu'"))
Check "gfx in git_version"   (-not (Invoke-IsRocm "C:\v" ($CU + "`ngit_version = 'rocm-branch-gfx1100'")))
# CUDA builds carry a `hip` attribute too, so only the __version__ label decides.
Check "hip attr but cuda wheel"  (-not (Invoke-IsRocm "C:\v" ($CU + "`nhip: Optional[str] = None")))
Check "gfx attr but cuda wheel"  (-not (Invoke-IsRocm "C:\v" ($CU + "`ngfx = 'gfx1100'")))
Check "no torch installed"   (-not (Invoke-IsRocm "C:\v" "__version__ = '2.8.0+rocm6.4'" -Missing))
Check "unreadable file"      (-not (Invoke-IsRocm "C:\v" "__version__ = '2.8.0+rocm6.4'" -Throws))
Check "no venv path"         (-not (Invoke-IsRocm "" "__version__ = '2.8.0+rocm6.4'"))

Write-Host ""
Write-Host "=== Invoke-BoundedPythonProbe keeps the reason it failed ==="
$py = (Get-Command python3 -ErrorAction SilentlyContinue)
if (-not $py) { $py = (Get-Command python -ErrorAction SilentlyContinue) }
Check "an interpreter is available to probe" ($null -ne $py)

foreach ($file in @("install.ps1", "studio/setup.ps1")) {
    $path = Join-Path $root $file
    Write-Host "--- $file"
    foreach ($srcText in (Get-HelperSources $path @("Invoke-BoundedPythonProbe"))) {
        Invoke-Expression $srcText
    }
    if ($py) {
        $ok = Invoke-BoundedPythonProbe -PythonExe $py.Source -Code 'print(1 + 1)'
        Check "a good probe still answers"        ($ok.Ok -and $ok.Output.Trim() -eq "2")
        Check "a good probe reports no error"     ([string]::IsNullOrWhiteSpace($ok.Error))

        $bad = Invoke-BoundedPythonProbe -PythonExe $py.Source -Code 'import sys; sys.stderr.write(chr(91) + chr(87) + chr(105) + chr(110) + chr(69) + chr(114) + chr(114) + chr(111) + chr(114) + chr(32) + chr(49) + chr(50) + chr(54) + chr(93)); sys.exit(1)'
        Check "a failed probe still reads as not Ok" (-not $bad.Ok)
        Check "the stderr text survives"             ($bad.Error -match 'WinError 126')
        Check "stderr does not leak into Output"     (-not ($bad.Output -match 'WinError'))

        $slow = Invoke-BoundedPythonProbe -PythonExe $py.Source -Code 'import time; time.sleep(45)' -TimeoutSec 1
        Check "a hung probe is still bounded"        (-not $slow.Ok)
        Check "a hung probe says it timed out"       ($slow.Error -match 'did not answer within')

        Check "an empty code string is refused"      (-not (Invoke-BoundedPythonProbe -PythonExe $py.Source -Code '').Ok)
    }
    $gone = Invoke-BoundedPythonProbe -PythonExe (Join-Path $root "no-such-python-XYZ") -Code 'print(1)'
    Check "a missing interpreter reads as not Ok"    (-not $gone.Ok)
    Check "a missing interpreter reports why"        (-not [string]::IsNullOrWhiteSpace($gone.Error))
}

Write-Host ""
Write-Host "=== source shapes ==="
# Normalise to LF, or -anchored -not checks pass vacuously.
$setupText = (Get-Content -Raw $setup) -replace "`r`n", "`n"

Write-Host "the AMD WMI fallback survives a single-GPU host"
# The trailing `\n` makes the CRLF check bite; `[^\r\n]*` absorbs any guard without the `\r`.
$_wmiPat = '(?s)(\$amdGpus = @\(Get-CimInstance Win32_VideoController.*?\$ROCmGpuLabel = \$script:ROCmGpuLabels\[0\][^\r\n]*\n)'
$_wmi = if ($setupText -match $_wmiPat) { $Matches[1] } else { "" }
Check "the WMI fallback was found"        ($_wmi -ne "")
Check "CRLF is normalised, not tolerated" (-not (($setupText -replace "`n", "`r`n") -match $_wmiPat))
Check "the healthy/all choice is @() wrapped" (
    $_wmi -match '\$wmiGpus = @\(if \(\$healthyGpus\.Count -gt 0\) \{ \$healthyGpus \} else \{ \$amdGpus \}\)')
Check "the unwrapped form is gone"        (-not ($_wmi -match '\$wmiGpus = if \('))
Check "the adapter list is @() wrapped"   ($_wmi -match '\$amdGpus = @\(Get-CimInstance')
Check "the healthy list is @() wrapped"   ($_wmi -match '\$healthyGpus = @\(\$amdGpus \| Where-Object')

Write-Host "a driver fault does not delete a ROCm venv"
# Ends on `\{\n` for the same CRLF reason.
$_rescuePat = '(?s)(\$_verProbe = Invoke-BoundedPythonProbe.*?\} else \{\n        # Missing python\.exe means)'
$_rescue = if ($setupText -match $_rescuePat) { $Matches[1] } else { "" }
Check "the probe chain was found"          ($_rescue -ne "")
Check "CRLF is normalised, not tolerated"  (-not (($setupText -replace "`n", "`r`n") -match $_rescuePat))
Check "an unreadable flavour is rescued off disk" ($_rescue -match 'elseif \(Test-VenvTorchIsRocm -VenvPath \$VenvDir\)')
Check "the rescue classifies it as rocm"   ($_rescue -match '(?s)elseif \(Test-VenvTorchIsRocm.*?\$installedTorchTag = "rocm"')
Check "the rescue never sets shouldRebuild" (-not ($_rescue -match '(?s)elseif \(Test-VenvTorchIsRocm[^}]*\$shouldRebuild = \$true'))
Check "the rescue launches no interpreter" (-not ($_rescue -match '(?s)elseif \(Test-VenvTorchIsRocm.*?Invoke-BoundedPythonProbe'))
# Match the substep argument: the comment above the branch names the driver too.
Check "the rescue names the driver fix"    ($_rescue -match 'substep "[^"]*Adrenalin')
Check "other families still rebuild"       ($_rescue -match '(?s)\} else \{\s*\$shouldRebuild = \$true')
Check "the XPU rescue is untouched"        ($_rescue -match 'elseif \(Test-VenvTorchIsXpu -VenvPath \$VenvDir\)')
Check "XPU is judged before ROCm"          (
    $_rescue.IndexOf('Test-VenvTorchIsXpu -VenvPath') -ge 0 -and
    $_rescue.IndexOf('Test-VenvTorchIsXpu -VenvPath') -lt $_rescue.IndexOf('Test-VenvTorchIsRocm -VenvPath'))

Write-Host "the stale-venv decision has no dead end left in it"
# Starts on `\$null\n` so a CRLF checkout fails the match.
$_repairPat = '(?s)(\$reason = \$null\n.*?Rename-Item -LiteralPath \$VenvDir)'
$_repair = if ($setupText -match $_repairPat) { $Matches[1] } else { "" }
Check "the stale-venv decision was found"  ($_repair -ne "")
Check "CRLF is normalised, not tolerated"  (-not (($setupText -replace "`n", "`r`n") -match $_repairPat))
# Bounded to the branch: the delete below has its own Exit-SetupFailure calls.
$_managedPat = '(?s)(if \(\$shouldRebuild -and \$InstallerManagedSetup\) \{.*?\n    \}\n)'
$_managed = if ($_repair -match $_managedPat) { $Matches[1] } else { "" }
Check "the installer-managed branch was found" ($_managed -ne "")
Check "an installer-managed run does not abort" (-not ($_managed -match 'Exit-SetupFailure'))
# Match the argument: the comment above quotes the old advice.
Check "the advice that pointed at itself is gone" (
    -not ($setupText -match 'Write-StudioLine "\s*Re-run install\.ps1'))
Check "the abort message is gone too"      (-not ($setupText -match 'The existing Unsloth environment needs repair'))
Check "an installer-managed run repairs in place" ($_managed -match '\$script:PinChangedForceReinstall = \$true')
Check "and clears the rebuild flag"        ($_managed -match '\$shouldRebuild = \$false')
Check "it does not try to wipe the venv it runs from" (-not ($_managed -match 'Remove-Item'))
Check "a direct update still rebuilds"     ($_repair -match 'Stale venv detected \(\$reason\) -- rebuilding')
Check "a direct update from inside the venv repairs in place" (
    $_repair -match '(?s)\$_hostPy = Get-SetupHostInterpreterInVenv -VenvDir \$VenvDir.*?\$script:PinChangedForceReinstall = \$true.*?\$shouldRebuild = \$false')
# A rename fails whole; a recursive delete can stop midway and break the venv.
Check "the rebuild moves the venv aside before deleting" (
    $_repair -match 'Rename-Item -LiteralPath \$VenvDir' -and -not ($_repair -match 'Remove-Item -LiteralPath \$VenvDir'))
Check "the custom-home guard still gates the wipe" ($_repair -match '\$StudioHomeIsCustom')
Check "the sweep reads the same ownership guard" ($_repair -match '\$_studioRootIsOurs')
Check "the sweep wants more than a matching name" (
    $_repair -match 'foreach \(\$_sign in @\("pyvenv\.cfg", \$StudioOwnedMarker, \$StudioStaleMarker\)\)')
Check "a taken stale name takes a suffix"        ($_repair -match '\$_staleTry -lt 64')
Check "the sweep recognises that suffix"         ($_repair -match '\(\?:-\[0-9\]\+\)\?\$')
Check "the swallowed probe error is surfaced" ($_repair -match '\$_verProbe\.Error')
Check "the probe handle is declared up front" ($setupText -match '(?m)^\s*\$_verProbe = \$null')
# Declared outside the venv block, or fresh installs fail under Set-StrictMode.
Check "the force-reinstall flag is declared outside the venv block" (
    $setupText -match '(?m)^\$script:PinChangedForceReinstall = \$false$')

Write-Host "the surfaced probe error survives a stderr that is only whitespace"
# Whitespace-only stderr leaves no line for [0], fatal under Set-StrictMode.
$_strictNewOk = $true
try {
    & {
        Set-StrictMode -Version Latest
        $probe = [pscustomobject]@{ Ok = $false; Output = ""; Error = "   `r`n`r`n  " }
        if ($probe -and -not $probe.Ok -and $probe.Error) {
            $line = $probe.Error -split "`r?`n" | Where-Object { $_.Trim() } | Select-Object -Last 1
            if ($line) { $null = $line.Trim() }
        }
    }
} catch { $script:_strictNewOk = $false; Write-Host "    threw: $($_.Exception.Message)" }
Check "the shipped form does not throw under strict mode" $_strictNewOk

$_strictOldThrew = $false
try {
    & {
        Set-StrictMode -Version Latest
        $probe = [pscustomobject]@{ Error = "   `r`n`r`n  " }
        $null = @($probe.Error -split "`r?`n" | Where-Object { $_.Trim() } | Select-Object -Last 1)[0]
    }
} catch { $script:_strictOldThrew = $true }
# Without this the check above would pass on any rewrite.
Check "the @(...)[0] form it replaced really did throw" $_strictOldThrew
Check "setup.ps1 no longer indexes that pipeline" (
    -not ($setupText -match 'Select-Object -Last 1\)\[0\]'))
$_realErr = "Traceback (most recent call last):`r`nOSError: [WinError 126] The specified module could not be found"
$_realLine = $_realErr -split "`r?`n" | Where-Object { $_.Trim() } | Select-Object -Last 1
Check "a real stderr still yields its last line" ($_realLine -match 'WinError 126')

Write-Host ""
Write-Host "=== an interpreter-less venv is not repaired in place, it is refused ==="
$_dotSourceKeptGoing = $false
& {
    $ErrorActionPreference = "Continue"
    . (Join-Path $root "no-such-Activate-XYZ.ps1")
    $script:_dotSourceKeptGoing = $true
} 2>$null
Check "dot-sourcing a missing script does not stop the script" $_dotSourceKeptGoing

$_reusePat = '(?s)(substep "reusing existing virtual environment at \$VenvDir"\n.*?Exit-SetupFailure "No interpreter at [^\n]*\n)'
$_reuse = if ($setupText -match $_reusePat) { $Matches[1] } else { "" }
Check "the reuse branch was found"         ($_reuse -ne "")
Check "CRLF is normalised, not tolerated"  (-not (($setupText -replace "`n", "`r`n") -match $_reusePat))
Check "it refuses a venv with no interpreter" ($_reuse -match '(?s)\} else \{.*?Exit-SetupFailure "No interpreter at')
Check "the refusal precedes the activation" (
    $setupText.IndexOf('Exit-SetupFailure "No interpreter at') -lt
    $setupText.IndexOf('$ActivateScript = Join-Path $VenvDir'))
Check "it does not delete the venv"        (-not ($_reuse -match 'Remove-Item'))
Check "it says incomplete, not out of date" ($_reuse -match 'incomplete rather than out of date')
Check "a venv with an interpreter still just prints its version" (
    $_reuse -match '(?s)if \(Test-Path -LiteralPath \$_venvPyExe\) \{.*?--version')

Check "it refuses a venv with no activation script" (
    $_reuse -match 'Exit-SetupFailure "No activation script at')
Check "the activation script path is built next to the interpreter" (
    $_reuse -match '\$_venvActivate = Join-Path \$VenvDir "Scripts\\Activate\.ps1"')
# IndexOf returns -1 when absent, which would pass the ordering check alone.
Check "that refusal also precedes the activation" (
    $setupText.IndexOf('Exit-SetupFailure "No activation script at') -ge 0 -and
    $setupText.IndexOf('Exit-SetupFailure "No activation script at') -lt
    $setupText.IndexOf('$ActivateScript = Join-Path $VenvDir'))
Check "the check sits inside the interpreter-present arm" (
    $_reuse -match '(?s)if \(Test-Path -LiteralPath \$_venvPyExe\) \{.*?Exit-SetupFailure "No activation script at.*?\} else \{')
Check "it does not delete that venv either" (-not ($_reuse -match 'Remove-Item'))

Write-Host ""
Write-Host "=== a present activation script is not the same as an activated venv ==="
$_actRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("unsloth-activate-" + [guid]::NewGuid().ToString("N"))
try {
    New-Item -ItemType Directory -Path $_actRoot -Force | Out-Null

    $_truncated = Join-Path $_actRoot "truncated.ps1"
    Set-Content -LiteralPath $_truncated -Value '$env:UNSLOTH_ACTIVATE_PROBE = "reached"'
    $_corrupt = Join-Path $_actRoot "corrupt.ps1"
    Set-Content -LiteralPath $_corrupt -Value @('$env:UNSLOTH_ACTIVATE_PROBE = "reached"', 'if ( { unclosed')

    $_pathBefore = $env:PATH
    $env:UNSLOTH_ACTIVATE_PROBE = ""
    $Error.Clear()
    $_truncKeptGoing = $false
    & {
        $ErrorActionPreference = "Continue"
        . $_truncated
        $script:_truncKeptGoing = $true
    } 2>$null
    Check "a truncated activation script does not stop the script" $_truncKeptGoing
    Check "and raises no error at all" ($Error.Count -eq 0)
    Check "and leaves PATH exactly as it found it" ($env:PATH -eq $_pathBefore)
    Check "while still setting the state that precedes the PATH line" ($env:UNSLOTH_ACTIVATE_PROBE -eq "reached")

    $env:UNSLOTH_ACTIVATE_PROBE = $null

    $_hostExe = try { [System.Diagnostics.Process]::GetCurrentProcess().MainModule.FileName } catch { $null }
    Check "the host executable is known" ($_hostExe -and (Test-Path -LiteralPath $_hostExe))
    $_child = Join-Path $_actRoot "child.ps1"
    Set-Content -LiteralPath $_child -Value @(
        '$ErrorActionPreference = "Continue"',
        '$before = $env:PATH',
        ('. ' + "'" + $_corrupt + "'"),
        'if ($env:PATH -eq $before) { Write-Output "PATH-UNTOUCHED" }',
        'Write-Output "SURVIVED"',
        'exit 0')
    # 5.1 applies $ErrorActionPreference to native stderr, so "Stop" is off for this call.
    $_childOut = & {
        $ErrorActionPreference = "Continue"
        & $_hostExe -NoProfile -File $_child 2>$null
    } | Out-String
    $_childRc = $LASTEXITCODE
    Check "an unparseable activation script does not stop the script either" ($_childOut -match 'SURVIVED')
    Check "and it leaves PATH untouched too" ($_childOut -match 'PATH-UNTOUCHED')
    Check "and the run still exits 0" ($_childRc -eq 0)

    $_assertFn = try { @(Get-HelperSources $setup @("Assert-VenvActivated"))[0] } catch { "" }
    Check "extraction kept the interpreter lookup" ($_assertFn -match 'Get-Command python')
    # VIRTUAL_ENV proves nothing if Activate.ps1 is truncated; -ne "" prevents a vacuous pass.
    Check "the guard does not settle for VIRTUAL_ENV" (($_assertFn -ne "") -and -not ($_assertFn -match 'VIRTUAL_ENV'))

    $_venvOk = Join-Path $_actRoot "venv"
    $_venvOkPy = Join-Path (Join-Path $_venvOk "Scripts") "python.exe"
    New-Item -ItemType File -Path $_venvOkPy -Force | Out-Null
    $_venvSibling = Join-Path $_actRoot "venv2"
    $_venvSiblingPy = Join-Path (Join-Path $_venvSibling "Scripts") "python.exe"
    New-Item -ItemType File -Path $_venvSiblingPy -Force | Out-Null
    $_ambientPy = Join-Path (Join-Path $_actRoot "WindowsApps") "python.exe"
    New-Item -ItemType File -Path $_ambientPy -Force | Out-Null

    function Invoke-AssertVenv {
        param([string] $VenvDir, [string] $PythonSource, [string] $CommandType = 'Application', [switch] $NoPython)
        $sb = [scriptblock]::Create(@"
param(`$Venv, `$Src, `$Type, `$NoPy)
function Write-StudioLine { param([string] `$Line, `$ForegroundColor) }
# Exit-SetupFailure calls `exit`, which is not catchable; a throw is, so the case can be asserted.
function Exit-SetupFailure { param([string] `$Message, [int] `$Code = 1) throw "REFUSED: `$Message" }
function Get-Command {
    [CmdletBinding()] param([Parameter(Position = 0)] `$Name, [Parameter(ValueFromRemainingArguments = `$true)] `$Rest)
    if (`$NoPy) { return `$null }
    return [pscustomobject]@{ Source = `$Src; CommandType = `$Type }
}
$_assertFn
Assert-VenvActivated -VenvDir `$Venv
"@)
        try { & $sb $VenvDir $PythonSource $CommandType ([bool]$NoPython) | Out-Null; return $null }
        catch { return $_.Exception.Message }
    }

    Check "an activated venv is accepted" (
        $null -eq (Invoke-AssertVenv -VenvDir $_venvOk -PythonSource $_venvOkPy))
    Check "an ambient interpreter is refused" (
        (Invoke-AssertVenv -VenvDir $_venvOk -PythonSource $_ambientPy) -match 'did not put its interpreter on PATH')
    Check "and the refusal names where python actually resolved" (
        (Invoke-AssertVenv -VenvDir $_venvOk -PythonSource $_ambientPy) -match 'WindowsApps')
    Check "no python at all is refused" (
        (Invoke-AssertVenv -VenvDir $_venvOk -NoPython) -match 'did not put its interpreter on PATH')
    Check "a sibling venv is not mistaken for this one" (
        (Invoke-AssertVenv -VenvDir $_venvOk -PythonSource $_venvSiblingPy) -match 'did not put its interpreter on PATH')

    Check "a trailing separator on the venv path still passes" (
        $null -eq (Invoke-AssertVenv -VenvDir ($_venvOk + [System.IO.Path]::DirectorySeparatorChar) -PythonSource $_venvOkPy))
    Check "a differently cased venv path still passes" (
        $null -eq (Invoke-AssertVenv -VenvDir $_venvOk -PythonSource ($_venvOkPy.ToUpperInvariant())))
    Check "a non-application python is left alone" (
        $null -eq (Invoke-AssertVenv -VenvDir $_venvOk -PythonSource $_ambientPy -CommandType 'Function'))
    Check "an unresolvable venv path is left alone" (
        $null -eq (Invoke-AssertVenv -VenvDir (Join-Path $_actRoot "no-such-venv") -PythonSource $_ambientPy))
} finally {
    Remove-Item -LiteralPath $_actRoot -Recurse -Force -ErrorAction SilentlyContinue
}

$_actPat = '(?s)(\$ActivateScript = Join-Path \$VenvDir "Scripts\\Activate\.ps1"\n.*?\. \$ActivateScript\n.*?Assert-VenvActivated -VenvDir \$VenvDir\n)'
$_act = if ($setupText -match $_actPat) { $Matches[1] } else { "" }
Check "the activation block was found"     ($_act -ne "")
Check "CRLF is normalised, not tolerated"  (-not (($setupText -replace "`n", "`r`n") -match $_actPat))
Check "the assertion follows the dot-source" (
    $setupText.IndexOf('. $ActivateScript') -ge 0 -and
    $setupText.IndexOf('. $ActivateScript') -lt
    $setupText.IndexOf('Assert-VenvActivated -VenvDir $VenvDir'))
Check "it lands before Fast-Install resolves python" (
    $setupText.IndexOf('Assert-VenvActivated -VenvDir $VenvDir') -ge 0 -and
    $setupText.IndexOf('Assert-VenvActivated -VenvDir $VenvDir') -lt
    $setupText.IndexOf('function Fast-Install'))
Check "the re-activation is covered as well" (
    ([regex]::Matches($setupText, [regex]::Escape('Assert-VenvActivated -VenvDir $VenvDir'))).Count -ge 2)
Check "and that one is outside the swallowing catch" (
    $setupText.IndexOf('} catch { }') -ge 0 -and
    $setupText.IndexOf('} catch { }') -lt
    $setupText.LastIndexOf('Assert-VenvActivated -VenvDir $VenvDir'))
# Env: removal is exempt: the staged branch clears PYTHONHOME.
Check "the guard does not delete anything" (
    ($_act -ne "") -and -not ($_act -match 'Remove-Item(?!\s+Env:)'))

Write-Host ""
Write-Host "=== an installer-managed repair never moves a GPU wheel to another family ==="
$_guardPat = '(?s)(if \(\$shouldRebuild -and \$InstallerManagedSetup -and\n.*?\n    \}\n)'
$_guard = if ($setupText -match $_guardPat) { $Matches[1] } else { "" }
Check "the downgrade guard was found"       ($_guard -ne "")
Check "CRLF is normalised, not tolerated"   (-not (($setupText -replace "`n", "`r`n") -match $_guardPat))
Check "it only fires under the installer"   ($_guard -match '\$InstallerManagedSetup')
Check "it only fires on a GPU wheel"        ($_guard -match '\$installedTorchTag -and \$installedTorchTag -ne "cpu"')
Check "it is not narrowed to a cpu rescan"  (-not ($_guard -match '\$expectedTorchTag -eq "cpu"'))
# Reading the maybe-unassigned $expectedTorchTag is fatal under Set-StrictMode.
Check "the condition never reads the expected tag" (
    -not (($_guard -split '\{', 2)[0] -match '\$expectedTorchTag'))
Check "it clears the rebuild flag"          ($_guard -match '\$shouldRebuild = \$false')
Check "it does not raise force-reinstall"   (-not ($_guard -match 'PinChangedForceReinstall = \$true'))
Check "it does not wipe the venv"           (-not ($_guard -match 'Remove-Item'))
Check "a kept xpu venv still locks the xpu index" (
    $_guard -match 'if \(\$installedTorchTag -eq "xpu"\) \{ \$script:PreservedXpuVenv = \$true \}')

$installText = (Get-Content -Raw (Join-Path $root "install.ps1")) -replace "`r`n", "`n"
Check "install.ps1 reports the family it settled on" (
    $installText -match '\$env:UNSLOTH_INSTALLER_TORCH_TAG = if \(\$SkipTorch\) \{ "" \} else \{')
Check "it reports the resolved flavor, not the raw index URL" (
    $installText -match '\[string\]\(Get-ExpectedTorchFlavorTag -TorchIndexUrl \$TorchIndexUrl -ROCmIndexUrl \$ROCmIndexUrl\)')
# Assigned unconditionally so a second install in the session does not inherit it.
Check "the report is assigned on every run, not only when known" (
    ($installText -match '(?m)^\s*\$env:UNSLOTH_INSTALLER_TORCH_TAG = ') -and
    ($installText -notmatch 'if \([^\n]*\) \{\s*\$env:UNSLOTH_INSTALLER_TORCH_TAG = (?!\$previous)'))
Check "it is handed over before setup is invoked" (
    $installText.IndexOf('$env:UNSLOTH_INSTALLER_TORCH_TAG') -ge 0 -and
    $installText.IndexOf('$env:UNSLOTH_INSTALLER_TORCH_TAG') -lt
    $installText.IndexOf('$studioArgs = @(''studio'', ''setup'')'))
# setup.ps1 and install.ps1 ship separately, so absent or blank means unknown.
Check "setup.ps1 reads the reported family"  (
    $setupText -match '(?m)^\$InstallerTorchTag = if \(\[string\]::IsNullOrWhiteSpace\(\$env:UNSLOTH_INSTALLER_TORCH_TAG\)\) \{ \$null \}')
Check "an absent report is unknown, not a mismatch" (
    $_guard -match '\(\(-not \$InstallerTorchTag\) -or \$installedTorchTag -eq \$InstallerTorchTag\)')
Check "the read precedes the stale check" (
    $setupText.IndexOf('$InstallerTorchTag = if ([string]::IsNullOrWhiteSpace(') -ge 0 -and
    $setupText.IndexOf('$InstallerTorchTag = if ([string]::IsNullOrWhiteSpace(') -lt
    $setupText.IndexOf('(-not $InstallerTorchTag) -or $installedTorchTag -eq $InstallerTorchTag'))

Check "the kept family is recorded for the index selection" (
    $_guard -match '\$script:PreservedInstallerTorchTag = \$installedTorchTag')
Check "that flag is declared outside the venv block" (
    $setupText -match '(?m)^\$script:PreservedInstallerTorchTag = \$null$')
Check "the declaration precedes the stale check" (
    $setupText.IndexOf('$script:PreservedInstallerTorchTag = $null') -ge 0 -and
    $setupText.IndexOf('$script:PreservedInstallerTorchTag = $null') -lt
    $setupText.IndexOf('$script:PreservedInstallerTorchTag = $installedTorchTag'))
Check "the guard precedes the in-place repair" (
    $setupText.IndexOf('if ($shouldRebuild -and $InstallerManagedSetup -and') -ge 0 -and
    $setupText.IndexOf('if ($shouldRebuild -and $InstallerManagedSetup -and') -lt
    $setupText.IndexOf('if ($shouldRebuild -and $InstallerManagedSetup) {'))
Write-Host ""
Write-Host "--- driven end to end, over setup.ps1's own source"
$_cascadePat = '(?s)(    if \(\$shouldRebuild -and \$_pinnedIdx -and \$installedTorchTag\) \{.*?\n    if \(\$shouldRebuild -and \$InstallerManagedSetup\) \{.*?\n    \}\n)'
$_cascade = if ($setupText -match $_cascadePat) { $Matches[1] } else { "" }
Check "the decision cascade was found"     ($_cascade -ne "")
Check "CRLF is normalised, not tolerated"  (-not (($setupText -replace "`n", "`r`n") -match $_cascadePat))
# Ends on the `else { $CuTag = "cpu" }` brace so a truncated match cannot still assign it.
$_cuTagPat = '(?s)(if \(\$PinnedTorchIndexUrl\) \{\n    \$CuTag = Get-TorchIndexLeaf.*?\n\} else \{\n    \$CuTag = "cpu"\n\}\n)'
$_cuTag = if ($setupText -match $_cuTagPat) { $Matches[1] } else { "" }
Check "the index selection was found"      ($_cuTag -ne "")
Check "CRLF is normalised, not tolerated"  (-not (($setupText -replace "`n", "`r`n") -match $_cuTagPat))
Check "the AMD arm forces on any non-rocm tag" (
    $setupText -match 'if \(\$installedTorchTag -ne "rocm"\) \{ \$rocmForce = @\("--force-reinstall"\) \}')
Check "the AMD arm no longer forces unconditionally" (
    -not ($setupText -match 'Fast-Install @_rocmTrio --force-reinstall'))
Check "the XPU arm forces on any non-xpu tag" (
    $setupText -match 'if \(\$installedTorchTag -ne "xpu"\) \{ \$xpuForce = @\("--force-reinstall"\) \}')
$_amdGate = if ($setupText -match '(?m)^if \((-not \$TorchIndexPinned -and \(\$HasROCm -or \$ROCmGfxArch\) -and \$CuTag -eq "cpu")\) \{$') { $Matches[1] } else { "" }
$_xpuGate = if ($setupText -match '(?m)^if \((-not \$ROCmIndexUrl -and \$CuTag -eq "xpu")\) \{ \$XpuIndexUrl') { $Matches[1] } else { "" }
Check "the AMD reroute gate was found"     ($_amdGate -ne "")
Check "the XPU arm gate was found"         ($_xpuGate -ne "")

foreach ($srcText in (Get-HelperSources $setup @("Test-CudaFamilyLeaf"))) { Invoke-Expression $srcText }
Check "Test-CudaFamilyLeaf came across"    ((Test-CudaFamilyLeaf "cu128") -and -not (Test-CudaFamilyLeaf "rocm"))
function Get-PytorchCudaTag { return "cu128" }

# InstallerTag "" is no answer, $null an old installer; Has* must agree with Expected.
$_cases = @(
    @{ Name = "rocm wheel the installer chose, rescan says cu128"; Installed = "rocm"; InstallerTag = "rocm"; Expected = "cu128"; Nvidia = $true;  Xpu = $false; Rocm = $false; Gfx = $null
       Keep = $true;  CuTag = "cpu";   Amd = $false; XpuArm = $false }
    @{ Name = "cu128 wheel the installer chose, rescan says rocm";  Installed = "cu128"; InstallerTag = "cu128"; Expected = "rocm";  Nvidia = $false; Xpu = $false; Rocm = $true;  Gfx = "gfx1151"
       Keep = $true;  CuTag = "cu128"; Amd = $false; XpuArm = $false }
    @{ Name = "xpu wheel the installer chose, rescan says cu128";   Installed = "xpu";   InstallerTag = "xpu"; Expected = "cu128"; Nvidia = $true;  Xpu = $false; Rocm = $false; Gfx = $null
       Keep = $true;  CuTag = "xpu";   Amd = $false; XpuArm = $true }
    @{ Name = "rocm wheel the installer chose, rescan says cpu";    Installed = "rocm";  InstallerTag = "rocm"; Expected = "cpu";   Nvidia = $false; Xpu = $false; Rocm = $false; Gfx = $null
       Keep = $true;  CuTag = "cpu";   Amd = $false; XpuArm = $false }
    @{ Name = "cu128 wheel the installer chose, rescan says cpu";   Installed = "cu128"; InstallerTag = "cu128"; Expected = "cpu";   Nvidia = $false; Xpu = $false; Rocm = $false; Gfx = $null
       Keep = $true;  CuTag = "cu128"; Amd = $false; XpuArm = $false }
    @{ Name = "rocm wheel, installer did not say, rescan says cu128"; Installed = "rocm"; InstallerTag = $null; Expected = "cu128"; Nvidia = $true;  Xpu = $false; Rocm = $false; Gfx = $null
       Keep = $true;  CuTag = "cpu";   Amd = $false; XpuArm = $false }
    @{ Name = "stale cu118 wheel the installer did not choose, rescan says cpu"; Installed = "cu118"; InstallerTag = "cpu"; Expected = "cpu"; Nvidia = $false; Xpu = $false; Rocm = $false; Gfx = $null
       Keep = $false; CuTag = "cpu";   Amd = $false; XpuArm = $false }
    @{ Name = "stale cu118 wheel the installer did not choose, rescan says rocm"; Installed = "cu118"; InstallerTag = "cpu"; Expected = "rocm"; Nvidia = $false; Xpu = $false; Rocm = $true; Gfx = "gfx1151"
       Keep = $false; CuTag = "cpu";   Amd = $true;  XpuArm = $false }
    @{ Name = "stale rocm wheel the installer did not choose, rescan says cu128"; Installed = "rocm"; InstallerTag = "cpu"; Expected = "cu128"; Nvidia = $true; Xpu = $false; Rocm = $false; Gfx = $null
       Keep = $false; CuTag = "cu128"; Amd = $false; XpuArm = $false }
    @{ Name = "rocm wheel, installer reported blank, rescan says cu128"; Installed = "rocm"; InstallerTag = ""; Expected = "cu128"; Nvidia = $true;  Xpu = $false; Rocm = $false; Gfx = $null
       Keep = $true;  CuTag = "cpu";   Amd = $false; XpuArm = $false }
    @{ Name = "cpu wheel on a ROCm host";       Installed = "cpu";   InstallerTag = "rocm"; Expected = "rocm";  Nvidia = $false; Xpu = $false; Rocm = $true;  Gfx = "gfx1151"
       Keep = $false; CuTag = "cpu";   Amd = $true;  XpuArm = $false }
    @{ Name = "cpu wheel on a CUDA host";       Installed = "cpu";   InstallerTag = "cu128"; Expected = "cu128"; Nvidia = $true;  Xpu = $false; Rocm = $false; Gfx = $null
       Keep = $false; CuTag = "cu128"; Amd = $false; XpuArm = $false }
    @{ Name = "cu126 wheel on a cu128 host";    Installed = "cu126"; InstallerTag = "cu128"; Expected = "cu128"; Nvidia = $true;  Xpu = $false; Rocm = $false; Gfx = $null
       Keep = $false; CuTag = "cu128"; Amd = $false; XpuArm = $false }
    @{ Name = "torch that will not import";     Installed = $null;   InstallerTag = "cu128"; Expected = $null;   Nvidia = $true;  Xpu = $false; Rocm = $false; Gfx = $null
       Keep = $false; CuTag = "cu128"; Amd = $false; XpuArm = $false }
)
$_tagReadPat = '(?m)^(\$InstallerTorchTag = if \(\[string\]::IsNullOrWhiteSpace\(\$env:UNSLOTH_INSTALLER_TORCH_TAG\)\) \{ \$null \}\n\s+else \{[^\n]*\}\n)'
$_tagRead = if ($setupText -match $_tagReadPat) { $Matches[1] } else { "" }
Check "the installer-report read was found" ($_tagRead -ne "")

foreach ($case in $_cases) {
    if ($null -eq $case.InstallerTag) { Remove-Item Env:UNSLOTH_INSTALLER_TORCH_TAG -ErrorAction SilentlyContinue }
    else { $env:UNSLOTH_INSTALLER_TORCH_TAG = $case.InstallerTag }
    # Invoke-Expression "" is terminating under "Stop", hiding every case below.
    if ($_tagRead) { Invoke-Expression $_tagRead }
    else { Remove-Variable -Name InstallerTorchTag -Scope Script -ErrorAction SilentlyContinue }
    $script:shouldRebuild = $true
    $script:InstallerManagedSetup = $true
    $script:installedTorchTag = $case.Installed
    if ($null -ne $case.Expected) { $script:expectedTorchTag = $case.Expected }
    else { Remove-Variable -Name expectedTorchTag -Scope Script -ErrorAction SilentlyContinue }
    $script:_pinnedIdx = $null
    $script:_verProbe = $null
    $script:PinChangedForceReinstall = $false
    $script:PreservedXpuVenv = $false
    $script:PreservedInstallerTorchTag = $null
    $script:reason = $null
    Invoke-Expression $_cascade

    $script:PinnedTorchIndexUrl = $null
    $script:TorchIndexPinned = $false
    $script:HasNvidiaSmi = $case.Nvidia
    $script:IsIntelXpu = $case.Xpu
    $script:HasROCm = $case.Rocm
    $script:ROCmGfxArch = $case.Gfx
    Invoke-Expression $_cuTag
    $script:ROCmIndexUrl = $null
    $_amdRuns = [bool](Invoke-Expression $_amdGate)
    if ($_amdRuns) { $script:ROCmIndexUrl = "https://repo.amd.com/rocm/whl/gfx1151/" }
    $_xpuRuns = [bool](Invoke-Expression $_xpuGate)
    $_forced = $script:PinChangedForceReinstall -or $_amdRuns -or ($_xpuRuns -and $installedTorchTag -ne "xpu")

    Write-Host "  case: $($case.Name)"
    Check "    it is not rebuilt from scratch"  (-not $script:shouldRebuild)
    Check "    in-place repair = $(-not $case.Keep)" ($script:PinChangedForceReinstall -eq (-not $case.Keep))
    Check "    index family = $($case.CuTag)"   ($script:CuTag -eq $case.CuTag)
    Check "    AMD arm runs = $($case.Amd)"     ($_amdRuns -eq $case.Amd)
    Check "    XPU arm runs = $($case.XpuArm)"  ($_xpuRuns -eq $case.XpuArm)
    Check "    torch is force-reinstalled = $(-not $case.Keep)" ($_forced -eq (-not $case.Keep))
    Check "    kept family recorded = $($case.Keep)" (
        [bool]$script:PreservedInstallerTorchTag -eq $case.Keep)
}
Remove-Item Env:UNSLOTH_INSTALLER_TORCH_TAG -ErrorAction SilentlyContinue

$_strictUnassignedThrew = $false
try {
    & {
        Set-StrictMode -Version Latest
        $installedTorchTag = $null
        $null = ($installedTorchTag -eq "cpu" -or $expectedTorchTag -eq "cpu")
    }
} catch { $script:_strictUnassignedThrew = $true }
Check "reading the unassigned expected tag really does throw" $_strictUnassignedThrew

Write-Host ""
Write-Host "=== the AMD fast-path probe is bounded too ==="
# Anchor on \n and indent, or an earlier `elseif ($script:ROCmGfxArch) {` matches.
$_amdFastPat = '(?s)(\n        if \(\$script:ROCmGfxArch\) \{\n.*?reinstalling ROCm PyTorch[^\n]*\n)'
$_amdFast = if ($setupText -match $_amdFastPat) { $Matches[1] } else { "" }
Check "the AMD fast-path escape was found"  ($_amdFast -ne "")
Check "CRLF is normalised, not tolerated"   (-not (($setupText -replace "`n", "`r`n") -match $_amdFastPat))
Check "no bare interpreter call is left"    (-not ($_amdFast -match '&\s*python -c'))
Check "it goes through the bounded probe"   ($_amdFast -match 'Invoke-BoundedPythonProbe -PythonExe "python"')
Check "it still asks torch.cuda.is_available" ($_amdFast -match 'torch\.cuda\.is_available')
Check "an unanswered probe still reads as CPU" ($_amdFast -match '\$_torchIsCpu = -not \$_rocmTorchProbe\.Ok')

Write-Host ""
if ($failures -gt 0) { Write-Host "$failures check(s) FAILED" -ForegroundColor Red; exit 1 }
Write-Host "All checks passed" -ForegroundColor Green
