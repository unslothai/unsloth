# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

<# Would Windows refuse to start these installers, not just scan them (#25581)? Exit 0: all may start. 1: at least one is refused. 2: this machine cannot tell. #>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string[]]$Path,
    # Enforce Smart App Control first. Throwaway Windows 11 runners only: it cannot be undone.
    [switch]$SmartAppControl,
    # Also install this one of -Path silently and open the installed app. Throwaway machines only.
    [string]$Install,
    # A refusal counts at once, or, with N > 1, only when two of up to N more tries, RecheckSeconds apart, are refused too.
    [int]$Recheck = 0,
    [int]$RecheckSeconds = 60,
    [int]$SettleSeconds = 10,
    [string]$Report
)

$ErrorActionPreference = 'Continue'
$ciLog = 'Microsoft-Windows-CodeIntegrity/Operational'
$defenderLog = 'Microsoft-Windows-Windows Defender/Operational'
# Virus found, virus removed, Application Control policy, then its bad reputation verdicts.
$blockedErrors = @(225, 226, 4551, 4556, 4557, 4558)

Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class SuspendedStart {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct StartupInfo {
        public int cb; public string reserved, desktop, title;
        public int x, y, xSize, ySize, xChars, yChars, fill, flags;
        public short show, cbReserved2; public IntPtr reserved2, stdIn, stdOut, stdErr;
    }
    [StructLayout(LayoutKind.Sequential)]
    struct ProcessInfo { public IntPtr process, thread; public int pid, tid; }
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    static extern bool CreateProcessW(string app, IntPtr cmd, IntPtr pa, IntPtr ta, bool inherit, uint flags, IntPtr env, string cwd, ref StartupInfo si, out ProcessInfo pi);
    [DllImport("kernel32.dll")] static extern bool TerminateProcess(IntPtr h, uint code);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
    // 0, or the Windows error that refused it.
    public static int Try(string path) {
        StartupInfo si = new StartupInfo(); si.cb = Marshal.SizeOf(typeof(StartupInfo)); ProcessInfo pi;
        if (!CreateProcessW(path, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, false, 4, IntPtr.Zero, null, ref si, out pi)) return Marshal.GetLastWin32Error();
        TerminateProcess(pi.process, 1); CloseHandle(pi.thread); CloseHandle(pi.process); return 0;
    }
}
'@

function Get-ReadError([string]$File) {
    if (-not (Test-Path -LiteralPath $File)) { return 226 }
    try { $s = [IO.File]::OpenRead($File); try { [void]$s.ReadByte() } finally { $s.Dispose() }; return 0 }
    catch { $e = $_.Exception; while ($e.InnerException) { $e = $e.InnerException }; return ($e.HResult -band 0xFFFF) }
}

function Get-EventValues([string]$Log, [int[]]$Id, [datetime]$Since, [string]$Name, [string]$Field) {
    @(Get-WinEvent -FilterHashtable @{ LogName = $Log; Id = $Id; StartTime = $Since } -ErrorAction SilentlyContinue |
        Where-Object { $_.Message -like "*$Name*" } |
        ForEach-Object { (([xml]$_.ToXml()).Event.EventData.Data | Where-Object Name -eq $Field).'#text' } |
        Sort-Object -Unique)
}

# A copy like a browser leaves it, under a name of its own, so an event can only be about it.
function New-Download([string]$Source) {
    $file = Join-Path $downloads ('{0}-{1}' -f [guid]::NewGuid().ToString('N').Substring(0, 8), (Split-Path $Source -Leaf))
    Copy-Item -LiteralPath $Source -Destination $file -Force
    "[ZoneTransfer]`r`nZoneId=3" | Set-Content -LiteralPath $file -Stream Zone.Identifier -Encoding Ascii -ErrorAction SilentlyContinue
    $file
}

# Start them all, then wait once for all: a cloud verdict lands a few seconds after the first start.
function Test-Start([string[]]$Source) {
    $since = Get-Date
    $tries = @(foreach ($p in $Source) {
        $file = New-Download $p
        [pscustomobject]@{ source = $p; file = $file; name = (Split-Path $file -Leaf); start = [SuspendedStart]::Try($file); read = 0; why = @(); refused = $false }
    })
    foreach ($i in 1..$SettleSeconds) {
        foreach ($t in $tries | Where-Object { $_.read -notin $blockedErrors }) { $t.read = Get-ReadError $t.file }
        if (-not ($tries | Where-Object { $_.read -notin $blockedErrors })) { break }
        Start-Sleep 1
    }
    foreach ($t in $tries) {
        $blocked = ($t.start -in $blockedErrors) -or ($t.read -in $blockedErrors)
        # The event that says why can come a little after the refusal.
        foreach ($i in 1..15) {
            $threat = Get-EventValues $defenderLog 1116, 1117 $since $t.name 'Threat Name'
            $policy = Get-EventValues $ciLog 3077 $since $t.name 'Status'
            if (-not $blocked -or $threat -or $policy) { break }
            Start-Sleep 1
        }
        $t.refused = $blocked -or [bool]$threat -or [bool]$policy
        $t.why = @($threat) + @($policy | ForEach-Object { "CodeIntegrity 3077 status $_" }) +
            @(Get-EventValues $ciLog 3033 $since $t.name 'Status' | ForEach-Object { "CodeIntegrity 3033 status $_" }) +
            @(if ($t.start) { "start error $($t.start)" }) + @(if ($t.read) { "read error $($t.read)" })
        Remove-Item -LiteralPath $t.file -Force -ErrorAction SilentlyContinue
    }
    $tries
}

# May these installers start? A cloud lookup that times out lets a file start, so one "allowed" is not believed.
function Test-Launch([string[]]$Source) {
    $last = @{}; $started = @{}
    foreach ($try in 1..3) {
        $open = @($Source | Where-Object { -not $last[$_].refused })
        if (-not $open) { break }
        foreach ($t in Test-Start $open) { $last[$t.source] = $t; if (-not $t.start) { $started[$t.source] = $true } }
    }
    # Any other error every time (a damaged installer) is no start either.
    foreach ($p in $Source) { [pscustomobject]@{ refused = $last[$p].refused -or -not $started[$p]; reason = $last[$p].why -join ', ' } }
}

# Through the shell, like a double click. Start-Process hides which error refused it.
function Start-Shell([string]$File, [string]$Arguments) {
    $info = New-Object Diagnostics.ProcessStartInfo $File, $Arguments
    $info.UseShellExecute = $true
    try { [pscustomobject]@{ process = [Diagnostics.Process]::Start($info); code = 0; text = '' } }
    catch {
        $e = $_.Exception; while ($e.InnerException) { $e = $e.InnerException }
        [pscustomobject]@{ process = $null; code = [int]$e.NativeErrorCode; text = $e.Message }
    }
}

# The real thing: what the installer unpacks and what it installs must be allowed too, and the app must stay open.
function Test-Install([string]$Source) {
    $since = Get-Date
    $file = New-Download $Source
    $names = @([regex]::Escape((Split-Path $file -Leaf)), '\\ns\w+\.tmp\\')
    $problem = ''; $app = ''
    $setup = Start-Shell $file '/S'
    if ($setup.process) {
        if (-not $setup.process.WaitForExit(240000)) { & taskkill.exe /T /F /PID $setup.process.Id 2>&1 | Out-Null; $problem = 'the installer did not finish in 4 minutes' }
        elseif ($setup.process.ExitCode) { $problem = "the installer ended with $($setup.process.ExitCode)" }
        else {
            $app = "$((Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*' -ErrorAction SilentlyContinue |
                Where-Object { $_.PSObject.Properties['MainBinaryName'] -and $_.DisplayName -like 'Unsloth*' } | Select-Object -First 1).DisplayIcon)".Trim('"')
            if (-not $app) { $problem = 'no installed app was found' }
            else {
                $names += [regex]::Escape((Split-Path (Split-Path $app) -Leaf))
                $opened = Start-Shell $app ''
                if ($opened.process) {
                    if ($opened.process.WaitForExit(15000)) { $problem = "the installed app closed at once with $($opened.process.ExitCode)" }
                    else { & taskkill.exe /T /F /PID $opened.process.Id 2>&1 | Out-Null }
                } else { $problem = "the installed app does not start, error $($opened.code): $($opened.text)" }
            }
        }
    } else { $problem = "the installer does not start, error $($setup.code): $($setup.text)" }
    $events = foreach ($e in @(Get-WinEvent -FilterHashtable @{ LogName = $ciLog; Id = 3077; StartTime = $since } -ErrorAction SilentlyContinue) +
        @(Get-WinEvent -FilterHashtable @{ LogName = $defenderLog; Id = 1116, 1117; StartTime = $since } -ErrorAction SilentlyContinue)) {
        $d = @{}; foreach ($x in ([xml]$e.ToXml()).Event.EventData.Data) { if ($x.Name) { $d[$x.Name] = $x.'#text' } }
        $what = "$($d['File Name'])$($d['Path'])"
        if ($what -match ($names -join '|')) {
            if ($e.Id -eq 3077) { "$(Split-Path $what -Leaf): CodeIntegrity 3077 status $($d['Status'])" } else { "$(Split-Path $what -Leaf): $($d['Threat Name'])" }
        }
    }
    $events = @($events | Sort-Object -Unique)
    Remove-Item -LiteralPath $file -Force -ErrorAction SilentlyContinue
    $why = @(@($problem) + $events | Where-Object { $_ })
    [pscustomobject]@{ refused = [bool]$why; reason = $why -join ', ' }
}

function New-UnsignedProgram([string]$File) {
    $id = [guid]::NewGuid().ToString('N')
    & "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -Command "Add-Type -TypeDefinition 'public class C$id { public static void Main() { } }' -OutputAssembly '$File' -OutputType ConsoleApplication"
}

$downloads = Join-Path $env:USERPROFILE 'Downloads'
New-Item -ItemType Directory -Force -Path $downloads | Out-Null

# A user's defaults: hosted images turn all of this off, the release's scan step raises the cloud level.
if ($env:GITHUB_ACTIONS) {
    # GitHub's own agent on the machine: Defender calls it Trojan:Win32/Gracing.I, and without it the machine hangs for good.
    foreach ($x in @(Get-Process provjobd* -ErrorAction SilentlyContinue | ForEach-Object Path) + "$env:LOCALAPPDATA\Temp\provjobd.exe*") {
        # lint-allow: AV006 throwaway runner, and not a file of ours
        if ($x) { Add-MpPreference -ExclusionPath $x -ErrorAction SilentlyContinue }
    }
    foreach ($x in 'C:\', 'D:\', $downloads) { Remove-MpPreference -ExclusionPath $x -ErrorAction SilentlyContinue }
    foreach ($try in 1..5) {
        Set-MpPreference -DisableRealtimeMonitoring $false -DisableIOAVProtection $false -DisableBehaviorMonitoring $false `
            -DisableBlockAtFirstSeen $false -MAPSReporting Advanced -SubmitSamplesConsent SendSafeSamples -CloudBlockLevel Default -ErrorAction SilentlyContinue
        if ((Get-MpComputerStatus -ErrorAction SilentlyContinue).RealTimeProtectionEnabled) { break }
        Start-Sleep (3 * $try)
    }
}

# Both guards ask Microsoft's cloud; without it a signed installer is simply allowed.
$mp = "$env:ProgramFiles\Windows Defender\MpCmdRun.exe"
$cloud = $false
foreach ($try in 1..6) {
    # Bounded: MpCmdRun can hang on the Arm64 image.
    $q = Start-Process $mp -ArgumentList '-ValidateMapsConnection' -PassThru -WindowStyle Hidden
    if (-not $q.WaitForExit(60000)) { $q.Kill() } elseif ($q.ExitCode -eq 0) { $cloud = $true; break }
    Start-Sleep 10
}
Write-Host "Microsoft cloud lookups work: $cloud"

function Test-EicarRefused {
    $refused = $false
    $control = Join-Path $env:RUNNER_TEMP 'eicar.txt'
    [IO.File]::WriteAllText($control, 'X5O!P%@AP[4\PZX54(P^)7CC)7}' + '$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!' + '$H+H*')
    $copy = Join-Path $downloads 'eicar.txt'
    try { [IO.File]::Copy($control, $copy, $true) } catch { }
    foreach ($i in 1..20) { if ((Get-ReadError $copy) -in $blockedErrors) { $refused = $true; break }; Start-Sleep 1 }
    Remove-Item $control, $copy -Force -ErrorAction SilentlyContinue
    Write-Host "Defender real-time protection refuses the EICAR test file: $refused"
    $refused
}

function Test-UnsignedRefused([int]$Tries, [switch]$Refresh) {
    $refused = $false
    foreach ($try in 1..$Tries) {
        if ($Refresh) { & CiTool.exe --refresh -json | Out-Null }
        if ($Refresh -or $try -gt 1) { Start-Sleep 12 }
        $control = Join-Path $env:RUNNER_TEMP ('unsigned-{0}.exe' -f [guid]::NewGuid().ToString('N').Substring(0, 8))
        New-UnsignedProgram $control
        if ((Test-Path $control) -and [SuspendedStart]::Try($control) -eq 4551) { $refused = $true; break }
    }
    Write-Host "$(Get-Date -Format HH:mm:ss) Smart App Control refuses an unsigned program: $refused (try $try)"
    $refused
}

# A guard that refuses nothing proves nothing: each one needs a control file it refuses.
$measured = Test-EicarRefused
$unmeasured = '::warning::Defender or its cloud is not working on this runner, so the installers were NOT checked. This is not a clean verdict.'
if (-not ($measured -and $cloud)) {
    Write-Host $unmeasured
    exit 2
}
$proven = $true
if ($SmartAppControl) {
    & wevtutil.exe sl $ciLog /e:true 2>$null
    Set-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy' -Name VerifiedAndReputablePolicyState -Value 1 -Type DWord
    $proven = Test-UnsignedRefused 12 -Refresh
}

$guard = if ($SmartAppControl) { 'Smart App Control' } else { 'Defender' }
function New-Row([string]$File, [string]$Label, [bool]$Installed) {
    $sha = (Get-FileHash -LiteralPath $File -Algorithm SHA256 -ErrorAction SilentlyContinue).Hash
    [pscustomobject]@{ guard = $guard; file = $Label; refused = $null; reason = ''; sha256 = "$sha".ToLowerInvariant(); path = $File; installed = $Installed; again = 0 }
}

# One answer per row, in their order.
function Invoke-Check($Rows) {
    $answers = @(if ($Rows[0].installed) { Test-Install $Rows[0].path } else { Test-Launch @($Rows | ForEach-Object path) })
    foreach ($i in 0..($answers.Count - 1)) {
        Write-Host "$(Get-Date -Format HH:mm:ss) $($Rows[$i].file): $(if ($answers[$i].refused) { 'refused' } else { 'allowed' }) $($answers[$i].reason)"
    }
    $answers
}

# The cloud can give one unlucky answer, and a lenient one just as well: two more refusals decide.
function Resolve-Row($Rows) {
    $Rows = @($Rows)
    $answers = @(Invoke-Check $Rows)
    foreach ($i in 0..($Rows.Count - 1)) { $Rows[$i].refused = $answers[$i].refused; $Rows[$i].reason = $answers[$i].reason }
    if ($Recheck -lt 2) { return }
    foreach ($ask in 1..$Recheck) {
        $open = @($Rows | Where-Object { $_.refused -and $_.again -lt 2 })
        if (-not $open) { break }
        Start-Sleep $RecheckSeconds
        $answers = @(Invoke-Check $open)
        foreach ($i in 0..($open.Count - 1)) { if ($answers[$i].refused) { $open[$i].again++; $open[$i].reason = $answers[$i].reason } }
    }
    foreach ($row in $Rows | Where-Object { $_.refused -and $_.again -lt 2 }) {
        $row.refused = $false; $row.reason = "refused at first, then allowed ($($row.reason))"
        Write-Host "::warning::$guard, $($row.file): $($row.reason)"
    }
}

$rows = @(foreach ($p in $Path) { New-Row $p (Split-Path $p -Leaf) $false })
Resolve-Row $rows
# "Allowed" is only worth something while the unsigned program is still refused: ask again when Smart App Control had a lenient moment.
foreach ($round in 1..2) {
    if (-not $SmartAppControl -or -not $proven -or ($rows | Where-Object refused)) { break }
    $proven = Test-UnsignedRefused 2
    if ($proven -or $round -eq 2) { break }
    $proven = Test-UnsignedRefused 8 -Refresh
    if ($proven) { Resolve-Row $rows }
}
# Last, because it runs the installer; one that may not start cannot be installed either.
if ($Install -and -not ($rows | Where-Object { $_.path -eq $Install -and $_.refused })) {
    $real = New-Row $Install "$(Split-Path $Install -Leaf), installed and opened" $true
    Resolve-Row $real
    $rows += $real
}
foreach ($row in $rows) {
    if ($row.refused) { Write-Host "::error::Windows refuses $($row.file): $($row.reason)" }
    else { Write-Host "allowed: $($row.file)" }
}
# Defender worked all the same, so its answers are kept; proven is about Smart App Control.
if ($Report) { ConvertTo-Json @($rows | Select-Object guard, file, refused, reason, sha256, @{ n = 'proven'; e = { $proven } }) | Set-Content -LiteralPath $Report -Encoding utf8 }
if ($rows | Where-Object refused) { exit 1 }
if (-not $proven) {
    Write-Host '::warning::Smart App Control did not refuse the unsigned program all the time, so nothing is known about what it does with the installers. Defender allows them.'
    exit 2
}
exit 0
