# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

<# Would Windows refuse to start these installers, not just scan them (#25581)? Exit 0: all may start. 1: at least one is refused. 2: this machine cannot tell. #>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string[]]$Path,
    # Enforce Smart App Control first. Throwaway Windows 11 runners only: it cannot be undone.
    [switch]$SmartAppControl,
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

function Test-Start([string]$Source, [string]$Name) {
    $file = Join-Path $downloads $Name
    $since = Get-Date
    Copy-Item -LiteralPath $Source -Destination $file -Force
    "[ZoneTransfer]`r`nZoneId=3" | Set-Content -LiteralPath $file -Stream Zone.Identifier -Encoding Ascii -ErrorAction SilentlyContinue
    $start = [SuspendedStart]::Try($file)
    # A cloud verdict lands a few seconds after the first start.
    $read = 0
    foreach ($i in 1..$SettleSeconds) { $read = Get-ReadError $file; if ($read -in $blockedErrors) { break }; Start-Sleep 1 }
    $threat = Get-EventValues $defenderLog 1116 $since $Name 'Threat Name'
    $policy = Get-EventValues $ciLog 3077 $since $Name 'Status'
    Remove-Item -LiteralPath $file -Force -ErrorAction SilentlyContinue
    [pscustomobject]@{
        start = $start; read = $read; threat = $threat -join ', '; policy = $policy -join ', '
        refused = ($start -in $blockedErrors) -or ($read -in $blockedErrors) -or [bool]$threat -or [bool]$policy
    }
}

function New-UnsignedProgram([string]$File) {
    $id = [guid]::NewGuid().ToString('N')
    & "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -Command "Add-Type -TypeDefinition 'public class C$id { public static void Main() { } }' -OutputAssembly '$File' -OutputType ConsoleApplication"
}

$downloads = Join-Path $env:USERPROFILE 'Downloads'
New-Item -ItemType Directory -Force -Path $downloads | Out-Null

# A user's defaults: hosted images turn all of this off, the release's scan step raises the cloud level.
if ($env:GITHUB_ACTIONS) {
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

# A guard that refuses nothing proves nothing: each half needs a control file it refuses.
$measured = $false
if ($SmartAppControl) {
    & wevtutil.exe sl $ciLog /e:true 2>$null
    Set-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy' -Name VerifiedAndReputablePolicyState -Value 1 -Type DWord
    foreach ($try in 1..12) {
        & CiTool.exe --refresh -json | Out-Null
        Start-Sleep 12
        $control = Join-Path $env:RUNNER_TEMP "unsigned-$try.exe"
        New-UnsignedProgram $control
        if ((Test-Path $control) -and [SuspendedStart]::Try($control) -eq 4551) { $measured = $true; break }
    }
    Write-Host "Smart App Control refuses an unsigned program: $measured"
} else {
    $control = Join-Path $env:RUNNER_TEMP 'eicar.txt'
    [IO.File]::WriteAllText($control, 'X5O!P%@AP[4\PZX54(P^)7CC)7}' + '$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!' + '$H+H*')
    $copy = Join-Path $downloads 'eicar.txt'
    try { [IO.File]::Copy($control, $copy, $true) } catch { }
    foreach ($i in 1..20) { if ((Get-ReadError $copy) -in $blockedErrors) { $measured = $true; break }; Start-Sleep 1 }
    Remove-Item $control, $copy -Force -ErrorAction SilentlyContinue
    Write-Host "Defender real-time protection refuses the EICAR test file: $measured"
}
if (-not ($measured -and $cloud)) {
    Write-Host '::warning::Defender or its cloud is not working on this runner, so the installers were NOT checked. This is not a clean verdict.'
    exit 2
}

$guard = if ($SmartAppControl) { 'Smart App Control' } else { 'Defender' }
$rows = foreach ($p in $Path) {
    $leaf = Split-Path $p -Leaf
    # Each copy has a name of its own, so an event can only be about it.
    # A cloud lookup that times out lets the file start, so one "allowed" is not believed.
    $started = $false
    foreach ($try in 1..3) {
        $r = Test-Start $p ('{0}-{1}' -f [guid]::NewGuid().ToString('N').Substring(0, 8), $leaf)
        $started = $started -or -not $r.start
        if ($r.refused) { break }
    }
    # Any other error every time (a damaged installer) is no start either.
    $refused = $r.refused -or -not $started
    $sha = (Get-FileHash -LiteralPath $p -Algorithm SHA256 -ErrorAction SilentlyContinue).Hash
    $why = (@($r.threat, $(if ($r.policy) { "status $($r.policy)" }), $(if ($r.start) { "start error $($r.start)" }), $(if ($r.read) { "read error $($r.read)" })) | Where-Object { $_ }) -join ', '
    if ($refused) { Write-Host "::error::$guard refuses to start ${leaf}: $why (try $try)" } else { Write-Host "allowed: $leaf" }
    [pscustomobject]@{ guard = $guard; file = $leaf; refused = $refused; reason = $why; sha256 = "$sha".ToLowerInvariant() }
}
if ($Report) { ConvertTo-Json @($rows) | Set-Content -LiteralPath $Report -Encoding utf8 }
if (@($rows | Where-Object refused)) { exit 1 }
exit 0
