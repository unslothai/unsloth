# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

<# Set Studio up with the installed desktop app, load a tiny model and chat, and report what Smart App Control or Defender stopped meanwhile (#25581).
Runs after Test-InstallerLaunch.ps1 -Install -SmartAppControl on the same throwaway machine. Exit 1: one of our own signed files is refused, Defender
detects something, or the app does not start. Everything else that goes wrong (downloads, a third party file) is a warning. #>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Report,
    # The app's chat only setup (no PyTorch), which takes a fraction of the time.
    [switch]$ChatOnly,
    [string]$Repo = 'unsloth/Qwen3.5-0.8B-GGUF',
    # Everything together; whatever is not done by then is a warning.
    [int]$Minutes = 10,
    [int]$RecheckSeconds = 60
)

$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'
$began = Get-Date
$deadline = $began.AddMinutes($Minutes)
$steps = New-Object Collections.ArrayList
$logs = Convert-Path (Split-Path $Report)
$failure = ''

function Get-SecondsLeft([int]$Most) { [Math]::Max(1, [Math]::Min($Most, [int]($deadline - (Get-Date)).TotalSeconds)) }

function Invoke-Step([string]$Name, [scriptblock]$Do) {
    # After a failed step the next ones have nothing to work with.
    if (@($steps | Where-Object { -not $_.ok })) { return }
    $at = Get-Date
    try { $detail = "$(& $Do)"; $ok = $true } catch { $detail = "$($_.Exception.Message)"; $ok = $false }
    $detail = ($detail -replace '\s+', ' ').Trim()
    $seconds = [int]((Get-Date) - $at).TotalSeconds
    [void]$steps.Add([pscustomobject]@{ name = $Name; ok = $ok; seconds = $seconds; detail = $detail.Substring(0, [Math]::Min(400, $detail.Length)) })
    Write-Host "$(Get-Date -Format HH:mm:ss) $Name $(if ($ok) { 'ok' } else { 'FAILED' }) in ${seconds}s: $detail"
}

function Invoke-Api([string]$Method, [string]$Path, $Body, [int]$Most) {
    $call = @{ Method = $Method; Uri = "http://127.0.0.1:$script:port$Path"; TimeoutSec = (Get-SecondsLeft $Most); UseBasicParsing = $true }
    if ($script:token) { $call.Headers = @{ Authorization = "Bearer $script:token" } }
    if ($Body) { $call.Body = ConvertTo-Json $Body -Depth 6; $call.ContentType = 'application/json' }
    Invoke-RestMethod @call -ErrorAction Stop
}

# Every refusal and detection since $Since, with the file it was about as a normal path.
function Get-Refusal([datetime]$Since) {
    $filters = @{ LogName = 'Microsoft-Windows-CodeIntegrity/Operational'; Id = 3077; StartTime = $Since },
        @{ LogName = 'Microsoft-Windows-Windows Defender/Operational'; Id = 1116, 1117; StartTime = $Since }
    foreach ($e in $filters | ForEach-Object { Get-WinEvent -FilterHashtable $_ -ErrorAction SilentlyContinue }) {
        $d = @{}; foreach ($x in ([xml]$e.ToXml()).Event.EventData.Data) { if ($x.Name) { $d[$x.Name] = $x.'#text' } }
        $file = "$($d['File Name'])$($d['Path'])"
        # Something that ran before the app did is the machine's own.
        $older = $file -match 'ProcessStart:(\d+)' -and [datetime]::FromFileTime([long]$Matches[1]) -lt $began
        if ($file -match 'file:_([^;]+)') { $file = $Matches[1] }
        if ($file -match '^\\Device\\HarddiskVolume\d+(\\.*)$') {
            $rest = $Matches[1]
            $file = @('C:', 'D:' | ForEach-Object { "$_$rest" } | Where-Object { Test-Path -LiteralPath $_ }) + "C:$rest" | Select-Object -First 1
        }
        [pscustomobject]@{ id = $e.Id; file = $file; older = $older; reason = $(if ($e.Id -eq 3077) { "status $($d['Status'])" } else { "$($d['Threat Name'])" }) }
    }
}

function Test-Ours([string]$File) {
    if ($script:folder -and $File -like "$script:folder\*") { return $true }
    $signature = Get-AuthenticodeSignature -LiteralPath $File -ErrorAction SilentlyContinue
    "$($signature.SignerCertificate.Subject)" -like '*Unsloth*'
}

# Map a copy of its own as code, which asks the cloud again: $true when that is refused too.
function Test-RefusedAgain([string]$File) {
    if (-not (Test-Path -LiteralPath $File)) { return $true }
    $since = Get-Date
    $copy = Join-Path $env:RUNNER_TEMP ('{0}-{1}' -f [guid]::NewGuid().ToString('N').Substring(0, 8), (Split-Path $File -Leaf))
    Copy-Item -LiteralPath $File -Destination $copy -Force
    try { [void][Runtime.InteropServices.NativeLibrary]::Load($copy) } catch { }
    Start-Sleep 5
    [bool]@(Get-Refusal $since | Where-Object { $_.file -like "*$(Split-Path $copy -Leaf)*" })
}

$entry = Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*' -ErrorAction SilentlyContinue |
    Where-Object { $_.PSObject.Properties['MainBinaryName'] -and $_.DisplayName -like 'Unsloth*' } | Select-Object -First 1
$app = "$($entry.DisplayIcon)".Trim('"')
$folder = if ($app) { Split-Path $app } else { '' }
$token = ''; $port = 0; $opened = $null

Invoke-Step 'set up Studio' {
    if (-not $app) { throw 'the app is not installed' }
    # The command behind the app's Install button (install.rs), which needs a click otherwise.
    $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
    if (-not $env:UNSLOTH_DESKTOP_BACKEND_VERSION) { Remove-Item Env:UNSLOTH_DESKTOP_BACKEND_VERSION -ErrorAction SilentlyContinue }
    if ($ChatOnly) { $env:UNSLOTH_NO_TORCH = '1' }
    # Through cmd: a process it leaves behind must not keep this step's own output open, which would hang the step.
    $setup = Start-Process cmd.exe -PassThru -WindowStyle Hidden -WorkingDirectory $env:USERPROFILE -ArgumentList ('/d /s /c "' +
        "`"$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe`" -NoLogo -NoProfile -NonInteractive -ExecutionPolicy RemoteSigned" +
        " -File `"$folder\install.ps1`" --tauri > `"$logs\setup.log`" 2>&1 < nul`"")
    $null = $setup.Handle
    if (-not $setup.WaitForExit(1000 * (Get-SecondsLeft 600))) { & taskkill.exe /T /F /PID $setup.Id 2>&1 | Out-Null; throw 'not finished in time' }
    if ($setup.ExitCode) { throw "exit $($setup.ExitCode): $(Get-Content "$logs\setup.log" -Tail 6 -ErrorAction SilentlyContinue)" }
}

Invoke-Step 'open the app until Studio answers' {
    foreach ($try in 1..2) {
        $script:opened = Start-Process $app -PassThru -ErrorAction Stop
        $null = $script:opened.Handle
        $until = (Get-Date).AddSeconds((Get-SecondsLeft 180))
        while ((Get-Date) -lt $until -and -not $script:opened.HasExited) {
            # Asking a closed port costs seconds on Windows.
            foreach ($p in Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object { $_.LocalPort -in 8888..8908 } | Select-Object -ExpandProperty LocalPort -Unique) {
                try { if ((Invoke-RestMethod "http://127.0.0.1:$p/api/health" -TimeoutSec 2 -ErrorAction Stop).status -eq 'healthy') { $script:port = $p; return "port $p" } } catch { }
            }
            Start-Sleep 1
        }
        if (-not $script:opened.HasExited) { throw 'the app is open, but Studio does not answer' }
    }
    $script:failure = "the app closes by itself with $($script:opened.ExitCode)"
    throw $script:failure
}

Invoke-Step 'sign in' {
    $secret = "$env:USERPROFILE\.unsloth\studio\auth\.desktop_secret"
    foreach ($i in 1..30) { if (Test-Path -LiteralPath $secret) { break }; Start-Sleep 1 }
    $script:token = (Invoke-Api POST '/api/auth/desktop-login' @{ secret = (Get-Content -LiteralPath $secret -Raw -ErrorAction Stop).Trim() } 30).access_token
}

Invoke-Step 'load the model' {
    $smallest = (Invoke-RestMethod "https://huggingface.co/api/models/$Repo/tree/main" -TimeoutSec 30 -ErrorAction Stop) |
        Where-Object { $_.path -like '*.gguf' -and $_.path -notlike '*mmproj*' } | Sort-Object size | Select-Object -First 1
    $variant = [IO.Path]::GetFileNameWithoutExtension($smallest.path).Substring(($Repo -split '/')[1].Length - '-GGUF'.Length + 1)
    [void](Invoke-Api POST '/api/inference/load' @{ model_path = $Repo; gguf_variant = $variant; max_seq_length = 2048 } 400)
    "$variant, $([int]($smallest.size / 1MB)) MB"
}

Invoke-Step 'chat' {
    $answer = (Invoke-Api POST '/v1/chat/completions' @{ model = $Repo; stream = $false; max_tokens = 24; temperature = 0; enable_thinking = $false
            messages = @(@{ role = 'user'; content = 'Reply with one short sentence about sloths.' }) } 180).choices[0].message
    $text = "$($answer.content)$($answer.reasoning_content)"
    if (-not $text.Trim()) { throw 'the answer is empty' }
    $text
}

if ($opened -and -not $opened.HasExited) { & taskkill.exe /T /F /PID $opened.Id 2>&1 | Out-Null }
Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$env:USERPROFILE\.unsloth\*" -or ($folder -and $_.Path -like "$folder\*") } | Stop-Process -Force -ErrorAction SilentlyContinue
Copy-Item "$env:USERPROFILE\.unsloth\studio\tauri.log" $logs -ErrorAction SilentlyContinue

# The control files of the check before this one are refused on purpose.
$events = @(Get-Refusal $began | Where-Object { $_.reason -notlike '*EICAR*' -and $_.file -notmatch '\\unsigned-[0-9a-f]{8}\.exe$' } | Group-Object id, file, reason | ForEach-Object {
        $e = $_.Group[0]
        [pscustomobject]@{ id = $e.id; file = $e.file; reason = $e.reason; times = $_.Count; ours = [bool](Test-Ours $e.file); counts = $e.id -ne 3077 -and -not $e.older }
    })
# One refusal can be an unlucky answer of the cloud: as for the installers, two more of up to three decide.
$again = @{}
foreach ($ask in 1..3) {
    $open = @($events | Where-Object { $_.id -eq 3077 -and $_.ours -and -not $_.counts } | Select-Object -ExpandProperty file -Unique)
    if (-not $open) { break }
    Start-Sleep $RecheckSeconds
    foreach ($file in $open) {
        if (Test-RefusedAgain $file) { $again[$file]++ }
        if ($again[$file] -ge 2) { $events | Where-Object { $_.file -eq $file } | ForEach-Object { $_.counts = $true } }
    }
}
foreach ($e in $events) {
    Write-Host "::$(if ($e.counts) { 'error' } else { 'warning' })::Windows refused $($e.file) (event $($e.id), $($e.reason), $($e.times) times$(if (-not $e.ours) { ', not our file' }))"
}
foreach ($s in $steps | Where-Object { -not $_.ok }) { Write-Host "::$(if ($failure) { 'error' } else { 'warning' })::$($s.name): $($s.detail)" }

$why = @($events | Where-Object counts | ForEach-Object { "$(Split-Path $_.file -Leaf): event $($_.id) $($_.reason)" } | Sort-Object -Unique) + @($failure | Where-Object { $_ })
ConvertTo-Json @{ refused = [bool]$why; reason = $why -join ', '; seconds = [int]((Get-Date) - $began).TotalSeconds; steps = @($steps); events = @($events) } -Depth 5 |
    Set-Content -LiteralPath $Report -Encoding utf8
exit [int][bool]$why
