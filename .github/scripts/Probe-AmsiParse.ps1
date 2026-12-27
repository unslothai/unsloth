# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

<#
.SYNOPSIS
Ask AMSI whether it lets a script compile, without running it (#10805).
.DESCRIPTION
AMSI scans a block when it is first invoked, so this invokes a wrapper that only defines a function holding the text.
Match the error ID, never the message: that is localised. [scriptblock]::Create is deliberate here.
.PARAMETER Path
One script, not a list: 5.1 with -File does not split a comma list.
.PARAMETER Control
Submit Microsoft's AMSI test sample. If it does not fire, nothing was measured: never read that as clean.
.PARAMETER OutFile
Where to write the JSON result.
#>

[CmdletBinding()]
param(
    [string]$Path,
    [switch]$Control,
    [Parameter(Mandatory = $true)][string]$OutFile
)

$ErrorActionPreference = 'Continue'

$blockedIds = @{
    'ScriptContainedMaliciousContent' = 'an AMSI provider matched the content'
    'ScriptHasAdminBlockedContent'    = 'an administrative policy blocked the content'
}

function Submit-ToCompiler {
    param([string]$Label, [string]$Text)

    $result = [ordered]@{
        label     = $Label
        length    = $Text.Length
        blocked   = $false
        errorId   = ''
        errorType = ''
        message   = ''
        reason    = ''
    }
    try {
        $null = [scriptblock]::Create($Text)
        $wrapper = "function __unsloth_amsi_probe {`n" + $Text + "`n}"
        & ([scriptblock]::Create($wrapper))
    } catch {
        $result.errorType = $_.Exception.GetType().FullName
        $ids = New-Object System.Collections.Generic.List[string]
        $ids.Add([string]$_.FullyQualifiedErrorId)
        $inner = $_.Exception
        while ($inner) {
            if ($inner.PSObject.Properties.Name -contains 'Errors' -and $inner.Errors) {
                foreach ($e in $inner.Errors) {
                    if ($e.ErrorId) { $ids.Add([string]$e.ErrorId) }
                }
            }
            $inner = $inner.InnerException
        }
        $result.errorId = ($ids | Where-Object { $_ } | Select-Object -Unique) -join '/'
        $msg = [string]$_.Exception.Message
        if ($msg.Length -gt 400) { $msg = $msg.Substring(0, 400) + ' ...' }
        $result.message = $msg
        foreach ($id in $blockedIds.Keys) {
            if ($result.errorId -like "*$id*") {
                $result.blocked = $true
                $result.reason = $blockedIds[$id]
                break
            }
        }
        if (-not $result.blocked) {
            $result.reason = 'the script did not compile, for a reason unrelated to a scanner'
        }
    }
    return $result
}

$results = New-Object System.Collections.ArrayList

if ($Control) {
    $sample = 'AMSI Test Sample: ' + '7e72c3ce-' + '861b-4339-' + '8740-' + '0ac1484c1386'
    [void]$results.Add((Submit-ToCompiler -Label 'control (AMSI test sample)' -Text $sample))
}

foreach ($file in @($Path) | Where-Object { $_ }) {
    if (-not (Test-Path -LiteralPath $file)) {
        [void]$results.Add([ordered]@{
            label = $file; blocked = $false; errorId = ''; reason = 'file not found'; missing = $true
        })
        continue
    }
    $text = $null
    try {
        $text = [System.IO.File]::ReadAllText($file, [System.Text.UTF8Encoding]::new($false))
    } catch {
        [void]$results.Add([ordered]@{
            label = $file; blocked = $false; reason = "could not read: $($_.Exception.Message)"
            unreadable = $true
        })
        continue
    }
    [void]$results.Add((Submit-ToCompiler -Label $file -Text $text))
}

$payload = [ordered]@{
    host         = $Host.Name
    psVersion    = [string]$PSVersionTable.PSVersion
    psEdition    = [string]$PSVersionTable.PSEdition
    languageMode = [string]$ExecutionContext.SessionState.LanguageMode
    results      = @($results)
}

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $OutFile) | Out-Null
$payload | ConvertTo-Json -Depth 6 |
    Set-Content -LiteralPath $OutFile -Encoding utf8

foreach ($r in $results) {
    $verdict = if ($r.blocked) { 'BLOCKED' } elseif ($r.errorId) { 'error' } else { 'compiled' }
    Write-Host ("  {0,-9} {1}{2}" -f $verdict, $r.label,
                $(if ($r.reason) { "  [$($r.reason)]" } else { '' }))
    if ($r.errorId) { Write-Host "            id: $($r.errorId)" }
}

exit 0
