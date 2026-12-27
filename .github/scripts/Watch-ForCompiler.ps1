# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

<#
.SYNOPSIS
Run a script block and report whether a C# compiler ran, or a DLL landed in a temp directory, while it did.
.DESCRIPTION
Two detectors, as each can be defeated alone: event 4688 (the caller enables auditing) and new compiler files in the temp roots.
The roots are also watched live: CodeDom deletes its directory once the assembly is loaded. The positive control needs both to fire.
#>

Set-StrictMode -Version Latest

$script:CompilerNames = @('csc.exe', 'vbc.exe', 'cvtres.exe', 'jsc.exe')

function Get-StudioTempRoots {
    $roots = @($env:TEMP, $env:TMP, "$env:SystemRoot\Temp", "$env:LOCALAPPDATA\Temp")
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    $result = @()
    foreach ($root in $roots) {
        if ([string]::IsNullOrWhiteSpace($root)) { continue }
        if (-not (Test-Path -LiteralPath $root)) { continue }
        $full = (Resolve-Path -LiteralPath $root).ProviderPath
        if ($seen.Add($full)) { $result += $full }
    }
    return $result
}

function Test-StudioPathIsGone {
    # From the error itself: Test-Path throws on a denied directory. When unsure say present, so the gap is recorded.
    param([Parameter(Mandatory = $true)]$ErrorRecord)
    $exception = $ErrorRecord.Exception
    while ($null -ne $exception) {
        if ($exception -is [System.Management.Automation.ItemNotFoundException] -or
            $exception -is [System.IO.DirectoryNotFoundException] -or
            $exception -is [System.IO.FileNotFoundException]) {
            return $true
        }
        $exception = $exception.InnerException
    }
    return $false
}

function Get-StudioTempSubtree {
    # By hand: -Recurse ends the step when a shared temp directory vanishes mid-walk. Reparse points could loop, so skip them.
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)][string[]]$Patterns
    )
    $found = New-Object 'System.Collections.Generic.List[string]'
    $unread = New-Object 'System.Collections.Generic.List[string]'
    $pending = New-Object 'System.Collections.Generic.List[string]'
    $pending.Add($Root)
    $visited = 0
    while ($pending.Count -gt 0) {
        $visited++
        if ($visited -gt 200000) {
            throw ("the temp scan of $Root passed $visited directories without finishing. " +
                   "A partial snapshot would be read as a complete one, so this run cannot " +
                   "say whether a compiler ran.")
        }
        $dir = $pending[$pending.Count - 1]
        $pending.RemoveAt($pending.Count - 1)
        $entries = @()
        try { $entries = @(Get-ChildItem -LiteralPath $dir -Force -ErrorAction Stop) }
        catch {
            if (Test-StudioPathIsGone -ErrorRecord $_) { continue }
            try { $entries = @(Get-ChildItem -LiteralPath $dir -Force -ErrorAction Stop) }
            catch {
                if (-not (Test-StudioPathIsGone -ErrorRecord $_)) { $unread.Add($dir) }
                continue
            }
        }
        foreach ($entry in $entries) {
            if ($entry.Attributes -band [System.IO.FileAttributes]::ReparsePoint) { continue }
            if ($entry.PSIsContainer) { $pending.Add($entry.FullName); continue }
            foreach ($pattern in $Patterns) {
                if ($entry.Name -like $pattern) {
                    $found.Add($entry.FullName)
                    break
                }
            }
        }
    }
    return [pscustomobject]@{
        Files  = [string[]]$found.ToArray()
        Unread = [string[]]$unread.ToArray()
    }
}

function Get-StudioTempArtifacts {
    # Also returns unread directories: missing on one side is not the same as empty.
    $patterns = @('*.dll', '*.cmdline', '*.rsp', '*.cs', '*.err', '*.out')
    $found = New-Object 'System.Collections.Generic.List[string]'
    $unread = New-Object 'System.Collections.Generic.List[string]'
    foreach ($root in (Get-StudioTempRoots)) {
        $scan = Get-StudioTempSubtree -Root $root -Patterns $patterns
        $found.AddRange([string[]]$scan.Files)
        $unread.AddRange([string[]]$scan.Unread)
    }
    return [pscustomobject]@{
        Files  = [string[]]$found.ToArray()
        Unread = [string[]]$unread.ToArray()
    }
}

function Test-StudioPathUnder {
    # True for the directory itself too: an unread root must match its watcher. Tests run on Linux, so accept both separators.
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Directory
    )
    $trimmed = $Directory.TrimEnd('\', '/')
    if ($Path.TrimEnd('\', '/').Equals($trimmed, [System.StringComparison]::OrdinalIgnoreCase)) {
        return $true
    }
    foreach ($separator in @('\', '/')) {
        if ($Path.StartsWith($trimmed + $separator, [System.StringComparison]::OrdinalIgnoreCase)) {
            return $true
        }
    }
    return $false
}

$script:ArtifactPattern = '\.(dll|cmdline|rsp|cs|err|out)$'
$script:CompilerFilePattern = '\.(cmdline|rsp)$'
$script:CompilerSiblingPattern = '\.(cmdline|rsp|cs|err|out)$'

function Get-StudioParentPath {
    # Not Split-Path: under the Linux pwsh of the tests a backslash is an ordinary character.
    param([Parameter(Mandatory = $true)][string]$Path)

    $at = [Math]::Max($Path.LastIndexOf('\'), $Path.LastIndexOf('/'))
    if ($at -lt 0) { return '' }
    return $Path.Substring(0, $at)
}

function Select-StudioCompilerLibraries {
    # A DLL counts only beside a compiler file: the installer unpacks llama.cpp DLLs under TEMP too.
    param([Parameter(Mandatory = $true)][AllowEmptyCollection()][string[]]$Artifacts)

    $compileDirs = New-Object 'System.Collections.Generic.HashSet[string]' (
        [StringComparer]::OrdinalIgnoreCase)
    foreach ($path in $Artifacts) {
        if ($path -match $script:CompilerSiblingPattern) {
            $null = $compileDirs.Add((Get-StudioParentPath -Path $path))
        }
    }

    $libraries = @()
    foreach ($path in $Artifacts) {
        if ($path -match $script:CompilerFilePattern) {
            $libraries += $path
        } elseif ($path -match '\.dll$' -and
                  $compileDirs.Contains((Get-StudioParentPath -Path $path))) {
            $libraries += $path
        }
    }
    return $libraries
}

function Start-StudioTempWatch {
    # No -Action: a synchronous installer holds the pipeline, so events queue until Stop-StudioTempWatch.
    $handles = @()
    foreach ($root in (Get-StudioTempRoots)) {
        try {
            $watcher = New-Object System.IO.FileSystemWatcher
            $watcher.Path = $root
            $watcher.IncludeSubdirectories = $true
            $watcher.NotifyFilter = [System.IO.NotifyFilters]::FileName
            $watcher.InternalBufferSize = 65536
            $identifier = "StudioTempWatch-" + [guid]::NewGuid().ToString('N')
            $null = Register-ObjectEvent -InputObject $watcher -EventName Created `
                -SourceIdentifier $identifier
            $errorIdentifier = $identifier + "-error"
            $null = Register-ObjectEvent -InputObject $watcher -EventName Error `
                -SourceIdentifier $errorIdentifier
            $watcher.EnableRaisingEvents = $true
            $handles += [pscustomobject]@{
                Watcher               = $watcher
                SourceIdentifier      = $identifier
                ErrorSourceIdentifier = $errorIdentifier
                Root                  = $root
            }
        } catch {
            continue
        }
    }
    return ,[object[]]$handles
}

function Stop-StudioTempWatch {
    # Always unregister: a leaked subscription fires into the next measurement.
    param([Parameter(Mandatory = $true)][AllowEmptyCollection()][object[]]$Handle)

    Start-Sleep -Milliseconds 750

    $seen = @()
    $failedRoots = @()
    foreach ($entry in $Handle) {
        try { $entry.Watcher.EnableRaisingEvents = $false } catch { }
        try {
            foreach ($record in @(Get-Event -SourceIdentifier $entry.SourceIdentifier `
                    -ErrorAction SilentlyContinue)) {
                $path = ''
                try { $path = [string]$record.SourceEventArgs.FullPath } catch { }
                if (-not [string]::IsNullOrWhiteSpace($path)) { $seen += $path }
                Remove-Event -EventIdentifier $record.EventIdentifier -ErrorAction SilentlyContinue
            }
        } catch { }
        if ($entry.PSObject.Properties['ErrorSourceIdentifier']) {
            try {
                $errors = @(Get-Event -SourceIdentifier $entry.ErrorSourceIdentifier `
                        -ErrorAction SilentlyContinue)
                if ($errors.Count -gt 0) { $failedRoots += $entry.Root }
                foreach ($record in $errors) {
                    Remove-Event -EventIdentifier $record.EventIdentifier `
                        -ErrorAction SilentlyContinue
                }
            } catch { }
            Unregister-Event -SourceIdentifier $entry.ErrorSourceIdentifier `
                -ErrorAction SilentlyContinue
        }
        Unregister-Event -SourceIdentifier $entry.SourceIdentifier -ErrorAction SilentlyContinue
        try { $entry.Watcher.Dispose() } catch { }
    }
    return [pscustomobject]@{
        Paths       = [string[]]$seen
        FailedRoots = [string[]]$failedRoots
    }
}

function Get-StudioEventField {
    # By field name, never the rendered message: that holds the command line too.
    param(
        [Parameter(Mandatory = $true)]$Event,
        [Parameter(Mandatory = $true)][string]$Name
    )

    try {
        $xml = [xml]$Event.ToXml()
        foreach ($field in $xml.Event.EventData.Data) {
            if ($field.Name -eq $Name) { return [string]$field.'#text' }
        }
    } catch { }
    return ''
}

function Get-StudioProcessImageName {
    param([Parameter(Mandatory = $true)]$Event)

    return Get-StudioEventField -Event $Event -Name 'NewProcessName'
}

function Test-StudioCompilerImage {
    param([string]$Image)

    if ([string]::IsNullOrEmpty($Image)) { return $false }
    $leaf = ($Image -split '[\\/]')[-1]
    foreach ($name in $script:CompilerNames) {
        if ($leaf -eq $name) { return $true }
    }
    return $false
}

function Select-StudioCompilerHits {
    # Apart from the query, so tests need no Security log.
    param([Parameter(Mandatory = $true)][AllowEmptyCollection()][array]$Events)

    $hits = @()
    foreach ($record in $Events) {
        $image = Get-StudioProcessImageName -Event $record
        if (-not (Test-StudioCompilerImage -Image $image)) { continue }
        if (Test-StudioCompilerImage -Image (Get-StudioEventField -Event $record -Name 'ParentProcessName')) {
            continue
        }
        $rendered = ''
        try { $rendered = [string]$record.Message } catch { }
        $hits += ("{0:o} {1} :: {2}" -f $record.TimeCreated, $image,
            ($rendered -replace '\s+', ' '))
    }
    return ,[string[]]$hits
}

function Get-StudioCompilerEvents {
    # A time window, not a process tree: parent processes have exited by the time the log is read.
    param(
        [Parameter(Mandatory = $true)][datetime]$Since,
        [Parameter(Mandatory = $true)][datetime]$Until
    )

    $events = @()
    try {
        $events = Get-WinEvent -FilterHashtable @{
            LogName   = 'Security'
            Id        = 4688
            StartTime = $Since.AddSeconds(-1)
            EndTime   = $Until.AddSeconds(1)
        } -ErrorAction Stop
        $events = @($events | Where-Object {
            $_.TimeCreated -ge $Since -and $_.TimeCreated -le $Until
        })
    } catch [System.Exception] {
        $reason = $_.Exception.Message
        $readable = $false
        try {
            $null = Get-WinEvent -LogName 'Security' -MaxEvents 1 -ErrorAction Stop
            $readable = $true
        } catch { }
        if (-not $readable) {
            throw ("the Security log could not be read, so this run measured nothing. " +
                   "Treat it as void rather than as clean. Underlying error: $reason")
        }
        return ,[string[]]@()
    }

    return Select-StudioCompilerHits -Events @($events)
}

function Invoke-WithCompilerWatch {
    # Writes evidence even when the action fails. -Attempts repeats a run voided by a watcher error; void is never clean.
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][scriptblock]$Action,
        [Parameter(Mandatory = $true)][string]$EvidenceRoot,
        [ValidateRange(1, 5)][int]$Attempts = 1,
        [int]$Attempt = 1
    )

    New-Item -ItemType Directory -Force -Path $EvidenceRoot | Out-Null

    $beforeScan = Get-StudioTempArtifacts
    $before = New-Object 'System.Collections.Generic.HashSet[string]' (
        [string[]]$beforeScan.Files, [StringComparer]::OrdinalIgnoreCase)
    $since = (Get-Date).AddSeconds(-1)
    $prior = @(Get-StudioCompilerEvents -Since $since -Until (Get-Date))
    $watch = Start-StudioTempWatch

    $failure = $null
    $live = @()
    $watchFailedRoots = @()
    try {
        & $Action | Out-Host
    } catch {
        $failure = $_
    } finally {
        $drained = Stop-StudioTempWatch -Handle $watch
        $live = @($drained.Paths)
        $watchFailedRoots = @($drained.FailedRoots)
    }

    $until = Get-Date
    $compilers = @(
        Get-StudioCompilerEvents -Since $since -Until $until |
            Where-Object { $prior -notcontains $_ }
    )

    $afterScan = Get-StudioTempArtifacts
    $after = $afterScan.Files

    $unread = @($beforeScan.Unread + $afterScan.Unread | Sort-Object -Unique)
    $watchedRoots = New-Object 'System.Collections.Generic.HashSet[string]' (
        [string[]]@(
            $watch | ForEach-Object { $_.Root } | Where-Object {
                $watchFailedRoots -notcontains $_
            }
        ), [StringComparer]::OrdinalIgnoreCase)
    $uncovered = @()
    foreach ($dir in $unread) {
        $covered = @($watchedRoots | Where-Object { Test-StudioPathUnder -Path $dir -Directory $_ })
        if ($covered.Count -eq 0) { $uncovered += $dir }
    }

    $left = @(
        $after | Where-Object {
            $path = $_
            if ($before.Contains($path)) { return $false }
            foreach ($dir in $unread) {
                if (Test-StudioPathUnder -Path $path -Directory $dir) { return $false }
            }
            return $true
        }
    )
    $transient = @($live | Where-Object { $_ -match $script:ArtifactPattern })
    $union = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    $newArtifacts = @()
    foreach ($path in ($left + $transient)) {
        if ($union.Add($path)) { $newArtifacts += $path }
    }
    $newLibraries = @(Select-StudioCompilerLibraries -Artifacts ([string[]]$newArtifacts))

    $stem = Join-Path $EvidenceRoot $(if ($Attempt -gt 1) { "$Name-attempt$Attempt" } else { $Name })
    $compilers | Out-File -FilePath "$stem-compilers.txt" -Encoding utf8
    $newArtifacts | Out-File -FilePath "$stem-temp-artifacts.txt" -Encoding utf8
    $unread | Out-File -FilePath "$stem-unread-dirs.txt" -Encoding utf8
    $watchFailedRoots | Out-File -FilePath "$stem-watch-failures.txt" -Encoding utf8
    if ($failure) {
        $failure | Out-String | Out-File -FilePath "$stem-error.txt" -Encoding utf8
    }

    if ($failure) { throw $failure }

    $incomplete = @()
    if ($watchFailedRoots.Count -gt 0) {
        $incomplete += ("the file watcher on " + ($watchFailedRoots -join ', ') + " raised an " +
                        "error, so creations under it may have been dropped. A compile whose " +
                        "intermediates were deleted before the final sweep is visible only in " +
                        "those events")
    }
    if ($uncovered.Count -gt 0) {
        $incomplete += ("the temp sweep could not read " + ($uncovered -join ', ') + ", and no " +
                        "file watcher is attached to the root containing it, so the listing is " +
                        "the only evidence here and it is incomplete")
    }
    if ($incomplete.Count -gt 0 -and $compilers.Count -eq 0 -and $newLibraries.Count -eq 0) {
        $verdict = ($incomplete -join '; ') + ". This run cannot say whether a compiler ran."
        if ($uncovered.Count -eq 0 -and $Attempt -lt $Attempts) {
            Write-Host ("::warning::{0} (attempt {1} of {2}): {3} Measuring again." -f `
                $Name, $Attempt, $Attempts, $verdict)
            return Invoke-WithCompilerWatch -Name $Name `
                -Action $Action -EvidenceRoot $EvidenceRoot -Attempts $Attempts `
                -Attempt ($Attempt + 1)
        }
        throw $verdict
    }

    return @{
        Compilers     = $compilers
        TempLibraries = $newLibraries
        TempArtifacts = $newArtifacts
        UnreadDirs    = $unread
        WatchFailures = $watchFailedRoots
    }
}
