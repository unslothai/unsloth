# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

# Ends every process that runs from ~/.unsloth, then fails if one is left or a port still listens.
param(
    [Parameter(Mandatory = $true)][string]$Phase,
    [Parameter(Mandatory = $true)][int[]]$Ports
)

# Never `bash -c kill $STUDIO_PID` here: that has killed the very shell it ran in (exit 143).
$root = (Join-Path $env:USERPROFILE '.unsloth').TrimEnd('\', '/')
function Get-UnslothProcess {
    Get-Process -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -and ($_.Path -ieq $root -or $_.Path -ilike "$root\*") }
}
Get-UnslothProcess | ForEach-Object {
    Write-Host "stopping $($_.ProcessName) (pid $($_.Id)): $($_.Path)"
    Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 2
$left = @(Get-UnslothProcess)
if ($left.Count) {
    $left | Format-Table Id, ProcessName, Path | Out-String | Write-Host
    throw "processes from ~/.unsloth still running after the $Phase phase"
}
# A studio running from an interpreter outside ~/.unsloth escapes the path scan above.
$listen = @(Get-NetTCPConnection -LocalPort $Ports -State Listen -ErrorAction SilentlyContinue)
if ($listen.Count) {
    $listen | Format-Table LocalAddress, LocalPort, OwningProcess | Out-String | Write-Host
    throw "a port of the $Phase phase is still listening: $(($listen.LocalPort | Sort-Object -Unique) -join ', ')"
}
Write-Host "nothing left running after the $Phase phase"
