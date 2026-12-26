# SPDX-License-Identifier: AGPL-3.0-only
<#
.SYNOPSIS
Returns one function of a script as text, without running it.
#>
function Get-FunctionSource {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$Path,
        [Parameter(Mandatory)][string]$Name
    )

    if (-not (Test-Path -LiteralPath $Path)) { return $null }
    $text = Get-Content -Raw -LiteralPath $Path
    if ([string]::IsNullOrEmpty($text)) { return $null }

    $pattern = "(?im)^\s*function\s+$([regex]::Escape($Name))\b"
    $m = [regex]::Match($text, $pattern)
    if (-not $m.Success) { return $null }

    $braceStart = $text.IndexOf('{', $m.Index)
    if ($braceStart -lt 0) { return $null }

    $depth = 0
    $end = -1
    for ($i = $braceStart; $i -lt $text.Length; $i++) {
        $c = $text[$i]
        if ($c -eq '{') { $depth++ }
        elseif ($c -eq '}') {
            $depth--
            if ($depth -eq 0) { $end = $i; break }
        }
    }
    if ($end -lt 0) { return $null }

    return $text.Substring($m.Index, $end - $m.Index + 1)
}
