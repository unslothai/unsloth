# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

<#
.SYNOPSIS
Measures whether $Host.UI.SupportsVirtualTerminal can replace the installers' native console thunk.
.DESCRIPTION
Reports both answers and changes nothing. CI captures stdout, so only -Attached under conhost.exe measures a real console;
the result comes back through a file.
#>

[CmdletBinding()]
param(
    # Required because a console-attached run has no usable stdout.
    [Parameter(Mandatory = $true)][string]$OutFile,

    [switch]$Attached
)

$ErrorActionPreference = 'Continue'

$result = [ordered]@{
    label               = if ($Attached) { 'console (conhost)' } else { 'redirected (Actions step)' }
    hostName            = $Host.Name
    psVersion           = $PSVersionTable.PSVersion.ToString()
    psEdition           = $PSVersionTable.PSEdition
    osCaption           = $null
    osBuild             = $null
    architecture        = $env:PROCESSOR_ARCHITECTURE
    isOutputRedirected  = $null
    supportsVt          = $null
    supportsVtError     = $null
    nativeVt            = $null
    nativeVtError       = $null
    nativeConsoleMode   = $null
}

try {
    $os = Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction Stop
    $result.osCaption = [string]$os.Caption
    $result.osBuild = "$($os.Version).$($os.BuildNumber)"
} catch { $result.osCaption = "THREW: $($_.Exception.GetType().Name)" }

try { $result.isOutputRedirected = [Console]::IsOutputRedirected } catch { $result.isOutputRedirected = "THREW: $($_.Exception.GetType().Name)" }

try {
    $result.supportsVt = [bool]$Host.UI.SupportsVirtualTerminal
} catch {
    $result.supportsVtError = "$($_.Exception.GetType().Name): $($_.Exception.Message)"
}

try {
    if (-not ('ProbeVtNative' -as [type])) {
        $asmName = New-Object System.Reflection.AssemblyName 'ProbeVtNativeAsm'
        $asm = [System.Reflection.Emit.AssemblyBuilder]::DefineDynamicAssembly(
            $asmName, [System.Reflection.Emit.AssemblyBuilderAccess]::Run)
        $module = $asm.DefineDynamicModule('ProbeVtNativeMod')
        $typeBuilder = $module.DefineType('ProbeVtNative',
            'Public, Class, AutoClass, AnsiClass, BeforeFieldInit')

        $getStdHandle = $typeBuilder.DefinePInvokeMethod(
            'GetStdHandle', 'kernel32.dll', 'GetStdHandle',
            'Public, Static, PinvokeImpl',
            [System.Reflection.CallingConventions]::Standard,
            [IntPtr], @([int]),
            [System.Runtime.InteropServices.CallingConvention]::Winapi,
            [System.Runtime.InteropServices.CharSet]::Ansi)
        $getStdHandle.SetImplementationFlags(
            $getStdHandle.GetMethodImplementationFlags() -bor [System.Reflection.MethodImplAttributes]::PreserveSig)

        $getConsoleMode = $typeBuilder.DefinePInvokeMethod(
            'GetConsoleMode', 'kernel32.dll', 'GetConsoleMode',
            'Public, Static, PinvokeImpl',
            [System.Reflection.CallingConventions]::Standard,
            [bool], @([IntPtr], [uint32].MakeByRefType()),
            [System.Runtime.InteropServices.CallingConvention]::Winapi,
            [System.Runtime.InteropServices.CharSet]::Ansi)
        $getConsoleMode.DefineParameter(2, 'Out', 'lpMode') | Out-Null
        $getConsoleMode.SetImplementationFlags(
            $getConsoleMode.GetMethodImplementationFlags() -bor [System.Reflection.MethodImplAttributes]::PreserveSig)

        $setConsoleMode = $typeBuilder.DefinePInvokeMethod(
            'SetConsoleMode', 'kernel32.dll', 'SetConsoleMode',
            'Public, Static, PinvokeImpl',
            [System.Reflection.CallingConventions]::Standard,
            [bool], @([IntPtr], [uint32]),
            [System.Runtime.InteropServices.CallingConvention]::Winapi,
            [System.Runtime.InteropServices.CharSet]::Ansi)
        $setConsoleMode.SetImplementationFlags(
            $setConsoleMode.GetMethodImplementationFlags() -bor [System.Reflection.MethodImplAttributes]::PreserveSig)

        $null = $typeBuilder.CreateType()
    }

    $handle = [ProbeVtNative]::GetStdHandle(-11)
    [uint32]$mode = 0
    if (-not [ProbeVtNative]::GetConsoleMode($handle, [ref]$mode)) {
        $result.nativeVt = $false
        $result.nativeVtError = 'GetConsoleMode returned false (not a console handle)'
    } else {
        $result.nativeConsoleMode = ('0x{0:X}' -f $mode)
        $result.nativeVt = [bool][ProbeVtNative]::SetConsoleMode($handle, ($mode -bor 0x0004))
    }
} catch {
    $result.nativeVtError = "$($_.Exception.GetType().Name): $($_.Exception.Message)"
}

$parent = Split-Path -Parent $OutFile
if ($parent -and -not (Test-Path -LiteralPath $parent)) {
    New-Item -ItemType Directory -Path $parent -Force | Out-Null
}
$result | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $OutFile -Encoding UTF8
