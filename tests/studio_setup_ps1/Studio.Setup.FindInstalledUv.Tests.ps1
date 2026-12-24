<#
    Find-InstalledUv, executed rather than read; the shell suite only greps setup.ps1.

    On Windows a non-PE .exe is never launched: CreateProcess would raise the modal
    "Unsupported 16-Bit Application" dialog, so Start-Process is shadowed for those.
#>

BeforeAll {
    . (Join-Path $PSScriptRoot 'Get-FunctionSource.ps1')
    $setup = Join-Path $PSScriptRoot '../../studio/setup.ps1'
    foreach ($fn in @('Get-UvInstallDir', 'Get-SetupUvExecutableVerdict', 'Get-InstalledUvVerdict',
                      'Test-SetupUvVersionAtLeast', 'Test-SetupUvAtCap', 'Set-SetupUvTooNew', 'Find-InstalledUv')) {
        $src = Get-FunctionSource -Path $setup -Name $fn
        if (-not $src) { throw "could not extract $fn from setup.ps1" }
        . ([scriptblock]::Create($src))
    }
    # Read from setup.ps1 so a change to the number cannot leave these cases stale.
    $script:SetupUvMinVersionSource = (Select-String -Path $setup -Pattern '^\$SetupUvMinVersion = "([^"]+)"' |
        Select-Object -First 1).Matches[0].Groups[1].Value
    if (-not $script:SetupUvMinVersionSource) { throw "could not read `$SetupUvMinVersion from setup.ps1" }
    $SetupUvMinVersion = $script:SetupUvMinVersionSource
    $SetupUvCapVersion = (Select-String -Path $setup -Pattern '^\$SetupUvCapVersion = "([^"]+)"' |
        Select-Object -First 1).Matches[0].Groups[1].Value
    if ($SetupUvCapVersion -ne '0.14.0') { throw "could not read `$SetupUvCapVersion from setup.ps1" }
    function substep { param([string]$Message, [string]$Color = 'DarkGray') }

    $script:UvCandidateVars = @(
        'UV_INSTALL_DIR', 'UV_UNMANAGED_INSTALL', 'XDG_BIN_HOME', 'XDG_DATA_HOME', 'LOCALAPPDATA'
    )

    function New-Sandbox {
        $dir = Join-Path ([System.IO.Path]::GetTempPath()) ('finduv_' + [guid]::NewGuid().ToString('N').Substring(0, 10))
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
        New-Item -ItemType Directory -Force -Path (Join-Path $dir 'home') | Out-Null
        foreach ($v in $script:UvCandidateVars) { Remove-Item -Path ("env:" + $v) -ErrorAction SilentlyContinue }
        $env:USERPROFILE = Join-Path $dir 'home'
        if (-not $IsWindows) { $env:HOME = Join-Path $dir 'home' }
        return $dir
    }

    function Copy-RunnableExe {
        # Must launch alone; pwsh.exe needs its runtime files, curl.exe and tar.exe do not.
        param([Parameter(Mandatory)][string]$Destination)
        foreach ($src in $script:RunnableExeCandidates) {
            if (-not (Test-Path -LiteralPath $src -PathType Leaf)) { continue }
            try { Copy-Item -LiteralPath $src -Destination $Destination -Force -ErrorAction Stop } catch { continue }
            if (Test-ExeAnswers -Path $Destination) { return $src }
        }
        throw ("no stand-in executable on this host answers --version with exit 0; tried: " +
               ($script:RunnableExeCandidates -join ', '))
    }

    function Test-ExeAnswers {
        param([Parameter(Mandatory)][string]$Path)
        $out = [System.IO.Path]::GetTempFileName()
        $err = [System.IO.Path]::GetTempFileName()
        try {
            $p = Start-Process -FilePath $Path -ArgumentList "--version" -NoNewWindow -PassThru `
                -RedirectStandardOutput $out -RedirectStandardError $err -ErrorAction Stop
            if (-not $p.WaitForExit(15000)) { try { $p.Kill() } catch {}; return $false }
            $p.WaitForExit()
            return ($p.ExitCode -eq 0)
        } catch {
            return $false
        } finally {
            Remove-Item -LiteralPath $out, $err -Force -ErrorAction SilentlyContinue
        }
    }

    $sys = if ($env:SystemRoot) { Join-Path $env:SystemRoot 'System32' } else { '' }
    $script:RunnableExeCandidates = if ($IsWindows) {
        @((Join-Path $sys 'curl.exe'), (Join-Path $sys 'tar.exe'))
    } else {
        @()
    }

    function Test-IsPeImage {
        param([string]$Path)
        try {
            $head = [byte[]]::new(2)
            $stream = [System.IO.File]::OpenRead($Path)
            try { $read = $stream.Read($head, 0, 2) } finally { $stream.Dispose() }
            return ($read -eq 2 -and $head[0] -eq 0x4D -and $head[1] -eq 0x5A)
        } catch {
            return $false
        }
    }

    # A plain function, not a Pester Mock: an unmatched Mock filter behaves differently in
    # Pester 5 and 6. Non-PE files throw as a refused launch does.
    $script:RefusedLaunches = [System.Collections.Generic.List[string]]::new()
    function Start-ProcessUnlessNonPe {
        [CmdletBinding()]
        param(
            [Parameter(Mandatory, Position = 0)][Alias('Path')][string]$FilePath,
            [string[]]$ArgumentList,
            [switch]$NoNewWindow,
            [switch]$PassThru,
            [string]$RedirectStandardOutput,
            [string]$RedirectStandardError
        )
        if (-not (Test-IsPeImage -Path $FilePath)) {
            $script:RefusedLaunches.Add($FilePath)
            throw [System.ComponentModel.Win32Exception]::new(193)
        }
        Microsoft.PowerShell.Management\Start-Process @PSBoundParameters
    }

    function New-FakeUv {
        # ok: runs and exits 0. broken: exists, cannot launch. folder: a directory named uv.exe.
        # old: runs, answers below the floor (POSIX only, where the stand-in is a script).
        param([Parameter(Mandatory)][string]$Dir, [string]$Kind = 'ok')
        New-Item -ItemType Directory -Force -Path $Dir | Out-Null
        $exe = Join-Path $Dir 'uv.exe'
        if ($Kind -eq 'folder') {
            New-Item -ItemType Directory -Force -Path $exe | Out-Null
            return $exe
        }
        if ($Kind -eq 'broken') {
            Set-Content -LiteralPath $exe -Value 'this is not an executable'
            return $exe
        }
        if ($IsWindows) {
            if ($Kind -ne 'ok') { throw "the Windows stand-in cannot choose what it prints" }
            Copy-RunnableExe -Destination $exe | Out-Null
        } else {
            $version = switch ($Kind) { 'old' { '0.12.1' } 'new' { '0.14.0' } 'newpre' { '0.14.0-rc.1' } default { '0.13.5' } }
            Set-Content -LiteralPath $exe -Value "#!/bin/sh`nprintf 'uv $version\n'`nexit 0`n"
            & chmod +x $exe
        }
        return $exe
    }
}

Describe "the fixtures themselves" {
    BeforeAll {
        if ($IsWindows) { Set-Item function:Start-Process ${function:Start-ProcessUnlessNonPe} }
    }

    It "has a stand-in that really runs, so a finder miss cannot be blamed on the fixture" {
        $dir = Join-Path ([System.IO.Path]::GetTempPath()) ('fixtureprobe_' + [guid]::NewGuid().ToString('N').Substring(0, 8))
        try {
            $exe = New-FakeUv -Dir $dir
            Test-ExeAnswers -Path $exe | Should -BeTrue
        } finally {
            Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    It "has a broken stand-in that really cannot run" {
        $dir = Join-Path ([System.IO.Path]::GetTempPath()) ('fixtureprobe_' + [guid]::NewGuid().ToString('N').Substring(0, 8))
        try {
            $exe = New-FakeUv -Dir $dir -Kind broken
            Test-IsPeImage -Path $exe | Should -BeFalse
            Test-ExeAnswers -Path $exe | Should -BeFalse
        } finally {
            Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

Describe "Find-InstalledUv" {
    BeforeAll {
        # The Windows stand-in is not uv, so its --version cannot clear the floor; it is stubbed here.
        if ($IsWindows) {
            function Test-SetupUvVersionAtLeast { param([string]$VersionLine, [string]$Minimum) return $true }
        }
        if ($IsWindows) { Set-Item function:Start-Process ${function:Start-ProcessUnlessNonPe} }
    }
    BeforeEach { $script:Sandbox = New-Sandbox }
    AfterEach {
        foreach ($v in $script:UvCandidateVars) { Remove-Item -Path ("env:" + $v) -ErrorAction SilentlyContinue }
        if ($script:Sandbox) { Remove-Item -LiteralPath $script:Sandbox -Recurse -Force -ErrorAction SilentlyContinue }
        $script:SetupUvPrivateDir = $null
        $script:SetupUvTooNew = $null
    }

    It "passes over a uv at the cap and points the pinned install at Studio's own dir" -Skip:$IsWindows {
        $StudioHome = Join-Path $script:Sandbox 'studio home'
        $mine = Join-Path $script:Sandbox 'my uv'
        $env:UV_INSTALL_DIR = $mine
        New-FakeUv -Dir $mine -Kind new | Out-Null
        Find-InstalledUv | Should -BeNullOrEmpty
        $script:SetupUvTooNew | Should -Be ([System.IO.Path]::Combine($mine, 'uv.exe'))
        (Get-UvInstallDir) | Should -Be (Join-Path $StudioHome 'uv')
        $env:UV_UNMANAGED_INSTALL | Should -Be (Join-Path $StudioHome 'uv')
    }

    It "treats a prerelease of the cap as the cap" -Skip:$IsWindows {
        $StudioHome = Join-Path $script:Sandbox 'studio home'
        $mine = Join-Path $script:Sandbox 'my uv'
        $env:UV_INSTALL_DIR = $mine
        New-FakeUv -Dir $mine -Kind newpre | Out-Null
        Find-InstalledUv | Should -BeNullOrEmpty
    }

    It "reuses Studio's own pinned uv behind a too-new one" -Skip:$IsWindows {
        $StudioHome = Join-Path $script:Sandbox 'studio home'
        $mine = Join-Path $script:Sandbox 'my uv'
        $env:UV_INSTALL_DIR = $mine
        New-FakeUv -Dir $mine -Kind new | Out-Null
        Set-SetupUvTooNew -Path (Join-Path $mine 'uv.exe')
        New-FakeUv -Dir (Join-Path $StudioHome 'uv') | Out-Null
        Find-InstalledUv | Should -Be (Join-Path $StudioHome 'uv')
    }

    It "reuses Studio's own pinned uv behind a too-new one found off PATH" -Skip:$IsWindows {
        $StudioHome = Join-Path $script:Sandbox 'studio home'
        $mine = Join-Path $script:Sandbox 'my uv'
        $env:UV_INSTALL_DIR = $mine
        New-FakeUv -Dir $mine -Kind new | Out-Null
        New-FakeUv -Dir (Join-Path $StudioHome 'uv') | Out-Null
        Find-InstalledUv | Should -Be (Join-Path $StudioHome 'uv')
        $script:SetupUvTooNew | Should -Be ([System.IO.Path]::Combine($mine, 'uv.exe'))
    }

    It "keeps the cap version parse strict" {
        Test-SetupUvAtCap -VersionLine 'uv 0.14.0 (abc 2026-12-17)' | Should -BeTrue
        Test-SetupUvAtCap -VersionLine 'uv 0.14.0-rc.1' | Should -BeTrue
        Test-SetupUvAtCap -VersionLine 'uv 1.0.0' | Should -BeTrue
        Test-SetupUvAtCap -VersionLine 'uv 0.13.17 (abc 2026-11-01)' | Should -BeFalse
        Test-SetupUvAtCap -VersionLine 'curl 8.9.1' | Should -BeFalse
        Test-SetupUvAtCap -VersionLine '' | Should -BeFalse
    }

    It "is a miss when no destination holds a uv, and names what it looked at" {
        Find-InstalledUv | Should -BeNullOrEmpty
        $script:InstalledUvLooked | Should -Not -BeNullOrEmpty
        $script:InstalledUvProbeMiss | Should -BeNullOrEmpty
    }

    It "reuses a uv that runs, at the destination the installer writes to" {
        $dest = Join-Path $script:Sandbox 'custom dir'
        $env:UV_INSTALL_DIR = $dest
        New-FakeUv -Dir $dest | Out-Null
        (Get-UvInstallDir) | Should -Be $dest
        Find-InstalledUv | Should -Be $dest
    }

    It "skips a uv that cannot run and keeps looking" {
        $broken = Join-Path $script:Sandbox 'broken dir'
        $env:UV_INSTALL_DIR = $broken
        New-FakeUv -Dir $broken -Kind broken | Out-Null
        $good = Join-Path $env:USERPROFILE '.local/bin'
        New-FakeUv -Dir $good | Out-Null
        Find-InstalledUv | Should -Be ([System.IO.Path]::Combine($env:USERPROFILE, '.local', 'bin'))
        $script:InstalledUvProbeMiss | Should -Not -BeNullOrEmpty
        if ($IsWindows) {
            @($script:RefusedLaunches | Where-Object { $_ -like "*broken dir*" }).Count |
                Should -BeGreaterThan 0
        }
    }

    It "does not reuse a directory that happens to be named uv.exe" {
        $dest = Join-Path $script:Sandbox 'folder dir'
        $env:UV_INSTALL_DIR = $dest
        New-FakeUv -Dir $dest -Kind folder | Out-Null
        Find-InstalledUv | Should -BeNullOrEmpty
    }

    It "finds the uv install.ps1 put in winget's alias directory" {
        # winget's alias dir reaches PATH only via the registry, so earlier processes never saw it.
        $local = Join-Path $script:Sandbox 'localappdata'
        $env:LOCALAPPDATA = $local
        $links = [System.IO.Path]::Combine($local, 'Microsoft', 'WinGet', 'Links')
        New-FakeUv -Dir $links | Out-Null
        Find-InstalledUv | Should -Be $links
    }

    It "searches the installer's destination before any other tier" {
        $dest = Join-Path $script:Sandbox 'install dest'
        $env:UV_INSTALL_DIR = $dest
        Find-InstalledUv | Out-Null
        $script:InstalledUvLooked[0] | Should -Be ([System.IO.Path]::Combine($dest, 'uv.exe'))
    }

    It "looks at one directory once, however many variables point at it" {
        $dest = Join-Path $script:Sandbox 'shared dest'
        $env:UV_INSTALL_DIR = $dest
        $env:UV_UNMANAGED_INSTALL = $dest
        $env:XDG_BIN_HOME = $dest
        Find-InstalledUv | Out-Null
        @($script:InstalledUvLooked | Where-Object { $_ -like (Join-Path $dest '*') }).Count |
            Should -Be 1
    }

    It "honours the documented priority order" {
        $first = Join-Path $script:Sandbox 'tier one'
        $second = Join-Path $script:Sandbox 'tier two'
        $env:UV_INSTALL_DIR = $first
        $env:UV_UNMANAGED_INSTALL = $second
        New-FakeUv -Dir $first | Out-Null
        New-FakeUv -Dir $second | Out-Null
        Find-InstalledUv | Should -Be $first
    }

    It "refuses a uv that runs but does not clear the floor, and says which one" {
        function Test-SetupUvVersionAtLeast { param([string]$VersionLine, [string]$Minimum) return $false }
        $dest = Join-Path $script:Sandbox 'old uv'
        $env:UV_INSTALL_DIR = $dest
        $exe = New-FakeUv -Dir $dest
        Find-InstalledUv | Should -BeNullOrEmpty
        $script:InstalledUvTooOld | Should -Be $exe
        $script:InstalledUvProbeMiss | Should -BeNullOrEmpty
    }

    It "reuses a uv whose version clears the floor" -Skip:$IsWindows {
        $dest = Join-Path $script:Sandbox 'new uv'
        $env:UV_INSTALL_DIR = $dest
        New-FakeUv -Dir $dest | Out-Null
        Find-InstalledUv | Should -Be $dest
        $script:InstalledUvTooOld | Should -BeNullOrEmpty
    }

    It "does not reuse a real uv older than the floor" -Skip:$IsWindows {
        $dest = Join-Path $script:Sandbox 'ancient uv'
        $env:UV_INSTALL_DIR = $dest
        $exe = New-FakeUv -Dir $dest -Kind old
        Find-InstalledUv | Should -BeNullOrEmpty
        $script:InstalledUvTooOld | Should -Be $exe
    }
}

Describe "the uv version floor" {
    # install.ps1 refuses a uv below the same floor outright.
    It "reads <line> as clearing <floor>: <expected>" -ForEach @(
        @{ line = 'uv 0.12.1 (0123456 2026-01-01)'; floor = '0.9.3'; expected = $true }
        @{ line = 'uv 0.9.3';                       floor = '0.9.3'; expected = $true }
        @{ line = 'uv 1.0.0';                       floor = '0.9.3'; expected = $true }
        @{ line = 'uv 0.9.2';                       floor = '0.9.3'; expected = $false }
        @{ line = 'uv 0.4.0';                       floor = '0.9.3'; expected = $false }
        @{ line = 'curl 8.9.1 (x86_64-pc-linux-gnu)'; floor = '0.9.3'; expected = $false }
        # A prerelease of the floor is below it; install.sh's _uv_version_ok agrees.
        @{ line = 'uv 0.9.3-rc.1';                  floor = '0.9.3'; expected = $false }
        @{ line = 'uv 0.9.3+build5';                floor = '0.9.3'; expected = $false }
        @{ line = 'uv 0.9.4-rc1';                   floor = '0.9.3'; expected = $true }
        @{ line = 'uv 1.0.0-beta';                  floor = '0.9.3'; expected = $true }
        # install.ps1's floor is lower than install.sh's: the POSIX reason does not apply here.
        @{ line = 'uv 0.8.16';                      floor = '0.8.16'; expected = $true }
        @{ line = 'uv 0.9.2';                       floor = '0.8.16'; expected = $true }
        @{ line = 'uv 0.8.15';                      floor = '0.8.16'; expected = $false }
        @{ line = 'uv 0.8.16-rc1';                  floor = '0.8.16'; expected = $false }
        @{ line = 'not a version at all';           floor = '0.9.3'; expected = $false }
        @{ line = '';                               floor = '0.9.3'; expected = $false }
    ) {
        (Test-SetupUvVersionAtLeast -VersionLine $line -Minimum $floor) | Should -Be $expected
    }

    It "compares numerically, not as text" {
        # 0.12.1 sorts below 0.9.3 as a string; that is the comparison this must not be.
        Test-SetupUvVersionAtLeast -VersionLine 'uv 0.12.1' -Minimum '0.9.3' | Should -BeTrue
    }

    It "reads the floor setup.ps1 actually ships" {
        $script:SetupUvMinVersionSource | Should -Not -BeNullOrEmpty
        Test-SetupUvVersionAtLeast -VersionLine 'uv 0.13.5' -Minimum $script:SetupUvMinVersionSource |
            Should -BeTrue
        Test-SetupUvVersionAtLeast -VersionLine 'uv 0.12.1' -Minimum $script:SetupUvMinVersionSource |
            Should -BeFalse
    }
}
