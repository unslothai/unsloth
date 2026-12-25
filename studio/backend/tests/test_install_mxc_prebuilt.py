# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import stat
import tarfile
from types import SimpleNamespace
import urllib.error

import pytest

_STUDIO = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "install_mxc_prebuilt_under_test", _STUDIO / "install_mxc_prebuilt.py"
)
installer = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(installer)


_HARDLINK = -1


@pytest.fixture(autouse = True)
def _legacy_pin(monkeypatch):
    # Host preparation exists only in the 1.0.1 pin (the AppContainer + DACL tier).
    monkeypatch.setenv(installer.mxc_runtime.PIN_ENV, installer.mxc_runtime.LEGACY_PIN.version)


def _archive(entries: list[tuple[str, bytes, int | None]]) -> bytes:
    output = io.BytesIO()
    with tarfile.open(fileobj = output, mode = "w:gz") as bundle:
        for name, payload, mode in entries:
            info = tarfile.TarInfo(name)
            if mode == _HARDLINK or (mode is not None and stat.S_ISLNK(mode)):
                info.type = tarfile.LNKTYPE if mode == _HARDLINK else tarfile.SYMTYPE
                info.linkname = payload.decode()
                bundle.addfile(info)
                continue
            info.size = len(payload)
            info.mode = 0o644
            bundle.addfile(info, io.BytesIO(payload))
    return output.getvalue()


_HOST_PREP = b"official-host-prep"
_LEGACY = installer.mxc_runtime.LEGACY_PIN
_REAL_SELECTION = installer.mxc_runtime.selection
_EXEC_MEMBER = _LEGACY.artifacts[("x86_64", "exec")][0]
_PREP_MEMBER = _LEGACY.artifacts[("x86_64", "prep")][0]
_ARM64_EXEC_MEMBER = _LEGACY.artifacts[("arm64", "exec")][0]
_ARM64_PREP_MEMBER = _LEGACY.artifacts[("arm64", "prep")][0]


def _digest(payload: bytes) -> tuple[int, str]:
    return len(payload), hashlib.sha256(payload).hexdigest()


def _pin(
    archive: bytes,
    payloads: dict,
    *,
    version = "9.9.9",
):
    """A pin shaped like LEGACY_PIN whose approved bytes are this test's payloads."""
    artifacts = {}
    for (architecture, kind), payload in payloads.items():
        member = _LEGACY.artifacts[(architecture, kind)][0]
        artifacts[(architecture, kind)] = (member, *_digest(payload))
    return installer.mxc_runtime.MxcPin(
        version = version,
        revision = "0" * 40,
        archive_size = len(archive),
        archive_sha256 = hashlib.sha256(archive).hexdigest(),
        artifacts = artifacts,
    )


def _serve(
    monkeypatch,
    archive,
    payloads = None,
):
    payloads = payloads or {("x86_64", "exec"): b"official-wxc", ("x86_64", "prep"): _HOST_PREP}
    pin = _pin(archive, payloads)
    monkeypatch.setattr(installer.mxc_runtime, "selected_pin", lambda: pin)
    monkeypatch.setattr(installer.mxc_runtime, "target_pin", lambda: pin)
    monkeypatch.setattr(
        installer, "_download", lambda destination, *_: destination.write_bytes(archive)
    )
    return pin


@pytest.fixture
def official_release(tmp_path, monkeypatch):
    payload = b"official-wxc"
    archive = _archive(
        [
            ("README.txt", b"Microsoft MXC release", None),
            (_EXEC_MEMBER, payload, stat.S_IFREG | 0o644),
            (_PREP_MEMBER, _HOST_PREP, stat.S_IFREG | 0o644),
            ("package/bin/arm64/wxc-host-prep.exe", b"arm64", stat.S_IFREG | 0o644),
        ]
    )
    monkeypatch.delenv(installer.mxc_runtime.PIN_ENV, raising = False)
    monkeypatch.setattr(installer.sys, "platform", "win32")
    monkeypatch.setattr(installer.mxc_runtime.sys, "platform", "win32")
    monkeypatch.setattr(installer.mxc_runtime, "_expected_architecture", lambda: "x86_64")
    # A supported build whatever the test host runs (Windows Server 2022 CI is build 20348).
    monkeypatch.setattr(
        installer.mxc_runtime.sys,
        "getwindowsversion",
        lambda: SimpleNamespace(build = installer.mxc_runtime.MIN_WINDOWS_BUILD, product_type = 1),
        raising = False,
    )
    _serve(monkeypatch, archive)
    return payload, archive


def test_installs_only_the_official_wxc_member(tmp_path, official_release):
    payload, _archive_bytes = official_release
    install_dir = tmp_path / "installed" / "windows-x86_64"
    assert installer.install_mxc_release(install_dir) is True
    assert sorted(path.name for path in install_dir.iterdir()) == [
        "wxc-exec.exe",
        "wxc-host-prep.exe",
    ]
    assert (install_dir / "wxc-exec.exe").read_bytes() == payload
    assert (install_dir / "wxc-host-prep.exe").read_bytes() == _HOST_PREP
    assert installer.mxc_runtime.selected_host_prep(package_root = install_dir).path.name == (
        "wxc-host-prep.exe"
    )
    assert installer.mxc_runtime.selected_runtime(package_root = install_dir).path.name == (
        "wxc-exec.exe"
    )


@pytest.mark.parametrize("valid", [True, False])
@pytest.mark.parametrize("architecture", ["x86_64", "arm64"])
def test_installs_a_dll_only_when_its_bytes_are_approved(
    tmp_path, monkeypatch, official_release, valid, architecture
):
    payload = b"approved-test-dll"
    monkeypatch.setattr(installer.mxc_runtime, "_expected_architecture", lambda: architecture)
    folder = "x64" if architecture == "x86_64" else "arm64"
    member = f"package/bin/{folder}/mxc_ffi.dll"
    exec_member = _LEGACY.artifacts[(architecture, "exec")][0]
    prep_member = _LEGACY.artifacts[(architecture, "prep")][0]
    archive = _archive(
        [
            (exec_member, b"official-wxc", None),
            (prep_member, _HOST_PREP, None),
            (member, payload if valid else b"x" * len(payload), None),
        ]
    )
    pin = _serve(
        monkeypatch,
        archive,
        {(architecture, "exec"): b"official-wxc", (architecture, "prep"): _HOST_PREP},
    )
    pin.artifacts[(architecture, "ffi")] = (member, *_digest(payload))
    root = tmp_path / "installed"
    if valid:
        assert installer.install_mxc_release(root)
        assert (root / "mxc_ffi.dll").read_bytes() == payload
    else:
        with pytest.raises(
            installer.mxc_runtime.MxcRuntimeUnavailable, match = "digest is not approved"
        ):
            installer.install_mxc_release(root)
        assert not root.exists()


def test_a_pin_without_host_prep_installs_only_wxc_exec(tmp_path, monkeypatch, official_release):
    payload = b"official-wxc-native-only"
    archive = _archive(
        [
            (_EXEC_MEMBER, payload, stat.S_IFREG | 0o644),
            (_PREP_MEMBER, _HOST_PREP, stat.S_IFREG | 0o644),
        ]
    )
    _serve(monkeypatch, archive, {("x86_64", "exec"): payload})
    install_dir = tmp_path / "installed" / "windows-x86_64"
    assert installer.install_mxc_release(install_dir) is True
    assert sorted(path.name for path in install_dir.iterdir()) == ["wxc-exec.exe"]
    assert installer.install_mxc_release(install_dir) is False


def test_arm64_pc_installs_the_arm64_members(tmp_path, monkeypatch):
    x64, arm64, arm64_prep = b"official-wxc", b"official-wxc-arm64", b"official-host-prep-arm64"
    archive = _archive(
        [
            (_EXEC_MEMBER, x64, stat.S_IFREG | 0o644),
            (_PREP_MEMBER, _HOST_PREP, stat.S_IFREG | 0o644),
            (_ARM64_EXEC_MEMBER, arm64, stat.S_IFREG | 0o644),
            (_ARM64_PREP_MEMBER, arm64_prep, stat.S_IFREG | 0o644),
        ]
    )
    monkeypatch.delenv(installer.mxc_runtime.PIN_ENV, raising = False)
    monkeypatch.setattr(installer.sys, "platform", "win32")
    monkeypatch.setattr(installer.mxc_runtime.sys, "platform", "win32")
    monkeypatch.setattr(installer.mxc_runtime, "_expected_architecture", lambda: "arm64")
    _serve(
        monkeypatch,
        archive,
        {
            ("x86_64", "exec"): x64,
            ("x86_64", "prep"): _HOST_PREP,
            ("arm64", "exec"): arm64,
            ("arm64", "prep"): arm64_prep,
        },
    )
    install_dir = tmp_path / "installed" / "windows-arm64"
    assert installer.install_mxc_release(install_dir) is True
    assert (install_dir / "wxc-exec.exe").read_bytes() == arm64
    assert (install_dir / "wxc-host-prep.exe").read_bytes() == arm64_prep
    assert installer.mxc_runtime.selected_runtime(package_root = install_dir).architecture == "arm64"
    assert installer.install_mxc_release(install_dir) is False


def test_matching_install_is_reused_without_download(tmp_path, monkeypatch, official_release):
    install_dir = tmp_path / "installed" / "windows-x86_64"
    assert installer.install_mxc_release(install_dir) is True
    monkeypatch.setattr(
        installer,
        "_download",
        lambda _destination, *_: pytest.fail("verified installation was downloaded again"),
    )
    assert installer.install_mxc_release(install_dir) is False


def test_corrupt_wxc_is_replaced_safely(tmp_path, official_release):
    install_dir = tmp_path / "installed" / "windows-x86_64"
    install_dir.mkdir(parents = True)
    (install_dir / "wxc-exec.exe").write_bytes(b"corrupt")
    assert installer.install_mxc_release(install_dir) is True
    installer.mxc_runtime.selected_runtime(package_root = install_dir)


def test_install_without_host_prep_is_refreshed(tmp_path, official_release):
    payload, _archive_bytes = official_release
    install_dir = tmp_path / "installed" / "windows-x86_64"
    install_dir.mkdir(parents = True)
    (install_dir / "wxc-exec.exe").write_bytes(payload)
    assert installer.install_mxc_release(install_dir) is True
    installer.mxc_runtime.selected_host_prep(package_root = install_dir)


def test_archive_checksum_mismatch_never_becomes_active(tmp_path, monkeypatch, official_release):
    install_dir = tmp_path / "installed" / "windows-x86_64"
    pin = installer.mxc_runtime.selected_pin()
    bad = installer.mxc_runtime.MxcPin(
        version = pin.version,
        revision = pin.revision,
        archive_size = pin.archive_size,
        archive_sha256 = "0" * 64,
        artifacts = pin.artifacts,
    )
    monkeypatch.setattr(installer.mxc_runtime, "selected_pin", lambda: bad)
    monkeypatch.setattr(installer.mxc_runtime, "target_pin", lambda: bad)
    with pytest.raises(installer.MxcInstallError, match = "checksum mismatch"):
        installer.install_mxc_release(install_dir)
    assert not install_dir.exists()


@pytest.mark.parametrize(
    "entries",
    [
        [("other.exe", b"official-wxc", None)],
        [
            (_EXEC_MEMBER, b"official-wxc", None),
            (_EXEC_MEMBER, b"official-wxc", None),
        ],
        [("../package/bin/x64/wxc-exec.exe", b"official-wxc", None)],
        [(_EXEC_MEMBER, b"target", stat.S_IFLNK | 0o777)],
        [(_EXEC_MEMBER, b"package/other.exe", _HARDLINK)],
        [(_EXEC_MEMBER, b"official-wxc", None)],
        [
            (_EXEC_MEMBER, b"official-wxc", None),
            (_PREP_MEMBER, b"resized-host-prep", None),
        ],
        [
            (_EXEC_MEMBER, b"official-wxc", None),
            (_PREP_MEMBER, _HOST_PREP, None),
            (_PREP_MEMBER.upper(), _HOST_PREP, None),
        ],
    ],
    ids = [
        "missing",
        "duplicate",
        "traversal",
        "symlink",
        "hardlink",
        "host_prep_missing",
        "host_prep_size",
        "host_prep_duplicate",
    ],
)
def test_unsafe_archive_shapes_are_rejected(tmp_path, monkeypatch, official_release, entries):
    _serve(monkeypatch, _archive(entries))
    with pytest.raises(installer.MxcInstallError):
        installer.install_mxc_release(tmp_path / "installed" / "windows-x86_64")


def test_windows_setup_always_checks_mxc_without_optional_os_environment_variable():
    setup = (_STUDIO / "setup.ps1").read_text(encoding = "utf-8")
    start = setup.index("# Windows MXC Preview is an optional, pinned prebuilt")
    end = setup.index("# -- Pre-install transformers", start)
    mxc_setup = setup[start:end]

    assert "$env:OS" not in mxc_setup
    assert (
        "[System.Environment]::OSVersion.Platform -eq [System.PlatformID]::Win32NT"
    ) in mxc_setup
    assert setup.index("# Windows MXC Preview is an optional, pinned prebuilt") > setup.index(
        'step "python" "dependencies up to date"'
    )


def test_non_windows_host_never_downloads(tmp_path, monkeypatch):
    monkeypatch.setattr(installer.sys, "platform", "linux")
    monkeypatch.setattr(
        installer,
        "_download",
        lambda _destination, *_: pytest.fail("non-Windows installer attempted a download"),
    )
    with pytest.raises(installer.MxcInstallError, match = "Windows-only"):
        installer.install_mxc_release(tmp_path / "installed")


@pytest.fixture
def prepared_install(tmp_path, monkeypatch, official_release):
    install_dir = tmp_path / "installed" / "windows-x86_64"
    installer.install_mxc_release(install_dir)
    ran: list[tuple[str, str]] = []

    def record(executable, step):
        ran.append((str(executable), step))
        return 0

    monkeypatch.setattr(installer, "_run_host_prep", record)
    # These exercise the step runner itself: the opt-back-in to the UAC prompt lets it run unelevated.
    monkeypatch.setenv(installer.mxc_runtime.HOST_PREP_UAC_ENV, "1")
    return install_dir, ran


@pytest.mark.parametrize("elevated", [False, True])
def test_prepare_host_never_opens_a_uac_prompt_by_default(monkeypatch, prepared_install, elevated):
    install_dir, ran = prepared_install
    monkeypatch.delenv(installer.mxc_runtime.HOST_PREP_UAC_ENV, raising = False)
    monkeypatch.setattr(installer, "_is_elevated", lambda: elevated)
    monkeypatch.setattr(
        installer.mxc_runtime, "probe_host_prep_steps", lambda **_kwargs: ("prepare-null-device",)
    )
    monkeypatch.setattr(
        installer, "_run_elevated", lambda *_a, **_k: pytest.fail("a UAC prompt was opened")
    )
    if elevated:
        # Already an administrator: nothing prompts, so the step runs.
        assert installer.prepare_host(install_dir) == ("prepare-null-device",)
        assert [step for _exe, step in ran] == ["prepare-null-device"]
    else:
        with pytest.raises(installer.MxcInstallError, match = "administrator PowerShell") as caught:
            installer.prepare_host(install_dir)
        assert "--prepare-host" in str(caught.value)
        assert ran == []


@pytest.mark.parametrize(
    ("reported", "expected"),
    [
        (("prepare-null-device",), ["prepare-null-device"]),
        (None, ["prepare-system-drive", "prepare-null-device"]),
        ((), []),
    ],
    ids = ["only_missing", "unknown_runs_both", "prepared"],
)
def test_prepare_host_runs_only_the_steps_mxc_reports_missing(
    monkeypatch, prepared_install, reported, expected
):
    install_dir, ran = prepared_install
    monkeypatch.setattr(installer.mxc_runtime, "probe_host_prep_steps", lambda **_kwargs: reported)
    assert installer.prepare_host(install_dir) == tuple(expected)
    host_prep = str((install_dir / "wxc-host-prep.exe").resolve())
    assert ran == [(host_prep, step) for step in expected]


def test_prepare_host_refuses_a_tampered_binary_before_elevating(monkeypatch, prepared_install):
    install_dir, ran = prepared_install
    (install_dir / "wxc-host-prep.exe").write_bytes(b"x" * len(_HOST_PREP))
    monkeypatch.setattr(installer.mxc_runtime, "probe_host_prep_steps", lambda **_kwargs: None)
    with pytest.raises(installer.mxc_runtime.MxcRuntimeUnavailable, match = "digest"):
        installer.prepare_host(install_dir)
    assert ran == []


def test_prepare_host_reports_a_failed_step(monkeypatch, prepared_install):
    install_dir, _ran = prepared_install
    monkeypatch.setattr(installer.mxc_runtime, "probe_host_prep_steps", lambda **_kwargs: None)
    monkeypatch.setattr(installer, "_run_host_prep", lambda _executable, _step: 65)
    with pytest.raises(installer.MxcInstallError, match = "prepare-system-drive failed"):
        installer.prepare_host(install_dir)


def _windows_split(command_line: str) -> list[str]:
    """CommandLineToArgvW rules for the parameter string ShellExecuteExW and CreateProcess pass on."""
    args, current, quoted, i, pending = [], [], False, 0, False
    while i < len(command_line):
        char = command_line[i]
        if char == "\\":
            run = len(command_line[i:]) - len(command_line[i:].lstrip("\\"))
            if i + run < len(command_line) and command_line[i + run] == '"':
                pending = True
                current.append("\\" * (run // 2))
                if run % 2:
                    current.append('"')
                    i += run + 1
                    continue
                i += run
                continue
            current.append("\\" * run)
            i += run
            pending = True
            continue
        if char == '"':
            if quoted and command_line[i + 1 : i + 2] == '"':
                current.append('"')
                i += 2
                continue
            quoted, pending = not quoted, True
        elif char in " \t" and not quoted:
            if pending:
                args.append("".join(current))
            current, pending = [], False
        else:
            current.append(char)
            pending = True
        i += 1
    if pending:
        args.append("".join(current))
    return args


def _decoded_script(argv):
    received = _windows_split(installer.subprocess.list2cmdline(argv[1:]))
    assert received == argv[1:]
    assert received.index("-Command") == len(received) - 2
    return received[-1]


@pytest.fixture
def windows_dirs(monkeypatch):
    monkeypatch.setattr(installer, "_system_directory", lambda: "C:\\Windows\\System32")
    return os.path.join("C:\\Windows\\System32", "WindowsPowerShell", "v1.0", "powershell.exe")


@pytest.mark.parametrize("elevated", [True, False])
def test_host_prep_elevates_only_when_needed(monkeypatch, tmp_path, elevated, windows_dirs):
    calls: list[tuple] = []
    monkeypatch.setattr(installer, "_is_elevated", lambda: elevated)
    monkeypatch.setattr(
        installer.subprocess,
        "run",
        lambda argv, **_kwargs: calls.append(("run", argv)) or subprocess_result(0),
    )
    monkeypatch.setattr(
        installer,
        "_run_elevated",
        lambda executable, arguments, _directory: calls.append(
            ("runas", [str(executable), *arguments])
        )
        or 0,
    )
    executable = tmp_path / "wxc-host-prep.exe"
    assert installer._run_host_prep(executable, "prepare-null-device") == 0
    assert [kind for kind, _argv in calls] == ["run" if elevated else "runas"]
    argv = calls[0][1]
    assert argv[0] == windows_dirs
    script = _decoded_script(argv)
    assert f"[IO.File]::Copy('{executable}', $exe)" in script
    assert "& $exe 'prepare-null-device' '--quiet'" in script


@pytest.mark.parametrize("elevated", [True, False])
def test_host_prep_script_is_passed_as_plain_text(monkeypatch, tmp_path, elevated, windows_dirs):
    calls: list = []
    monkeypatch.setattr(installer, "_is_elevated", lambda: elevated)
    monkeypatch.setattr(
        installer.subprocess,
        "run",
        lambda argv, **_kwargs: calls.append(argv) or subprocess_result(0),
    )
    monkeypatch.setattr(
        installer,
        "_run_elevated",
        lambda executable, arguments, _directory: calls.append([str(executable), *arguments]) or 0,
    )
    install = tmp_path / "O'Brien's dir" / "a b\\" / "wxc-host-prep.exe"
    assert installer._run_host_prep(install, "prepare-system-drive") == 0
    argv = calls[0]
    assert not any(
        arg.lower().startswith(("-enc", "-e", "-ec")) for arg in argv[1:] if arg != "-Command"
    )
    script = _decoded_script(argv)
    assert "\n" not in script and '"' not in script
    assert "[IO.File]::Copy('" + str(install).replace("'", "''") + "', $exe)" in script
    assert script == installer._host_prep_script(install, ["prepare-system-drive"])


def test_host_prep_refuses_a_path_it_cannot_quote(tmp_path):
    with pytest.raises(installer.MxcInstallError):
        installer._host_prep_script(
            tmp_path / 'a"b' / "wxc-host-prep.exe", ["prepare-system-drive"]
        )


def test_host_prep_runs_elevated_only_from_an_admin_only_copy(tmp_path):
    # The install dir is user-writable; host-prep LoadLibrary's dbghelp.dll from its own dir.
    script = installer._host_prep_script(tmp_path / "wxc-host-prep.exe", ["prepare-system-drive"])
    assert "GetFolderPath('CommonApplicationData')" in script
    assert "$env:ProgramData" not in script and "$env:SystemRoot" not in script
    # Windows PowerShell cannot load Get-FileHash when started from pwsh 7 (PSModulePath).
    assert "Get-FileHash" not in script and "Copy-Item" not in script
    assert "/inheritance:r" in script and "*S-1-5-32-544" in script and "*S-1-5-18" in script
    lock, empty, copy, hashed, run = (
        script.index("icacls.exe"),
        script.index("GetFileSystemEntries"),
        script.index("[IO.File]::Copy"),
        script.index(installer.mxc_runtime.artifact("prep")[2].upper()),
        script.index("& $exe"),
    )
    assert lock < empty < copy < hashed < run
    assert str(tmp_path) not in script[run:]


@pytest.mark.parametrize("code", sorted(installer._HOST_PREP_SCRIPT_ERRORS))
def test_host_prep_staging_failures_are_errors(monkeypatch, tmp_path, code, windows_dirs):
    monkeypatch.setattr(installer, "_is_elevated", lambda: True)
    monkeypatch.setattr(
        installer.subprocess, "run", lambda argv, **_kwargs: subprocess_result(code)
    )
    with pytest.raises(installer.MxcInstallError, match = installer._HOST_PREP_SCRIPT_ERRORS[code]):
        installer._run_host_prep(tmp_path / "wxc-host-prep.exe", "prepare-system-drive")


def test_elevated_host_prep_is_never_timed_out(monkeypatch, tmp_path, windows_dirs):
    # prepare-system-drive ran 3 to 7 minutes on a CI runner; a kill leaves the drive half re-ACLed.
    seen: dict = {}
    monkeypatch.setattr(installer, "_is_elevated", lambda: True)
    monkeypatch.setattr(
        installer.subprocess,
        "run",
        lambda argv, **kwargs: seen.update(kwargs) or subprocess_result(0),
    )
    assert installer._run_host_prep(tmp_path / "wxc-host-prep.exe", "prepare-system-drive") == 0
    assert "timeout" not in seen


@pytest.mark.parametrize("elevated", [True, False])
def test_an_elevated_prepare_never_replays_the_user_journal(monkeypatch, tmp_path, elevated):
    # The journal is user-writable and names the ACLs wxc-exec rewrites on replay.
    seen: dict = {}
    monkeypatch.setattr(installer.sys, "platform", "win32")
    monkeypatch.setattr(installer, "_is_elevated", lambda: elevated)
    monkeypatch.setattr(
        installer.mxc_runtime,
        "probe_host_prep_steps",
        lambda **kwargs: seen.update(kwargs) or (),
    )
    assert installer.prepare_host(tmp_path) == ()
    assert seen["replay_journal"] is (not elevated)


def subprocess_result(code):
    import subprocess
    return subprocess.CompletedProcess(args = [], returncode = code)


def test_prepare_host_cli_defaults_to_the_managed_runtime(monkeypatch, tmp_path):
    managed = tmp_path / "managed"
    seen: list[Path] = []
    monkeypatch.setattr(installer.mxc_runtime, "_installed_package_root", lambda: managed)
    monkeypatch.setattr(installer, "prepare_host", lambda path: seen.append(path) or ())
    assert installer.main(["--prepare-host"]) == 0
    assert seen == [managed]
    with pytest.raises(SystemExit):
        installer.main([])


def _auto_primary(
    monkeypatch,
    tmp_path,
    tier = "base-container",
    probe = None,
):
    """main() on a PC that selected the primary pin by itself; returns the pins install_mxc_release was asked for."""
    monkeypatch.delenv(installer.mxc_runtime.PIN_ENV, raising = False)
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(installer.mxc_runtime, "_windows_release", lambda: (1, 29000, 1))
    monkeypatch.setattr(
        installer.mxc_runtime,
        "selection",
        lambda: (installer.mxc_runtime.PRIMARY_PIN, "the built-in container API set is present"),
    )
    monkeypatch.setattr(
        installer, "_is_elevated", lambda: False
    )  # GitHub's Windows runners are admin
    installed = []

    def install(
        install_dir,
        pin = None,
        *,
        qualify = None,
    ):
        installed.append(pin.version)
        if qualify is not None:
            qualify(Path(install_dir))
        return True

    monkeypatch.setattr(installer, "install_mxc_release", install)
    monkeypatch.setattr(
        installer.mxc_runtime, "probe_tier", probe or (lambda _root, pin = None: tier)
    )
    return installed


@pytest.mark.parametrize(
    ("tier", "falls_back"),
    [("base-container", False), ("appcontainer-dacl", True), (None, True)],
)
def test_primary_install_falls_back_to_legacy_when_the_probe_finds_no_built_in_container(
    tmp_path, monkeypatch, tier, falls_back
):
    installed = _auto_primary(monkeypatch, tmp_path, tier)
    assert installer.main(["--install-dir", str(tmp_path / "rt")]) == 0
    primary = installer.mxc_runtime.PRIMARY_PIN.version
    legacy = installer.mxc_runtime.LEGACY_PIN.version
    # One package normally, two at most: never an older BaseContainer release in between.
    assert installed == ([primary, legacy] if falls_back else [primary])
    assert installer.mxc_runtime.demoted_by_probe((1, 29000, 1)) is falls_back
    every = {pin.version for pin in installer.mxc_runtime.BASE_CONTAINER_PINS}
    assert installer.mxc_runtime.demoted_versions((1, 29000, 1)) == (every if falls_back else set())


def test_the_installer_never_tries_an_older_base_container_release(tmp_path, monkeypatch, capsys):
    runtime = installer.mxc_runtime
    # Even a probe that would pass on the previous release is never asked: they share one requirement.
    tiers = {
        runtime.PRIMARY_PIN.version: None,
        runtime.BASE_CONTAINER_PINS[1].version: "base-container",
        runtime.LEGACY_PIN.version: "appcontainer-dacl",
    }
    installed = _auto_primary(
        monkeypatch, tmp_path, probe = lambda _root, pin = None: tiers[pin.version]
    )
    assert installer.main(["--install-dir", str(tmp_path / "rt")]) == 0
    assert installed == [runtime.PRIMARY_PIN.version, runtime.LEGACY_PIN.version]
    out = capsys.readouterr().out
    assert (
        f"selected MXC {runtime.PRIMARY_PIN.version}: the built-in container API set is present"
        in out
    )
    assert f"cannot run MXC {runtime.PRIMARY_PIN.version}" in out
    assert f"MXC {runtime.LEGACY_PIN.version} installed and validated" in out


@pytest.mark.parametrize("api", [False, True])
def test_the_installer_downloads_only_the_selected_release(tmp_path, monkeypatch, capsys, api):
    runtime = installer.mxc_runtime
    installed = _auto_primary(monkeypatch, tmp_path)
    monkeypatch.setattr(runtime, "selection", _REAL_SELECTION)
    monkeypatch.setattr(runtime.sys, "platform", "win32")
    monkeypatch.setattr(runtime, "builtin_container_api_present", lambda: api)
    assert installer.main(["--install-dir", str(tmp_path / "rt")]) == 0
    expected = runtime.PRIMARY_PIN if api else runtime.LEGACY_PIN
    assert installed == [expected.version]
    out = capsys.readouterr().out
    assert f"selected MXC {expected.version}: the built-in container API set is " in out
    assert not runtime.demoted_by_probe((1, 29000, 1))


def test_a_release_already_demoted_here_installs_only_the_fallback(tmp_path, monkeypatch):
    runtime = installer.mxc_runtime
    installed = _auto_primary(monkeypatch, tmp_path, tier = None)
    monkeypatch.setattr(runtime, "selection", _REAL_SELECTION)
    monkeypatch.setattr(runtime.sys, "platform", "win32")
    monkeypatch.setattr(runtime, "builtin_container_api_present", lambda: True)
    runtime.record_probe_demotion("tier: None", versions = (runtime.PRIMARY_PIN.version,))
    assert installer.main(["--install-dir", str(tmp_path / "rt")]) == 0
    assert installed == [runtime.LEGACY_PIN.version]


def test_a_probe_that_cannot_run_never_demotes(tmp_path, monkeypatch):
    def broken(_root, pin = None):
        raise installer.mxc_runtime.MxcRuntimeUnavailable(
            "wxc-exec --probe exited 1 without a report"
        )

    installed = _auto_primary(monkeypatch, tmp_path, probe = broken)
    assert installer.main(["--install-dir", str(tmp_path / "rt")]) == 0
    assert installed == [installer.mxc_runtime.PRIMARY_PIN.version]
    assert not installer.mxc_runtime.demoted_by_probe((1, 29000, 1))


def test_a_failed_fallback_records_no_demotion(tmp_path, monkeypatch, capsys):
    _auto_primary(monkeypatch, tmp_path, tier = None)

    def install(
        _dir,
        pin = None,
        *,
        qualify = None,
    ):
        if qualify is not None:
            qualify(Path(_dir))
        raise installer.MxcInstallError(f"MXC {pin.version} download failed")

    monkeypatch.setattr(installer, "install_mxc_release", install)
    assert installer.main(["--install-dir", str(tmp_path / "rt")]) == 1
    # Nothing was replaced, so the next run asks 1.1.0 again instead of trusting a half-done fallback.
    assert not installer.mxc_runtime.demoted_by_probe((1, 29000, 1))
    assert "download failed" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["", "1", "yes", "0.8.0"])
def test_an_unknown_forced_pin_still_lets_the_probe_decide(tmp_path, monkeypatch, value):
    installed = _auto_primary(monkeypatch, tmp_path, tier = None)
    monkeypatch.setenv(installer.mxc_runtime.PIN_ENV, value)
    assert installer.main(["--install-dir", str(tmp_path / "rt")]) == 0
    assert installed[-1] == installer.mxc_runtime.LEGACY_PIN.version


def test_a_forced_pin_is_never_second_guessed(tmp_path, monkeypatch):
    installed = []
    monkeypatch.setenv(installer.mxc_runtime.PIN_ENV, installer.mxc_runtime.PRIMARY_PIN.version)

    def install(
        _dir,
        pin = None,
        *,
        qualify = None,
    ):
        assert qualify is None
        installed.append(pin)
        return True

    monkeypatch.setattr(installer, "install_mxc_release", install)
    monkeypatch.setattr(
        installer.mxc_runtime, "probe_tier", lambda *_a, **_k: pytest.fail("probed a forced pin")
    )
    monkeypatch.setattr(installer.mxc_runtime, "_windows_release", lambda: (1, 29000, 1))
    assert installer.main(["--install-dir", str(tmp_path / "rt")]) == 0
    assert installed == [installer.mxc_runtime.PRIMARY_PIN]


def test_a_candidate_that_fails_qualification_never_replaces_the_working_runtime(
    tmp_path, monkeypatch, official_release
):
    install_dir = tmp_path / "rt"
    assert installer.install_mxc_release(install_dir)
    before = {path.name: path.read_bytes() for path in install_dir.iterdir()}
    newer = b"newer-wxc"
    archive = _archive([(_EXEC_MEMBER, newer, stat.S_IFREG | 0o644)])
    candidate = _pin(archive, {("x86_64", "exec"): newer}, version = "9.9.10")
    monkeypatch.setattr(
        installer, "_download", lambda destination, *_: destination.write_bytes(archive)
    )
    seen = []

    def qualify(root):
        seen.append((root != install_dir, (root / "wxc-exec.exe").read_bytes()))
        raise installer.NoBuiltinContainer(None)

    with pytest.raises(installer.NoBuiltinContainer):
        installer.install_mxc_release(install_dir, candidate, qualify = qualify)
    # The candidate was probed in its staging folder, then dropped; the working runtime is untouched.
    assert seen == [(True, newer)]
    assert {path.name: path.read_bytes() for path in install_dir.iterdir()} == before
    assert not [
        path for path in tmp_path.iterdir() if path.name.startswith(".rt-")
    ]  # stage removed


def test_a_matching_install_is_still_qualified(tmp_path, official_release):
    install_dir = tmp_path / "rt"
    assert installer.install_mxc_release(install_dir)
    seen = []
    assert not installer.install_mxc_release(install_dir, qualify = seen.append)
    assert seen == [install_dir.resolve()]


@pytest.mark.parametrize("known", [True, False])
def test_the_runtime_being_replaced_replays_its_dacl_journal_first(tmp_path, monkeypatch, known):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    journal = installer.mxc_runtime.dacl_state_dir()
    (journal / "pending.json").write_text("{}", encoding = "utf-8")
    old = tmp_path / "rt"
    old.mkdir()
    payload = b"retiring-wxc"
    (old / "wxc-exec.exe").write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(
        installer.mxc_runtime, "RETIRED_DACL_EXEC_SHA256", {digest} if known else set()
    )
    ran = []
    monkeypatch.setattr(installer, "_is_elevated", lambda: False)
    monkeypatch.setattr(
        installer.subprocess,
        "run",
        lambda argv, **kwargs: ran.append((argv, kwargs["env"]["MXC_DACL_STATE_DIR"]))
        or subprocess_result(0),
    )
    installer._replay_retiring_journal(old)
    if known:
        assert ran == [([str(old / "wxc-exec.exe"), "--probe"], str(journal))]
    else:
        assert ran == []


def test_an_elevated_installer_never_replays_the_user_journal(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    journal = installer.mxc_runtime.dacl_state_dir()
    (journal / "pending.json").write_text("{}", encoding = "utf-8")
    old = tmp_path / "rt"
    old.mkdir()
    (old / "wxc-exec.exe").write_bytes(b"retiring-wxc")
    monkeypatch.setattr(
        installer.mxc_runtime,
        "RETIRED_DACL_EXEC_SHA256",
        {hashlib.sha256(b"retiring-wxc").hexdigest()},
    )
    monkeypatch.setattr(installer, "_is_elevated", lambda: True)
    monkeypatch.setattr(
        installer.subprocess, "run", lambda *_a, **_k: pytest.fail("replayed as administrator")
    )
    installer._replay_retiring_journal(old)


def test_no_journal_means_no_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    installer.mxc_runtime.dacl_state_dir()
    old = tmp_path / "rt"
    old.mkdir()
    (old / "wxc-exec.exe").write_bytes(b"x")
    monkeypatch.setattr(installer, "_is_elevated", lambda: False)
    monkeypatch.setattr(
        installer.subprocess, "run", lambda *_a, **_k: pytest.fail("replayed an empty journal")
    )
    installer._replay_retiring_journal(old)


def _retiring_runtime(
    tmp_path,
    monkeypatch,
    *,
    elevated = False,
    stderr = "",
    code = 0,
):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    journal = installer.mxc_runtime.dacl_state_dir()
    (journal / "pending.json").write_text("{}", encoding = "utf-8")
    old = tmp_path / "rt"
    old.mkdir()
    (old / "wxc-exec.exe").write_bytes(b"retiring-wxc")
    monkeypatch.setattr(
        installer.mxc_runtime,
        "RETIRED_DACL_EXEC_SHA256",
        {hashlib.sha256(b"retiring-wxc").hexdigest()},
    )
    monkeypatch.setattr(installer, "_is_elevated", lambda: elevated)
    monkeypatch.setattr(
        installer.subprocess,
        "run",
        lambda *_a, **_k: SimpleNamespace(returncode = code, stdout = "{}", stderr = stderr),
    )
    return old


@pytest.mark.parametrize(
    ("elevated", "stderr", "code"),
    [
        (True, "", 0),
        (False, "DACL recovery: restored 3 ACE(s), 1 error(s)", 0),
        (False, "DACL recovery failed: access denied", 0),
        (False, "", 1),
    ],
    ids = ["elevated", "restore-error", "recovery-failed", "exit-code"],
)
def test_an_unfinished_replay_keeps_the_runtime_only_a_dacl_less_pin_would_replace(
    tmp_path, monkeypatch, capsys, elevated, stderr, code
):
    old = _retiring_runtime(tmp_path, monkeypatch, elevated = elevated, stderr = stderr, code = code)
    # 1.1.0 can never replay that journal: the swap must wait.
    with pytest.raises(installer.MxcInstallError, match = "kept the current MXC runtime"):
        installer._replay_retiring_journal(old, installer.mxc_runtime.PRIMARY_PIN)
    # 1.0.1 replays the same journal itself, so it may go ahead after a warning.
    installer._replay_retiring_journal(old, installer.mxc_runtime.LEGACY_PIN)
    assert "[mxc-prebuilt]" in capsys.readouterr().out


@pytest.mark.parametrize("drained", [True, False])
def test_a_clean_replay_lets_a_dacl_less_pin_replace_the_runtime_once_the_journal_is_empty(
    tmp_path, monkeypatch, drained
):
    old = _retiring_runtime(
        tmp_path, monkeypatch, stderr = "DACL recovery: restored 2 ACE(s), 0 error(s)"
    )
    journal = installer.mxc_runtime.dacl_state_path()

    def replay(*_a, **_k):
        if drained:
            for entry in journal.glob("*.json"):
                entry.unlink()
        return SimpleNamespace(
            returncode = 0, stdout = "{}", stderr = "DACL recovery: restored 2 ACE(s), 0 error(s)"
        )

    monkeypatch.setattr(installer.subprocess, "run", replay)
    if drained:
        installer._replay_retiring_journal(old, installer.mxc_runtime.PRIMARY_PIN)
    else:
        # A live run's entry is skipped without an error: 1.1.0 could never replay it later.
        with pytest.raises(installer.MxcInstallError, match = "still lists entries"):
            installer._replay_retiring_journal(old, installer.mxc_runtime.PRIMARY_PIN)


def test_a_failed_replay_leaves_the_retiring_runtime_installed(
    tmp_path, monkeypatch, official_release
):
    install_dir = tmp_path / "rt"
    assert installer.install_mxc_release(install_dir)
    before = {path.name: path.read_bytes() for path in install_dir.iterdir()}
    monkeypatch.setattr(
        installer.mxc_runtime,
        "RETIRED_DACL_EXEC_SHA256",
        {hashlib.sha256(before["wxc-exec.exe"]).hexdigest()},
    )
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    (installer.mxc_runtime.dacl_state_dir() / "pending.json").write_text("{}", encoding = "utf-8")
    monkeypatch.setattr(installer, "_is_elevated", lambda: False)
    monkeypatch.setattr(
        installer.subprocess,
        "run",
        lambda *_a, **_k: SimpleNamespace(returncode = 0, stdout = "{}", stderr = "DACL recovery failed"),
    )
    monkeypatch.setattr(
        installer.mxc_runtime,
        "_open_artifact_guard",
        lambda _path: SimpleNamespace(close = lambda: None),
    )
    newer = b"newer-wxc"
    archive = _archive([(_EXEC_MEMBER, newer, stat.S_IFREG | 0o644)])
    candidate = _pin(archive, {("x86_64", "exec"): newer}, version = "9.9.10")
    monkeypatch.setattr(
        installer, "_download", lambda destination, *_: destination.write_bytes(archive)
    )
    with pytest.raises(installer.MxcInstallError):
        installer.install_mxc_release(install_dir, candidate)
    assert {path.name: path.read_bytes() for path in install_dir.iterdir()} == before


def _no_verdict(_root, pin = None):
    raise installer.mxc_runtime.MxcRuntimeUnavailable("wxc-exec --probe exited 1 without a report")


@pytest.mark.parametrize("legacy_installed", [True, False])
def test_no_verdict_keeps_a_working_legacy_runtime(tmp_path, monkeypatch, legacy_installed):
    install_dir = tmp_path / "rt"
    monkeypatch.setattr(installer, "_is_elevated", lambda: False)
    monkeypatch.setattr(installer.mxc_runtime, "probe_tier", _no_verdict)
    monkeypatch.setattr(
        installer,
        "_already_installed",
        lambda root, pin: legacy_installed
        and root == install_dir
        and pin is installer.mxc_runtime.LEGACY_PIN,
    )
    stage = tmp_path / ".rt-stage"
    if legacy_installed:
        # An unproven 1.1.0 never replaces a 1.0.1 that works; the next install asks again.
        with pytest.raises(installer.KeptCurrentRuntime):
            installer._require_builtin_container(stage, install_dir = install_dir)
    else:
        installer._require_builtin_container(stage, install_dir = install_dir)
    # An installed 1.1.0 that cannot be probed stays: there is nothing better to keep.
    installer._require_builtin_container(install_dir, install_dir = install_dir)


def test_main_keeping_the_current_runtime_is_not_an_error(tmp_path, monkeypatch, capsys):
    _auto_primary(monkeypatch, tmp_path)

    def install(
        _dir,
        pin = None,
        *,
        qualify = None,
    ):
        raise installer.KeptCurrentRuntime(
            "MXC 1.1.0 could not be probed; kept the installed MXC 1.0.1"
        )

    monkeypatch.setattr(installer, "install_mxc_release", install)
    assert installer.main(["--install-dir", str(tmp_path / "rt")]) == 0
    assert "kept the installed MXC 1.0.1" in capsys.readouterr().out
    assert not installer.mxc_runtime.demoted_by_probe((1, 29000, 1))


@pytest.mark.parametrize("unreadable", ["journal", "runtime"])
def test_an_unreadable_journal_or_runtime_blocks_only_a_dacl_less_swap(
    tmp_path, monkeypatch, capsys, unreadable
):
    old = _retiring_runtime(tmp_path, monkeypatch)
    if unreadable == "journal":
        real_iterdir = Path.iterdir

        def iterdir(self):
            if self == installer.mxc_runtime.dacl_state_path():
                raise PermissionError("access denied")
            return real_iterdir(self)

        monkeypatch.setattr(Path, "iterdir", iterdir)
    else:

        def unreadable_hash(_path):
            raise PermissionError("access denied")

        monkeypatch.setattr(installer.mxc_runtime, "_sha256_file", unreadable_hash)
    with pytest.raises(installer.MxcInstallError, match = "could not be read"):
        installer._replay_retiring_journal(old, installer.mxc_runtime.PRIMARY_PIN)
    installer._replay_retiring_journal(old, installer.mxc_runtime.LEGACY_PIN)
    assert "could not be read" in capsys.readouterr().out


def test_the_marker_follows_the_install_dir_studio_home(tmp_path, monkeypatch):
    monkeypatch.delenv("UNSLOTH_STUDIO_HOME", raising = False)
    monkeypatch.delenv("STUDIO_HOME", raising = False)
    install_dir = tmp_path / "custom" / "studio" / "mxc-runtime" / "windows-x86_64"
    installer._align_studio_home(install_dir)
    # setup.ps1 resolves UNSLOTH_HOME for --install-dir; the marker and journal now land beside it.
    assert installer.mxc_runtime._studio_root() == tmp_path / "custom" / "studio"
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "explicit"))
    installer._align_studio_home(install_dir)
    assert installer.mxc_runtime._studio_root() == tmp_path / "explicit"


def test_prepare_host_reads_the_pin_beside_a_custom_install_dir(tmp_path, monkeypatch):
    monkeypatch.delenv("UNSLOTH_STUDIO_HOME", raising = False)
    monkeypatch.delenv("STUDIO_HOME", raising = False)
    install_dir = tmp_path / "custom" / "studio" / "mxc-runtime" / "windows-x86_64"
    seen = []
    monkeypatch.setattr(
        installer,
        "prepare_host",
        lambda root: seen.append(installer.mxc_runtime._studio_root()) or (),
    )
    assert installer.main(["--prepare-host", "--install-dir", str(install_dir)]) == 0
    # The demotion marker that picked 1.0.1 there is read from that Studio home, not the default one.
    assert seen == [tmp_path / "custom" / "studio"]


_REGISTRY_ENVS = ("UNSLOTH_NPM_REGISTRY", "NPM_CONFIG_REGISTRY", "npm_config_registry")
_PUBLIC = "https://registry.npmjs.org/"
_SECOND = "https://registry.yarnpkg.com/"


@pytest.fixture
def no_registry_env(monkeypatch):
    for name in _REGISTRY_ENVS:
        monkeypatch.delenv(name, raising = False)


def _tarball(registry, pin):
    return f"{registry}@microsoft/mxc-sdk/-/mxc-sdk-{pin.version}.tgz"


def test_pin_url_defaults_to_the_public_npm_registry(no_registry_env):
    pin = installer.mxc_runtime.PRIMARY_PIN
    assert pin.url == _tarball(_PUBLIC, pin)
    assert pin.urls == (pin.url, _tarball(_SECOND, pin))


@pytest.mark.parametrize("name", _REGISTRY_ENVS)
@pytest.mark.parametrize(
    "registry",
    ["https://artifactory.example.com/api/npm/npm/", "https://artifactory.example.com/api/npm/npm"],
)
def test_pin_url_honors_a_configured_npm_mirror(monkeypatch, no_registry_env, name, registry):
    monkeypatch.setenv(name, registry)
    pin = installer.mxc_runtime.PRIMARY_PIN
    mirror = _tarball("https://artifactory.example.com/api/npm/npm/", pin)
    assert pin.url == mirror
    assert pin.urls == (mirror, _tarball(_PUBLIC, pin), _tarball(_SECOND, pin))


def test_unsloth_npm_registry_takes_precedence(monkeypatch, no_registry_env):
    monkeypatch.setenv("NPM_CONFIG_REGISTRY", "https://ambient.example/")
    monkeypatch.setenv("UNSLOTH_NPM_REGISTRY", "https://explicit.example/")
    assert installer.mxc_runtime.PRIMARY_PIN.url.startswith("https://explicit.example/@microsoft/")


@pytest.mark.parametrize("value", ["", "  ", "undefined", "null", "https://registry.npmjs.org"])
def test_blank_or_public_registry_values_try_the_public_registry_once(
    monkeypatch, no_registry_env, value
):
    monkeypatch.setenv("NPM_CONFIG_REGISTRY", value)
    pin = installer.mxc_runtime.PRIMARY_PIN
    assert pin.urls == (_tarball(_PUBLIC, pin), _tarball(_SECOND, pin))


def _served_pin(payload):
    return dataclasses.replace(
        installer.mxc_runtime.PRIMARY_PIN,
        archive_size = len(payload),
        archive_sha256 = hashlib.sha256(payload).hexdigest(),
    )


class _Response(io.BytesIO):
    def __init__(
        self,
        body,
        length = "auto",
    ):
        super().__init__(body)
        self.served = 0
        self.headers = (
            {}
            if length is None
            else {"Content-Length": str(len(body)) if length == "auto" else length}
        )

    def read(self, size = -1):
        chunk = super().read(size)
        self.served += len(chunk)
        return chunk


def _fake_registry(
    monkeypatch,
    responses,
    timeouts = None,
):
    requested = []

    def fake_urlopen(request, timeout):
        requested.append(request.full_url)
        if timeouts is not None:
            timeouts.append(timeout)
        reply = responses[request.full_url.split("@microsoft/")[0]]
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, _Response) else _Response(reply)

    monkeypatch.setattr(installer.urllib.request, "urlopen", fake_urlopen)
    return requested


def test_download_uses_the_mirror_alone_when_it_serves_the_pinned_archive(
    tmp_path, monkeypatch, no_registry_env
):
    monkeypatch.setenv("NPM_CONFIG_REGISTRY", "https://mirror.example/npm/")
    pin = _served_pin(b"archive")
    requested = _fake_registry(monkeypatch, {"https://mirror.example/npm/": b"archive"})
    destination = tmp_path / "mxc.tgz"
    installer._download_verified(destination, pin)
    assert destination.read_bytes() == b"archive"
    assert requested == [_tarball("https://mirror.example/npm/", pin)]


@pytest.mark.parametrize(
    "mirror_reply",
    [
        installer.urllib.error.URLError("blocked"),
        installer.urllib.error.HTTPError("x", 404, "Not Found", None, None),
        b"<html>proxy login</html>",
    ],
    ids = ["unreachable", "missing", "wrong_bytes"],
)
def test_download_falls_back_to_the_public_registry(
    tmp_path, monkeypatch, no_registry_env, mirror_reply
):
    monkeypatch.setenv("NPM_CONFIG_REGISTRY", "https://mirror.example/npm/")
    pin = _served_pin(b"archive")
    requested = _fake_registry(
        monkeypatch, {"https://mirror.example/npm/": mirror_reply, _PUBLIC: b"archive"}
    )
    destination = tmp_path / "mxc.tgz"
    installer._download_verified(destination, pin)
    assert destination.read_bytes() == b"archive"
    assert requested == [_tarball("https://mirror.example/npm/", pin), _tarball(_PUBLIC, pin)]


@pytest.mark.parametrize(
    "registry", ["mirror.example/npm", "http://mirror.example:port/", "https://[::1"]
)
def test_a_malformed_mirror_falls_back_and_reports_every_failed_source(
    tmp_path, monkeypatch, no_registry_env, registry
):
    monkeypatch.setenv("NPM_CONFIG_REGISTRY", registry)
    real_urlopen = installer.urllib.request.urlopen

    def fake_urlopen(request, timeout):
        if request.full_url.startswith(_PUBLIC):
            raise installer.urllib.error.URLError("blocked")
        return real_urlopen(request, timeout = timeout)

    monkeypatch.setattr(installer.urllib.request, "urlopen", fake_urlopen)
    destination = tmp_path / "mxc.tgz"
    with pytest.raises(installer.MxcInstallError) as raised:
        installer._download_verified(destination, _served_pin(b"archive"))
    assert registry.rstrip("/") + "/: " in str(raised.value)
    assert "https://registry.npmjs.org/: <urlopen error blocked>" in str(raised.value)
    assert not destination.exists()


def test_download_failures_never_echo_mirror_credentials(tmp_path, monkeypatch, no_registry_env):
    monkeypatch.setenv("NPM_CONFIG_REGISTRY", "https://deploy:s3cr3t-token@mirror.example/npm/")
    real_urlopen = installer.urllib.request.urlopen

    def fake_urlopen(request, timeout):
        if request.full_url.startswith(_PUBLIC):
            raise installer.urllib.error.URLError("blocked")
        return real_urlopen(request, timeout = timeout)

    monkeypatch.setattr(installer.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(installer.MxcInstallError) as raised:
        installer._download_verified(tmp_path / "mxc.tgz", _served_pin(b"archive"))
    message = str(raised.value)
    assert "s3cr3t-token" not in message
    assert "https://***@mirror.example/npm/: " in message
    assert "https://registry.npmjs.org/: <urlopen error blocked>" in message


def test_a_failing_public_registry_is_followed_by_its_second_host_name(
    tmp_path, monkeypatch, no_registry_env
):
    pin = _served_pin(b"archive")
    requested = _fake_registry(
        monkeypatch, {_PUBLIC: TimeoutError("timed out"), _SECOND: b"archive"}
    )
    installer._download_verified(tmp_path / "second.tgz", pin)
    assert (tmp_path / "second.tgz").read_bytes() == b"archive"
    assert requested == [_tarball(_PUBLIC, pin), _tarball(_SECOND, pin)]


@pytest.mark.parametrize(
    ("first", "tries"),
    [
        (ConnectionResetError("reset"), 2),
        (b"arch", 2),  # cut off by a proxy
        (urllib.error.HTTPError("u", 503, "busy", {}, None), 2),
        (urllib.error.HTTPError("u", 404, "missing", {}, None), 1),
        (TimeoutError("timed out"), 1),
    ],
)
def test_only_a_passing_failure_is_tried_again(
    tmp_path, monkeypatch, no_registry_env, first, tries
):
    pin = _served_pin(b"archive")
    monkeypatch.setattr(installer.time, "sleep", lambda _seconds: None)
    requested, replies = [], {}

    def download(destination, url, _size, _timeout):
        requested.append(url)
        reply = b"archive" if replies.setdefault(url, 0) else first
        replies[url] += 1
        if isinstance(reply, Exception):
            raise reply
        destination.write_bytes(reply)

    monkeypatch.setattr(installer, "_download", download)
    if tries == 1:
        with pytest.raises(installer.MxcInstallError):
            installer._download_verified(tmp_path / "a.tgz", pin)
        assert requested == list(pin.urls)
        return
    installer._download_verified(tmp_path / "a.tgz", pin)
    assert (tmp_path / "a.tgz").read_bytes() == b"archive"
    assert requested == [*pin.urls, pin.urls[0]]


def test_only_a_mirror_gets_the_short_timeout(tmp_path, monkeypatch, no_registry_env):
    pin = _served_pin(b"archive")
    timeouts = []
    _fake_registry(monkeypatch, {_PUBLIC: b"archive"}, timeouts)
    installer._download_verified(tmp_path / "public.tgz", pin)
    monkeypatch.setenv("NPM_CONFIG_REGISTRY", "https://mirror.example/npm/")
    _fake_registry(
        monkeypatch,
        {"https://mirror.example/npm/": TimeoutError("timed out"), _PUBLIC: b"archive"},
        timeouts,
    )
    installer._download_verified(tmp_path / "fallback.tgz", pin)
    assert timeouts == [
        installer._PUBLIC_TIMEOUT_S,
        installer._MIRROR_TIMEOUT_S,
        installer._PUBLIC_TIMEOUT_S,
    ]
    assert installer._MIRROR_TIMEOUT_S < installer._PUBLIC_TIMEOUT_S


@pytest.mark.parametrize(
    "reply",
    [
        _Response(b"archive", length = "9"),
        _Response(b"archive" * 1000, length = None),
    ],
    ids = ["wrong_content_length", "oversized_body"],
)
def test_a_wrong_sized_body_is_rejected_without_reading_it_all(
    tmp_path, monkeypatch, no_registry_env, reply
):
    monkeypatch.setenv("NPM_CONFIG_REGISTRY", "https://mirror.example/npm/")
    requested = _fake_registry(
        monkeypatch, {"https://mirror.example/npm/": reply, _PUBLIC: b"archive"}
    )
    destination = tmp_path / "mxc.tgz"
    installer._download_verified(destination, _served_pin(b"archive"))
    assert destination.read_bytes() == b"archive"
    assert reply.served <= len(b"archive") + 1
    assert [url.startswith(_PUBLIC) for url in requested] == [False, True]


def test_the_runtime_is_staged_in_a_folder_that_inherits_the_studio_permissions(
    tmp_path, monkeypatch, official_release
):
    staged = []
    real = installer.make_staging_dir
    monkeypatch.setattr(
        installer, "make_staging_dir", lambda *args: staged.append(real(*args)) or staged[-1]
    )
    assert installer.install_mxc_release(tmp_path / "rt" / "windows-x86_64")
    assert len(staged) == 1 and staged[0].parent == (tmp_path / "rt").resolve()


def test_a_runtime_this_account_cannot_read_is_replaced(tmp_path, monkeypatch, official_release):
    install_dir = tmp_path / "rt" / "windows-x86_64"
    assert installer.install_mxc_release(install_dir)
    locked = (install_dir / "wxc-exec.exe").resolve()
    real, denied = Path.is_file, [True]

    def is_file(self, *args, **kwargs):
        if denied[0] and self == locked:
            raise PermissionError(13, "Access is denied", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "is_file", is_file)
    with pytest.raises(installer.mxc_runtime.MxcRuntimeUnavailable, match = "unreadable"):
        installer.mxc_runtime.selected_runtime(package_root = install_dir)
    swap = installer.swap_into_place

    def swapped(stage, target):
        denied[0] = False  # the new folder inherits the Studio folder's permissions
        swap(stage, target)

    monkeypatch.setattr(installer, "swap_into_place", swapped)
    assert installer.install_mxc_release(install_dir) is True
    assert installer.mxc_runtime.selected_runtime(package_root = install_dir)


@pytest.mark.parametrize(
    ("elevated", "blocked", "rebuilt"),
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_an_elevated_rerun_shares_a_runtime_only_administrators_can_read(
    tmp_path, monkeypatch, official_release, elevated, blocked, rebuilt
):
    install_dir = tmp_path / "rt" / "windows-x86_64"
    assert installer.install_mxc_release(install_dir)
    before = {path.name: path.read_bytes() for path in install_dir.iterdir()}
    monkeypatch.setattr(installer, "_is_elevated", lambda: elevated)
    monkeypatch.setattr(installer, "_acl_blocks_inheritance", lambda _path: blocked)
    monkeypatch.setattr(installer, "_download", lambda *_: pytest.fail("downloaded again"))
    inode = install_dir.stat().st_ino
    assert installer.install_mxc_release(install_dir) is rebuilt
    assert (install_dir.stat().st_ino != inode) is rebuilt
    assert {path.name: path.read_bytes() for path in install_dir.iterdir()} == before
    assert [path.name for path in install_dir.parent.iterdir() if path.is_dir()] == [
        install_dir.name
    ]


@pytest.mark.skipif(os.name != "nt", reason = "Windows permissions")
def test_the_installed_runtime_inherits_its_permissions(tmp_path, official_release):
    import tempfile

    install_dir = tmp_path / "rt" / "windows-x86_64"
    assert installer.install_mxc_release(install_dir)
    assert not installer._acl_blocks_inheritance(install_dir)
    # Positive control: mkdtemp folders block inheritance since Python 3.12.4.
    assert installer._acl_blocks_inheritance(Path(tempfile.mkdtemp(dir = tmp_path)))


def test_a_folder_only_administrators_can_read_gives_way_to_one_beside_it(
    tmp_path, monkeypatch, official_release, capsys
):
    runtime = installer.mxc_runtime
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(runtime, "_windows_release", lambda: (1, 29000, 1))
    pin = runtime.target_pin()
    monkeypatch.setattr(runtime, "selection", lambda: (pin, "test"))
    first = tmp_path / "mxc-runtime" / "windows-x86_64"
    assert installer.main(["--install-dir", str(first)]) == 0
    assert runtime._installed_package_root() == first

    real, closed = os.stat, [True]

    def stat_(path, *args, **kwargs):
        if closed[0] and Path(str(path)).parent == first:
            raise PermissionError(13, "Access is denied", str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(runtime.os, "stat", stat_)
    monkeypatch.setattr(
        installer,
        "swap_into_place",
        lambda stage, target, swap = installer.swap_into_place: (
            pytest.fail("touched the closed folder") if target == first else swap(stage, target)
        ),
    )
    spare = first.with_name("windows-x86_64-user")
    assert installer.main(["--install-dir", str(first)]) == 0
    assert "only administrators can read" in capsys.readouterr().out
    assert runtime._installed_package_root() == spare
    assert runtime.selected_runtime(pin = pin).path.parent == spare.resolve()

    closed[0] = False
    assert installer.main(["--install-dir", str(first)]) == 0
    assert runtime._installed_package_root() == first and not spare.exists()


@pytest.mark.parametrize("build", [19045, 20348, 22631])
def test_a_windows_no_mxc_can_run_on_downloads_nothing(tmp_path, monkeypatch, capsys, build):
    installed = _auto_primary(monkeypatch, tmp_path)
    monkeypatch.setattr(installer.mxc_runtime, "_windows_release", lambda: (1, build, 1))
    assert installer.main(["--install-dir", str(tmp_path / "rt")]) == 0
    assert installed == []
    out = capsys.readouterr().out
    assert "[mxc-prebuilt] skipped:" in out and "26100" in out
    # setup.ps1 reads that line, and must not call it an installed runtime.
    assert "\\[mxc-prebuilt\\] skipped:" in (_STUDIO / "setup.ps1").read_text(encoding = "utf-8")


@pytest.mark.parametrize(("busy", "installs"), [(1, True), (4, True), (5, False)])
def test_a_scanner_reading_the_new_files_only_delays_the_install(
    tmp_path, monkeypatch, official_release, busy, installs
):
    waits, left, real = [], [busy], installer.swap_into_place

    def swap(stage, install_dir):
        if left[0]:
            left[0] -= 1
            raise installer.BusyInstallConflict("[WinError 32] being used by another process")
        real(stage, install_dir)

    monkeypatch.setattr(installer, "swap_into_place", swap)
    monkeypatch.setattr(installer.time, "sleep", waits.append)
    install_dir = tmp_path / "rt"
    if installs:
        assert installer.install_mxc_release(install_dir)
        assert installer._already_installed(install_dir, installer.mxc_runtime.target_pin())
    else:
        with pytest.raises(installer.BusyInstallConflict):
            installer.install_mxc_release(install_dir)
    assert waits == list(installer._BUSY_DELAYS_S[:busy]) and sum(waits) < 10


def test_a_file_a_scanner_removed_is_never_reported_as_installed(
    tmp_path, monkeypatch, official_release
):
    install_dir = tmp_path / "rt"
    with pytest.raises(installer.mxc_runtime.MxcRuntimeUnavailable):
        installer.install_mxc_release(
            install_dir, qualify = lambda root: (root / "wxc-exec.exe").unlink()
        )
    assert not install_dir.exists()


@pytest.mark.parametrize("busy", [1, 4])
def test_a_probe_waits_for_a_scanner_and_then_gives_its_verdict(tmp_path, monkeypatch, busy):
    left, waits = [busy], []

    def probe(_root, pin = None):
        if left[0]:
            left[0] -= 1
            raise installer.mxc_runtime.MxcRuntimeBusy("could not be locked for launch")
        return "base-container"

    monkeypatch.setattr(installer.time, "sleep", waits.append)
    _auto_primary(monkeypatch, tmp_path, probe = probe)
    monkeypatch.setattr(
        installer, "_already_installed", lambda *_: pytest.fail("kept the old runtime")
    )
    installer._require_builtin_container(tmp_path / "stage", install_dir = tmp_path / "rt")
    assert len(waits) == busy


def test_a_file_held_while_it_is_checked_only_delays_the_install(
    tmp_path, monkeypatch, official_release
):
    real, left, waits = installer.mxc_runtime._sha256_file, [2], []

    def sha256(path):
        if path.name == "wxc-exec.exe" and left[0]:
            left[0] -= 1
            raise installer.mxc_runtime.MxcRuntimeBusy("held by another program")
        return real(path)

    monkeypatch.setattr(installer.mxc_runtime, "_sha256_file", sha256)
    monkeypatch.setattr(installer.time, "sleep", waits.append)
    assert installer.install_mxc_release(tmp_path / "rt")
    assert waits == list(installer._BUSY_DELAYS_S[:2])


def _hold(monkeypatch, name, operation, times):
    """``name`` is open in a program that shares nothing: its next ``times`` reads or deletes are refused."""
    left, waits = [times], []

    def refuse(path):
        if Path(path).name == name and left[0]:
            left[0] -= 1
            raise PermissionError(13, "being used by another process", str(path))

    real_open, real_tar, real_unlink = Path.open, tarfile.open, Path.unlink

    def path_open(
        self,
        mode = "r",
        *args,
        **kwargs,
    ):
        if operation == "verify" and "r" in mode:
            refuse(self)
        return real_open(self, mode, *args, **kwargs)

    def tar_open(path, *args, **kwargs):
        if operation == "unpack":
            refuse(path)
        return real_tar(path, *args, **kwargs)

    def unlink(self, missing_ok = False):
        if operation == "delete":
            refuse(self)
        return real_unlink(self, missing_ok = missing_ok)

    monkeypatch.setattr(Path, "open", path_open)
    monkeypatch.setattr(installer.tarfile, "open", tar_open)
    monkeypatch.setattr(Path, "unlink", unlink)
    monkeypatch.setattr(installer.time, "sleep", waits.append)
    return waits


@pytest.mark.parametrize("operation", ["verify", "unpack", "delete"])
@pytest.mark.parametrize("held", [2, 99])
def test_a_scanner_reading_the_downloaded_archive_only_delays_the_install(
    tmp_path, monkeypatch, capsys, official_release, operation, held
):
    monkeypatch.setattr(installer.mxc_runtime, "_windows_release", lambda: (1, 29000, 1))
    pin = installer.mxc_runtime.target_pin()
    monkeypatch.setattr(installer.mxc_runtime, "selection", lambda: (pin, "test"))
    monkeypatch.setattr(installer.mxc_runtime, "forced_pin", lambda: pin)
    waits = _hold(monkeypatch, ".mxc-sdk.tgz", operation, held)
    install_dir = tmp_path / "rt"
    code = installer.main(["--install-dir", str(install_dir)])
    if held == 2:
        assert code == 0 and (install_dir / "wxc-exec.exe").is_file()
        assert waits == list(installer._BUSY_DELAYS_S[:2])
    else:
        assert code == 3 and not install_dir.exists()
        assert "virus scanner" in capsys.readouterr().err


def test_an_installed_runtime_that_is_only_held_is_not_downloaded_again(
    tmp_path, monkeypatch, official_release
):
    install_dir = tmp_path / "rt"
    assert installer.install_mxc_release(install_dir)
    monkeypatch.setattr(installer, "_download", lambda *_a: pytest.fail("downloaded again"))
    waits = _hold(monkeypatch, "wxc-exec.exe", "verify", 2)
    assert installer.install_mxc_release(install_dir) is False
    assert waits == list(installer._BUSY_DELAYS_S[:2])
