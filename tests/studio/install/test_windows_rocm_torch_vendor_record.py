# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Windows half of the saved ROCm choice (#12248): install.ps1 and setup.ps1 read the
rocm_torch_requested record the dependency pass writes, as install.sh does, so an update or
re-run keeps a ROCm torch chosen with UNSLOTH_FORCE_ROCM_TORCH or a ROCm pin."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from woa_ps_harness import (  # noqa: E402
    INSTALL_SRC,
    SETUP_SRC,
    _ps_copies,
    _ps_kv,
    _script,
    clear_env,
    functions,
    requires_pwsh,
    slice_between,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PACKAGE_ROOT / "studio"))
import install_manifest  # noqa: E402

_ENV = (
    "UNSLOTH_FORCE_ROCM_TORCH",
    "UNSLOTH_TORCH_BACKEND",
    "UNSLOTH_INSTALLER_TORCH_TAG",
)
_MANIFEST = install_manifest.MANIFEST_NAME
_PREVIOUS = install_manifest.PREVIOUS_MANIFEST_NAME
_MARKER = install_manifest.ROCM_TORCH_MARKER


@pytest.mark.parametrize(
    "name", ["Get-RecordedRocmTorchRequest", "Test-RocmTorchExplicitlyRequested"]
)
def test_the_two_installer_copies_are_pinned_equal(name):
    install_copy, setup_copy = _ps_copies(name)
    assert install_copy == setup_copy


def test_the_file_names_agree_with_install_manifest():
    for name in (_MANIFEST, _PREVIOUS, _MARKER):
        assert f'"{name}"' in INSTALL_SRC and f'"{name}"' in SETUP_SRC


_CASES = {
    "forced": {_MANIFEST: '{"rocm_torch_requested": true}'},
    "opt-out over a pinned rocm flavor": {
        _MANIFEST: '{"rocm_torch_requested": false, "expected_torch_tag": "rocm",'
        ' "expected_torch_tag_pinned": true}'
    },
    "string true": {_MANIFEST: '{"rocm_torch_requested": "true"}'},
    "number one": {_MANIFEST: '{"rocm_torch_requested": 1}'},
    "legacy rocm pin": {
        _MANIFEST: '{"expected_torch_tag": " ROCm6.4", "expected_torch_tag_pinned": true}'
    },
    "legacy pin as a string": {
        _MANIFEST: '{"expected_torch_tag": "rocm", "expected_torch_tag_pinned": "true"}'
    },
    "auto rocm": {_MANIFEST: '{"expected_torch_tag": "rocm"}'},
    "cuda pin": {_MANIFEST: '{"expected_torch_tag": "cu128", "expected_torch_tag_pinned": true}'},
    "manifest outranks the parked copy": {
        _MANIFEST: '{"expected_torch_tag": "cu128"}',
        _PREVIOUS: '{"rocm_torch_requested": true}',
    },
    "parked copy only": {_PREVIOUS: '{"rocm_torch_requested": true}'},
    "unreadable manifest falls to the parked copy": {
        _MANIFEST: "not json",
        _PREVIOUS: '{"rocm_torch_requested": true}',
    },
    "non-object manifest falls to the marker": {_MANIFEST: "[true]", _MARKER: ""},
    "empty manifest falls to the marker": {_MANIFEST: "", _MARKER: ""},
    "marker only": {_MARKER: ""},
    "manifest outranks the marker": {_MANIFEST: '{"rocm_torch_requested": false}', _MARKER: ""},
    "nothing": {},
}


@requires_pwsh
@pytest.mark.parametrize("files", list(_CASES.values()), ids = list(_CASES))
def test_the_powershell_reader_agrees_with_the_python_one(tmp_path, files):
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding = "utf-8")
    expected = install_manifest.recorded_rocm_torch_requested(tmp_path)
    kv = _ps_kv(
        _script(
            functions(SETUP_SRC, "Get-RecordedRocmTorchRequest"),
            f"Write-Output \"R=$(Get-RecordedRocmTorchRequest -VenvPath '{tmp_path}')\"",
        )
    )
    assert kv["R"] == str(expected)


@requires_pwsh
@pytest.mark.parametrize("manifest", ['{"no_torch": true}', '{"rocm_torch_requested": true}'])
def test_the_reader_survives_strict_mode_without_optional_keys(tmp_path, manifest):
    """setup.ps1 supports Set-StrictMode callers, where a missing property throws."""
    (tmp_path / _MANIFEST).write_text(manifest, encoding = "utf-8")
    kv = _ps_kv(
        _script(
            "Set-StrictMode -Version Latest",
            "$ErrorActionPreference = 'Stop'",
            functions(SETUP_SRC, "Get-RecordedRocmTorchRequest"),
            f"Write-Output \"R=$(Get-RecordedRocmTorchRequest -VenvPath '{tmp_path}')\"",
        )
    )
    assert kv["R"] == str(install_manifest.recorded_rocm_torch_requested(tmp_path))


@requires_pwsh
@pytest.mark.parametrize(
    "flag, recorded, backend, expected",
    [
        ("1", False, "", True),
        ("yes", False, "cuda", True),
        ("0", True, "", False),
        ("", True, "", True),
        ("  ", True, "", True),
        ("", True, "ROCm", True),
        ("", True, "cuda", False),
        ("", True, "cpu", False),
        ("", False, "", False),
    ],
)
@pytest.mark.parametrize("src", [INSTALL_SRC, SETUP_SRC], ids = ["install.ps1", "setup.ps1"])
def test_the_flag_outranks_the_record_and_a_named_backend_outranks_it(
    src, flag, recorded, backend, expected
):
    kv = _ps_kv(
        _script(
            clear_env(_ENV),
            f"$env:UNSLOTH_FORCE_ROCM_TORCH = '{flag}'" if flag else "",
            f"$env:UNSLOTH_TORCH_BACKEND = '{backend}'" if backend else "",
            f"$script:RocmTorchRecorded = ${str(recorded).lower()}",
            functions(src, "Test-RocmTorchExplicitlyRequested"),
            'Write-Output "R=$(Test-RocmTorchExplicitlyRequested)"',
        )
    )
    assert kv["R"] == str(expected)


@requires_pwsh
def test_an_unset_record_variable_reads_as_no_request():
    kv = _ps_kv(
        _script(
            clear_env(_ENV),
            "Set-StrictMode -Version Latest",
            functions(SETUP_SRC, "Test-RocmTorchExplicitlyRequested"),
            'Write-Output "R=$(Test-RocmTorchExplicitlyRequested)"',
        )
    )
    assert kv["R"] == "False"


def test_install_ps1_reads_the_record_before_moving_the_venv_aside():
    read = INSTALL_SRC.index(
        "$script:RocmTorchRecorded = Get-RecordedRocmTorchRequest -VenvPath $VenvDir"
    )
    moved = INSTALL_SRC.index("Start-StudioVenvRollback -ExistingDir $VenvDir", read)
    assert read < moved
    # Reset per run: under `irm | iex` the script scope is the caller's session.
    assert INSTALL_SRC.index("$script:RocmTorchRecorded = $false") < read


def test_setup_ps1_reads_the_record_before_using_it_and_before_dropping_the_manifest():
    read = SETUP_SRC.index(
        "$script:RocmTorchRecorded = Get-RecordedRocmTorchRequest -VenvPath $VenvDir"
    )
    assert read < SETUP_SRC.index("$script:ProbeAmdBesideNvidia = ")
    assert read < SETUP_SRC.index("install_manifest.remove_manifest()")


_HANDOFF = slice_between(
    INSTALL_SRC,
    "        # Hand a recorded ROCm choice to setup.ps1",
    "        # Windows on ARM: torchaudio pairing",
)


@requires_pwsh
@pytest.mark.parametrize(
    "tag, flag, recorded, expected",
    [
        ("rocm", "", True, "1"),
        ("cu128", "", True, ""),
        ("rocm", "0", True, "0"),
        ("rocm", "", False, ""),
    ],
    ids = ["recorded-rocm", "fell-to-cuda", "opt-out", "no-record"],
)
def test_install_ps1_hands_a_recorded_choice_to_setup(tag, flag, recorded, expected):
    kv = _ps_kv(
        _script(
            clear_env(_ENV),
            "function substep { param($m, $c) }",
            f"$env:UNSLOTH_INSTALLER_TORCH_TAG = '{tag}'",
            f"$env:UNSLOTH_FORCE_ROCM_TORCH = '{flag}'" if flag else "",
            f"$script:RocmTorchRecorded = ${str(recorded).lower()}",
            functions(INSTALL_SRC, "Test-RocmTorchExplicitlyRequested"),
            _HANDOFF,
            'Write-Output "F=$env:UNSLOTH_FORCE_ROCM_TORCH"',
        )
    )
    assert kv["F"] == expected


def test_install_ps1_restores_the_flag_after_setup():
    """Under `irm | iex` the handoff would otherwise stay set in the caller's session."""
    saved = INSTALL_SRC.index("$previousForceRocmTorch = $env:UNSLOTH_FORCE_ROCM_TORCH")
    handed = INSTALL_SRC.index('$env:UNSLOTH_FORCE_ROCM_TORCH = "1"', saved)
    restored = INSTALL_SRC.index("$env:UNSLOTH_FORCE_ROCM_TORCH = $previousForceRocmTorch", handed)
    assert "Remove-Item Env:UNSLOTH_FORCE_ROCM_TORCH" in INSTALL_SRC[restored : restored + 300]


def test_setup_ps1_records_the_request_on_its_fast_path():
    fast_path = slice_between(
        SETUP_SRC, 'step "python" "dependencies up to date"', "Invoke-HnswBackfill"
    )
    assert "--record-rocm-torch-request" in fast_path


@pytest.mark.parametrize(
    "no_torch, rocm, expected",
    [
        (False, True, "$env:UNSLOTH_FORCE_ROCM_TORCH = '1'; irm"),
        (True, True, "$env:UNSLOTH_NO_TORCH = '1'; irm"),
        (False, False, "  irm"),
    ],
)
def test_the_windows_reinstall_hint_carries_the_recorded_choice(
    monkeypatch, capsys, no_torch, rocm, expected
):
    sys.path.insert(0, str(PACKAGE_ROOT))
    from unsloth_cli.commands import studio

    manifest = types.SimpleNamespace(
        recorded_no_torch = lambda: no_torch,
        recorded_rocm_torch_requested = lambda: rocm,
    )
    deps = studio._studio_deps
    monkeypatch.setattr(deps, "running_outside_managed_venv", lambda *_a: False)
    monkeypatch.setattr(deps, "installed_metadata_conflicts", lambda **_k: [])
    monkeypatch.setattr(deps, "damaged_installed_files", lambda: ["torch/__init__.py"])
    monkeypatch.setattr(deps, "load_install_manifest_module", lambda: manifest)
    monkeypatch.setattr(studio.platform, "system", lambda: "Windows")
    monkeypatch.setattr(studio, "_STUDIO_HOME_IS_CUSTOM", False)
    with pytest.raises(BaseException):
        studio._fail_if_install_damaged()
    hint = next(
        line for line in capsys.readouterr().err.splitlines() if "install.ps1 | iex" in line
    )
    assert expected in hint
    if not rocm or no_torch:
        assert "UNSLOTH_FORCE_ROCM_TORCH" not in hint
