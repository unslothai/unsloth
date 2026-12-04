# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Windows half of #12248: install.ps1 and setup.ps1 read the marker the dependency pass writes for
UNSLOTH_FORCE_ROCM_TORCH=1, as install.sh does, so an update or re-run keeps that ROCm torch."""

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

_READ = (
    "$script:RocmTorchRecorded = Test-Path -LiteralPath "
    '(Join-Path $VenvDir ".unsloth-rocm-torch-requested") -PathType Leaf'
)

_ENV = (
    "UNSLOTH_FORCE_ROCM_TORCH",
    "UNSLOTH_TORCH_BACKEND",
    "UNSLOTH_INSTALLER_TORCH_TAG",
)


def test_the_two_installer_copies_are_pinned_equal():
    install_copy, setup_copy = _ps_copies("Test-RocmTorchExplicitlyRequested")
    assert install_copy == setup_copy


def test_both_installers_read_the_marker_the_pass_writes():
    for src in (INSTALL_SRC, SETUP_SRC):
        assert f'"{install_manifest.ROCM_TORCH_MARKER}"' in src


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
    read = INSTALL_SRC.index(_READ)
    moved = INSTALL_SRC.index("Start-StudioVenvRollback -ExistingDir $VenvDir", read)
    assert read < moved
    # Reset per run: under `irm | iex` the script scope is the caller's session.
    assert INSTALL_SRC.index("$script:RocmTorchRecorded = $false") < read


def test_setup_ps1_reads_the_marker_before_using_it():
    assert SETUP_SRC.index(_READ) < SETUP_SRC.index("$script:ProbeAmdBesideNvidia = ")


_HANDOFF = slice_between(
    INSTALL_SRC,
    "        # Hand a remembered UNSLOTH_FORCE_ROCM_TORCH=1 to setup.ps1",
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
def test_install_ps1_hands_a_remembered_flag_to_setup(tag, flag, recorded, expected):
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


def test_setup_ps1_syncs_the_marker_on_its_fast_path():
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
def test_the_windows_reinstall_hint_carries_the_remembered_flag(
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
