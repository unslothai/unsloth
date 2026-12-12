# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""UNSLOTH_FORCE_ROCM_TORCH=1 on a mixed NVIDIA+AMD host is remembered across update, Repair and re-install."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_rocm_torch_explicit_request import (  # noqa: E402,F401
    _MIXED_HOST,
    _NO_AMD_CARD,
    _STACK,
    _clean_env,
    _index_url,
    _mixed_host,
    _no_real_install,
    _shell_function,
    stack,
)

_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO / "studio"))
import install_manifest  # noqa: E402


def _venv(
    tmp_path: Path,
    *,
    remembered: bool = False,
    **keys,
) -> Path:
    """A venv root a previous install left: its manifest, and the marker when =1 was remembered."""
    install_manifest.write_manifest(root = tmp_path, req_root = tmp_path, **keys)
    install_manifest.set_rocm_torch_marker(remembered, tmp_path)
    return tmp_path


def _fresh_stack(monkeypatch, root: Path):
    """install_python_stack as an update in the venv at ``root`` imports it."""
    # conftest already points venv_root at a per-test directory; this test names its own.
    monkeypatch.setattr(sys.modules["install_manifest"], "venv_root", lambda: root)
    spec = importlib.util.spec_from_file_location("_unsloth_stack_vendor_record", _STACK)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "pip_install", lambda *a, **k: pytest.fail("reached an install"))
    return module


def _update_on_mixed_host(
    monkeypatch,
    tmp_path,
    *,
    env = None,
    **host,
):
    module = _fresh_stack(monkeypatch, tmp_path)
    _mixed_host(module, monkeypatch, request = False, torch = "2.11.0+rocm7.0", **host)
    if env is not None:
        monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", env)
    return module


def test_the_marker_round_trips(tmp_path):
    assert install_manifest.recorded_rocm_torch_requested(tmp_path) is False
    install_manifest.set_rocm_torch_marker(True, tmp_path)
    assert install_manifest.recorded_rocm_torch_requested(tmp_path) is True
    install_manifest.set_rocm_torch_marker(False, tmp_path)
    assert install_manifest.recorded_rocm_torch_requested(tmp_path) is False


def test_the_marker_outlives_every_manifest_copy(tmp_path):
    """Passes drop the manifest up front and setup.ps1 parks it before pip; neither touches this."""
    _venv(tmp_path, remembered = True, expected_torch_tag = "rocm")
    install_manifest.remove_manifest(tmp_path)
    install_manifest.consume_previous_manifest(tmp_path)
    assert install_manifest.recorded_rocm_torch_requested(tmp_path) is True


@pytest.mark.parametrize(
    "remembered, env, expected",
    [
        (False, "1", True),
        (True, "0", False),
        (True, None, True),
        (False, None, False),
        (True, " ", True),
    ],
    ids = ["force-one", "force-zero", "unset-keeps", "unset-none", "blank-keeps"],
)
def test_the_sync_remembers_only_what_the_variable_says(
    monkeypatch, tmp_path, remembered, env, expected
):
    _venv(tmp_path, remembered = remembered)
    module = _update_on_mixed_host(monkeypatch, tmp_path, env = env)
    module._sync_rocm_torch_marker()
    assert install_manifest.recorded_rocm_torch_requested(tmp_path) is expected


def test_an_update_keeps_a_remembered_rocm_torch(monkeypatch, tmp_path, capsys):
    _venv(tmp_path, remembered = True, expected_torch_tag = "rocm")
    module = _update_on_mixed_host(monkeypatch, tmp_path)
    assert module._rocm_torch_explicitly_requested() is True
    assert module._cuda_torch_needs_dependency_pass() is False
    module._ensure_cuda_torch()
    assert (
        "keeping ROCm torch (UNSLOTH_FORCE_ROCM_TORCH=1 from an earlier run"
        in capsys.readouterr().out
    )


def test_force_zero_switches_back_to_cuda(monkeypatch, tmp_path):
    _venv(tmp_path, remembered = True)
    module = _update_on_mixed_host(monkeypatch, tmp_path, env = "0")
    assert module._rocm_torch_explicitly_requested() is False
    assert module._cuda_torch_needs_dependency_pass() is True


def test_a_named_cuda_backend_outranks_the_remembered_flag(monkeypatch, tmp_path):
    _venv(tmp_path, remembered = True)
    module = _update_on_mixed_host(monkeypatch, tmp_path, backend = "cuda")
    assert module._rocm_torch_explicitly_requested() is False
    assert module._cuda_torch_needs_dependency_pass() is True


def test_a_remembered_flag_without_its_amd_card_falls_back_to_cuda(monkeypatch, tmp_path):
    _venv(tmp_path, remembered = True)
    module = _update_on_mixed_host(monkeypatch, tmp_path, rocm_gpu = False, archs = [])
    assert module._cuda_torch_needs_dependency_pass() is True


@pytest.mark.parametrize(
    "keys",
    [
        dict(expected_torch_tag = "rocm"),
        dict(expected_torch_tag = "rocm", expected_torch_tag_pinned = True),
    ],
    ids = ["auto-rocm", "rocm-pin"],
)
def test_without_the_flag_rocm_on_nvidia_is_still_repaired(monkeypatch, tmp_path, keys):
    """The KFD-poisoned venv this repair exists for; a past index pin names a wheel family, not a preference (#10450)."""
    _venv(tmp_path, **keys)
    module = _update_on_mixed_host(monkeypatch, tmp_path)
    assert module._rocm_torch_explicitly_requested() is False
    assert module._cuda_torch_needs_dependency_pass() is True


def test_a_pure_nvidia_host_is_unchanged(monkeypatch, tmp_path):
    _venv(tmp_path, expected_torch_tag = "cu130")
    module = _fresh_stack(monkeypatch, tmp_path)
    _mixed_host(module, monkeypatch, request = False, rocm_gpu = False, archs = [])
    # A cu130 wheel reports torch.version.cuda; left empty it reads as CPU and the real driver repairs it.
    monkeypatch.setattr(
        module, "_probe_torch_runtime", lambda *a, **k: (True, True, "2.13.0+cu130", "", "13.0")
    )
    monkeypatch.setattr(module, "_host_compute_sms", lambda: [89])
    assert module._rocm_torch_explicitly_requested() is False
    assert module._cuda_torch_needs_dependency_pass() is False


def test_the_pass_and_the_fast_path_both_sync_the_marker():
    stack_text = _STACK.read_text(encoding = "utf-8")
    pass_start = stack_text.index("def install_python_stack()")
    assert stack_text.index("    _sync_rocm_torch_marker()\n", pass_start)
    setup_text = (_REPO / "studio" / "setup.sh").read_text(encoding = "utf-8")
    fast_path = setup_text.index('step "python" "dependencies up to date"')
    assert setup_text.index("--record-rocm-torch-request", fast_path) < setup_text.index(
        "_hnsw_backfill", fast_path
    )


def test_a_rerun_selects_rocm_from_the_remembered_flag(stack):
    out = _index_url("_ROCM_TORCH_RECORDED=true", _MIXED_HOST)
    assert "rocm" in out or "gfx" in out, out


@pytest.mark.parametrize(
    "env, host",
    [
        ("UNSLOTH_FORCE_ROCM_TORCH=0 _ROCM_TORCH_RECORDED=true", _MIXED_HOST),
        ("UNSLOTH_TORCH_BACKEND=cuda _ROCM_TORCH_RECORDED=true", _MIXED_HOST),
        ("_ROCM_TORCH_RECORDED=true", _NO_AMD_CARD),
        ("_ROCM_TORCH_RECORDED=false", _MIXED_HOST),
    ],
    ids = ["force-zero", "named-cuda-backend", "no-amd-card", "nothing-remembered"],
)
def test_a_rerun_selects_cuda(stack, env, host):
    out = _index_url(env, host)
    assert "rocm" not in out and "gfx" not in out, out


def test_install_sh_carries_the_marker_into_the_replacement_venv():
    """Read before the old venv moves aside, written into the new one before setup, whatever index or pin
    this run picked: only UNSLOTH_FORCE_ROCM_TORCH=0 clears it."""
    text = (_REPO / "install.sh").read_text(encoding = "utf-8")
    marker = install_manifest.ROCM_TORCH_MARKER
    read = text.index(f'[ -f "$VENV_DIR/{marker}" ]')
    moved = text.index('_start_studio_venv_replacement "$VENV_DIR"; then')
    carried = text.index(f': > "$VENV_DIR/{marker}"')
    assert read < moved < carried < text.index('bash "$SETUP_SH"', carried)
    assert "_torch_index_pinned" not in text[carried - 300 : carried]
    assert "export UNSLOTH_FORCE_ROCM_TORCH=1" not in text
