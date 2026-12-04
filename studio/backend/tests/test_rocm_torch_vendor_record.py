# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A ROCm torch chosen on a mixed NVIDIA+AMD host survives update, Repair and an install.sh re-run."""

from __future__ import annotations

import importlib.util
import json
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


def _venv(tmp_path: Path, **keys) -> Path:
    """A venv root holding a manifest a previous install wrote."""
    install_manifest.write_manifest(root = tmp_path, req_root = tmp_path, **keys)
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


_FORCED = dict(expected_torch_tag = "rocm", rocm_torch_requested = True)
_LEGACY_PIN = dict(expected_torch_tag = "rocm", expected_torch_tag_pinned = True)


def test_the_key_round_trips(tmp_path):
    assert install_manifest.recorded_rocm_torch_requested(_venv(tmp_path, **_FORCED)) is True
    assert install_manifest.read_manifest(tmp_path)["rocm_torch_requested"] is True


@pytest.mark.parametrize("value", [False, None])
def test_no_request_reads_false(tmp_path, value):
    _venv(tmp_path, expected_torch_tag = "rocm", rocm_torch_requested = value)
    assert install_manifest.read_manifest(tmp_path).get("rocm_torch_requested") is value
    assert install_manifest.recorded_rocm_torch_requested(tmp_path) is False


def test_a_pinned_rocm_flavor_from_an_older_manifest_counts(tmp_path):
    assert install_manifest.recorded_rocm_torch_requested(_venv(tmp_path, **_LEGACY_PIN)) is True


def test_an_auto_selected_rocm_flavor_is_not_a_request(tmp_path):
    """A pure AMD host gets ROCm by detection; that is no choice to keep."""
    assert (
        install_manifest.recorded_rocm_torch_requested(_venv(tmp_path, expected_torch_tag = "rocm"))
        is False
    )


def test_an_update_killed_mid_pass_keeps_the_choice(tmp_path):
    _venv(tmp_path, **_FORCED)
    install_manifest.remove_manifest(tmp_path)
    assert install_manifest.read_manifest(tmp_path) is None
    assert install_manifest.recorded_rocm_torch_requested(tmp_path) is True


def test_extras_cannot_forge_the_key(tmp_path):
    _venv(tmp_path, extra = {"rocm_torch_requested": True})
    assert install_manifest.recorded_rocm_torch_requested(tmp_path) is False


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


@pytest.mark.parametrize("record", [_FORCED, _LEGACY_PIN], ids = ["forced", "rocm-pin"])
def test_an_update_keeps_a_recorded_rocm_torch(monkeypatch, tmp_path, capsys, record):
    _venv(tmp_path, **record)
    module = _update_on_mixed_host(monkeypatch, tmp_path)
    assert module._rocm_torch_explicitly_requested() is True
    assert module._cuda_torch_needs_dependency_pass() is False
    module._ensure_cuda_torch()
    assert "keeping ROCm torch, recorded at install" in capsys.readouterr().out


def test_force_zero_switches_back_to_cuda(monkeypatch, tmp_path):
    _venv(tmp_path, **_FORCED)
    module = _update_on_mixed_host(monkeypatch, tmp_path, env = "0")
    assert module._rocm_torch_explicitly_requested() is False
    assert module._cuda_torch_needs_dependency_pass() is True


def test_force_zero_outlasts_a_pinned_rocm_flavor_carried_forward(monkeypatch, tmp_path):
    _venv(tmp_path, **_LEGACY_PIN)
    module = _update_on_mixed_host(monkeypatch, tmp_path, env = "0")
    tag = module._recordable_torch_flavor_tag(module._expected_torch_flavor_tag())
    assert tag == "rocm" and module._expected_torch_flavor_was_pinned(tag)
    monkeypatch.setattr(module, "_resident_torch_flavor_tag", lambda: "cu130")
    _venv(
        tmp_path,
        expected_torch_tag = tag,
        expected_torch_tag_pinned = True,
        rocm_torch_requested = module._rocm_torch_request_to_record(),
    )
    assert install_manifest.recorded_rocm_torch_requested(tmp_path) is False
    assert _recorded_by_shell(tmp_path) == "false"


@pytest.mark.parametrize(
    "record, env, expected",
    [(_FORCED, None, True), (_FORCED, "0", False), ({}, None, False)],
    ids = ["forced", "force-zero", "none"],
)
def test_a_failed_pass_keeps_the_request_in_the_marker(
    monkeypatch, tmp_path, record, env, expected
):
    _venv(tmp_path, **record)
    module = _update_on_mixed_host(monkeypatch, tmp_path, env = env)
    # What the pass does before its dependency steps; a failure after this writes no manifest.
    install_manifest.remove_manifest(tmp_path)
    install_manifest.consume_previous_manifest(tmp_path)
    install_manifest.set_rocm_torch_marker(module._rocm_torch_request_to_carry(), tmp_path)
    assert install_manifest.recorded_rocm_torch_requested(tmp_path) is expected
    assert _recorded_by_shell(tmp_path) == str(expected).lower()


def test_a_manifest_outranks_the_marker(tmp_path):
    install_manifest.set_rocm_torch_marker(True, tmp_path)
    _venv(tmp_path, expected_torch_tag = "cu130", rocm_torch_requested = False)
    assert install_manifest.recorded_rocm_torch_requested(tmp_path) is False
    assert _recorded_by_shell(tmp_path) == "false"


def test_the_pass_writes_the_marker_after_dropping_the_manifest():
    text = _STACK.read_text(encoding = "utf-8")
    removed = text.index("if install_manifest.remove_manifest():")
    assert removed < text.index(
        "install_manifest.set_rocm_torch_marker(_rocm_torch_request_to_carry())"
    )


@pytest.mark.parametrize(
    "env, pin, expected",
    [("1", None, True), (None, "rocm7.0", True), (None, None, False)],
    ids = ["forced", "rocm-pin", "unset"],
)
def test_the_fast_path_records_an_explicit_request(monkeypatch, tmp_path, env, pin, expected):
    """An AMD install auto-detected before the NVIDIA card arrived: no repair, so no pass runs."""
    _venv(tmp_path, expected_torch_tag = "rocm", rocm_torch_requested = False)
    # A ROCm pin sets _TORCH_BACKEND at import; the helper's default "" would not.
    backend = "rocm" if pin else ""
    module = _update_on_mixed_host(monkeypatch, tmp_path, env = env, pin = pin, backend = backend)
    if expected:
        assert module._cuda_torch_needs_dependency_pass() is False
    assert module._record_rocm_torch_request_on_fast_path() is expected
    assert install_manifest.recorded_rocm_torch_requested(tmp_path) is expected


def test_setup_sh_records_the_request_on_its_fast_path():
    text = (_REPO / "studio" / "setup.sh").read_text(encoding = "utf-8")
    fast_path = text.index('step "python" "dependencies up to date"')
    assert text.index("--record-rocm-torch-request", fast_path) < text.index(
        "_hnsw_backfill", fast_path
    )


def test_an_auto_rocm_pass_keeps_an_opt_out_over_a_carried_forward_pin(monkeypatch, tmp_path):
    """FORCE=0 left rocm/pinned in the manifest; NVIDIA unplugged, the pass auto-installs ROCm."""
    _venv(tmp_path, **_LEGACY_PIN, rocm_torch_requested = False)
    module = _update_on_mixed_host(monkeypatch, tmp_path, nvidia = False)
    assert module._expected_torch_flavor_was_pinned("rocm") is True
    assert module._rocm_torch_request_to_record() is False


def test_a_legacy_pin_without_the_key_is_still_recorded(monkeypatch, tmp_path):
    _venv(tmp_path, **_LEGACY_PIN)
    module = _update_on_mixed_host(monkeypatch, tmp_path)
    assert module._rocm_torch_request_to_record() is True


def test_a_named_cuda_backend_outranks_the_record(monkeypatch, tmp_path):
    _venv(tmp_path, **_FORCED)
    module = _update_on_mixed_host(monkeypatch, tmp_path, backend = "cuda")
    assert module._rocm_torch_explicitly_requested() is False
    assert module._cuda_torch_needs_dependency_pass() is True


def test_an_unimportable_rocm_torch_keeps_the_record(monkeypatch, tmp_path):
    """A HIP load failure leaves the wheel on disk; that is no evidence the AMD choice went away."""
    _venv(tmp_path, **_FORCED)
    module = _update_on_mixed_host(monkeypatch, tmp_path, env = "1")
    monkeypatch.setattr(module, "_probe_torch_runtime", lambda *a, **k: (True, False, None, "", ""))
    monkeypatch.setattr(module, "_installed_torch_label_on_disk", lambda: "2.11.0+rocm7.0")
    assert module._rocm_torch_request_to_record() is True


def test_a_fast_path_record_outlives_losing_every_manifest_copy(tmp_path):
    """setup.ps1 drops the manifest before pip; a resumed update can consume the only parked copy."""
    _venv(tmp_path, expected_torch_tag = "rocm", rocm_torch_requested = False)
    assert install_manifest.record_rocm_torch_requested(True, tmp_path) is True
    install_manifest.remove_manifest(tmp_path)
    install_manifest.consume_previous_manifest(tmp_path)
    assert install_manifest.recorded_rocm_torch_requested(tmp_path) is True
    assert _recorded_by_shell(tmp_path) == "true"


def test_writing_a_false_record_clears_the_marker(tmp_path):
    _venv(tmp_path, **_FORCED)
    _venv(tmp_path, expected_torch_tag = "cu130", rocm_torch_requested = False)
    install_manifest.remove_manifest(tmp_path)
    install_manifest.consume_previous_manifest(tmp_path)
    assert install_manifest.recorded_rocm_torch_requested(tmp_path) is False


def test_a_record_whose_amd_card_is_gone_is_ignored(monkeypatch, tmp_path):
    _venv(tmp_path, **_FORCED)
    module = _update_on_mixed_host(monkeypatch, tmp_path, rocm_gpu = False, archs = [])
    assert module._cuda_torch_needs_dependency_pass() is True


def test_no_record_still_repairs_rocm_on_nvidia(monkeypatch, tmp_path):
    """The KFD-poisoned venv this repair exists for: ROCm torch nobody asked for."""
    _venv(tmp_path, expected_torch_tag = "rocm")
    module = _update_on_mixed_host(monkeypatch, tmp_path)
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


@pytest.mark.parametrize(
    "env, pin, resident, expected",
    [
        ("1", None, "2.11.0+rocm7.0", True),
        ("1", None, "2.11.0+cu130", False),  # the request found no AMD card and fell to CUDA
        ("0", None, "2.11.0+rocm7.0", False),
        (None, "rocm7.0", "2.11.0+rocm7.0", True),
        (None, None, "2.11.0+rocm7.0", False),
    ],
    ids = ["forced", "forced-fell-to-cuda", "force-zero", "rocm-pin", "auto-rocm"],
)
def test_the_pass_records_only_a_deliberate_resident_rocm(
    stack, monkeypatch, env, pin, resident, expected
):
    _mixed_host(stack, monkeypatch, request = False, torch = resident, pin = pin)
    monkeypatch.setattr(stack, "_RECORDED_ROCM_TORCH_REQUESTED", False)
    monkeypatch.setattr(stack, "_RECORDED_TORCH_TAG_PINNED", False)
    if env is not None:
        monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", env)
    assert stack._rocm_torch_request_to_record() is expected


def test_the_pass_carries_the_record_forward(stack, monkeypatch):
    _mixed_host(stack, monkeypatch, request = False, torch = "2.11.0+rocm7.0")
    monkeypatch.setattr(stack, "_RECORDED_ROCM_TORCH_REQUESTED", True)
    assert stack._rocm_torch_request_to_record() is True


def _recorded_by_shell(root: Path) -> str:
    script = "\n".join(
        [_shell_function("_recorded_rocm_torch_request"), f"_recorded_rocm_torch_request '{root}'"]
    )
    return subprocess.run(
        ["bash", "-c", script], capture_output = True, text = True, env = _clean_env()
    ).stdout.strip()


@pytest.mark.parametrize(
    "keys, expected",
    [
        (_FORCED, "true"),
        (_LEGACY_PIN, "true"),
        (dict(expected_torch_tag = "rocm"), "false"),
        (dict(expected_torch_tag = "cu130", expected_torch_tag_pinned = True), "false"),
        (dict(_LEGACY_PIN, rocm_torch_requested = False), "false"),
    ],
    ids = ["forced", "rocm-pin", "auto-rocm", "cuda-pin", "rocm-pin-opted-out"],
)
def test_the_shell_reader_agrees_with_the_python_one(tmp_path, keys, expected):
    _venv(tmp_path, **keys)
    assert _recorded_by_shell(tmp_path) == expected
    assert str(install_manifest.recorded_rocm_torch_requested(tmp_path)).lower() == expected


def test_the_shell_reader_reads_the_parked_copy_and_no_manifest(tmp_path):
    assert _recorded_by_shell(tmp_path) == "false"
    _venv(tmp_path, **_FORCED)
    install_manifest.remove_manifest(tmp_path)
    assert _recorded_by_shell(tmp_path) == "true"


def test_a_rerun_selects_rocm_from_the_record(stack):
    out = _index_url("_ROCM_TORCH_RECORDED=true", _MIXED_HOST)
    assert "rocm" in out or "gfx" in out, out


def test_a_rerun_with_force_zero_selects_cuda_over_the_record(stack):
    out = _index_url("UNSLOTH_FORCE_ROCM_TORCH=0 _ROCM_TORCH_RECORDED=true", _MIXED_HOST)
    assert "rocm" not in out and "gfx" not in out, out


def test_a_rerun_with_a_named_cuda_backend_selects_cuda_over_the_record(stack):
    out = _index_url("UNSLOTH_TORCH_BACKEND=cuda _ROCM_TORCH_RECORDED=true", _MIXED_HOST)
    assert "rocm" not in out and "gfx" not in out, out


def test_a_rerun_with_the_record_but_no_amd_card_selects_cuda(stack):
    out = _index_url("_ROCM_TORCH_RECORDED=true", _NO_AMD_CARD)
    assert "rocm" not in out and "gfx" not in out, out


def test_install_sh_reads_the_record_before_moving_the_venv_aside():
    """The venv moves aside before the index is picked, so the fresh pass needs the env handover."""
    text = (_REPO / "install.sh").read_text(encoding = "utf-8")
    read = text.index('_ROCM_TORCH_RECORDED=$(_recorded_rocm_torch_request "$VENV_DIR")')
    moved = text.index('_start_studio_venv_replacement "$VENV_DIR"; then')
    picked = text.index("TORCH_INDEX_URL=$(get_torch_index_url)")
    handover = text.index("export UNSLOTH_FORCE_ROCM_TORCH=1")
    assert read < moved < picked < handover


def test_the_manifest_names_agree_with_install_sh():
    text = (_REPO / "install.sh").read_text(encoding = "utf-8")
    assert install_manifest.MANIFEST_NAME in text
    assert install_manifest.PREVIOUS_MANIFEST_NAME in text
    assert json.dumps("rocm_torch_requested") in text
    assert f'"$1/{install_manifest.ROCM_TORCH_MARKER}"' in text
