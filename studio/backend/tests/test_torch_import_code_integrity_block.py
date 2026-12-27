# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys

import pytest

import utils.hardware.hardware as hw

_EXTENSION = "_umath_linalg.cp313-win_arm64.pyd"
_EXTENSION_PATH = (
    r"C:\Users\x\.unsloth\studio\unsloth_studio\Lib\site-packages\numpy\linalg" "\\" + _EXTENSION
)
_SAC_TEXT = (
    "DLL load failed while importing _umath_linalg: "
    "An Application Control policy has blocked this file."
)


def _sac_import_error() -> ImportError:
    return ImportError(_SAC_TEXT, name = "_umath_linalg", path = _EXTENSION_PATH)


class _RefuseTorch:
    def __init__(self, error: BaseException):
        self.error = error

    def find_spec(
        self,
        name,
        path = None,
        target = None,
    ):
        if name == "torch":
            raise self.error
        return None


@pytest.fixture(autouse = True)
def _clean_globals(monkeypatch):
    monkeypatch.setattr(hw, "_TORCH_IMPORT_BLOCK_HINT", None, raising = False)
    monkeypatch.setattr(hw, "TORCH_IMPORT_ERROR", None)
    monkeypatch.setattr(hw, "_TORCH_IMPORT_FAILED_EPOCH", None)
    monkeypatch.setattr(hw, "_CHAT_ONLY_HINT", None)


@pytest.fixture
def refused_torch(monkeypatch):
    import utils.torch_warmup as torch_warmup

    monkeypatch.setattr(hw.platform, "system", lambda: "Windows")
    monkeypatch.setattr(torch_warmup, "purge_partial_import", lambda *_a, **_k: None)
    monkeypatch.delitem(sys.modules, "torch", raising = False)
    finder = _RefuseTorch(_sac_import_error())
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    return finder


def test_a_refused_numpy_extension_is_recorded_with_its_file(refused_torch):
    assert hw._has_torch() is False
    assert hw.TORCH_IMPORT_ERROR is not None
    hint = hw._TORCH_IMPORT_BLOCK_HINT
    assert hint.startswith("PyTorch could not start.")
    assert f"while loading {_EXTENSION}" in hint
    assert _EXTENSION_PATH not in hint
    assert "Smart App Control or an Application Control policy" in hint
    assert "Code Integrity log" in hint
    assert "driver" not in hint


def test_a_refusal_wrapped_by_torch_is_still_found(refused_torch):
    try:
        raise _sac_import_error()
    except ImportError as inner:
        try:
            raise RuntimeError("Failed to load PyTorch C extensions") from inner
        except RuntimeError as outer:
            refused_torch.error = outer

    assert hw._has_torch() is False
    assert _EXTENSION in hw._TORCH_IMPORT_BLOCK_HINT


def test_a_refusal_without_a_path_points_to_event_viewer(refused_torch):
    refused_torch.error = OSError(
        22, "An Application Control policy has blocked this file", None, 4551
    )
    assert hw._has_torch() is False
    assert "Code Integrity log" in hw._TORCH_IMPORT_BLOCK_HINT
    assert "while loading" not in hw._TORCH_IMPORT_BLOCK_HINT


def test_an_ordinary_broken_import_is_not_called_a_policy_block(refused_torch):
    refused_torch.error = ImportError(
        "DLL load failed while importing _C: The specified module could not be found.",
        name = "torch._C",
    )

    assert hw._has_torch() is False
    assert hw.TORCH_IMPORT_ERROR is not None
    assert hw._TORCH_IMPORT_BLOCK_HINT is None


def test_a_later_clean_import_clears_the_block(refused_torch, monkeypatch):
    assert hw._has_torch() is False
    assert hw._TORCH_IMPORT_BLOCK_HINT is not None

    monkeypatch.setattr(sys, "meta_path", [f for f in sys.meta_path if f is not refused_torch])
    monkeypatch.setitem(sys.modules, "torch", type(sys)("torch"))
    assert hw._has_torch() is True
    assert hw._TORCH_IMPORT_BLOCK_HINT is None


@pytest.fixture
def nvidia_host(monkeypatch, refused_torch):
    card = {"vendor": "nvidia", "name": "NVIDIA RTX Spark N1X", "index": 0}
    monkeypatch.setattr(
        hw,
        "get_physical_gpu_inventory",
        lambda **_kw: {"devices": [card], "sources": ["nvidia-smi"]},
    )
    monkeypatch.setattr(hw, "_vendors_masked_off", lambda **_kw: set())
    monkeypatch.setattr(hw, "_expected_cpu_flavor_was_chosen", lambda: False)
    monkeypatch.setattr(hw, "_installed_torch_label_on_disk", lambda: "2.15.0+cu135")
    for attr in (
        "DEVICE",
        "CHAT_ONLY",
        "CHAT_ONLY_REASON",
        "CHAT_ONLY_DETAIL",
        "DETECTION_GENERATION",
        "CHAT_ONLY_MISMATCH_VENDORS",
        "_CPU_TRAINING_REASON",
        "_torch_build_snapshot_cache",
    ):
        monkeypatch.setattr(hw, attr, getattr(hw, attr))
    return refused_torch


def test_the_resources_tab_gets_the_block_instead_of_the_driver_advice(nvidia_host):
    assert hw.detect_hardware() == hw.DeviceType.CPU
    mismatch = hw._torch_gpu_mismatch_report()["mismatch"]
    assert mismatch["reason"] == "torch_cuda_unavailable"
    assert mismatch["torch_version"] == "2.15.0+cu135"
    assert _EXTENSION in mismatch["permission_hint"]
    assert mismatch["permission_hint_only"] is True


def test_train_export_video_and_startup_log_explain_the_block(nvidia_host, monkeypatch):
    warnings = []
    monkeypatch.setattr(hw.logger, "warning", lambda msg, *args: warnings.append(msg % args))
    hw.detect_hardware()
    verdict = hw.current_chat_only_verdict()
    train_hint = hw.chat_only_permission_hint(*verdict)
    assert train_hint is not None and _EXTENSION in train_hint
    assert any(train_hint in warning for warning in warnings)
    assert all("Repair the installation" not in warning for warning in warnings)

    for feature in ("export", "video"):
        message = hw._gpu_present_but_unusable_message(feature, verdict)
        assert message.startswith(f"This host has a GPU, but {feature} cannot use it.")
        assert train_hint in message


def test_without_a_block_the_driver_advice_is_unchanged(nvidia_host):
    nvidia_host.error = ImportError("DLL load failed: The specified module could not be found.")
    hw.detect_hardware()
    mismatch = hw._torch_gpu_mismatch_report()["mismatch"]
    assert mismatch["permission_hint"] is None
    assert mismatch["permission_hint_only"] is False
    message = hw._gpu_present_but_unusable_message(
        "export", ("torch_cuda_unavailable", "2.15.0+cu135")
    )
    assert "driver or runtime mismatch" in message
