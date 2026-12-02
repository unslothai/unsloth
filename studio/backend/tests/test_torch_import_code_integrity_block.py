# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A torch import that Smart App Control refused is not a GPU driver problem (#20702)."""

from __future__ import annotations

import sys

import pytest

import utils.hardware.hardware as hw

_BLOCKED = (
    r"C:\Users\x\.unsloth\studio\unsloth_studio\Lib\site-packages\numpy\linalg"
    r"\_umath_linalg.cp313-win_arm64.pyd"
)
_SAC_TEXT = (
    "DLL load failed while importing _umath_linalg: "
    "An Application Control policy has blocked this file."
)


def _sac_import_error() -> ImportError:
    # What CPython's DLL loader raises: name and path are set on the error.
    return ImportError(_SAC_TEXT, name = "numpy.linalg._umath_linalg", path = _BLOCKED)


class _RefuseTorch:
    """A meta path finder that fails ``import torch`` with ``error``."""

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
    monkeypatch.setattr(hw, "TORCH_IMPORT_BLOCK", None)
    monkeypatch.setattr(hw, "TORCH_IMPORT_ERROR", None)
    monkeypatch.setattr(hw, "_TORCH_IMPORT_FAILED_EPOCH", None)
    monkeypatch.setattr(hw, "_CHAT_ONLY_HINT", None)


@pytest.fixture
def refused_torch(monkeypatch):
    """``import torch`` raises whatever the test sets on the returned finder."""
    import utils.torch_warmup as torch_warmup

    # The real purge would evict this process's own torch submodules.
    monkeypatch.setattr(torch_warmup, "purge_partial_import", lambda *_a, **_k: None)
    monkeypatch.delitem(sys.modules, "torch", raising = False)
    finder = _RefuseTorch(_sac_import_error())
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    return finder


def test_a_refused_numpy_extension_is_recorded_with_its_file(refused_torch):
    assert hw._has_torch() is False
    assert hw.TORCH_IMPORT_ERROR is not None
    reason, blocked, exact_file = hw.TORCH_IMPORT_BLOCK
    assert blocked == _BLOCKED and exact_file is True

    hint = hw.torch_import_block_hint()
    assert hint.startswith("Windows blocked part of Unsloth's PyTorch environment")
    assert f"The blocked file is {_BLOCKED}." in hint
    assert "If Smart App Control is on" in hint
    assert "managed by an administrator" in hint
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
    assert hw.TORCH_IMPORT_BLOCK is not None
    assert hw.TORCH_IMPORT_BLOCK[1] == _BLOCKED


def test_a_refusal_that_names_no_file_points_at_the_environment(refused_torch, monkeypatch):
    refused_torch.error = OSError(
        22, "An Application Control policy has blocked this file", None, 4551
    )
    monkeypatch.setattr(hw, "_python_env_site_packages", lambda: r"C:\venv\Lib\site-packages")

    assert hw._has_torch() is False
    assert hw.TORCH_IMPORT_BLOCK[1:] == (r"C:\venv\Lib\site-packages", False)
    assert r"The blocked file is under C:\venv\Lib\site-packages." in hw.torch_import_block_hint()


def test_an_ordinary_broken_import_is_not_called_a_policy_block(refused_torch):
    refused_torch.error = ImportError(
        "DLL load failed while importing _C: The specified module could not be found.",
        name = "torch._C",
    )

    assert hw._has_torch() is False
    assert hw.TORCH_IMPORT_ERROR is not None
    assert hw.TORCH_IMPORT_BLOCK is None
    assert hw.torch_import_block_hint() is None


def test_a_later_clean_import_clears_the_block(refused_torch, monkeypatch):
    assert hw._has_torch() is False
    assert hw.TORCH_IMPORT_BLOCK is not None

    monkeypatch.setattr(sys, "meta_path", [f for f in sys.meta_path if f is not refused_torch])
    monkeypatch.setitem(sys.modules, "torch", type(sys)("torch"))
    assert hw._has_torch() is True
    assert hw.TORCH_IMPORT_BLOCK is None


@pytest.fixture
def blocked_nvidia_host(monkeypatch):
    """torch_cuda_unavailable from a refused import, with a real NVIDIA card in the inventory."""
    monkeypatch.setattr(hw, "TORCH_IMPORT_BLOCK", (hw_reason(), _BLOCKED, True))
    monkeypatch.setattr(
        hw,
        "torch_build_snapshot",
        lambda **_kw: {"reason": "torch_cuda_unavailable", "usable": False, "unknown": False},
    )
    card = {"vendor": "nvidia", "name": "NVIDIA RTX Spark N1X", "index": 0}
    monkeypatch.setattr(
        hw,
        "get_physical_gpu_inventory",
        lambda **_kw: {"devices": [card], "sources": ["nvidia-smi"]},
    )
    monkeypatch.setattr(hw, "_devices_that_can_establish_a_mismatch", lambda devices: devices)
    monkeypatch.setattr(hw, "_reported_torch_label", lambda *_a: "2.15.0+cu135")
    monkeypatch.setattr(hw, "CHAT_ONLY_MISMATCH_VENDORS", ["nvidia"])


def hw_reason() -> str:
    from utils.code_integrity import code_integrity_block_reason
    return code_integrity_block_reason(_sac_import_error())


def test_the_resources_tab_gets_the_block_instead_of_the_driver_advice(blocked_nvidia_host):
    mismatch = hw._torch_gpu_mismatch_report()["mismatch"]
    assert mismatch["reason"] == "torch_cuda_unavailable"
    assert mismatch["torch_version"] == "2.15.0+cu135"
    assert _BLOCKED in mismatch["permission_hint"]
    # The frontend drops its "Check the GPU driver, or repair the installation" line on this flag.
    assert mismatch["permission_hint_only"] is True


def test_train_export_and_video_name_the_block(blocked_nvidia_host):
    hw._record_chat_only_hint("torch_cuda_unavailable", "2.15.0+cu135")
    train_hint = hw.chat_only_permission_hint("torch_cuda_unavailable", "2.15.0+cu135")
    assert train_hint is not None and _BLOCKED in train_hint

    message = hw._gpu_present_but_unusable_message(
        "export", ("torch_cuda_unavailable", "2.15.0+cu135")
    )
    assert message.startswith("This host has a GPU, but export cannot use it.")
    assert _BLOCKED in message
    assert "driver or runtime mismatch" not in message
    assert "Repair installation" not in message


def test_without_a_block_the_driver_advice_is_unchanged(blocked_nvidia_host, monkeypatch):
    monkeypatch.setattr(hw, "TORCH_IMPORT_BLOCK", None)

    mismatch = hw._torch_gpu_mismatch_report()["mismatch"]
    assert mismatch["permission_hint"] is None
    assert mismatch["permission_hint_only"] is False
    message = hw._gpu_present_but_unusable_message(
        "export", ("torch_cuda_unavailable", "2.15.0+cu135")
    )
    assert "driver or runtime mismatch" in message
