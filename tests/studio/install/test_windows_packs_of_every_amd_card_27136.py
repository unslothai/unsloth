# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""On Windows each AMD GPU architecture needs its own kernel pack, so a PC with two different cards needs two (#27136)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

MODULE_PATH = Path(__file__).resolve().parents[3] / "studio" / "install_python_stack.py"
SPEC = importlib.util.spec_from_file_location("studio_install_python_stack_27136", MODULE_PATH)
stack = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = stack
SPEC.loader.exec_module(stack)

# The PC of the report, in WMI's order. torch lists the RX 7600M XT first.
REPORTED = [
    "AMD Radeon RX 6950 XT",
    "AMD Radeon RX 7600M XT",
    "AMD Radeon(TM) Graphics",
]


@pytest.fixture
def pc(monkeypatch, tmp_path):
    for var in (
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "HIP_PATH",
        "ROCM_PATH",
        "UNSLOTH_ROCM_GFX_ARCH",
        "UNSLOTH_ROCM_TORCH_INSTALLED",
        "UNSLOTH_ROCM_WINDOWS_MIRROR",
        "UNSLOTH_ROCM_WINDOWS_MULTIARCH_MIRROR",
        "UNSLOTH_TORCH_INDEX_URL",
        "UNSLOTH_TORCH_INDEX_FAMILY",
    ):
        monkeypatch.delenv(var, raising = False)

    def build(
        names,
        packs,
        hipinfo = None,
    ):
        installs = []

        def run(cmd, **_kwargs):
            if cmd[0] == "hipinfo":
                out = "".join(f"device# {i}\ngcnArchName: {a}\n" for i, a in enumerate(hipinfo))
            elif "powershell" in cmd[0]:
                out = "".join(f"{name}|0\r\n" for name in names)
            else:
                out = f"{stack._TORCH_PROBE_MARKER}2.11.0+rocm7.14.0|7.14.60850|\n"
            text = (
                _kwargs.get("text") or _kwargs.get("encoding") or _kwargs.get("universal_newlines")
            )
            return SimpleNamespace(returncode = 0, stdout = out if text else out.encode(), stderr = "")

        def install(label, *args, **_kwargs):
            installs.append([a for a in args if a.startswith(("torch", "--force"))])
            return True

        monkeypatch.setattr(stack, "IS_WINDOWS", True)
        monkeypatch.setattr(stack, "IS_MACOS", False)
        monkeypatch.setattr(stack, "NO_TORCH", False)
        monkeypatch.setattr(stack, "_TORCH_BACKEND", "")
        monkeypatch.setattr(stack, "_TORCH_RUNTIME_PROBE", None)
        monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: False)
        monkeypatch.setattr(stack, "_hip_sdk_hipinfo", lambda: "hipinfo" if hipinfo else None)
        monkeypatch.setattr(
            stack,
            "_multiarch_device_pack_installed",
            lambda arch: stack._bare_gfx(arch) in packs,
        )
        monkeypatch.setattr(stack, "_pack_failures_file", lambda: tmp_path / "failures")
        monkeypatch.setattr(stack.subprocess, "run", run)
        monkeypatch.setattr(stack, "pip_install_try", install)
        monkeypatch.setattr("importlib.metadata.version", lambda _name: "2.11.0+rocm7.14.0")
        return installs

    return build


GFX1102_PACKS = [
    [
        "torch[device-gfx1102]==2.11.0+rocm7.14.0",
        "torchvision[device-gfx1102]==0.26.0+rocm7.14.0",
    ]
]


@pytest.mark.parametrize("from_setup", [False, True])
def test_the_other_card_gets_its_pack_without_a_new_torch(pc, monkeypatch, from_setup):
    installs = pc(REPORTED, {"gfx1030"})
    if from_setup:
        monkeypatch.setenv("UNSLOTH_ROCM_TORCH_INSTALLED", "1")
    assert stack._windows_rocm_device_packs_need_dependency_pass()
    stack._ensure_rocm_torch()
    assert installs == GFX1102_PACKS


def test_an_update_leaves_a_complete_pc_alone(pc):
    installs = pc(REPORTED, {"gfx1030", "gfx1102"})
    assert not stack._windows_rocm_device_packs_need_dependency_pass()
    stack._ensure_rocm_torch()
    assert installs == []


def test_the_named_card_does_not_hide_the_others(pc, monkeypatch):
    installs = pc(REPORTED, {"gfx1102"})
    monkeypatch.setenv("UNSLOTH_ROCM_GFX_ARCH", "gfx1102")
    stack._ensure_rocm_torch()
    assert [a for call in installs for a in call][0].startswith("torch[device-gfx1030]==")


@pytest.mark.parametrize(
    "names,packs",
    [
        (["AMD Radeon RX 6950 XT"], {"gfx1030"}),
        (["AMD Radeon RX 7900 XTX", "AMD Radeon RX 7900 XT"], {"gfx1100"}),
        (["AMD Radeon RX 9070 XT", "AMD Radeon 780M Graphics"], {"gfx1201"}),
        (["AMD Radeon RX 9070 XT", "AMD Radeon 890M Graphics"], {"gfx1201"}),
        (["AMD Radeon RX 6950 XT", "Radeon RX 580 Series"], {"gfx1030"}),
        (["AMD Radeon RX 6950 XT", "AMD Radeon Graphics XYZ"], {"gfx1030"}),
    ],
    ids = [
        "one card",
        "two of one kind",
        "an integrated one",
        "a Strix integrated one",
        "a card AMD has no pack for",
        "a card of unknown arch",
    ],
)
def test_nothing_is_added_for(pc, names, packs):
    installs = pc(names, packs)
    assert not stack._windows_rocm_device_packs_need_dependency_pass()
    stack._ensure_rocm_torch()
    assert installs == []


def test_a_mask_limits_the_packs_to_the_visible_cards(pc, monkeypatch):
    installs = pc(REPORTED, {"gfx1030"})
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    stack._ensure_rocm_torch()
    assert installs == []
    installs = pc(REPORTED, {"gfx1030"}, hipinfo = ["gfx1030", "gfx1102"])
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1,0")
    stack._ensure_rocm_torch()
    assert installs == GFX1102_PACKS


def test_a_torch_of_another_build_is_not_replaced(pc, monkeypatch):
    installs = pc(REPORTED, {"gfx1030"})
    monkeypatch.setattr("importlib.metadata.version", lambda _name: "2.12.0+rocm7.14.0")
    assert not stack._windows_rocm_device_packs_need_dependency_pass()
    stack._ensure_rocm_torch()
    assert installs == []


def test_a_failing_download_keeps_the_working_card_and_is_given_up(pc, monkeypatch, capsys):
    pc(REPORTED + ["AMD Radeon RX 9070 XT"], {"gfx1030"})
    tried = []

    def install(_label, *args, **_kwargs):
        tried.append(next(a for a in args if a.startswith("torch[")))
        return "gfx1201" in tried[-1]

    monkeypatch.setattr(stack, "pip_install_try", install)
    for _update in range(stack._PACK_DOWNLOAD_TRIES):
        assert stack._windows_rocm_device_packs_need_dependency_pass()
        stack._ensure_rocm_torch()
        assert stack._rocm_windows_torch_installed
    assert "PyTorch keeps running on gfx1030" in capsys.readouterr().out
    assert [t for t in tried if "gfx1201" in t]
    monkeypatch.setattr(
        stack, "_multiarch_device_pack_installed", lambda a: a in ("gfx1030", "gfx1201")
    )
    tried.clear()
    assert not stack._windows_rocm_device_packs_need_dependency_pass()
    stack._ensure_rocm_torch()
    assert tried == []
