# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Automatic multi-GPU placement on fake ROCm hosts: the selection, the one-card note and the replica child's card mask."""

from __future__ import annotations

import importlib

import pytest
import torch

mg = importlib.import_module("core.inference.diffusion_multigpu")
dd = importlib.import_module("core.inference.diffusion_device")
cr = importlib.import_module("core.inference.diffusion_card_replicas")

_MASKS = (
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
)


class _Target:
    device = "cuda"


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for name in (*_MASKS, mg.MULTIGPU_ENV, "UNSLOTH_STUDIO_IMAGE_REPLICAS"):
        monkeypatch.delenv(name, raising = False)


def _host(
    monkeypatch,
    *,
    rocm = True,
    physical = 2,
    visible = (0, 1),
    integrated = None,
    current = 0,
):
    """A fake host: ROCm (or NVIDIA) with ``physical`` cards, ``visible`` parent-visible ids and torch counting them."""
    from core.inference import gpu_residency, host_pinning
    from utils.hardware import hardware as hw

    monkeypatch.setattr(hw, "IS_ROCM", rocm)
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CUDA)
    monkeypatch.setattr(hw, "get_parent_visible_gpu_ids", lambda: list(visible))
    monkeypatch.setattr(hw, "get_physical_gpu_count", lambda: physical)
    monkeypatch.setattr(hw, "_physical_gpu_count_from_smi", True)
    monkeypatch.setattr(dd, "resolve_diffusion_device_target", lambda **kw: _Target())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(visible))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    monkeypatch.setattr(mg, "_rocm_torch", lambda: rocm)
    monkeypatch.setattr(mg, "_rocm_bf16", lambda o: True)
    monkeypatch.setattr(mg, "_capability", lambda o: (9, 0))
    flags = dict(integrated or {})
    monkeypatch.setattr(
        host_pinning, "device_integrated_status", lambda d = None: flags.get(int(d), False)
    )
    monkeypatch.setattr(gpu_residency, "current_policy", lambda: "off")


def test_rocm_ranking_gate_itself_stays_closed(monkeypatch):
    # Card ranking reads nvidia-smi rows (and an APU's free figure is the host pool): it stays off on ROCm.
    _host(monkeypatch)
    assert dd.auto_cuda_ranking_possible() is False
    assert dd.resolve_auto_cuda_ordinal() is None


def test_two_card_rocm_host_gets_an_automatic_selection(monkeypatch):
    _host(monkeypatch)
    selection, note = mg.automatic_selection_and_reason(None)
    assert note is None
    assert selection == mg.MultiGpuSelection(primary = 0, secondaries = (1,), automatic = True)
    assert mg.automatic_selection(None) == selection


def test_rocm_masked_to_two_of_three_cards(monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,2")
    _host(monkeypatch, physical = 3, visible = (0, 2))
    selection = mg.automatic_selection(None)
    assert selection is not None and selection.secondaries == (1,)


def test_rocm_multigpu_kill_switch(monkeypatch):
    _host(monkeypatch)
    monkeypatch.setenv(mg.MULTIGPU_ENV, "0")
    assert mg.automatic_selection_and_reason(None) == (None, None)


def test_rocm_integrated_card_is_left_out_of_automatic(monkeypatch):
    # An APU's memory is the host pool: Automatic spreads over discrete cards only.
    _host(monkeypatch, physical = 3, visible = (0, 1, 2), integrated = {2: True})
    selection, note = mg.automatic_selection_and_reason(None)
    assert note is None and selection is not None and selection.secondaries == (1,)


def test_rocm_integrated_pair_stays_on_one_card_and_says_why(monkeypatch):
    _host(monkeypatch, integrated = {1: True})
    selection, note = mg.automatic_selection_and_reason(None)
    assert selection is None and note is not None
    assert "cuda:1" in note and "integrated" in note
    _host(monkeypatch, integrated = {0: True})
    selection, note = mg.automatic_selection_and_reason(None)
    assert selection is None and note is not None and "cuda:0" in note and "integrated" in note


def test_rocm_unclassified_card_is_not_used_by_automatic(monkeypatch):
    _host(monkeypatch, integrated = {1: None})
    selection, note = mg.automatic_selection_and_reason(None)
    assert selection is None and note is not None and "cuda:1" in note


def test_one_card_rocm_host_is_unchanged(monkeypatch):
    _host(monkeypatch, physical = 1, visible = (0,))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: pytest.fail("probed a one-card host"))
    assert mg.automatic_selection_and_reason(None) == (None, None)
    assert mg.one_card_note(None, mg.AUTOMATIC_ORDINALS) == (None, None)


@pytest.mark.parametrize(
    "var", ["HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"]
)
def test_masked_rocm_host_says_why_automatic_uses_one_card(monkeypatch, var):
    # Before: HIP_VISIBLE_DEVICES=0 on a two-card host left status multi_gpu null with no note.
    monkeypatch.setattr(mg.sys, "platform", "linux")  # Windows does not read ROCR_VISIBLE_DEVICES
    monkeypatch.setenv(var, "0")
    _host(monkeypatch, physical = 2, visible = (0,))
    selection, note = mg.one_card_note(None, mg.AUTOMATIC_ORDINALS)
    assert selection is None and note is not None and note.automatic and note.primary == 0
    assert "1 of the 2 ROCm cards" in note.reason and f"{var}=0" in note.reason


def test_windows_rocm_note_never_names_the_linux_only_mask(monkeypatch):
    monkeypatch.setattr(mg.sys, "platform", "win32")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1")
    _host(monkeypatch, physical = 2, visible = (0,))
    assert mg.one_card_note(None, mg.AUTOMATIC_ORDINALS) == (None, None)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    _selection, note = mg.one_card_note(None, mg.AUTOMATIC_ORDINALS)
    assert note is not None and "HIP_VISIBLE_DEVICES=0" in note.reason


def test_masked_rocm_note_names_the_mask_hip_reads(monkeypatch):
    # HIP_VISIBLE_DEVICES wins over CUDA_VISIBLE_DEVICES on ROCm, so the note names it.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    _host(monkeypatch, physical = 2, visible = (1,))
    _selection, note = mg.one_card_note(None, mg.AUTOMATIC_ORDINALS)
    assert note is not None and "HIP_VISIBLE_DEVICES=1" in note.reason


def test_nvidia_gate_still_decides_on_nvidia(monkeypatch):
    # NVIDIA hosts keep the ranking gate: closed means no selection and no torch probe.
    _host(monkeypatch, rocm = False)
    monkeypatch.setattr(dd, "auto_cuda_ranking_possible", lambda: False)
    monkeypatch.setattr(
        torch.cuda, "device_count", lambda: pytest.fail("probed a gated NVIDIA host")
    )
    assert mg.automatic_selection_and_reason(None) == (None, None)


# The replica child's card mask.


def _child_env(
    monkeypatch,
    ordinal,
    *,
    rocm = True,
):
    monkeypatch.setattr(mg, "_rocm_torch", lambda: rocm)
    return cr.ReplicaProcess(ordinal)._env(("127.0.0.1", 1), b"k" * 32)


@pytest.mark.parametrize(
    "parent, ordinal, expected",
    [
        ({"HIP_VISIBLE_DEVICES": "0,1"}, 1, "1"),
        ({"HIP_VISIBLE_DEVICES": "2,3"}, 1, "3"),
        ({"HIP_VISIBLE_DEVICES": "3,1"}, 0, "3"),
        # HIP_VISIBLE_DEVICES is what HIP reads when both are set.
        ({"HIP_VISIBLE_DEVICES": "2,3", "CUDA_VISIBLE_DEVICES": "0,1"}, 1, "3"),
        # Without HIP_VISIBLE_DEVICES, HIP reads CUDA_VISIBLE_DEVICES.
        ({"CUDA_VISIBLE_DEVICES": "1,0"}, 0, "1"),
        # ROCR stays inherited: HIP indexes the agents ROCr left, so the child names the parent's ordinal.
        ({"ROCR_VISIBLE_DEVICES": "2,3"}, 1, "1"),
        ({"ROCR_VISIBLE_DEVICES": "1,2,3", "HIP_VISIBLE_DEVICES": "0,2"}, 1, "2"),
        # clr drops a repeated HIP entry, so torch ordinal 1 is the second distinct card.
        ({"HIP_VISIBLE_DEVICES": "0,0,1"}, 1, "1"),
        # An empty HIP mask does not shadow CUDA_VISIBLE_DEVICES.
        ({"HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": "2,3"}, 1, "3"),
        ({}, 1, "1"),
    ],
)
def test_rocm_replica_child_is_pinned_to_its_card(monkeypatch, parent, ordinal, expected):
    for name, value in parent.items():
        monkeypatch.setenv(name, value)
    env = _child_env(monkeypatch, ordinal)
    assert env["HIP_VISIBLE_DEVICES"] == expected
    assert env["CUDA_VISIBLE_DEVICES"] == expected
    assert env.get("ROCR_VISIBLE_DEVICES") == parent.get("ROCR_VISIBLE_DEVICES")


@pytest.mark.parametrize(
    "parent, ordinal, expected",
    [({"CUDA_VISIBLE_DEVICES": "2,3"}, 1, "3"), ({}, 1, "1")],
)
def test_nvidia_replica_child_env_is_unchanged(monkeypatch, parent, ordinal, expected):
    for name, value in parent.items():
        monkeypatch.setenv(name, value)
    env = _child_env(monkeypatch, ordinal, rocm = False)
    assert env["CUDA_VISIBLE_DEVICES"] == expected
    assert "HIP_VISIBLE_DEVICES" not in env


def test_rocm_device_ordinal_renumbering_refuses_replicas(monkeypatch):
    # GPU_DEVICE_ORDINAL renumbers HIP devices after the masks: no single entry names the card, so no replica.
    monkeypatch.setenv("GPU_DEVICE_ORDINAL", "1,0")
    monkeypatch.setattr(mg, "_rocm_torch", lambda: True)
    plan, key, note = cr.plan_for_load(
        {"repo_id": "x"},
        mg.MultiGpuSelection(0, (1,), automatic = True),
        kept_loaded = False,
        same_model = lambda s: (1,),
        signature = lambda o: [["AMD Radeon AI PRO R9700", 32624] for _ in o],
        verdict_of = lambda k: None,
    )
    assert plan is None and key is None and note is not None and "GPU_DEVICE_ORDINAL" in note


def test_rocm_replica_card_room_comes_from_sysfs(monkeypatch):
    # nvidia-smi has no ROCm rows: before, every ROCm replica was refused as "free memory of cuda:1 is unknown".
    from core.inference import sd_cpp_multigpu
    from utils.hardware import hardware as hw

    monkeypatch.setattr(sd_cpp_multigpu, "card_limit_mib", lambda o: None)
    monkeypatch.setattr(mg, "_rocm_torch", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda o: type("P", (), {"total_memory": 32624 << 20})(),
    )
    seen = {}

    def _free(
        device,
        total_bytes = None,
        **_,
    ):
        seen["call"] = (device, total_bytes)
        return 31000

    monkeypatch.setattr(hw, "rocm_linux_kernel_free_mib", _free)
    assert cr.replica_card_limit_mib(1) == 31000 - sd_cpp_multigpu.CARD_RESERVE_MIB
    assert seen["call"] == (1, 32624 << 20)
    monkeypatch.setattr(hw, "rocm_linux_kernel_free_mib", lambda *a, **k: None)
    assert cr.replica_card_limit_mib(1) is None


def test_nvidia_replica_card_room_is_nvidia_smi_only(monkeypatch):
    from core.inference import sd_cpp_multigpu
    from utils.hardware import hardware as hw

    monkeypatch.setattr(sd_cpp_multigpu, "card_limit_mib", lambda o: None)
    monkeypatch.setattr(mg, "_rocm_torch", lambda: False)
    monkeypatch.setattr(
        hw, "rocm_linux_kernel_free_mib", lambda *a, **k: pytest.fail("sysfs read on NVIDIA")
    )
    assert cr.replica_card_limit_mib(1) is None
    monkeypatch.setattr(sd_cpp_multigpu, "card_limit_mib", lambda o: 9000)
    assert cr.replica_card_limit_mib(1) == 9000
