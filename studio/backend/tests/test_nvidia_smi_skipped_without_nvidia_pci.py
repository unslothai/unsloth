# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import ctypes
import subprocess
from unittest.mock import ANY, Mock

import pytest

from utils.hardware import nvidia

AMD = r"PCI\VEN_1002&DEV_1586\1"


@pytest.fixture
def _windows_gpu_listing(monkeypatch):
    monkeypatch.setattr(nvidia.platform, "system", lambda: "Windows")
    cfg = Mock()
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **kw: cfg, raising = False)

    def size(length, enumerator, flags):
        length._obj.value = 256
        return 0

    def listing(enumerator, buffer, length, flags):
        ids = cfg.ids
        if enumerator:
            ids = [i for i in ids if i.upper().startswith(enumerator + "\\")]
        data = "\0".join(ids) + "\0\0"
        buffer[: len(data)] = data
        return 0

    cfg.ids = [AMD]
    cfg.CM_Get_Device_ID_List_SizeW.side_effect = size
    cfg.CM_Get_Device_ID_ListW.side_effect = listing
    return cfg


@pytest.fixture
def smi(monkeypatch):
    run = Mock(return_value = subprocess.CompletedProcess([], 0, "0, NVIDIA A100, 81920\n"))
    monkeypatch.setattr(nvidia.gpu_query, "run_nvidia_smi", run)
    return run


def test_stray_smi_is_skipped_until_an_nvidia_card_arrives(_windows_gpu_listing, smi):
    cfg = _windows_gpu_listing
    smi.side_effect = subprocess.TimeoutExpired("nvidia-smi", 10)
    assert nvidia.get_physical_gpu_inventory()["absent"] is True
    assert nvidia.get_backend_visible_gpu_info([0], "0")["smi_absent"] is True
    smi.assert_not_called()
    cfg.CM_Get_Device_ID_ListW.assert_called_with(None, ANY, 256, 0x100)
    cfg.ids.append(r"pci\ven_10de&dev_2684\1")
    smi.side_effect = None
    assert nvidia.get_physical_gpu_inventory()["devices"][0]["name"] == "NVIDIA A100"
    smi.assert_called_once()


@pytest.mark.parametrize(
    "adapter", [r"PCI\VEN_1414&DEV_008E", r"PCIP\VEN_1414&DEV_008E", r"PCIP\VEN_10DE&DEV_13F2"]
)
def test_hyper_v_keeps_the_probe(_windows_gpu_listing, smi, adapter):
    _windows_gpu_listing.ids.append(adapter)
    assert nvidia.get_physical_gpu_inventory()["available"]
    smi.assert_called_once()


@pytest.mark.parametrize("ids", [[], [r"ROOT\VIRTUAL\0"], None])
def test_unknown_pci_inventory_keeps_the_probe(_windows_gpu_listing, smi, ids):
    cfg = _windows_gpu_listing
    if ids is None:
        cfg.CM_Get_Device_ID_ListW.side_effect = OSError()
    else:
        cfg.ids = ids
    smi.return_value = subprocess.CompletedProcess([], 9, "")
    assert nvidia._query_gpu_inventory("test") is None
    smi.assert_called_once()


def test_linux_never_queries_windows(monkeypatch, _windows_gpu_listing, smi):
    monkeypatch.setattr(nvidia.platform, "system", lambda: "Linux")
    assert nvidia.get_physical_gpu_inventory()["available"]
    _windows_gpu_listing.CM_Get_Device_ID_List_SizeW.assert_not_called()
    smi.assert_called_once()
