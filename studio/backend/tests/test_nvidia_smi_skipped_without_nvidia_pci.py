# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Windows host with no NVIDIA PCI device must not run an nvidia-smi.exe an old driver left behind."""

from __future__ import annotations

import subprocess

import pytest

from utils.hardware import nvidia

AMD_ONLY = [
    r"PCI\VEN_1002&DEV_743F&SUBSYS_64011EAE&REV_C1\6&1F69B245&0&00000019",
    r"PCI\VEN_1002&DEV_731F&SUBSYS_38101462&REV_C1\8&7C4FADB&0&00000020020B",
    r"PCI\VEN_8086&DEV_7A84&SUBSYS_7D251462&REV_11\3&11583659&0&F8",
]
NVIDIA_4090 = r"PCI\VEN_10DE&DEV_2684&SUBSYS_16F310DE&REV_A1\4&2B3C1D5E&0&0008"
HYPER_V_GPU_PARTITION = r"PCI\VEN_1414&DEV_008E&SUBSYS_00000000&REV_00\5&1A2B3C4D&0&0"


class _Smi:
    def __init__(self, result):
        self.calls = 0
        self.result = result

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def _host(monkeypatch, pci_ids, smi_result):
    monkeypatch.setattr(nvidia.platform, "system", lambda: "Windows")
    monkeypatch.setattr(nvidia, "_windows_present_pci_ids", lambda: pci_ids, raising = False)
    monkeypatch.setattr(
        nvidia, "_nvidia_smi_executable", lambda: r"C:\Windows\System32\nvidia-smi.exe"
    )
    smi = _Smi(smi_result)
    monkeypatch.setattr(nvidia.gpu_query, "run_nvidia_smi", smi)
    return smi


def _answer(stdout, returncode = 0):
    return subprocess.CompletedProcess(args = [], returncode = returncode, stdout = stdout, stderr = "")


def test_amd_only_host_with_a_stray_nvidia_smi_reports_absent_without_running_it(monkeypatch):
    smi = _host(monkeypatch, AMD_ONLY, subprocess.TimeoutExpired("nvidia-smi", 10))
    assert nvidia._query_gpu_inventory("test") is nvidia.NVIDIA_SMI_ABSENT
    assert smi.calls == 0
    inventory = nvidia.get_physical_gpu_inventory()
    assert inventory["available"] is False and inventory["absent"] is True
    assert smi.calls == 0


def test_mixed_nvidia_and_amd_host_still_runs_nvidia_smi(monkeypatch):
    smi = _host(
        monkeypatch, AMD_ONLY + [NVIDIA_4090], _answer("0, NVIDIA GeForce RTX 4090, 24564\n")
    )
    rows = nvidia._query_gpu_inventory("test")
    assert smi.calls == 1
    assert rows == [{"index": 0, "name": "NVIDIA GeForce RTX 4090", "memory_total_gb": 23.99}]


def test_lowercase_vendor_id_still_counts_as_nvidia(monkeypatch):
    smi = _host(monkeypatch, AMD_ONLY + [NVIDIA_4090.lower()], _answer("0, NVIDIA A100, 81920\n"))
    assert nvidia._query_gpu_inventory("test") != nvidia.NVIDIA_SMI_ABSENT
    assert smi.calls == 1


def test_hyper_v_guest_with_a_partitioned_nvidia_gpu_still_runs_nvidia_smi(monkeypatch):
    smi = _host(
        monkeypatch, [HYPER_V_GPU_PARTITION], _answer("0, NVIDIA GeForce RTX 3060, 12288\n")
    )
    rows = nvidia._query_gpu_inventory("test")
    assert smi.calls == 1
    assert rows == [{"index": 0, "name": "NVIDIA GeForce RTX 3060", "memory_total_gb": 12.0}]


@pytest.mark.parametrize("pci_ids", [None, []], ids = ["listing failed", "listing empty"])
def test_an_unknown_pci_listing_keeps_running_nvidia_smi(monkeypatch, pci_ids):
    smi = _host(monkeypatch, pci_ids, _answer("", returncode = 9))
    assert nvidia._query_gpu_inventory("test") is None
    assert smi.calls == 1


def test_linux_never_consults_the_windows_listing(monkeypatch):
    smi = _host(monkeypatch, AMD_ONLY, FileNotFoundError("nvidia-smi"))
    monkeypatch.setattr(nvidia.platform, "system", lambda: "Linux")
    assert nvidia._query_gpu_inventory("test") is nvidia.NVIDIA_SMI_ABSENT
    assert smi.calls == 1
