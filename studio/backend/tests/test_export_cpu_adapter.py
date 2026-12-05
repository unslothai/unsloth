# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A CPU-only host that trains on the CPU backend exports its LoRA adapters (safetensors, or a GGUF LoRA for
llama.cpp), while merged and full-model GGUF exports stay gated on an accelerator."""

import asyncio

import pytest
from fastapi import HTTPException

import utils.hardware.hardware as hw
from routes import export as export_routes


def _cpu_host(monkeypatch, verdict):
    monkeypatch.setattr(hw, "_has_torch", lambda: True)
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CPU)
    monkeypatch.setattr(hw, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(hw, "_running_under_rosetta", lambda: False)
    monkeypatch.setattr(hw, "current_chat_only_verdict", lambda: (verdict, None))
    monkeypatch.setattr(hw, "_gpu_present_but_unusable_message", lambda *a, **k: None)
    # Module state detection sets: a CPU-only non-Mac host with PyTorch trains on the CPU backend.
    monkeypatch.setattr(hw, "_CPU_TRAINING_REASON", "no_gpu")


def test_cpu_training_host_exports_adapters_only(monkeypatch):
    _cpu_host(monkeypatch, "no_gpu")
    assert hw.trains_on_cpu("no_gpu")
    cap = hw.export_capability()
    assert cap["export_supported"] is False
    assert cap["adapter_export_supported"] is True
    assert cap["export_unsupported_reason"] == "no_accelerator"
    message = cap["export_unsupported_message"]
    assert "LoRA" in message and "llama.cpp" in message and "Merged" in message


def test_accelerator_hosts_export_adapters_too(monkeypatch):
    for device in (hw.DeviceType.CUDA, hw.DeviceType.XPU):
        monkeypatch.setattr(hw, "get_device", lambda d = device: d)
        cap = hw.export_capability()
        assert cap["export_supported"] is True and cap["adapter_export_supported"] is True


@pytest.mark.parametrize("verdict", ["no_torch", "detection_failed", "torch_cuda_unavailable"])
def test_hosts_that_cannot_train_on_cpu_export_nothing(monkeypatch, verdict):
    _cpu_host(monkeypatch, verdict)
    monkeypatch.setattr(hw, "CHAT_ONLY_REASON", verdict)
    cap = hw.export_capability()
    assert cap["export_supported"] is False
    assert cap["adapter_export_supported"] is False


def _gate(monkeypatch, cap, adapter):
    monkeypatch.setattr("utils.transformers_latest.is_install_in_progress", lambda: False)
    monkeypatch.setattr("utils.hardware.export_capability", lambda: cap)
    return asyncio.run(export_routes._ensure_export_supported(adapter = adapter))


_ADAPTER_ONLY = {
    "export_supported": False,
    "adapter_export_supported": True,
    "export_unsupported_message": "only adapters",
}


def test_route_gate_admits_adapter_endpoints_on_an_adapter_only_host(monkeypatch):
    assert _gate(monkeypatch, _ADAPTER_ONLY, adapter = True) is None


def test_route_gate_refuses_merged_and_full_gguf_on_an_adapter_only_host(monkeypatch):
    with pytest.raises(HTTPException) as err:
        _gate(monkeypatch, _ADAPTER_ONLY, adapter = False)
    assert err.value.status_code == 400 and err.value.detail == "only adapters"


def test_route_gate_refuses_adapters_where_nothing_exports(monkeypatch):
    cap = {**_ADAPTER_ONLY, "adapter_export_supported": False, "export_unsupported_message": "none"}
    with pytest.raises(HTTPException):
        _gate(monkeypatch, cap, adapter = True)
