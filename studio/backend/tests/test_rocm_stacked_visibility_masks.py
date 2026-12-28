# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import subprocess
import sys
import types

import pytest

from core.inference.llama_cpp import LlamaCppBackend
from utils import hardware
from utils.hardware import amd


def _payload(*gpus: tuple[int, int, int]):
    return [
        {
            "gpu": idx,
            "mem_usage": {
                "used_vram": {"value": used, "unit": "MB"},
                "total_vram": {"value": total, "unit": "MB"},
            },
        }
        for idx, used, total in gpus
    ]


def _fake_amd_smi(metric, hip_by_gpu = None):
    def _run(*args, **kwargs):
        if args and args[0] == "list":
            if hip_by_gpu is None:
                return None
            return [{"gpu": gpu, "hip_id": hip} for gpu, hip in hip_by_gpu.items()]
        return metric

    return _run


def _hip_sees(
    monkeypatch,
    count,
    totals = None,
):
    monkeypatch.setattr(LlamaCppBackend, "_rocm_hip_device_count", staticmethod(lambda: count))
    monkeypatch.setattr(
        LlamaCppBackend,
        "_rocm_total_memory_mib_by_physical_id",
        staticmethod(lambda: dict(totals or {})),
    )


@pytest.fixture
def three_identical_cards(monkeypatch):
    """Same-model cards: the total-memory check cannot tell them apart."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(LlamaCppBackend, "_torch_is_rocm", staticmethod(lambda torch: True))
    monkeypatch.setattr(LlamaCppBackend, "_rocm_hip_is_reachable", staticmethod(lambda: True))
    monkeypatch.setattr(
        LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: set())
    )
    for _var in (
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
    ):
        monkeypatch.delenv(_var, raising = False)
    monkeypatch.setattr(
        amd,
        "_run_amd_smi",
        _fake_amd_smi(
            _payload((0, 4096, 24576), (1, 23552, 24576), (2, 23552, 24576)),
            {0: 0, 1: 1, 2: 2},
        ),
    )
    _hip_sees(monkeypatch, 3, {0: 24576, 1: 24576, 2: 24576})


class TestStackedMasksAreNotResolvable:
    def test_a_rocr_mask_under_a_hip_mask_defers_to_torch(self, three_identical_cards, monkeypatch):
        """Under ROCR 1,2, HIP 0 is physical GPU 1."""
        monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1,2")
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
        _hip_sees(monkeypatch, 1, {0: 24576})
        assert LlamaCppBackend._get_gpu_memory_amd_smi() == []

    def test_the_cuda_twin_stacks_the_same_way(self, three_identical_cards, monkeypatch):
        monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1,2")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        _hip_sees(monkeypatch, 1, {0: 24576})
        assert LlamaCppBackend._get_gpu_memory_amd_smi() == []

    def test_an_empty_rocr_mask_under_a_hip_mask_defers(self, three_identical_cards, monkeypatch):
        """An empty ROCR mask hides every agent and still stacks."""
        monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "")
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
        _hip_sees(monkeypatch, 0, {})
        assert LlamaCppBackend._get_gpu_memory_amd_smi() == []

    def test_the_load_still_gets_torchs_figures(self, three_identical_cards, monkeypatch):
        monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1,2")
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
        _hip_sees(monkeypatch, 1, {0: 24576})
        monkeypatch.setattr(
            LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda binary: False)
        )

        def _no_nvidia_smi(*args, **kwargs):
            raise FileNotFoundError("nvidia-smi")

        monkeypatch.setattr(subprocess, "run", _no_nvidia_smi)
        torch_mod = types.ModuleType("torch")
        torch_mod.cuda = types.SimpleNamespace(
            is_available = lambda: True,
            device_count = lambda: 1,
            mem_get_info = lambda *a: (0, 0),
        )
        monkeypatch.setitem(sys.modules, "torch", torch_mod)
        monkeypatch.setattr(
            hardware, "trusted_mem_get_info", lambda *a, **k: (1024**3, 24 * 1024**3)
        )
        assert LlamaCppBackend._get_gpu_memory() == [(0, 1024, 24576)]


class TestOneMaskIsStillAnswerable:
    def test_a_lone_rocr_mask_still_answers(self, three_identical_cards, monkeypatch):
        monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1,2")
        _hip_sees(monkeypatch, 2, {1: 24576, 2: 24576})
        assert LlamaCppBackend._get_gpu_memory_amd_smi() == [(1, 1024, 24576), (2, 1024, 24576)]

    def test_a_lone_hip_mask_still_answers(self, three_identical_cards, monkeypatch):
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
        _hip_sees(monkeypatch, 1, {0: 24576})
        assert LlamaCppBackend._get_gpu_memory_amd_smi() == [(0, 20480, 24576)]

    def test_hip_and_cuda_together_are_one_layer(self, three_identical_cards, monkeypatch):
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
        _hip_sees(monkeypatch, 1, {0: 24576})
        assert LlamaCppBackend._get_gpu_memory_amd_smi() == [(0, 20480, 24576)]

    def test_windows_has_no_rocr_layer_to_stack(self, three_identical_cards, monkeypatch):
        """Windows has no ROCr layer, so a stray ROCR variable must not disable the branch."""
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1,2")
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
        _hip_sees(monkeypatch, 1, {0: 24576})
        assert LlamaCppBackend._get_gpu_memory_amd_smi() == [(0, 20480, 24576)]
