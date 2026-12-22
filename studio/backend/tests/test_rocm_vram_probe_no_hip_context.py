# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm VRAM reads use amd-smi, since mem_get_info opens a HIP context that is never released."""

from __future__ import annotations

import json
import subprocess
import sys
import types

import pytest

from core.inference.llama_cpp import LlamaCppBackend
from utils import hardware
from utils.hardware import amd


def _hip_sees(
    monkeypatch,
    count,
    totals = None,
):
    """Declare HIP's own inventory: how many devices it opens, and the total memory
    it reports per physical id. Empty totals mean torch could not describe the
    devices, which the probe fails open on."""
    monkeypatch.setattr(LlamaCppBackend, "_rocm_hip_device_count", staticmethod(lambda: count))
    monkeypatch.setattr(
        LlamaCppBackend,
        "_rocm_total_memory_mib_by_physical_id",
        staticmethod(lambda: dict(totals or {})),
    )


@pytest.fixture
def rocm(monkeypatch):
    """HIP reachability and device count are stubbed, or unpatched they would read this host's own GPU."""
    monkeypatch.setattr(LlamaCppBackend, "_torch_is_rocm", staticmethod(lambda torch: True))
    monkeypatch.setattr(LlamaCppBackend, "_rocm_hip_is_reachable", staticmethod(lambda: True))
    monkeypatch.setattr(
        LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: set())
    )
    for _var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(_var, raising = False)
    monkeypatch.delenv("GPU_DEVICE_ORDINAL", raising = False)
    monkeypatch.setattr(
        LlamaCppBackend, "_resolve_visible_physical_ids", staticmethod(lambda: None)
    )
    _hip_sees(monkeypatch, 1)


def _payload(*gpus: tuple[int, int, int]):
    """amd-smi ``metric`` output for (id, used MiB, total MiB) triples."""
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
    """Stub amd-smi: ``metric`` returns the VRAM rows, ``list -e`` the amd-smi gpu id
    to HIP id mapping a host with more than one card needs before its ids can be
    used as HIP ordinals (see test_amd_smi_hip_index_and_coverage.py)."""

    def _run(*args, **kwargs):
        if args and args[0] == "list":
            return [{"gpu": gpu, "hip_id": hip} for gpu, hip in (hip_by_gpu or {}).items()]
        return metric

    return _run


def test_amd_smi_supplies_free_and_total_without_torch(rocm, monkeypatch):
    monkeypatch.setattr(amd, "_run_amd_smi", lambda *a, **k: _payload((0, 4096, 24576)))
    assert LlamaCppBackend._get_gpu_memory_amd_smi() == [(0, 20480, 24576)]


def test_the_visibility_mask_is_honoured(rocm, monkeypatch):
    """amd-smi enumerates every card; a masked-out GPU must not be offered."""
    monkeypatch.setattr(LlamaCppBackend, "_resolve_visible_physical_ids", staticmethod(lambda: [1]))
    monkeypatch.setattr(
        amd,
        "_run_amd_smi",
        _fake_amd_smi(_payload((0, 0, 24576), (1, 8192, 16384)), {0: 0, 1: 1}),
    )
    assert LlamaCppBackend._get_gpu_memory_amd_smi() == [(1, 8192, 16384)]


class TestAUnifiedMemoryApuDefersToTorch:
    """On a unified-memory APU amd-smi reports only the VRAM carve-out, so this branch defers to torch."""

    @pytest.fixture
    def strix_halo(self, rocm, monkeypatch):
        monkeypatch.setattr(
            LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {0})
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 98304)
        )
        monkeypatch.setattr(amd, "_run_amd_smi", lambda *a, **k: _payload((0, 1024, 8192)))

    def test_the_amd_smi_branch_declines(self, strix_halo):
        assert LlamaCppBackend._get_gpu_memory_amd_smi() == []

    def test_the_probe_still_reports_the_gtt_pool(self, strix_halo, monkeypatch):
        """End to end: _get_gpu_memory must return the torch branch's figure, not
        the carve-out. 100 GiB free GTT, capped at 96 GiB system RAM, less the
        1 GiB host reserve, and total 0 because that "total" is system RAM."""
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
            mem_get_info = lambda *a: (100 * 1024**3, 128 * 1024**3),
        )
        monkeypatch.setitem(sys.modules, "torch", torch_mod)
        monkeypatch.setattr(
            hardware, "trusted_mem_get_info", lambda *a, **k: (100 * 1024**3, 128 * 1024**3)
        )
        assert LlamaCppBackend._get_gpu_memory() == [(0, 98304 - 1024, 0)]


@pytest.mark.parametrize(
    "envelope",
    [
        lambda rows: rows,
        lambda rows: {"gpu_data": rows},
        lambda rows: {"gpus": rows},
        lambda rows: {"gpu": rows},
        lambda rows: rows[0],
    ],
)
def test_every_amd_smi_envelope_shape_is_read(rocm, monkeypatch, envelope):
    """Single-GPU envelopes must parse, or the TypeError fallback reopens HIP via mem_get_info."""
    monkeypatch.setattr(amd, "_run_amd_smi", lambda *a, **k: envelope(_payload((0, 4096, 24576))))
    assert amd.get_gpu_vram_mib() == {0: (20480, 24576)}
    assert LlamaCppBackend._get_gpu_memory_amd_smi() == [(0, 20480, 24576)]


@pytest.mark.parametrize(
    "payload,expected",
    [
        ([{"gpu": 0}, {"gpu": 1}], 2),
        ({"gpu_data": [{"gpu": 0}, {"gpu": 1}]}, 2),
        ({"gpus": [{"gpu": 0}, {"gpu": 1}]}, 2),
        ({"gpu": [{"gpu": 0}, {"gpu": 1}]}, 2),
        ({"gpu": None, "gpus": [{"gpu": 0}, {"gpu": 1}]}, 2),
        ({"gpu": 0, "bdf": "0000:03:00.0"}, 1),
        ([{"gpu": 0}, "x"], None),
        ({"gpu_data": [{"gpu": 0}, None]}, None),
        (["x"], None),
        ({"gpu_data": []}, 0),
        ({}, None),
        ({"error": "driver unavailable"}, None),
    ],
)
def test_physical_gpu_count_reads_every_amd_smi_envelope(monkeypatch, payload, expected):
    monkeypatch.setattr(amd, "_run_amd_smi", lambda *a, **k: payload)
    assert amd.get_physical_gpu_count() == expected


def test_amd_smi_ids_reject_non_dict_rows_for_single_gpu_identity(monkeypatch):
    from utils.hardware import hardware as hw_mod

    monkeypatch.setattr(hw_mod, "_rocm_device_ordinal_active", lambda: False)
    monkeypatch.setattr(hw_mod, "_rocm_visibility_masks_are_stacked", lambda: False)
    monkeypatch.setattr(amd, "get_hip_id_by_gpu_index", lambda: None)
    monkeypatch.setattr(amd, "_run_amd_smi", lambda *a, **k: [{"gpu": 0}, "x"])
    assert hw_mod._amd_smi_ids_for_hip_ids([0]) is None


def test_hardware_gpu_count_falls_back_to_torch_on_amd_smi_error_dict(monkeypatch):
    from utils.hardware import hardware as hw_mod

    monkeypatch.setattr(hw_mod, "_physical_gpu_count", None)
    monkeypatch.setattr(hw_mod, "IS_ROCM", True)
    monkeypatch.setattr(hw_mod, "get_device", lambda: hw_mod.DeviceType.CUDA)
    monkeypatch.setattr(amd, "_run_amd_smi", lambda *a, **k: {"error": "driver unavailable"})
    monkeypatch.setattr(hw_mod, "_torch_get_physical_gpu_count", lambda: 2)
    assert hw_mod.get_physical_gpu_count() == 2


@pytest.mark.parametrize(
    "payload",
    [None, [], [{"gpu": 0, "power": {}}], [{"gpu": 0, "vram": {"used": 1, "total": 0}}]],
)
def test_an_unusable_amd_smi_falls_through(rocm, monkeypatch, payload):
    """Absent, empty, VRAM-less and zero-total answers all defer to the caller."""
    monkeypatch.setattr(amd, "_run_amd_smi", lambda *a, **k: payload)
    assert LlamaCppBackend._get_gpu_memory_amd_smi() == []


def test_the_branch_is_inert_off_rocm(monkeypatch):
    """An NVIDIA host must not spawn amd-smi; its numbers stay exactly as they were."""
    monkeypatch.setattr(LlamaCppBackend, "_torch_is_rocm", staticmethod(lambda torch: False))

    def _boom(*a, **k):
        raise AssertionError("amd-smi must not run off ROCm")

    monkeypatch.setattr(amd, "_run_amd_smi", _boom)
    assert LlamaCppBackend._get_gpu_memory_amd_smi() == []


def test_used_above_total_cannot_become_negative_free(rocm, monkeypatch):
    """A stale reading mid-reset clamps to 0 rather than offering negative VRAM."""
    monkeypatch.setattr(amd, "_run_amd_smi", lambda *a, **k: _payload((0, 9000, 8192)))
    assert LlamaCppBackend._get_gpu_memory_amd_smi() == [(0, 0, 8192)]


def test_free_is_derived_the_way_nvidia_smi_reports_it(rocm, monkeypatch):
    """Parity with the nvidia-smi branch: free == total - used, in MiB."""
    monkeypatch.setattr(amd, "_run_amd_smi", lambda *a, **k: _payload((0, 5000, 16384)))
    assert amd.get_gpu_vram_mib() == {0: (16384 - 5000, 16384)}


class TestTheArchGateAppliesToThisBranchToo:
    """The arch gate must apply on the amd-smi branch too, or an unsupported card crashes llama-server."""

    @pytest.fixture
    def mixed_host(self, rocm, tmp_path, monkeypatch):
        """Both cards visible to amd-smi; only the dGPU's arch is in the marker."""
        (tmp_path / "UNSLOTH_PREBUILT_INFO.json").write_text(
            json.dumps({"mapped_targets": ["gfx1100", "gfx1101"]}), encoding = "utf-8"
        )
        monkeypatch.setattr(
            LlamaCppBackend,
            "_rocm_arch_by_physical_id",
            staticmethod(lambda: {0: "gfx1101", 1: "gfx1036"}),
        )
        monkeypatch.setattr(
            amd,
            "_run_amd_smi",
            _fake_amd_smi(_payload((0, 4096, 24576), (1, 1024, 16384)), {0: 0, 1: 1}),
        )
        _hip_sees(monkeypatch, 2)
        return str(tmp_path / "build" / "bin" / "llama-server")

    def test_an_uncovered_device_is_dropped(self, mixed_host):
        assert LlamaCppBackend._get_gpu_memory_amd_smi(mixed_host, for_llama_server = True) == [
            (0, 20480, 24576)
        ]

    def test_and_kept_for_every_other_caller(self, mixed_host):
        assert LlamaCppBackend._get_gpu_memory_amd_smi(mixed_host) == [
            (0, 20480, 24576),
            (1, 15360, 16384),
        ]

    def test_the_gate_survives_the_full_probe(self, mixed_host, monkeypatch):
        """Through _get_gpu_memory, a truthy amd-smi answer returns before torch can gate it."""
        monkeypatch.setattr(
            LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda binary: False)
        )

        def _no_nvidia_smi(*args, **kwargs):
            raise FileNotFoundError("nvidia-smi")

        monkeypatch.setattr(subprocess, "run", _no_nvidia_smi)
        assert LlamaCppBackend._get_gpu_memory(mixed_host, for_llama_server = True) == [
            (0, 20480, 24576)
        ]

    def test_unknown_coverage_keeps_every_device(self, rocm, tmp_path, monkeypatch):
        """No install marker (source or pre-#7624 build): fail open like the torch branch."""
        monkeypatch.setattr(
            LlamaCppBackend,
            "_rocm_arch_by_physical_id",
            staticmethod(lambda: {0: "gfx1101", 1: "gfx1036"}),
        )
        monkeypatch.setattr(
            amd,
            "_run_amd_smi",
            _fake_amd_smi(_payload((0, 4096, 24576), (1, 1024, 16384)), {0: 0, 1: 1}),
        )
        _hip_sees(monkeypatch, 2)
        binary = str(tmp_path / "build" / "bin" / "llama-server")
        assert len(LlamaCppBackend._get_gpu_memory_amd_smi(binary, for_llama_server = True)) == 2

    def test_a_device_with_no_reported_arch_is_kept(self, mixed_host, monkeypatch):
        """Torch could not describe it, so there is no evidence against it."""
        monkeypatch.setattr(
            LlamaCppBackend, "_rocm_arch_by_physical_id", staticmethod(lambda: {0: "gfx1101"})
        )
        assert len(LlamaCppBackend._get_gpu_memory_amd_smi(mixed_host, for_llama_server = True)) == 2
