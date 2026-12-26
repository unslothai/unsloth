# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import types

import psutil
import pytest
import utils.hardware.hardware as hw
from core.inference.llama_cpp import LlamaCppBackend
from utils.hardware import nvidia

GIB = 1 << 30
MIB = 1 << 20

N1X_POOL_MIB = 46477
N1X_POOL_BYTES = 48735117312
N1X_POOL_GB = round(N1X_POOL_BYTES / GIB, 2)
N1X_CARVE_OUT_MIB = 8128
N1X_CARVE_OUT_GB = round(N1X_CARVE_OUT_MIB * MIB / GIB, 2)
N1X_USED_GB = 5.73
HOST_TOTAL_GB = 54.21
HOST_AVAILABLE_GB = 42.55


class _N1XProps:
    name = "NVIDIA RTX Spark N1X (5120-core Blackwell RTX GPU)"
    total_memory = N1X_POOL_BYTES
    is_integrated = 1
    gcnArchName = ""


class _DiscreteProps:
    name = "NVIDIA GeForce RTX 4090"
    total_memory = 24 * GIB
    is_integrated = 0
    gcnArchName = ""


@pytest.fixture(autouse = True)
def _linux(monkeypatch):
    """A driver total below the pool on Linux; test_spark_dedicated_memory.py has Windows."""
    monkeypatch.setattr(hw.platform, "system", lambda: "Linux")


def _torch_module(props_by_ordinal) -> types.SimpleNamespace:
    def _get(ordinal):
        try:
            return props_by_ordinal[ordinal]
        except (IndexError, KeyError):
            raise RuntimeError("Invalid device id")

    return types.SimpleNamespace(get_device_properties = _get)


def _not_hip(monkeypatch) -> None:
    """No HIP on torch, else a ROCm runner inverts these tests."""
    monkeypatch.setitem(
        sys.modules, "torch", types.SimpleNamespace(version = types.SimpleNamespace(hip = None))
    )


def _cuda_host(
    monkeypatch,
    *props,
    numeric_ids = None,
) -> None:
    ids = [0] if numeric_ids is None else numeric_ids
    _not_hip(monkeypatch)
    monkeypatch.setattr(hw, "IS_ROCM", False)
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CUDA)
    monkeypatch.setattr(hw, "get_parent_visible_gpu_ids", lambda: list(ids))
    monkeypatch.setattr(
        hw,
        "_get_parent_visible_gpu_spec",
        lambda: {
            "raw": ",".join(str(i) for i in ids),
            "numeric_ids": list(ids),
            "supports_explicit_gpu_ids": True,
        },
    )
    monkeypatch.setattr(hw, "_cuda_order_matches_smi", lambda: True)
    monkeypatch.setattr(hw, "_torch_get_device_module", lambda: (_torch_module(props), "cuda"))
    monkeypatch.setattr(hw, "_torch_get_physical_gpu_count", lambda: len(props))


def _host_memory(
    monkeypatch,
    total_gb = HOST_TOTAL_GB,
    available_gb = HOST_AVAILABLE_GB,
) -> None:
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: types.SimpleNamespace(total = int(total_gb * GIB), available = int(available_gb * GIB)),
    )
    # The test run itself may have a container limit.
    monkeypatch.setattr(LlamaCppBackend, "_cgroup_available_memory_mib", staticmethod(lambda: None))


def _util_row(
    index = 0,
    ordinal = 0,
    total_gb = N1X_CARVE_OUT_GB,
    used_gb = N1X_USED_GB,
) -> dict:
    """Mirrors the row nvidia.py::_build_gpu_metrics emits."""
    return {
        "index": index,
        "index_kind": "physical",
        "visible_ordinal": ordinal,
        "gpu_utilization_pct": 0.0,
        "temperature_c": 36.0,
        "vram_used_gb": used_gb,
        "vram_total_gb": total_gb,
        "vram_utilization_pct": (
            round(used_gb / total_gb * 100, 1)
            if used_gb is not None and total_gb not in (None, 0)
            else None
        ),
        "power_draw_w": 0.34,
        "power_limit_w": None,
        "power_utilization_pct": None,
    }


def _smi_utilization(
    monkeypatch,
    rows,
    numeric_ids = None,
) -> None:
    ids = [0] if numeric_ids is None else numeric_ids
    monkeypatch.setattr(
        hw,
        "_smi_query",
        lambda *a, **k: {
            "available": True,
            "devices": rows,
            "backend_cuda_visible_devices": None,
            "parent_visible_gpu_ids": list(ids),
            "index_kind": "physical",
        },
    )


def _smi_inventory(monkeypatch, rows) -> None:
    monkeypatch.setattr(nvidia, "_query_gpu_inventory", lambda caller: rows)


def test_a_readable_carve_out_total_is_widened_to_the_pool(monkeypatch):
    _cuda_host(monkeypatch, _N1XProps())
    _host_memory(monkeypatch)
    _smi_utilization(monkeypatch, [_util_row()])

    device = hw.get_visible_gpu_utilization()["devices"][0]

    assert device["vram_total_gb"] == N1X_POOL_GB


def test_the_free_half_grows_with_the_total(monkeypatch):
    """Used memory must come from the host counter: memory.used covers only the carve-out."""
    _cuda_host(monkeypatch, _N1XProps())
    _host_memory(monkeypatch)
    _smi_utilization(monkeypatch, [_util_row()])

    device = hw.get_visible_gpu_utilization()["devices"][0]
    free_gb = device["vram_total_gb"] - device["vram_used_gb"]

    assert device["vram_used_gb"] == pytest.approx(HOST_TOTAL_GB - HOST_AVAILABLE_GB, abs = 0.02)
    assert free_gb > 30
    assert device["vram_utilization_pct"] == pytest.approx(25.7, abs = 0.5)


def test_a_270m_model_now_fits(monkeypatch):
    from routes.training_vram import _free_vram_by_index

    _cuda_host(monkeypatch, _N1XProps())
    _host_memory(monkeypatch)
    _smi_utilization(monkeypatch, [_util_row()])

    free = _free_vram_by_index(hw.get_visible_gpu_utilization()["devices"])

    assert free[0] > 2.251


def test_the_system_inventory_is_widened_too(monkeypatch):
    _cuda_host(monkeypatch, _N1XProps())
    _smi_inventory(
        monkeypatch,
        [{"index": 0, "name": _N1XProps.name, "memory_total_gb": N1X_CARVE_OUT_GB}],
    )

    device = hw.get_backend_visible_gpu_info()["devices"][0]

    assert device["memory_total_gb"] == N1X_POOL_GB
    assert device["unified_memory"] is True
    # The pool is system memory, so the frontend must count it once.
    assert device["shared_memory_host_backed_gb"] == N1X_POOL_GB


def test_llama_cpp_prices_the_gguf_fit_against_the_pool(monkeypatch):
    _integrated_llama_host(monkeypatch)
    _smi_free_total(monkeypatch, [(0, 2256, N1X_CARVE_OUT_MIB)])

    gpus = LlamaCppBackend._get_gpu_memory()

    assert len(gpus) == 1
    idx, free_mib, total_mib = gpus[0]
    assert idx == 0
    assert total_mib == N1X_POOL_MIB
    assert free_mib > 8 * 1024


def test_a_discrete_card_is_byte_identical(monkeypatch):
    _cuda_host(monkeypatch, _DiscreteProps())
    _host_memory(monkeypatch)
    rows = [_util_row(total_gb = 23.99, used_gb = 1.5)]
    before = [dict(row) for row in rows]
    _smi_utilization(monkeypatch, rows)

    devices = hw.get_visible_gpu_utilization()["devices"]

    assert devices == before


def test_a_discrete_inventory_is_byte_identical(monkeypatch):
    _cuda_host(monkeypatch, _DiscreteProps())
    _smi_inventory(
        monkeypatch,
        [{"index": 0, "name": _DiscreteProps.name, "memory_total_gb": 23.99}],
    )

    device = hw.get_backend_visible_gpu_info()["devices"][0]

    assert device["memory_total_gb"] == 23.99
    assert device.get("unified_memory") is not True
    assert device.get("shared_memory") is not True


def test_llama_cpp_leaves_discrete_rows_alone(monkeypatch):
    _discrete_llama_host(monkeypatch)
    _smi_free_total(monkeypatch, [(0, 20000, 24564), (1, 24000, 24564)])

    assert LlamaCppBackend._get_gpu_memory() == [(0, 20000, 24564), (1, 24000, 24564)]


def test_a_larger_cli_total_is_never_shrunk(monkeypatch):
    class _UnderReportingProps(_N1XProps):
        total_memory = 4 * GIB

    _cuda_host(monkeypatch, _UnderReportingProps())
    _host_memory(monkeypatch)
    _smi_utilization(monkeypatch, [_util_row(total_gb = 16.0, used_gb = 2.0)])

    device = hw.get_visible_gpu_utilization()["devices"][0]

    assert device["vram_total_gb"] == 16.0
    assert device["vram_used_gb"] == 2.0


def test_totals_that_agree_within_rounding_are_left_alone(monkeypatch):
    """nvidia-smi rounds to MiB, while props.total_memory is exact bytes."""
    _cuda_host(monkeypatch, _N1XProps())
    _host_memory(monkeypatch)
    _smi_utilization(monkeypatch, [_util_row(total_gb = N1X_POOL_GB - 0.01, used_gb = 3.0)])

    device = hw.get_visible_gpu_utilization()["devices"][0]

    assert device["vram_total_gb"] == N1X_POOL_GB - 0.01
    assert device["vram_used_gb"] == 3.0


def test_free_bytes_never_shrink_when_the_host_is_nearly_full(monkeypatch):
    _cuda_host(monkeypatch, _N1XProps())
    _host_memory(monkeypatch, total_gb = HOST_TOTAL_GB, available_gb = 2.0)
    _smi_utilization(monkeypatch, [_util_row(total_gb = N1X_CARVE_OUT_GB, used_gb = 1.0)])

    device = hw.get_visible_gpu_utilization()["devices"][0]
    free_gb = device["vram_total_gb"] - device["vram_used_gb"]

    assert device["vram_total_gb"] == N1X_POOL_GB
    assert free_gb >= N1X_CARVE_OUT_GB - 1.0 - 0.02


def test_llama_cpp_free_never_shrinks(monkeypatch):
    _integrated_llama_host(monkeypatch, avail_mib = 512)
    _smi_free_total(monkeypatch, [(0, 6000, N1X_CARVE_OUT_MIB)])

    _idx, free_mib, total_mib = LlamaCppBackend._get_gpu_memory()[0]

    assert total_mib == N1X_POOL_MIB
    assert free_mib >= 6000


def test_the_npu_row_is_left_unknown(monkeypatch):
    """The NPU row reports N/A memory.total under MCDM."""
    _cuda_host(monkeypatch, _N1XProps(), numeric_ids = [0, 1])
    _host_memory(monkeypatch)
    _smi_utilization(
        monkeypatch,
        [_util_row(), _util_row(index = 1, ordinal = 1, total_gb = None, used_gb = None)],
        numeric_ids = [0, 1],
    )

    devices = hw.get_visible_gpu_utilization()["devices"]

    assert devices[0]["vram_total_gb"] == N1X_POOL_GB
    assert devices[1]["vram_total_gb"] is None
    assert devices[1]["vram_used_gb"] is None
    assert devices[1]["vram_utilization_pct"] is None


def test_the_npu_cannot_drag_down_the_training_budget(monkeypatch):
    from routes.training_vram import _free_vram_by_index

    _cuda_host(monkeypatch, _N1XProps(), numeric_ids = [0, 1])
    _host_memory(monkeypatch)
    _smi_utilization(
        monkeypatch,
        [_util_row(), _util_row(index = 1, ordinal = 1, total_gb = None, used_gb = None)],
        numeric_ids = [0, 1],
    )

    free = _free_vram_by_index(hw.get_visible_gpu_utilization()["devices"])

    assert set(free) == {0}


def test_only_the_integrated_device_is_widened_on_a_mixed_host(monkeypatch):
    _cuda_host(monkeypatch, _N1XProps(), _DiscreteProps(), numeric_ids = [0, 1])
    _host_memory(monkeypatch)
    _smi_utilization(
        monkeypatch,
        [
            _util_row(),
            _util_row(index = 1, ordinal = 1, total_gb = 23.99, used_gb = 1.5),
        ],
        numeric_ids = [0, 1],
    )

    devices = hw.get_visible_gpu_utilization()["devices"]

    assert devices[0]["vram_total_gb"] == N1X_POOL_GB
    assert devices[1]["vram_total_gb"] == 23.99
    assert devices[1]["vram_used_gb"] == 1.5


def test_a_mismatched_device_order_refuses_the_join(monkeypatch):
    _cuda_host(monkeypatch, _N1XProps(), numeric_ids = [0, 1])
    _host_memory(monkeypatch)
    monkeypatch.setattr(hw, "_cuda_order_matches_smi", lambda: False)
    _smi_utilization(monkeypatch, [_util_row()], numeric_ids = [0, 1])

    device = hw.get_visible_gpu_utilization()["devices"][0]

    assert device["vram_total_gb"] == N1X_CARVE_OUT_GB


def test_a_uuid_mask_joins_on_the_visible_ordinal(monkeypatch):
    _cuda_host(monkeypatch, _N1XProps())
    _host_memory(monkeypatch)
    monkeypatch.setattr(
        hw,
        "_get_parent_visible_gpu_spec",
        lambda: {"raw": "GPU-f9df3c40", "numeric_ids": None, "supports_explicit_gpu_ids": False},
    )
    _smi_utilization(monkeypatch, [_util_row()])

    device = hw.get_visible_gpu_utilization()["devices"][0]

    assert device["vram_total_gb"] == N1X_POOL_GB


def test_the_poll_never_pins_a_cuda_context(monkeypatch):
    """mem_get_info pins a CUDA primary context that is never released."""
    _cuda_host(monkeypatch, _N1XProps())
    _host_memory(monkeypatch)
    _smi_utilization(monkeypatch, [_util_row()])

    def _forbidden(*args, **kwargs):
        raise AssertionError("mem_get_info pins a primary context on the /api/system poll")

    monkeypatch.setattr(hw, "trusted_mem_get_info", _forbidden)
    monkeypatch.setattr(hw, "_torch_get_per_device_info", _forbidden)

    assert hw.get_visible_gpu_utilization()["devices"][0]["vram_total_gb"] == N1X_POOL_GB


def test_a_torch_that_cannot_answer_keeps_the_cli_rows(monkeypatch):
    _cuda_host(monkeypatch, _N1XProps())
    _host_memory(monkeypatch)
    monkeypatch.setattr(hw, "_torch_get_device_module", lambda: (None, None))
    _smi_utilization(monkeypatch, [_util_row()])

    device = hw.get_visible_gpu_utilization()["devices"][0]

    assert device["vram_total_gb"] == N1X_CARVE_OUT_GB
    assert device["vram_used_gb"] == N1X_USED_GB


def test_a_host_memory_probe_failure_still_widens_the_total(monkeypatch):
    _cuda_host(monkeypatch, _N1XProps())

    def _boom():
        raise RuntimeError("no host counters here")

    monkeypatch.setattr(psutil, "virtual_memory", _boom)
    monkeypatch.setattr(LlamaCppBackend, "_cgroup_available_memory_mib", staticmethod(lambda: None))
    _smi_utilization(monkeypatch, [_util_row()])

    device = hw.get_visible_gpu_utilization()["devices"][0]

    assert device["vram_total_gb"] == N1X_POOL_GB
    # memory.used is carve-out scoped; pairing it with the POOL total would invent free space.
    cli_free_gb = round(N1X_CARVE_OUT_GB - N1X_USED_GB, 2)
    assert device["vram_total_gb"] - device["vram_used_gb"] == pytest.approx(cli_free_gb, abs = 0.01)


def test_the_predicate_is_the_whole_rule():
    assert hw._integrated_total_is_understated(None, 121.0) is True
    assert hw._integrated_total_is_understated(N1X_CARVE_OUT_GB, N1X_POOL_GB) is True
    assert hw._integrated_total_is_understated(45.39, 45.39) is False
    assert hw._integrated_total_is_understated(45.39, 45.40) is False
    assert hw._integrated_total_is_understated(45.39, 8.0) is False
    assert hw._integrated_total_is_understated(8.0, None) is False
    assert hw._integrated_total_is_understated(8.0, 0) is False


def _llama_common(monkeypatch, avail_mib):
    # A Windows runner's live commit must not cap the shared pool.
    monkeypatch.setattr(
        "core.inference.llama_cpp._windows_integrated_cuda_commit_mib", lambda *_a: None
    )
    monkeypatch.setattr(LlamaCppBackend, "_INTEGRATED_CUDA_IDS", {})
    monkeypatch.setattr(LlamaCppBackend, "_INTEGRATED_CUDA_POOL_MIB", {})
    monkeypatch.setattr(LlamaCppBackend, "_find_llama_server_binary", staticmethod(lambda: None))
    monkeypatch.setattr(LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda b: False))
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: avail_mib)
    )
    monkeypatch.setattr(LlamaCppBackend, "_cgroup_available_memory_mib", staticmethod(lambda: None))
    monkeypatch.setattr(LlamaCppBackend, "_visible_devices_mask", staticmethod(lambda name: None))
    monkeypatch.setattr(
        LlamaCppBackend, "_resolve_visible_physical_ids", staticmethod(lambda: None)
    )
    # None means no mask, so clear the env too; PCI_BUS_ID mirrors main.py.
    for _var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(_var, raising = False)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")


def _integrated_llama_host(monkeypatch, avail_mib = int(HOST_AVAILABLE_GB * 1024)):
    _llama_common(monkeypatch, avail_mib)
    monkeypatch.setattr(LlamaCppBackend, "_integrated_cuda_gpu_ids", staticmethod(lambda: {0}))
    monkeypatch.setattr(
        LlamaCppBackend,
        "_integrated_cuda_pool_total_mib",
        staticmethod(lambda: {0: N1X_POOL_MIB}),
    )


def _discrete_llama_host(monkeypatch, avail_mib = 32000):
    _llama_common(monkeypatch, avail_mib)
    monkeypatch.setattr(LlamaCppBackend, "_integrated_cuda_gpu_ids", staticmethod(lambda: set()))
    monkeypatch.setattr(
        LlamaCppBackend, "_integrated_cuda_pool_total_mib", staticmethod(lambda: {})
    )


def _smi_free_total(monkeypatch, rows):
    stdout = "\n".join(f"{idx}, {free}, {total}" for idx, free, total in rows)
    monkeypatch.setattr(
        "core.inference.llama_cpp.subprocess.run",
        lambda *a, **k: types.SimpleNamespace(returncode = 0, stdout = stdout, stderr = ""),
    )


def test_a_cgroup_ceiling_survives_the_never_shrink_floor(monkeypatch):
    _integrated_llama_host(monkeypatch, avail_mib = 40000)
    monkeypatch.setattr(LlamaCppBackend, "_cgroup_available_memory_mib", staticmethod(lambda: 2048))

    rows = LlamaCppBackend._widen_integrated_cuda_rows([(0, 6000, N1X_CARVE_OUT_MIB)])

    assert rows[0][1] <= 2048, rows
    # A total of 0 is the shared-pool marker.
    assert rows[0][2] == 0


def test_an_unmappable_mask_refuses_the_join_under_any_ordering(monkeypatch):
    _llama_common(monkeypatch, avail_mib = 43000)
    # A UUID mask cannot be parsed, so CLI rows are never filtered to match it.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-deadbeef-0000-0000-0000-000000000003")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setattr(LlamaCppBackend, "_integrated_cuda_gpu_ids", staticmethod(lambda: {1}))
    monkeypatch.setattr(
        LlamaCppBackend,
        "_integrated_cuda_pool_total_mib",
        staticmethod(lambda: {1: N1X_POOL_MIB}),
    )
    smi_rows = [(0, 2256, N1X_CARVE_OUT_MIB), (1, 20000, 24564)]

    assert LlamaCppBackend._widen_integrated_cuda_rows(list(smi_rows)) == smi_rows


def test_a_blank_total_is_still_filled_on_a_discrete_card(monkeypatch):
    _cuda_host(monkeypatch, _DiscreteProps())
    devices = [{"index": 0, "visible_ordinal": 0, "memory_total_gb": None}]

    complete = hw._repair_smi_visible_devices(devices, [0])

    assert complete is True
    assert devices[0]["memory_total_gb"] == 24.0
    assert devices[0].get("unified_memory") is not True
    assert devices[0].get("shared_memory") is not True


def test_a_numeric_mask_under_fastest_first_refuses_the_join(monkeypatch):
    _llama_common(monkeypatch, avail_mib = 43000)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    monkeypatch.setattr(
        LlamaCppBackend, "_resolve_visible_physical_ids", staticmethod(lambda: [0, 1])
    )
    monkeypatch.setattr(LlamaCppBackend, "_integrated_cuda_gpu_ids", staticmethod(lambda: {1}))
    monkeypatch.setattr(
        LlamaCppBackend,
        "_integrated_cuda_pool_total_mib",
        staticmethod(lambda: {1: N1X_POOL_MIB}),
    )
    smi_rows = [(0, 2256, N1X_CARVE_OUT_MIB), (1, 20000, 24564)]

    assert LlamaCppBackend._widen_integrated_cuda_rows(list(smi_rows)) == smi_rows

    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    widened = LlamaCppBackend._widen_integrated_cuda_rows(list(smi_rows))
    assert widened[0] == smi_rows[0]
    assert widened[1][2] == N1X_POOL_MIB


def test_the_widened_utilization_is_capped_by_the_cgroup(monkeypatch):
    _cuda_host(monkeypatch, _N1XProps())
    _host_memory(monkeypatch)
    monkeypatch.setattr(LlamaCppBackend, "_cgroup_available_memory_mib", staticmethod(lambda: 2048))
    utilization = {
        "devices": [
            {
                "index": 0,
                "visible_ordinal": 0,
                "vram_total_gb": N1X_CARVE_OUT_GB,
                "vram_used_gb": N1X_USED_GB,
                "vram_utilization_pct": 72.2,
            }
        ]
    }

    hw._reconcile_cuda_integrated_memory(utilization, [0])
    device = utilization["devices"][0]

    assert device["vram_total_gb"] == N1X_POOL_GB
    free_gb = device["vram_total_gb"] - device["vram_used_gb"]
    assert free_gb == pytest.approx(2.0, abs = 0.01), device


def test_one_surviving_row_is_not_proof_of_one_gpu(monkeypatch):
    _llama_common(monkeypatch, avail_mib = 43000)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    monkeypatch.setattr(LlamaCppBackend, "_integrated_cuda_gpu_ids", staticmethod(lambda: {1}))
    monkeypatch.setattr(
        LlamaCppBackend,
        "_integrated_cuda_pool_total_mib",
        staticmethod(lambda: {1: N1X_POOL_MIB}),
    )
    # Index 1 is the discrete card; the integrated row is the one that dropped.
    smi_rows = [(1, 20000, 24564)]

    assert LlamaCppBackend._widen_integrated_cuda_rows(list(smi_rows)) == smi_rows


def test_the_nvml_fallback_is_widened_too(monkeypatch):
    _integrated_llama_host(monkeypatch)
    monkeypatch.setattr(
        "core.inference.llama_cpp.subprocess.run",
        lambda *a, **k: types.SimpleNamespace(returncode = 1, stdout = "", stderr = "no smi"),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_get_gpu_memory_nvml",
        staticmethod(lambda: [(0, 2256, N1X_CARVE_OUT_MIB)]),
    )

    rows = LlamaCppBackend._get_gpu_memory()

    assert rows[0][2] == N1X_POOL_MIB, rows
    assert rows[0][1] > N1X_CARVE_OUT_MIB, rows
