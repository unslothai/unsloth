# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import types

import psutil
import pytest
import utils.hardware.hardware as hw
from utils.hardware import nvidia

GIB = 1 << 30
MIB = 1 << 20
SPARK_TOTAL_BYTES = 124609 * MIB
SPARK_TOTAL_GB = round(SPARK_TOTAL_BYTES / GIB, 2)


@pytest.fixture(autouse = True)
def _linux(monkeypatch):
    monkeypatch.setattr(hw.platform, "system", lambda: "Linux")


def test_spark_npu_is_not_a_cuda_gpu_even_when_smi_lists_it(monkeypatch):
    monkeypatch.setattr(
        nvidia.gpu_query,
        "run_nvidia_smi",
        lambda *a, **k: types.SimpleNamespace(
            returncode = 0,
            stdout = "0, NVIDIA RTX Spark N1X, 8128\n1, NVIDIA NPU, [N/A]\n",
        ),
    )
    result = nvidia.get_backend_visible_gpu_info([0, 1], None)
    assert result["available"] is True
    assert [(d["index"], d["name"]) for d in result["devices"]] == [(0, "NVIDIA RTX Spark N1X")]
    assert len(nvidia.get_physical_gpu_inventory()["devices"]) == 1


def test_npu_exclusion_keeps_real_gpus_with_unknown_memory_and_physical_ids(monkeypatch):
    monkeypatch.setattr(
        nvidia.gpu_query,
        "run_nvidia_smi",
        lambda *a, **k: types.SimpleNamespace(
            returncode = 0,
            stdout = "0, NVIDIA NPU, [N/A]\n1, NVIDIA GB10, [N/A]\n2, NVIDIA H100, 81920\n",
        ),
    )
    rows = nvidia._query_gpu_inventory("test")
    assert [d["index"] for d in rows] == [1, 2]
    assert rows[0]["memory_total_gb"] is None
    assert rows[1]["memory_total_gb"] == 80


@pytest.mark.parametrize("ids, mask", [([0, 1], None), (None, "GPU-aa")])
def test_the_npu_does_not_hide_the_free_memory_of_the_card(monkeypatch, ids, mask):
    from core.inference.orchestrator import InferenceOrchestrator

    cards = [
        {"index": "0", "uuid": "GPU-aa", "memory.total": "61440", "memory.used": "9216"}
        | {"memory.free": "52224", "name": "NVIDIA RTX Spark N1X"},
        {"index": "1", "uuid": "GPU-bb", "name": "NVIDIA NPU"},
    ]

    def smi(argv, **kwargs):
        fields = next(a for a in argv if a.startswith("--query-gpu=")).split("=", 1)[1].split(",")
        rows = [", ".join(card.get(field, "[N/A]") for field in fields) for card in cards]
        return types.SimpleNamespace(returncode = 0, stdout = "\n".join(rows))

    monkeypatch.setattr(nvidia.gpu_query, "run_nvidia_smi", smi)
    used = nvidia.get_visible_gpu_utilization(ids, mask)
    assert [(d["index"], d["vram_total_gb"]) for d in used["devices"]] == [(0, 60.0)]
    monkeypatch.setattr("utils.hardware.get_visible_gpu_utilization", lambda: used)
    assert InferenceOrchestrator._free_vram_mib() == {0: 52224}


@pytest.mark.parametrize(
    "names, count",
    [
        (["NVIDIA RTX Spark N1X", "NVIDIA NPU"], 1),
        (["NVIDIA NPU", "NVIDIA GB10"], 2),
        (["NVIDIA GB10", "NVIDIA GB10"], 2),
    ],
)
def test_the_npu_is_not_counted_as_a_second_card(monkeypatch, names, count):
    listing = "".join(f"GPU {i}: {name} (UUID: GPU-{i})\n" for i, name in enumerate(names))
    monkeypatch.setattr(
        nvidia.gpu_query,
        "run_nvidia_smi",
        lambda argv, **kwargs: types.SimpleNamespace(returncode = 0, stdout = listing),
    )
    assert nvidia.get_physical_gpu_count(gpu_rows_only = True) == count


def test_the_npu_does_not_hide_the_sole_card_from_the_image_engine(monkeypatch):
    from core.inference import sd_cpp_backend

    cards = [
        {"memory.total": "61440", "memory.used": "9216", "name": "NVIDIA RTX Spark N1X"},
        {"name": "NVIDIA NPU"},
    ]
    monkeypatch.setattr(
        nvidia,
        "query_rows",
        lambda fields, timeout = 5: [
            [card.get(field, "[N/A]") for field in fields.split(",")] for card in cards
        ],
    )
    assert sd_cpp_backend._sole_nvidia_card_mib() == (52224, 61440)


class _SparkProps:
    name = "NVIDIA GB10"
    total_memory = SPARK_TOTAL_BYTES
    is_integrated = 1
    gcnArchName = ""


class _DiscreteProps:
    name = "NVIDIA GB200"
    total_memory = 183 * GIB
    is_integrated = 0
    gcnArchName = ""


def _torch_module(props) -> types.SimpleNamespace:
    return types.SimpleNamespace(get_device_properties = lambda ordinal: props)


def _not_hip(monkeypatch) -> None:
    """Stub non-HIP: real torch on a ROCm host inverts every integrated-CUDA check."""
    monkeypatch.setitem(
        sys.modules, "torch", types.SimpleNamespace(version = types.SimpleNamespace(hip = None))
    )


def _cuda_host(monkeypatch, props) -> None:
    _not_hip(monkeypatch)
    monkeypatch.setattr(hw, "IS_ROCM", False)
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CUDA)
    monkeypatch.setattr(hw, "get_parent_visible_gpu_ids", lambda: [0])
    monkeypatch.setattr(
        hw,
        "_get_parent_visible_gpu_spec",
        lambda: {"raw": "0", "numeric_ids": [0], "supports_explicit_gpu_ids": True},
    )
    monkeypatch.setattr(hw, "_torch_get_device_module", lambda: (_torch_module(props), "cuda"))


def _smi_rows(monkeypatch, memory_total_gb) -> None:
    monkeypatch.setattr(
        nvidia,
        "_query_gpu_inventory",
        lambda caller: [{"index": 0, "name": "NVIDIA GB10", "memory_total_gb": memory_total_gb}],
    )


def test_spark_recovers_the_capacity_nvidia_smi_will_not_report(monkeypatch):
    _cuda_host(monkeypatch, _SparkProps())
    _smi_rows(monkeypatch, None)

    result = hw.get_backend_visible_gpu_info()
    device = result["devices"][0]

    assert result["available"] is True
    assert device["name"] == "NVIDIA GB10"
    assert device["memory_total_gb"] == SPARK_TOTAL_GB


def test_spark_is_reported_as_one_pool_not_two(monkeypatch):
    _cuda_host(monkeypatch, _SparkProps())
    _smi_rows(monkeypatch, None)

    device = hw.get_backend_visible_gpu_info()["devices"][0]

    assert device["unified_memory"] is True
    assert device["shared_memory_host_backed_gb"] == SPARK_TOTAL_GB


def test_readable_smi_capacity_is_kept_as_is(monkeypatch):
    _cuda_host(monkeypatch, _DiscreteProps())
    _smi_rows(monkeypatch, 23.99)

    device = hw.get_backend_visible_gpu_info()["devices"][0]

    assert device["memory_total_gb"] == 23.99
    assert device.get("unified_memory") is not True


def test_torch_fallback_also_flags_the_integrated_pool(monkeypatch):
    _cuda_host(monkeypatch, _SparkProps())
    monkeypatch.setattr(nvidia, "_query_gpu_inventory", lambda caller: None)

    device = hw.get_backend_visible_gpu_info()["devices"][0]

    assert device["memory_total_gb"] == SPARK_TOTAL_GB
    assert device["unified_memory"] is True
    assert device["shared_memory_host_backed_gb"] == SPARK_TOTAL_GB


def test_rocm_is_not_classified_by_the_cuda_integrated_flag(monkeypatch):
    """HIP left that field unassigned before 6.2, so reading it there calls a card unified."""
    props = _SparkProps()
    monkeypatch.setattr(hw, "IS_ROCM", True)

    assert hw._cuda_props_are_integrated(props) is False


def test_a_readable_smi_host_is_classified_but_never_rewritten(monkeypatch):
    _cuda_host(monkeypatch, _DiscreteProps())
    _smi_rows(monkeypatch, 23.99)

    def _forbidden(*args, **kwargs):
        raise AssertionError("mem_get_info pins a primary context on the /api/system poll")

    monkeypatch.setattr(hw, "trusted_mem_get_info", _forbidden)

    device = hw.get_backend_visible_gpu_info()["devices"][0]

    assert device["memory_total_gb"] == 23.99
    assert device.get("unified_memory") is not True


def test_multi_gpu_smi_host_is_untouched(monkeypatch):
    _cuda_host(monkeypatch, _DiscreteProps())
    monkeypatch.setattr(
        hw,
        "_get_parent_visible_gpu_spec",
        lambda: {"raw": "0,1", "numeric_ids": [0, 1], "supports_explicit_gpu_ids": True},
    )
    monkeypatch.setattr(
        nvidia,
        "_query_gpu_inventory",
        lambda caller: [
            {"index": 0, "name": "NVIDIA H100", "memory_total_gb": 79.65},
            {"index": 1, "name": "NVIDIA H100", "memory_total_gb": 79.65},
        ],
    )

    devices = hw.get_backend_visible_gpu_info()["devices"]

    assert [d["memory_total_gb"] for d in devices] == [79.65, 79.65]
    assert not any(d.get("unified_memory") for d in devices)
    assert not any(d.get("shared_memory_host_backed_gb") for d in devices)


def test_xpu_is_not_classified_by_the_cuda_integrated_flag(monkeypatch):
    _not_hip(monkeypatch)
    monkeypatch.setattr(hw, "IS_ROCM", False)
    assert hw._cuda_props_are_integrated(_SparkProps(), "xpu") is False
    assert hw._cuda_props_are_integrated(_SparkProps(), None) is False
    assert hw._cuda_props_are_integrated(_SparkProps(), "cuda") is True


def test_an_unsizeable_card_is_still_reported_when_torch_cannot_answer(monkeypatch):
    _cuda_host(monkeypatch, _SparkProps())
    _smi_rows(monkeypatch, None)
    monkeypatch.setattr(hw, "_torch_get_device_module", lambda: (None, None))

    result = hw.get_backend_visible_gpu_info()

    assert result["available"] is True
    assert result["devices"][0]["name"] == "NVIDIA GB10"
    assert result["devices"][0]["memory_total_gb"] is None


def _smi_utilization(
    monkeypatch,
    vram_total_gb,
    vram_used_gb = None,
) -> dict:
    payload = {
        "available": True,
        "devices": [
            {
                "index": 0,
                "index_kind": "physical",
                "visible_ordinal": 0,
                "gpu_utilization_pct": 0.0,
                "temperature_c": 46.0,
                "vram_used_gb": vram_used_gb,
                "vram_total_gb": vram_total_gb,
                "vram_utilization_pct": None,
                "power_draw_w": 12.09,
                "power_limit_w": None,
                "power_utilization_pct": None,
            }
        ],
        "backend_cuda_visible_devices": "0",
        "parent_visible_gpu_ids": [0],
        "index_kind": "physical",
    }
    monkeypatch.setattr(hw, "_smi_query", lambda *a, **k: payload)
    return payload


def test_monitor_sizes_the_spark_instead_of_showing_unknown(monkeypatch):
    _cuda_host(monkeypatch, _SparkProps())
    _smi_utilization(monkeypatch, vram_total_gb = None)
    import psutil

    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: types.SimpleNamespace(total = 121 * GIB, available = 100 * GIB),
    )

    device = hw.get_gpu_utilization()["devices"][0]

    assert device["vram_total_gb"] == SPARK_TOTAL_GB
    assert device["vram_used_gb"] == 21.0
    assert device["vram_utilization_pct"] == round(21.0 / SPARK_TOTAL_GB * 100, 1)
    assert device["gpu_utilization_pct"] == 0.0
    assert device["temperature_c"] == 46.0
    assert device["power_draw_w"] == 12.09


def test_monitor_leaves_a_readable_card_alone(monkeypatch):
    _cuda_host(monkeypatch, _DiscreteProps())
    _smi_utilization(monkeypatch, vram_total_gb = 79.65, vram_used_gb = 12.0)

    def _forbidden(*args, **kwargs):
        raise AssertionError("torch inventory consulted for a card nvidia-smi could size")

    monkeypatch.setattr(hw, "_torch_get_device_inventory", _forbidden)

    device = hw.get_gpu_utilization()["devices"][0]

    assert (device["vram_total_gb"], device["vram_used_gb"]) == (79.65, 12.0)


def test_monitor_does_not_size_a_discrete_card_smi_could_not_read(monkeypatch):
    """An unreadable DISCRETE card keeps its unknown: host RAM is not its VRAM."""
    _cuda_host(monkeypatch, _DiscreteProps())
    _smi_utilization(monkeypatch, vram_total_gb = None)

    device = hw.get_gpu_utilization()["devices"][0]

    assert device["vram_total_gb"] is None
    assert device["vram_used_gb"] is None


def test_monitor_reconciliation_creates_no_driver_context(monkeypatch):
    """mem_get_info on a 3-5s poll would pin a CUDA context for the process life."""
    _cuda_host(monkeypatch, _SparkProps())
    _smi_utilization(monkeypatch, vram_total_gb = None)

    def _forbidden(*args, **kwargs):
        raise AssertionError("the monitor poll reached the occupancy probe")

    monkeypatch.setattr(hw, "_torch_get_per_device_info", _forbidden)

    assert hw.get_gpu_utilization()["devices"][0]["vram_total_gb"] == SPARK_TOTAL_GB


def test_a_hip_torch_is_never_read_with_the_cuda_rule(monkeypatch):
    """Read version.hip directly; IS_ROCM is published only after detection settles."""
    monkeypatch.setattr(hw, "IS_ROCM", False)
    monkeypatch.setitem(
        sys.modules, "torch", types.SimpleNamespace(version = types.SimpleNamespace(hip = "6.2.0"))
    )

    assert hw._cuda_props_are_integrated(_SparkProps(), "cuda") is False


def _smi_visible_utilization(monkeypatch, rows) -> dict:
    payload = {
        "available": True,
        "devices": rows,
        "backend_cuda_visible_devices": "0",
        "parent_visible_gpu_ids": [0],
        "index_kind": "physical",
    }
    monkeypatch.setattr(hw, "_smi_query", lambda *a, **k: payload)
    return payload


def _unsized_row(
    index = 0,
    ordinal = 0,
    index_kind = "physical",
) -> dict:
    return {
        "index": index,
        "index_kind": index_kind,
        "visible_ordinal": ordinal,
        "gpu_utilization_pct": 0.0,
        "temperature_c": 46.0,
        "vram_used_gb": None,
        "vram_total_gb": None,
        "vram_utilization_pct": None,
        "power_draw_w": 12.09,
        "power_limit_w": None,
        "power_utilization_pct": None,
    }


def test_the_system_poll_function_is_the_one_that_gets_repaired(monkeypatch):
    _cuda_host(monkeypatch, _SparkProps())
    _smi_visible_utilization(monkeypatch, [_unsized_row()])
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: types.SimpleNamespace(total = 121 * GIB, available = 100 * GIB),
    )

    device = hw.get_visible_gpu_utilization()["devices"][0]

    assert device["vram_total_gb"] == SPARK_TOTAL_GB
    assert device["vram_used_gb"] == 21.0


def test_a_uuid_mask_still_reaches_the_reconciliation(monkeypatch):
    """A UUID or MIG mask gives numeric_ids=None: join on visible_ordinal."""
    _cuda_host(monkeypatch, _SparkProps())
    monkeypatch.setattr(
        hw,
        "_get_parent_visible_gpu_spec",
        lambda: {"raw": "GPU-9254a6cb", "numeric_ids": None, "supports_explicit_gpu_ids": False},
    )
    monkeypatch.setattr(hw, "_torch_get_physical_gpu_count", lambda: 1)
    _smi_visible_utilization(monkeypatch, [_unsized_row(index = 0, index_kind = "relative")])

    device = hw.get_visible_gpu_utilization()["devices"][0]

    assert device["vram_total_gb"] == SPARK_TOTAL_GB


def test_a_mismatched_device_order_refuses_the_join(monkeypatch):
    """FASTEST_FIRST makes torch ordinals differ from nvidia-smi rows."""
    _cuda_host(monkeypatch, _DiscreteProps())
    monkeypatch.setattr(hw, "_cuda_order_matches_smi", lambda: False)
    _smi_rows(monkeypatch, None)

    assert hw._integrated_cuda_inventory([0]) == ({}, "index")

    # Keep the SMI rows: the torch fallback labels rows by mask ids, a wrong join.
    device = hw.get_backend_visible_gpu_info()["devices"][0]
    assert device["name"] == "NVIDIA GB10"
    assert device["memory_total_gb"] is None
    assert device.get("unified_memory") is not True


def test_a_partial_torch_inventory_never_drops_an_smi_card(monkeypatch):
    """Torch omits a failed device, so a short list must not drop the SMI cards."""
    _cuda_host(monkeypatch, _SparkProps())
    monkeypatch.setattr(
        hw,
        "_get_parent_visible_gpu_spec",
        lambda: {"raw": "0,1", "numeric_ids": [0, 1], "supports_explicit_gpu_ids": True},
    )
    monkeypatch.setattr(hw, "get_parent_visible_gpu_ids", lambda: [0, 1])
    monkeypatch.setattr(
        nvidia,
        "_query_gpu_inventory",
        lambda caller: [
            {"index": 0, "name": "NVIDIA GB10", "memory_total_gb": None},
            {"index": 1, "name": "NVIDIA GB10", "memory_total_gb": None},
        ],
    )
    monkeypatch.setattr(
        hw,
        "_torch_get_device_inventory",
        lambda indices: [
            {
                "index": 0,
                "visible_ordinal": 0,
                "name": "NVIDIA GB10",
                "total_gb": SPARK_TOTAL_GB,
                "used_gb": None,
                "shared_memory": False,
                "shared_memory_host_backed_gb": None,
                "_rocm_known_unified": False,
                "_rocm_gfx": "",
                "_cuda_integrated": True,
            }
        ],
    )

    result = hw.get_backend_visible_gpu_info()

    assert len(result["devices"]) == 2
    assert [d["name"] for d in result["devices"]] == ["NVIDIA GB10", "NVIDIA GB10"]


def test_a_repaired_spark_row_is_marked_shared(monkeypatch):
    """gpu-vram.ts splits pools on shared_memory alone."""
    _cuda_host(monkeypatch, _SparkProps())
    _smi_rows(monkeypatch, None)

    device = hw.get_backend_visible_gpu_info()["devices"][0]

    assert device["shared_memory"] is True
    assert device["unified_memory"] is True
    assert device["shared_memory_host_backed_gb"] == SPARK_TOTAL_GB


def test_a_discrete_card_is_never_marked_shared(monkeypatch):
    _cuda_host(monkeypatch, _DiscreteProps())
    _smi_rows(monkeypatch, None)

    device = hw.get_backend_visible_gpu_info()["devices"][0]

    assert device.get("shared_memory") is not True
    assert device.get("unified_memory") is not True


def test_a_known_usage_still_gets_its_percentage(monkeypatch):
    _cuda_host(monkeypatch, _SparkProps())
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: types.SimpleNamespace(total = 121 * GIB, available = 101 * GIB),
    )
    utilization = {
        "devices": [
            {
                "index": 0,
                "visible_ordinal": 0,
                "vram_total_gb": None,
                "vram_used_gb": 30.0,
                "vram_utilization_pct": None,
            }
        ]
    }

    hw._reconcile_cuda_integrated_memory(utilization, [0])
    device = utilization["devices"][0]

    assert device["vram_total_gb"] == SPARK_TOTAL_GB
    assert device["vram_used_gb"] == 30.0
    assert device["vram_utilization_pct"] == round((30.0 / SPARK_TOTAL_GB) * 100, 1)
