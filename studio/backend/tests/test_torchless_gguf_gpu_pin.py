# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#22649: GGUF GPU picks on a --no-torch install with a CUDA llama.cpp."""

import asyncio
import sys
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import main


def _refuse(*args, **kwargs):
    raise AssertionError("this reader must not run")


def _torchless_host(
    monkeypatch,
    cards,
    *,
    device = "cpu",
    is_rocm = False,
    llama_backend = "cuda",
):
    import utils.hardware as hardware
    import utils.hardware.amd as amd
    import utils.hardware.hardware as hw
    import utils.hardware.nvidia as nvidia
    from core.inference.llama_cpp import LlamaCppBackend

    if device == "cpu":
        training = {"available": False, "backend": "cpu", "devices": []}
    else:
        training = {
            "available": True,
            "backend": "rocm" if is_rocm else device,
            "index_kind": "physical",
            "devices": [
                {
                    "index": 0,
                    "index_kind": "physical",
                    "name": "torch card",
                    "memory_total_gb": 32.0,
                }
            ],
        }
    monkeypatch.setattr(hardware, "get_backend_visible_gpu_info", lambda: training)
    monkeypatch.setattr(
        hardware,
        "get_visible_gpu_utilization",
        lambda: {"available": False, "backend": training["backend"], "devices": []},
    )
    monkeypatch.setattr(hardware, "get_vulkan_inference_gpu_info", lambda: None)
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType(device))
    monkeypatch.setattr(hardware, "get_device", lambda: hw.DeviceType(device))
    monkeypatch.setattr(hw, "IS_ROCM", is_rocm)
    monkeypatch.setattr(hw, "_installed_llama_backend", lambda: llama_backend)
    monkeypatch.setattr(LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda *a: False))
    monkeypatch.setattr(
        LlamaCppBackend, "_installed_ggml_backends", staticmethod(lambda: {llama_backend})
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_backend_lacks_gpu_lib", staticmethod(lambda binary = None: False)
    )
    monkeypatch.setattr(
        nvidia,
        "get_physical_gpu_inventory",
        lambda: {
            "available": True,
            "devices": [
                {"vendor": "nvidia", "index": i, "name": name, "memory_total_gb": total}
                for i, (name, total) in enumerate(cards)
            ],
        },
    )
    monkeypatch.setattr(
        nvidia,
        "get_visible_gpu_utilization",
        lambda ids, parent_cuda_visible_devices = None: {
            "devices": [{"index": i, "vram_used_gb": 1.0} for i in ids]
        },
    )
    monkeypatch.setattr(amd, "get_gpu_vram_report", _refuse)
    import utils.hardware.mig as mig

    monkeypatch.setattr(mig, "visible_devices", lambda **kwargs: None)
    monkeypatch.setattr(mig, "_smi_ids_answer", None, raising = False)
    monkeypatch.setattr(nvidia, "get_mig_gpu_indices_or_none", lambda: set())
    monkeypatch.setattr(nvidia, "get_mig_mode_gpu_indices_or_none", lambda: set())
    monkeypatch.setattr(main, "_system_gpu_cache", None)
    for name in (
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
    ):
        monkeypatch.delenv(name, raising = False)


_TWO_CARDS = [("NVIDIA GeForce RTX 5060 Ti", 16.0), ("NVIDIA GeForce RTX 4070 Ti SUPER", 16.0)]


def _system():
    return main._get_cached_system_gpu_info(SimpleNamespace(debug = lambda *args: None))


def test_torchless_two_cards_are_pinnable_without_pci_bus_id(monkeypatch):
    _torchless_host(monkeypatch, _TWO_CARDS)

    gpu, inference_gpu = _system()

    assert gpu["devices"] == []
    assert inference_gpu["backend"] == "cuda"
    assert inference_gpu["gguf_gpu_ids_supported"] is True
    assert [
        (d["index"], d["index_kind"], d["visible_ordinal"]) for d in inference_gpu["devices"]
    ] == [
        (0, "physical", 0),
        (1, "physical", 1),
    ]


def test_torchless_single_card_is_pinnable(monkeypatch):
    _torchless_host(monkeypatch, _TWO_CARDS[:1])

    _, inference_gpu = _system()

    assert inference_gpu["gguf_gpu_ids_supported"] is True
    assert [d["index"] for d in inference_gpu["devices"]] == [0]


def test_torchless_numeric_mask_still_needs_pci_bus_id(monkeypatch):
    _torchless_host(monkeypatch, _TWO_CARDS)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")

    gpu, inference_gpu = _system()

    assert inference_gpu is gpu

    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setattr(main, "_system_gpu_cache", None)
    _, inference_gpu = _system()
    assert inference_gpu["gguf_gpu_ids_supported"] is True
    assert [d["index"] for d in inference_gpu["devices"]] == [1, 0]


def test_rocm_torch_beside_a_cuda_llama_cpp_keeps_picks_off(monkeypatch):
    _torchless_host(monkeypatch, _TWO_CARDS[:1], device = "cuda", is_rocm = True)

    _, inference_gpu = _system()

    assert inference_gpu["backend"] == "cuda"
    assert inference_gpu["gguf_gpu_ids_supported"] is False


def test_rocm_torch_beside_a_cuda_llama_cpp_still_declines_unordered_multi_gpu(monkeypatch):
    _torchless_host(monkeypatch, _TWO_CARDS, device = "cuda", is_rocm = True)

    gpu, inference_gpu = _system()

    assert inference_gpu is gpu


def test_torchless_gpu_ids_need_a_cuda_llama_cpp(monkeypatch):
    import utils.hardware.hardware as hw

    _torchless_host(monkeypatch, _TWO_CARDS)
    assert hw.torchless_cuda_gpu_ids() == [0, 1]

    monkeypatch.setattr(hw, "_installed_llama_backend", lambda: None)
    assert hw.torchless_cuda_gpu_ids() is None
    monkeypatch.setattr(hw, "_installed_llama_backend", lambda: "cuda")
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CUDA)
    assert hw.torchless_cuda_gpu_ids() is None


def test_torchless_uuid_mask_offers_no_ids(monkeypatch):
    import utils.hardware.hardware as hw

    _torchless_host(monkeypatch, _TWO_CARDS)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-8a1b2c3d")

    assert hw.torchless_cuda_gpu_ids() == []


async def _inline_to_thread(func, /, *args, **kwargs):
    return func(*args, **kwargs)


def _route(monkeypatch):
    from routes import inference as route

    monkeypatch.setattr(route.asyncio, "to_thread", _inline_to_thread)
    monkeypatch.setattr(
        route,
        "get_llama_cpp_backend",
        lambda: SimpleNamespace(
            is_vulkan_build = lambda: False,
            _backend_lacks_gpu_lib = lambda *a, **k: False,
        ),
    )
    return route


def test_route_accepts_a_torchless_pick_in_picker_order(monkeypatch):
    _torchless_host(monkeypatch, _TWO_CARDS)
    route = _route(monkeypatch)
    config = SimpleNamespace(is_gguf = True)

    resolved, vulkan = asyncio.run(
        route._resolve_gguf_gpu_ids_for_request(config, [1, 0], diffusion_kind = False)
    )

    assert (resolved, vulkan) == ([1, 0], False)


@pytest.mark.parametrize(
    "ids, message",
    [([2], "not among the GPUs llama.cpp can use here: [0, 1]"), ([0, 0], "duplicate GPU IDs")],
)
def test_route_rejects_unknown_or_duplicate_torchless_ids(monkeypatch, ids, message):
    _torchless_host(monkeypatch, _TWO_CARDS)
    route = _route(monkeypatch)

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            route._resolve_gguf_gpu_ids_for_request(
                SimpleNamespace(is_gguf = True), ids, diffusion_kind = False
            )
        )

    assert exc_info.value.status_code == 400
    assert message in exc_info.value.detail


def test_saved_torchless_pin_still_resolves(monkeypatch):
    _torchless_host(monkeypatch, _TWO_CARDS)
    route = _route(monkeypatch)

    assert asyncio.run(route._override_gpu_ids_still_resolve([1, 0])) is True
    assert asyncio.run(route._override_gpu_ids_still_resolve([3])) is False


def test_mig_host_offers_no_torchless_picks(monkeypatch):
    import utils.hardware.hardware as hw
    import utils.hardware.mig as mig

    _torchless_host(monkeypatch, _TWO_CARDS)
    monkeypatch.setattr(sys, "platform", "linux")
    rows = [
        {"index": 0, "uuid": "MIG-a"},
        {"index": 1, "uuid": "MIG-b"},
        {"index": 2, "uuid": "MIG-c"},
    ]
    monkeypatch.setattr(mig, "visible_devices", lambda **kwargs: rows)

    assert hw.torchless_cuda_gpu_ids() is None
    _, inference_gpu = _system()
    assert not (inference_gpu.get("gguf_gpu_ids_supported") and inference_gpu["devices"])


def _mig_listing(
    monkeypatch,
    instances,
    mode,
    *,
    old_driver = False,
):
    import utils.hardware.mig as mig
    import utils.hardware.nvidia as nvidia

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(nvidia, "get_mig_gpu_indices_or_none", lambda: instances)
    monkeypatch.setattr(nvidia, "get_mig_mode_gpu_indices_or_none", lambda: mode)
    monkeypatch.setattr(mig, "_predates_r570", lambda: old_driver, raising = False)


@pytest.mark.parametrize("driver_file", [True, False])
@pytest.mark.parametrize(
    "instances, mode",
    [({0}, {0}), (None, set()), (set(), None), (set(), {0})],
    ids = ["instances", "no-listing", "no-mode", "mode-without-instances"],
)
def test_unconfirmed_mig_host_offers_no_torchless_picks(monkeypatch, instances, mode, driver_file):
    import utils.hardware.hardware as hw
    import utils.hardware.mig as mig

    _torchless_host(monkeypatch, _TWO_CARDS)
    _mig_listing(monkeypatch, instances, mode)
    monkeypatch.setattr(mig, "possible", lambda: driver_file)

    assert hw.torchless_cuda_gpu_ids() is None


def test_a_failed_listing_keeps_the_last_torchless_answer(monkeypatch):
    import utils.hardware.gpu_query as gpu_query
    import utils.hardware.hardware as hw

    _torchless_host(monkeypatch, _TWO_CARDS)
    _mig_listing(monkeypatch, set(), set())
    assert hw.torchless_cuda_gpu_ids() == [0, 1]
    _mig_listing(monkeypatch, None, set())
    assert hw.torchless_cuda_gpu_ids() == [0, 1]
    monkeypatch.setattr(gpu_query, "_static_gen", gpu_query._static_gen + 1)
    assert hw.torchless_cuda_gpu_ids() is None


def test_a_failed_listing_cannot_size_a_pre_r570_mig_card(monkeypatch):
    import utils.hardware.mig as mig

    _torchless_host(monkeypatch, _TWO_CARDS)
    _mig_listing(monkeypatch, {0}, {0}, old_driver = True)
    assert mig.smi_ids_name_cuda_cards() is True
    _mig_listing(monkeypatch, None, {0}, old_driver = True)
    assert mig.smi_ids_name_cuda_cards() is False


def test_pre_r570_mig_cards_stay_pickable_at_their_slice_size(monkeypatch):
    import utils.hardware.hardware as hw
    from core.inference.llama_cpp import LlamaCppBackend

    _torchless_host(monkeypatch, _TWO_CARDS)
    _mig_listing(monkeypatch, {0}, {0}, old_driver = True)
    monkeypatch.setattr(
        LlamaCppBackend,
        "_get_gpu_memory_nvml",
        staticmethod(lambda: [(0, 7168, 8192), (1, 15000, 16384)]),
    )

    assert hw.torchless_cuda_gpu_ids() == [0, 1]
    _, inference_gpu = _system()
    assert [(d["memory_total_gb"], d["vram_free_gb"]) for d in inference_gpu["devices"]] == [
        (8.0, 7.0),
        (16.0, 15.0),
    ]


def test_a_mig_card_without_a_slice_reading_is_not_pickable(monkeypatch):
    import utils.hardware.hardware as hw
    from core.inference.llama_cpp import LlamaCppBackend

    _torchless_host(monkeypatch, _TWO_CARDS)
    _mig_listing(monkeypatch, {0}, {0}, old_driver = True)
    monkeypatch.setattr(LlamaCppBackend, "_get_gpu_memory_nvml", staticmethod(lambda: []))

    assert hw.torchless_cuda_gpu_ids() == [1]
    _, inference_gpu = _system()
    assert [(d["index_kind"], d["vram_free_gb"]) for d in inference_gpu["devices"]] == [
        ("unresolved", None),
        ("physical", 15.0),
    ]


@pytest.mark.parametrize(
    "line, old",
    [
        (
            "NVRM version: NVIDIA UNIX x86_64 Kernel Module  535.183.01  Sun May 12 19:39:15 UTC",
            True,
        ),
        (
            "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  570.86.15  Release Build",
            False,
        ),
        ("", False),
    ],
)
def test_driver_release_is_read_from_the_kernel_module(tmp_path, line, old):
    import utils.hardware.mig as mig

    version = tmp_path / "version"
    version.write_text(line, encoding = "utf-8")
    assert mig._predates_r570(str(version)) is old
    assert mig._predates_r570(str(tmp_path / "missing")) is False


@pytest.mark.parametrize(
    "mask, ids",
    [
        ("0,-1,1", [0]),
        ("0,0", []),
        ("1,0", [1, 0]),
    ],
)
def test_torchless_ids_follow_cuda_mask_rules(monkeypatch, mask, ids):
    import utils.hardware.hardware as hw

    _torchless_host(monkeypatch, _TWO_CARDS)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)

    assert hw.torchless_cuda_gpu_ids() == ids


def test_route_rejects_a_gpu_after_a_terminating_mask_entry(monkeypatch):
    _torchless_host(monkeypatch, _TWO_CARDS)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,-1,1")
    route = _route(monkeypatch)

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            route._resolve_gguf_gpu_ids_for_request(
                SimpleNamespace(is_gguf = True), [1], diffusion_kind = False
            )
        )

    assert exc_info.value.status_code == 400
    assert "can use here: [0]" in exc_info.value.detail


@pytest.mark.parametrize(
    "mask, visible, hidden",
    [("9,0", [], 0), ("0,9,1", [0], 1), ("1,2,0", [1], 0)],
)
def test_out_of_range_cuda_index_ends_torchless_mask(monkeypatch, mask, visible, hidden):
    _torchless_host(monkeypatch, _TWO_CARDS)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)

    _, info = _system()
    assert [d["index"] for d in info["devices"]] == visible
    _assert_pin_rejected(monkeypatch, hidden)


def _assert_pin_rejected(monkeypatch, index):
    route = _route(monkeypatch)
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            route._resolve_gguf_gpu_ids_for_request(
                SimpleNamespace(is_gguf = True), [index], diffusion_kind = False
            )
        )
    assert exc_info.value.status_code == 400
    assert not asyncio.run(route._override_gpu_ids_still_resolve([index]))


@pytest.mark.parametrize("overlap", [False, True], ids = ["extra-card", "same-cards"])
def test_torchless_mixed_inventory_keeps_capacity_but_disables_pins(monkeypatch, overlap):
    from core.inference.llama_cpp import LlamaCppBackend

    _torchless_host(monkeypatch, _TWO_CARDS)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.delenv("GGML_VK_VISIBLE_DEVICES", raising = False)
    monkeypatch.setattr(
        LlamaCppBackend, "_installed_ggml_backends", staticmethod(lambda: {"cuda", "vulkan"})
    )
    extra = {
        "index": 0,
        "name": "AMD Radeon RX 7900 XTX",
        "is_igpu": False,
        "type_known": True,
        "total_mib": 24576,
        "free_mib": 23552,
    }
    rows = [extra]
    if overlap:
        rows = [{**extra, "index": i, "name": name} for i, (name, _) in enumerate(_TWO_CARDS)]
    monkeypatch.setattr(LlamaCppBackend, "vulkan_device_inventory", staticmethod(lambda: rows))

    _, info = _system()
    assert info["backend"] == ("cuda" if overlap else "cuda+vulkan")
    assert len(info["devices"]) == (2 if overlap else 3)
    assert info["gguf_gpu_ids_supported"] is False
    _assert_pin_rejected(monkeypatch, 0)
