# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#22649: on a --no-torch install with a CUDA llama.cpp, the GGUF GPU picker and the manual
tensor split it gates must come from nvidia-smi, the ids the launcher pins, since torch lists none."""

import asyncio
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
    """No torch GPU (or the given torch backend), a CUDA llama.cpp, and these nvidia-smi rows."""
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

    monkeypatch.setattr(mig, "possible", lambda: True)
    monkeypatch.setattr(mig, "visible_devices", lambda **kwargs: None)
    monkeypatch.setattr(nvidia, "get_mig_gpu_indices_or_none", lambda: set())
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
    """The reported host: two NVIDIA cards, no torch, CUDA_DEVICE_ORDER unset."""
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
    """A parent mask is re-read in CUDA's order, which only matches nvidia-smi's under PCI_BUS_ID."""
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
    """nvidia-smi rows would clash with ROCm torch's numbering: unchanged from #12251."""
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

    assert hw.torchless_cuda_gpu_ids() is None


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
    """A saved per-model pick (API auto-switch) must not be dropped as unresolvable."""
    _torchless_host(monkeypatch, _TWO_CARDS)
    route = _route(monkeypatch)

    assert asyncio.run(route._override_gpu_ids_still_resolve([1, 0])) is True
    assert asyncio.run(route._override_gpu_ids_still_resolve([3])) is False


def test_mig_host_offers_no_torchless_picks(monkeypatch):
    """R570+ MIG: the launcher pins instance ordinals, which physical SMI rows do not name."""
    import utils.hardware.hardware as hw
    import utils.hardware.mig as mig

    _torchless_host(monkeypatch, _TWO_CARDS)
    rows = [
        {"index": 0, "uuid": "MIG-a"},
        {"index": 1, "uuid": "MIG-b"},
        {"index": 2, "uuid": "MIG-c"},
    ]
    monkeypatch.setattr(mig, "visible_devices", lambda **kwargs: rows)

    assert hw.torchless_cuda_gpu_ids() is None
    _, inference_gpu = _system()
    # Nothing to pick: the empty torch inventory stands, as before this change.
    assert not (inference_gpu.get("gguf_gpu_ids_supported") and inference_gpu["devices"])


@pytest.mark.parametrize("listed", [{0}, None])
def test_unanswered_mig_probe_offers_no_torchless_picks(monkeypatch, listed):
    """visible_devices() is None for a failed or disabled probe too: MIG rows, or no listing, mean no picks."""
    import utils.hardware.hardware as hw
    import utils.hardware.nvidia as nvidia

    _torchless_host(monkeypatch, _TWO_CARDS)
    monkeypatch.setattr(nvidia, "get_mig_gpu_indices_or_none", lambda: listed)

    assert hw.torchless_cuda_gpu_ids() is None


@pytest.mark.parametrize(
    "mask, ids",
    [
        # CUDA stops at a -1: GPU 1 stays hidden although it follows in the string.
        ("0,-1,1", [0]),
        # A repeated id empties CUDA's visible set.
        ("0,0", None),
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
