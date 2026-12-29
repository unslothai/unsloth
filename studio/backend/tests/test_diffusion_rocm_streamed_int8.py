# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Krea-2 on 16 GB RX 9000 cards: int8 streams from page-locked RAM where 16 bits cannot."""

from __future__ import annotations

import mmap
import os
import sys

import pytest

from core.inference import diffusion_memory as dm

from .test_diffusion_rocm_discrete_lora_int8 import (
    KLEIN,
    KREA,
    LORA,
    RX9060XT,
    RX9070,
    fake_runtime,  # noqa: F401 - used by load
    load,  # noqa: F401
)

RX9070GRE = ("gfx1201", 12_272)
RX9060XT_8GB = ("gfx1200", 8_176)
RX7800XT = ("gfx1101", 16_368)


def _pc(
    monkeypatch,
    available,
    total = 31_415,
):
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: total)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: available)
    monkeypatch.setattr(dm, "_pin_available_mib", lambda mib: mib)
    monkeypatch.setattr(dm, "_pinned_memory_capped", lambda: False)
    monkeypatch.setattr(dm, "_is_wsl2_nvidia", lambda: False)
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda *a: True)
    monkeypatch.setattr(dm.sys, "platform", "linux")
    monkeypatch.delenv("UNSLOTH_DIFFUSION_GROUP_OFFLOAD_PIN", raising = False)


@pytest.fixture(autouse = True)
def pc_with_32_gb(monkeypatch):
    _pc(monkeypatch, available = 26_000)


@pytest.mark.parametrize("loras", [None, LORA])
@pytest.mark.parametrize("asked", [None, "int8"])
@pytest.mark.parametrize("card", [RX9060XT, RX9070])
def test_krea_streams_int8_with_int8_products(load, card, asked, loras):  # noqa: F811
    status, build, attached = load(KREA, card, loras, transformer_quant = asked)
    assert status["transformer_quant"] == "int8"
    assert build == [True]  # one build, and its products are int8 too
    assert attached == ([0] if loras else [])
    assert (
        status["speed_mode"] == "default"
    )  # compiled from the first picture: eager int8 is slower
    assert (status["resolved"]["transformer_quant"]["source"] == "auto") is (asked is None)


@pytest.mark.parametrize("card", [RX9060XT_8GB, RX9070GRE, RX7800XT])
def test_cards_of_8_and_12_gb_or_another_chip_keep_16_bits(load, card):  # noqa: F811
    status, build, _ = load(KREA, card)
    assert (status["transformer_quant"], build) == (None, [])


@pytest.mark.parametrize("total_mib, streams", [(8_176, False), (12_272, False), (16_304, True)])
def test_int8_streams_from_15_gib_of_card_memory(monkeypatch, total_mib, streams):
    from types import SimpleNamespace

    from core.inference import diffusion_rocm_discrete as rd

    monkeypatch.setattr(rd, "_card_discrete", lambda _target: True)
    monkeypatch.setattr(rd, "rocm_discrete_int8_family", lambda *_a: True)
    memory = dm.DeviceMemory("rocm", "cuda", "discrete_vram", total_mib - 70, total_mib)
    target = SimpleNamespace(device = "cuda", backend = "rocm", vendor = "amd", ordinal = 0)
    plan = SimpleNamespace(device_memory = memory, offload_policy = "group")
    assert rd.rocm_discrete_streams_int8("krea-2", target, plan) is streams


@pytest.mark.parametrize("card", [RX9060XT_8GB, RX9070GRE])
def test_a_picked_int8_on_8_and_12_gb_is_built_as_before(load, card):  # noqa: F811
    status, build, _ = load(KREA, card, transformer_quant = "int8")
    assert (status["transformer_quant"], build, status["speed_mode"]) == ("int8", [False], "off")


@pytest.mark.parametrize(
    "name", ["UNSLOTH_ROCM_DISCRETE_STREAMED_INT8", "UNSLOTH_ROCM_DISCRETE_AUTO_INT8"]
)
def test_the_switches_keep_16_bits(load, monkeypatch, name):  # noqa: F811
    monkeypatch.setenv(name, "0")
    status, build, _ = load(KREA, RX9060XT)
    assert (status["transformer_quant"], build) == (None, [])


@pytest.mark.parametrize(
    "total, available, int8",
    [(15_800, 12_500, False), (31_415, 15_000, False), (23_800, 20_000, True)],
)
def test_auto_needs_the_ram_to_page_lock_int8(load, monkeypatch, total, available, int8):  # noqa: F811
    _pc(monkeypatch, available, total)
    status, build, _ = load(KREA, RX9060XT)
    assert (status["transformer_quant"], build) == (("int8", [True]) if int8 else (None, []))
    assert load(KREA, RX9060XT, transformer_quant = "int8")[0]["transformer_quant"] == "int8"


def test_precision_off_and_low_vram_are_not_touched(load):  # noqa: F811
    status, build, _ = load(KREA, RX9060XT, transformer_quant = "none")
    assert (status["transformer_quant"], build) == (None, [])
    status, build, _ = load(KREA, RX9060XT, memory_mode = "low_vram")
    assert (status["transformer_quant"], build) == (None, [])


def test_other_models_keep_the_rule_that_int8_stays_on_the_card(load):  # noqa: F811
    status, build, _ = load(KLEIN, RX9070GRE)
    assert (status["transformer_quant"], build) == (None, [])


def _int8_model(layers = 6, width = 1024):
    torch = pytest.importorskip("torch")
    from core.inference import diffusion_native_quant as nq

    model = torch.nn.Sequential(
        *(torch.nn.Linear(width, width, bias = False, dtype = torch.bfloat16) for _ in range(layers))
    )
    nq.apply_native_weight_quant(
        model, nq.NATIVE_INT8, filter_fn = lambda m, _n: hasattr(m, "weight"), act_int8 = True
    )
    return model


def test_int8_built_in_ram_is_page_locked_in_a_pc_with_32_gb(monkeypatch):
    """The numbers of a load on an RX 9060 XT: the int8 weights already take the RAM their locked copy replaces."""
    _pc(monkeypatch, available = 12_240 + 4_712)
    assert dm._streamed_pin_plan(12_672, 4_128) == (False, True)
    assert dm._streamed_pin_plan(12_672, 4_128, reclaimable_mib = 12_500) == (True, True)
    # 16 bits come from a mapped file: nothing to free, and no room.
    assert dm._streamed_pin_plan(25_081, 4_128) == (False, True)


def test_ram_the_int8_weights_keep_is_not_given_to_the_encoders(monkeypatch):
    _pc(monkeypatch, available = 2_000)
    assert dm._streamed_pin_plan(12_672, 4_128, reclaimable_mib = 12_500) == (False, False)


def test_only_int8_layers_in_ordinary_ram_count():
    torch = pytest.importorskip("torch")
    model = _int8_model()
    dense = torch.nn.Linear(1024, 1024)
    assert dm._host_int8_mib([dense]) == 0
    assert 6 <= dm._host_int8_mib([model, dense]) <= 7


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "page-cache drop is Linux-only")
@pytest.mark.parametrize("budget, dropped", [(1, True), (1 << 20, False)])
def test_the_dense_file_leaves_the_ram_while_int8_is_built(monkeypatch, tmp_path, budget, dropped):
    torch = pytest.importorskip("torch")
    from core.inference import diffusion_native_quant as nq

    from .test_background_pin_drops_copied_pages import _fs_drops_pages, _mincore_pages

    if not _fs_drops_pages(tmp_path):
        pytest.skip("this file system keeps its pages")
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda *a, **k: budget)
    monkeypatch.setattr(nq._HostLinearMover, "_staging", lambda self, slot, nbytes: None)
    monkeypatch.setattr(nq._HostLinearMover, "_shared_source", lambda self, tensor: None)
    width, layers = 2048, 4
    path = tmp_path / "dense.bin"
    data = torch.randn(layers, width, width).to(torch.bfloat16)
    with open(path, "wb") as fh:
        fh.write(data.view(torch.int16).numpy().tobytes())
        fh.flush()
        os.fsync(fh.fileno())
    storage = torch.UntypedStorage.from_file(str(path), False, data.numel() * 2)
    mapped = torch.tensor([], dtype = torch.bfloat16).set_(storage).view(layers, width, width)
    models = []
    for weights in (mapped, data):
        model = torch.nn.Sequential(*(torch.nn.Linear(width, width, bias = False) for _ in weights))
        for layer, weight in zip(model, weights):
            layer.weight = torch.nn.Parameter(weight, requires_grad = False)
        with nq.drop_dense_file_pages(weights is mapped), nq.quantise_host_linears_on("cpu"):
            nq.apply_native_weight_quant(
                model, nq.NATIVE_INT8, filter_fn = lambda m, _n: hasattr(m, "weight"), act_int8 = True
            )
        models.append(model.state_dict())
    whole = os.path.getsize(path) // mmap.PAGESIZE
    left = _mincore_pages(str(path))
    assert left <= whole // 8 if dropped else left >= whole * 0.9
    assert all(torch.equal(models[0][k], models[1][k]) for k in models[1])
    assert torch.equal(mapped, data)  # the file is only read again
