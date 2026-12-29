# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Krea-2 on 12 and 16 GB RX 9000 cards: int8 streams from page-locked RAM where 16 bits cannot."""

from __future__ import annotations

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


@pytest.mark.parametrize("loras", [None, LORA])
@pytest.mark.parametrize("asked", [None, "int8"])
@pytest.mark.parametrize("card", [RX9060XT, RX9070, RX9070GRE])
def test_krea_streams_int8_with_int8_products(load, card, asked, loras):  # noqa: F811
    status, build, attached = load(KREA, card, loras, transformer_quant = asked)
    assert status["transformer_quant"] == "int8"
    assert build == [True]  # one build, and its products are int8 too
    assert attached == ([0] if loras else [])
    assert (
        status["speed_mode"] == "default"
    )  # compiled from the first picture: eager int8 is slower
    assert (status["resolved"]["transformer_quant"]["source"] == "auto") is (asked is None)


@pytest.mark.parametrize("card", [RX9060XT_8GB, RX7800XT])
def test_cards_without_a_measured_kernel_or_room_keep_16_bits(load, card):  # noqa: F811
    status, build, _ = load(KREA, card)
    assert (status["transformer_quant"], build) == (None, [])


@pytest.mark.parametrize(
    "name", ["UNSLOTH_ROCM_DISCRETE_STREAMED_INT8", "UNSLOTH_ROCM_DISCRETE_AUTO_INT8"]
)
def test_the_switches_keep_16_bits(load, monkeypatch, name):  # noqa: F811
    monkeypatch.setenv(name, "0")
    status, build, _ = load(KREA, RX9060XT)
    assert (status["transformer_quant"], build) == (None, [])


def test_precision_off_and_low_vram_are_not_touched(load):  # noqa: F811
    status, build, _ = load(KREA, RX9060XT, transformer_quant = "none")
    assert (status["transformer_quant"], build) == (None, [])
    status, build, _ = load(KREA, RX9060XT, memory_mode = "low_vram")
    assert (status["transformer_quant"], build) == (None, [])


def test_other_models_keep_the_rule_that_int8_stays_on_the_card(load):  # noqa: F811
    status, build, _ = load(KLEIN, RX9070GRE)
    assert (status["transformer_quant"], build) == (None, [])


def test_only_int8_can_be_page_locked_in_a_pc_with_32_gb(monkeypatch):
    """The limits of 109 loads on an RX 9060 XT PC with 31 GB of RAM: 7,834 to 23,391 MiB, median 21,986."""
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda *a, **k: 23_391)
    monkeypatch.setattr(dm, "_pinned_memory_capped", lambda: False)
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda *a: True)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_GROUP_OFFLOAD_PIN", raising = False)
    assert dm._streamed_pin_plan(25_081, 8_960) == (False, True)
    assert dm._streamed_pin_plan(13_794, 8_960) == (True, True)
