# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A switch that no kernel check reads must not make Studio repeat the checks."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import torch

from core.inference import diffusion_probe_cache as pc

SUGGESTED = {
    "UNSLOTH_DIFFUSION_ENGINE": "diffusers",
    "UNSLOTH_DIFFUSION_LORA_FUSE": "1",
    "UNSLOTH_DIFFUSION_AUTO_STEP_SKIP": "0",
    "UNSLOTH_DIFFUSION_GGUF_MMAP": "0",
}


@pytest.fixture
def card(monkeypatch, tmp_path):
    props = types.SimpleNamespace(name = "Fake GPU", uuid = "GPU-1234", major = 8, minor = 9)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: props)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(pc, "_DRIVER", ["cuda1,nvrm1"])
    monkeypatch.setattr(pc, "_cache_file", lambda: tmp_path / "diffusion_quant_probe.json")
    monkeypatch.delenv("UNSLOTH_DIFFUSION_PROBE_CACHE", raising = False)
    for name in (*SUGGESTED, "UNSLOTH_DIFFUSION_FP8_UNIT_SCALE"):
        monkeypatch.delenv(name, raising = False)


@pytest.mark.parametrize("name", SUGGESTED)
def test_a_suggested_switch_keeps_the_stored_verdict(card, monkeypatch, name):
    assert pc.store("cuda:0", {"int8": True})
    monkeypatch.setenv(name, SUGGESTED[name])
    assert (pc.load("cuda:0") or {}).get("int8") is True


def test_a_switch_the_checks_read_still_repeats_them(card, monkeypatch):
    assert pc.store("cuda:0", {"int8": True})
    monkeypatch.setenv("UNSLOTH_DIFFUSION_FP8_UNIT_SCALE", "0")
    assert pc.load("cuda:0") is None


def test_no_check_reads_an_ignored_switch():
    here = Path(sys.modules[pc.__name__].__file__).parent
    for file in pc._PROBE_SOURCES:
        source = (here / file).read_text(encoding = "utf-8")
        assert not [name for name in SUGGESTED if name in source], file
