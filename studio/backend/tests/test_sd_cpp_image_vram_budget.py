# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The VRAM Budget setting on sd.cpp image loads: a budget lowered below the default caps every server the load starts
with ``--max-vram``; an untouched one leaves the argv as before. Hermetic: no binary, no GPU, no socket."""

from __future__ import annotations

import dataclasses
import sys
import threading
from pathlib import Path

import pytest

from core.inference import diffusion_memory
from core.inference import sd_cpp_args as args_mod
from core.inference import sd_cpp_backend as bk
from core.inference.sd_cpp_backend import SdCppDiffusionBackend
from utils import vram_budget_settings

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_sd_cpp_backend import (  # noqa: E402
    _FakeEngine,
    _gen_kwargs,
    _loaded_backend,
    _run_server_load,
    _vram_refusal_backend,
)
from test_sd_cpp_replicas import SPILLS_ENCODER, _auto_load, _start  # noqa: E402

DEFAULT = vram_budget_settings.VRAM_FRACTION_DEFAULT


@pytest.fixture
def cards(monkeypatch):
    """``cards(0.5, 2.5)``: visible 16 GiB cards with that much used."""
    import utils.hardware as hw

    monkeypatch.delenv(args_mod.GRAPH_CUT_EXPLICIT_BUDGET_ENV, raising = False)
    monkeypatch.setattr(bk, "sd_cpp_graph_cut_options", lambda binary: frozenset({"--max-vram"}))

    def _set(*used_gib):
        devices = [
            {"visible_ordinal": i, "vram_total_gb": 16.0, "vram_used_gb": used}
            for i, used in enumerate(used_gib)
        ]
        monkeypatch.setattr(hw, "get_visible_gpu_utilization", lambda **kw: {"devices": devices})

    _set(0.5)
    return _set


def _slider(monkeypatch, fraction):
    monkeypatch.setattr(vram_budget_settings, "get_vram_budget_fraction", lambda: fraction)


def _server_load(monkeypatch, device = "cuda"):
    b, servers = SdCppDiffusionBackend(), []
    _run_server_load(monkeypatch, b, servers, device = device)
    return b, servers[0].started["extra_args"]


@pytest.mark.parametrize(
    "used, fraction, cap",
    [
        (0.5, 0.95, "13.50"),  # 2 GiB always stay free
        (0.5, 0.80, "11.55"),
        (0.5, 0.40, "5.15"),
        (0.5, 0.10, "1.00"),  # too little left: the minimum, never no cap
        (15.0, 0.40, "1.00"),
        (0.5, DEFAULT, None),
        (0.5, 1.0, None),
    ],
)
def test_the_cap_follows_the_slider(cards, used, fraction, cap):
    cards(used)
    assert bk._image_vram_cap("/x/sd-server", "cuda", None, [], fraction) == cap


def test_no_cap_without_one_known_card_or_a_build_that_takes_it(cards, monkeypatch):
    def cap(
        device = "cuda",
        card = None,
        flags = (),
    ):
        return bk._image_vram_cap("/x/sd-server", device, card, flags, 0.40)

    assert cap(device = "cpu") is None and cap(device = "vulkan") is None
    assert cap(flags = ("--max-vram", "CUDA0=6.00,CUDA1=6.00")) is None
    cards(0.5, 2.5)
    assert cap() is None and cap(card = 1) == "3.15"
    cards(None)
    assert cap() is None
    cards(0.5)
    monkeypatch.setenv(args_mod.GRAPH_CUT_EXPLICIT_BUDGET_ENV, "0")
    assert cap() is None
    monkeypatch.delenv(args_mod.GRAPH_CUT_EXPLICIT_BUDGET_ENV)
    monkeypatch.setattr(bk, "sd_cpp_graph_cut_options", lambda binary: frozenset())
    assert cap() is None


def test_a_server_load_is_capped_and_still_reports_no_offload(cards, monkeypatch):
    _slider(monkeypatch, 0.40)
    # A video pipeline kept in memory from before the slider moved.
    monkeypatch.setitem(diffusion_memory._LOAD_BUDGET_FRACTIONS, "video", DEFAULT)
    b, extra_args = _server_load(monkeypatch)
    assert extra_args == ["--max-vram", "5.15"]
    assert b.status()["cpu_offload"] is False


@pytest.mark.parametrize("device, fraction", [("cuda", DEFAULT), ("cpu", 0.40), ("mps", 0.40)])
def test_a_default_budget_or_another_device_changes_nothing(cards, monkeypatch, device, fraction):
    _slider(monkeypatch, fraction)
    assert _server_load(monkeypatch, device)[1] == []


def test_a_one_shot_render_is_capped():
    fake = _FakeEngine()
    b = _loaded_backend(engine = fake)
    b._state = dataclasses.replace(b._state, offload_flags = ("--offload-to-cpu",), vram_cap = "12.00")
    b.generate(prompt = "budget", steps = 1, seed = 1)
    assert fake.calls[0][3]["offload"] == ["--offload-to-cpu", "--max-vram", "12.00"]


def test_every_server_of_a_load_keeps_that_loads_budget_on_its_own_card(
    cards, monkeypatch, tmp_path
):
    # A dropped companion split masks the primary, so neither argv has a --backend pin.
    cards(0.5, 2.5)
    _slider(monkeypatch, 0.80)
    monkeypatch.setenv("UNSLOTH_SD_CPP_REPLICAS", "2")
    b, rig = _auto_load(monkeypatch, tmp_path, sizes = SPILLS_ENCODER, host_room = 30_000)
    _slider(monkeypatch, DEFAULT)
    calls = [_start(b, "a")]
    rig.wait(lambda: len(rig.entered) == 1)
    calls.append(_start(b, "b"))
    rig.wait(lambda: len(rig.entered) == 2)
    caps = [args_mod.max_vram_value(s.started["extra_args"]) for s in rig.servers]
    rig.gate.release(2)
    for call in calls:
        call.join(5)
        assert call.error is None
    assert caps == ["11.55", "9.55"]


@pytest.mark.parametrize("cap, retry", [("2.00", "2.00"), ("5.00", "3.25")])
def test_a_refusal_retry_and_a_restart_after_stop_stay_within_the_cap(monkeypatch, cap, retry):
    b, events = _vram_refusal_backend(monkeypatch, refusals = 1)
    b._state = dataclasses.replace(b._state, vram_cap = cap)
    b._restart_after_stop(b._state, threading.Event())
    b._generate_server(b._state, **_gen_kwargs())
    b._restart_after_stop(b._state, threading.Event())
    starts = [e[1] for e in events if e[0] == "start"]
    assert starts == [("--max-vram", cap), ("--max-vram", retry), ("--max-vram", retry)]


@pytest.mark.parametrize("cap, named", [("1.00", True), (None, False)])
def test_a_render_the_budget_is_too_small_for_names_the_setting(monkeypatch, cap, named):
    b, _events = _vram_refusal_backend(monkeypatch, refusals = 2)
    b._state = dataclasses.replace(b._state, vram_cap = cap)
    with pytest.raises(RuntimeError, match = "failed during weight preparation") as err:
        b._generate_server(b._state, **_gen_kwargs())
    assert ("Raise the VRAM Budget" in str(err.value)) is named
