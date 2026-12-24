# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The VRAM Budget setting on sd.cpp image loads: a budget lowered below the default passes ``--max-vram``, an
untouched one leaves the argv exactly as before. Hermetic: no binary, no GPU, no socket."""

from __future__ import annotations

import dataclasses
import sys
import threading
from pathlib import Path

import pytest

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

GiB = 1 << 30
DEFAULT = vram_budget_settings.VRAM_FRACTION_DEFAULT
_OPTIONS = frozenset({"--max-vram", "--stream-layers"})


def _budget(
    flags = (),
    *,
    free = 20 * GiB,
    total = 24 * GiB,
    fraction = 0.80,
    options = _OPTIONS,
    env = None,
):
    return args_mod.lowered_vram_budget_flags(
        flags,
        free_bytes = free,
        total_bytes = total,
        fraction = fraction,
        default = DEFAULT,
        options = options,
        env = env,
    )


def test_the_budgets_reserve_counts_toward_the_two_gib_margin():
    # ``free`` is net of the reserve: 50% of 24 GiB already keeps 12 GiB free (0.75 GiB of overhead comes off), 95%
    # keeps 1.2 GiB of the 2 GiB.
    assert _budget(free = 11 * GiB, fraction = 0.50) == ["--max-vram", "10.25"]
    assert _budget(free = 20 * GiB, fraction = 0.95) == ["--max-vram", "19.19"]


def test_a_nearly_used_up_budget_keeps_the_minimum_cap():
    assert _budget(free = int(0.5 * GiB), fraction = 0.40) == ["--max-vram", "1.00"]
    assert _budget(free = 0, fraction = 0.10, total = 8 * GiB) == ["--max-vram", "1.00"]


@pytest.mark.parametrize("fraction", [DEFAULT, 0.98, 1.0, None])
def test_the_default_budget_adds_nothing(fraction):
    assert _budget(fraction = fraction) == []


def test_guards_keep_the_argv_unchanged():
    # A build without the flag, the kill switch, an unread card, or a --max-vram already present.
    assert _budget(options = frozenset()) == []
    assert _budget(env = {args_mod.GRAPH_CUT_EXPLICIT_BUDGET_ENV: "0"}) == []
    assert _budget(free = None) == []
    assert _budget(total = None) == []
    assert _budget(["--max-vram", "-17.05"]) == []
    assert _budget(["--max-vram", "-1"]) == []


@pytest.fixture
def cuda_card(monkeypatch):
    monkeypatch.delenv(args_mod.GRAPH_CUT_EXPLICIT_BUDGET_ENV, raising = False)
    monkeypatch.setattr(bk, "sd_cpp_graph_cut_options", lambda binary: _OPTIONS)
    reads: list = []

    def _card(device, ordinal, pinned):
        reads.append((device, ordinal, pinned))
        return 20 * GiB, 24 * GiB

    monkeypatch.setattr(bk, "_image_card_memory_bytes", _card, raising = False)
    return reads


def _set_fraction(monkeypatch, fraction):
    monkeypatch.setattr(vram_budget_settings, "get_vram_budget_fraction", lambda: fraction)


def test_server_load_under_a_lowered_budget_passes_max_vram(monkeypatch, cuda_card):
    _set_fraction(monkeypatch, 0.80)
    b = SdCppDiffusionBackend()
    servers: list = []
    _run_server_load(monkeypatch, b, servers, device = "cuda")
    assert servers[0].started["offload"][-2:] == ["--max-vram", "19.25"]
    assert b._state.vram_budget_flags == ("--max-vram", "19.25")
    # A budget is not an offload: status still reports none.
    assert "--max-vram" not in b._state.offload_flags
    assert b.status()["cpu_offload"] is False


@pytest.mark.parametrize("fraction", [DEFAULT, 1.0])
def test_server_load_at_the_default_budget_is_unchanged(monkeypatch, cuda_card, fraction):
    _set_fraction(monkeypatch, fraction)
    b = SdCppDiffusionBackend()
    servers: list = []
    _run_server_load(monkeypatch, b, servers, device = "cuda")
    assert "--max-vram" not in servers[0].started["offload"]
    assert b._state.vram_budget_flags == ()
    assert cuda_card == []  # the card is not even read


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_off_cuda_loads_never_get_a_budget(monkeypatch, cuda_card, device):
    _set_fraction(monkeypatch, 0.50)
    b = SdCppDiffusionBackend()
    servers: list = []
    _run_server_load(monkeypatch, b, servers, device = device)
    assert "--max-vram" not in (servers[0].started["offload"] or [])
    assert cuda_card == []


def test_oneshot_generation_carries_the_budget(monkeypatch):
    fake = _FakeEngine()
    b = _loaded_backend(engine = fake)
    b._state = dataclasses.replace(
        b._state, offload_flags = ("--offload-to-cpu",), vram_budget_flags = ("--max-vram", "12.00")
    )
    b.generate(prompt = "budget", steps = 1, seed = 1)
    assert fake.calls[0][3]["offload"] == ["--offload-to-cpu", "--max-vram", "12.00"]

    fake = _FakeEngine()
    b = _loaded_backend(engine = fake)
    b.generate(prompt = "default", steps = 1, seed = 1)
    assert fake.calls[0][3]["offload"] is None


def test_unpinned_multi_gpu_reads_no_card(monkeypatch):
    from core.inference import video as video_mod

    monkeypatch.setattr(video_mod, "_h3_visible_card_count", lambda device: 2)
    monkeypatch.setattr(
        video_mod, "_h3_card_memory_bytes", lambda *a, **k: pytest.fail("read an unpinned card")
    )
    assert bk._image_card_memory_bytes("cuda", None, False) == (None, None)


def _cards(
    monkeypatch,
    used_gib,
    total_gib = 16.0,
):
    """The real card reader over fake utilization: ``used_gib`` per visible ordinal."""
    import utils.hardware as hw

    monkeypatch.delenv(args_mod.GRAPH_CUT_EXPLICIT_BUDGET_ENV, raising = False)
    monkeypatch.setattr(bk, "sd_cpp_graph_cut_options", lambda binary: _OPTIONS)
    devices = [
        {"visible_ordinal": i, "vram_total_gb": total_gib, "vram_used_gb": used}
        for i, used in enumerate(used_gib)
    ]
    monkeypatch.setattr(hw, "get_visible_gpu_utilization", lambda **kw: {"devices": devices})


@pytest.mark.parametrize(
    "fraction, cap", [(0.80, "11.55"), (0.60, "8.35"), (0.40, "5.15"), (0.10, "1.00")]
)
def test_the_cap_follows_the_slider_through_the_real_card_reader(monkeypatch, fraction, cap):
    _cards(monkeypatch, [0.5])
    _set_fraction(monkeypatch, fraction)
    assert bk._image_vram_budget_flags("/x/sd-server", "cuda", None, []) == ["--max-vram", cap]


def test_every_server_of_a_load_is_capped_by_its_own_card(monkeypatch, tmp_path):
    # A dropped companion split masks the primary, so neither argv has a --backend pin.
    _cards(monkeypatch, [0.5, 2.5])
    _set_fraction(monkeypatch, 0.80)
    monkeypatch.setenv("UNSLOTH_SD_CPP_REPLICAS", "2")
    b, rig = _auto_load(monkeypatch, tmp_path, sizes = SPILLS_ENCODER, host_room = 30_000)
    # The slider moved after the load: a server started now still belongs to that load.
    _set_fraction(monkeypatch, DEFAULT)
    calls = [_start(b, "a")]
    rig.wait(lambda: len(rig.entered) == 1)
    calls.append(_start(b, "b"))
    rig.wait(lambda: len(rig.entered) == 2)
    caps = [args_mod.max_vram_value(s.started["offload"]) for s in rig.servers]
    rig.gate.release(2)
    for call in calls:
        call.join(5)
        assert call.error is None
    assert caps == ["11.55", "9.55"]


@pytest.mark.parametrize("cap, retry", [("2.00", "2.00"), ("5.00", "3.25")])
def test_the_vram_refusal_retry_never_raises_the_cap(monkeypatch, cap, retry):
    b, events = _vram_refusal_backend(monkeypatch, refusals = 1)
    b._state = dataclasses.replace(b._state, vram_budget_flags = ("--max-vram", cap))
    b._generate_server(b._state, **_gen_kwargs())
    assert [e[1] for e in events if e[0] == "start"] == [("--max-vram", retry)]


@pytest.mark.parametrize("flags, named", [(("--max-vram", "1.00"), True), ((), False)])
def test_a_render_the_budget_is_too_small_for_names_the_setting(monkeypatch, flags, named):
    b, _events = _vram_refusal_backend(monkeypatch, refusals = 2)
    b._state = dataclasses.replace(b._state, vram_budget_flags = flags)
    with pytest.raises(RuntimeError, match = "failed during weight preparation") as err:
        b._generate_server(b._state, **_gen_kwargs())
    assert ("Raise the VRAM Budget" in str(err.value)) is named


def test_a_retained_video_budget_does_not_replace_the_image_loads(monkeypatch):
    from core.inference import diffusion_memory as dm

    _cards(monkeypatch, [0.5])
    _set_fraction(monkeypatch, 0.40)
    monkeypatch.setitem(dm._LOAD_BUDGET_FRACTIONS, "video", DEFAULT)
    assert bk._image_vram_budget_flags("/x/sd-server", "cuda", None, []) == ["--max-vram", "5.15"]


@pytest.mark.parametrize("retry_budget, cap", [(None, "5.00"), ("3.25", "3.25")])
def test_a_restart_after_a_stopped_render_keeps_the_cap(monkeypatch, retry_budget, cap):
    b, events = _vram_refusal_backend(monkeypatch, refusals = 0)
    b._state = dataclasses.replace(
        b._state, vram_budget_flags = ("--max-vram", "5.00"), vram_budget = retry_budget
    )
    b._restart_after_stop(b._state, threading.Event())
    assert [e[1] for e in events if e[0] == "start"] == [("--max-vram", cap)]
