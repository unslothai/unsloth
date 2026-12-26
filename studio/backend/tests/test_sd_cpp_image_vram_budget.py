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
    _VRAM_REFUSAL,
    _run_server_load,
    _vram_refusal_backend,
)
from test_sd_cpp_replicas import SPILLS_ENCODER, _auto_load, _start  # noqa: E402

DEFAULT = vram_budget_settings.VRAM_FRACTION_DEFAULT


@pytest.fixture
def cards(monkeypatch):
    """``cards(0.5, 2.5)``: visible cards (16 GiB) with that much used."""
    import utils.hardware as hw

    monkeypatch.delenv(args_mod.GRAPH_CUT_EXPLICIT_BUDGET_ENV, raising = False)
    monkeypatch.setattr(bk, "sd_cpp_graph_cut_options", lambda binary: frozenset({"--max-vram"}))
    monkeypatch.setattr("utils.hardware.hardware._cuda_order_matches_smi", lambda: True)

    def _set(*used_gib, total = 16.0):
        devices = [
            {"visible_ordinal": i, "vram_total_gb": total, "vram_used_gb": used}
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
        (0.5, 0.95, "12.70"),
        (0.5, 0.80, "10.30"),
        (0.5, 0.40, "3.90"),
        (0.5, 0.10, "1.00"),  # too little left: the minimum, never no cap
        (15.0, 0.40, "1.00"),
        (0.5, DEFAULT, None),
        (0.5, 1.0, None),
    ],
)
def test_the_cap_follows_the_slider(cards, used, fraction, cap):
    cards(used)
    assert bk._image_vram_cap("/x/sd-server", "cuda", [], [], fraction) == cap


def test_no_cap_off_cuda_on_an_unreadable_card_or_a_build_without_the_flag(cards, monkeypatch):
    def cap(
        device = "cuda",
        on = (),
        flags = (),
    ):
        return bk._image_vram_cap("/x/sd-server", device, on, flags, 0.40)

    assert cap(device = "cpu") is None and cap(device = "vulkan") is None
    assert cap(flags = ("--max-vram", "CUDA0=6.00,CUDA1=6.00")) is None
    cards(None)
    assert cap() is None and cap(on = [0]) is None
    cards(0.5)
    monkeypatch.setenv(args_mod.GRAPH_CUT_EXPLICIT_BUDGET_ENV, "0")
    assert cap() is None
    monkeypatch.delenv(args_mod.GRAPH_CUT_EXPLICIT_BUDGET_ENV)
    monkeypatch.setattr(bk, "sd_cpp_graph_cut_options", lambda binary: frozenset())
    assert cap() is None


def test_the_cap_belongs_to_the_cards_the_server_renders_on(cards, monkeypatch):
    cards(0.5, 2.5)
    pin = ["--backend", "diffusion=CUDA0,te=CUDA1,vae=CUDA1"]

    def cap(*on, flags = ()):
        return bk._image_vram_cap("/x/sd-server", "cuda", on, flags, 0.40)

    assert cap(0) == "3.90" and cap(1) == "1.90"
    # sd.cpp picks the card: the smallest one counts.
    assert cap() == "1.90"
    monkeypatch.setattr(bk, "_layer_split_supported", lambda binary: True)
    assert cap(0, 1, flags = pin) == "CUDA0=3.90,CUDA1=1.90"
    monkeypatch.setattr(bk, "_layer_split_supported", lambda binary: False)
    assert cap(0, 1, flags = pin) == "1.90"
    # CUDA_DEVICE_ORDER=FASTEST_FIRST: card 0 may be the other reading.
    monkeypatch.setattr("utils.hardware.hardware._cuda_order_matches_smi", lambda: False)
    assert cap(0) == "1.90"


@pytest.mark.parametrize("used, fraction", [(0.5, 0.95), (0.5, 0.60), (0.5, 0.40), (3.0, 0.50)])
def test_pictures_and_minimax_h3_video_get_the_same_limit(cards, monkeypatch, used, fraction):
    from core.inference import video

    cards(used)
    _slider(monkeypatch, fraction)
    monkeypatch.setattr(diffusion_memory, "_LOAD_BUDGET_FRACTIONS", {})
    free = video._h3_card_free_bytes("cuda", 0, allow_context = False)
    assert (
        bk._image_vram_cap("/x/sd-server", "cuda", [0], [], fraction)
        == f"{args_mod.graph_cut_budget_gib(free):.2f}"
    )


@pytest.mark.parametrize("layer", [False, True])
def test_a_two_card_load_gets_a_limit_per_card(cards, monkeypatch, tmp_path, layer):
    from .test_sd_cpp_multigpu import _server_load as two_cards

    cards(0.5, 0.5, total = 24.0)
    _slider(monkeypatch, 0.85)
    monkeypatch.setattr(bk, "_layer_split_supported", lambda binary: True)
    b, servers = two_cards(
        monkeypatch,
        tmp_path,
        gpu_ordinals = [0, 1],
        limits = {0: (19_456 if layer else 24_064, 24_576), 1: (24_064, 24_576)},
    )
    start = servers[-1].started
    argv = [*start["offload"], *(start["extra_args"] or [])]
    split = "diffusion=CUDA0&CUDA1," if layer else "diffusion=CUDA0,te=CUDA1"
    assert argv[argv.index("--backend") + 1].startswith(split)
    assert argv.count("--max-vram") == 1
    expected = "CUDA0=13.40,CUDA1=17.90" if layer else "CUDA0=17.90,CUDA1=17.90"
    assert args_mod.max_vram_value(argv) == expected


def test_a_server_load_is_capped_and_still_reports_no_offload(cards, monkeypatch):
    _slider(monkeypatch, 0.40)
    # A video pipeline kept in memory from before the slider moved.
    monkeypatch.setitem(diffusion_memory._LOAD_BUDGET_FRACTIONS, "video", DEFAULT)
    b, extra_args = _server_load(monkeypatch)
    assert extra_args == ["--max-vram", "3.90"]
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


def test_a_late_replica_is_priced_with_the_budget_of_its_load(cards, monkeypatch, tmp_path):
    cards(0.5, 0.5)
    _slider(monkeypatch, 0.80)
    monkeypatch.setenv("UNSLOTH_SD_CPP_REPLICAS", "2")
    # Fits a card at the default budget, not at 80%.
    sizes = {"diffusion_model": 6_000, "llm": 3_000, "vae": 250}
    b, _rig = _auto_load(monkeypatch, tmp_path, sizes = sizes)
    pool = b._replicas
    lane = next(lane for lane in pool.lanes if lane.ordinal == 1)
    priced = pool._price_lane(lane, 100_000)
    _slider(monkeypatch, DEFAULT)
    assert pool._price_lane(lane, 100_000) == priced and priced.spill_mib > 0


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
    assert caps == ["10.30", "8.30"]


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
    from routes import inference

    shown = inference._generate_failure_detail(str(err.value))
    assert (args_mod.LOW_VRAM_BUDGET_HINT in shown) is named


def test_a_retry_keeps_each_cards_own_limit():
    retry = args_mod.image_vram_retry_budget
    plan = {"CUDA0": 8192, "CUDA1": 8192}
    assert retry(plan, cap = "CUDA0=3.00,CUDA1=9.00") == "CUDA0=3.00,CUDA1=4.00"
    assert retry(plan, cap = "2.00") == "CUDA0=2.00,CUDA1=2.00"


_FILES = "--diffusion-model M/diffusion_model.bin --vae M/vae.bin --llm M/llm.bin"


def _every_start(monkeypatch, tmp_path):
    """The whole command of every kind of start: server, replica, restart after Stop, refusal retry, one-shot."""
    out, sizes = {}, {"diffusion_model": 3_000, "llm": 1_000, "vae": 250}
    monkeypatch.setattr(bk, "_default_threads", lambda: 8)

    def command(server):
        kw = {k: v for k, v in server.started.items() if k != "files"}
        argv = args_mod.build_sd_cpp_server_command(
            "sd-server", server.started["files"], host = "h", port = 1, scratch_dir = "S", **kw
        )
        return " ".join(argv).replace(str(tmp_path), "M")

    b, rig = _auto_load(monkeypatch, tmp_path, sizes = sizes)
    calls = [_start(b, "a")]
    rig.wait(lambda: len(rig.entered) == 1)
    calls.append(_start(b, "b"))
    rig.wait(lambda: len(rig.entered) == 2)
    rig.gate.release(2)
    for call in calls:
        call.join(5)
        assert call.error is None
    out["server"], out["replica"] = map(command, rig.servers)

    monkeypatch.setenv("UNSLOTH_SD_CPP_REPLICAS", "off")
    b, rig = _auto_load(monkeypatch, tmp_path, sizes = sizes)
    b._restart_after_stop(b._state, threading.Event())
    out["restart"] = command(rig.servers[1])
    rig.servers[1].planned_free_vram_mib = {"CUDA0": 14_000}
    rig.fail_on[1] = RuntimeError(_VRAM_REFUSAL)
    rig.gate.release(1)
    b.generate(prompt = "c", width = 256, height = 256, steps = 4, seed = 1)
    out["retry"] = command(rig.servers[2])

    fake = _FakeEngine()
    b = SdCppDiffusionBackend(engine = fake)
    monkeypatch.setattr(b, "_resolve_backend", lambda: ("oneshot", None, fake))
    paths = {k: str(tmp_path / f"{k}.bin") for k in ("diffusion_model", "vae", "llm")}
    _run_server_load(monkeypatch, b, [], device = "cuda", asset_paths = paths, gpu_ordinal = 0)
    b.generate(prompt = "p", width = 256, height = 256, steps = 4, seed = 1)
    files, params, _path, kw = fake.calls[-1]
    argv = args_mod.build_sd_cpp_command(
        "sd-cli", files, params, output_path = "O", offload = kw["offload"], threads = kw["threads"]
    )
    out["oneshot"] = " ".join(argv).replace(str(tmp_path), "M")
    return out


_SERVER = (
    f"sd-server {_FILES} --listen-ip h --listen-port 1 --lora-model-dir S --hires-upscalers-dir S --embd-dir S "
    "--threads 8"
)
_ONESHOT = (
    f"sd-cli --mode img_gen {_FILES} --prompt p --width 256 --height 256 --steps 4 --cfg-scale 1 --scheduler simple "
    "--seed 1 --output O --threads 8"
)


@pytest.mark.parametrize(
    "fraction, cap, retry",
    [(DEFAULT, "", " --max-vram 6.83"), (0.60, " --max-vram 7.10", " --max-vram 6.83")],
)
def test_the_budget_adds_only_its_limit_to_every_start(
    cards, monkeypatch, tmp_path, fraction, cap, retry
):
    """The default's literals are the commands Studio built before images had a limit."""
    cards(0.5, 0.5)
    _slider(monkeypatch, fraction)
    assert _every_start(monkeypatch, tmp_path) == {
        "server": _SERVER + cap,
        "replica": _SERVER + cap,
        "restart": _SERVER + cap,
        "retry": _SERVER + retry,
        "oneshot": _ONESHOT + cap,
    }
