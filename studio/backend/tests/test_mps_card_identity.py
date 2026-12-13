# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Mac's GPU has a card identity (chip, GPU cores, unified memory, macOS build), so the measured races that already
run on MPS (request batching, LTX-2.5 fused guidance) key and persist their verdicts there. CUDA keys are unchanged; an
unidentified Mac, CPU and anything else still has no card. CPU only: sysctl / ioreg / torch.mps are faked."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from core.inference import diffusion_batch_quality as bq  # noqa: E402
from core.inference import diffusion_batch_race as race  # noqa: E402
from core.inference import diffusion_probe_cache as pc  # noqa: E402
from core.inference import video_ltx25_fused_guidance as fg  # noqa: E402
from core.inference import video_ltx25_stg_prefix as sp  # noqa: E402

M5 = {
    "chip": "Apple M5 Max",
    "gpu_cores": 40,
    "memory_bytes": 128 * (1 << 30),
    "macos": "26.1",
    "macos_build": "25B78",
}

_IOREG = """+-o AGXAcceleratorG17X  <class AGXAcceleratorG17X, id 0x100000abc, registered>
    {
      "gpu-core-count" = 40
      "model" = "Apple M5 Max"
    }
"""
_PROFILER = json.dumps(
    {"SPDisplaysDataType": [{"sppci_model": "Apple M5 Max", "sppci_cores": "40"}]}
)


def _replies(**over):
    out = {
        "sysctl -n machdep.cpu.brand_string": "Apple M5 Max",
        "sysctl -n hw.memsize": str(128 * (1 << 30)),
        "sysctl -n kern.osversion": "25B78",
        "ioreg -rc AGXAccelerator -d 1": _IOREG,
        "system_profiler SPDisplaysDataType -json": _PROFILER,
    }
    out.update(over)
    return out


def _fake_mac(
    monkeypatch,
    replies,
    macos = "26.1",
):
    import platform

    calls = []

    def read(argv, timeout = 5.0):
        key = " ".join(argv)
        calls.append(key)
        return replies.get(key, "")

    monkeypatch.setattr(pc, "_mac_read", read)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "mac_ver", lambda: (macos, ("", "", ""), "arm64"))
    return calls


@pytest.fixture(autouse = True)
def _fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(pc, "_MPS_IDENTITY", [])
    monkeypatch.setattr(pc, "_cache_file", lambda: tmp_path / "diffusion_quant_probe.json")
    monkeypatch.delenv("UNSLOTH_DIFFUSION_PROBE_CACHE", raising = False)
    monkeypatch.setattr(race, "_STORE", [])
    monkeypatch.setattr(race, "_UNIDENTIFIED", {})
    monkeypatch.setattr(fg, "_STORE", [])
    yield


def _mps_on(
    monkeypatch,
    identity = M5,
    available = True,
):
    import torch
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: available)
    monkeypatch.setattr(pc, "mps_identity", lambda: identity)


def test_identity_reads_chip_cores_memory_and_build(monkeypatch):
    calls = _fake_mac(monkeypatch, _replies())
    found = pc.mps_identity()
    assert found == M5
    assert pc.mps_label(found) == "Apple M5 Max, 40-core GPU, 128 GB"
    assert (
        "system_profiler SPDisplaysDataType -json" not in calls
    )  # ioreg answered: the slow probe never ran
    n = len(calls)
    assert pc.mps_identity() == M5 and len(calls) == n  # read once per process


def test_identity_falls_back_to_system_profiler_for_cores(monkeypatch):
    calls = _fake_mac(monkeypatch, _replies(**{"ioreg -rc AGXAccelerator -d 1": ""}))
    assert pc.mps_identity() == M5
    assert "system_profiler SPDisplaysDataType -json" in calls


@pytest.mark.parametrize(
    "over",
    [
        {"ioreg -rc AGXAccelerator -d 1": "", "system_profiler SPDisplaysDataType -json": ""},
        {"sysctl -n machdep.cpu.brand_string": "Intel(R) Core(TM) i9-9980HK CPU @ 2.40GHz"},
        {"sysctl -n machdep.cpu.brand_string": ""},
        {"sysctl -n hw.memsize": "not a number"},
        {"sysctl -n kern.osversion": ""},
    ],
)
def test_an_unreadable_field_is_no_identity(monkeypatch, over):
    _fake_mac(monkeypatch, _replies(**over))
    assert pc.mps_identity() is None
    assert pc.mps_label() is None


def test_no_identity_off_macos(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(pc, "_mac_read", lambda *a, **k: pytest.fail("probed off macOS"))
    assert pc.mps_identity() is None


def test_mps_fingerprint_keys_chip_cores_memory_macos_and_torch(monkeypatch):
    import torch

    _mps_on(monkeypatch)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_SOMETHING", "1")
    fp = pc.fingerprint("mps:0")
    assert fp is not None and fp == pc.fingerprint("mps")
    assert fp["backend"] == "mps" and fp["gpu_name"] == "Apple M5 Max"
    assert fp["gpu_cores"] == 40 and fp["memory_bytes"] == 128 * (1 << 30)
    assert fp["driver"] == "macos26.1(25B78)" and fp["torch"] == str(torch.__version__)
    assert fp["env"]["UNSLOTH_DIFFUSION_SOMETHING"] == "1"
    # A binned chip, more memory or a macOS update is another card.
    for other in (
        dict(M5, gpu_cores = 32),
        dict(M5, memory_bytes = 64 * (1 << 30)),
        dict(M5, macos_build = "25C56"),
    ):
        monkeypatch.setattr(pc, "mps_identity", lambda o = other: o)
        assert pc._key(pc.fingerprint("mps:0")) != pc._key(fp)


@pytest.mark.parametrize(
    "name, value",
    [
        ("PYTORCH_MPS_DISABLE_PREFILL_ATTENTION", "1"),
        ("UNSLOTH_MPS_ATTENTION_GUARD", "0"),
        ("UNSLOTH_MPS_MATMUL_ATTENTION", "0"),
    ],
)
def test_mps_attention_switches_split_the_fingerprint(monkeypatch, name, value):
    _mps_on(monkeypatch)
    for k in pc._MPS_ENV:
        monkeypatch.delenv(k, raising = False)
    stock = pc.fingerprint("mps:0")
    monkeypatch.setenv(name, value)
    switched = pc.fingerprint("mps:0")
    assert switched["env"][name] == value and pc._key(switched) != pc._key(stock)


@pytest.mark.parametrize("identity, available", [(None, True), (M5, False)])
def test_no_mps_fingerprint_without_identity_or_mps(monkeypatch, identity, available):
    _mps_on(monkeypatch, identity = identity, available = available)
    assert pc.fingerprint("mps:0") is None


def test_other_cards_unchanged(monkeypatch):
    _mps_on(monkeypatch)
    for card in ("cpu", "xpu:0", "mps:1", "vulkan0"):
        assert pc.fingerprint(card) is None


def _state(device, **over):
    fields = dict(
        device = device,
        gpu_ordinal = None,
        placed_ordinal = None,
        family = types.SimpleNamespace(name = "flux.2-klein"),
        pipe = None,
        speed_optims = (),
    )
    fields.update(over)
    return types.SimpleNamespace(**fields)


def test_card_of_mps_and_cuda(monkeypatch):
    assert race.card_of(_state("mps")) == "mps:0"
    assert race.card_of(_state("mps:0")) == "mps:0"
    assert race.card_of(_state("cuda", gpu_ordinal = 1)) == "cuda:1"
    assert race.card_of(_state("cuda:0", gpu_ordinal = 1, placed_ordinal = 2)) == "cuda:2"
    assert race.card_of(_state("cuda:3")) == "cuda:3"
    for device in ("cpu", "", None, "xpu:0"):
        assert race.card_of(_state(device)) is None


def test_device_class_is_the_chip_on_mps(monkeypatch):
    import torch

    _mps_on(monkeypatch)
    monkeypatch.setattr(bq, "_DEVICE_CLASS", {})
    assert bq.device_class(_state("mps")) == "Apple M5 Max"
    assert bq.device_class(_state("mps", device_name = "named")) == "named"
    monkeypatch.setattr(pc, "mps_identity", lambda: None)
    assert bq.device_class(_state("mps")) is None
    assert bq.device_class(_state("cpu")) is None

    param = types.SimpleNamespace(device = types.SimpleNamespace(type = "mps", index = 0))
    pipe = types.SimpleNamespace(
        transformer = types.SimpleNamespace(parameters = lambda: iter([param]))
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(pc, "mps_identity", lambda: M5)
    assert bq.pipe_device_class(pipe) == "Apple M5 Max"
    cpu_param = types.SimpleNamespace(device = types.SimpleNamespace(type = "cpu", index = None))
    cpu_pipe = types.SimpleNamespace(
        transformer = types.SimpleNamespace(parameters = lambda: iter([cpu_param]))
    )
    assert bq.pipe_device_class(cpu_pipe) is None
    assert bq.pipe_device_class(types.SimpleNamespace(transformer = None)) is None


def test_mps_quality_gate_still_needs_a_verdict_for_the_chip(monkeypatch, tmp_path):
    """The identity only names the card: a promoted race verdict serves on a Mac only with a passing G2c verdict for
    the chip, as on CUDA. None is shipped for any Apple chip."""
    _mps_on(monkeypatch)
    monkeypatch.setattr(bq, "_file", lambda: tmp_path / "batch_quality.json")
    assert not any("Apple" in str(k[1]) for k in bq.SHIPPED)
    gated = bq.gate({"promoted": True, "arm": "batched_eager"}, _state("mps"))
    assert gated["promoted"] is False
    assert "Apple M5 Max" in gated["quality_gate"]


def test_mps_on_device_pass_is_keyed_on_the_chip(monkeypatch, tmp_path):
    """The on-device check works on a Mac as on any card: a neighbour-exact win needs it, its PASS records under the
    chip and then serves there; another chip does not inherit it. An unpromoted verdict passes the gate untouched (no
    ``quality_gate``: the speed rule already holds it)."""
    _mps_on(monkeypatch)
    monkeypatch.setattr(bq, "_file", lambda: tmp_path / "batch_quality.json")
    monkeypatch.setattr(bq, "SHIPPED", {})
    monkeypatch.delenv(bq.ON_DEVICE_ENV, raising = False)
    monkeypatch.setattr(bq, "_DEVICE_CLASS", {})
    state = _state("mps", transformer_quant = "none", memory_mode = "auto", gguf_filename = None)
    win = {
        "promoted": True,
        "arm": "batched",
        "path": "eager",
        "aa_exact": True,
        "neighbour_exact": True,
        "replay_exact": False,
        "replay_max_abs": 5,
        "b_exact": False,
    }
    held = {"promoted": False, "reason": "speedup lower bound 0.991 below 1.05"}
    assert bq.gate(held, state) == held
    assert bq.needs_on_device_check(win, state) is True
    assert bq.gate(win, state)["promoted"] is False
    scores = [{"psnr": 52.0, "max_abs": 3}] * bq.MIN_PAIRS
    assert bq.record_on_device(state, bq.on_device_verdict(scores, size = 4, path = "eager"))
    assert bq.gate(win, state)["promoted"] is True
    assert bq.needs_on_device_check(win, state) is False
    _mps_on(monkeypatch, identity = dict(M5, chip = "Apple M4 Pro"))
    assert bq.gate(win, state)["promoted"] is False


def test_batch_race_verdict_persists_and_reads_back_on_mps(monkeypatch):
    _mps_on(monkeypatch)
    state = _state("mps")
    verdict = {"promoted": True, "speedup_lb": 1.3, "arm": "batched_eager"}
    assert race.record(state, 512, 512, 1.0, 2, verdict, steps = 4) is True
    assert race.lookup(state, 512, 512, 1.0, (2, 3), steps = 4) == {2: verdict}
    assert race.any_promoted(state) is True
    path = race._store()._path()
    data = json.loads(path.read_text())
    (entry,) = data.values()
    assert entry["fingerprint"]["gpu_name"] == "Apple M5 Max"
    assert entry["fingerprint"]["namespace"] == "batch_race"
    # A fresh process (store re-read from disk) finds the same verdict.
    monkeypatch.setattr(race, "_STORE", [])
    assert race.lookup(state, 512, 512, 1.0, (2,), steps = 4) == {2: verdict}
    # Another Mac configuration does not.
    monkeypatch.setattr(race, "_STORE", [])
    monkeypatch.setattr(pc, "mps_identity", lambda: dict(M5, gpu_cores = 32))
    assert race.lookup(state, 512, 512, 1.0, (2,), steps = 4) == {}


def test_unidentified_mac_persists_nothing(monkeypatch):
    _mps_on(monkeypatch, identity = None)
    state = _state("mps")
    assert race.record(state, 512, 512, 1.0, 2, {"promoted": True}, steps = 4) is False
    assert race.lookup(state, 512, 512, 1.0, (2,), steps = 4) == {}
    assert "mps:0" in race._UNIDENTIFIED  # status polls do not re-probe it every call


def test_run_race_reports_the_mac_card(monkeypatch):
    import numpy as np
    from PIL import Image

    _mps_on(monkeypatch)
    monkeypatch.setattr(pc, "mps_label", lambda identity = None: "Apple M5 Max, 40-core GPU, 128 GB")
    stored = {}
    monkeypatch.setattr(
        race,
        "record",
        lambda state, w, h, g, size, verdict, steps = None: stored.setdefault(size, verdict) and True,
    )
    clock = {"t": 0.0}

    def generate(**kw):
        prompts = kw.get("prompts") or [kw.get("prompt")]
        clock["t"] += 1.0 if len(prompts) == 1 else 0.4 * len(prompts)
        seeds = kw.get("seeds") or [kw.get("seed", 0)] * len(prompts)
        return {
            "images": [
                Image.fromarray(np.full((4, 4, 3), int(s) % 251, dtype = "uint8")) for s in seeds
            ]
        }

    report = race.run_race(
        generate,
        _state("mps", cuda_graphs = ()),
        idle = lambda: True,
        width = 512,
        height = 512,
        sizes = (2,),
        repeats = 3,
        accuracy = False,
        clock = lambda: clock["t"],
    )
    assert report["card"] == "mps:0"
    assert report["card_label"] == "Apple M5 Max, 40-core GPU, 128 GB"
    assert report["sizes"]["2"]["promoted"] is True and 2 in stored


def test_ltx_fused_guidance_keys_on_the_mac(monkeypatch, tmp_path):
    _mps_on(monkeypatch)
    pipe = types.SimpleNamespace(_unsloth_ltx25_dev = True, transformer = None)
    state = _state(
        "mps",
        family = types.SimpleNamespace(name = "ltx-2.5"),
        pipe = pipe,
        repo_id = "unsloth/LTX-2.5-GGUF",
        gguf_filename = "ltx-2.5-22b-dev-UD-Q4_K_XL.gguf",
        resolved = {},
    )
    assert fg.race_refusal(state) is None  # it refused only for the missing identity
    canvas = (768, 512, 49, 30, 4.0)
    assert fg.lookup_speed(state, *canvas) is None
    assert fg.record_speed(state, *canvas, {"promoted": True, "speedup_lb": 1.15}) is True
    assert fg.lookup_speed(state, *canvas) == {"promoted": True, "speedup_lb": 1.15}
    assert fg.card_class(state) == "Apple M5 Max"
    cpu = _state("cpu", family = types.SimpleNamespace(name = "ltx-2.5"), pipe = pipe)
    assert fg.race_refusal(cpu) == "no CUDA or MPS card identity to key the verdict on"


def test_stg_prefix_on_mps_looks_up_the_chip_and_declines_without_a_verdict(monkeypatch, tmp_path):
    monkeypatch.setattr(bq, "_file", lambda: tmp_path / "batch_quality.json")
    monkeypatch.setattr(bq, "pipe_device_class", lambda p: "Apple M5 Max")
    assert sp.auto_decline(object()) == "Auto: no quality verdict for Apple M5 Max"
    monkeypatch.setattr(bq, "pipe_device_class", lambda p: None)
    assert sp.auto_decline(object()) == "Auto: no CUDA or MPS card to key a verdict on"
