# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows ROCm integrated GPU (Strix Halo gfx1151) cold load.

The stock per-tensor ``.to()`` of the placed pipeline is the slow part of a Windows load there (one thread faulting
mapped weights, one device allocation per tensor), so the transient pinned upload ring runs on that device class only. Linux integrated
GPUs and every other integrated device keep the stock copy. The first conv of a Windows ROCm process loads MIOpen's grouped-conv library, so a load with Studio's MIOpen db
active runs one small conv on a background thread to take that load off the first image."""

from __future__ import annotations

import sys
import threading
import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_fast_load as fl  # noqa: E402
from core.inference import diffusion_rocm_miopen_db as miodb  # noqa: E402
from core.inference import host_pinning  # noqa: E402


@pytest.fixture
def device(monkeypatch):
    """``device(platform, integrated, rocm)`` stubs the host OS and the CUDA / ROCm device class."""

    def make(
        platform: str,
        integrated: bool,
        rocm: bool = True,
    ) -> None:
        props = types.SimpleNamespace(
            is_integrated = int(integrated),
            integrated = int(integrated),
            name = "Fake GPU",
            gcnArchName = ("gfx1151" if integrated else "gfx1201") if rocm else "",
            total_memory = 16 << 30,
            major = 11,
            minor = 5,
        )
        monkeypatch.setattr(sys, "platform", platform)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a, **k: props)
        monkeypatch.setattr(torch.version, "hip", "7.14.0" if rocm else None, raising = False)
        host_pinning.reset_cache()

    yield make
    host_pinning.reset_cache()


@pytest.fixture
def ring(monkeypatch):
    """Records each ring upload (number of sources) and serves host clones as the device copies."""
    calls: list = []

    def fake_ring(sources, device):
        calls.append(len(sources))
        return [t.detach().clone() for t in sources]

    monkeypatch.setattr(fl, "_ring_copy", fake_ring)
    monkeypatch.setattr(fl, "_UPLOAD_MIN_TOTAL_BYTES", 0)
    monkeypatch.setattr(fl, "_UPLOAD_MIN_TENSOR_BYTES", 1)
    monkeypatch.delenv(fl.FAST_UPLOAD_ENV, raising = False)
    monkeypatch.delenv(fl.FAST_UPLOAD_WINDOWS_IGPU_ENV, raising = False)
    monkeypatch.setattr(
        "core.inference.safetensors_pread.host_memory", lambda: (100 << 30, 128 << 30)
    )
    return calls


def _upload(module) -> int:
    with fl.fast_upload([module], "cuda") as staged:
        return staged


def test_windows_rocm_igpu_takes_the_ring(device, ring):
    device("win32", integrated = True)
    assert _upload(torch.nn.Linear(4, 4)) == 2
    assert ring == [2]


@pytest.mark.parametrize(
    "platform, integrated, rocm",
    [("linux", True, True), ("win32", True, False), ("linux", True, False)],
)
def test_other_integrated_gpus_keep_the_stock_copy(device, ring, platform, integrated, rocm):
    device(platform, integrated, rocm)
    assert _upload(torch.nn.Linear(4, 4)) == 0
    assert ring == []


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_a_discrete_gpu_keeps_the_ring(device, ring, platform):
    device(platform, integrated = False)
    assert _upload(torch.nn.Linear(4, 4)) == 2
    assert ring == [2]


def test_the_windows_igpu_ring_has_its_own_switch(device, ring, monkeypatch):
    device("win32", integrated = True)
    monkeypatch.setenv(fl.FAST_UPLOAD_WINDOWS_IGPU_ENV, "0")
    assert _upload(torch.nn.Linear(4, 4)) == 0 and ring == []
    monkeypatch.delenv(fl.FAST_UPLOAD_WINDOWS_IGPU_ENV)
    monkeypatch.setenv(fl.FAST_UPLOAD_ENV, "0")
    assert _upload(torch.nn.Linear(4, 4)) == 0 and ring == []


def test_the_windows_igpu_ring_steps_aside_under_host_memory_pressure(device, ring, monkeypatch):
    device("win32", integrated = True)
    # 20 GiB available of 128 GiB: under the max(16 GiB, 25% RAM) headroom once the weights are counted
    monkeypatch.setattr(
        "core.inference.safetensors_pread.host_memory", lambda: (20 << 30, 128 << 30)
    )
    assert _upload(torch.nn.Linear(4, 4)) == 0
    assert ring == []


# --------------------------------------------------------------------------------------- MIOpen first-conv warm-up
@pytest.fixture
def warm(monkeypatch):
    ran: list = []
    monkeypatch.setattr(miodb, "_WARM", {"started": False})
    monkeypatch.setattr(miodb, "_warm_conv", lambda device: ran.append(device))
    monkeypatch.delenv(miodb.WARM_ENV, raising = False)
    return ran


def _join_warm():
    for t in threading.enumerate():
        if t.name == miodb.WARM_THREAD:
            t.join(5)


def test_windows_runs_one_background_conv_once_the_db_is_active(monkeypatch, warm):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(miodb, "is_active", lambda: True)
    assert miodb.start_conv_warmup("cuda:0") is True
    _join_warm()
    assert miodb.start_conv_warmup("cuda:0") is False  # once per process
    _join_warm()
    assert warm == ["cuda:0"]


@pytest.mark.parametrize(
    "platform, active, env",
    [("linux", True, None), ("win32", False, None), ("win32", True, "0")],
)
def test_no_warm_conv_off_windows_without_the_db_or_when_switched_off(
    monkeypatch, warm, platform, active, env
):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(miodb, "is_active", lambda: active)
    if env is not None:
        monkeypatch.setenv(miodb.WARM_ENV, env)
    assert miodb.start_conv_warmup("cuda:0") is False
    _join_warm()
    assert warm == []


def test_a_failing_warm_conv_never_raises(monkeypatch):
    monkeypatch.setattr(miodb, "_WARM", {"started": False})
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(miodb, "is_active", lambda: True)
    monkeypatch.delenv(miodb.WARM_ENV, raising = False)

    def boom(device):
        raise RuntimeError("no MIOpen")

    monkeypatch.setattr(miodb, "_warm_conv", boom)
    assert miodb.start_conv_warmup("cuda:0") is True
    _join_warm()


@pytest.fixture
def ahead(monkeypatch, warm):
    """A Windows gfx1151 process whose stack has a shipped db; what ran, in order."""
    import core.inference.diffusion_speed as ds

    order: list = []
    state = {"immediate": True, "db": True}
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(miodb, "is_active", lambda: "db" in order)
    monkeypatch.setattr(
        miodb,
        "seed_process",
        lambda device = None, logger = None: state["db"] and not order.append("db"),
    )
    monkeypatch.setattr(
        ds,
        "_enable_miopen_immediate",
        lambda logger: state["immediate"] and not order.append("immediate"),
    )
    monkeypatch.setattr(miodb, "_warm_conv", lambda device: order.append(f"conv {device}"))
    return types.SimpleNamespace(order = order, state = state)


def test_the_early_warm_up_sets_db_and_immediate_mode_before_its_conv(ahead):
    """On the Find path the conv does not load the library: the first decode took 3 s longer."""
    assert miodb.warm_ahead("cuda:0") is True
    _join_warm()
    assert ahead.order == ["db", "immediate", "conv cuda:0"]
    assert miodb.warm_ahead("cuda:0") is False
    assert miodb.start_conv_warmup("cuda:0") is False  # the end of the load finds it done
    assert ahead.order == ["db", "immediate", "conv cuda:0"]


@pytest.mark.parametrize("case", ["linux", "late", "off", "auto_eager_off", "no_db", "find_mode"])
def test_no_early_warm_up(ahead, monkeypatch, case):
    if case == "linux":
        monkeypatch.setattr(sys, "platform", "linux")
    elif case in ("late", "off"):
        monkeypatch.setenv(miodb.WARM_ENV, case)
    elif case == "auto_eager_off":
        monkeypatch.setenv("UNSLOTH_DIFFUSION_ROCM_AUTO_EAGER", "0")
    elif case == "no_db":
        ahead.state["db"] = False
    else:
        ahead.state["immediate"] = False
    assert miodb.warm_ahead("cuda:0") is False
    _join_warm()
    assert not [step for step in ahead.order if step.startswith("conv")]
    if case == "auto_eager_off":
        assert not ahead.order  # the tables stay closed
    if case == "late":  # only the early place is off
        ahead.order.append("db")
        assert miodb.start_conv_warmup("cuda:0") is True
        _join_warm()


def test_a_load_warms_up_before_it_reads_its_files_unless_speed_is_off_by_hand():
    from pathlib import Path

    src = (Path(fl.__file__).resolve().parent / "diffusion.py").read_text(encoding = "utf-8")
    at = src.index("warm_ahead(getattr(target")
    assert at < src.index("self._load_prefetch = start_load_prefetch(")
    before = " ".join(src[at - 500 : at].split())
    assert "speed_mode is None or normalize_speed_mode(speed_mode) != SPEED_OFF" in before


def test_a_timed_race_waits_for_the_side_threads(monkeypatch):
    import core.inference.card_room_ahead as cr
    import core.inference.diffusion_race_timing as rt

    order: list = []
    release = threading.Event()

    def busy(name):
        release.wait(5)
        order.append(name)

    conv = threading.Thread(target = busy, args = ("conv",))
    room = threading.Thread(target = busy, args = ("room",))
    monkeypatch.setattr(miodb, "_WARM", {"started": True, "thread": conv})
    monkeypatch.setattr(cr, "_room", types.SimpleNamespace(thread = room, blocks = []))
    conv.start()
    room.start()
    monkeypatch.setattr(cr, "settle", (lambda real: lambda: (release.set(), real()))(cr.settle))
    try:
        rt.time_arms({"a": lambda: order.append("timed")}, 0.0)
    except Exception:  # noqa: BLE001 - no card to time on here
        pass
    assert sorted(order[:2]) == ["conv", "room"]


def test_the_speed_layer_starts_the_warm_up_after_the_db_install():
    from pathlib import Path

    src = (Path(fl.__file__).resolve().parent / "diffusion_speed.py").read_text(encoding = "utf-8")
    install = src.index("rocm_miopen_db.install_for_pipe(")
    start = src.index("rocm_miopen_db.start_conv_warmup(")
    assert start > install
