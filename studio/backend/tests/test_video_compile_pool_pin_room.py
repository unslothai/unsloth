# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The video load's compile worker cap leaves the pin gate's room for the text encoder pin when that pin can fit
(CPU only). Wan 2.2 5B on a 32 GB host: the cap kept 3 workers on the host reserve (10%), the pin gate wanted 15%,
and the 7.2 GiB UMT5 stayed pageable (10-30 s per new prompt)."""

from __future__ import annotations

import pytest

import core.inference.video_load_host_ram as H

GIB = 1024
TE_MIB = 7373  # fp8 UMT5, file mapped
OTHER_MIB = 619  # the rest of the mapped host weights on that load


class _Log:
    def __init__(self):
        self.infos = []

    def info(self, msg, *args):
        self.infos.append(msg % args)

    def debug(self, msg, *args):
        pass


class _Knobs:
    def __init__(self, value):
        self.value = value
        self.sets = []

    def set_knob(self, module, attr, value):
        self.sets.append(value)
        self.value = value
        return True

    def get_knob(
        self,
        module,
        attr,
        default = None,
    ):
        return self.value


class _Pipe:
    def __init__(self, components):
        self.components = components


def _patch(
    monkeypatch,
    *,
    total,
    available,
    threads = 32,
):
    import core.inference.diffusion_compile_config as cc
    import core.inference.diffusion_memory as dm
    import core.inference.diffusion_small_host as small_host
    import core.inference.host_pinning as host_pinning

    knobs = _Knobs(threads)
    monkeypatch.setattr(cc, "set_knob", knobs.set_knob)
    monkeypatch.setattr(cc, "get_knob", knobs.get_knob)
    monkeypatch.setattr(small_host, "host_ram_mib", lambda: (total, available))
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: total)
    monkeypatch.setattr(H, "_inductor_default_threads", lambda: threads)
    monkeypatch.setattr(host_pinning, "host_pinning_allowed", lambda device = None: True)
    # components stand in as their mapped MiB
    monkeypatch.setattr(H, "mapped_host_mib", lambda modules: sum(int(v) for v in modules.values()))
    for env in (
        H.COMPILE_POOL_HOST_RAM_ENV,
        getattr(H, "COMPILE_POOL_PIN_ROOM_ENV", "UNSLOTH_VIDEO_COMPILE_POOL_PIN_ROOM"),
        "TORCHINDUCTOR_COMPILE_THREADS",
        dm.OFFLOAD_PIN_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setattr(H, "_capped_to", None)
    monkeypatch.setattr(H, "_original_threads", None)
    return knobs


WAN = {"text_encoder": TE_MIB, "vae": OTHER_MIB}


def test_tight_host_keeps_the_text_encoder_pin_room(monkeypatch):
    # base: 3 workers (12524 - 7992 - 3276), leaving the 7.2 GiB pin under the gate's 4.8 GiB reserve
    _patch(monkeypatch, total = 32 * GIB, available = 12_524)
    log = _Log()
    assert H.cap_compile_workers(_Pipe(dict(WAN)), log) == 1
    assert "4915 MiB reserve" in log.infos[0]


def test_more_room_still_keeps_workers_beside_the_pin(monkeypatch):
    # 16000 - 7992 - 4915 = 3093 MiB -> 7 workers (the host reserve alone kept 11)
    _patch(monkeypatch, total = 32 * GIB, available = 16_000)
    assert H.cap_compile_workers(_Pipe(dict(WAN)), _Log()) == 7


def test_a_pin_that_cannot_fit_keeps_the_host_reserve_sizing(monkeypatch):
    # 11800 - 7373 - 4915 < 0: the gate declines the pin whatever the workers do; sized as before (1 here)
    _patch(monkeypatch, total = 32 * GIB, available = 11_800)
    log = _Log()
    assert H.cap_compile_workers(_Pipe(dict(WAN)), log) == 1
    assert "3276 MiB reserve" in log.infos[0]


@pytest.mark.parametrize(
    "total, available",
    [
        (64 * GIB, 56_000),  # 64 GB host after the load
        (128 * GIB, 110_000),
        (192 * GIB, 150_000),
    ],
)
def test_roomy_hosts_keep_inductors_count(monkeypatch, total, available):
    knobs = _patch(monkeypatch, total = total, available = available)
    assert H.cap_compile_workers(_Pipe(dict(WAN)), _Log()) is None
    assert knobs.sets == []


def test_a_big_host_whose_pin_cannot_fit_is_sized_as_before(monkeypatch):
    # gate reserve 38.4 GiB > 40 GiB - pin: sized on the host reserve
    total, available = 256 * GIB, 40 * GIB
    _patch(monkeypatch, total = total, available = available)
    want = H.compile_workers_for_host(
        32, available_mib = available, pending_mib = TE_MIB + OTHER_MIB, reserve_mib = int(total * 0.10)
    )
    assert H.cap_compile_workers(_Pipe(dict(WAN)), _Log()) == want


@pytest.mark.parametrize(
    "env, value",
    [
        ("UNSLOTH_VIDEO_COMPILE_POOL_PIN_ROOM", "0"),  # kill switch
        ("UNSLOTH_DIFFUSION_OFFLOAD_PIN", "0"),  # pins off: no pin to leave room for
        ("UNSLOTH_DIFFUSION_OFFLOAD_PIN", "1"),  # pins forced: the gate does not decline
    ],
)
def test_switches_keep_the_host_reserve_sizing(monkeypatch, env, value):
    _patch(monkeypatch, total = 32 * GIB, available = 12_524)
    monkeypatch.setenv(env, value)
    assert H.cap_compile_workers(_Pipe(dict(WAN)), _Log()) == 3


def test_integrated_gpu_keeps_the_host_reserve_sizing(monkeypatch):
    # no host pins on an integrated GPU, so no pin room to leave
    import core.inference.host_pinning as host_pinning

    _patch(monkeypatch, total = 32 * GIB, available = 12_524)
    monkeypatch.setattr(host_pinning, "host_pinning_allowed", lambda device = None: False)
    assert H.cap_compile_workers(_Pipe(dict(WAN)), _Log()) == 3


def test_the_pin_room_asks_the_loads_device_not_the_current_one(monkeypatch):
    """Before: the pin gate's reserve asked host_pinning_allowed() with no device, i.e. the current CUDA device; on a
    mixed integrated + discrete host that priced the target's pins with the other card's policy."""
    import core.inference.host_pinning as host_pinning

    _patch(monkeypatch, total = 32 * GIB, available = 12_524)
    asked = []

    def integrated_current_discrete_target(device = None):
        asked.append(device)
        return (
            device == "cuda:1"
        )  # cuda:1 the discrete target; the current device (None) the integrated one

    monkeypatch.setattr(host_pinning, "host_pinning_allowed", integrated_current_discrete_target)
    log = _Log()
    assert H.cap_compile_workers(_Pipe(dict(WAN)), log, device = "cuda:1") == 1
    assert asked == ["cuda:1"] and "4915 MiB reserve" in log.infos[0]


def test_video_load_passes_its_device_to_the_cap():
    """The indexed placement device (``target.torch_device``, e.g. ``cuda:1``), not ``target.device``: that is the
    bare ``cuda``, which host_pinning resolves to the current device, the other card on a mixed host."""
    import ast
    from pathlib import Path

    tree = ast.parse(
        (Path(__file__).resolve().parents[1] / "core/inference/video.py").read_text(
            encoding = "utf-8"
        )
    )
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "cap_compile_workers"
    ]
    assert calls
    for c in calls:
        kw = [k.value for k in c.keywords if k.arg == "device"]
        assert kw and isinstance(kw[0], ast.Attribute) and kw[0].attr == "torch_device"


def test_pin_room_reserve_mib():
    f = getattr(H, "pin_room_reserve_mib")
    kw = dict(pin_reserve_mib = 4915, host_reserve_mib = 3276)
    assert f(available_mib = 12_524, largest_pending_mib = TE_MIB, **kw) == 4915
    assert f(available_mib = 12_000, largest_pending_mib = TE_MIB, **kw) == 3276
    assert f(available_mib = None, largest_pending_mib = TE_MIB, **kw) == 3276
    assert f(available_mib = 12_524, largest_pending_mib = 0, **kw) == 3276
    assert (
        f(
            available_mib = 12_524,
            largest_pending_mib = TE_MIB,
            pin_reserve_mib = None,
            host_reserve_mib = 3276,
        )
        == 3276
    )
