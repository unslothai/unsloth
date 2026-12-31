# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Windows: sd.cpp reads the free memory of an NVIDIA card without what other programs hold on it."""

import ctypes
import dataclasses
import sys
import threading

import pytest

from core.inference import sd_cpp_backend as bk
from core.inference import sd_cpp_server as srv
from core.inference.sd_cpp_args import GRAPH_CUT_EXPLICIT_BUDGET_ENV, SdCppModelFiles
from utils.hardware import nvidia as nv
from utils.paths import path_utils

MIB = 1024 * 1024
TOTAL = 32_607
BLIND = (
    30_991  # what the engine printed on an RTX 5090 in every run, with and without other programs
)
EMPTY = 31_261  # really free there with the engine started and nothing else but the desktop


class _Nvml:
    def __init__(self):
        self.free, self.reads = {}, 0

    def nvmlInit_v2(self):
        return 0

    def nvmlDeviceGetHandleByUUID(self, uuid, ref):
        ref._obj.value = int(uuid.decode().rsplit("-", 1)[1]) + 1
        return 0

    def nvmlDeviceGetMemoryInfo(self, handle, ref):
        self.reads += 1
        value = self.free[handle.value - 1]
        value = value.pop(0) if isinstance(value, list) and len(value) > 1 else value
        value = value[0] if isinstance(value, list) else value
        ref._obj.total, ref._obj.free = TOTAL * MIB, value * MIB
        return 0


@pytest.fixture(params = ["win32", "wsl"])
def card(monkeypatch, request):
    nvml = _Nvml()
    nvml.free[0] = EMPTY
    monkeypatch.setattr(sys, "platform", "win32" if request.param == "win32" else "linux")
    monkeypatch.setattr(path_utils, "_is_wsl", lambda: request.param == "wsl")
    monkeypatch.setattr(ctypes, "CDLL", lambda *_a, **_k: nvml)
    monkeypatch.setattr(nv, "_nvml_cards", {})
    monkeypatch.setattr(nv, "_engine_cards", {})
    monkeypatch.setattr(nv, "query_rows", lambda *_a, **_k: [["GPU-0", str(TOTAL)]])
    monkeypatch.setattr(srv, "_ROOM_SETTLE_S", 0.0)
    for name in (
        "UNSLOTH_WDDM_CUDA_COUNTS_OTHERS",
        GRAPH_CUT_EXPLICIT_BUDGET_ENV,
        "CUDA_VISIBLE_DEVICES",
    ):
        monkeypatch.delenv(name, raising = False)
    return nvml


@pytest.fixture
def server(monkeypatch):
    """A server whose process only prints sd.cpp's plan; ``launches`` are the extra arguments of each start."""
    server = srv.SdCppServer("/x/sd-server")
    server.launches, server.kills, server.plan = [], [], {"CUDA0": BLIND}
    server.backends = {"CUDA0"}

    def launch(_files, *, extra_args, **_kwargs):
        server.launches.append(list(extra_args or []))
        server._planned_free_vram_mib = dict(server.plan)
        server._cuda_devices = set(server.backends)

    monkeypatch.setattr(server, "_launch_locked", launch)
    monkeypatch.setattr(server, "_kill_locked", lambda: server.kills.append(len(server.launches)))
    return server


def _start(server, **kwargs):
    server.start(SdCppModelFiles(diffusion_model = "m.gguf"), **kwargs)
    return server.launches


# The desktop and a browser hold 0.3 to 1.5 GB, of which EMPTY has 0.5 GB already.
@pytest.mark.parametrize("held", [0, 500, 1000, BLIND - EMPTY + 1200])
def test_a_desktop_changes_nothing(card, server, held):
    card.free[0] = EMPTY - held
    assert _start(server) == [[]]
    assert server.room_cap is None and not server.kills


@pytest.mark.parametrize(
    "free, cap", [(12_969, "12.16"), (BLIND - 1201, "28.59"), (4_000, "3.40"), (900, "1.00")]
)
def test_the_limit_is_what_is_really_free_less_the_engines_own_reserve(card, server, free, cap):
    card.free[0] = free
    assert _start(server, extra_args = ["--mmap"]) == [["--mmap"], ["--mmap", "--max-vram", cap]]
    assert server.room_cap == cap and server.kills == [1]


@pytest.mark.parametrize(
    "free, cap", [(EMPTY, None), (EMPTY - 1400, None), (12_969, "12.16"), (3_000, "2.42")]
)
def test_weights_in_ram_without_a_plan_line(card, server, free, cap):
    """``--offload-to-cpu``, the usual start without PyTorch: sd.cpp prints no plan."""
    server.plan = {}
    card.free[0] = free
    assert _start(server, offload = ["--offload-to-cpu"])[1:] == (
        [["--max-vram", cap]] if cap else []
    )


def test_the_device_is_read_from_the_engines_log():
    line = "[V] Initializing backend: CUDA0 --- ggml_extend_backend.cpp:443"
    assert srv._BACKEND_RE.search(line).group(1) == "CUDA0"
    assert srv._BACKEND_RE.search(line.replace("CUDA0", "CPU")) is None


def test_a_model_that_still_leaves_the_card_is_not_counted(card, server):
    card.free[0] = [9_000, EMPTY]
    assert _start(server) == [[]]


@pytest.mark.parametrize(
    "why", ["linux", "off", "own limit", "budget flag off", "vulkan", "no nvml", "retry"]
)
def test_no_limit(card, server, monkeypatch, why):
    card.free[0] = 9_000
    kwargs = {}
    if why == "linux":
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(path_utils, "_is_wsl", lambda: False)
    elif why == "off":
        monkeypatch.setenv("UNSLOTH_WDDM_CUDA_COUNTS_OTHERS", "0")
    elif why == "own limit":
        kwargs = {"extra_args": ["--max-vram", "6.00"]}
    elif why == "budget flag off":
        monkeypatch.setenv(GRAPH_CUT_EXPLICIT_BUDGET_ENV, "0")
    elif why == "vulkan":
        server.plan, server.backends = {"Vulkan0": BLIND}, set()
    elif why == "no nvml":
        monkeypatch.setattr(nv, "nvml_free_bytes", lambda *_a: None)
    else:
        server.limit_to_room = False
    assert len(_start(server, **kwargs)) == 1 and server.room_cap is None


def test_each_card_gets_its_own_number(card, server, monkeypatch):
    """CUDA's order is not nvidia-smi's: CUDA0 is row 1 here."""
    monkeypatch.setattr(
        nv, "query_rows", lambda *_a, **_k: [["GPU-0", str(TOTAL)], ["GPU-1", str(TOTAL)]]
    )
    monkeypatch.setattr(nv, "get_cuda_ordinal_smi_rows", lambda: [1, 0])
    card.free = {0: EMPTY, 1: 9_000}
    server.plan = {"CUDA0": BLIND, "CUDA1": BLIND}
    assert _start(server)[-1] == ["--max-vram", "CUDA0=8.28,CUDA1=29.76"]
    # A replica's mask names one card.
    server.plan = {"CUDA0": BLIND}
    server.launches.clear()
    assert _start(server, env = {"CUDA_VISIBLE_DEVICES": "1"}) == [[]]
    server.launches.clear()
    assert _start(server, env = {"CUDA_VISIBLE_DEVICES": "0"})[-1] == ["--max-vram", "8.28"]


def test_a_program_between_two_orders(card, server):
    card.free[0] = EMPTY
    _start(server)
    assert not server.room_changed()
    card.free[0] = 20_000  # the engine's own weights after its first picture
    server.note_idle()
    card.free[0] = 19_000
    assert not server.room_changed()
    card.free[0] = 9_000  # a game took 10 GB more
    assert server.room_changed()


def test_a_program_that_closed(card, server):
    card.free[0] = 9_000
    _start(server)
    card.free[0] = 2_000
    server.note_idle()
    assert not server.room_changed()
    card.free[0] = 20_000
    assert server.room_changed()


def _state(server):
    return bk._SdState(
        repo_id = "r",
        base_repo = "b",
        family = None,
        device = "cuda",
        files = SdCppModelFiles(diffusion_model = "m.gguf"),
        server = server,
    )


def test_a_refused_picture_runs_without_the_limit(card, server):
    from test_sd_cpp_backend import _VRAM_REFUSAL

    card.free[0] = 4_000
    _start(server)
    state = _state(server)
    assert bk._without_shared_gpu_cap(state, "some other error") is None
    assert bk._without_shared_gpu_cap(state, _VRAM_REFUSAL).limit_to_room is False
    server.room_cap = None
    assert bk._without_shared_gpu_cap(state, _VRAM_REFUSAL) is None


def test_every_later_start_of_the_load_keeps_the_choice(monkeypatch):
    backend = bk.SdCppDiffusionBackend()
    seen = []

    class _Server:
        limit_to_room = True

        def start(self, *_a, **_k):
            seen.append(self.limit_to_room)

        def stop(self):
            pass

    monkeypatch.setattr(bk, "_family_start_kwargs", lambda _f: {})
    monkeypatch.setattr(bk, "_server_previews", lambda *_a, **_k: False)
    for choice in (True, False):
        state = dataclasses.replace(_state(_Server()), limit_to_room = choice)
        backend._start_replacement(state, _Server(), threading.Event())
    assert seen == [True, False]
