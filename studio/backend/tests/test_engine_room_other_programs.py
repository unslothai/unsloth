# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Windows: sd.cpp reads the free memory of an NVIDIA card without what other programs hold on it."""

import base64
import ctypes
import dataclasses
import functools
import io
import sys
import threading
import time
import types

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
    monkeypatch.setattr(bk, "sd_cpp_graph_cut_options", lambda _b: frozenset({"--max-vram"}))
    monkeypatch.setattr(bk, "_layer_split_supported", lambda _b: True)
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
    "why",
    ["linux", "off", "own limit", "budget flag off", "vulkan", "no nvml", "retry", "old build"],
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
    elif why == "old build":
        monkeypatch.setattr(bk, "sd_cpp_graph_cut_options", lambda _b: frozenset())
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


KLEIN = [
    "[V] model manager prepared params backend buffers (5939.93 MB, 298 tensors, 6 blocks, VRAM) on CUDA0 --- model_manager.cpp:520",
    "[V] qwen3 compute buffer size: 73.50 MB(VRAM) on CUDA0 (peak across 1 segment) --- execution_engine.cpp:859",
    "  |============>                                     | 1/4 -   1.35it/s",
    "[V] vae compute buffer size: 2816.00 MB(VRAM) on CUDA0 (peak across 1 segment) --- execution_engine.cpp:859",
]
CUT = [
    "[V] qwen3 using 9 segments --- execution_engine.cpp:680",
    "[V] qwen3 compute buffer size: 73.50 MB(VRAM) on CUDA0 (peak across 9 segments) --- execution_engine.cpp:859",
]
SQUARE = (("create",), 1024 * 1024, 0)


def _draw(
    card,
    server,
    monkeypatch,
    *,
    takes,
    keeps = 0,
    lines = KLEIN,
    order = SQUARE,
    fails = False,
):
    """One order: the check before it, sd.cpp's lines at its peak, what it keeps. True = a new start is wanted."""
    server.order = order
    changed = server.room_changed()
    if changed:
        card.free[0], card.held = card.free[0] + card.held, 0  # the old engine is gone first
        server.start(SdCppModelFiles(diffusion_model = "m.gguf"))
    others = card.free[0] + card.held

    def run(*_a, **_k):
        for line in lines:
            card.free[0] = others - takes
            server._drain_stdout(types.SimpleNamespace(stdout = io.StringIO(line + "\n")))
        card.free[0], card.held = others - keeps, keeps
        if fails:
            raise RuntimeError("stopped")
        return [b"png"]

    with monkeypatch.context() as patch:
        patch.setattr(server, "_run_job", run)
        try:
            server.img_gen({})
        except RuntimeError:
            assert fails
    return changed


@pytest.fixture
def drawn(card, server, monkeypatch):
    """Two pictures on an empty card; the engine takes 12,000 MiB and keeps 12,000."""
    card.held = 0
    _start(server)
    draw = functools.partial(_draw, card, server, monkeypatch)
    for _ in range(2):
        assert not draw(takes = 12_000, keeps = 12_000)
    return draw


def test_chat_model_that_comes_and_goes_beside_a_model_that_fits(card, server, drawn):
    for _ in range(3):
        card.free[0] -= 15_000
        assert not drawn(takes = 12_000, keeps = 12_000)
        card.free[0] += 15_000
        assert not drawn(takes = 12_000, keeps = 12_000)
    assert server.launches == [[]]


def test_chat_model_beside_a_model_that_does_not_fit_any_more(card, server, drawn):
    card.free[0] -= 19_000  # 12,261 MiB are left for an engine that takes 12,000 and needs 512 more
    assert drawn(takes = 11_500, keeps = 11_500)
    assert server.room_cap == "11.47"


def test_a_limit_that_held_the_engine_back_goes_with_the_program(card, server, monkeypatch):
    card.free[0], card.held = 6_000, 0
    _start(server)
    draw = functools.partial(_draw, card, server, monkeypatch, takes = 4_000, lines = CUT)
    assert server.room_cap == "5.35" and not draw()
    card.free[0] += 20_000
    assert draw()
    assert server.room_cap == "24.89"


@pytest.mark.parametrize("why, back", [("peak", True), ("weights in RAM", True), ("free", False)])
def test_what_counts_as_held_back(card, server, monkeypatch, why, back):
    card.free[0], card.held = 9_000, 0
    _start(server)
    server._weights_on_device = why != "weights in RAM"
    draw = functools.partial(
        _draw, card, server, monkeypatch, takes = 8_000 if why == "peak" else 6_000
    )
    assert not draw()
    card.free[0] += 21_000
    assert draw() is back


@pytest.mark.parametrize(
    "order, new",
    [
        (SQUARE, False),
        ((("create",), 512 * 512, 0), False),
        ((("create",), 2048 * 2048, 0), True),
        ((("create",), 1024 * 1024, 1), True),
        ((("lora",), 1024 * 1024, 0), True),
        (None, True),
    ],
)
def test_a_larger_or_other_order_beside_a_new_program(card, server, drawn, order, new):
    card.free[0] -= 15_000
    assert drawn(takes = 12_000, keeps = 12_000, order = order) is new


def test_before_the_first_picture_every_change_counts(card, server, monkeypatch):
    card.held = 0
    _start(server)
    card.free[0] = 19_000
    draw = functools.partial(_draw, card, server, monkeypatch, takes = 6_000)
    assert draw(fails = True)
    card.free[0] = EMPTY  # the picture before was stopped: nobody knows what the model needs
    assert draw()
    assert server.launches[-1] == []


def test_a_program_that_came_during_an_order_counts_for_the_next(card, server, drawn):
    # The engine itself keeps the same 12,000 MiB; the rest is a game that started meanwhile.
    assert not drawn(takes = 12_000 + 19_000, keeps = 12_000 + 19_000)
    card.held = 12_000
    assert drawn(takes = 11_000)
    assert server.room_cap == "11.47"


def test_small_changes_add_up(card, server, drawn):
    for _ in range(9):
        card.free[0] -= 1_900
        assert not drawn(takes = 12_000, keeps = 12_000)
    card.free[0] -= 1_900
    assert drawn(takes = 11_000)


def test_a_driver_that_hangs_does_not_hold_up_a_picture(card, server, drawn, monkeypatch):
    monkeypatch.setattr(srv, "_ROOM_READ_S", 0.05)
    hung, calls = threading.Event(), []
    monkeypatch.setattr(nv, "nvml_free_bytes", lambda *_a: calls.append(1) or hung.wait(30))
    read = functools.partial(server._read_free_mib, 0.05)
    monkeypatch.setattr(server, "_read_free_mib", lambda *_a: read())
    began = time.monotonic()
    try:
        assert not drawn(takes = 12_000, keeps = 12_000, lines = KLEIN * 50)
        assert len(calls) == 1 and time.monotonic() - began < 5
    finally:
        hung.set()


def test_linux_reads_no_card_during_an_order(card, server, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(path_utils, "_is_wsl", lambda: False)
    card.held = 0
    _start(server)
    assert not _draw(card, server, monkeypatch, takes = 1_000)
    assert card.reads == 0 and not server.watches_room and server._room_reader is None


def test_the_size_of_an_order():
    from PIL import Image

    def url(side):
        buffer = io.BytesIO()
        Image.new("RGB", (side, side)).save(buffer, "PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    def size(
        width = 64,
        height = 64,
        batch = 1,
        redraw = None,
        references = (),
        scale = 1.0,
        loras = None,
    ):
        return bk._order_size(
            width,
            height,
            batch,
            kind = ("create",),
            redraw = redraw,
            references = references,
            scale = scale,
            loras = loras,
        )

    plain = size()
    assert plain[1:] == (4096, 0)
    assert size(batch = 3)[1] == 3 * 4096 and size(scale = 2.0)[1] == 4 * 4096
    assert size(references = [url(8), url(16)]) == (plain[0], 4096, 320)
    assert size(None, None, redraw = url(32))[1] == 1024
    assert size(loras = [("a", 0.5)])[0] == size(loras = [("a", 1.0)])[0] != plain[0]
    assert size(references = ["no image"]) is None


def test_the_second_process_keeps_its_lora_copies(card, monkeypatch):
    from test_sd_cpp_server import _FakeClient, _FakePopen

    log = [f"[I] CUDA0 RTX free {BLIND} MiB, budget {BLIND - 512} MiB"]
    processes = []

    def popen(*_a, **_k):
        processes.append(_FakePopen(lines = log))
        return processes[-1]

    for name in ("adopt_pid", "forget_pid"):
        monkeypatch.setattr(srv, name, lambda _pid: None)
    for name in ("child_popen_kwargs", "windows_hidden_subprocess_kwargs"):
        monkeypatch.setattr(srv, name, dict)
    monkeypatch.setattr(srv, "full_speed_without_window", lambda _p: None)
    monkeypatch.setattr(srv, "listener_is_ours", lambda *_a, **_k: (True, ""))
    monkeypatch.setattr(srv.subprocess, "Popen", popen)
    card.free[0] = 9_000
    server = srv.SdCppServer("/x/sd-server")

    def capabilities(_url):
        time.sleep(0.2)  # the log is read before the engine answers
        return types.SimpleNamespace(status_code = 200)

    server._client = _FakeClient(get = capabilities)
    server.start(SdCppModelFiles(diffusion_model = "m.gguf"))
    try:
        assert server.room_cap == "8.28" and len(processes) == 2
        assert processes[0].terminated and not processes[1].terminated
        assert not server.lora_copies._closed
    finally:
        server.stop()
    assert server.lora_copies._closed


@pytest.mark.parametrize("cap, tries", [("6.00", 2), (None, 1)])
def test_an_h3_clip_refused_beside_other_programs_runs_without_the_limit(
    monkeypatch, tmp_path, cap, tries
):
    from core.inference import video_minimax_h3 as h3
    from test_h3_native_server import _FILES, _FakeServer, _render
    from test_sd_cpp_backend import _VRAM_REFUSAL

    started = []

    class _Server(_FakeServer):
        def __init__(self, _binary):
            super().__init__(exc = None if started else RuntimeError(_VRAM_REFUSAL))
            self.limit_to_room, self.room_cap = True, None
            started.append(self)

        def start(self, *_a, **_k):
            self.room_cap = cap if self.limit_to_room else None

        def stop(self):
            self._alive = False

    monkeypatch.delenv(h3.H3_NATIVE_SERVER_ENV, raising = False)
    monkeypatch.setattr(srv, "SdCppServer", _Server)
    slot = h3.H3NativeServerSlot("/x/sd-server", _FILES)
    if tries == 2:
        assert _render(slot, tmp_path).read_bytes() == b"AVI"
    else:
        with pytest.raises(RuntimeError, match = "weight preparation"):
            _render(slot, tmp_path)
    assert [s.limit_to_room for s in started] == [True, False][:tries]
    slot.stop()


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
        order = None

        def start(self, *_a, **_k):
            seen.append((self.limit_to_room, self.order))

        def stop(self):
            pass

    monkeypatch.setattr(bk, "_family_start_kwargs", lambda _f: {})
    monkeypatch.setattr(bk, "_server_previews", lambda *_a, **_k: False)
    for choice in (True, False):
        state = dataclasses.replace(_state(_Server()), limit_to_room = choice)
        state.server.order = SQUARE
        backend._start_replacement(state, _Server(), threading.Event())
    assert seen == [(True, SQUARE), (False, SQUARE)]


def test_generate_names_its_order_to_the_engine_and_to_the_new_one(monkeypatch):
    from test_sd_cpp_backend import _run_server_load

    backend, servers, asked = bk.SdCppDiffusionBackend(), [], []
    _run_server_load(monkeypatch, backend, servers)
    servers[0].watches_room = True
    servers[0].room_changed = lambda: asked.append(servers[0].order) or len(asked) == 2
    backend.generate(prompt = "x", width = 256, height = 512, steps = 2, seed = 1)
    assert len(servers) == 1 and asked[0][1:] == (256 * 512, 0)
    backend.generate(prompt = "x", width = 512, height = 512, steps = 2, seed = 1, batch_size = 2)
    assert len(servers) == 2 and servers[0].stopped
    assert servers[1].order == asked[1] and asked[1][1:] == (2 * 512 * 512, 0)
    assert len(servers[1].payloads) == 1
