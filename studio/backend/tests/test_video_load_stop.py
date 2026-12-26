# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import threading
import time
import types

import pytest

from core.inference import video as video_mod
from core.inference.video import VideoBackend

from .test_video_hub_unreachable_cached_load import (  # noqa: F401
    WAN_BASE,
    WAN_FILE,
    WAN_GGUF,
    _backend,
    _cache_everything,
    hub_down,
)
from .test_video_backend import fake_runtime  # noqa: F401
from .test_video_static_skip import (  # noqa: F401
    _FakeComponentsManager,
    _FakeModularPipeline,
    h3_runtime,
)

PAGEFILE = "Die Auslagerungsdatei ist zu klein, um diesen Vorgang durchzufuehren. (os error 1455)"


class _SlowLoads:
    def __init__(self, backend) -> None:
        self.backend = backend
        self.inside = 0
        self.peak = 0
        self.order: list[int] = []
        self.started = {1: threading.Event(), 2: threading.Event()}
        self.let_go = threading.Event()
        self.lock = threading.Lock()

    def __call__(self, **kwargs) -> None:
        token = kwargs["_load_token"]
        with self.lock:
            self.inside += 1
            self.peak = max(self.peak, self.inside)
            self.order.append(token)
        self.started[token].set()
        try:
            if token == 1:
                assert self.let_go.wait(20)
                self.backend._raise_if_video_load_superseded(token)
        finally:
            with self.lock:
                self.inside -= 1


def _worker(backend, token):
    event = threading.Event()
    backend._load_token = token
    backend._cancel_event = event
    backend._loading = video_mod._VideoLoadingState(repo_id = WAN_GGUF, base_repo = WAN_BASE)
    thread = threading.Thread(
        target = backend._run_load,
        kwargs = dict(
            repo_id = WAN_GGUF, gguf_filename = WAN_FILE, _load_token = token, _cancel_event = event
        ),
        daemon = True,
    )
    thread.start()
    return thread


@pytest.fixture
def slow(monkeypatch, hub_down):  # noqa: F811
    _cache_everything(hub_down)
    backend = _backend(monkeypatch, None)
    loads = _SlowLoads(backend)
    monkeypatch.setattr(backend, "load_pipeline", loads)
    yield backend, loads
    loads.let_go.set()


def _until(check, timeout = 10.0):
    end = time.monotonic() + timeout
    while not check() and time.monotonic() < end:
        time.sleep(0.01)
    return check()


def test_the_next_load_waits_until_the_stopped_one_let_go(slow):
    backend, loads = slow
    first = _worker(backend, 1)
    assert loads.started[1].wait(20)
    backend.unload()
    second = _worker(backend, 2)
    assert not loads.started[2].wait(1.0), "the second load started beside the stopped one"
    loads.let_go.set()
    first.join(20)
    second.join(20)
    assert loads.order == [1, 2] and loads.peak == 1
    assert backend._loading is None, getattr(backend._loading, "error", None)


def test_the_stop_request_answers_once_the_stopped_load_let_go(slow, monkeypatch):
    import asyncio

    import routes.video as route
    from core.inference import gpu_arbiter

    backend, loads = slow
    monkeypatch.setattr(video_mod, "get_video_backend", lambda: backend)
    monkeypatch.setattr(gpu_arbiter, "release_if", lambda *_a: None)
    monkeypatch.setattr(route.account_access, "require_resident_control", lambda *_a: None)
    first = _worker(backend, 1)
    assert loads.started[1].wait(20)
    stop = route.unload_video_model
    stop = getattr(stop, "__wrapped__", stop)
    eject = threading.Thread(
        target = lambda: asyncio.run(stop(request = None, current_subject = "x", via_api_key = False)),
        daemon = True,
    )
    eject.start()
    eject.join(1.0)
    assert eject.is_alive(), "the page said stopped while the load still held its memory"
    loads.let_go.set()
    eject.join(20)
    assert not eject.is_alive() and loads.inside == 0
    first.join(20)


def test_the_stop_request_answers_after_a_limit(slow, monkeypatch):
    import asyncio

    import routes.video as route
    from core.inference import gpu_arbiter

    backend, loads = slow
    monkeypatch.setattr(video_mod, "VIDEO_STOP_WAIT_S", 0.3)
    monkeypatch.setattr(video_mod, "get_video_backend", lambda: backend)
    monkeypatch.setattr(gpu_arbiter, "release_if", lambda *_a: None)
    monkeypatch.setattr(route.account_access, "require_resident_control", lambda *_a: None)
    _worker(backend, 1)
    assert loads.started[1].wait(20)
    stop = getattr(route.unload_video_model, "__wrapped__", route.unload_video_model)
    asyncio.run(asyncio.wait_for(stop(request = None, current_subject = "x", via_api_key = False), 10))
    assert loads.inside == 1


def test_a_chat_load_that_evicts_the_video_load_does_not_wait(slow, monkeypatch):
    from core.inference import gpu_arbiter

    backend, loads = slow
    monkeypatch.setattr(video_mod, "get_video_backend", lambda: backend)
    _worker(backend, 1)
    assert loads.started[1].wait(20)
    start = time.monotonic()
    gpu_arbiter._evict_video()
    assert time.monotonic() - start < 1.0 and loads.inside == 1


def test_the_progress_says_that_it_waits(slow):
    from models.inference import VideoLoadProgressResponse

    backend, loads = slow
    _worker(backend, 1)
    assert loads.started[1].wait(20)
    backend.unload()
    second = _worker(backend, 2)
    assert _until(lambda: backend.load_progress()["phase"] == "waiting_for_previous_load")
    VideoLoadProgressResponse(**backend.load_progress())
    loads.let_go.set()
    second.join(20)
    assert backend.load_progress()["phase"] != "waiting_for_previous_load"


def test_the_wait_has_a_limit_and_says_why(slow, monkeypatch):
    backend, loads = slow
    monkeypatch.setattr(video_mod, "VIDEO_NEXT_LOAD_WAIT_S", 0.2, raising = False)
    _worker(backend, 1)
    assert loads.started[1].wait(20)
    backend.unload()
    second = _worker(backend, 2)
    assert _until(lambda: getattr(backend._loading, "error", None))
    assert "still using memory" in backend._loading.error
    second.join(20)
    assert loads.order == [1]


def test_a_waiting_load_can_be_stopped_too(slow):
    backend, loads = slow
    _worker(backend, 1)
    assert loads.started[1].wait(20)
    backend.unload()
    second = _worker(backend, 2)
    time.sleep(0.2)
    backend.unload()
    second.join(5)
    assert not second.is_alive() and loads.order == [1]


def test_a_failed_load_hands_the_slot_on(slow, monkeypatch):
    backend, _loads = slow

    def _fail(**_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(backend, "load_pipeline", _fail)
    _worker(backend, 1).join(20)
    assert backend._loading.error == "boom"
    seen = []
    monkeypatch.setattr(backend, "load_pipeline", lambda **kw: seen.append(kw["_load_token"]))
    _worker(backend, 2).join(20)
    assert seen == [2]


def _load_h3(backend, **overrides):
    diffusers = sys.modules["diffusers"]
    diffusers.ComponentsManager = _FakeComponentsManager
    diffusers.ModularPipeline = _FakeModularPipeline
    fam = video_mod._detect_load_family("MiniMaxAI/MiniMax-H3", None, "minimax-h3")
    kwargs = dict(
        diffusers = diffusers,
        torch = sys.modules["torch"],
        fam = fam,
        repo_id = "MiniMaxAI/MiniMax-H3",
        base = fam.base_repo,
        kind = "pipeline",
        dtype = sys.modules["torch"].bfloat16,
        device = "cpu",
        hf_token = None,
        memory_mode = None,
        _load_token = 7,
    )
    return backend._load_h3_modular_pipeline(**{**kwargs, **overrides})


PARTS = ["placement", "attention", "compile", "vae"]


@pytest.mark.parametrize("stop_in", PARTS)
def test_a_stop_ends_the_h3_load_before_its_next_part(monkeypatch, h3_runtime, stop_in):  # noqa: F811
    import core.inference.diffusion_autoopt as autoopt
    import core.inference.video_minimax_h3_vae as h3_vae

    backend = VideoBackend()
    backend._load_token = 7
    ran = []
    for part, module, name in (
        ("placement", video_mod, "resolve_speed_mode"),
        ("attention", video_mod, "apply_attention_backend"),
        ("compile", autoopt, "run_speed_layer"),
        ("vae", h3_vae, "apply_h3_vae_speedups"),
    ):

        def _call(
            *args,
            _part = part,
            _real = getattr(module, name),
            **kwargs,
        ):
            if _part not in ran:
                ran.append(_part)
            if _part == stop_in:
                backend._load_token = 8
            return _real(*args, **kwargs)

        monkeypatch.setattr(module, name, _call)
    with pytest.raises(RuntimeError, match = "cancelled or superseded"):
        _load_h3(backend)
    assert ran == PARTS[: PARTS.index(stop_in) + 1]
    assert backend._state is None


@pytest.mark.parametrize("stopped_at", [1, 2])
@pytest.mark.parametrize("raises", [True, False])
def test_a_stop_while_room_is_made_lets_go_of_the_h3_pipeline(
    monkeypatch,
    h3_runtime,  # noqa: F811
    stopped_at,
    raises,
):
    """Before the weights and after their upload; also when the step ends early without raising."""
    from core.inference import video_teardown

    backend = VideoBackend()
    backend._load_token = 7
    calls, placed, released = [], [], []

    def _room(*_args, check, **_kwargs):
        calls.append(len(placed))
        if len(calls) == stopped_at:
            backend._load_token = 8
            if raises:
                check()

    monkeypatch.setattr(video_mod, "make_room_for_load", _room)
    monkeypatch.setattr(video_mod, "_h3_free_device_bytes", lambda _device: 1 << 40)
    monkeypatch.setattr(video_mod, "_h3_dense_denoiser_fits", lambda *_a: True)
    monkeypatch.setattr(video_mod, "_h3_dense_denoiser_resident_bytes", lambda *_a, **_k: (1, 1))
    monkeypatch.setattr(video_mod, "_h3_place_whole_set", lambda pipe, *_a: placed.append(pipe))
    monkeypatch.setattr(video_teardown, "release_pipe_references", released.append)
    with pytest.raises(video_mod.VideoLoadStopped):
        _load_h3(backend, device = "cuda")
    assert calls == [0, 1][:stopped_at]
    assert len(released) == 1 and (not placed or released == placed)
    assert backend._state is None


def test_the_h3_load_runs_every_part_when_nothing_stops_it(h3_runtime):  # noqa: F811
    backend = VideoBackend()
    backend._load_token = 7
    assert _load_h3(backend)["loaded"]
    backend.unload()


def test_a_stop_ends_the_block_by_block_placement(monkeypatch):
    from core.inference import video_minimax_h3_residency as residency_mod

    placed = []
    monkeypatch.setattr(residency_mod, "make_resident", lambda group: placed.append(group))
    monkeypatch.setattr(residency_mod, "release_host_copy", lambda *_a, **_k: 0)
    monkeypatch.setattr(residency_mod, "demote", lambda *_a, **_k: None)
    monkeypatch.setattr(residency_mod, "released_host_bytes", lambda _g: 0)
    residency = residency_mod.H3Residency.__new__(residency_mod.H3Residency)
    residency.top, residency.blocks, residency.logger = None, list(range(10)), None

    def _stop():
        if len(placed) == 3:
            raise video_mod.VideoLoadStopped("Video load was cancelled or superseded.")

    residency.stop_check = _stop
    with pytest.raises(video_mod.VideoLoadStopped):
        residency.apply(False, 10)
    assert placed == [0, 1, 2]
    residency.stop_check = None
    residency.apply(False, 10)
    assert placed == [0, 1, 2, *range(10)]


@pytest.mark.parametrize(
    "exc, short",
    [
        (RuntimeError(PAGEFILE), True),
        (MemoryError(), True),
        (OSError(12, "Cannot allocate memory"), True),
        (
            RuntimeError(
                "[enforce fail at alloc_cpu.cpp:121] DefaultCPUAllocator: not enough memory"
            ),
            True,
        ),
        (RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"), False),
        (ValueError("decoder projection(s) are not quantized in this artifact"), False),
        (OSError(2, "No such file or directory"), False),
        (ImportError("libgomp.so.1: cannot allocate memory in static TLS block"), False),
    ],
)
def test_host_memory_errors_are_told_from_the_rest(exc, short):
    from core.inference.diffusion_batched import is_host_memory_error

    assert is_host_memory_error(exc) is short
    wrapped = ValueError("read failed")
    wrapped.__cause__ = exc
    assert is_host_memory_error(wrapped) is short


def _te(monkeypatch, exc):
    import utils.hf_xet_fallback as xet
    from core.inference.video_minimax_h3_te import load_h3_quantized_text_encoder

    def _raise(*_a, **_k):
        raise exc

    monkeypatch.setattr(xet, "hf_hub_download_with_xet_fallback", _raise)
    return load_h3_quantized_text_encoder("unsloth/MiniMax-H3", "int8", dtype = None)


def test_the_int8_text_encoder_out_of_memory_never_falls_back_to_bf16(monkeypatch):
    with pytest.raises(RuntimeError) as caught:
        _te(monkeypatch, RuntimeError(PAGEFILE))
    text = str(caught.value)
    assert "os error 1455" in text and "was not downloaded" in text and "67 GB" in text


@pytest.mark.parametrize("damage", ["length", "header", "cut", "empty"])
@pytest.mark.parametrize("from_file", [False, True])
def test_a_damaged_file_is_not_a_memory_error(tmp_path, damage, from_file):
    import json
    import struct

    from core.inference.diffusion_batched import is_host_memory_error
    from core.inference.diffusion_comfy_quant import _read_header
    from core.inference.video_minimax_h3_te_file import UnmappedSafetensors

    header = json.dumps({"x": {"dtype": "I8", "shape": [1 << 40], "data_offsets": [0, 1 << 40]}})
    body = {
        "length": struct.pack("<Q", 1 << 62) + b"{}",
        "header": struct.pack("<Q", 64) + b"\xff" * 64,
        "cut": struct.pack("<Q", len(header)) + header.encode() + b"\0" * 16,
        "empty": b"",
    }[damage]
    path = tmp_path / "x.safetensors"
    path.write_bytes(body)
    with pytest.raises(Exception) as caught:
        if from_file:
            with UnmappedSafetensors(str(path)) as handle:
                handle.get_tensor("x")
        else:
            _read_header(str(path))
            safetensors = pytest.importorskip("safetensors")
            with safetensors.safe_open(str(path), framework = "np") as handle:
                handle.get_tensor("x")
    assert not is_host_memory_error(caught.value)


def test_another_text_encoder_fault_still_falls_back(monkeypatch):
    assert _te(monkeypatch, ValueError("not the checkpoint")) is None


@pytest.mark.parametrize("asked", [False, True])
def test_the_int8_denoiser_reports_a_memory_error_only_when_asked(monkeypatch, asked):
    from core.inference import diffusion_prequant as prequant

    def _raise(*_a, **_k):
        raise RuntimeError(PAGEFILE)

    monkeypatch.setattr(prequant, "hosted_prequant_refusal", lambda *_a, **_k: None)
    monkeypatch.setattr(prequant, "_resolve_checkpoint_path", _raise)
    source = prequant.PrequantSource(kind = "repo", location = "unsloth/x", filename = "x.safetensors")
    call = dict(device = "cpu", dtype = None, scheme = "int8")
    if asked:
        with pytest.raises(RuntimeError, match = "no: .*1455"):
            prequant.load_prequantized_transformer(
                object,
                "base",
                source,
                on_host_memory_error = lambda exc: RuntimeError(f"no: {exc}"),
                **call,
            )
    else:
        assert prequant.load_prequantized_transformer(object, "base", source, **call) is None


def test_the_h3_video_load_stops_with_the_reason_instead_of_the_bf16_denoiser(
    monkeypatch,
    h3_runtime,  # noqa: F811
):
    from core.inference import diffusion_prequant as prequant

    def _raise(*_a, **kwargs):
        raise kwargs["on_host_memory_error"](RuntimeError(PAGEFILE))

    monkeypatch.setattr(video_mod, "video_family_prequant_available", lambda *_a, **_k: True)
    monkeypatch.setattr(
        prequant, "resolve_prequant_source", lambda *_a, **_k: types.SimpleNamespace()
    )
    monkeypatch.setattr(prequant, "load_prequantized_transformer", _raise)
    monkeypatch.setattr(
        sys.modules["diffusers"], "MiniMaxH3Transformer3DModel", object, raising = False
    )
    backend = VideoBackend()
    backend._load_token = 7
    with pytest.raises(RuntimeError, match = "full-size denoiser .66 GB. needs even more memory"):
        _load_h3(backend, transformer_quant = "int8")


@pytest.mark.parametrize("dense_cached", [False, True])
def test_h3_image_never_downloads_the_release_for_a_memory_error(monkeypatch, dense_cached):
    from core.inference import diffusion_minimax_h3_image as h3_image
    from core.inference import diffusion_prequant as prequant

    def _load(*_a, **kwargs):
        if kwargs["on_host_memory_error"] is not None:
            raise kwargs["on_host_memory_error"](RuntimeError(PAGEFILE))
        return None

    monkeypatch.setattr(h3_image, "hosted_prequant_available", lambda *_a, **_k: True)
    monkeypatch.setattr(h3_image, "native_config_transformer_class", lambda: object)
    monkeypatch.setattr(prequant, "load_prequantized_transformer", _load)
    call = dict(
        base = "unsloth/MiniMax-H3-Image",
        device = "cpu",
        dtype = None,
        hf_token = None,
        cache_dir = None,
        local_files_only = False,
        keep_on_device = False,
        dense_cached = dense_cached,
    )
    if dense_cached:
        assert h3_image.load_hosted_prequant_transformer("int8", **call) is None
    else:
        with pytest.raises(RuntimeError, match = "was not downloaded"):
            h3_image.load_hosted_prequant_transformer("int8", **call)
