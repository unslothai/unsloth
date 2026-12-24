# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An LTX-2.5 load pins its streamed host weights while it waits for the Gemma 4 encoder worker, not after."""

import sys
import threading
import time
import weakref
from pathlib import Path

import pytest

import core.inference.video as video_mod
from core.inference import diffusion_memory
from core.inference.video import VideoBackend

# pytest inserts rootdir, not this package, on the path.
_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_video_backend import (  # noqa: E402, F401 - fixtures by name
    _assume_the_restricted_load_is_available,
    _pin_video_fetch_to_the_named_repo,
    _roomy_host_ram,
    _stub_apply_memory_plan,
    fake_runtime,
)

PENDING = "_unsloth_background_pins"
SWITCH = "UNSLOTH_LTX25_PIN_BESIDE_WORKER"


class _Pinner:
    module = None

    def __init__(self, events):
        self.events, self.started = events, False

    def start(self):
        if not self.started:
            self.started = True
            self.events.append("pin start")

    def stop(self, timeout = None):
        self.events.append("pin stop")

    def join(self, timeout = None):
        return True

    def outstanding_bytes(self):
        return 8 << 30


class _Encoder:
    def __init__(
        self,
        events,
        *,
        resident,
        fail = None,
        on_wait = None,
    ):
        self.config = {"resident": resident, "device": "cpu"}
        self.events, self.fail, self.on_wait = events, fail, on_wait

    def start(self, **kw):
        self.config["te_quant"] = kw.get("te_quant")
        return self

    def wait_ready(self, cancel = None):
        self.events.append("wait")
        if self.on_wait is not None:
            self.on_wait()
        if self.fail is not None:
            raise self.fail
        self.events.append("ready")
        return {}

    def close(self):
        pass


@pytest.fixture
def load(fake_runtime, monkeypatch):  # noqa: F811
    """Run a real ``load_pipeline`` of LTX-2.5 whose memory plan deferred one pin; returns the event order."""
    monkeypatch.delenv(SWITCH, raising = False)
    monkeypatch.setattr(diffusion_memory, "_pin_budget_mib", lambda: 64 << 10)
    _stub_apply_memory_plan(monkeypatch, video_mod, policy = "group")
    # The pin asks torch.compiler, which the stand-in torch lacks.
    monkeypatch.setenv("UNSLOTH_DIFFUSION_SDPA_PIN", "0")
    placed = video_mod.apply_memory_plan

    def run(
        *,
        resident = False,
        fail = None,
        supersede = False,
    ):
        events: list = []
        backend = VideoBackend()

        def apply(pipe, *args, **kwargs):
            setattr(pipe, PENDING, [_Pinner(events)])
            return placed(pipe, *args, **kwargs)

        def newer_load():
            backend._load_token += 1

        encoder = _Encoder(
            events, resident = resident, fail = fail, on_wait = newer_load if supersede else None
        )
        monkeypatch.setattr(video_mod, "apply_memory_plan", apply)
        monkeypatch.setattr("core.inference.video_ltx25.start_text_encoder", encoder.start)
        error = None
        try:
            backend.load_pipeline(
                "Lightricks/LTX-2.5-Diffusers",
                model_kind = "pipeline",
                **({"_load_token": backend._load_token} if supersede else {}),
            )
        except Exception as exc:  # noqa: BLE001 - asserted by the caller
            error = exc
        return events, error

    yield run
    # Built on the fixture's stand-in torch by the loads above; a later test needs the class on the real one.
    from core.inference.video_ltx25_stg_gates import processor_class

    processor_class.cache_clear()


def test_the_pins_run_while_the_worker_starts(load):
    events, error = load()
    assert error is None
    assert events == ["pin start", "wait", "ready"]


def test_a_failed_worker_stops_the_pins_and_fails_the_load(load):
    events, error = load(fail = RuntimeError("the worker died"))
    assert "the worker died" in str(error)
    assert events == ["pin start", "wait", "pin stop"]


def test_a_superseded_load_stops_the_pins(load):
    events, error = load(supersede = True)
    assert "superseded" in str(error)
    assert events == ["pin start", "wait", "ready", "pin stop"]


def test_an_encoder_loading_onto_the_card_is_waited_for_first(load):
    events, error = load(resident = True)
    assert error is None
    assert events == ["wait", "ready", "pin start"]


def test_the_switch_pins_after_the_load(load, monkeypatch):
    monkeypatch.setenv(SWITCH, "0")
    events, error = load()
    assert error is None
    assert events == ["wait", "ready", "pin start"]


def test_without_room_for_the_starting_worker_the_pins_wait(load, monkeypatch):
    monkeypatch.setattr(diffusion_memory, "_pin_budget_mib", lambda: (8 << 10) + 1024)
    events, error = load()
    assert error is None
    assert events == ["wait", "ready", "pin start"]


@pytest.mark.parametrize(
    ("platform", "config", "gb"),
    [
        ("linux", {"dtype": "bfloat16"}, 0),
        ("linux", {"dtype": "bfloat16", "te_quant": "int8", "te_prequant": {"repo": "r"}}, 0),
        ("linux", {"dtype": "bfloat16", "te_quant": "int8"}, 23.9),
        ("linux", {"dtype": "float32"}, 47.8),
        ("linux", {"dtype": "float32", "te_quant": "int8", "te_prequant": {"repo": "r"}}, 15.4),
        ("win32", {"dtype": "bfloat16", "te_quant": "int8", "te_prequant": {"repo": "r"}}, 13.1),
        ("win32", {"dtype": "bfloat16"}, 23.9),
    ],
)
def test_an_encoder_that_copies_its_weights_needs_room_for_them(monkeypatch, platform, config, gb):
    from core.inference import video_ltx25

    asked = []
    monkeypatch.delenv(SWITCH, raising = False)
    monkeypatch.setattr(video_ltx25.sys, "platform", platform)
    monkeypatch.setattr(
        diffusion_memory, "background_pins_fit", lambda _pipe, spare: asked.append(spare)
    )
    encoder = _Encoder([], resident = False)
    encoder.config = {"resident": False, **config}
    video_ltx25.wait_encoder_while_pinning(encoder, object())
    assert encoder.events == ["wait", "ready"]
    assert asked == [2048 + int(gb * 1e9 / (1 << 20))]


class _Copies:
    """Stands for the page-locked copies."""


def _threaded_load(
    monkeypatch,
    on_wait,
    after = None,
    copies = None,
):
    """The load as the server runs it: ``begin_load`` and its thread. Returns the backend, the events and the copies."""
    _stub_apply_memory_plan(monkeypatch, video_mod, policy = "group")
    # The pin asks torch.compiler, which the stand-in torch lacks.
    monkeypatch.setenv("UNSLOTH_DIFFUSION_SDPA_PIN", "0")
    monkeypatch.setattr(diffusion_memory, "_pin_budget_mib", lambda: 64 << 10)
    monkeypatch.delenv(SWITCH, raising = False)
    placed = video_mod.apply_memory_plan
    events, copies = [], [] if copies is None else copies

    def apply(pipe, *args, **kwargs):
        pinner = _Pinner(events)
        pinner.copies = _Copies()
        copies.append(weakref.ref(pinner.copies))
        setattr(pipe, PENDING, [pinner])
        return placed(pipe, *args, **kwargs)

    encoder = _Encoder(events, resident = False)

    def wait_ready(cancel = None):
        events.append("wait")
        return on_wait(cancel)

    encoder.wait_ready = wait_ready
    monkeypatch.setattr(video_mod, "apply_memory_plan", apply)
    monkeypatch.setattr("core.inference.video_ltx25.start_text_encoder", encoder.start)
    if after is not None:
        monkeypatch.setattr("core.inference.video_t5_trim.install", after)
    backend = VideoBackend()
    thread = threading.Thread(
        target = backend._run_load,
        kwargs = dict(
            repo_id = "Lightricks/LTX-2.5-Diffusers",
            model_kind = "pipeline",
            _load_token = backend._load_token,
            _cancel_event = backend._cancel_event,
        ),
    )
    thread.start()
    return backend, thread, events, copies


def _freed(copies, seconds = 5.0):
    # The thread's own cleanup must be enough: no gc.collect() here.
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if copies and copies[0]() is None:
            return True
        time.sleep(0.05)
    return False


def test_stop_during_the_wait_stops_the_pins_and_returns_their_memory(fake_runtime, monkeypatch):  # noqa: F811
    waiting = threading.Event()

    def on_wait(cancel):
        waiting.set()
        assert cancel.wait(30)
        raise RuntimeError("cancelled")

    backend, thread, events, copies = _threaded_load(monkeypatch, on_wait)
    assert waiting.wait(60), backend._loading
    began = time.monotonic()
    backend.unload()
    assert "pin stop" in events  # before unload answers, so the next load plans without them
    thread.join(30)
    assert not thread.is_alive() and time.monotonic() - began < 10
    assert events.count("pin start") == 1
    assert _freed(copies)


def test_a_step_that_fails_after_the_wait_stops_the_pins(fake_runtime, monkeypatch):  # noqa: F811
    def broken(*_args, **_kwargs):
        raise RuntimeError("a later step failed")

    backend, thread, events, copies = _threaded_load(monkeypatch, lambda cancel: {}, after = broken)
    thread.join(60)
    assert events == ["pin start", "wait", "pin stop"]
    assert backend._state is None
    assert _freed(copies)


def test_a_failed_worker_returns_the_cached_pinned_blocks(fake_runtime, monkeypatch):  # noqa: F811
    alive_at_release: list = []

    def died(_cancel):
        raise RuntimeError("the worker died")

    # The cache only holds blocks whose tensors are gone, so the release must come after them.
    monkeypatch.setattr(
        video_mod,
        "release_pinned_host_memory",
        lambda: alive_at_release.append([ref() is not None for ref in copies]),
    )
    copies: list = []
    backend, thread, events, started = _threaded_load(monkeypatch, died, copies = copies)
    thread.join(60)
    assert events == ["pin start", "wait", "pin stop"]
    assert backend._state is None
    assert started and alive_at_release == [[False]]


def test_a_second_load_pins_its_own_weights_once(load):
    assert load()[0] == ["pin start", "wait", "ready"]
    assert load()[0] == ["pin start", "wait", "ready"]
