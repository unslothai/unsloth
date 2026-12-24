# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A stopped or failed video load lets go of the half-loaded pipeline at once, not at some later garbage collection."""

import gc
import sys
import threading
import time
import weakref
from pathlib import Path

import pytest

import core.inference.video as video_mod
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


class _Weights:
    """Stands for the weights of the pipeline."""


class _Encoder:
    config = {"resident": False, "device": "cpu"}

    def __init__(self, on_wait):
        self.on_wait = on_wait

    def wait_ready(self, cancel = None):
        return self.on_wait(cancel)

    def close(self):
        pass


def _swallowed_error():
    """What a hosted file that does not exist leaves behind (huggingface_hub's 404): an error that refers to itself, whose
    frames lead up to the load. Only a garbage collection frees it."""
    try:
        raise OSError("404: no such file")
    except OSError as exc:
        exc.response = exc


@pytest.fixture
def load(fake_runtime, monkeypatch):  # noqa: F811
    """Start an LTX-2.5 load that stops or fails while it waits for the encoder. No automatic collection meanwhile."""
    _stub_apply_memory_plan(monkeypatch, video_mod, policy = "group")
    # The pin asks torch.compiler, which the stand-in torch lacks.
    monkeypatch.setenv("UNSLOTH_DIFFUSION_SDPA_PIN", "0")
    placed = video_mod.apply_memory_plan
    weights, cleared = [], []

    def apply(pipe, *args, **kwargs):
        pipe.weights = _Weights()
        weights.append(weakref.ref(pipe.weights))
        _swallowed_error()
        return placed(pipe, *args, **kwargs)

    def clear():
        gc.collect()  # as the real one does first
        cleared.append(weights[0]() is None)

    def run(on_wait):
        monkeypatch.setattr(video_mod, "apply_memory_plan", apply)
        monkeypatch.setattr(video_mod, "clear_gpu_cache", clear)
        monkeypatch.setattr(
            "core.inference.video_ltx25.start_text_encoder", lambda **_kw: _Encoder(on_wait)
        )
        backend = VideoBackend()
        backend._loading = video_mod._VideoLoadingState(
            repo_id = "Lightricks/LTX-2.5-Diffusers", base_repo = None
        )
        thread = threading.Thread(
            target = backend._run_load,
            kwargs = dict(
                repo_id = "Lightricks/LTX-2.5-Diffusers",
                model_kind = "pipeline",
                _load_token = backend._load_token,
                _cancel_event = backend._cancel_event,
            ),
        )
        gc.collect()
        gc.disable()
        thread.start()
        return backend, thread

    yield run, weights, cleared
    gc.enable()


def _freed(weights, seconds = 5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if weights[0]() is None:
            return True
        time.sleep(0.05)
    return False


def test_stop_during_a_load_frees_the_pipeline(load):
    run, weights, cleared = load
    waiting = threading.Event()

    def on_wait(cancel):
        waiting.set()
        assert cancel.wait(30)
        raise RuntimeError("cancelled")

    backend, thread = run(on_wait)
    assert waiting.wait(120)
    backend.unload()
    thread.join(60)
    assert not thread.is_alive()
    assert _freed(weights)
    assert cleared[-1] is True, "the card's cache is emptied after the weights are gone, not before"


def test_a_failed_load_frees_the_pipeline_and_still_says_why(load):
    run, weights, cleared = load

    def on_wait(_cancel):
        raise RuntimeError("the encoder did not load")

    backend, thread = run(on_wait)
    thread.join(120)
    assert not thread.is_alive()
    assert "the encoder did not load" in backend._loading.error
    assert _freed(weights)
    assert cleared[-1] is True
