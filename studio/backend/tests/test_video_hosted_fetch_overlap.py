# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A cold video load downloads its hosted encoder file and its hosted denoiser file side by side, not one after the
other (MiniMax-H3: 27.1 GB conditioner + 20.3 GB int8 DiT; LTX-2.5: Gemma int8 + hosted DiT)."""

from __future__ import annotations

import threading

import pytest

from core.inference import diffusion_download_pool
from core.inference import video as video_mod
from core.inference.diffusion_prequant import PrequantSource
from core.inference.video import VideoBackend

H3_BASE = "MiniMaxAI/MiniMax-H3"
DIT = PrequantSource(
    kind = "repo", location = "unsloth/MiniMax-H3-FP8", filename = "transformer_int8.safetensors"
)
OVERLAP_ENV = "UNSLOTH_VIDEO_HOSTED_FETCH_OVERLAP"
# How long one fake download waits for the other to start before calling the run serial.
MEET_S = 2.0
REAL_DOWNLOAD_WORKERS = diffusion_download_pool.download_workers
# Covers the cold load setup before the fake downloads start, not just their meeting.
START_S = 30.0


def _h3_backend(monkeypatch, events: list, *, barrier: threading.Barrier) -> tuple:
    # The base pull asserted here is the released one, whatever this machine has cached.
    monkeypatch.setenv("UNSLOTH_H3_HOSTED_VAE", "0")
    backend = VideoBackend()
    backend._load_token = 7
    backend._loading = video_mod._VideoLoadingState(repo_id = H3_BASE, base_repo = H3_BASE)
    seen: dict = {}
    lock = threading.Lock()

    def note(what: str) -> None:
        with lock:
            events.append(what)

    def meet() -> bool:
        try:
            barrier.wait(timeout = MEET_S)
            return True
        except threading.BrokenBarrierError:
            return False

    monkeypatch.setattr(backend, "_estimate_download_bytes", lambda *a, **k: 1)
    monkeypatch.setattr(backend, "_h3_te_base_index_source", lambda *a, **k: H3_BASE)
    monkeypatch.setattr(backend, "_denoiser_prequant_verified", lambda *a, **k: True)
    # On the class: _denoiser_prequant_repo_ids reads it there, else the test probes the real Hub.
    monkeypatch.setattr(
        VideoBackend, "_denoiser_prequant_source_list", staticmethod(lambda *a, **k: [DIT])
    )
    monkeypatch.setattr(backend, "_h3_te_quant_scheme_verified", lambda *a, **k: "int8")
    monkeypatch.setattr(backend, "_fetch_te_prequant", lambda *a, **k: ())
    # The RAM gate of the test host must not decide the case.
    monkeypatch.setattr(diffusion_download_pool, "download_workers", lambda n: min(2, n))

    def fetch_h3_te(
        scheme,
        _token,
        *,
        cancel_event = None,
        **_kw,
    ):
        note("te_start")
        seen["te_met"] = meet()
        seen["te_event"] = cancel_event
        note("te_end")
        return ("text_encoder",)

    def fetch_dit(
        sources,
        _token,
        *,
        cancel_event = None,
        **_kw,
    ):
        note("dit_start")
        seen["dit_sources"] = list(sources)
        seen["dit_met"] = meet()
        note("dit_end")

    def predownload_base(*_a, **kw):
        seen["base_skip_te"] = tuple(kw.get("skip_te_components") or ())
        seen["base_after"] = list(events)
        return None

    def load_pipeline(**kw):
        seen["te_skipped_kw"] = kw.get("_te_prequant_skipped")

    monkeypatch.setattr(backend, "_fetch_h3_te_quant", fetch_h3_te)
    monkeypatch.setattr(backend, "_fetch_denoiser_prequant", fetch_dit)
    monkeypatch.setattr(backend, "_predownload_base", predownload_base)
    monkeypatch.setattr(backend, "load_pipeline", load_pipeline)
    return backend, seen


def _load(backend) -> None:
    backend._run_load(
        repo_id = H3_BASE,
        model_kind = "pipeline",
        text_encoder_quant = "int8",
        transformer_quant = "int8",
        _load_token = 7,
    )


def test_h3_encoder_and_denoiser_files_download_side_by_side(monkeypatch):
    monkeypatch.delenv(OVERLAP_ENV, raising = False)
    monkeypatch.delenv(diffusion_download_pool.WORKERS_ENV, raising = False)
    events: list = []
    backend, seen = _h3_backend(monkeypatch, events, barrier = threading.Barrier(2))
    _load(backend)
    assert seen.get("dit_sources") == [DIT]
    # Each download started while the other was still running.
    assert seen.get("te_met") is True and seen.get("dit_met") is True, events
    # Neither ran on the load thread's own event: the pool hands each one its stop event.
    assert seen["te_event"] is not backend._cancel_event
    # The base pull still waits for both, and still skips the dense encoder the hosted file replaces.
    assert sorted(seen["base_after"]) == sorted(["te_start", "te_end", "dit_start", "dit_end"])
    assert seen["base_skip_te"] == ("text_encoder",)
    assert seen["te_skipped_kw"] == ()


@pytest.mark.parametrize(
    "env",
    [
        (OVERLAP_ENV, "0"),
        (diffusion_download_pool.WORKERS_ENV, "1"),
    ],
)
def test_kill_switches_keep_the_encoder_then_denoiser_order(monkeypatch, env):
    monkeypatch.delenv(OVERLAP_ENV, raising = False)
    monkeypatch.setenv(*env)
    events: list = []
    # A barrier of one never waits: the order alone is under test.
    backend, seen = _h3_backend(monkeypatch, events, barrier = threading.Barrier(1))
    if env[0] == diffusion_download_pool.WORKERS_ENV:
        # The real pool gate reads its worker env: one download at a time.
        monkeypatch.setattr(diffusion_download_pool, "download_workers", REAL_DOWNLOAD_WORKERS)
    _load(backend)
    assert events == ["te_start", "te_end", "dit_start", "dit_end"]
    assert seen["te_event"] is backend._cancel_event
    assert seen["base_skip_te"] == ("text_encoder",)


def _gate(**overrides) -> int:
    kwargs = dict(
        skip_transformer_weights = True,
        denoiser_sources = [DIT],
        te_sources = {},
        h3_te_scheme = "int8",
        local_files_only = False,
    )
    kwargs.update(overrides)
    kind = kwargs.pop("kind", "pipeline")
    return video_mod._hosted_fetch_overlap_workers(kind, **kwargs)


def test_overlap_gate(monkeypatch):
    assert OVERLAP_ENV == video_mod.HOSTED_FETCH_OVERLAP_ENV
    monkeypatch.delenv(OVERLAP_ENV, raising = False)
    monkeypatch.setattr(diffusion_download_pool, "download_workers", lambda n: min(3, n))
    assert _gate() == 2
    # Nothing to overlap: no hosted denoiser, no hosted encoder, or a cache-only load.
    assert _gate(skip_transformer_weights = False) == 1
    assert _gate(denoiser_sources = []) == 1
    assert (
        _gate(denoiser_sources = [PrequantSource(kind = "local", location = "/x", filename = "t.pt")]) == 1
    )
    assert _gate(h3_te_scheme = None) == 1
    assert _gate(local_files_only = True) == 1
    # LTX-2.3 single files keep their own ordered fetch.
    assert _gate(kind = "single_file") == 1

    class _Te:
        kind, filename = "repo", "text_encoder_int8.safetensors"

    assert _gate(h3_te_scheme = None, te_sources = {"text_encoder": _Te()}) == 2
    # The pool's RAM gate says one download at a time.
    monkeypatch.setattr(diffusion_download_pool, "download_workers", lambda n: 1)
    assert _gate() == 1

    def boom(n):
        raise RuntimeError("no RAM reading")

    monkeypatch.setattr(diffusion_download_pool, "download_workers", boom)
    assert _gate() == 1


def _stall_until(event: threading.Event, started: threading.Barrier) -> None:
    started.wait(timeout = START_S)
    assert event.wait(timeout = 10), "the download was never stopped"


def test_load_cancel_stops_both_overlapped_downloads(monkeypatch):
    monkeypatch.delenv(OVERLAP_ENV, raising = False)
    backend, seen = _h3_backend(monkeypatch, [], barrier = threading.Barrier(1))
    started = threading.Barrier(3)
    stopped: dict = {}

    def fetch_h3_te(
        _scheme,
        _token,
        *,
        cancel_event = None,
        **_kw,
    ):
        _stall_until(cancel_event, started)
        stopped["te"] = cancel_event
        raise RuntimeError(video_mod.VIDEO_CANCELLED_MSG)

    def fetch_dit(
        _sources,
        _token,
        *,
        cancel_event = None,
        **_kw,
    ):
        _stall_until(cancel_event, started)
        stopped["dit"] = cancel_event

    monkeypatch.setattr(backend, "_fetch_h3_te_quant", fetch_h3_te)
    monkeypatch.setattr(backend, "_fetch_denoiser_prequant", fetch_dit)
    cancel = backend._cancel_event

    def cancel_once_both_run():
        started.wait(timeout = START_S)
        cancel.set()

    threading.Thread(target = cancel_once_both_run, daemon = True).start()
    _load(backend)
    assert stopped["te"] is stopped["dit"] and stopped["te"] is not cancel
    assert "base_after" not in seen
    assert backend._loading.error == video_mod.VIDEO_CANCELLED_MSG


def test_first_error_stops_the_sibling_download_and_is_surfaced(monkeypatch):
    monkeypatch.delenv(OVERLAP_ENV, raising = False)
    backend, seen = _h3_backend(monkeypatch, [], barrier = threading.Barrier(1))
    started = threading.Barrier(2)
    stopped: dict = {}

    def fetch_h3_te(
        _scheme,
        _token,
        *,
        cancel_event = None,
        **_kw,
    ):
        _stall_until(cancel_event, started)
        stopped["te"] = True
        raise RuntimeError(video_mod.VIDEO_CANCELLED_MSG)

    def fetch_dit(
        _sources,
        _token,
        *,
        cancel_event = None,
        **_kw,
    ):
        started.wait(timeout = START_S)
        raise OSError("denoiser download failed")

    monkeypatch.setattr(backend, "_fetch_h3_te_quant", fetch_h3_te)
    monkeypatch.setattr(backend, "_fetch_denoiser_prequant", fetch_dit)
    _load(backend)
    assert stopped.get("te") is True
    assert "base_after" not in seen
    assert backend._loading.error == "denoiser download failed"
