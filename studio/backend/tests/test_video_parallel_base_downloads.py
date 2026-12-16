# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A video load's scoped base pull (VideoBackend._predownload_base) fetches a few files at a time, as the image load
does (diffusion_download_pool): same files, same snapshot root, cancel and error handling unchanged;
UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS=1 is the old one-by-one loop."""

from __future__ import annotations

import threading
import time
import types

import pytest

from core.inference import video as video_mod
from core.inference.video_families import VIDEO_CANCELLED_MSG

_NAMES = (
    "model_index.json",
    "scheduler/scheduler_config.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors",
)


def _sib(name, size):
    return types.SimpleNamespace(rfilename = name, size = size, lfs = None, blob_id = None)


class _Api:
    def __init__(self, token = None):
        pass

    def model_info(
        self,
        repo,
        files_metadata = True,
        **_kw,
    ):
        return types.SimpleNamespace(
            sha = "0" * 40, siblings = [_sib(n, i + 1) for i, n in enumerate(_NAMES)]
        )


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """Fake Hub: every download writes its file under one snapshot dir and records the peak in-flight count."""
    import huggingface_hub
    import huggingface_hub.constants as hub_constants

    monkeypatch.setattr("utils.hf_cache_settings.active_hf_hub_cache", lambda: str(tmp_path))
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(tmp_path / "other"))
    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)
    state = {"inflight": 0, "peak": 0, "names": [], "fail": None, "events": []}
    lock = threading.Lock()
    snap = tmp_path / "snap"

    def _download(
        repo,
        name,
        token,
        revision = None,
        cancel_event = None,
        **_kw,
    ):
        with lock:
            state["inflight"] += 1
            state["peak"] = max(state["peak"], state["inflight"])
            state["names"].append(name)
            state["events"].append(cancel_event)
        try:
            time.sleep(0.05)
            if state["fail"] == name:
                raise OSError(f"network error on {name}")
            path = snap / name
            path.parent.mkdir(parents = True, exist_ok = True)
            path.write_bytes(b"x")
            return str(path)
        finally:
            with lock:
                state["inflight"] -= 1

    monkeypatch.setattr("utils.hf_xet_fallback.hf_hub_download_with_xet_fallback", _download)
    state["snap"] = snap
    return state


def _pull(backend):
    return backend._predownload_base(
        "Lightricks/LTX-2", None, "pipeline", fetch_repo = "unsloth/LTX-2-FP8", revision = "c" * 40
    )


def test_base_files_download_a_few_at_a_time(hub, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS", "3")
    root = _pull(video_mod.VideoBackend())
    assert hub["peak"] >= 2, f"base files were fetched one by one (peak in flight {hub['peak']})"
    assert hub["peak"] <= 3
    assert root == str(hub["snap"])
    assert sorted(hub["names"]) == sorted(_NAMES)


def test_one_worker_keeps_the_serial_loop(hub, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS", "1")
    root = _pull(video_mod.VideoBackend())
    assert hub["peak"] == 1
    assert root == str(hub["snap"])
    assert hub["names"] == list(_NAMES)


def test_a_failed_file_still_falls_back_to_from_pretrained(hub, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS", "3")
    hub["fail"] = "vae/diffusion_pytorch_model.safetensors"
    assert _pull(video_mod.VideoBackend()) is None


def test_a_cancelled_load_still_raises_and_fetches_nothing(hub, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS", "3")
    backend = video_mod.VideoBackend()
    backend._cancel_event.set()
    with pytest.raises(RuntimeError, match = VIDEO_CANCELLED_MSG):
        _pull(backend)
    assert hub["names"] == []


def test_a_cancel_mid_pull_reaches_running_downloads(hub, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS", "2")
    backend = video_mod.VideoBackend()
    seen = threading.Event()
    real = video_mod.VideoBackend._predownload_base

    def _cancel_soon():
        seen.wait(2.0)
        backend._cancel_event.set()

    import utils.hf_xet_fallback as xet

    inner = xet.hf_hub_download_with_xet_fallback

    def _slow(
        repo,
        name,
        token,
        cancel_event = None,
        **kw,
    ):
        seen.set()
        # A real download aborts when its event is set; wait for it like one.
        if cancel_event is not None and cancel_event.wait(2.0):
            raise RuntimeError("download stopped")
        return inner(repo, name, token, cancel_event = cancel_event, **kw)

    monkeypatch.setattr(xet, "hf_hub_download_with_xet_fallback", _slow)
    threading.Thread(target = _cancel_soon, daemon = True).start()
    start = time.monotonic()
    with pytest.raises(RuntimeError, match = VIDEO_CANCELLED_MSG):
        real(backend, "Lightricks/LTX-2", None, "pipeline", fetch_repo = "unsloth/LTX-2-FP8")
    assert time.monotonic() - start < 2.0
