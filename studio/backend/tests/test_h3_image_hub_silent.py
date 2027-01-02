# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image: a Hub that does not answer must not turn the INT8 files into the 130 GB of 16-bit ones.

Real from ``begin_load`` to the loaded tiny pipeline; replaced: the Hub and the INT8 readers."""

from __future__ import annotations

import time
from types import SimpleNamespace

import httpx
import huggingface_hub
import pytest

pytest.importorskip("torch")
pytest.importorskip("diffusers")

from core.inference import diffusion as dmod, hub_reachability  # noqa: E402
from core.inference import diffusion_minimax_h3_image as h3i  # noqa: E402
from test_h3_image_hosted_fetch_overlap import (  # noqa: E402, F401
    BASE,
    HOSTED,
    HOSTED_INT8,
    TE_INT8_FILE,
    TE_INT8_REPO,
    TE_MIRROR,
    VAE_WEIGHTS,
    _install_fake_hub,
    tiny_assets,
)

REAL = hub_reachability.model_info, h3i.hosted_prequant_available


def _error(status):
    request = httpx.Request("GET", "https://huggingface.co/x")
    if not isinstance(status, int):
        return status("no answer", request = request)
    response = httpx.Response(status, request = request)
    if status == 403:
        from huggingface_hub.errors import GatedRepoError
        return GatedRepoError("403", response = response)
    return httpx.HTTPStatusError(str(status), request = request, response = response)


@pytest.fixture
def hub(monkeypatch, tmp_path, tiny_assets):  # noqa: F811
    """``fails``: what was asked for -> (status, how often)"""
    from huggingface_hub import constants

    state = SimpleNamespace(fails = {}, asked = [], fetched = [], published = True)

    def ask(key):
        state.asked.append(key)
        status, times = state.fails.get(key, state.fails.get("all", (0, 0)))
        if times:
            state.fails[key if key in state.fails else "all"] = (status, times - 1)
            raise _error(status)

    def on_download(repo, name, _cancel, _via):
        ask(name)
        state.fetched.append(name)

    monkeypatch.setenv("UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS", "1")
    monkeypatch.setenv(h3i.HOST_BUDGET_ENV, "64")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr("utils.hf_cache_settings.active_hf_hub_cache", lambda: str(tmp_path))
    _install_fake_hub(monkeypatch, tiny_assets, tmp_path, on_download = on_download)
    listing = hub_reachability.model_info

    def info(api, repo, **_kw):
        ask(repo)
        return listing(api, repo)

    def exists(repo, name, **_kw):
        ask(f"{name}?")
        return state.published

    monkeypatch.setattr(hub_reachability, "model_info", REAL[0])
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", info)
    monkeypatch.setattr(h3i, "hosted_prequant_available", REAL[1])
    monkeypatch.setattr(huggingface_hub, "file_exists", exists)
    monkeypatch.setattr(hub_reachability, "PAUSES_SECONDS", (0.0,) * 5, raising = False)
    monkeypatch.setattr(
        dmod.DiffusionBackend, "_h3_image_planned_dit_scheme", lambda self, *a, **k: "int8"
    )
    h3i._hub_file_exists.cache_clear()
    hub_reachability.note_hub_success()
    state.put = lambda repo, *names: [
        huggingface_hub.snapshot_download(repo, allow_patterns = [name]) for name in names
    ]
    yield state
    h3i._hub_file_exists.cache_clear()
    hub_reachability.note_hub_success()


def _begin():
    backend = dmod.DiffusionBackend()
    backend.begin_load(BASE)
    return backend


def _load():
    """(whether it loaded, the error the page shows)"""
    backend = _begin()
    end = time.monotonic() + 120
    while (seen := backend.load_progress())["phase"] not in ("ready", "error"):
        assert time.monotonic() < end
        time.sleep(0.02)
    loaded = backend._state is not None
    backend.unload()
    return loaded, seen.get("error")


def _dense(hub):
    return [
        name
        for name in hub.fetched
        if name.startswith(("transformer/", "text_encoder/")) and name.endswith(".safetensors")
    ]


QUESTIONS = [BASE, HOSTED, f"{HOSTED_INT8}?", HOSTED_INT8, TE_INT8_FILE, VAE_WEIGHTS]


@pytest.mark.parametrize("fault", [503, httpx.RemoteProtocolError])
@pytest.mark.parametrize("question", ["all", *QUESTIONS])
def test_a_late_answer_still_loads_int8(hub, question, fault):
    hub.fails[question] = (fault, 4)
    assert _load() == (True, None)
    assert {HOSTED_INT8, TE_INT8_FILE} <= set(hub.fetched) and not _dense(hub)


@pytest.mark.parametrize("question", ["all", *QUESTIONS])
def test_without_an_answer_the_load_says_so(hub, question):
    hub.fails[question] = (503, 10_000)
    loaded, error = _load()
    assert not loaded and "Hugging Face does not answer now" in error and not _dense(hub)


def test_a_missing_answer_is_not_remembered(hub):
    hub.fails[f"{HOSTED_INT8}?"] = (503, 10_000)
    assert not _load()[0]
    hub.fails.clear()
    assert _load() == (True, None) and not _dense(hub)


@pytest.mark.parametrize("status", [None, 403])
def test_a_file_that_is_refused_keeps_the_16_bit_way(hub, monkeypatch, status):
    monkeypatch.setattr(hub_reachability, "PAUSES_SECONDS", (600.0,) * 5, raising = False)
    hub.published = False
    if status:
        hub.fails[f"{HOSTED_INT8}?"] = (status, 10_000)
    assert _load() == (True, None)
    assert hub.asked.count(f"{HOSTED_INT8}?") == 1 and _dense(hub)


@pytest.mark.parametrize("here", ["int8", "16 bit"])
@pytest.mark.parametrize("fault", [503, httpx.ReadTimeout, httpx.ConnectError])
def test_with_the_files_here_a_load_never_waits(hub, monkeypatch, here, fault):
    monkeypatch.setattr(hub_reachability, "PAUSES_SECONDS", (600.0,) * 5, raising = False)
    hub.put(BASE, *h3i.H3_IMAGE_BASE_PATTERNS)
    hub.put(TE_MIRROR, "text_encoder/*")
    if here == "int8":
        hub.put(HOSTED, "*")
        hub.put(TE_INT8_REPO, "*")
    else:
        hub.put(BASE, *h3i.H3_IMAGE_DENSE_DIT_PATTERNS)
        monkeypatch.setattr(
            "core.inference.files_not_here.full_encoders_here", lambda repos: True, raising = False
        )
    hub.fetched.clear()
    hub.fails["all"] = (fault, 10_000)
    loaded, error = _load()
    assert "does not answer now" not in (error or "") and hub.fetched == []
    assert loaded or here == "16 bit"


def test_the_page_shows_the_wait_and_cancel_ends_it(hub, monkeypatch):
    monkeypatch.setattr(hub_reachability, "PAUSES_SECONDS", (60.0,) * 5)
    hub.fails[f"{HOSTED_INT8}?"] = (503, 10_000)
    backend = _begin()
    cancel = backend._cancel_event
    end = time.monotonic() + 60
    while not backend.load_progress().get("waiting_for_hub"):
        assert time.monotonic() < end
        time.sleep(0.02)
    backend.unload()
    while hub_reachability.waiting_for_answer(cancel):
        assert time.monotonic() < end
        time.sleep(0.02)
    assert backend._state is None and not _dense(hub)
