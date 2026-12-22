# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Opening the Images or Video page imports the media stack ahead of the first load; Chat and Settings never do."""

from __future__ import annotations

import asyncio
import threading

import pytest

from utils import host_memory, torch_warmup


@pytest.fixture
def warm(monkeypatch):
    for name in (
        torch_warmup.MEDIA_PAGE_WARM_ENV_VAR,
        torch_warmup.DISABLE_ENV_VAR,
        torch_warmup.DIFFUSERS_PREWARM_DISABLE_ENV_VAR,
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(torch_warmup, "_diffusers_prewarmed", False)
    monkeypatch.setattr(torch_warmup, "_media_import_claimed", False)
    monkeypatch.setattr(torch_warmup, "_media_page_warm_thread", None)
    monkeypatch.setattr(torch_warmup, "_a_local_model_would_load_through_diffusers", lambda: True)
    monkeypatch.setattr(torch_warmup, "join_background_warm", lambda timeout = None: True)
    monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: 32768)
    calls = []

    def gate(reason, log = None):
        calls.append("dynamo")
        return True

    def prewarm(*, warm_quantization = True):
        calls.append(("diffusers", warm_quantization, threading.current_thread().name))
        return True

    monkeypatch.setattr(torch_warmup, "gate_torch_stack_import", gate)
    monkeypatch.setattr(torch_warmup, "prewarm_diffusers_if_image_models_exist", prewarm)
    return calls


def _join():
    thread = torch_warmup._media_page_warm_thread
    if thread is not None:
        thread.join(30)
        assert not thread.is_alive()


def _open(module, name, **kwargs):
    asyncio.run(getattr(module, name)(current_subject = "unsloth", **kwargs))
    _join()


@pytest.fixture(params = ["image", "video"])
def page(request, monkeypatch):
    if request.param == "image":
        from core.inference import image_gallery
        from routes import inference as routes

        monkeypatch.setattr(image_gallery, "list_images", lambda *a, **k: [])
        return routes, "list_gallery_images"
    from core.inference import video_gallery
    from routes import video as routes

    monkeypatch.setattr(video_gallery, "list_videos", lambda *a, **k: [])
    return routes, "list_gallery_videos"


def test_opening_a_media_page_imports_the_stack_off_the_request(warm, page):
    _open(*page)
    # torch._dynamo first, as in a load; no quantization probe, which allocates on the card.
    assert warm == ["dynamo", ("diffusers", False, "media-page-warm")]


@pytest.mark.parametrize("query", [{"archived": True}, {"offset": 50}])
def test_archived_rows_and_later_pages_do_not(warm, page, query):
    _open(*page, **query)
    assert warm == []


@pytest.mark.parametrize(
    "name, value",
    [
        (torch_warmup.MEDIA_PAGE_WARM_ENV_VAR, "0"),
        (torch_warmup.DISABLE_ENV_VAR, "1"),
        (torch_warmup.DIFFUSERS_PREWARM_DISABLE_ENV_VAR, "1"),
    ],
)
def test_switches_leave_the_import_to_the_load(warm, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    assert torch_warmup.warm_media_imports_on_page_open() is False
    assert warm == []


@pytest.mark.parametrize("state", ["_diffusers_prewarmed", "_media_import_claimed"])
def test_nothing_starts_once_the_stack_is_imported_or_a_load_owns_it(warm, monkeypatch, state):
    monkeypatch.setattr(torch_warmup, state, True)
    assert torch_warmup.warm_media_imports_on_page_open() is False
    assert warm == []


def test_low_memory_and_no_local_model_skip(warm, monkeypatch):
    monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: 2048)
    assert torch_warmup.warm_media_imports_on_page_open() is True
    _join()
    monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: None)
    monkeypatch.setattr(torch_warmup, "_a_local_model_would_load_through_diffusers", lambda: False)
    assert torch_warmup.warm_media_imports_on_page_open() is True
    _join()
    assert warm == []


def test_a_second_page_open_joins_no_second_import(warm, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(torch_warmup, "join_background_warm", lambda timeout = None: release.wait(30))
    assert torch_warmup.warm_media_imports_on_page_open() is True
    assert torch_warmup.warm_media_imports_on_page_open() is False
    release.set()
    _join()
    assert warm.count("dynamo") == 1


def test_a_failing_import_is_left_to_the_load(warm, monkeypatch):
    def broken(reason, log = None):
        raise RuntimeError("no torch")

    monkeypatch.setattr(torch_warmup, "gate_torch_stack_import", broken)
    assert torch_warmup.warm_media_imports_on_page_open() is True
    _join()
    assert warm == []
