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
    monkeypatch.setattr(torch_warmup, "_media_page_rest_thread", None)
    monkeypatch.setattr(torch_warmup, "_media_load_started", False)
    monkeypatch.setattr(torch_warmup, "_media_stack_installed", lambda: True)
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
    monkeypatch.setattr(torch_warmup, "_warm_first_load_imports", lambda: None)
    return calls


def _join():
    for name in ("_media_page_warm_thread", "_media_page_rest_thread"):
        thread = getattr(torch_warmup, name)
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


@pytest.mark.parametrize(
    "state", ["_diffusers_prewarmed", "_media_import_claimed", "_media_load_started"]
)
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


def test_the_local_models_of_the_account_that_opened_the_page_decide(warm, monkeypatch):
    import contextvars

    account = contextvars.ContextVar("account", default = "owner")
    monkeypatch.setattr(
        torch_warmup,
        "_a_local_model_would_load_through_diffusers",
        lambda: account.get() == "guest",
    )
    assert torch_warmup.warm_media_imports_on_page_open() is True
    _join()
    assert warm == []
    contextvars.copy_context().run(
        lambda: (account.set("guest"), torch_warmup.warm_media_imports_on_page_open())
    )
    _join()
    assert warm.count("dynamo") == 1


def test_an_install_without_torch_or_diffusers_imports_nothing(warm, monkeypatch):
    monkeypatch.setattr(torch_warmup, "_media_stack_installed", lambda: False)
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


def test_a_load_waits_for_the_import_in_flight_and_stops_later_ones(warm, monkeypatch):
    importing, release = threading.Event(), threading.Event()

    def prewarm(*, warm_quantization = True):
        importing.set()
        release.wait(30)
        warm.append("imported")

    monkeypatch.setattr(torch_warmup, "prewarm_diffusers_if_image_models_exist", prewarm)
    assert torch_warmup.warm_media_imports_on_page_open() is True
    assert importing.wait(30)

    def load():
        torch_warmup.hand_media_imports_to_load("image load")
        warm.append("load")

    thread = threading.Thread(target = load)
    thread.start()
    thread.join(0.3)
    assert thread.is_alive() and "load" not in warm
    release.set()
    thread.join(30)
    assert warm == ["dynamo", "imported", "load"]
    assert torch_warmup.warm_media_imports_on_page_open() is False


def test_a_load_that_arrives_first_does_the_import_itself(warm, monkeypatch):
    def gate(reason, log = None):
        with torch_warmup._media_page_warm_lock:
            torch_warmup._media_load_started = True
        return True

    monkeypatch.setattr(torch_warmup, "gate_torch_stack_import", gate)
    assert torch_warmup.warm_media_imports_on_page_open() is True
    _join()
    assert warm == []


@pytest.mark.parametrize(
    "module, cls",
    [
        ("diffusion", "DiffusionBackend"),
        ("video", "VideoBackend"),
        ("mlx_diffusion_backend", "MlxDiffusionBackend"),
    ],
)
def test_every_in_process_load_hands_over_first(module, cls):
    import ast
    from pathlib import Path

    tree = ast.parse(
        (Path(__file__).parent.parent / "core/inference" / f"{module}.py").read_text("utf-8")
    )
    backend = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    load = next(n for n in backend.body if isinstance(n, ast.FunctionDef) and n.name == "_run_load")
    calls = [
        (n.lineno, getattr(n.func, "id", ""))
        for n in ast.walk(load)
        if isinstance(n, ast.Call)
        and getattr(n.func, "id", "") in ("hand_media_imports_to_load", "gate_torch_stack_import")
    ]
    assert min(calls)[1] == "hand_media_imports_to_load"


@pytest.fixture
def steps(warm, monkeypatch):
    """The real second half of the page's warm-up over three counted steps, on a host with a card."""
    import torch
    from core.inference import diffusion_bg_compile as bg

    ran: list = []
    monkeypatch.undo()  # back to the real functions, then the same clean state as ``warm``
    monkeypatch.setattr(torch_warmup, "_media_import_claimed", False)
    monkeypatch.setattr(torch_warmup, "_media_load_started", False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        bg, "_first_load_imports", lambda: [lambda n = n: ran.append(n) for n in range(3)]
    )
    return ran


def test_the_page_also_does_what_a_first_load_imports_later(warm, monkeypatch):
    monkeypatch.setattr(torch_warmup, "_warm_first_load_imports", lambda: warm.append("rest"))
    torch_warmup.warm_media_imports_on_page_open()
    _join()
    assert [c if isinstance(c, str) else c[0] for c in warm] == ["dynamo", "diffusers", "rest"]


def test_a_load_waits_for_the_second_step_and_the_first_one_does_not(warm, monkeypatch):
    running, release = threading.Event(), threading.Event()

    def rest():
        running.set()
        release.wait(30)
        warm.append("rest")

    monkeypatch.setattr(torch_warmup, "_warm_first_load_imports", rest)
    torch_warmup.warm_media_imports_on_page_open()
    assert running.wait(30)
    torch_warmup._media_page_warm_thread.join(30)
    assert not torch_warmup._media_page_warm_thread.is_alive() and "rest" not in warm

    def load():
        torch_warmup.hand_media_imports_to_load("image load")
        warm.append("load")

    thread = threading.Thread(target = load)
    thread.start()
    thread.join(0.3)
    assert thread.is_alive()
    release.set()
    thread.join(30)
    assert warm[-2:] == ["rest", "load"]


def test_the_rest_runs_and_stops_for_a_load(steps, monkeypatch):
    from core.inference import diffusion_bg_compile as bg

    torch_warmup._warm_first_load_imports()
    assert steps == [0, 1, 2]
    steps.clear()

    def load_arrives():
        steps.append("first")
        torch_warmup._media_load_started = True

    monkeypatch.setattr(bg, "_first_load_imports", lambda: [load_arrives, lambda: steps.append(1)])
    torch_warmup._warm_first_load_imports()
    assert steps == ["first"]
    monkeypatch.setattr(torch_warmup, "_media_load_started", False)
    monkeypatch.setattr(torch_warmup, "_media_import_claimed", True)
    torch_warmup._warm_first_load_imports()
    assert steps == ["first"]


def test_the_rest_needs_a_card_and_survives_a_failing_step(steps, monkeypatch):
    import torch
    from core.inference import diffusion_bg_compile as bg

    def broken():
        raise ImportError("no triton")

    monkeypatch.setattr(bg, "_first_load_imports", lambda: [broken, lambda: steps.append(1)])
    assert bg.warm_first_load_imports(lambda: False) == 1 and steps == [1]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert bg.warm_first_load_imports(lambda: False) == 0 and steps == [1]


def test_the_named_modules_and_functions_exist():
    pytest.importorskip("torch")
    from core.inference import diffusion_bg_compile as bg
    assert all(callable(step) for step in bg._first_load_imports())
