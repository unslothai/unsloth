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
    monkeypatch.setattr(torch_warmup, "_media_load_started", False)
    monkeypatch.setattr(torch_warmup, "_media_page_opened", False, raising = False)
    monkeypatch.setattr(torch_warmup, "_media_stack_installed", lambda: True)
    monkeypatch.setattr(torch_warmup, "_a_local_model_would_load_through_diffusers", lambda: True)
    monkeypatch.setattr(torch_warmup, "join_background_warm", lambda timeout = None: True)
    monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: 32768)
    calls = []

    def gate(reason, log = None):
        calls.append("dynamo")
        return True

    def prewarm(*, warm_quantization = True, load_waits = False):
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


def test_the_page_loads_the_radeon_libraries_after_the_imports(warm, page, monkeypatch):
    from core.inference import diffusion_rocm_miopen_db as miodb

    monkeypatch.setattr(miodb, "warm_ahead", lambda **_: warm.append("miopen"))
    _open(*page)
    assert warm == ["dynamo", ("diffusers", False, "media-page-warm"), "miopen"]


@pytest.mark.parametrize("kind", ["images", "video"])
def test_speed_off_by_hand_keeps_the_solver_tables_when_the_page_opens(
    warm, monkeypatch, tmp_path, kind
):
    from core.inference import diffusion_rocm_miopen_db as miodb
    from core.inference import page_read_ahead as pra

    weights = tmp_path / "w.safetensors"
    weights.write_bytes(b"w")
    monkeypatch.delenv(pra.ENV, raising = False)
    monkeypatch.setattr(pra, "enabled", lambda: True)
    monkeypatch.setattr(pra, "_record_path", lambda kind, account: tmp_path / f"{kind}.json")
    monkeypatch.setattr(pra, "_latest", None)
    monkeypatch.setattr(miodb, "warm_ahead", lambda **_: warm.append("miopen"))
    before = pra._mine.get()
    try:
        for mode, early in (("Off", False), (None, True), ("max", True)):
            pra.load_started(kind)
            pra.speed_chosen(mode)
            pra.note([weights])
            pra.loaded(kind)
            warm.clear()
            torch_warmup._media_page_warm_thread = None
            assert torch_warmup.warm_media_imports_on_page_open()
            _join()
            assert ("miopen" in warm) is early
    finally:
        pra._mine.set(before)


def test_a_load_that_took_over_does_its_own_radeon_warm_up(warm, monkeypatch):
    from core.inference import diffusion_rocm_miopen_db as miodb

    monkeypatch.setattr(miodb, "warm_ahead", lambda **_: warm.append("miopen"))

    def prewarm(*, warm_quantization = True, load_waits = False):
        torch_warmup._media_load_started = True

    monkeypatch.setattr(torch_warmup, "prewarm_diffusers_if_image_models_exist", prewarm)
    assert torch_warmup.warm_media_imports_on_page_open()
    _join()
    assert warm == ["dynamo"]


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

    def prewarm(*, warm_quantization = True, load_waits = False):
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


def _plan(
    kind,
    monkeypatch,
    total,
    training = False,
    files = (),
):
    """The real download-plan route of a dense pick with the Hub, the card and the planner replaced."""
    from types import SimpleNamespace

    from core.inference import diffusion as dmod
    from core.inference import video as vmod
    from core.inference.diffusion_families import detect_family
    from core.inference.video_families import detect_video_family
    from models.inference import DiffusionLoadRequest, VideoLoadRequest
    from routes import inference as image_routes
    from routes import video as video_routes

    image = kind == "image"
    repo = "Tongyi-MAI/Z-Image-Turbo" if image else "Lightricks/LTX-2.5"
    fam = detect_family(repo) if image else detect_video_family(repo)
    assert fam is not None
    entries = [{"repo_id": repo, "files": list(files), "bytes": total}] if files else []
    prepared = []
    plan = {
        "entries": entries,
        "total_bytes": total,
        "required_bytes": total,
        "checkpoint_bytes": 0,
    }
    backend = SimpleNamespace(
        validate_load_request = lambda *a, **k: fam,
        assert_precision_available = lambda *a, **k: None,
        download_plan = lambda *a, **k: dict(plan),
        _target_for_ordinal = lambda *a: None,
        prepare_beside_download = lambda fam, **k: prepared.append((fam.name, k["int8"])),
    )

    async def no_card(*a, **k):
        return None

    routes = image_routes if image else video_routes
    monkeypatch.setattr(routes, "_selected_gpu_ordinal", no_card)
    monkeypatch.setattr(routes, "_training_is_active", lambda: training)
    if image:
        from core.inference import diffusion_engine_router, diffusion_hub_evidence

        monkeypatch.setattr(dmod, "get_diffusion_backend", lambda: backend)
        monkeypatch.setattr(diffusion_hub_evidence, "prefetch_for_pick", lambda *a: None)
        monkeypatch.setattr(diffusion_engine_router, "predict_engine", lambda *a, **k: "diffusers")
        route = image_routes.diffusion_download_plan
        request = DiffusionLoadRequest(model_path = repo, model_kind = "pipeline")
    else:
        monkeypatch.setattr(vmod, "get_video_backend", lambda: backend)
        for name in (
            "assert_video_precision_available",
            "refuse_video_cpu_host_ram",
            "refuse_without_guardrail_access",
        ):
            monkeypatch.setattr(vmod, name, lambda *a, **k: None)
        route = video_routes.video_download_plan
        request = VideoLoadRequest(model_path = repo, model_kind = "pipeline")
    asyncio.run(route(request = request, current_subject = "unsloth"))
    _join()
    return prepared


@pytest.mark.parametrize("kind", ["image", "video"])
def test_a_pick_that_has_to_download_imports_beside_it(warm, monkeypatch, kind):
    """The page plans, downloads through the Hub download manager and only then loads."""
    monkeypatch.setattr(torch_warmup, "_a_local_model_would_load_through_diffusers", lambda: False)
    _plan(kind, monkeypatch, 8 << 30)
    assert warm == []  # no page was open: a plan alone (the Hub tab, the API) imports nothing
    torch_warmup.warm_media_imports_on_page_open()
    _join()
    assert warm == []  # no local model yet
    _plan(kind, monkeypatch, 10 << 20)
    _plan(kind, monkeypatch, 8 << 30, training = True)
    assert warm == []
    _plan(kind, monkeypatch, 8 << 30)
    assert warm == ["dynamo", ("diffusers", False, "media-page-warm")]


@pytest.mark.parametrize(
    "files, int8",
    [
        (["Z-Image-Turbo-INT8-ConvRot.safetensors"], True),
        (["Z-Image-Turbo-text_encoder-INT8-ConvRot.safetensors"], False),
        (["transformer/diffusion_pytorch_model.safetensors"], False),
    ],
)
def test_the_kernels_wait_for_a_pick_whose_denoiser_is_int8(warm, monkeypatch, files, int8):
    monkeypatch.setattr(torch_warmup, "_a_local_model_would_load_through_diffusers", lambda: False)
    torch_warmup.warm_media_imports_on_page_open()
    _join()
    assert _plan("image", monkeypatch, 8 << 30, files = files) == [("z-image", int8)]
