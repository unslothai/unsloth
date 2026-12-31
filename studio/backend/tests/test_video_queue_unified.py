# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import routes.video as video_routes
from auth.authentication import get_current_subject
from core.inference import video_queue
from routes.video import openai_router, router as video_router
from utils.account_context import AccountContext, bind_account, reset_account
from utils.api_errors import install_api_error_handlers

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_openai_videos_route import (  # noqa: E402,F401 -- fixtures are found by name
    _healthy_diffusers,
    _wait_terminal,
    backend,
    client,
)

_OTHER = AccountContext("b" * 32, "bob", "user")
PAGE = "/api/inference/video/generate"
QUEUE = "/api/inference/video/queue"
CANCEL = "/api/inference/video/generate/cancel"


def _drain() -> bool:
    return asyncio.run(video_routes._drain_video_queue_once())


def _wait_idle(backend, timeout = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not backend.generate_progress().get("active"):
            return
        time.sleep(0.01)
    raise AssertionError(backend.generate_progress())


@pytest.fixture
def prompts(backend, monkeypatch):
    seen: list = []
    real = backend.generate

    def _generate(**kwargs):
        row = {"prompt": kwargs.get("prompt"), "start": time.monotonic()}
        seen.append(row)
        try:
            return real(**kwargs)
        finally:
            row["end"] = time.monotonic()

    monkeypatch.setattr(backend, "generate", _generate)
    return seen


@pytest.fixture
def other_account_allowed(monkeypatch):
    from hub.services.models import account_access
    monkeypatch.setattr(video_routes, "_queued_account_active", lambda account: True)
    monkeypatch.setattr(account_access, "require_media_generation_access", lambda *a, **k: None)


def _client_as(account) -> TestClient:
    app = FastAPI()
    install_api_error_handlers(app)
    app.include_router(openai_router, prefix = "/v1")
    app.include_router(video_router, prefix = "/api/inference")

    async def subject():
        token = bind_account(account)
        try:
            yield account.username
        finally:
            reset_account(token)

    app.dependency_overrides[get_current_subject] = subject
    return TestClient(app)


def _busy(
    client,
    backend,
    prompt = "running",
) -> dict:
    backend.gate.clear()
    job = client.post("/v1/videos", json = {"prompt": prompt}).json()
    assert job["status"] in ("queued", "in_progress") and not video_routes._VIDEO_QUEUE
    return job


def _queue(client, prompt, **extra) -> dict:
    job = client.post("/v1/videos", json = {"prompt": prompt, **extra}).json()
    assert job["status"] == "queued", job
    return job


def _finish_running(client, backend, job) -> None:
    backend.gate.set()
    _wait_terminal(client, job["id"])
    _wait_idle(backend)


def test_fair_order_is_fifo_within_an_account_and_round_robin_across():
    order = video_queue.FairOrder()
    entries: list = []

    def add(account, name):
        order.joined(account, entries, lambda e: e[0])
        entries.append((account, name))

    for name in ("a1", "a2", "a3"):
        add("A", name)
    add("B", "b1")
    add("B", "b2")
    add("C", "c1")
    assert [n for _, n in order.order(entries, lambda e: e[0])] == [
        "a1",
        "b1",
        "c1",
        "a2",
        "b2",
        "a3",
    ]
    # a1 starts: A takes its next turn behind B and C.
    entries.remove(("A", "a1"))
    order.started("A")
    assert [n for _, n in order.order(entries, lambda e: e[0])] == ["b1", "c1", "a2", "b2", "a3"]


def test_one_accounts_flood_never_pushes_another_accounts_waiting_video_back():
    order = video_queue.FairOrder()
    entries: list = []

    def add(account, name):
        order.joined(account, entries, lambda e: e[0])
        entries.append((account, name))

    add("A", "a1")
    add("B", "b1")
    place = [n for _, n in order.order(entries, lambda e: e[0])].index("b1")
    for i in range(2, 20):
        add("A", f"a{i}")
        assert [n for _, n in order.order(entries, lambda e: e[0])].index("b1") == place


def test_queued_videos_start_round_robin_across_accounts(
    client, backend, prompts, other_account_allowed
):
    running = _busy(client, backend)
    for name in ("a1", "a2", "a3", "b1"):
        _queue(client, name)
    video_routes._VIDEO_QUEUE[3].account = _OTHER
    _finish_running(client, backend, running)
    for _ in range(4):
        assert _drain() is True
        _wait_idle(backend)
    assert [row["prompt"] for row in prompts] == ["running", "a1", "b1", "a2", "a3"]
    assert video_routes._VIDEO_QUEUE == []


def test_places_and_etas_count_down_and_never_increase(client, backend, monkeypatch):
    running = _busy(client, backend)
    jobs = [_queue(client, f"q{i}") for i in range(3)]
    assert [job["queue_position"] for job in jobs] == [1, 2, 3]
    assert [job["eta_seconds"] for job in jobs] == [None, None, None]

    # A known time per step for this clip shape gives every place an ETA.
    [key] = {entry.clip_key for entry in video_routes._VIDEO_QUEUE}
    steps = video_routes._VIDEO_QUEUE[0].steps
    assert key[0] == "ltx-2" and steps
    video_queue.clock._per_step[key] = 2.0
    clip = 2.0 * steps

    def _places() -> dict:
        return {
            j["id"]: (j["queue_position"], j["eta_seconds"])
            for j in (client.get(f"/v1/videos/{job['id']}").json() for job in jobs)
            if j["queue_position"] is not None
        }

    # Freeze time so all three positions are read at one instant; each GET otherwise counts down.
    now = time.monotonic()
    snapshot = SimpleNamespace(monotonic = lambda: now, time = time.time)
    with monkeypatch.context() as frozen:
        frozen.setattr(video_queue, "time", snapshot)
        frozen.setattr(video_routes, "_time", snapshot)
        first = _places()
    etas = [eta for _, eta in first.values()]
    assert all(eta is not None for eta in etas)
    assert etas[1] - etas[0] == pytest.approx(clip, abs = 0.2)
    assert etas[2] - etas[1] == pytest.approx(clip, abs = 0.2)
    history = [first]
    time.sleep(0.15)
    history.append(_places())

    # Clips now take twice the average: the shown ETAs still only count down.
    _finish_running(client, backend, running)
    for _ in range(3):
        video_queue.clock._per_step[key] = 4.0
        backend.gate.clear()
        assert _drain() is True
        history.append(_places())
        time.sleep(0.05)
        history.append(_places())
        backend.gate.set()
        _wait_idle(backend)
    for before, after in zip(history, history[1:]):
        for video_id, (position, eta) in after.items():
            assert position <= before[video_id][0]
            assert eta <= before[video_id][1]


def test_the_eta_estimate_uses_the_shape_average_and_scales_another_shape():
    clock = video_queue.ClipClock()
    clock.started(("ltx-2", 768, 512, 121), 10)
    clock._running.started_at -= 20.0
    clock.finished(True, 10)
    assert clock.estimate(("ltx-2", 768, 512, 121), 10) == pytest.approx(20.0, rel = 0.05)
    assert clock.estimate(("ltx-2", 768, 512, 61), 10) == pytest.approx(20.0 * 61 / 121, rel = 0.05)
    assert clock.estimate(("wan", 832, 480, 81), 10) is None
    view = video_queue.queue_view(["x", "y"], remaining = 5.0, estimate = lambda entry: 20.0)
    assert list(view.values()) == [(1, 5.0), (2, 25.0)]


def test_the_page_route_never_jumps_a_waiting_video(client, backend, prompts):
    running = _busy(client, backend)
    waiting = _queue(client, "waiting")
    # The page asks after the running clip ends but before the queue starts the next.
    _finish_running(client, backend, running)
    page = client.post(PAGE, json = {"prompt": "page", "seed": 5})
    assert page.status_code == 200, page.json()
    assert page.json()["status"] == "queued" and page.json()["queue_position"] == 2
    assert [row["prompt"] for row in prompts] == ["running"]
    assert [e.id for e in video_routes._ordered_queue()] == [
        waiting["id"],
        page.json()["video_id"],
    ]
    _drain()
    _wait_idle(backend)
    _drain()
    _wait_idle(backend)
    assert [row["prompt"] for row in prompts] == ["running", "waiting", "page"]


@pytest.mark.parametrize("picture", ["first_frame", "last_frame"])
def test_a_queued_h3_clip_shows_the_pictures_canvas(client, backend, monkeypatch, picture):
    import base64
    import io
    import types

    from PIL import Image

    from core.inference.video_families import detect_video_family

    _busy(client, backend)
    backend._state = types.SimpleNamespace(
        family = detect_video_family("", override = "minimax-h3"),
        h3_task = "fl2va",
        engine = "diffusers",
        repo_id = "MiniMaxAI/MiniMax-H3",
    )
    monkeypatch.setattr(video_routes, "_refuse_page_request_for", lambda *a, **k: None)
    buf = io.BytesIO()
    Image.new("RGB", (900, 1200)).save(buf, format = "PNG")
    frame = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    tall = client.post(PAGE, json = {"prompt": "tall", picture: frame})
    assert tall.status_code == 200, tall.json()
    entry = next(e for e in video_routes._ordered_queue() if e.id == tall.json()["video_id"])
    assert entry.size == "768x1024" and entry.clip_key[1:3] == (768, 1024)


def test_a_queued_ltx25_page_clip_with_a_start_frame_takes_the_frames_canvas(
    client, backend, monkeypatch
):
    """With no size given, LTX-2.5 queues the canvas matching the start frame's aspect."""
    import base64
    import io
    import types

    from PIL import Image

    from core.inference.video_families import detect_video_family
    from core.inference.video_ltx25 import ltx25_canvas_for_aspect

    running = _busy(client, backend)
    fam = detect_video_family("Lightricks/LTX-2.5-Diffusers")
    backend._state = types.SimpleNamespace(
        family = fam, h3_task = None, engine = "diffusers", repo_id = "unsloth/LTX-2.3-GGUF"
    )
    monkeypatch.setattr(video_routes, "_refuse_page_request_for", lambda *a, **k: None)
    buf = io.BytesIO()
    Image.new("RGB", (900, 1600), (40, 90, 200)).save(buf, format = "PNG")
    frame = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    tall = client.post(PAGE, json = {"prompt": "tall", "first_frame": frame})
    sized = client.post(
        PAGE, json = {"prompt": "sized", "first_frame": frame, "width": 768, "height": 512}
    )
    assert tall.status_code == 200 and sized.status_code == 200, (tall.json(), sized.json())
    by_id = {entry.id: entry for entry in video_routes._ordered_queue()}
    width, height = ltx25_canvas_for_aspect(900, 1600)
    assert height > width
    assert by_id[tall.json()["video_id"]].clip_key[1:3] == (width, height)
    assert by_id[tall.json()["video_id"]].size == f"{width}x{height}"
    assert by_id[sized.json()["video_id"]].clip_key[1:3] == (768, 512)


def test_page_and_api_clips_admitted_on_one_resident_share_a_batch_shape(
    client, backend, monkeypatch
):
    import types

    from core.inference import video_batch
    from core.inference.video_families import detect_video_family

    monkeypatch.delenv(video_batch.ENV, raising = False)
    running = _busy(client, backend)
    fam = detect_video_family("Lightricks/LTX-2.5-Diffusers")
    assert fam.name in video_batch.BATCH_FAMILIES
    backend._state = types.SimpleNamespace(
        family = fam, h3_task = None, engine = "diffusers", repo_id = "unsloth/LTX-2.3-GGUF"
    )
    page = client.post(PAGE, json = {"prompt": "page"})
    assert page.status_code == 200, page.json()
    blank = _queue(client, "blank")
    named = _queue(client, "named", model = "unsloth/LTX-2.3-GGUF")
    # Rebuilt at another precision: a clip admitted on it is judged on that build.
    backend._state = types.SimpleNamespace(
        family = fam,
        h3_task = None,
        engine = "diffusers",
        repo_id = "unsloth/LTX-2.3-GGUF",
        transformer_quant = "fp8",
    )
    other_build = _queue(client, "other build")
    ordered = video_routes._ordered_queue()
    by_id = {entry.id: entry for entry in ordered}
    head = by_id[page.json()["video_id"]]
    assert head.kind == "page" and head.pinned_model is not None
    shapes = {routes_id: video_routes._batch_shape(by_id[routes_id]) for routes_id in by_id}
    assert shapes[blank["id"]] == shapes[named["id"]] == shapes[head.id] is not None
    assert shapes[other_build["id"]] not in (None, shapes[head.id])
    rows = video_batch.admitted_rows(fam.name, 3, backend._state)
    assert rows >= 2
    mates = video_routes._batch_mates(head, ordered)
    assert [e.id for e in mates] == [blank["id"], named["id"]][: rows - 1]
    backend.loaded = True
    _finish_running(client, backend, running)


def test_a_busy_engine_queues_the_page_clip_instead_of_a_409(client, backend):
    _busy(client, backend)
    first = client.post(PAGE, json = {"prompt": "one"})
    second = client.post(PAGE, json = {"prompt": "two"})
    assert [r.status_code for r in (first, second)] == [200, 200]
    assert [r.json()["queue_position"] for r in (first, second)] == [1, 2]
    jobs = client.get(QUEUE).json()["jobs"]
    assert [(j["prompt"], j["status"], j["source"], j["queue_position"]) for j in jobs] == [
        ("one", "queued", "page", 1),
        ("two", "queued", "page", 2),
    ]
    backend.gate.set()


def test_page_input_the_resident_model_refuses_is_refused_at_once_not_queued(client, backend):
    _busy(client, backend)
    bad = client.post(PAGE, json = {"prompt": "bad", "num_frames": 2})
    assert bad.status_code == 422, bad.json()
    assert video_routes._VIDEO_QUEUE == []
    backend.gate.set()


def test_a_queued_page_clip_that_cannot_start_reports_why_on_the_queue(client, backend):
    running = _busy(client, backend)
    page = client.post(PAGE, json = {"prompt": "doomed"}).json()
    _finish_running(client, backend, running)
    backend.loaded = False
    _drain()
    [job] = client.get(QUEUE).json()["jobs"]
    assert (job["video_id"], job["status"]) == (page["video_id"], "failed")
    assert "load" in job["error"].lower()


def test_another_account_never_sees_or_cancels_a_queued_page_clip(client, backend):
    _busy(client, backend)
    mine = client.post(PAGE, json = {"prompt": "private"}).json()
    with _client_as(_OTHER) as other:
        assert other.get(QUEUE).json()["jobs"] == []
        assert other.get(f"/v1/videos/{mine['video_id']}").status_code == 404
        assert other.delete(f"/v1/videos/{mine['video_id']}").status_code == 404
        refused = other.post(CANCEL, json = {"video_id": mine["video_id"]})
        assert refused.status_code == 409
    assert [e.id for e in video_routes._VIDEO_QUEUE] == [mine["video_id"]]
    assert [j["video_id"] for j in client.get(QUEUE).json()["jobs"]] == [mine["video_id"]]
    # A Video page clip is not a /v1/videos job, even for its owner.
    assert client.get(f"/v1/videos/{mine['video_id']}").status_code == 404
    backend.gate.set()


def test_the_page_route_keeps_the_per_account_and_total_caps(client, backend, monkeypatch):
    monkeypatch.setattr(video_routes, "VIDEO_QUEUE_MAX_PER_ACCOUNT", 1)
    monkeypatch.setattr(video_routes, "VIDEO_QUEUE_MAX", 2)
    _busy(client, backend)
    assert client.post(PAGE, json = {"prompt": "one"}).json()["status"] == "queued"
    full = client.post(PAGE, json = {"prompt": "two"})
    assert full.status_code == 429 and "for this account" in full.json()["detail"]
    api_full = client.post("/v1/videos", json = {"prompt": "three"})
    assert api_full.status_code == 429
    assert api_full.json()["error"]["code"] == "rate_limit_exceeded"
    video_routes._VIDEO_QUEUE[0].account = _OTHER
    assert client.post(PAGE, json = {"prompt": "four"}).json()["status"] == "queued"
    video_routes._VIDEO_QUEUE[1].account = AccountContext("c" * 32, "carol", "user")
    total = client.post(PAGE, json = {"prompt": "five"})
    assert total.status_code == 429 and "2 videos are already waiting" in total.json()["detail"]
    assert len(video_routes._VIDEO_QUEUE) == 2
    backend.gate.set()


def test_cancel_a_queued_page_clip_removes_it_and_says_so(client, backend, prompts):
    running = _busy(client, backend)
    page = client.post(PAGE, json = {"prompt": "never"}).json()
    assert client.post(CANCEL, json = {"video_id": page["video_id"]}).json() == {"cancelled": True}
    assert video_routes._VIDEO_QUEUE == []
    [job] = client.get(QUEUE).json()["jobs"]
    assert (job["video_id"], job["status"]) == (page["video_id"], "cancelled")
    _finish_running(client, backend, running)
    _drain()
    assert [row["prompt"] for row in prompts] == ["running"]


def test_cancel_a_starting_page_clip_waits_for_its_start_then_refuses_cleanly(
    client, backend, monkeypatch
):
    monkeypatch.setattr(video_routes, "_DELETE_SETTLE_TIMEOUT_S", 0.2)
    _busy(client, backend)
    page = client.post(PAGE, json = {"prompt": "slow start"}).json()
    [entry] = video_routes._VIDEO_QUEUE
    entry.starting = True
    still = client.post(CANCEL, json = {"video_id": page["video_id"]})
    assert still.status_code == 409 and "starting" in still.json()["detail"]
    assert client.get(QUEUE).json()["jobs"][0]["status"] == "starting"
    entry.starting = False
    assert client.post(CANCEL, json = {"video_id": page["video_id"]}).json() == {"cancelled": True}
    backend.gate.set()


@pytest.mark.parametrize("stop_at", [1, 48])
@pytest.mark.parametrize("how", ["cancel", "delete"])
def test_stop_queued_h3_during_reference_decode(
    client, backend, prompts, monkeypatch, stop_at, how
):
    import types
    from concurrent.futures import ThreadPoolExecutor

    from core.inference import video_minimax_h3 as h3
    from core.inference.video_families import detect_video_family
    from test_video_backend import _reference_video_data_url

    clip = _reference_video_data_url(seconds = 2, with_audio = False)
    running = _busy(client, backend)
    backend._state = types.SimpleNamespace(
        family = detect_video_family("MiniMaxAI/MiniMax-H3"),
        h3_task = h3.H3_TASK_REFERENCES,
        repo_id = "MiniMaxAI/MiniMax-H3",
        engine = "diffusers",
        pipe = types.SimpleNamespace(fps = 24, vae_frames_per_chunk = 17, vae_latents_per_chunk = 5),
    )
    payload = {"prompt": "dancer", "reference_videos": [{"video": clip}]}
    page = client.post(PAGE, json = payload).json()
    assert page["status"] == "queued"
    _finish_running(client, backend, running)

    entered = threading.Event()
    release = threading.Event()
    fitted = []
    fit = h3._fit_h3_video_frame

    def hold_frame(*args, **kwargs):
        fitted.append(1)
        if len(fitted) == stop_at:
            entered.set()
            assert release.wait(60)
        return fit(*args, **kwargs)

    monkeypatch.setattr(h3, "_fit_h3_video_frame", hold_frame)
    monkeypatch.setattr(video_routes, "_DELETE_SETTLE_TIMEOUT_S", 0.2)
    with ThreadPoolExecutor(max_workers = 1) as pool:
        dispatch = pool.submit(_drain)
        try:
            assert entered.wait(60)
            other = _client_as(_OTHER)
            if how == "cancel":
                target = {"video_id": page["video_id"]}
                assert other.post(CANCEL, json = target).status_code == 409
                response = client.post(CANCEL, json = target)
            else:
                target = f"/v1/videos/{page['video_id']}"
                assert other.delete(target).status_code == 404
                response = client.delete(target)
        finally:
            release.set()
        assert dispatch.result(timeout = 60)
    _wait_idle(backend, 60)
    assert response.status_code == 200
    assert response.json()["cancelled" if how == "cancel" else "deleted"] is True
    assert len(fitted) == stop_at
    assert [row["prompt"] for row in prompts] == ["running"]
    [outcome] = client.get(QUEUE).json()["jobs"]
    assert (outcome["video_id"], outcome["status"]) == (page["video_id"], "cancelled")
    assert client.post(PAGE, json = payload).status_code == 200
    _wait_idle(backend, 60)
    assert len(fitted) == stop_at + 48
    assert [row["prompt"] for row in prompts] == ["running", "dancer"]


def test_cancel_a_running_page_clip_by_its_id(client, backend):
    running = _busy(client, backend)
    page = client.post(PAGE, json = {"prompt": "stop me"}).json()
    _finish_running(client, backend, running)
    backend.gate.clear()
    _drain()
    progress = client.get("/api/inference/video/generate-progress").json()
    assert progress["active"] is True and progress["video_id"] == page["video_id"]
    assert client.post(CANCEL, json = {"video_id": page["video_id"]}).json() == {"cancelled": True}
    _wait_idle(backend)
    progress = client.get("/api/inference/video/generate-progress").json()
    assert progress["phase"] == "failed" and progress["video_id"] == page["video_id"]
    backend.gate.set()


def test_a_model_changed_head_is_moved_aside_so_the_next_video_starts(
    client, backend, prompts, monkeypatch
):
    from core.inference.video_families import VIDEO_MODEL_CHANGED_MSG

    running = _busy(client, backend)
    stuck = _queue(client, "stuck")
    _queue(client, "next")
    real_start = video_routes._start_openai_video

    async def _start(body, *args, **kwargs):
        if body.prompt == "stuck":
            raise video_routes._openai_video_error(
                409, VIDEO_MODEL_CHANGED_MSG, code = "model_changed", param = "model"
            )
        return await real_start(body, *args, **kwargs)

    monkeypatch.setattr(video_routes, "_start_openai_video", _start)
    _finish_running(client, backend, running)
    assert _drain() is True
    _wait_idle(backend)
    assert [row["prompt"] for row in prompts] == ["running", "next"]
    [entry] = video_routes._VIDEO_QUEUE
    assert entry.id == stuck["id"] and entry.idle_conflicts == 1
    monkeypatch.setattr(video_routes, "VIDEO_QUEUE_IDLE_CONFLICTS", 2)
    _drain()
    failed = client.get(f"/v1/videos/{stuck['id']}").json()
    assert failed["status"] == "failed" and failed["error"]["code"] == "model_changed"


def test_the_queue_starts_the_next_video_the_moment_the_running_one_ends(
    client, backend, prompts, monkeypatch
):
    # A 30 s poll means only the engine's wake-up can start the next clip in time.
    monkeypatch.setattr(video_routes, "VIDEO_QUEUE_POLL_S", 30.0)
    running = _busy(client, backend)
    queued = _queue(client, "next")
    loop = asyncio.new_event_loop()
    drainer = threading.Thread(
        target = lambda: loop.run_until_complete(video_routes._drain_video_queue()), daemon = True
    )
    drainer.start()
    try:
        time.sleep(0.3)  # the drainer has found the engine busy and waits
        assert [row["prompt"] for row in prompts] == ["running"]
        backend.gate.set()
        done = _wait_terminal(client, queued["id"], timeout = 5.0)
        assert done["status"] == "completed"
        gap = prompts[1]["start"] - prompts[0]["end"]
        assert gap < 1.0, gap
        drainer.join(5)
        assert not drainer.is_alive()
    finally:
        backend.gate.set()
        if drainer.is_alive():
            loop.call_soon_threadsafe(loop.stop)
            drainer.join(5)
        loop.close()


def test_restyle_says_how_many_videos_are_queued(client, backend, monkeypatch):
    from fastapi import HTTPException

    import core.inference.gpu_arbiter as gpu_arbiter
    import routes.video_restyle as restyle_routes

    _busy(client, backend)
    _queue(client, "one")
    _queue(client, "two")
    seen = {}

    def _acquire(
        owner,
        register,
        policy = None,
        admit = None,
    ):
        try:
            admit()
        except HTTPException as exc:
            seen["detail"] = exc.detail
            raise

    import core.inference.video as video_module

    monkeypatch.setattr(gpu_arbiter, "acquire_for_request", _acquire)
    monkeypatch.setattr(video_module, "generation_account_in_flight", lambda: "test-user")
    with pytest.raises(HTTPException):
        restyle_routes._take_the_gpu("auto")
    assert seen["detail"] == (
        "A video is generating. 2 more are queued behind it. Try again when they finish."
    )
    backend.gate.set()


def test_a_request_on_its_way_into_the_queue_is_never_passed_by_a_later_one(
    client, backend, prompts, monkeypatch
):
    running = _busy(client, backend)
    real_display = video_routes._page_queue_display
    later = {}

    def _display_while_the_engine_frees(request):
        # The running clip ends while this request builds its queue entry, before a later request arrives.
        _finish_running(client, backend, running)
        later["response"] = client.post("/v1/videos", json = {"prompt": "second-in"})
        return real_display(request)

    monkeypatch.setattr(video_routes, "_page_queue_display", _display_while_the_engine_frees)
    first = client.post(PAGE, json = {"prompt": "first-in"}).json()
    assert first["status"] == "queued"
    assert later["response"].json()["status"] == "queued"
    assert [row["prompt"] for row in prompts] == ["running"]
    assert [e.shown_prompt for e in video_routes._ordered_queue()] == ["first-in", "second-in"]
    assert video_routes._admitting == set()
    for _ in range(2):
        _drain()
        _wait_idle(backend)
    assert [row["prompt"] for row in prompts] == ["running", "first-in", "second-in"]


def test_a_finished_page_clip_reads_its_own_outcome_after_a_successor_starts(client, backend):
    running = _busy(client, backend)
    first = client.post(PAGE, json = {"prompt": "first page", "seed": 3}).json()
    _queue(client, "successor")
    _finish_running(client, backend, running)
    backend.gate.clear()
    _drain()
    backend.gate.set()
    _wait_idle(backend)
    # The successor takes the progress record before the page's next poll.
    backend.gate.clear()
    _drain()
    shared = client.get("/api/inference/video/generate-progress").json()
    assert shared["active"] is True and shared["video_id"] != first["video_id"]
    mine = client.get(
        "/api/inference/video/generate-progress", params = {"video_id": first["video_id"]}
    ).json()
    assert mine["phase"] == "completed" and mine["video_id"] == first["video_id"]
    assert mine["video"]["id"] == first["video_id"] and mine["video"]["seed"] == 3
    with _client_as(_OTHER) as other:
        theirs = other.get(
            "/api/inference/video/generate-progress", params = {"video_id": first["video_id"]}
        ).json()
        assert theirs.get("video") is None and theirs.get("phase") != "completed"
    backend.gate.set()


def test_a_queued_api_clip_that_cannot_start_reports_why_on_the_queue(client, backend):
    running = _busy(client, backend)
    queued = _queue(client, "doomed api")
    _finish_running(client, backend, running)
    backend.loaded = False
    _drain()
    [job] = client.get(QUEUE).json()["jobs"]
    assert (job["video_id"], job["status"], job["source"]) == (queued["id"], "failed", "api")


def test_a_queued_page_clip_never_renders_on_a_model_swapped_in_while_it_waited(
    client, backend, prompts
):
    import types

    from core.inference.video_families import detect_video_family

    def _resident(repo):
        backend._state = types.SimpleNamespace(
            family = detect_video_family("Lightricks/LTX-2"),
            h3_task = None,
            engine = "diffusers",
            repo_id = repo,
        )

    _resident("unsloth/LTX-2.3-GGUF")
    running = _busy(client, backend)
    page = client.post(PAGE, json = {"prompt": "judged on the first model"}).json()
    assert page["status"] == "queued"
    _finish_running(client, backend, running)
    _resident("someone/other-ltx-build")
    _drain()
    assert [row["prompt"] for row in prompts] == ["running"]
    [job] = client.get(QUEUE).json()["jobs"]
    assert (job["video_id"], job["status"]) == (page["video_id"], "failed")
    assert "model changed" in job["error"]
    running = _busy(client, backend, "again")
    page = client.post(PAGE, json = {"prompt": "same model"}).json()
    _finish_running(client, backend, running)
    _drain()
    _wait_idle(backend)
    assert [row["prompt"] for row in prompts][-1] == "same model"


def test_the_queue_caps_the_bytes_waiting_requests_hold(client, backend, monkeypatch):
    monkeypatch.setattr(video_routes, "VIDEO_QUEUE_MAX_BYTES_PER_ACCOUNT", 3000)
    monkeypatch.setattr(video_routes, "VIDEO_QUEUE_MAX_BYTES", 5000)
    big = "x" * 2000
    _busy(client, backend)
    # An account with nothing waiting is admitted whatever its size.
    assert client.post(PAGE, json = {"prompt": big}).json()["status"] == "queued"
    over = client.post(PAGE, json = {"prompt": big})
    assert over.status_code == 429 and "MB" in over.json()["detail"]
    api_over = client.post("/v1/videos", json = {"prompt": big})
    assert api_over.status_code == 429
    assert api_over.json()["error"]["code"] == "rate_limit_exceeded"
    assert client.post(PAGE, json = {"prompt": "small"}).json()["status"] == "queued"
    # The total: another account is refused once the queue holds the process's share.
    video_routes._VIDEO_QUEUE[0].account = _OTHER
    video_routes._VIDEO_QUEUE[0].payload_bytes = 4000
    total = client.post(PAGE, json = {"prompt": big})
    assert total.status_code == 429 and "The waiting videos" in total.json()["detail"]
    assert len(video_routes._VIDEO_QUEUE) == 2
    backend.gate.set()


def test_a_queued_page_clip_never_renders_with_adapters_baked_in_while_it_waited(
    client, backend, prompts
):
    import types

    from core.inference import video_lora
    from core.inference.video_families import detect_video_family

    def _resident(adapters):
        pipe = types.SimpleNamespace()
        setattr(pipe, video_lora.LORAS_BAKED_ATTR, bool(adapters))
        setattr(pipe, video_lora.BAKED_SPECS_ATTR, tuple(adapters))
        backend._state = types.SimpleNamespace(
            family = detect_video_family("Lightricks/LTX-2"),
            h3_task = None,
            engine = "diffusers",
            repo_id = "unsloth/LTX-2.3-GGUF",
            pipe = pipe,
        )

    _resident([("org/style-lora", 1.0)])
    running = _busy(client, backend)
    page = client.post(PAGE, json = {"prompt": "judged with one adapter"}).json()
    _finish_running(client, backend, running)
    # Only the baked adapter weight changed.
    _resident([("org/style-lora", 0.5)])
    _drain()
    assert [row["prompt"] for row in prompts] == ["running"]
    [job] = client.get(QUEUE).json()["jobs"]
    assert (job["video_id"], job["status"]) == (page["video_id"], "failed")
    assert "model changed" in job["error"]


@pytest.mark.parametrize("removal", ["delete", "archive", "clear"])
def test_a_clip_removed_from_the_gallery_has_no_outcome_left_to_read_by_id(
    client, backend, removal
):
    running = _busy(client, backend)
    first = client.post(PAGE, json = {"prompt": "removed later"}).json()
    _queue(client, "successor")
    _finish_running(client, backend, running)
    _drain()
    _wait_idle(backend)
    backend.gate.clear()
    _drain()  # the successor holds the shared record
    progress = "/api/inference/video/generate-progress"
    mine = client.get(progress, params = {"video_id": first["video_id"]}).json()
    assert mine["phase"] == "completed" and mine["video"]["id"] == first["video_id"]
    gallery = f"/api/inference/video/gallery/{first['video_id']}"
    if removal == "delete":
        assert client.delete(gallery).status_code == 200
    elif removal == "archive":
        assert client.patch(gallery, json = {"archived": True}).status_code == 200
    else:
        assert client.delete("/api/inference/video/gallery").status_code == 200
    gone = client.get(progress, params = {"video_id": first["video_id"]}).json()
    assert gone.get("video") is None and gone.get("phase") != "completed"
    backend.gate.set()


def test_a_queued_page_clip_never_renders_on_another_checkpoint_of_the_same_repo(
    client, backend, prompts
):
    import types

    from core.inference.video_families import detect_video_family

    def _resident(filename):
        backend._state = types.SimpleNamespace(
            family = detect_video_family("Lightricks/LTX-2"),
            h3_task = None,
            engine = "diffusers",
            repo_id = "unsloth/LTX-2.5-GGUF",
            kind = "gguf",
            gguf_filename = filename,
        )

    _resident("ltx-2.5-dev-Q4_K_M.gguf")
    running = _busy(client, backend)
    page = client.post(PAGE, json = {"prompt": "judged on the dev checkpoint"}).json()
    _finish_running(client, backend, running)
    # Only the checkpoint file differs.
    _resident("distilled/ltx-2.5-distilled-Q4_K_M.gguf")
    _drain()
    assert [row["prompt"] for row in prompts] == ["running"]
    [job] = client.get(QUEUE).json()["jobs"]
    assert (job["video_id"], job["status"]) == (page["video_id"], "failed")
    assert "model changed" in job["error"]


def test_another_account_clearing_its_gallery_keeps_this_accounts_outcome(client, backend):
    running = _busy(client, backend)
    first = client.post(PAGE, json = {"prompt": "kept"}).json()
    _queue(client, "successor")
    _finish_running(client, backend, running)
    _drain()
    _wait_idle(backend)
    backend.gate.clear()
    _drain()
    progress = "/api/inference/video/generate-progress"
    with _client_as(_OTHER) as other:
        assert other.delete("/api/inference/video/gallery").status_code == 200
    mine = client.get(progress, params = {"video_id": first["video_id"]}).json()
    assert mine["phase"] == "completed" and mine["video"]["id"] == first["video_id"]
    backend.gate.set()


def _ltx(
    backend,
    repo = "unsloth/LTX-2.3-GGUF",
    family = "Lightricks/LTX-2",
    adapters = (),
    **extra,
):
    from core.inference import video_lora
    from core.inference.video_families import detect_video_family

    pipe = SimpleNamespace()
    setattr(pipe, video_lora.LORAS_BAKED_ATTR, bool(adapters))
    setattr(pipe, video_lora.BAKED_SPECS_ATTR, tuple(adapters))
    fields = {"h3_task": None, "engine": "diffusers", **extra}
    backend._state = SimpleNamespace(
        family = detect_video_family(family), repo_id = repo, pipe = pipe, **fields
    )


def _queue_chat(prompt) -> str:
    from models.inference import VideoJobCreateRequest

    body = VideoJobCreateRequest(prompt = prompt)
    job = asyncio.run(video_routes._create_or_queue_chat_video(body, "test-user"))
    assert job.status == "queued"
    return job.id


def test_a_clip_queued_from_chat_or_an_app_never_renders_on_a_model_loaded_since(
    client, backend, prompts
):
    _ltx(backend)
    running = _busy(client, backend)
    waiting = [_queue(client, "from an app")["id"], _queue_chat("from the chat")]
    page = client.post(PAGE, json = {"prompt": "from the page"}).json()["video_id"]
    _finish_running(client, backend, running)
    wan = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    _ltx(backend, wan, wan)
    for _ in range(3):
        assert _drain() is True
    assert [row["prompt"] for row in prompts] == ["running"]
    settled = [client.get(f"/v1/videos/{video_id}").json() for video_id in waiting]
    [message] = {job["error"]["message"] for job in settled}
    assert "The video model changed while this clip was queued" in message
    assert f"It was queued for unsloth/LTX-2.3-GGUF, and {wan} is loaded now." in message
    assert {(job["status"], job["error"]["code"]) for job in settled} == {
        ("failed", "queued_model_changed")
    }
    shown = {job["video_id"]: job["error"] for job in client.get(QUEUE).json()["jobs"]}
    assert shown == dict.fromkeys([*waiting, page], message)

    running = _busy(client, backend, "on the new model")
    after = _queue(client, "queued for the new model")
    _finish_running(client, backend, running)
    _drain()
    assert _wait_terminal(client, after["id"])["status"] == "completed"


@pytest.mark.parametrize(
    ("before", "after", "named"),
    [
        (
            {"adapters": [("org/style", 1.0)]},
            {"adapters": [("org/style", 0.5)]},
            ("LoRA org/style at 1,", "LoRA org/style at 0.5 is loaded"),
        ),
        ({"adapters": [("org/style", 1.0)]}, {}, ("LoRA org/style at 1,", "no LoRA is loaded")),
        (
            {"kind": "gguf", "gguf_filename": "ltx-dev-Q4_K_M.gguf"},
            {"kind": "gguf", "gguf_filename": "distilled/ltx-distilled-Q4_K_M.gguf"},
            ("ltx-dev-Q4_K_M,", "ltx-distilled-Q4_K_M is loaded"),
        ),
        (
            {"transformer_quant": "fp8"},
            {"transformer_quant": "int8"},
            ("fp8,", "int8 is loaded"),
        ),
        (
            {"family": "MiniMaxAI/MiniMax-H3", "h3_task": "fl2va"},
            {"family": "MiniMaxAI/MiniMax-H3", "h3_task": "ref2va"},
            ("text / frames to video,", "reference to video is loaded"),
        ),
    ],
    ids = ["strength", "lora removed", "checkpoint", "precision", "h3 mode"],
)
def test_a_queued_app_clip_never_renders_on_another_build_of_its_model(
    client, backend, prompts, before, after, named
):
    _ltx(backend, **before)
    running = _busy(client, backend)
    queued = _queue(client, "made for the first build")
    _finish_running(client, backend, running)
    _ltx(backend, **after)
    _drain()
    assert [row["prompt"] for row in prompts] == ["running"]
    error = client.get(f"/v1/videos/{queued['id']}").json()["error"]["message"]
    assert all(part in error for part in named), error


def test_a_queued_app_clip_renders_when_its_model_was_unloaded_and_loaded_again(
    client, backend, prompts
):
    build = {"adapters": [("org/style", 1.0)], "transformer_quant": "fp8"}
    _ltx(backend, **build)
    running = _busy(client, backend)
    queued = _queue(client, "same model")
    _finish_running(client, backend, running)
    backend._state = None
    _ltx(backend, **build)
    _drain()
    assert _wait_terminal(client, queued["id"])["status"] == "completed"


def test_a_clip_asked_for_while_another_model_loads_waits_for_that_model(
    client, backend, prompts, monkeypatch
):
    _ltx(backend)
    loading = ["Wan-AI/Wan2.2-TI2V-5B-Diffusers"]
    monkeypatch.setattr(backend, "loading_repo_ids", lambda: tuple(loading))
    queued = _queue(client, "for the model that loads")
    _ltx(backend, loading[0], loading.pop())
    _drain()
    assert _wait_terminal(client, queued["id"])["status"] == "completed"


def test_a_queued_clip_that_names_its_model_is_switched_back_to_it(
    client, backend, prompts, monkeypatch
):
    import utils.openai_auto_switch_settings as auto_switch_settings
    from core.inference import media_auto_switch

    repo = "unsloth/LTX-2.3-GGUF"

    async def switch(requested, **_kwargs):
        if requested == repo and backend._state.repo_id != repo:
            _ltx(backend, transformer_quant = "int8")

    monkeypatch.setattr(auto_switch_settings, "get_media_auto_switch_enabled", lambda: True)
    monkeypatch.setattr(media_auto_switch, "maybe_auto_switch_media_model", switch)
    monkeypatch.setattr(
        media_auto_switch,
        "resident_answers_media_request",
        lambda status, requested, *, owner: status.get("repo_id") == requested,
    )
    _ltx(backend, transformer_quant = "fp8")
    running = _busy(client, backend)
    queued = _queue(client, "by name", model = repo)
    _finish_running(client, backend, running)
    _ltx(backend, "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    _drain()
    assert _wait_terminal(client, queued["id"])["status"] == "completed"
