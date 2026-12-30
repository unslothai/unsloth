# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

pytest.importorskip("av")

import core.inference.video as video_module  # noqa: E402
import core.inference.video_gallery as gallery  # noqa: E402
import routes.video as video_routes  # noqa: E402
from auth import policy  # noqa: E402
from auth.authentication import get_current_subject  # noqa: E402
from auth.storage import API_KEY_PREFIX  # noqa: E402
from core.inference import (  # noqa: E402
    external_provider,
    hosted_video_jobs,
    hosted_videos,
    tools,
)
from core.inference.external_provider import ExternalProviderClient  # noqa: E402
from core.inference.providers import get_base_url  # noqa: E402
from core.inference.video_families import VIDEO_CANCELLED_MSG  # noqa: E402
from storage import credential_secrets, providers_db, studio_db  # noqa: E402
from utils.paths import storage_roots  # noqa: E402
from utils.account_context import (  # noqa: E402
    OWNER,
    AccountContext,
    bind_account,
    reset_account,
    run_as,
)

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_openai_videos_route import _GatedBackend  # noqa: E402
from test_video_metadata import tiny_clip  # noqa: E402

KEY = "sk-secret-key"
ALICE = AccountContext("a" * 32, "alice", "user")
API = "/api/inference/video"
CLIP = tiny_clip()
FILES = "https://files.example-cdn.com"
MODELS = {
    "gemini": "gemini-omni-1.2-flash",
    "openrouter": "bytedance/seedance-2.6",
    "xai": "grok-imagine-video-1.5",
    "minimax": "MiniMax-H3",
    "zai": "cogvideox-3",
    "vercel": "klingai/kling-v3.0-t2v",
}


LINK = f"{FILES}/clip.mp4?token=signed"
GEMINI_CLIP = {
    "type": "video",
    "uri": "https://generativelanguage.googleapis.com/v1beta/files/clip-1",
}
ROUTER_LINK = "https://openrouter.ai/api/v1/videos/job-1/content?index=0"
STATES = {
    "/interactions": (
        "completed failed in_progress",
        {"steps": [{"type": "model_output", "content": [GEMINI_CLIP]}]},
    ),
    "/query/video_generation/": ("succeeded failed running", {"content": {"url": LINK}}),
    "/async-result/": ("SUCCESS FAIL PROCESSING", {"video_result": [{"url": LINK}]}),
    "/status": ("completed error pending", {"videos": [{"type": "url", "url": LINK}]}),
    "/api/v1/videos/": ("completed failed in_progress", {"unsigned_urls": [ROUTER_LINK]}),
    "/videos/": ("done failed pending", {"video": {"url": LINK}}),
}


class Cloud:
    def __init__(self):
        self.sent: list[httpx.Request] = []
        self.finish, self.sync = True, False
        self.fail = self.percent = self.submit_reply = None
        self.clip = CLIP
        self.poll_replies: list = []
        self.prices = None
        self.file_replies: list = []
        self.good_key = None

    def bodies(self):
        return [json.loads(r.content) for r in self.sent if r.method == "POST" and r.content]

    def paths(self):
        return [f"{r.method} {r.url.raw_path.decode()}" for r in self.sent]

    def provider(self, request):
        path = request.url.path
        if path.endswith("/videos/models"):
            assert not any(KEY in value for value in request.headers.values())
            return httpx.Response(200, json = self.prices) if self.prices else httpx.Response(503)
        self.sent.append(request)
        if self.good_key and request.headers["authorization"] != f"Bearer {self.good_key}":
            return httpx.Response(401, json = {"error": {"message": "Bad key"}})
        if path.endswith("/cancel"):
            return httpx.Response(200, json = {"id": "job-1", "status": "cancelled"})
        if path.endswith("/content") or ":download" in path:
            return httpx.Response(200, content = self.clip)
        if "/files/" in path:
            return httpx.Response(200, json = {"state": "ACTIVE"})
        submits = ("/interactions", "/videos", "/generations", "/video_generation", "/start")
        if request.method == "POST" and path.endswith(submits) and not self.sync:
            job = dict.fromkeys(("id", "request_id", "task_id"), "job-1")
            job |= {"status": "in_progress", "operation": {"gatewayJobId": "job-1"}}
            return self.submit_reply or httpx.Response(200, json = job)
        if self.poll_replies:
            return self.poll_replies.pop(0)
        return httpx.Response(200, json = self._state(path))

    def _state(self, path):
        kind = next(part for part in STATES if part in path)
        words, clip = STATES[kind]
        done, failed, going = words.split()
        body = {"id": "job-1", "progress": self.percent}
        word = going if not self.finish else failed if self.fail else done
        body["task_status" if kind == "/async-result/" else "status"] = word
        if word == done:
            body |= clip
        elif word == failed:
            plain = kind in ("/status", "/api/v1/videos/")
            error = self.fail if plain else {"code": "1026", "message": self.fail}
            body |= {"errors": [error]} if kind == "/interactions" else {"error": error}
        return {"task": body} if kind == "/query/video_generation/" else body

    def files(self, request):
        self.sent.append(request)
        if self.file_replies:
            return self.file_replies.pop(0)
        return httpx.Response(200, content = self.clip)

    def assert_key_stayed_home(self, host):
        for request in self.sent:
            assert KEY not in str(request.url)
            carried = any(KEY in value for value in request.headers.values())
            assert carried is (request.url.host == host), str(request.url)


@pytest.fixture
def cloud(monkeypatch):
    fake = Cloud()
    client = httpx.AsyncClient(transport = httpx.MockTransport(fake.provider))
    monkeypatch.setattr(external_provider, "_client", lambda: client)
    monkeypatch.setattr(hosted_videos, "_file_transport", lambda: httpx.MockTransport(fake.files))
    monkeypatch.setattr(tools, "_explicit_proxy_applies", lambda *a: False)

    def resolve(host, *_):
        public = not host.startswith(("127.", "10.", "localhost", "169.254"))
        return public, "" if public else "private", ["203.0.113.7"] if public else []

    monkeypatch.setattr(tools, "_resolve_with_budget", resolve)
    monkeypatch.setattr(hosted_video_jobs, "_FIRST_POLL_S", 0.01)
    monkeypatch.setattr(hosted_video_jobs, "_LAST_POLL_S", 0.02)
    monkeypatch.setattr(hosted_video_jobs, "_jobs", {})
    monkeypatch.setattr(hosted_video_jobs, "_read", set())
    monkeypatch.setattr(hosted_videos, "_prices", (0.0, {}))
    return fake


@pytest.fixture
def studio(cloud, monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    # Its thread opens the new database at the same moment: "database is locked".
    monkeypatch.setenv("UNSLOTH_STUDIO_MEDIA_PAGE_WARM", "0")
    for module in (credential_secrets, providers_db, studio_db):
        monkeypatch.setattr(module, "_schema_ready", set(), raising = False)
    monkeypatch.setattr(
        credential_secrets, "get_or_create_credential_encryption_key", lambda: b"k" * 32
    )
    monkeypatch.setattr(video_routes, "_queued_account_active", lambda account: True)
    monkeypatch.setattr(video_routes, "_VIDEO_QUEUE", [])
    monkeypatch.setattr(video_routes, "_jobs", {})
    monkeypatch.setattr(video_routes, "_named_answers", {})
    (tmp_path / "videos").mkdir()
    monkeypatch.setattr(gallery, "gallery_dir", lambda: tmp_path / "videos")
    backend = _GatedBackend()
    monkeypatch.setattr(video_module, "get_video_backend", lambda: backend)
    app = FastAPI()
    app.include_router(video_routes.router, prefix = "/api/inference")
    state = SimpleNamespace(account = OWNER, cloud = cloud, backend = backend)
    state.folder = tmp_path / "videos"

    async def subject():
        token = bind_account(state.account)
        try:
            yield state.account.username
        finally:
            reset_account(token)

    app.dependency_overrides[get_current_subject] = subject
    with TestClient(app, headers = {"Authorization": "Bearer session"}) as client:
        state.client = client
        yield state


def connect(
    provider_type,
    key = KEY,
    base_url = None,
    **row,
) -> str:
    provider_id = f"p-{provider_type}"
    run_as(
        OWNER,
        providers_db.create_provider,
        id = provider_id,
        provider_type = provider_type,
        display_name = f"My {provider_type}",
        base_url = base_url or get_base_url(provider_type),
        **row,
    )
    if key:
        run_as(OWNER, credential_secrets.save_provider_api_key, provider_id, key)
    return provider_id


def generate(
    studio,
    provider_type,
    model = None,
    **body,
):
    generator = f"external::p-{provider_type}::{quote(model or MODELS[provider_type], safe = '')}"
    return studio.client.post(
        f"{API}/generate", json = {"prompt": "a fox", "generator": generator, **body}
    )


def progress(studio, video_id = None) -> dict:
    query = f"?video_id={video_id}" if video_id else ""
    return studio.client.get(f"{API}/generate-progress{query}").json()


def until(check, timeout = 10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if found := check():
            return found
        time.sleep(0.01)
    raise AssertionError("never happened")


def ended(studio, video_id) -> dict:
    return until(lambda: (p := progress(studio, video_id))["active"] is False and p)


def frame(color = "red", size = (64, 48)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format = "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def order(spec, **given):
    return hosted_videos.checked_order(spec, **{"prompt": "a fox", **given})


def spec_of(provider_type, model = None):
    return hosted_videos.find(
        provider_type, get_base_url(provider_type), model or MODELS[provider_type]
    )


def test_every_models_defaults_make_a_request():
    for provider_type, models in hosted_videos._MODELS.items():
        for spec in models:
            assert "a fox" in json.dumps(hosted_videos._APIS[spec.api].order(spec, order(spec)))


@pytest.mark.parametrize(
    "provider_type,url",
    [
        ("openrouter", "https://proxy.example/api/v1"),
        ("openrouter", "http://openrouter.ai/api/v1"),
        ("zai", "https://api.z.ai/api/coding/paas/v4"),
        ("gemini", "https://aiplatform.googleapis.com/v1/publishers/google"),
        ("custom", "https://openrouter.ai/api/v1"),
    ],
)
def test_only_a_providers_own_address_offers_video(provider_type, url):
    assert not hosted_videos.provider_models(provider_type, url)


VEO, KLING, OMNI = ("openrouter", "google/veo-3.1"), ("vercel",), ("gemini",)


@pytest.mark.parametrize(
    "model,given,says",
    [
        (VEO, {"duration": 5}, "clips of 4, 6, 8 whole seconds, not 5"),
        (VEO, {"ratio": "1:1"}, "takes the shapes 16:9, 9:16, not '1:1'"),
        (VEO, {"choices": {"resolution": "8K"}}, "takes resolution 720p, 1080p, 4K"),
        (VEO, {"last_frame": True}, "needs a start frame"),
        (VEO, {"first_frame": "AAAA"}, "Could not read"),
        (VEO, {"seed": 2**40}, "a seed from 0"),
        (KLING, {"first_frame": True}, "does not take a start frame"),
        (KLING, {"seed": 1}, "does not take a seed"),
        (KLING, {"prompt": "x" * 2501}, "at most 2500 characters"),
        (OMNI, {"negative_prompt": "blur"}, "negative prompt"),
        (("zai",), {"ratio": "1:1", "choices": {"resolution": "1080p"}}, "at 720p only"),
        (OMNI, {"first_frame": True, "last_frame": True, "duration": 12}, "at most 10 seconds"),
    ],
)
def test_what_a_model_does_not_take_is_refused_before_paying(model, given, says):
    given = {k: frame() if v is True else v for k, v in given.items()}
    with pytest.raises(ValueError, match = re.escape(says)):
        order(spec_of(*model), **given)


def test_a_huge_or_rotated_frame_is_made_to_fit():
    big = order(spec_of("xai"), first_frame = frame(size = (5000, 2500))).first_frame
    assert Image.open(io.BytesIO(big)).size == (3840, 1920) and len(big) < 5_000_000
    buf = io.BytesIO()
    turned = Image.Exif()
    turned[274] = 6
    Image.new("RGB", (64, 32)).save(buf, format = "JPEG", exif = turned, comment = b"home")
    upright = order(spec_of("xai"), first_frame = base64.b64encode(buf.getvalue()).decode())
    assert Image.open(io.BytesIO(upright.first_frame)).size == (32, 64)
    assert b"home" not in upright.first_frame


@pytest.mark.parametrize("provider_type", list(MODELS))
def test_a_clip_from_each_provider_reaches_the_gallery(studio, provider_type):
    connect(provider_type)
    video_id = generate(studio, provider_type).json()["video_id"]
    done = ended(studio, video_id)
    assert done["phase"] == "completed", done
    [record] = studio.client.get(f"{API}/gallery").json()["videos"]
    assert record["id"] == done["video"]["id"] == video_id and record["prompt"] == "a fox"
    assert record["provider"] == f"My {provider_type}" and record["model_kind"] == "connection"
    size = (record["width"], record["height"], record["num_frames"], record["fps"])
    assert size == (64, 48, 8, 8) and record["duration_s"] == 1.0 and record["has_audio"] is True
    assert record["steps"] is None and record["guidance"] is None
    assert record["seed"] == studio.cloud.bodies()[0].get("seed")
    studio.cloud.assert_key_stayed_home(httpx.URL(get_base_url(provider_type)).host)
    assert studio.backend.last_generate_kwargs == {}


FRAME = {"first_frame": frame()}
FRAMES = {**FRAME, "last_frame": frame("blue")}


VEO_GIVEN = {
    **{"duration_s": 6, "aspect_ratio": "9:16", "negative_prompt": "blur", "seed": 7, **FRAMES},
    "connection_options": {"resolution": "1080p", "audio": "off"},
}
VEO_SENT = {
    **{"model": "google/veo-3.1", "prompt": "a fox", "duration": 6, "resolution": "1080p"},
    **{"aspect_ratio": "9:16", "generate_audio": False, "seed": 7},
    "provider": {"options": {"google-vertex": {"parameters": {"negativePrompt": "blur"}}}},
}
OMNI_SENT = {
    "background": True,
    "generation_config": {"video_config": {"task": "image_to_video"}},
    "response_format": {
        **{"type": "video", "aspect_ratio": "16:9", "resolution": "720p"},
        **{"duration": "10s", "delivery": "uri"},
    },
}
ZAI_GIVEN = {"aspect_ratio": "9:16", "connection_options": {"resolution": "1080p"}}
KLING_GIVEN = {"negative_prompt": "blur", "connection_options": {"mode": "pro"}}
KLING_SENT = {"providerOptions": {"klingai": {"mode": "pro", "negativePrompt": "blur"}}}


@pytest.mark.parametrize(
    "provider_type,url,given,expected",
    [
        ("openrouter", "openrouter.ai/api/v1/videos", VEO_GIVEN, VEO_SENT),
        (
            "gemini",
            "generativelanguage.googleapis.com/v1beta/interactions",
            {"duration_s": 10, **FRAMES},
            OMNI_SENT,
        ),
        ("xai", "api.x.ai/v1/videos/generations", FRAMES, {"duration": 8, "generate_audio": True}),
        (
            "minimax",
            "api.minimax.io/v2/video_generation",
            {"aspect_ratio": "1:1", **FRAME},
            {"ratio": "adaptive", "resolution": "768P"},
        ),
        (
            "zai",
            "api.z.ai/api/paas/v4/videos/generations",
            ZAI_GIVEN,
            {"size": "1080x1920", "with_audio": False},
        ),
        ("vercel", "ai-gateway.vercel.sh/v4/ai/video-model/start", KLING_GIVEN, KLING_SENT),
    ],
)
def test_each_provider_is_asked_in_its_own_words(studio, provider_type, url, given, expected):
    connect(provider_type)
    model = "google/veo-3.1" if provider_type == "openrouter" else None
    done = ended(studio, generate(studio, provider_type, model, **given).json()["video_id"])
    request, body = studio.cloud.sent[0], studio.cloud.bodies()[0]
    assert str(request.url) == f"https://{url}"
    assert {key: body[key] for key in expected} == expected
    if provider_type == "openrouter":
        assert [f["frame_type"] for f in body["frame_images"]] == ["first_frame", "last_frame"]
        record = done["video"]
        assert (record["seed"], record["conditioning"]) == (7, "fl2va")
        assert record["generator"] == "external::p-openrouter::google%2Fveo-3.1"
        saved = (studio.folder / f"{record['id']}.mp4").read_bytes()
        assert b"a fox" in saved and b"openrouter" not in saved
    elif provider_type == "gemini":
        assert request.headers["x-goog-api-key"] == KEY and "authorization" not in request.headers
        assert [part["type"] for part in body["input"]] == ["image", "image", "text"]
    elif provider_type == "xai":
        assert body["image"]["url"] != body["last_frame"]["url"] and "seed" not in body
    elif provider_type == "minimax":
        assert [c.get("role") for c in body["content"]] == [None, "first_frame"]
    elif provider_type == "vercel":
        assert request.headers["ai-model-id"] == MODELS["vercel"]
        assert studio.cloud.bodies()[1] == {"operation": {"gatewayJobId": "job-1"}}


def test_gemini_answering_at_once_or_inline_is_understood(studio):
    studio.cloud.sync = True
    connect("gemini")
    done = ended(studio, generate(studio, "gemini").json()["video_id"])
    assert done["phase"] == "completed"
    assert "GET /v1beta/interactions/job-1" not in studio.cloud.paths()

    def report(*content):
        steps = [{"type": "model_output", "content": list(content)}]
        return hosted_videos._gemini_report({"status": "completed", "steps": steps})

    assert report({"type": "video", "data": base64.b64encode(CLIP).decode()}).data
    for content, says in (
        ([], "safety filter"),
        ([{"type": "text", "text": "I can't"}], "I can't"),
    ):
        with pytest.raises(hosted_videos.HostedVideoError, match = says):
            report(*content)


def test_progress_is_only_what_the_provider_reports(studio):
    studio.cloud.finish = False
    connect("openrouter")
    video_id = generate(studio, "openrouter").json()["video_id"]
    seen = until(lambda: (p := progress(studio, video_id))["phase"] == "rendering" and p)
    assert (seen["active"], seen["step"], seen["total"], seen["fraction"]) == (True, 0, 0, 0)
    studio.cloud.percent = 40
    seen = until(lambda: (p := progress(studio))["total"] and p)
    assert (seen["video_id"], seen["step"], seen["total"]) == (video_id, 40, 100)


@pytest.mark.parametrize("provider_type", list(MODELS))
def test_a_refused_clip_says_so(studio, provider_type):
    studio.cloud.fail = "video description contains sensitive content"
    connect(provider_type)
    done = ended(studio, generate(studio, provider_type).json()["video_id"])
    assert done["phase"] == "failed" and "safety filter blocked" in done["error"]
    assert not list(studio.folder.glob("*.mp4"))


@pytest.mark.parametrize(
    "status,body,says",
    [
        (
            401,
            {"error": {"message": f"Incorrect API key {KEY}"}},
            r"Incorrect API key \[key\]|refused the API key",
        ),
        (403, None, "refused the API key"),
        (402, {}, "more credit"),
        (429, {}, "limit was reached. Try again later.$"),
        (400, {"code": 1210, "message": "bad size"}, "bad size"),
        (500, {}, "HTTP 500.*not sent again.*may still charge"),
        (500, {"error": {"message": "internal"}}, r"^internal\. The clip was not sent again"),
    ],
)
def test_a_refused_submit_is_reported_and_never_sent_again(studio, status, body, says):
    studio.cloud.submit_reply = (
        httpx.Response(status, json = body) if body is not None else httpx.Response(status)
    )
    connect("openrouter")
    done = ended(studio, generate(studio, "openrouter").json()["video_id"])
    assert done["phase"] == "failed" and re.search(says, done["error"]), done["error"]
    assert KEY not in json.dumps(done)
    assert studio.cloud.paths() == ["POST /api/v1/videos"]


def test_a_dropped_poll_or_download_is_tried_again_until_too_long(studio, monkeypatch):
    studio.cloud.poll_replies = [httpx.Response(502), httpx.Response(404, json = {})]
    studio.cloud.file_replies = [httpx.Response(503), httpx.Response(200, content = CLIP[:200])]
    connect("minimax")
    done = ended(studio, generate(studio, "minimax").json()["video_id"])
    assert done["phase"] == "completed", done
    assert studio.cloud.paths().count("POST /v2/video_generation") == 1
    monkeypatch.setattr(hosted_video_jobs, "_OUT_OF_REACH_S", 0.05)
    studio.cloud.poll_replies = [httpx.Response(502) for _ in range(500)]
    done = ended(studio, generate(studio, "minimax").json()["video_id"])
    assert "lost track" in done["error"] and "may still finish it and charge" in done["error"]


def stop(studio, video_id):
    return studio.client.post(f"{API}/generate/cancel", json = {"video_id": video_id})


@pytest.mark.parametrize("provider_type,can_stop", [("gemini", True), ("openrouter", False)])
def test_stop_cancels_at_the_provider_or_still_saves_the_clip(studio, provider_type, can_stop):
    studio.cloud.finish = False
    connect(provider_type)
    video_id = generate(studio, provider_type).json()["video_id"]
    until(lambda: progress(studio, video_id)["phase"] == "rendering")
    [offered] = {
        m["can_cancel"] for m in studio.client.get(f"{API}/connected-models").json()["models"]
    }
    assert offered is progress(studio, video_id)["can_cancel"] is can_stop
    assert stop(studio, video_id).json() == {"cancelled": True}
    if can_stop:
        done = ended(studio, video_id)
        assert (done["phase"], done["error"]) == ("failed", VIDEO_CANCELLED_MSG)
        assert "POST /v1beta/interactions/job-1/cancel" in studio.cloud.paths()
        assert stop(studio, video_id).status_code == 409
        return
    late = progress(studio, video_id)
    assert (late["active"], late["stopped_late"], late["can_cancel"]) == (True, True, False)
    assert progress(studio)["active"] is False
    [listed] = studio.client.get(f"{API}/queue").json()["running"]
    assert (listed["video_id"], listed["stopped_late"]) == (video_id, True)
    studio.cloud.finish = True
    assert ended(studio, video_id)["video"]["id"] == video_id
    assert orders(studio) == 1


def test_a_provider_that_does_not_answer_a_stop_still_delivers_the_clip(studio, monkeypatch):
    studio.cloud.finish = False
    connect("gemini")
    video_id = generate(studio, "gemini").json()["video_id"]
    until(lambda: progress(studio, video_id)["phase"] == "rendering")
    tried = []

    async def refused(*_args):
        tried.append(1)
        return False

    monkeypatch.setattr(hosted_video_jobs.hosted_videos, "cancel", refused)
    stop(studio, video_id)
    until(lambda: progress(studio, video_id)["stopped_late"])
    assert len(tried) == hosted_video_jobs._STOP_TRIES
    studio.cloud.finish = True
    assert ended(studio, video_id)["phase"] == "completed"


def _polled(
    monkeypatch,
    api,
    answer,
    stop_at = None,
    handle = None,
):
    """The seconds at which Studio asks for one clip, on a clock that only its own waits move."""
    now, asked = 0.0, []
    spec = next(m for models in hosted_videos._MODELS.values() for m in models if m.api == api)
    job = hosted_video_jobs.HostedVideoJob(
        id = "c",
        account_id = "owner",
        spec = spec,
        order = hosted_videos.Order(prompt = "x", duration = 4, ratio = "16:9", choices = {}),
        provider = "P",
        generator = "p/m",
        connect = None,
        handle = handle,
    )

    async def nothing(*_args):
        return None

    async def submit(*_args):
        return "handle", None

    async def poll(*_args):
        asked.append(round(now, 3))
        found = answer(len(asked), now)
        if isinstance(found, Exception):
            raise found
        return hosted_videos.Report(done = found)

    async def pause(_job, seconds):
        nonlocal now
        if stop_at is not None and now + seconds >= stop_at:
            now = stop_at
            job.stop.set()
        else:
            now += seconds

    async def sleep(seconds):
        nonlocal now
        now += seconds

    async def refuse(*_args):
        return False

    clock = SimpleNamespace(**{**vars(time), "monotonic": lambda: now})
    loop = SimpleNamespace(**{**vars(asyncio), "sleep": sleep})
    for name, value in (("time", clock), ("asyncio", loop), ("_pause", pause), ("_keep", nothing)):
        monkeypatch.setattr(hosted_video_jobs, name, value)
    monkeypatch.setattr(hosted_videos, "submit", submit)
    monkeypatch.setattr(hosted_videos, "poll", poll)
    monkeypatch.setattr(hosted_videos, "cancel", refuse)
    monkeypatch.setattr(job, "connect", nothing)
    monkeypatch.setattr(gallery, "get_record", lambda _id: None)
    asyncio.run(hosted_video_jobs._make(job))
    return asked


@pytest.mark.parametrize(
    "api, gap", [("gemini", 5), ("xai", 5), ("vercel", 5), ("minimax", 10), ("zai", 15)]
)
def test_a_clip_is_asked_for_as_often_as_its_provider_says(monkeypatch, api, gap):
    asked = _polled(monkeypatch, api, lambda _count, now: now > 120)
    gaps = [b - a for a, b in zip([0, *asked], asked)]
    assert gaps[0] == 4 and max(gaps) == gap and set(gaps[4:]) == {gap}


def test_openrouter_is_not_asked_more_often_than_before(monkeypatch):
    asked = _polled(monkeypatch, "openrouter", lambda _count, now: now > 60)
    assert asked == [4, 10, 19, 32.5, 47.5, 62.5]


def test_a_clip_followed_after_a_restart_is_asked_for_as_often(monkeypatch):
    asked = _polled(monkeypatch, "gemini", lambda _count, now: now > 30, handle = "h")
    assert asked == [4, 9, 14, 19, 24, 29, 34]


def test_after_too_many_requests_a_clip_keeps_the_longer_waits(monkeypatch):
    busy = hosted_videos.Unreachable("too many requests")
    busy.status = 429
    asked = _polled(monkeypatch, "gemini", lambda count, _now: busy if count == 8 else count >= 12)
    assert [b - a for a, b in zip(asked, asked[1:])] == [5] * 7 + [15] * 4


def test_a_provider_that_fails_is_asked_less_often_until_it_answers(monkeypatch):
    def answer(count, _now):
        return hosted_videos.Unreachable("busy") if 8 <= count < 11 else count >= 13

    asked = _polled(monkeypatch, "gemini", answer)
    assert [b - a for a, b in zip(asked, asked[1:])] == [5] * 7 + [15] * 3 + [5] * 2


def test_the_seconds_until_a_stop_is_given_up_did_not_shrink(monkeypatch):
    late = []
    monkeypatch.setattr(
        hosted_video_jobs, "_too_late", lambda job: late.append(1) or job.stop.clear()
    )
    asked = _polled(monkeypatch, "gemini", lambda _count, _now: bool(late), stop_at = 61)
    after = [at for at in asked if at >= 61][: hosted_video_jobs._STOP_TRIES]
    assert after == [61, 76, 91, 106]


def test_a_clip_stopped_too_late_is_still_known_as_that_after_a_restart(studio, monkeypatch):
    studio.cloud.finish = False
    connect("openrouter")
    video_id = generate(studio, "openrouter", continued_from = "before").json()["video_id"]
    until(lambda: progress(studio, video_id)["phase"] == "rendering")
    stop(studio, video_id)
    restart(studio, monkeypatch)
    assert (
        progress(studio)["active"] is False and progress(studio, video_id)["stopped_late"] is True
    )
    studio.cloud.finish = True
    done = ended(studio, video_id)
    assert done["phase"] == "completed" and orders(studio) == 1
    assert done["video"]["continued_from"] == "before"


def orders(studio) -> int:
    return studio.cloud.paths().count("POST /api/v1/videos")


def test_three_clips_run_at_once_the_rest_wait_and_each_is_ordered_once(studio, monkeypatch):
    monkeypatch.setattr(hosted_video_jobs, "MAX_WAITING", 2)
    studio.cloud.finish = False
    connect("openrouter")
    answers = [generate(studio, "openrouter").json() for _ in range(5)]
    assert [a["status"] for a in answers] == ["started"] * 3 + ["queued"] * 2
    assert generate(studio, "openrouter").status_code == 429
    ids = [a["video_id"] for a in answers]
    until(lambda: orders(studio) == 3)
    queue = studio.client.get(f"{API}/queue").json()
    assert [j["video_id"] for j in queue["running"]] == ids[:3]
    assert [(j["video_id"], j["queue_position"]) for j in queue["jobs"]] == [
        (ids[3], 1),
        (ids[4], 2),
    ]
    for dropped in (ids[4], ids[1]):
        studio.client.post(f"{API}/generate/cancel", json = {"video_id": dropped})
    assert ended(studio, ids[4])["error"] == VIDEO_CANCELLED_MSG
    until(lambda: orders(studio) == 4)
    studio.cloud.finish = True
    phases = [ended(studio, video_id)["phase"] for video_id in ids]
    assert phases == ["completed"] * 4 + ["failed"]
    assert orders(studio) == 4


def store(studio, account = OWNER) -> Path:
    return run_as(account, storage_roots.workspace_root) / "cloud_clips"


def kept(studio, account = OWNER) -> list[Path]:
    return sorted(store(studio, account).glob("*.json"))


def restart(
    studio,
    monkeypatch,
    resume = True,
):
    for job in [j for jobs in hosted_video_jobs._jobs.values() for j in jobs]:
        studio.client.portal.call(job.task.cancel)
    until(lambda: all(j.task.done() for js in hosted_video_jobs._jobs.values() for j in js))
    monkeypatch.setattr(hosted_video_jobs, "_jobs", {})
    monkeypatch.setattr(video_routes, "_named_answers", {})
    monkeypatch.setattr(hosted_video_jobs, "_read", set())
    monkeypatch.setattr(gallery, "_continued", {})
    if resume:
        studio.client.portal.call(video_routes.resume_cloud_videos)


def test_a_restart_follows_ordered_clips_and_never_orders_waiting_ones(studio, monkeypatch):
    monkeypatch.setattr(hosted_video_jobs, "MAX_RUNNING", 2)
    studio.cloud.finish = False
    connect("openrouter")
    given = {"first_frame": frame(), "request_id": "request-1"}
    ids = [generate(studio, "openrouter", **given).json()["video_id"]]
    ids += [generate(studio, "openrouter").json()["video_id"] for _ in range(2)]
    until(lambda: progress(studio, ids[1])["phase"] == "rendering" and orders(studio) == 2)
    text = "".join(path.read_text() for path in kept(studio))
    assert KEY not in text and "base64" not in text and len(text) < 4000
    restart(studio, monkeypatch)
    assert {j["video_id"] for j in studio.client.get(f"{API}/queue").json()["running"]} == set(
        ids[:2]
    )
    assert "nothing was charged" in progress(studio, ids[2])["error"]
    assert generate(studio, "openrouter", **given).json()["video_id"] == ids[0]
    studio.cloud.finish = True
    done = ended(studio, ids[0])
    assert done["phase"] == "completed" and done["video"]["conditioning"] == "i2va"
    assert ended(studio, ids[1])["phase"] == "completed"
    assert orders(studio) == 2 and not kept(studio)


def test_a_restart_in_the_middle_of_an_order_says_it_may_be_charged(studio, monkeypatch):
    connect("openrouter")
    entered = threading.Event()

    async def never(*_):
        entered.set()
        await asyncio.sleep(60)

    monkeypatch.setattr(hosted_videos, "submit", never)
    video_id = generate(studio, "openrouter").json()["video_id"]
    assert entered.wait(5)
    restart(studio, monkeypatch)
    error = progress(studio, video_id)["error"]
    assert "My openrouter may have taken the order" in error and not kept(studio)


def test_a_restart_copes_with_a_removed_provider_a_saved_clip_and_a_broken_file(
    studio, monkeypatch
):
    studio.cloud.finish = False
    connect("openrouter")
    video_id = generate(studio, "openrouter").json()["video_id"]
    until(lambda: progress(studio, video_id)["phase"] == "rendering")
    [record] = kept(studio)
    text = record.read_text()
    providers_db.delete_provider("p-openrouter")
    restart(studio, monkeypatch)
    error = ended(studio, video_id)["error"]
    assert "no longer connected" in error and "still be in your My openrouter account" in error
    record.unlink()

    connect("openrouter")
    studio.cloud.finish = True
    done = ended(studio, generate(studio, "openrouter").json()["video_id"])["video"]
    record.with_name(f"{done['id']}.json").write_text(text.replace(video_id, done["id"]))
    sent = len(studio.cloud.sent)
    restart(studio, monkeypatch)
    assert ended(studio, done["id"])["video"]["id"] == done["id"]
    assert len(studio.cloud.sent) == sent

    record.write_text("{not json")
    restart(studio, monkeypatch)
    assert studio.client.get(f"{API}/queue").json()["running"] == []
    assert not record.exists() and record.with_suffix(".unreadable").exists()


def test_nothing_is_ordered_when_the_order_cannot_be_kept(studio, monkeypatch):
    connect("openrouter")

    def full(*_, **__):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("utils.image_files.atomic_write_bytes", full)
    done = ended(studio, generate(studio, "openrouter").json()["video_id"])
    assert "was not ordered" in done["error"] and studio.cloud.sent == []


def test_a_request_sent_again_returns_the_clip_it_started(studio):
    studio.cloud.finish = False
    connect("openrouter")
    first = generate(studio, "openrouter", request_id = "request-1").json()
    assert generate(studio, "openrouter", request_id = "request-1").json() == first
    assert generate(studio, "openrouter", request_id = "request-2").json() != first
    until(lambda: orders(studio) == 2)
    refused = {"request_id": "request-3", "duration_s": 99}
    assert generate(studio, "openrouter", **refused).status_code == 400
    assert generate(studio, "openrouter", request_id = "request-3").status_code == 200
    studio.backend.loaded = True
    studio.backend.gate.clear()
    local = {"prompt": "local", "request_id": "request-4"}
    here = [studio.client.post(f"{API}/generate", json = local).json() for _ in range(2)]
    assert here[0] == here[1] and here[0]["status"] == "started"
    studio.client.post(f"{API}/generate/cancel", json = {"video_id": here[0]["video_id"]})
    until(lambda: not studio.backend.generate_progress()["active"])


def test_removing_an_account_stops_its_clips_and_leaves_no_folder(studio, monkeypatch):
    monkeypatch.setattr(policy, "installation_is_multi_user", lambda: True)
    monkeypatch.setattr(gallery, "gallery_dir", lambda: storage_roots.workspace_root() / "videos")
    studio.cloud.finish = False
    connect("gemini", models = [MODELS["gemini"]], shared = True)
    studio.account = ALICE
    folder = store(studio, ALICE).parent
    folder.mkdir(parents = True)
    ids = [generate(studio, "gemini").json()["video_id"] for _ in range(4)]
    until(lambda: all(progress(studio, i)["phase"] == "rendering" for i in ids[:3]))
    assert len(kept(studio, ALICE)) == 4
    assert hosted_video_jobs.stop_account(ALICE.account_id) is False
    assert not kept(studio, ALICE)
    folder.rename(folder.with_name("retired"))
    studio.cloud.finish = True
    until(lambda: studio.cloud.paths().count("POST /v1beta/interactions/job-1/cancel") == 3)
    assert studio.cloud.paths().count("POST /v1beta/interactions") == 3
    until(lambda: all(j.task.done() for j in hosted_video_jobs._jobs[ALICE.account_id]))
    assert not folder.exists()


def test_an_account_turned_off_and_on_again_gets_the_clip_it_paid_for(studio):
    studio.cloud.finish = False
    connect("openrouter")
    ids = [generate(studio, "openrouter").json()["video_id"] for _ in range(4)]
    until(lambda: all(progress(studio, i)["phase"] == "rendering" for i in ids[:3]))
    assert hosted_video_jobs.stop_account(OWNER.account_id, keep = True) is False
    assert len(kept(studio)) == 3
    studio.cloud.finish = True
    until(lambda: not list(store(studio).glob("*.lock")))
    studio.client.get(f"{API}/connected-models")
    assert {ended(studio, i)["phase"] for i in ids[:3]} == {"completed"}
    assert orders(studio) == 3


def test_prices_come_from_what_openrouter_publishes(studio):
    veo = {"duration_seconds_with_audio": "0.40", "duration_seconds_with_audio_4k": "0.60"}
    rows = {
        "google/veo-3.1": {**veo, "duration_seconds_without_audio": "0.20"},
        "x-ai/grok-imagine-video-1.5": {"cents_per_video_output_second_720p": "14"},
        "runway/gen-4.5": {"cents_per_second_output": "12"},
        "bytedance/seedance-2.6": {"video_tokens": "0.0000117"},
    }
    studio.cloud.prices = {"data": [{"id": k, "pricing_skus": v} for k, v in rows.items()]}
    connect("openrouter")
    listed = studio.client.get(f"{API}/connected-models").json()["models"]
    prices = {m["id"]: m["second_prices"] for m in listed}
    assert prices["google/veo-3.1"]["720p|on"] == prices["google/veo-3.1"]["1080p|on"] == 0.4
    assert prices["google/veo-3.1"]["4K|on"] == 0.6 and prices["google/veo-3.1"]["720p|off"] == 0.2
    assert prices["x-ai/grok-imagine-video-1.5"] == {"720p|on": 0.14, "720p|off": 0.14}
    assert prices["runway/gen-4.5"] == {"720p|on": 0.12}
    assert prices["bytedance/seedance-2.6"] == prices["alibaba/wan-3.0"] == {}


@pytest.mark.parametrize("damaged", [False, True])
def test_a_full_disk_or_a_broken_file_says_the_clip_was_made(studio, monkeypatch, damaged):
    connect("minimax")
    studio.cloud.clip = b"not a video"
    if damaged:
        # It opens, but its stream has no decoder and so no width.
        data = bytearray(CLIP)
        data[data.index(b"hdlr") - 4] = 0xFF
        studio.cloud.clip = bytes(data)
    done = ended(studio, generate(studio, "minimax").json()["video_id"])
    assert "My minimax made this clip, but Studio could not download it" in done["error"]
    downloads = [r for r in studio.cloud.sent if r.url.host == "203.0.113.7"]
    assert len(downloads) == hosted_video_jobs._READ_TRIES

    async def full(*_):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(hosted_videos, "fetch", full)
    done = ended(studio, generate(studio, "minimax").json()["video_id"])
    assert "My minimax made this clip" in done["error"] and "free disk space" in done["error"]


def test_a_cloud_clip_and_a_local_render_go_side_by_side(studio):
    studio.backend.loaded = True
    studio.backend.gate.clear()
    connect("openrouter")
    local = studio.client.post(f"{API}/generate", json = {"prompt": "local"}).json()
    remote = generate(studio, "openrouter").json()
    assert (local["status"], remote["status"]) == ("started", "started")
    assert ended(studio, remote["video_id"])["phase"] == "completed"
    seen = progress(studio)
    assert (seen["video_id"], seen["active"]) == (local["video_id"], True)
    assert studio.client.post(f"{API}/generate/cancel").json() == {"cancelled": True}
    until(lambda: not studio.backend.generate_progress()["active"])


def _offered(studio):
    models = studio.client.get(f"{API}/connected-models").json()["models"]
    return {(m["provider_id"], m["id"]) for m in models}


def test_the_listing_needs_a_key_and_the_providers_own_address(studio):
    connect("openrouter", key = None)
    connect("xai", base_url = "https://proxy.example/v1")
    connect("gemini")
    assert {provider for provider, _ in _offered(studio)} == {"p-gemini"}
    studio.client.headers["Authorization"] = f"Bearer {API_KEY_PREFIX}key"
    assert _offered(studio) == set()
    assert generate(studio, "gemini").status_code == 403
    assert studio.cloud.sent == []


def test_a_shared_connection_offers_only_its_listed_models(studio, monkeypatch):
    monkeypatch.setattr(policy, "installation_is_multi_user", lambda: True)
    allowed = "google/veo-3.1"
    provider_id = connect("openrouter", models = [allowed], shared = True)
    assert len(_offered(studio)) > 1
    studio.account = ALICE
    assert _offered(studio) == {(provider_id, allowed)}
    assert generate(studio, "openrouter").status_code == 403
    video_id = generate(studio, "openrouter", allowed).json()["video_id"]
    assert ended(studio, video_id)["phase"] == "completed"
    studio.account = OWNER
    assert progress(studio, video_id)["video"] is None
    assert studio.client.get(f"{API}/queue").json()["running"] == []


def test_another_account_cannot_see_or_stop_a_cloud_clip(studio):
    studio.cloud.finish = False
    connect("openrouter")
    video_id = generate(studio, "openrouter").json()["video_id"]
    studio.account = ALICE
    assert generate(studio, "openrouter").status_code == 404
    assert progress(studio)["video_id"] is None
    stop = studio.client.post(f"{API}/generate/cancel", json = {"video_id": video_id})
    assert stop.status_code == 409
    studio.account = OWNER
    assert progress(studio, video_id)["active"] is True
    assert studio.client.post(f"{API}/generate/cancel").json() == {"cancelled": True}
    assert progress(studio, video_id)["stopped_late"] is True


def test_a_connection_removed_while_a_clip_waits_is_not_used(studio, monkeypatch):
    monkeypatch.setattr(hosted_video_jobs, "MAX_RUNNING", 1)
    studio.cloud.finish = False
    connect("openrouter")
    first, second = (generate(studio, "openrouter").json()["video_id"] for _ in range(2))
    until(lambda: progress(studio, first)["phase"] == "rendering")
    providers_db.delete_provider("p-openrouter")
    studio.cloud.finish = True
    ended(studio, first)
    assert "no longer connected" in ended(studio, second)["error"]
    assert studio.cloud.paths().count("POST /api/v1/videos") == 1


def test_bad_requests_are_refused_without_a_call(studio):
    connect("openrouter")
    for bad in (
        {"model": "no/such-model"},
        {"duration_s": 99},
        {"negative_prompt": "x"},
        {"reference_images": ["AAAA"]},
        {"generator": "unsloth/some-model"},
    ):
        assert generate(studio, "openrouter", **bad).status_code == 400, bad
    assert studio.cloud.sent == []


def _fetch(
    cloud,
    url,
    tmp_path,
    provider = "xai",
):
    client = ExternalProviderClient(
        provider_type = provider, base_url = get_base_url(provider), api_key = KEY
    )
    dest = tmp_path / "clip.mp4"
    report = hosted_videos.Report(done = True, url = url)
    asyncio.run(hosted_videos.fetch(client, spec_of(provider), report, dest))
    return dest.read_bytes()


def test_a_signed_link_on_the_providers_own_host_goes_without_the_key(cloud, tmp_path):
    link = "https://ai-gateway.vercel.sh/v4/ai/video-model/content?token=signed"
    assert _fetch(cloud, link, tmp_path, "vercel") == CLIP
    assert all(KEY not in v for r in cloud.sent for v in r.headers.values())


def test_redirects_are_followed_without_the_key(cloud, tmp_path):
    cloud.file_replies = [
        httpx.Response(302, headers = {"location": "https://other.example/x.mp4"}),
        httpx.Response(200, content = b"clip"),
    ]
    assert _fetch(cloud, LINK, tmp_path) == b"clip"
    assert [r.headers["host"] for r in cloud.sent] == ["files.example-cdn.com", "other.example"]
    assert {r.url.host for r in cloud.sent} == {"203.0.113.7"}
    assert cloud.sent[1].extensions["sni_hostname"] == "other.example"
    assert all(KEY not in v for r in cloud.sent for v in r.headers.values())


@pytest.mark.parametrize(
    "link",
    [
        "http://files.example-cdn.com/x.mp4",
        "https://127.0.0.1/x.mp4",
        "https://localhost:8888/x.mp4",
        "https://user:pw@files.example-cdn.com/x.mp4",
        "file:///etc/passwd",
        "https://[bad",
    ],
)
def test_a_link_to_a_private_or_odd_address_is_not_opened(cloud, tmp_path, link):
    for first in (link, LINK):
        cloud.file_replies = [httpx.Response(302, headers = {"location": link}) for _ in range(6)]
        with pytest.raises(hosted_videos.HostedVideoError):
            _fetch(cloud, first, tmp_path)
    assert all(r.headers["host"] == "files.example-cdn.com" for r in cloud.sent)


def test_an_endless_download_or_redirect_is_stopped(cloud, tmp_path, monkeypatch):
    monkeypatch.setattr(hosted_videos, "CLIP_MAX_BYTES", 10)
    with pytest.raises(hosted_videos.HostedVideoError, match = "too large"):
        _fetch(cloud, LINK, tmp_path)
    cloud.file_replies = [httpx.Response(302, headers = {"location": LINK}) for _ in range(9)]
    with pytest.raises(hosted_videos.HostedVideoError, match = "too many times"):
        _fetch(cloud, LINK, tmp_path)


def test_a_paid_clip_that_could_not_be_fetched_is_fetched_after_a_restart(studio, monkeypatch):
    connect("openrouter")
    real = hosted_videos.fetch

    async def full(*_):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(hosted_videos, "fetch", full)
    video_id = generate(studio, "openrouter").json()["video_id"]
    error = ended(studio, video_id)["error"]
    assert "free disk space" in error and "restart Studio" in error
    monkeypatch.setattr(hosted_videos, "fetch", real)
    restart(studio, monkeypatch)
    assert ended(studio, video_id)["phase"] == "completed"
    assert orders(studio) == 1 and not kept(studio)


def test_try_again_fetches_a_paid_clip_once_and_orders_nothing(studio, monkeypatch):
    connect("openrouter")
    real, fetches = hosted_videos.fetch, []

    async def full(*_):
        raise OSError(28, "No space left on device")

    async def counted(*args):
        fetches.append(1)
        await real(*args)

    def again(video_id):
        return studio.client.post(f"{API}/generate/fetch-again", json = {"video_id": video_id})

    monkeypatch.setattr(hosted_videos, "fetch", full)
    given = {"seed": 7, "first_frame": frame()}
    video_id = generate(studio, "openrouter", **given).json()["video_id"]
    failed = ended(studio, video_id)
    assert failed["can_fetch_again"] and "try again" in failed["error"]
    assert again(video_id).status_code == 200
    assert "free disk space" in ended(studio, video_id)["error"]

    asked = orders(studio)
    monkeypatch.setattr(hosted_videos, "fetch", counted)
    assert [again(video_id).status_code for _ in range(3)] == [200] * 3
    done = ended(studio, video_id)
    assert done["phase"] == "completed" and not done["can_fetch_again"]
    assert (done["video"]["conditioning"], done["video"]["seed"]) == ("i2va", 7)
    assert again(video_id).status_code == 409
    assert fetches == [1] and orders(studio) == asked == 1 and not kept(studio)


def test_try_again_is_only_for_a_clip_that_was_paid_for(studio, monkeypatch):
    connect("openrouter")
    studio.cloud.fail = "no capacity"
    video_id = generate(studio, "openrouter").json()["video_id"]
    assert not ended(studio, video_id)["can_fetch_again"]
    url = f"{API}/generate/fetch-again"
    assert studio.client.post(url, json = {"video_id": video_id}).status_code == 409
    assert studio.client.post(url, json = {"video_id": "unknown"}).status_code == 409
    studio.account = ALICE
    monkeypatch.setattr(policy, "installation_is_multi_user", lambda: True)
    assert studio.client.post(url, json = {"video_id": video_id}).status_code == 409
    assert orders(studio) == 1


def test_a_clip_that_finished_before_the_stop_reached_the_provider_is_kept(studio):
    studio.cloud.finish = False
    connect("openrouter")
    video_id = generate(studio, "openrouter").json()["video_id"]
    until(lambda: progress(studio, video_id)["phase"] == "rendering")
    job = hosted_video_jobs.get(OWNER.account_id, video_id)

    def finish_and_stop():
        studio.cloud.finish = True
        job.stop.set()

    studio.client.portal.call(finish_and_stop)
    assert ended(studio, video_id)["phase"] == "completed"


def test_an_order_before_the_restart_was_read_neither_loses_nor_repeats_a_clip(studio, monkeypatch):
    studio.cloud.finish = False
    connect("openrouter")
    ids = [
        generate(studio, "openrouter", request_id = f"request-{n}").json()["video_id"]
        for n in range(2)
    ]
    until(lambda: all(progress(studio, i)["phase"] == "rendering" for i in ids))
    restart(studio, monkeypatch, resume = False)
    assert generate(studio, "openrouter", request_id = "request-1").json()["video_id"] == ids[1]
    third = generate(studio, "openrouter").json()["video_id"]
    until(lambda: progress(studio, third)["phase"] == "rendering")
    assert orders(studio) == 3
    studio.cloud.finish = True
    assert {ended(studio, i)["phase"] for i in (*ids, third)} == {"completed"}


def test_a_request_sent_again_after_its_clip_was_saved_and_studio_restarted_orders_nothing(
    studio, monkeypatch
):
    connect("openrouter")
    given = {"request_id": "request-1"}
    video_id = generate(studio, "openrouter", **given).json()["video_id"]
    assert ended(studio, video_id)["phase"] == "completed"
    restart(studio, monkeypatch)
    again = generate(studio, "openrouter", **given).json()
    assert again["video_id"] == video_id and orders(studio) == 1
    assert ended(studio, video_id)["video"]["id"] == video_id
    studio.account = ALICE
    monkeypatch.setattr(policy, "installation_is_multi_user", lambda: True)
    assert generate(studio, "openrouter", **given).status_code == 404


def test_a_second_studio_on_the_same_folder_leaves_the_clips_of_the_first_alone(
    studio, monkeypatch
):
    monkeypatch.setattr(hosted_video_jobs, "MAX_RUNNING", 1)
    studio.cloud.finish = False
    connect("openrouter")
    ids = [generate(studio, "openrouter").json()["video_id"] for _ in range(2)]
    until(lambda: progress(studio, ids[0])["phase"] == "rendering")
    first = hosted_video_jobs._jobs
    monkeypatch.setattr(hosted_video_jobs, "_jobs", {})
    studio.client.portal.call(video_routes.resume_cloud_videos)
    assert hosted_video_jobs._jobs.get(OWNER.account_id, []) == []
    monkeypatch.setattr(hosted_video_jobs, "_jobs", first)
    assert len(kept(studio)) == 2


def test_an_odd_answer_never_ends_a_paid_clip(studio):
    odd = [httpx.Response(200), httpx.Response(200, json = {"steps": 5, "status": "completed"})]
    studio.cloud.poll_replies = odd
    connect("gemini")
    assert ended(studio, generate(studio, "gemini").json()["video_id"])["phase"] == "completed"


def test_a_replaced_key_is_used_for_a_clip_already_ordered(studio):
    connect("openrouter")
    studio.cloud.finish = False
    video_id = generate(studio, "openrouter").json()["video_id"]
    until(lambda: progress(studio, video_id)["phase"] == "rendering")
    studio.cloud.good_key = "sk-new"
    run_as(OWNER, credential_secrets.save_provider_api_key, "p-openrouter", "sk-new")
    studio.cloud.finish = True
    assert ended(studio, video_id)["phase"] == "completed"


def test_hours_asleep_do_not_count_as_waiting(studio, monkeypatch):
    connect("openrouter")
    studio.cloud.finish = False
    video_id = generate(studio, "openrouter").json()["video_id"]
    until(lambda: progress(studio, video_id)["phase"] == "rendering")
    slept = time.monotonic
    monkeypatch.setattr(
        hosted_video_jobs,
        "time",
        SimpleNamespace(**{**vars(time), "monotonic": lambda: slept() + 9e4}),
    )
    studio.cloud.poll_replies = [httpx.Response(502) for _ in range(3)]
    until(lambda: not studio.cloud.poll_replies)
    studio.cloud.finish = True
    assert ended(studio, video_id)["phase"] == "completed"


def test_closing_studio_waits_for_the_answer_to_an_order(studio, monkeypatch):
    monkeypatch.setattr(hosted_video_jobs, "MAX_RUNNING", 1)
    connect("openrouter")
    studio.cloud.finish = False
    real, entered = hosted_videos.submit, threading.Event()

    async def slow(*given):
        entered.set()
        await asyncio.sleep(0.3)
        return await real(*given)

    monkeypatch.setattr(hosted_videos, "submit", slow)
    ids = [generate(studio, "openrouter").json()["video_id"] for _ in range(2)]
    assert entered.wait(5)
    studio.client.portal.call(hosted_video_jobs.before_exit, 5.0)
    restart(studio, monkeypatch)
    studio.cloud.finish = True
    assert ended(studio, ids[0])["phase"] == "completed"
    assert "nothing was charged" in progress(studio, ids[1])["error"]
    assert orders(studio) == 1


def test_a_clip_that_failed_while_no_page_was_open_is_named_once(studio, monkeypatch):
    connect("openrouter")
    studio.cloud.fail = "no capacity"
    video_id = generate(studio, "openrouter").json()["video_id"]

    def unseen():
        return [c["video_id"] for c in studio.client.get(f"{API}/queue").json()["failed_unseen"]]

    until(lambda: unseen() == [video_id])
    assert "no capacity" in progress(studio, video_id)["error"]
    assert unseen() == []
