# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import sys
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
        self.file_replies: list = []

    def bodies(self):
        return [json.loads(r.content) for r in self.sent if r.method == "POST" and r.content]

    def paths(self):
        return [f"{r.method} {r.url.raw_path.decode()}" for r in self.sent]

    def provider(self, request):
        self.sent.append(request)
        path = request.url.path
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
    return fake


@pytest.fixture
def studio(cloud, monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    for module in (credential_secrets, providers_db, studio_db):
        monkeypatch.setattr(module, "_schema_ready", set(), raising = False)
    monkeypatch.setattr(
        credential_secrets, "get_or_create_credential_encryption_key", lambda: b"k" * 32
    )
    monkeypatch.setattr(video_routes, "_queued_account_active", lambda account: True)
    monkeypatch.setattr(video_routes, "_VIDEO_QUEUE", [])
    monkeypatch.setattr(video_routes, "_jobs", {})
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
        (VEO, {"duration": 6.5}, "not 6.5"),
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
    Image.new("RGB", (64, 32)).save(buf, format = "JPEG", exif = turned)
    upright = order(spec_of("xai"), first_frame = base64.b64encode(buf.getvalue()).decode())
    assert Image.open(io.BytesIO(upright.first_frame)).size == (32, 64)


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
        (401, {"error": {"message": f"Incorrect API key {KEY}"}}, r"Incorrect API key \[key\]"),
        (403, None, "refused the API key"),
        (402, {}, "more credit"),
        (429, {}, "limit was reached. Try again later.$"),
        (400, {"code": 1210, "message": "bad size"}, "bad size"),
        (500, {}, "HTTP 500.*not sent again.*may still charge"),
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


@pytest.mark.parametrize("provider_type,says", [("gemini", None), ("openrouter", "charge you")])
def test_stop_cancels_at_the_provider_or_says_it_cannot(studio, provider_type, says):
    studio.cloud.finish = False
    connect(provider_type)
    video_id = generate(studio, provider_type).json()["video_id"]
    until(lambda: progress(studio, video_id)["phase"] == "rendering")
    answer = studio.client.post(f"{API}/generate/cancel", json = {"video_id": video_id})
    assert answer.json() == {"cancelled": True}
    done = ended(studio, video_id)
    assert done["phase"] == "failed"
    if says is None:
        assert done["error"] == VIDEO_CANCELLED_MSG
        assert "POST /v1beta/interactions/job-1/cancel" in studio.cloud.paths()
    else:
        assert says in done["error"] and "My openrouter" in done["error"]
    assert (
        studio.client.post(f"{API}/generate/cancel", json = {"video_id": video_id}).status_code == 409
    )


def test_clips_wait_their_turn_and_a_waiting_one_can_be_dropped(studio, monkeypatch):
    monkeypatch.setattr(hosted_video_jobs, "MAX_WAITING", 2)
    studio.cloud.finish = False
    connect("openrouter")
    first, second, third = (generate(studio, "openrouter").json() for _ in range(3))
    assert [j["status"] for j in (first, second, third)] == ["started", "queued", "queued"]
    assert generate(studio, "openrouter").status_code == 429
    queue = studio.client.get(f"{API}/queue").json()
    assert [j["video_id"] for j in queue["running"]] == [first["video_id"]]
    assert [(j["video_id"], j["queue_position"]) for j in queue["jobs"]] == [
        (second["video_id"], 1),
        (third["video_id"], 2),
    ]
    dropped = {"video_id": second["video_id"]}
    assert studio.client.post(f"{API}/generate/cancel", json = dropped).json()["cancelled"]
    assert progress(studio, second["video_id"])["error"] == VIDEO_CANCELLED_MSG
    studio.cloud.finish = True
    for job in (first, third):
        assert ended(studio, job["video_id"])["phase"] == "completed"
    assert studio.cloud.paths().count("POST /api/v1/videos") == 2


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
    studio.client.post(f"{API}/generate/cancel")
    assert "stopped following" in ended(studio, video_id)["error"]


def test_a_connection_removed_while_a_clip_waits_is_not_used(studio):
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


def _fetch(cloud, url, tmp_path):
    client = ExternalProviderClient(provider_type = "xai", base_url = get_base_url("xai"), api_key = KEY)
    dest = tmp_path / "clip.mp4"
    report = hosted_videos.Report(done = True, url = url)
    asyncio.run(hosted_videos.fetch(client, spec_of("xai"), report, dest))
    return dest.read_bytes()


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
