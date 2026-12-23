# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import os
import types

import pytest

huggingface_hub = pytest.importorskip("huggingface_hub")
if getattr(huggingface_hub, "set_client_factory", None) is None:  # pragma: no cover
    pytest.skip(reason = "needs huggingface_hub's httpx client", allow_module_level = True)
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402
from huggingface_hub.utils import _http as _hub_http  # noqa: E402

from core.inference import hub_reachability, hub_replay  # noqa: E402
from models.inference import DiffusionLoadRequest  # noqa: E402
from utils.account_context import OWNER, AccountContext, account_thread, run_as  # noqa: E402

httpx = getattr(_hub_http, "httpx2", None) or getattr(_hub_http, "httpx")

REPO, FILE = "org/model", "denoiser.safetensors"
OLD, NEW = "a" * 40, "b" * 40


def _use_endpoint(monkeypatch, endpoint):
    constants = huggingface_hub.constants
    monkeypatch.setattr(constants, "ENDPOINT", endpoint)
    template = endpoint + "/{repo_id}/resolve/{revision}/{filename}"
    monkeypatch.setattr(constants, "HUGGINGFACE_CO_URL_TEMPLATE", template)


@pytest.fixture
def hub(monkeypatch, tmp_path):
    state = types.SimpleNamespace(
        sha = OLD,
        etag = "e" * 64,
        status = 200,
        access = 200,
        down = False,
        seen = [],
        cache = tmp_path / "hub",
    )

    def handler(request):
        state.seen.append(f"{request.method} {request.url.path}")
        if state.down:
            raise httpx.ConnectError("name lookup failed", request = request)
        if state.status != 200:
            return httpx.Response(state.status, json = {}, request = request)
        if request.url.path.endswith("/auth-check"):
            return httpx.Response(state.access, json = {}, request = request)
        if request.method == "HEAD":
            headers = {
                "x-repo-commit": state.sha,
                "etag": f'"{state.etag}"',
                "content-length": "4",
                "set-cookie": "session=1",
            }
            return httpx.Response(200, headers = headers, request = request)
        body = {
            "id": REPO,
            "sha": state.sha,
            "gated": False,
            "siblings": [{"rfilename": FILE, "size": 4}],
        }
        return httpx.Response(200, json = body, request = request)

    entry = state.cache / "models--org--model"
    (entry / "refs").mkdir(parents = True)
    (entry / "blobs").mkdir()
    (entry / "refs" / "main").write_text(OLD)
    (entry / "blobs" / state.etag).write_bytes(b"data")
    state.file = entry / "snapshots" / OLD / FILE
    state.file.parent.mkdir(parents = True)
    state.file.write_bytes(b"data")
    state.ref = entry / "refs" / "main"

    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", hub_replay.ENV):
        monkeypatch.delenv(name, raising = False)
    _use_endpoint(monkeypatch, "https://huggingface.co")
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_DISABLE_TELEMETRY", True)
    monkeypatch.setattr(hub_replay, "_records_dir", lambda: tmp_path / "records")
    monkeypatch.setattr(hub_replay, "_hub_caches", lambda: state.roots)
    monkeypatch.setattr(hub_replay, "_active", None)
    # The check has its own tests; here it would race the counts.
    monkeypatch.setattr(hub_replay, "_check_later", lambda session: state.checks.append(session))
    state.checks = []
    state.roots = [state.cache]
    hub_reachability._UNREACHABLE.clear()
    huggingface_hub.set_client_factory(lambda: httpx.Client(transport = httpx.MockTransport(handler)))
    try:
        yield state
    finally:
        huggingface_hub.set_client_factory(_hub_http.default_client_factory)
        hub_reachability._UNREACHABLE.clear()


class _Backend:
    def __init__(
        self,
        cache,
        fails = False,
    ):
        self._loading, self._state = object(), None
        self.cache, self.fails, self.listing, self.path = cache, fails, None, None

    def begin_load(self):
        worker = account_thread(target = hub_replay.carry(self._run_load))
        worker.start()
        worker.join()

    def _run_load(self, **kwargs):
        self.listing = hub_reachability.model_info(HfApi(), REPO, files_metadata = True, token = None)
        self.path = hf_hub_download(REPO, FILE, cache_dir = str(self.cache))
        if self.fails:
            return
        self._loading, self._state = None, object()


def _load(
    hub,
    fails = False,
    **settings,
):
    request = DiffusionLoadRequest(**{"model_path": REPO, "model_kind": "pipeline", **settings})
    backend = _Backend(hub.cache, fails)
    hub.seen.clear()
    with hub_replay.load_request("image", request):
        backend.begin_load()
    assert hub_replay._active is None
    return backend, len(hub.seen)


def test_the_second_load_asks_nothing_and_sees_the_same_answers(hub):
    first, asked = _load(hub)
    assert asked == 2
    hub.down = True
    second, asked = _load(hub)
    assert asked == 0
    assert second.path == first.path
    for name in ("sha", "gated"):
        assert getattr(second.listing, name) == getattr(first.listing, name)
    assert [(s.rfilename, s.size) for s in second.listing.siblings] == [(FILE, 4)]
    assert len(hub.checks) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"transformer_quant": "fp8"},
        {"hf_token": "hf_other"},
    ],
)
def test_other_settings_or_another_token_go_online(hub, change):
    _load(hub)
    assert _load(hub, **change)[1] == 2


def test_a_deleted_file_goes_online(hub):
    _load(hub)
    hub.file.unlink()
    assert _load(hub)[1] >= 2


def test_an_update_from_the_hub_page_goes_online(hub):
    _load(hub)
    hub.ref.write_text(NEW)
    assert _load(hub)[1] == 2


def test_a_mirror_under_a_path_is_replayed_and_checked(hub, monkeypatch):
    _load(hub)
    _use_endpoint(monkeypatch, "https://mirror.example/repository/huggingface")
    assert _load(hub)[1] == 2  # another address, another record
    assert all(" /repository/huggingface/" in seen for seen in hub.seen)
    assert _load(hub)[1] == 0
    hub.sha = NEW
    hub_replay.check_for_updates(hub.checks[-1])
    hub.sha = OLD
    assert _load(hub)[1] == 2


@pytest.mark.parametrize("change", ["update", "delete"])
def test_a_change_in_huggingface_hubs_own_cache_goes_online(hub, change):
    hub.roots = [hub.cache.parent / "active", hub.cache]  # the files are only in the second
    _load(hub)
    assert _load(hub)[1] == 0
    hub.ref.write_text(NEW) if change == "update" else hub.file.unlink()
    assert _load(hub)[1] >= 2


def test_the_roots_are_the_active_and_the_library_cache(monkeypatch, tmp_path):
    from utils import hf_cache_settings

    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: str(tmp_path / "a"))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path / "b"))
    assert hub_replay._hub_caches() == [tmp_path / "a", tmp_path / "b"]
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path / "a"))
    assert hub_replay._hub_caches() == [tmp_path / "a"]


def test_a_new_studio_version_goes_online(hub, monkeypatch):
    _load(hub)
    monkeypatch.setattr(hub_replay, "_build_stamp", lambda: "another build")
    assert _load(hub)[1] == 2


def test_a_failed_load_is_not_recorded_and_drops_an_old_record(hub):
    _load(hub, fails = True)
    assert _load(hub)[1] == 2
    assert _load(hub)[1] == 0
    _load(hub, fails = True)
    assert _load(hub)[1] == 2


def test_a_refused_request_ends_its_session(hub):
    with pytest.raises(ValueError):
        with hub_replay.load_request("image", DiffusionLoadRequest(model_path = REPO)):
            raise ValueError("refused")
    assert hub_replay._active is None


def test_the_switch_and_a_managed_account_always_ask(hub, monkeypatch):
    _load(hub)
    monkeypatch.setenv(hub_replay.ENV, "0")
    assert _load(hub)[1] == 2
    monkeypatch.delenv(hub_replay.ENV)
    from hub.services.models import account_access

    monkeypatch.setattr(account_access, "managed_account", lambda: object())
    assert _load(hub)[1] == 2


def test_requests_outside_a_load_are_never_replayed(hub):
    _load(hub)
    hub.seen.clear()
    assert HfApi().model_info(REPO).sha == OLD
    assert len(hub.seen) == 1


@pytest.mark.parametrize(
    "sha, status, access, kept",
    [
        (OLD, 200, 200, True),
        (NEW, 200, 200, False),
        (OLD, 404, 200, False),
        (OLD, 500, 200, True),
        (OLD, 200, 403, False),
        (OLD, 200, 500, True),
    ],
)
def test_the_check_after_a_load_forgets_a_changed_or_unreadable_repo(
    hub, sha, status, access, kept
):
    _load(hub)
    _load(hub)
    hub.sha, hub.status, hub.access = sha, status, access
    try:
        hub_replay.check_for_updates(hub.checks[-1])
    except Exception:  # noqa: BLE001
        assert status == 500
    hub.sha, hub.status, hub.access = OLD, 200, 200
    assert (_load(hub)[1] == 0) is kept


def test_a_record_holds_no_token_and_is_private(hub):
    _load(hub, hf_token = "hf_secretsecret")
    (record,) = (hub.cache.parent / "records").glob("*.json")
    text = record.read_text()
    assert "hf_secretsecret" not in text and "session=1" not in text
    assert json.loads(text)["repos"][REPO][0]["ref"] == OLD
    if os.name == "posix":
        assert record.stat().st_mode & 0o077 == 0


def _in_a_replayed_load(hub, ask):
    _load(hub)
    request = DiffusionLoadRequest(model_path = REPO, model_kind = "pipeline")
    with hub_replay.load_request("image", request):
        assert hub_replay._active.replaying
        hub.seen.clear()
        ask()
        return len(hub.seen)


def _on_a_plain_thread(work):
    import threading

    worker = threading.Thread(target = work)
    worker.start()
    worker.join()


def test_only_the_load_and_its_pool_threads_get_the_kept_answers(hub):
    def ask():
        HfApi().model_info(REPO, files_metadata = True, token = False, timeout = 10)

    alice = AccountContext("alice-id", "alice", "user")
    assert _in_a_replayed_load(hub, ask) == 0
    assert _in_a_replayed_load(hub, lambda: _on_a_plain_thread(ask)) == 0
    other_request = lambda: contextvars.Context().run(run_as, OWNER, ask)  # noqa: E731
    assert _in_a_replayed_load(hub, other_request) == 1
    assert _in_a_replayed_load(hub, lambda: contextvars.Context().run(run_as, alice, ask)) == 1


def test_another_credential_never_gets_a_kept_answer(hub):
    def ask():
        HfApi().model_info(REPO, files_metadata = True, token = "hf_someoneelse")

    assert _in_a_replayed_load(hub, lambda: _on_a_plain_thread(ask)) == 1


def test_whether_a_repo_is_public_is_always_asked(hub):
    from hub.services.models import account_access
    ask = lambda: account_access._hub_public_answer(REPO, "model")  # noqa: E731
    assert _in_a_replayed_load(hub, ask) == 1


def test_a_load_that_starts_no_thread_ends_its_session_with_the_request(hub):
    _load(hub)
    request = DiffusionLoadRequest(model_path = REPO, model_kind = "pipeline")
    with hub_replay.load_request("image", request):
        assert hub_replay._active is not None
        left_behind = contextvars.copy_context()
    assert hub_replay._active is None
    hub.seen.clear()
    left_behind.run(HfApi().model_info, REPO, files_metadata = True, token = False, timeout = 10)
    assert len(hub.seen) == 1
    assert _load(hub)[1] == 0


def test_a_signed_download_address_is_not_kept(hub):
    signed = "https://cdn.example/blob?X-Amz-Signature=abc"
    request = httpx.Request("HEAD", f"https://huggingface.co/{REPO}/resolve/main/{FILE}")
    response = httpx.Response(302, headers = {"location": signed}, request = request)
    assert dict(hub_replay._pack(response)["headers"])["location"] == "https://cdn.example/blob"
    response = httpx.Response(307, headers = {"location": "/api/x?a=1"}, request = request)
    assert dict(hub_replay._pack(response)["headers"])["location"] == "/api/x?a=1"


def test_two_servers_writing_the_same_record_leave_a_whole_one(hub, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    _load(hub)
    (record,) = (hub.cache.parent / "records").glob("*.json")
    monkeypatch.setattr(hub_replay, "_MAX_RECORDS", 1)
    answers = json.loads(record.read_text())["answers"]

    # Windows refuses to replace a file another thread is replacing.
    refused = contextlib.suppress(*([PermissionError] if os.name == "nt" else []))

    def write(n):
        key = record.stem if n % 2 else f"other{n}"
        session = hub_replay._Session(key, None, None)
        session.answers = answers
        with refused:
            hub_replay._write(session)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(write, range(80)))
    left = list(record.parent.iterdir())
    assert left and all(p.suffix == ".json" for p in left)
    assert all(json.loads(p.read_text())["answers"] == answers for p in left)


def test_a_refused_write_neither_fails_the_load_nor_leaves_a_file(hub, monkeypatch):
    refused = []

    def refuse(_src, dst):
        refused.append(dst)
        raise PermissionError(5, "Access is denied", str(dst))

    with monkeypatch.context() as patch:
        patch.setattr(hub_replay.os, "replace", refuse)
        backend, asked = _load(hub)
    assert refused and asked == 2 and backend._state is not None
    assert list((hub.cache.parent / "records").iterdir()) == []
    assert _load(hub)[1] == 2  # nothing was kept
    assert _load(hub)[1] == 0


def test_a_first_load_without_a_connection_keeps_nothing(hub):
    hub.down = True
    request = DiffusionLoadRequest(model_path = REPO, model_kind = "pipeline")
    with pytest.raises(Exception):
        with hub_replay.load_request("image", request):
            HfApi().model_info(REPO)
    assert hub_replay._active is None and not (hub.cache.parent / "records").exists()
    hub.down = False
    assert _load(hub)[1] == 2


def _plan(hub, entries = ()):
    @hub_replay.replays_plan("image")
    async def route(request, current_subject = None):
        def work():
            hub_reachability.model_info(HfApi(), REPO, token = None)

        await asyncio.to_thread(work)
        return types.SimpleNamespace(
            entries = list(entries), plan_failed = False, incompatible_reason = None
        )

    hub.seen.clear()
    asyncio.run(route(request = DiffusionLoadRequest(model_path = REPO)))
    return len(hub.seen)


def test_the_plan_before_a_load_is_replayed_once_nothing_is_left_to_download(hub):
    assert _plan(hub, entries = ["missing file"]) == 1
    assert _plan(hub) == 1
    assert _plan(hub) == 0


def test_a_plan_beside_a_load_leaves_the_load_alone(hub):
    _load(hub)
    request = DiffusionLoadRequest(model_path = REPO, model_kind = "pipeline")
    backend = _Backend(hub.cache)
    with hub_replay.load_request("image", request):
        session = hub_replay._active
        _plan(hub)
        assert hub_replay._active is session
        hub.seen.clear()
        backend.begin_load()
    assert hub.seen == []


def test_the_real_loads_and_routes_are_covered():
    import inspect

    from core.inference.diffusion import DiffusionBackend
    from core.inference.video import VideoBackend
    from routes import inference, video

    for backend in (DiffusionBackend, VideoBackend):
        assert "hub_replay.carry(self._run_load)" in inspect.getsource(backend)
    for route in (inference.diffusion_download_plan, video.video_download_plan):
        assert route.__globals__["__name__"] == hub_replay.__name__
    for route in (inference.load_diffusion_model, video.load_video_model):
        assert "hub_replay.load_request(" in inspect.getsource(inspect.unwrap(route))
