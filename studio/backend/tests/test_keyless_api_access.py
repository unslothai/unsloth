# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from starlette.routing import Mount
from starlette.applications import Starlette

from auth import storage
from auth.authentication import (
    KEYLESS_FALLBACK_SCHEME,
    KEYLESS_SCHEME,
    admitted_without_credential,
    admitted_without_session,
    create_access_token,
    credentials_for_token,
    get_current_subject,
    security,
)
from utils.keyless_api_access import (
    KeylessToolPolicyMiddleware,
    KEYLESS_ADMISSION_STATE_KEY,
    KEYLESS_API_ACCESS_SETTING_KEY,
    _reset_scope_cache,
    access_exposure,
    asgi_request_is_keyless,
    get_keyless_api_access_scope,
    get_keyless_api_access_settings,
    get_keyless_api_tools_enabled,
    keyless_request_allowed,
    normalize_request_path,
    scope_covers,
    set_keyless_api_access,
)


# fmt: off
@pytest.fixture(autouse = True)
def isolated_auth_db(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth.db")
    monkeypatch.setattr(storage, "_BOOTSTRAP_PW_PATH", tmp_path / ".bootstrap_password")
    monkeypatch.setattr(storage, "_bootstrap_password", None)
    monkeypatch.setattr(storage, "_api_key_pbkdf2_salt_cache", None)
    storage._reset_api_key_hash_cache()
    _reset_scope_cache()
    yield
    storage._reset_api_key_hash_cache()
    _reset_scope_cache()


def seed_user(*, must_change_password = False):
    storage.create_initial_user(username = storage.DEFAULT_ADMIN_USERNAME,
                                password = "human-password-123", jwt_secret = secrets.token_urlsafe(64),
                                must_change_password = must_change_password)


def app_state(**overrides):
    state = SimpleNamespace(bind_host = "127.0.0.1", secure = False,
                            remote_access_is_colab = False, lan_access_is_colab = False,
                            lan_access_secure_launch = False, cloudflare_url = None)
    for name, value in overrides.items():
        setattr(state, name, value)
    return state


def asgi_scope(*, path = "/v1/chat/completions", method = None, root_path = "",
               headers = None, state = None, server = ("127.0.0.1", 8000),
               client = ("127.0.0.1", 50000),):
    return {
        "type": "http",
        "method": method or ("GET" if path.startswith("/v1/models") else "POST"),
        "path": path,
        "root_path": root_path,
        "query_string": b"",
        "scheme": "http",
        "server": server,
        "client": client,
        "headers": [
            (name.lower().encode(), value.encode()) for name, value in (headers or {}).items()
        ],
        "app": SimpleNamespace(state = state or app_state()),
    }


def request_for(**kwargs):
    return Request(asgi_scope(**kwargs))


def bearer_request(token, **kwargs):
    return request_for(headers = {"Authorization": f"Bearer {token}"}, **kwargs)


def resolve(request):
    return asyncio.run(security(request))


def subject_of(request):
    return asyncio.run(get_current_subject(resolve(request)))


INFERENCE_POST_PATHS = "/v1/chat/completions /v1/chat/count_tokens /v1/completions /v1/embeddings /v1/messages /v1/messages/count_tokens /v1/responses /v1/audio/speech".split()


def test_exact_route_matrix_matches_registered_topology():
    from routes.inference import router

    denied_posts = "/v1/load /v1/unload /v1/validate /v1/generate/stream /v1/audio/run /v1/audio/inputs /v1/audio/voices /v1/audio/translations /v1/images/generations /v1/images/edits /v1/external/openai/containers/create /v1x/chat".split()
    allowed = {("POST", path) for path in INFERENCE_POST_PATHS} | {
        ("GET", "/v1/models"), ("GET", "/v1/models/unsloth/model")}
    denied = {("POST", path) for path in denied_posts} | {
        ("POST", "/v1/models"), ("GET", "/v1/chat/completions"), ("GET", "/v1/sandbox/abc")}
    assert all(scope_covers("inference", method, path) for method, path in allowed)
    assert not any(scope_covers("inference", method, path) for method, path in denied)
    assert scope_covers("inference", "GET", "/studio/v1/models/", "/studio/")
    assert not scope_covers("inference", "GET", "/studio-v2/v1/models", "/studio")
    assert not scope_covers("off", "POST", "/v1/chat/completions")
    assert scope_covers("full", "POST", "/api/train/start")

    registered = {(method, route.path) for route in router.routes
                  for method in getattr(route, "methods", set())}
    intended = {("POST", path.removeprefix("/v1")) for path in INFERENCE_POST_PATHS} | {
        ("GET", "/models"), ("GET", "/models/{model_id:path}")}
    assert intended <= registered


# Every API route outside /api, by whether the inference scope serves it without a key. A new route fails until it is placed here.
KEYLESS_INFERENCE_ROUTES = {tuple(entry.split()) for entry in """
GET /models|GET /props|GET /version|GET /v1/models|GET /v1/models/{model_id:path}|GET /v1/props
POST /tokenize|POST /detokenize|POST /v1/chat/completions|POST /v1/chat/count_tokens|POST /v1/completions
POST /v1/embeddings|POST /v1/messages|POST /v1/messages/count_tokens|POST /v1/responses|POST /v1/systemone
POST /v1/audio/speech""".replace("\n", "|").split("|") if entry}
KEYED_ROUTES = {tuple(entry.split()) for entry in """
POST /v1/chat/compact
GET /metrics|GET /slots|POST /models/load|POST /models/unload
POST /v1/load|POST /v1/unload|GET /v1/load-progress|POST /v1/validate|GET /v1/status|GET /v1/llama-flags
POST /v1/estimate-memory|POST /v1/mlx-drafters|POST /v1/int8-prefill-availability|POST /v1/ane-prefill-availability
POST /v1/fast-verify-availability|POST /v1/generate/stream|GET /v1/unsloth/capabilities
GET /v1/chat/completions/resume/{stream_id}|POST /v1/chat/completions/resume/{stream_id}|DELETE /v1/chat/completions/resume/{stream_id}
POST /v1/audio/transcriptions|POST /v1/audio/translations|POST /v1/audio/generate|POST /v1/audio/run|POST /v1/audio/analyze
POST /v1/audio/cancel|POST /v1/audio/inputs|GET /v1/audio/inputs/{input_id}/file|DELETE /v1/audio/inputs/{input_id}
GET /v1/audio/voices|POST /v1/audio/voices|PATCH /v1/audio/voices/{voice_id}|DELETE /v1/audio/voices/{voice_id}
GET /v1/audio/voices/{voice_id}/file|GET /v1/audio/gallery/{audio_id}/file|GET /v1/audio/gallery/{audio_id}/file-signed
GET /v1/audio/gallery/{audio_id}/signed-url|POST /v1/images/generations|POST /v1/images/edits
GET /v1/videos|POST /v1/videos|GET /v1/videos/{video_id}|DELETE /v1/videos/{video_id}|GET /v1/videos/{video_id}/content
POST /v1/files|GET /v1/files|GET /v1/files/{file_id}|GET /v1/fine_tuning/jobs|POST /v1/fine_tuning/jobs
GET /v1/fine_tuning/jobs/{job_id}|POST /v1/fine_tuning/jobs/{job_id}/cancel|GET /v1/fine_tuning/jobs/{job_id}/checkpoints
GET /v1/fine_tuning/jobs/{job_id}/events|POST /v1/fine_tuning/jobs/{job_id}/pause|POST /v1/fine_tuning/jobs/{job_id}/resume
POST /v1/sandbox-download-link|GET /v1/sandbox/{session_id}|POST /v1/sandbox/{session_id}/open
POST /v1/sandbox/{session_id}/reveal|POST /v1/sandbox/{session_id}/upload|GET /v1/sandbox/{session_id}/{filename:path}
POST /v1/external/openai/containers/create|POST /v1/external/openai/containers/delete|POST /v1/external/openai/containers/list
GET /p|GET /p/_assets/{asset_path:path}|GET /p/{run}|GET /p/{run}/{checkpoint}|GET /p/{run}/v1/models
GET /p/{run}/{checkpoint}/v1/models|POST /p/{run}/v1/chat/completions|POST /p/{run}/{checkpoint}/v1/chat/completions
GET /openapi.json|GET /docs|GET /docs/oauth2-redirect|GET /redoc|GET /recipes|GET /recipes/{rest:path}""".replace("\n", "|").split("|") if entry}


def _app_routes(router, prefix = ""):
    # FastAPI >= 0.141 keeps included routers as lazy entries instead of flattening them.
    for route in router.routes:
        original = getattr(route, "original_router", None)
        if original is not None:
            yield from _app_routes(original, prefix + route.include_context.prefix)
        elif getattr(route, "methods", None):
            yield prefix + route.path, route


def test_every_api_route_is_classified_for_the_inference_scope():
    import main

    registered = {(method, normalize_request_path(path)) for path, route in _app_routes(main.app.router)
                  if getattr(route, "name", "") != "_probe_not_found"
                  and not path.startswith("/api/") and path not in ("/", "/{full_path:path}")
                  for method in route.methods - {"HEAD"}}
    assert ("POST", "/v1/chat/completions") in registered
    unclassified = registered - KEYLESS_INFERENCE_ROUTES - KEYED_ROUTES
    assert not unclassified, f"Decide whether keyless inference access serves {sorted(unclassified)}"
    assert {route for route in registered if scope_covers("inference", *route)} == KEYLESS_INFERENCE_ROUTES


def test_the_allowlisted_studio_paths_name_routes_that_exist():
    # Covers the studio router, whose paths carry a mount prefix.
    from routes.inference import studio_router
    from utils.keyless_api_access import _INFERENCE_ROUTES

    registered = {("/api/inference" + route.path, method)
                  for route in studio_router.routes
                  for method in getattr(route, "methods", set())}
    for method, path in _INFERENCE_ROUTES:
        if path.startswith("/api/inference/"):
            assert (path, method) in registered, path


@pytest.mark.parametrize("token", [None, "not-needed"])
def test_resident_model_discovery_preserves_keyless_inference_access(token):
    seed_user()
    set_keyless_api_access("inference", tools = False)

    def discovery_request(method = "GET", path = "/api/inference/loaded-models"):
        if token is None:
            return request_for(path = path, method = method)
        return bearer_request(token, path = path, method = method)

    assert subject_of(discovery_request()) == storage.DEFAULT_ADMIN_USERNAME
    for method, path in (
        ("POST", "/api/inference/loaded-models"),
        ("POST", "/api/inference/load"),
        ("GET", "/api/inference/status"),
    ):
        with pytest.raises(HTTPException):
            subject_of(discovery_request(method, path))

    set_keyless_api_access("off")
    with pytest.raises(HTTPException):
        subject_of(discovery_request())


@pytest.mark.parametrize("token", [None, "not-needed"])
def test_decisions_mcp_preserves_keyless_inference_access(token):
    seed_user()
    set_keyless_api_access("inference", tools = False)

    def decisions_request():
        if token is None:
            return request_for(path = "/mcp/decisions/", method = "POST")
        return bearer_request(token, path = "/mcp/decisions/", method = "POST")

    assert subject_of(decisions_request()) == storage.DEFAULT_ADMIN_USERNAME
    assert not scope_covers("inference", "GET", "/mcp/decisions/")

    set_keyless_api_access("off")
    with pytest.raises(HTTPException):
        subject_of(decisions_request())


def test_mounted_decisions_mcp_preserves_keyless_inference_access(monkeypatch):
    from routes import systemone

    seen = []
    real_security = systemone.security

    async def capture_security(request):
        seen.append(
            (
                request.scope["path"],
                request.scope["root_path"],
                keyless_request_allowed(request),
            )
        )
        return await real_security(request)

    monkeypatch.setattr(systemone, "security", capture_security)

    async def endpoint(scope, receive, send):
        await PlainTextResponse("ok")(scope, receive, send)

    app = Starlette(
        routes = [Mount(systemone.MCP_PATH, app = systemone.RequireStudioAuth(endpoint))]
    )
    for name, value in vars(app_state()).items():
        setattr(app.state, name, value)

    seed_user()
    set_keyless_api_access("inference", tools = False)
    with TestClient(
        app, base_url = "http://127.0.0.1", client = ("127.0.0.1", 50000)
    ) as client:
        response = client.post(f"{systemone.MCP_PATH}/")
    assert response.status_code == 200, (response.text, seen)
    assert seen == [(systemone.MCP_PATH, "", True)]


def test_settings_are_immediate_and_fail_closed(monkeypatch):
    import storage.studio_db as studio_db

    set_keyless_api_access("full", tools = True)
    assert keyless_request_allowed(request_for()) is True
    assert get_keyless_api_tools_enabled() is True
    set_keyless_api_access("off")
    assert keyless_request_allowed(request_for()) is False
    assert get_keyless_api_tools_enabled() is False

    set_keyless_api_access("full", tools = True)
    monkeypatch.setattr(studio_db, "get_app_settings",
                        lambda *_a, **_k: (_ for _ in ()).throw(OSError("db unavailable")))
    _reset_scope_cache()
    assert (get_keyless_api_access_scope(), get_keyless_api_tools_enabled()) == ("off", False)


def test_stale_refresh_cannot_reopen_a_closed_scope(monkeypatch):
    import utils.keyless_api_access as keyless

    set_keyless_api_access("full", tools = True)
    _reset_scope_cache()
    read_done, write_done = threading.Event(), threading.Event()
    real_read = keyless._read_settings
    observed = []

    def delayed_read():
        value = real_read()
        read_done.set()
        assert write_done.wait(timeout = 10)
        return value

    monkeypatch.setattr(keyless, "_read_settings", delayed_read)
    reader = threading.Thread(target = lambda: observed.append(keyless._settings()))
    reader.start()
    try:
        assert read_done.wait(timeout = 10)
        set_keyless_api_access("off", tools = False)
    finally:
        write_done.set()
        reader.join(timeout = 10)
    assert observed == [("off", False)]


def test_concurrent_stale_cache_misses_coalesce_into_one_sqlite_read(monkeypatch):
    import utils.keyless_api_access as keyless

    set_keyless_api_access("inference", tools = False)
    _reset_scope_cache()

    clock = [0.0]
    monkeypatch.setattr(keyless.time, "monotonic", lambda: clock[0])
    real_read = keyless._read_settings
    call_count = 0
    count_lock = threading.Lock()
    release = threading.Event()
    n_threads = 25
    entered = threading.Barrier(n_threads + 1)

    def counted_read():
        nonlocal call_count
        with count_lock:
            call_count += 1
        assert release.wait(timeout = 10)
        return real_read()

    monkeypatch.setattr(keyless, "_read_settings", counted_read)

    results = [None] * n_threads

    def worker(i):
        entered.wait(timeout = 10)
        results[i] = keyless._settings()

    threads = [threading.Thread(target = worker, args = (i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    entered.wait(timeout = 10)
    time.sleep(0.2)
    clock[0] = keyless._SETTINGS_CACHE_TTL_S + 1.0
    release.set()
    for t in threads:
        t.join(timeout = 10)

    assert call_count == 1
    assert results.count(("inference", False)) == 1
    assert results.count(("off", False)) == n_threads - 1


def test_concurrent_keyless_checks_through_the_real_entrypoint_stay_bounded(monkeypatch):
    import utils.keyless_api_access as keyless

    from utils.keyless_api_access import asgi_request_is_keyless

    set_keyless_api_access("inference", tools = False)
    keyless._cached_settings = (
        time.monotonic() - keyless._SETTINGS_CACHE_TTL_S - 1,
        "inference",
        False,
    )

    real_read = keyless._read_settings
    call_count = 0
    count_lock = threading.Lock()
    release = threading.Event()

    def counted_read():
        nonlocal call_count
        with count_lock:
            call_count += 1
        assert release.wait(timeout = 10)
        return real_read()

    monkeypatch.setattr(keyless, "_read_settings", counted_read)

    scope = asgi_scope(path = "/v1/models")
    n_requests = 20
    pool_workers = 4

    with ThreadPoolExecutor(max_workers = pool_workers) as pool:
        futures = [pool.submit(asgi_request_is_keyless, scope) for _ in range(n_requests)]
        time.sleep(0.2)
        late_future = pool.submit(asgi_request_is_keyless, scope)
        release.set()
        results = [f.result(timeout = 10) for f in futures]
        late_result = late_future.result(timeout = 10)

    assert call_count == 1
    assert results.count(True) == 1
    assert results.count(False) == n_requests - 1
    assert isinstance(late_result, bool)


def test_async_stale_cache_miss_broadcasts_one_refresh_result(monkeypatch):
    import utils.keyless_api_access as keyless

    set_keyless_api_access("inference", tools = True)
    _reset_scope_cache()

    owner_started = threading.Event()
    release_owner = threading.Event()
    real_once = keyless._settings_once
    call_count = 0
    count_lock = threading.Lock()

    def counted_once():
        nonlocal call_count
        with count_lock:
            call_count += 1
        return real_once()

    def delayed_read():
        owner_started.set()
        assert release_owner.wait(timeout = 10)
        return "inference", True

    monkeypatch.setattr(keyless, "_settings_once", counted_once)
    monkeypatch.setattr(keyless, "_read_settings", delayed_read)

    async def exercise():
        cancelled = asyncio.create_task(keyless._settings_async())
        requests = [asyncio.create_task(keyless._settings_async()) for _ in range(100)]
        try:
            for _ in range(100):
                if owner_started.is_set():
                    break
                await asyncio.sleep(0.01)
            assert owner_started.is_set()
            await asyncio.sleep(0.1)
            assert call_count == 1
            cancelled.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled
        finally:
            release_owner.set()
        results = await asyncio.gather(*requests)
        assert [result[:2] for result in results] == [("inference", True)] * 100
        assert len({result[2] for result in results}) == 1
        assert call_count == 1

    asyncio.run(exercise())


def test_slow_refresh_does_not_exhaust_the_anyio_worker_pool(monkeypatch):
    import utils.keyless_api_access as keyless

    import anyio.to_thread
    from starlette.concurrency import run_in_threadpool

    set_keyless_api_access("inference", tools = False)
    keyless._cached_settings = (
        time.monotonic() - keyless._SETTINGS_CACHE_TTL_S - 1,
        "inference",
        False,
    )

    owner_started = threading.Event()
    release_owner = threading.Event()
    real_read = keyless._read_settings_from_db
    real_once = keyless._settings_once
    once_count = 0
    count_lock = threading.Lock()

    def delayed_read():
        owner_started.set()
        assert release_owner.wait(timeout = 10)
        return real_read()

    def counted_once():
        nonlocal once_count
        with count_lock:
            once_count += 1
        return real_once()

    monkeypatch.setattr(keyless, "_read_settings", delayed_read)
    monkeypatch.setattr(keyless, "_settings_once", counted_once)

    async def exercise():
        limiter = anyio.to_thread.current_default_thread_limiter()
        original_tokens = limiter.total_tokens
        limiter.total_tokens = 4

        observed = []

        async def downstream(scope, *_args):
            observed.append(scope["state"][KEYLESS_ADMISSION_STATE_KEY])

        middleware = KeylessToolPolicyMiddleware(downstream)
        requests = [
            asyncio.create_task(middleware(asgi_scope(), lambda: None, lambda _message: None))
            for _ in range(4)
        ]
        try:
            for _ in range(100):
                if owner_started.is_set():
                    break
                await asyncio.sleep(0.01)
            assert owner_started.is_set()
            assert once_count == 1

            unrelated = asyncio.create_task(run_in_threadpool(lambda: "available"))
            assert await asyncio.wait_for(unrelated, timeout = 1) == "available"
        finally:
            release_owner.set()
            await asyncio.gather(*requests)
            limiter.total_tokens = original_tokens
        assert observed == [True] * 4
        assert once_count == 1

    asyncio.run(exercise())


def test_failed_refresh_does_not_reuse_permissive_stale_settings(monkeypatch):
    import utils.keyless_api_access as keyless

    set_keyless_api_access("inference", tools = True)
    keyless._cached_settings = (
        time.monotonic() - keyless._SETTINGS_CACHE_TTL_S - 1,
        "inference",
        True,
    )
    refresh_started = threading.Event()
    release_refresh = threading.Event()

    def failed_read():
        refresh_started.set()
        assert release_refresh.wait(timeout = 10)
        raise OSError("db unavailable")

    monkeypatch.setattr(keyless, "_read_settings_from_db", failed_read)

    async def exercise():
        observed = []

        async def downstream(scope, *_args):
            observed.append(scope["state"][KEYLESS_ADMISSION_STATE_KEY])

        middleware = KeylessToolPolicyMiddleware(downstream)
        requests = [
            asyncio.create_task(middleware(asgi_scope(), lambda: None, lambda _message: None))
            for _ in range(2)
        ]
        try:
            for _ in range(100):
                if refresh_started.is_set() and keyless._settings_refresh_inflight is not None:
                    break
                await asyncio.sleep(0.01)
            assert refresh_started.is_set()
        finally:
            release_refresh.set()
            await asyncio.gather(*requests)
        assert observed == [False, False]

    asyncio.run(exercise())


def test_async_settings_tasks_do_not_retain_closed_event_loops(monkeypatch):
    import utils.keyless_api_access as keyless

    import gc
    import weakref

    loop_refs = []

    async def immediate_settings():
        return "off", False, 0

    monkeypatch.setattr(keyless, "_refresh_settings_async", immediate_settings)

    async def read_settings():
        loop_refs.append(weakref.ref(asyncio.get_running_loop()))
        assert (await keyless._settings_async())[:2] == ("off", False)

    for _ in range(3):
        asyncio.run(read_settings())
    gc.collect()

    assert all(ref() is None for ref in loop_refs)


def test_scope_write_preserves_tools_during_an_inflight_refresh(monkeypatch):
    import utils.keyless_api_access as keyless

    set_keyless_api_access("full", tools = True)
    _reset_scope_cache()

    owner_started = threading.Event()
    release_owner = threading.Event()
    real_read = keyless._read_settings_from_db
    read_count = 0
    count_lock = threading.Lock()

    def delayed_first_read():
        nonlocal read_count
        with count_lock:
            read_count += 1
            first = read_count == 1
        if first:
            owner_started.set()
            assert release_owner.wait(timeout = 10)
        return real_read()

    monkeypatch.setattr(keyless, "_read_settings_from_db", delayed_first_read)
    reader = threading.Thread(target = keyless._settings)
    reader.start()
    try:
        assert owner_started.wait(timeout = 10)
        set_keyless_api_access("inference")
    finally:
        release_owner.set()
        reader.join(timeout = 10)

    assert not reader.is_alive()
    assert get_keyless_api_access_settings() == ("inference", True)


def test_scope_write_aborts_when_preserved_tools_cannot_be_read(monkeypatch):
    import utils.keyless_api_access as keyless

    set_keyless_api_access("full", tools = True)
    monkeypatch.setattr(
        keyless,
        "_read_settings_from_db",
        lambda: (_ for _ in ()).throw(OSError("db unavailable")),
    )

    with pytest.raises(OSError, match = "db unavailable"):
        set_keyless_api_access("inference")

    assert get_keyless_api_access_settings() == ("full", True)


def test_disable_without_tools_does_not_depend_on_a_preservation_read(monkeypatch):
    import utils.keyless_api_access as keyless

    set_keyless_api_access("full", tools = True)
    monkeypatch.setattr(
        keyless,
        "_read_settings_from_db",
        lambda: (_ for _ in ()).throw(OSError("db unavailable")),
    )

    assert set_keyless_api_access("off") == ("off", False)
    assert get_keyless_api_access_settings() == ("off", False)


def test_keyless_write_has_no_fallible_post_commit_read(monkeypatch):
    import storage.studio_db as studio_db
    import utils.keyless_api_access as keyless

    real_get_connection = studio_db.get_connection
    result_read_attempted = False

    class GuardedConnection:
        def __init__(self, connection):
            self.connection = connection

        def __getattr__(self, name):
            return getattr(self.connection, name)

        def execute(self, sql, *args):
            nonlocal result_read_attempted
            if "SELECT key, value_json FROM app_settings ORDER BY key" in " ".join(sql.split()):
                result_read_attempted = True
                raise RuntimeError("result read failed after commit")
            return self.connection.execute(sql, *args)

        def close(self):
            self.connection.close()
            raise RuntimeError("close failed after commit")

    monkeypatch.setattr(
        studio_db,
        "get_connection",
        lambda: GuardedConnection(real_get_connection()),
    )

    assert set_keyless_api_access("inference", tools = True) == ("inference", True)
    assert result_read_attempted is False
    monkeypatch.setattr(studio_db, "get_connection", real_get_connection)
    keyless._reset_scope_cache()
    assert get_keyless_api_access_settings() == ("inference", True)


def test_committed_disable_is_fail_closed_before_cache_publication(monkeypatch):
    import storage.studio_db as studio_db
    import utils.keyless_api_access as keyless

    set_keyless_api_access("inference", tools = True)
    keyless._cached_settings = (
        time.monotonic() - keyless._SETTINGS_CACHE_TTL_S - 1,
        "inference",
        True,
    )

    refresh_started = threading.Event()
    release_refresh = threading.Event()
    write_committed = threading.Event()
    release_writer = threading.Event()
    real_read = keyless._read_settings
    real_upsert = studio_db.upsert_app_settings

    def delayed_read():
        refresh_started.set()
        assert release_refresh.wait(timeout = 10)
        return real_read()

    def delayed_upsert(settings, **kwargs):
        result = real_upsert(settings, **kwargs)
        write_committed.set()
        assert release_writer.wait(timeout = 10)
        return result

    monkeypatch.setattr(keyless, "_read_settings", delayed_read)
    monkeypatch.setattr(studio_db, "upsert_app_settings", delayed_upsert)
    refresh_result = []
    refresh = threading.Thread(target = lambda: refresh_result.append(keyless._settings()))
    writer = threading.Thread(target = set_keyless_api_access, args = ("off",),
                              kwargs = {"tools": False})
    refresh.start()
    assert refresh_started.wait(timeout = 10)
    writer.start()
    try:
        assert write_committed.wait(timeout = 10)
        release_refresh.set()
        refresh.join(timeout = 10)
        assert refresh_result == [("off", False)]
        assert asgi_request_is_keyless(asgi_scope(path = "/v1/models")) is False
        assert get_keyless_api_tools_enabled() is False
    finally:
        release_writer.set()
        writer.join(timeout = 10)
        if refresh.is_alive():
            release_refresh.set()
            refresh.join(timeout = 10)

    assert not writer.is_alive() and not refresh.is_alive()
    assert get_keyless_api_access_settings() == ("off", False)


def test_middleware_rechecks_a_setting_changed_during_classification(monkeypatch):
    import utils.keyless_api_access as keyless

    set_keyless_api_access("inference", tools = True)
    classification_started = threading.Event()
    release_classification = threading.Event()
    real_classifier = keyless.asgi_request_is_keyless

    def delayed_classifier(scope, settings):
        admitted = real_classifier(scope, settings)
        classification_started.set()
        assert release_classification.wait(timeout = 10)
        return admitted

    monkeypatch.setattr(keyless, "asgi_request_is_keyless", delayed_classifier)

    async def exercise():
        observed = []

        async def downstream(scope, *_args):
            observed.append(scope["state"][KEYLESS_ADMISSION_STATE_KEY])

        request = asyncio.create_task(KeylessToolPolicyMiddleware(downstream)(
            asgi_scope(), lambda: None, lambda _message: None))
        try:
            for _ in range(100):
                if classification_started.is_set():
                    break
                await asyncio.sleep(0.01)
            assert classification_started.is_set()
            await asyncio.to_thread(set_keyless_api_access, "off", tools = False)
        finally:
            release_classification.set()
            await request
        assert observed == [False]

    asyncio.run(exercise())


def test_middleware_linearizes_admission_before_a_concurrent_disable():
    set_keyless_api_access("inference", tools = True)
    publication_started = threading.Event()
    writer_done = threading.Event()
    committed_before_publication = []

    class PublicationGate(dict):
        def setdefault(self, key, default = None,):
            if key == "state":
                publication_started.set()
                committed_before_publication.append(writer_done.wait(timeout = 0.2))
            return super().setdefault(key, default)

    scope = PublicationGate(asgi_scope())

    def disable():
        assert publication_started.wait(timeout = 10)
        set_keyless_api_access("off", tools = False)
        writer_done.set()

    writer = threading.Thread(target = disable)
    writer.start()

    async def exercise():
        observed = []

        async def downstream(request_scope, *_args):
            observed.append(request_scope["state"][KEYLESS_ADMISSION_STATE_KEY])

        await KeylessToolPolicyMiddleware(downstream)(scope, lambda: None, lambda _message: None)
        return observed

    try:
        assert asyncio.run(exercise()) == [True]
    finally:
        writer.join(timeout = 10)

    assert not writer.is_alive()
    assert committed_before_publication == [False]
    assert get_keyless_api_access_settings() == ("off", False)


def test_overlapping_writes_publish_in_commit_order(monkeypatch):
    import storage.studio_db as studio_db

    first_committed = threading.Event()
    release_first = threading.Event()
    second_committed = threading.Event()
    real_upsert = studio_db.upsert_app_settings

    def delayed_upsert(settings, **kwargs):
        result = real_upsert(settings, **kwargs)
        if settings[KEYLESS_API_ACCESS_SETTING_KEY] == "full":
            first_committed.set()
            assert release_first.wait(timeout = 10)
        else:
            second_committed.set()
        return result

    monkeypatch.setattr(studio_db, "upsert_app_settings", delayed_upsert)
    first = threading.Thread(target = set_keyless_api_access,
                             args = ("full",), kwargs = {"tools": True})
    second = threading.Thread(target = set_keyless_api_access,
                              args = ("off",), kwargs = {"tools": False})
    first.start()
    assert first_committed.wait(timeout = 10)
    second.start()
    try:
        assert not second_committed.wait(timeout = 0.1)
    finally:
        release_first.set()
        first.join(timeout = 10)
        second.join(timeout = 10)

    assert not first.is_alive() and not second.is_alive()
    assert get_keyless_api_access_settings() == ("off", False)


def test_full_scope_is_loopback_only():
    set_keyless_api_access("full")
    for server, client, bind_host in (
        (("127.0.0.1", 8000), ("127.0.0.1", 50000), "127.0.0.1"),
        (("::1", 8000), ("::1", 50000), "::1"),
        (("::ffff:127.0.0.1", 8000), ("::ffff:127.0.0.1", 50000), "::1"),
        (("localhost", 8000), ("localhost", 50000), "localhost"),
    ):
        assert keyless_request_allowed(request_for(
            server = server, client = client, state = app_state(bind_host = bind_host)))


def test_public_browser_and_private_lan_boundaries(monkeypatch):
    import lan_access
    from utils import host_policy

    set_keyless_api_access("inference")
    for overrides in ({"remote_access_is_colab": True}, {"secure": True},
                      {"cloudflare_url": "https://x.trycloudflare.com"}):
        assert not keyless_request_allowed(request_for(state = app_state(**overrides)))
    assert not keyless_request_allowed(request_for(headers = {"Origin": "https://evil.example"}))
    assert access_exposure(app_state(
        bind_host = "studio.lan", lan_access_launch_managed = True,
        lan_access_launch_addresses = ("192.168.1.24",),
    )) == "private_lan"

    monkeypatch.setattr(lan_access, "lan_listener_status",
                        lambda: {"running": True, "port": 8888,
                                 "addresses": ["192.168.1.24"]})
    monkeypatch.setattr(host_policy, "_lan_connector_active", True)
    assert access_exposure(app_state()) == "private_lan"
    monkeypatch.setattr(lan_access, "lan_listener_status",
                        lambda: {"addresses": ["100.64.0.10"]})
    assert access_exposure(app_state()) == "network"
    monkeypatch.setattr(lan_access, "lan_listener_status",
                        lambda: {"running": True, "port": 8888,
                                 "addresses": ["192.168.1.24"]})
    monkeypatch.setattr(host_policy, "_remote_connector_active", True)
    lan_request = request_for(method = "GET", path = "/v1/models",
                              server = ("192.168.1.24", 8888), client = ("192.168.1.90", 54321))
    assert keyless_request_allowed(lan_request)
    set_keyless_api_access("full")
    assert not keyless_request_allowed(lan_request)
    assert not keyless_request_allowed(request_for(state = app_state(bind_host = "0.0.0.0")))


def test_credentials_never_downgrade_to_keyless():
    seed_user()
    set_keyless_api_access("full")
    assert resolve(request_for()).scheme == KEYLESS_SCHEME
    for token in ("not-needed", "lm-studio", "ollama", "no-key-required"):
        assert resolve(bearer_request(token)).scheme == KEYLESS_FALLBACK_SCHEME
    set_keyless_api_access("inference")
    with pytest.raises(HTTPException):
        subject_of(bearer_request("not-needed", path = "/v1/load"))
    set_keyless_api_access("full")

    for header in ("Bearer arbitrary", "garbage", "Basic abc"):
        with pytest.raises(HTTPException):
            subject_of(request_for(headers = {"Authorization": header}))
    for header in ("Bearer", "Bearer ", "bearer   "):
        blank = request_for(headers = {"Authorization": header})
        assert resolve(blank).scheme == KEYLESS_SCHEME
        assert subject_of(blank) == storage.DEFAULT_ADMIN_USERNAME
    duplicate = asgi_scope()
    duplicate["headers"] = [
        (b"authorization", b"Bearer not-needed"),
        (b"authorization", b"Bearer not-needed"),
    ]
    with pytest.raises(HTTPException):
        subject_of(Request(duplicate))

    session = create_access_token(storage.DEFAULT_ADMIN_USERNAME)
    assert subject_of(bearer_request(session)) == storage.DEFAULT_ADMIN_USERNAME
    expired_session = create_access_token(
        storage.DEFAULT_ADMIN_USERNAME, expires_delta = timedelta(seconds = -60))
    with pytest.raises(HTTPException):
        subject_of(bearer_request(expired_session))

    valid, _ = storage.create_api_key(
        username = storage.DEFAULT_ADMIN_USERNAME, name = "valid", expires_at = None)
    assert subject_of(bearer_request(valid)) == storage.DEFAULT_ADMIN_USERNAME
    for name, expires in (
        ("expired", (datetime.now(timezone.utc) - timedelta(days = 1)).isoformat()),
        ("revoked", None),
    ):
        raw, row = storage.create_api_key(
            username = storage.DEFAULT_ADMIN_USERNAME, name = name, expires_at = expires
        )
        if name == "revoked":
            storage.revoke_api_key(storage.DEFAULT_ADMIN_USERNAME, row["id"])
        with pytest.raises(HTTPException):
            subject_of(bearer_request(raw))


def _middleware_policy(scope):
    from state.tool_policy import get_tool_policy, reset_tool_policy, set_tool_policy

    observed = []

    async def downstream(*_args):
        observed.append(get_tool_policy())

    set_tool_policy(True)
    try:
        asyncio.run(KeylessToolPolicyMiddleware(downstream)(
            scope, lambda: None, lambda _message: None))
    finally:
        reset_tool_policy()
    return observed


def test_a_blank_bearer_is_the_missing_header_on_routes_that_read_it_themselves():
    """A blank header must not suppress the `?token=` credential, turning its 401 into a pass."""
    from routes.inference import _authenticate_header_or_query

    seed_user()
    set_keyless_api_access("full")
    stale = create_access_token(
        storage.DEFAULT_ADMIN_USERNAME, expires_delta = timedelta(seconds = -60))
    for headers in (None, {"Authorization": "Bearer "}, {"Authorization": "Bearer"}):
        sandbox = lambda token: _authenticate_header_or_query(
            request_for(path = "/v1/sandbox/x", headers = headers), token)
        with pytest.raises(HTTPException):
            asyncio.run(sandbox(stale))
        assert asyncio.run(sandbox(None)) == storage.DEFAULT_ADMIN_USERNAME
    # /api/health has no query credential to fall back on, so "" must resolve the way None does.
    for token in (None, "", "   "):
        credentials = asyncio.run(credentials_for_token(request_for(path = "/api/health"), token))
        assert credentials is not None and credentials.scheme == KEYLESS_SCHEME, token
    set_keyless_api_access("off")
    assert asyncio.run(credentials_for_token(request_for(path = "/api/health"), "")) is None


def test_tool_policy_and_api_identity(monkeypatch):
    from core.inference.llama_keepwarm import _carries_bearer_credentials
    from routes import inference

    seed_user()
    set_keyless_api_access("inference", tools = False)
    request = request_for()
    assert subject_of(request) == storage.DEFAULT_ADMIN_USERNAME
    assert request.state.keyless_api_admitted is True
    assert admitted_without_credential(resolve(request)) is True
    assert admitted_without_session(request) is True
    assert admitted_without_session(request_for(headers = {"Authorization": "Bearer "})) is True
    assert inference._request_has_api_key(request) is True
    assert inference._request_used_api_key(request) is True
    assert inference._request_is_saved_credential_workflow(request) is False
    scope = asgi_scope(state = app_state())
    scope["state"] = {KEYLESS_ADMISSION_STATE_KEY: True}
    assert _carries_bearer_credentials(scope, "/v1/chat/completions") is True
    assert _middleware_policy(asgi_scope()) == [False]

    set_keyless_api_access("inference", tools = True)
    assert _middleware_policy(asgi_scope()) == [True]
    key, _ = storage.create_api_key(
        username = storage.DEFAULT_ADMIN_USERNAME, name = "tools", expires_at = None)
    set_keyless_api_access("inference", tools = False)
    assert _middleware_policy(asgi_scope(headers = {"Authorization": f"Bearer {key}"})) == [True]

    set_keyless_api_access("off")

    async def enabled_between_layers(scope, *_args):
        set_keyless_api_access("inference")
        with pytest.raises(HTTPException):
            await security(Request(scope))

    asyncio.run(KeylessToolPolicyMiddleware(enabled_between_layers)(
        asgi_scope(), lambda: None, lambda _message: None))


def test_desktop_password_setup_does_not_block_keyless_access(monkeypatch):
    import lan_access
    from utils import host_policy

    seed_user(must_change_password = True)
    monkeypatch.setattr(lan_access, "lan_listener_status",
                        lambda: {"running": True, "port": 8888,
                                 "addresses": ["192.168.1.24"]})
    monkeypatch.setattr(host_policy, "_lan_connector_active", True)
    set_keyless_api_access("inference")

    routes = [("POST", path) for path in INFERENCE_POST_PATHS] + [
        ("GET", "/v1/models"),
        ("GET", "/v1/models/unsloth/model"),
    ]
    transports = [
        {},
        {"server": ("192.168.1.24", 8888), "client": ("192.168.1.90", 54321)},
    ]
    for method, path in routes:
        for transport in transports:
            for bearer in (None, "not-needed"):
                request = (
                    request_for(method = method, path = path, **transport)
                    if bearer is None
                    else bearer_request(bearer, method = method, path = path, **transport)
                )
                assert subject_of(request) == storage.DEFAULT_ADMIN_USERNAME

    set_keyless_api_access("full")
    for bearer in (None, "not-needed"):
        request = (
            request_for(method = "POST", path = "/api/train/start")
            if bearer is None
            else bearer_request(bearer, method = "POST", path = "/api/train/start")
        )
        assert subject_of(request) == storage.DEFAULT_ADMIN_USERNAME


def test_setup_is_still_owed_after_keyless_access():
    """Keyless admission must not settle the password setup; the UI finds it via /api/auth/status."""
    from routes.auth import auth_status

    seed_user(must_change_password = True)
    set_keyless_api_access("inference")
    assert subject_of(request_for()) == storage.DEFAULT_ADMIN_USERNAME

    assert storage.requires_password_change(storage.DEFAULT_ADMIN_USERNAME)
    assert auth_status().requires_password_change is True

    # The literal frontend/src/features/auth/api.ts matches to redirect the UI.
    record = storage.get_user_and_secret(storage.DEFAULT_ADMIN_USERNAME)
    token = create_access_token(subject = storage.DEFAULT_ADMIN_USERNAME, secret = record[2])
    with pytest.raises(HTTPException) as excinfo:
        subject_of(bearer_request(token))
    assert excinfo.value.status_code == 403
    assert excinfo.value.detail == "Password change required"


def test_browser_guards_hold_before_password_setup():
    """Browser guards must hold before password setup on their own, not via the gate keyless now skips."""
    seed_user(must_change_password = True)
    set_keyless_api_access("inference")
    for headers in ({"Sec-Fetch-Site": "cross-site"}, {"Sec-Fetch-Site": "none"},
                    {"Host": "evil.example"}):
        assert not keyless_request_allowed(request_for(headers = headers))
    assert keyless_request_allowed(request_for(headers = {"Sec-Fetch-Site": "same-origin"}))


def test_protected_side_effect_guards_remain_wired():
    import inspect
    from routes import auth, inference, mcp_servers, preview, rag, training_history, video

    auth_source = inspect.getsource(auth)
    assert auth_source.count("_require_a_credential_of_its_own(") >= 6
    assert "_require_a_credential_of_its_own" in inspect.getsource(auth.change_password)
    assert all(
        "request_admitted_without_credential" in inspect.getsource(handler)
        for handler in (inference._keyless_caller_held_back, inference.openai_chat_completions)
    )
    assert "_keyless_caller_held_back" in inspect.getsource(inference._maybe_auto_switch_model)
    assert all(
        "authenticated_without_credential" in inspect.getsource(handler)
        and "not no_credential" in inspect.getsource(handler)
        for handler in (
            preview.list_previews,
            training_history.list_training_runs,
            training_history.get_training_run_detail,
            training_history.update_training_run,
        )
    )
    assert all(
        "request_admitted_without_credential" in inspect.getsource(handler)
        for handler in (
            video.get_gallery_video_signed_url,
            rag.document_file_url,
            inference.get_gallery_image_signed_url,
            inference.get_gallery_audio_signed_url,
        )
    )
    assert "request_admitted_without_credential" in inspect.getsource(
        inference._validate_openai_image_request
    )
    assert all(
        "_validate_openai_image_request" in inspect.getsource(handler)
        for handler in (
            inference.openai_image_generations,
            inference.openai_image_edits,
        )
    )
    assert all(
        "no_credential" in inspect.getsource(handler)
        for handler in (mcp_servers.list_mcp_servers, mcp_servers.update_mcp_server)
    )
    main_source = (Path(__file__).parents[1] / "main.py").read_text(encoding = "utf-8")
    assert 'app.state.secure = os.environ.get("UNSLOTH_SECURE") == "1"' in main_source
    assert security.scheme_name == "HTTPBearer"


def _keyless_switch_hook(scope):
    from studio.backend.tests import test_openai_auto_switch as auto
    seed_user(); set_keyless_api_access(scope)
    request = request_for(headers = {"Host": "localhost:8888", "Authorization": "Bearer no-key-required"})
    assert admitted_without_session(request)
    return lambda model: asyncio.run(auto.inference_route._maybe_auto_switch_model(model, request, "unsloth"))


@pytest.mark.parametrize("scope", ["inference", "full"])
def test_keyless_idle_restore_requires_the_requested_model_unless_the_scope_could_load(monkeypatch, scope):
    from core.inference import llama_keepwarm as kw
    from studio.backend.tests import test_openai_auto_switch as auto
    backend = auto._FakeBackend(None); rec = auto._LoadRecorder(backend)
    auto._wire(monkeypatch, enabled = False, resolves_to = None, backend = backend, recorder = rec)
    monkeypatch.setattr(auto.settings, "idle_unload_is_configured", lambda: True)
    monkeypatch.setattr(kw, "_last_unloaded_model", ("/cache/snap/A", "Q4_K_M", "org/A-GGUF"))
    hook = _keyless_switch_hook(scope)
    hook("gpt-4o-mini")
    if scope == "full":
        assert len(rec.calls) == 1; return
    assert rec.calls == []
    hook("org/A-GGUF:Q4_K_M"); assert len(rec.calls) == 1


@pytest.mark.parametrize(("scope", "loads"), [("full", 1), ("inference", 0)])
def test_keyless_auto_switch_loads_under_the_full_scope_only(monkeypatch, scope, loads):
    from studio.backend.tests import test_openai_auto_switch as auto
    backend, rec = auto._wired(monkeypatch, auto._FakeBackend(None), ("/cache/snap/A", "Q4_K_M", "org/A-GGUF"))
    monkeypatch.setattr(auto.settings, "idle_unload_is_configured", lambda: False)
    _keyless_switch_hook(scope)("org/A-GGUF")
    assert len(rec.calls) == loads


@pytest.mark.parametrize(("loaded", "status"), [(None, 400), ("org/Other-GGUF", 404)])
def test_a_held_back_keyless_caller_is_told_it_cannot_switch(monkeypatch, loaded, status):
    from studio.backend.tests import test_openai_auto_switch as auto
    backend, rec = auto._wired(monkeypatch, auto._FakeBackend(loaded), ("/cache/snap/A", "Q4_K_M", "org/A-GGUF"))
    monkeypatch.setattr(auto.settings, "idle_unload_is_configured", lambda: False)
    monkeypatch.setattr(auto.inference_route, "get_inference_backend", lambda: SimpleNamespace(active_model_name = None, models = {}))
    seed_user(); set_keyless_api_access("inference")
    request = request_for(headers = {"Host": "localhost:8888"})
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(auto.inference_route.openai_chat_completions(auto._chat_request(model = "org/A-GGUF"), request, "unsloth"))
    assert (excinfo.value.status_code, rec.calls) == (status, [])
    assert "keyless api access" in str(excinfo.value.detail).lower() and not excinfo.value.headers
    set_keyless_api_access("full")
    assert asyncio.run(auto.inference_route._no_model_loaded_error("No model loaded.", "org/A-GGUF", request, status = 400)) == (400, "No model loaded.")


def test_the_keyless_load_probe_runs_off_the_event_loop(monkeypatch):
    """A slow bind-host resolver on the loop would stall every in-flight generation."""
    from routes import inference
    from utils import keyless_api_access as keyless
    seed_user(); set_keyless_api_access("full")
    request = request_for(headers = {"Host": "localhost:8888"})
    assert admitted_without_session(request)
    keyless.mark_keyless_admission(request, True)
    threads: list[int] = []
    real = keyless._keyless_request_allowed_for_scope
    def _spy(*args, **kwargs):
        threads.append(threading.get_ident()); return real(*args, **kwargs)
    monkeypatch.setattr(keyless, "_keyless_request_allowed_for_scope", _spy)
    async def _drive():
        return await inference._keyless_caller_held_back(request), threading.get_ident()
    held_back, loop_thread = asyncio.run(_drive())
    assert held_back is False
    assert threads and all(thread != loop_thread for thread in threads)


def test_the_keyless_load_probe_waits_out_a_settings_refresh(monkeypatch):
    """The sync settings read fails closed to "off" during a concurrent refresh, dropping the full-scope switch."""
    from routes import inference
    from utils import keyless_api_access as keyless
    seed_user(); set_keyless_api_access("full")
    request = request_for(headers = {"Host": "localhost:8888"})
    assert admitted_without_session(request)
    keyless.mark_keyless_admission(request, True)
    real = keyless._read_settings_from_db
    started = threading.Event()
    def _slow():
        started.set(); time.sleep(0.05); return real()
    monkeypatch.setattr(keyless, "_read_settings_from_db", _slow)
    with keyless._cache_lock:
        keyless._cached_settings = None
    refresher = threading.Thread(target = keyless.get_keyless_api_access_scope)
    refresher.start(); assert started.wait(2)
    try:
        held_back = asyncio.run(inference._keyless_caller_held_back(request))
    finally:
        refresher.join()
    assert held_back is False


def test_settings_report_keyless_suspended_while_a_managed_account_exists(monkeypatch):
    from auth import policy
    from routes import settings as settings_routes

    seed_user()
    set_keyless_api_access("inference")
    request = SimpleNamespace(app = SimpleNamespace(state = app_state()))
    monkeypatch.setattr(policy, "installation_has_managed_accounts", lambda: False)
    assert settings_routes._keyless_api_access_response(request).suspended_by_accounts is False
    monkeypatch.setattr(policy, "installation_has_managed_accounts", lambda: True)
    response = settings_routes._keyless_api_access_response(request)
    assert (response.scope, response.suspended_by_accounts) == ("inference", True)
# fmt: on
