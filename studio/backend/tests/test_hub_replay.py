# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import os
import threading
import time
import types

import pytest

huggingface_hub = pytest.importorskip("huggingface_hub")
if getattr(huggingface_hub, "set_client_factory", None) is None:  # pragma: no cover
    pytest.skip(reason = "needs huggingface_hub's httpx client", allow_module_level = True)
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402
from huggingface_hub.utils import _http as _hub_http  # noqa: E402

from core.inference import hub_pause, hub_reachability, hub_replay  # noqa: E402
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
        gated = "auto",
        down = False,
        slow = 0,
        seen = [],
        cache = tmp_path / "hub",
        siblings = [{"rfilename": FILE, "size": 4}],
        branches = {},
    )

    def _sha_of(request):
        revision = request.url.path.partition("/revision/")[2] or "main"
        if len(revision) == 40:
            return revision
        return state.branches.get(revision, state.sha)

    def handler(request):
        state.seen.append(f"{request.method} {request.url.path}")
        if state.down:
            raise httpx.ConnectError("name lookup failed", request = request)
        if state.status != 200:
            return httpx.Response(state.status, json = {}, request = request)
        time.sleep(state.slow)
        if request.url.path.endswith("/auth-check"):
            return httpx.Response(state.access, json = {}, request = request)
        if request.method == "POST" and "/paths-info/" in request.url.path:
            from urllib.parse import parse_qs

            raw = request.content.decode("utf-8")
            paths = (
                json.loads(raw).get("paths", ())
                if raw.lstrip().startswith("{")
                else parse_qs(raw).get("paths", ())
            )
            items = [
                {
                    "path": p,
                    "type": "file",
                    "oid": "1" * 40,
                    "size": 675_508_656 if "vae" in p else 4,
                }
                for p in paths
            ]
            return httpx.Response(200, json = items, request = request)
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
            "sha": _sha_of(request),
            "gated": state.gated,
            "siblings": list(state.siblings),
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
    monkeypatch.setattr(hub_replay, "_checked", {}, raising = False)
    monkeypatch.setattr(hub_replay, "_shared", {}, raising = False)
    # The check has its own tests; here it would race the counts.
    monkeypatch.setattr(hub_replay, "_check_later", lambda session: state.checks.append(session))
    state.checks = []
    state.roots = [state.cache]
    hub_reachability._UNREACHABLE.clear()
    hub_pause.reset()
    huggingface_hub.set_client_factory(lambda: httpx.Client(transport = httpx.MockTransport(handler)))
    try:
        yield state
    finally:
        huggingface_hub.set_client_factory(_hub_http.default_client_factory)
        hub_reachability._UNREACHABLE.clear()
        hub_pause.reset()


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
    monkeypatch.setattr("utils.account_context.is_owner_context", lambda: False)
    assert _load(hub)[1] == 2


def test_requests_outside_a_load_are_never_replayed(hub):
    _load(hub)
    hub.seen.clear()
    assert HfApi().model_info(REPO).sha == OLD
    assert len(hub.seen) == 1


def _minutes_later():
    past = hub_replay._CHECK_HOLDS_SECONDS + 1
    for key, (when, commit) in list(hub_replay._checked.items()):
        hub_replay._checked[key] = (when - past, commit)


def _check_all(hub):
    waiting, hub.checks[:] = list(hub.checks), []
    hub.seen.clear()
    threads = [
        threading.Thread(target = hub_replay.check_for_updates, args = (session,))
        for session in waiting
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return list(hub.seen)


@pytest.mark.parametrize("gated", [False, "auto"])
def test_plans_and_quick_reloads_share_one_check(hub, gated):
    hub.gated = gated
    for _ in range(4):
        _plan(hub)
        _load(hub)
    assert len(hub.checks) == 6
    hub.slow = 0.05
    asked = [f"GET /api/models/{REPO}/revision/main"]
    if gated:
        asked.append(f"GET /api/models/{REPO}/auth-check")
    assert _check_all(hub) == asked
    _plan(hub)
    _load(hub)
    assert _check_all(hub) == []
    _load(hub)
    _minutes_later()
    assert _check_all(hub) == asked


@pytest.mark.parametrize("change", ["update", "access", "private"])
def test_the_next_check_drops_the_plan_and_the_load_of_a_changed_repo(hub, change):
    for _ in range(2):
        _plan(hub)
        _load(hub)
    _check_all(hub)
    if change == "update":
        hub.sha = NEW
    elif change == "access":
        hub.access = 403
    else:
        hub.status = 404
    assert (_plan(hub), _load(hub)[1]) == (0, 0)
    _minutes_later()
    _check_all(hub)
    hub.sha, hub.access, hub.status = OLD, 200, 200
    assert (_plan(hub), _load(hub)[1]) == (1, 2)


def test_another_credential_or_mirror_checks_for_itself(hub, monkeypatch):
    for _ in range(2):
        _load(hub)
    assert len(_check_all(hub)) == 2
    for _ in range(2):
        _load(hub, hf_token = "hf_other")
    assert len(_check_all(hub)) == 2
    assert "hf_other" not in str(hub_replay._checked)
    _use_endpoint(monkeypatch, "https://mirror.example")
    for _ in range(2):
        _load(hub)
    assert len(_check_all(hub)) == 2


def test_a_check_without_a_clear_answer_does_not_hold(hub):
    for _ in range(2):
        _load(hub)
    hub.access = 500
    assert len(_check_all(hub)) >= 2
    _load(hub)
    hub.access = 403
    _check_all(hub)
    hub.access = 200
    assert _load(hub)[1] == 2


def test_an_answer_for_another_commit_is_not_reused(hub):
    for _ in range(2):
        _load(hub)
    _check_all(hub)
    hub.sha = NEW
    hub.ref.write_text(NEW)
    _load(hub)
    _load(hub)
    assert len(_check_all(hub)) == 2
    assert _load(hub)[1] == 0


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


def _write_at_once(record, answers):
    from concurrent.futures import ThreadPoolExecutor

    # Windows refuses to replace a file another thread is replacing.
    refused = contextlib.suppress(*([PermissionError] if os.name == "nt" else []))
    keys = [record.stem if n % 2 else f"other{n}" for n in range(80)]

    def write(key):
        session = hub_replay._Session(key, None, None)
        session.answers = answers
        with refused:
            hub_replay._write(session)
        with refused, contextlib.suppress(FileNotFoundError):  # pruned
            assert json.loads(record.read_text())["answers"] == answers

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(write, keys))
    return set(keys)


def test_two_servers_writing_the_same_record_leave_a_whole_one(hub):
    _load(hub)
    (record,) = (hub.cache.parent / "records").glob("*.json")
    answers = json.loads(record.read_text())["answers"]
    keys = _write_at_once(record, answers)
    left = list(record.parent.iterdir())
    assert {p.name for p in left} == {f"{key}.json" for key in keys}
    assert all(json.loads(p.read_text())["answers"] == answers for p in left)


def test_servers_that_write_and_prune_at_once_leave_only_whole_records(hub, monkeypatch):
    _load(hub)
    (record,) = (hub.cache.parent / "records").glob("*.json")
    answers = json.loads(record.read_text())["answers"]
    monkeypatch.setattr(hub_replay, "_MAX_RECORDS", 1)
    _write_at_once(record, answers)
    # May be empty: a record pruned after another server renewed it is asked for again.
    left = list(record.parent.iterdir())
    assert all(p.suffix == ".json" for p in left)
    assert all(json.loads(p.read_text())["answers"] == answers for p in left)
    for path in left:
        os.utime(path, (1, 1))
    session = hub_replay._Session("last", None, None)
    session.answers = answers
    hub_replay._write(session)
    assert [p.name for p in record.parent.iterdir()] == ["last.json"]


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


def _plan(
    hub,
    entries = (),
    **settings,
):
    @hub_replay.replays_plan("image")
    async def route(request, current_subject = None):
        def work():
            hub_reachability.model_info(HfApi(), REPO, token = settings.get("hf_token"))

        await asyncio.to_thread(work)
        return types.SimpleNamespace(
            entries = list(entries), plan_failed = False, incompatible_reason = None
        )

    hub.seen.clear()
    asyncio.run(route(request = DiffusionLoadRequest(**{"model_path": REPO, **settings})))
    return len(hub.seen)


def test_the_plan_before_a_load_is_replayed_once_nothing_is_left_to_download(hub):
    assert _plan(hub, entries = ["missing file"]) == 1
    hub_replay._shared.clear()
    assert _plan(hub) == 1
    hub_replay._shared.clear()
    assert _plan(hub) == 0


def test_the_rows_of_a_list_ask_for_a_shared_repo_once(hub, monkeypatch):
    missing = ["missing file"]
    assert _plan(hub, missing, model_path = "org/one") == 1
    assert _plan(hub, missing, model_path = "org/two") == 0
    assert _plan(hub, missing, model_path = "org/two", hf_token = "hf_other") == 1
    assert _load(hub)[1] == 2, "a load asks for itself"
    clock = time.monotonic
    later = hub_replay._SHARED_SECONDS + 1
    monkeypatch.setattr(hub_replay.time, "monotonic", lambda: clock() + later)
    assert _plan(hub, missing, model_path = "org/three") == 1


def test_shared_answers_stay_within_their_memory(hub, monkeypatch):
    monkeypatch.setattr(hub_replay, "_MAX_SHARED_TOTAL_CHARS", 100)
    for name in ("one", "two", "one", "three"):
        hub_replay._share(name, {"body": "x" * 40})
    assert list(hub_replay._shared) == ["one", "three"]
    hub_replay._share("large", {"body": "x" * 90})
    assert list(hub_replay._shared) == ["large"]


def test_a_refused_answer_is_not_shared(hub):
    hub.status = 429
    with pytest.raises(Exception):
        _plan(hub, model_path = "org/one")
    hub.status = 200
    assert _plan(hub, model_path = "org/two") == 1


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
    from core.inference.mlx_diffusion_backend import MlxDiffusionBackend
    from core.inference.sd_cpp_backend import SdCppDiffusionBackend
    from core.inference.video import VideoBackend
    from routes import inference, video

    for backend in (DiffusionBackend, VideoBackend, MlxDiffusionBackend, SdCppDiffusionBackend):
        assert "hub_replay.carry(self._run_load)" in inspect.getsource(backend)
    for route in (inference.diffusion_download_plan, video.video_download_plan):
        assert route.__globals__["__name__"] == hub_replay.__name__
    for route in (inference.load_diffusion_model, video.load_video_model):
        assert "hub_replay.load_request(" in inspect.getsource(inspect.unwrap(route))


def _seed_cached_repo(cache, repo, sha, etag, files):
    entry = cache / ("models--" + repo.replace("/", "--"))
    (entry / "refs").mkdir(parents = True, exist_ok = True)
    (entry / "blobs").mkdir(parents = True, exist_ok = True)
    (entry / "refs" / "main").write_text(sha)
    (entry / "blobs" / etag).write_bytes(b"data")
    for name in files:
        target = entry / "snapshots" / sha / name
        target.parent.mkdir(parents = True, exist_ok = True)
        target.write_bytes(b"data")


def test_revision_listings_and_paths_info_are_replayed_and_checked(hub, monkeypatch):
    from core.inference import diffusion_hosted_vae as hv
    from core.inference import diffusion_hub_snapshot as hs

    fam = types.SimpleNamespace(
        name = "qwen-image-2.1",
        hosted_bf16_vae = (("qwen/qwen-image-2.1", REPO, "vae.safetensors"),),
    )
    _seed_cached_repo(hub.cache, REPO, OLD, hub.etag, (FILE, "vae.safetensors"))
    monkeypatch.setattr(hs, "_store_path", lambda: hub.cache.parent / "snapshots.json")
    comp = {"loader": "flux3", "text_encoder": True}
    assert hs.note_validated(REPO, comp, cache_dir = str(hub.cache))

    def run_plan_work():
        commit = hs.current_snapshot(REPO, comp, cache_dir = str(hub.cache))
        vae_plan = hv.hosted_vae_plan_files(
            fam,
            "Qwen/Qwen-Image-2.1",
            kind = "pipeline",
            dtype = "torch.bfloat16",
            cache_dir = str(hub.cache),
        )
        other = HfApi().get_paths_info(REPO, paths = [FILE], expand = False)
        return commit, vae_plan, [(i.path, i.size) for i in other]

    def _run_with(work):
        b = _Backend(hub.cache)

        def _body(self, **kw):
            self.result = work()
            self._loading, self._state = None, object()

        b._run_load = types.MethodType(_body, b)  # type: ignore[method-assign]
        hub.seen.clear()
        with hub_replay.load_request("image", request):
            b.begin_load()
        return b, list(hub.seen)

    request = DiffusionLoadRequest(model_path = REPO, model_kind = "pipeline")
    backend, seen = _run_with(run_plan_work)
    assert len(seen) == 3
    assert backend.result == (
        OLD,
        {"vae": (REPO, [("vae.safetensors", 675_508_656)])},
        [(FILE, 4)],
    )

    hub.down = True
    replay_backend, seen = _run_with(run_plan_work)
    assert seen == []
    assert replay_backend.result == backend.result

    hub.down = False
    hub.sha = NEW
    hub_replay.check_for_updates(hub.checks[-1])
    hub.sha = OLD
    _after, seen = _run_with(run_plan_work)
    assert len(seen) == 3


def test_paths_info_only_record_detects_hub_commit_update(hub):
    request = DiffusionLoadRequest(model_path = REPO, model_kind = "pipeline")

    def run_once():
        b = _Backend(hub.cache)

        def _body(self, **kw):
            self.sizes = [(i.path, i.size) for i in HfApi().get_paths_info(REPO, [FILE])]
            self._loading, self._state = None, object()

        b._run_load = types.MethodType(_body, b)  # type: ignore[method-assign]
        hub.seen.clear()
        with hub_replay.load_request("image", request):
            b.begin_load()
        return b, len(hub.seen)

    first, asked = run_once()
    assert asked == 1 and first.sizes == [(FILE, 4)]
    hub.down = True
    second, asked = run_once()
    assert asked == 0 and second.sizes == [(FILE, 4)]
    hub.down = False
    hub.sha = NEW
    hub_replay.check_for_updates(hub.checks[-1])
    hub.sha = OLD
    assert run_once()[1] == 1


def _ask_in_a_load(hub, ask, **settings):
    backend = _Backend(hub.cache)

    def body(self, **kwargs):
        self.result = ask()
        self._loading, self._state = None, object()

    backend._run_load = types.MethodType(body, backend)
    hub.seen.clear()
    request = DiffusionLoadRequest(**{"model_path": REPO, "model_kind": "pipeline", **settings})
    with hub_replay.load_request("image", request):
        backend.begin_load()
    return backend.result, len(hub.seen)


def test_paths_info_of_a_repo_with_no_known_commit_is_always_asked(hub):
    ask = lambda: [i.path for i in HfApi().get_paths_info("org/elsewhere", [FILE])]  # noqa: E731
    assert _ask_in_a_load(hub, ask) == ([FILE], 1)
    assert _ask_in_a_load(hub, ask) == ([FILE], 1)


def test_an_update_of_another_branch_is_noticed_and_main_does_not_hide_it(hub):
    def ask():
        HfApi().model_info(REPO)
        return HfApi().model_info(REPO, revision = "refs/pr/1").sha

    hub.branches = {"refs/pr/1": "c" * 40}
    assert _ask_in_a_load(hub, ask) == ("c" * 40, 2)
    assert _ask_in_a_load(hub, ask) == ("c" * 40, 0)
    hub_replay.check_for_updates(hub.checks[-1])
    assert _ask_in_a_load(hub, ask) == ("c" * 40, 0)
    hub.branches = {"refs/pr/1": "d" * 40}
    _minutes_later()
    hub_replay.check_for_updates(hub.checks[-1])
    assert _ask_in_a_load(hub, ask) == ("d" * 40, 2)


@pytest.mark.parametrize("first", ("listing", "sizes"))
def test_an_older_answer_is_noticed_beside_a_newer_one_added_later(hub, first):
    old = {
        "listing": lambda: HfApi().model_info(REPO).sha,
        "sizes": lambda: [i.path for i in HfApi().get_paths_info(REPO, [FILE])],
    }[first]

    def both():
        old()
        return HfApi().get_hf_file_metadata(url = huggingface_hub.hf_hub_url(REPO, FILE)).commit_hash

    assert _ask_in_a_load(hub, old)[1] == 1
    hub.sha = NEW
    assert _ask_in_a_load(hub, both) == (NEW, 1)
    hub_replay.check_for_updates(hub.checks[-1])
    assert _ask_in_a_load(hub, both) == (NEW, 2)


def test_a_commit_asked_for_by_name_survives_an_update_of_main_but_not_lost_access(hub):
    def ask():
        HfApi().get_paths_info(REPO, [FILE], revision = OLD)
        return HfApi().model_info(REPO, revision = OLD).sha

    assert _ask_in_a_load(hub, ask)[1] == 2
    assert _ask_in_a_load(hub, ask)[1] == 0
    hub.sha = NEW
    hub_replay.check_for_updates(hub.checks[-1])
    assert _ask_in_a_load(hub, ask)[1] == 0
    hub.access = 403
    _minutes_later()
    hub_replay.check_for_updates(hub.checks[-1])
    assert _ask_in_a_load(hub, ask)[1] == 2


def test_paths_info_is_kept_per_question_and_per_credential(hub):
    def ask(path, token):
        return lambda: [i.path for i in HfApi(token = token).get_paths_info(REPO, [path])]

    assert _ask_in_a_load(hub, ask(FILE, False)) == ([FILE], 1)
    assert _ask_in_a_load(hub, ask("other.safetensors", False)) == (["other.safetensors"], 1)
    assert _ask_in_a_load(hub, ask(FILE, False)) == ([FILE], 0)
    assert _ask_in_a_load(hub, ask(FILE, "hf_someoneelse")) == ([FILE], 1)
    assert _ask_in_a_load(hub, ask(FILE, False), hf_token = "hf_other") == ([FILE], 1)
    text = "".join(p.read_text() for p in (hub.cache.parent / "records").glob("*.json"))
    assert "hf_other" not in text and "hf_someoneelse" not in text


def test_mlx_begin_load_replays_its_hub_calls(hub, monkeypatch, tmp_path):
    from core.inference import mlx_diffusion_backend as mlx_mod
    from utils import hf_cache_settings, hf_xet_fallback

    gguf = "z-image-turbo-Q4_K_M.gguf"
    hub.siblings = [
        {"rfilename": FILE, "size": 4},
        {"rfilename": "model_index.json", "size": 2},
        {"rfilename": "text_encoder/config.json", "size": 2},
        {"rfilename": "text_encoder/model.safetensors", "size": 4},
        {"rfilename": "tokenizer/tokenizer_config.json", "size": 2},
        {"rfilename": "vae/config.json", "size": 2},
        {"rfilename": "vae/diffusion_pytorch_model.safetensors", "size": 4},
    ]
    _seed_cached_repo(
        hub.cache,
        REPO,
        OLD,
        hub.etag,
        (
            FILE,
            gguf,
            "model_index.json",
            "text_encoder/config.json",
            "text_encoder/model.safetensors",
            "tokenizer/tokenizer_config.json",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
        ),
    )
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: str(hub.cache))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(hub.cache))
    monkeypatch.setattr(
        hf_xet_fallback,
        "hf_hub_download_with_xet_fallback",
        lambda repo_id, filename, token = None, **kw: hf_hub_download(
            repo_id,
            filename,
            revision = kw.get("revision"),
            cache_dir = kw.get("cache_dir") or str(hub.cache),
            local_files_only = bool(kw.get("local_files_only", False)),
        ),
    )
    monkeypatch.setattr(
        mlx_mod,
        "fetch_gguf",
        lambda repo_id, filename, hf_token, **kw: hf_hub_download(
            repo_id,
            FILE,
            cache_dir = str(hub.cache),
            local_files_only = bool(kw.get("local_files_only", False)),
        ),
    )
    monkeypatch.setattr(
        mlx_mod,
        "plan_for_load",
        lambda *a, **k: types.SimpleNamespace(
            dense_bits = 8,
            te_bits = 8,
            fits = True,
            planned_bytes = 1,
            budget_bytes = 2,
            as_dict = lambda: {},
        ),
    )
    monkeypatch.setattr(mlx_mod.convert, "cache_dir_for", lambda *a, **k: tmp_path / "mlx_out")
    monkeypatch.setattr(mlx_mod.convert, "conversion_complete", lambda *a, **k: True)
    monkeypatch.setattr(mlx_mod, "_link_base_components", lambda *a, **k: None)
    monkeypatch.setattr(mlx_mod, "resolve_int8_prefill", lambda *a, **k: ("off", None))
    rt = types.SimpleNamespace(
        build = lambda *a, **k: object(),
        cache_text_encodings = lambda *a, **k: None,
        free = lambda: None,
    )

    def do_load():
        backend = mlx_mod.MlxDiffusionBackend()
        monkeypatch.setattr(backend, "_rt", lambda: rt)
        req = DiffusionLoadRequest(
            model_path = REPO,
            gguf_filename = gguf,
            base_repo = REPO,
            family_override = "z-image",
            model_kind = "gguf",
        )
        hub.seen.clear()
        with hub_replay.load_request("image", req):
            backend.begin_load(
                REPO,
                gguf_filename = gguf,
                base_repo = REPO,
                family_override = "z-image",
                model_kind = "gguf",
            )
            assert backend._load_thread is not None
            backend._load_thread.join(10)
        assert backend._loading is None and backend._state is not None
        return len(hub.seen)

    assert do_load() >= 2
    hub.down = True
    assert do_load() == 0
    hub.down = False
    hub.file.unlink()
    assert do_load() >= 2


def test_sd_cpp_begin_load_replays_its_hub_calls(hub, monkeypatch):
    from core.inference import diffusion_content, diffusion_families
    from core.inference import sd_cpp_backend as sd_mod
    from utils import hf_xet_fallback

    gguf = "z-image-turbo-Q4_K_M.gguf"
    companion = "org/companion"
    _seed_cached_repo(hub.cache, REPO, OLD, hub.etag, (FILE, gguf))
    _seed_cached_repo(hub.cache, companion, OLD, hub.etag, (FILE,))

    monkeypatch.setattr(
        hf_xet_fallback,
        "hf_hub_download_with_xet_fallback",
        lambda repo_id, filename, token = None, **kw: hf_hub_download(
            repo_id,
            filename,
            cache_dir = str(hub.cache),
            local_files_only = bool(kw.get("local_files_only", False)),
        ),
    )
    monkeypatch.setattr(sd_mod, "_assert_pick_is_not_speech", lambda *a, **k: None)
    monkeypatch.setattr(
        diffusion_families, "assert_flux3_checkpoint_matches_family", lambda *a, **k: None
    )
    monkeypatch.setattr(diffusion_content, "sd_cpp_gguf_refusal", lambda *a, **k: None)
    monkeypatch.setattr(sd_mod, "_base_sample_sigmas", lambda *a, **k: (None, REPO))

    workers = []
    real_account_thread = sd_mod.account_thread

    def capture_thread(*args, **kwargs):
        t = real_account_thread(*args, **kwargs)
        workers.append(t)
        return t

    monkeypatch.setattr(sd_mod, "account_thread", capture_thread)
    engine = types.SimpleNamespace(binary = "/fake/sd-cli", version = lambda: "1.0")

    def do_load():
        workers.clear()
        backend = sd_mod.SdCppDiffusionBackend()
        monkeypatch.setattr(backend, "_resolve_backend", lambda: ("oneshot", None, engine))
        monkeypatch.setattr(
            backend,
            "_asset_specs",
            lambda *a, **k: [(REPO, FILE, "diffusion_model"), (companion, FILE, "vae")],
        )
        req = DiffusionLoadRequest(
            model_path = REPO,
            gguf_filename = gguf,
            base_repo = REPO,
            family_override = "z-image",
            model_kind = "gguf",
        )
        hub.seen.clear()
        with hub_replay.load_request("image", req):
            backend.begin_load(
                REPO,
                gguf_filename = gguf,
                base_repo = REPO,
                family_override = "z-image",
                model_kind = "gguf",
            )
            assert workers
            workers[-1].join(10)
        assert backend._loading is None and backend._state is not None
        return len(hub.seen)

    assert do_load() >= 4
    hub.down = True
    assert do_load() == 0
    hub.down = False
    hub.file.unlink()
    assert do_load() >= 4
