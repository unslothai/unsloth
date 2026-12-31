# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
import struct
import threading
import types
from pathlib import Path

import pytest

huggingface_hub = pytest.importorskip("huggingface_hub")
if getattr(huggingface_hub, "set_client_factory", None) is None:  # pragma: no cover
    pytest.skip(reason = "needs huggingface_hub's httpx client", allow_module_level = True)
from huggingface_hub.utils import _http as _hub_http  # noqa: E402

import routes.inference as inf  # noqa: E402
from core.inference import hub_pause, hub_replay, llama_cpp  # noqa: E402
from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend  # noqa: E402
from hub.utils.download_manifest import ExpectedFile, write_manifest  # noqa: E402
from models.inference import ValidateModelRequest  # noqa: E402
from utils import hf_cache_settings, transformers_version, utils as studio_utils  # noqa: E402
from utils.models import model_config  # noqa: E402

httpx = getattr(_hub_http, "httpx2", None) or getattr(_hub_http, "httpx")

REPO, QUANT = "org/Tiny-GGUF", "Q4_K_M"
MAIN, VISION, DRAFTER = "Tiny-Q4_K_M.gguf", "mmproj-F16.gguf", "mtp-Tiny.gguf"
TABLE = "engram/Tiny-engram-Q8_0.gguf_file"
OLD, NEW = "a" * 40, "b" * 40


def _gguf(architecture = "llama"):
    def text(value):
        return struct.pack("<Q", len(value)) + value.encode()

    pair = text("general.architecture") + struct.pack("<I", 8) + text(architecture)
    return struct.pack("<IIQQ", 0x46554747, 3, 0, 1) + pair


@pytest.fixture
def hub(monkeypatch, tmp_path):
    state = types.SimpleNamespace(
        cache = tmp_path / "hub",
        sha = OLD,
        files = {MAIN: _gguf(), VISION: _gguf("clip")},
        down = None,
        asked = [],
        waits = [],
        probed = [],
        released = threading.Event(),
        fetched = [],
        checks = [],
    )

    def handler(request):
        path = request.url.path
        state.asked.append(f"{request.method} {path}")
        state.waits.append(request.extensions["timeout"]["read"])
        if state.down == "silent":
            state.released.wait(60)
        if state.down == "slow":
            state.released.wait(0.5)
        if state.down == 503:
            return httpx.Response(503, request = request)
        if state.down not in (None, "slow"):
            raise state.down("no answer", request = request)
        listed = [
            {"type": "file", "path": name, "size": len(data), "oid": "1" * 40}
            for name, data in state.files.items()
        ]
        if request.method == "HEAD":
            name = path.partition("/resolve/")[2].partition("/")[2]
            headers = {"x-repo-commit": state.sha, "etag": '"1"', "content-length": "1"}
            if name not in state.files:
                headers["x-error-code"] = "EntryNotFound"
            return httpx.Response(
                200 if name in state.files else 404, headers = headers, request = request
            )
        if "/tree/" in path or "/paths-info/" in path:
            return httpx.Response(200, json = listed, request = request)
        siblings = [{"rfilename": f["path"], "size": f["size"], "blobId": "1" * 40} for f in listed]
        body = {"id": REPO, "sha": state.sha, "gated": False, "tags": [], "siblings": siblings}
        return httpx.Response(200, json = body, request = request)

    state.snapshot = state.cache / "models--org--Tiny-GGUF" / "snapshots" / OLD
    state.snapshot.mkdir(parents = True)
    (state.snapshot.parent.parent / "refs").mkdir()
    (state.snapshot.parent.parent / "refs" / "main").write_text(OLD)
    for name, data in state.files.items():
        (state.snapshot / name).write_bytes(data)

    def fetch(_repo, name, *_args, **_kwargs):
        state.fetched.append(name)
        (state.snapshot / name).parent.mkdir(exist_ok = True)
        (state.snapshot / name).write_bytes(state.files[name])
        return str(state.snapshot / name)

    for name in ("HF_TOKEN", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", hub_replay.ENV):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)
    monkeypatch.setattr(huggingface_hub.constants, "HF_TOKEN_PATH", str(tmp_path / "token"))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_DISABLE_TELEMETRY", True)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(state.cache))
    paths = hf_cache_settings.HuggingFaceCachePaths(
        tmp_path, state.cache, tmp_path / "xet", "environment"
    )
    monkeypatch.setattr(hf_cache_settings, "get_hf_cache_paths", lambda: paths)
    monkeypatch.setattr(studio_utils, "hf_dns_dead", lambda: False)
    monkeypatch.setattr(studio_utils, "_hf_reachability", None)
    monkeypatch.setattr(
        transformers_version,
        "hf_endpoint_unreachable",
        lambda *_a, **_k: state.probed.append(1) or False,
    )
    monkeypatch.setattr(model_config, "_hub_silent_since", {})
    monkeypatch.setattr(model_config.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        LlamaCppBackend,
        "_find_llama_server_binary",
        staticmethod(lambda **_k: "/bin/llama-server"),
    )
    monkeypatch.setattr(llama_cpp, "hf_hub_download_with_xet_fallback", fetch)
    monkeypatch.setattr(hub_replay, "_records_dir", lambda: tmp_path / "records")
    monkeypatch.setattr(hub_replay, "_checked", {})
    hub_pause.reset()
    monkeypatch.setattr(hub_replay, "_gave_up", {}, raising = False)
    monkeypatch.setattr(hub_replay, "_check_later", state.checks.append)
    hooks = _hub_http.default_client_factory().event_hooks
    huggingface_hub.set_client_factory(
        lambda: httpx.Client(
            transport = httpx.MockTransport(handler), timeout = 60.0, event_hooks = hooks
        )
    )
    try:
        yield state
    finally:
        state.released.set()
        huggingface_hub.set_client_factory(_hub_http.default_client_factory)


def _validate(repo = REPO, variant = QUANT):
    request = ValidateModelRequest(model_path = repo, gguf_variant = variant)
    return asyncio.run(inf.validate_model(request, None, "owner"))


@llama_cpp._with_gguf_load_marker
def _fetch_files(
    self,
    intent,
    load_cancel_event = None,
):
    asks = dict(hf_repo = intent.hf_repo, hf_token = None)
    with llama_cpp._hf_offline_if_unreachable():
        engram = intent.engram_precision and llama_cpp._resolve_engram_swap(
            intent.hf_repo, intent.hf_variant, None, intent.engram_precision
        )
        main = self._download_gguf(**asks, hf_variant = intent.hf_variant)
        self.files = [
            main,
            self._download_mmproj(**asks, near_path = main) if intent.is_vision else None,
            self._download_mtp(**asks, near_path = main),
            self._download_engram_table(**asks, table = engram.table, near_path = main)
            if engram
            else None,
        ]
    if intent.n_ctx < 0:
        raise RuntimeError("out of memory")
    return True


def _pick(hub, **intent):
    hub.asked.clear()
    hub.waits.clear()
    checked = _validate()
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._cancel_event = threading.Event()
    _fetch_files(
        backend,
        GgufLoadIntent(
            model_identifier = REPO,
            hf_repo = REPO,
            hf_variant = QUANT,
            is_vision = checked.is_vision,
            **intent,
        ),
    )
    return [Path(path).name for path in backend.files if path], len(hub.asked)


def _later(hub, monkeypatch):
    sessions, hub.checks[:] = list(hub.checks), []
    monkeypatch.setattr(hub_replay.time, "sleep", lambda _seconds: None)
    for session in sessions:
        _check_later(session)


_check_later = hub_replay._check_later


def test_a_downloaded_model_is_loaded_again_without_a_request(hub):
    files, asked = _pick(hub)
    assert files == [MAIN, VISION] and asked > 0
    hub.down = httpx.ConnectError
    assert _pick(hub) == (files, 0)


def _plan_again(hub):
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._cancel_event = threading.Event()
    intent = GgufLoadIntent(model_identifier = REPO, hf_repo = REPO, hf_variant = QUANT, is_vision = True)
    files = []

    @llama_cpp._with_gguf_load_marker
    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        for _ in range(2):
            hub.asked.clear()
            _fetch_files.__wrapped__(self, intent)
            files.append([Path(path).name for path in self.files if path])
        return True

    load(backend, intent)
    assert files[0] == files[1]
    return files[1], list(hub.asked)


def test_a_load_that_plans_again_asks_for_no_listing_twice(hub):
    assert _plan_again(hub) == ([MAIN, VISION], [])


def test_a_refused_listing_is_asked_for_again_in_the_same_load(hub):
    hub.down = 503
    session = hub_replay._ChatSession(REPO, hub_replay._Session("k", None, None), None, None)
    token = hub_replay._mine.set(session)
    try:
        hub_replay._install()
        hub_replay.keep_answers()
        ask = lambda: huggingface_hub.HfApi().model_info(REPO, token = False)  # noqa: E731
        with pytest.raises(Exception, match = "503"):
            ask()
        hub.down, sent = None, len(hub.asked)
        assert ask().sha == ask().sha == OLD
        assert len(hub.asked) == sent + 1
        with hub_replay.always_live():
            ask()
        assert len(hub.asked) == sent + 2
    finally:
        hub_replay._mine.reset(token)


def test_a_first_load_waits_for_one_unanswered_question(hub, monkeypatch):
    monkeypatch.setattr(hub_replay, "_HASTY_WAIT_SECONDS", 0.5)
    hub.down = "silent"
    assert _pick(hub) == ([MAIN, VISION], 1)
    assert _pick(hub) == ([MAIN, VISION], 0)
    assert hub.probed == []


@pytest.mark.parametrize("down", [httpx.ConnectError, httpx.ProxyError, 503])
def test_a_refused_question_is_not_repeated(hub, down):
    hub.down = down
    assert _pick(hub) == ([MAIN, VISION], 1)
    assert hub.probed == []


@pytest.mark.parametrize("recorded", [False, True])
def test_a_missing_vision_file_is_fetched(hub, recorded):
    if recorded:
        _pick(hub)
    (hub.snapshot / VISION).unlink()
    assert _pick(hub)[0] == [MAIN, VISION]
    assert hub.fetched == [VISION]


@pytest.mark.parametrize("name", [VISION, DRAFTER])
def test_a_file_whose_download_broke_off_is_fetched_by_the_next_load(hub, monkeypatch, name):
    hub.files[name] = _gguf()
    (hub.snapshot / name).unlink(missing_ok = True)
    answer = huggingface_hub.utils.get_session()._transport.handler
    cut = True

    def handler(request):
        if request.url.host == "cdn.example":
            if cut:
                raise httpx.ConnectError("cut off", request = request)
            if not request.url.query:
                return httpx.Response(403, request = request)
            return httpx.Response(200, content = hub.files[name], request = request)
        response = answer(request)
        if request.method == "HEAD" and request.url.path.endswith(name):
            size = str(len(hub.files[name]))
            headers = {**response.headers, "x-linked-size": size, "etag": f'"{"2" * 64}"'}
            headers["location"] = "https://cdn.example/blob?signature=1"
            return httpx.Response(302, headers = headers, request = request)
        return response

    huggingface_hub.set_client_factory(
        lambda: httpx.Client(transport = httpx.MockTransport(handler), timeout = 60.0)
    )

    def fetch(repo, name, *_args, cache_dir, **_kwargs):
        return huggingface_hub.hf_hub_download(repo, name, cache_dir = cache_dir)

    monkeypatch.setattr(llama_cpp, "hf_hub_download_with_xet_fallback", fetch)
    assert name not in _pick(hub)[0]
    cut = False
    files, _asked = _pick(hub)
    assert name in files
    hub.down = httpx.ConnectError
    assert _pick(hub) == (files, 0)


def test_a_vision_file_that_may_be_missing_is_asked_for_again_after_the_load(hub, monkeypatch):
    (hub.snapshot / VISION).unlink()
    hub.down = httpx.ReadTimeout
    assert _pick(hub) == ([MAIN], 1)
    assert hub.waits == [model_config._GGUF_LISTING_TIMEOUTS[0]]
    hub.down = None
    _later(hub, monkeypatch)
    assert hub.waits[1] == model_config._GGUF_LISTING_TIMEOUTS[-1]
    assert _pick(hub)[0] == [MAIN, VISION]


_FAULTS = {
    "slow": "slow",
    "silent": "silent",
    "timeout": httpx.ReadTimeout,
    "refused": httpx.ConnectError,
    "proxy": httpx.ProxyError,
    "503": 503,
}


@pytest.mark.parametrize("known", ["nothing", "answers", "slow", "refusal"])
@pytest.mark.parametrize("answered", [0, 1])
@pytest.mark.parametrize("fault", _FAULTS)
def test_a_vision_file_on_disk_is_always_used(hub, monkeypatch, fault, answered, known):
    monkeypatch.setattr(hub_replay, "_HASTY_WAIT_SECONDS", 0.2)
    monkeypatch.setattr(hub_pause, "SLOW_SECONDS", 0.3)
    if known == "answers":
        assert _pick(hub)[0] == [MAIN, VISION]
    elif known != "nothing":
        status, seconds = (200, 9.0) if known == "slow" else (429, 0.1)
        headers = {"ratelimit": '"api";r=0;t=200'} if status == 429 else {}
        hub_pause.note_answer(hub_replay._who(None), hub_pause.LISTINGS, status, headers, seconds)
    hub.sha = NEW
    answer = huggingface_hub.utils.get_session()._transport.handler

    def handler(request):
        hub.down = _FAULTS[fault] if len(hub.asked) >= answered else None
        return answer(request)

    huggingface_hub.set_client_factory(
        lambda: httpx.Client(transport = httpx.MockTransport(handler), timeout = 60.0)
    )
    for _ in range(2):
        assert _pick(hub)[0] == [MAIN, VISION]
    assert hub.fetched == []


def _time_passes(seconds):
    for key, (when, waited) in hub_replay._gave_up.items():
        hub_replay._gave_up[key] = (when - seconds, waited)


@pytest.mark.parametrize("down, seconds", [(httpx.ReadTimeout, 61), (httpx.ConnectError, 6)])
def test_a_vision_file_comes_back_soon_after_the_connection_does(hub, down, seconds):
    (hub.snapshot / VISION).unlink()
    hub.down = down
    assert _pick(hub)[0] == [MAIN]
    hub.down = None
    _time_passes(seconds)
    assert _pick(hub)[0] == [MAIN, VISION]


def test_a_line_that_stays_silent_costs_one_quick_question_a_load(hub, monkeypatch):
    (hub.snapshot / VISION).unlink()
    hub.down = httpx.ReadTimeout
    _pick(hub)
    monkeypatch.setattr(hub_replay, "_HASTY_WAIT_SECONDS", 0.5)
    hub.down = "silent"
    assert _pick(hub) == ([MAIN], 1)


@pytest.mark.parametrize("down", [httpx.ReadTimeout, httpx.ConnectError, 503])
def test_the_very_next_load_fetches_a_missing_vision_file(hub, down):
    (hub.snapshot / VISION).unlink()
    hub.down = down
    assert _pick(hub) == ([MAIN], 1)
    hub.down = None
    assert _pick(hub)[0] == [MAIN, VISION]
    assert hub.fetched == [VISION]


@pytest.mark.parametrize("down", [None, httpx.ReadTimeout, httpx.ConnectError, 503])
@pytest.mark.parametrize(
    "where", ["another commit", "another cache", "both files in another cache"]
)
def test_a_vision_file_from_another_download_is_used(hub, monkeypatch, where, down):
    from huggingface_hub.errors import LocalEntryNotFoundError

    repo = hub.snapshot.parent.parent
    if where == "another commit":
        new = hub.snapshot.parent / NEW
        new.mkdir()
        (hub.snapshot / MAIN).rename(new / MAIN)
        (repo / "refs" / "main").write_text(NEW)
        hub.sha = NEW
    else:
        other = hub.cache.parent / "other" / repo.name / "snapshots" / OLD
        other.mkdir(parents = True)
        for name in (VISION,) if where == "another cache" else (MAIN, VISION):
            (hub.snapshot / name).rename(other / name)
        monkeypatch.setattr(
            "hub.utils.hf_cache_state.hf_cache_roots", lambda **_k: [other.parents[2]]
        )

    def broken(*_args, **_kwargs):
        raise LocalEntryNotFoundError("no answer")

    monkeypatch.setattr(llama_cpp, "hf_hub_download_with_xet_fallback", broken)
    hub.down = down
    for _ in range(2):
        assert _pick(hub)[0] == [MAIN, VISION]


def test_a_download_record_without_a_vision_file_answers_for_it(hub):
    (hub.snapshot / VISION).unlink()
    write_manifest(
        "model",
        REPO,
        QUANT,
        [ExpectedFile(MAIN, len(hub.files[MAIN]))],
        hub_cache = hub.cache,
        commit_hash = OLD,
        metadata_derived = True,
    )
    hub.down = httpx.ReadTimeout
    assert _pick(hub) == ([MAIN], 1)


def test_a_missing_drafter_is_fetched(hub):
    hub.files[DRAFTER] = _gguf()
    assert _pick(hub)[0] == [MAIN, VISION, DRAFTER]
    hub.down = httpx.ConnectError
    assert _pick(hub) == ([MAIN, VISION, DRAFTER], 0)
    hub.down = None
    (hub.snapshot / DRAFTER).unlink()
    assert _pick(hub)[0] == [MAIN, VISION, DRAFTER]
    assert hub.fetched == [DRAFTER, DRAFTER]


def test_a_chosen_engram_table_is_fetched_over_a_slow_line(hub, monkeypatch):
    monkeypatch.setattr(hub_replay, "_HASTY_WAIT_SECONDS", 0.2)
    hub.files[TABLE] = b"table"
    hub.down = "slow"
    files = [MAIN, VISION, TABLE.partition("/")[2]]
    assert _pick(hub, engram_precision = "Q8_0")[0] == files
    assert hub.fetched == [TABLE]
    hub.down = None
    _pick(hub, engram_precision = "Q8_0")
    hub.down = httpx.ConnectError
    assert _pick(hub, engram_precision = "q8_0") == (files, 0)
    assert hub.fetched == [TABLE]


def test_a_drafter_missed_without_an_answer_comes_with_the_next_load(hub, monkeypatch):
    hub.files[DRAFTER] = _gguf()
    hub.down = httpx.ReadTimeout
    assert _pick(hub)[0] == [MAIN, VISION]
    hub.down = None
    _later(hub, monkeypatch)
    assert _pick(hub)[0] == [MAIN, VISION, DRAFTER]


def test_an_update_on_the_hub_reaches_the_load_after_the_next(hub, monkeypatch):
    _pick(hub)
    hub.sha, hub.files[DRAFTER] = NEW, _gguf()
    assert _pick(hub) == ([MAIN, VISION], 0)
    _later(hub, monkeypatch)
    assert _pick(hub)[0] == [MAIN, VISION, DRAFTER]


def test_a_split_model_without_all_its_parts_asks_the_hub(hub):
    parts = [f"Tiny-Q4_K_M-0000{n}-of-00002.gguf" for n in (1, 2)]
    hub.files = {name: _gguf() for name in (*parts, VISION)}
    (hub.snapshot / MAIN).unlink()
    (hub.snapshot / parts[0]).write_bytes(_gguf())
    assert _pick(hub)[0] == [parts[0], VISION]
    assert hub.fetched == parts
    _pick(hub)
    assert _pick(hub)[1] == 0
    (hub.snapshot / parts[1]).unlink()
    assert _pick(hub)[1] > 0


@pytest.mark.parametrize("down", [httpx.ConnectError, httpx.ReadTimeout])
@pytest.mark.parametrize(
    "downloaded, listed, loads",
    [
        (["Tiny-Q8_0.gguf"], [MAIN], "Q8_0"),
        ([f"Tiny-Q8_0-0000{n}-of-00002.gguf" for n in (1, 2)], [MAIN], "Q8_0"),
        ([MAIN, "Tiny-Q8_0.gguf"], ["Tiny-UD-Q4_K_XL.gguf"], QUANT),
        ([MAIN, "Tiny-Q8_0.gguf"], [], QUANT),
    ],
)
def test_a_bare_name_loads_a_downloaded_quant_offline(hub, down, downloaded, listed, loads):
    (hub.snapshot / MAIN).unlink()
    hub.files = {name: _gguf() for name in (*downloaded, *listed)} | {VISION: _gguf("clip")}
    for name in downloaded:
        (hub.snapshot / name).write_bytes(_gguf())

    def resolve(variant):
        asked = GgufLoadIntent(model_identifier = REPO, hf_repo = REPO, hf_variant = variant)
        hub.asked.clear()
        with hub_replay.chat_load(asked) as session:
            found = model_config.ModelConfig.from_identifier(REPO, gguf_variant = variant)
            session.complete = True
        return found.gguf_variant

    assert resolve("Q8_0") == "Q8_0"
    resolve(None)
    hub.down = down
    assert resolve(None) == loads
    assert len(hub.asked) == (1 if listed else 0)


def test_the_users_offline_setting_and_stay_online_setting_win(hub, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    hub.down = httpx.ReadTimeout
    assert _pick(hub)[1] > 1
    hub.down = None
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    assert _pick(hub) == ([MAIN, VISION], 0)
    assert not (hub.cache.parent / "records").exists()


def test_the_switch_and_a_managed_account_always_ask(hub, monkeypatch):
    _pick(hub)
    monkeypatch.setenv(hub_replay.ENV, "0")
    assert _pick(hub)[1] > 0
    monkeypatch.delenv(hub_replay.ENV)
    monkeypatch.setattr("utils.account_context.is_owner_context", lambda: False)
    assert _pick(hub)[1] > 0


def test_a_load_that_ran_out_of_memory_does_not_lose_the_answers(hub):
    _pick(hub)
    with pytest.raises(RuntimeError, match = "out of memory"):
        _pick(hub, n_ctx = -1)
    assert _pick(hub)[1] == 0


def test_an_offline_window_elsewhere_does_not_end_the_replay(hub, monkeypatch):
    _pick(hub)
    listed = model_config._hub_model_info

    def beside_another_request(*args, **kwargs):
        studio_utils._reset_hf_sessions()
        return listed(*args, **kwargs)

    monkeypatch.setattr(model_config, "_hub_model_info", beside_another_request)
    assert _pick(hub)[1] == 0


def test_only_a_gguf_is_answered_from_the_record(hub, monkeypatch):
    hub.files = {"config.json": b"{}", "adapter_config.json": b"{}"}
    seen = []

    async def load(_request):
        await asyncio.to_thread(model_config._hub_model_info, "org/plain")
        seen.append(len(hub.asked))
        return types.SimpleNamespace(is_gguf = False)

    request = types.SimpleNamespace(model_path = "org/plain", gguf_variant = None, hf_token = None)
    for _ in range(2):
        asyncio.run(hub_replay.replays_chat_load(load)(request))
    assert seen == [1, 2]


def test_a_gguf_is_not_asked_whether_it_is_an_adapter(hub):
    _pick(hub)
    assert not any("adapter_config.json" in asked for asked in hub.asked)


def test_the_command_line_looks_a_model_up_without_waiting(hub):
    pytest.importorskip("typer")
    from unsloth_cli._inference import resolve_model_config

    hub.down = httpx.ReadTimeout
    found = resolve_model_config(f"{REPO}:{QUANT}", hf_token = None)
    assert found.is_vision and found.gguf_variant == QUANT
    assert len(hub.asked) == 1
    hub.down = None
    hub_replay._gave_up.clear()
    resolve_model_config(f"{REPO}:{QUANT}", hf_token = None)
    hub.asked.clear()
    assert resolve_model_config(f"{REPO}:{QUANT}", hf_token = None).is_vision
    assert hub.asked == []


def test_the_hub_clients_own_refresh_does_not_hold_up_a_first_load(hub):
    from huggingface_hub.utils import get_session

    intent = GgufLoadIntent(model_identifier = REPO, hf_repo = REPO, hf_variant = QUANT)
    with hub_replay.chat_load(intent):
        address = f"{huggingface_hub.constants.ENDPOINT}/api/agent-harnesses"
        assert get_session().get(address).status_code == 404
    assert hub.asked == []


def test_a_load_that_gave_up_reads_no_projector_header(hub):
    hub.down = httpx.ConnectError
    intent = GgufLoadIntent(model_identifier = REPO, hf_repo = REPO, hf_variant = QUANT)
    with hub_replay.chat_load(intent), llama_cpp._hf_offline_if_unreachable():
        model_config.detect_gguf_model_remote(REPO)
        assert llama_cpp._remote_mmproj_is_image(REPO, VISION, None) is False
    assert len(hub.asked) == 1


def _text_model(hub):
    """No vision file, neither on disk nor listed, and no download record that says so."""
    (hub.snapshot / VISION).unlink()
    del hub.files[VISION]


def _listings(hub):
    return [asked for asked in hub.asked if "/paths-info/" not in asked]


def test_a_first_load_asks_for_one_listing(hub):
    hub.files[DRAFTER] = _gguf()
    assert _pick(hub)[0] == [MAIN, VISION, DRAFTER]
    assert _listings(hub) == [f"GET /api/models/{REPO}"]
    assert hub.probed == []


def test_a_listing_that_may_be_cut_proves_no_file_absent(hub, monkeypatch):
    _text_model(hub)
    monkeypatch.setattr(model_config, "_MAX_COMPLETE_LISTING", len(hub.files) - 1)
    assert _pick(hub)[0] == [MAIN]
    assert f"GET /api/models/{REPO}/tree/main" in hub.asked
    (record,) = (hub.cache.parent / "records").glob("*.json")
    assert not hub_replay._nothing_missing(json.loads(record.read_text()), REPO)
    monkeypatch.setattr(model_config, "_MAX_COMPLETE_LISTING", len(hub.files))
    assert hub_replay._nothing_missing(json.loads(record.read_text()), REPO)


@pytest.mark.parametrize("status,headers", [(429, {"ratelimit": '"api";r=0;t=200'}), (503, {})])
def test_after_a_refusal_only_a_vision_file_that_may_be_missing_is_asked_for(hub, status, headers):
    who = hub_replay._who(None)
    hub_pause.note_answer(who, hub_pause.LISTINGS, status, headers, 0.1)
    assert _pick(hub) == ([MAIN, VISION], 0)
    (hub.snapshot / VISION).unlink()
    assert _pick(hub)[0] == [MAIN, VISION]
    assert hub.fetched == [VISION]


def test_after_a_slow_answer_only_what_the_disk_cannot_tell_is_asked(hub):
    hub_pause.note_answer(hub_replay._who(None), hub_pause.LISTINGS, 200, {}, 9.0)
    assert _pick(hub) == ([MAIN, VISION], 0)
    (hub.snapshot / VISION).unlink()
    assert _pick(hub)[0] == [MAIN, VISION]
    assert len(_listings(hub)) == 1


def test_a_slow_answer_to_a_chat_load_starts_the_pause(hub, monkeypatch):
    _text_model(hub)
    monkeypatch.setattr(hub_pause, "SLOW_SECONDS", 0.3)
    hub.down = "slow"
    assert _pick(hub)[0] == [MAIN]
    assert len(_listings(hub)) == 1
    assert [pause.answers for pause in hub_pause._pauses.values()] == [True, True]


def test_an_update_of_studio_keeps_what_is_known_about_the_disk(hub, monkeypatch):
    _text_model(hub)
    assert _pick(hub)[0] == [MAIN]
    monkeypatch.setattr(hub_replay, "_build_stamp", lambda: "the next version")
    monkeypatch.setattr(hub_replay, "_HASTY_WAIT_SECONDS", 0.5)
    hub.down = "silent"
    assert _pick(hub) == ([MAIN], 1)
    assert hub.probed == []
    hub_pause.reset()
    hub_replay._gave_up.clear()
    hub.down = None
    hub.files[VISION] = _gguf("clip")
    assert _pick(hub)[0] == [MAIN, VISION]


@pytest.mark.parametrize("reachable", [False, True])
def test_a_late_answer_is_waited_for_only_on_a_line_that_works(hub, monkeypatch, reachable):
    _text_model(hub)
    monkeypatch.setattr(hub_replay, "_HASTY_WAIT_SECONDS", 0.1)
    monkeypatch.setattr(
        transformers_version,
        "hf_endpoint_unreachable",
        lambda *_a, **_k: hub.probed.append(1) or not reachable,
    )
    hub.down = "slow" if reachable else "silent"
    assert _pick(hub)[0] == [MAIN]
    assert len(_listings(hub)) == 1
    assert hub.probed == [1]


def test_the_load_route_is_covered():
    route = inf._load_model_impl.__wrapped__
    assert route.__globals__["__name__"] == hub_replay.__name__


def test_a_file_tree_is_kept_with_its_commit(hub):
    _pick(hub)
    (record,) = (hub.cache.parent / "records").glob("*.json")
    answers = json.loads(record.read_text())["answers"]
    assert hub_replay._recorded_commits(answers)[REPO, "main"] == {OLD}
