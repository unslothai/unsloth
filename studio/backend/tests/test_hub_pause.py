# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import types

import pytest

huggingface_hub = pytest.importorskip("huggingface_hub")
if getattr(huggingface_hub, "set_client_factory", None) is None:  # pragma: no cover
    pytest.skip(reason = "needs huggingface_hub's httpx client", allow_module_level = True)
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402
from huggingface_hub.errors import (  # noqa: E402
    EntryNotFoundError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
)
from huggingface_hub.utils import _http as _hub_http  # noqa: E402

from core.inference import hub_reachability, hub_replay  # noqa: E402
from core.inference.prequant_header_probe import read_hub_checkpoint_header  # noqa: E402
from models.inference import DiffusionLoadRequest  # noqa: E402

httpx = getattr(_hub_http, "httpx2", None) or getattr(_hub_http, "httpx")

REPO, OLD, NEW = "org/model", "a" * 40, "b" * 40
GGUF, INDEX, OPTIONAL = "Q8/model-Q8_0.gguf", "model_index.json", "modular_config.json"
LIMIT = {"ratelimit": '"api";r=0;t=55', "ratelimit-policy": '"fixed window";"api";q=500;w=300'}


@pytest.fixture
def hub(monkeypatch, tmp_path):
    state = types.SimpleNamespace(
        sha = OLD,
        listings = (200, {}),
        files = (200, {}),
        fails = None,
        took = 0.0,
        now = 1000.0,
        slept = [],
        seen = [],
        remote = {GGUF: 4, INDEX: 4},
    )

    def handler(request):
        state.seen.append(f"{request.method} {request.url.path.split('/resolve/main/')[-1]}")
        state.now += state.took
        if state.fails is not None:
            raise state.fails("no answer", request = request)
        status, headers = state.files if request.method == "HEAD" else state.listings
        if status != 200:
            return httpx.Response(status, headers = headers, json = {}, request = request)
        if request.method == "HEAD":
            name = request.url.path.split("/resolve/main/")[-1]
            commit = {"x-repo-commit": state.sha}
            if name not in state.remote:
                missing = {**commit, "x-error-code": "EntryNotFound"}
                return httpx.Response(404, headers = missing, request = request)
            found = {**commit, "etag": f'"{"e" * 64}"', "content-length": "4"}
            return httpx.Response(200, headers = found, request = request)
        if "/resolve/" in request.url.path:
            return httpx.Response(200, headers = {"x-repo-commit": state.sha}, content = b"data")
        siblings = [{"rfilename": name, "size": size} for name, size in state.remote.items()]
        body = {"id": REPO, "sha": state.sha, "gated": False, "siblings": siblings}
        return httpx.Response(200, json = body, request = request)

    state.cache = tmp_path / "hub"
    entry = state.cache / "models--org--model"
    state.snapshot = entry / "snapshots" / OLD
    (state.snapshot / "Q8").mkdir(parents = True)
    (entry / "refs").mkdir()
    (entry / "refs" / "main").write_text(OLD)
    (state.snapshot / GGUF).write_bytes(b"data")
    (state.snapshot / INDEX).write_text(json.dumps({"_class_name": "P", "vae": ["d", "V"]}))

    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", hub_replay.ENV):
        monkeypatch.delenv(name, raising = False)
    constants = huggingface_hub.constants
    monkeypatch.setattr(constants, "ENDPOINT", "https://huggingface.co")
    monkeypatch.setattr(
        constants,
        "HUGGINGFACE_CO_URL_TEMPLATE",
        "https://huggingface.co/{repo_id}/resolve/{revision}/{filename}",
    )
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_TELEMETRY", True)
    monkeypatch.setattr(hub_replay, "_records_dir", lambda: tmp_path / "records")
    monkeypatch.setattr(hub_replay, "_hub_caches", lambda: [state.cache])
    monkeypatch.setattr(hub_replay, "_active", None)
    monkeypatch.setattr(hub_replay, "_shared", {})
    monkeypatch.setattr(hub_replay, "_check_later", lambda session: None)
    clock = types.SimpleNamespace(
        monotonic = lambda: state.now,
        time = lambda: state.now,
        sleep = state.slept.append,
    )
    monkeypatch.setattr(hub_replay, "time", clock)
    monkeypatch.setattr(_hub_http, "time", clock)
    try:
        from core.inference import hub_pause
    except ImportError:
        hub_pause = types.SimpleNamespace(reset = lambda: None)
    else:
        monkeypatch.setattr(hub_pause, "time", clock)
    hub_reachability._UNREACHABLE.clear()
    hub_pause.reset()
    huggingface_hub.set_client_factory(lambda: httpx.Client(transport = httpx.MockTransport(handler)))
    try:
        yield state
    finally:
        huggingface_hub.set_client_factory(_hub_http.default_client_factory)
        hub_reachability._UNREACHABLE.clear()
        hub_pause.reset()


def _listing(token = None):
    try:
        return HfApi().model_info(REPO, files_metadata = True, token = token)
    except (HfHubHTTPError, OSError, httpx.TransportError):
        return None


def _load(
    hub,
    *names,
    optional = (),
    looks = (),
    token = None,
    listings = 2,
    **settings,
):
    body = {"model_path": REPO, "model_kind": "gguf", "gguf_filename": GGUF, "hf_token": token}
    request = DiffusionLoadRequest(**{**body, **settings})
    result = types.SimpleNamespace(paths = [], listings = [], absent = [])

    class Backend:
        _loading, _state = object(), None

        def run(self):
            result.listings = [_listing(token) for _ in range(listings)]
            for name in names or (GGUF,):
                result.paths.append(
                    hf_hub_download(REPO, name, cache_dir = str(hub.cache), token = token)
                )
            for name in optional:
                try:
                    hf_hub_download(REPO, name, cache_dir = str(hub.cache), token = token)
                except (EntryNotFoundError, OSError) as exc:
                    result.absent.append(type(exc).__name__)
            for name in looks:
                read_hub_checkpoint_header("org/hosted", name)
            self._loading, self._state = None, object()

    hub.seen.clear()
    hub.slept.clear()
    with hub_replay.load_request("image", request):
        hub_replay.carry(Backend().run)()
    result.seen = list(hub.seen)
    return result


def _refuse(
    hub,
    status = 429,
    headers = LIMIT,
):
    hub.listings = hub.files = (status, dict(headers))


@pytest.mark.parametrize("status", [429, 500, 503])
def test_a_refused_load_asks_once_and_the_next_loads_not_at_all(hub, status):
    _refuse(hub, status, {})
    first = _load(hub)
    assert first.seen == ["GET /api/models/org/model", f"HEAD {GGUF}"]
    again = _load(hub)
    assert again.seen == [] and again.paths == first.paths == [str(hub.snapshot / GGUF)]


@pytest.mark.parametrize(
    "status, headers, seconds",
    [
        (429, LIMIT, 55),
        (429, {"retry-after": "120"}, 120),
        (429, {"retry-after": "86400"}, 300),
        (429, {}, 300),
        (503, {}, 60),
        (503, {"retry-after": "20"}, 20),
    ],
)
def test_the_pause_ends_when_the_hub_said_and_a_changed_repo_is_noticed(
    hub, status, headers, seconds
):
    _refuse(hub, status, headers)
    _load(hub)
    hub.listings = hub.files = (200, {})
    hub.sha = NEW
    hub.now += seconds - 1
    assert _load(hub).seen == []
    hub.now += 2
    assert _load(hub, listings = 1).listings[0].sha == NEW


def test_no_answer_in_time_costs_one_wait(hub):
    hub.fails, hub.took = httpx.ReadTimeout, 10.0
    assert len(_load(hub).seen) == 1
    assert _load(hub).seen == []


def test_a_question_that_decides_what_loads_is_asked_again_after_a_minute(hub):
    hub.fails, hub.took = httpx.ReadTimeout, 10.0
    _load(hub)
    hub.fails, hub.took = None, 0.0

    def ask():
        hub.seen.clear()
        body = {"model_path": REPO, "model_kind": "gguf", "gguf_filename": GGUF}
        with hub_replay.load_request("image", DiffusionLoadRequest(**body)):
            try:
                hub_reachability.model_info(HfApi(), REPO, skip_when_unreachable = False)
            except OSError:
                pass
        return hub.seen

    assert ask() == []
    hub.now += 61
    assert ask() == ["GET /api/models/org/model"]


def test_a_slow_hub_is_asked_for_each_listing_once_and_for_no_file_on_disk(hub):
    hub.took = 10.0
    slow = _load(hub)
    assert slow.seen == ["GET /api/models/org/model"]
    assert [listing.sha for listing in slow.listings] == [OLD, OLD]
    hub.took = 0.0
    hub.now += 301
    assert _load(hub).seen == [f"HEAD {GGUF}"]
    assert _load(hub).seen == []


def test_a_file_that_is_missing_is_asked_for_at_once(hub):
    _refuse(hub)
    _load(hub)
    hub.listings = hub.files = (200, {})
    hub.remote["vae/model.safetensors"] = 4
    loaded = _load(hub, "vae/model.safetensors")
    assert "HEAD vae/model.safetensors" in loaded.seen
    assert loaded.paths == [str(hub.snapshot / "vae/model.safetensors")]


def test_a_picked_file_that_is_missing_is_looked_up_at_once(hub):
    _refuse(hub)
    _load(hub)
    (hub.snapshot / GGUF).unlink()
    hub.listings = (200, {})
    hub.files = (404, {"x-error-code": "EntryNotFound", "x-repo-commit": OLD})
    with pytest.raises(EntryNotFoundError):
        _load(hub)
    assert "GET /api/models/org/model" in hub.seen


def test_a_config_file_the_model_does_not_have_is_not_waited_for(hub):
    _refuse(hub)
    first = _load(hub, optional = [OPTIONAL])
    assert hub.slept == [] and first.seen.count(f"HEAD {OPTIONAL}") == 1
    assert first.absent == ["LocalEntryNotFoundError"]
    again = _load(hub, optional = [OPTIONAL])
    assert again.seen == [] and again.absent == first.absent


LOOKS = ["model-INT8.safetensors", "model-FP8.safetensors"]


def _looked_at(result):
    return sum(any(name in question for name in LOOKS) for question in result.seen)


@pytest.mark.parametrize("failure", [429, httpx.ConnectTimeout])
def test_no_look_at_a_hosted_file_the_load_can_do_without_during_a_pause(hub, failure):
    if failure == 429:
        _refuse(hub)
    else:
        hub.fails = failure
    assert _looked_at(_load(hub, looks = LOOKS)) == 0
    hub.fails, hub.listings, hub.files = None, (200, {}), (200, {})
    hub.now += 400
    assert _looked_at(_load(hub, looks = LOOKS)) == 2


def test_a_slow_hub_is_still_asked_about_a_hosted_file_when_the_model_is_not_here(hub):
    from core.inference import hub_pause

    hub.took = 10.0
    assert _looked_at(_load(hub, looks = LOOKS)) == 0
    hub_pause.reset()
    (hub.snapshot / GGUF).unlink()
    assert _looked_at(_load(hub, INDEX, looks = LOOKS)) == 2


def test_a_slow_hub_is_asked_once_for_a_listing_with_and_without_sizes(hub):
    hub.took = 10.0
    request = DiffusionLoadRequest(model_path = REPO, model_kind = "gguf", gguf_filename = GGUF)
    with hub_replay.load_request("image", request):
        plain = HfApi().model_info(REPO)
        sized = HfApi().model_info(REPO, files_metadata = True)
    assert plain.sha == sized.sha and {f.rfilename for f in plain.siblings} == {GGUF, INDEX}
    assert len(hub.seen) == 1


@pytest.mark.parametrize("proof", ["listing", "cache"])
def test_a_file_known_to_be_absent_is_answered_as_the_hub_would(hub, proof):
    if proof == "cache":
        marker = hub.snapshot.parents[1] / ".no_exist" / OLD / OPTIONAL
        marker.parent.mkdir(parents = True)
        marker.touch()
        _refuse(hub)
    else:
        hub.files = (429, LIMIT)
    loaded = _load(hub, optional = [OPTIONAL])
    assert f"HEAD {OPTIONAL}" not in loaded.seen and hub.slept == []
    assert loaded.absent == ["RemoteEntryNotFoundError"]


def test_missing_weights_keep_huggingface_hubs_own_retries(hub):
    _refuse(hub)
    with pytest.raises(LocalEntryNotFoundError):
        _load(hub, "vae/model.safetensors")
    assert hub.slept and hub.seen.count("HEAD vae/model.safetensors") > 2


def test_a_config_file_a_load_did_without_is_not_waited_for_again(hub):
    _refuse(hub)
    assert _load(hub, optional = ["tokenizer/chat_template.jinja"]).absent and hub.slept
    again = _load(hub, optional = ["tokenizer/chat_template.jinja"])
    assert again.seen == [] and hub.slept == [] and again.absent == ["LocalEntryNotFoundError"]


@pytest.mark.parametrize("name", ["vae/config.json", "tokenizer/merges.txt"])
def test_a_missing_config_file_the_model_needs_survives_one_refusal(hub, name):
    (hub.snapshot / name).parent.mkdir()
    hub.remote[name] = 4
    hub.files = (503, {})
    hub_sleep = hub.slept.append

    def recover(seconds):
        hub_sleep(seconds)
        hub.files = (200, {})

    _hub_http.time.sleep = recover
    assert _load(hub, name).paths == [str(hub.snapshot / name)]
    assert hub.slept and hub.seen.count(f"HEAD {name}") > 1


def test_a_token_typed_in_settings_asks_at_once_and_shares_no_refusal(hub):
    _refuse(hub)
    _load(hub)
    hub.listings = hub.files = (200, {})
    assert _load(hub, token = "hf_typed").listings[0].sha == OLD
    assert _load(hub).seen == []


def test_refused_listings_do_not_hold_back_files(hub):
    hub.listings = (429, LIMIT)
    assert f"HEAD {GGUF}" in _load(hub).seen
    assert _load(hub).seen == []


def test_a_quick_answer_ends_a_pause_after_a_timeout(hub):
    hub.fails, hub.took = httpx.ReadTimeout, 10.0
    _load(hub)
    hub.fails, hub.took = None, 0.0
    hub.remote["vae/model.safetensors"] = 4
    _load(hub, "vae/model.safetensors", listings = 0)
    assert "GET /api/models/org/model" in _load(hub, listings = 1).seen


def test_a_download_and_other_requests_outside_a_load_always_ask(hub):
    _refuse(hub)
    _load(hub)
    hub.seen.clear()
    assert _listing() is None
    assert hub.seen == ["GET /api/models/org/model"]


def test_the_switch_turns_it_off(hub, monkeypatch):
    monkeypatch.setenv(hub_replay.ENV, "0")
    _refuse(hub)
    assert len(_load(hub).seen) == len(_load(hub).seen) == 3


def test_the_plan_before_a_load_asks_nothing_either(hub):
    import asyncio

    _refuse(hub)
    _load(hub)

    @hub_replay.replays_plan("image")
    async def plan(request):
        _listing()
        return types.SimpleNamespace(entries = [], plan_failed = True, incompatible_reason = None)

    hub.seen.clear()
    body = {"model_path": REPO, "model_kind": "gguf", "gguf_filename": GGUF}
    asyncio.run(plan(request = DiffusionLoadRequest(**body, pinned_path = None)))
    assert hub.seen == []


def test_a_pipeline_that_loaded_is_not_looked_up_again(hub):
    _refuse(hub)
    whole = dict(model_kind = "pipeline", gguf_filename = None)
    assert len(_load(hub, INDEX, **whole).seen) == 3
    assert _load(hub, INDEX, **whole).seen == []
    (hub.snapshot / INDEX).unlink()
    with pytest.raises(LocalEntryNotFoundError):
        _load(hub, INDEX, **whole)
    assert "GET /api/models/org/model" in hub.seen


def test_a_load_with_a_healthy_hub_keeps_no_notes(hub, monkeypatch):
    from core.inference import hub_pause

    walks = []
    real = hub_replay._repo_state
    monkeypatch.setattr(hub_replay, "_repo_state", lambda repo: walks.append(repo) or real(repo))
    _load(hub)
    assert walks == [REPO]
    assert hub_pause._finished == {}
