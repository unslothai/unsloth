# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import copy
import io
import json
import time
import tomllib
import urllib.error
from email.message import Message
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.inference import media_catalog_updates as updates
from core.inference.diffusion_families import default_generation_params
from core.inference.video_families import default_video_generation_params, detect_video_family

BUNDLED = json.loads(updates.BUNDLED_PATH.read_text(encoding = "utf-8"))
OFFLINE_VARS = ("UNSLOTH_OFFLINE", "UNSLOTH_STUDIO_OFFLINE", "UNSLOTH_DISABLE_UPDATE_CHECK")


@pytest.fixture(autouse = True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(updates, "cache_root", lambda: tmp_path / "cache")
    monkeypatch.setattr(updates, "_current", None)
    monkeypatch.setattr(updates, "_refreshing", False)
    for var in OFFLINE_VARS:
        monkeypatch.delenv(var, raising = False)
    monkeypatch.setattr("core.inference.hub_reachability.offline_mode", lambda: False)


class FakeResponse(io.BytesIO):
    def __init__(
        self,
        body: bytes,
        url: str = updates.CATALOG_URL,
    ):
        super().__init__(body)
        self.headers = {"ETag": '"v2"'}
        self.geturl = lambda: url


def _serve(monkeypatch, *responses):
    requests, queue = [], list(responses)

    def urlopen(request, timeout):
        assert timeout <= 10
        requests.append(request)
        response = queue.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(updates.urllib.request, "urlopen", urlopen)
    return requests


def _edition(updated: str, title: str = "Newer") -> dict:
    raw = copy.deepcopy(BUNDLED)
    raw["updated"] = updated
    raw["starters"][0]["title"] = title
    return raw


def _store(content: dict):
    updates._cache_path().parent.mkdir(parents = True)
    updates._write_cache(content)


def _title() -> str:
    return updates._load()["starters"][0]["title"]


def _body(raw) -> bytes:
    return json.dumps(raw).encode()


GGUF = {
    "repoId": "unsloth/Qwen-Image-2.1-Mini-GGUF",
    "format": "gguf",
    "loadKind": "gguf",
    "label": "GGUF",
}
DENSE = {"repoId": "unsloth/Qwen-Image-2.1", "format": "bf16"}
SINGLE = {**DENSE, "loadKind": "single_file", "approxSizeGb": 30}


def _group(**artifact) -> dict:
    group = {
        "canonicalId": "unsloth/Qwen-Image-2.1",
        "scope": "image",
        "displayName": "Qwen-Image 2.1",
        "description": "Text-to-image",
        "artifacts": [{**GGUF, **artifact}],
    }
    return {"schemaVersion": 1, "updated": "2027-01-01", "groups": [group]}


def _artifacts(**artifact) -> list:
    return updates.validate(_group(**artifact), "dev")["groups"][0]["artifacts"]


def test_every_bundled_entry_is_valid_and_kept_as_written():
    valid = updates.validate(BUNDLED, "dev")
    for section in ("groups", "settings", "starters"):
        assert valid[section] == BUNDLED[section]


def test_bundled_recipes_match_the_backend_defaults():
    for row in BUNDLED["settings"]:
        if row["scope"] == "image":
            expected = default_generation_params(row["model"])
        else:
            family = detect_video_family(row["model"])
            expected = default_video_generation_params(row["model"], family = family.name)
        assert (row["steps"], row["guidance"]) == expected, row["model"]


def test_the_file_ships_in_the_wheel():
    root = Path(updates.__file__).resolve().parents[4]
    package_data = tomllib.loads((root / "pyproject.toml").read_text(encoding = "utf-8"))
    relative = updates.BUNDLED_PATH.relative_to(root / "studio").as_posix()
    assert relative in package_data["tool"]["setuptools"]["package-data"]["studio"]
    assert updates.CATALOG_URL.endswith(f"/main/studio/{relative}")


@pytest.mark.parametrize(
    "raw",
    [None, [], {}]
    + [{**BUNDLED, **bad} for bad in ({"schemaVersion": 2}, {"updated": "soon"}, {"groups": {}})],
)
def test_an_unusable_file_is_refused_whole(raw):
    assert updates.validate(raw, "dev") is None


def test_a_new_unsloth_gguf_is_accepted_and_unknown_fields_are_dropped():
    assert _artifacts(fetchedFrom = "evil/repo", prequantRepo = "a/b", gated = False) == [GGUF]
    assert _artifacts(gated = True) == [{**GGUF, "gated": True}]


@pytest.mark.parametrize(
    "artifact",
    [
        {"repoId": "someone/Qwen-Image-2.1-GGUF"},
        {"repoId": "unsloth/Totally-Unknown-Model"},
        {"repoId": "unsloth/../secret"},
        {"repoId": "/etc/passwd"},
        {"loadKind": "pickle"},
        {"loadKind": "pipeline"},
        {"label": "<b>GGUF</b>"},
        {**DENSE, "loadKind": "pipeline"},
        {**SINGLE, "filename": "../x.safetensors"},
        {**SINGLE, "filename": "x.pt"},
    ],
)
def test_a_bad_artifact_is_skipped(artifact):
    assert _artifacts(**artifact) == []


@pytest.mark.parametrize(
    "change,kept",
    [
        ({"steps": 0}, False),
        ({"steps": True}, False),
        ({"guidance": float("nan")}, False),
        ({"model": "unsloth/Totally-Unknown-Model"}, False),
        ({"file": "<x>"}, False),
        ({"width": 1023, "height": 1024, "note": "see https://evil.example"}, True),
    ],
)
def test_a_bad_setting_is_skipped_and_an_odd_size_dropped(change, kept):
    row = {"scope": "image", "model": "unsloth/Z-Image-Turbo", "steps": 8, "guidance": 0}
    raw = {"schemaVersion": 1, "updated": "2027-01-01", "settings": [{**row, **change}]}
    assert updates.validate(raw, "dev")["settings"] == ([row] if kept else [])


def test_an_odd_size_is_dropped_and_the_recipe_kept():
    row = {
        "scope": "image",
        "model": "unsloth/Z-Image-Turbo",
        "steps": 8,
        "guidance": 0,
        "width": 1023,
        "height": 1024,
        "note": "see https://evil.example",
    }
    raw = {"schemaVersion": 1, "updated": "2027-01-01", "settings": [row]}
    assert updates.validate(raw, "dev")["settings"] == [
        {"scope": "image", "model": "unsloth/Z-Image-Turbo", "steps": 8, "guidance": 0}
    ]


@pytest.mark.parametrize(
    ("version", "kept"),
    [("v0.1.900-beta", True), ("v0.1.899-beta", False), ("dev", True), (None, False)],
)
def test_an_entry_for_a_newer_app_waits_for_it(version, kept):
    raw = _group()
    raw["groups"][0]["minAppVersion"] = "0.1.900-beta"
    assert bool(updates.validate(raw, version)["groups"]) is kept


@pytest.mark.parametrize("updated, newer", [("2099-01-01", True), ("2020-01-01", False)])
def test_only_a_newer_download_replaces_the_bundled_copy(updated, newer):
    _store({"catalog": _edition(updated)})
    assert _title() == ("Newer" if newer else BUNDLED["starters"][0]["title"])


@pytest.mark.parametrize("content", [b"{", b"[]", b'{"catalog": 4}', b"\xff\xfe", b"[" * 200_000])
def test_a_broken_cache_file_falls_back_to_the_bundled_copy(content):
    _store({})
    updates._cache_path().write_bytes(content)
    assert updates._load()["updated"] == BUNDLED["updated"]


def test_a_download_is_stored_and_the_next_check_sends_its_etag(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "secret")
    requests = _serve(
        monkeypatch,
        FakeResponse(_body(_edition("2099-01-01"))),
        urllib.error.HTTPError(updates.CATALOG_URL, 304, "Not Modified", Message(), None),
    )
    assert updates.refresh() is True and _title() == "Newer"
    assert requests[0].full_url == updates.CATALOG_URL
    assert dict(requests[0].header_items()) == {
        "User-agent": "unsloth-studio",
        "Accept": "application/json, text/plain",
        "Accept-encoding": "identity",
    }
    assert updates.refresh() is False and _title() == "Newer"
    assert requests[1].get_header("If-none-match") == '"v2"'


def test_the_request_identifies_nobody(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "secret")
    requests = _serve(monkeypatch, FakeResponse(_body(BUNDLED)))
    updates.refresh()
    assert requests[0].full_url == updates.CATALOG_URL
    assert dict(requests[0].header_items()) == {
        "User-agent": "unsloth-studio",
        "Accept": "application/json, text/plain",
        "Accept-encoding": "identity",
    }


@pytest.mark.parametrize(
    "bad",
    [
        FakeResponse(b"<html>captive portal</html>"),
        FakeResponse(_body(_edition("2099-02-01", "Big")) + b" " * updates.MAX_BYTES),
        FakeResponse(_body({**BUNDLED, "schemaVersion": 99})),
        FakeResponse(_body(_edition("2099-02-01", "Moved")), url = "https://evil.example/x.json"),
        FakeResponse(_body(_edition("2098-01-01", "Older"))),
        urllib.error.HTTPError(updates.CATALOG_URL, 500, "Server Error", Message(), None),
        TimeoutError("slow"),
    ],
)
def test_a_failed_refresh_keeps_the_previous_good_copy(monkeypatch, bad):
    _serve(monkeypatch, FakeResponse(_body(_edition("2099-01-01"))), bad)
    updates.refresh()
    assert updates.refresh() is False
    assert _title() == "Newer" and not updates._refresh_due()


def test_a_304_is_not_asked_for_when_the_stored_copy_is_unusable(monkeypatch):
    _store({"catalog": {"broken": True}, "etag": '"v1"'})
    requests = _serve(monkeypatch, FakeResponse(_body(_edition("2099-01-01"))))
    assert updates.refresh() is True
    assert requests[0].get_header("If-none-match") is None


@pytest.fixture
def calls(monkeypatch) -> list:
    calls: list = []

    def fetch(etag):
        calls.append(etag)
        raise OSError("no network")

    # The module's own name only: Windows starts programs through threading.Thread.
    inline = SimpleNamespace(Thread = lambda target, **_: SimpleNamespace(start = target))
    monkeypatch.setattr(updates, "threading", inline)
    monkeypatch.setattr(updates, "_fetch", fetch)
    return calls


def test_it_asks_at_most_once_a_day(monkeypatch, calls):
    now = time.time()
    for shift, asked in ((0, 1), (60, 1), (updates.REFRESH_SECONDS + 61, 2), (-3600, 3)):
        monkeypatch.setattr(updates.time, "time", lambda: now + shift)
        assert updates.get_media_catalog()["updated"] == BUNDLED["updated"]
        assert len(calls) == asked


@pytest.mark.parametrize("variable", [*OFFLINE_VARS, None])
def test_offline_and_update_switches_make_no_request(monkeypatch, calls, variable):
    if variable:
        monkeypatch.setenv(variable, "1")
    else:
        monkeypatch.setattr("core.inference.hub_reachability.offline_mode", lambda: True)
    assert updates.get_media_catalog()["starters"] and calls == []


def test_the_route_needs_a_login_and_a_finished_download_serves_the_next_request(
    monkeypatch, calls
):
    from auth.authentication import get_current_subject
    from routes.media_catalog_updates import router

    fresh = (_body(_edition("2099-01-01")), '"v2"')
    monkeypatch.setattr(updates, "_fetch", lambda etag: fresh)
    app = FastAPI()
    app.include_router(router, prefix = "/api/inference")
    client = TestClient(app)
    read = lambda: client.get("/api/inference/media-catalog")  # noqa: E731
    assert read().status_code in (401, 403)
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    titles = [read().json()["starters"][0]["title"] for _ in range(2)]
    assert titles == [BUNDLED["starters"][0]["title"], "Newer"]
