# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The daily check of the model files: only a changed launch may turn it red, never the Hub."""

from __future__ import annotations

import http.client
import importlib.util
import io
import json
import os
import struct
import urllib.error

import pytest

PATH = os.path.join(os.path.dirname(__file__), "fixtures", "launch_plan", "make_fixtures.py")
GGUF = b"GGUF" + struct.pack("<IQQ", 3, 0, 0)
KEY, FILE = "qwen36_27b_q4kxl", "Qwen3.6-27B-UD-Q4_K_XL.gguf"


class Answer(io.BytesIO):
    def __init__(
        self,
        body,
        status = 200,
        length = None,
    ):
        super().__init__(body)
        self.status = status
        self.headers = {"Content-Length": str(len(body) if length is None else length)}


@pytest.fixture
def hub(monkeypatch):
    spec = importlib.util.spec_from_file_location("launch_plan_make_fixtures", PATH)
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)
    repo, rev, _ = mf.MODELS[KEY]
    mf.rel = repo.replace("/", "__") + "/" + FILE
    monkeypatch.setattr(mf, "MODELS", {KEY: mf.MODELS[KEY]})
    monkeypatch.setattr(mf, "SIDECAR_VARIANTS", {})
    monkeypatch.setattr(mf, "NEWER_FILES", {})
    manifest = {
        "models": {KEY: {"repo": repo, "revision": rev, "weights": [mf.rel]}},
        "files": {mf.rel: {"size": 9, "header_bytes": 9}},
    }
    mf.saved, mf.asked, mf.slept, mf.faults, mf.main = [], [], [], [], {FILE: "new"}
    monkeypatch.setattr(mf, "_committed", lambda: (manifest, {mf.rel: b"old"}))
    monkeypatch.setattr(mf, "_save", lambda *a: mf.saved.append(a))
    monkeypatch.setattr(mf.time, "sleep", mf.slept.append)

    def urlopen(req, timeout):
        mf.asked.append(req.full_url)
        if mf.faults:
            fault = mf.faults.pop(0) if len(mf.faults) > 1 else mf.faults[0]
            if isinstance(fault, Exception):
                raise fault
            if fault is not None:
                return fault()
        if "/api/models/" not in req.full_url:
            return Answer(GGUF, 206)
        files = mf.main if req.full_url.split("?")[0].endswith("/main") else {FILE: "old"}
        siblings = [
            {"rfilename": f, "size": len(GGUF), "blobId": "b", "lfs": {"sha256": s}}
            for f, s in files.items()
        ]
        return Answer(json.dumps({"sha": "c0ffee", "siblings": siblings}).encode())

    monkeypatch.setattr(mf.urllib.request, "urlopen", urlopen)
    return mf


def http_error(code):
    return urllib.error.HTTPError("https://huggingface.co", code, "no", {}, io.BytesIO())


HICCUPS = {
    "429": http_error(429),
    "503": http_error(503),
    "timeout": TimeoutError("timed out"),
    "dns": urllib.error.URLError("Temporary failure in name resolution"),
    "dropped": http.client.RemoteDisconnected("closed"),
    "cut_short": lambda: Answer(b"{", length = 500),
}


def test_a_changed_file_is_read_at_the_listed_commit(hub):
    assert hub.newest() == 0
    [(manifest, blobs)] = hub.saved
    assert blobs[hub.rel].startswith(b"GGUF")
    assert manifest["files"][hub.rel]["size"] == len(GGUF)
    assert "/resolve/c0ffee/" in hub.asked[-1]


@pytest.mark.parametrize("fault", HICCUPS)
def test_a_short_hiccup_is_read_again(hub, fault):
    hub.faults = [HICCUPS[fault], HICCUPS[fault], None]
    assert hub.newest() == 0
    assert len(hub.saved) == 1 and len(hub.slept) == 2


@pytest.mark.parametrize("before", [0, 2], ids = ["listing", "header"])
@pytest.mark.parametrize("fault", [*HICCUPS, "range_ignored"])
def test_a_long_outage_warns_and_keeps_the_stored_files(hub, fault, before, capsys):
    if fault == "range_ignored" and not before:
        pytest.skip("listings are read whole")
    # A server that ignores the range would send the whole model.
    hub.faults = [None] * before + [HICCUPS.get(fault, lambda: Answer(GGUF, 200))]
    assert hub.newest() == 0
    assert hub.saved == []
    assert "::warning::Hugging Face could not be read" in capsys.readouterr().out
    assert sum(hub.slept) >= 300


def test_an_error_page_instead_of_the_listing_warns(hub, capsys):
    hub.faults = [lambda: Answer(b"<html>")]
    assert hub.newest() == 0
    assert hub.saved == [] and "::warning::" in capsys.readouterr().out


def test_reads_stop_long_before_the_job_does(hub, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(hub.time, "monotonic", lambda: now[0])

    def slow():
        now[0] += 400
        raise TimeoutError("timed out")

    hub.faults = [slow]
    assert hub.newest() == 0
    assert hub.saved == [] and now[0] <= 1200


def test_a_repo_that_is_gone_is_not_a_hiccup(hub):
    hub.faults = [http_error(404)]
    with pytest.raises(urllib.error.HTTPError):
        hub.newest()
    assert hub.slept == []


def test_a_file_that_is_gone_is_named(hub, capsys):
    hub.main = {}
    assert hub.newest() == 0
    assert f"::warning::{KEY}: {FILE} is no longer on the Hub" in capsys.readouterr().out
