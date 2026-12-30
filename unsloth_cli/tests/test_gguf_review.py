# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import email.message
import io
import json
import sys
import urllib.error

import pytest
import typer

from unsloth_cli import _inference as inference

_REVIEW = {
    "error_kind": "gguf_review_required",
    "message": "'m.gguf' was flagged",
    "model_name": "m.gguf",
    "approvable": True,
    "fingerprint": "a" * 64,
    "findings": [
        {
            "severity": "HIGH",
            "file": "tokenizer.chat_template",
            "check": "Links to a program or script",
            "evidence": "https://example.invalid/a.exe",
        }
    ],
}


class _Reply(io.BytesIO):
    pass


def _server(monkeypatch, review, *, late):
    """Refuses with the review until it is approved, either at once or in a padded body."""
    calls = []

    def request(
        self,
        method,
        path,
        payload = None,
        timeout = None,
    ):
        calls.append((path, payload))
        if path.endswith("/approve"):
            return _Reply(b"{}")
        if any(p.endswith("/approve") for p, _ in calls):
            return _Reply(b'{"status": "loaded", "model": "m"}')
        if late:
            body = {"_deferred_error": {"status_code": 409, "detail": review}}
            return _Reply(json.dumps(body).encode())
        raise urllib.error.HTTPError(
            "http://x",
            409,
            "Conflict",
            email.message.Message(),
            io.BytesIO(json.dumps({"detail": review}).encode()),
        )

    monkeypatch.setattr(inference.HttpChatBackend, "_request", request)
    return inference.HttpChatBackend("http://127.0.0.1:1", "token"), calls


@pytest.mark.parametrize("late", [False, True])
def test_the_user_can_load_a_flagged_file_after_seeing_why(monkeypatch, capsys, late):
    backend, calls = _server(monkeypatch, _REVIEW, late = late)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising = False)
    monkeypatch.setattr(typer, "confirm", lambda *a, **k: True)
    assert backend._post_load({"model_path": "m"})["status"] == "loaded"
    assert "Links to a program" in capsys.readouterr().err
    assert calls[1] == ("/api/models/gguf-review/approve", {"fingerprint": "a" * 64})


@pytest.mark.parametrize(
    "review, terminal, answer",
    [
        (_REVIEW, True, False),
        (_REVIEW, False, True),
        ({**_REVIEW, "approvable": False, "error_kind": "gguf_blocked"}, True, True),
    ],
)
def test_nothing_loads_without_a_yes(monkeypatch, review, terminal, answer):
    backend, calls = _server(monkeypatch, review, late = False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: terminal, raising = False)
    monkeypatch.setattr(typer, "confirm", lambda *a, **k: answer)
    with pytest.raises(typer.Exit):
        backend._post_load({"model_path": "m"})
    assert len(calls) == 1


def test_studio_run_prints_the_reason_and_not_the_whole_answer(monkeypatch):
    from unsloth_cli.commands import studio

    body = json.dumps({"_deferred_error": {"status_code": 409, "detail": _REVIEW}}).encode()
    monkeypatch.setattr(studio, "_direct_urlopen", lambda *a, **k: _Reply(body))
    with pytest.raises(RuntimeError) as failed:
        studio._load_model_via_http(
            port = 1,
            api_key = "k",
            model = "m",
            gguf_variant = None,
            max_seq_length = 0,
            load_in_4bit = True,
        )
    assert str(failed.value) == "Model load failed (HTTP 409): 'm.gguf' was flagged"
