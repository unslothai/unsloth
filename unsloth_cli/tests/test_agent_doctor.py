# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import urllib.error

import pytest
from typer.testing import CliRunner

from studio.backend.utils import coding_agents
from unsloth_cli.commands import start


@pytest.fixture
def doctor(monkeypatch):
    monkeypatch.setattr(
        coding_agents, "detect_installed_coding_agents", lambda: ["claude", "dsh", "pi"]
    )
    monkeypatch.setattr(start, "find_studio_server", lambda: "https://studio.example/private")
    monkeypatch.setenv("UNSLOTH_API_KEY", "sensitive")
    status = dict(
        active_model = "gemma",
        context_length = 8192,
        native_context_length = 131072,
        parallel_slots = 2,
        supports_tools = True,
        private = "sensitive",
    )
    requests = []

    def request(
        method,
        url,
        token,
        payload = None,
        **kwargs,
    ):
        requests.append((method, url))
        assert token == "sensitive"
        if method == "GET":
            return status
        assert payload["model"] == "gemma"
        return {
            "choices": [
                {
                    "message": {
                        "tool_calls": [{"function": {"name": "report", "arguments": '{"value":7}'}}]
                    }
                }
            ]
        }

    monkeypatch.setattr(start, "_http_json", request)

    def run(*args, code = 0):
        result = CliRunner().invoke(start.start_app, ["doctor", *args, "--json"])
        assert result.exit_code == code, (result.output, result.exception)
        assert "sensitive" not in result.output and "private" not in result.output
        return json.loads(result.output)

    return run, status, requests


def test_reports_served_window_without_generation(doctor):
    run, status, requests = doctor
    report = run()
    assert report["studio"] == "remote"
    assert report["runtime"]["context_length"] == 8192
    assert report["runtime"]["native_context_length"] == 131072
    assert report["agents"]["dsh"]["warning"]
    assert report["agents"]["pi"]["output_limit"] == 2048
    assert report["agents"]["codex"]["installed"] is False
    assert requests == [("GET", "https://studio.example/private/api/inference/status")]


def test_probe_requires_actual_call(doctor, monkeypatch):
    run, status, requests = doctor
    assert run("pi", "--check-tools")["tool_check"] == "passed"
    assert requests[-1][1].endswith("/v1/chat/completions")
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda method, *a, **kw: status
        if method == "GET"
        else {"choices": [{"message": {"content": "Done"}}]},
    )
    assert run("pi", "--check-tools", code = 1)["tool_check"] == "failed"


def test_missing_or_non_chat_model_is_never_probed(doctor):
    run, status, requests = doctor
    for model in (None, "external::host::model"):
        status["active_model"] = model
        assert run("pi", "--check-tools", code = 1)["error"]
    status.update(active_model = "gemma", is_diffusion = True)
    assert run("pi", code = 1)["error"]
    assert run("pi", "--check-tools", code = 1)["error"]
    assert [method for method, _ in requests] == ["GET"] * 4


def test_doctor_denied(doctor, monkeypatch):
    run, _, _ = doctor

    def deny(*args, **kwargs):
        raise urllib.error.HTTPError("sensitive", 401, "sensitive", None, None)

    monkeypatch.setattr(start, "_http_json", deny)
    assert "401" in run("claude", code = 1)["error"]
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    assert run("claude", code = 1)["studio"] == "unreachable"


@pytest.mark.parametrize("extra", [(), ("--check-tools",)])
def test_speech_only_does_not_report_a_budget_or_probe(doctor, monkeypatch, extra):
    run, status, requests = doctor
    status.update(active_model = "voice", is_audio = True)
    rows = [
        {"id": "voice", "task": "text-to-speech", "loaded": True},
        {"id": "gemma", "loaded": False},
    ]
    monkeypatch.setattr(start, "_loaded_models_response", lambda *_: {"data": rows})
    report = run("pi", *extra, code = 1)
    assert report["error"] == "Load a local chat model in Studio."
    assert report["agents"]["pi"] == {"installed": True}
    assert "model" not in report and "runtime" not in report and "tool_check" not in report
    assert [method for method, _ in requests] == ["GET"]


def test_audio_chat_model_still_supports_tools(doctor, monkeypatch):
    run, status, _ = doctor
    status.update(is_audio = True, chat_audio = True)
    monkeypatch.setattr(start, "_loaded_models_response", lambda *_: {"data": [{"id": "gemma"}]})
    assert run("pi", "--check-tools")["tool_check"] == "passed"


def test_speech_and_chat_use_the_chat_residents_status_and_tools(doctor, monkeypatch):
    run, status, requests = doctor
    status.update(active_model = "voice", is_audio = True, context_length = 40960)
    rows = [{"id": "voice", "task": "text-to-speech"}, {"id": "gemma", "loaded": True}]
    monkeypatch.setattr(start, "_loaded_models_response", lambda *_: {"data": rows})
    request = start._http_json

    def serve(method, url, *args, **kwargs):
        if url.endswith("/status?model=gemma"):
            return {"active_model": "gemma", "context_length": 8192}
        return request(method, url, *args, **kwargs)

    monkeypatch.setattr(start, "_http_json", serve)
    report = run("pi", "--check-tools")
    assert report["model"] == "gemma"
    assert report["runtime"]["context_length"] == 8192
    assert report["agents"]["pi"]["output_limit"] == 2048
    assert report["tool_check"] == "passed"

    # Older servers can ignore the model parameter and still return the speech resident.
    monkeypatch.setattr(start, "_http_json", request)
    assert run("pi", "--check-tools", code = 1)["error"]
    assert [method for method, _ in requests].count("POST") == 1


@pytest.mark.parametrize("active", ["/models/gemma", "ref:0123456789abcdef"])
def test_speech_and_a_local_chat_model_use_the_chat_residents_status(doctor, monkeypatch, active):
    run, status, _ = doctor
    status.update(active_model = "voice", is_audio = True)
    rows = [{"id": "voice", "task": "text-to-speech"}, {"id": "gemma", "loaded": True}]
    monkeypatch.setattr(start, "_loaded_models_response", lambda *_: {"data": rows})
    request = start._http_json

    def serve(method, url, *args, **kwargs):
        if url.endswith("/status?model=gemma"):
            return {"active_model": active, "is_local_model": True, "context_length": 8192}
        return request(method, url, *args, **kwargs)

    monkeypatch.setattr(start, "_http_json", serve)
    report = run("pi", "--check-tools")
    assert report["model"] == "gemma"
    assert report["runtime"]["context_length"] == 8192
    assert report["tool_check"] == "passed"
