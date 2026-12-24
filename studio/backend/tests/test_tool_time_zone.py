# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import sys
import threading
import uuid
from types import SimpleNamespace

import pytest

import core.inference.tool_time_zone as tool_time_zone
import routes.inference as route
from core.inference import tool_tasks, tools
from core.scheduled_tasks import scheduler

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "the tools keep the PC's clock")

# No daylight saving, so the offsets below hold all year.
KIRITIMATI, TOKYO, HONOLULU = "Pacific/Kiritimati", "Asia/Tokyo", "Pacific/Honolulu"
CALLS = {
    "terminal": {"command": "date +%z"},
    "python": {"code": "import time; print(time.strftime('%z'))"},
}


@pytest.fixture(autouse = True)
def _no_server_zone(monkeypatch, tmp_path):
    monkeypatch.delenv("TZ", raising = False)
    monkeypatch.setattr(tools, "_get_workdir", lambda *_a, **_k: str(tmp_path))


@pytest.fixture
def chat(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from auth.authentication import get_current_subject

    seen = []

    class _NoGGUF:
        is_loaded = False
        supports_tools = False

    class _Model:
        active_model_name = "qwen"
        models = {"qwen": {"chat_template_info": {"template": "x"}, "is_mlx": True}}

        def generate_chat_completion_with_tools(self, **kwargs):
            full = kwargs["permission_mode"] == "full"
            for name, arguments in CALLS.items():
                seen.append(tools.execute_tool(name, arguments, disable_sandbox = full).strip())
            yield {"type": "content", "text": "done"}

        def reset_generation_state(self, *_args):
            return None

    async def _tools(*_args, **_kwargs):
        return [{"type": "function", "function": {"name": name}} for name in CALLS]

    monkeypatch.setattr(
        route, "_detect_safetensors_features", lambda *_a, **_k: {"supports_tools": True}
    )
    monkeypatch.setattr(route, "_select_request_tools", _tools)
    monkeypatch.setattr(route, "get_llama_cpp_backend", lambda: _NoGGUF())
    monkeypatch.setattr(route, "get_inference_backend", lambda: _Model())
    app = FastAPI()
    app.include_router(route.router, prefix = "/v1")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    client = TestClient(app)

    def send(zone = None, mode = "off"):
        seen.clear()
        response = client.post(
            "/v1/chat/completions",
            json = {
                "messages": [{"role": "user", "content": "what time is it?"}],
                "stream": True,
                "enable_tools": True,
                "permission_mode": mode,
            },
            headers = {"X-Unsloth-Timezone": zone} if zone is not None else {},
        )
        assert response.status_code == 200, response.text
        return list(seen)

    return send


@pytest.mark.parametrize("mode", ["off", "full"])
def test_tools_run_in_the_browsers_zone(chat, mode):
    assert chat(KIRITIMATI, mode) == ["+1400", "+1400"]


@pytest.mark.parametrize("mode", ["off", "full"])
def test_without_a_browser_zone_tools_run_in_the_servers(chat, monkeypatch, mode):
    monkeypatch.setenv("TZ", TOKYO)
    assert chat(None, mode) == ["+0900", "+0900"]


@pytest.mark.parametrize("stream", [False, True])
def test_the_messages_api_runs_tools_in_the_callers_zone(monkeypatch, stream):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from auth.authentication import get_current_subject

    seen = []

    def _generate(**_kwargs):
        seen.append(tools.execute_tool("terminal", CALLS["terminal"]).strip())
        yield {"type": "content", "text": "done"}

    backend = SimpleNamespace(
        is_loaded = True,
        is_vision = False,
        supports_tools = True,
        model_identifier = "test-model",
        context_length = 4096,
        count_chat_tokens = lambda *_args, **_kwargs: 2,
        generate_chat_completion_with_tools = _generate,
    )
    monkeypatch.setattr(route, "get_llama_cpp_backend", lambda: backend)
    app = FastAPI()
    app.include_router(route.router, prefix = "/v1")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    response = TestClient(app).post(
        "/v1/messages",
        json = {
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "what time is it?"}],
            "enable_tools": True,
            "enabled_tools": ["terminal"],
            "permission_mode": "off",
            "stream": stream,
        },
        headers = {"X-Unsloth-Timezone": KIRITIMATI},
    )
    assert response.status_code == 200, response.text
    assert seen == ["+1400"]


def test_the_browsers_zone_outranks_the_servers(chat, monkeypatch):
    monkeypatch.setenv("TZ", TOKYO)
    assert chat(HONOLULU) == ["-1000", "-1000"]


def test_a_zone_never_outlives_its_request(chat, monkeypatch):
    monkeypatch.setenv("TZ", TOKYO)
    assert [chat(zone)[0] for zone in (KIRITIMATI, None, HONOLULU)] == ["+1400", "+0900", "-1000"]


@pytest.mark.parametrize("zone", ["UTC", "Etc/UTC", "GMT", "Etc/GMT", "Atlantic/Reykjavik"])
def test_a_browser_hiding_its_zone_does_not_override_the_servers(chat, monkeypatch, zone):
    monkeypatch.setenv("TZ", TOKYO)
    assert chat(zone) == ["+0900", "+0900"]


def _env(zone):
    tool_time_zone.set_requested_zone(SimpleNamespace(headers = {"x-unsloth-timezone": zone}))
    try:
        return tool_time_zone.time_zone_env()
    finally:
        tool_time_zone.set_requested_zone(None)


@pytest.mark.parametrize(
    "header",
    [
        "",
        "Mars/Olympus",
        ":Asia/Tokyo",
        "Asia/Tokyo\nLD_PRELOAD=x",
        " Asia/Tokyo",
        "asia/tokyo",
        "/etc/passwd",
        "../../../etc/passwd",
        "../zoneinfo/Asia/Tokyo",
        "/usr/share/zoneinfo/Asia/Tokyo",
        "posix/Asia/Tokyo",
        "zone.tab",
        "JST-9",
        "<x>-9",
        "$(id)",
        "+09:00",
        "A" * 5000,
    ],
)
def test_only_an_iana_name_is_taken_from_the_header(monkeypatch, header):
    assert _env(header) == {}
    monkeypatch.setenv("TZ", TOKYO)
    assert _env(header)["TZ"] == TOKYO


def test_a_scheduled_task_set_to_utc_runs_in_utc(monkeypatch):
    monkeypatch.setenv("TZ", TOKYO)
    request = scheduler._producer_request(None, "run-1", threading.Event(), "UTC")
    tool_time_zone.set_requested_zone(request)
    try:
        assert tools.execute_tool("terminal", CALLS["terminal"]).strip() == "+0000"
    finally:
        tool_time_zone.set_requested_zone(None)


def test_a_posix_server_zone_is_passed_on(monkeypatch):
    monkeypatch.setenv("TZ", "XYZ-5")
    assert _env(None) == {"TZ": "XYZ-5"}


def test_no_zone_name_is_set_on_windows(monkeypatch):
    monkeypatch.setenv("TZ", TOKYO)
    monkeypatch.setattr(sys, "platform", "win32")
    assert _env(HONOLULU) == {}


def test_a_tzdir_of_the_server_that_lacks_the_zone_is_not_used(chat, monkeypatch, tmp_path):
    monkeypatch.setenv("TZDIR", str(tmp_path))
    assert chat(HONOLULU, "full") == ["-1000", "-1000"]


def test_a_host_without_zone_data_uses_the_packaged_copy(monkeypatch):
    tzdata = pytest.importorskip("tzdata")
    monkeypatch.setattr(tool_time_zone, "_SYSTEM_ZONES", "/nonexistent")
    packaged = os.path.join(os.path.dirname(tzdata.__file__), "zoneinfo")
    assert _env(TOKYO) == {"TZ": TOKYO, "TZDIR": packaged}
    monkeypatch.setattr(tool_time_zone, "_packaged_zones", lambda: None)
    assert _env(TOKYO) == {}


def test_a_background_task_keeps_the_zone_of_its_request():
    thread_id = f"zone-{uuid.uuid4().hex}"
    tool_time_zone.set_requested_zone(SimpleNamespace(headers = {"x-unsloth-timezone": KIRITIMATI}))
    try:
        tools.execute_tool(
            "terminal",
            {"command": "sleep 2; date +%z"},
            timeout = 1,
            thread_id = thread_id,
            background_tasks = True,
        )
    finally:
        tool_time_zone.set_requested_zone(None)
    (task,) = tool_tasks.thread_tasks(thread_id)
    assert task.done.wait(30)
    assert "+1400" in task.result
