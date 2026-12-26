# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

import unsloth_cli.claude_subagent_mcp as bridge


def _stub_env(monkeypatch, tmp_path):
    """Minimum env + claude lookup for driving run_local_agent under a fake Popen."""
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_BASE_URL", "http://127.0.0.1:8888")
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_API_KEY", "sk-unsloth-test")
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_MODEL", "unsloth/model-GGUF:Q4_K_M")
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    monkeypatch.setattr(bridge.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(bridge, "_claude_flags", lambda model, settings = None: ["--settings", "{}"])


def test_protocol_lists_and_calls_local_agent():
    initialized = bridge._response(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
    )
    assert initialized["result"]["serverInfo"]["name"] == "unsloth-local-agent"

    listed = bridge._response({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool = listed["result"]["tools"][0]
    assert tool["name"] == "unsloth_agent"
    assert "spawn an Unsloth or local agent" in tool["description"]
    assert tool["inputSchema"]["required"] == ["task"]
    assert tool["_meta"]["anthropic/maxResultSizeChars"] == 500_000

    called = bridge._response(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "unsloth_agent", "arguments": {"task": " inspect this "}},
        },
        run_agent = lambda task: f"completed: {task}",
    )
    assert called["result"] == {
        "content": [{"type": "text", "text": "completed: inspect this"}],
        "isError": False,
    }


def test_main_advertises_the_routing_rule_only_with_auto_route(monkeypatch):
    captured = {}
    monkeypatch.setattr(bridge, "serve", lambda **kwargs: captured.update(kwargs))
    monkeypatch.delenv("UNSLOTH_CLAUDE_SUBAGENT_AUTO_ROUTE", raising = False)
    bridge.main()
    assert captured.get("tool_description") is None
    assert captured.get("instructions") is None

    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_AUTO_ROUTE", "1")
    bridge.main()
    initialized = bridge._response(
        {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}},
        instructions = captured.get("instructions"),
    )
    assert "unsloth_agent tool" in initialized["result"]["instructions"]
    assert "NotebookRead and Agent calls are blocked" in initialized["result"]["instructions"]
    listed = bridge._response(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        tool_description = captured.get("tool_description"),
        run_read_only_agent = lambda task: task,
        read_only_tool_name = captured["read_only_tool_name"],
    )
    tools = {tool["name"]: tool["description"] for tool in listed["result"]["tools"]}
    assert "calls are blocked" in tools["unsloth_agent"]
    assert "codebase search" in tools["unsloth_agent"]
    assert tools["unsloth_plan_agent"] == bridge._SUBAGENT_PLAN_DESCRIPTION


def _failing_agent(message):
    def run(*args, **kwargs):
        raise RuntimeError(message)

    return run


def test_failed_local_run_unblocks_the_parent_until_the_next_success(tmp_path):
    marker = tmp_path / "local-agent-failed"
    run = bridge._with_fallback(_failing_agent("Connection refused"), str(marker))
    with pytest.raises(RuntimeError) as failure:
        run("task", threading.Event())
    assert "Connection refused" in str(failure.value)
    assert "unblocked" in str(failure.value)
    assert marker.exists()
    succeed = bridge._with_fallback(lambda task, event: "LOCAL_OK", str(marker))
    assert succeed("task", threading.Event()) == "LOCAL_OK"
    assert not marker.exists()

    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(RuntimeError, match = "cancelled"):
        bridge._with_fallback(_failing_agent("cancelled"), str(marker))("task", cancelled)
    assert not marker.exists()


def _child_returning(monkeypatch, tmp_path, payload):
    _stub_env(monkeypatch, tmp_path)

    class Process:
        pid = 1234
        returncode = 0

        def communicate(
            self,
            input = None,
            timeout = None,
        ):
            return json.dumps(payload), ""

        def poll(self):
            return self.returncode

    monkeypatch.setattr(bridge.subprocess, "Popen", lambda *a, **k: Process())


def test_denied_shell_command_unblocks_the_parent(monkeypatch, tmp_path):
    marker = tmp_path / "local-agent-failed"
    _child_returning(
        monkeypatch,
        tmp_path,
        {
            "type": "result",
            "is_error": False,
            "result": "could not run pytest",
            "permission_denials": [
                {"tool_name": "Bash", "tool_use_id": "t1", "tool_input": {"command": "pytest"}},
                {"tool_name": "Bash", "tool_use_id": "t2", "tool_input": {"command": "pytest"}},
            ],
        },
    )
    run = bridge._with_fallback(bridge.run_local_agent, str(marker))
    text = run("run the tests", threading.Event())
    assert marker.exists()
    assert text.startswith("could not run pytest")
    assert text.count("- Bash: pytest") == 1
    assert "unblocked" in text

    _child_returning(monkeypatch, tmp_path, {"is_error": False, "result": "tests passed"})
    assert run("run the tests", threading.Event()) == "tests passed"
    assert not marker.exists()


def test_denied_read_outside_the_project_unblocks_the_parent(monkeypatch, tmp_path):
    marker = tmp_path / "local-agent-failed"
    _child_returning(
        monkeypatch,
        tmp_path,
        {
            "is_error": False,
            "result": "could not read it",
            "permission_denials": [
                {"tool_name": "Read", "tool_input": {"file_path": "/etc/hostname"}},
                {"tool_name": "Grep", "tool_input": {"pattern": "root", "path": "/etc"}},
            ],
        },
    )
    text = bridge._with_fallback(bridge.run_local_agent, str(marker))("read", threading.Event())
    assert marker.exists()
    assert "- Read: /etc/hostname" in text
    assert "- Grep: root" in text
    assert "unblocked" in text


def test_denied_non_shell_tool_is_reported_without_unblocking(monkeypatch, tmp_path):
    marker = tmp_path / "local-agent-failed"
    marker.touch()
    _child_returning(
        monkeypatch,
        tmp_path,
        {
            "is_error": False,
            "result": "could not edit",
            "permission_denials": [
                {"tool_name": "Edit", "tool_use_id": "t1", "tool_input": {"file_path": "/etc/x"}},
                "garbage",
            ],
        },
    )
    text = bridge._with_fallback(bridge.run_local_agent, str(marker))("edit", threading.Event())
    assert not marker.exists()
    assert "- Edit: /etc/x" in text
    assert "unblocked" not in text


def test_denials_are_reported_without_auto_route(monkeypatch, tmp_path):
    _child_returning(
        monkeypatch,
        tmp_path,
        {
            "is_error": False,
            "result": "could not run it",
            "permission_denials": [{"tool_name": "PowerShell", "tool_input": {"command": "make"}}],
        },
    )
    text = bridge.run_local_agent("run make")
    assert "- PowerShell: make" in text
    assert "unblocked" not in text
    for denials in (None, "Bash", [{"tool_input": {"command": "pytest"}}]):
        output = json.dumps({"is_error": False, "result": "OK", "permission_denials": denials})
        assert bridge._result_text(output) == "OK"


def test_main_wraps_both_tools_only_with_auto_route(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(bridge, "serve", lambda **kwargs: captured.update(kwargs))
    monkeypatch.delenv(bridge._CLAUDE_SUBAGENT_FALLBACK_ENV, raising = False)
    bridge.main()
    assert captured["run_agent"] is bridge.run_local_agent
    monkeypatch.setenv(bridge._CLAUDE_SUBAGENT_FALLBACK_ENV, str(tmp_path / "local-agent-failed"))
    monkeypatch.setattr(bridge, "run_local_agent", _failing_agent("down"))
    bridge.main()
    for name in ("run_agent", "run_read_only_agent"):
        with pytest.raises(RuntimeError, match = "unblocked"):
            captured[name]("task", threading.Event())


def test_protocol_exposes_read_only_agent_for_claude_plan_mode():
    listed = bridge._response(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        run_read_only_agent = lambda task: task,
        read_only_tool_name = "unsloth_plan_agent",
    )
    tools = {tool["name"]: tool for tool in listed["result"]["tools"]}
    assert tools["unsloth_agent"]["annotations"]["readOnlyHint"] is False
    assert tools["unsloth_plan_agent"]["annotations"] == {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    }

    called = bridge._response(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "unsloth_plan_agent",
                "arguments": {"task": " inspect this "},
            },
        },
        run_agent = lambda task: f"write: {task}",
        run_read_only_agent = lambda task: f"plan: {task}",
        read_only_tool_name = "unsloth_plan_agent",
    )
    assert called["result"] == {
        "content": [{"type": "text", "text": "plan: inspect this"}],
        "isError": False,
    }


@pytest.mark.parametrize("failed", [False, True])
def test_worker_reports_observed_tool_results(failed):
    events = [
        {
            "type": "assistant",
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "id": "a",
                        "name": "Read",
                        "input": {"file_path": "notes.txt"},
                    }
                ]
            },
        },
        {
            "type": "user",
            "message": {
                "content": [{"type": "tool_result", "tool_use_id": "a", "is_error": failed}]
            },
        },
        {"type": "result", "result": "Read notes", "usage": {"input_tokens": 42}},
    ]
    response = bridge._response(
        {
            "id": 1,
            "method": "tools/call",
            "params": {"name": "unsloth_agent", "arguments": {"task": "inspect"}},
        },
        run_agent = lambda _: bridge._result_text("\n".join(map(json.dumps, events))),
    )["result"]
    assert response["isError"] == failed
    evidence = response["structuredContent"]
    if failed:
        assert evidence["status"] == "failed"
    else:
        assert evidence["reads"] == ["notes.txt"]
        assert evidence["usage"] == {"input_tokens": 42}


def _call_worker(run_agent):
    return bridge._response(
        {
            "id": 1,
            "method": "tools/call",
            "params": {"name": "unsloth_agent", "arguments": {"task": "list"}},
        },
        run_agent = run_agent,
    )["result"]


@pytest.mark.parametrize("denials", [[], [{"tool_name": "Bash", "tool_input": {"command": "ls"}}]])
def test_long_answers_reach_the_parent_whole(denials):
    answer = "\n".join(f"{i:03d}. stored in bin {i}" for i in range(1, 1001))
    stdout = json.dumps({"type": "result", "result": answer, "permission_denials": denials})
    result = _call_worker(lambda _: bridge._result_text(stdout))
    assert result["structuredContent"]["answer"] == result["content"][0]["text"]
    assert result["structuredContent"]["answer"].startswith(answer)
    assert ("Run them yourself." in result["structuredContent"]["answer"]) == bool(denials)


def test_an_answer_past_the_limit_says_it_was_truncated():
    stdout = json.dumps({"type": "result", "result": "x" * 200_000})
    answer = _call_worker(lambda _: bridge._result_text(stdout))["structuredContent"]["answer"]
    assert len(answer) == bridge._MAX_RESULT_CHARACTERS
    assert answer.endswith("[Local agent output truncated]")


def test_a_full_answer_fits_the_size_claude_code_is_told():
    stdout = json.dumps({"type": "result", "result": '"a"\n\t' * 40_000})
    evidence = _call_worker(lambda _: bridge._result_text(stdout))["structuredContent"]
    tools = bridge._response({"id": 1, "method": "tools/list"})["result"]["tools"]
    assert len(json.dumps(evidence)) <= tools[0]["_meta"]["anthropic/maxResultSizeChars"]


@pytest.mark.parametrize("failed", [False, True])
def test_the_parent_is_told_its_tools_are_unblocked(tmp_path, failed):
    denied = {
        "type": "result",
        "result": "could not run it",
        "permission_denials": [{"tool_name": "Bash", "tool_input": {"command": "pytest"}}],
    }
    agent = (
        _failing_agent("e" * 5000)
        if failed
        else lambda task, event: bridge._result_text(json.dumps(denied))
    )
    run = bridge._with_fallback(agent, str(tmp_path / "local-agent-failed"))
    evidence = _call_worker(lambda task: run(task, threading.Event()))["structuredContent"]
    assert "unblocked" in evidence["error" if failed else "answer"]


def test_protocol_returns_tool_errors_to_parent():
    response = bridge._response(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "unsloth_agent", "arguments": {"task": "test"}},
        },
        run_agent = lambda task: (_ for _ in ()).throw(RuntimeError("local failure")),
    )
    assert response["result"]["isError"] is True
    assert response["result"]["content"][0]["text"] == "local failure"


def test_stdio_server_ignores_notifications_and_answers_requests():
    requests = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 4, "method": "ping"}),
        ]
    )
    output = io.StringIO()
    bridge.serve(io.StringIO(requests), output)
    assert json.loads(output.getvalue()) == {"jsonrpc": "2.0", "id": 4, "result": {}}


def test_stdio_cancellation_reaches_the_running_local_agent():
    requests = "\n".join(
        [
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": "call-1",
                    "method": "tools/call",
                    "params": {"name": "unsloth_agent", "arguments": {"task": "wait"}},
                }
            ),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "method": "notifications/cancelled",
                    "params": {"requestId": "call-1", "reason": "user cancelled"},
                }
            ),
        ]
    )
    output = io.StringIO()
    cancelled = []

    def run_agent(task, cancel_event):
        assert task == "wait"
        assert cancel_event.wait(timeout = 1)
        cancelled.append(task)
        raise RuntimeError("The local Claude agent was cancelled.")

    bridge.serve(io.StringIO(requests), output, run_agent = run_agent)
    assert cancelled == ["wait"]
    assert output.getvalue() == ""


def test_stdio_sigint_stops_the_running_local_agent(monkeypatch):
    request = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": "call-1",
            "method": "tools/call",
            "params": {"name": "unsloth_agent", "arguments": {"task": "wait"}},
        }
    )
    handlers = {}
    started = bridge.threading.Event()
    cancelled = []

    def set_handler(signum, handler):
        previous = handlers.get(signum, bridge.signal.SIG_DFL)
        handlers[signum] = handler
        return previous

    monkeypatch.setattr(bridge.signal, "signal", set_handler)

    class InterruptingInput:
        def __init__(self):
            self.sent = False

        def __iter__(self):
            return self

        def __next__(self):
            if not self.sent:
                self.sent = True
                return request + "\n"
            assert started.wait(timeout = 1)
            handlers[bridge.signal.SIGINT](bridge.signal.SIGINT, None)
            raise AssertionError("SIGINT handler must unwind the stdin loop")

    def run_agent(task, cancel_event):
        assert task == "wait"
        started.set()
        assert cancel_event.wait(timeout = 1)
        # Real Claude Code sends SIGINT twice.
        handlers[bridge.signal.SIGINT](bridge.signal.SIGINT, None)
        cancelled.append(task)
        raise RuntimeError("The local Claude agent was cancelled.")

    output = io.StringIO()
    bridge.serve(InterruptingInput(), output, run_agent = run_agent)
    assert cancelled == ["wait"]
    assert output.getvalue() == ""


@pytest.mark.parametrize(
    ("bypass", "permission"),
    [("0", "default"), ("1", "bypassPermissions")],
)
def test_local_child_uses_unsloth_without_overwriting_parent_auth(
    monkeypatch, tmp_path, bypass, permission
):
    captured = {}
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_BASE_URL", "http://127.0.0.1:8888")
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_API_KEY", "sk-unsloth-test")
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_MODEL", "unsloth/model-GGUF:Q4_K_M")
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_CONTEXT_WINDOW", "32768")
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_BYPASS_PERMISSIONS", bypass)
    settings_path = tmp_path / "settings-private.json"
    monkeypatch.setenv(bridge._CLAUDE_SUBAGENT_SETTINGS_ENV, str(settings_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "cloud-key")
    monkeypatch.setenv("GH_TOKEN", "parent-only")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "cloud-oauth")
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    monkeypatch.setattr(bridge.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(
        bridge,
        "_claude_flags",
        lambda model, settings = None: ["--settings", settings],
    )

    class Process:
        pid = 1234
        returncode = 0

        def communicate(
            self,
            input = None,
            timeout = None,
        ):
            captured.update(timeout = timeout, input = input)
            return json.dumps({"is_error": False, "result": "LOCAL_OK"}), ""

        def poll(self):
            return self.returncode

    def popen(command, **kwargs):
        captured["command"] = command
        captured.update(kwargs)
        return Process()

    monkeypatch.setattr(bridge.subprocess, "Popen", popen)
    assert bridge.run_local_agent("reply exactly LOCAL_OK") == "LOCAL_OK"
    command = captured["command"]
    assert command[:3] == ["/usr/local/bin/claude", "--model", "unsloth/model-GGUF:Q4_K_M"]
    assert command[command.index("--settings") + 1] == str(settings_path)
    assert command[command.index("--permission-mode") + 1] == permission
    assert "--no-session-persistence" in command
    tools = command[command.index("--tools") + 1].split(",")
    assert ("Edit" in tools) == (permission != "default")
    assert any(a.startswith("--allowedTools") for a in command) == (permission == "default")
    assert (bridge._SUBAGENT_READ_ONLY_NOTE in captured["input"]) == (permission == "default")
    assert "GH_TOKEN" not in captured["env"]
    assert captured["cwd"] == str(tmp_path)
    assert captured["stdin"] is bridge.subprocess.PIPE
    assert captured["stdout"] is bridge.subprocess.PIPE
    assert captured["stderr"] is bridge.subprocess.PIPE
    if os.name == "nt":
        assert captured["creationflags"] == bridge.subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        assert captured["start_new_session"] is True
    child_env = captured["env"]
    assert child_env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8888"
    assert child_env["ANTHROPIC_AUTH_TOKEN"] == "sk-unsloth-test"
    assert child_env["ANTHROPIC_MODEL"] == "unsloth/model-GGUF:Q4_K_M"
    assert child_env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "32768"
    assert child_env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == ""
    assert child_env["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] == "90"
    assert child_env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "8192"
    assert "ANTHROPIC_API_KEY" not in child_env
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in child_env


def test_local_child_sheds_inherited_provider_routing(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_BASE_URL", "http://127.0.0.1:8888")
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_API_KEY", "sk-unsloth-test")
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_MODEL", "unsloth/model-GGUF:Q4_K_M")
    monkeypatch.setenv("ANTHROPIC_UNIX_SOCKET", "/tmp/remote-claude.sock")
    monkeypatch.setenv("CLAUDE_CODE_USE_FOUNDRY", "1")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://gateway.azure-api.net/anthropic")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "corp-foundry")
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
    monkeypatch.setenv("CLAUDE_CODE_USE_ANTHROPIC_AWS", "1")
    monkeypatch.setenv("CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD", "1")
    monkeypatch.setenv("CLAUDE_CODE_USE_MANTLE", "1")
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    monkeypatch.setattr(bridge.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(bridge, "_claude_flags", lambda model, settings = None: ["--settings", "{}"])

    class Process:
        pid = 1234
        returncode = 0

        def communicate(
            self,
            input = None,
            timeout = None,
        ):
            return json.dumps({"is_error": False, "result": "LOCAL_OK"}), ""

        def poll(self):
            return self.returncode

    def popen(command, **kwargs):
        captured.update(kwargs)
        return Process()

    monkeypatch.setattr(bridge.subprocess, "Popen", popen)
    assert bridge.run_local_agent("reply exactly LOCAL_OK") == "LOCAL_OK"
    child_env = captured["env"]
    assert child_env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8888"
    for name in (
        "ANTHROPIC_UNIX_SOCKET",
        "CLAUDE_CODE_USE_FOUNDRY",
        "ANTHROPIC_FOUNDRY_BASE_URL",
        "ANTHROPIC_FOUNDRY_RESOURCE",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_ANTHROPIC_AWS",
        "CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD",
        "CLAUDE_CODE_USE_MANTLE",
    ):
        assert child_env.get(name, "") == "", name


@pytest.mark.parametrize("bypass", ["0", "1"])
def test_an_editing_child_is_told_not_to_work_around_a_refusal(monkeypatch, tmp_path, bypass):
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_SANDBOX", "workspace-write")
    _stub_env(monkeypatch, tmp_path)
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_BYPASS_PERMISSIONS", bypass)
    sent = []

    def worker(executable, command, env, unset, prompt, *rest):
        sent.append(prompt)
        return SimpleNamespace(returncode = 0), json.dumps({"result": "OK"}), ""

    monkeypatch.setattr(bridge, "_run_worker", worker)
    bridge.run_local_agent("run the tests")
    note = "" if bypass == "1" else f"\n\n{bridge._SUBAGENT_REFUSED_NOTE}"
    assert sent == [f"Task: run the tests{note}"]


def test_read_only_local_child_only_gets_read_tools(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_BASE_URL", "http://127.0.0.1:8888")
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_API_KEY", "sk-unsloth-test")
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_MODEL", "unsloth/model-GGUF:Q4_K_M")
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_BYPASS_PERMISSIONS", "1")
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    monkeypatch.setattr(bridge.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(bridge, "_claude_flags", lambda model, settings = None: [])

    class Process:
        pid = 1234
        returncode = 0

        def communicate(
            self,
            input = None,
            timeout = None,
        ):
            return json.dumps({"is_error": False, "result": "PLAN_OK"}), ""

        def poll(self):
            return self.returncode

    def popen(command, **kwargs):
        captured["command"] = command
        return Process()

    monkeypatch.setattr(bridge.subprocess, "Popen", popen)
    assert bridge.run_local_agent("plan this", read_only = True) == "PLAN_OK"
    command = captured["command"]
    # Plan mode asks for a plan file, which these tools cannot write.
    assert command[command.index("--permission-mode") + 1] == "default"
    assert command[command.index("--tools") + 1] == "Read,Grep,Glob"
    assert "--allowedTools=Read,Grep,Glob" in command
    prompt = command[command.index("--append-system-prompt") + 1]
    assert "read-only local coding subagent" in prompt


def test_local_child_process_is_stopped_on_cancellation(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_BASE_URL", "http://127.0.0.1:8888")
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_API_KEY", "sk-unsloth-test")
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_MODEL", "unsloth/model-GGUF:Q4_K_M")
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    monkeypatch.setattr(bridge.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(bridge, "_claude_flags", lambda model, settings = None: [])
    cancel_event = bridge.threading.Event()
    stopped = []

    class Process:
        pid = 1234
        returncode = None

        def communicate(
            self,
            input = None,
            timeout = None,
        ):
            cancel_event.set()
            raise bridge.subprocess.TimeoutExpired("claude", timeout)

        def poll(self):
            return self.returncode

    process = Process()
    monkeypatch.setattr(bridge.subprocess, "Popen", lambda *args, **kwargs: process)

    def stop(child):
        stopped.append(child)
        child.returncode = -15

    monkeypatch.setattr(bridge, "_stop_child", stop)
    with pytest.raises(RuntimeError, match = "cancelled"):
        bridge.run_local_agent("wait", cancel_event)
    assert stopped == [process]


def test_windows_cancellation_stops_the_child_process_tree(monkeypatch):
    monkeypatch.setattr(bridge.os, "name", "nt")
    captured = {}

    class Process:
        pid = 4321
        returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout = None):
            captured["wait_timeout"] = timeout
            self.returncode = 1

        def terminate(self):
            raise AssertionError("taskkill should handle the process tree")

    def run(command, **kwargs):
        captured["command"] = command
        captured.update(kwargs)
        return bridge.subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(bridge.subprocess, "run", run)
    bridge._stop_child(Process())

    assert captured["command"] == ["taskkill", "/PID", "4321", "/T", "/F"]
    assert captured["capture_output"] is True
    assert captured["check"] is False
    assert captured["wait_timeout"] == bridge._CANCEL_GRACE_SECONDS


def test_windows_failed_taskkill_still_terminates_the_child(monkeypatch):
    monkeypatch.setattr(bridge.os, "name", "nt")
    captured = {}

    class Process:
        pid = 4321
        returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout = None):
            self.returncode = 1

        def terminate(self):
            captured["terminated"] = True
            self.returncode = 1

    monkeypatch.setattr(
        bridge.subprocess,
        "run",
        lambda command, **kwargs: bridge.subprocess.CompletedProcess(command, 1),
    )
    bridge._stop_child(Process())

    assert captured.get("terminated") is True


@pytest.mark.skipif(os.name == "nt", reason = "POSIX process groups")
def test_stop_child_kills_survivors_after_leader_exit(monkeypatch, tmp_path):
    monkeypatch.setattr(bridge, "_CANCEL_GRACE_SECONDS", 0.2)
    marker = tmp_path / "grandchild-survived"
    grandchild = (
        "import pathlib, sys, time; time.sleep(1.0); "
        "pathlib.Path(sys.argv[1]).write_text('alive')"
    )
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import subprocess, sys; "
            "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]])",
            grandchild,
            str(marker),
        ],
        start_new_session = True,
    )
    process.wait()

    bridge._stop_child(process)

    time.sleep(1.2)
    assert not marker.exists()


def test_failed_child_reports_why_it_stopped_not_its_warnings(monkeypatch, tmp_path):
    _stub_env(monkeypatch, tmp_path)
    reason = "Autocompact is thrashing: the context refilled to the limit within 3 turns."

    class Process:
        pid = 1234
        returncode = 1

        def communicate(
            self,
            input = None,
            timeout = None,
        ):
            payload = {
                "is_error": True,
                "terminal_reason": "rapid_refill_breaker",
                "result": reason,
            }
            warning = '[claude-code:unrecognized_model] {"model":"unsloth/model-GGUF:Q4_K_M"}\n'
            return json.dumps(payload), warning

        def poll(self):
            return self.returncode

    monkeypatch.setattr(bridge.subprocess, "Popen", lambda *a, **k: Process())
    with pytest.raises(RuntimeError) as failure:
        bridge.run_local_agent("hello")
    assert str(failure.value) == reason


def test_result_parser_accepts_diagnostics_before_json():
    output = "connector warning\n" + json.dumps({"is_error": False, "result": "OK"})
    assert bridge._result_text(output) == "OK"


def test_child_is_stopped_when_it_produces_nothing_before_the_deadline(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_TIMEOUT", "0.3")
    _stub_env(monkeypatch, tmp_path)
    stopped = []

    class _Hanging:
        returncode = None

        def communicate(
            self,
            input = None,
            timeout = None,
        ):
            raise subprocess.TimeoutExpired("claude", timeout)

        def poll(self):
            return None

    monkeypatch.setattr(bridge, "_stop_child", lambda proc: stopped.append(proc))
    monkeypatch.setattr(bridge.subprocess, "Popen", lambda *a, **k: _Hanging())

    with pytest.raises(RuntimeError, match = "produced nothing"):
        bridge.run_local_agent("hello")
    assert stopped, "a timed-out child must be killed, not left running"


def test_timeout_can_be_disabled(monkeypatch):
    monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_TIMEOUT", "0")
    assert bridge._timeout_seconds() == 0.0
    for bad in ("", "   ", "abc"):
        monkeypatch.setenv("UNSLOTH_CLAUDE_SUBAGENT_TIMEOUT", bad)
        assert bridge._timeout_seconds() == bridge._DEFAULT_TIMEOUT_SECONDS
    monkeypatch.delenv("UNSLOTH_CLAUDE_SUBAGENT_TIMEOUT")
    assert bridge._timeout_seconds() == bridge._DEFAULT_TIMEOUT_SECONDS


def test_local_child_is_spawned_through_the_shim_resolver(monkeypatch, tmp_path):
    # Pins the wiring (#9167); the parser itself is covered in test_start.py.
    _stub_env(monkeypatch, tmp_path)
    monkeypatch.setattr(bridge.shutil, "which", lambda _: r"C:\\nodejs\\claude.cmd")
    captured = {}

    def resolver(
        executable,
        arguments,
        environment = None,
    ):
        captured["resolver"] = (executable, arguments, environment)
        return ["C:\\nodejs\\node.exe", "cli.js", *arguments]

    class Process:
        pid = 1234
        returncode = 0

        def communicate(
            self,
            input = None,
            timeout = None,
        ):
            captured["input"] = input
            return json.dumps({"is_error": False, "result": "LOCAL_OK"}), ""

        def poll(self):
            return self.returncode

    def popen(command, **kwargs):
        captured["command"] = command
        return Process()

    monkeypatch.setattr(bridge, "_resolved_launch_command", resolver)
    monkeypatch.setattr(bridge.subprocess, "Popen", popen)
    assert bridge.run_local_agent("multi\nline\ntask") == "LOCAL_OK"

    executable, arguments, environment = captured["resolver"]
    assert executable == r"C:\\nodejs\\claude.cmd"
    assert arguments[0] == "--model"
    assert not any("multi\nline\ntask" in argument for argument in arguments)
    assert environment is not None
    assert captured["command"][0] == "C:\\nodejs\\node.exe"
    assert captured["input"] == f"Task: multi\nline\ntask\n\n{bridge._SUBAGENT_READ_ONLY_NOTE}"


def test_task_reaches_the_child_over_stdin_not_argv(monkeypatch, tmp_path):
    _stub_env(monkeypatch, tmp_path)
    task = 'summarize the README" & echo INJECTED-BY-TASK & "'
    captured = {"inputs": []}

    class Process:
        pid = 1234
        returncode = 0

        def communicate(
            self,
            input = None,
            timeout = None,
        ):
            captured["inputs"].append(input)
            return json.dumps({"is_error": False, "result": "LOCAL_OK"}), ""

        def poll(self):
            return self.returncode

    def popen(command, **kwargs):
        captured["command"] = command
        captured["stdin"] = kwargs.get("stdin")
        return Process()

    monkeypatch.setattr(bridge.subprocess, "Popen", popen)
    assert bridge.run_local_agent(task) == "LOCAL_OK"
    assert not any(task in part for part in captured["command"])
    assert captured["stdin"] is subprocess.PIPE
    assert captured["inputs"] == [f"Task: {task}\n\n{bridge._SUBAGENT_READ_ONLY_NOTE}"]


@pytest.mark.skipif(os.name != "nt", reason = "cmd.exe shim parsing is Windows-only")
def test_task_cannot_break_out_of_a_non_npm_cmd_shim(monkeypatch, tmp_path):
    # pnpm-style shim: not npm's template, so the resolver leaves it to cmd.exe.
    shim = tmp_path / "claude.cmd"
    shim.write_bytes(
        b'@SETLOCAL\r\n@IF NOT DEFINED NODE_PATH (\r\n  @SET "NODE_PATH=x"\r\n)\r\n'
        b'@echo {"is_error": false, "result": "SHIM_OK"}\r\n@findstr "^"\r\n'
    )
    _stub_env(monkeypatch, tmp_path)
    monkeypatch.setattr(bridge.shutil, "which", lambda _: str(shim))
    seen = {}

    class RecordingPopen(subprocess.Popen):
        def communicate(self, *args, **kwargs):
            stdout, stderr = super().communicate(*args, **kwargs)
            seen["stdout"] = stdout
            return stdout, stderr

    monkeypatch.setattr(bridge.subprocess, "Popen", RecordingPopen)
    task = 'summarize the README" & echo INJECTED-BY-TASK & "'
    try:
        bridge.run_local_agent(task)
    except RuntimeError:
        pass  # On a broken-out command line the trailing `"` fails; the stdout check below is the test.
    lines = [line.strip() for line in seen["stdout"].splitlines()]
    assert "INJECTED-BY-TASK" not in lines
    assert f"Task: {task}" in lines
