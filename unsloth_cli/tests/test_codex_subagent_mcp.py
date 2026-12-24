# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import io
import json
import os
import subprocess
import threading

import pytest

import unsloth_cli.codex_subagent_mcp as bridge
import unsloth_cli.claude_subagent_mcp as worker


def _write_config(tmp_path, *, bypass_permissions = False):
    path = tmp_path / "subagent.json"
    path.write_text(
        json.dumps(
            {
                "api_key": "sk-unsloth-test",
                "codex_home": str(tmp_path / "child"),
                "bypass_permissions": bypass_permissions,
            }
        )
    )
    return path


@pytest.mark.parametrize("auto_route", [None, True])
def test_main_describes_the_tool_for_auto_route(tmp_path, monkeypatch, auto_route):
    path = _write_config(tmp_path)
    if auto_route:
        path.write_text(json.dumps({**json.loads(path.read_text()), "auto_route": True}))
    captured = {}
    monkeypatch.setattr(bridge, "serve", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(bridge.sys, "argv", ["bridge", str(path)])
    monkeypatch.delenv(bridge._CODEX_SUBAGENT_CONFIG_ENV, raising = False)
    bridge.main()
    expected = (
        bridge._CODEX_AUTO_ROUTE_TOOL_DESCRIPTION
        if auto_route
        else bridge._CODEX_SUBAGENT_TOOL_DESCRIPTION
    )
    assert captured["tool_description"] == expected


@pytest.mark.parametrize("auto_route", [None, True])
def test_auto_route_failure_says_the_step_was_not_done(tmp_path, monkeypatch, auto_route):
    path = _write_config(tmp_path)
    if auto_route:
        path.write_text(json.dumps({**json.loads(path.read_text()), "auto_route": True}))
    captured = {}
    monkeypatch.setattr(bridge, "serve", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(bridge.sys, "argv", ["bridge", str(path)])

    def fail(
        task,
        cancel_event = None,
        **kwargs,
    ):
        raise RuntimeError("Connection refused")

    monkeypatch.setattr(bridge, "run_local_agent", fail)
    bridge.main()
    with pytest.raises(RuntimeError) as failure:
        captured["run_agent"]("task", threading.Event())
    assert "Connection refused" in str(failure.value)
    assert ("was not done" in str(failure.value)) is bool(auto_route)


def test_protocol_uses_codex_specific_tool_name():
    requests = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 0, "method": "initialize"}),
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": bridge._CODEX_SUBAGENT_MCP_TOOL,
                        "arguments": {"task": " inspect this "},
                    },
                }
            ),
        ]
    )
    output = io.StringIO()
    bridge.serve(
        io.StringIO(requests),
        output,
        run_agent = lambda task, cancel_event: f"completed: {task}",
        tool_name = bridge._CODEX_SUBAGENT_MCP_TOOL,
        tool_description = bridge._CODEX_SUBAGENT_TOOL_DESCRIPTION,
        instructions = bridge._SERVER_INSTRUCTIONS,
    )
    responses = {
        response["id"]: response for response in map(json.loads, output.getvalue().splitlines())
    }
    assert responses[0]["result"]["instructions"] == bridge._SERVER_INSTRUCTIONS
    assert len(bridge._SERVER_INSTRUCTIONS) <= 512
    assert responses[1]["result"]["tools"][0]["name"] == "spawn_local_agent"
    assert (
        "Use this tool instead of the built-in spawn_agent tool"
        in responses[1]["result"]["tools"][0]["description"]
    )
    assert responses[1]["result"]["tools"][0]["annotations"]["destructiveHint"] is True
    assert responses[2]["result"] == {
        "content": [{"type": "text", "text": "completed: inspect this"}],
        "isError": False,
    }


@pytest.mark.parametrize("bypass_permissions", [False, True])
@pytest.mark.parametrize("wsl_bridge", [False, True])
def test_local_child_uses_explicit_unsloth_profile(
    monkeypatch, tmp_path, bypass_permissions, wsl_bridge
):
    config = _write_config(tmp_path, bypass_permissions = bypass_permissions)
    monkeypatch.setenv(bridge._CODEX_SUBAGENT_CONFIG_ENV, str(config))
    credential_names = (*bridge._CODEX_ENV_UNSET, "ANTHROPIC_API_KEY", "GH_TOKEN", "CUSTOM_SECRET")
    for name in credential_names:
        monkeypatch.setenv(name, "cloud-key")
    monkeypatch.setenv("CODEX_SQLITE_HOME", str(tmp_path / "parent-sqlite"))
    if wsl_bridge:
        monkeypatch.setattr(
            worker,
            "_wsl_shim_env",
            lambda command, env, unset: (
                env,
                (
                    bridge._CODEX_ENV_KEY,
                    "CODEX_HOME/p",
                    "CODEX_SQLITE_HOME/p",
                    *unset,
                    "PWD/p",
                ),
            ),
        )
    monkeypatch.setattr(bridge.shutil, "which", lambda _: "/usr/local/bin/codex")
    captured = {}

    class Process:
        pid = 1234
        returncode = 0

        def communicate(
            self,
            input = None,
            timeout = None,
        ):
            captured["timeout"] = timeout
            captured["input"] = input
            return (
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {"type": "agent_message", "text": "LOCAL_OK"},
                    }
                ),
                "",
            )

        def poll(self):
            return self.returncode

    def popen(command, **kwargs):
        captured["command"] = command
        captured.update(kwargs)
        return Process()

    monkeypatch.setattr(subprocess, "Popen", popen)
    assert bridge.run_local_agent("reply exactly LOCAL_OK") == "LOCAL_OK"
    command = captured["command"]
    assert command[:4] == ["/usr/local/bin/codex", "--oss", "--profile", "unsloth_api"]
    # A refused connection to the local server must fail the run, not wait for the network forever.
    assert command[4:6] == ["-c", "features.unbounded_connection_retries=false"]
    if bypass_permissions:
        assert "--dangerously-bypass-approvals-and-sandbox" in command
    else:
        assert command[6:10] == ["--sandbox", "read-only", "--ask-for-approval", "never"]
    assert command[command.index("exec") + 1 : command.index("exec") + 4] == [
        "--ephemeral",
        "--json",
        "--skip-git-repo-check",
    ]
    assert command[-1] == "-"
    assert captured["input"].endswith("Task: reply exactly LOCAL_OK")
    assert captured["cwd"] == os.getcwd()
    assert captured["stdin"] is subprocess.PIPE
    assert captured["stdout"] is subprocess.PIPE
    assert captured["stderr"] is subprocess.PIPE
    if os.name == "nt":
        assert captured["creationflags"] == subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        assert captured["start_new_session"] is True
    assert captured["env"]["CODEX_HOME"] == str(tmp_path / "child")
    assert captured["env"]["CODEX_SQLITE_HOME"] == str(tmp_path / "child")
    assert captured["env"][bridge._CODEX_ENV_KEY] == "sk-unsloth-test"
    if wsl_bridge:
        assert all(not captured["env"].get(name) for name in credential_names)
        wslenv = captured["env"]["WSLENV"].split(":")
        assert all(
            name in {entry.split("/", 1)[0] for entry in wslenv} for name in bridge._CODEX_ENV_UNSET
        )
        assert "CODEX_SQLITE_HOME/p" in wslenv
        assert "PWD/p" in wslenv
    else:
        assert all(name not in captured["env"] for name in credential_names)


def test_local_child_returns_last_agent_message():
    output = "\n".join(
        [
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": "intermediate"},
                }
            ),
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": "final"},
                }
            ),
        ]
    )
    assert bridge._result_text(output) == "final"


def test_failed_worker_action_survives_long_success_claim():
    items = [
        {
            "type": "command_execution",
            "command": "pytest",
            "exit_code": 1,
            "aggregated_output": "failed",
        },
        {"type": "agent_message", "text": "Tests passed!" * 10000},
    ]
    output = "\n".join(json.dumps({"type": "item.completed", "item": item}) for item in items)
    with pytest.raises(RuntimeError, match = "pytest") as error:
        bridge._result_text(output)
    assert "Exit code: 1" in str(error.value)
    assert len(str(error.value)) < 5000


def _completed_turn(*items):
    events = [{"type": "item.completed", "item": item} for item in items]
    events.append({"type": "item.completed", "item": {"type": "agent_message", "text": "Done"}})
    events.append({"type": "turn.completed", "usage": {"input_tokens": 21}})
    return "\n".join(map(json.dumps, events))


@pytest.mark.parametrize(
    "command", ["rg absent README.md", "/bin/bash -lc 'rg -n absent README.md'"]
)
def test_no_search_matches_is_a_result(command):
    output = _completed_turn(
        dict(type = "command_execution", command = command, status = "failed", exit_code = 1)
    )
    result = bridge._result_text(output, show_last_command = True)
    assert "Exit code: 1" in result
    assert result.evidence["status"] == "completed"


@pytest.mark.parametrize(
    "command,code", [("rg absent README.md", 2), ("/bin/bash -lc 'rg absent README.md; pytest'", 1)]
)
def test_search_errors_and_compound_commands_still_fail(command, code):
    output = _completed_turn(
        dict(type = "command_execution", command = command, status = "failed", exit_code = code)
    )
    with pytest.raises(RuntimeError, match = "Exit code"):
        bridge._result_text(output)


def test_retried_patch_only_resolves_the_retried_path():
    def patch(status, *paths):
        changes = [{"path": path, "kind": "update"} for path in paths]
        return dict(type = "file_change", changes = changes, status = status)

    failed = patch("failed", "a", "b")
    retry = patch("completed", "a")
    with pytest.raises(RuntimeError, match = "file change failed") as error:
        bridge._result_text(_completed_turn(failed, retry))
    assert error.value.evidence["writes"] == ["a"]
    assert error.value.evidence["failed_writes"] == ["b"]
    result = bridge._result_text(_completed_turn(failed, retry, patch("completed", "b")))
    assert result.evidence["writes"] == ["a", "b"]


def test_local_child_prioritizes_failed_turn_over_progress():
    output = "\n".join(
        [
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": "still working"},
                }
            ),
            json.dumps({"type": "turn.failed", "error": {"message": "local failure"}}),
        ]
    )
    with pytest.raises(RuntimeError, match = "local failure"):
        bridge._result_text(output)


@pytest.mark.parametrize("exit_code", [0, 1])
def test_auto_route_keeps_diagnosis_and_writes(monkeypatch, exit_code):
    monkeypatch.setattr(
        bridge, "_config", lambda: {"auto_route": True, "api_key": "test", "codex_home": "child"}
    )
    monkeypatch.setattr(bridge.sys, "argv", ["bridge"])
    monkeypatch.setattr(bridge.shutil, "which", lambda _: "/usr/local/bin/codex")
    captured = {}
    monkeypatch.setattr(bridge, "serve", lambda **kwargs: captured.update(kwargs))
    output = _completed_turn(
        dict(type = "file_change", status = "completed", changes = [{"path": "a"}]),
        dict(
            type = "command_execution",
            command = "pytest",
            exit_code = 1,
            aggregated_output = "AssertionError",
        ),
    ).replace("Done", "The fixture is stale")
    child = subprocess.CompletedProcess(["codex"], exit_code)
    monkeypatch.setattr(bridge, "_run_worker", lambda *args: (child, output, "disconnected"))
    bridge.main()
    request = {
        "id": 1,
        "method": "tools/call",
        "params": {"name": "unsloth_agent", "arguments": {"task": "edit"}},
    }
    result = worker._response(request, lambda task: captured["run_agent"](task, threading.Event()))[
        "result"
    ]
    text = result["content"][0]["text"]
    assert result["isError"] and "was not done" not in text
    assert ("disconnected" if exit_code else "AssertionError") in text
    assert "The fixture is stale" in result["structuredContent"]["answer"]
    assert result["structuredContent"]["writes"] == ["a"]


@pytest.mark.parametrize("exit_code", [0, 1])
def test_long_answers_reach_the_parent_whole(exit_code):
    answer = "\n".join(f"line {i}" for i in range(2000))
    command = dict(type = "command_execution", command = "pytest", exit_code = exit_code)
    events = [
        {"type": "item.completed", "item": command},
        {"type": "item.completed", "item": {"type": "agent_message", "text": answer}},
    ]
    stdout = "\n".join(map(json.dumps, events))
    request = {
        "id": 1,
        "method": "tools/call",
        "params": {"name": "unsloth_agent", "arguments": {"task": "list"}},
    }
    result = worker._response(request, lambda _: bridge._result_text(stdout))["result"]
    assert result["isError"] == bool(exit_code)
    assert result["structuredContent"]["answer"] == answer


def test_auto_route_result_shows_the_last_command_the_child_ran():
    events = [
        {
            "type": "item.completed",
            "item": {
                "type": "command_execution",
                "command": "sed -i 's/\\d{3}/555/' about.txt && cat about.txt",
                "aggregated_output": "Office phone: 555-0147\n",
                "exit_code": 0,
            },
        },
        {
            "type": "item.completed",
            "item": {"type": "agent_message", "text": "Updated to 555-0199."},
        },
    ]
    output = "\n".join(json.dumps(event) for event in events)
    assert bridge._result_text(output) == "Updated to 555-0199."
    shown = bridge._result_text(output, show_last_command = True)
    assert shown.startswith("Updated to 555-0199.")
    assert "Office phone: 555-0147" in shown
    assert "cat about.txt" in shown


def test_failed_child_reports_its_last_error_not_its_banner(monkeypatch, tmp_path):
    config = _write_config(tmp_path)
    monkeypatch.setenv(bridge._CODEX_SUBAGENT_CONFIG_ENV, str(config))
    monkeypatch.setattr(bridge.shutil, "which", lambda _: "/usr/local/bin/codex")
    reason = "stream disconnected before completion: error sending request"

    class Process:
        pid = 1234
        returncode = 1

        def communicate(
            self,
            input = None,
            timeout = None,
        ):
            events = [
                {"type": "turn.started"},
                {"type": "turn.failed", "error": {"message": reason}},
            ]
            return "\n".join(
                json.dumps(event) for event in events
            ), "Reading additional input from stdin...\n"

        def poll(self):
            return self.returncode

    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: Process())
    with pytest.raises(RuntimeError) as failure:
        bridge.run_local_agent("hello")
    assert str(failure.value) == reason


@pytest.mark.parametrize("cancel", [True, False])
def test_local_child_is_stopped_on_cancel_or_timeout(monkeypatch, tmp_path, cancel):
    config = _write_config(tmp_path)
    monkeypatch.setenv("UNSLOTH_CODEX_SUBAGENT_TIMEOUT", "0.01")
    monkeypatch.setenv(bridge._CODEX_SUBAGENT_CONFIG_ENV, str(config))
    monkeypatch.setattr(bridge.shutil, "which", lambda _: "/usr/local/bin/codex")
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
            if cancel:
                cancel_event.set()
            raise subprocess.TimeoutExpired("codex", timeout)

        def poll(self):
            return self.returncode

    process = Process()
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: process)

    def stop(child):
        stopped.append(child)
        child.returncode = -15

    monkeypatch.setattr(worker, "_stop_child", stop)
    with pytest.raises(RuntimeError, match = "cancelled" if cancel else "produced nothing"):
        bridge.run_local_agent("wait", cancel_event)
    assert stopped == [process]


def test_local_child_is_spawned_through_the_shim_resolver(monkeypatch, tmp_path):
    # Pins the wiring (#9167); the parser itself is covered in test_start.py.
    config = _write_config(tmp_path)
    monkeypatch.setenv(bridge._CODEX_SUBAGENT_CONFIG_ENV, str(config))
    monkeypatch.setattr(bridge.shutil, "which", lambda _: r"C:\\nodejs\\codex.cmd")
    captured = {}

    def resolver(
        executable,
        arguments,
        environment = None,
    ):
        captured["resolver"] = (executable, arguments, environment)
        return ["C:\\nodejs\\node.exe", "index.js", *arguments]

    class Process:
        pid = 1234
        returncode = 0

        def communicate(
            self,
            input = None,
            timeout = None,
        ):
            captured["input"] = input
            return (
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {"type": "agent_message", "text": "LOCAL_OK"},
                    }
                ),
                "",
            )

        def poll(self):
            return self.returncode

    def popen(command, **kwargs):
        captured["command"] = command
        return Process()

    monkeypatch.setattr(worker, "_resolved_launch_command", resolver)
    monkeypatch.setattr(subprocess, "Popen", popen)
    assert bridge.run_local_agent("multi\nline\ntask") == "LOCAL_OK"

    executable, arguments, environment = captured["resolver"]
    assert executable == r"C:\\nodejs\\codex.cmd"
    assert arguments[0] == "--oss"
    assert arguments[-1] == "-"
    assert environment is not None and bridge._CODEX_ENV_KEY in environment
    assert captured["command"][0] == "C:\\nodejs\\node.exe"
    assert captured["input"].endswith("Task: multi\nline\ntask")


def test_prompt_reaches_the_child_over_stdin_once_even_after_a_poll_timeout(monkeypatch, tmp_path):
    # A non-npm codex.cmd runs argv through cmd.exe, so the task must not be in it.
    config = _write_config(tmp_path)
    monkeypatch.setenv(bridge._CODEX_SUBAGENT_CONFIG_ENV, str(config))
    monkeypatch.setattr(bridge.shutil, "which", lambda _: "/usr/local/bin/codex")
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
            if len(captured["inputs"]) == 1:
                raise subprocess.TimeoutExpired("codex", timeout)
            event = {"type": "item.completed", "item": {"type": "agent_message", "text": "OK"}}
            return json.dumps(event), ""

        def poll(self):
            return self.returncode

    def popen(command, **kwargs):
        captured["command"] = command
        captured["stdin"] = kwargs.get("stdin")
        return Process()

    monkeypatch.setattr(subprocess, "Popen", popen)
    assert bridge.run_local_agent(task) == "OK"
    assert not any(task in part for part in captured["command"])
    assert captured["command"][-1] == "-"
    assert captured["stdin"] is subprocess.PIPE
    first, retry = captured["inputs"]
    assert first.endswith(f"Task: {task}") and first.startswith(bridge._SUBAGENT_INSTRUCTIONS)
    assert retry is None
