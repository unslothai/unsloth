# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Small stdio MCP bridge from cloud Codex to an explicit local Codex child."""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
from pathlib import Path

from unsloth_cli.claude_subagent_mcp import (
    _MAX_RESULT_CHARACTERS,
    _WorkerResult,
    _bounded,
    _run_worker,
    serve,
)
from unsloth_cli.commands.start import (
    _CODEX_AUTO_ROUTE_TOOL_DESCRIPTION,
    _CODEX_ENV_KEY,
    _CODEX_ENV_UNSET,
    _CODEX_PROFILE,
    _CODEX_SUBAGENT_CONFIG_ENV,
    _CODEX_SUBAGENT_MCP_TOOL,
    _CODEX_SUBAGENT_TOOL_DESCRIPTION,
    _CODEX_SUBAGENT_ROUTING_INSTRUCTIONS,
    _SUBAGENT_INSTRUCTIONS,
    _prefer_windows_cmd_sibling,
)

_SERVER_INSTRUCTIONS = _CODEX_SUBAGENT_ROUTING_INSTRUCTIONS


def _config() -> dict:
    path = os.environ.get(_CODEX_SUBAGENT_CONFIG_ENV, "").strip()
    if not path:
        raise RuntimeError(f"Missing {_CODEX_SUBAGENT_CONFIG_ENV}.")
    try:
        config = json.loads(Path(path).read_text(encoding = "utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError("Could not read the local Codex agent configuration.") from exc
    if not isinstance(config, dict):
        raise RuntimeError("The local Codex agent configuration must be an object.")
    for name in ("api_key", "codex_home"):
        if not isinstance(config.get(name), str) or not config[name].strip():
            raise RuntimeError(f"The local Codex agent configuration is missing {name}.")
    return config


def _events(stdout: str):
    messages = []
    errors = []
    commands = []
    writes = []
    usage = None
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "turn.completed":
            usage = event.get("usage")
        if event.get("type") in ("error", "turn.failed"):
            detail = event.get("message") or event.get("error")
            if isinstance(detail, dict):
                detail = detail.get("message") or json.dumps(detail)
            errors.append(str(detail or "The local Codex turn failed."))
        item = event.get("item")
        if event.get("type") != "item.completed" or not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "agent_message" and isinstance(item.get("text"), str) and item["text"].strip():
            messages.append(item["text"].strip())
        elif kind == "command_execution":
            commands.append(item)
        elif kind == "file_change":
            if item.get("status") == "completed":
                writes.extend(c["path"][:500] for c in item["changes"])
            else:
                errors.append("Local file change failed.")
    return messages, errors, commands, writes, usage


def _result_text(stdout: str, show_last_command: bool = False) -> str:
    messages, errors, commands, writes, usage = _events(stdout)
    if errors:
        raise RuntimeError(_bounded(errors[-1]))
    if not messages:
        raise RuntimeError("The local Codex agent returned no readable result.")
    text = _bounded(messages[-1])
    evidence = {"commands": len(commands), "writes": writes[:8], "usage": usage}
    if commands:
        last = commands[-1]
        output = str(last.get("aggregated_output") or "")[-2000:]
        command = str(last.get("command"))[:500]
        evidence.update(command = command, exit_code = last.get("exit_code"), output = output)
        report = (
            f"Last command it ran: {command}\n"
            f"Exit code: {last.get('exit_code')}\nOutput:\n{output}"
        )
        if last.get("status") == "failed" or last.get("exit_code") not in (None, 0):
            error = RuntimeError(report)
            error.evidence = _WorkerResult(text, **evidence).evidence
            raise error
        if show_last_command:
            text = f"{text[:_MAX_RESULT_CHARACTERS - len(report) - 2]}\n\n{report}"
    return _WorkerResult(text, **evidence)


def run_local_agent(
    task: str,
    cancel_event: threading.Event | None = None,
    show_last_command: bool = False,
) -> str:
    config = _config()
    executable = _prefer_windows_cmd_sibling(shutil.which("codex"))
    if executable is None:
        raise RuntimeError("`codex` is not installed or is not on PATH.")
    cancel_event = cancel_event or threading.Event()
    if cancel_event.is_set():
        raise RuntimeError("The local Codex agent was cancelled.")

    permissions = (
        ["--dangerously-bypass-approvals-and-sandbox"]
        if config.get("bypass_permissions") is True
        else ["--sandbox", config.get("sandbox", "read-only"), "--ask-for-approval", "never"]
    )
    command = [
        "codex",
        "--oss",
        "--profile",
        _CODEX_PROFILE,
        # Codex otherwise waits forever for a refused connection, so a stopped server hung the parent's call.
        "-c",
        "features.unbounded_connection_retries=false",
        *permissions,
        "-c",
        "agents.enabled=false",
        "-c",
        "features.multi_agent_v2.enabled=false",
        "exec",
        "--ephemeral",
        "--json",
        "--skip-git-repo-check",
        "-",
    ]
    prompt: str | None = f"{_SUBAGENT_INSTRUCTIONS}\n\nTask: {task}"
    local_env = {
        _CODEX_ENV_KEY: config["api_key"],
        "CODEX_HOME": config["codex_home"],
        "CODEX_SQLITE_HOME": config["codex_home"],
    }
    process, stdout, stderr = _run_worker(
        executable, command, local_env, _CODEX_ENV_UNSET, prompt, cancel_event, os.getcwd()
    )
    if process.returncode != 0:
        # stderr is codex's own banner; the last error event says why the run stopped.
        errors = _events(stdout)[1]
        detail = (errors[-1] if errors else "") or stderr.strip()
        raise RuntimeError(
            _bounded(detail) or f"Local Codex exited with code {process.returncode}."
        )
    return _result_text(stdout, show_last_command)


def main() -> None:
    if len(sys.argv) > 1:
        os.environ[_CODEX_SUBAGENT_CONFIG_ENV] = sys.argv[1]
    try:
        config = _config()
    except RuntimeError:
        config = {}
    auto_route = config.get("auto_route") is True
    run_agent = run_local_agent
    if auto_route:

        def run_agent(task: str, cancel_event: threading.Event) -> str:
            try:
                return run_local_agent(task, cancel_event, show_last_command = True)
            except Exception as exc:
                if cancel_event.is_set():
                    raise
                # The parent's shell is off with --auto-route, so it must not pretend the step ran.
                raise RuntimeError(
                    f"{exc}\n\nThe local agent failed and your own shell is disabled in this "
                    "session, so this step was not done. Tell the user so plainly."
                ) from exc

    serve(
        read_only = config.get("sandbox") == "read-only",
        run_agent = run_agent,
        tool_name = _CODEX_SUBAGENT_MCP_TOOL,
        tool_description = (
            _CODEX_AUTO_ROUTE_TOOL_DESCRIPTION if auto_route else _CODEX_SUBAGENT_TOOL_DESCRIPTION
        ),
        instructions = _SERVER_INSTRUCTIONS,
    )


if __name__ == "__main__":
    main()
