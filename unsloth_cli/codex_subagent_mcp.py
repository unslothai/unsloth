# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Small stdio MCP bridge from cloud Codex to an explicit local Codex child."""

from __future__ import annotations

import json
import os
import re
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
    failed_writes = {}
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
            paths = [change["path"] for change in item["changes"]]
            if item.get("status") == "completed":
                for path in paths:
                    failed_writes.pop(path, None)
                    writes.append(path[:500])
            elif paths:
                failed_writes.update(dict.fromkeys(paths))
            else:
                errors.append("Local file change failed.")
    if failed_writes and not errors:
        errors.append("Local file change failed.")
    return messages, errors, commands, writes, usage, failed_writes


def _no_search_matches(item):
    # Exit 1 is a normal negative result for a single search. Exclude shell expressions.
    if item.get("exit_code") != 1 or item.get("aggregated_output"):
        return False
    command = str(item.get("command"))
    wrapper = re.fullmatch(r"""(?:/(?:usr/)?bin/)?(?:ba|z)?sh -l?c (['"])(.+)\1""", command)
    if wrapper:
        command = wrapper[2]
    return bool(re.fullmatch(r"(?:rg|grep)(?: -[niFw]+)*(?: [\w./][\w./-]*)+", command))


def _result_text(
    stdout: str,
    show_last_command: bool = False,
    *,
    exit_error: str = "",
) -> str:
    messages, errors, commands, writes, usage, failed_writes = _events(stdout)
    if exit_error and not errors:
        errors.append(exit_error)
    text = _bounded(messages[-1]) if messages else ""
    evidence = {"commands": len(commands), "writes": writes[:8], "usage": usage}
    if failed_writes:
        evidence["failed_writes"] = [path[:500] for path in list(failed_writes)[:8]]
    if commands:
        last = commands[-1]
        output = str(last.get("aggregated_output") or "")[-2000:]
        command = str(last.get("command"))[:500]
        evidence.update(command = command, exit_code = last.get("exit_code"), output = output)
        report = (
            f"Last command it ran: {command}\n"
            f"Exit code: {last.get('exit_code')}\nOutput:\n{output}"
        )
        if not errors and (
            last.get("status") == "failed" or last.get("exit_code") not in (None, 0)
        ):
            if not _no_search_matches(last):
                errors.append(f"{report}\n\nWorker answer (unverified): {text[:2000]}")
        if show_last_command and not errors:
            text = f"{text[:_MAX_RESULT_CHARACTERS - len(report) - 2]}\n\n{report}"
    if errors or not messages:
        error = RuntimeError(
            _bounded(errors[-1]) if errors else "The local Codex agent returned no readable result."
        )
        error.evidence = _WorkerResult(text, **evidence).evidence
        raise error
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
    exit_error = ""
    if process.returncode != 0:
        exit_error = stderr.strip() or f"Local Codex exited with code {process.returncode}."
    return _result_text(stdout, show_last_command, exit_error = exit_error)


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
                if cancel_event.is_set() or getattr(exc, "evidence", None):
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
