# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Small stdio MCP bridge from cloud Claude Code to a local Claude Code child."""

from __future__ import annotations

import json
import os
import signal
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from unsloth_cli.commands.start import (
    _CLAUDE_ENV_UNSET,
    _CLAUDE_ROUTE_GATE_MATCHER,
    _CLAUDE_SUBAGENT_AUTO_ROUTE_ENV,
    _CLAUDE_SUBAGENT_FALLBACK_ENV,
    _CLAUDE_SUBAGENT_SETTINGS_ENV,
    _SUBAGENT_AUTO_ROUTE_DESCRIPTION,
    _SUBAGENT_AUTO_ROUTE_INSTRUCTIONS,
    _SUBAGENT_DESCRIPTION,
    _SUBAGENT_INSTRUCTIONS,
    _SUBAGENT_PLAN_DESCRIPTION,
    _SUBAGENT_PLAN_INSTRUCTIONS,
    _SUBAGENT_READ_ONLY_NOTE,
    _SUBAGENT_REFUSED_NOTE,
    _agent_config_path,
    _claude_flags,
    _claude_local_env,
    _merge_wslenv,
    _prefer_windows_cmd_sibling,
    _resolved_launch_command,
    _wsl_shim_env,
)

_MAX_RESULT_CHARACTERS = 100_000
# Claude Code measures the JSON, where escapes lengthen a full answer, and swaps anything longer for a file path. 500,000 is its ceiling.
_MAX_CLAUDE_JSON_CHARACTERS = 500_000
_CANCEL_POLL_SECONDS = 0.1
_CANCEL_GRACE_SECONDS = 2.0
# A server that accepts and never answers would block the child and the parent forever; 0 restores the unbounded wait.
_DEFAULT_TIMEOUT_SECONDS = 1800.0


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing {name}.")
    return value


def _timeout_seconds(agent: str = "Claude") -> float:
    raw = os.environ.get(f"UNSLOTH_{agent.upper()}_SUBAGENT_TIMEOUT")
    if raw is None or not raw.strip():
        return _DEFAULT_TIMEOUT_SECONDS
    try:
        parsed = float(raw.strip())
    except ValueError:
        return _DEFAULT_TIMEOUT_SECONDS
    return parsed if parsed > 0 else 0.0


def _bounded(text: str) -> str:
    if len(text) <= _MAX_RESULT_CHARACTERS:
        return text
    suffix = "\n\n[Local agent output truncated]"
    return text[: _MAX_RESULT_CHARACTERS - len(suffix)] + suffix


def _result_payload(stdout: str) -> dict:
    lines = [line for line in stdout.splitlines() if line.strip()]
    for candidate in [stdout.strip(), *reversed(lines)]:
        try:
            payload = json.loads(candidate)
        except ValueError:
            continue
        if not isinstance(payload, dict):
            continue
        result = payload.get("result")
        if payload.get("is_error") or (isinstance(result, str) and result.strip()):
            return payload
    return {}


class _WorkerResult(str):
    unblock_parent = False

    def __new__(
        cls,
        text,
        *,
        usage = None,
        **evidence,
    ):
        value = super().__new__(cls, text)
        # Claude Code and Codex show structuredContent instead of the text, so it needs the whole answer.
        value.evidence = {"status": "completed", **evidence, "answer": _bounded(text)}
        if isinstance(usage, dict):
            value.evidence["usage"] = {
                k: usage[k]
                for k in (
                    "input_tokens",
                    "output_tokens",
                    "cached_input_tokens",
                    "cache_read_input_tokens",
                )
                if isinstance(usage.get(k), int)
            }
        return value


_WORKER_ENV = frozenset(
    "PATH HOME USER LOGNAME SHELL LANG LC_ALL LC_CTYPE TEMP TMP TMPDIR TERM TZ USERPROFILE "
    "APPDATA LOCALAPPDATA PROGRAMFILES SYSTEMROOT COMSPEC PATHEXT WINDIR WSL_DISTRO_NAME "
    "SSL_CERT_FILE SSL_CERT_DIR NODE_EXTRA_CA_CERTS NO_PROXY XDG_CONFIG_HOME XDG_CACHE_HOME "
    "XDG_DATA_HOME CLAUDE_CONFIG_DIR CUDA_VISIBLE_DEVICES".split()
)


def _denials(payload: dict) -> list[tuple[str, str]]:
    denials = payload.get("permission_denials")
    if not isinstance(denials, list):
        return []
    found = []
    for denial in denials:
        if not isinstance(denial, dict) or not isinstance(denial.get("tool_name"), str):
            continue
        tool_input = denial.get("tool_input")
        tool_input = tool_input if isinstance(tool_input, dict) else {}
        detail = next(
            (
                tool_input[key]
                for key in ("command", "file_path", "pattern", "path")
                if isinstance(tool_input.get(key), str)
            ),
            "",
        )
        found.append((denial["tool_name"], detail[:500]))
    return list(dict.fromkeys(found))


def _tool_evidence(stdout: str) -> dict:
    calls, failed, reads, writes = {}, set(), [], []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or event.get("type") not in ("assistant", "user"):
            continue
        for block in event["message"]["content"]:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                calls[block["id"]] = block
            elif block.get("type") == "tool_result":
                tool_id = block.get("tool_use_id")
                if block.get("is_error"):
                    failed.add(tool_id)
                    continue
                call = calls.get(tool_id, {})
                path = call.get("input", {}).get("file_path")
                if path:
                    (reads if call["name"] == "Read" else writes).append(path[:500])
    return {
        "calls": len(calls),
        "failed_calls": len(failed),
        "reads": reads[:8],
        "writes": writes[:8],
    }


def _result_text(stdout: str) -> str:
    payload = _result_payload(stdout)
    result = payload.get("result")
    if payload.get("is_error") or str(payload.get("subtype", "")).startswith("error"):
        raise RuntimeError(_bounded(str(result or "The local Claude agent failed.")))
    if isinstance(result, str) and result.strip():
        text = _bounded(result.strip())
        denied = _denials(payload)
        evidence = _tool_evidence(stdout)
        evidence.update(usage = payload.get("usage"), turns = payload.get("num_turns"))
        if not denied:
            if evidence["failed_calls"] and evidence["failed_calls"] == evidence["calls"]:
                raise RuntimeError(
                    "All local tool calls failed. The worker's answer is unverified."
                )
            return _WorkerResult(text, **evidence)
        listed = "\n".join(
            f"- {tool}: {detail}" if detail else f"- {tool}" for tool, detail in denied[:8]
        )
        note = (
            "\n\nThe local agent was not allowed to run these tool calls, so they did "
            f"not happen:\n{listed}\nRun them yourself."
        )
        text = _WorkerResult(
            text[: _MAX_RESULT_CHARACTERS - len(note)] + note,
            status = "denied",
            denied = denied[:8],
            **evidence,
        )
        # Only tools the --auto-route gate blocks in the parent; it can run a denied Edit or Write itself.
        gated = _CLAUDE_ROUTE_GATE_MATCHER.split("|")
        text.unblock_parent = any(tool in gated for tool, _ in denied)
        return text
    raise RuntimeError("The local Claude agent returned no readable result.")


def _stop_child(process: subprocess.Popen) -> None:
    """Stop the Claude child and any tool processes it started."""
    if process.poll() is not None:
        if os.name != "nt":
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except OSError:
                return
            time.sleep(_CANCEL_GRACE_SECONDS)
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                pass
        return
    if os.name == "nt":
        try:
            completed = subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output = True,
                timeout = 15,
                check = False,
            )
        except Exception:
            completed = None
        # A failed taskkill must not leave the child running through the grace wait.
        if (completed is None or completed.returncode != 0) and process.poll() is None:
            process.terminate()
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except OSError:
            process.terminate()
    try:
        process.wait(timeout = _CANCEL_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            process.kill()
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                process.kill()
        process.wait()
    else:
        if os.name != "nt":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                pass


def _run_worker(executable, command, env, unset, prompt, cancel_event, cwd):
    agent = command[0].title()
    bridged, names = _wsl_shim_env(command, env, unset)
    child = {k: v for k, v in os.environ.items() if k.upper() in _WORKER_ENV}
    if names:
        child.update(dict.fromkeys(unset, ""))
        child.update(PWD = cwd, WSLENV = _merge_wslenv("", names))
    child.update(bridged)
    flags = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == "nt"
        else {"start_new_session": True}
    )
    # Keep the task off argv, including when Windows launches through cmd.exe.
    process = subprocess.Popen(
        _resolved_launch_command(executable, command[1:], child),
        cwd = cwd,
        env = child,
        stdin = subprocess.PIPE,
        stdout = subprocess.PIPE,
        stderr = subprocess.PIPE,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        **flags,
    )
    timeout = _timeout_seconds(agent)
    start = time.monotonic()
    try:
        while True:
            try:
                return process, *process.communicate(input = prompt, timeout = _CANCEL_POLL_SECONDS)
            except subprocess.TimeoutExpired:
                prompt = None
                if cancel_event.is_set():
                    raise RuntimeError(f"The local {agent} agent was cancelled.")
                if timeout and time.monotonic() - start >= timeout:
                    raise RuntimeError(
                        f"The local {agent} agent produced nothing after {timeout:g}s."
                    )
    except BaseException:
        _stop_child(process)
        raise


def run_local_agent(
    task: str,
    cancel_event: threading.Event | None = None,
    read_only: bool = False,
) -> str:
    base = _required_env("UNSLOTH_CLAUDE_SUBAGENT_BASE_URL")
    key = _required_env("UNSLOTH_CLAUDE_SUBAGENT_API_KEY")
    model = _required_env("UNSLOTH_CLAUDE_SUBAGENT_MODEL")
    window = int(os.environ.get("UNSLOTH_CLAUDE_SUBAGENT_CONTEXT_WINDOW", "0") or 0)
    entry = {"id": model, "context_length": window}
    local_env = _claude_local_env(base, key, entry)
    settings = os.environ.get(_CLAUDE_SUBAGENT_SETTINGS_ENV)
    settings = _agent_config_path(Path(settings), ["claude"]) if settings else None

    executable = _prefer_windows_cmd_sibling(shutil.which("claude"))
    if executable is None:
        raise RuntimeError("`claude` is not installed or is not on PATH.")
    cancel_event = cancel_event or threading.Event()
    if cancel_event.is_set():
        raise RuntimeError("The local Claude agent was cancelled.")
    bypass = os.environ.get("UNSLOTH_CLAUDE_SUBAGENT_BYPASS_PERMISSIONS") == "1"
    read_only = read_only or (
        not bypass and os.environ.get("UNSLOTH_CLAUDE_SUBAGENT_SANDBOX") != "workspace-write"
    )
    tools = "Read,Grep,Glob" if read_only else "Bash,Read,Edit,Write,Grep,Glob,NotebookEdit"
    allowed = os.environ.get("UNSLOTH_CLAUDE_SUBAGENT_TOOLS", "default").split(",")
    if "default" not in allowed:
        tools = ",".join(t for t in tools.split(",") if t in allowed)
    note = _SUBAGENT_READ_ONLY_NOTE if read_only else "" if bypass else _SUBAGENT_REFUSED_NOTE
    command = [
        "claude",
        "--model",
        model,
        *_claude_flags(model, settings),
        "--permission-mode",
        # Not plan: it asks for a plan file these tools cannot write, and small models retry it for minutes.
        "default" if read_only else "bypassPermissions" if bypass else "acceptEdits",
        "--print",
        "--verbose",
        "--output-format",
        "stream-json",
        "--no-session-persistence",
        "--strict-mcp-config",
        "--tools",
        tools,
        # As in plan mode, reads outside the project need no approval; the user's deny rules still win.
        *([f"--allowedTools={tools}"] if read_only and tools else []),
        "--append-system-prompt",
        _SUBAGENT_PLAN_INSTRUCTIONS if read_only else _SUBAGENT_INSTRUCTIONS,
    ]
    process, stdout, stderr = _run_worker(
        executable,
        command,
        local_env,
        _CLAUDE_ENV_UNSET,
        f"Task: {task}\n\n{note}" if note else f"Task: {task}",
        cancel_event,
        os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd(),
    )
    if process.returncode != 0:
        # stderr can hold only claude's own warnings; the result says why the run stopped.
        reason = _result_payload(stdout).get("result")
        detail = str(reason or "").strip() or stderr.strip()
        raise RuntimeError(
            _bounded(detail) or f"Local Claude exited with code {process.returncode}."
        )
    return _result_text(stdout)


def _response(
    request: dict,
    run_agent: Callable[[str], str] = run_local_agent,
    tool_name: str = "unsloth_agent",
    tool_description: str | None = None,
    run_read_only_agent: Callable[[str], str] | None = None,
    read_only_tool_name: str | None = None,
    instructions: str | None = None,
    read_only: bool = False,
) -> dict | None:
    request_id = request.get("id")
    method = request.get("method")
    if request_id is None:
        return None
    if method == "initialize":
        protocol = (request.get("params") or {}).get("protocolVersion") or "2025-06-18"
        result = {
            "protocolVersion": protocol,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "unsloth-local-agent", "version": "1.0.0"},
        }
        if instructions:
            result["instructions"] = instructions
    elif method == "ping":
        result = {}
    elif method == "tools/list":

        def tool_definition(name: str, description: str, read_only: bool) -> dict:
            return {
                "name": name,
                "title": "Unsloth local plan agent" if read_only else "Unsloth local agent",
                "description": description,
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "task": {
                            "type": "string",
                            "description": "The complete task for the local Unsloth agent.",
                        }
                    },
                    "required": ["task"],
                    "additionalProperties": False,
                },
                "annotations": {
                    "readOnlyHint": read_only,
                    "destructiveHint": not read_only,
                    "idempotentHint": read_only,
                    "openWorldHint": True,
                },
                "_meta": {"anthropic/maxResultSizeChars": _MAX_CLAUDE_JSON_CHARACTERS},
            }

        description = tool_description or _SUBAGENT_DESCRIPTION
        if read_only:
            description = "Read-only. Do not request edits. " + description
        tools = [tool_definition(tool_name, description, read_only)]
        if read_only_tool_name and run_read_only_agent:
            tools.append(tool_definition(read_only_tool_name, _SUBAGENT_PLAN_DESCRIPTION, True))
        result = {"tools": tools}
    elif method == "tools/call":
        params = request.get("params") or {}
        arguments = params.get("arguments") or {}
        requested_tool = params.get("name")
        selected_agent = (
            run_agent
            if requested_tool == tool_name
            else (
                run_read_only_agent
                if requested_tool == read_only_tool_name and run_read_only_agent
                else None
            )
        )
        task = arguments.get("task") if selected_agent else None
        if not isinstance(task, str) or not task.strip():
            result = {
                "content": [{"type": "text", "text": "A non-empty task is required."}],
                "isError": True,
            }
        else:
            try:
                text = selected_agent(task.strip())
                result = {"content": [{"type": "text", "text": text}], "isError": False}
                if isinstance(text, _WorkerResult):
                    result["structuredContent"] = text.evidence
                    result["isError"] = text.evidence["status"] != "completed"
            except Exception as exc:
                failed = getattr(exc, "evidence", getattr(exc.__cause__, "evidence", {}))
                result = {
                    "content": [{"type": "text", "text": _bounded(str(exc))}],
                    "structuredContent": {
                        **failed,
                        "status": "failed",
                        "error": _bounded(str(exc)),
                    },
                    "isError": True,
                }
    else:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def serve(
    stdin: Any = sys.stdin,
    stdout: Any = sys.stdout,
    run_agent: Callable[[str, threading.Event], str] = run_local_agent,
    tool_name: str = "unsloth_agent",
    tool_description: str | None = None,
    run_read_only_agent: Callable[[str, threading.Event], str] | None = None,
    read_only_tool_name: str | None = None,
    instructions: str | None = None,
    read_only: bool = False,
) -> None:
    active: dict[object, threading.Event] = {}
    workers: set[threading.Thread] = set()
    state_lock = threading.RLock()
    output_lock = threading.Lock()
    shutdown_started = threading.Event()

    def cancel_active() -> None:
        with state_lock:
            pending = list(active.values())
        for cancel_event in pending:
            cancel_event.set()

    def handle_shutdown(_signum: int, _frame: Any) -> None:
        # Only the first SIGINT unwinds stdin; later ones must not interrupt process-tree cleanup.
        first_signal = not shutdown_started.is_set()
        shutdown_started.set()
        cancel_active()
        if first_signal:
            raise KeyboardInterrupt

    previous_handlers: dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.signal(signum, handle_shutdown)

    def send(response: dict | None) -> None:
        if response is None:
            return
        with output_lock:
            stdout.write(json.dumps(response, separators = (",", ":")) + "\n")
            stdout.flush()

    def call_tool(request: dict, request_id: object, cancel_event: threading.Event) -> None:
        try:
            response = _response(
                request,
                run_agent = lambda task: run_agent(task, cancel_event),
                tool_name = tool_name,
                tool_description = tool_description,
                run_read_only_agent = (
                    (lambda task: run_read_only_agent(task, cancel_event))
                    if run_read_only_agent
                    else None
                ),
                read_only_tool_name = read_only_tool_name,
                instructions = instructions,
            )
            if not cancel_event.is_set():
                send(response)
        finally:
            with state_lock:
                workers.discard(threading.current_thread())
                if active.get(request_id) is cancel_event:
                    active.pop(request_id, None)

    try:
        for line in stdin:
            try:
                request = json.loads(line)
                if not isinstance(request, dict):
                    response = None
                elif request.get("method") == "notifications/cancelled":
                    request_id = (request.get("params") or {}).get("requestId")
                    with state_lock:
                        cancel_event = active.get(request_id)
                    if cancel_event is not None:
                        cancel_event.set()
                    response = None
                elif request.get("method") == "tools/call" and request.get("id") is not None:
                    request_id = request["id"]
                    cancel_event = threading.Event()
                    with state_lock:
                        active[request_id] = cancel_event
                    worker = threading.Thread(
                        target = call_tool,
                        args = (request, request_id, cancel_event),
                        name = f"unsloth-agent-{request_id}",
                    )
                    with state_lock:
                        workers.add(worker)
                    worker.start()
                    response = None
                else:
                    response = _response(
                        request,
                        read_only = read_only,
                        tool_name = tool_name,
                        tool_description = tool_description,
                        run_read_only_agent = (
                            (lambda task: run_read_only_agent(task, threading.Event()))
                            if run_read_only_agent
                            else None
                        ),
                        read_only_tool_name = read_only_tool_name,
                        instructions = instructions,
                    )
            except Exception as exc:
                response = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32603, "message": str(exc)},
                }
            send(response)
    except KeyboardInterrupt:
        pass
    finally:
        cancel_active()
        with state_lock:
            pending = list(workers)
        for worker in pending:
            if worker.ident is not None:
                worker.join()
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


def _with_fallback(run_agent: Callable[..., str], marker: str) -> Callable[..., str]:
    def run(task: str, cancel_event: threading.Event) -> str:
        try:
            text = run_agent(task, cancel_event)
        except Exception as exc:
            if cancel_event.is_set():
                raise
            Path(marker).touch()
            raise RuntimeError(
                f"{exc}\n\nThe local agent failed, so your own Read, Grep, Glob, Bash, "
                "PowerShell, Monitor, NotebookRead and Agent tools are unblocked until the "
                "next successful unsloth_agent call. "
                "Do this step yourself."
            ) from exc
        if getattr(text, "unblock_parent", False):
            Path(marker).touch()
            return _WorkerResult(
                f"{text}\n\nYour own Read, Grep, Glob, Bash, PowerShell, Monitor, NotebookRead "
                "and Agent tools are unblocked until the next successful unsloth_agent call.",
                **text.evidence,
            )
        Path(marker).unlink(missing_ok = True)
        return text

    return run


def main() -> None:
    auto_route = os.environ.get(_CLAUDE_SUBAGENT_AUTO_ROUTE_ENV) == "1"
    marker = os.environ.get(_CLAUDE_SUBAGENT_FALLBACK_ENV)
    run_agent = run_local_agent
    run_read_only_agent = lambda task, cancel_event: run_local_agent(
        task, cancel_event, read_only = True
    )
    if marker:
        # With --auto-route the parent's own tools are blocked, so a failed local run would otherwise lose the task.
        run_agent = _with_fallback(run_agent, marker)
        run_read_only_agent = _with_fallback(run_read_only_agent, marker)
    serve(
        read_only = os.environ.get("UNSLOTH_CLAUDE_SUBAGENT_SANDBOX") == "read-only",
        run_agent = run_agent,
        tool_description = _SUBAGENT_AUTO_ROUTE_DESCRIPTION if auto_route else None,
        run_read_only_agent = run_read_only_agent,
        read_only_tool_name = "unsloth_plan_agent",
        instructions = _SUBAGENT_AUTO_ROUTE_INSTRUCTIONS if auto_route else None,
    )


if __name__ == "__main__":
    main()
