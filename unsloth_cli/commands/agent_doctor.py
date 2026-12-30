# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
import urllib.error

import typer

from studio.backend.utils import coding_agents
from unsloth_cli.commands import start


_FIELDS = (
    "context_length",
    "native_context_length",
    "max_context_length",
    "parallel_slots",
    "context_sizing_reason",
    "requested_context_length",
    "vram_fit_context_length",
    "kv_cache_context_total",
    "kv_cache_unified",
    "effective_cache_type_kv",
    "resident_mib",
    "resident_on_gpu",
    "offloaded_layers",
    "offload_total_layers",
    "supports_tools",
    "supports_reasoning",
    "is_vision",
    "is_gguf",
    "engine",
    "gguf_variant",
)


def _status(base):
    key = os.getenv("UNSLOTH_API_KEY")
    if key:
        return key, start._model_status(base, key)
    for saved in start._cached_keys(start._key_cache_path(), base, "saved"):
        try:
            return saved, start._model_status(base, saved)
        except urllib.error.HTTPError as exc:
            if exc.code not in (401, 403):
                raise
    if start.is_loopback_url(base) and start.verify_studio_identity(base):
        token = start._studio_token()
        if token:
            return token, start._model_status(base, token)
    return None, {}


def _tool_check(base, key, model):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Call report once with the integer 7."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "report",
                    "parameters": {
                        "type": "object",
                        "properties": {"value": {"type": "integer"}},
                        "required": ["value"],
                    },
                },
            }
        ],
        "tool_choice": "required",
        "max_tokens": 256,
        "stream": False,
    }
    response = start._http_json("POST", f"{base}/v1/chat/completions", key, body, timeout = 120)
    try:
        (call,) = response["choices"][0]["message"]["tool_calls"]
        function = call["function"]
        return function["name"] == "report" and json.loads(function["arguments"]) == {"value": 7}
    except (ValueError, TypeError, IndexError, KeyError):
        return False


def _budget(agent, window):
    row = {}
    if agent in ("opencode", "pi", "openclaw", "vscode"):
        row["output_limit"] = start.opencode_output_limit(window)
    if agent in ("claude", "opencode", "vibe"):
        threshold = max(0, start._agent_compacts_at(agent, window))
        row["estimated_compaction_at"] = threshold
        prompt = {
            "claude": start._CLAUDE_PROMPT_TOKENS,
            "opencode": start._OPENCODE_PROMPT_TOKENS,
            "vibe": start._VIBE_PROMPT_TOKENS,
        }[agent]
        if threshold < prompt:
            row["warning"] = (
                f"Stock instructions and tools may need {prompt:,} tokens before compaction."
            )
            if agent == "claude" and threshold >= start._CLAUDE_LEAN_PROMPT_TOKENS:
                row["warning"] += " Try --lean."
    elif agent == "pi" and window >= 8192:
        row["compaction_reserve"] = start._pi_compaction_budget(window).get("reserveTokens", 16384)
    elif agent == "dsh" and window < start._DSH_MIN_CONTEXT or agent == "pi" and window < 8192:
        row["warning"] = "The client reserves 4,096 tokens and may truncate replies."
    elif agent == "vscode" and window < start._VSCODE_AGENT_MIN_CONTEXT:
        row["warning"] = "VS Code agent mode may need a larger context."
    return row


def inspect_agent(agent, as_json, check_tools):
    names = coding_agents.CODING_AGENTS
    if agent and agent not in names:
        raise typer.BadParameter(f"Choose from {', '.join(names)}")
    installed = coding_agents.detect_installed_coding_agents()
    agents = {name: {"installed": name in installed} for name in ([agent] if agent else names)}
    report = {"studio": "unreachable", "agents": agents}
    try:
        base = start.find_studio_server()
        if not base:
            report["error"] = "Start Studio or check UNSLOTH_STUDIO_URL."
        else:
            report["studio"] = "loopback" if start.is_loopback_url(base) else "remote"
            key, status = _status(base)
            if key and status.get("is_audio"):
                # Audio capability alone does not distinguish speech from multimodal chat.
                models = start._loaded_models_response(base, key).get("data", [])
                resident = start._loaded_chat_model(models)
                if not resident or not resident.get("id"):
                    status = {}
                elif resident["id"] != status.get("active_model"):
                    # A local model's status names its path or a reference, not the listed id.
                    # An older server answers with the speech model.
                    status = start._inference_status(base, key, resident["id"])
                    named = status.get("active_model") and not status.get("is_audio")
                    status = {**status, "active_model": resident["id"]} if named else {}
            model = status.get("active_model")
            if not key:
                report["error"] = "Set UNSLOTH_API_KEY for this Studio server."
            elif (
                not model
                or status.get("is_embedding")
                or status.get("is_diffusion")
                or model.startswith(start._CONNECTION_MODEL_PREFIX)
            ):
                report["error"] = "Load a local chat model in Studio."
            else:
                report["model"] = (
                    model.replace("\\", "/").rsplit("/", 1)[-1]
                    if status.get("is_local_model")
                    else model
                )
                report["runtime"] = {k: status[k] for k in _FIELDS if status.get(k) is not None}
                window = status.get("context_length")
                if window and window > 0:
                    for name, row in agents.items():
                        row.update(_budget(name, window))
                if check_tools:
                    passed = _tool_check(base, key, model)
                    report["tool_check"] = "passed" if passed else "failed"
                    if not passed:
                        report["error"] = "Expected one report call with value 7."
    except urllib.error.HTTPError as exc:
        report["error"] = f"Studio returned HTTP {exc.code}."
    except (OSError, ValueError):
        report["error"] = "Could not read Studio's response."
    if agent and agent not in installed:
        report.setdefault("error", f"{agent} was not detected on PATH.")
    if as_json:
        typer.echo(json.dumps(report))
    else:
        typer.echo(f"Studio {report['studio']}  {report.get('model', '')}")
        for field, value in report.get("runtime", {}).items():
            typer.echo(f"  {field.replace('_',' ')}  {value}")
        for name, row in agents.items():
            state = "on PATH" if row["installed"] else "not detected on PATH"
            typer.echo(f"{name}  {state}  {row.get('warning','')}")
        if check_tools and "tool_check" in report:
            typer.echo(f"Tool check {report['tool_check']}")
        if "error" in report:
            typer.echo(report["error"])
    if "error" in report:
        raise typer.Exit(1)
