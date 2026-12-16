# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Claw home, config and secrets: plain files under the Studio root, hidden from the tool sandbox.

The CLI imports this module too (setup and pairing run without a backend), so it must stay free of
heavy backend imports.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

CONFIG_FILE = "claw.json"
SECRETS_FILE = "secrets.json"
TOKEN_ENV = "UNSLOTH_CLAW_TELEGRAM_TOKEN"
API_BASE_ENV = "UNSLOTH_CLAW_TELEGRAM_API_BASE"
DEFAULT_API_BASE = "https://api.telegram.org"

DEFAULT_CONFIG: dict[str, Any] = {
    "version": 2,
    # The one switch: Studio runs an enabled claw at start. Start in the Claw window sets it,
    # Stop clears it; `unsloth claw` runs one for as long as its terminal stays open.
    "enabled": False,
    "timezone": "UTC",
    # "repo[:variant]" of a local model, or a connection reference; None uses what Studio has loaded.
    "model": None,
    # "sandbox" runs tools in Studio's OS sandbox; "full" runs them on the host.
    "access": "sandbox",
    "telegram": {
        "enabled": True,
        "api_base": DEFAULT_API_BASE,
        "owner_user_id": None,
        "owner_chat_id": None,
        "bot_username": "",
    },
    # Tool calls one chat reply may make before the model must answer (Studio Chat's default).
    "chat": {"max_tool_calls": 50},
    "jobs": {"max_parallel": 2, "default_timeout_s": 900},
    "heartbeat": {"enabled": False, "every_minutes": 30},
    # Job results, heartbeat findings and job alerts also go to Telegram (once paired).
    "notify": {"telegram": True},
    # Which tool calls ask the owner first ("risky", "all", "never"), what unattended runs do
    # when one would ("ask" or "deny"), and how long an answer is waited for.
    "approvals": {"mode": "risky", "jobs": "ask", "heartbeat": "deny", "timeout_minutes": 30},
    # Studio MCP server ids the claw may use in chat and in jobs; "trusted" ones never ask.
    "mcp": {"chat": [], "jobs": [], "trusted": []},
    # Studio's browser, through the open Claw window.
    "browser": {"chat": True, "jobs": False},
}


def claw_home() -> Path:
    """`<studio_root>/claw`, following UNSLOTH_STUDIO_HOME like every other Studio path."""
    from utils.paths.storage_roots import studio_root
    return studio_root() / "claw"


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _write_private(path: Path, data: str) -> None:
    """Atomic write (temp file, fsync, rename). mkstemp creates the file readable by its owner
    only (0600 on POSIX), and the rename keeps that; no chmod, which Windows Pythons lack."""
    path.parent.mkdir(parents = True, exist_ok = True)
    fd, tmp = tempfile.mkstemp(prefix = f".{path.name}.", dir = str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding = "utf-8") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def load_config(home: Optional[Path] = None, *, apply_env: bool = True) -> dict:
    """claw.json over the defaults; saved back with apply_env off, so no env endpoint is stored."""
    home = home or claw_home()
    path = home / CONFIG_FILE
    try:
        raw = json.loads(path.read_text(encoding = "utf-8"))
    except FileNotFoundError:
        raw = {}
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    config = _merge(DEFAULT_CONFIG, raw if isinstance(raw, dict) else {})
    override = (os.environ.get(API_BASE_ENV) or "").strip() if apply_env else ""
    if override:
        config["telegram"]["api_base"] = override
    config["telegram"]["api_base"] = str(config["telegram"]["api_base"] or DEFAULT_API_BASE).rstrip(
        "/"
    )
    return config


def save_config(config: dict, home: Optional[Path] = None) -> Path:
    home = home or claw_home()
    path = home / CONFIG_FILE
    _write_private(path, json.dumps(config, indent = 2, ensure_ascii = False) + "\n")
    return path


def load_token(home: Optional[Path] = None) -> Optional[str]:
    env = (os.environ.get(TOKEN_ENV) or "").strip()
    if env:
        return env
    home = home or claw_home()
    try:
        data = json.loads((home / SECRETS_FILE).read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return None
    token = data.get("telegram_bot_token") if isinstance(data, dict) else None
    return token.strip() if isinstance(token, str) and token.strip() else None


def save_token(token: str, home: Optional[Path] = None) -> Path:
    home = home or claw_home()
    path = home / SECRETS_FILE
    _write_private(path, json.dumps({"telegram_bot_token": token.strip()}) + "\n")
    return path


def remove_token(home: Optional[Path] = None) -> bool:
    path = (home or claw_home()) / SECRETS_FILE
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True


def token_from_env() -> bool:
    return bool((os.environ.get(TOKEN_ENV) or "").strip())


def is_paired(config: dict) -> bool:
    telegram = config.get("telegram") or {}
    return bool(telegram.get("owner_user_id")) and bool(telegram.get("owner_chat_id"))


def redact(text: str, token: Optional[str]) -> str:
    if not text:
        return text
    if token:
        text = text.replace(token, "<token>")
    return text
