# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import copy
import json
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Optional

CONFIG_FILE = "claw.json"
SECRETS_FILE = "secrets.json"
TOKEN_ENV = "UNSLOTH_CLAW_TELEGRAM_TOKEN"
API_BASE_ENV = "UNSLOTH_CLAW_TELEGRAM_API_BASE"
DEFAULT_API_BASE = "https://api.telegram.org"

DEFAULT_CONFIG: dict[str, Any] = {
    "version": 2,
    "enabled": False,
    "timezone": "UTC",
    "model": None,
    "reasoning_effort": None,
    "access": "sandbox",
    "telegram": {
        "enabled": True,
        "api_base": DEFAULT_API_BASE,
        "owner_user_id": None,
        "owner_chat_id": None,
        "bot_username": "",
    },
    "chat": {"max_tool_calls": 9999},
    "jobs": {"max_parallel": 2, "default_timeout_s": 3600},
    "heartbeat": {
        "enabled": False,
        "every_minutes": 30,
        "quiet_start": None,
        "quiet_end": None,
        "model": None,
    },
    "notify": {"telegram": True},
    "approvals": {"mode": "risky", "jobs": "ask", "heartbeat": "deny", "timeout_minutes": 30},
    "mcp": {"chat": [], "jobs": [], "trusted": []},
    "web": {"chat": True, "jobs": True},
    "images": {"model": None},
    "browser": {"chat": True, "jobs": False},
    "skills": {"enabled": True},
    "knowledge": {"base": None},
    "training": {"notify": True},
}


def claw_home() -> Path:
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


_update_lock = threading.Lock()


def update_config(change: Callable[[dict], Optional[dict]]) -> dict:
    """Read, change and save in one step, or two saves at once would lose one of them."""
    with _update_lock:
        config = load_config(apply_env = False)
        config = change(config) or config
        save_config(config)
    return config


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


def erase_home(home: Path) -> None:
    for name in (CONFIG_FILE, SECRETS_FILE):
        (home / name).unlink(missing_ok = True)
    for name in ("jobs", "sent"):
        shutil.rmtree(home / name, ignore_errors = True)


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
