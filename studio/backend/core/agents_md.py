# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""AGENTS.md instructions for Studio chats: Studio's own global file, then the project folder's, as Codex reads them."""

from __future__ import annotations

import logging
import os
import stat
import tempfile
import threading
from pathlib import Path
from typing import Any, Optional

from utils.account_context import is_owner_context
from utils.paths import ensure_dir, workspace_root

logger = logging.getLogger(__name__)

MAX_AGENTS_MD_BYTES = 32 * 1024
TRUNCATED_NOTE = "\n[AGENTS.md truncated at 32 KiB]"
_DISABLE_ENV = "UNSLOTH_STUDIO_AGENTS_MD"
_MAX_BYTES_ENV = "UNSLOTH_STUDIO_AGENTS_MD_MAX_BYTES"
MEMORY_ENABLED_KEY = "chat_memory_enabled"
# The editor loads the whole file, not the chat's 32 KiB cut: saving a prefix would drop the rest.
MAX_MEMORY_EDIT_BYTES = 1024 * 1024


def agents_md_enabled() -> bool:
    return os.environ.get(_DISABLE_ENV, "").strip().lower() not in ("0", "false", "no", "off")


def max_agents_md_bytes() -> int:
    try:
        value = int(os.environ.get(_MAX_BYTES_ENV, "").strip())
    except ValueError:
        return MAX_AGENTS_MD_BYTES
    # The editor loads at most MAX_MEMORY_EDIT_BYTES, so a larger cap could save a cut file.
    return min(value, MAX_MEMORY_EDIT_BYTES) if value > 0 else MAX_AGENTS_MD_BYTES


def _kib(limit: int) -> str:
    return f"{limit // 1024} KiB" if limit % 1024 == 0 else f"{limit / 1024:.1f} KiB"


def _owner_home() -> Path:
    return Path.home()


def _read(
    path: Path,
    confine: Optional[Path] = None,
    limit: int = MAX_AGENTS_MD_BYTES,
) -> bytes:
    # Unsandboxed read: no link may pull in a host file; O_NONBLOCK so a FIFO cannot hang.
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    if confine is not None:
        if os.path.islink(path):
            return b""
        if os.path.dirname(os.path.realpath(path)) != os.path.realpath(confine):
            return b""
        flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return b""
    with os.fdopen(fd, "rb") as handle:
        try:
            status = os.fstat(handle.fileno())
            # A hard link is the other way to plant a host file in the sandbox.
            if not stat.S_ISREG(status.st_mode) or (confine is not None and status.st_nlink > 1):
                return b""
            # One byte over the cap is enough to know it was cut.
            return handle.read(limit + 1)
        except OSError:
            return b""


def _first(
    paths: tuple[Path, ...], confine: Optional[Path], limit: int
) -> tuple[Optional[Path], bytes]:
    # A later name only stands in for a missing or empty earlier one, never adds to it.
    for path in paths:
        raw = _read(path, confine, limit).strip()
        if raw:
            return path, raw
    return None, b""


def _label(path: Path) -> str:
    # Tells the model which file to edit without sending the account's home directory to a cloud provider.
    home = os.path.abspath(_owner_home())
    text = os.path.abspath(path)
    if text == home or text.startswith(home + os.sep):
        text = "~" + text[len(home) :]
    return text.replace(os.sep, "/")


def global_agents_md_path() -> Path:
    return workspace_root() / "AGENTS.md"


def memory_enabled() -> bool:
    try:
        from storage.studio_db import get_app_setting
        stored = get_app_setting(MEMORY_ENABLED_KEY, True)
    except Exception:
        # Fail closed: an unreadable opt-out must not send notes the user turned off.
        return False
    return stored is not False


def set_memory_enabled(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError("Memory must be turned on or off.")
    from storage.studio_db import upsert_app_settings

    upsert_app_settings({MEMORY_ENABLED_KEY: value}, read_back = False)
    return value


def read_memory() -> str:
    raw = _read(global_agents_md_path(), limit = MAX_MEMORY_EDIT_BYTES)[:MAX_MEMORY_EDIT_BYTES]
    return raw.decode("utf-8", errors = "ignore")


class MemoryChanged(Exception):
    pass


_replace_lock = threading.Lock()


def _memory_body(text: str) -> str:
    return text.replace("\r\n", "\n").strip()


def replace_memory(text: str, base: str) -> str:
    """``write_memory``, unless the saved text is no longer the ``base`` this edit started from."""
    with _replace_lock:
        if _memory_body(read_memory()) not in (_memory_body(base), _memory_body(text)):
            raise MemoryChanged(
                "Custom instructions were changed somewhere else. Load the latest text and try again."
            )
        return write_memory(text)


def write_memory(text: str) -> str:
    """Replace the global file with ``text``; empty text removes it. Saving the same text twice is a no-op."""
    body = _memory_body(text)
    data = (body + "\n").encode("utf-8") if body else b""
    limit = max_agents_md_bytes()
    if len(data) > limit:
        raise ValueError(f"Memory is limited to {_kib(limit)}.")
    path = global_agents_md_path()
    # Replacing a link would cut it from the file the user keeps elsewhere.
    if path.is_symlink():
        raise ValueError(f"{_label(path)} is a link; edit the file it points to instead.")
    if not data:
        path.unlink(missing_ok = True)
        return ""
    # Retirement-aware: a late save must not recreate a deleted account's workspace.
    ensure_dir(path.parent)
    # Atomic, so a chat sending meanwhile reads the old notes or the new ones, never half of them.
    fd, tmp = tempfile.mkstemp(dir = path.parent, prefix = ".AGENTS.md.", suffix = ".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok = True)
        raise
    return data.decode("utf-8")


def _project_sources(project: Optional[dict]) -> list[tuple[tuple[Path, ...], Optional[Path]]]:
    sources: list[tuple[tuple[Path, ...], Optional[Path]]] = []
    # Host project folders are single-user only (see tools._get_project_workdir).
    if (
        not project
        or project.get("archived")
        or not is_owner_context()
        or not project.get("rootPath")
    ):
        return sources
    root = Path(project["rootPath"])
    sources.append(((root / "AGENTS.md", root / "CLAUDE.md"), None))
    # Where the chat's tools run, so the model can keep notes there; after the user's file, which it refines.
    from storage.studio_db import available_project_working_folder

    working = available_project_working_folder(project)
    if working:
        folder = Path(working)
        sources.append(((folder / "AGENTS.md", folder / "CLAUDE.md"), folder))
        return sources
    sandbox_path = project.get("sandboxPath")
    # Same containment tools._get_project_workdir requires before running anything there.
    if sandbox_path and os.path.realpath(sandbox_path).startswith(os.path.realpath(root) + os.sep):
        sandbox = Path(sandbox_path)
        sources.append(((sandbox / "AGENTS.md", sandbox / "CLAUDE.md"), sandbox))
    return sources


_warned_truncations: set[tuple[str, ...]] = set()


def _capped(sources: list[tuple[tuple[Path, ...], Optional[Path]]], limit: int) -> str:
    sections, cut = [], []
    remaining = limit
    for candidates, confine in sources:
        path, raw = _first(candidates, confine, limit)
        if path is None:
            continue
        label = _label(path)
        truncated = len(raw) > remaining
        body = raw[:remaining].decode("utf-8", errors = "ignore")
        remaining -= min(len(raw), remaining)
        if truncated:
            cut.append(label)
            body = body.rstrip()
            if body:
                sections.append(
                    f"# Source: {label}\n\n{body}\n[AGENTS.md truncated at {_kib(limit)}]"
                )
            continue
        sections.append(f"# Source: {label}\n\n{body}")
    key = (str(limit), *cut)
    if cut and key not in _warned_truncations:
        _warned_truncations.add(key)
        logger.warning(
            "AGENTS.md over the %s chat limit was cut or left out: %s. Shorten it or raise %s.",
            _kib(limit),
            ", ".join(cut),
            _MAX_BYTES_ENV,
        )
    return "\n\n".join(sections)


def agents_md_text(project: Optional[dict]) -> str:
    """Global then project AGENTS.md, capped separately at max_agents_md_bytes(); "" if none."""
    if not agents_md_enabled():
        return ""
    limit = max_agents_md_bytes()
    # Studio's own file only: other tools' ~/.claude or ~/.codex rules would change existing chats.
    global_sources = [((global_agents_md_path(),), None)] if memory_enabled() else []
    parts = [_capped(global_sources, limit), _capped(_project_sources(project), limit)]
    return "\n\n".join(part for part in parts if part)
