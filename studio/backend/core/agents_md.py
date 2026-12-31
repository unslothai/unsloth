# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
# The editor loads the whole file: saving a truncated prefix would drop the rest.
MAX_MEMORY_EDIT_BYTES = 1024 * 1024


def agents_md_enabled() -> bool:
    return os.environ.get(_DISABLE_ENV, "").strip().lower() not in ("0", "false", "no", "off")


def max_agents_md_bytes() -> int:
    try:
        value = int(os.environ.get(_MAX_BYTES_ENV, "").strip())
    except ValueError:
        return MAX_AGENTS_MD_BYTES
    # A cap above the editor's limit could let it save a cut file.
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
            # A hard link can also plant a host file in the sandbox.
            if not stat.S_ISREG(status.st_mode) or (confine is not None and status.st_nlink > 1):
                return b""
            return handle.read(limit + 1)
        except OSError:
            return b""


def _first(
    paths: tuple[Path, ...], confine: Optional[Path], limit: int
) -> tuple[Optional[Path], bytes, bool]:
    for path in paths:
        raw = _read(path, confine, limit)
        if raw.strip():
            # Judge the cut before stripping: whitespace at either end must not hide it.
            return path, raw.strip(), len(raw) > limit
    return None, b"", False


def _label(path: Path) -> str:
    # Avoids sending the account's home directory to a cloud provider.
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


class MemoryChanged(ValueError):
    pass


_replace_lock = threading.Lock()


def _memory_body(text: str) -> str:
    return text.replace("\r\n", "\n").strip()


def write_memory(text: str, *, base: Optional[str] = None) -> str:
    body = _memory_body(text)
    with _replace_lock:
        if base is not None and _memory_body(read_memory()) not in (_memory_body(base), body):
            raise MemoryChanged(
                "Custom instructions were changed somewhere else. Load the latest text and try again."
            )
        return _write_memory(body)


def _write_memory(body: str) -> str:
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
    # A late save must not recreate a deleted account's workspace.
    ensure_dir(path.parent)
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
    if (
        not project
        or project.get("archived")
        or not is_owner_context()
        or not project.get("rootPath")
    ):
        return sources
    root = Path(project["rootPath"])
    sources.append(((root / "AGENTS.md", root / "CLAUDE.md"), None))
    folder = project_folder(project, fallback = True)
    if folder is not None:
        sources.append(((folder / "AGENTS.md", folder / "CLAUDE.md"), folder))
    return sources


def project_folder(project: dict, *, fallback: bool = False) -> Optional[Path]:
    from storage.studio_db import available_project_working_folder

    if not is_owner_context() or project.get("archived") or not project.get("rootPath"):
        return None
    working = available_project_working_folder(project)
    if working:
        return Path(working)
    if project.get("workingFolder") and not fallback:
        return None
    sandbox = project.get("sandboxPath")
    root = os.path.realpath(project["rootPath"])
    if sandbox and os.path.realpath(sandbox).startswith(root + os.sep):
        return Path(sandbox)
    return None


_warned_truncations: set[tuple[str, ...]] = set()


def _capped(sources: list[tuple[tuple[Path, ...], Optional[Path]]], limit: int) -> str:
    sections, cut = [], []
    remaining = limit
    for candidates, confine in sources:
        path, raw, cut_at_read = _first(candidates, confine, limit)
        if path is None:
            continue
        label = _label(path)
        truncated = cut_at_read or len(raw) > remaining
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
    if not agents_md_enabled():
        return ""
    limit = max_agents_md_bytes()
    # Studio's own file only: ~/.claude or ~/.codex rules would change existing chats.
    global_sources = [((global_agents_md_path(),), None)] if memory_enabled() else []
    parts = [_capped(global_sources, limit), _capped(_project_sources(project), limit)]
    return "\n\n".join(part for part in parts if part)
