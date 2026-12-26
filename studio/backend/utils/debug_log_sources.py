# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Clients pass opaque ids, never paths, so only paths found here reach open()."""

from __future__ import annotations

import fnmatch
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from utils.log_retention import DEFAULT_KEEP


def _server_engine_log_families() -> dict:
    try:
        from core.inference.engine_specs import SERVER_ENGINES
    except Exception:
        return {}
    return {name: (f"logs/{name}", f"{name}-*.log") for name in SERVER_ENGINES}


MANAGED_ENGINE_LOG_FAMILIES = {
    "sglang": ("logs/sglang", "sglang-*.log"),
    "vllm": ("logs/vllm", "vllm-*.log"),
    **_server_engine_log_families(),
}
# backend-* is Tauri's capture of backend stdout, the only log if the backend dies before disk logging starts.
FAMILIES: dict[str, tuple[str, str]] = {
    "server": ("logs/server", "server-*.log"),
    "llama-server": ("logs/llama-server", "llama-*.log"),
    "diffusion-server": ("logs/diffusion-server", "diffusion-*.log"),
    "lemonade": ("logs/lemonade", "lemonade-*.log"),
    **MANAGED_ENGINE_LOG_FAMILIES,
    "desktop-backend": ("logs", "backend-*.log"),
    "desktop-install": ("logs", "install-*.log"),
    "desktop-update": ("logs", "update-*.log"),
    "desktop-repair": ("logs", "repair-*.log"),
    "desktop-shell": ("", "tauri.log*"),
}

# llama writes a file per load attempt, so the newest may not be the useful one.
MAX_SOURCES_PER_FAMILY = 10

_DIGEST_CHARS = 16


@dataclass(frozen = True)
class LogSource:
    id: str
    family: str
    label: str
    realpath: str
    size_bytes: int
    modified_at: float
    is_current: bool


def candidate_roots() -> list[Path]:
    try:
        from utils.paths import studio_root
        return [Path(os.path.realpath(studio_root()))]
    except Exception:
        return []


def _identity(path) -> str:
    """Windows realpath keeps the extended-length prefix only sometimes."""
    text = os.path.normcase(str(path))
    for prefix in ("\\\\?\\unc\\", "\\\\?\\UNC\\", "\\\\?\\"):
        if text.startswith(prefix):
            text = ("\\\\" if prefix.lower().endswith("unc\\") else "") + text[len(prefix) :]
            break
    return text


def _is_inside(real, real_dir) -> bool:
    inner, outer = _identity(real), _identity(real_dir)
    return inner == outer or inner.startswith(outer.rstrip(os.sep) + os.sep)


def _digest(realpath: str) -> str:
    return hashlib.sha256(realpath.encode("utf-8", "surrogateescape")).hexdigest()[:_DIGEST_CHARS]


def _family_files(family: str) -> list[Path]:
    subdir, pattern = FAMILIES[family]
    limit = DEFAULT_KEEP if family in MANAGED_ENGINE_LOG_FAMILIES else MAX_SOURCES_PER_FAMILY
    found: dict[str, tuple[Path, float]] = {}
    for root in candidate_roots():
        directory = root / subdir
        try:
            if not directory.is_dir():
                continue
            real_dir = Path(os.path.realpath(directory))
        except OSError:
            continue
        try:
            names = fnmatch.filter(os.listdir(directory), pattern)
        except OSError:
            continue
        # Names embed creation time, so sorting by name limits costly stats.
        names.sort(reverse = True)
        entries = [directory / name for name in names[: limit * 3]]
        for entry in entries:
            try:
                real = Path(os.path.realpath(entry))
                # The symlink target must stay inside, or a link could expose any file.
                if not _is_inside(real, real_dir):
                    continue
                if not real.is_file():
                    continue
                if not fnmatch.fnmatch(real.name, pattern):
                    continue
                stat = real.stat()
            except (OSError, ValueError):
                continue
            found.setdefault(_identity(real), (real, stat.st_mtime))
    ordered = sorted(found.values(), key = lambda item: item[1], reverse = True)
    return [path for path, _ in ordered[:limit]]


def _is_current(family: str, path: Path, newest: Optional[Path]) -> bool:
    if family == "server":
        # Match the suffix: a substring test for pid1234 would also match pid12345.
        return path.name.endswith(f"-pid{os.getpid()}.log")
    return newest is not None and path == newest


def list_sources() -> list[LogSource]:
    sources: list[LogSource] = []
    for family in FAMILIES:
        files = _family_files(family)
        newest = files[0] if files else None
        for path in files:
            try:
                stat = path.stat()
            except OSError:
                continue
            real = str(path)
            sources.append(
                LogSource(
                    id = f"{family}:{_digest(real)}",
                    family = family,
                    label = path.name,
                    realpath = real,
                    size_bytes = stat.st_size,
                    modified_at = stat.st_mtime,
                    is_current = _is_current(family, path, newest),
                )
            )
    return sources


# Matches a rebuilt allowlist, never decodes: caller input must not become a path.
def resolve_source_id(source_id: str) -> Optional[Path]:
    if not isinstance(source_id, str):
        return None
    family, sep, digest = source_id.partition(":")
    if not sep or family not in FAMILIES or len(digest) != _DIGEST_CHARS:
        return None
    for path in _family_files(family):
        if _digest(str(path)) == digest:
            return path
    return None


def source_id_for_path(
    raw: Optional[str], sources: Optional[list[LogSource]] = None
) -> Optional[str]:
    if not isinstance(raw, str) or not raw.strip():
        return None
    wanted = set()
    for expand in (False, True):
        try:
            spelling = Path(raw.strip())
            wanted.add(_identity(os.path.realpath(spelling.expanduser() if expand else spelling)))
        except (OSError, ValueError, RuntimeError):
            pass
    if not wanted:
        return None
    for source in list_sources() if sources is None else sources:
        try:
            if _identity(os.path.realpath(source.realpath)) in wanted:
                return source.id
        except (OSError, ValueError):
            continue
    return None


def default_source_id() -> Optional[str]:
    sources = list_sources()
    if not sources:
        return None
    for source in sources:
        if source.family == "server" and source.is_current:
            return source.id
    # Newest of any family: an old server log could hide the llama log with the failure.
    return max(sources, key = lambda s: s.modified_at).id


def file_logging_disabled() -> bool:
    return os.environ.get("UNSLOTH_STUDIO_NO_FILE_LOG") == "1"


def source_is_frozen(source_id: Optional[str]) -> bool:
    """UNSLOTH_STUDIO_NO_FILE_LOG stops only the server log; other writers keep appending."""
    if not file_logging_disabled():
        return False
    family = (source_id or "").partition(":")[0]
    return family == "server"
