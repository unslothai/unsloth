# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from utils.subprocess_compat import windows_hidden_subprocess_kwargs

_NODE_VERSION_PROBE_TIMEOUT_SECONDS = 10
_IS_WINDOWS = os.name == "nt"


# Keep the Node (^20.19, >=22.12) and npm floors in sync with setup.sh and setup.ps1.
_NPM_MAJOR_FLOOR = 11


def _npm_meets_floor(version: str) -> bool:
    match = re.match(r"v?(\d+)", version.strip())
    return bool(match) and int(match.group(1)) >= _NPM_MAJOR_FLOOR


def _version_meets_floor(version: str) -> bool:
    match = re.match(r"v?(\d+)\.(\d+)", version.strip())
    if not match:
        return False
    major, minor = int(match.group(1)), int(match.group(2))
    return (major == 20 and minor >= 19) or (major == 22 and minor >= 12) or major >= 23


def managed_node_dir() -> Path:
    """Same parent folder as llama.cpp in _find_llama_server_binary; setup.sh installs Node there (_NODE_PARENT)."""
    legacy_node = Path.home() / ".unsloth" / "node"
    try:
        # Lazy: this module must import even if utils.paths cannot.
        from utils.paths.storage_roots import studio_root, unsloth_home

        master = unsloth_home()
        if master is not None:
            return master / "node"
        resolved = studio_root()
        legacy_studio = Path.home() / ".unsloth" / "studio"
        try:
            is_legacy = resolved.resolve() == legacy_studio.resolve()
        except (OSError, ValueError):
            is_legacy = resolved == legacy_studio
        return legacy_node if is_legacy else (resolved / "node")
    except (ImportError, OSError, ValueError):
        override = (
            os.environ.get("UNSLOTH_STUDIO_HOME") or os.environ.get("STUDIO_HOME") or ""
        ).strip()
        if override:
            try:
                return Path(override).expanduser().resolve() / "node"
            except (OSError, ValueError):
                return Path(override).expanduser() / "node"
        return legacy_node


def managed_node_binary() -> Path:
    node_dir = managed_node_dir()
    if os.name == "nt":
        return node_dir / "node.exe"
    return node_dir / "bin" / "node"


def managed_node_bin_dir() -> Path | None:
    node_dir = managed_node_dir()
    bin_dir = node_dir if os.name == "nt" else node_dir / "bin"
    try:
        return bin_dir if bin_dir.is_dir() else None
    except OSError:
        return None


# Success-only memo: the installer may finish after the first probe.
_managed_node_ok: bool = False
_usable_node_cache: dict[tuple[str, str | None], bool] = {}


def _reset_managed_node_check() -> None:
    global _managed_node_ok
    _managed_node_ok = False
    _usable_node_cache.clear()


def _path_has_usable_node(
    path: str,
    require_npm: bool = True,
    require_npx: bool = True,
) -> bool:
    try:
        node = shutil.which("node", path = path)
        npm = shutil.which("npm", path = path) if require_npm else None
        npx = shutil.which("npx", path = path) if require_npx else None
    except OSError:
        return False
    if not node:
        return False
    if require_npm and not npm:
        return False
    if require_npx and not npx:
        return False
    launcher = npx if require_npx else npm
    if _IS_WINDOWS and launcher:
        # On Windows, npm.cmd and npx.cmd run the node.exe beside them if there is one, so validate that one.
        sibling = os.path.join(os.path.dirname(launcher), "node.exe")
        try:
            if os.path.isfile(sibling):
                node = sibling
        except OSError:
            return False
    if not _probe_ok(node, _node_version_ok, path):
        return False
    # npx -v prints npm's version, so the npm floor applies to npx too.
    floor_launcher = npm if require_npm else (npx if require_npx else None)
    return _probe_ok(floor_launcher, _npm_version_ok, path) if floor_launcher else True


def _probe_ok(
    executable: str,
    check,
    path: str | None = None,
) -> bool:
    """PATH is in the key: #!/usr/bin/env node shims resolve node per PATH."""
    cache_key = (executable, path)
    if _usable_node_cache.get(cache_key):
        return True
    ok = check(executable, path)
    if ok:
        _usable_node_cache[cache_key] = True
    return ok


def _managed_probe_path() -> str | None:
    bin_dir = managed_node_bin_dir()
    return str(bin_dir) if bin_dir is not None else None


def managed_node_usable() -> bool:
    global _managed_node_ok
    if _managed_node_ok:
        return True
    binary = managed_node_binary()
    try:
        present = binary.is_file()
    except OSError:
        return False
    _managed_node_ok = present and _node_version_ok(str(binary), _managed_probe_path())
    return _managed_node_ok


def path_with_managed_node(
    base_path: str | None = None,
    require_npm: bool = True,
    require_npx: bool = True,
) -> str:
    current = os.environ.get("PATH", "") if base_path is None else base_path
    bin_dir = managed_node_bin_dir()
    if bin_dir is None:
        return current
    if _path_has_usable_node(current, require_npm = require_npm, require_npx = require_npx):
        return current
    if not managed_node_usable():
        return current
    bin_str = str(bin_dir)
    # An empty PATH component means cwd on POSIX; keep it.
    entries = current.split(os.pathsep) if current else []
    normalized = os.path.normcase(os.path.normpath(bin_str))
    # A managed dir behind a stale runtime must move to the front.
    kept = [
        entry
        for entry in entries
        if not (entry and os.path.normcase(os.path.normpath(entry)) == normalized)
    ]
    return os.pathsep.join([bin_str, *kept])


def _npm_version_ok(executable: str, path: str | None = None) -> bool:
    return _probe_version(executable, _npm_meets_floor, path)


def _node_version_ok(executable: str, path: str | None = None) -> bool:
    return _probe_version(executable, _version_meets_floor, path)


def _probe_version(
    executable: str,
    meets_floor,
    path: str | None = None,
) -> bool:
    """#!/usr/bin/env node shims may not find node without the server's PATH."""
    try:
        result = subprocess.run(
            [executable, "-v"],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = _NODE_VERSION_PROBE_TIMEOUT_SECONDS,
            env = {**os.environ, "PATH": path} if path is not None else None,
            **windows_hidden_subprocess_kwargs(),
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    if result.returncode != 0:
        return False
    return meets_floor(result.stdout)


_resolved_node: str | None = None


def _reset_resolved_node() -> None:
    global _resolved_node
    _resolved_node = None


def resolve_node_executable() -> str | None:
    global _resolved_node
    if _resolved_node is not None:
        return _resolved_node

    system_node = shutil.which("node")
    if system_node and _node_version_ok(system_node):
        _resolved_node = system_node
        return _resolved_node

    managed = managed_node_binary()
    try:
        managed_present = managed.is_file()
    except OSError:
        managed_present = False
    if managed_present and _node_version_ok(str(managed)):
        _resolved_node = str(managed)
        return _resolved_node

    # Not cached, so a later install is picked up.
    return system_node
