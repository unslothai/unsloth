# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import re
import shutil
from typing import Mapping, Optional

from core.inference import mcp_client, mcp_paste
from utils.node_runtime import managed_node_bin_dir

_NODE = ("Node.js", "https://nodejs.org/en/download")
_UV = ("uv", "https://docs.astral.sh/uv/getting-started/installation/")
_BUN = ("Bun", "https://bun.sh")
_DOCKER = ("Docker", "https://docs.docker.com/get-started/get-docker/")
_INSTALLERS = {
    **dict.fromkeys(("npx", "npm", "node"), _NODE),
    **dict.fromkeys(("uvx", "uv"), _UV),
    **dict.fromkeys(("bunx", "bun"), _BUN),
    "docker": _DOCKER,
}

_NOT_PUBLISHED = re.compile(
    r"\bE404\b|was not found in the package registry|pull access denied|manifest unknown"
    r"|npm (?:error|ERR!) 404",
    re.I,
)
_NOT_GIT = re.compile(r"not a (?:valid )?git repository", re.I)
_NO_FOLDER = re.compile(
    r"cannot access directory|none of the specified directories"
    r"|\b(?:directory|folder)\b.{0,200}\b(?:does not exist|not found)",
    re.I,
)
_NO_MODULE = re.compile(r"No module named '?([\w.-]+)|Cannot find (?:module|package) '([^']+)'")
_OFFLINE = re.compile(
    r"ENOTFOUND|EAI_AGAIN|ENETUNREACH|ETIMEDOUT|dns error|could not resolve host|no such host"
    r"|network is unreachable|failed to fetch",
    re.I,
)
_DOCKER_OFF = re.compile(r"cannot connect to the docker daemon|docker daemon is not running", re.I)
_KEY_NAME = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*_(?:KEY|TOKEN|SECRET|PASSWORD)\b")
_KEY_WANTED = re.compile(
    r"missing|required|requires|must be|not set|is not defined|undefined|provide|KeyError|please set",
    re.I,
)
_TELLS = re.compile(
    r"error|exception|fail|invalid|must|require|cannot|could not|unable|denied", re.I
)
_CHATTER = re.compile(
    r"^(npm (notice|warn)|\s*at |\s*File \"|Traceback|Installed \d|Download)", re.I
)
_SAID_CHARS = 200


def _what_it_said(log: str) -> str:
    lines = [line.strip() for line in log.splitlines() if not _CHATTER.match(line)]
    telling = [line for line in lines if _TELLS.search(line)] or lines
    said = telling[-1] if telling else ""
    return said if len(said) <= _SAID_CHARS else f"{said[:_SAID_CHARS].rstrip()}..."


def _reaches_a_share(path: str) -> bool:
    from utils.datasets.remote_images import is_network_share
    return any(map(is_network_share, path.split(os.pathsep)))


def cannot_start(
    url: str, env: Optional[Mapping[str, str]] = None
) -> tuple[Optional[str], Optional[str]]:
    if not mcp_client.stdio_mcp_enabled():
        return mcp_client.stdio_mcp_disabled_reason(), None
    try:
        command = mcp_client.parse_stdio_command(url)[0]
        # Not _stdio_env: it would run the `node` on a PATH the config chose.
        env = dict(env or {})
        chosen = env.get(mcp_client._path_key(env))
        if os.path.dirname(command) or (chosen and _reaches_a_share(chosen)):
            return None, None
        path = os.environ.get("PATH", "") if chosen is None else chosen
        found = shutil.which(command, path = path)
        if not found and path and mcp_client._is_node_command(command):
            found = (managed := managed_node_bin_dir()) and shutil.which(command, path = str(managed))
    except (ValueError, IndexError, OSError):
        return None, None
    name, link = _INSTALLERS.get(mcp_client._launcher_name(command), (None, None))
    if found:
        return None, None
    if name is None:
        return f"This computer has no program called {command}. Check the command.", None
    return f"This needs {name}, a free program that is not on this computer yet.", link


def start_failure(
    url: str,
    detail: str,
    log: str,
    sent: Optional[Mapping[str, str]] = None,
) -> tuple[str, list[str]]:
    package, registry = mcp_paste.package(url)
    shown = package or "the server"
    if _DOCKER_OFF.search(log):
        return "Docker is not running. Start Docker, then try again.", []
    if _NOT_PUBLISHED.search(log):
        return f"{registry or 'The registry'} has nothing called {shown}. Check the name.", []
    if _OFFLINE.search(log):
        return f"Could not download {shown}. Check your internet connection, then try again.", []
    needed = "\n".join(line for line in log.splitlines() if "optional" not in line.lower())
    if _KEY_WANTED.search(needed):
        keys = [key for key in dict.fromkeys(_KEY_NAME.findall(needed)) if key not in (sent or {})]
        if keys:
            return "It needs a key before it can start.", keys[:3]
    if _NOT_GIT.search(log):
        return "That folder is not a Git project. Choose a folder that has one.", []
    if _NO_FOLDER.search(log):
        return "It could not open that folder. Check that it is there.", []
    if missing := _NO_MODULE.search(log):
        name = missing[1] or missing[2]
        return f"It needs {name}, which is not installed here. Its guide says how to add it.", []
    if registry and "did not answer as an MCP server" in detail:
        return "It did not answer in time. The first start is the slowest, so try again.", []
    if said := _what_it_said(log):
        return f"{detail.rstrip('. ')}. It said: {said}", []
    return detail, []
