# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Optional

from core.inference import mcp_start_help, skills

_STARTER = '''# /// script
# dependencies = ["fastmcp"]
# ///
from fastmcp import FastMCP

mcp = FastMCP({name})


@mcp.tool
def count_words(text: str) -> int:
    """Count the words in a text."""
    return len(text.split())


# Add your own tools here: a function with @mcp.tool above it, and a line that says what it does.

if __name__ == "__main__":
    mcp.run()
'''
_FILE = re.compile(r"(?:~|/|[A-Za-z]:[\\/]).*\.(?:py|m?js|ts)", re.I)
_ENTRY_FILES = ("server.py", "main.py", "build/index.js", "dist/index.js", "index.js")


def _has_uv() -> bool:
    return mcp_start_help.cannot_start("uv run")[0] is None


def _config(name: str, argv: list[str]) -> str:
    return json.dumps(
        {"mcpServers": {name: {"command": argv[0], "args": argv[1:]}}}, ensure_ascii = False
    )


def create(name: str) -> str:
    """Saves a small working server and returns the config that starts it."""
    name = " ".join(name.split()) or "My server"
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    slug = re.sub(r"[^a-z0-9]+", "-", plain).strip("-")[:60] or "my-server"
    chosen = skills._owner_skills_dir()
    root = (chosen.parent if chosen else skills._owner_home() / ".agents") / "mcp"
    root.mkdir(mode = 0o700, parents = True, exist_ok = True)
    folder, n = root / slug, 2
    while True:
        try:
            folder.mkdir()
            break
        except FileExistsError:
            folder, n = root / f"{slug}-{n}", n + 1
    file = folder / "server.py"
    file.write_text(_STARTER.replace("{name}", repr(name)), encoding = "utf-8")
    return _config(name, _start(file))


def _start(file: Path) -> list[str]:
    path = str(file)
    if file.suffix.lower() != ".py":
        return ["npx", "-y", "tsx", path] if file.suffix.lower() == ".ts" else ["node", path]
    for python in (".venv/bin/python", ".venv/Scripts/python.exe"):
        if (file.parent / python).is_file():
            return [str(file.parent / python), path]
    if not _has_uv():
        return [sys.executable, path]
    if re.search(r"^# /// script", file.read_text(encoding = "utf-8", errors = "replace"), re.M):
        return ["uv", "run", "--script", path]
    if (file.parent / "pyproject.toml").is_file():
        return ["uv", "--directory", str(file.parent), "run", file.name]
    return ["uv", "run", "--with", "fastmcp", path]


def config_for(text: str) -> tuple[Optional[str], Optional[str]]:
    """The config that starts a server file or folder on this computer, or why it cannot."""
    text = text.strip().strip("\"'")
    if "\n" in text or not re.match(r"~|/|[A-Za-z]:[\\/]", text):
        return None, None
    file = Path(text).expanduser()
    try:
        if os.path.isdir(file):
            entry = next((file / name for name in _ENTRY_FILES if (file / name).is_file()), None)
            if entry is None:
                return None, f"There is no server.py, main.py or index.js in {text}."
            return _config(file.name, _start(entry)), None
        if not _FILE.fullmatch(text):
            return None, None
        if not os.path.isfile(file):
            # A program and its arguments can look like one path.
            command = " " in text and not os.path.isdir(file.parent)
            return None, None if command else f"There is no file at {text}."
        generic = file.stem.lower() in ("server", "main", "index")
        return _config(file.parent.name if generic else file.stem, _start(file)), None
    except OSError as exc:
        return None, f"Could not read {text}: {exc.strerror or exc}."
