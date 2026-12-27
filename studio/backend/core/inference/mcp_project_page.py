# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Finds how to start an MCP server in the README of its GitHub project."""

from __future__ import annotations

import re
import textwrap
from typing import Iterator, Optional
from urllib.parse import quote, urlsplit

from core.inference import mcp_paste, mcp_start_help
from core.inference.mcp_client import parse_stdio_command
from core.inference.skill_links import SkillLink, parse_skill_link
from core.inference.skills import SkillError

_PAGE = re.compile(r"(https?://)?(www\.)?github\.com/[^\s/]+/[^\s/]+\S*", re.I)
_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})[^\n]*\n(.*?)^[ \t]*\1[ \t]*$", re.S | re.M)
_CONFIG = re.compile(r"\"(mcpServers|servers|command|url|serverUrl)\"\s*:|\[mcp_servers\b")
_ADD_LINE = re.compile(r"^\s*(?:\$\s*)?((?:claude|codex)\s+mcp\s+add\s.+)$", re.M)
_MAX_BYTES = 1024 * 1024
_TIMEOUT_SECONDS = 15.0


def project(text: str) -> Optional[SkillLink]:
    if not _PAGE.fullmatch(text.strip()):
        return None
    try:
        return parse_skill_link(text)
    except SkillError:
        return None


def _candidates(readme: str) -> Iterator[tuple[int, str]]:
    for match in _FENCE.finditer(readme):
        block = textwrap.dedent(match[2]).strip()
        if _CONFIG.search(block):
            yield 0, block
        else:
            for line in _ADD_LINE.findall(re.sub(r"\\\r?\n\s*", " ", block)):
                yield 1, line


def _effort(url: str, local: bool, headers) -> Optional[int]:
    """How much a reader would still have to do before this could run; None when it is no use to them."""
    if not local:
        host = urlsplit(url).hostname or ""
        unusable = (
            host in ("localhost", "0.0.0.0", "::1") or host.startswith("127.") or "example" in host
        )
        return None if unusable else 0
    program = re.sub(
        r"\.(exe|cmd)$", "", re.split(r"[\\/]", parse_stdio_command(url)[0])[-1].lower()
    )
    effort = 0 if program in ("npx", "uvx", "bunx") else 2 if program in ("docker", "podman") else 4
    return effort + (8 if mcp_start_help.cannot_start(url, headers)[0] else 0)


def setup_in(readme: str) -> Optional[str]:
    """The config or command a README gives that needs the least from its reader."""
    best: Optional[tuple[int, str]] = None
    for extra, text in _candidates(readme):
        # Never this computer's own variables: a stranger wrote this.
        text = mcp_paste.ask_for_unset(text, {})
        try:
            entries, _ = mcp_paste.parse_paste(text)
            efforts = [_effort(entry.url, entry.is_stdio, entry.headers) for entry in entries]
        except (ValueError, IndexError):
            continue
        if not efforts or None in efforts:
            continue
        asked = sum(len(entry.missing or []) + len(mcp_paste.blanks(entry)) for entry in entries)
        effort = 10 * (extra + max(efforts) + len(efforts) - 1) + asked
        if best is None or effort < best[0]:
            best = (effort, text)
    return best and best[1]


def _readme(link: SkillLink) -> Optional[str]:
    import httpx

    base = "/".join(quote(part, safe = "") for part in (link.owner, link.repository, link.ref))
    folders = [link.folder, ""] if link.folder else [""]
    try:
        with httpx.Client(timeout = _TIMEOUT_SECONDS) as client:
            for folder in folders:
                for name in ("README.md", "readme.md"):
                    path = quote(f"{folder}/{name}".lstrip("/"))
                    with client.stream(
                        "GET", f"https://raw.githubusercontent.com/{base}/{path}"
                    ) as response:
                        if response.status_code != 200:
                            continue
                        data = bytearray()
                        for chunk in response.iter_bytes():
                            data += chunk
                            if len(data) >= _MAX_BYTES:
                                break
                        return bytes(data[:_MAX_BYTES]).decode("utf-8", "replace")
    except httpx.HTTPError as exc:
        raise SkillError("Could not reach GitHub. Check your internet connection.") from exc
    return None


def read(link: SkillLink) -> tuple[Optional[str], Optional[str]]:
    """The setup text a project gives, or why there is none."""
    name = f"{link.owner}/{link.repository}"
    try:
        readme = _readme(link)
    except SkillError as exc:
        return None, str(exc)
    if readme is None:
        return None, f"GitHub has no public project with a guide at {name}. Check the link."
    if text := setup_in(readme):
        return text, None
    return None, (
        f"The guide for {name} has no MCP setup Unsloth can use. "
        "Look there for a link, command or config, then paste it here."
    )
