# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
import textwrap
from typing import Iterator, Optional
from urllib.parse import quote, urlsplit

from core.inference import mcp_paste, mcp_start_help
from core.inference.mcp_client import parse_stdio_command
from core.inference.skill_links import _MAX_BRANCH_PARTS, SkillLink, parse_skill_link
from core.inference.skills import SkillError

_PAGE = re.compile(r"(https?://)?(www\.)?github\.com/[^\s/]+/[^\s/]+\S*", re.I)
_FENCE = re.compile(r"[ \t]*(`{3,}|~{3,})")
_CONFIG = re.compile(r"\"(mcpServers|servers|command|url|serverUrl)\"\s*:|\[mcp_servers\b")
_ADD_LINE = re.compile(r"^[^\S\n]*(?:\$\s*)?((?:claude|codex)\s+mcp\s+add\s.+)$", re.M)
_MAX_BYTES = 1024 * 1024
_TIMEOUT_SECONDS = 15.0


def project(text: str) -> Optional[SkillLink]:
    if not _PAGE.fullmatch(text.strip()):
        return None
    try:
        return parse_skill_link(text)
    except SkillError:
        return None


def _blocks(readme: str) -> Iterator[str]:
    fence, lines = "", []
    for line in readme.replace("\r\n", "\n").split("\n"):
        if fence and line.strip().startswith(fence) and not line.strip().strip(fence[0]):
            yield textwrap.dedent("\n".join(lines)).strip()
            fence, lines = "", []
        elif fence:
            lines.append(line)
        elif opened := _FENCE.match(line):
            fence = opened[1]


def _candidates(readme: str) -> Iterator[tuple[int, str]]:
    for block in _blocks(readme):
        if _CONFIG.search(block):
            yield 0, block
        else:
            for line in _ADD_LINE.findall(re.sub(r"\\\r?\n\s*", " ", block)):
                yield 1, line


def _effort(url: str, local: bool, headers) -> Optional[int]:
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
    best: Optional[tuple[int, str]] = None
    for extra, text in _candidates(readme):
        # {}: a stranger wrote this, so never this computer's variables.
        try:
            entries, _ = mcp_paste.parse_paste(text, {})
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


def _pages(link: SkillLink) -> Iterator[str]:
    folder = link.folder.split("/") if link.folder else []
    # A branch name may hold slashes, which its URL runs into the folder.
    for taken in range(min(len(folder), _MAX_BRANCH_PARTS - 1) + 1):
        base = [link.owner, link.repository, "/".join([link.ref, *folder[:taken]])]
        for inside in dict.fromkeys(("/".join(folder[taken:]), "")):
            for name in ("README.md", "readme.md"):
                yield quote("/".join(part for part in (*base, inside, name) if part))


def _readme(link: SkillLink) -> Optional[str]:
    import httpx
    try:
        with httpx.Client(timeout = _TIMEOUT_SECONDS) as client:
            for page in _pages(link):
                with client.stream("GET", f"https://raw.githubusercontent.com/{page}") as response:
                    if response.status_code == 404:
                        continue
                    if response.status_code != 200:
                        raise SkillError(
                            f"GitHub answered with HTTP {response.status_code}. Try again."
                        )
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
