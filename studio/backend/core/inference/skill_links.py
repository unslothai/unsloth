# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Download the skills a GitHub link points at. Only GitHub's own archive host is ever contacted."""

from __future__ import annotations

import re
from typing import NamedTuple
from urllib.parse import quote, unquote, urlsplit

from .skills import SkillError

MAX_REPOSITORY_BYTES = 100 * 1024 * 1024
_NAME = re.compile(r"[A-Za-z0-9_.-]{1,100}")
_TIMEOUT_SECONDS = 60.0


class SkillLink(NamedTuple):
    owner: str
    repository: str
    ref: str
    folder: str

    @property
    def archive_url(self) -> str:
        path = "/".join(quote(p, safe = "") for p in (self.owner, self.repository, "zip"))
        return f"https://codeload.github.com/{path}/{quote(self.ref, safe = '/')}"


def parse_skill_link(url: str) -> SkillLink:
    """github.com/owner/repo, optionally with /tree/<branch>/<folder> or /blob/<branch>/<file>."""
    text = (url or "").strip()
    if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", text):
        text = f"https://github.com/{text}"
    parts = urlsplit(text if "://" in text else f"https://{text}")
    if parts.scheme != "https" or (parts.hostname or "").removeprefix("www.") != "github.com":
        raise SkillError("Enter a GitHub link, like https://github.com/owner/repo.")
    path = [unquote(part) for part in parts.path.split("/") if part]
    if len(path) < 2:
        raise SkillError("Enter a link to a GitHub repository, not a profile.")
    owner, repository = path[0], path[1].removesuffix(".git")
    ref, folder = "HEAD", []
    if len(path) > 3 and path[2] in ("tree", "blob"):
        ref, folder = path[3], path[4:]
        if path[2] == "blob" or folder[-1:] == ["SKILL.md"]:
            folder = folder[:-1]
    if (
        not _NAME.fullmatch(owner)
        or not _NAME.fullmatch(repository)
        or not _NAME.fullmatch(ref)
        or {owner, repository, ref} & {".", ".."}
        or any(part in (".", "..") or "/" in part or "\\" in part for part in folder)
    ):
        raise SkillError("This GitHub link has characters Unsloth cannot use.")
    return SkillLink(owner, repository, ref, "/".join(folder))


def download_skill_link(link: SkillLink) -> bytes:
    import httpx

    data = bytearray()
    try:
        with httpx.stream("GET", link.archive_url, timeout = _TIMEOUT_SECONDS) as response:
            if response.status_code == 404:
                raise SkillError(
                    "GitHub has no public repository or branch at this link. "
                    "For a private one, download its ZIP and import that."
                )
            if response.status_code != 200:
                raise SkillError(f"GitHub answered with HTTP {response.status_code}. Try again.")
            for chunk in response.iter_bytes():
                data += chunk
                if len(data) > MAX_REPOSITORY_BYTES:
                    raise SkillError("This repository is over 100 MB. Import the skill as a ZIP.")
    except httpx.HTTPError as exc:
        raise SkillError("Could not reach GitHub. Check your internet connection.") from exc
    return bytes(data)
