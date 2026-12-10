#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Post a GitHub release to a Discord webhook as a rich embed: title, intro, Highlights and a link.

Usage: discord_release_announce.py RELEASE_JSON [--dry-run]
RELEASE_JSON is the GitHub REST release object. The webhook URL comes from DISCORD_RELEASES_WEBHOOK.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

GITHUB_AVATAR = "https://github.githubassets.com/images/modules/logos_page/GitHub-Mark.png"
GITHUB_GREEN = 0x2EA043
# Discord caps an embed description at 4096 characters; leave room for the trailing link.
DESCRIPTION_BUDGET = 3800

_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)|<img\b[^>]*>", re.I)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$", re.M)


def _clean(text: str) -> str:
    text = _COMMENT.sub("", _IMAGE.sub("", text.replace("\r\n", "\n")))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _sections(body: str) -> tuple[str, dict[str, str]]:
    """Split notes into the text before the first heading and {heading: text}."""
    matches = list(_HEADING.finditer(body))
    intro = body[: matches[0].start()] if matches else body
    sections = {}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        sections.setdefault(m.group(1).strip().lower(), body[m.end() : end].strip())
    return intro.strip(), sections


def _truncate(text: str, budget: int) -> str:
    if len(text) <= budget:
        return text
    cut = text[:budget].rsplit("\n", 1)[0].rstrip()
    return cut + "\n..."


def build_description(release: dict) -> str:
    body = _clean(release.get("body") or "")
    intro, sections = _sections(body)
    parts = [p for p in (intro,) if p]
    highlights = sections.get("highlights")
    if highlights:
        parts.append("**Highlights**\n" + highlights)
    elif not intro and sections:
        # No intro and no Highlights: fall back to the first section.
        parts.append(next(iter(sections.values())))
    text = _truncate("\n\n".join(parts), DESCRIPTION_BUDGET)
    link = f"[Read the full release notes]({release['html_url']})"
    return f"{text}\n\n{link}" if text else link


def build_payload(release: dict, repo: str) -> dict:
    tag = release["tag_name"]
    name = (release.get("name") or "").strip()
    title = f"{tag}: {name}" if name and name != tag else tag
    author = release.get("author") or {}
    embed = {
        "title": title[:256],
        "url": release["html_url"],
        "description": build_description(release),
        "color": GITHUB_GREEN,
        "footer": {"text": f"{repo} | {'Pre-release' if release.get('prerelease') else 'Release'}"},
    }
    if author.get("login"):
        embed["author"] = {
            "name": author["login"],
            "url": author.get("html_url", f"https://github.com/{author['login']}"),
            "icon_url": author.get("avatar_url", ""),
        }
    if release.get("published_at"):
        embed["timestamp"] = release["published_at"]
    return {
        "username": "GitHub",
        "avatar_url": GITHUB_AVATAR,
        "embeds": [embed],
        "allowed_mentions": {"parse": []},
    }


def post(
    webhook: str,
    payload: dict,
    attempts: int = 4,
) -> None:
    data = json.dumps(payload).encode()
    for attempt in range(attempts):
        req = urllib.request.Request(
            webhook + ("&" if "?" in webhook else "?") + "wait=true",
            data = data,
            method = "POST",
            # Discord's edge rejects the default Python-urllib agent.
            headers = {
                "Content-Type": "application/json",
                "User-Agent": "DiscordBot (https://github.com/unslothai/unsloth, 1.0)",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout = 30):
                return
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors = "replace")[:500]
            if e.code == 429 and attempt + 1 < attempts:
                try:
                    delay = float(json.loads(detail).get("retry_after", 2))
                except ValueError:
                    delay = 2.0
                time.sleep(min(delay, 30))
                continue
            if e.code >= 500 and attempt + 1 < attempts:
                time.sleep(2 * (attempt + 1))
                continue
            raise SystemExit(f"Discord rejected the post: HTTP {e.code}: {detail}")


def main(argv: list[str]) -> int:
    args = [a for a in argv if a != "--dry-run"]
    if len(args) != 1:
        print(__doc__, file = sys.stderr)
        return 2
    with open(args[0], encoding = "utf-8") as f:
        release = json.load(f)
    repo = os.environ.get("GH_REPO", "unslothai/unsloth")
    payload = build_payload(release, repo)
    if "--dry-run" in argv:
        print(json.dumps(payload, indent = 2))
        return 0
    webhook = os.environ.get("DISCORD_RELEASES_WEBHOOK", "").strip()
    if not webhook:
        # Fail closed: a missing secret must not look like a successful announcement.
        print("DISCORD_RELEASES_WEBHOOK is empty; set that repository secret.", file = sys.stderr)
        return 1
    post(webhook, payload)
    print(f"Announced {release['tag_name']} on Discord.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
