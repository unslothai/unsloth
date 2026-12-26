# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Every xdist worker needs the same matrix or the run aborts."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Callable


def cached(env: str) -> list[str] | None:
    path = os.environ.get(env)
    if not path:
        return None
    try:
        tags = json.loads(Path(path).read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return None
    return [str(tag) for tag in tags] if isinstance(tags, list) and tags else None


def publish(env: str, tags: list[str]) -> None:
    path = os.environ.get(env)
    if not path:
        return
    target = Path(path)
    try:
        target.parent.mkdir(parents = True, exist_ok = True)
        handle, temporary = tempfile.mkstemp(dir = str(target.parent), suffix = ".json")
        with os.fdopen(handle, "w", encoding = "utf-8") as stream:
            json.dump(tags, stream)
        os.replace(temporary, target)
    except OSError:
        pass


def resolve(env: str, fetch: Callable[[], list[str]]) -> list[str]:
    tags = cached(env)
    if tags is not None:
        return tags
    fetched = list(fetch())
    tags = cached(env)
    if tags is not None:
        return tags
    publish(env, fetched)
    return fetched
