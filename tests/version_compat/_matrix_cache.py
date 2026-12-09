# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""One version matrix per pytest run. A module that parametrizes from PyPI is imported by every xdist worker, and
a worker whose fetch times out falls back to its hand-kept list; the workers then collect different tests and xdist
aborts the whole run. The workflow resolves the matrix once into the file named by `env`; workers read it."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Callable


def cached(env: str) -> list[str] | None:
    """The shared matrix, or None when there is no cache or it is unreadable."""
    path = os.environ.get(env)
    if not path:
        return None
    try:
        tags = json.loads(Path(path).read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return None
    return [str(tag) for tag in tags] if isinstance(tags, list) and tags else None


def publish(env: str, tags: list[str]) -> None:
    """Write `tags` for the other workers, atomically, so no worker reads a partial file."""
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
    """The cached matrix if there is one, else `fetch()`, published unless another worker got there first."""
    tags = cached(env)
    if tags is not None:
        return tags
    fetched = list(fetch())
    tags = cached(env)
    if tags is not None:
        return tags
    publish(env, fetched)
    return fetched
