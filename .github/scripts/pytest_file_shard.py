# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""pytest plugin (``-p pytest_file_shard``): with ``PYTEST_FILE_SHARD=k/n``, collect only test files whose
``crc32(name) % n + 1 == k``. Name-only, so xdist workers and reruns agree and new files never move others."""

from __future__ import annotations

import os
import zlib
from pathlib import Path

ENV = "PYTEST_FILE_SHARD"


def parse(spec: str | None) -> tuple[int, int] | None:
    if not spec or not spec.strip():
        return None
    try:
        k, n = (int(part) for part in spec.strip().split("/"))
    except ValueError:
        raise ValueError(f"{ENV}={spec!r}: expected k/n, for example 2/2") from None
    if not 1 <= k <= n:
        raise ValueError(f"{ENV}={spec!r}: k must be between 1 and n")
    return k, n


def shard_of(name: str, n: int) -> int:
    return zlib.crc32(name.encode("utf-8")) % n + 1


def pytest_ignore_collect(collection_path: Path, config):
    shard = parse(os.environ.get(ENV))
    if shard is None:
        return None
    k, n = shard
    name = collection_path.name
    if collection_path.is_file() and name.startswith("test_") and name.endswith(".py"):
        return True if shard_of(name, n) != k else None
    return None
