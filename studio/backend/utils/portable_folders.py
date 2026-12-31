# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The chosen folders inside a portable build, after the build was moved or copied."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Callable, Optional

from utils.paths.project_folder_identity import project_working_folder_stable_identity


def _identities(path: str) -> Optional[tuple[int, int, Optional[str]]]:
    if os.path.islink(path) or not os.path.isdir(path):
        return None
    found = os.lstat(path)
    device_inode = found.st_dev, found.st_ino
    return *device_inode, project_working_folder_stable_identity(path, device_inode)


def place(root: str) -> Optional[str]:
    """Differs between two copies, also when both have the same path on their computer."""
    found = _identities(root)
    return found and (found[2] or "{}:{}".format(*found))


def renew_identities(conn: sqlite3.Connection, root: str) -> None:
    """A chosen folder is refused when its device or inode changed, as both do on another disk."""

    def identities(path: Optional[str]) -> Optional[tuple[int, int, Optional[str]]]:
        return _identities(path) if path and Path(path).is_relative_to(root) else None

    def renew(table: str, columns: tuple[str, ...], fresh: Callable[..., Optional[tuple]]) -> None:
        known = {row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')}
        if not known.issuperset(columns):
            return
        for row, *old in conn.execute(
            f"SELECT rowid, {', '.join(columns)} FROM {table}"
        ).fetchall():
            values = fresh(*old)
            if values and values != tuple(old):
                changes = ", ".join(f"{column} = ?" for column in columns)
                conn.execute(f"UPDATE {table} SET {changes} WHERE rowid = ?", (*values, row))

    def project(path, identity, stable, history) -> tuple:
        if identity and (found := identities(path)):
            identity = "{}:{}".format(*found)
            stable = found[2] and f"{identity}|{found[2]}"
        try:
            folders = json.loads(history or "")
        except ValueError:
            return path, identity, stable, history
        seen = set()
        # The last entry with a path is the folder that is there. The others were replaced before.
        for folder in reversed(folders):
            chosen = folder.get("workingFolder")
            if chosen not in seen and folder.get("workingFolderIdentity"):
                seen.add(chosen)
                if found := identities(chosen):
                    folder["workingFolderIdentity"] = "{}:{}".format(*found)
                    folder["workingFolderStableIdentity"] = found[2]
        return path, identity, stable, json.dumps(folders)

    def linked(path, *_) -> Optional[tuple]:
        if not (found := identities(path)):
            return None
        from core.rag.folder_sync import _store_identity

        stable = found[2] and "{}:{}|{}".format(*found)
        return path, *_store_identity(found[:2]), stable

    names = ("working_folder", "working_folder_identity", "working_folder_stable_identity")
    renew("chat_projects", (*names, "working_folders"), project)
    renew("linked_folders", ("path", "root_device", "root_inode", "root_stable_identity"), linked)
