# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from utils.account_context import run_as

from .factories import PROJECT_ID, seed_project_files
from .factory_base import Factory, seeder
from .seed import SENTINEL

_ROUTE = "routes.project_git:{}:/projects/{{project_id}}/git{}"
_STALE = "0" * 40
_OWNER_ONLY = "owner-only route: a managed account gets 403 whether or not the project is its own"


@seeder("project-git")
def seed_project_git(account) -> dict[str, str]:
    from core.inference.tools import _get_workdir, project_session_id

    params = seed_project_files(account)
    sandbox = Path(run_as(account, _get_workdir, project_session_id(PROJECT_ID)))
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL = os.devnull, GIT_CONFIG_NOSYSTEM = "1")

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", "-c", "maintenance.auto=false", *args],
            cwd = sandbox,
            env = env,
            check = True,
            capture_output = True,
            text = True,
        )
        return done.stdout.strip()

    # The route must be able to commit without machine Git config.
    git("config", "user.name", "matrix")
    git("config", "user.email", "matrix@example.invalid")
    git("commit", "-q", "-a", "-m", SENTINEL)
    (sandbox / "notes.txt").write_text(f"{SENTINEL}\nmore\n", encoding = "utf-8")
    return {**params, "sha": git("rev-parse", "HEAD")}


def _read(query: dict | None = None, body: dict | None = None) -> Factory:
    return Factory("project-git", body, fragment = SENTINEL, absent = SENTINEL, query = query or {})


def _owner_only(body: dict | None = None, own: int = 200) -> Factory:
    """409 means a stale commit or nothing to act on."""
    return Factory(
        "project-git",
        body,
        absent = SENTINEL,
        right = (403,),
        wrong = (403,),
        self_expected = (own,),
        reason = _OWNER_ONLY,
    )


FACTORIES = {
    _ROUTE.format(method, path): factory
    for method, path, factory in (
        ("GET", "", Factory("project-git", fragment = '"writable":false', absent = SENTINEL)),
        ("GET", "/log", _read()),
        (
            "GET",
            "/commits/{sha}",
            Factory("project-git", fragment = '"path":"notes.txt"', absent = "notes.txt"),
        ),
        ("GET", "/commits/{sha}/diff", _read({"path": "notes.txt"})),
        ("POST", "/draft", _read(body = {"paths": ["notes.txt"]})),
        ("GET", "/branches", _owner_only()),
        ("GET", "/pulls", Factory("project-git", fragment = '"pulls":null', absent = SENTINEL)),
        ("GET", "/pulls/target", _owner_only(own = 409)),
        (
            "POST",
            "/pulls",
            _owner_only({"title": "matrix", "branch": "main", "head": _STALE}, own = 409),
        ),
        ("POST", "/commit", _owner_only({"message": "matrix", "head": _STALE}, own = 409)),
        ("PUT", "/identity", _owner_only({"name": "matrix", "email": "m@example.invalid"})),
        ("POST", "/undo-commit", _owner_only({"head": _STALE}, own = 409)),
        (
            "POST",
            "/push",
            _owner_only(
                {"branch": "main", "head": _STALE, "url": "https://example.invalid/r"}, own = 409
            ),
        ),
        ("GET", "/account", _owner_only()),
        ("POST", "/sign-in", _owner_only()),
        ("DELETE", "/sign-in", _owner_only()),
        ("POST", "/fetch", _owner_only(own = 409)),
        ("POST", "/pull", _owner_only({"branch": "main"}, own = 409)),
        ("POST", "/update", _owner_only({"branch": "main", "head": _STALE}, own = 409)),
        ("POST", "/discard", _owner_only({"paths": ["notes.txt"], "head": _STALE}, own = 409)),
        ("POST", "/restore", _owner_only({"saved": _STALE}, own = 409)),
        ("POST", "/switch", _owner_only({"name": "matrix", "create": True})),
        # The sandbox can't be a project folder, so the new worktree is removed.
        ("POST", "/worktrees", _owner_only({"branch": "matrix"}, own = 400)),
        ("DELETE", "/worktree", _owner_only(own = 409)),
    )
}
SKIPPED: dict[str, str] = {}
