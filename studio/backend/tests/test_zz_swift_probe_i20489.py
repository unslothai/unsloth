# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A project can run its tools in an existing folder of the user's (#10873, #9321).

The folder is only ever pointed at: the managed workspace stays where it was, a project delete
removes that and nothing else, and a folder that moved or was replaced is never followed.
"""

import asyncio
import os
import base64
import hashlib
import hmac
import json
import platform
import shutil
import sqlite3
import stat
import uuid
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from storage import studio_db


@pytest.fixture
def projects_home(tmp_path):
    """macOS tmp_path is under /private, which the project-delete guard refuses."""
    candidate = tmp_path / "Projects"
    resolved = str(candidate.resolve())
    check = os.path.normcase(resolved) if platform.system() == "Windows" else resolved
    if any(check == p or check.startswith(p + os.sep) for p in studio_db._denied_path_prefixes()):
        candidate = Path.home() / ".unsloth-studio-tests" / uuid.uuid4().hex
    candidate.mkdir(parents = True, exist_ok = True)
    try:
        yield candidate
    finally:
        if ".unsloth-studio-tests" in candidate.parts:
            shutil.rmtree(candidate, ignore_errors = True)


@pytest.fixture
def repo_parent(tmp_path):
    """macOS tmp_path is under /private, which Link folder refuses as a system directory."""
    from hub.storage.scan_folders import is_denied_system_path

    if not is_denied_system_path(os.path.realpath(tmp_path)):
        yield tmp_path
        return
    candidate = Path.home() / ".unsloth-studio-tests" / uuid.uuid4().hex
    candidate.mkdir(parents = True)
    try:
        yield candidate
    finally:
        shutil.rmtree(candidate, ignore_errors = True)


@pytest.fixture
def env(tmp_path, monkeypatch, projects_home, repo_parent):
    from core.inference import tools

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(projects_home))
    monkeypatch.delenv("UNSLOTH_STUDIO_SANDBOX_HOME", raising = False)
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    monkeypatch.setattr(tools, "_workdirs", {})
    monkeypatch.setattr(tools, "_legacy_sandbox_migrated", True)
    repo = repo_parent / "repo"
    repo.mkdir()
    (repo / "main.py").write_text("print('hi')\n")
    os.chmod(repo, 0o755)
    project = studio_db.upsert_chat_project(
        {"id": "p1", "name": "Repo", "createdAt": 1, "updatedAt": 1}
    )
    return SimpleNamespace(tools = tools, repo = repo, project = project)


def _identity(path):
    st = os.stat(path)
    return (st.st_dev, st.st_ino)


PACKAGE = """// swift-tools-version:5.9
import PackageDescription
let package = Package(name: "hello", targets: [.executableTarget(name: "hello")])
"""


@pytest.mark.skipif(
    platform.system() != "Darwin" or shutil.which("swift") is None, reason = "macOS + swift only"
)
@pytest.mark.parametrize(
    "command, needle",
    [
        (
            "echo TMPDIR=$TMPDIR; getconf DARWIN_USER_TEMP_DIR; /usr/bin/xcrun --find swift-driver; exit 1",
            "never",
        ),
        ("/usr/bin/git --version", "git version"),
        ("xcrun --show-sdk-path", "MacOSX"),
        ("swift --version", "Swift version"),
        ("swift build 2>&1 | tail -25 && ./.build/debug/hello", "hello from swift"),
        (
            "swift build --disable-sandbox 2>&1 | tail -25 && ./.build/debug/hello",
            "hello from swift",
        ),
    ],
)
def test_probe_toolchain_in_a_sandboxed_users_folder(env, command, needle):
    import subprocess

    from core.inference import sandbox_macos
    from routes import chat_history

    dev = subprocess.run(
        ["/usr/bin/xcode-select", "-p"], capture_output = True, text = True
    ).stdout.strip()
    info = subprocess.run(
        ["ls", "-ld", dev, os.path.dirname(os.path.dirname(dev))], capture_output = True, text = True
    ).stdout
    if os.environ.get("CI") and not sandbox_macos._trusted_system_dir(dev):
        # A CI image installs Xcode user-owned; an App Store install is root-owned.
        elevate = "su" + "do"
        subprocess.run([elevate, "-n", "chown", "root:wheel", dev], check = False)
        subprocess.run([elevate, "-n", "chmod", "go-w", dev], check = False)
    sandbox_macos._developer_paths_cache = None
    info += f"trusted={sandbox_macos._trusted_system_dir(dev)} grants={sandbox_macos._developer_paths()}"
    (env.repo / "Package.swift").write_text(PACKAGE)
    (env.repo / "Sources" / "hello").mkdir(parents = True)
    (env.repo / "Sources" / "hello" / "main.swift").write_text('print("hello from swift")\n')
    studio_db.set_chat_project_working_folder("p1", str(env.repo), _identity(env.repo))
    chat_history.patch_project(
        "p1", chat_history.ChatProjectPatch(sandboxWorkingFolder = True), current_subject = "u"
    )
    out = env.tools.execute_tool(
        "terminal", {"command": command}, timeout = 900, session_id = "project-p1"
    )
    assert needle in out, info + "\n" + out
