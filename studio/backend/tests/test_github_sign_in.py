# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys
import time

import pytest
from fastapi import HTTPException

from core import github_sign_in
from routes import project_git as routes
from utils.account_context import OWNER, as_api_caller, run_as
from .test_project_files import env, projects_home, repo_parent  # noqa: F401
from .test_project_git import project, pytestmark, refused, repo  # noqa: F401

FAKE_GH = """
import shlex, subprocess, sys, time
from pathlib import Path

command = sys.argv[1]
answer, token = Path("answer"), Path("token")
if command == "status":
    sys.exit(not token.exists())
elif command == "login":
    if Path("stall").exists():
        time.sleep(60)
    print("First copy your one-time code: AB12-CD34", flush=True)
    while not answer.exists():
        time.sleep(0.02)
    result = answer.read_text(encoding="utf-8")
    answer.unlink()
    if result != "yes":
        sys.exit("CLI diagnostic: " + result)
    token.touch()
elif command == "setup-git":
    helper = "!" + shlex.join([Path(sys.executable).as_posix(), Path(__file__).as_posix(), "auth", "git-credential"])
    subprocess.run(["git", "config", "--global", "credential.https://github.com.helper", helper], check=True)
elif sys.argv[1:3] == ["auth", "git-credential"] and Path(__file__).with_name("token").exists():
    print("username=ada")
    print("password=example")
else:
    sys.exit(1)
"""


@pytest.fixture
def github(repo, tmp_path, monkeypatch):  # noqa: F811
    (tmp_path / "auth").write_text(FAKE_GH, encoding = "utf-8")
    monkeypatch.setattr(github_sign_in, "_find", {"gh": sys.executable}.get)
    repo.git("config --global credential.helper ''", "remote add origin https://github.com/o/r")
    yield repo
    github_sign_in.cancel()


def test_signing_in_shows_a_code_and_signs_git_in(github, tmp_path):
    def seen(act = github_sign_in.account):
        found = act(github.path)
        return found["signedIn"], found["code"], found["error"]

    start, code = github_sign_in.sign_in, (False, "AB12-CD34", None)
    for said, result in (
        ("access_denied", (False, None, "access_denied")),
        ("expired_token", (False, None, "expired_token")),
        ("unknown", (False, None, "failed")),
        ("yes", (True, None, None)),
    ):
        assert seen(start) == code
        flow = github_sign_in._current
        assert seen(start) == code and github_sign_in._current is flow
        pending = tmp_path / "pending"
        pending.write_text(said, encoding = "utf-8")
        pending.replace(tmp_path / "answer")
        deadline = time.monotonic() + 10
        while flow.waiting:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert seen() == result
    assert github_sign_in.account(github.path)["completed"]
    assert seen(start) == code
    process = github_sign_in._current.process
    github_sign_in.cancel(str(tmp_path / "other"))
    assert process.poll() is None
    github_sign_in.cancel()
    assert process.poll() is not None and seen() == (True, None, None)
    assert not github_sign_in.account(github.path)["completed"]
    github.git("config --global --unset credential.https://github.com.helper")
    assert (seen()[0], seen(start)) == (False, (True, None, None))


def test_no_code_times_out_and_allows_retry(github, tmp_path, monkeypatch):
    stall = tmp_path / "stall"
    stall.touch()
    with monkeypatch.context() as patch:
        patch.setattr(github_sign_in, "CODE_SECONDS", 0.1)
        refused("timeout", github_sign_in.sign_in, github.path)
    assert github_sign_in._current is None
    stall.unlink()
    assert github_sign_in.sign_in(github.path)["code"] == "AB12-CD34"


def test_only_the_refused_read_uses_the_fetch_url(github):
    github.git("remote set-url --push origin git@github.com:o/r")
    assert github_sign_in.sign_in(github.path) == {"github": False}
    assert github_sign_in._current is None
    assert github_sign_in.sign_in(github.path, read = True)["code"] == "AB12-CD34"


def test_only_a_github_web_address_asks_for_a_sign_in(github, monkeypatch):
    monkeypatch.setattr(github_sign_in, "_find", {"apt": "/usr/bin/apt"}.get)
    found = github_sign_in.sign_in(github.path)
    assert (found["signedIn"], found["install"]) == (False, "sudo apt install gh")
    github.git("config --global --add credential.helper manager")
    assert github_sign_in.account(github.path)["signedIn"]
    for url in ("git@github.com:o/r", "https://github.com.evil.test/o/r"):
        github.git(f"remote set-url origin {url}")
        assert github_sign_in.account(github.path) == {"github": False}


def test_only_the_owner_in_the_app_signs_in(project):  # noqa: F811
    assert run_as(OWNER, lambda: routes.account("p1")) == {"github": False}
    for call in (routes.account, routes.sign_in, routes.cancel_sign_in):
        with pytest.raises(HTTPException, match = "403"):
            run_as(as_api_caller(OWNER), lambda: call("p1"))
