# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import time

import pytest
from fastapi import HTTPException

from core import github_sign_in
from routes import project_git as routes
from utils.account_context import OWNER, as_api_caller, run_as
from .test_project_files import env, projects_home, repo_parent  # noqa: F401
from .test_project_git import posix_only, project, pytestmark, repo  # noqa: F401

FAKE_GH = """#!/bin/sh
cd "$HOME"
case "$2" in
status) [ -f token ] ;;
login)
  echo "First copy your one-time code: AB12-CD34"
  while [ ! -f answer ]; do sleep 0.02; done
  grep -q yes answer && touch token || echo denied; rm answer; [ -f token ] ;;
setup-git) git config --global credential.https://github.com.helper "!'$0' auth git-credential" ;;
git-credential) [ -f token ] && printf 'username=ada\\npassword=secret\\n' ;;
esac
"""


@pytest.fixture
def github(repo, tmp_path, monkeypatch):  # noqa: F811
    gh = tmp_path / "gh"
    gh.write_text(FAKE_GH)
    gh.chmod(0o755)
    monkeypatch.setattr(github_sign_in, "_FOLDERS", ())
    monkeypatch.setenv("PATH", str(tmp_path), prepend = ":")
    repo.git("config --global credential.helper ''", "remote add origin https://github.com/o/r")
    yield repo
    github_sign_in.cancel()


@posix_only
def test_signing_in_shows_a_code_and_signs_git_in(github, tmp_path):
    def seen(act = github_sign_in.account):
        found = act(github.path)
        return found["signedIn"], found["code"], found["error"]

    start, code = github_sign_in.sign_in, (False, "AB12-CD34", None)
    for said, result in (("no", (False, None, "denied")), ("yes", (True, None, None))):
        assert seen(start) == code
        flow = github_sign_in._current
        assert seen(start) == code and github_sign_in._current is flow
        (tmp_path / "answer").write_text(said)
        while flow.waiting:
            time.sleep(0.02)
        assert seen() == result
    assert seen(start) == code
    process = github_sign_in._current.process
    github_sign_in.cancel()
    assert process.poll() is not None and seen() == (True, None, None)
    github.git("config --global --unset credential.https://github.com.helper")
    assert (seen()[0], seen(start)) == (False, (True, None, None))


@posix_only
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
