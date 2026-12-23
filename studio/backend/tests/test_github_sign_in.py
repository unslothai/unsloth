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
cd "$HOME" && echo "$2" >> asked
case "$2" in
status) [ -f token ] ;;
login)
  echo "! First copy your one-time code: AB12-CD34" >&2
  echo "Open this URL to continue in your web browser: https://github.com/login/device" >&2
  while [ ! -f answer ]; do sleep 0.02; done
  read said < answer; rm answer
  [ "$said" = yes ] && touch token || { echo "access_denied" >&2; exit 1; } ;;
setup-git)
  git config --global credential.https://github.com.helper ""
  git config --global --add credential.https://github.com.helper "!'$0' auth git-credential" ;;
git-credential) [ -f token ] && printf 'username=ada\\npassword=secret\\n' ;;
esac
"""


@pytest.fixture
def github(repo, tmp_path, monkeypatch):  # noqa: F811
    (tmp_path / "bin").mkdir()
    gh = tmp_path / "bin/gh"
    gh.write_text(FAKE_GH)
    gh.chmod(0o755)
    monkeypatch.setattr(github_sign_in, "_FOLDERS", ())
    monkeypatch.setenv("PATH", str(gh.parent), prepend = ":")
    # An empty helper drops the ones this computer's own Git came with.
    with open(tmp_path / ".gitconfig", "a") as config:
        config.write("[credential]\nhelper =\n")
    repo.git("remote add origin https://github.com/o/r.git")
    yield repo
    github_sign_in.cancel()


def seen(
    repo,
    *keys,
    act = github_sign_in.account,
):  # noqa: F811
    found = act(repo.path)
    return [found[key] for key in keys]


def answer(repo, home, said):  # noqa: F811
    (home / "answer").write_text(said + "\n")
    while seen(repo, "code") != [None]:
        time.sleep(0.02)


@posix_only
def test_signing_in_shows_a_code_and_then_signs_git_in(github, tmp_path):
    assert seen(github, "github", "signedIn", "tool", "code") == [True, False, True, None]
    for _ in range(2):
        assert seen(github, "signedIn", "code", act = github_sign_in.sign_in) == [False, "AB12-CD34"]
    answer(github, tmp_path, "yes")
    assert seen(github, "signedIn", "error") == [True, None]
    assert (tmp_path / "asked").read_text().split()[:3] == ["status", "login", "setup-git"]
    # Signing in again picks another account.
    assert seen(github, "code", act = github_sign_in.sign_in) == ["AB12-CD34"]
    github_sign_in.cancel()
    assert seen(github, "signedIn", "code", "error") == [True, None, None]


@posix_only
def test_a_sign_in_the_tool_already_has_needs_no_code(github, tmp_path):
    (tmp_path / "token").touch()
    assert seen(github, "signedIn") == [False]
    assert seen(github, "signedIn", "code", act = github_sign_in.sign_in) == [True, None]


@posix_only
def test_a_refused_sign_in_says_why(github, tmp_path):
    github_sign_in.sign_in(github.path)
    answer(github, tmp_path, "no")
    assert seen(github, "signedIn", "error") == [False, "access_denied"]


@posix_only
def test_only_a_github_web_address_asks_for_a_sign_in(github, monkeypatch):
    monkeypatch.setattr(github_sign_in, "_find", {"apt": "/usr/bin/apt"}.get)
    ask = ["signedIn", "tool", "install", "code"]
    expected = [False, False, "sudo apt install gh", None]
    assert seen(github, *ask) == seen(github, *ask, act = github_sign_in.sign_in) == expected
    github.git("config --global --add credential.helper manager")
    assert seen(github, "signedIn") == [True]
    for url in (
        "git@github.com:o/r.git",
        "https://github.com.evil.test/o/r",
        "https://gitlab.com/o/r",
    ):
        github.git(f"remote set-url origin {url}")
        assert github_sign_in.account(github.path) == {"github": False}


def test_only_the_owner_in_the_app_signs_in(project):  # noqa: F811
    for call in (routes.account, routes.sign_in, routes.cancel_sign_in):
        assert run_as(OWNER, lambda: routes.account("p1")) == {"github": False}
        with pytest.raises(HTTPException) as caught:
            run_as(as_api_caller(OWNER), lambda: call("p1"))
        assert caught.value.status_code == 403
