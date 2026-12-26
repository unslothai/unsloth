# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from core import project_files, project_git
from core.inference import tool_confinement, tools
from utils.account_context import OWNER, run_as

from .test_account_tool_confinement import BOB, auth_env, isolated, matrix  # noqa: F401
from .test_project_files import _git, _init_repo

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason = "git is not installed")

SECRET = "OWNER_SOURCE"


@pytest.fixture
def owner_repo(tmp_path, monkeypatch):
    def unavailable(_site_dir):
        raise tool_confinement.ToolConfinementUnavailable("no mechanism")

    confine = tool_confinement.account_confinement
    monkeypatch.setattr(
        tool_confinement,
        "account_confinement",
        lambda site: unavailable(site)
        if not tool_confinement.is_owner_context()
        else confine(site),
    )
    repo = tmp_path / "home" / "owner" / "repo"
    _init_repo(repo)
    (repo / "secret.py").write_text(f"{SECRET}\n")
    _git(repo, "add", "secret.py")
    _git(repo, "commit", "-q", "-m", f"add {SECRET}")
    return repo


def _head(repo: Path) -> str:
    asked = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd = repo, check = True, capture_output = True, text = True
    )
    return asked.stdout.strip()


def _edit(path: str, text: str) -> None:
    edits = [{"old_string": "", "new_string": text}]
    made = run_as(BOB, tools._edit_file, {"path": path, "edits": edits}, "chat")
    assert made.startswith("Created "), made


def _plant(way: str, repo: Path) -> None:
    git_dir, sha = (repo / ".git").as_posix(), _head(repo)
    if way == "gitfile":
        _edit(".git", f"gitdir: {git_dir}\n")
    elif way == "commondir":
        _edit(".git/HEAD", f"{sha}\n")
        _edit(".git/commondir", f"{git_dir}\n")
    elif way == "worktree":
        _edit(".git", "gitdir: mine/worktrees/w\n")
        _edit("mine/worktrees/w/HEAD", f"{sha}\n")
        _edit("mine/worktrees/w/commondir", f"{git_dir}\n")
    else:
        _edit(".git/HEAD", "ref: refs/heads/main\n")
        _edit(".git/refs/heads/main", f"{sha}\n")
        _edit(".git/objects/info/alternates", f"{git_dir}/objects\n")


def _answers(account, root: str, sha: str) -> dict:
    asks = {
        "changes": lambda: project_files.git_changes(root, "uncommitted", True),
        "diff": lambda: project_files.git_file_diff(root, "secret.py"),
        "log": lambda: project_git.log(root),
        "commit": lambda: project_git.commit_changes(root, sha),
        "commit diff": lambda: project_git.commit_file_diff(root, sha, "secret.py"),
        "draft": lambda: project_git.draft(root, ["secret.py"]),
    }
    answers = {}
    for name, ask in asks.items():
        try:
            answers[name] = json.dumps(run_as(account, ask))
        except (OSError, ValueError, project_git.GitRefused) as exc:
            answers[name] = f"{type(exc).__name__}: {exc}"
    return answers


@pytest.mark.parametrize("way", ["gitfile", "commondir", "worktree", "alternates"])
def test_an_unconfinable_account_cannot_read_another_repository(owner_repo, way):
    _plant(way, owner_repo)
    root = run_as(BOB, tools._get_workdir, "chat")
    answers = _answers(BOB, root, _head(owner_repo))
    leaked = [n for n, text in answers.items() if SECRET in text or '"secret.py"' in text]
    assert leaked == []
    assert json.loads(answers["changes"])["repo"] is False
    assert answers["log"].startswith("GitRefused: Git is unavailable for this account")


def test_the_owner_keeps_worktrees_and_submodules(owner_repo, tmp_path):
    worktree = tmp_path / "home" / "owner" / "side"
    _git(owner_repo, "worktree", "add", "-q", str(worktree))
    parent = tmp_path / "home" / "owner" / "parent"
    _init_repo(parent)
    _git(parent, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(owner_repo), "s")
    for root in (owner_repo, worktree, parent / "s"):
        (root / "secret.py").write_text("changed\n")
        answers = _answers(OWNER, str(root), _head(root))
        assert SECRET in answers["log"] and SECRET in answers["diff"]
        assert json.loads(answers["changes"])["repo"] is True


def test_the_opt_out_keeps_an_accounts_own_history(owner_repo, monkeypatch):
    placeholder = tool_confinement.Confinement(mechanism = "unconfined-by-owner")
    monkeypatch.setattr(tool_confinement, "account_confinement", lambda _site: placeholder)
    root = Path(run_as(BOB, tools._get_workdir, "chat"))
    _init_repo(root)
    assert run_as(BOB, project_git.log, str(root))["commits"]


def test_a_git_that_cannot_start_does_not_name_server_paths(owner_repo, monkeypatch):
    def denied(*_args, **_kwargs):
        raise PermissionError(13, "Permission denied", "/srv/private/git")

    monkeypatch.setattr(project_files, "_run_git", denied)
    with pytest.raises(project_git.GitRefused) as refused:
        project_git.log(str(owner_repo))
    assert (refused.value.code, refused.value.detail) == ("failed", "")
