# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The pull requests of a project folder's branch, read with the GitHub CLI's own sign-in."""

import json
import os
import shutil
import subprocess
from typing import Optional

from core import project_files, project_git
from core.project_git import Repo

SECONDS = 10.0
SHOWN = 3

# Often missing from a desktop app's PATH.
_FOLDERS = (
    (r"%ProgramFiles%\GitHub CLI", r"%LOCALAPPDATA%\Microsoft\WinGet\Links")
    if os.name == "nt"
    else ("/opt/homebrew/bin", "/usr/local/bin", "/home/linuxbrew/.linuxbrew/bin")
)
# A fork's pull requests are listed by the repository it was forked from.
_QUERY = """
query($owner: String!, $name: String!, $branch: String!) {
  repository(owner: $owner, name: $name) { ...pulls parent { ...pulls } }
}
fragment pulls on Repository {
  pullRequests(headRefName: $branch, first: 20, orderBy: {field: CREATED_AT, direction: DESC}) {
    nodes {
      number title url state isDraft additions deletions totalCommentsCount
      headRepositoryOwner { login }
      statusCheckRollup {
        state
        contexts(first: 1) {
          checkRunCountsByState { state count }
          statusContextCountsByState { state count }
        }
      }
    }
  }
}
"""
_NOT_COUNTED = {"SKIPPED", "NEUTRAL"}
_ROLLUP = {"SUCCESS": "passed", "PENDING": "pending", "EXPECTED": "pending"}


def _gh() -> Optional[str]:
    folders = [os.environ.get("PATH", ""), *map(os.path.expandvars, _FOLDERS)]
    return shutil.which("gh", path = os.pathsep.join(folders))


def _head(repo: Repo) -> Optional[tuple[str, str, str]]:
    branch = project_git._run(repo, "symbolic-ref", "-q", "--short", "HEAD", check = False).text
    remote = project_git._push_remote(repo, branch) if branch else None
    found = project_git._GITHUB.match(project_git._destination(repo, remote)) if remote else None
    if not found:
        return None
    owner, name = found[1].split("/")
    return owner, name, branch


def _ask(gh: str, owner: str, name: str, branch: str) -> Optional[dict]:
    # Outside the project folder: gh reads the Git config of the one it starts in.
    home = os.path.expanduser("~")
    fields = {"query": _QUERY, "owner": owner, "name": name, "branch": branch}
    argv = [gh, "api", "graphql", "--hostname", "github.com"]
    argv += [part for key, value in fields.items() for part in ("-f", f"{key}={value}")]
    try:
        done = subprocess.run(
            argv,
            cwd = home,
            env = project_git._env(home, {"GH_PROMPT_DISABLED": "1", "GH_NO_UPDATE_NOTIFIER": "1"}),
            stdin = subprocess.DEVNULL,
            capture_output = True,
            timeout = SECONDS,
            creationflags = project_files._CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        answer = json.loads(done.stdout) if done.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return ((answer or {}).get("data") or {}).get("repository")


def _checks(rollup: Optional[dict]) -> Optional[dict]:
    if not rollup:
        return None
    contexts = rollup.get("contexts") or {}
    counts = [
        (entry["state"], entry["count"])
        for kind in ("checkRunCountsByState", "statusContextCountsByState")
        for entry in contexts.get(kind) or ()
        if entry["state"] not in _NOT_COUNTED
    ]
    return {
        "state": _ROLLUP.get(rollup.get("state"), "failed"),
        "passed": sum(count for state, count in counts if state == "SUCCESS"),
        "total": sum(count for _, count in counts),
    }


def _public(pull: dict) -> dict:
    draft = pull["state"] == "OPEN" and pull["isDraft"]
    return {
        "number": pull["number"],
        "title": pull["title"],
        "url": pull["url"],
        "state": "draft" if draft else pull["state"].lower(),
        "added": pull["additions"],
        "removed": pull["deletions"],
        "comments": pull["totalCommentsCount"] or 0,
        "checks": _checks(pull["statusCheckRollup"]),
    }


def pull_requests(root: str) -> Optional[list[dict]]:
    """The branch's open pull requests, or its latest one. None when GitHub could not be asked."""
    gh = _gh()
    if not gh:
        return None
    head = _head(project_git.open_repo(root))
    if not head:
        return []
    repository = _ask(gh, *head)
    if repository is None:
        return None
    pulls = [
        pull
        for source in (repository, repository.get("parent") or {})
        for pull in (source.get("pullRequests") or {}).get("nodes") or ()
        # Another fork's branch can have the same name.
        if ((pull["headRepositoryOwner"] or {}).get("login") or "").lower() == head[0].lower()
    ]
    shown = [pull for pull in pulls if pull["state"] == "OPEN"][:SHOWN] or pulls[:1]
    return [_public(pull) for pull in shown]
