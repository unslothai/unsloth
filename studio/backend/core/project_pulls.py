# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The pull requests of a project folder's branch, read with the GitHub CLI's own sign-in."""

import json
import os
import re
import shutil
import subprocess
from typing import Optional

from core import project_files, project_git
from core.project_git import GitRefused, Repo

SECONDS = 10.0
SHOWN = 3

# Often missing from a desktop app's PATH.
_FOLDERS = (
    (r"%ProgramFiles%\GitHub CLI", r"%LOCALAPPDATA%\Microsoft\WinGet\Links")
    if os.name == "nt"
    else ("/opt/homebrew/bin", "/usr/local/bin", "/home/linuxbrew/.linuxbrew/bin")
)
_QUERY = """
query($owner: String!, $name: String!, $branch: String!) {
  repository(owner: $owner, name: $name) { nameWithOwner ...pulls parent { ...pulls } }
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
_TARGET = """
query($owner: String!, $name: String!) {
  repository(owner: $owner, name: $name) { ...target parent { ...target } }
}
fragment target on Repository { nameWithOwner defaultBranchRef { name } }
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


def _api(gh: str, path: str, body: dict) -> tuple[bool, dict]:
    # Outside the project folder: gh reads the Git config of the one it starts in.
    home = os.path.expanduser("~")
    try:
        done = subprocess.run(
            [gh, "api", path, "--hostname", "github.com", "--input", "-"],
            cwd = home,
            env = project_git._env(home, {"GH_PROMPT_DISABLED": "1", "GH_NO_UPDATE_NOTIFIER": "1"}),
            input = json.dumps(body).encode(),
            capture_output = True,
            timeout = SECONDS,
            creationflags = project_files._CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        answer = json.loads(done.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return False, {}
    return done.returncode == 0, answer if isinstance(answer, dict) else {}


def _ask(gh: str, query: str, **variables: str) -> Optional[dict]:
    done, answer = _api(gh, "graphql", {"query": query, "variables": variables})
    return (answer.get("data") or {}).get("repository") if done else None


def _owner(repository: dict) -> str:
    # Not the remote's: GitHub still answers to the old one after a rename or transfer.
    return repository["nameWithOwner"].partition("/")[0]


def _default_branch(repo: Repo, remote: str) -> str:
    # Asked, because refs/remotes/<remote>/HEAD is missing in a repository that was not cloned.
    project_git._network(repo)
    told = project_git._run(
        repo, "ls-remote", "--symref", remote, "HEAD", timeout = SECONDS, network = True
    ).text
    found = re.match(r"ref: refs/heads/(\S+)\t", told)
    return found[1] if found else ""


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
    gh = _gh()
    if not gh:
        return None
    head = _head(project_git.open_repo(root))
    if not head:
        return []
    owner, name, branch = head
    repository = _ask(gh, _QUERY, owner = owner, name = name, branch = branch)
    if repository is None:
        return None
    owner = _owner(repository)
    pulls = [
        pull
        for source in (repository, repository.get("parent") or {})
        for pull in (source.get("pullRequests") or {}).get("nodes") or ()
        # Another fork's branch can have the same name.
        if ((pull["headRepositoryOwner"] or {}).get("login") or "").lower() == owner.lower()
    ]
    shown = [pull for pull in pulls if pull["state"] == "OPEN"][:SHOWN] or pulls[:1]
    return [_public(pull) for pull in shown]


def target(root: str) -> dict:
    repo = project_git.open_repo(root)
    found = _head(repo)
    if not found:
        raise GitRefused("changed")
    owner, name, branch = found
    default = _default_branch(repo, project_git._push_remote(repo, branch))
    gh = _gh()
    source = _ask(gh, _TARGET, owner = owner, name = name) if gh else None
    into = (source.get("parent") or source)["nameWithOwner"] if source else None
    return {"defaultBranch": default, "repository": into}


def create(root: str, title: str, body: str, draft: bool, branch: str, head: str) -> dict:
    repo = project_git.open_repo(root)
    found = _head(repo)
    if (
        not found
        or found[2] != branch
        or project_git._run(repo, "rev-parse", "HEAD", check = False).text != head
    ):
        raise GitRefused("changed")
    gh = _gh()
    owner, name, _ = found
    source = _ask(gh, _TARGET, owner = owner, name = name) if gh else None
    if not source:
        raise GitRefused("gh")
    into = source.get("parent") or source
    base = (into.get("defaultBranchRef") or {}).get("name")
    if not base:
        raise GitRefused("gh")
    done, answer = _api(
        gh,
        f"repos/{into['nameWithOwner']}/pulls",
        {
            "title": title,
            "body": body,
            "draft": draft,
            "base": base,
            "head": f"{_owner(source)}:{branch}",
        },
    )
    if not done or "html_url" not in answer:
        errors = [
            error.get("message") for error in answer.get("errors") or () if isinstance(error, dict)
        ]
        said = " ".join(filter(None, errors)) or answer.get("message") or ""
        raise GitRefused("pull", said)
    return {"number": answer["number"], "url": answer["html_url"]}
