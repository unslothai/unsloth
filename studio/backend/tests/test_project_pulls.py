# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os

import pytest
from fastapi import HTTPException

from core import project_git, project_pulls
from routes import project_git as routes
from utils.account_context import OWNER, as_api_caller, run_as

from .test_project_files import env, projects_home, repo_parent  # noqa: F401
from .test_project_git import posix_only, project, refused, repo  # noqa: F401


def pull(
    number,
    state = "OPEN",
    login = "Ada",
):
    counts = [{"state": "SUCCESS", "count": 5}, {"state": "SKIPPED", "count": 9}]
    return {
        "number": number,
        "title": "Title",
        "url": "https://github.com/x",
        "state": state,
        "isDraft": True,
        "additions": 3,
        "deletions": 2,
        "totalCommentsCount": 1,
        "headRepositoryOwner": login and {"login": login},
        "statusCheckRollup": {
            "state": "ERROR",
            "contexts": {"checkRunCountsByState": counts, "statusContextCountsByState": None},
        },
    }


@pytest.fixture
def gh(tmp_path, monkeypatch):
    script = tmp_path / "bin" / "gh"
    script.parent.mkdir()
    script.write_text(
        '#!/bin/sh\n{ printf "%s\\n" "$PWD" "$2"; cat; } > "$HOME/asked"\n'
        'case "$2" in graphql) cat "$HOME/answer" || exit 4;; *) cat "$HOME/created";; esac\n'
    )
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")

    def answer(repository, created = None):
        (tmp_path / "answer").write_text(json.dumps({"data": {"repository": repository}}))
        (tmp_path / "created").write_text(json.dumps(created))

    answer.asked = lambda: (tmp_path / "asked").read_text().splitlines()
    answer.sign_out = (tmp_path / "answer").unlink
    return answer


@posix_only
def test_a_branch_lists_its_open_pull_requests_or_its_last_one(repo, gh, tmp_path):  # noqa: F811
    def numbers(own, parent = ()):
        gh(
            {
                "nameWithOwner": "Ada/new",
                "pullRequests": {"nodes": own},
                "parent": {"pullRequests": {"nodes": parent}},
            }
        )
        return [found["number"] for found in project_pulls.pull_requests(repo.path)]

    assert numbers([pull(1)]) == []
    repo.git("checkout -q -b topic", "remote add origin git@github.com:old/work.git")
    assert numbers([pull(4, "MERGED"), pull(3), pull(2, "CLOSED")]) == [3]
    assert os.path.realpath(gh.asked()[0]) == os.path.realpath(tmp_path)
    assert numbers([pull(4, "MERGED"), pull(2, "CLOSED")]) == [4]
    assert numbers([], [pull(9, login = "someone"), pull(8, login = None), pull(7)]) == [7]
    shown = project_pulls.pull_requests(repo.path)[0]
    assert shown["state"] == "draft"
    assert shown["checks"] == {"state": "failed", "passed": 5, "total": 5}
    gh.sign_out()
    assert project_pulls.pull_requests(repo.path) is None


@posix_only
def test_a_pull_request_goes_to_the_repository_a_fork_came_from(repo, gh, monkeypatch):  # noqa: F811
    repo.git("checkout -q -b topic", "remote add origin https://github.com/ada/work")
    parent = {"nameWithOwner": "org/work", "defaultBranchRef": {"name": "trunk"}}
    fork = {"nameWithOwner": "ada/work", "defaultBranchRef": {"name": "main"}, "parent": parent}

    def create(head = None):
        return project_pulls.create(repo.path, "@title", "Why", True, "topic", head or repo.head)

    gh(fork, {"number": 7, "html_url": "url"})
    monkeypatch.setattr(project_pulls, "_default_branch", lambda *_: "main")
    assert project_pulls.target(repo.path) == {"defaultBranch": "main", "repository": "org/work"}
    assert create() == {"number": 7, "url": "url"}
    _, path, sent = gh.asked()
    assert path == "repos/org/work/pulls"
    assert json.loads(sent) == {
        "title": "@title",
        "body": "Why",
        "draft": True,
        "base": "trunk",
        "head": "ada:topic",
    }
    refused("changed", create, "0" * 40)
    gh(fork, {"message": "Validation Failed"})
    refused("pull", create)
    gh.sign_out()
    refused("gh", create)


@posix_only
def test_only_the_owner_in_the_app_reaches_github(env, project, gh):  # noqa: F811
    project.git("checkout -q -b topic", "remote add origin https://github.com/ada/work")
    gh({"nameWithOwner": "ada/work", "pullRequests": {"nodes": [pull(1)]}})
    assert routes.get_pull_requests("p1")["pulls"][0]["number"] == 1
    api = as_api_caller(OWNER)
    assert run_as(api, lambda: routes.get_pull_requests("p1")) == {"pulls": None}
    body = routes.CreatePullRequest(title = "x", branch = "topic", head = project.head)
    with pytest.raises(HTTPException) as caught:
        run_as(api, lambda: routes.create_pull_request("p1", body))
    assert caught.value.status_code == 403


@posix_only
def test_the_default_branch_is_asked_for_when_the_repository_was_not_cloned(repo, tmp_path):  # noqa: F811
    repo.git(f"init -q --bare -b develop {tmp_path / 'hub'}", f"remote add hub {tmp_path / 'hub'}")
    repo.git("checkout -q -b develop", "push -q hub develop")
    opened = project_git.open_repo(repo.path)
    assert project_pulls._default_branch(opened, "hub") == "develop"
