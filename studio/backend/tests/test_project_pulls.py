# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os

import pytest
from fastapi import HTTPException

from core import project_pulls
from core.project_git import GitRefused
from routes import project_git as routes
from utils.account_context import OWNER, as_api_caller, run_as

from .test_project_files import env, projects_home, repo_parent  # noqa: F401
from .test_project_git import Checkout, posix_only, project, refused, repo  # noqa: F401


def pull(
    number,
    state = "OPEN",
    login = "Ada",
    rollup = None,
    **fields,
):
    return {
        "number": number,
        "title": f"Pull {number}",
        "url": f"https://github.com/ada/work/pull/{number}",
        "state": state,
        "isDraft": False,
        "additions": 3938,
        "deletions": 2,
        "totalCommentsCount": 0,
        "headRepositoryOwner": login and {"login": login},
        "statusCheckRollup": rollup,
        **fields,
    }


def rollup(
    state,
    runs = (),
    statuses = (),
):
    counts = [[{"state": key, "count": count} for key, count in kind] for kind in (runs, statuses)]
    contexts = {"checkRunCountsByState": counts[0], "statusContextCountsByState": counts[1]}
    return {"state": state, "contexts": contexts}


@pytest.fixture
def gh(tmp_path, monkeypatch):
    folder = tmp_path / "bin"
    folder.mkdir()
    script = folder / "gh"
    script.write_text(
        '#!/bin/sh\n{ printf "%s\\n" "$PWD" "$2"; cat; } > "$HOME/asked"\n'
        'case "$2" in graphql) cat "$HOME/answer" || exit 4;; '
        '*) cat "$HOME/created"; test ! -e "$HOME/refuse";; esac\n'
    )
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")

    def answer(own = (), parent = None):
        found = {"pullRequests": {"nodes": list(own)}, "parent": None}
        if parent is not None:
            found["parent"] = {"pullRequests": {"nodes": list(parent)}}
        (tmp_path / "answer").write_text(json.dumps({"data": {"repository": found}}))

    answer.asked = lambda: (tmp_path / "asked").read_text().splitlines()
    answer.sign_out = (tmp_path / "answer").unlink
    return answer


def numbers(checkout):
    return [found["number"] for found in project_pulls.pull_requests(checkout.path)]


@posix_only
def test_a_branch_lists_its_open_pull_requests_or_its_last_one(repo, gh, tmp_path):  # noqa: F811
    gh([pull(1)])
    assert numbers(repo) == []
    repo.git("checkout -q -b topic/one", "remote add origin git@github.com:ada/work.git")
    assert numbers(repo) == [1]
    folder, _, sent = gh.asked()
    assert os.path.realpath(folder) == os.path.realpath(tmp_path)
    assert json.loads(sent)["variables"] == {"owner": "ada", "name": "work", "branch": "topic/one"}
    gh([pull(4, "MERGED"), pull(3), pull(2, "CLOSED")])
    assert numbers(repo) == [3]
    gh([pull(4, "MERGED"), pull(2, "CLOSED")])
    assert numbers(repo) == [4]
    gh([], parent = [pull(9, login = "someone"), pull(8, login = None), pull(7)])
    assert numbers(repo) == [7]
    gh.sign_out()
    assert project_pulls.pull_requests(repo.path) is None


@posix_only
def test_what_a_pull_request_shows(repo, gh):  # noqa: F811
    repo.git("checkout -q -b topic", "remote add origin https://github.com/ada/work")
    runs = [("SUCCESS", 5), ("SKIPPED", 9), ("QUEUED", 2), ("FAILURE", 0)]
    gh(
        [
            pull(
                1,
                isDraft = True,
                totalCommentsCount = 2,
                rollup = rollup("PENDING", runs, [("SUCCESS", 1)]),
            )
        ]
    )
    assert project_pulls.pull_requests(repo.path) == [
        {
            "number": 1,
            "title": "Pull 1",
            "url": "https://github.com/ada/work/pull/1",
            "state": "draft",
            "added": 3938,
            "removed": 2,
            "comments": 2,
            "checks": {"state": "pending", "passed": 6, "total": 8},
        }
    ]
    for state, shown in (("SUCCESS", "passed"), ("FAILURE", "failed"), ("ERROR", "failed")):
        gh([pull(1, rollup = rollup(state))])
        assert project_pulls.pull_requests(repo.path)[0]["checks"]["state"] == shown


@posix_only
def test_only_the_owner_in_the_app_asks_github(env, project, gh):  # noqa: F811
    project.git("checkout -q -b topic", "remote add origin https://github.com/ada/work")
    gh([pull(1)])
    asked = run_as(as_api_caller(OWNER), lambda: routes.get_pull_requests("p1"))
    assert asked == {"pulls": None}
    assert routes.get_pull_requests("p1")["pulls"][0]["number"] == 1
    body = routes.CreatePullRequest(title = "x", branch = "topic", head = project.head)
    with pytest.raises(HTTPException) as caught:
        run_as(as_api_caller(OWNER), lambda: routes.create_pull_request("p1", body))
    assert caught.value.status_code == 403


@posix_only
def test_a_pull_request_goes_to_the_repository_a_fork_came_from(repo, gh, tmp_path):  # noqa: F811
    repo.git("checkout -q -b topic", "remote add origin https://github.com/ada/work")
    own = {"nameWithOwner": "ada/work", "defaultBranchRef": {"name": "main"}}
    parent = {"nameWithOwner": "org/work", "defaultBranchRef": {"name": "trunk"}}

    def answer(repository, created):
        (tmp_path / "answer").write_text(json.dumps({"data": {"repository": repository}}))
        (tmp_path / "created").write_text(json.dumps(created))

    def create(head = None):
        return project_pulls.create(repo.path, "@title", "Why", True, "topic", head or repo.head)

    made = {"number": 7, "html_url": "https://github.com/org/work/pull/7"}
    answer({**own, "parent": parent}, made)
    assert create() == {"number": 7, "url": made["html_url"]}
    _, path, sent = gh.asked()
    assert path == "repos/org/work/pulls"
    assert json.loads(sent) == {
        "title": "@title",
        "body": "Why",
        "draft": True,
        "base": "trunk",
        "head": "ada:topic",
    }
    answer({**own, "parent": None}, made)
    create()
    assert gh.asked()[1] == "repos/ada/work/pulls"
    refused("changed", create, "0" * 40)
    (tmp_path / "refuse").touch()
    answer(own, {"message": "Validation Failed", "errors": [{"message": "No commits between"}]})
    with pytest.raises(GitRefused) as caught:
        create()
    assert (caught.value.code, caught.value.detail) == ("pull", "No commits between")
    gh.sign_out()
    refused("gh", create)
