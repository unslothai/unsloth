# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os

import pytest

from core import project_pulls
from routes import project_git as routes
from utils.account_context import OWNER, as_api_caller, run_as

from .test_project_files import env, projects_home, repo_parent  # noqa: F401
from .test_project_git import Checkout, posix_only, project, repo  # noqa: F401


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
        '#!/bin/sh\nprintf "%s\\n" "$PWD" "$@" > "$HOME/asked"\ncat "$HOME/answer" || exit 4\n'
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
    asked = gh.asked()
    assert os.path.realpath(asked[0]) == os.path.realpath(tmp_path)
    assert {"owner=ada", "name=work", "branch=topic/one"} <= set(asked)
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
