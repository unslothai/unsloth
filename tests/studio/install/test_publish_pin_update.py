# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / ".github" / "scripts" / "publish-pin-update.sh"
SUBJECT = "Studio: update managed Node"

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("git"), reason = "runs on the Linux CI runner only"
)

FAKE_GH = """#!{python}
import json, sys
from pathlib import Path
store, args = Path({store!r}), sys.argv[1:]
issues = json.loads(store.read_text())
state = json.loads(store.with_name("branch.json").read_text())
def value(flag): return args[args.index(flag) + 1]
if args[0] == "api" and "/compare/" in args[1]:
    print(state["compare"])
elif args[:2] == ["pr", "list"]:
    if state["pulls"] is None: sys.exit("HTTP 502")
    print("\\n".join(state["pulls"]))
elif args[0] == "api" and "--method" not in args:
    print("\\n".join("\\t".join((str(n), i["state"], i["title"])) for n, i in reversed(issues.items())))
elif args[0] == "api":
    title, body = (a.split("=", 1)[1] for a in args if a.startswith(("title=", "body=")))
    issues[args[3].rsplit("/", 1)[1]].update(title = title, body = Path(body[1:]).read_text())
elif args[1] == "create":
    body = Path(value("--body-file")).read_text()
    issues[str(len(issues) + 1)] = dict(state = "open", title = value("--title"), body = body)
elif args[1] == "close":
    issues[args[2]]["state"] = "closed"
store.write_text(json.dumps(issues))
"""


@pytest.fixture
def job(tmp_path):
    remote, work, store = tmp_path / "remote.git", tmp_path / "work", tmp_path / "issues.json"
    store.write_text("{}")
    branch = {"compare": "1 pins.json", "pulls": []}
    store.with_name("branch.json").write_text(json.dumps(branch))
    fake = tmp_path / "bin" / "gh"
    fake.parent.mkdir()
    fake.write_text(FAKE_GH.format(python = sys.executable, store = str(store)))
    fake.chmod(0o755)
    (tmp_path / "notes.md").write_text("Read the release notes.\n")
    env = {
        **os.environ,
        "PATH": f"{fake.parent}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": f"url.{remote.as_uri()}.insteadOf",
        "GIT_CONFIG_VALUE_0": "https://x-access-token:t@github.com/o/r.git",
        **dict(GH_TOKEN = "t", REPO = "o/r", BASE = "main", BRANCH = "ci/node-pins"),
        **dict(PINS = "pins.json", CHANGES = str(tmp_path / "changes.txt")),
    }

    def git(*args, cwd = work):
        who = ("-c", "user.name=t", "-c", "user.email=t@t")
        out = subprocess.run(
            ["git", *who, *args], cwd = cwd, env = env, check = True, capture_output = True, text = True
        )
        return out.stdout

    git("init", "-q", "--bare", "-b", "main", str(remote), cwd = tmp_path)
    git("clone", "-q", str(remote), str(work), cwd = tmp_path)
    (work / "pins.json").write_text("1")
    git("add", ".")
    git("commit", "-qm", "pins")
    git("push", "-q", "origin", "HEAD:main")

    def run(version, said = None):
        git("checkout", "-qf", "--detach", "origin/main")
        old = (work / "pins.json").read_text()
        (work / "pins.json").write_text(version)
        said = said or (f"node: {old} -> {version}\n" if old != version else "")
        Path(env["CHANGES"]).write_text(said)
        done = subprocess.run(
            ["bash", str(SCRIPT), SUBJECT, str(tmp_path / "notes.md")],
            cwd = work,
            env = env,
            check = True,
            stdout = subprocess.PIPE,
            text = True,
        )
        run.reused = "already pins" in done.stdout
        return json.loads(store.read_text())

    def github(**changes):
        branch.update(changes)
        store.with_name("branch.json").write_text(json.dumps(branch))

    run.store, run.github = store, github
    run.tip = lambda: git("rev-parse", "ci/node-pins", cwd = remote)
    run.pinned = lambda: git("show", "ci/node-pins:pins.json", cwd = remote)
    run.merge = lambda: git("push", "-q", "origin", "ci/node-pins:main")
    return run


def test_one_issue_follows_the_releases_and_closes_after_the_merge(job):
    assert job("1") == {}
    first = job("2")
    assert [(i["state"], i["title"]) for i in first.values()] == [
        ("open", f"{SUBJECT} (node: 1 -> 2)")
    ]
    assert "https://github.com/o/r/compare/main...ci/node-pins?expand=1" in first["1"]["body"]
    assert "Read the release notes." in first["1"]["body"]
    assert job.pinned() == "2" and job("2") == first

    newer = job("3")
    assert list(newer) == ["1"] and newer["1"]["title"] == f"{SUBJECT} (node: 1 -> 3)"
    assert job.pinned() == "3"
    job.merge()
    assert job("3")["1"]["state"] == "closed"


def test_an_issue_a_maintainer_closed_is_not_opened_again(job):
    issues = job("2")
    issues["1"]["state"] = "closed"
    job.store.write_text(json.dumps(issues))
    assert job("2") == issues
    assert [i["state"] for i in job("3").values()] == ["closed", "open"]


def test_a_release_that_waits_keeps_its_issue_open(job):
    job("2")
    assert (
        job("1", "Nothing to move yet, x v2 waits until it is 3 days old.\n")["1"]["state"]
        == "open"
    )


def test_the_branch_stays_as_it_is_while_its_pull_request_is_open(job):
    first, tip = job("2"), job.tip()
    job.github(pulls = ["{}"])
    assert job("3") == first and job.tip() == tip
    job.github(pulls = [])
    job("3")
    assert job.pinned() == "3"


def test_the_branch_stays_as_it_is_when_the_pull_requests_cannot_be_read(job):
    job("2")
    tip = job.tip()
    job.github(pulls = None)
    with pytest.raises(subprocess.CalledProcessError):
        job("3")
    assert job.tip() == tip


@pytest.mark.parametrize("compare", ["2 pins.json", "1 pins.json setup.sh", "1 other.json", ""])
def test_a_branch_that_holds_anything_else_is_made_again(job, compare):
    job("2")
    job("2")
    assert job.reused
    job.github(compare = compare)
    job("2")
    assert not job.reused and job.pinned() == "2"


@pytest.mark.parametrize("name", ["node", "lemonade"])
def test_the_workflows_may_write_issues_and_call_the_script(name):
    text = (ROOT / ".github" / "workflows" / f"{name}-pins-update.yml").read_text(encoding = "utf-8")
    assert re.search(r"^      issues: write$", text, re.M) and "pull-requests: write" not in text
    assert f".github/scripts/{SCRIPT.name}" in text
