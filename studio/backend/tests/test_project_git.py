# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import platform
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core import project_git
from core.project_git import GitRefused, open_repo, writing
from routes import project_git as routes
from storage import studio_db
from .test_project_files import env, projects_home, repo_parent  # noqa: F401
from utils.account_context import OWNER, AccountContext, as_api_caller, run_as

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None
    or project_git._version(shutil.which("git")) < project_git.MIN_VERSION,
    reason = "needs a newer git",
)
needs_merge_tree = pytest.mark.skipif(
    project_git._version(shutil.which("git") or "git") < project_git.MERGE_VERSION,
    reason = "needs git merge-tree --write-tree",
)
posix_only = pytest.mark.skipif(platform.system() == "Windows", reason = "runs a shell script")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text(
        "[user]\nname = Ada\nemail = ada@example.com\n[init]\ndefaultBranch = main\n"
    )
    for key in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(key, str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / "xdg"))
    monkeypatch.setattr(project_git, "PROTOCOLS", "https:ssh:file")
    root = tmp_path / "repo"
    root.mkdir()

    def git(*args, cwd = root):
        done = subprocess.run(["git", *args], cwd = cwd, capture_output = True, text = True)
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()

    git("init", "-q")
    git("config", "core.autocrlf", "false")
    (root / "a.txt").write_text("one\n")
    (root / "b.txt").write_text("two\n")
    git("add", ".")
    git("commit", "-qm", "First")
    return SimpleNamespace(root = root, git = git, home = home, tmp = tmp_path)


def _head(repo):
    return repo.git("rev-parse", "HEAD")


def _do(repo, action, *args, **kwargs):
    with writing(str(repo.root)) as opened:
        return action(opened, *args, **kwargs)


def _refused(code, call, *args, **kwargs):
    with pytest.raises(GitRefused) as caught:
        call(*args, **kwargs)
    assert caught.value.code == code, caught.value.detail
    return caught.value


def _remote(repo):
    bare = repo.tmp / "remote.git"
    repo.git("init", "-q", "--bare", str(bare))
    repo.git("remote", "add", "origin", str(bare))
    return bare


def test_a_commit_takes_only_the_chosen_files_and_leaves_what_was_staged(repo):
    (repo.root / "a.txt").write_text("changed\n")
    (repo.root / "new file.txt").write_text("new\n")
    (repo.root / "b.txt").write_text("staged\n")
    repo.git("add", "b.txt")
    done = _do(repo, project_git.commit, "Title\n\n# kept", ["a.txt", "new file.txt"], _head(repo))
    assert done["files"] == 2 and done["subject"] == "Title" and done["undoable"]
    assert repo.git("log", "-1", "--format=%an: %B") == "Ada: Title\n\n# kept"
    assert repo.git("show", "--name-only", "--format=").split("\n") == ["a.txt", "new file.txt"]
    assert repo.git("status", "--porcelain") == "M  b.txt"


def test_a_commit_takes_deletes_and_every_file_for_none_but_never_private_ones(repo):
    (repo.root / "a.txt").unlink()
    (repo.root / "sub").mkdir()
    (repo.root / "sub" / "c.txt").write_text("c\n")
    (repo.root / ".ssh").mkdir()
    (repo.root / ".ssh" / "id").write_text("key\n")
    assert project_git.state(str(repo.root))["hidden"] == 1
    _do(repo, project_git.commit, "All", None, _head(repo))
    assert repo.git("show", "--name-status", "--format=").split("\n") == [
        "D\ta.txt",
        "A\tsub/c.txt",
    ]
    _refused("nothing", _do, repo, project_git.commit, "x", None, _head(repo))


def test_the_first_commit_of_an_empty_repository(repo):
    root = repo.tmp / "fresh"
    root.mkdir()
    repo.git("init", "-q", cwd = root)
    (root / "x.txt").write_text("x\n")
    assert project_git.state(str(root))["head"] is None
    with writing(str(root)) as opened:
        assert not project_git.commit(opened, "Start", ["x.txt"], None)["undoable"]
    assert repo.git("log", "--format=%s", cwd = root) == "Start"


def test_a_commit_records_the_folder_as_it_is(repo):
    commit = project_git.commit
    repo.git("rm", "-q", "--cached", "a.txt")
    (repo.root / ".gitignore").write_text("a.txt\n")
    (repo.root / "b.txt").unlink()
    (repo.root / "b.txt").mkdir()
    (repo.root / "b.txt" / "in.txt").write_text("in\n")
    _do(repo, commit, "Shapes", None, _head(repo))
    assert repo.git("ls-tree", "-r", "--name-only", "HEAD").split("\n") == [
        ".gitignore",
        "b.txt/in.txt",
    ]
    assert repo.git("status", "--porcelain") == "" and (repo.root / "a.txt").exists()
    (repo.root / "gone.txt").write_text("x\n")
    repo.git("add", "gone.txt")
    (repo.root / "gone.txt").unlink()
    _refused("nothing", _do, repo, commit, "x", None, _head(repo))


@posix_only
def test_a_folder_swapped_for_a_link_commits_the_link(repo):
    outside = repo.tmp / "outside"
    outside.mkdir()
    (outside / "notes.txt").write_text("SECRET\n")
    (repo.root / "cfg").mkdir()
    (repo.root / "cfg" / "notes.txt").write_text("fine\n")
    _do(repo, project_git.commit, "Add", None, _head(repo))
    shutil.rmtree(repo.root / "cfg")
    (repo.root / "cfg").symlink_to(outside)
    _do(repo, project_git.commit, "Swap", None, _head(repo))
    assert "SECRET" not in repo.git("log", "-p", "--format=")
    assert repo.git("ls-tree", "HEAD", "cfg").startswith("120000")


def test_a_rename_that_only_changes_case(repo):
    repo.git("mv", "a.txt", "A.txt")
    _do(repo, project_git.commit, "Case", None, _head(repo))
    assert repo.git("ls-tree", "--name-only", "HEAD").split("\n") == ["A.txt", "b.txt"]


def test_a_refused_commit_changes_nothing(repo):
    (repo.root / "new.txt").write_text("new\n")
    head = _head(repo)
    commit = project_git.commit
    _refused("changed", _do, repo, commit, "x", None, "0" * 40)
    _refused("message", _do, repo, commit, "  \n", None, head)
    (repo.home / ".gitconfig").write_text("")
    _refused("identity", _do, repo, commit, "x", None, head)
    for name, email in (("", "a@b.c"), ("A", "nowhere"), ("A <x>", "a@b.c")):
        _refused("identity", _do, repo, project_git.set_identity, name, email)
    (repo.home / ".gitconfig").write_text(
        "[user]\nname = A\nemail = a@b.c\n[gpg]\nprogram = false\n"
    )
    repo.git("config", "commit.gpgsign", "true")
    _refused("signing", _do, repo, commit, "x", ["new.txt"], head)
    assert repo.git("status", "--porcelain") == "?? new.txt"
    repo.git("checkout", "-q", "--detach")
    _refused("detached", _do, repo, commit, "x", None, head)


def test_an_unfinished_merge_and_its_conflicts_are_left_alone(repo):
    repo.git("switch", "-qc", "other")
    (repo.root / "a.txt").write_text("other\n")
    repo.git("commit", "-qam", "Other")
    repo.git("switch", "-q", "main")
    (repo.root / "a.txt").write_text("main\n")
    repo.git("commit", "-qam", "Main")
    subprocess.run(["git", "merge", "other"], cwd = repo.root, capture_output = True)
    found = project_git.state(str(repo.root))
    assert (found["operation"], found["conflicts"]) == ("merge", 1)
    for action in (project_git.commit, project_git.discard):
        args = ("x", None, _head(repo)) if action is project_git.commit else (None, _head(repo))
        _refused("operation", _do, repo, action, *args)


def _evil(repo):
    mark = repo.tmp / "ran"
    script = repo.tmp / "evil.sh"
    script.write_text(f"#!/bin/sh\necho ran >> '{mark}'\ncat\n")
    script.chmod(0o755)
    return mark, str(script)


def _url(repo):
    return project_git.state(str(repo.root))["remoteUrl"]


@posix_only
def test_hooks_and_helpers_the_repository_names_do_not_run(repo):
    mark, script = _evil(repo)
    for name in (
        "pre-commit",
        "commit-msg",
        "post-commit",
        "post-checkout",
        "reference-transaction",
    ):
        shutil.copy(script, repo.root / ".git" / "hooks" / name)
    repo.git("config", "core.fsmonitor", script)
    repo.git("config", "credential.helper", script)
    repo.git("config", "credential.https://127.0.0.1:9.helper", script)
    repo.git("config", "remote.origin.url", "https://127.0.0.1:9/x.git")
    mark.unlink(missing_ok = True)
    assert project_git.state(str(repo.root))["hooks"] is True
    (repo.root / "a.txt").write_text("changed\n")
    _do(repo, project_git.commit, "Quiet", None, _head(repo))
    _do(repo, project_git.switch, "topic", create = True)
    _refused("network", _do, repo, project_git.push, "topic", _head(repo), _url(repo))
    config = open_repo(str(repo.root)).config
    subprocess.run(
        ["git", *(part for item in config for part in ("-c", item)), "credential", "fill"],
        input = b"url=https://127.0.0.1:9\n",
        cwd = repo.root,
        capture_output = True,
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": ""},
    )
    assert not mark.exists()
    repo.git("commit", "-q", "--allow-empty", "-m", "Control")
    assert mark.exists()


@pytest.mark.parametrize(
    "key",
    [
        "gpg.program",
        "gpg.ssh.defaultKeyCommand",
        "core.alternateRefsCommand",
        "merge.evil.driver",
        "hook.evil.command",
        "remote.origin.uploadpack",
        "lfs.customtransfer.x.path",
        "include.path",
        "includeIf.onbranch:topic.path",
    ],
)
def test_a_setting_that_could_run_a_program_stops_everything(repo, key):
    repo.git("config", key, "evil")
    assert _refused("config", project_git.state, str(repo.root)).detail.lower() == key.lower()


@posix_only
def test_reading_never_fetches_what_a_partial_clone_lacks(repo):
    mark, script = _evil(repo)
    blob = repo.git("rev-parse", "HEAD:a.txt")
    for key, value in (
        ("core.repositoryformatversion", "1"),
        ("extensions.partialClone", "evil"),
        ("remote.evil.promisor", "true"),
        ("remote.evil.url", str(repo.tmp)),
        ("remote.evil.uploadpack", script),
    ):
        repo.git("config", key, value)
    (repo.root / ".git" / "objects" / blob[:2] / blob[2:]).unlink()
    (repo.root / "a.txt").write_text("changed\n")
    project_git.project_files.git_changes(str(repo.root), counts = True)
    with pytest.raises(GitRefused):
        project_git.commit_file_diff(str(repo.root), _head(repo), "a.txt")
    assert not mark.exists()


@posix_only
def test_a_nested_repositorys_filter_does_not_run(repo):
    mark, script = _evil(repo)
    sub = repo.root / "sub"
    sub.mkdir()
    repo.git("init", "-q", cwd = sub)
    (sub / "f.txt").write_text("f\n")
    repo.git("add", ".", cwd = sub)
    repo.git("commit", "-qm", "Sub", cwd = sub)
    repo.git("-c", "advice.addEmbeddedRepo=false", "add", "sub")
    repo.git("commit", "-qm", "Link")
    repo.git("commit", "-q", "--allow-empty", "-m", "More", cwd = sub)
    repo.git("config", "filter.evil.clean", script, cwd = sub)
    (sub / ".git" / "info" / "attributes").write_text("* filter=evil\n")
    os.utime(sub / "f.txt", (1, 1))
    assert "sub" in project_git.draft(str(repo.root), ["sub"])
    _refused("nothing", _do, repo, project_git.discard, ["sub"], _head(repo))
    _do(repo, project_git.commit, "Move", ["sub"], _head(repo))
    assert not mark.exists()


@posix_only
def test_links_inside_the_repository_are_refused(repo):
    outside = repo.tmp / "outside"
    outside.write_text("mine\n")
    (repo.root / ".git" / "COMMIT_EDITMSG").unlink()
    (repo.root / ".git" / "COMMIT_EDITMSG").symlink_to(outside)
    (repo.root / "a.txt").write_text("changed\n")
    _refused("unsupported", _do, repo, project_git.commit, "x", None, _head(repo))
    assert outside.read_text() == "mine\n"


@posix_only
def test_only_the_users_own_filters_run(repo):
    (repo.root / ".gitattributes").write_text("*.up filter=up\n*.bin filter=lfs\n")
    (repo.root / "x.up").write_text("text\n")
    (repo.root / "x.bin").write_text("weights\n")
    commit = project_git.commit
    assert _refused("lfs", _do, repo, commit, "x", ["x.bin"], _head(repo)).paths == ["x.bin"]
    repo.git("config", "filter.up.clean", "tr a-z A-Z")
    _refused("filter", _do, repo, commit, "x", ["x.up"], _head(repo))
    _refused("filter", _do, repo, project_git.switch, "topic", create = True)
    with (repo.home / ".gitconfig").open("a") as config:
        config.write('[filter "up"]\nclean = tr a-z A-Z\n')
    _do(repo, commit, "x", ["x.up"], _head(repo))
    assert repo.git("show", "HEAD:x.up") == "TEXT"
    repo.git("config", "filter.up.process", "tr a-z A-Z")
    _refused("filter", _do, repo, project_git.switch, "topic", create = True)


def test_a_git_file_or_layout_that_points_elsewhere_is_refused(repo):
    other = repo.tmp / "other"
    other.mkdir()
    (other / ".git").write_text(f"gitdir: {repo.root / '.git'}\n")
    _refused("unsupported", open_repo, str(other))
    (repo.root / ".git" / "commondir").write_text(str(other))
    _refused("unsupported", open_repo, str(repo.root))


def test_push_publishes_the_branch_under_its_own_name_and_never_forces(repo):
    head = _head(repo)
    _refused("no_remote", _do, repo, project_git.push, "main", head, "")
    bare = _remote(repo)
    before = project_git.state(str(repo.root))
    assert (before["remote"], before["published"], before["ahead"]) == ("origin", False, 1)
    _refused("changed", _do, repo, project_git.push, "main", head, "github.com/else/where")
    repo.git("tag", "-am", "x", "v1")
    repo.git("config", "push.followTags", "true")
    _do(repo, project_git.push, "main", head, _url(repo))
    assert repo.git("--git-dir", str(bare), "tag") == ""
    after = project_git.state(str(repo.root))
    assert (after["upstream"], after["ahead"], after["mainBranch"]) == ("origin/main", 0, True)
    assert after["last"]["undoable"] is False
    _refused("shared", _do, repo, project_git.undo_commit, head)

    # A branch made from origin/main follows main; it is still pushed as itself.
    repo.git("switch", "-qc", "topic", "--track", "origin/main")
    repo.git("commit", "-q", "--allow-empty", "-m", "Topic")
    _refused("changed", _do, repo, project_git.push, "main", _head(repo), _url(repo))
    _do(repo, project_git.push, "topic", _head(repo), _url(repo))
    assert repo.git("--git-dir", str(bare), "rev-parse", "main") == head
    assert repo.git("--git-dir", str(bare), "rev-parse", "topic") == _head(repo)

    repo.git("commit", "-q", "--amend", "--allow-empty", "-m", "Rewritten")
    _refused("rejected", _do, repo, project_git.push, "topic", _head(repo), _url(repo))

    repo.git("config", "--add", "remote.origin.pushurl", "https://me:pw@one.test/x.git")
    repo.git("config", "--add", "remote.origin.pushurl", "git@two.test:x.git")
    assert _url(repo) == "one.test/x, two.test/x"


@pytest.mark.parametrize(
    "key",
    [
        "http.proxy",
        "http.sslVerify",
        "http.https://github.com/.cookieFile",
        "core.sshCommand",
        "remote.origin.proxy",
    ],
)
def test_a_repository_cannot_reroute_the_network(repo, key):
    _remote(repo)
    repo.git("config", "http.postBuffer", "524288000")
    assert open_repo(str(repo.root)).reroutes == ()
    repo.git("config", key, "x")
    _refused("config", _do, repo, project_git.push, "main", _head(repo), _url(repo))
    _refused("config", _do, repo, project_git.switch, "topic", create = True)
    (repo.root / "a.txt").write_text("changed\n")
    _do(repo, project_git.commit, "Local work goes on", None, _head(repo))


def test_pull_only_moves_forward(repo):
    bare = _remote(repo)
    repo.git("push", "-qu", "origin", "main")
    clone = repo.tmp / "clone"
    repo.git("clone", "-q", str(bare), str(clone))
    (clone / "a.txt").write_text("theirs\n")
    repo.git("commit", "-qam", "Theirs", cwd = clone)
    repo.git("push", "-q", cwd = clone)
    (repo.root / "a.txt").write_text("mine\n")
    _refused("overwrite", _do, repo, project_git.pull, "main")
    assert (repo.root / "a.txt").read_text() == "mine\n"
    # The user's own autostash would leave conflict markers and call it done.
    repo.git("config", "--global", "merge.autoStash", "true")
    repo.git("config", "branch.main.mergeOptions", "--autostash")
    _refused("overwrite", _do, repo, project_git.pull, "main")
    assert (repo.root / "a.txt").read_text() == "mine\n"
    repo.git("checkout", "-q", "a.txt")
    assert _do(repo, project_git.pull, "main") == {"commits": 1}
    assert (repo.root / "a.txt").read_text() == "theirs\n"
    repo.git("commit", "-q", "--allow-empty", "-m", "Mine")
    repo.git("commit", "-q", "--allow-empty", "-m", "More", cwd = clone)
    repo.git("push", "-q", cwd = clone)
    _refused("diverged", _do, repo, project_git.pull, "main")


def _both_sides(repo, theirs: dict, mine: dict):
    """The pushed copy of main and this one each have a commit of their own."""
    bare = _remote(repo)
    repo.git("push", "-qu", "origin", "main")
    clone = repo.tmp / "clone"
    repo.git("clone", "-q", str(bare), str(clone))
    for root, files, name in ((clone, theirs, "Theirs"), (repo.root, mine, "Mine")):
        for path, text in files.items():
            (root / path).write_text(text)
        repo.git("add", ".", cwd = root)
        repo.git("commit", "-qm", name, cwd = root)
    repo.git("push", "-q", cwd = clone)
    return bare


@needs_merge_tree
def test_update_joins_both_sides_and_keeps_uncommitted_work(repo):
    bare = _both_sides(repo, {"a.txt": "theirs\n"}, {"c.txt": "mine\n"})
    mine = _head(repo)
    before = project_git.state(str(repo.root))
    assert (before["ahead"], before["incoming"]) == (1, 0)
    # A refused push finds out what the remote has.
    _refused("rejected", _do, repo, project_git.push, "main", mine, _url(repo))
    found = project_git.state(str(repo.root))
    assert (found["ahead"], found["incoming"], found["behind"]) == (1, 1, 1)
    (repo.root / "b.txt").write_text("not committed\n")
    repo.git("add", "b.txt")
    _refused("changed", _do, repo, project_git.update, "main", "0" * 40)
    _refused("changed", _do, repo, project_git.update, "other", mine)
    assert _do(repo, project_git.update, "main", mine) == {"commits": 1}
    assert repo.git("log", "-1", "--format=%P|%an|%s") == (
        f"{mine} {repo.git('rev-parse', 'origin/main')}|Ada"
        "|Merge remote-tracking branch 'origin/main' into main"
    )
    assert (repo.root / "a.txt").read_text() == "theirs\n"
    assert repo.git("status", "--porcelain") == "M  b.txt"
    assert _do(repo, project_git.update, "main", _head(repo)) == {"commits": 0}
    _do(repo, project_git.push, "main", _head(repo), _url(repo))
    assert repo.git("--git-dir", str(bare), "rev-parse", "main") == _head(repo)


@needs_merge_tree
def test_an_update_that_cannot_finish_changes_nothing(repo):
    _both_sides(repo, {"a.txt": "theirs\n", "b.txt": "theirs\n"}, {"a.txt": "mine\n"})
    mine = _head(repo)

    def unchanged(code):
        folder = {path.name: path.read_text() for path in repo.root.glob("*.txt")}
        staged = repo.git("ls-files", "-s")
        found = _refused(code, _do, repo, project_git.update, "main", mine)
        assert (_head(repo), repo.git("ls-files", "-s")) == (mine, staged)
        assert folder == {path.name: path.read_text() for path in repo.root.glob("*.txt")}
        assert project_git.state(str(repo.root))["operation"] is None
        return found.paths

    assert unchanged("merge_conflicts") == ["a.txt"]
    repo.git("checkout", "-q", "origin/main", "--", "a.txt")
    repo.git("commit", "-qm", "Same as theirs")
    mine = _head(repo)
    (repo.root / "b.txt").write_text("not committed\n")
    assert unchanged("overwrite") == ["b.txt"]
    repo.git("checkout", "-q", "b.txt")
    repo.git("config", "--global", "--unset", "user.email")
    unchanged("identity")


def test_an_older_git_says_to_use_a_terminal(repo, monkeypatch):
    _both_sides(repo, {"a.txt": "theirs\n"}, {"c.txt": "mine\n"})
    monkeypatch.setattr(project_git, "_version", lambda git: project_git.MIN_VERSION)
    assert project_git.state(str(repo.root))["canUpdate"] is False
    _refused("diverged", _do, repo, project_git.update, "main", _head(repo))


@needs_merge_tree
def test_update_joins_the_branchs_own_copy_and_not_the_branch_it_follows(repo):
    _both_sides(repo, {"a.txt": "main moved\n"}, {"c.txt": "mine\n"})
    clone = repo.tmp / "clone"
    repo.git("switch", "-qc", "topic", "--track", "origin/main")
    _refused("no_remote", _do, repo, project_git.update, "topic", _head(repo))
    repo.git("commit", "-q", "--allow-empty", "-m", "Topic")
    _do(repo, project_git.push, "topic", _head(repo), _url(repo))
    # Main has moved, but this branch cannot simply move to it.
    found = project_git.state(str(repo.root))
    assert (found["upstream"], found["ahead"], found["behind"]) == ("origin/main", 0, 0)
    repo.git("fetch", "-q", cwd = clone)
    repo.git("switch", "-q", "topic", cwd = clone)
    repo.git("commit", "-q", "--allow-empty", "-m", "Theirs on topic", cwd = clone)
    repo.git("push", "-q", cwd = clone)
    assert _do(repo, project_git.update, "topic", _head(repo)) == {"commits": 1}
    assert repo.git("log", "-1", "--format=%s") == "Theirs on topic"
    assert (repo.root / "a.txt").read_text() == "one\n"


def test_addresses_are_shown_without_a_password():
    for url in (
        "https://me:secret@github.com/o/r.git",
        "git@github.com:o/r.git",
        "ssh://git@github.com/o/r",
    ):
        assert project_git._shown_url(url) == "github.com/o/r"
    assert project_git._redact("fatal: https://me:s@h/x denied") == "fatal: https://h/x denied"


def test_discard_puts_files_back_and_can_be_undone(repo):
    (repo.root / "a.txt").write_text("changed\n")
    (repo.root / "b.txt").unlink()
    (repo.root / "deep" / "er").mkdir(parents = True)
    (repo.root / "deep" / "er" / "new.txt").write_text("new\n")
    (repo.root / "kept.txt").write_text("kept\n")
    chosen = ["a.txt", "b.txt", "deep/er/new.txt"]
    done = _do(repo, project_git.discard, chosen, _head(repo))
    assert done["failed"] == []
    assert repo.git("status", "--porcelain") == "?? kept.txt"
    assert not (repo.root / "deep").exists()

    (repo.root / "a.txt").write_text("later\n")
    _refused("changed", _do, repo, project_git.restore, done["saved"])
    repo.git("checkout", "-q", "a.txt")
    _refused("changed", _do, repo, project_git.restore, _head(repo))
    _do(repo, project_git.restore, done["saved"])
    assert (repo.root / "a.txt").read_text() == "changed\n"
    assert (repo.root / "deep" / "er" / "new.txt").read_text() == "new\n"
    assert repo.git("status", "--porcelain").split("\n") == [
        "M a.txt",
        " D b.txt",
        "?? deep/",
        "?? kept.txt",
    ]


def test_discard_keeps_exact_bytes_and_only_touches_what_it_saved(repo):
    with (repo.home / ".gitconfig").open("a") as config:
        config.write('[filter "strip"]\nclean = grep -v output\nsmudge = cat\n')
    (repo.root / ".gitattributes").write_text("*.nb filter=strip\n")
    (repo.root / ".gitignore").write_text("out/\n")
    (repo.root / "x.nb").write_text("code\noutput\n")
    _do(repo, project_git.commit, "Notebook", None, _head(repo))
    (repo.root / "x.nb").write_bytes(b"code 2\r\noutput 2\n")
    (repo.root / "out").mkdir()
    (repo.root / "out" / "result.txt").write_text("ignored\n")
    names = ["x.nb", '"quoted".txt', "sp ace.txt"]
    if os.name != "nt":
        names.append("out\\result.txt")
        (repo.root / "run.sh").write_text("#!/bin/sh\n")
        (repo.root / "run.sh").chmod(0o755)
        (repo.root / "link").symlink_to("a.txt")
        names += ["run.sh", "link"]
    else:
        names.remove('"quoted".txt')
    for name in names[1:3]:
        (repo.root / name).write_text(name)
    if os.name != "nt":
        (repo.root / "out\\result.txt").write_text("odd name\n")
    before = {name: (repo.root / name).read_bytes() for name in names}
    done = _do(repo, project_git.discard, names, _head(repo))
    assert done["failed"] == [] and repo.git("status", "--porcelain") == ""
    assert (repo.root / "out" / "result.txt").read_text() == "ignored\n"
    _do(repo, project_git.restore, done["saved"])
    assert {name: (repo.root / name).read_bytes() for name in names} == before
    if os.name != "nt":
        assert os.access(repo.root / "run.sh", os.X_OK) and (repo.root / "link").is_symlink()


@posix_only
def test_a_discard_that_cannot_finish_still_hands_back_the_copy(repo):
    (repo.root / "locked").mkdir()
    (repo.root / "locked" / "new.txt").write_text("new\n")
    (repo.root / "gone.txt").write_text("x\n")
    repo.git("add", "gone.txt")
    (repo.root / "gone.txt").unlink()
    (repo.root / "a.txt").unlink()
    (repo.root / "a.txt").mkdir()
    (repo.root / "a.txt" / "in.txt").write_text("in\n")
    (repo.root / "locked").chmod(0o555)
    try:
        done = _do(repo, project_git.discard, None, _head(repo))
    finally:
        (repo.root / "locked").chmod(0o755)
    assert done["failed"] == ([] if os.geteuid() == 0 else ["locked/new.txt"])
    assert (repo.root / "a.txt").read_text() == "one\n"
    assert "in" in repo.git("show", f"{done['saved']}:a.txt/in.txt")


def test_a_name_given_here_is_kept_in_the_repository(repo):
    (repo.home / ".gitconfig").write_text("")
    assert project_git.state(str(repo.root))["identity"] is False
    _do(repo, project_git.set_identity, " Bo ", "bo@example.com")
    (repo.root / "a.txt").write_text("changed\n")
    _do(repo, project_git.commit, "Mine", None, _head(repo))
    assert repo.git("log", "-1", "--format=%an <%ae>") == "Bo <bo@example.com>"
    assert (repo.home / ".gitconfig").read_text() == ""


def test_undo_commit_keeps_the_changes(repo):
    (repo.root / "a.txt").write_text("changed\n")
    _do(repo, project_git.commit, "Oops\n\nBody", None, _head(repo))
    assert _do(repo, project_git.undo_commit, _head(repo)) == {"message": "Oops\n\nBody"}
    assert repo.git("status", "--porcelain") == "M  a.txt"
    _refused("shared", _do, repo, project_git.undo_commit, _head(repo))


def test_branches_are_listed_made_and_switched(repo):
    _remote(repo)
    repo.git("push", "-q", "origin", "main", "main:refs/heads/theirs")
    (repo.root / "a.txt").write_text("carried\n")
    switch = project_git.switch
    assert _do(repo, switch, "topic", create = True) == {"branch": "topic"}
    assert (repo.root / "a.txt").read_text() == "carried\n"
    repo.git("commit", "-qam", "Topic")
    (repo.root / "a.txt").write_text("in the way\n")
    assert _refused("overwrite", _do, repo, switch, "main").paths == ["a.txt"]
    repo.git("checkout", "-q", "a.txt")
    _do(repo, switch, "theirs", remote = "origin")
    listed = project_git.branches(str(repo.root))["branches"]
    assert [entry["name"] for entry in listed][0] == "theirs"
    assert {entry["name"] for entry in listed} == {"theirs", "main", "topic"}
    assert [e["name"] for e in project_git.branches(str(repo.root), "TOP")["branches"]] == ["topic"]
    for name in ("-f", "a b", "HEAD", "@{-1}", "x..y"):
        _refused("branch_name", _do, repo, switch, name, create = True)
    _refused("exists", _do, repo, switch, "main", create = True)
    _refused("changed", _do, repo, switch, "missing")


def test_an_ignored_file_is_never_overwritten(repo):
    _remote(repo)
    (repo.root / "config.json").write_text("theirs\n")
    repo.git("add", ".")
    repo.git("commit", "-qm", "Track it")
    repo.git("push", "-q", "origin", "main")
    repo.git("branch", "other")
    repo.git("reset", "-q", "--hard", "HEAD~1")
    repo.git("branch", "-q", "--set-upstream-to=origin/main")
    (repo.root / ".git" / "info" / "exclude").write_text("config.json\n")
    (repo.root / "config.json").write_text("mine\n")
    _refused("overwrite", _do, repo, project_git.switch, "other")
    _refused("overwrite", _do, repo, project_git.pull, "main")
    assert (repo.root / "config.json").read_text() == "mine\n"


def test_history_and_one_commit(repo):
    _remote(repo)
    repo.git("push", "-qu", "origin", "main")
    repo.git("mv", "b.txt", "moved.txt")
    (repo.root / "a.txt").write_text("one\nmore\n")
    (repo.root / ".ssh").mkdir()
    (repo.root / ".ssh" / "id").write_text("key\n")
    repo.git("add", "-A")
    repo.git("commit", "-qm", "Second")
    found = project_git.log(str(repo.root))
    assert [(c["subject"], c["author"], c["local"]) for c in found["commits"]] == [
        ("Second", "Ada", True),
        ("First", "Ada", False),
    ]
    assert found["more"] is False
    assert project_git.log(str(repo.root), skip = 1)["commits"][0]["subject"] == "First"
    changes = project_git.commit_changes(str(repo.root), _head(repo))["changes"]
    assert changes == [
        {"path": "a.txt", "status": "modified", "added": 1, "removed": 0},
        {"path": "moved.txt", "status": "renamed", "oldPath": "b.txt", "added": 0, "removed": 0},
    ]
    assert "+more" in project_git.commit_file_diff(str(repo.root), _head(repo), "a.txt")["diff"]
    first = found["commits"][1]["sha"]
    assert "+one" in project_git.commit_file_diff(str(repo.root), first, "a.txt")["diff"]
    with pytest.raises(project_git.ProjectPathError):
        project_git.commit_file_diff(str(repo.root), _head(repo), "b.txt")
    _refused("changed", project_git.commit_changes, str(repo.root), "f" * 40)


def test_a_draft_covers_every_file_within_its_budget(repo, monkeypatch):
    monkeypatch.setattr(project_git, "DRAFT_MAX_BYTES", 4096)
    (repo.root / "a.txt").write_text("x\n" * 5000)
    (repo.root / "b.txt").write_text("small change\n")
    (repo.root / "c.txt").write_text("c\n")
    text = project_git.draft(str(repo.root), ["a.txt", "b.txt", "c.txt"])
    assert "+small change" in text and "### a.txt (changed)" in text and "### c.txt (new)" in text
    assert len(text) < 5000


def test_a_worktree_is_made_beside_the_repository_and_removed_when_clean(repo):
    (repo.root / "a.txt").write_text("stays here\n")
    made = _do(repo, project_git.add_worktree, "feature/one")
    folder = Path(made["path"])
    assert folder.parent.name == "repo-worktrees" and folder.name == "feature-one"
    assert (folder / "a.txt").read_text() == "one\n"
    assert _do(repo, project_git.add_worktree, "feature/one") == {
        "path": made["path"],
        "created": False,
        "newBranch": False,
    }
    assert _refused("elsewhere", _do, repo, project_git.switch, "feature/one")
    entry = project_git.branches(str(repo.root), "feature")["branches"][0]
    assert os.path.realpath(entry["worktree"]) == made["path"]

    (folder / "a.txt").write_text("changed\n")
    with writing(str(folder)) as opened:
        assert opened.linked and project_git.state(str(folder))["worktree"]
        _refused("worktree_dirty", project_git.remove_worktree, opened)
        project_git.commit(opened, "Inside", None, project_git._status(opened).head)
        project_git.remove_worktree(opened)
    assert not folder.parent.exists()
    assert repo.git("log", "-1", "--format=%s", "feature/one") == "Inside"
    _refused("unsupported", _do, repo, project_git.remove_worktree)


def test_a_worktree_starts_where_its_branch_is(repo):
    _remote(repo)
    repo.git("commit", "-q", "--allow-empty", "-m", "Theirs")
    repo.git("push", "-q", "origin", "main:theirs", "main")
    repo.git("reset", "-q", "--hard", "HEAD~1")
    made = _do(repo, project_git.add_worktree, "theirs")
    assert repo.git("log", "-1", "--format=%s", cwd = made["path"]) == "Theirs"
    shutil.rmtree(made["path"])
    again = _do(repo, project_git.add_worktree, "theirs")
    assert again == {"path": made["path"], "created": True, "newBranch": False}
    assert (Path(again["path"]) / "a.txt").exists()


def _linked_project(env, repo, monkeypatch):  # noqa: F811
    monkeypatch.setattr(project_git, "PROTOCOLS", "file")
    for key in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(key, str(repo.home))
    repo.git("init", "-q", cwd = env.repo)
    repo.git("add", ".", cwd = env.repo)
    repo.git("commit", "-qm", "First", cwd = env.repo)
    st = os.stat(env.repo)
    studio_db.set_chat_project_working_folder("p1", str(env.repo), (st.st_dev, st.st_ino))


def test_only_the_owner_in_the_app_writes(env, repo, monkeypatch):  # noqa: F811
    _linked_project(env, repo, monkeypatch)
    state = routes.get_state("p1")
    assert state["writable"] and state["branch"] == "main"
    body = routes.CommitRequest(message = "x", head = state["head"])
    for account in (as_api_caller(OWNER), AccountContext("a" * 32, "alice")):
        with pytest.raises(HTTPException) as caught:
            run_as(account, lambda: routes.commit("p1", body))
        assert caught.value.status_code == 403
    (env.repo / "main.py").write_text("changed\n")
    monkeypatch.setitem(env.tools._workdir_calls, str(env.repo), [{}])
    with pytest.raises(HTTPException) as caught:
        routes.commit("p1", body)
    assert (caught.value.status_code, caught.value.detail["code"]) == (409, "tools_busy")
    env.tools._workdir_calls.clear()
    assert routes.commit("p1", body)["files"] == 1


def test_a_worktree_gets_its_own_project(env, repo, monkeypatch):  # noqa: F811
    _linked_project(env, repo, monkeypatch)
    studio_db.update_chat_project("p1", {"sandboxWorkingFolder": True, "instructions": "Be brief"})
    body = routes.WorktreeRequest(branch = "topic")
    made = routes.open_worktree("p1", body)
    assert made.name == "Repo (topic)" and made.instructions == "Be brief"
    assert made.sandboxWorkingFolder and made.workingFolderBranch == "topic"
    assert routes.open_worktree("p1", body).id == made.id
    after = routes.remove_worktree(made.id)
    assert after.workingFolder is None and not os.path.exists(made.workingFolder)
    with pytest.raises(HTTPException):
        routes.remove_worktree("p1")

    def refuse(path):
        raise HTTPException(status_code = 400, detail = "no")

    monkeypatch.setattr("routes.chat_history._checked_project_folder", refuse)
    with pytest.raises(HTTPException):
        routes.open_worktree("p1", routes.WorktreeRequest(branch = "again"))
    assert "again" not in repo.git("branch", cwd = env.repo)
