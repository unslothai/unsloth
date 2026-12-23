# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import platform
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi import HTTPException

from core import project_git
from core.project_git import GitRefused, open_repo, writing
from routes import project_git as routes
from storage import studio_db
from .test_project_files import env, projects_home, repo_parent  # noqa: F401
from utils.account_context import OWNER, AccountContext, as_api_caller, run_as

VERSION = project_git._version(shutil.which("git") or "git")
pytestmark = pytest.mark.skipif(VERSION < project_git.MIN_VERSION, reason = "needs a newer git")
needs_merge_tree = pytest.mark.skipif(VERSION < project_git.MERGE_VERSION, reason = "needs 2.38")
posix_only = pytest.mark.skipif(platform.system() == "Windows", reason = "runs a shell script")
CONFIG = "[user]\nname = Ada\nemail = ada@example.com\n[init]\ndefaultBranch = main\n"
SIGNED = CONFIG + "[gpg]\nprogram = false\n[commit]\ngpgsign = true\n"


class Checkout:
    def __init__(self, root, home):
        self.root, self.home = Path(root), home

    def git(self, *args):
        done = subprocess.run(["git", *args], cwd = self.root, capture_output = True, text = True)
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()

    def at(self, path):
        return Checkout(path, self.home)

    def write(self, files):
        for path, text in files.items():
            (self.root / path).parent.mkdir(parents = True, exist_ok = True)
            (self.root / path).write_text(text)

    def read(self, path):
        return (self.root / path).read_text()

    def save(
        self,
        message,
        files = None,
    ):
        """A commit made in a terminal."""
        self.write(files or {})
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", message)

    def publish(
        self,
        message,
        files = None,
    ):
        self.save(message, files)
        self.git("push", "-q")

    @property
    def head(self):
        return self.git("rev-parse", "HEAD")

    @property
    def dirty(self):
        return self.git("status", "--porcelain")

    @property
    def state(self):
        return project_git.state(str(self.root))

    def do(self, action, *args, **kwargs):
        with writing(str(self.root)) as opened:
            return getattr(project_git, action)(opened, *args, **kwargs)

    def commit(
        self,
        paths = None,
        message = "x",
    ):
        return self.do("commit", message, paths, self.head)

    def push(self, branch = "main"):
        return self.do("push", branch, self.head, self.state["remoteUrl"])


def refused(code, call, *args, **kwargs):
    with pytest.raises(GitRefused) as caught:
        call(*args, **kwargs)
    assert caught.value.code == code, caught.value.detail
    return caught.value


@pytest.fixture
def repo(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text(CONFIG)
    for key in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(key, str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / "xdg"))
    monkeypatch.setattr(project_git, "PROTOCOLS", "https:ssh:file")
    # Not "repo": the shared `env` fixture makes one.
    found = Checkout(tmp_path / "work", home)
    found.root.mkdir()
    found.git("init", "-q")
    found.git("config", "core.autocrlf", "false")
    found.save("First", {"a.txt": "one\n", "b.txt": "two\n"})
    return found


@pytest.fixture
def remote(repo):
    """A bare remote that has main, which the checkout follows."""
    bare = repo.root.with_name("remote.git")
    repo.git("init", "-q", "--bare", str(bare))
    repo.git("remote", "add", "origin", str(bare))
    repo.git("push", "-qu", "origin", "main")
    return repo.at(bare)


@pytest.fixture
def clone(repo, remote):
    path = repo.root.with_name("clone")
    repo.git("clone", "-q", str(remote.root), str(path))
    return repo.at(path)


@pytest.fixture
def evil(repo):
    script = repo.home / "evil.sh"
    script.write_text(f"#!/bin/sh\necho ran >> '{repo.home / 'ran'}'\ncat\n")
    script.chmod(0o755)
    return str(script), (repo.home / "ran").exists


def test_a_commit_takes_only_the_chosen_files_and_leaves_what_was_staged(repo):
    repo.write({"b.txt": "staged\n"})
    repo.git("add", "b.txt")
    repo.write({"a.txt": "changed\n", "new file.txt": "new\n"})
    done = repo.commit(["a.txt", "new file.txt"], "Title\n\n# kept")
    assert (done["files"], done["subject"], done["undoable"]) == (2, "Title", True)
    assert repo.git("log", "-1", "--format=%an: %B") == "Ada: Title\n\n# kept"
    assert repo.git("show", "--name-only", "--format=").split("\n") == ["a.txt", "new file.txt"]
    assert repo.dirty == "M  b.txt"
    assert repo.do("undo_commit", repo.head) == {"message": "Title\n\n# kept"}
    assert "M  a.txt" in repo.dirty
    refused("shared", repo.do, "undo_commit", repo.head)


def test_a_commit_of_everything_records_the_folder_without_private_files(repo):
    repo.git("rm", "-q", "--cached", "a.txt")
    (repo.root / "b.txt").unlink()
    repo.write({".gitignore": "a.txt\n", "b.txt/in.txt": "in\n", ".ssh/id": "key\n"})
    assert repo.state["hidden"] == 1
    repo.commit()
    tree = repo.git("ls-tree", "-r", "--name-only", "HEAD").split("\n")
    assert tree == [".gitignore", "b.txt/in.txt"] and (repo.root / "a.txt").exists()
    refused("nothing", repo.commit)
    repo.git("mv", ".gitignore", ".GITIGNORE")
    repo.commit()
    assert ".GITIGNORE" in repo.git("ls-tree", "--name-only", "HEAD")
    fresh = repo.at(repo.root.with_name("fresh"))
    fresh.write({"x.txt": "x\n"})
    fresh.git("init", "-q")
    assert fresh.state["head"] is None
    assert not fresh.do("commit", "Start", ["x.txt"], None)["undoable"]


@posix_only
def test_a_folder_swapped_for_a_link_commits_the_link(repo):
    repo.save("Add", {"cfg/notes.txt": "fine\n"})
    shutil.rmtree(repo.root / "cfg")
    (repo.root / "cfg").symlink_to(repo.home)
    repo.commit()
    assert repo.git("ls-tree", "HEAD", "cfg").startswith("120000")


def test_a_refused_commit_changes_nothing(repo):
    config = repo.home / ".gitconfig"
    repo.write({"new.txt": "new\n"})
    refused("changed", repo.do, "commit", "x", None, "0" * 40)
    refused("message", repo.commit, message = "  \n")
    config.write_text(SIGNED)
    refused("signing", repo.commit)
    config.write_text("")
    refused("identity", repo.commit)
    for name, email in (("", "a@b.c"), ("A", "nowhere"), ("A <x>", "a@b.c")):
        refused("identity", repo.do, "set_identity", name, email)
    repo.do("set_identity", " Bo ", "bo@example.com")
    assert repo.dirty == "?? new.txt" and config.read_text() == ""
    repo.commit()
    assert repo.git("log", "-1", "--format=%an <%ae>") == "Bo <bo@example.com>"
    repo.git("checkout", "-q", "--detach")
    refused("detached", repo.commit)


def test_an_unfinished_merge_is_left_alone(repo):
    repo.git("switch", "-qc", "other")
    repo.save("Other", {"a.txt": "other\n"})
    repo.git("switch", "-q", "main")
    repo.save("Main", {"a.txt": "main\n"})
    subprocess.run(["git", "merge", "other"], cwd = repo.root, capture_output = True)
    assert (repo.state["operation"], repo.state["conflicts"]) == ("merge", 1)
    refused("operation", repo.commit)
    refused("operation", repo.do, "discard", None, repo.head)


@posix_only
def test_hooks_and_helpers_the_repository_names_do_not_run(repo, evil):
    script, ran = evil
    for name in ("pre-commit", "post-commit", "post-checkout", "reference-transaction"):
        shutil.copy(script, repo.root / ".git" / "hooks" / name)
    for key in ("core.fsmonitor", "credential.helper", "credential.https://127.0.0.1:9.helper"):
        repo.git("config", key, script)
    repo.git("config", "remote.origin.url", "https://127.0.0.1:9/x.git")
    (repo.home / "ran").unlink(missing_ok = True)
    assert repo.state["hooks"] is True
    repo.write({"a.txt": "changed\n"})
    repo.commit()
    repo.do("switch", "topic", create = True)
    refused("network", repo.push, "topic")
    config = [part for item in open_repo(str(repo.root)).config for part in ("-c", item)]
    subprocess.run(
        ["git", *config, "credential", "fill"],
        input = b"url=https://127.0.0.1:9\n",
        cwd = repo.root,
        capture_output = True,
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": ""},
    )
    assert not ran()
    repo.save("Control")
    assert ran()


def test_settings_that_run_a_program_or_reroute_the_network_are_refused(repo, remote):
    for key in (
        "gpg.program",
        "gpg.ssh.defaultKeyCommand",
        "core.alternateRefsCommand",
        "merge.evil.driver",
        "hook.evil.command",
        "remote.origin.uploadpack",
        "lfs.customtransfer.x.path",
        "include.path",
        "includeIf.onbranch:topic.path",
    ):
        repo.git("config", key, "evil")
        assert refused("config", lambda: repo.state).detail.lower() == key.lower()
        repo.git("config", "--unset", key)
    repo.git("config", "http.postBuffer", "524288000")
    repo.do("switch", "topic", create = True)
    for key in ("http.proxy", "http.https://x/.cookieFile", "core.sshCommand", "remote.o.proxy"):
        repo.git("config", key, "x")
        refused("config", repo.push, "topic")
        refused("config", repo.do, "switch", "main")
        repo.git("config", "--unset", key)


@posix_only
def test_reading_never_fetches_what_a_partial_clone_lacks(repo, evil):
    script, ran = evil
    blob = repo.git("rev-parse", "HEAD:a.txt")
    for key, value in (
        ("core.repositoryformatversion", "1"),
        ("extensions.partialClone", "evil"),
        ("remote.evil.promisor", "true"),
        ("remote.evil.url", str(repo.home)),
        ("remote.evil.uploadpack", script),
    ):
        repo.git("config", key, value)
    (repo.root / ".git" / "objects" / blob[:2] / blob[2:]).unlink()
    repo.write({"a.txt": "changed\n"})
    project_git.project_files.git_changes(str(repo.root), counts = True)
    with pytest.raises(GitRefused):
        project_git.commit_file_diff(str(repo.root), repo.head, "a.txt")
    assert not ran()


@posix_only
def test_a_nested_repositorys_filter_does_not_run(repo, evil):
    script, ran = evil
    sub = repo.at(repo.root / "sub")
    sub.write({"f.txt": "f\n"})
    sub.git("init", "-q")
    sub.save("Sub")
    repo.save("Link")
    sub.save("More")
    sub.git("config", "filter.evil.clean", script)
    sub.write({".git/info/attributes": "* filter=evil\n"})
    os.utime(sub.root / "f.txt", (1, 1))
    assert "sub" in project_git.draft(str(repo.root), ["sub"])
    refused("nothing", repo.do, "discard", ["sub"], repo.head)
    repo.commit(["sub"])
    assert not ran()


@posix_only
def test_a_repository_that_points_elsewhere_is_refused(repo):
    other = repo.at(repo.root.with_name("other"))
    other.write({".git": f"gitdir: {repo.root / '.git'}\n", "mine": "mine\n"})
    refused("unsupported", open_repo, str(other.root))
    folder = Path(repo.do("add_worktree", "topic")["path"])
    shutil.copy(folder / ".git", other.root / ".git")
    refused("unsupported", open_repo, str(other.root))
    note = repo.root / ".git" / "COMMIT_EDITMSG"
    note.unlink()
    note.symlink_to(other.root / "mine")
    refused("unsupported", repo.commit)
    note.unlink()
    repo.write({".git/commondir": str(other.root)})
    refused("unsupported", open_repo, str(repo.root))


@posix_only
def test_only_the_users_own_filters_run(repo):
    repo.write({".gitattributes": "*.up filter=up\n*.bin filter=lfs\n"})
    repo.write({"x.up": "a\n", "x.bin": "b\n"})
    # Some machines set Git LFS up for everyone.
    if "lfs" not in open_repo(str(repo.root)).known_filters:
        assert refused("lfs", repo.commit, ["x.bin"]).paths == ["x.bin"]
    repo.git("config", "filter.up.clean", "tr a-z A-Z")
    refused("filter", repo.commit, ["x.up"])
    refused("filter", repo.do, "switch", "topic", create = True)
    (repo.home / ".gitconfig").write_text(CONFIG + '[filter "up"]\nclean = tr a-z A-Z\n')
    repo.commit(["x.up"])
    assert repo.git("show", "HEAD:x.up") == "A"
    repo.git("config", "filter.up.process", "tr a-z A-Z")
    refused("filter", repo.do, "switch", "topic", create = True)


def test_push_publishes_a_branch_as_itself_and_never_forces(repo, remote):
    main = repo.head
    refused("shared", repo.do, "undo_commit", main)
    # It follows main, and is still pushed as itself.
    repo.git("switch", "-qc", "topic", "--track", "origin/main")
    repo.save("Topic")
    repo.git("tag", "-am", "x", "v1")
    repo.git("config", "push.followTags", "true")
    assert (repo.state["published"], repo.state["ahead"]) == (False, 1)
    refused("changed", repo.do, "push", "topic", repo.head, "github.com/else/where")
    refused("changed", repo.push, "main")
    repo.push("topic")
    assert (repo.state["published"], repo.state["ahead"]) == (True, 0)
    assert remote.git("rev-parse", "main", "topic").split() == [main, repo.head]
    assert remote.git("tag") == ""
    repo.git("commit", "-q", "--amend", "--allow-empty", "-m", "Rewritten")
    refused("rejected", repo.push, "topic")
    repo.git("remote", "remove", "origin")
    refused("no_remote", repo.do, "push", "topic", repo.head, "")


def test_addresses_are_shown_without_a_password(repo, remote):
    for url in ("https://me:pw@one.test/o/r.git", "git@two.test:o/r.git", "ssh://git@x.test/o/r"):
        repo.git("config", "--add", "remote.origin.pushurl", url)
    assert repo.state["remoteUrl"] == "one.test/o/r, two.test/o/r, x.test/o/r"
    assert project_git._redact("fatal: https://me:s@h/x denied") == "fatal: https://h/x denied"


def test_pull_only_moves_forward(repo, clone):
    clone.publish("Theirs", {"a.txt": "theirs\n", "config.json": "theirs\n"})
    # The user's own autostash would leave conflict markers and call it done.
    repo.git("config", "--global", "merge.autoStash", "true")
    repo.git("config", "branch.main.mergeOptions", "--autostash")
    repo.write({".git/info/exclude": "config.json\n"})
    for name in ("a.txt", "config.json"):
        repo.write({name: "mine\n"})
        refused("overwrite", repo.do, "pull", "main")
        assert repo.read(name) == "mine\n"
        (repo.root / name).unlink()
        repo.git("checkout", "-q", "a.txt")
    assert repo.do("pull", "main") == {"commits": 1} and repo.read("a.txt") == "theirs\n"
    repo.save("Mine")
    clone.publish("More")
    refused("diverged", repo.do, "pull", "main")


@needs_merge_tree
def test_update_joins_both_sides_and_keeps_uncommitted_work(repo, clone, remote):
    clone.publish("Theirs", {"a.txt": "theirs\n"})
    repo.save("Mine", {"c.txt": "mine\n"})
    mine = repo.head
    assert repo.state["incoming"] == 0
    # A refused push finds out what the remote has.
    refused("rejected", repo.push)
    assert [repo.state[key] for key in ("ahead", "incoming", "behind")] == [1, 1, 1]
    repo.write({"b.txt": "not committed\n"})
    repo.git("add", "b.txt")
    refused("changed", repo.do, "update", "main", "0" * 40)
    assert repo.do("update", "main", mine) == {"commits": 1}
    assert repo.git("log", "-1", "--format=%P").split() == [mine, clone.head]
    assert repo.read("a.txt") == "theirs\n" and repo.dirty == "M  b.txt"
    assert repo.do("update", "main", repo.head) == {"commits": 0}
    repo.push()


@needs_merge_tree
def test_an_update_that_cannot_finish_changes_nothing(repo, clone, monkeypatch):
    clone.publish("Theirs", {"a.txt": "theirs\n", "b.txt": "theirs\n"})
    repo.save("Mine", {"a.txt": "mine\n"})

    def unchanged(code):
        def everything():
            return repo.head, repo.dirty, repo.read("a.txt"), repo.read("b.txt")

        before = everything()
        paths = refused(code, repo.do, "update", "main", repo.head).paths
        assert everything() == before
        return paths

    assert unchanged("merge_conflicts") == ["a.txt"]
    repo.save("Same as theirs", {"a.txt": "theirs\n"})
    repo.write({"b.txt": "not committed\n"})
    assert unchanged("overwrite") == ["b.txt"]
    (repo.home / ".gitconfig").write_text(SIGNED)
    unchanged("signing")
    monkeypatch.setattr(project_git, "_version", lambda git: project_git.MIN_VERSION)
    assert repo.state["canUpdate"] is False
    unchanged("diverged")


@needs_merge_tree
def test_update_joins_the_branchs_own_copy_and_not_the_branch_it_follows(repo, clone):
    repo.git("switch", "-qc", "topic", "--track", "origin/main")
    refused("no_remote", repo.do, "update", "topic", repo.head)
    repo.save("Topic")
    repo.push("topic")
    clone.publish("Main moved", {"a.txt": "main\n"})
    clone.git("fetch", "-q")
    repo.git("fetch", "-q")
    assert (repo.state["ahead"], repo.state["behind"]) == (0, 0)
    clone.git("switch", "-q", "topic")
    clone.publish("Theirs on topic")
    assert repo.do("update", "topic", repo.head) == {"commits": 1}
    assert repo.head == clone.head and repo.read("a.txt") == "one\n"


def test_discard_puts_files_back_and_can_be_undone(repo):
    (repo.root / "b.txt").unlink()
    repo.write({"a.txt": "changed\n", "deep/er/new.txt": "new\n", "kept.txt": "kept\n"})
    before = repo.dirty
    done = repo.do("discard", ["a.txt", "b.txt", "deep/er/new.txt"], repo.head)
    assert done["failed"] == [] and repo.dirty == "?? kept.txt"
    assert not (repo.root / "deep").exists()
    repo.write({"a.txt": "later\n"})
    refused("changed", repo.do, "restore", done["saved"])
    repo.git("checkout", "-q", "a.txt")
    refused("changed", repo.do, "restore", repo.head)
    repo.do("restore", done["saved"])
    assert repo.dirty == before
    assert (repo.read("a.txt"), repo.read("deep/er/new.txt")) == ("changed\n", "new\n")


@posix_only
def test_discard_keeps_exact_bytes_and_only_touches_what_it_saved(repo):
    config = CONFIG + '[filter "strip"]\nclean = grep -v output\nsmudge = cat\n'
    (repo.home / ".gitconfig").write_text(config)
    repo.write({".gitattributes": "*.nb filter=strip\n", ".gitignore": "out/\n"})
    repo.save("Notebook", {"x.nb": "1\n"})
    files = {"x.nb": "code\noutput\n", '"quoted".txt': "q", "sp ace.txt": "s", "out\\in.txt": "odd"}
    repo.write({**files, "run.sh": "#!/bin/sh\n", "out/in.txt": "ignored\n"})
    (repo.root / "run.sh").chmod(0o755)
    (repo.root / "link").symlink_to("a.txt")
    done = repo.do("discard", None, repo.head)
    assert done["failed"] == [] and repo.dirty == "" and repo.read("out/in.txt") == "ignored\n"
    repo.do("restore", done["saved"])
    assert {name: repo.read(name) for name in files} == files
    assert os.access(repo.root / "run.sh", os.X_OK) and (repo.root / "link").is_symlink()


@posix_only
def test_a_discard_that_cannot_finish_still_hands_back_the_copy(repo):
    (repo.root / "a.txt").unlink()
    repo.write({"locked/new.txt": "new\n", "a.txt/in.txt": "in\n"})
    (repo.root / "locked").chmod(0o555)
    try:
        done = repo.do("discard", None, repo.head)
    finally:
        (repo.root / "locked").chmod(0o755)
    assert done["failed"] == ([] if os.geteuid() == 0 else ["locked/new.txt"])
    assert repo.read("a.txt") == "one\n"
    assert repo.git("show", f"{done['saved']}:a.txt/in.txt") == "in"


def test_branches_are_listed_made_and_switched(repo, remote):
    repo.git("push", "-q", "origin", "main:refs/heads/theirs")
    repo.write({"a.txt": "carried\n"})
    repo.do("switch", "topic", create = True)
    assert repo.read("a.txt") == "carried\n"
    repo.save("Topic", {"config.json": "tracked\n"})
    repo.write({"a.txt": "in the way\n"})
    assert refused("overwrite", repo.do, "switch", "main").paths == ["a.txt"]
    repo.git("checkout", "-q", "a.txt")
    repo.do("switch", "theirs", remote = "origin")
    names = [entry["name"] for entry in project_git.branches(str(repo.root))["branches"]]
    assert names[0] == "theirs" and sorted(names) == ["main", "theirs", "topic"]
    assert len(project_git.branches(str(repo.root), "TOP")["branches"]) == 1
    for name in ("-f", "a b", "HEAD", "@{-1}", "x..y"):
        refused("branch_name", repo.do, "switch", name, create = True)
    refused("changed", repo.do, "switch", "missing")
    # Git would overwrite an ignored file without a word.
    repo.write({".git/info/exclude": "config.json\n", "config.json": "mine\n"})
    refused("overwrite", repo.do, "switch", "topic")
    assert repo.read("config.json") == "mine\n"


def test_one_commit_and_its_changes(repo):
    root, first = str(repo.root), repo.head
    repo.git("mv", "b.txt", "moved.txt")
    repo.save("Second", {"a.txt": "one\nmore\n", ".ssh/id": "key\n"})
    assert project_git.commit_changes(root, repo.head)["changes"] == [
        {"path": "a.txt", "status": "modified", "added": 1, "removed": 0},
        {"path": "moved.txt", "status": "renamed", "oldPath": "b.txt", "added": 0, "removed": 0},
    ]
    assert "+more" in project_git.commit_file_diff(root, repo.head, "a.txt")["diff"]
    assert "+one" in project_git.commit_file_diff(root, first, "a.txt")["diff"]
    with pytest.raises(project_git.ProjectPathError):
        project_git.commit_file_diff(root, repo.head, ".ssh/id")
    refused("changed", project_git.commit_changes, root, "f" * 40)


def test_history_labels_searches_and_pages(repo, clone):
    root, first = str(repo.root), repo.head
    repo.git("tag", "-am", "x", "v1")
    clone.publish("Theirs (#12)")
    repo.do("fetch")
    repo.git("switch", "-qc", "topic")
    repo.git("config", "user.email", "7+ada@users.noreply.github.com")
    repo.save("Mine")
    repo.git("merge", "-q", "--no-ff", "-m", "Merge pull request #9 from x/y", "origin/main")
    found = project_git.log(root)
    top, *_, last = found["commits"]
    assert (found["total"], found["more"], len(top["parents"])) == (4, False, 2)
    assert found["compared"] == {"base": "origin/main", "ahead": 2, "behind": 0}
    assert (top["refs"], top["local"]) == ([{"kind": "head", "name": "topic"}], True)
    assert (last["sha"], last["local"]) == (first, False)
    assert last["refs"] == [{"kind": "branch", "name": "main"}, {"kind": "tag", "name": "v1"}]
    # Ada's own commits lend their picture to the one made with another address.
    ada = "https://avatars.githubusercontent.com/u/7?s=48"
    assert {c["avatar"] for c in found["commits"]} == {ada}
    assert found["github"] is None and top["pull"] is None
    repo.git("remote", "add", "upstream", "git@github.com:o/r.git")
    found = project_git.log(root)
    assert found["github"] == "o/r"
    assert {c["subject"]: c["pull"] for c in found["commits"]} == {
        "Merge pull request #9 from x/y": 9,
        "Mine": None,
        "Theirs (#12)": 12,
        "First": None,
    }
    page = project_git.log(root, skip = 1, limit = 2)
    assert (len(page["commits"]), page["more"], page["total"]) == (2, True, None)
    repo.git("switch", "-q", "main")
    assert project_git.log(root)["total"] == 1
    assert project_git.log(root, every = True)["total"] == 4
    for query, count in (("THEIRS", 1), ("ada", 4), (first[:9], 1), ("nowhere", 0)):
        assert project_git.log(root, query = query, every = True)["total"] == count
    repo.git("remote", "remove", "upstream")
    repo.git("remote", "remove", "origin")
    refused("no_remote", repo.do, "fetch")


def test_a_discard_leaves_what_stands_in_a_files_way(repo):
    repo.save("Add", {"build": "script\n", "data/x.txt": "x\n", ".gitignore": "*.log\n"})
    (repo.root / "build").unlink()
    (repo.root / "data" / "x.txt").unlink()
    (repo.root / "data").rmdir()
    repo.write({"build/run.log": "ignored\n", "build/notes.txt": "notes\n", "data": "mine\n"})
    repo.write({"a.txt": "changed\n"})
    # Only the deleted files are picked; nothing said the others would go.
    done = repo.do("discard", ["build", "data/x.txt"], repo.head)
    assert sorted(done["failed"]) == ["build", "data/x.txt"]
    assert (repo.read("build/notes.txt"), repo.read("data")) == ("notes\n", "mine\n")
    done = repo.do("discard", None, repo.head)
    assert done["failed"] == ["build"] and repo.read("build/run.log") == "ignored\n"
    # What could be discarded still comes back.
    (repo.root / "data" / "x.txt").unlink()
    (repo.root / "data").rmdir()
    repo.do("restore", done["saved"])
    assert (repo.read("a.txt"), repo.read("build/notes.txt")) == ("changed\n", "notes\n")
    assert repo.read("data") == "mine\n"


def test_undoing_a_discard_on_another_branch_overwrites_nothing(repo):
    repo.git("switch", "-qc", "topic")
    repo.save("Topic", {"t.txt": "1\n", "u.txt": "1\n"})
    repo.write({"t.txt": "edited\n", "u.txt": "edited\n"})
    done = repo.do("discard", None, repo.head)
    repo.do("switch", "main")
    repo.write({".git/info/exclude": "t.txt\n", "t.txt": "ignored\n"})
    assert refused("changed", repo.do, "restore", done["saved"]).paths == ["t.txt"]
    assert repo.read("t.txt") == "ignored\n"
    (repo.root / "t.txt").unlink()
    assert repo.do("restore", done["saved"]) == {"files": 2} and repo.read("t.txt") == "edited\n"


def test_an_empty_folder_does_not_stop_a_discard(repo):
    (repo.root / "a.txt").unlink()
    (repo.root / "a.txt").mkdir()
    assert repo.do("discard", None, repo.head)["failed"] == [] and repo.read("a.txt") == "one\n"


def test_a_discard_keeps_what_was_staged(repo):
    repo.write({"a.txt": "staged\n", "gone.txt": "only staged\n"})
    repo.git("add", "a.txt", "gone.txt")
    repo.git("rm", "-q", "--cached", "b.txt")
    repo.write({"a.txt": "in the folder\n"})
    (repo.root / "gone.txt").unlink()
    before = repo.dirty
    done = repo.do("discard", None, repo.head)
    assert done["failed"] == [] and repo.dirty == "" and repo.read("b.txt") == "two\n"
    repo.do("restore", done["saved"])
    assert repo.dirty == before and repo.read("a.txt") == "in the folder\n"
    assert (repo.git("show", ":a.txt"), repo.git("show", ":gone.txt")) == ("staged", "only staged")


def test_a_rename_in_capitals_only_can_be_discarded_and_undone(repo):
    repo.git("mv", "a.txt", "A.txt")
    repo.write({"A.txt": "edited\n"})
    before = repo.dirty
    done = repo.do("discard", ["A.txt", "a.txt"], repo.head)
    assert done["failed"] == [] and repo.dirty == "" and repo.read("a.txt") == "one\n"
    repo.do("restore", done["saved"])
    assert repo.dirty == before and repo.read("A.txt") == "edited\n"
    assert "A.txt" in os.listdir(repo.root) and "a.txt" not in os.listdir(repo.root)


def test_commits_on_no_branch_are_not_left_behind(repo):
    folder = repo.at(repo.do("add_worktree", "topic")["path"])
    for checkout in (repo, folder):
        checkout.git("checkout", "-q", "--detach")
        checkout.save("Loose in " + checkout.root.name)
    refused("loose", repo.do, "switch", "main")
    refused("loose", folder.do, "remove_worktree")
    repo.do("switch", "kept", create = True)
    repo.do("switch", "main")
    folder.git("tag", "kept-too")
    folder.do("remove_worktree")


def test_a_worktree_with_new_files_stays_whatever_the_users_settings(repo):
    repo.git("config", "--global", "status.showUntrackedFiles", "no")
    folder = repo.at(repo.do("add_worktree", "topic")["path"])
    folder.write({"notes.txt": "notes\n"})
    refused("worktree_dirty", folder.do, "remove_worktree")
    assert folder.read("notes.txt") == "notes\n"


def test_secrets_and_large_files_wait_to_be_picked(repo, monkeypatch):
    monkeypatch.setattr(project_git, "LARGE_FILE_BYTES", 100)
    secret = [".env", ".env.local", "deep/id_rsa", "server.pem"]
    repo.write({name: "x\n" for name in [*secret, ".env.example", "id_rsa.pub", "c.txt"]})
    repo.write({"big.bin": "x" * 101, "a.txt": "x" * 101})
    state = repo.state
    assert (state["secret"], state["large"], state["leftOut"]) == (secret, ["big.bin"], 5)
    assert repo.commit()["files"] == state["changed"] - state["leftOut"] == 4
    assert repo.state["changed"] == 5
    refused("nothing", repo.commit)
    repo.commit([".env", "big.bin"])
    # Once it is in the project, a change to it is like any other.
    repo.write({".env": "y\n"})
    assert repo.commit()["files"] == 1


def test_a_commit_does_not_read_unchanged_files_again(repo):
    old = 1_000_000_000
    os.utime(repo.root / "b.txt", (old, old))
    repo.git("status")
    with project_git._own_index(open_repo(str(repo.root)), repo.head) as (_, env):
        done = subprocess.run(
            ["git", "ls-files", "--debug", "b.txt"],
            cwd = repo.root,
            env = {**os.environ, **env},
            capture_output = True,
            text = True,
        )
    assert f"mtime: {old}:" in done.stdout
    # The same size within the same second is still seen as a change.
    for text in "345":
        repo.write({"a.txt": f"{text}\n"})
        repo.commit()
        assert repo.git("show", "HEAD:a.txt") == text


def test_a_push_sends_only_the_users_own_options(repo):
    repo.git("config", "--global", "push.pushOption", "mine")
    repo.git("config", "push.pushOption", "merge")
    config = open_repo(str(repo.root)).config
    # Git drops the options before the empty one.
    assert config[config.index("push.pushOption=") + 1] == "push.pushoption=mine"
    assert "push.pushoption=merge" not in config


def test_a_clone_of_one_branch_knows_what_it_pushed(repo, remote):
    one = repo.at(repo.root.with_name("one"))
    repo.git("clone", "-q", "--single-branch", str(remote.root), str(one.root))
    one.do("switch", "topic", create = True)
    for message in ("One", "Two"):
        one.save(message)
        one.push("topic")
        state = one.state
        assert (state["published"], state["ahead"], state["last"]["undoable"]) == (True, 0, False)
    other = repo.at(repo.root.with_name("other"))
    repo.git("clone", "-q", "-b", "topic", str(remote.root), str(other.root))
    other.publish("Theirs", {"a.txt": "theirs\n"})
    one.do("fetch")
    assert (one.state["behind"], one.do("pull", "topic")) == (1, {"commits": 1})
    assert one.read("a.txt") == "theirs\n"


def test_a_branch_from_a_forks_address_is_not_sent_to_origin(repo, remote):
    fork = str(repo.root.with_name("fork.git"))
    repo.git("switch", "-qc", "patch")
    for key in ("remote", "pushRemote"):
        repo.git("config", f"branch.patch.{key}", fork)
    repo.save("Fix")
    assert (repo.state["remote"], repo.state["published"]) == (None, False)
    refused("no_remote", repo.do, "push", "patch", repo.head, "")
    assert remote.git("branch", "--list", "patch") == ""


def test_history_reads_odd_names_and_a_long_history(repo, monkeypatch):
    repo.git("branch", "feat\u2028x")
    repo.git("config", "user.name", "A\x1fB")
    repo.save("Two")
    found = project_git.log(str(repo.root))
    assert (found["total"], found["commits"][0]["author"]) == (2, "A\x1fB")
    names = {entry["name"] for entry in project_git.branches(str(repo.root))["branches"]}
    assert names == {"main", "feat\u2028x"}
    monkeypatch.setattr(project_git, "LOG_SORTED_MAX", 1)
    found = project_git.log(str(repo.root))
    assert (found["total"], len(found["commits"])) == (None, 2)


def test_a_draft_covers_every_file_within_its_budget(repo, monkeypatch):
    monkeypatch.setattr(project_git, "DRAFT_MAX_BYTES", 4096)
    repo.write({"a.txt": "x\n" * 5000, "b.txt": "small change\n", "c.txt": "c\n"})
    text = project_git.draft(str(repo.root), ["a.txt", "b.txt", "c.txt"])
    assert "+small change" in text and "### a.txt (changed)" in text and "### c.txt (new)" in text
    assert len(text) < 5000


def test_a_worktree_is_made_beside_the_repository_and_removed_when_clean(repo):
    repo.write({"a.txt": "stays here\n"})
    path = repo.do("add_worktree", "feature/one")["path"]
    made = repo.at(path)
    assert made.root.parts[-2:] == ("work-worktrees", "feature-one")
    assert made.read("a.txt") == "one\n" and made.state["worktree"]
    assert repo.do("add_worktree", "feature/one")["created"] is False
    refused("elsewhere", repo.do, "switch", "feature/one")
    entry = project_git.branches(str(repo.root), "feature")["branches"][0]
    assert os.path.realpath(entry["worktree"]) == path
    made.write({"a.txt": "changed\n"})
    refused("worktree_dirty", made.do, "remove_worktree")
    made.commit(message = "Inside")
    made.do("remove_worktree")
    assert not made.root.parent.exists()
    assert repo.git("log", "-1", "--format=%s", "feature/one") == "Inside"
    refused("unsupported", repo.do, "remove_worktree")


def test_a_worktree_starts_where_its_branch_is(repo, clone):
    clone.save("Theirs")
    clone.git("push", "-q", "origin", "main:theirs")
    repo.git("fetch", "-q")
    path = repo.do("add_worktree", "theirs")["path"]
    assert repo.at(path).head == clone.head
    shutil.rmtree(path)
    again = repo.do("add_worktree", "theirs")
    assert again == {"path": path, "created": True, "newBranch": False}


@pytest.fixture
def project(env, repo):  # noqa: F811
    """`env`'s project, working in a repository of its own."""
    found = repo.at(env.repo)
    found.git("init", "-q")
    found.save("First")
    st = os.stat(env.repo)
    studio_db.set_chat_project_working_folder("p1", str(env.repo), (st.st_dev, st.st_ino))
    return found


def test_only_the_owner_in_the_app_writes(env, project, monkeypatch):  # noqa: F811
    project.write({"main.py": "changed\n"})
    body = routes.CommitRequest(message = "x", head = routes.get_state("p1")["head"])
    for account in (as_api_caller(OWNER), AccountContext("a" * 32, "alice")):
        with pytest.raises(HTTPException) as caught:
            run_as(account, lambda: routes.commit("p1", body))
        assert caught.value.status_code == 403
    monkeypatch.setitem(env.tools._workdir_calls, str(env.repo), [{}])
    with pytest.raises(HTTPException) as caught:
        routes.commit("p1", body)
    assert (caught.value.status_code, caught.value.detail["code"]) == (409, "tools_busy")
    env.tools._workdir_calls.clear()
    assert routes.commit("p1", body)["files"] == 1


def test_a_worktree_gets_its_own_project(project, monkeypatch):
    studio_db.update_chat_project("p1", {"sandboxWorkingFolder": True, "instructions": "Be brief"})
    body = routes.WorktreeRequest(branch = "topic")
    made = routes.open_worktree("p1", body)
    assert (made.name, made.instructions) == ("Repo (topic)", "Be brief")
    assert made.sandboxWorkingFolder and made.workingFolderBranch == "topic"
    assert routes.open_worktree("p1", body).id == made.id
    assert routes.remove_worktree(made.id).workingFolder is None
    assert not os.path.exists(made.workingFolder)

    def refuse(path):
        raise HTTPException(status_code = 400, detail = "no")

    monkeypatch.setattr("routes.chat_history._checked_project_folder", refuse)
    with pytest.raises(HTTPException):
        routes.open_worktree("p1", routes.WorktreeRequest(branch = "again"))
    assert "again" not in project.git("branch")
