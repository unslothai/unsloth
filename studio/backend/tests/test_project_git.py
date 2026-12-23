# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import functools
import os
import platform
import shutil
import subprocess
import threading
from pathlib import Path

import pytest
from fastapi import HTTPException

from core import project_git
from core.project_git import GitRefused, ProjectPathError, open_repo, writing
from routes import project_git as routes
from state import active_generations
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
        self.root, self.home, self.path = Path(root), home, str(root)

    def __getattr__(self, action):
        return functools.partial(self.do, action)

    def do(self, action, *args, **kwargs):
        with writing(self.path) as opened:
            return getattr(project_git, action)(opened, *args, **kwargs)

    def git(self, *args, **env):
        env = {**os.environ, **env}
        done = subprocess.run(["git", *args], cwd = self.root, env = env, capture_output = True)
        assert done.returncode == 0, done.stderr
        return done.stdout.decode().strip()

    def drop(self, *paths):
        for path in paths:
            (self.root / path).unlink()

    def at(self, path):
        return Checkout(path, self.home)

    def beside(self, name, *clone):
        made = self.at(self.root.with_name(name))
        if clone:
            self.git("clone", "-q", *clone, made.path)
        return made

    def write(self, files):
        for path, text in files.items():
            (self.root / path).parent.mkdir(parents = True, exist_ok = True)
            (self.root / path).write_text(text)

    def read(self, *paths):
        return [(self.root / path).read_text().strip() for path in paths]

    def save(self, message, **files):
        self.write({name.replace("_", "."): text for name, text in files.items()})
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", message)

    def publish(self, message, **files):
        self.save(message, **files)
        self.git("push", "-q")

    head = property(lambda self: self.git("rev-parse", "HEAD"))
    dirty = property(lambda self: self.git("status", "--porcelain"))
    state = property(lambda self: project_git.state(self.path))

    def commit(self, *paths, **kwargs):
        message = kwargs.get("message", "x")
        return self.do("commit", message, list(paths) or None, self.head)

    def discard(self, *paths):
        return self.do("discard", list(paths) or None, self.head)

    def round_trip(self, *paths, clean):
        before = self.dirty
        done = self.discard(*paths)
        assert done["failed"] == [] and self.dirty == "" and clean()
        self.restore(done["saved"])
        assert self.dirty == before

    def push(self, branch = "main"):
        return self.do("push", branch, self.head, self.state["remoteUrl"])


def refused(code, call, *args, **kwargs):
    with pytest.raises(GitRefused) as caught:
        call(*args, **kwargs)
    assert caught.value.code == code, caught.value.detail
    return caught.value.paths


@pytest.fixture
def repo(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text(CONFIG)
    for key in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(key, str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / "xdg"))
    monkeypatch.setattr(project_git, "PROTOCOLS", "https:ssh:file")
    found = Checkout(tmp_path / "work", home)
    found.root.mkdir()
    found.git("init", "-q")
    found.git("config", "core.autocrlf", "false")
    found.save("First", a_txt = "one\n", b_txt = "two\n")
    return found


@pytest.fixture
def remote(repo):
    bare = repo.beside("remote.git")
    repo.git("init", "-q", "--bare", bare.path)
    repo.git("remote", "add", "origin", bare.path)
    repo.git("push", "-qu", "origin", "main")
    return bare


@pytest.fixture
def clone(repo, remote):
    return repo.beside("clone", remote.path)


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
    done = repo.commit("a.txt", "new file.txt", message = "Title\n\n# kept")
    assert (done["files"], done["subject"], done["undoable"]) == (2, "Title", True)
    assert repo.git("show", "--name-only", "--format=").split("\n") == ["a.txt", "new file.txt"]
    assert repo.dirty == "M  b.txt"
    assert repo.undo_commit(repo.head) == {"message": "Title\n\n# kept"}
    assert "M  a.txt" in repo.dirty
    refused("shared", repo.undo_commit, repo.head)


def test_a_commit_of_everything_records_the_folder_without_private_files(repo):
    repo.git("rm", "-q", "--cached", "a.txt")
    repo.drop("b.txt")
    repo.write({".gitignore": "a.txt\n", "b.txt/in.txt": "in\n", ".ssh/id": "key\n"})
    assert repo.state["hidden"] == 1
    repo.commit()
    tree = repo.git("ls-tree", "-r", "--name-only", "HEAD").split("\n")
    assert tree == [".gitignore", "b.txt/in.txt"] and repo.read("a.txt")
    refused("nothing", repo.commit)
    fresh = repo.beside("fresh")
    fresh.write({"x.txt": "x\n"})
    fresh.git("init", "-q")
    assert fresh.state["head"] is None
    assert not fresh.do("commit", "Start", ["x.txt"], None)["undoable"]


def test_secrets_and_large_files_wait_to_be_picked(repo, monkeypatch):
    monkeypatch.setattr(project_git, "LARGE_FILE_BYTES", 100)
    secret = [".env", ".env.local", "deep/id_rsa", "server.pem"]
    repo.write(dict.fromkeys([*secret, ".env.example", "id_rsa.pub"], "x\n"))
    repo.write(dict.fromkeys(["big.bin", "a.txt"], "x" * 101))
    state = repo.state
    assert (state["secret"], state["large"], state["leftOut"]) == (secret, ["big.bin"], 5)
    assert repo.commit()["files"] == state["changed"] - 5 == 3
    refused("nothing", repo.commit)
    repo.commit(".env", "big.bin")
    repo.write({".env": "y\n"})
    assert repo.commit()["files"] == 1
    repo.git("mv", "b.txt", "b.pem")
    assert repo.state["leftOut"] == 3 + 2
    refused("nothing", repo.commit)


def test_a_commit_does_not_read_unchanged_files_again(repo):
    os.utime(repo.root / "b.txt", (10**9, 10**9))
    repo.git("status")
    with project_git._own_index(open_repo(repo.path), repo.head) as (_, env):
        assert "mtime: 1000000000:" in repo.git("ls-files", "--debug", "b.txt", **env)
    for text in "345":
        repo.write({"a.txt": text})
        repo.commit()
        assert repo.git("show", "HEAD:a.txt") == text


def test_a_refused_commit_changes_nothing(repo):
    config = repo.home / ".gitconfig"
    repo.write({"new.txt": "new\n"})
    refused("changed", repo.do, "commit", "x", None, "0" * 40)
    refused("message", repo.commit, message = "  \n")
    for text, code in ((SIGNED, "signing"), ("", "identity")):
        config.write_text(text)
        refused(code, repo.commit)
    for name, email in (("", "a@b.c"), ("A", "nowhere"), ("A <x>", "a@b.c")):
        refused("identity", repo.set_identity, name, email)
    repo.set_identity(" Bo ", "bo@example.com")
    assert repo.dirty == "?? new.txt" and config.read_text() == ""
    repo.commit()
    assert repo.git("log", "-1", "--format=%an <%ae>") == "Bo <bo@example.com>"
    repo.git("checkout", "-q", "--detach")
    refused("detached", repo.commit)
    repo.git("switch", "-qc", "other")
    repo.save("Other", a_txt = "other\n")
    repo.git("switch", "-q", "main")
    repo.save("Main", a_txt = "main\n")
    subprocess.run(["git", "merge", "other"], cwd = repo.root, capture_output = True)
    assert (repo.state["operation"], repo.state["conflicts"]) == ("merge", 1)
    refused("operation", repo.commit)
    refused("operation", repo.discard)
    repo.drop(".git/MERGE_HEAD")
    refused("conflicts", repo.commit)


@posix_only
def test_hooks_the_repository_has_do_not_run(repo, evil):
    script, ran = evil
    for name in ("pre-commit", "post-commit", "post-checkout", "reference-transaction"):
        shutil.copy(script, repo.root / ".git" / "hooks" / name)
    repo.git("config", "core.fsmonitor", script)
    repo.git("config", "remote.origin.url", "https://127.0.0.1:9/x.git")
    (repo.home / "ran").unlink(missing_ok = True)
    assert repo.state["hooks"] is True
    repo.write({"a.txt": "changed\n"})
    repo.commit()
    repo.switch("topic", create = True)
    refused("network", repo.push, "topic")
    assert not ran()
    repo.save("Control")
    assert ran()


RUNS_PROGRAM = """gpg.program gpg.ssh.defaultKeyCommand core.alternateRefsCommand merge.evil.driver
hook.evil.command remote.origin.uploadpack lfs.customtransfer.x.path include.path
includeIf.onbranch:topic.path"""


def test_settings_that_run_a_program_or_reroute_the_network_are_refused(repo, remote):
    for key in RUNS_PROGRAM.split():
        repo.git("config", key, "evil")
        refused("config", lambda: repo.state)
        repo.git("config", "--unset", key)
    repo.git("config", "http.postBuffer", "524288000")
    repo.switch("topic", create = True)
    for key in ("http.proxy", "http.https://x/.cookieFile", "core.sshCommand", "remote.o.proxy"):
        repo.git("config", key, "x")
        refused("config", repo.push, "topic")
        refused("config", repo.switch, "main")
        repo.git("config", "--unset", key)
    for key in ("push.pushOption", "credential.helper"):
        repo.git("config", "--global", key, "mine")
        repo.git("config", key, "theirs")
        config = open_repo(repo.path).config
        cleared = config.index(f"{key}=")
        assert any(entry.endswith("=mine") for entry in config[cleared:])
        assert not any("theirs" in entry for entry in config)
    for url in ("https://me:pw@one.test/o/r.git", "git@two.test:o/r.git", "ssh://git@x.test/o/r"):
        repo.git("config", "--add", "remote.origin.pushurl", url)
    assert repo.state["remoteUrl"] == "one.test/o/r, two.test/o/r, x.test/o/r"
    for url, host in (
        ("https://evil.test?@github.com/o/r", "evil.test?@github.com/o/r"),
        ("https://evil.test#@github.com/o/r", "evil.test#@github.com/o/r"),
        ("ssh://evil.test%2Fx@github.com/o/r", "evil.test/x@github.com/o/r"),
        ("ssh://github.com?x@evil.test/o/r", "evil.test/o/r"),
    ):
        repo.git("config", "--replace-all", "remote.origin.pushurl", url)
        assert repo.state["remoteUrl"] == host
    assert project_git._redact("fatal: https://me:s@h/x denied") == "fatal: https://h/x denied"


@posix_only
def test_reading_never_fetches_what_a_partial_clone_lacks(repo, evil):
    script, ran = evil
    blob = repo.git("rev-parse", "HEAD:a.txt")
    repo.git("config", "core.repositoryformatversion", "1")
    repo.git("config", "extensions.partialClone", "evil")
    for key, value in (("promisor", "true"), ("url", str(repo.home)), ("uploadpack", script)):
        repo.git("config", f"remote.evil.{key}", value)
    (repo.root / ".git" / "objects" / blob[:2] / blob[2:]).unlink()
    repo.write({"a.txt": "changed\n"})
    project_git.project_files.git_changes(repo.path, counts = True)
    with pytest.raises(GitRefused):
        project_git.commit_file_diff(repo.path, repo.head, "a.txt")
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
    assert "sub" in project_git.draft(repo.path, ["sub"])
    refused("nothing", repo.discard, "sub")
    repo.commit("sub")
    assert not ran()


@posix_only
def test_a_repository_that_points_elsewhere_is_refused(repo):
    other = repo.beside("other")
    other.write({".git": f"gitdir: {repo.root / '.git'}\n", "mine": "mine\n"})
    refused("unsupported", open_repo, other.path)
    shutil.copy(Path(repo.add_worktree("topic")["path"]) / ".git", other.root / ".git")
    refused("unsupported", open_repo, other.path)
    note = repo.root / ".git" / "COMMIT_EDITMSG"
    note.unlink()
    note.symlink_to(other.root / "mine")
    refused("unsupported", repo.commit)
    note.unlink()
    repo.switch("objects/x", create = True)
    history = repo.root / ".git/logs/refs/heads/objects/x"
    history.unlink()
    history.symlink_to(other.root / "mine")
    refused("unsupported", repo.commit)
    assert other.read("mine") == ["mine"]
    repo.write({".git/commondir": other.path})
    refused("unsupported", open_repo, repo.path)


@posix_only
def test_only_the_users_own_filters_run(repo):
    repo.write(
        {".gitattributes": "*.up filter=up\n*.bin filter=lfs\n", "x.up": "a\n", "x.bin": "b\n"}
    )
    if "lfs" not in open_repo(repo.path).known_filters:
        assert refused("lfs", repo.commit, "x.bin") == ["x.bin"]
    repo.git("config", "filter.up.clean", "tr a-z A-Z")
    refused("filter", repo.commit, "x.up")
    refused("filter", repo.switch, "topic", create = True)
    (repo.home / ".gitconfig").write_text(CONFIG + '[filter "up"]\nclean = tr a-z A-Z\n')
    repo.commit("x.up")
    assert repo.git("show", "HEAD:x.up") == "A"
    repo.git("config", "filter.up.process", "tr a-z A-Z")
    refused("filter", repo.switch, "topic", create = True)


def test_push_publishes_a_branch_as_itself_and_never_forces(repo, remote):
    main = repo.head
    refused("shared", repo.undo_commit, main)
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
    repo.git("config", "branch.topic.pushRemote", "https://x.test/fork")
    assert repo.state["remote"] is None
    refused("no_remote", repo.do, "push", "topic", repo.head, "")


def test_a_clone_of_one_branch_knows_what_it_pushed(repo, remote):
    one = repo.beside("one", "--single-branch", remote.path)
    one.switch("topic", create = True)
    for message in ("One", "Two"):
        one.save(message)
        one.push("topic")
        state = one.state
        assert (state["published"], state["ahead"], state["last"]["undoable"]) == (True, 0, False)
    repo.beside("other", "-b", "topic", remote.path).publish("Theirs", a_txt = "theirs\n")
    one.fetch()
    assert one.state["behind"] == 1 and one.pull("topic") == {"commits": 1}


def test_pull_only_moves_forward(repo, clone):
    clone.publish("Theirs", a_txt = "theirs\n", config_json = "theirs\n")
    repo.git("config", "--global", "merge.autoStash", "true")
    repo.git("config", "branch.main.mergeOptions", "--autostash")
    repo.write({".git/info/exclude": "config.json\n"})
    for name in ("a.txt", "config.json"):
        repo.write({name: "mine\n"})
        refused("overwrite", repo.pull, "main")
        assert repo.read(name) == ["mine"]
        (repo.root / name).unlink()
        repo.git("checkout", "-q", "a.txt")
    assert repo.pull("main") == {"commits": 1} and repo.read("a.txt") == ["theirs"]
    repo.save("Mine")
    clone.publish("More")
    refused("diverged", repo.pull, "main")


@needs_merge_tree
def test_update_joins_both_sides_and_keeps_uncommitted_work(repo, clone):
    clone.publish("Theirs", a_txt = "theirs\n")
    repo.save("Mine", c_txt = "mine\n")
    mine = repo.head
    refused("rejected", repo.push)
    assert [repo.state[key] for key in ("ahead", "incoming", "behind")] == [1, 1, 1]
    repo.write({"b.txt": "not committed\n"})
    repo.git("add", "b.txt")
    refused("changed", repo.update, "main", "0" * 40)
    assert repo.update("main", mine) == {"commits": 1}
    assert repo.git("log", "-1", "--format=%P").split() == [mine, clone.head]
    assert repo.read("a.txt") == ["theirs"] and repo.dirty == "M  b.txt"
    assert repo.update("main", repo.head) == {"commits": 0}
    repo.push()


@needs_merge_tree
def test_an_update_that_cannot_finish_changes_nothing(repo, clone, monkeypatch):
    clone.publish("Theirs", a_txt = "theirs\n", b_txt = "theirs\n")
    repo.save("Mine", a_txt = "mine\n")

    def unchanged(code):
        before = repo.head, repo.dirty, repo.read("a.txt", "b.txt")
        paths = refused(code, repo.update, "main", repo.head)
        assert (repo.head, repo.dirty, repo.read("a.txt", "b.txt")) == before
        return paths

    assert unchanged("merge_conflicts") == ["a.txt"]
    repo.save("Same as theirs", a_txt = "theirs\n")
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
    refused("no_remote", repo.update, "topic", repo.head)
    repo.save("Topic")
    repo.push("topic")
    clone.publish("Main moved", a_txt = "main\n")
    clone.git("fetch", "-q")
    repo.git("fetch", "-q")
    assert (repo.state["ahead"], repo.state["behind"]) == (0, 0)
    clone.git("switch", "-q", "topic")
    clone.publish("Theirs on topic")
    assert repo.update("topic", repo.head) == {"commits": 1}
    assert repo.head == clone.head and repo.read("a.txt") == ["one"]


@needs_merge_tree
def test_update_does_not_bring_back_what_the_remote_dropped(repo, clone):
    repo.publish("Leak", key_txt = "secret\n")
    clone.save("Without it")
    clone.git("push", "-qf")
    for message in (None, "Mine"):
        if message:
            repo.save(message)
        repo.fetch()
        assert repo.state["rewritten"] is True
        refused("rewritten", repo.update, "main", repo.head)
    repo.git("reset", "-q", "--hard", "origin/main")
    repo.save("Mine again")
    clone.publish("Theirs")
    repo.fetch()
    assert repo.state["rewritten"] is False and repo.update("main", repo.head) == {"commits": 1}


def test_a_fetch_forgets_branches_the_remote_no_longer_has(repo, remote):
    repo.git("push", "-q", "origin", "main:fix", "main:gone")
    repo.git("branch", "mine")
    remote.git("branch", "-D", "fix", "gone")
    remote.git("branch", "fix/one", "main")
    repo.fetch()
    names = [entry["name"] for entry in project_git.branches(repo.path)["branches"]]
    assert sorted(names) == ["main", "mine", "origin/fix/one"]
    repo.git("config", "remote.origin.fetch", "+refs/heads/fix/*:refs/heads/fix/*")
    repo.git("branch", "fix/local")
    repo.fetch()
    assert "fix/local" in repo.git("branch")


def test_a_refusal_names_the_real_cause(repo):
    repo.git("branch", "feature")
    refused("taken", repo.switch, "feature/one", create = True)
    for text, code, paths in (
        ('error: open("a b.txt"): Permission denied', "unreadable", ["a b.txt"]),
        ("fatal: Unable to create '/x/index.lock': Permission denied", "unreadable", []),
        ("fatal: Unable to create '/x/index.lock': File exists.", "busy", []),
        ("git@github.com: Permission denied (publickey).", "auth", []),
    ):
        found = project_git._refusal(text)
        assert (found.code, found.paths) == (code, paths)
    rules = (
        "remote: GH013: No.   \nremote: \nremote: - Use a pull request.\n ! [remote rejected] main"
    )
    found = project_git._refusal(rules)
    assert (found.code, found.detail) == ("remote_rules", "GH013: No.\n- Use a pull request.")
    assert project_git._refusal(" ! [remote rejected] a (no)").detail == "[remote rejected] a (no)"


def test_an_undo_reads_every_file_at_once(repo, monkeypatch):
    files = {"a.txt": "same", "b.txt": "same", "empty.txt": ""}
    repo.write(files)
    saved = repo.discard()["saved"]
    calls, run = [], project_git._run
    monkeypatch.setattr(
        project_git, "_run", lambda r, *a, **k: calls.append(a[0]) or run(r, *a, **k)
    )
    repo.restore(saved)
    assert repo.read(*files) == [*files.values()] and calls.count("cat-file") == 1


def test_discard_puts_files_back_and_can_be_undone(repo):
    repo.write({"a.txt": "staged\n", "gone.txt": "only staged\n"})
    repo.git("add", "a.txt", "gone.txt")
    repo.git("rm", "-q", "--cached", "b.txt")
    repo.drop("gone.txt")
    repo.write({"a.txt": "changed\n", "deep/er/new.txt": "new\n"})
    repo.round_trip(
        clean = lambda: repo.read("b.txt") == ["two"] and not (repo.root / "deep").exists()
    )
    assert repo.read("a.txt", "deep/er/new.txt") == ["changed", "new"]
    assert (repo.git("show", ":a.txt"), repo.git("show", ":gone.txt")) == ("staged", "only staged")
    saved = repo.discard("a.txt")["saved"]
    assert "a.txt" not in repo.dirty and "deep" in repo.dirty
    repo.write({"a.txt": "later\n"})
    refused("changed", repo.restore, saved)
    refused("changed", repo.restore, repo.head)


@posix_only
def test_discard_keeps_exact_bytes_and_only_touches_what_it_saved(repo):
    config = CONFIG + '[filter "strip"]\nclean = grep -v output\nsmudge = cat\n'
    (repo.home / ".gitconfig").write_text(config)
    repo.write({".gitattributes": "*.nb filter=strip\n", ".gitignore": "out/\n", "cfg/y": "y\n"})
    repo.save("Notebook", x_nb = "1\n")
    files = {"x.nb": "code\noutput", '"quoted".txt': "q", "sp ace.txt": "s", "out\\in.txt": "odd"}
    repo.write({**files, "run.sh": "#!/bin/sh\n", "out/in.txt": "ignored\n"})
    (repo.root / "run.sh").chmod(0o755)
    (repo.root / "link").symlink_to("a.txt")
    shutil.rmtree(repo.root / "cfg")
    (repo.root / "cfg").symlink_to(repo.home)
    repo.round_trip(clean = lambda: repo.read("out/in.txt") == ["ignored"])
    assert repo.read(*files) == [*files.values()]
    assert os.access(repo.root / "run.sh", os.X_OK) and (repo.root / "link").is_symlink()
    repo.commit()
    assert repo.git("ls-tree", "HEAD", "cfg").startswith("120000")


@posix_only
@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason = "root can write it")
def test_a_discard_that_cannot_finish_can_still_be_undone(repo):
    repo.write({"locked/new.txt": "new\n", "a.txt": "changed\n"})
    (repo.root / "locked").chmod(0o555)
    done = repo.discard()
    (repo.root / "locked").chmod(0o755)
    assert done["failed"] == ["locked/new.txt"] and repo.read("a.txt") == ["one"]
    assert repo.restore(done["saved"]) == {"files": 1} and repo.read("a.txt") == ["changed"]


def test_a_discard_leaves_what_stands_in_a_files_way(repo):
    repo.write({"build": "script\n", "data/x.txt": "x\n", ".gitignore": "*.log\n"})
    repo.save("Add")
    shutil.rmtree(repo.root / "data")
    repo.drop("build", "a.txt")
    (repo.root / "a.txt").mkdir()
    repo.write({"build/run.log": "ignored\n", "build/notes.txt": "notes\n", "data": "mine\n"})
    assert sorted(repo.discard("build", "data/x.txt")["failed"]) == ["build", "data/x.txt"]
    assert repo.read("build/notes.txt", "data") == ["notes", "mine"]
    done = repo.discard()
    assert done["failed"] == ["build"]
    assert repo.read("build/run.log", "a.txt", "data/x.txt") == ["ignored", "one", "x"]
    repo.write({"data/later.txt": "later\n"})
    refused("changed", repo.restore, done["saved"])
    repo.drop("data/later.txt")
    repo.restore(done["saved"])
    assert repo.read("build/notes.txt", "data") == ["notes", "mine"]


def test_undoing_a_discard_only_changes_files_that_have_not_moved_on(repo):
    repo.git("switch", "-qc", "topic")
    repo.save("Topic", a_txt = "topic\n", t_txt = "1\n")
    repo.write({"a.txt": "staged\n"})
    repo.git("add", "a.txt")
    repo.write({"a.txt": "topic\n"})
    saved = repo.discard()["saved"]
    repo.switch("main")
    assert refused("changed", repo.restore, saved) == ["a.txt"] and repo.dirty == ""
    repo.switch("topic")
    repo.write({"a.txt": "edited\n", "t.txt": "edited\n"})
    saved = repo.discard()["saved"]
    repo.switch("main")
    repo.write({".git/info/exclude": "t.txt\n", "t.txt": "ignored\n"})
    assert sorted(refused("changed", repo.restore, saved)) == ["a.txt", "t.txt"]
    assert repo.read("a.txt", "t.txt") == ["one", "ignored"]
    repo.drop("t.txt")
    repo.switch("topic")
    repo.save("Another file", b_txt = "later\n")
    assert repo.restore(saved) == {"files": 2}
    assert repo.read("a.txt", "t.txt") == ["edited", "edited"]


def test_a_rename_in_capitals_only_is_committed_discarded_and_undone(repo):
    repo.git("mv", "a.txt", "A.txt")
    repo.write({"A.txt": "edited\n"})
    repo.round_trip("A.txt", "a.txt", clean = lambda: repo.read("a.txt") == ["one"])
    assert repo.read("A.txt") == ["edited"] and "a.txt" not in os.listdir(repo.root)
    repo.commit()
    assert repo.git("ls-tree", "--name-only", "HEAD").split() == ["A.txt", "b.txt"]


def test_branches_are_listed_made_and_switched(repo, remote):
    repo.git("push", "-q", "origin", "main:refs/heads/theirs")
    repo.write({"a.txt": "carried\n"})
    repo.switch("topic", create = True)
    repo.save("Topic", config_json = "tracked\n")
    assert repo.git("show", "HEAD:a.txt") == "carried"
    repo.write({"a.txt": "in the way\n"})
    assert refused("overwrite", repo.switch, "main") == ["a.txt"]
    repo.git("checkout", "-q", "a.txt")
    repo.switch("theirs", remote = "origin")
    names = [entry["name"] for entry in project_git.branches(repo.path)["branches"]]
    assert names[0] == "theirs" and sorted(names) == ["main", "theirs", "topic"]
    assert len(project_git.branches(repo.path, "TOP")["branches"]) == 1
    for name in ("-f", "a b", "HEAD", "@{-1}", "x..y"):
        refused("branch_name", repo.switch, name, create = True)
    refused("changed", repo.switch, "missing")
    repo.write({".git/info/exclude": "config.json\n", "config.json": "mine\n"})
    refused("overwrite", repo.switch, "topic")
    assert repo.read("config.json") == ["mine"]


def test_a_branch_named_in_full_is_listed_first(repo, remote, monkeypatch):
    monkeypatch.setattr(project_git, "BRANCHES_MAX", 2)
    repo.git("push", "-q", "origin", "main:refs/heads/far")
    for name in ("release", "far-1", "far-2", "release-1", "release-2"):
        repo.git("branch", name)
    repo.switch("release-3", create = True)
    repo.save("Newer")
    for query, first in (("Release", "release"), ("far", "origin/far"), ("", "release-3")):
        assert project_git.branches(repo.path, query)["branches"][0]["name"] == first


def test_commits_on_no_branch_are_not_left_behind(repo):
    folder = repo.at(repo.add_worktree("topic")["path"])
    for checkout in (repo, folder):
        checkout.git("checkout", "-q", "--detach")
        checkout.save("Loose in " + checkout.root.name)
    refused("loose", repo.switch, "main")
    refused("loose", folder.remove_worktree)
    repo.switch("kept", create = True)
    repo.switch("main")
    folder.git("tag", "kept-too")
    folder.remove_worktree()


def test_one_commit_and_its_changes(repo):
    first = repo.head
    repo.git("mv", "b.txt", "moved.txt")
    repo.write({"a.txt": "one\nmore\n", ".ssh/id": "key\n"})
    repo.save("Second")
    changes = functools.partial(project_git.commit_changes, repo.path)
    diff = functools.partial(project_git.commit_file_diff, repo.path)
    assert changes(repo.head)["changes"] == [
        {"path": "a.txt", "status": "modified", "added": 1, "removed": 0},
        {"path": "moved.txt", "status": "renamed", "oldPath": "b.txt", "added": 0, "removed": 0},
    ]
    assert "+more" in diff(repo.head, "a.txt")["diff"] and "+one" in diff(first, "a.txt")["diff"]
    with pytest.raises(ProjectPathError):
        diff(repo.head, ".ssh/id")
    refused("changed", changes, "f" * 40)


def test_history_before_the_first_commit_is_empty(repo):
    for every in (False, True):
        fresh = repo.beside(f"fresh-{every}")
        repo.git("init", "-q", fresh.path)
        found = project_git.log(fresh.path, every = every)
        assert (found["commits"], found["total"], found["more"]) == ([], 0, False)
    repo.git("switch", "-q", "--orphan", "blank")
    assert project_git.log(repo.path)["commits"] == []
    assert project_git.log(repo.path, every = True)["total"] == 1


def test_history_labels_searches_and_pages(repo, clone, monkeypatch):
    log = functools.partial(project_git.log, repo.path)
    first = repo.head
    repo.git("tag", "-am", "x", "v1")
    clone.publish("Theirs (#12)")
    repo.fetch()
    repo.git("switch", "-qc", "topic")
    repo.git("config", "user.email", "7+ada@users.noreply.github.com")
    repo.save("Mine")
    repo.git("merge", "-q", "--no-ff", "-m", "Merge pull request #9 from x/y", "origin/main")
    found = log()
    top, *_, last = found["commits"]
    assert (found["total"], found["more"], len(top["parents"])) == (4, False, 2)
    assert found["compared"] == {"base": "origin/main", "ahead": 2, "behind": 0}
    assert (top["refs"], top["local"]) == ([{"kind": "head", "name": "topic"}], True)
    assert (last["sha"], last["local"]) == (first, False)
    assert last["refs"] == [{"kind": "branch", "name": "main"}, {"kind": "tag", "name": "v1"}]
    face = "https://avatars.githubusercontent.com/u/7?s=48"
    assert {c["avatar"] for c in found["commits"]} == {face}
    assert found["github"] is None and top["pull"] is None
    repo.git("remote", "add", "upstream", "git@github.com:o/r.git")
    assert log()["github"] == "o/r" and {c["pull"] for c in log()["commits"]} == {9, 12, None}
    page = log(skip = 1, limit = 2)
    assert (len(page["commits"]), page["more"], page["total"]) == (2, True, None)
    repo.git("switch", "-q", "main")
    assert (log()["total"], log(every = True)["total"]) == (1, 4)
    for query, count in (("THEIRS", 1), ("ada", 4), (first[:9], 1), ("nowhere", 0)):
        assert log(query = query, every = True)["total"] == count
    repo.git("branch", "feat\u2028x")
    repo.git("config", "user.name", "A\x1fB")
    repo.save("Odd")
    assert log()["commits"][0]["author"] == "A\x1fB"
    assert len(project_git.branches(repo.path, "feat\u2028x")["branches"]) == 1
    monkeypatch.setattr(project_git, "LOG_SORTED_MAX", 1)
    assert (log()["total"], len(log()["commits"])) == (None, 2)
    for name in ("upstream", "origin"):
        repo.git("remote", "remove", name)
    refused("no_remote", repo.fetch)


def test_a_draft_covers_every_file_within_its_budget(repo, monkeypatch):
    monkeypatch.setattr(project_git, "DRAFT_MAX_BYTES", 4096)
    repo.write({"a.txt": "x\n" * 5000, "b.txt": "small change\n", "c.txt": "c\n"})
    text = project_git.draft(repo.path, ["a.txt", "b.txt", "c.txt"])
    assert "+small change" in text and "### a.txt (changed)" in text and "### c.txt (new)" in text
    assert len(text) < 5000


def test_a_worktree_is_made_beside_the_repository_and_removed_when_clean(repo, clone):
    repo.write({"a.txt": "stays here\n"})
    path = repo.add_worktree("feature/one")["path"]
    made = repo.at(path)
    assert made.root.parts[-2:] == ("work-worktrees", "feature-one")
    assert made.read("a.txt") == ["one"] and made.state["worktree"]
    assert repo.add_worktree("feature/one")["created"] is False
    refused("elsewhere", repo.switch, "feature/one")
    entry = project_git.branches(repo.path, "feature")["branches"][0]
    assert os.path.realpath(entry["worktree"]) == path
    repo.git("config", "--global", "status.showUntrackedFiles", "no")
    made.write({"new.txt": "new\n"})
    refused("worktree_dirty", made.remove_worktree)
    made.commit(message = "Inside")
    made.remove_worktree()
    assert not made.root.parent.exists()
    assert repo.git("log", "-1", "--format=%s", "feature/one") == "Inside"
    refused("unsupported", repo.remove_worktree)
    clone.save("Theirs")
    clone.git("push", "-q", "origin", "main:theirs")
    repo.git("fetch", "-q")
    path = repo.add_worktree("theirs")["path"]
    assert repo.at(path).head == clone.head
    shutil.rmtree(path)
    assert repo.add_worktree("theirs") == {"path": path, "created": True, "newBranch": False}


@pytest.fixture
def project(env, repo):  # noqa: F811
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
    thread = {"id": "t1", "projectId": "p1", "modelType": "base", "createdAt": 1}
    studio_db.upsert_chat_thread(thread)
    with active_generations.ActiveGeneration(threading.Event(), thread_id = "t1"):
        assert routes.get_state("p1")["replying"] == ["t1"]
        with pytest.raises(HTTPException) as caught:
            routes.commit("p1", body)
        assert caught.value.detail["code"] == "replying"
        routes.set_identity("p1", routes.IdentityRequest(name = "Ada", email = "a@b.c"))
    assert routes.get_state("p1")["replying"] == []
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
