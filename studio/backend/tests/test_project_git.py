# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import functools
import os
import shlex
import shutil
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core import project_git
from core.inference import moved_chats
from core.project_git import GitRefused, ProjectPathError, open_repo, writing
from routes import project_git as routes
from state import active_generations
from storage import studio_db
from .test_project_files import env, projects_home, repo_parent  # noqa: F401
from utils.account_context import OWNER, AccountContext, as_api_caller, run_as

VERSION = project_git._version(shutil.which("git") or "git")
pytestmark = pytest.mark.skipif(VERSION < project_git.MIN_VERSION, reason = "needs a newer git")
needs_merge_tree = pytest.mark.skipif(VERSION < project_git.MERGE_VERSION, reason = "needs 2.38")
posix_only = pytest.mark.skipif(os.name == "nt", reason = "runs a shell script")
CONFIG = "[user]\nname = Ada\nemail = ada@example.com\n[init]\ndefaultBranch = main\n"
SIGNED = CONFIG + "[gpg]\nprogram = false\n[commit]\ngpgsign = true\n"
NOBODY = "0" * 40


class Checkout:
    head = property(lambda self: self.git("rev-parse HEAD"))
    dirty = property(lambda self: self.git("status --porcelain"))

    def __init__(self, root):
        self.root, self.path = Path(root), str(root)

    def __getattr__(self, action):
        def run(*args, **kwargs):
            with writing(self.path) as opened:
                return getattr(project_git, action)(opened, *args, **kwargs)

        return run

    def git(
        self,
        *commands,
        ok = True,
    ):
        for command in commands:
            args = ["git", *shlex.split(command)]
            done = subprocess.run(args, cwd = self.root, capture_output = True)
            assert done.returncode == 0 or not ok, done.stderr
        return done.stdout.decode().strip()

    def sees(self, *keys):
        state = project_git.state(self.path)
        return [state[key] for key in keys]

    def write(
        self,
        files = (),
        **named,
    ):
        for path, text in {**dict(files), **named}.items():
            path = self.root / (path.replace("_", ".") if path in named else path)
            path.parent.mkdir(parents = True, exist_ok = True)
            path.write_text(text)

    def stage(
        self,
        files = (),
        **named,
    ):
        self.write(files, **named)
        self.git("add -A")

    def read(self, *paths):
        return [(self.root / path).read_text() for path in paths]

    def names(self, query = ""):
        return [entry["name"] for entry in project_git.branches(self.path, query)["branches"]]

    def save(
        self,
        message,
        files = (),
        **named,
    ):
        self.stage(files, **named)
        self.git(f"commit -q --allow-empty -m '{message}'")

    def publish(self, message, **named):
        self.save(message, **named)
        self.git("push -q")

    def record(
        self,
        *paths,
        message = "x",
    ):
        return self.commit(message, list(paths) or None, self.head)

    def drop(self, *paths):
        return self.discard(list(paths) or None, self.head)

    def send(self, branch = "main"):
        return self.push(branch, self.head, *self.sees("remoteUrl"))


def refused(code, call, *args, **kwargs):
    with pytest.raises(GitRefused) as caught:
        call(*args, **kwargs)
    assert caught.value.code == code, caught.value.detail
    return sorted(caught.value.paths)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for key in ("HOME", "USERPROFILE", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.setattr(project_git, "PROTOCOLS", "https:ssh:file")
    (tmp_path / ".gitconfig").write_text(CONFIG)
    (tmp_path / "work").mkdir()
    found = Checkout(tmp_path / "work")
    found.git("init -q", "config core.autocrlf false")
    found.save("First", a_txt = "one", b_txt = "two")
    return found


@pytest.fixture
def remote(repo):
    repo.git("init -q --bare ../remote", "remote add origin ../remote", "push -qu origin main")
    return Checkout(repo.root.with_name("remote"))


@pytest.fixture
def clone(repo, remote):
    repo.git("clone -q ../remote ../clone")
    return Checkout(repo.root.with_name("clone"))


def test_a_commit_takes_what_was_chosen_and_can_be_undone(repo):
    repo.stage(b_txt = "staged")
    repo.write({"a.txt": "3", "new file.txt": "new"})
    done = repo.record("a.txt", "new file.txt", message = "Title\n\n# kept")
    assert (done["files"], done["subject"], done["undoable"]) == (2, "Title", True)
    assert repo.git("show --name-only --format=") == "a.txt\nnew file.txt"
    assert repo.dirty == "M  b.txt"
    opened = open_repo(repo.path)
    with project_git._own_index(opened, repo.head) as (_, env):
        assert "size: 1" in project_git._run(opened, "ls-files", "--debug", "a.txt", env = env).text
    repo.write(a_txt = "4")
    repo.record("a.txt")
    assert repo.git("show HEAD:a.txt") == "4"
    repo.undo_commit(repo.head)
    assert "M  a.txt" in repo.dirty
    assert repo.undo_commit(repo.head) == {"message": "Title\n\n# kept"}
    refused("shared", repo.undo_commit, repo.head)


def test_a_stamp_changes_with_the_diff_of_its_file_and_only_then(repo):
    body = "".join(f"line {n}\n" for n in range(40))
    repo.save("Long", old_txt = body)

    def seen():
        (stamps,) = repo.sees("stamps")
        diffs = {
            path: project_git.project_files.git_file_diff(repo.path, path)["diff"]
            for path in stamps
        }
        return stamps, diffs

    def moved(**files):
        before, diffs = seen()
        repo.write(**files) if files else None
        now, after = seen()
        changed = {path for path in now if now[path] != before.get(path)}
        assert changed == {path for path in after if after[path] != diffs.get(path)}
        return changed

    repo.write(a_txt = "1", b_txt = "1", new_txt = body)
    assert moved() == set()
    assert moved(a_txt = "2") == {"a.txt"}
    assert moved(c_txt = "new") == {"c.txt"}
    repo.git("add a.txt")
    assert moved(b_txt = "3") == {"b.txt"}
    before, _ = seen()
    repo.record("a.txt")
    now, _ = seen()
    assert "a.txt" not in now
    assert now["b.txt"] == before["b.txt"]
    # A deleted file makes a new one a rename, although the new one stays as it is.
    repo.git("add new.txt")
    before, diffs = seen()
    (repo.root / "old.txt").unlink()
    now, after = seen()
    assert after["new.txt"] != diffs["new.txt"]
    assert now["new.txt"] != before["new.txt"]
    assert now["b.txt"] == before["b.txt"]
    before = now
    repo.write({".gitattributes": "b.txt binary"})
    now, _ = seen()
    assert now["b.txt"] != before["b.txt"]


def test_a_stamp_changes_when_only_another_file_or_a_commit_moves_the_diff(repo):
    def seen(path):
        (stamps,) = repo.sees("stamps")
        return stamps[path], project_git.project_files.git_file_diff(repo.path, path)["diff"]

    lines = [f"line {n}\n" for n in range(40)]
    repo.save("Long", old_txt = "".join(lines), kept_txt = "kept")
    (repo.root / "old.txt").unlink()
    repo.stage(new_txt = "".join(lines[:30]))
    before = seen("new.txt")
    repo.stage(better_txt = "".join(lines))
    now = seen("new.txt")
    assert "rename from" in before[1] and "rename from" not in now[1]
    assert now[0] != before[0]

    repo.save("Deep", {"deep/er/in.txt": "one", "deep/.gitattributes": ""})
    repo.write({"deep/er/in.txt": "two", "out.txt": "new"})
    before, out = seen("deep/er/in.txt"), seen("out.txt")
    repo.write({"deep/.gitattributes": "*.txt binary"})
    repo.git("add deep/.gitattributes", "commit -qm Attributes")
    now = seen("deep/er/in.txt")
    assert now[1] != before[1]
    assert now[0] != before[0]
    assert seen("out.txt") == out
    repo.write({".git/info/attributes": "out.txt binary"})
    now = seen("out.txt")
    assert now[0] != out[0]

    repo.git("rm -q --cached kept.txt")
    before = seen("kept.txt")
    repo.git("commit -qm Untracked")
    now = seen("kept.txt")
    assert now[1] != before[1]
    assert now[0] != before[0]


def test_a_commit_of_everything_leaves_private_and_large_files(repo, monkeypatch):
    monkeypatch.setattr(project_git, "LARGE_FILE_BYTES", 100)
    secret = [".env", ".env.local", "deep/id_rsa", "server.pem"]
    repo.git("rm -q --cached a.txt", "rm -q b.txt")
    repo.write({".gitignore": "a.txt", "b.txt/in.txt": "in", ".ssh/id": "key"})
    repo.write({**dict.fromkeys([*secret, ".env.example"], "x"), "big.bin": "x" * 101})
    assert repo.sees("secret", "large", "leftOut", "hidden") == [secret, ["big.bin"], 5, 1]
    assert repo.record()["files"] == 5
    tree = repo.git("ls-tree -r --name-only HEAD").split()
    assert tree == [".env.example", ".gitignore", "b.txt/in.txt"]
    repo.record(".env", "big.bin")
    repo.git("mv .env.example b.pem")
    refused("nothing", repo.record)


def test_files_that_usually_hold_a_login_start_left_out(repo):
    secret = [".npmrc", "credentials.json", "deep/token.json", "service-account.json"]
    secret += ["serviceAccountKey.json", "client_secret_1.apps.json", "client_secrets.json"]
    secret += [".streamlit/secrets.toml"]
    kept = [
        "credentials.py",
        "package.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "tokens.json",
    ]
    repo.write(dict.fromkeys([*secret, *kept], "x"))
    assert repo.sees("secret") == [sorted(secret)]
    repo.record()
    committed = set(repo.git("ls-tree -r --name-only HEAD").split())
    assert committed.issuperset(kept) and committed.isdisjoint(secret)
    repo.record(".npmrc")
    repo.write({".npmrc": "y"})
    assert ".npmrc" not in repo.sees("secret")[0]


def test_a_private_or_large_file_on_a_cut_changes_list_is_known_as_one(repo, monkeypatch):
    monkeypatch.setattr(project_git, "LARGE_FILE_BYTES", 100)
    monkeypatch.setattr(project_git.project_files, "CHANGES_MAX", 3)
    repo.stage({"z.bin": "x" * 101, "z.pem": "x"})
    repo.write({"a.txt": "new", **{f"b{n}.bin": "x" * 101 for n in range(3)}})
    repo.write({f"b{n}.pem": "x" for n in range(3)})
    listed = project_git.project_files.git_changes(repo.path, counts = True)["changes"]
    assert [change["path"] for change in listed] == ["a.txt", "z.bin", "z.pem"]
    large, secret = repo.sees("large", "secret")
    assert "z.bin" in large and "z.pem" in secret


def test_a_refused_commit_changes_nothing(repo):
    repo.write(new_txt = "new")
    refused("changed", repo.commit, "x", None, NOBODY)
    refused("message", repo.record, message = "  \n")
    for text, code in ((SIGNED, "signing"), ("", "identity")):
        (Path.home() / ".gitconfig").write_text(text)
        refused(code, repo.record)
    for name, email in (("", "a@b.c"), ("A", "nowhere"), ("A <x>", "a@b.c")):
        refused("identity", repo.set_identity, name, email)
    repo.set_identity(" Bo ", "bo@example.com")
    assert repo.dirty == "?? new.txt"
    repo.record()
    assert repo.git("log -1 --format='%an <%ae>'") == "Bo <bo@example.com>"
    repo.git("switch -q --detach")
    refused("detached", repo.record)
    repo.save("Other", a_txt = "other")
    repo.git("branch other", "switch -q main")
    repo.save("Main", a_txt = "main")
    repo.git("merge other", ok = False)
    assert repo.sees("operation", "conflicts") == ["merge", 1]
    refused("operation", repo.record)
    refused("operation", repo.drop)
    (repo.root / ".git/MERGE_HEAD").unlink()
    refused("conflicts", repo.record)


def test_nothing_the_repository_defines_runs(repo):
    script, ran = Path.home() / "evil.sh", Path.home() / "ran"
    script.write_text(f"#!/bin/sh\necho ran >> '{ran}'\ncat\n")
    script.chmod(0o755)
    (repo.root / "sub").mkdir()
    sub = Checkout(repo.root / "sub")
    sub.git("init -q")
    sub.save("Sub", f_txt = "f")
    repo.save("Link")
    sub.save("More")
    sub.git(f"config filter.evil.clean {script}")
    sub.write({".git/info/attributes": "* filter=evil"})
    os.utime(sub.root / "f.txt", (1, 1))
    for name in ("pre-commit", "post-checkout", "reference-transaction"):
        shutil.copy(script, repo.root / ".git/hooks" / name)
    repo.git(f"config core.fsmonitor {script}")
    ran.unlink(missing_ok = True)
    assert repo.sees("hooks") == [True] and "sub" in project_git.draft(repo.path, ["sub"])
    refused("nothing", repo.drop, "sub")
    repo.record("sub")
    repo.switch("topic", create = True)
    assert not ran.exists()
    repo.save("Control")
    assert ran.exists()


RUNS_PROGRAM = """gpg.program gpg.ssh.defaultKeyCommand core.alternateRefsCommand merge.evil.driver
hook.evil.command remote.origin.uploadpack lfs.customtransfer.x.path include.path
includeIf.onbranch:topic.path"""


def test_settings_that_run_a_program_or_reroute_the_network_are_refused(repo, remote):
    for key in RUNS_PROGRAM.split():
        repo.git(f"config {key} evil")
        refused("config", repo.sees)
        repo.git(f"config --unset {key}")
    repo.git("config http.postBuffer 524288000")
    repo.switch("topic", create = True)
    for key in ("http.proxy", "http.https://x/.cookieFile", "core.sshCommand", "remote.o.proxy"):
        repo.git(f"config {key} x")
        refused("config", repo.send, "topic")
        refused("config", repo.switch, "main")
        repo.git(f"config --unset {key}")
    for key in ("push.pushOption", "credential.helper"):
        repo.git(f"config --global {key} mine", f"config {key} theirs")
        config = open_repo(repo.path).config
        assert f"{key.lower()}=mine" in config[config.index(f"{key}=") :]
        assert not any("theirs" in entry for entry in config)


def test_a_push_address_shows_the_host_git_will_contact(repo):
    for url, shown in (
        ("https://me:pw@one.test/o/r.git", "one.test/o/r"),
        ("git@two.test:o/r.git", "two.test/o/r"),
        ("ssh://git@x.test/o/r", "x.test/o/r"),
        ("https://evil.test?@github.com/o/r", "evil.test?@github.com/o/r"),
        ("https://evil.test#@github.com/o/r", "evil.test#@github.com/o/r"),
        ("ssh://evil.test%2Fx@github.com/o/r", "evil.test/x@github.com/o/r"),
        ("ssh://github.com?x@evil.test/o/r", "evil.test/o/r"),
    ):
        assert project_git._shown_url(url) == shown
    repo.git("remote add origin a.test:o/r", "remote set-url --push origin b.test:o/r")
    repo.git("remote set-url --push --add origin c.test:o/r")
    assert repo.sees("remoteUrl") == ["b.test/o/r, c.test/o/r"]
    assert project_git._redact("fatal: https://me:s@h/x denied") == "fatal: https://h/x denied"
    assert project_git._redact("fatal: https://me:s@t@h/x denied") == "fatal: https://h/x denied"


@posix_only
def test_a_repository_that_points_elsewhere_is_refused(repo):
    mine = repo.root.with_name("other") / ".git"
    mine.parent.mkdir()
    mine.write_text(f"gitdir: {repo.root / '.git'}\n")
    refused("unsupported", open_repo, str(mine.parent))
    shutil.copy(Path(repo.add_worktree("topic")["path"]) / ".git", mine)
    refused("unsupported", open_repo, str(mine.parent))
    repo.switch("objects/x", create = True)
    for name in ("COMMIT_EDITMSG", "logs/refs/heads/objects/x"):
        link = repo.root / ".git" / name
        link.unlink()
        link.symlink_to(mine)
        refused("unsupported", repo.record)
        link.unlink()
    repo.write({".git/commondir": "elsewhere"})
    refused("unsupported", open_repo, repo.path)


@posix_only
def test_only_the_users_own_filters_run(repo):
    files = {".gitattributes": "*.up filter=up\n*.bin filter=lfs\n", "x.up": "a", "x.bin": "b"}
    repo.write(files)
    if "lfs" not in open_repo(repo.path).known_filters:
        assert refused("lfs", repo.record, "x.bin") == ["x.bin"]
    repo.git("config filter.up.clean 'tr a-z A-Z'")
    refused("filter", repo.record, "x.up")
    refused("filter", repo.switch, "topic", create = True)
    repo.git("config --global filter.up.clean 'tr a-z A-Z'")
    repo.record("x.up")
    assert repo.git("show HEAD:x.up") == "A"
    repo.git("config filter.up.process 'tr a-z A-Z'")
    refused("filter", repo.switch, "topic", create = True)


def test_push_publishes_a_branch_as_itself_and_never_forces(repo, remote):
    main = repo.head
    refused("shared", repo.undo_commit, main)
    repo.git("switch -qc topic --track origin/main", "config push.followTags true")
    repo.save("Topic")
    repo.git("tag -am x v1")
    assert repo.sees("published", "ahead") == [False, 1]
    refused("changed", repo.push, "topic", repo.head, "github.com/else/where")
    refused("changed", repo.send, "main")
    repo.send("topic")
    assert repo.sees("published", "ahead") == [True, 0]
    assert remote.git("rev-parse main topic").split() == [main, repo.head]
    assert remote.git("tag") == ""
    repo.git("commit -q --amend --allow-empty -m Rewritten")
    refused("rejected", repo.send, "topic")
    repo.git("config branch.topic.pushRemote https://x.test/fork")
    refused("no_remote", repo.push, "topic", repo.head, "")


def test_pull_only_moves_forward(repo, clone):
    clone.publish("Theirs", a_txt = "theirs", config_json = "theirs")
    repo.git("config --global merge.autoStash true", "config branch.main.mergeOptions --autostash")
    repo.write({".git/info/exclude": "config.json"})
    for name in ("a.txt", "config.json"):
        repo.write({name: "mine"})
        refused("overwrite", repo.pull, "main")
        assert repo.read(name) == ["mine"]
        (repo.root / name).unlink()
        repo.git("checkout -q a.txt")
    assert repo.pull("main") == {"commits": 1} and repo.read("a.txt") == ["theirs"]
    repo.save("Mine")
    clone.publish("More")
    refused("diverged", repo.pull, "main")
    assert repo.sees("ahead", "behind") == [1, 1]


def test_update_joins_the_branchs_own_copy_and_keeps_uncommitted_work(repo, clone):
    repo.git("switch -qc topic --track origin/main")
    refused("no_remote", repo.update, "topic", repo.head)
    repo.save("Topic")
    repo.send("topic")
    clone.publish("Main moved", a_txt = "main")
    clone.git("fetch -q", "switch -q topic")
    clone.publish("Theirs", c_txt = "theirs")
    repo.save("Mine")
    mine = repo.head
    refused("rejected", repo.send, "topic")
    assert repo.sees("ahead", "incoming", "behind") == [1, 1, 0]
    repo.stage(b_txt = "not committed")
    refused("changed", repo.update, "topic", NOBODY)
    assert repo.update("topic", mine) == {"commits": 1}
    assert repo.git("log -1 --format=%P").split() == [mine, clone.head]
    assert repo.read("a.txt", "c.txt") == ["one", "theirs"] and repo.dirty == "M  b.txt"
    assert repo.update("topic", repo.head) == {"commits": 0}
    repo.send("topic")
    repo.git("reset -q --hard HEAD~1")
    assert repo.update("topic", mine) == {"commits": 2}
    assert repo.sees("ahead", "incoming") == [0, 0]


@needs_merge_tree
def test_an_update_that_cannot_finish_changes_nothing(repo, clone, monkeypatch):
    def unchanged(code, *paths):
        before = repo.head, repo.dirty, repo.read("a.txt", "b.txt")
        assert refused(code, repo.update, "main", repo.head) == [*paths]
        assert (repo.head, repo.dirty, repo.read("a.txt", "b.txt")) == before

    clone.publish("Theirs", a_txt = "theirs", b_txt = "theirs")
    repo.save("Mine", a_txt = "mine")
    unchanged("merge_conflicts", "a.txt")
    repo.save("Same as theirs", a_txt = "theirs")
    repo.write(b_txt = "not committed")
    unchanged("overwrite", "b.txt")
    (Path.home() / ".gitconfig").write_text(SIGNED)
    unchanged("signing")
    monkeypatch.setattr(project_git, "_version", lambda git: project_git.MIN_VERSION)
    assert repo.sees("canUpdate") == [False]
    unchanged("diverged")
    repo.git("reset -q --hard origin/main~1")
    assert repo.update("main", repo.head) == {"commits": 1}


def test_update_does_not_bring_back_what_the_remote_dropped(repo, clone):
    repo.publish("Leak", key_txt = "secret")
    clone.save("Without it")
    clone.git("push -qf")
    for message in ("Mine", "More"):
        repo.fetch()
        assert repo.sees("rewritten") == [True]
        refused("rewritten", repo.update, "main", repo.head)
        repo.save(message)


def test_a_fetch_follows_what_the_remote_has(repo, remote):
    repo.git("push -q origin main:fix main:gone", "branch mine")
    remote.git("branch -D fix gone", "branch fix/one main")
    repo.fetch()
    assert sorted(repo.names()) == ["main", "mine", "origin/fix/one"]
    repo.git("config remote.origin.fetch +refs/heads/fix/*:refs/heads/fix/*", "branch fix/local")
    repo.switch("topic", create = True)
    repo.save("Topic")
    repo.send("topic")
    assert repo.sees("published", "ahead") == [True, 0]
    repo.save("More")
    repo.git("push -q ../remote topic", "reset -q --hard HEAD~1")
    repo.fetch()
    assert repo.sees("behind") == [1] and repo.pull("topic") == {"commits": 1}
    assert "fix/local" in repo.names()
    repo.git("remote remove origin")
    refused("no_remote", repo.fetch)


def test_a_refusal_names_the_real_cause():
    rules = "remote: GH013: No.   \nremote: \nremote: - Use a pull request.\n ! [remote rejected] a"
    for text, code, detail in (
        ("fatal: Unable to create '/x/index.lock': Permission denied", "unreadable", None),
        ("fatal: Unable to create '/x/index.lock': File exists.", "busy", None),
        ("git@github.com: Permission denied (publickey).", "auth", None),
        ("fatal: Authentication failed for 'https://github.com/o/r/'", "sign_in", None),
        ("fatal: Authentication failed for 'https://GitHub.com/o/r/'", "sign_in", None),
        ("fatal: Authentication failed for 'https://github.com.evil.test/'", "auth", None),
        ("cannot lock ref 'a/b': 'a' exists; cannot create 'a/b'", "taken", None),
        ("fatal: unable to access 'https://h/': Failed to connect", "network", None),
        (rules, "remote_rules", "GH013: No.\n- Use a pull request."),
        (" ! [remote rejected] a (no)", "remote_rules", "[remote rejected] a (no)"),
    ):
        found = project_git._refusal(text)
        assert (found.code, found.detail) == (code, detail or text)
    found = project_git._refusal('error: open("a b.txt"): Permission denied')
    assert (found.code, found.paths) == ("unreadable", ["a b.txt"])


def test_discard_puts_files_back_and_can_be_undone(repo):
    repo.stage(a_txt = "staged", gone_txt = "only staged")
    repo.git("rm -q --cached b.txt")
    (repo.root / "gone.txt").unlink()
    files = {"a.txt": "changed", "deep/er/new.txt": "changed", "empty": ""}
    repo.write(files)
    before, done = repo.dirty, repo.drop()
    assert (done["failed"], repo.dirty, repo.read("a.txt", "b.txt")) == ([], "", ["one", "two"])
    assert not (repo.root / "deep").exists()
    repo.restore(done["saved"])
    assert repo.dirty == before and repo.read(*files) == [*files.values()]
    assert repo.git("show :a.txt :gone.txt") == "stagedonly staged"
    saved = repo.drop("a.txt")["saved"]
    assert "a.txt" not in repo.dirty and "deep" in repo.dirty
    repo.write(a_txt = "later")
    refused("changed", repo.restore, saved)
    refused("changed", repo.restore, repo.head)


@posix_only
def test_discard_keeps_exact_bytes_and_only_touches_what_it_saved(repo):
    repo.git("config --global filter.strip.clean 'grep -v output'")
    repo.write({".gitattributes": "*.nb filter=strip", ".gitignore": "out/", "cfg/y": "y"})
    repo.save("Notebook", x_nb = "1\n")
    files = {"x.nb": "code\noutput", '"quoted".txt': "q", "sp ace.txt": "s", "out\\in.txt": "odd"}
    repo.write({**files, "run.sh": "#!/bin/sh", "out/in.txt": "ignored"})
    (repo.root / "run.sh").chmod(0o755)
    shutil.rmtree(repo.root / "cfg")
    (repo.root / "cfg").symlink_to(Path.home())
    before, done = repo.dirty, repo.drop()
    assert (done["failed"], repo.dirty, repo.read("out/in.txt")) == ([], "", ["ignored"])
    repo.restore(done["saved"])
    assert repo.dirty == before and repo.read(*files) == [*files.values()]
    assert os.access(repo.root / "run.sh", os.X_OK)
    repo.record()
    assert repo.git("ls-tree HEAD cfg").startswith("120000")


def test_a_discard_leaves_what_stands_in_a_files_way(repo):
    repo.save("Add", {"build": "script", "data/x.txt": "x", ".gitignore": "*.log"})
    repo.git("rm -q build data/x.txt a.txt", "reset -q")
    (repo.root / "a.txt").mkdir()
    repo.write({"build/run.log": "ignored", "data": "mine"})
    assert repo.drop("data/x.txt")["failed"] == ["data/x.txt"] and repo.read("data") == ["mine"]
    done = repo.drop()
    assert done["failed"] == ["build"]
    assert repo.read("build/run.log", "a.txt", "data/x.txt") == ["ignored", "one", "x"]
    repo.write({"data/later.txt": "later"})
    refused("changed", repo.restore, done["saved"])
    (repo.root / "data/later.txt").unlink()
    repo.restore(done["saved"])
    assert repo.read("data") == ["mine"]


def test_undoing_a_discard_only_changes_files_that_have_not_moved_on(repo):
    repo.git("switch -qc topic")
    repo.save("Topic", a_txt = "topic", t_txt = "1")
    repo.stage(a_txt = "staged")
    repo.write(a_txt = "topic")
    staged = repo.drop()["saved"]
    repo.write(a_txt = "edited", t_txt = "edited")
    saved = repo.drop()["saved"]
    repo.switch("main")
    repo.write({".git/info/exclude": "t.txt", "t.txt": "ignored"})
    assert refused("changed", repo.restore, staged) == ["a.txt"] and repo.dirty == ""
    assert refused("changed", repo.restore, saved) == ["a.txt", "t.txt"]
    assert repo.read("a.txt", "t.txt") == ["one", "ignored"]
    (repo.root / "t.txt").unlink()
    repo.switch("topic")
    repo.save("Another file", b_txt = "later")
    assert repo.restore(saved) == {"files": 2}
    assert repo.read("a.txt", "t.txt") == ["edited", "edited"]


def test_a_staged_rename_rewritten_since_still_lists_and_commits_its_old_file(repo):
    body = "".join(f"line {n}\n" for n in range(30))
    repo.save("Old", old_txt = body, notes_md = "mine")
    repo.git("mv old.txt new.txt")
    repo.write(new_txt = "rewritten\n" * 30, notes_md = "changed")
    listed = project_git.project_files.git_changes(repo.path, counts = True)["changes"]
    repo.record(*(c["path"] for c in listed if c["path"] != "notes.md"))
    assert repo.git("ls-tree --name-only HEAD").split() == ["a.txt", "b.txt", "new.txt", "notes.md"]
    assert repo.dirty == "M notes.md"


def test_a_rename_in_capitals_only_is_committed_discarded_and_undone(repo):
    repo.git("mv a.txt A.txt")
    repo.write(A_txt = "edited")
    before, done = repo.dirty, repo.drop("A.txt", "a.txt")
    assert (done["failed"], repo.dirty, repo.read("a.txt")) == ([], "", ["one"])
    repo.restore(done["saved"])
    assert (repo.dirty, repo.read("A.txt")) == (before, ["edited"])
    assert "a.txt" not in os.listdir(repo.root)
    repo.record()
    assert repo.git("ls-tree --name-only HEAD").split() == ["A.txt", "b.txt"]


def test_branches_are_listed_made_and_switched(repo, remote, monkeypatch):
    repo.git("push -q origin main:theirs main:far")
    repo.write(a_txt = "carried")
    repo.switch("topic", create = True)
    repo.save("Topic", config_json = "tracked")
    assert repo.git("show HEAD:a.txt") == "carried"
    repo.write(a_txt = "in the way")
    assert refused("overwrite", repo.switch, "main") == ["a.txt"]
    repo.git("checkout -q a.txt")
    repo.switch("theirs", remote = "origin")
    names = repo.names()
    assert names[0] == "theirs" and sorted(names) == ["main", "origin/far", "theirs", "topic"]
    for name in ("-f", "a b", "HEAD", "@{-1}", "x..y"):
        refused("branch_name", repo.switch, name, create = True)
    refused("changed", repo.switch, "missing")
    repo.write({".git/info/exclude": "config.json", "config.json": "mine"})
    refused("overwrite", repo.switch, "topic")
    assert repo.read("config.json") == ["mine"]
    monkeypatch.setattr(project_git, "BRANCHES_MAX", 1)
    repo.git("branch far-1 topic", "branch topic-1 topic", "branch a\u2028b")
    for query, name in (("TOPIC", "topic"), ("far", "origin/far"), ("a\u2028b", "a\u2028b")):
        assert repo.names(query) == [name]


def test_commits_on_no_branch_are_not_left_behind(repo):
    folder = Checkout(repo.add_worktree("topic")["path"])
    for checkout in (repo, folder):
        checkout.git("switch -q --detach")
        checkout.save("Loose in " + checkout.root.name)
    refused("loose", repo.switch, "main")
    refused("loose", folder.remove_worktree)
    repo.switch("kept", create = True)
    repo.switch("main")
    folder.git("tag kept-too")
    folder.remove_worktree()


def test_a_commits_changes_and_a_draft_of_the_next(repo, monkeypatch):
    first = repo.head
    repo.git("mv b.txt moved.txt")
    repo.save("Second", {"a.txt": "one\nmore", ".ssh/id": "key"})
    diff = functools.partial(project_git.commit_file_diff, repo.path)
    edited, moved = project_git.commit_changes(repo.path, repo.head)["changes"]
    assert edited == {"path": "a.txt", "status": "modified", "added": 2, "removed": 1}
    assert (moved["path"], moved["status"], moved["oldPath"]) == ("moved.txt", "renamed", "b.txt")
    assert "+more" in diff(repo.head, "a.txt")["diff"] and "+one" in diff(first, "a.txt")["diff"]
    with pytest.raises(ProjectPathError):
        diff(repo.head, ".ssh/id")
    refused("changed", diff, "f" * 40, "a.txt")
    sizes, files = [], project_git.project_files
    with monkeypatch.context() as patch:
        patch.setattr(files, "DIFF_MAX_BYTES", 100)
        patch.setattr(files, "_capped_text", lambda data: ("", sizes.append(len(data))))
        diff(repo.head, "a.txt")
    assert sizes == [101]
    monkeypatch.setattr(project_git, "DRAFT_MAX_BYTES", 4096)
    repo.write(a_txt = "x\n" * 5000, b_txt = "small change", c_txt = "c")
    text = project_git.draft(repo.path, ["a.txt", "b.txt", "c.txt"])
    assert "(changed)" in text and "+small change" in text and "### c.txt (new)" in text
    assert len(text) < 5000


def test_history_labels_searches_and_pages(repo, clone, monkeypatch):
    log = functools.partial(project_git.log, repo.path)
    repo.git("tag -am x v1")
    clone.publish("Theirs (#12)")
    repo.fetch()
    repo.git("switch -qc topic", "config user.email 7+ada@users.noreply.github.com")
    repo.save("Mine")
    merge = "merge -q --no-ff -m 'Merge pull request #9 from x/y' origin/main"
    repo.git(f"-c user.name='A\x1fda' {merge}")
    found = log()
    top, *_, last = found["commits"]
    assert (found["total"], found["more"], len(top["parents"])) == (4, False, 2)
    assert found["compared"] == {"base": "origin/main", "ahead": 2, "behind": 0}
    assert (top["refs"], top["local"]) == ([{"kind": "head", "name": "topic"}], True)
    assert last["refs"] == [{"kind": "branch", "name": "main"}, {"kind": "tag", "name": "v1"}]
    assert (last["local"], top["author"]) == (False, "A\x1fda")
    face = "https://avatars.githubusercontent.com/u/7?s=48"
    assert {commit["avatar"] for commit in found["commits"]} == {face}
    assert found["github"] is None and top["pull"] is None
    repo.git("remote add upstream git@github.com:o/r.git", "switch -q main")
    assert log()["github"] == "o/r" and log()["total"] == 1
    assert {commit["pull"] for commit in log(every = True)["commits"]} == {9, 12, None}
    page = log(skip = 1, limit = 2, every = True)
    assert (len(page["commits"]), page["more"], page["total"]) == (2, True, None)
    for query, count in (("", 4), ("THEIRS", 1), (last["sha"][:9], 1), ("nowhere", 0)):
        assert log(query = query, every = True)["total"] == count
    monkeypatch.setattr(project_git, "LOG_SORTED_MAX", 1)
    assert log(every = True)["total"] is None
    repo.git("switch -q --orphan blank")
    assert log()["commits"] == [] and len(log(every = True)["commits"]) == 4


def spawned(monkeypatch, call):
    seen, start = [], subprocess.Popen

    def spy(argv, *args, **kwargs):
        seen.append(argv)
        return start(argv, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "Popen", spy)
        return call(), seen


def test_a_pushed_commit_is_found_in_one_walk_even_with_clocks_set_back(repo, remote, monkeypatch):
    def dated(date, *parents):
        ident = f"Ada <a@b.c> {date} +0000"
        tree = repo.git("rev-parse HEAD^{tree}")
        text = "".join([f"tree {tree}\n", *(f"parent {sha}\n" for sha in parents)])
        text += f"author {ident}\ncommitter {ident}\n\nx\n"
        args = ["git", "hash-object", "-t", "commit", "-w", "--stdin"]
        return subprocess.check_output(args, cwd = repo.root, input = text.encode()).decode().strip()

    def undoable():
        done, seen = spawned(monkeypatch, lambda: repo.sees("last")[0]["undoable"])
        return done, any("--contains" in part for argv in seen for part in argv)

    assert undoable() == (False, False)
    tip = None
    for step in range(20):
        tip = dated(1_000_000_000 + step, *filter(None, [tip]))
    tip = head = dated(1_900_000_000, dated(1_900_000_000, tip))
    repo.git(f"reset -q --hard {head}")
    assert undoable() == (True, False)
    for step in range(20):
        tip = dated(100_000_000 + step, tip)
    repo.git(f"update-ref refs/remotes/origin/theirs {tip}")
    assert repo.git(f"rev-list --max-count=1 {head} --not --remotes") == head
    assert undoable() == (False, False)
    (repo.root / ".git/refs/remotes/origin/broken").write_text("")
    assert undoable() == (False, True)
    repo.git("update-ref -d refs/remotes/origin/theirs")
    assert undoable() == (True, True)


def test_history_reads_the_filters_once_for_each_request(repo, remote, monkeypatch):
    def asked(call):
        return sum("--get-regexp" in argv for argv in spawned(monkeypatch, call)[1])

    assert asked(lambda: project_git.log(repo.path)) == 1
    assert asked(lambda: project_git.commit_changes(repo.path, repo.head)) == 1
    assert asked(lambda: project_git.commit_file_diff(repo.path, repo.head, "a.txt")) == 1
    assert asked(lambda: project_git.log(repo.path)) == 1


def test_a_draft_keeps_the_order_of_its_files(repo):
    names = [f"f{n}.txt" for n in range(11)]
    repo.write({name: name for name in names})
    text = project_git.draft(repo.path, ["gone.txt", *names])
    assert [line.split()[1] for line in text.splitlines() if line.startswith("### ")] == names


def test_a_repository_without_commits(repo):
    repo.git("init -q ../fresh")
    fresh = Checkout(repo.root.with_name("fresh"))
    assert project_git.log(fresh.path, every = True)["total"] == 0
    fresh.write(x_txt = "x")
    assert not fresh.commit("Start", None, *fresh.sees("head"))["undoable"]


def test_large_files_kept_outside_the_repository_are_not_pushed_without_their_content(repo, clone):
    repo.git("config lfs.storage ../shared-lfs")
    repo.save("Plain", a_txt = "plain")
    repo.send()
    repo.save("Large", {".gitattributes": "*.bin filter=lfs\n", "x.bin": "pointer"})
    repo.save("Next", a_txt = "next")
    refused("lfs_push", repo.send)
    assert repo.sees("ahead") == [2]


def test_a_failed_version_probe_is_asked_again(repo, monkeypatch):
    def slow(*args, **kwargs):
        raise subprocess.TimeoutExpired("git", 10)

    project_git._probed_version.cache_clear()
    with monkeypatch.context() as patched:
        patched.setattr(project_git.subprocess, "run", slow)
        refused("unsupported", open_repo, repo.path)
    assert open_repo(repo.path).root == os.path.realpath(repo.path)


def test_a_worktree_is_made_beside_the_repository_and_removed_when_clean(repo, clone):
    repo.write(a_txt = "stays here")
    made = Checkout(repo.add_worktree("feature/one")["path"])
    assert made.root.parts[-2:] == ("work-worktrees", "feature-one")
    assert made.read("a.txt") == ["one"] and made.sees("worktree") == [True]
    assert repo.add_worktree("feature/one")["created"] is False
    refused("elsewhere", repo.switch, "feature/one")
    entry = project_git.branches(repo.path, "feature")["branches"][0]
    assert os.path.realpath(entry["worktree"]) == made.path
    repo.git("config --global status.showUntrackedFiles no")
    made.write(new_txt = "new")
    refused("worktree_dirty", made.remove_worktree)
    made.record(message = "Inside")
    made.remove_worktree()
    assert not made.root.parent.exists()
    assert repo.git("log -1 --format=%s feature/one") == "Inside"
    refused("unsupported", repo.remove_worktree)
    clone.save("Theirs")
    clone.git("push -q origin main:theirs")
    repo.git("fetch -q")
    path = repo.add_worktree("theirs")["path"]
    assert Checkout(path).head == clone.head
    shutil.rmtree(path)
    assert repo.add_worktree("theirs") == {"path": path, "created": True, "newBranch": False}


@pytest.fixture
def project(env, repo):  # noqa: F811
    found = Checkout(env.repo)
    found.git("init -q")
    found.save("First")
    st = os.stat(env.repo)
    studio_db.set_chat_project_working_folder("p1", str(env.repo), (st.st_dev, st.st_ino))
    return found


@pytest.fixture
def tree(env, project):  # noqa: F811
    from core import chat_originals

    made = routes.open_worktree("p1", routes.WorktreeRequest(branch = "topic"))
    sha256, size = chat_originals.save([b"rent,900"])

    def attach(project_id):
        thread = {"id": f"t-{project_id}", "projectId": project_id, "modelType": "base"}
        studio_db.upsert_chat_thread({**thread, "createdAt": 1})
        sheet = {"id": "a", "name": "sheet.csv", "original": {"sha256": sha256, "sizeBytes": size}}
        message = {"id": f"m-{project_id}", "threadId": thread["id"], "role": "user", "content": []}
        studio_db.upsert_chat_message({**message, "attachments": [sheet], "createdAt": 1})

    def copy(project_id = made.id):
        session = f"project-{project_id}"
        env.tools.materialize_sandbox_attachments(session, [(sha256, "sheet.csv")])
        path = env.tools.sandbox_attachment_path(sha256, "sheet.csv")
        return Path(env.tools._get_workdir(session), path)

    attach(made.id)
    managed = Path(studio_db.get_chat_project(made.id)["sandboxPath"])
    root = Path(made.workingFolder)
    return SimpleNamespace(id = made.id, root = root, managed = managed, attach = attach, copy = copy)


def test_an_attachment_edited_in_a_worktree_outlives_it(tree):
    tree.copy().write_text("rent,950")
    tree.copy().with_name("total.txt").write_text("1,250")
    removed = routes.remove_worktree(tree.id)
    assert removed.workingFolder is None and len(removed.savedEdits) == 2
    assert not tree.root.exists()
    assert tree.copy().is_relative_to(tree.managed)
    assert tree.copy().read_text() == "rent,950"
    assert tree.copy().with_name("total.txt").read_text() == "1,250"


def test_both_versions_stay_when_the_project_already_has_an_edited_one(tree):
    there = tree.managed / tree.copy().relative_to(tree.root)
    there.parent.mkdir(parents = True)
    there.write_text("older")
    tree.copy().write_text("newer")
    ((edit, saved),) = routes.remove_worktree(tree.id).savedEdits.items()
    assert (tree.managed / edit, tree.managed / saved) == (there, there.with_name("sheet (2).csv"))
    assert (there.read_text(), (tree.managed / saved).read_text()) == ("older", "newer")


def test_a_refused_removal_leaves_the_edit_where_it_was(tree):
    tree.copy().write_text("draft")
    loose = tree.root / "loose.txt"
    loose.write_text("x")
    with pytest.raises(HTTPException) as refused:
        routes.remove_worktree(tree.id)
    assert refused.value.detail["code"] == "worktree_dirty"
    assert not list(tree.managed.rglob("sheet*"))
    tree.copy().write_text("final")
    loose.unlink()
    routes.remove_worktree(tree.id)
    assert tree.copy().read_text() == "final"


@pytest.mark.parametrize("broken", ["missing", "full"])
def test_a_worktree_stays_while_an_edit_in_it_cannot_be_saved(env, tree, monkeypatch, broken):  # noqa: F811
    tree.copy().write_text("only copy")
    if broken == "missing":
        shutil.rmtree(tree.managed.parent)
    else:

        def full(*_, **__):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(env.tools, "_install_upload", full)
    with pytest.raises(HTTPException) as refused:
        routes.remove_worktree(tree.id)
    assert (refused.value.detail["code"], refused.value.detail["paths"]) == ("edits", ["sheet.csv"])
    assert tree.copy().read_text() == "only copy"
    tree.copy().write_bytes(b"rent,900")
    if broken == "full":
        routes.remove_worktree(tree.id)
        assert not tree.root.exists()


def test_every_project_in_a_removed_worktree_keeps_its_edits(env, tree):  # noqa: F811
    nested = tree.root / "docs"
    nested.mkdir()
    for project_id, folder in (("p3", tree.root), ("p4", nested)):
        row = {"id": project_id, "name": project_id, "createdAt": 1, "updatedAt": 1}
        info = os.stat(folder)
        studio_db.upsert_chat_project(row, working_folder = (str(folder), (info.st_dev, info.st_ino)))
        tree.attach(project_id)
        tree.copy(project_id).write_text(f"of {project_id}")
    routes.remove_worktree(tree.id)
    for project_id in ("p3", "p4"):
        studio_db.set_chat_project_working_folder(project_id, None)
        assert tree.copy(project_id).read_text() == f"of {project_id}"


def test_a_worktree_stays_when_an_edit_changes_while_it_is_saved(tree, monkeypatch):
    tree.copy().write_text("before")
    copy_in = moved_chats._copy_in

    def copying(path, *rest):
        copy_in(path, *rest)
        Path(path).write_text("after")

    with monkeypatch.context() as saving:
        saving.setattr(moved_chats, "_copy_in", copying)
        with pytest.raises(HTTPException) as refused:
            routes.remove_worktree(tree.id)
    assert refused.value.detail["code"] == "changed"
    routes.remove_worktree(tree.id)
    assert tree.copy().with_name("sheet (2).csv").read_text() == "after"


def test_a_worktree_with_attachments_in_its_commits_is_removed(tree):
    tree.copy().write_text("committed")
    Checkout(tree.root).git("add -f .unsloth_attachments", "commit -qm sheet")
    routes.remove_worktree(tree.id)
    assert not tree.root.exists()


def test_only_a_tool_inside_a_worktree_keeps_it(env, tree, tmp_path):  # noqa: F811
    tree.copy()
    elsewhere, inside = (env.tools._call_started(str(at)) for at in (tmp_path, tree.root / "docs"))
    with pytest.raises(HTTPException) as refused:
        routes.remove_worktree(tree.id)
    assert refused.value.detail["code"] == "tools_busy"
    env.tools._call_finished(inside)
    routes.remove_worktree(tree.id)
    env.tools._call_finished(elsewhere)
    assert not tree.root.exists()


def test_only_the_owner_in_the_app_writes(env, project, monkeypatch):  # noqa: F811
    def denied(
        status,
        code = None,
        account = OWNER,
    ):
        with pytest.raises(HTTPException) as caught:
            run_as(account, lambda: routes.commit("p1", body))
        assert caught.value.status_code == status
        assert code is None or caught.value.detail["code"] == code

    project.write(main_py = "changed")
    body = routes.CommitRequest(message = "x", head = project.head)
    denied(403, account = as_api_caller(OWNER))
    denied(403, account = AccountContext("a" * 32, "alice"))
    with monkeypatch.context() as patch:
        patch.setitem(env.tools._workdir_calls, str(env.repo), [{}])
        denied(409, "tools_busy")
        assert routes.get_state("p1")["inUse"]
    assert not routes.get_state("p1")["inUse"]
    thread = {"id": "t1", "projectId": "p1", "modelType": "base", "createdAt": 1}
    studio_db.upsert_chat_thread(thread)
    with active_generations.ActiveGeneration(threading.Event(), thread_id = "t1"):
        assert routes.get_state("p1")["replying"] == ["t1"]
        denied(409, "replying")
        routes.set_identity("p1", routes.IdentityRequest(name = "Ada", email = "a@b.c"))
    assert routes.get_state("p1")["replying"] == []
    assert routes.commit("p1", body)["files"] == 1


def test_a_worktree_keeps_the_skill_choices_and_memories_of_its_project(project):
    from core import chat_memory

    def known(project_id):
        entries = chat_memory.read(project_id)["entries"]
        return {key: entry["value"] for key, entry in entries.items()}

    studio_db.update_chat_project("p1", {"skillChoices": {"house-style": False, "review": True}})
    chat_memory.update("p1", "rounding", "Totals use two decimals.", 0)
    made = routes.open_worktree("p1", routes.WorktreeRequest(branch = "topic"))
    assert made.skillChoices == {"house-style": False, "review": True}
    assert not made.folderSkills
    assert known(made.id) == {"rounding": "Totals use two decimals."}

    studio_db.update_chat_project(made.id, {"skillChoices": {"review": None}})
    chat_memory.update(made.id, "rounding", None, chat_memory.read(made.id)["revision"])
    revision = chat_memory.read(made.id)["revision"]
    # A tool without a new source cannot write after forgetting. A user edit can.
    with pytest.raises(ValueError, match = "forgotten"):
        chat_memory.update(made.id, "tax", "Tax is 21%.", revision)
    chat_memory.update(made.id, "tax", "Tax is 21%.", revision, user_edit = True)
    again = routes.open_worktree(made.id, routes.WorktreeRequest(branch = "deeper"))
    assert again.skillChoices == {"house-style": False}
    assert known(again.id) == {"tax": "Tax is 21%."}
    assert known("p1") == {"rounding": "Totals use two decimals."}
    assert routes.open_worktree("p1", routes.WorktreeRequest(branch = "topic")).id == made.id
    assert known(made.id) == {"tax": "Tax is 21%."}


def test_a_worktree_gets_its_own_project(project, monkeypatch):
    studio_db.update_chat_project("p1", {"sandboxWorkingFolder": True, "instructions": "Be brief"})
    body = routes.WorktreeRequest(branch = "topic")
    made = routes.open_worktree("p1", body)
    assert (made.name, made.instructions) == ("Repo (topic)", "Be brief")
    assert made.sandboxWorkingFolder and made.workingFolderBranch == "topic"
    assert routes.open_worktree("p1", body).id == made.id
    assert routes.remove_worktree(made.id).workingFolder is None
    assert not os.path.exists(made.workingFolder)
    monkeypatch.setattr("routes.chat_history._checked_project_folder", lambda path: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        routes.open_worktree("p1", routes.WorktreeRequest(branch = "again"))
    assert "again" not in project.names()
