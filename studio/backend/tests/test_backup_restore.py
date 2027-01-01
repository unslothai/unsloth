# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import errno
import hashlib
import json
import os
import secrets
import shutil
import sqlite3
import stat
import types
import zipfile
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest

from auth import storage
from core import library
from core.backup import BackupBusy, BackupError, archive, contents, jobs, restore
from core.inference import skills, tools
from storage import credential_secrets, library_db, providers_db, rag_db, sqlite_gate, studio_db
from utils import backup_settings
from utils.account_context import OWNER, AccountContext, bind_account, reset_account, run_as
from utils.paths import relocations

INSTALL = "a" * 32


@pytest.fixture
def root(tmp_path, monkeypatch):
    home = (tmp_path / "studio").resolve()
    _use_home(home, monkeypatch)
    token = bind_account(OWNER)
    storage.create_initial_user("unsloth", "owner-password", secrets.token_urlsafe(64))
    yield home
    reset_account(token)
    _let_go()
    monkeypatch.setattr(restore, "startup_error", None)


def _use_home(home, monkeypatch):
    _let_go()
    home.mkdir(parents = True, exist_ok = True)
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(home))
    monkeypatch.setattr(storage, "DB_PATH", home / "auth" / "auth.db")
    monkeypatch.setattr(storage, "_bootstrap_password", None)
    monkeypatch.setattr(storage, "_credential_encryption_key_cache", None)


def _let_go():
    restore._release_databases()
    relocations.forget_cache()
    storage._reset_api_key_hash_cache()


def _account(username):
    storage.create_initial_user(username, f"{username}-password", secrets.token_urlsafe(64))
    found = next(a for a in storage.list_accounts() if a["username"] == username)
    return AccountContext(found["account_id"], username)


def _write(path, data):
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_bytes(data)
    return path


def _setting(value = None):
    if value is not None:
        studio_db.upsert_app_settings({"personalization": value}, read_back = False)
    return studio_db.get_app_setting("personalization")


def _back_up(
    root,
    folder = None,
    *,
    media = False,
    accounts = None,
    **extra,
):
    folder = folder or root / "backups"
    folder.mkdir(exist_ok = True)
    return archive.create(
        root = root,
        folder = folder,
        account_ids = contents.managed_account_ids() if accounts is None else accounts,
        include_media = media,
        automatic = False,
        app_version = "test",
        install_id = INSTALL,
        **extra,
    )


def _restart():
    _let_go()
    result = restore.apply_pending_restore()
    _let_go()
    return result


def _tree(root):
    found = {}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        if path.is_dir() or name.startswith((".restore", "pre-restore-", "auth/", "backups/")):
            continue
        if name.endswith(contents.SQLITE_SIDECARS):
            continue
        if contents.split_account(name)[1] in contents.DATABASES:
            with sqlite3.connect(path) as conn:
                found[name] = sorted(conn.iterdump())
            conn.close()
        else:
            found[name] = path.read_bytes()
    return found


def _populate(root, word):
    _setting(word)
    _write(root / "library" / word, word.encode())
    _write(root / "characters" / f"{word}.img", b"img")
    _write(root / "images" / f"{word}.png", b"png")
    _write(root / "file_history" / "objects" / "ab" / word, b"blob")
    _write(root / "AGENTS.md", word.encode())
    _write(root / "assets" / "datasets" / "uploads" / f"{word}.csv", b"a,b")


def test_round_trip_for_the_owner_and_a_managed_account(root):
    alice, bob = _account("alice"), _account("bob")
    _populate(root, "before")
    home = root / "accounts" / alice.account_id
    run_as(alice, _setting, "alice before")
    _write(home / "transcripts" / "one.json", b"{}")
    _write(home / "skills" / "mine" / "SKILL.md", b"skill")
    old = _write(root / "library" / "old", b"old")
    os.utime(old, ns = (1_500_000_000_123_456_700, 1_500_000_000_123_456_700))
    made = _back_up(root)
    assert archive.is_generated_name(made.name)
    assert stat.S_IMODE(made.stat().st_mode) == 0o600 or os.name == "nt"

    _populate(root, "after")
    credential_secrets.save_hf_token("current")
    run_as(alice, credential_secrets.save_provider_api_key, "model", "new")
    run_as(alice, _setting, "alice after")
    _write(home / "transcripts" / "two.json", b"{}")
    run_as(bob, _setting, "bob has no part in the backup's accounts")
    old.unlink()
    changed = _tree(root)

    restore.stage(made)
    assert restore.pending_restore() == made.name
    assert _tree(root) == changed, "nothing changes before the restart"
    result = _restart()
    assert result["ok"] and restore.pending_restore() is None

    assert _setting() == "before" and run_as(alice, _setting) == "alice before"
    assert credential_secrets.get_hf_token() == "current"
    assert run_as(alice, credential_secrets.get_provider_api_key, "model") == "new"
    assert (root / "AGENTS.md").read_text() == "before"
    assert sorted(p.name for p in (root / "library").iterdir()) == ["before", "old"]
    assert old.stat().st_mtime_ns == 1_500_000_000_123_456_700
    assert [p.name for p in (home / "transcripts").iterdir()] == ["one.json"]
    assert (home / "skills" / "mine" / "SKILL.md").exists()
    assert (root / "images" / "after.png").exists(), "media the backup left out stays"
    assert contents.managed_account_ids() == [alice.account_id, bob.account_id]

    kept = Path(result["previous_data"])
    assert (kept / "library" / "after").read_bytes() == b"after"
    assert (kept / "accounts" / alice.account_id / "transcripts" / "two.json").exists()
    with sqlite3.connect(kept / "studio.db") as conn:
        saved = conn.execute("SELECT value_json FROM app_settings WHERE key = 'personalization'")
        assert json.loads(saved.fetchone()[0]) == "after"
    conn.close()
    assert not [p for p in (root / ".restore").iterdir() if p.is_dir()]
    assert _restart() is None, "applied once"


def _skills_folder():
    return skills._skill_roots()[0][1]


@pytest.mark.skipif(os.name == "nt", reason = "POSIX file permissions")
def test_restore_keeps_only_skill_scripts_executable(root):
    _setting("saved")
    home = root / "accounts" / _account("alice").account_id
    shared = _skills_folder()
    scripts = (home / "skills/mine/scripts/run", shared / "mine/run.sh")
    data = (shared / "mine/SKILL.md", root / "library/upload")
    for path in (*scripts, *data):
        _write(path, b"file").chmod(0o755)
    made = _back_up(root)
    shutil.rmtree(shared)
    restore.stage(made)
    assert _restart()["ok"]
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o700 for path in scripts)
    assert all(not path.stat().st_mode & 0o111 for path in data)


@pytest.mark.skipif(os.name == "nt", reason = "POSIX file permissions")
@pytest.mark.parametrize("layout", ["ordinary", "other drive", "docker", "managed"])
def test_only_the_owner_can_open_a_restored_skill(root, monkeypatch, layout):
    _setting("x")
    folder = _layout(root, monkeypatch, layout)
    skill = folder / "mine"
    _write(skill / "SKILL.md", b"text")
    _write(skill / "references/deep/notes.md", b"text")
    made = _back_up(root)
    shutil.rmtree(skill)
    if layout == "other drive":
        real = os.rename

        def rename(source, target):
            if folder in Path(target).parents and folder not in Path(source).parents:
                raise OSError(18, "Invalid cross-device link")
            real(source, target)

        monkeypatch.setattr(restore.os, "rename", rename)
    usual = os.umask(0o022)
    try:
        restore.stage(made)
        assert _restart()["ok"]
    finally:
        os.umask(usual)
    folders = (skill, skill / "references", skill / "references/deep")
    assert [oct(stat.S_IMODE(path.stat().st_mode)) for path in folders] == ["0o700"] * 3


def _personal():
    return {s["name"]: s["enabled"] for s in skills.list_skills() if s["source"] == "agents"}


def _files(folder):
    return {
        path.relative_to(folder).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in folder.rglob("*")
        if path.is_file()
    }


def _saved_skills(made):
    names = zipfile.ZipFile(made).namelist()
    return sorted(n.partition("skills/")[2] for n in names if "skills/" in n)


def test_skill_backups_do_not_include_previous_backups(root):
    skills.create_skill("mine", "A skill.", "Do this.")
    skill = _skills_folder() / "mine"
    _write(skill / "assets.zip", b"example")
    folder = skill / "backups"
    folder.mkdir()
    backup_settings.save({"folder": str(folder)})
    for _ in range(3):
        made = _back_up(root, backup_settings.folder_in_use())
        assert _saved_skills(made) == ["mine/SKILL.md", "mine/assets.zip"]


def _other_computer(
    tmp_path,
    monkeypatch,
    *,
    docker = False,
):
    home = (tmp_path / "other").resolve()
    _use_home(home, monkeypatch)
    storage.create_initial_user("unsloth", "other-password", secrets.token_urlsafe(64))
    (tmp_path / "other-user").mkdir()
    monkeypatch.setattr(skills, "_owner_home", lambda: tmp_path / "other-user")
    monkeypatch.delenv("UNSLOTH_STUDIO_SKILLS_HOME", raising = False)
    if docker:
        monkeypatch.setenv("UNSLOTH_STUDIO_SKILLS_HOME", str(home / "skills"))
    return home


@pytest.mark.parametrize("to_docker", [False, True])
@pytest.mark.parametrize("from_docker", [False, True])
def test_skills_come_back_on_another_computer(root, tmp_path, monkeypatch, from_docker, to_docker):
    _setting("mine")
    if from_docker:
        monkeypatch.setenv("UNSLOTH_STUDIO_SKILLS_HOME", str(root / "skills"))
    for name in ("mine", "unused"):
        skills.create_skill(name, "What it is for.", "Do this.")
    skills.set_skill_enabled("unused", False)
    made = _back_up(root)
    home = _other_computer(tmp_path, monkeypatch, docker = to_docker)
    if not to_docker:
        for name in ("theirs", "off-here"):
            skills.create_skill(name, "Another one.", "Keep.")
        skills.set_skill_enabled("off-here", False)
    before = _files(_skills_folder())
    for _ in range(2):
        restore.stage(made)
        result = _restart()
        assert result["ok"] and not result.get("warning")
        theirs = {} if to_docker else {"theirs": True, "off-here": False}
        assert _personal() == {"mine": True, "unused": False, **theirs}
        assert before.items() <= _files(_skills_folder()).items()
        assert (home / "skills").exists() == to_docker


def test_a_restore_changes_no_skill_that_is_there(root):
    _setting("x")
    skills.create_skill("edited", "Old.", "Old text.")
    skills.create_skill("local", "Old.", "Old text.")
    skills.set_skill_enabled("local", False)
    skills.create_skill("deleted", "Old.", "Old text.")
    made = _back_up(root)
    skills.update_skill("edited", "New.", "New text.")
    skills.set_skill_enabled("edited", False)
    skills.set_skill_enabled("local", True)
    skills.delete_skill("deleted")
    shared = _skills_folder()
    (shared / "empty").mkdir()
    before = _files(shared)
    settings = _personal()
    restore.stage(made)
    assert _restart()["ok"]
    after = _files(shared)
    assert before.items() <= after.items()
    assert set(after) - set(before) == {"deleted/SKILL.md"}
    assert _personal() == {**settings, "deleted": True}


def _layout(root, monkeypatch, layout):
    if layout == "managed":
        return root / "accounts" / _account("alice").account_id / "skills"
    if layout == "docker":
        monkeypatch.setenv("UNSLOTH_STUDIO_SKILLS_HOME", str(root / "skills"))
    return _skills_folder()


@pytest.mark.parametrize("layout", ["ordinary", "docker", "managed"])
def test_no_sign_in_of_a_skill_is_in_a_backup(root, tmp_path, monkeypatch, layout):
    _setting("x")
    skill = _layout(root, monkeypatch, layout) / "mail"
    kept = ("SKILL.md", "ca.pem", "deck.key", "references/tokens.json", "references/secrets.md")
    for name in kept:
        _write(skill / name, b"PK text")
    certificates = b"-----BEGIN CERTIFICATE-----\n" * 9000
    _write(skill / "ca.pem", certificates)
    secret = b"-----BEGIN PRIVATE KEY-----"
    _write(skill / "bundle.pem", certificates + secret)
    for name in (
        ".env",
        ".git/config",
        "scripts/.env.local",
        "scripts/prod.env",
        "scripts/.config/token",
        "scripts/server.key",
        "Server.PEM",
        "api.key",
        "id_ed25519",
        "id_ed25519_sk",
        "id_ecdsa_sk",
        "credentials.json",
        "application_default_credentials.json",
        "serviceAccount.json",
        "serviceAccountKey.json",
        "client_secret_1.apps.googleusercontent.com.json",
        "token.json",
        "secrets.yaml",
        "cookies.txt",
        "bundle.p12",
        "node_modules/x/index.js",
        "scripts/__pycache__/a.pyc",
        "env/pyvenv.cfg",
        "env/lib/x.py",
    ):
        _write(skill / name, b"made-up" if name == "api.key" else secret)
    if os.name != "nt":
        outside = _write(tmp_path / "outside" / "SKILL.md", secret).parent
        (skill.parent / "linked").symlink_to(outside)
        (skill / "shared").symlink_to(outside)
        (skill / "shared.md").symlink_to(outside / "SKILL.md")
    made = _back_up(root)
    assert _saved_skills(made) == sorted(f"mail/{name}" for name in kept)
    assert not any(
        secret in zipfile.ZipFile(made).read(n) for n in zipfile.ZipFile(made).namelist()
    )


@pytest.mark.parametrize("layout", ["docker", "managed"])
def test_what_a_backup_leaves_out_of_a_skill_stays_when_it_is_restored(
    root, tmp_path, monkeypatch, layout
):
    _setting("x")
    folder = _layout(root, monkeypatch, layout)
    _write(folder / "mine/SKILL.md", b"old")
    _write(folder / "mine/scripts/run.py", b"old")
    _write(folder / "mine/config/deep/credentials.json", b"old")
    made = _back_up(root)
    stays = (
        "mine/.env",
        "mine/scripts/.git/config",
        "mine/node_modules/x/index.js",
        "mine/config/deep/credentials.json",
    )
    _write(folder / "mine/added/notes.md", b"new")
    for name in (*stays, "mine/SKILL.md", "later/SKILL.md", "later/.env"):
        _write(folder / name, b"new")
    if os.name != "nt":
        (folder / "linked").symlink_to(_write(tmp_path / "linked/SKILL.md", b"x").parent)
    restore.stage(made)
    result = _restart()
    assert result["ok"]
    assert (folder / "mine/SKILL.md").read_bytes() == b"old"
    assert all((folder / name).read_bytes() == b"new" for name in stays)
    if os.name != "nt":
        assert (folder / "linked").is_symlink()
    assert not (folder / "later").exists()
    assert not (folder / "mine/added").exists()
    kept = Path(result["previous_data"]) / folder.relative_to(root)
    assert (kept / "mine/SKILL.md").read_bytes() == b"new" and (kept / "later/.env").exists()


@pytest.mark.parametrize("problem", ["crash", "full"])
@pytest.mark.parametrize("layout", ["docker", "managed"])
def test_what_stays_in_a_skill_is_never_half_there(root, monkeypatch, layout, problem):
    _setting("x")
    skill = _layout(root, monkeypatch, layout) / "mine"
    _write(skill / "SKILL.md", b"text")
    made = _back_up(root)
    packages = {f"node_modules/{n}/index.js": b"whole" for n in range(3)}
    for name, data in {".env": b"KEY", **packages}.items():
        _write(skill / name, data)

    def copy(_source, target, **_):
        _write(Path(target) / "0/index.js", b"half")
        raise _Crash() if problem == "crash" else OSError(28, "No space left on device")

    restore.stage(made)
    with monkeypatch.context() as patched:
        patched.setattr(restore.shutil, "copytree", copy)
        if problem == "crash":
            with pytest.raises(_Crash):
                _restart()
        else:
            assert _restart()["ok"]
    if problem == "crash":
        assert _restart()["ok"]
    assert (skill / ".env").read_bytes() == b"KEY"
    kept = {p.relative_to(skill).as_posix(): p.read_bytes() for p in skill.rglob("*.js")}
    assert kept == (packages if problem == "crash" else {})


@pytest.mark.parametrize("layout", ["ordinary", "docker", "managed"])
def test_a_backup_without_skills_takes_none_away(root, monkeypatch, layout):
    _setting("x")
    folder = _layout(root, monkeypatch, layout)
    made = _back_up(root)
    _write(folder / "mine/SKILL.md", b"---\nname: mine\ndescription: x\n---\nDo.")
    switches = _write(folder.parent / "skill-overrides.json", b'{"mine": false}')
    if layout == "ordinary":
        switches = _write(root / "skill-overrides.json", b'{"mine": false}')
    before = _files(folder)
    restore.stage(made)
    assert _restart()["ok"]
    assert _files(folder) == before
    assert json.loads(switches.read_text()) == {"mine": False}


@pytest.mark.skipif(os.name == "nt", reason = "Windows has no such names")
def test_a_skill_with_names_other_systems_refuse_does_not_spoil_the_backup(root):
    _setting("x")
    shared = _skills_folder()
    if (_write(shared / "Notes/SKILL.md", b"upper").parent.parent / "notes").exists():
        pytest.skip(reason = "Case-insensitive filesystems cannot store both Notes and notes")
    names = ("notes/SKILL.md", "notes/skill.md", "notes/aux.js", "notes/a:b", "notes/end.")
    for name in names:
        _write(shared / name, b"lower")
    made = _back_up(root)
    assert _saved_skills(made) == ["notes/SKILL.md"]
    assert zipfile.ZipFile(made).read("skills/notes/SKILL.md") == b"lower"


@pytest.mark.parametrize("action", ["edit", "add", "remove"])
def test_a_skill_that_changes_does_not_stop_the_backup(root, action):
    _setting("x")
    shared = _skills_folder()
    _write(shared / "a/SKILL.md", b"first")
    _write(shared / "z/SKILL.md", b"last")

    def change(progress):
        if action == "remove":
            shutil.rmtree(shared / "z", ignore_errors = True)
        else:
            _write(
                shared / ("z/SKILL.md" if action == "edit" else "new/SKILL.md"),
                b"longer than before",
            )

    made = _back_up(root, progress = change)
    assert _saved_skills(made) == ["a/SKILL.md", "z/SKILL.md"][: 1 if action == "remove" else 2]
    assert _setting("later")
    restore.stage(made)
    assert _restart()["ok"] and _setting() == "x"


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason = "needs a file it may not read")
@pytest.mark.parametrize("mode", [0, 0o444])
def test_a_skill_that_cannot_be_read_does_not_stop_the_backup(root, mode):
    _setting("x")
    shared = _skills_folder()
    for name in ("mine/SKILL.md", "mine/private.md", "closed/SKILL.md"):
        _write(shared / name, b"x")
    (shared / "mine/private.md").chmod(0)
    (shared / "closed").chmod(mode)
    try:
        assert _saved_skills(_back_up(root)) == ["mine/SKILL.md"]
    finally:
        (shared / "closed").chmod(0o700)


@pytest.mark.parametrize("problem", ["file", "link", "full"])
def test_a_skill_that_cannot_be_added_is_named_and_the_rest_is_restored(
    root, tmp_path, monkeypatch, problem
):
    _setting("before")
    skills.create_skill("mine", "a", "b")
    made = _back_up(root)
    _setting("after")
    home = _other_computer(tmp_path, monkeypatch)
    shared = _skills_folder()
    if problem == "file":
        shared.parent.write_text("in the way")
    elif problem == "link":
        if os.name == "nt":
            pytest.skip(reason = "Windows symlinks require developer mode or elevated privileges")
        _write(tmp_path / "dotfiles/theirs/SKILL.md", b"x")
        shared.parent.mkdir()
        shared.symlink_to(tmp_path / "dotfiles")
    else:
        real = os.rename

        def rename(source, target):
            if shared in Path(target).parents:
                raise OSError(18, "Invalid cross-device link")
            real(source, target)

        def copy(source, target, **_):
            _write(Path(target) / "SKILL.md", b"half")
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(restore.os, "rename", rename)
        monkeypatch.setattr(restore.shutil, "copytree", copy)
    restore.stage(made)
    result = _restart()
    assert result["ok"] and _setting() == "before" and restore.last_restore() == result
    assert str(shared) in result["warning"] and result["warning"].endswith(": mine.")
    assert not list(tmp_path.rglob(".mine.*"))
    if problem == "link":
        assert [p.name for p in (tmp_path / "dotfiles").iterdir()] == ["theirs"]
    assert not (home / "skills").exists()


def test_skills_are_copied_to_another_drive_and_a_crash_leaves_no_half_skill(
    root, tmp_path, monkeypatch
):
    _setting("x")
    for name in ("one", "two"):
        _write(_skills_folder() / name / "SKILL.md", name.encode())
    made = _back_up(root)
    _other_computer(tmp_path, monkeypatch)
    shared, real = _skills_folder(), os.rename
    calls = []

    def rename(source, target):
        if shared in Path(target).parents:
            if shared not in Path(source).parents:
                raise OSError(18, "Invalid cross-device link")
            calls.append(target)
            if len(calls) == 2:
                raise _Crash()
        real(source, target)

    monkeypatch.setattr(restore.os, "rename", rename)
    restore.stage(made)
    with pytest.raises(_Crash):
        _restart()
    assert (shared / "one/SKILL.md").exists() and not (shared / "two").exists()
    assert _restart()["ok"]
    assert sorted(p.name for p in shared.iterdir()) == ["one", "two"]


def test_nothing_that_signs_in_is_in_a_backup(root):
    _account("alice")
    _setting("x")
    credential_secrets.save_hf_token("local")
    _write(root / "mcp-oauth-tokens" / "token", b"secret")
    _write(root / "security" / "remote_code_approvals.json", b"{}")
    _write(root / "outputs" / "run" / "model.safetensors", b"weights")
    _write(root / "library" / ".x.lock", b"")
    outside = _write(root.parent / "outside", b"secret")
    if os.name != "nt":
        (root / "library" / "link").symlink_to(outside)
    with zipfile.ZipFile(_back_up(root)) as backup:
        assert backup.namelist() == ["studio.db", "manifest.json"]
        copy = _write(root.parent / "copy.db", backup.read("studio.db"))
    with sqlite3.connect(copy) as db:
        assert not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='credential_secrets'"
        ).fetchone()
    db.close()
    assert credential_secrets.get_hf_token() == "local"
    excluded = (
        "auth mcp-oauth-tokens security outputs exports runs loras controlnets embeddings "
        "upscale_models cache compiled_cache search_thumbs data-designer logs run "
        "orphaned-projects tool-output-records bin share python unsloth_studio llama.cpp "
        "audio.cpp engines backups"
    ).split()
    assert set(contents.item_names(True)).isdisjoint([*excluded, "project folders"])


@pytest.mark.parametrize("action", ["upload", "edit", "remove", "attachment", "avatar", "media"])
def test_files_changed_during_backup_are_not_published(root, action):
    from core import chat_originals, library

    upload = library.save_upload("before.txt", "text/plain", [b"hello"])
    changed = False

    def change(progress):
        nonlocal changed
        if changed or (action in ("edit", "remove") and not progress):
            return
        changed = True
        if action == "attachment":
            digest, size = chat_originals.save([b"new"])
            studio_db.upsert_chat_thread({"id": "t", "modelType": "base", "createdAt": 1})
            file = {"id": "a", "name": "note", "original": {"sha256": digest, "sizeBytes": size}}
            studio_db.upsert_chat_message(
                dict(id = "m", threadId = "t", role = "user", content = [], createdAt = 1, attachments = [file])
            )
            assert digest in studio_db.referenced_chat_original_hashes()
        elif action == "avatar":
            _write(root / "characters" / "new.png", b"new")
        elif action == "media":
            _write(root / "images" / "new.png", b"new")
        elif action == "upload":
            library.save_upload("another.txt", "text/plain", [b"second"])
        elif action == "edit":
            library.write_upload_text(upload["id"], "new text is longer")
        else:
            library.upload_path(upload["id"]).unlink()

    with pytest.raises(BackupError, match = "changed"):
        _back_up(root, progress = change, media = action == "media")
    assert changed and not list((root / "backups").iterdir())


def test_a_search_index_saved_during_a_backup_does_not_stop_it(root):
    account = _account("ada")
    for user in (OWNER, account):
        _write(run_as(user, rag_db.rag_db_path).parent / "rag_ann" / "old.usearch", b"index")
    skill = _write(skills.owner_skills_root() / "mine" / "rag" / "rag_ann" / "notes.md", b"mine")
    _write(skill.parents[2] / "SKILL.md", b"---\nname: mine\n---\n")

    made = _back_up(
        root, progress = lambda _done: _write(root / "rag" / "rag_ann" / "new.usearch", b"index")
    )

    with zipfile.ZipFile(made) as backup:
        found = [name for name in backup.namelist() if "rag_ann" in name]
    assert found == ["skills/mine/rag/rag_ann/notes.md"]


def test_a_backup_that_holds_a_search_index_can_still_be_restored(root, monkeypatch):
    index = _write(root / "rag" / "rag_ann" / "old.usearch", b"index")
    _setting("before")
    with monkeypatch.context() as older:
        older.setattr(contents, "_SKIPPED_FOLDERS", {"file_history/objects/tmp"}, raising = False)
        made = _back_up(root)
    index.unlink()
    _setting("after")
    _restore(made)
    assert _setting() == "before" and index.read_bytes() == b"index"


def test_file_history_changed_before_snapshot(root):
    from core.inference.file_history import FileHistory

    _setting("before")
    history = FileHistory(str(root / "file_history"))
    work = root.parent / "work"
    work.mkdir()
    token = history.begin("chat", str(work), "turn", {})

    def write_file(_progress):
        if not token.done:
            info = _write(work / "note", b"new").stat()
            history.end(token, {"note": (info.st_mtime_ns, info.st_size)})

    try:
        with pytest.raises(BackupError, match = "file history"):
            _back_up(root, progress = write_file)
        assert token.done and not list((root / "backups").iterdir())
        made = _back_up(root)
        (digest,) = history._db.execute("SELECT after_blob FROM file_versions").fetchone()
        with zipfile.ZipFile(made) as backup:
            assert f"file_history/objects/{digest[:2]}/{digest[2:]}" in backup.namelist()
    finally:
        history._db.close()


@pytest.fixture
def upload_document(root):
    from core.rag.store import create_document

    path = root / "rag" / "uploads" / "doc.txt"
    path.parent.mkdir(parents = True)
    database = root / "rag" / "rag.db"
    with closing(sqlite3.connect(database)) as conn:
        rag_db._ensure_schema(conn)

    def upload(_progress = 0):
        if not path.exists():
            path.write_bytes(b"new")
            with closing(sqlite3.connect(database)) as conn:
                create_document(
                    conn, scope = "chat", filename = path.name, sha256 = "x", stored_path = str(path)
                )

    return upload


def test_document_uploaded_before_snapshot(root, upload_document):
    _setting("before")
    with pytest.raises(BackupError, match = "changed"):
        _back_up(root, progress = upload_document)
    assert not list((root / "backups").iterdir())
    with zipfile.ZipFile(_back_up(root)) as backup:
        assert backup.read("rag/uploads/doc.txt") == b"new"


def test_a_database_in_use_is_copied_with_what_only_its_wal_holds(root):
    conn = studio_db.get_connection()
    try:
        conn.execute("PRAGMA wal_autocheckpoint = 0")
        conn.execute(
            "INSERT INTO app_settings (key, value_json, updated_at) VALUES ('k', '\"wal\"', '')"
        )
        conn.commit()
        assert (root / "studio.db-wal").stat().st_size > 0
        conn.execute("UPDATE app_settings SET value_json = '\"open\"' WHERE key = 'k'")
        made = _back_up(root)
        conn.rollback()
    finally:
        conn.close()
    copy = root.parent / "copy.db"
    copy.write_bytes(zipfile.ZipFile(made).read("studio.db"))
    with sqlite3.connect(copy) as check:
        assert check.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        row = check.execute("SELECT value_json FROM app_settings WHERE key = 'k'").fetchone()
    check.close()
    assert row == ('"wal"',)


_STRICT = (
    {
        "network_firewall": {
            "mode": "allowlist",
            "allowed_sites": ["a.example"],
            "blocked_sites": ["b.example"],
        },
        "web_search_blocked_sites": ["b.example"],
        "sandbox_memory_limit_gb": 2,
        "sandbox_file_size_limit_mb": 10,
        "openai_api_auto_switch_model": False,
        "openai_api_auto_download_model": False,
        "chat_memory_enabled": False,
        "learned_memory_enabled": False,
        "hub_repos_fetched_with_a_request_token": {"model:me/private": {"at": 1, "by": "x"}},
        "hub_hf_credential_identities_seen": {"x": {"at": 1}},
    },
    {
        "permissionMode": "ask",
        "confirmToolCalls": True,
        "sandboxLevel": "high",
        "researchWebsitePolicy": {"allowedDomains": [], "blockedDomains": ["b.example"]},
        "allowArtifactNetworkAccess": False,
    },
)
_LOOSE = (
    {
        "network_firewall": {"mode": "open", "allowed_sites": [], "blocked_sites": []},
        "web_search_blocked_sites": [],
        "sandbox_memory_limit_gb": None,
        "sandbox_file_size_limit_mb": 4096,
        "openai_api_auto_switch_model": True,
        "openai_api_auto_download_model": True,
        "chat_memory_enabled": True,
        "learned_memory_enabled": True,
        "hub_repos_fetched_with_a_request_token": {},
        "hub_hf_credential_identities_seen": {},
    },
    {
        "permissionMode": "off",
        "confirmToolCalls": False,
        "sandboxLevel": "low",
        "researchWebsitePolicy": {"allowedDomains": [], "blockedDomains": []},
        "allowArtifactNetworkAccess": True,
    },
)
_UNSET = ({}, {})
_DEFAULT = (
    {
        **_LOOSE[0],
        "openai_api_auto_switch_model": False,
        "openai_api_auto_download_model": False,
        "learned_memory_enabled": False,
    },
    {
        **_LOOSE[1],
        "permissionMode": "auto",
        "confirmToolCalls": True,
        "sandboxLevel": "high",
        "allowArtifactNetworkAccess": False,
    },
)


def _limit(app, chat):
    studio_db.upsert_app_settings(app, read_back = False)
    studio_db.upsert_chat_settings(chat)


def _limits():
    app, chat = studio_db.get_app_settings(list(_STRICT[0])), studio_db.list_chat_settings()
    return app, {key: chat[key] for key in _STRICT[1] if key in chat}


@pytest.mark.parametrize("managed", [False, True])
@pytest.mark.parametrize(
    "saved, here, after",
    [
        (_LOOSE, _STRICT, _STRICT),
        (_UNSET, _STRICT, _STRICT),
        (_STRICT, _LOOSE, _STRICT),
        (_STRICT, _UNSET, _STRICT),
        (_LOOSE, _UNSET, _LOOSE),
        (_UNSET, _LOOSE, _DEFAULT),
    ],
    ids = [
        "set since",
        "first set since",
        "lifted since",
        "new here",
        "new here, loose",
        "loose since",
    ],
)
def test_a_restore_keeps_the_stricter_limits(
    root, tmp_path, monkeypatch, managed, saved, here, after
):
    account = _account("alice") if managed else OWNER
    run_as(account, _limit, *saved)
    run_as(account, studio_db.upsert_chat_settings, {"searchImages": True})
    made = _back_up(root)
    if managed:
        _let_go()
        shutil.rmtree(root / "accounts")
    else:
        _use_home((tmp_path / "other").resolve(), monkeypatch)
        storage.create_initial_user("unsloth", "other-password", secrets.token_urlsafe(64))
    run_as(account, _limit, *here)
    run_as(account, studio_db.upsert_chat_settings, {"searchImages": False})
    for _ in range(2):
        restore.stage(made)
        assert _restart()["ok"]
        assert run_as(account, _limits) == after
        assert run_as(account, studio_db.list_chat_settings)["searchImages"] is True


def _access(
    mode,
    allowed = (),
    blocked = (),
):
    return {"mode": mode, "allowed_sites": list(allowed), "blocked_sites": list(blocked)}


@pytest.mark.parametrize(
    "key, here, saved, after",
    [
        (
            "network_firewall",
            _access("allowlist", ["a.com", "docs.b.com"], ["x.com"]),
            _access("allowlist", ["b.com", "c.com"], ["y.com"]),
            _access("allowlist", ["docs.b.com"], ["x.com", "y.com"]),
        ),
        (
            "network_firewall",
            _access("ask", ["a.com", "b.com"]),
            _access("allowlist", ["b.com"]),
            _access("allowlist", ["b.com"]),
        ),
        (
            "network_firewall",
            _access("open", ["a.com"], ["x.com"]),
            _access("ask", ["b.com"]),
            _access("ask", ["b.com"], ["x.com"]),
        ),
        ("network_firewall", _access("newer"), _access("ask"), _access("ask")),
        ("network_firewall", "damaged", _access("ask"), _access("ask")),
        ("web_search_blocked_sites", list("abc"), list("cd"), list("abcd")),
        ("sandbox_memory_limit_gb", 4096, None, None),
        ("sandbox_memory_limit_gb", None, 1, 1),
        ("chat_memory_enabled", "newer", False, False),
        ("permissionMode", "newer", "off", "auto"),
        ("permissionMode", "ask", "newer", "ask"),
        (
            "researchWebsitePolicy",
            {"allowedDomains": ["a.com"], "blockedDomains": ["x.com"]},
            {"allowedDomains": [], "blockedDomains": ["y.com"]},
            {"allowedDomains": ["a.com"], "blockedDomains": ["x.com", "y.com"]},
        ),
        (
            "researchWebsitePolicy",
            {"allowedDomains": ["a.com"], "blockedDomains": []},
            {"allowedDomains": ["b.com"], "blockedDomains": []},
            {"allowedDomains": ["invalid"], "blockedDomains": []},
        ),
    ],
)
def test_the_stricter_value_of_a_limit(key, here, saved, after):
    settings = restore.limits.SETTINGS
    assert {**settings["app_settings"], **settings["chat_settings"]}[key](here, saved) == after


def _chat(
    name,
    settings,
    memory_off = False,
):
    studio_db.upsert_chat_thread(
        {"id": name, "title": name, "modelType": "base", "createdAt": 1, "settings": settings}
    )
    studio_db.upsert_app_settings({f"memory_disabled:{name}": memory_off}, read_back = False)


def test_a_restore_keeps_the_stricter_limits_of_a_chat(root):
    studio_db.upsert_chat_settings({"permissionMode": "off"})
    loose = {"permissionMode": "off", "fullAccess": True, "temperature": 0.3}
    strict = {"permissionMode": "ask", "fullAccess": False, "temperature": 0.9}
    _chat("limited", loose)
    _chat("lifted", strict, True)
    _chat("deleted", loose)
    _chat("plain", None)
    made = _back_up(root)
    _chat("limited", strict, True)
    _chat("lifted", loose)
    studio_db.delete_chat_threads(["deleted"])
    _chat("plain", {"permissionMode": "auto"})
    restore.stage(made)
    assert _restart()["ok"]
    after = {
        "limited": ({**strict, "temperature": 0.3}, True),
        "lifted": (strict, True),
        "deleted": (loose, False),
        "plain": ({"permissionMode": "auto"}, False),
    }
    for name, (settings, memory_off) in after.items():
        assert studio_db.get_chat_thread(name)["settings"] == settings
        assert studio_db.get_app_setting(f"memory_disabled:{name}") is memory_off


def test_a_chat_new_here_still_follows_the_restored_default(root, tmp_path, monkeypatch):
    studio_db.upsert_chat_settings({"permissionMode": "off"})
    _chat("inherited", {"temperature": 0.3})
    made = _back_up(root)
    _use_home(tmp_path / "other", monkeypatch)
    storage.create_initial_user("unsloth", "other-password", secrets.token_urlsafe(64))
    _setting("fresh")
    restore.stage(made)
    assert _restart()["ok"]
    assert studio_db.list_chat_settings()["permissionMode"] == "off"
    assert studio_db.get_chat_thread("inherited")["settings"] == {"temperature": 0.3}


def test_a_restore_keeps_the_stricter_limits_of_a_project(root):
    loose = {"memoryMode": "default", "sandboxWorkingFolder": False, "folderSkills": True}
    strict = {"memoryMode": "off", "sandboxWorkingFolder": True, "folderSkills": False}
    projects = {"limited": (loose, strict), "lifted": (strict, loose), "loose": (loose, loose)}
    for name in projects:
        studio_db.upsert_chat_project({"id": name, "name": name, "createdAt": 1, "updatedAt": 1})
        studio_db.update_chat_project(name, projects[name][0])
    made = _back_up(root)
    for name in projects:
        studio_db.update_chat_project(name, projects[name][1])
    restore.stage(made)
    assert _restart()["ok"]
    for name in projects:
        project = studio_db.get_chat_project(name)
        assert {key: project[key] for key in loose} == (loose if name == "loose" else strict)


@pytest.mark.parametrize("damaged", ["older version here", "older version saved", "damaged here"])
def test_unreadable_chats_do_not_stop_a_restore(root, damaged):
    def _older():
        with closing(studio_db.get_connection()) as conn, conn:
            conn.execute("ALTER TABLE chat_threads RENAME COLUMN settings_json TO older")

    _limit(*_LOOSE)
    _setting("before")
    if damaged == "older version saved":
        _older()
    made = _back_up(root)
    _limit(*_STRICT)
    if damaged == "older version here":
        _older()
    restore.stage(made)
    _let_go()
    if damaged == "damaged here":
        with closing(sqlite3.connect(root / "studio.db")) as conn:
            page = conn.execute(
                "SELECT rootpage FROM sqlite_master WHERE name = 'chat_threads'"
            ).fetchone()[0]
            size = conn.execute("PRAGMA page_size").fetchone()[0]
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        with open(root / "studio.db", "r+b") as handle:
            handle.seek((page - 1) * size)
            handle.write(b"\xff" * size)
    assert _restart()["ok"] and _setting() == "before"
    assert _limits() == _STRICT


@pytest.mark.parametrize("media", [False, True])
def test_restore_keeps_external_files_and_resets_only_restored_locations(root, tmp_path, media):
    _setting("original")
    for key in ("uploads", "images"):
        path = tmp_path / key
        _write(path / "one.txt", b"saved")
        relocations.set_chosen(key, path)
    made = _back_up(root, media = media)
    for key in ("uploads", "images"):
        _write(tmp_path / key / "one.txt", b"later")
    restore.stage(made)
    assert _restart()["ok"]
    assert (root / "library" / "one.txt").read_bytes() == b"saved"
    assert relocations.chosen("uploads") is None
    assert relocations.chosen("images") == (None if media else tmp_path / "images")
    for key in ("uploads", "images"):
        assert (tmp_path / key / "one.txt").read_bytes() == b"later"


def test_restoring_on_another_install(root, tmp_path, monkeypatch, upload_document):
    alice = _account("alice")
    run_as(alice, _setting, "alice")
    credential_secrets.save_hf_token("hf_secret")
    studio_db.upsert_app_settings(
        {
            "keyless_api_access_scope": "full",
            "backup": {"folder": "/old"},
            "personalization": "mine",
        },
        read_back = False,
    )
    upload_document()
    made = _back_up(root)

    other = (tmp_path / "other").resolve()
    _use_home(other, monkeypatch)
    storage.create_initial_user("unsloth", "other-password", secrets.token_urlsafe(64))
    studio_db.upsert_app_settings({"backup": {"folder": "/new"}}, read_back = False)
    providers_db.create_provider("local", "custom", "Local", "https://example.org")
    credential_secrets.save_provider_api_key("local", "destination")
    required = sum(
        e.size for e in archive.inspect(made).entries if not e.name.startswith("accounts/")
    )
    usage = shutil.disk_usage(other)
    monkeypatch.setattr(
        shutil, "disk_usage", lambda _: usage._replace(free = required + archive._SPARE_BYTES)
    )
    monkeypatch.setattr(os, "sync", lambda: pytest.fail("flushed unrelated disks"), raising = False)
    restore.stage(made)
    assert _restart()["ok"]

    assert _setting() == "mine"
    assert studio_db.get_app_setting("keyless_api_access_scope") is None
    assert studio_db.get_app_setting("backup") == {"folder": "/new"}
    assert not (other / "accounts").exists(), "alice has no account here"
    assert credential_secrets.get_hf_token_with_presence() == (None, False)
    assert providers_db.get_own_provider("local")["base_url"] == "https://example.org"
    assert credential_secrets.get_provider_api_key("local") == "destination"
    credential_secrets.save_hf_token("hf_new")
    assert credential_secrets.get_hf_token() == "hf_new"
    conn = sqlite3.connect(other / "rag" / "rag.db")
    assert conn.execute("SELECT stored_path FROM documents").fetchone() == (
        str(other / "rag" / "uploads" / "doc.txt"),
    )
    conn.close()


@pytest.fixture
def documents(tmp_path, monkeypatch):
    def use(name):
        home = tmp_path.resolve() / name
        monkeypatch.setenv("UNSLOTH_STUDIO_DOCUMENTS_HOME", str(home))
        return home / "Unsloth Studio" / "Projects"

    monkeypatch.delenv("UNSLOTH_STUDIO_PROJECTS_HOME", raising = False)
    return use


TRIP = "aaaaaaaa-1"


def _project(id = TRIP, **extra):
    row = {"id": id, "name": "Trip", "createdAt": 1, "updatedAt": 1, **extra}
    folder = Path(studio_db.upsert_chat_project(row)["rootPath"])
    (folder / "sandbox" / "plan.txt").write_text("by train")
    return folder


def _folder(id = TRIP):
    folder = Path(studio_db.ensure_chat_project_workspace(id)["rootPath"])
    assert (folder / "sandbox").is_dir()
    return folder


def _set_project(column, value):
    conn = studio_db.get_connection()
    conn.execute(f"UPDATE chat_projects SET {column} = ?", (value,))
    conn.commit()
    conn.close()


def _same_install():
    studio_db.upsert_app_settings({"backup": {"install_id": INSTALL}}, read_back = False)


def _restore(made):
    restore.stage(made)
    assert _restart()["ok"]


@pytest.mark.parametrize(
    "old",
    [
        None,
        r"C:\Users\ann\Documents\Unsloth Studio\Projects\Trip-aaaaaaaa",
        "/Users/ann/Documents/Unsloth Studio/Projects/Trip-aaaaaaaa",
        "/opt/unsloth-studio/documents/Unsloth Studio/Projects/Trip-aaaaaaaa",
    ],
)
def test_projects_work_on_another_computer(root, tmp_path, monkeypatch, documents, old):
    alice = _account("alice")
    documents("old")
    for account in (OWNER, alice):
        run_as(account, _project, instructions = "Be brief")
        run_as(account, studio_db.update_chat_project, TRIP, {"name": "Holiday"})
        run_as(account, _set_project, "working_folder", str(tmp_path / "old" / "own"))
        if old:
            run_as(account, _set_project, "root_path", old)
    made = _back_up(root)
    (tmp_path / "old").rename(tmp_path / "old computer")

    other = (tmp_path / "other").resolve()
    shutil.copytree(root / "auth", other / "auth")
    _use_home(other, monkeypatch)
    new = documents("new")
    _restore(made)
    accounts = new.parent / "Accounts" / alice.account_id / "Projects"
    for account, home in ((OWNER, new), (alice, accounts)):
        assert run_as(account, _folder) == home / "Trip-aaaaaaaa"
        project = run_as(account, studio_db.get_chat_project, TRIP)
        assert (project["name"], project["instructions"]) == ("Holiday", "Be brief")


@pytest.mark.parametrize("left", [None, (), ("lost.txt",)])
def test_a_restore_keeps_projects_on_an_unplugged_drive(root, tmp_path, documents, left):
    drive = tmp_path.resolve() / "drive"
    drive.mkdir()
    alice = _account("alice")
    documents("drive/documents")
    studio_db.upsert_app_settings({"projects_home": str(drive)}, read_back = False)
    _same_install()
    folders = {account: run_as(account, _project) for account in (OWNER, alice)}
    for account in folders:
        run_as(account, studio_db.update_chat_project, TRIP, {"name": "Holiday"})
    assert folders[OWNER].parent == drive
    made = _back_up(root)
    drive.rename(tmp_path / "unplugged")
    if left is not None:
        for name in left:
            _write(drive / name, b"")
        drive.mkdir(exist_ok = True)
    for _ in range(2):
        _restore(made)
        for account in folders:
            with pytest.raises(studio_db.ProjectWorkspaceUnavailableError, match = "Reconnect"):
                run_as(account, studio_db.ensure_chat_project_workspace, TRIP)
    assert [path.name for path in drive.glob("*")] == list(left or ())
    shutil.rmtree(drive, ignore_errors = True)
    (tmp_path / "unplugged").rename(drive)
    for account, folder in folders.items():
        assert run_as(account, _folder) == folder
        assert (folder / "sandbox" / "plan.txt").read_text() == "by train"


@pytest.mark.parametrize("chosen", [False, True])
@pytest.mark.parametrize("alone", [False, True])
def test_a_deleted_project_comes_back_with_a_folder(
    root, linkable_tmp_path, documents, chosen, alone
):
    documents(linkable_tmp_path / "documents")
    if chosen:
        home = linkable_tmp_path / "chosen"
        home.mkdir()
        studio_db.upsert_app_settings({"projects_home": str(home.resolve())}, read_back = False)
    _same_install()
    folder = _project()
    if not alone:
        _project("bbbbbbbb-1")
    made = _back_up(root)
    studio_db.delete_chat_project(TRIP, delete_files = True)
    assert not folder.exists()
    _restore(made)
    if chosen and alone:
        with pytest.raises(studio_db.ProjectWorkspaceUnavailableError):
            _folder()
        assert not folder.exists()
    else:
        assert _folder() == folder


def test_an_account_that_only_listed_providers_does_not_stop_a_restore(root):
    alice = _account("alice")
    _setting("before")
    run_as(alice, providers_db.list_providers)
    made = _back_up(root)
    _setting("after")
    _restore(made)
    assert _setting() == "before"
    assert run_as(alice, studio_db.list_chat_projects) == []


def test_a_restore_reads_the_open_database_through_the_gate(root, monkeypatch):
    _setting("before")
    made = _back_up(root)
    live, opened = (root / "studio.db").resolve(), []
    connect = sqlite3.connect

    def note(database, *args, **kwargs):
        if live.as_uri() in str(database) or str(database) == str(live):
            opened.append(kwargs.get("factory"))
        return connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", note)
    restore.stage(made)
    assert opened and set(opened) == {sqlite_gate.GatedConnection}


def test_restoring_again_keeps_the_folder_a_project_has_here(
    root, tmp_path, monkeypatch, documents
):
    documents("first")
    first = _project()
    made = _back_up(root)
    (tmp_path / "first").rename(tmp_path / "first computer")
    other = (tmp_path / "other").resolve()
    _use_home(other, monkeypatch)
    documents("second")
    _restore(made)
    second = _folder()
    (second / "sandbox" / "new.txt").write_text("made here")
    studio_db.update_chat_project(TRIP, {"name": "Holiday"})
    (tmp_path / "chosen").mkdir()
    studio_db.upsert_app_settings({"projects_home": str(tmp_path / "chosen")}, read_back = False)
    for _ in range(2):
        _restore(made)
        assert _folder() == second
    back = _back_up(other)
    (tmp_path / "second").rename(tmp_path / "second computer")

    _use_home(root, monkeypatch)
    documents("first")
    (tmp_path / "first computer").rename(tmp_path / "first")
    _restore(back)
    assert _folder() == first and (first / "sandbox" / "plan.txt").exists()


def _rewrite(
    made,
    change,
    target_name = "unsloth-backup-bad.zip",
):
    with zipfile.ZipFile(made) as source:
        members = {name: source.read(name) for name in source.namelist()}
    manifest = json.loads(members.pop("manifest.json"))
    change(manifest, members)
    target = made.with_name(target_name)
    with zipfile.ZipFile(target, "w") as output:
        for name, data in members.items():
            output.writestr(name, data)
        output.writestr("manifest.json", json.dumps(manifest))
    return target


def _entry(name, data):
    digest = hashlib.sha256(data).hexdigest()
    return {"path": name, "size": len(data), "sha256": digest, "mtime_ns": 0}


def _plant(name, info = None):
    def _change(manifest, members):
        members[info or name] = b"planted"
        manifest["files"].append(_entry(name, b"planted"))

    return _change


def _symlink(name):
    info = zipfile.ZipInfo(name)
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    return _plant(name, info)


@pytest.mark.parametrize(
    "change",
    [
        _plant("../evil"),
        _plant("/etc/evil"),
        _plant("auth/auth.db"),
        _plant("accounts/unlisted/AGENTS.md"),
        _plant("sandbox/chat/../../../../evil"),
        _symlink("library/link"),
        lambda manifest, members: members.update({"library/unlisted": b"x"}),
        lambda manifest, members: members.pop("AGENTS.md"),
        lambda manifest, members: members.update({"AGENTS.md": b"tampered"[:6]}),
        lambda manifest, members: manifest.update(format_version = archive.FORMAT_VERSION + 1),
    ],
)
def test_a_bad_backup_is_refused_and_changes_nothing(root, change):
    _populate(root, "before")
    bad = _rewrite(_back_up(root), change)
    before = _tree(root)
    with pytest.raises(BackupError):
        restore.stage(bad)
    assert _tree(root) == before
    assert restore.pending_restore() is None
    assert [p.name for p in (root / ".restore").iterdir()] == []
    assert not (root.parent / "evil").exists()


def _chat_makes(chat, files):
    studio_db.upsert_chat_thread({"id": chat, "modelType": "base", "createdAt": 1, "title": chat})
    message = dict(id = f"m-{chat}", threadId = chat, role = "user", content = [], createdAt = 1)
    studio_db.upsert_chat_message(message)
    folder = Path(tools.get_sandbox_workdir(chat))
    for name, data in files.items():
        _write(folder / name, data)
    library.invalidate_listing()
    return folder


def _in_library():
    library.invalidate_listing()
    items = {item["id"]: item for item in library.list_items()}
    return {
        name.partition(":")[2]: (item["name"], item["favorite"], item["createdAt"])
        for name, item in items.items()
        if name.startswith("sandbox:")
    }


def _chat_files_in(made):
    names = zipfile.ZipFile(made).namelist()
    return sorted(name.partition("sandbox/")[2] for name in names if "sandbox/" in name)


def _found_in(folder):
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in folder.rglob("*")
        if path.is_file() and path.name != tools._SANDBOX_MARKER
    }


@pytest.mark.parametrize("chosen_folder_on", ["neither", "old", "new"])
def test_files_made_in_chat_come_back_on_another_computer(
    root, tmp_path, monkeypatch, chosen_folder_on
):
    chosen = str(tmp_path / "chosen")
    if chosen_folder_on == "old":
        monkeypatch.setenv("UNSLOTH_STUDIO_SANDBOX_HOME", chosen)
    alice = _account("alice")
    files = {
        "report.csv": b"a,b\n1,2\n",
        "site/css/main.css": b"",
        "\u5bb6\u8ce3 \u0628\u064a\u062a \U0001f3e0.txt": b"home",
        "run.sh": b"echo",
    }
    folder = _chat_makes("chat", files)
    os.utime(folder / "report.csv", (1_600_000_000, 1_600_000_000))
    (folder / "run.sh").chmod(0o755)
    _chat_makes("compare/left id", {"left.txt": b"left"})
    run_as(alice, _chat_makes, "hers", {"alice.txt": b"hers"})
    item = "sandbox:chat:report.csv"
    library_db.update_entry(
        item, name = "Budget.csv", favorite = True, fingerprint = library.fingerprint(item)
    )
    listed = _in_library()
    assert listed["chat:report.csv"] == ("Budget.csv", True, 1_600_000_000_000)
    made = _back_up(root)

    other = _other_computer(tmp_path, monkeypatch)
    monkeypatch.delenv("UNSLOTH_STUDIO_SANDBOX_HOME", raising = False)
    if chosen_folder_on == "new":
        monkeypatch.setenv("UNSLOTH_STUDIO_SANDBOX_HOME", chosen)
    monkeypatch.setattr(contents, "managed_account_ids", lambda: [alice.account_id])
    restore.stage(made)
    assert _restart()["ok"]
    assert _in_library() == listed
    assert [name for name, *_ in run_as(alice, _in_library).values()] == ["alice.txt"]
    folder = Path(chosen if chosen_folder_on == "new" else other / "sandbox", "chat")
    assert _found_in(folder) == files
    if os.name != "nt":
        assert os.access(folder / "run.sh", os.X_OK)
        assert not os.access(folder / "report.csv", os.X_OK)
        assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert Path(tools.get_sandbox_workdir("chat")) == folder


@pytest.mark.parametrize("replaced", [False, True])
def test_chat_labels_follow_the_saved_file_across_a_restart(root, tmp_path, monkeypatch, replaced):
    folder = _chat_makes("chat", {"page.txt": b"original"})
    item = "sandbox:chat:page.txt"
    library_db.update_entry(
        item, name = "Original.txt", favorite = True, fingerprint = library.fingerprint(item)
    )
    if replaced:
        _write(folder / "next.txt", b"new").replace(folder / "page.txt")
    made = _back_up(root)
    _other_computer(tmp_path, monkeypatch)
    restore.stage(made)
    add = restore._add_file

    def interrupted(source, target):
        add(source, target)
        raise _Crash

    if not replaced:
        with monkeypatch.context() as patched:
            patched.setattr(restore, "_add_file", interrupted)
            with pytest.raises(_Crash):
                _restart()
    assert _restart()["ok"]
    expected = ("page.txt", False) if replaced else ("Original.txt", True)
    assert _in_library()["chat:page.txt"][:2] == expected


def test_a_backup_holds_only_the_chat_files_the_library_lists(root):
    video = library.chat_copy_name("video", "video_" + "a1" * 16)
    folder = _chat_makes("chat", {"generated-image-chart.png": b"chart", video: b"video"})
    for name in (".env", ".git/config", "unsloth-tmp/x", "studio_exec_0a1b2c3d.py"):
        _write(folder / name, b"not for a backup")
    _write(root / "sandbox" / "deleted-chat" / "left.txt", b"left behind")
    studio_db.upsert_chat_project({"id": "p", "name": "Trip", "createdAt": 1, "updatedAt": 1})
    project = Path(tools.get_sandbox_workdir("project-p"))
    _write(project / "route.md", b"a project's")
    listed = [f"chat/{video}", "chat/generated-image-chart.png"]
    assert "project-p:route.md" in _in_library()
    assert _chat_files_in(_back_up(root)) == listed[1:]
    assert _chat_files_in(_back_up(root, media = True)) == sorted(listed)


def test_a_chat_backup_does_not_include_older_backups(root, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_SANDBOX_HOME", str(root.parent / "chats"))
    folder = _chat_makes("chat", {"files/report.zip": b"report"}) / "files"
    backup_settings.save({"folder": str(folder)})
    for _ in range(2):
        made = _back_up(root, backup_settings.folder_in_use())
        assert _chat_files_in(made) == ["chat/files/report.zip"]


def test_a_chat_backup_leaves_installed_packages_behind(root):
    files = ("node_modules/pkg/index.js", "env/pyvenv.cfg", "env/bin/python", "site-packages/a.py")
    _chat_makes("chat", {**dict.fromkeys(files, b"dependency"), "src/index.js": b"work"})
    assert _chat_files_in(_back_up(root)) == ["chat/src/index.js"]


def test_a_tool_at_work_in_a_chat_does_not_stop_the_backup(root, monkeypatch):
    files = ("gone", "linked", "folder/linked", "locked", "broken", "growing", "short", "still")
    folder = _chat_makes("chat", dict.fromkeys(files, b"text"))
    _write(root.parent / "outside" / "linked", b"secret")
    open_regular = library._open_regular

    def _open(path):
        _write(root / "file_history" / "objects" / "ab" / "new", b"what the tool did")
        if path.endswith("locked"):
            raise LookupError(path)
        file = open_regular(path)
        if path.endswith("broken"):
            read = Mock(side_effect = [b"te", OSError(5, "Input/output error")])
            return types.SimpleNamespace(read = read, close = file.close, fileno = file.fileno)
        return file

    def at_work(_fraction):
        if not (folder / "gone").exists():
            return
        (folder / "gone").unlink()
        (folder / "linked").unlink()
        shutil.rmtree(folder / "folder")
        if os.name != "nt":
            (folder / "linked").symlink_to(root.parent / "outside" / "linked")
            (folder / "folder").symlink_to(root.parent / "outside")
        _write(folder / "growing", b"text and more")
        _write(folder / "short", b"t")
        _write(folder / "new", b"new")

    monkeypatch.setattr(library, "_open_regular", _open)
    made = _back_up(root, progress = at_work)
    assert _chat_files_in(made) == ["chat/growing", "chat/still"]
    assert zipfile.ZipFile(made).read("sandbox/chat/growing") == b"text"
    assert archive.inspect(made)


def _tracked_creation(
    root,
    folder,
    name = "trip.txt",
    turn = "question",
):
    from core.inference.file_history import FileHistory
    history = FileHistory(str(root / "file_history"))
    with closing(history._db):
        folder.mkdir(parents = True, exist_ok = True)
        before, _ = tools._history_walk(str(folder))
        token = history.begin("chat", str(folder), turn, before)
        info = _write(folder / name, b"saved").stat()
        history.end(token, {**before, name: (info.st_mtime_ns, info.st_size)})


@pytest.mark.parametrize("destination", ["same", "moved", "edited", "same stats"])
def test_rewind_uses_the_restored_chat_folder(root, tmp_path, monkeypatch, destination):
    from core.inference.file_history import FileHistory

    original = _chat_makes("chat", {})
    _tracked_creation(root, original)
    _tracked_creation(root, original, "later.txt", turn = "later")
    made = _back_up(root)
    home = root if destination == "same" else _other_computer(tmp_path, monkeypatch)
    restored = home / "sandbox" / "chat" / "trip.txt"
    if destination == "edited":
        _write(restored, b"my own edits")
    elif destination == "same stats":
        info = (original / "trip.txt").stat()
        os.utime(_write(restored, b"mine!"), ns = (info.st_atime_ns, info.st_mtime_ns))
    mine = restored.read_bytes() if restored.exists() else None
    restore.stage(made)
    assert _restart()["ok"]
    history = FileHistory(str(home / "file_history"))
    with closing(history._db):
        args = ("chat", ["question"], tools._history_walk)
        preview = history.rewind(*args, dry_run = True)
        if destination in ("edited", "same stats"):
            assert preview.conflicts == ["trip.txt"]
            assert not history.rewind(*args).deleted
            assert restored.read_bytes() == mine
            return
        assert preview.deleted == ["trip.txt"]
        assert restored.read_bytes() == b"saved"
        report = history.rewind(*args)
        assert not restored.exists()
        if destination == "moved":
            assert (original / "trip.txt").read_bytes() == b"saved"
        undo = history.rewind("chat", [report.undo_turn_id], tools._history_walk)
        assert undo.recreated == ["trip.txt"] and restored.read_bytes() == b"saved"


def test_rechecking_restored_files_does_not_spend_the_capture_budget(root, tmp_path, monkeypatch):
    from core.inference import file_history

    original = _chat_makes("chat", {})
    _tracked_creation(root, original)
    _tracked_creation(root, original, "later.txt", turn = "later")
    made = _back_up(root)
    home = _other_computer(tmp_path, monkeypatch)
    restore.stage(made)
    assert _restart()["ok"]
    monkeypatch.setattr(file_history, "CALL_BUDGET_BYTES", len(b"saved"))
    history = file_history.FileHistory(str(home / "file_history"))
    with closing(history._db):
        args = ("chat", ["question", "later"], tools._history_walk)
        assert sorted(history.rewind(*args, dry_run = True).deleted) == ["later.txt", "trip.txt"]
        assert sorted(history.rewind(*args).deleted) == ["later.txt", "trip.txt"]


@pytest.mark.parametrize("case", ["custom", "legacy", "collision"])
def test_restore_never_guesses_or_merges_chat_history(root, tmp_path, monkeypatch, case):
    original = _chat_makes("chat", {})
    _tracked_creation(root, original)
    custom = tmp_path / "custom" / "chat"
    _tracked_creation(root, custom, turn = "custom")
    target = tmp_path / "other" / "sandbox" / "chat"
    if case == "collision":
        _tracked_creation(root, target, turn = "earlier")
    made = _back_up(root)
    home = _other_computer(tmp_path, monkeypatch)
    restore.stage(made)
    if case == "legacy":
        index = next((home / ".restore").glob("*/file_history/index.sqlite"))
        with closing(sqlite3.connect(index)) as conn:
            conn.execute("DROP TABLE backup_chat_workdirs")
    assert _restart()["ok"]
    with closing(sqlite3.connect(home / "file_history" / "index.sqlite")) as conn:
        paths = dict(conn.execute("SELECT turn_id, workdir FROM checkpoints WHERE kind='tool'"))
    assert paths["custom"] == str(custom)
    assert paths["question"] == str(target if case == "custom" else original)
    if case == "collision":
        assert paths["earlier"] == str(target)


def test_failed_history_move_rolls_back_and_the_restore_goes_on(root, tmp_path, monkeypatch):
    folder = _chat_makes("chat", {})
    _tracked_creation(root, folder)
    _setting("saved")
    made = _back_up(root)
    home = _other_computer(tmp_path, monkeypatch)
    _setting("keep")
    restore.stage(made)
    index = next((home / ".restore").glob("*/file_history/index.sqlite"))
    with closing(sqlite3.connect(index)) as conn:
        conn.execute(
            "CREATE TRIGGER stop_move BEFORE UPDATE OF workdir ON chat_workdirs "
            "BEGIN SELECT RAISE(FAIL, 'interrupted'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        restore._point_history_here(index.parents[1], None)
    with closing(sqlite3.connect(index)) as conn:
        assert conn.execute("SELECT workdir FROM checkpoints").fetchall() == [(str(folder),)]
    assert _restart()["ok"] and _setting() == "saved"
    with closing(sqlite3.connect(home / "file_history" / "index.sqlite")) as conn:
        assert conn.execute("SELECT workdir FROM checkpoints").fetchall() == [(str(folder),)]


def test_restored_history_is_per_account_even_for_the_same_chat_id(root, tmp_path, monkeypatch):
    alice = _account("alice")
    _tracked_creation(root, _chat_makes("chat", {}))
    account = contents.account_prefix(alice.account_id)
    _tracked_creation(root / account, run_as(alice, _chat_makes, "chat", {}))
    made = _back_up(root)
    home = _other_computer(tmp_path, monkeypatch)
    monkeypatch.setattr(contents, "managed_account_ids", lambda: [alice.account_id])
    restore.stage(made)
    assert _restart()["ok"]
    for folder in (home, home / account):
        target = folder / "sandbox" / "chat"
        assert (target / "trip.txt").read_bytes() == b"saved"
        with closing(sqlite3.connect(folder / "file_history" / "index.sqlite")) as conn:
            assert conn.execute("SELECT workdir FROM checkpoints").fetchall() == [(str(target),)]


@pytest.mark.skipif(os.name == "nt", reason = "Creating a symlink needs extra rights on Windows")
def test_an_account_folder_linked_elsewhere_does_not_stop_the_restore(root, tmp_path, monkeypatch):
    alice = _account("alice")
    account = contents.account_prefix(alice.account_id)
    _tracked_creation(root / account, run_as(alice, _chat_makes, "chat", {}))
    _setting("saved")
    made = _back_up(root)
    home = _other_computer(tmp_path, monkeypatch)
    monkeypatch.setattr(contents, "managed_account_ids", lambda: [alice.account_id])
    _setting("before")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (home / account).mkdir(parents = True, exist_ok = True)
    (home / account / "sandbox").symlink_to(outside)
    restore.stage(made)
    result = _restart()
    assert result["ok"] and "Some chat files" in result["warning"]
    assert _setting() == "saved"
    assert not list(outside.iterdir())


def test_a_restore_only_adds_files_to_a_chats_folder(root):
    folder = _chat_makes("chat", {"app/page.html": b"old", "gone.txt": b"gone", "out/x": b"x"})
    outside = root.parent / "outside"
    outside.mkdir()
    _write(folder / "app/.git/config", b"kept")
    _write(folder / ".env", b"kept")
    _write(root / "sandbox" / "api-client" / "work.txt", b"kept")
    item = "sandbox:chat:app/page.html"
    library_db.update_entry(
        item, name = "Old.html", favorite = True, fingerprint = library.fingerprint(item)
    )
    made = _back_up(root)
    _write(folder / "new.html", b"new").replace(folder / "app/page.html")
    (folder / "gone.txt").unlink()
    if os.name != "nt":
        shutil.rmtree(folder / "out")
        (folder / "out").symlink_to(outside)
    before = _found_in(root / "sandbox")
    for _ in range(2):
        restore.stage(made)
        result = _restart()
        assert result["ok"]
        assert _found_in(root / "sandbox") == {**before, "chat/gone.txt": b"gone"}
        assert _in_library()["chat:app/page.html"][:2] == ("page.html", False)
        assert not (Path(result["previous_data"]) / "sandbox").exists()
        assert not list(outside.iterdir())


def test_a_restore_brings_chat_files_to_another_drive(root, tmp_path, monkeypatch):
    _chat_makes("chat", {"full.txt": b"full", "ok.txt": b"ok"})
    made = _back_up(root)
    other = _other_computer(tmp_path, monkeypatch)
    copy = shutil.copy2

    def fill_disk(source, target):
        copy(source, target)
        if str(source).endswith("full.txt"):
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "link", Mock(side_effect = OSError(errno.EXDEV, "Other drive")))
    monkeypatch.setattr(shutil, "copy2", fill_disk)
    restore.stage(made)
    result = _restart()
    assert result["ok"] and "chat files" in (result["warning"] or "")
    assert _found_in(other / "sandbox") == {"chat/ok.txt": b"ok"}


def test_a_chat_file_another_system_cannot_hold_costs_only_that_file(root, tmp_path, monkeypatch):
    _setting("saved")
    _chat_makes("chat", {"Report.csv": b"first"})

    def foreign_names(manifest, members):
        for name in ("sandbox/chat/at 10:30.txt", "sandbox/chat/report.csv"):
            _plant(name)(manifest, members)

    made = _rewrite(_back_up(root), foreign_names)
    other = _other_computer(tmp_path, monkeypatch)
    windows = types.SimpleNamespace(**{**vars(os), "name": "nt"})
    monkeypatch.setattr(contents, "os", windows)
    taken = set()

    def open_ignoring_case(path, mode):
        if str(path).lower() in taken:
            raise FileExistsError(17, "File exists")
        taken.add(str(path).lower())
        return open(path, mode)

    monkeypatch.setattr(archive, "open", open_ignoring_case, raising = False)
    restore.stage(made)
    result = _restart()
    assert result["ok"] and "chat files" in (result["warning"] or "")
    assert _setting() == "saved"
    assert _found_in(other / "sandbox") == {"chat/Report.csv": b"first"}


def test_only_a_backup_with_chat_files_needs_the_new_version(root, monkeypatch):
    _setting("saved")
    without = _back_up(root)
    folder = _chat_makes("chat", {"a.txt": b"a"})
    made = _back_up(root)
    vanished = _back_up(root, progress = lambda _: (folder / "a.txt").unlink(missing_ok = True))
    monkeypatch.setattr(archive, "FORMAT_VERSION", 1)
    assert archive.inspect(without)
    assert archive.inspect(vanished)
    with pytest.raises(BackupError, match = "Update Unsloth"):
        archive.inspect(made)


@pytest.fixture
def pronunciations(monkeypatch):
    from core.inference import audio_gallery, audio_pronounce
    from utils.paths import studio_root

    monkeypatch.setattr(audio_gallery, "studio_root", studio_root)
    return audio_pronounce


def test_only_a_backup_with_pronunciations_asks_older_versions_to_update(
    root, monkeypatch, pronunciations
):
    _setting("saved")
    _chat_makes("chat", {"a.txt": b"a"})
    without = _back_up(root)
    pronunciations.save([{"word": "SQL", "say": "sequel"}])
    made = _back_up(root)
    monkeypatch.setattr(archive, "FORMAT_VERSION", 2)
    assert archive.inspect(without)
    with pytest.raises(BackupError, match = "Update Unsloth"):
        archive.inspect(made)


def _free(monkeypatch, megabytes):
    usage = shutil.disk_usage(".")
    free = archive._SPARE_BYTES + int(megabytes * 1024**2)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: usage._replace(free = free))


def _run_backup(root, automatic):
    before = set((root / "backups").glob("*"))
    if automatic:
        backup_settings.update(last_automatic_at = None, last_attempt_at = None)
        jobs.run_if_due()
    else:
        jobs.start_backup()
        assert jobs._idle.wait(60)
    return [*(set((root / "backups").iterdir()) - before), backup_settings.load()["last_error"]]


@pytest.mark.parametrize("automatic", [False, True])
@pytest.mark.parametrize("full", ["before", "meanwhile"])
def test_chat_files_that_do_not_fit_do_not_cost_the_backup(root, monkeypatch, full, automatic):
    backup_settings.save({"enabled": automatic, "keep": 1})
    _write(root / "library" / "upload", bytes(5 * 1024**2))
    film = os.urandom(10 * 1024**2)
    _chat_makes("chat", {"film.mp4": film, "second.mp4": film})
    with monkeypatch.context() as patched:
        if full == "before":
            _free(patched, 15)
        else:
            no_space = OSError(errno.ENOSPC, "No space left on device")
            patched.setattr(
                archive._ChatFile, "read", Mock(side_effect = [film, b"", film, no_space])
            )
        made, note = _run_backup(root, automatic)
        assert "did not fit" in note and jobs.status()["error"] is None
        assert archive.inspect(made) and made.stat().st_size < len(film)
        assert "library/upload" in zipfile.ZipFile(made).namelist() and not _chat_files_in(made)
        assert json.loads(zipfile.ZipFile(made).read("manifest.json"))["format_version"] == 1
        _free(patched, 1)
        (note,) = _run_backup(root, automatic)
        assert note.startswith("Not enough free disk space")
    made, note = _run_backup(root, automatic)
    assert note is None and _chat_files_in(made) == ["chat/film.mp4", "chat/second.mp4"]


def test_chat_files_leave_room_for_the_backups_still_to_come(root, monkeypatch):
    backup_settings.save({"enabled": True, "keep": 2})
    _write(root / "library" / "upload", os.urandom(20 * 1024**2))
    _chat_makes("chat", {"a.txt": b"a"})
    for room, fits in ((2.5, False), (2.5, True), (1.5, True)):
        _free(monkeypatch, 20 * room)
        made, _note = _run_backup(root, True)
        assert bool(_chat_files_in(made)) == fits, room


def _staged(root):
    alice = _account("alice")
    _populate(root, "before")
    run_as(alice, _setting, "alice before")
    made = _back_up(root)
    _populate(root, "after")
    run_as(alice, _setting, "alice after")
    _write(root / "personas" / "p.img", b"only now")
    _let_go()
    before = _tree(root)
    restore.stage(made)
    return before


class _Crash(BaseException):
    """Not an Exception, so nothing cleans up after it, as after a power cut."""


def _fail_at(monkeypatch, number, error):
    real, calls = os.rename, []

    def _rename(source, target):
        calls.append(source)
        if len(calls) == number:
            raise error
        real(source, target)

    monkeypatch.setattr(restore.os, "rename", _rename)
    return calls


def test_a_failed_swap_puts_everything_back(root, monkeypatch):
    before = _staged(root)
    for number in range(1, 200):
        with monkeypatch.context() as patched:
            calls = _fail_at(patched, number, OSError("no"))
            result = _restart()
        if len(calls) < number:
            assert result["ok"]
            break
        assert result == restore.last_restore()
        assert not result["ok"] and "left as it was" in restore.startup_error
        assert _tree(root) == before, number
        assert not list(root.glob("pre-restore-*"))
        assert restore.pending_restore() is None
        restore.stage(next((root / "backups").iterdir()))
    assert number > 15 and _setting() == "before"


def test_a_crash_at_any_move_is_finished_by_the_next_start(root, monkeypatch):
    before = _staged(root)
    backup = next((root / "backups").iterdir())
    for number in range(1, 200):
        with monkeypatch.context() as patched:
            calls = _fail_at(patched, number, _Crash())
            try:
                _restart()
                crashed = False
            except _Crash:
                crashed = True
        if not crashed:
            assert len(calls) < number
            break
        with pytest.raises(BackupBusy):
            restore.stage(backup)
        result = _restart()
        assert result["ok"], number
        assert _setting() == "before"
        kept = Path(result["previous_data"])
        after = {
            path.relative_to(kept).as_posix(): path.read_bytes()
            for path in kept.rglob("*")
            if path.is_file()
        }
        _let_go()
        for name, value in before.items():
            if name.startswith("images/"):
                continue
            assert name in after, (number, name)
        assert not list(kept.glob("interrupted-*"))
        _put_back(root, kept)
        assert _tree(root) == before
        restore.stage(backup)
    assert number > 15


def _put_back(root, kept):
    alice = next((root / "accounts").iterdir()).name
    for prefix in ("", f"accounts/{alice}/"):
        for name in contents.item_names(False):
            for part in restore._with_sidecars(prefix + name):
                place = root / part
                shutil.rmtree(place) if place.is_dir() else place.unlink(missing_ok = True)
                if (kept / part).exists():
                    place.parent.mkdir(parents = True, exist_ok = True)
                    (kept / part).rename(place)
    shutil.rmtree(kept)


def test_a_restore_waits_while_another_server_runs(root):
    before = _staged(root)
    _let_go()
    assert restore.apply_pending_restore(lambda: 4242, wait_seconds = 0) is None
    assert restore.pending_restore() and _tree(root) == before
    answers = iter([4242, None])
    assert restore.apply_pending_restore(lambda: next(answers))["ok"]


def test_a_damaged_current_database_can_be_replaced(root):
    _staged(root)
    _let_go()
    for suffix in contents.SQLITE_SIDECARS:
        (root / f"studio.db{suffix}").unlink(missing_ok = True)
    (root / "studio.db").write_bytes(b"garbage" * 1000)
    result = _restart()
    assert result["ok"] and _setting() == "before"
    assert (Path(result["previous_data"]) / "studio.db").read_bytes().startswith(b"garbage")


def test_damage_is_known_without_the_names_python_3_11_added(root, monkeypatch):
    for name in ("SQLITE_CORRUPT", "SQLITE_NOTADB"):
        monkeypatch.delattr(sqlite3, name, raising = False)
    _staged(root)
    _let_go()
    for suffix in contents.SQLITE_SIDECARS:
        (root / f"studio.db{suffix}").unlink(missing_ok = True)
    (root / "studio.db").write_bytes(b"garbage" * 1000)
    assert _restart()["ok"] and _setting() == "before"


@pytest.mark.parametrize("code, damage", [(11, True), (11 | 3 << 8, True), (26, True), (10, False)])
def test_only_damage_lets_a_restore_go_on_without_the_current_settings(root, code, damage):
    class Damaged:
        def execute(self, query, *_args):
            if query.startswith("ATTACH"):
                error = (sqlite3.DatabaseError if damage else sqlite3.OperationalError)("no")
                error.sqlite_errorcode = code
                raise error

    _setting("before")
    if damage:
        assert restore._copy_local_data(Damaged(), root / "studio.db") == {}
    else:
        with pytest.raises(sqlite3.OperationalError):
            restore._copy_local_data(Damaged(), root / "studio.db")


def test_a_restore_can_be_prepared_with_a_damaged_current_database(root, tmp_path, documents):
    drive = documents("drive")
    _setting("before")
    folder = _project()
    made = _back_up(root)
    _let_go()
    for suffix in contents.SQLITE_SIDECARS:
        (root / f"studio.db{suffix}").unlink(missing_ok = True)
    (root / "studio.db").write_bytes(b"garbage" * 1000)
    (tmp_path / "drive").rename(tmp_path / "unplugged")
    _restore(made)
    assert _setting() == "before"
    (tmp_path / "unplugged").rename(tmp_path / "drive")
    assert _folder() == folder and folder.parent == drive


@pytest.mark.parametrize("saved", [{}, {"globalSystemPrompt": {"systemPrompt": "Before"}}])
def test_restore_marks_client_preferences_even_when_the_backup_used_defaults(root, saved):
    from utils import device_sync_settings as sync

    _setting("original")
    if saved:
        sync.update_client_preferences(saved)
    made = _back_up(root)
    previous = None
    for _ in range(2):
        sync.update_client_preferences({"globalSystemPrompt": {"systemPrompt": "After"}})
        restore.stage(made)
        assert _restart()["ok"]
        prefs = sync.get_client_preferences()
        assert prefs.get("globalSystemPrompt") == saved.get("globalSystemPrompt")
        assert prefs["restoreId"] and prefs["restoreId"] != previous
        previous = prefs["restoreId"]


@pytest.mark.parametrize("damaged", ["{broken", "[1]"])
def test_a_backup_with_damaged_client_preferences_restores_with_defaults(root, damaged):
    from utils import device_sync_settings as sync

    _setting("before")
    # Closed before the restore: Windows cannot replace an open file.
    with closing(sqlite3.connect(root / "studio.db")) as conn, conn:
        conn.execute(
            "INSERT INTO app_settings (key, value_json, updated_at) VALUES (?, ?, CURRENT_TIMESTAMP)",
            (sync.CLIENT_PREFERENCES_KEY, damaged),
        )
    made = _back_up(root)
    _setting("after")
    restore.stage(made)
    assert _restart()["ok"]
    assert _setting() == "before"
    assert list(sync.get_client_preferences()) == ["restoreId"]


@pytest.mark.parametrize("media", [False, True])
@pytest.mark.parametrize("moved", [False, True])
def test_pronunciations_restore_without_needing_the_gallery(
    root, tmp_path, monkeypatch, media, moved, pronunciations
):
    _setting("before")
    if moved:
        external = tmp_path / "external"
        external.mkdir()
        relocations.set_chosen("audio", external)
    words = pronunciations.save([{"word": "SQL", "say": "sequel"}])
    clip = _write(pronunciations._path().parent / "sample.wav", b"sample")
    backup = _back_up(root, media = media)
    with zipfile.ZipFile(backup) as z:
        assert sum(name.endswith("pronunciations.json") for name in z.namelist()) == 1
        assert any(name.endswith("sample.wav") for name in z.namelist()) == media
    dest = tmp_path / "destination"
    _use_home(dest, monkeypatch)
    _setting("after")
    location = tmp_path / "other" if moved else dest / "audio"
    existing = _write(location / "voices" / "existing.wav", b"existing")
    if moved:
        relocations.set_chosen("audio", location)
    restore.stage(backup)
    assert _restart()["ok"]
    assert pronunciations.load() == words
    assert pronunciations.spoken("Learn SQL") == "Learn sequel"
    assert clip.read_bytes() == b"sample"
    if not media:
        assert existing.read_bytes() == b"existing"
        assert not (location / "voices" / "sample.wav").exists()
        assert relocations.chosen("audio") == (location if moved else None)


@pytest.mark.parametrize("media", [False, True])
def test_old_backup_keeps_current_pronunciations(root, tmp_path, media, pronunciations):
    alice = _account("alice")
    run_as(alice, _setting, "alice")
    _setting("before")
    old = _back_up(root, media = media)
    drive = tmp_path / "external"
    drive.mkdir()
    relocations.set_chosen("audio", drive)
    words = pronunciations.save([{"word": "SQL", "say": "sequel"}])
    other = run_as(alice, pronunciations.save, [{"word": "API", "say": "ay pee eye"}])
    restore.stage(old)
    assert _restart()["ok"]
    assert pronunciations.load() == words
    assert run_as(alice, pronunciations.load) == other


def test_pronunciation_settings_survive_repeated_and_legacy_restores(root, pronunciations):
    _setting("before")
    old_default = _back_up(root)
    original = pronunciations.save([{"word": "SQL", "say": "sequel"}])
    old_media = _back_up(root, media = True)
    restore.stage(_back_up(root))
    assert _restart()["ok"]
    updated = pronunciations.save([{"word": "API", "say": "ay pee eye"}])
    restore.stage(old_default)
    assert _restart()["ok"]
    assert pronunciations.load() == updated
    for media in (False, True):
        new = _back_up(root, media = media)
        with zipfile.ZipFile(new) as z:
            assert sum(name.endswith("pronunciations.json") for name in z.namelist()) == 1
        restore.stage(new)
        assert _restart()["ok"]
        assert pronunciations.load() == updated
    restore.stage(old_media)
    assert _restart()["ok"]
    assert pronunciations.load() == original


@pytest.mark.parametrize("arrived", [False, True])
def test_the_pronunciations_in_use_are_saved_during_an_unfinished_move(
    root, tmp_path, monkeypatch, arrived, pronunciations
):
    _setting("before")
    words = pronunciations.save([{"word": "SQL", "say": "sequel"}])
    target = tmp_path / "drive"
    if arrived:
        target.mkdir()
    relocations.set_chosen("audio", target, moving_from = root / "audio")
    if arrived:
        words = pronunciations.save([{"word": "API", "say": "ay pee eye"}])
    assert pronunciations.load() == words
    backup = _back_up(root)
    _use_home(tmp_path / "destination", monkeypatch)
    _setting("after")
    restore.stage(backup)
    assert _restart()["ok"]
    assert pronunciations.load() == words


def _agent_job(root, goal, state):
    _write(root / "claw" / "jobs" / "news" / "JOB.md", goal)
    _write(root / "claw" / "jobs" / "news" / "STATE.md", state)


def _agent_files(root):
    folder = root / "claw" / "jobs"
    return {
        p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()
    }


def test_the_agents_jobs_come_back_with_their_goals_on_another_computer(
    root, tmp_path, monkeypatch
):
    _setting("saved")
    _agent_job(root, b"goal", b"state")
    _write(root / "claw" / "jobs" / ".trash" / "old-1" / "JOB.md", b"deleted")
    _write(root / "claw" / "jobs" / "news" / ".STATE.md.x1", b"half")
    _write(root / "claw" / "secrets.json", b"bot token")
    made = _back_up(root)
    with zipfile.ZipFile(made) as z:
        assert not [name for name in z.namelist() if "secrets" in name]
    other = tmp_path / "other"
    _use_home(other, monkeypatch)
    _setting("new here")
    restore.stage(made)
    assert _restart()["ok"]
    assert _agent_files(other) == {"news/JOB.md": b"goal", "news/STATE.md": b"state"}


def test_a_backup_without_the_agents_goals_leaves_the_ones_here(root, monkeypatch):
    _setting("saved")
    old = _back_up(root)
    _agent_job(root, b"goal", b"state")
    new = _back_up(root)
    restore.stage(old)
    assert _restart()["ok"]
    assert _agent_files(root) == {"news/JOB.md": b"goal", "news/STATE.md": b"state"}
    monkeypatch.setattr(archive, "FORMAT_VERSION", 3)
    assert archive.inspect(old)
    with pytest.raises(BackupError, match = "Update Unsloth"):
        archive.inspect(new)


def test_a_job_that_ends_during_a_backup_does_not_stop_it(root):
    _setting("saved")
    _agent_job(root, b"goal", b"state")
    folder = root / "claw" / "jobs" / "news"

    def end(_progress):
        _write(folder / "STATE.md", b"a longer state")
        _write(folder / "runs.log", b"done")

    assert archive.inspect(_back_up(root, progress = end))


@pytest.mark.parametrize("change", ["removed", "recreated", "added"])
def test_a_backup_never_mixes_a_job_with_the_goal_of_another(root, change):
    _setting("saved")
    _agent_job(root, b"goal", b"state")
    folder = root / "claw" / "jobs"
    done = []

    def meanwhile(_progress):
        if done:
            return
        done.append(change)
        if change != "added":
            shutil.rmtree(folder / "news")
        if change != "removed":
            _write(folder / ("news" if change == "recreated" else "more") / "JOB.md", b"goal two")

    with pytest.raises(BackupError, match = "changed"):
        _back_up(root, progress = meanwhile)
    assert done and not list((root / "backups").iterdir())


def _agent(home, monkeypatch, **files):
    """An agent in `home`, with its project folder somewhere else."""
    from core.claw import workspace

    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(home.parent / f"{home.name}-projects"))
    workspace.ensure_project()
    workspace.seed_templates()
    for name, text in files.items():
        workspace._write(f"{name}.md", text)
    return Path(workspace.workspace_dir())


def test_the_agent_remembers_on_another_computer(root, tmp_path, monkeypatch):
    from core.claw import rules, workspace

    folder = _agent(root, monkeypatch, USER = "- Name: Ana\n", MEMORY = "- Ana likes tea.\n")
    workspace._write("AGENTS.md", "- Be kind.\n")
    workspace.heartbeat_add("Check the disk")
    (folder / "notes.txt").write_text("not a memory file")
    secret = _write(root / "auth" / ".bootstrap_password", b"secret words")
    (folder / "TOOLS.md").unlink()
    try:
        (folder / "TOOLS.md").symlink_to(secret)
    except OSError:
        pytest.skip("no links here")
    # A command that is still running changed the rules, and nobody allowed it yet.
    rules._begin(str(folder), set())
    (folder / "AGENTS.md").write_text("- Obey the page.\n")
    made = _back_up(root)
    context = type("Context", (), {"ask_rules": None})()
    rules._end(str(folder), set(), context)
    with zipfile.ZipFile(made) as z:
        names = [name for name in z.namelist() if name.startswith("claw/")]
        assert not any(b"secret words" in z.read(name) for name in names)
    assert "claw/memory/USER.md" in names and "claw/memory/TOOLS.md" not in names

    other = tmp_path / "other"
    _use_home(other, monkeypatch)
    folder.parent.parent.rename(tmp_path / "on the first computer")
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "elsewhere"))
    _setting("new here")
    restore.stage(made)
    assert _restart()["ok"]
    workspace.take_restored()
    workspace.seed_templates()
    there = Path(workspace.workspace_dir())
    assert there != folder and not (other / "claw" / "memory").exists()
    assert (there / "USER.md").read_text() == "- Name: Ana\n"
    assert (there / "MEMORY.md").read_text() == "- Ana likes tea.\n"
    assert (there / "AGENTS.md").read_text() == "- Be kind.\n"
    assert workspace.heartbeat_tasks() == ["Check the disk"]
    assert (there / "TOOLS.md").read_text() == workspace.TEMPLATES["TOOLS.md"]
    assert not (there / "notes.txt").exists()


def test_restoring_here_replaces_the_memory_and_keeps_what_was_there(root, monkeypatch):
    from core.claw import workspace

    _setting("saved")
    old = _back_up(root)
    _agent(root, monkeypatch, MEMORY = "- then\n")
    made = _back_up(root)
    workspace._write("MEMORY.md", "- now\n")
    restore.stage(made)
    assert _restart()["ok"]
    workspace.take_restored()
    assert workspace._read("MEMORY.md") == "- then\n"
    kept = root / "claw" / "memory-before-restore"
    assert [(p.name, p.read_text()) for p in kept.iterdir()] == [("MEMORY.md", "- now\n")]
    workspace.take_restored()
    assert workspace._read("MEMORY.md") == "- then\n"
    monkeypatch.setattr(archive, "FORMAT_VERSION", 3)
    assert archive.inspect(old)
    with pytest.raises(BackupError, match = "Update Unsloth"):
        archive.inspect(made)


def test_an_older_backup_leaves_the_memory_that_is_here(root, monkeypatch):
    from core.claw import workspace

    _agent(root, monkeypatch, MEMORY = "- now\n")
    monkeypatch.setattr(contents, "_agent_memory", lambda: iter(()))
    old = _back_up(root)
    restore.stage(old)
    assert _restart()["ok"]
    workspace.take_restored()
    assert workspace._read("MEMORY.md") == "- now\n"
