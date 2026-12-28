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
import sys
import types
import zipfile
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest

from auth import storage
from core import library
from core.backup import BackupBusy, BackupError, archive, contents, jobs, restore
from core.inference import tools
from storage import credential_secrets, library_db, providers_db, rag_db, studio_db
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


@pytest.mark.skipif(os.name == "nt", reason = "POSIX file permissions")
def test_restore_keeps_only_skill_scripts_executable(root):
    _setting("saved")
    home = root / "accounts" / _account("alice").account_id
    scripts = (home / "skills/mine/scripts/run", root / "skills/mine/run.sh")
    data = (root / "skills/mine/SKILL.md", root / "library/upload")
    for path in (*scripts, *data):
        _write(path, b"file").chmod(0o755)
    restore.stage(_back_up(root))
    assert _restart()["ok"]
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o700 for path in scripts)
    assert all(not path.stat().st_mode & 0o111 for path in data)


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
        lambda manifest, members: manifest.update(format_version = 3),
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


def _new_computer(tmp_path, monkeypatch):
    other = (tmp_path / "other").resolve()
    _use_home(other, monkeypatch)
    storage.create_initial_user("unsloth", "other-password", secrets.token_urlsafe(64))
    return other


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

    other = _new_computer(tmp_path, monkeypatch)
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


@pytest.mark.skipif(os.name == "nt", reason = "symbolic links")
def test_a_tool_at_work_in_a_chat_does_not_stop_the_backup(root, monkeypatch):
    files = ("gone", "linked", "folder/linked", "locked", "broken", "growing", "still")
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
            return types.SimpleNamespace(read = read, close = file.close)
        return file

    def at_work(_fraction):
        if not (folder / "gone").exists():
            return
        (folder / "gone").unlink()
        (folder / "linked").unlink()
        (folder / "linked").symlink_to(root.parent / "outside" / "linked")
        shutil.rmtree(folder / "folder")
        (folder / "folder").symlink_to(root.parent / "outside")
        _write(folder / "growing", b"text and more")
        _write(folder / "new", b"new")

    monkeypatch.setattr(library, "_open_regular", _open)
    made = _back_up(root, progress = at_work)
    assert _chat_files_in(made) == ["chat/growing", "chat/still"]
    assert zipfile.ZipFile(made).read("sandbox/chat/growing") == b"text"
    assert archive.inspect(made)


def test_a_restore_only_adds_files_to_a_chats_folder(root):
    folder = _chat_makes("chat", {"app/page.html": b"old", "gone.txt": b"gone", "out/x": b"x"})
    outside = root.parent / "outside"
    outside.mkdir()
    _write(folder / "app/.git/config", b"kept")
    _write(folder / ".env", b"kept")
    _write(root / "sandbox" / "api-client" / "work.txt", b"kept")
    made = _back_up(root)
    _write(folder / "app/page.html", b"new")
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
        assert not (Path(result["previous_data"]) / "sandbox").exists()
        assert not list(outside.iterdir())


def test_a_restore_brings_chat_files_to_another_drive(root, tmp_path, monkeypatch):
    _chat_makes("chat", {"full.txt": b"full", "ok.txt": b"ok"})
    made = _back_up(root)
    other = _new_computer(tmp_path, monkeypatch)
    rename, copy = os.rename, shutil.copy2

    def other_drive(source, target):
        if ".restore" in str(source) and "sandbox" in str(target):
            raise OSError(18, "Invalid cross-device link")
        rename(source, target)

    def fill_disk(source, target):
        copy(source, target)
        if str(source).endswith("full.txt"):
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "rename", other_drive)
    monkeypatch.setattr(shutil, "copy2", fill_disk)
    restore.stage(made)
    assert _restart()["ok"]
    assert _found_in(other / "sandbox") == {"chat/ok.txt": b"ok"}


@pytest.mark.skipif(sys.platform != "linux", reason = "names other systems cannot hold")
def test_a_chat_file_another_system_cannot_hold_costs_only_that_file(root, tmp_path, monkeypatch):
    _setting("saved")
    _chat_makes("chat", {"at 10:30.txt": b"no", "Report.csv": b"first", "report.csv": b"second"})
    made = _back_up(root)
    other = _new_computer(tmp_path, monkeypatch)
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
    assert _restart()["ok"] and _setting() == "saved"
    assert _found_in(other / "sandbox") == {"chat/Report.csv": b"first"}


def test_only_a_backup_with_chat_files_needs_the_new_version(root, monkeypatch):
    _setting("saved")
    without = _back_up(root)
    _chat_makes("chat", {"a.txt": b"a"})
    made = _back_up(root)
    monkeypatch.setattr(archive, "FORMAT_VERSION", 1)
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
