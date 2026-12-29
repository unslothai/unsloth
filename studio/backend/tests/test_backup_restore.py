# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import hashlib
import json
import os
import secrets
import shutil
import sqlite3
import stat
import zipfile
from contextlib import closing
from pathlib import Path

import pytest

from auth import storage
from core.backup import BackupBusy, BackupError, archive, contents, restore
from storage import credential_secrets, providers_db, rag_db, studio_db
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
        "upscale_models cache compiled_cache search_thumbs data-designer logs run sandbox "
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
        _symlink("library/link"),
        lambda manifest, members: members.update({"library/unlisted": b"x"}),
        lambda manifest, members: members.pop("AGENTS.md"),
        lambda manifest, members: members.update({"AGENTS.md": b"tampered"[:6]}),
        lambda manifest, members: manifest.update(format_version = 2),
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
