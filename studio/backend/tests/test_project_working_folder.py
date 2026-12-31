# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import base64
import errno
import hashlib
import hmac
import json
import os
import platform
import shlex
import shutil
import sqlite3
import stat
import subprocess
import sys
import threading
import types
import uuid
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import unquote

import pytest
from fastapi import HTTPException

from storage import studio_db


@pytest.fixture
def projects_home(tmp_path):
    """macOS tmp_path is under /private, which the project-delete guard refuses."""
    candidate = tmp_path / "Projects"
    resolved = str(candidate.resolve())
    check = os.path.normcase(resolved) if platform.system() == "Windows" else resolved
    if any(check == p or check.startswith(p + os.sep) for p in studio_db._denied_path_prefixes()):
        candidate = Path.home() / ".unsloth-studio-tests" / uuid.uuid4().hex
    candidate.mkdir(parents = True, exist_ok = True)
    try:
        yield candidate
    finally:
        if ".unsloth-studio-tests" in candidate.parts:
            shutil.rmtree(candidate, ignore_errors = True)


@pytest.fixture
def repo_parent(tmp_path):
    """macOS tmp_path is under /private, which Link folder refuses as a system directory."""
    from hub.storage.scan_folders import is_denied_system_path

    if not is_denied_system_path(os.path.realpath(tmp_path)):
        yield tmp_path
        return
    candidate = Path.home() / ".unsloth-studio-tests" / uuid.uuid4().hex
    candidate.mkdir(parents = True)
    try:
        yield candidate
    finally:
        shutil.rmtree(candidate, ignore_errors = True)


@pytest.fixture
def env(tmp_path, monkeypatch, projects_home, repo_parent):
    from core.inference import tools

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(projects_home))
    monkeypatch.delenv("UNSLOTH_STUDIO_SANDBOX_HOME", raising = False)
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    monkeypatch.setattr(tools, "_workdirs", {})
    monkeypatch.setattr(tools, "_legacy_sandbox_migrated", True)
    repo = repo_parent / "repo"
    repo.mkdir()
    (repo / "main.py").write_text("print('hi')\n")
    os.chmod(repo, 0o755)
    project = studio_db.upsert_chat_project(
        {"id": "p1", "name": "Repo", "createdAt": 1, "updatedAt": 1}
    )
    return SimpleNamespace(tools = tools, repo = repo, project = project)


def _identity(path):
    st = os.stat(path)
    return (st.st_dev, st.st_ino)


def test_create_with_working_folder_saves_identity_and_survives_reload(env):
    project = {"id": "p2", "name": "Existing repo", "createdAt": 1, "updatedAt": 1}
    saved = studio_db.upsert_chat_project(
        project, working_folder = (str(env.repo), _identity(env.repo))
    )
    assert saved["workingFolder"] == str(env.repo)
    assert studio_db.available_project_working_folder(studio_db.get_chat_project("p2")) == str(
        env.repo
    )
    assert env.tools._get_workdir("project-p2") == str(env.repo)
    assert (env.repo / "main.py").read_text() == "print('hi')\n"
    studio_db.delete_chat_project("p2")
    assert (env.repo / "main.py").is_file()


def test_apfs_working_folder_survives_remount_and_rejects_another_volume(env, monkeypatch):
    path = str(env.repo)
    device, inode = _identity(path)
    current_device = device
    volume_uuid = "first-volume"

    def apfs_identity(folder, device_inode):
        assert folder == path
        assert device_inode == (current_device, inode)
        return f"apfs:{volume_uuid}:{inode}:creation-time"

    monkeypatch.setattr(
        studio_db, "project_working_folder_stable_identity", apfs_identity, raising = False
    )
    saved = studio_db.set_chat_project_working_folder(env.project["id"], path, (device, inode))
    assert saved["workingFolderIdentity"] == f"{device}:{inode}"

    lstat = os.lstat

    def remounted_lstat(folder, *args, **kwargs):
        info = lstat(folder, *args, **kwargs)
        if os.fspath(folder) != path:
            return info
        return SimpleNamespace(st_mode = info.st_mode, st_dev = current_device, st_ino = info.st_ino)

    monkeypatch.setattr(os, "lstat", remounted_lstat)
    current_device += 1
    reloaded = studio_db.get_chat_project(env.project["id"])
    assert studio_db.available_project_working_folder(reloaded) == path
    assert reloaded["workingFolderStableIdentity"] == f"apfs:first-volume:{inode}:creation-time"

    volume_uuid = "second-volume"
    assert studio_db.project_working_folder_status(reloaded) == "replaced"
    assert studio_db.available_project_working_folder(reloaded) is None

    conn = studio_db.get_connection()
    try:
        conn.execute(
            "UPDATE chat_projects SET working_folder_identity = ? WHERE id = ?",
            (f"{current_device}:{inode}", env.project["id"]),
        )
        conn.commit()
    finally:
        conn.close()
    reselected_on_older_build = studio_db.get_chat_project(env.project["id"])
    assert reselected_on_older_build["workingFolderStableIdentity"] is None
    assert studio_db.available_project_working_folder(reselected_on_older_build) == path


@pytest.mark.skipif(not hasattr(os, "fstatvfs"), reason = "needs POSIX statvfs")
def test_linux_working_folder_survives_a_new_device_number(env, monkeypatch):
    from utils.paths import project_folder_identity

    path = str(env.repo)
    device, inode = _identity(path)
    shift = 0
    fsid = 0xABC
    lstat, fstat = os.lstat, os.fstat

    def moved(info):
        if info.st_ino != inode:
            return info
        return SimpleNamespace(st_mode = info.st_mode, st_dev = device + shift, st_ino = inode)

    monkeypatch.setattr(project_folder_identity.sys, "platform", "linux")
    monkeypatch.setattr(os, "lstat", lambda *a, **k: moved(lstat(*a, **k)))
    monkeypatch.setattr(os, "fstat", lambda *a, **k: moved(fstat(*a, **k)))
    monkeypatch.setattr(os, "fstatvfs", lambda fd: SimpleNamespace(f_fsid = fsid))
    monkeypatch.setattr(project_folder_identity, "_overlay_handle", lambda fd: None)
    studio_db.set_chat_project_working_folder(env.project["id"], path, (device, inode))

    shift = 1
    reloaded = studio_db.get_chat_project(env.project["id"])
    assert studio_db.project_working_folder_status(reloaded) == "ok"
    assert studio_db.available_project_working_folder(reloaded) == path

    fsid = 0xDEF
    assert studio_db.project_working_folder_status(reloaded) == "replaced"
    assert studio_db.available_project_working_folder(reloaded) is None

    fsid, shift = 0, 0
    studio_db.set_chat_project_working_folder(env.project["id"], path, (device, inode))
    shift = 1
    without_fsid = studio_db.get_chat_project(env.project["id"])
    assert without_fsid["workingFolderStableIdentity"] is None
    assert studio_db.project_working_folder_status(without_fsid) == "replaced"


@pytest.mark.skipif(not hasattr(os, "fstatvfs"), reason = "needs POSIX statvfs")
def test_overlay_folder_survives_a_new_inode_but_not_a_replacement(env, monkeypatch):
    from utils.paths import project_folder_identity

    path = str(env.repo)
    device, inode = _identity(path)
    shift, handle = 0, "1.aa"
    lstat, fstat = os.lstat, os.fstat

    def moved(info):
        if info.st_ino != inode:
            return info
        return SimpleNamespace(st_mode = info.st_mode, st_dev = device, st_ino = inode + shift)

    def status():
        return studio_db.project_working_folder_status(
            studio_db.get_chat_project(env.project["id"])
        )

    monkeypatch.setattr(project_folder_identity.sys, "platform", "linux")
    monkeypatch.setattr(os, "lstat", lambda *a, **k: moved(lstat(*a, **k)))
    monkeypatch.setattr(os, "fstat", lambda *a, **k: moved(fstat(*a, **k)))
    monkeypatch.setattr(os, "fstatvfs", lambda fd: SimpleNamespace(f_fsid = 0xABC))
    monkeypatch.setattr(project_folder_identity, "_overlay_handle", lambda fd: None)
    studio_db.set_chat_project_working_folder(env.project["id"], path, (device, inode))
    monkeypatch.setattr(project_folder_identity, "_overlay_handle", lambda fd: handle)
    assert status() == "ok"
    shift = 1
    assert status() == "ok"
    shift, handle = 0, "1.bb"
    assert status() == "replaced"


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("sudo") is None,
    reason = "needs overlayfs and sudo",
)
def test_real_overlay_keeps_the_folder_when_its_inode_changes(env, repo_parent):
    root = repo_parent.resolve() / "overlay"
    lower, upper, merged = (root / name for name in ("lower", "upper", "merged"))
    merged.mkdir(parents = True)

    def sudo(*args):
        return subprocess.run(["sudo", "-n", *map(str, args)], capture_output = True).returncode

    def mount():
        dirs = f"xino=off,lowerdir={lower},upperdir={upper}/up,workdir={upper}/work"
        return sudo("mount", "-t", "overlay", "overlay", "-o", dirs, merged)

    lower.mkdir()
    upper.mkdir()
    try:
        # Layers on two filesystems are what make the inode numbers temporary.
        if sudo("mount", "-t", "tmpfs", "tmpfs", lower):
            pytest.skip("cannot mount here")
        (lower / "image").mkdir()
        (upper / "up").mkdir()
        (upper / "work").mkdir()
        if mount():
            pytest.skip("cannot mount an overlay here")
        repo, twin, image = (merged / name for name in ("repo", "twin", "image"))
        repo.mkdir()
        twin.mkdir()
        inode = _identity(repo)[1]
        for folder in (repo, image):
            project = {"id": folder.name, "name": folder.name, "createdAt": 1, "updatedAt": 1}
            studio_db.upsert_chat_project(project, working_folder = (str(folder), _identity(folder)))

        def status(id):
            return studio_db.project_working_folder_status(studio_db.get_chat_project(id))

        (image / "first.txt").write_text("x")
        assert status("image") == "ok"
        assert sudo("umount", merged) == 0 and mount() == 0
        for path in (twin, image, repo):
            os.stat(path)
        if _identity(repo)[1] == inode:
            pytest.skip("the inode number did not change")
        assert (status("repo"), status("image")) == ("ok", "ok")
        repo.rmdir()
        twin.rename(repo)
        assert status("repo") == "replaced"
    finally:
        sudo("umount", "-l", merged)
        sudo("umount", "-l", lower)
        sudo("rm", "-rf", upper / "work")


def test_stable_identity_reads_the_real_filesystem(tmp_path):
    from utils.paths.project_folder_identity import project_working_folder_stable_identity

    st = os.stat(tmp_path)
    got = project_working_folder_stable_identity(str(tmp_path), (st.st_dev, st.st_ino))
    if sys.platform == "darwin":
        assert got is not None and got.startswith("apfs:") and f":{st.st_ino}:" in got
    elif sys.platform.startswith("linux") and os.statvfs(tmp_path).f_fsid:
        assert got.partition("@")[0] == f"fsid:{os.statvfs(tmp_path).f_fsid:x}:{st.st_ino}"
    else:
        assert got is None
    assert project_working_folder_stable_identity(str(tmp_path), (st.st_dev, st.st_ino + 1)) is None


@pytest.mark.skipif(
    sys.platform != "darwin" or shutil.which("hdiutil") is None, reason = "needs macOS hdiutil"
)
def test_real_apfs_remount_keeps_the_folder_and_another_volume_is_rejected(env, tmp_path):
    def hdiutil(*args):
        subprocess.run(["hdiutil", *map(str, args)], check = True, capture_output = True)

    mount, other = tmp_path.resolve() / "vol", tmp_path.resolve() / "other"
    mount.mkdir()
    images = [tmp_path / "first.dmg", tmp_path / "second.dmg"]
    for image in images:
        hdiutil("create", "-size", "16m", "-fs", "APFS", "-volname", image.stem, image)
    hdiutil("attach", "-nobrowse", "-mountpoint", mount, images[0])
    try:
        folder = mount / "repo"
        folder.mkdir()
        st = os.stat(folder)
        studio_db.set_chat_project_working_folder(
            env.project["id"], str(folder), (st.st_dev, st.st_ino)
        )
        hdiutil("detach", "-force", mount)
        hdiutil("attach", "-nobrowse", "-mountpoint", mount, images[1])
        folder.mkdir()
        project = studio_db.get_chat_project(env.project["id"])
        assert studio_db.project_working_folder_status(project) == "replaced"
        # Keep the second volume attached elsewhere so the first gets a new device number.
        hdiutil("detach", "-force", mount)
        other.mkdir()
        hdiutil("attach", "-nobrowse", "-mountpoint", other, images[1])
        hdiutil("attach", "-nobrowse", "-mountpoint", mount, images[0])
        if os.stat(folder).st_dev == st.st_dev:
            pytest.skip("the remount kept the device number")
        assert studio_db.project_working_folder_status(project) == "ok"
        assert studio_db.available_project_working_folder(project) == str(folder)
    finally:
        for mounted in (mount, other):
            subprocess.run(["hdiutil", "detach", "-force", str(mounted)], capture_output = True)


def _save_legacy_folder(project_id, path, identity):
    conn = studio_db.get_connection()
    try:
        conn.execute(
            "UPDATE chat_projects SET working_folder = ?, working_folder_identity = ?, "
            "working_folder_stable_identity = NULL WHERE id = ?",
            (path, identity, project_id),
        )
        conn.commit()
    finally:
        conn.close()


def test_a_folder_picked_by_an_older_build_gains_the_stable_identity(env, monkeypatch):
    path = str(env.repo)
    device, inode = _identity(path)
    monkeypatch.setattr(
        studio_db,
        "project_working_folder_stable_identity",
        lambda folder, device_inode: f"stable:{device_inode[1]}",
    )

    _save_legacy_folder(env.project["id"], path, f"{device}:{inode + 1}")
    mismatched = studio_db.get_chat_project(env.project["id"])
    assert studio_db.project_working_folder_status(mismatched) == "replaced"
    assert studio_db.get_chat_project(env.project["id"])["workingFolderStableIdentity"] is None

    _save_legacy_folder(env.project["id"], path, f"{device}:{inode}")
    legacy = studio_db.get_chat_project(env.project["id"])
    assert legacy["workingFolderStableIdentity"] is None
    assert studio_db.project_working_folder_status(legacy) == "ok"
    upgraded = studio_db.get_chat_project(env.project["id"])
    assert upgraded["workingFolderStableIdentity"] == f"stable:{inode}"

    lstat = os.lstat

    def rebooted_lstat(folder, *args, **kwargs):
        info = lstat(folder, *args, **kwargs)
        if os.fspath(folder) != path:
            return info
        return SimpleNamespace(st_mode = info.st_mode, st_dev = device + 1, st_ino = info.st_ino)

    monkeypatch.setattr(os, "lstat", rebooted_lstat)
    assert studio_db.project_working_folder_status(legacy) == "replaced"
    assert studio_db.available_project_working_folder(upgraded) == path


def test_failed_stable_probe_falls_back_to_the_device_check(env, monkeypatch):
    path = str(env.repo)
    device, inode = _identity(path)
    probe = {"value": "fsid:abc:1"}
    monkeypatch.setattr(
        studio_db, "project_working_folder_stable_identity", lambda *_: probe["value"]
    )
    studio_db.set_chat_project_working_folder(env.project["id"], path, (device, inode))
    saved = studio_db.get_chat_project(env.project["id"])
    assert saved["workingFolderStableIdentity"] == "fsid:abc:1"

    probe["value"] = None
    assert studio_db.project_working_folder_status(saved) == "ok"
    moved = {**saved, "workingFolderIdentity": f"{device + 1}:{inode}"}
    assert studio_db.project_working_folder_status(moved) == "replaced"


def test_create_cannot_change_an_existing_projects_folder(env):
    with pytest.raises(studio_db.ProjectWorkingFolderConflictError):
        studio_db.upsert_chat_project(
            {**env.project, "name": "Unexpected rename"},
            working_folder = (str(env.repo), _identity(env.repo)),
        )
    saved = studio_db.get_chat_project("p1")
    assert saved["workingFolder"] is None
    assert saved["name"] == "Repo"


def test_failed_folder_save_rolls_back_project_creation(env):
    conn = studio_db.get_connection()
    try:
        conn.execute("""CREATE TRIGGER reject_workspace BEFORE UPDATE OF working_folder
            ON chat_projects BEGIN SELECT RAISE(ABORT, 'workspace unavailable'); END""")
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(sqlite3.IntegrityError, match = "workspace unavailable"):
        studio_db.upsert_chat_project(
            {"id": "p2", "name": "Repo", "createdAt": 1, "updatedAt": 1},
            working_folder = (str(env.repo), _identity(env.repo)),
        )
    assert studio_db.get_chat_project("p2") is None


def test_create_route_requires_a_verified_lease(env, monkeypatch):
    from routes import chat_history
    from utils import native_path_leases

    seen = []

    def verify(lease, **checks):
        seen.append((lease, checks))
        return _grant(env.repo)

    monkeypatch.setattr(native_path_leases, "verify_native_path_lease", verify)
    body = chat_history.ChatProjectCreate(
        id = "p2", name = "Repo", createdAt = 1, updatedAt = 1, nativePathLease = "picked-folder"
    )
    saved = chat_history.save_project(body, current_subject = "u")
    assert saved.workingFolder == str(env.repo)
    assert seen[0][0] == "picked-folder"
    assert seen[0][1]["expected_path_type"] == "directory"
    assert seen[0][1]["operation"] == "link-documents"


def test_create_route_rejects_invalid_folder_before_creating_project(env, monkeypatch):
    from routes import chat_history

    def refuse(lease):
        raise HTTPException(status_code = 400, detail = "Folder selection expired")

    monkeypatch.setattr(chat_history, "_resolve_project_working_folder", refuse)
    body = chat_history.ChatProjectCreate(
        id = "p2", name = "Repo", createdAt = 1, updatedAt = 1, nativePathLease = "expired"
    )
    with pytest.raises(HTTPException) as caught:
        chat_history.save_project(body, current_subject = "u")
    assert caught.value.status_code == 400
    assert studio_db.get_chat_project("p2") is None


def test_create_failure_after_spending_the_grant_is_an_http_error(env, monkeypatch):
    from routes import chat_history

    monkeypatch.setattr(
        chat_history,
        "_resolve_project_working_folder",
        lambda lease: (str(env.repo), _identity(env.repo)),
    )

    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(chat_history, "upsert_chat_project", locked)
    body = chat_history.ChatProjectCreate(
        id = "p2", name = "Repo", createdAt = 1, updatedAt = 1, nativePathLease = "picked"
    )
    with pytest.raises(HTTPException) as caught:
        chat_history.save_project(body, current_subject = "u")
    assert caught.value.status_code == 500
    plain = chat_history.ChatProjectCreate(id = "p3", name = "Repo", createdAt = 1, updatedAt = 1)
    with pytest.raises(sqlite3.OperationalError):
        chat_history.save_project(plain, current_subject = "u")


def test_resolution_failure_after_spending_the_grant_is_an_http_error(env, monkeypatch):
    from routes import chat_history

    def vanished(lease):
        raise FileNotFoundError("the folder was removed after its grant was verified")

    monkeypatch.setattr(chat_history, "_resolve_project_working_folder", vanished)
    body = chat_history.ChatProjectCreate(
        id = "p2", name = "Repo", createdAt = 1, updatedAt = 1, nativePathLease = "picked"
    )
    with pytest.raises(HTTPException) as caught:
        chat_history.save_project(body, current_subject = "u")
    assert caught.value.status_code == 500
    assert studio_db.get_chat_project("p2") is None


def test_create_with_local_folder_requires_owner(env, monkeypatch):
    from routes import chat_history

    monkeypatch.setattr(chat_history, "is_owner_context", lambda: False)
    body = chat_history.ChatProjectCreate(
        id = "p2", name = "Repo", createdAt = 1, updatedAt = 1, nativePathLease = "picked"
    )
    with pytest.raises(HTTPException) as caught:
        chat_history.save_project(body, current_subject = "managed-account")
    assert caught.value.status_code == 403
    assert studio_db.get_chat_project("p2") is None


def test_http_create_consumes_real_signed_grant_and_tools_write_to_selected_folder(
    env, monkeypatch
):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from routes import chat_history
    from utils import native_path_leases as leases

    secret = b"workspace-test-key-material-32!!!"

    def b64(value):
        return base64.urlsafe_b64encode(value).decode().rstrip("=")

    monkeypatch.setenv(leases.LEASE_SECRET_ENV, b64(secret))
    monkeypatch.setattr(leases, "_CACHED_LEASE_SECRET", None)
    monkeypatch.setattr(leases, "_USED_NONCES", {})
    now = int(time.time() * 1000)
    device, inode = _identity(env.repo)
    payload = {
        "version": 1,
        "operation": "link-documents",
        "canonical_path": str(env.repo),
        "path_kind": "document-folder",
        "path_type": "directory",
        "source_kind": "dialog",
        "token_id_hash": hashlib.sha256(b"test-picker").hexdigest(),
        "issued_at_ms": now,
        "expires_at_ms": now + 120_000,
        "nonce": os.urandom(16).hex(),
        "display_label": "repo",
        "size_bytes": None,
        "modified_ms": None,
        "device_id": format(device, "x"),
        "file_id": format(inode, "x"),
    }
    encoded = b64(json.dumps(payload).encode())
    lease = encoded + "." + b64(hmac.new(secret, encoded.encode(), hashlib.sha256).digest())
    app = FastAPI()
    app.include_router(chat_history.router, prefix = "/api/chat")
    app.dependency_overrides[chat_history.get_current_subject] = lambda: "owner-test"
    body = {"id": "p2", "name": "Repo", "createdAt": 1, "updatedAt": 1, "nativePathLease": lease}
    with TestClient(app) as client:
        response = client.post("/api/chat/projects", json = body)
        assert response.status_code == 200, response.text
        assert response.json()["workingFolder"] == str(env.repo)
        assert "nativePathLease" not in response.json()
        assert client.post("/api/chat/projects", json = {**body, "id": "p3"}).status_code == 400
        assert studio_db.get_chat_project("p3") is None
        assert (
            client.post(
                "/api/chat/projects",
                json = {**body, "id": "p4", "nativePathLease": "forged.signature"},
            ).status_code
            == 400
        )
        assert studio_db.get_chat_project("p4") is None
    result = env.tools._python_exec(
        "from pathlib import Path\nPath('written.txt').write_text('saved')\nprint('done')",
        session_id = "project-p2",
    )
    assert "done" in result, result
    assert (env.repo / "written.txt").read_text() == "saved"
    assert not (Path(response.json()["sandboxPath"]) / "written.txt").exists()


def _use_repo(env):
    return studio_db.set_chat_project_working_folder("p1", str(env.repo), _identity(env.repo))


def test_tools_run_in_the_users_folder_and_back(env):
    managed = env.tools._get_project_workdir("project-p1")
    assert managed == os.path.realpath(env.project["sandboxPath"])
    assert env.tools._get_workdir("project-p1") == managed

    saved = _use_repo(env)
    assert saved["workingFolder"] == str(env.repo)
    assert env.tools._get_project_workdir("project-p1") == os.path.realpath(env.repo)
    assert env.tools._get_workdir("project-p1") == os.path.realpath(env.repo)

    cleared = studio_db.set_chat_project_working_folder("p1", None)
    assert cleared["workingFolder"] is None
    assert env.tools._get_workdir("project-p1") == managed


@pytest.mark.parametrize("missing", ["workspace", "sandbox"])
def test_linked_folder_remains_usable_when_managed_storage_is_offline(env, tmp_path, missing):
    from core.inference import gallery_projects
    from routes import chat_history

    _use_repo(env)
    # Resolve once before disconnecting storage to exercise an existing tool session too.
    assert env.tools._get_workdir("project-p1") == str(env.repo)
    root = Path(env.project["rootPath"])
    absent = root if missing == "workspace" else root / "sandbox"
    absent.rename(tmp_path / "offline-storage")

    opened = chat_history.get_project("p1", current_subject = "u")
    assert opened.rootPath == str(root)
    assert opened.workingFolder == str(env.repo)
    assert env.tools._get_workdir("project-p1") == str(env.repo)
    assert gallery_projects._sandbox_dir("p1") == str(env.repo)
    assert (env.repo / "main.py").read_text() == "print('hi')\n"
    assert not absent.exists()


def test_replaced_linked_folder_does_not_bypass_offline_workspace_check(env, tmp_path):
    from core.inference import gallery_projects
    from routes import chat_history

    _use_repo(env)
    root = Path(env.project["rootPath"])
    root.rename(tmp_path / "offline-storage")
    env.repo.rename(env.repo.with_name("repo-moved"))
    env.repo.mkdir()

    with pytest.raises(HTTPException) as exc:
        chat_history.get_project("p1", current_subject = "u")
    assert exc.value.status_code == 503
    with pytest.raises(studio_db.ProjectWorkspaceUnavailableError):
        env.tools._get_workdir("project-p1")
    with pytest.raises(studio_db.ProjectWorkspaceUnavailableError):
        gallery_projects._sandbox_dir("p1")
    assert not root.exists()
    assert list(env.repo.iterdir()) == []


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("missing", ["workspace", "sandbox"])
def test_offline_project_tools_do_not_create_a_fallback_workspace(env, tmp_path, cached, missing):
    if cached:
        assert env.tools._get_workdir("project-p1") == env.project["sandboxPath"]
    root = Path(env.project["rootPath"])
    absent = root if missing == "workspace" else root / "sandbox"
    offline = tmp_path / "offline-storage"
    absent.rename(offline)

    with pytest.raises(studio_db.ProjectWorkspaceUnavailableError):
        env.tools._get_workdir("project-p1")
    with pytest.raises(studio_db.ProjectWorkspaceUnavailableError):
        env.tools.resolve_sandbox_workdir("project-p1")
    for execute, code in (
        (env.tools._python_exec, "print(1)"),
        (env.tools._bash_exec, "echo test"),
    ):
        result = execute(code, session_id = "project-p1")
        assert result.startswith("Execution error:"), result
        assert str(absent) in result
        assert "Reconnect" in result and "restore" in result
    assert not (Path(env.tools.sandbox_root()) / "project-p1").exists()
    assert not absent.exists()

    offline.rename(absent)
    assert env.tools._get_workdir("project-p1") == env.project["sandboxPath"]


@pytest.mark.parametrize("missing", ["workspace", "sandbox", "linked"])
def test_selected_project_folder_disappearing_is_not_recreated(env, monkeypatch, missing):
    if missing == "linked":
        _use_repo(env)
        absent = env.repo
    else:
        root = Path(env.project["rootPath"])
        absent = root if missing == "workspace" else root / "sandbox"
    (absent / "keep.txt").write_text("original files")
    offline = absent.with_name(absent.name + "-offline")
    resolve = env.tools._project_workdir_for

    def disconnect_after_resolving(session_id):
        workdir = resolve(session_id)
        absent.rename(offline)
        return workdir

    monkeypatch.setattr(env.tools, "_project_workdir_for", disconnect_after_resolving)

    with pytest.raises(studio_db.ProjectWorkspaceUnavailableError):
        env.tools._get_workdir("project-p1")
    assert not absent.exists()
    assert (offline / "keep.txt").read_text() == "original files"
    assert not (Path(env.tools.sandbox_root()) / "project-p1").exists()


@pytest.mark.parametrize("managed_available", [False, True])
def test_linked_folder_disappearing_during_resolution_names_the_missing_folder(
    env, monkeypatch, managed_available
):
    _use_repo(env)
    root = Path(env.project["rootPath"])
    if not managed_available:
        root.rename(root.with_name(root.name + "-offline"))
    available = studio_db.available_project_working_folder
    calls = 0

    def disconnect_after_first_check(project):
        nonlocal calls
        folder = available(project)
        calls += 1
        if calls == 1:
            assert folder == str(env.repo)
            env.repo.rename(env.repo.with_name("repo-offline"))
        return folder

    monkeypatch.setattr(studio_db, "available_project_working_folder", disconnect_after_first_check)

    with pytest.raises(studio_db.ProjectWorkspaceUnavailableError) as caught:
        env.tools._get_workdir("project-p1")
    assert caught.value.path == str(env.repo)
    assert root.exists() is managed_available
    assert calls >= 2
    assert not env.repo.exists()
    assert (env.repo.with_name("repo-offline") / "main.py").is_file()


def test_offline_project_does_not_interrupt_unrelated_chat_cleanup(env, tmp_path, monkeypatch):
    from routes import chat_history

    # A chat may have the same id as a project's tool session but owns a separate sandbox.
    monkeypatch.setattr(studio_db, "get_chat_thread", lambda tid: {"id": tid})
    sessions = ("project-p1", "unrelated-chat")
    workdirs = [Path(env.tools._get_workdir(session)) for session in sessions]
    for workdir in workdirs:
        (workdir / "chat.txt").write_text("chat files")
    root = Path(env.project["rootPath"])
    (root / "sandbox" / "keep.txt").write_text("project files")
    offline = tmp_path / "offline-storage"
    root.rename(offline)
    monkeypatch.setattr(studio_db, "get_chat_thread", lambda tid: None)
    monkeypatch.setattr(chat_history, "get_chat_thread", lambda tid: None)

    removed, kept = asyncio.run(chat_history._remove_sandboxes(sessions, delete_files = True))

    assert (removed, kept) == (2, [])
    assert all(not workdir.exists() for workdir in workdirs)
    assert not root.exists()
    assert (offline / "sandbox" / "keep.txt").read_text() == "project files"


def test_setting_and_clearing_are_idempotent(env):
    first = _use_repo(env)
    second = _use_repo(env)
    assert first["workingFolder"] == second["workingFolder"] == str(env.repo)
    assert studio_db.set_chat_project_working_folder("p1", None)["workingFolder"] is None
    assert studio_db.set_chat_project_working_folder("p1", None)["workingFolder"] is None
    assert studio_db.set_chat_project_working_folder("missing", None) is None


def test_a_saved_record_cannot_set_or_drop_the_folder(env):
    studio_db.upsert_chat_project({**env.project, "workingFolder": "/etc", "updatedAt": 2})
    assert studio_db.get_chat_project("p1")["workingFolder"] is None
    _use_repo(env)
    studio_db.upsert_chat_project({**env.project, "name": "Renamed", "updatedAt": 3})
    project = studio_db.get_chat_project("p1")
    assert project["name"] == "Renamed"
    assert project["workingFolder"] == str(env.repo)


@pytest.mark.parametrize("replaced", [False, True])
def test_tools_stop_when_the_chosen_folder_is_gone_instead_of_writing_elsewhere(
    env, monkeypatch, replaced
):
    from auth import policy
    from core.inference import gallery_projects

    _use_repo(env)
    env.repo.rename(env.repo.with_name("repo-moved"))
    if replaced:
        env.repo.mkdir()
    for tool, args in (
        ("edit_file", {"path": "new.md", "edits": [{"old_string": "", "new_string": "hi"}]}),
        ("terminal", {"command": "echo hi > new.md"}),
        ("python", {"code": "open('new.md', 'w').write('hi')"}),
        ("view_image", {"path": "a.png"}),
    ):
        result = str(env.tools.execute_tool(tool, args, session_id = "project-p1"))
        assert "rror:" in result and "choose the folder again" in result
    with pytest.raises(studio_db.ProjectWorkspaceUnavailableError):
        gallery_projects._sandbox_dir("p1")
    managed = os.path.realpath(env.project["sandboxPath"])
    assert not list(Path(managed).rglob("new.md")) and not (env.repo / "new.md").exists()

    monkeypatch.setattr(policy, "api_full_access_refused", lambda: True)
    assert env.tools._get_project_workdir("project-p1") == managed


def test_the_users_folder_keeps_its_mode(env):
    _use_repo(env)
    # Windows reports 0o777 and ignores chmod.
    before = stat.S_IMODE(os.stat(env.repo).st_mode)
    env.tools._get_workdir("project-p1")
    assert stat.S_IMODE(os.stat(env.repo).st_mode) == before


def test_a_folder_cleared_mid_resolve_still_keeps_its_mode(env, monkeypatch):
    # Cleared between the resolve and the chmod.
    before = stat.S_IMODE(os.stat(env.repo).st_mode)
    monkeypatch.setattr(env.tools, "_project_workdir_for", lambda _sid: os.path.realpath(env.repo))
    env.tools._get_workdir("project-p1")
    assert stat.S_IMODE(os.stat(env.repo).st_mode) == before


def test_tools_in_the_users_folder_skip_the_isolation_scan(env, monkeypatch):
    from core.inference import os_sandbox

    # An isolation host whose workdir scan refuses the folder (an external hard link, say).
    def refuse(plan):
        raise os_sandbox.WorkdirUnsafeError(f"the session workdir {plan.workdir} is unsafe")

    monkeypatch.setattr(os_sandbox, "prepare_tool_launch", refuse)
    managed = env.tools.execute_tool("terminal", {"command": "pwd"}, session_id = "project-p1")
    assert "unsafe" in managed
    _use_repo(env)
    out = env.tools.execute_tool("terminal", {"command": "pwd"}, session_id = "project-p1")
    # Git Bash prints the POSIX spelling (/c/Users/...), so match the folder names, not the full path.
    assert f"{env.repo.parent.name}/repo" in out.replace("\\", "/") and "unsafe" not in out
    ran = env.tools.execute_tool(
        "python", {"code": "import os; print(os.getcwd())"}, session_id = "project-p1"
    )
    assert os.path.realpath(env.repo) in ran


def _keep_sandbox(env, on = True):
    from routes import chat_history
    patch = chat_history.ChatProjectPatch(sandboxWorkingFolder = on)
    return chat_history.patch_project("p1", patch, current_subject = "u")


def test_the_full_path_of_a_file_in_the_chosen_folder_asks_as_its_relative_path(env, monkeypatch):
    from auth import policy
    from core.inference import tool_path_approval
    from state.tool_policy import needs_tool_confirmation

    _use_repo(env)
    (env.repo / ".ssh").mkdir()
    (env.repo.parent / "notes.txt").write_text("private")
    # With slashes: a POSIX shell reads backslashes differently, so those ask on Windows.
    repo = env.repo.as_posix()
    inside, outside = f"{repo}/main.py", (env.repo.parent / "notes.txt").as_posix()

    def asks(
        kind,
        text,
        session = "project-p1",
    ):
        return needs_tool_confirmation(
            confirm_tool_calls = True,
            bypass_permissions = False,
            permission_mode = "auto",
            name = kind,
            arguments = {"code" if kind == "python" else "command": text},
            session_id = session,
        )

    reads = [("terminal", "cat {}"), ("python", "print(open({!r}).read())")]
    writes = [("terminal", "echo a > {}"), ("python", "open({!r}, 'w').write('a')")]
    for kind, call in reads + writes:
        assert not asks(kind, call.format(inside)), call
        assert asks(kind, call.format(outside)), call
        assert asks(kind, call.format(f"{repo}/.ssh/id_rsa")), call
        assert asks(kind, call.format(inside), "project-other"), call
    assert not asks("terminal", f"cd {repo} && cat main.py")
    assert asks("terminal", f"rm {inside}") and asks("terminal", "rm main.py")
    if sys.platform != "win32":
        (env.repo / "link").symlink_to(outside)
        assert asks("terminal", f"cat {repo}/link")
    # As on a drive under /run/media, where only a folder the user named runs unasked.
    with monkeypatch.context() as drive:
        mount = (os.path.normcase(str(env.repo.parent)),)
        drive.setattr(tool_path_approval, "_USER_STORAGE_MOUNTS", mount)
        drive.setattr(tool_path_approval, "_WRITABLE_RUNTIME_SUBTREES", mount)
        for kind, call in reads + writes:
            assert not asks(kind, call.format(inside)), call
            assert asks(kind, call.format(outside)), call
    lookups = []
    find = env.tools._user_folder
    monkeypatch.setattr(env.tools, "_user_folder", lambda sid: lookups.append(sid) or find(sid))
    assert not asks("python", f"open({inside!r}).read()\n" * 20)
    assert lookups == ["project-p1"]
    assert env.tools.classified_user_folder() is None
    monkeypatch.setattr(policy, "api_full_access_refused", lambda: True)
    assert asks("terminal", f"cat {inside}")


def test_a_write_to_a_quoted_full_path_in_the_chosen_folder_does_not_ask(env):
    from core.inference import tool_path_approval
    from state.tool_policy import needs_tool_confirmation

    _use_repo(env)

    def asks(command):
        return needs_tool_confirmation(
            confirm_tool_calls = True,
            bypass_permissions = False,
            permission_mode = "auto",
            name = "terminal",
            arguments = {"command": command},
            session_id = "project-p1",
        )

    for shell in ("echo a > {}", "echo a >> {}", "echo a >{}"):
        assert not asks(shell.format(f'"{env.repo / "notes.txt"}"')), shell
        assert asks(shell.format(f'"{env.repo.parent / "notes.txt"}"')), shell
        assert asks(shell.format(f'"{env.repo / ".ssh" / "id_rsa"}"')), shell
    for written, opened in (
        (r'"C:\Users\me\a b.txt"', r"C:\Users\me\a b.txt"),
        (r'"C:\\Users\\me"', r"C:\Users\me"),
        (r'"/srv/\$x\"y"', '/srv/$x"y'),
        (r"/srv/a\ b", "/srv/a b"),
        (r"'/srv/a\b'", r"/srv/a\b"),
    ):
        assert tool_path_approval._raw_redirection_targets(f"echo a > {written}") == [
            (opened, True)
        ]


@pytest.mark.parametrize("isolated", [True, False, None])
def test_an_unasked_full_path_is_not_refused_where_nothing_isolates(env, monkeypatch, isolated):
    from core.inference import os_sandbox
    from state import tool_policy

    _use_repo(env)
    monkeypatch.setattr(os_sandbox, "cached_tool_isolation", lambda _tool: isolated)

    def decide(command):
        call = dict(
            confirm_tool_calls = True,
            bypass_permissions = False,
            permission_mode = "off",
            name = "terminal",
            arguments = {"command": command},
            session_id = "project-p1",
        )
        asks = tool_policy.needs_tool_confirmation(**call)
        return asks, tool_policy.requires_os_isolation(**call, prompted = asks)

    path = env.repo.as_posix()
    assert decide(f"cat {path}/main.py") == (False, isolated is True)
    assert decide(f"rm {path}/main.py") == (isolated is not True, isolated is True)


def _needs_isolation(kind):
    from core.inference import os_sandbox
    capability = os_sandbox.capability_snapshot(
        execution_kind = kind,
        selected_executable = sys.executable if kind == "python" else shutil.which("bash"),
    )
    if not capability.available:
        pytest.skip(capability.reason)


@pytest.mark.parametrize("kind", ["terminal", "python"])
@pytest.mark.parametrize("isolated", [False, True], ids = ["default", "os-sandbox"])
def test_tool_temps_stay_outside_the_chosen_git_repo(env, kind, isolated):
    if kind == "terminal" and sys.platform == "win32":
        pytest.skip("the Terminal command uses a POSIX shell")
    if not shutil.which("git"):
        pytest.skip("requires git")
    if isolated:
        _needs_isolation(kind)

    def git(*args):
        return subprocess.check_output(["git", "-C", str(env.repo), *args], text = True)

    git("init", "-q")
    git("add", "main.py")
    before = git("status", "--porcelain")
    _use_repo(env)
    assert env.tools._get_workdir("project-p1") == str(env.repo.resolve())
    if isolated:
        studio_db.update_chat_project("p1", {"sandboxWorkingFolder": True})

    if kind == "terminal":
        args = {"command": 'mktemp "$TMPDIR/build.XXXXXXXXXX"'}
    else:
        args = {
            "code": "from pathlib import Path\n"
            "from tempfile import mkdtemp\n"
            "scratch = Path(mkdtemp(prefix='TemporaryDirectory.'))\n"
            "(scratch / '.keep-directory').touch()\n"
            "print(scratch)"
        }
    result = env.tools.execute_tool(kind, args, session_id = "project-p1")
    assert result and not result.startswith("Execution error"), result
    scratch = Path(result.splitlines()[0])
    assert scratch.is_absolute()
    assert env.repo.resolve() not in scratch.resolve().parents
    assert "__FILES__" not in result
    assert not (env.repo / "unsloth-tmp").exists()
    assert git("status", "--porcelain") == before
    record = env.tools._last_tool_execution_record
    assert record.os_isolation == isolated
    assert record.cleanup_status == "complete"


def test_bypass_scratch_is_reused_and_preserves_a_legacy_folder(env):
    _use_repo(env)
    legacy = env.repo / "unsloth-tmp"
    legacy.mkdir()
    existing = legacy / "keep.txt"
    existing.write_text("existing project file")

    args = {"code": "import tempfile\nprint(tempfile.mkdtemp())"}
    paths = []
    for _ in range(2):
        result = env.tools.execute_tool(
            "python", args, session_id = "project-p1", disable_sandbox = True
        )
        path = Path(result.strip())
        assert path.is_absolute(), result
        assert env.repo.resolve() not in path.resolve().parents
        paths.append(path)
    assert paths[0] != paths[1] and paths[0].parent == paths[1].parent
    assert list(legacy.iterdir()) == [existing]
    assert existing.read_text() == "existing project file"


@pytest.fixture
def git_user(env, tmp_path, monkeypatch):
    if not shutil.which("git"):
        pytest.skip("requires git")
    home = tmp_path / "users-home"
    home.mkdir()
    (home / ".gitconfig").write_text(
        '[user]\n\tname = "Ada \\"A\\" Love\\nlace"\n\temail = ada@example.com\n[credential]\n\thelper = secret\n'
    )
    (home / "private").write_text("[credential]\n\thelper = secret\n")
    if sys.platform != "win32":
        system, wrapper = tmp_path / "system", tmp_path / "bin" / "git"
        system.write_text("[include]\n\tpath = ~/private\n[core]\n\tabbrev = 11\n")
        wrapper.parent.mkdir()
        wrapper.write_text(
            f'#!/bin/sh\nexport GIT_CONFIG_SYSTEM="${{GIT_CONFIG_SYSTEM-{system}}}"\n'
            f'exec {shlex.quote(shutil.which("git"))} "$@"\n'
        )
        wrapper.chmod(0o755)
        monkeypatch.setenv("PATH", str(wrapper.parent), prepend = os.pathsep)
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    for name in ("GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM", "XDG_CONFIG_HOME"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", str(home / "private"))
    _use_repo(env)
    subprocess.run(["git", "init", "-q", str(env.repo)], check = True)


def _model_runs(env, kind, full, *commands):
    source = "; ".join(shlex.join(["git", *command]) for command in commands)
    if kind == "python":
        runs = [f"subprocess.run({['git', *command]!r})" for command in commands]
        source = "\n".join(["import subprocess", *runs])
    args = {"code" if kind == "python" else "command": source}
    return env.tools.execute_tool(kind, args, session_id = "project-p1", disable_sandbox = full)


@pytest.mark.parametrize("mode", ["default", "full-access", "isolated"])
@pytest.mark.parametrize("kind", ["terminal", "python"])
def test_the_models_commits_carry_the_users_name(env, git_user, tmp_path, kind, mode):
    if kind == "terminal" and sys.platform == "win32":
        pytest.skip("the Terminal command uses a POSIX shell")
    full, isolated = mode == "full-access", mode == "isolated"
    if isolated:
        _needs_isolation(kind)
        if sys.platform != "win32":
            (tmp_path / "bin" / "git").unlink()
        studio_db.update_chat_project("p1", {"sandboxWorkingFolder": True})
    listing = ("config", "--system", "--includes", "--list")
    host_env = {k: v for k, v in os.environ.items() if k != "GIT_CONFIG_SYSTEM"}
    host = subprocess.run(["git", *listing], env = host_env, capture_output = True, text = True).stdout
    core = [line for line in host.splitlines() if line.startswith("core.")]
    assert isolated or sys.platform == "win32" or "core.abbrev=11" in core
    commit = ("commit", "-q", "--allow-empty", "-m", "x"), ("log", "-1", "--format=by %an <%ae>")
    out = _model_runs(env, kind, full, *commit, listing, ("config", "credential.helper"))
    assert 'by Ada "A" Lovelace <ada@example.com>' in out and "secret" not in out
    assert isolated or all(line in out for line in core)
    assert not list(env.repo.glob("*gitconfig*"))
    out = _model_runs(env, kind, full, ("config", "user.name", "Repo"), *commit)
    assert "by Repo <ada@example.com>" in out


@pytest.mark.skipif(sys.platform == "win32", reason = "creating a link needs a privilege there")
def test_the_git_name_is_not_written_through_a_link_nor_for_another_account(
    env, git_user, tmp_path, monkeypatch
):
    path = Path(env.tools._git_identity_env("git status", str(env.repo))["GIT_CONFIG_SYSTEM"])
    path.unlink()
    (tmp_path / "victim").write_text("mine")
    path.symlink_to(tmp_path / "victim")
    assert env.tools._git_identity_env("git status", str(env.repo))
    assert (tmp_path / "victim").read_text() == "mine" and not path.is_symlink()
    planted = env.repo / ".venv" / "bin" / "git"
    planted.parent.mkdir(parents = True)
    planted.write_text(f"#!/bin/sh\ntouch {shlex.quote(str(tmp_path / 'ran'))}\n")
    planted.chmod(0o755)
    with monkeypatch.context() as patch:
        patch.setenv("PATH", str(planted.parent), prepend = os.pathsep)
        assert env.tools._git_identity_env("git status", str(env.repo))
    assert not (tmp_path / "ran").exists()
    assert os.listdir(path.parent) == [path.name]
    assert str(path.parent) != env.tools._project_tool_temp_dir(str(env.repo))
    path.unlink()
    path.mkdir()
    assert env.tools._git_identity_env("git status", str(env.repo)) == {}
    assert os.listdir(path.parent) == [path.name]
    assert env.tools._git_identity_env("ls", str(env.repo)) == {}
    monkeypatch.setattr(env.tools, "is_owner_context", lambda: False)
    assert env.tools._git_identity_env("git status", str(env.repo)) == {}


@pytest.mark.parametrize("refused", [False, True])
def test_an_isolated_git_gets_the_name_only_with_the_right_to_read_it(env, monkeypatch, refused):
    sandbox = env.tools.os_sandbox
    monkeypatch.setattr(sandbox, "overlaps_studio_state", lambda path: refused)
    monkeypatch.setattr(
        sandbox,
        "prepare_tool_launch",
        lambda plan: types.SimpleNamespace(plan = plan, preexec_fn = None, execution_record = None),
    )
    config = str(env.repo.parent / "config")
    plan = sandbox.ToolLaunchPlan(
        argv = ("git",),
        workdir = str(env.repo),
        env = {"A": "1", "GIT_CONFIG_SYSTEM": config},
        requested_mode = "required",
    )
    plan = env.tools._prepare_tool_launch(plan).plan
    assert plan.approved_read_paths == (() if refused else (config,))
    assert plan.env == ({"A": "1"} if refused else {"A": "1", "GIT_CONFIG_SYSTEM": config})


@pytest.mark.skipif(sys.platform == "win32", reason = "AF_UNIX socket paths are POSIX only")
def test_project_tool_scratch_leaves_room_for_unix_sockets(env, monkeypatch, tmp_path):
    long_root = tmp_path / ("t" * max(1, 90 - len(str(tmp_path))))
    long_root.mkdir()
    monkeypatch.setattr(env.tools, "tmp_root", lambda: long_root)
    _use_repo(env)
    code = (
        "import multiprocessing, tempfile\n"
        "if __name__ == '__main__':\n"
        "    with multiprocessing.Manager() as manager:\n"
        "        print('manager', manager.list([1])[0])\n"
        "    print(tempfile.gettempdir())\n"
    )
    for disable_sandbox in (False, True):
        result = env.tools.execute_tool(
            "python", {"code": code}, session_id = "project-p1", disable_sandbox = disable_sandbox
        )
        assert "manager 1" in result, result
        scratch = Path(result.strip().splitlines()[-1])
        assert env.repo.resolve() not in scratch.resolve().parents


@pytest.mark.skipif(sys.platform == "win32", reason = "the Terminal command uses a POSIX shell")
def test_a_background_job_keeps_its_temp_dir_after_the_call(env):
    _use_repo(env)
    command = "(sleep 1; mktemp > bg.log 2>&1 || echo FAILED >> bg.log) > /dev/null 2>&1 &"
    env.tools.execute_tool(
        "terminal", {"command": command}, session_id = "project-p1", disable_sandbox = True
    )
    log = env.repo / "bg.log"
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and not (log.exists() and log.read_text().strip()):
        time.sleep(0.1)
    scratch = Path(log.read_text().strip())
    assert scratch.is_file(), log.read_text()
    assert env.repo.resolve() not in scratch.resolve().parents


def test_the_folder_sandbox_setting_is_off_by_default_and_persists(env):
    assert studio_db.get_chat_project("p1")["sandboxWorkingFolder"] is False
    assert _keep_sandbox(env).sandboxWorkingFolder is True
    assert _keep_sandbox(env).sandboxWorkingFolder is True
    # A saved-record upsert (import, rename) leaves it alone, and the migration reruns cleanly.
    studio_db.upsert_chat_project({**env.project, "name": "Renamed", "updatedAt": 2})
    studio_db._schema_ready.clear()
    assert studio_db.get_chat_project("p1")["sandboxWorkingFolder"] is True
    assert _keep_sandbox(env, False).sandboxWorkingFolder is False


def test_a_null_folder_sandbox_patch_is_refused(env):
    from routes import chat_history
    with pytest.raises(HTTPException) as err:
        chat_history.patch_project(
            "p1",
            chat_history.ChatProjectPatch(sandboxWorkingFolder = None),
            current_subject = "u",
        )
    assert err.value.status_code == 400


def test_an_api_caller_cannot_change_the_folder_sandbox(env):
    from routes import chat_history
    from utils.account_context import OWNER, as_api_caller, run_as

    _keep_sandbox(env)
    for on in (False, True):
        with pytest.raises(HTTPException) as err:
            run_as(
                as_api_caller(OWNER),
                chat_history.patch_project,
                "p1",
                chat_history.ChatProjectPatch(sandboxWorkingFolder = on),
                current_subject = "u",
            )
        assert err.value.status_code == 403
    assert studio_db.get_chat_project("p1")["sandboxWorkingFolder"] is True
    renamed = run_as(
        as_api_caller(OWNER),
        chat_history.patch_project,
        "p1",
        chat_history.ChatProjectPatch(name = "Renamed"),
        current_subject = "u",
    )
    assert renamed.name == "Renamed"


def test_a_project_can_keep_the_os_sandbox_in_the_users_folder(env, monkeypatch):
    from core.inference import os_sandbox

    reached = []

    def refuse(plan):
        reached.append(plan.workdir)
        raise os_sandbox.WorkdirUnsafeError(f"the session workdir {plan.workdir} is unsafe")

    monkeypatch.setattr(os_sandbox, "prepare_tool_launch", refuse)
    _use_repo(env)
    _keep_sandbox(env)
    terminal = env.tools.execute_tool("terminal", {"command": "pwd"}, session_id = "project-p1")
    python = env.tools.execute_tool("python", {"code": "print(1)"}, session_id = "project-p1")
    assert "unsafe" in terminal and "unsafe" in python
    assert reached == [os.path.realpath(env.repo)] * 2

    _keep_sandbox(env, False)
    out = env.tools.execute_tool("terminal", {"command": "pwd"}, session_id = "project-p1")
    assert "unsafe" not in out and len(reached) == 2


def test_an_unreadable_folder_sandbox_setting_keeps_the_sandbox(env, monkeypatch):
    import sys
    from core.inference import os_sandbox

    reached = []

    def refuse(plan):
        reached.append(plan.workdir)
        raise os_sandbox.WorkdirUnsafeError("stop here")

    real = studio_db.get_chat_project

    def locked(project_id):
        if sys._getframe(1).f_code.co_name == "_chosen_project":
            raise sqlite3.OperationalError("database is locked")
        return real(project_id)

    monkeypatch.setattr(os_sandbox, "prepare_tool_launch", refuse)
    monkeypatch.setattr(studio_db, "get_chat_project", locked)
    _use_repo(env)
    env.tools.execute_tool("terminal", {"command": "pwd"}, session_id = "project-p1")
    env.tools.execute_tool("python", {"code": "print(1)"}, session_id = "project-p1")
    assert reached == [os.path.realpath(env.repo)] * 2


def test_a_sandboxed_users_folder_refuses_instead_of_running_on_the_host(env, monkeypatch):
    from core.inference import os_sandbox

    modes = []

    def unavailable(plan):
        modes.append(plan.requested_mode)
        raise os_sandbox.SandboxUnavailableError("no sandbox on this host")

    monkeypatch.setattr(os_sandbox, "prepare_tool_launch", unavailable)
    _use_repo(env)
    _keep_sandbox(env)
    out = env.tools.execute_tool("terminal", {"command": "pwd"}, session_id = "project-p1")
    ran = env.tools.execute_tool(
        "python", {"code": "import os; print(os.getcwd())"}, session_id = "project-p1"
    )
    assert modes == ["required", "required"]
    assert os.path.realpath(env.repo) not in out + ran


def test_windows_cmd_isolated_is_required_when_the_project_keeps_the_sandbox(env, monkeypatch):
    from core.inference import os_sandbox

    seen = []

    def stop(plan, **kw):
        seen.append((plan.requested_mode, kw.get("user_folder"), kw.get("folder_sandboxed")))
        raise os_sandbox.SandboxUnavailableError("stop here")

    monkeypatch.setattr(env.tools, "_terminal_profile", lambda keep_host = False: "cmd_isolated")
    monkeypatch.setattr(env.tools, "_windows_system_cmd", lambda: "cmd.exe", raising = False)
    monkeypatch.setattr(env.tools, "_prepare_tool_launch", stop)
    _use_repo(env)
    _keep_sandbox(env)
    env.tools.execute_tool("terminal", {"command": "dir"}, session_id = "project-p1")
    assert seen == [("required", True, True)]


@pytest.mark.skipif(
    platform.system() not in ("Linux", "Darwin"), reason = "needs bubblewrap or Seatbelt"
)
def test_a_sandboxed_users_folder_cannot_read_outside_it(env, repo_parent):
    from core.inference import os_sandbox

    if not os_sandbox.capability_snapshot().available:
        pytest.skip("the OS sandbox is unavailable on this host")
    secret = repo_parent / "outside.txt"
    secret.write_text("host-secret\n")
    code = f"print(open({str(secret)!r}).read())"
    _use_repo(env)
    on_host = env.tools.execute_tool("python", {"code": code}, session_id = "project-p1")
    assert "host-secret" in on_host
    _keep_sandbox(env)
    sandboxed = env.tools.execute_tool("python", {"code": code}, session_id = "project-p1")
    assert "host-secret" not in sandboxed
    inside = env.tools.execute_tool(
        "python", {"code": "print(open('main.py').read())"}, session_id = "project-p1"
    )
    assert "print('hi')" in inside


@pytest.mark.skipif(
    platform.system() not in ("Linux", "Darwin"), reason = "needs bubblewrap or Seatbelt"
)
def test_a_sandboxed_users_folder_keeps_the_sandbox_home_out_of_git(env):
    from core.inference import os_sandbox

    if not os_sandbox.capability_snapshot().available:
        pytest.skip(reason = "needs the OS sandbox on this host")
    _git_repo(env)
    _keep_sandbox(env)
    _write_from_a_tool(env, "python", ".cache/routes.json", ".cache/pip/x")
    _write_from_a_tool(env, "terminal", ".cache/matplotlib/y")
    assert (env.repo / ".cache/pip/x").is_file()
    assert (env.repo / ".cache/matplotlib/y").is_file()
    assert _uncommitted(env) == [".cache/routes.json"]


@pytest.mark.skipif(
    platform.system() not in ("Linux", "Darwin"), reason = "needs bubblewrap or Seatbelt"
)
def test_a_sandboxed_command_can_stage_its_output_without_its_cache(env, monkeypatch):
    from core.inference import os_sandbox

    if not os_sandbox.capability_snapshot().available:
        pytest.skip(reason = "needs the OS sandbox on this host")
    if sys.platform == "linux":
        from core.inference import sandbox_linux
        monkeypatch.setattr(sandbox_linux, "_model_cache_binds", lambda workdir: {})
    _git_repo(env, ".cache/uv/owned")
    _keep_sandbox(env)
    command = (
        "mkdir -p .cache/pip && echo cache > .cache/pip/x && "
        "echo project > .cache/uv/new && echo done > report.md && git add -A"
    )
    result = env.tools.execute_tool("terminal", {"command": command}, session_id = "project-p1")
    assert (env.repo / ".cache/pip/x").is_file(), result
    staged = _git(env, "diff", "--cached", "--name-only").splitlines()
    assert staged == [".cache/uv/new", "report.md"], result


def _git(env, *args):
    git = ["git", "-C", str(env.repo), "-c", "user.email=t@t", "-c", "user.name=t", *args]
    return subprocess.check_output(git, text = True)


def _git_repo(env, *own):
    if not shutil.which("git"):
        pytest.skip(reason = "requires a Git repository")
    for name in own:
        (env.repo / name).parent.mkdir(parents = True, exist_ok = True)
        (env.repo / name).write_text("own")
    _git(env, "init", "-q")
    _git(env, "add", "-f", "main.py", *own)
    _git(env, "commit", "-qm", "init")
    _use_repo(env)


def _uncommitted(env):
    status = _git(env, "status", "--porcelain", "--untracked-files=all")
    return [line[3:] for line in status.splitlines()]


def _write_from_a_tool(env, kind, *names, **options):
    if kind == "terminal" and sys.platform == "win32":
        pytest.skip(reason = "the Terminal command uses a POSIX shell")
    if kind == "terminal":
        lines = [f'mkdir -p "$(dirname "$HOME/{name}")"; echo x > "$HOME/{name}"' for name in names]
        args = {"command": "; ".join(lines)}
    else:
        args = {
            "code": "import os\n"
            f"for name in {names!r}:\n"
            "    path = os.path.join(os.environ['HOME'], name)\n"
            "    os.makedirs(os.path.dirname(path), exist_ok = True)\n"
            "    open(path, 'w').write('x')"
        }
    result = env.tools.execute_tool(kind, args, session_id = "project-p1", **options)
    assert not result.startswith(("Execution error", "Exit code", "Blocked")), result


_TOOL_LEFTOVERS = (
    ".cache/pip/http-v2/x",
    ".cache/matplotlib/x",
    ".npm/_cacache/x",
    ".rustup/settings.toml",
    ".matplotlib/fontlist.json",
    ".unsloth-packages/lib/x.py",
    "Library/Caches/pip/x",
    "npm-cache/_cacache/x",
    "pip/Cache/http-v2/x",
)


@pytest.mark.parametrize("full_access", [False, True], ids = ["default", "full-access"])
@pytest.mark.parametrize("kind", ["terminal", "python"])
def test_caches_and_packages_of_a_call_stay_out_of_the_users_commit(env, kind, full_access):
    _git_repo(env)
    _write_from_a_tool(env, kind, "chart.png", *_TOOL_LEFTOVERS, disable_sandbox = full_access)
    assert _uncommitted(env) == ["chart.png"]
    _write_from_a_tool(env, kind, ".npm/_logs/y", ".cache/pip/y", disable_sandbox = full_access)
    assert _uncommitted(env) == ["chart.png"]


@pytest.mark.parametrize("kind", ["terminal", "python"])
def test_a_cache_folder_of_the_users_own_keeps_its_place_in_the_commit(env, kind):
    _git_repo(env)
    own = [".cache/data.json", "Library/Caches/data.json"]
    for name in own:
        (env.repo / name).parent.mkdir(parents = True)
        (env.repo / name).write_text("{}")
    _write_from_a_tool(env, kind, ".cache/pip/x", ".cache/built/x", "Library/Caches/pip/x")
    assert _uncommitted(env) == [".cache/built/x", *own]


@pytest.mark.parametrize(
    "folder",
    [
        ".unsloth-packages",
        ".npm",
        ".rustup",
        ".yarn/berry",
        ".bun/install",
        ".cache/huggingface",
        "npm-cache",
        "pip",
    ],
)
def test_new_files_in_a_folder_the_project_commits_are_listed(env, folder):
    _git_repo(env, f"{folder}/own.tgz")
    _write_from_a_tool(env, "python", f"{folder}/new.tgz", ".cache/pip/x")
    assert _uncommitted(env) == [f"{folder}/new.tgz"]


@pytest.mark.skipif(sys.platform == "win32", reason = "the Terminal command uses a POSIX shell")
def test_a_cache_folder_a_command_brings_in_is_listed(env):
    _git_repo(env)
    _git(env, "checkout", "-qb", "site")
    (env.repo / ".cache").mkdir()
    (env.repo / ".cache" / "routes.json").write_text("{}")
    _git(env, "add", "-f", ".cache")
    _git(env, "commit", "-qm", "routes")
    _git(env, "checkout", "-q", "-")
    env.tools.execute_tool("terminal", {"command": "git checkout -q site"}, session_id = "project-p1")
    _write_from_a_tool(env, "terminal", ".cache/more.json", ".cache/pip/x")
    assert _uncommitted(env) == [".cache/more.json"]


@pytest.mark.parametrize(
    "name", [".cache/routes.json", "npm-cache/action.yml", "pip/cache/keys.json"]
)
def test_a_new_file_the_user_asked_for_is_listed(env, name):
    _git_repo(env)
    _write_from_a_tool(env, "python", name)
    assert _uncommitted(env) == [name]


def test_a_full_disk_costs_the_ignore_file_not_the_answer(env, monkeypatch):
    _git_repo(env)
    attempted = []

    def full(fd, *args, **kwargs):
        attempted.append(fd)
        os.close(fd)
        raise OSError(errno.ENOSPC, "No space left on device")

    code = "import os; os.makedirs('.npm/_logs'); print('the answer')"
    real = env.tools._git_ignore_dir

    def on_a_full_disk(*args):
        with monkeypatch.context() as patch:
            patch.setattr(env.tools.os, "fdopen", full)
            real(*args)

    monkeypatch.setattr(env.tools, "_git_ignore_dir", on_a_full_disk)
    result = env.tools.execute_tool("python", {"code": code}, session_id = "project-p1")
    assert attempted
    assert "the answer" in result
    assert not env.tools._workdir_calls


def test_packages_an_older_version_left_in_the_users_folder_leave_the_commit(env):
    _git_repo(env)
    for name in (".unsloth-packages/lib/x.py", ".npm/_cacache/x", ".cache/pip/x"):
        (env.repo / name).parent.mkdir(parents = True)
        (env.repo / name).write_text("x")
    _write_from_a_tool(env, "python", "chart.png")
    assert _uncommitted(env) == ["chart.png"]


def test_nested_caches_are_opened_from_the_project_root(env, monkeypatch):
    _git_repo(env)
    history = env.tools.file_history
    opened = []
    open_parent = history._open_parent

    def record(root, rel, create_dirs):
        opened.append((root, rel, create_dirs))
        return open_parent(root, rel, create_dirs)

    monkeypatch.setattr(history, "_open_parent", record)
    _write_from_a_tool(env, "python", ".cache/pip/x")
    assert (str(env.repo.resolve()), ".cache/pip/.gitignore", False) in opened
    assert _uncommitted(env) == []


def test_a_cache_folder_linked_from_elsewhere_is_left_alone(env, tmp_path):
    _git_repo(env)
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "pip").mkdir(parents = True)
    try:
        (env.repo / ".cache").symlink_to(elsewhere, target_is_directory = True)
    except OSError:
        pytest.skip(reason = "creating directory symlinks is unavailable")
    _write_from_a_tool(env, "python", "chart.png")
    assert not (elsewhere / "pip" / ".gitignore").exists()


@pytest.mark.skipif(sys.platform == "win32", reason = "the Terminal command uses a POSIX shell")
@pytest.mark.parametrize("linked", [True, False])
def test_a_folder_put_in_the_place_of_the_linked_one_gets_no_ignore_files(env, linked):
    _git_repo(env)
    other = env.repo.with_name("other")
    (other / ".npm").mkdir(parents = True)
    (other / ".npm" / "notes.md").write_text("own")
    subprocess.run(["git", "-C", str(other), "init", "-q"], check = True)
    replace = f"ln -s {other} {env.repo}" if linked else f"mv {other} {env.repo}"
    env.tools.execute_tool(
        "terminal",
        {"command": f"mv {env.repo} {env.repo}-moved && {replace}"},
        session_id = "project-p1",
        disable_sandbox = True,
    )
    assert (env.repo / ".npm" / "notes.md").exists()
    assert not (env.repo / ".npm" / ".gitignore").exists()


@pytest.mark.skipif(sys.platform == "win32", reason = "the Terminal command uses a POSIX shell")
def test_a_call_moved_to_the_background_hides_its_caches_while_it_runs(env):
    from core.inference import tool_tasks

    _git_repo(env)
    result = env.tools.execute_tool(
        "terminal",
        {"command": "mkdir -p ~/.npm/_logs; echo x > ~/.npm/_logs/x; sleep 60"},
        timeout = 4,
        session_id = "project-p1",
        thread_id = "own-caches",
        background_tasks = True,
    )
    (task,) = tool_tasks.thread_tasks("own-caches")
    try:
        assert task.running(), result
        assert _uncommitted(env) == []
    finally:
        task.stop("user")
        assert task.done.wait(30)


def test_the_managed_folder_gets_no_ignore_files(env):
    _write_from_a_tool(env, "python", ".cache/pip/x")
    managed = Path(env.tools._get_project_workdir("project-p1"))
    assert (managed / ".cache" / "pip" / "x").exists()
    assert not list(managed.rglob(".gitignore"))


def test_a_folder_reached_through_a_new_ancestor_link_is_not_followed(env):
    # A parent of its own: Windows does not rename a folder that also holds Studio's open database.
    parent = env.repo.parent / "code"
    parent.mkdir()
    env.repo = env.repo.rename(parent / "repo")
    _use_repo(env)
    moved = parent.with_name(parent.name + "-moved")
    parent.rename(moved)
    try:
        parent.symlink_to(moved, target_is_directory = True)
    except OSError:
        moved.rename(parent)
        pytest.skip("symlinks unavailable")
    try:
        with pytest.raises(studio_db.ProjectWorkspaceUnavailableError):
            env.tools._get_project_workdir("project-p1")
    finally:
        parent.unlink()
        moved.rename(parent)


def test_attachment_copies_are_git_ignored_in_the_users_folder(env, monkeypatch):
    from core import chat_originals

    originals = env.repo.parent / "originals"
    originals.mkdir()
    (originals / ("a" * 64)).write_bytes(b"data")
    monkeypatch.setattr(chat_originals, "originals_dir", lambda: originals)
    _use_repo(env)
    env.tools.materialize_sandbox_attachments("project-p1", [("a" * 64, "notes.txt")])
    copies = env.repo / env.tools._ATTACHMENTS_DIR
    assert (copies / ".gitignore").read_text() == "*\n"
    # Idempotent, and never over a file of the user's.
    (copies / ".gitignore").write_text("mine\n")
    env.tools.materialize_sandbox_attachments("project-p1", [("a" * 64, "notes.txt")])
    assert (copies / ".gitignore").read_text() == "mine\n"


def _attach(
    env,
    chat,
    project = "p1",
    data = b"940 euros\n",
    name = "lease.txt",
):
    from core import chat_originals

    sha256, size = chat_originals.save([data])
    studio_db.upsert_chat_thread(
        {"id": chat, "title": chat, "modelType": "base", "projectId": project, "createdAt": 1}
    )
    original = {"sha256": sha256, "sizeBytes": size}
    attachment = {"id": f"{name}-{chat}", "type": "document", "name": name, "original": original}
    message = {"id": f"{chat}-{name}", "threadId": chat, "role": "user", "content": []}
    studio_db.upsert_chat_message({**message, "attachments": [attachment], "createdAt": 1})
    session = f"project-{project}" if project else chat
    env.tools.materialize_sandbox_attachments(session, [(sha256, name)])
    copy = Path(env.tools._get_workdir(session), env.tools.sandbox_attachment_path(sha256, name))
    assert copy.read_bytes() == data
    return copy


def _delete_file(chat, name = "lease.txt"):
    from core import library
    assert library.delete_item(f"attachment:{chat}-{name}:{name}-{chat}")


def _delete_chats(*ids, delete_files = True):
    from routes import chat_history
    asyncio.run(
        chat_history.delete_threads(
            chat_history.ChatDeleteRequest(ids = list(ids), delete_files = delete_files),
            SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace())),
            "u",
        )
    )


@pytest.mark.parametrize("project", [None, "p1"])
@pytest.mark.parametrize("page", ["library", "settings"])
def test_a_deleted_file_leaves_no_copy_for_the_tools(env, project, page):
    from routes import chat_history

    copy = _attach(env, "c1", project)
    beside = _attach(env, "c1", project, name = "other name.txt")
    if page == "library":
        _delete_file("c1")
    else:
        chat_history.delete_attachment("c1-lease.txt", "lease.txt-c1", "u")
    assert not copy.exists()
    assert beside.exists()
    _delete_file("c1", "other name.txt")
    assert not beside.parent.exists()


@pytest.mark.parametrize("delete_files", [True, False])
@pytest.mark.parametrize("own_folder", [True, False])
def test_a_deleted_project_chat_leaves_no_copy_of_its_files(env, own_folder, delete_files):
    if own_folder:
        _use_repo(env)
    copy = _attach(env, "c1")
    mine = Path(env.tools._get_workdir("project-p1"), "lease.txt")
    made = copy.with_name("lease_summary.txt")
    for path in (mine, made):
        path.write_bytes(copy.read_bytes())
    _delete_chats("c1", delete_files = delete_files)
    assert not copy.exists()
    assert mine.exists() and made.exists()


def test_a_copy_stays_while_another_chat_that_uses_the_folder_has_the_file(env):
    _use_repo(env)
    studio_db.upsert_chat_project(
        {"id": "p2", "name": "Same folder", "createdAt": 1, "updatedAt": 1},
        working_folder = (str(env.repo), _identity(env.repo)),
    )
    copy = _attach(env, "c1")
    _attach(env, "c2")
    assert _attach(env, "c3", "p2") == copy
    studio_db.fork_chat_thread("c1", None, "fork", 2, lambda: uuid.uuid4().hex)
    _delete_file("c1")
    _delete_chats("c1")
    assert copy.exists()
    _delete_chats("fork")
    assert copy.exists()
    _delete_file("c2")
    assert copy.exists()
    _delete_chats("c3")
    assert not copy.exists()


def test_an_edited_copy_outlives_its_file_and_chat(env):
    copy = _attach(env, "c1")
    copy.write_text("940 euros, paid\n")
    _delete_file("c1")
    _delete_chats("c1")
    assert copy.read_text() == "940 euros, paid\n"


@pytest.mark.parametrize("project", [None, "p1"])
def test_a_copy_goes_once_the_tool_running_beside_it_ends(env, project):
    copy = _attach(env, "c1", project)
    with env.tools._session_in_flight("project-p1" if project else "c1"):
        _delete_file("c1")
        time.sleep(0.7)
        assert copy.exists()
    deadline = time.monotonic() + 10
    while copy.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not copy.exists()


def test_a_file_sent_again_while_a_tool_runs_keeps_its_copy(env):
    copy = _attach(env, "c1")
    with env.tools._session_in_flight("project-p1"):
        _delete_file("c1")
        _attach(env, "c2")
    time.sleep(1)
    assert copy.exists()


def test_a_copy_left_in_the_folder_a_chat_moved_out_of_goes_too(env):
    copy = _attach(env, "c1")
    studio_db.update_chat_thread("c1", {"projectId": None})
    _use_repo(env)
    _delete_file("c1")
    assert not copy.exists()


def test_copies_in_a_folder_the_project_left_go_too(env, tmp_path):
    _use_repo(env)
    copy = _attach(env, "c1")
    edited = _attach(env, "c1", data = b"costs\n", name = "costs.txt")
    edited.write_text("costs, added up\n")
    other = tmp_path / "other"
    other.mkdir()
    studio_db.set_chat_project_working_folder("p1", str(other), _identity(other))
    _delete_file("c1")
    _delete_file("c1", "costs.txt")
    assert not copy.exists()
    assert edited.exists()


@pytest.mark.parametrize("delete_files", [True, False])
def test_a_deleted_project_leaves_no_copies_in_the_users_folder(env, delete_files):
    from routes import chat_history

    managed = _attach(env, "c1")
    _use_repo(env)
    copy = _attach(env, "c2", data = b"plan\n", name = "plan.txt")
    edited = _attach(env, "c2", data = b"costs\n", name = "costs.txt")
    edited.write_text("costs, added up\n")
    request = SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace()))
    asyncio.run(chat_history.delete_project("p1", request, delete_files, "u"))
    assert not copy.exists() and not managed.exists()
    assert edited.exists() and (env.repo / "main.py").exists()


def test_clearing_all_chats_leaves_no_copies_in_projects(env):
    from routes import chat_history

    copy = _attach(env, "c1")
    request = SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace()))
    asyncio.run(chat_history.clear_history(request, None, False, "u"))
    assert not copy.exists()


def test_a_copy_is_never_deleted_through_a_link(env, tmp_path):
    _use_repo(env)
    copy = _attach(env, "c1")
    outside = tmp_path / "outside"
    copies = env.repo / env.tools._ATTACHMENTS_DIR
    copies.rename(outside)
    try:
        copies.symlink_to(outside, target_is_directory = True)
    except OSError:
        pytest.skip("symlinks unavailable")
    _delete_file("c1")
    assert copy.exists()


def _save_messages(
    chat,
    *deleted,
    stored = (),
):
    from routes import chat_history

    kept = [m for m in studio_db.list_chat_messages(chat) if m["id"] not in deleted]
    payload = chat_history.ChatMessageSyncRequest(
        messages = kept,
        pruneMissing = bool(deleted),
        deletedMessageIds = list(deleted),
        storedMessageIds = list(stored),
    )
    chat_history.replace_thread_messages(chat, payload, True, "u")


def _reply(chat, question):
    message = {"id": f"{chat}-reply", "threadId": chat, "parentId": question, "role": "assistant"}
    content = [{"type": "text", "text": "940 euros"}]
    studio_db.upsert_chat_message({**message, "content": content, "createdAt": 5})
    return message["id"]


@pytest.mark.parametrize("place", ["chat", "project", "own folder", "account", "account project"])
def test_a_deleted_question_leaves_no_copy_of_its_file(env, place):
    from utils.account_context import AccountContext, run_as

    project = "p1" if place in ("project", "own folder", "account project") else None

    def check():
        if place == "account project":
            studio_db.upsert_chat_project(
                {"id": "p1", "name": "Bob's", "createdAt": 1, "updatedAt": 1}
            )
        copy = _attach(env, "c1", project)
        beside = _attach(env, "c1", project, data = b"plan\n", name = "plan.txt")
        mine = copy.parents[2] / "lease.txt"
        mine.write_bytes(copy.read_bytes())
        _save_messages("c1", "c1-lease.txt", _reply("c1", "c1-lease.txt"))
        assert not copy.exists()
        assert beside.exists() and mine.exists()

    if place == "own folder":
        _use_repo(env)
    if place.startswith("account"):
        run_as(AccountContext("b" * 32, "bob", "user"), check)
    else:
        check()


def test_a_copy_stays_until_the_last_question_with_the_file_is_deleted(env):
    copy = _attach(env, "c1")
    question = studio_db.list_chat_messages("c1")[0]
    studio_db.upsert_chat_message({**question, "id": "edited", "createdAt": 2})
    studio_db.fork_chat_thread("c1", question["id"], "fork", 3, lambda: "forked")
    _attach(env, "c2")
    for chat, message in [("c1", question["id"]), ("c1", "edited"), ("fork", "forked")]:
        _save_messages(chat, message)
        assert copy.exists()
    _save_messages("c2", "c2-lease.txt")
    assert not copy.exists()


def test_a_save_that_deletes_no_question_keeps_every_copy(env):
    copy = _attach(env, "c1")
    studio_db.upsert_chat_project({"id": "p2", "name": "Old", "createdAt": 1, "updatedAt": 1})
    left_behind = _attach(env, "c2", "p2")
    studio_db.update_chat_thread("c2", {"projectId": None})
    reply = _reply("c1", "c1-lease.txt")
    _save_messages("c1")
    with pytest.raises(HTTPException) as refused:
        _save_messages("c1", "c1-lease.txt", stored = ["gone"])
    assert refused.value.status_code == 409
    _save_messages("c1", reply)
    _save_messages("c1", reply)
    assert copy.exists() and left_behind.exists()


def test_an_edited_copy_outlives_its_question(env):
    copy = _attach(env, "c1")
    copy.write_text("940 euros, paid\n")
    _save_messages("c1", "c1-lease.txt")
    assert copy.read_text() == "940 euros, paid\n"


def test_windows_cmd_isolated_keeps_cmd_in_auto_for_the_users_folder(env, monkeypatch):
    from core.inference import os_sandbox

    seen = []

    def stop(plan, **kw):
        seen.append((plan.argv[0], plan.requested_mode, kw.get("user_folder")))
        raise os_sandbox.SandboxUnavailableError("stop here")

    monkeypatch.setattr(env.tools, "_terminal_profile", lambda keep_host = False: "cmd_isolated")
    monkeypatch.setattr(env.tools, "_windows_system_cmd", lambda: "cmd.exe", raising = False)
    monkeypatch.setattr(env.tools, "_prepare_tool_launch", stop)
    env.tools.execute_tool("terminal", {"command": "dir"}, session_id = "project-p1")
    _use_repo(env)
    env.tools.execute_tool("terminal", {"command": "dir"}, session_id = "project-p1")
    # Managed: isolated cmd forces Required. Chosen folder: the same cmd.exe in Auto, run with software safeguards.
    assert seen == [("cmd.exe", "required", False), ("cmd.exe", "auto", True)]


def test_cmd_isolated_stays_required_when_the_call_resolves_to_the_managed_folder(env, monkeypatch):
    from core.inference import os_sandbox

    seen = []

    def stop(plan, **kw):
        seen.append((plan.requested_mode, kw.get("user_folder")))
        raise os_sandbox.SandboxUnavailableError("stop here")

    _use_repo(env)
    managed = os.path.realpath(env.project["sandboxPath"])
    # The folder was cleared or went away by the time this call resolved its workdir.
    monkeypatch.setattr(env.tools, "_get_workdir", lambda _sid: managed)
    monkeypatch.setattr(env.tools, "_terminal_profile", lambda keep_host = False: "cmd_isolated")
    monkeypatch.setattr(env.tools, "_windows_system_cmd", lambda: "cmd.exe", raising = False)
    monkeypatch.setattr(env.tools, "_prepare_tool_launch", stop)
    env.tools.execute_tool("terminal", {"command": "dir"}, session_id = "project-p1")
    assert seen == [("required", False)]


def test_a_linked_attachment_directory_is_never_written_through(env, monkeypatch, tmp_path):
    from core import chat_originals

    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (env.repo / env.tools._ATTACHMENTS_DIR).symlink_to(outside, target_is_directory = True)
    except OSError:
        pytest.skip("symlinks unavailable")
    originals = env.repo.parent / "originals"
    originals.mkdir()
    (originals / ("a" * 64)).write_bytes(b"data")
    monkeypatch.setattr(chat_originals, "originals_dir", lambda: originals)
    _use_repo(env)
    env.tools.materialize_sandbox_attachments("project-p1", [("a" * 64, "notes.txt")])
    assert list(outside.iterdir()) == []


def test_project_delete_never_touches_the_users_folder(env):
    _use_repo(env)
    project = studio_db.get_chat_project("p1")
    studio_db.delete_project_workspace(project)
    assert not os.path.exists(project["rootPath"])
    assert (env.repo / "main.py").read_text() == "print('hi')\n"


def test_other_accounts_never_get_a_host_folder(env, monkeypatch):
    _use_repo(env)
    monkeypatch.setattr(env.tools, "is_owner_context", lambda: False)
    assert env.tools._get_project_workdir("project-p1") is None


def test_agents_md_is_read_from_the_users_folder(env, monkeypatch):
    from core import agents_md

    monkeypatch.setattr(agents_md, "agents_md_enabled", lambda: True)
    (env.repo / "AGENTS.md").write_text("Use tabs.\n")
    assert "Use tabs." not in agents_md.agents_md_text(studio_db.get_chat_project("p1"))
    _use_repo(env)
    assert "Use tabs." in agents_md.agents_md_text(studio_db.get_chat_project("p1"))


def test_the_prompt_names_the_users_folder_exactly_when_the_tools_run_there(env, monkeypatch):
    runs_there = env.tools.session_runs_in_user_folder
    assert not runs_there("project-p1")
    assert not runs_there("thread-1")
    assert not runs_there(None)

    _use_repo(env)
    assert runs_there("project-p1")
    assert env.tools._get_workdir("project-p1") == os.path.realpath(env.repo)

    with monkeypatch.context() as patch:
        patch.setattr(env.tools, "is_owner_context", lambda: False)
        assert not runs_there("project-p1")

    env.repo.rename(env.repo.with_name("repo-moved"))
    env.repo.mkdir()
    assert not runs_there("project-p1")


def test_the_route_reads_the_folder_from_the_requests_session(env):
    from models.inference import ChatCompletionRequest, ChatCountTokensRequest
    from routes.inference import _tools_run_in_user_folder

    _use_repo(env)
    base = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "What files are in my project?"}],
    }
    code = [t for t in env.tools.ALL_TOOLS if t["function"]["name"] == "terminal"]
    web = [t for t in env.tools.ALL_TOOLS if t["function"]["name"] == "web_search"]
    for request_type in (ChatCompletionRequest, ChatCountTokensRequest):
        project = request_type(**base, session_id = "project-p1")
        assert asyncio.run(_tools_run_in_user_folder(project, code))
        assert not asyncio.run(_tools_run_in_user_folder(request_type(**base), code))
        # Nothing can look in the folder, so the project row is not read at all.
        assert not asyncio.run(_tools_run_in_user_folder(project, web))


@pytest.mark.parametrize(
    "module, route, gallery, owned",
    [
        ("inference", "add_gallery_image_to_project", "image_gallery", "owned_image_path"),
        ("inference", "add_gallery_audio_to_project", "audio_gallery", "owned_audio_path"),
        ("video", "add_gallery_video_to_project", "video_gallery", "owned_video_path"),
    ],
)
def test_add_to_project_says_the_chosen_folder_is_gone(
    env, tmp_path, monkeypatch, module, route, gallery, owned
):
    import asyncio
    import importlib

    from models.inference import GalleryProjectRequest

    routes = importlib.import_module(f"routes.{module}")
    source = tmp_path / "made.bin"
    source.write_bytes(b"x")
    monkeypatch.setattr(
        importlib.import_module(f"core.inference.{gallery}"), owned, lambda _id: source
    )
    _use_repo(env)
    env.repo.rename(env.repo.with_name("repo-moved"))
    body = GalleryProjectRequest(project_id = "p1")
    with pytest.raises(HTTPException) as caught:
        asyncio.run(getattr(routes, route)("made", body, "u"))
    assert caught.value.status_code == 503 and "choose the folder again" in caught.value.detail


def test_add_to_project_lands_where_the_tools_run(env, tmp_path):
    from core.inference import gallery_projects

    image = tmp_path / "gen-1.png"
    image.write_bytes(b"png")
    _use_repo(env)
    added = gallery_projects.copy_into_project(image, "p1", "images")
    assert added["path"] == os.path.join(os.path.realpath(env.repo), "images", "gen-1.png")
    (env.repo / "images" / "gen-2.png").write_bytes(b"mine")
    other = tmp_path / "gen-2.png"
    other.write_bytes(b"generated")
    assert gallery_projects.copy_into_project(other, "p1", "images")["already"] is True
    assert (env.repo / "images" / "gen-2.png").read_bytes() == b"mine"


@pytest.fixture
def folders(env, monkeypatch):
    from core import chat_originals
    from routes import chat_history, inference
    from utils import native_path_leases

    originals = env.repo.parent / "originals"
    originals.mkdir()
    monkeypatch.setattr(chat_originals, "originals_dir", lambda: originals)
    sha = hashlib.sha256(b"rent,900").hexdigest()
    (originals / sha).write_bytes(b"rent,900")
    copy = env.tools.sandbox_attachment_path(sha, "sheet.csv")

    def choose(path, project_id = "p1"):
        if path is None:
            return chat_history.clear_project_working_folder(project_id, "u").folder
        monkeypatch.setattr(
            native_path_leases, "verify_native_path_lease", lambda lease, **_: _grant(path)
        )
        body = chat_history.ChatProjectWorkingFolder(nativePathLease = "lease")
        return chat_history.set_project_working_folder(project_id, body, "u").folder

    def make(name):
        folder = env.repo.parent / name
        folder.mkdir(exist_ok = True)
        (folder / "budget.md").write_text(name)
        return folder

    def read(session, name = "budget.md"):
        try:
            return Path(inference._sandbox_regular_file(session, name)[1]).read_text()
        except HTTPException as exc:
            return exc.status_code

    def attach(project_id = "p1"):
        thread = {"id": f"t-{project_id}", "projectId": project_id, "modelType": "base"}
        studio_db.upsert_chat_thread({**thread, "createdAt": 1})
        sheet = {"id": "a", "name": "sheet.csv", "original": {"sha256": sha, "sizeBytes": 8}}
        message = {"id": f"m-{project_id}", "threadId": thread["id"], "role": "user", "content": []}
        studio_db.upsert_chat_message({**message, "attachments": [sheet], "createdAt": 1})

    def sheet(project_id = "p1"):
        session = f"project-{project_id}"
        env.tools.materialize_sandbox_attachments(session, [(sha, "sheet.csv")])
        return Path(env.tools._get_workdir(session)) / copy

    attach()
    return SimpleNamespace(choose = choose, make = make, read = read, attach = attach, sheet = sheet)


def _ran_in(result):
    return result.partition("\n__FOLDER__:")[2].partition("\n")[0]


def test_a_result_names_the_folder_its_call_ran_in(env, folders):
    from core.inference.tool_loop_controller import strip_result_for_model

    def run(tool = "python", **arguments):
        arguments = arguments or {"code": "open('made.txt', 'w').write('x'); print('ok')"}
        return env.tools.execute_tool(tool, arguments, session_id = "project-p1")

    managed = Path(env.tools._get_workdir("project-p1"))
    assert "__FOLDER__" not in run()
    folders.choose(env.repo)
    made = run()
    assert _ran_in(made) == "1"
    assert strip_result_for_model(made, "python").strip() == "ok"
    assert _ran_in(run("terminal", command = "exit 3")) == "1"
    edit = {"old_string": "print('hi')", "new_string": "print('bye')"}
    edited = run("edit_file", path = "main.py", edits = [edit])
    assert (_ran_in(edited), edited.startswith("Edited ")) == ("1", True)
    assert strip_result_for_model(edited, "edit_file") == edited.partition("\n__FOLDER__:")[0]
    created = run("edit_file", path = "new.py", edits = [{"old_string": "", "new_string": "1"}])
    assert (_ran_in(created), "__FILES__" in created) == ("1", True)
    faked = run(code = "print('a\\n__FOLDER__:7')")
    assert _ran_in(faked) == "1"
    folders.choose(None)
    assert _ran_in(run()) == "0"
    assert (managed / "made.txt").exists() and (env.repo / "made.txt").exists()


def test_a_picture_names_the_folder_it_was_made_in(env, folders, monkeypatch):
    from core.inference import generate_image_tool
    from core.inference.tool_loop_controller import strip_result_for_model

    envelope = '\n__FILES__:[{"name": "a.png", "size": 1}]\n__IMAGES__:["a.png"]'
    monkeypatch.setattr(
        generate_image_tool, "run_generate_image", lambda *_, **__: "Made" + envelope
    )
    folders.choose(env.repo)
    made = env.tools.execute_tool("generate_image", {"prompt": "a"}, session_id = "project-p1")
    assert made == "Made\n__FOLDER__:1" + envelope
    assert strip_result_for_model(made, "generate_image") == "Made"


def test_a_reply_keeps_the_files_of_the_folder_it_ran_in(env, folders):
    managed = Path(env.tools._get_workdir("project-p1"))
    (managed / "budget.md").write_text("managed")
    assert folders.read("project-p1@0") == "managed"
    a, b = folders.make("a"), folders.make("b")
    assert [folders.choose(folder) for folder in (a, b, a, b)] == [1, 2, 1, 2]

    def seen():
        return [folders.read(f"project-p1{at}") for at in ("", "@0", "@1", "@2", "@managed")]

    assert seen() == ["b", "managed", "a", "b", "managed"]
    assert folders.choose(None) == 0
    assert seen() == ["managed", "managed", "a", "b", "managed"]


def test_a_link_without_its_folder_or_file_opens_as_it_did_before(env, folders, monkeypatch):
    from routes import inference

    monkeypatch.setattr(inference, "_authenticate_header_or_query", AsyncMock())
    a, b = folders.make("a"), folders.make("b")
    folders.choose(a)
    folders.choose(b)
    unknown = [folders.read(f"project-p1@{at}") for at in ("7", "9" * 5000, "\u0661")]
    assert unknown == ["b", 404, 404]
    (a / "budget.md").rename(a / "other.md")
    assert folders.read("project-p1@1") == "b"
    listed = [
        asyncio.run(inference.list_sandbox_files("project-p1@1", None, file = name))["path"]
        for name in ("budget.md", "other.md")
    ]
    assert listed == [str(b), str(a)]
    renamed = a.rename(a.with_name("renamed"))
    assert folders.read("project-p1@1", "other.md") == 404
    folders.choose(renamed)
    assert folders.read("project-p1@1", "other.md") == "a"
    folders.choose(b)
    (b / "budget.md").unlink()
    assert folders.read("project-p1@managed") == 404


def test_a_folder_restored_at_its_path_opens_older_and_newer_files(env, folders):
    a = folders.make("a")
    folders.choose(a)
    shutil.copytree(a, a.with_name("backup"))
    a.rename(a.with_name("a-old"))
    a.with_name("backup").rename(a)
    folders.choose(a)
    command = {"command": "echo new > new.md"}
    ran = env.tools.execute_tool("terminal", command, session_id = "project-p1")
    assert folders.read("project-p1@1") == "a"
    assert folders.read(f"project-p1@{_ran_in(ran)}", "new.md") == "new\n"
    folders.choose(folders.make("b"))
    assert folders.read(f"project-p1@{_ran_in(ran)}", "new.md") == "new\n"


def _older_studio_chooses(folder, *also):
    conn = studio_db.get_connection()
    identity = ":".join(map(str, _identity(folder))) if folder else None
    conn.execute(
        "UPDATE chat_projects SET working_folder = ?, working_folder_identity = ?, "
        f"working_folder_stable_identity = NULL {' '.join(also)} WHERE id = 'p1'",
        (str(folder) if folder else None, identity),
    )
    conn.commit()
    conn.close()


@pytest.mark.parametrize("before", ["never a folder", "renamed", "in a folder"])
def test_replies_from_before_the_update(env, folders, before):
    managed = Path(env.tools._get_workdir("project-p1"))
    (managed / "budget.md").write_text("managed")
    a, b = folders.make("a"), folders.make("b")
    edited = ", updated_at = 2" if before == "renamed" else ""
    chosen = a if before == "in a folder" else None
    _older_studio_chooses(chosen, ", working_folders = NULL", edited)
    certain = before == "never a folder"
    first = folders.choose(b)
    assert folders.read("project-p1@0") == ("managed" if certain else "b")
    assert first == (1 if certain else 2)
    folders.choose(a)
    assert folders.read("project-p1@0") == ("managed" if certain else "a")
    assert folders.read(f"project-p1@{first}") == "b"


def test_new_replies_name_the_folder_chosen_before_the_update(env, folders):
    from routes import chat_history

    def updated(folder, *also):
        _older_studio_chooses(folder, *also)
        studio_db.reset_schema_state_for_tests()
        ran = env.tools.execute_tool("terminal", {"command": "ls"}, session_id = "project-p1")
        project = chat_history._project_out(studio_db.get_chat_project("p1"))
        assert project.folder == project.unmarkedFolder == int(_ran_in(ran))
        assert folders.read("project-p1@0") == folders.read("project-p1")
        return f"project-p1@{_ran_in(ran)}"

    a, b, c = (folders.make(name) for name in "abc")
    in_a = updated(a, ", working_folders = NULL")
    folders.choose(b)
    in_c = updated(c)
    folders.choose(b)
    assert (folders.read(in_a), folders.read(in_c)) == ("a", "c")


@pytest.mark.parametrize("delete_files", [False, True])
def test_kept_files_of_a_deleted_project_still_open(env, folders, delete_files):
    from routes import chat_history

    a = folders.make("a")
    project = {"id": "p2", "name": "Two", "createdAt": 1, "updatedAt": 1}
    studio_db.upsert_chat_project(project, working_folder = (str(a), _identity(a)))
    assert folders.choose(None, "p2") == 1
    folders.attach("p2")
    (Path(env.tools._get_workdir("project-p2")) / "report.md").write_text("report")
    result = {"text": "", "images": [], "sessionId": "project-p2", "folder": 1}
    content = [{"type": "tool-call", "toolName": "python", "result": result}]
    message = {"id": "r", "threadId": "t-p2", "role": "assistant", "content": content}
    studio_db.upsert_chat_message({**message, "createdAt": 2})
    studio_db.update_chat_thread("t-p2", {"projectId": None})
    request = SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace()))
    asyncio.run(chat_history.delete_project("p2", request, delete_files, "u"))
    assert folders.read("project-p2@1", "report.md") == "report"


def test_two_changes_at_once_both_count(env, folders):
    for turn in range(20):
        project = f"r{turn}"
        studio_db.upsert_chat_project({"id": project, "name": "R", "createdAt": 1, "updatedAt": 1})
        both = [folders.make(f"{name}{turn}") for name in "xy"]
        gate = threading.Barrier(2)

        def choose(
            folder,
            project = project,
            gate = gate,
        ):
            gate.wait()
            studio_db.set_chat_project_working_folder(project, str(folder), _identity(folder))

        threads = [threading.Thread(target = choose, args = (folder,)) for folder in both]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        saved = studio_db.get_chat_project(project)["folders"]
        assert {known["workingFolder"] for known in saved} == {None, *map(str, both)}


def test_a_project_id_may_look_like_a_folder_of_another(env, folders):
    for project in ("notes", "notes@0", "other@0"):
        studio_db.upsert_chat_project(
            {"id": project, "name": project, "createdAt": 1, "updatedAt": 1}
        )
        Path(env.tools._get_workdir(f"project-{project}"), "budget.md").write_text(project)
        assert folders.read(f"project-{project}@0") == project
    assert folders.read("project-other@0") == "other@0"


def test_a_folder_an_older_studio_chose_in_between(env, folders):
    a, b, c = (folders.make(name) for name in "abc")
    folders.choose(a)
    for folder in (b, c):
        _older_studio_chooses(folder)
        ran = env.tools.execute_tool("terminal", {"command": "ls"}, session_id = "project-p1")
        assert _ran_in(ran) == ""
        assert (folders.read("project-p1@0"), folders.read("project-p1@1")) == (folder.name, "a")
    assert [folders.choose(folder) for folder in (b, c, a)] == [3, 2, 1]


def test_an_api_key_or_another_account_gets_no_earlier_folder(env, folders, monkeypatch):
    from auth import policy

    (Path(env.tools._get_workdir("project-p1")) / "budget.md").write_text("managed")
    folders.choose(folders.make("a"))
    folders.choose(None)
    with monkeypatch.context() as key:
        key.setattr(policy, "api_full_access_refused", lambda: True)
        assert folders.read("project-p1@1") == "managed"
    assert folders.read("project-p1@1") == "a"
    monkeypatch.setattr(env.tools, "is_owner_context", lambda: False)
    assert folders.read("project-p1@1") == 404


def test_an_edited_attachment_comes_along_when_the_folder_is_changed(env, folders):
    a, b = folders.make("a"), folders.make("b")
    folders.sheet().write_text("rent,950")
    folders.sheet().with_name("unpacked.txt").write_text("n")
    folders.choose(a)
    assert folders.sheet().read_text() == "rent,950"
    assert not folders.sheet().with_name("unpacked.txt").exists()
    assert (a / ".unsloth_attachments" / ".gitignore").read_text().strip() == "*"
    folders.choose(b)
    assert folders.sheet().read_text() == "rent,950"


def test_a_copy_that_is_already_there_is_never_touched(env, folders):
    a, b = folders.make("a"), folders.make("b")
    folders.choose(a)
    folders.sheet().write_text("monday")
    unplugged = a.rename(a.with_name("unplugged"))
    folders.choose(b)
    assert folders.sheet().read_text() == "rent,900"
    folders.sheet().write_text("tuesday")
    unplugged.rename(a)
    folders.choose(a)
    assert folders.sheet().read_text() == "monday"
    folders.choose(b)
    assert folders.sheet().read_text() == "tuesday"

    studio_db.upsert_chat_project({"id": "p2", "name": "Two", "createdAt": 1, "updatedAt": 1})
    folders.attach("p2")
    shared = folders.make("shared")
    folders.choose(shared, "p2")
    untouched = folders.sheet("p2")
    folders.choose(shared)
    assert untouched.read_text() == "rent,900"


def test_an_attachment_a_tool_is_still_writing_is_left_out(env, folders):
    a, b = folders.make("a"), folders.make("b")
    folders.choose(a)
    path = folders.sheet()
    code = (
        "import pathlib, time\n"
        f"f = open({str(path.relative_to(a))!r}, 'w')\n"
        "f.write('row 1\\n'); f.flush(); pathlib.Path('started').touch()\n"
        "while not pathlib.Path('go').exists(): time.sleep(0.02)\n"
        "f.write('row 2\\n'); f.close()\n"
    )
    call = threading.Thread(
        target = env.tools.execute_tool,
        args = ("python", {"code": code}),
        kwargs = {"session_id": "project-p1"},
    )
    call.start()
    while not (a / "started").exists():
        time.sleep(0.02)
    folders.choose(b)
    assert folders.sheet().read_text() == "rent,900"
    (a / "go").touch()
    call.join()
    assert path.read_text() == "row 1\nrow 2\n"


def test_an_attachment_another_program_is_saving_is_left_out(env, folders, monkeypatch):
    a = folders.make("a")
    path = folders.sheet()
    path.write_text("half")
    with monkeypatch.context() as saving:
        saving.setattr(time, "sleep", lambda _seconds: path.write_text("half and half"))
        folders.choose(a)
    assert folders.sheet().read_text() == "rent,900"


def test_a_change_of_folder_never_fails_over_an_attachment(env, folders, monkeypatch):
    from core.inference import moved_chats

    folders.sheet().write_text("rent,950")
    with monkeypatch.context() as denied:
        denied.setattr(moved_chats, "_copy_in", lambda *_: 1 / 0)
        assert folders.choose(folders.make("a")) == 1
    assert folders.sheet().read_text() == "rent,900"
    monkeypatch.setattr(moved_chats, "MAX_BYTES", 3)
    folders.sheet().write_text("rent,950")
    folders.choose(folders.make("b"))
    assert folders.sheet().read_text() == "rent,900"


def test_the_library_keeps_the_managed_files_and_never_lists_the_users_folder(env, folders):
    from core import library

    managed = Path(env.tools._get_workdir("project-p1"))
    (managed / "budget.md").write_text("mine")
    (env.repo / "budget.md").write_text("theirs")
    folders.choose(env.repo)
    (item,) = library._sandbox_items()
    assert (item["name"], item["projectId"]) == ("budget.md", "p1")
    session, _, name = item["fileUrl"].removeprefix("/api/inference/sandbox/").partition("/")
    assert folders.read(unquote(session), name) == "mine"
    ref = item["id"].partition(":")[2]
    assert library._delete_sandbox_file(ref)
    assert not (managed / "budget.md").exists()
    assert not library._delete_sandbox_file(ref)
    assert (env.repo / "budget.md").read_text() == "theirs"
    assert library._sandbox_items() == []


def _grant(path):
    return SimpleNamespace(canonical_path = path)


def test_route_sets_and_clears_the_folder(env, monkeypatch):
    from routes import chat_history
    from utils import native_path_leases

    monkeypatch.setattr(
        native_path_leases, "verify_native_path_lease", lambda lease, **_: _grant(env.repo)
    )
    body = chat_history.ChatProjectWorkingFolder(nativePathLease = "lease")
    saved = chat_history.set_project_working_folder("p1", body, current_subject = "u")
    assert saved.workingFolder == os.path.realpath(env.repo)
    cleared = chat_history.clear_project_working_folder("p1", current_subject = "u")
    assert cleared.workingFolder is None
    assert (env.repo / "main.py").exists()


def test_route_refuses_studios_own_folders_and_other_accounts(env, monkeypatch, tmp_path):
    from routes import chat_history
    from utils import native_path_leases
    from utils.paths.storage_roots import project_workspaces_root, shared_project_workspaces_root

    body = chat_history.ChatProjectWorkingFolder(nativePathLease = "lease")
    monkeypatch.delenv("UNSLOTH_STUDIO_PROJECTS_HOME")
    monkeypatch.setenv(
        "UNSLOTH_STUDIO_DOCUMENTS_HOME", str(tmp_path.parent / f"{tmp_path.name}-docs")
    )
    other_account = shared_project_workspaces_root() / "Accounts" / ("b" * 32) / "Projects" / "x"
    other_account.mkdir(parents = True)
    project_workspaces_root().mkdir(parents = True, exist_ok = True)
    for reserved in (project_workspaces_root(), other_account, tmp_path):
        monkeypatch.setattr(
            native_path_leases,
            "verify_native_path_lease",
            lambda lease, _p = reserved, **_: _grant(_p),
        )
        with pytest.raises(HTTPException) as exc:
            chat_history.set_project_working_folder("p1", body, current_subject = "u")
        assert exc.value.status_code == 400
    assert studio_db.get_chat_project("p1")["workingFolder"] is None

    monkeypatch.setattr(chat_history, "is_owner_context", lambda: False)
    with pytest.raises(HTTPException) as exc:
        chat_history.set_project_working_folder("p1", body, current_subject = "u")
    assert exc.value.status_code == 403


@pytest.fixture
def saved_project_home(env, monkeypatch):
    from utils import project_workspace_settings

    monkeypatch.delenv("UNSLOTH_STUDIO_PROJECTS_HOME")
    monkeypatch.setenv("UNSLOTH_STUDIO_DOCUMENTS_HOME", str(env.repo.parent / "Documents"))
    home = env.repo / "Code"
    home.mkdir()
    project_workspace_settings.set_projects_home(str(home))
    return home


@pytest.mark.parametrize("reset", [False, True], ids = ["current", "previous"])
def test_working_folder_can_use_unrelated_sibling_in_saved_project_home(
    env, saved_project_home, monkeypatch, reset
):
    from routes import chat_history
    from utils import native_path_leases, project_workspace_settings

    managed = studio_db.upsert_chat_project(
        {"id": "managed", "name": "Managed", "createdAt": 1, "updatedAt": 1}
    )
    candidate = saved_project_home / "repo"
    candidate.mkdir()
    (candidate / "main.py").write_text("print('unrelated repo')\n")
    if reset:
        project_workspace_settings.set_projects_home(None)
    monkeypatch.setattr(
        native_path_leases, "verify_native_path_lease", lambda lease, **_: _grant(candidate)
    )
    body = chat_history.ChatProjectWorkingFolder(nativePathLease = "lease")

    chat_history.set_project_working_folder("p1", body, current_subject = "u")

    assert studio_db.get_chat_project("p1")["workingFolder"] == str(candidate)
    assert Path(managed["rootPath"]).is_dir()
    assert (candidate / "main.py").read_text() == "print('unrelated repo')\n"


@pytest.mark.parametrize("reset", [False, True], ids = ["current", "previous"])
@pytest.mark.parametrize("relation", ["same", "parent"])
def test_working_folder_cannot_contain_a_saved_project_home(
    env, saved_project_home, monkeypatch, reset, relation
):
    from routes import chat_history
    from utils import native_path_leases, project_workspace_settings

    if reset:
        project_workspace_settings.set_projects_home(None)
    candidate = saved_project_home if relation == "same" else saved_project_home.parent
    monkeypatch.setattr(
        native_path_leases, "verify_native_path_lease", lambda lease, **_: _grant(candidate)
    )
    body = chat_history.ChatProjectWorkingFolder(nativePathLease = "lease")
    with pytest.raises(HTTPException) as exc:
        chat_history.set_project_working_folder("p1", body, current_subject = "u")
    assert exc.value.status_code == 400
    assert "Unsloth's own folders" in exc.value.detail
    assert studio_db.get_chat_project("p1")["workingFolder"] is None


@pytest.mark.parametrize("state", ["live", "archived", "pending-delete", "kept"])
@pytest.mark.parametrize("relative", [".", "sandbox", "sandbox/nested"])
def test_working_folder_cannot_overlap_workspace_in_previous_project_home(
    env, saved_project_home, monkeypatch, state, relative
):
    from routes import chat_history
    from utils import native_path_leases, project_workspace_settings

    managed = studio_db.upsert_chat_project(
        {"id": "managed", "name": "Managed", "createdAt": 1, "updatedAt": 1}
    )
    root = Path(managed["rootPath"])
    candidate = root / relative
    candidate.mkdir(parents = True, exist_ok = True)
    if state == "archived":
        studio_db.update_chat_project("managed", {"archived": True})
    elif state in ("pending-delete", "kept"):
        studio_db.delete_chat_project("managed")
        env.tools.record_orphaned_project(
            "managed", str(root / "sandbox"), state == "pending-delete", str(root)
        )
    project_workspace_settings.set_projects_home(None)
    monkeypatch.setattr(
        native_path_leases, "verify_native_path_lease", lambda lease, **_: _grant(candidate)
    )
    body = chat_history.ChatProjectWorkingFolder(nativePathLease = "lease")

    with pytest.raises(HTTPException) as exc:
        chat_history.set_project_working_folder("p1", body, current_subject = "u")

    assert exc.value.status_code == 400
    assert "Unsloth's own folders" in exc.value.detail
    assert studio_db.get_chat_project("p1")["workingFolder"] is None


@pytest.mark.parametrize("pending_delete", [False, True], ids = ["kept", "pending-delete"])
@pytest.mark.parametrize("relative", [".", "sandbox"])
def test_linking_an_unrelated_folder_preserves_offline_orphan_protection(
    env, saved_project_home, monkeypatch, pending_delete, relative
):
    from routes import chat_history
    from utils import native_path_leases, project_workspace_settings

    managed = studio_db.upsert_chat_project(
        {"id": "managed", "name": "Managed", "createdAt": 1, "updatedAt": 1}
    )
    root = Path(managed["rootPath"])
    studio_db.delete_chat_project("managed")
    env.tools.record_orphaned_project("managed", str(root / "sandbox"), pending_delete, str(root))
    project_workspace_settings.set_projects_home(None)
    unrelated = env.repo / "unrelated"
    unrelated.mkdir()
    monkeypatch.setattr(
        native_path_leases, "verify_native_path_lease", lambda lease, **_: _grant(unrelated)
    )
    body = chat_history.ChatProjectWorkingFolder(nativePathLease = "lease")
    disconnected = saved_project_home.with_name("disconnected")
    saved_project_home.rename(disconnected)
    try:
        assert env.tools.list_orphaned_projects() == []
        env.tools.collect_orphaned_project_workspaces()
        chat_history.set_project_working_folder("p1", body, current_subject = "u")
    finally:
        disconnected.rename(saved_project_home)
    monkeypatch.setattr(
        native_path_leases, "verify_native_path_lease", lambda lease, **_: _grant(root / relative)
    )

    with pytest.raises(HTTPException) as exc:
        chat_history.set_project_working_folder("p1", body, current_subject = "u")

    assert exc.value.status_code == 400
    assert "Unsloth's own folders" in exc.value.detail
    assert studio_db.get_chat_project("p1")["workingFolder"] == str(unrelated)


def test_route_refuses_the_shared_temp_root(env, monkeypatch):
    from routes import chat_history
    from utils import native_path_leases
    from utils.paths import storage_roots

    monkeypatch.setattr(
        native_path_leases,
        "verify_native_path_lease",
        lambda lease, **_: _grant(env.repo),
    )
    monkeypatch.setattr(storage_roots, "shared_tmp_root", lambda: env.repo / "unsloth-studio")
    body = chat_history.ChatProjectWorkingFolder(nativePathLease = "lease")
    with pytest.raises(HTTPException) as exc:
        chat_history.set_project_working_folder("p1", body, current_subject = "u")
    assert exc.value.status_code == 400


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason = "needs a POSIX read-only directory, which root can still write",
)
def test_route_refuses_a_read_only_folder(env, monkeypatch):
    from routes import chat_history
    from utils import native_path_leases

    monkeypatch.setattr(
        native_path_leases,
        "verify_native_path_lease",
        lambda lease, **_: _grant(env.repo),
    )
    os.chmod(env.repo, 0o555)
    try:
        body = chat_history.ChatProjectWorkingFolder(nativePathLease = "lease")
        with pytest.raises(HTTPException) as exc:
            chat_history.set_project_working_folder("p1", body, current_subject = "u")
        assert exc.value.status_code == 400
        assert "not writable" in exc.value.detail
    finally:
        os.chmod(env.repo, 0o755)


def test_route_refuses_a_bad_grant(env, monkeypatch):
    from routes import chat_history
    from utils import native_path_leases

    def refuse(lease, **_):
        raise native_path_leases.NativePathLeaseError("Native path grant was already used.")

    monkeypatch.setattr(native_path_leases, "verify_native_path_lease", refuse)
    body = chat_history.ChatProjectWorkingFolder(nativePathLease = "lease")
    with pytest.raises(HTTPException) as exc:
        chat_history.set_project_working_folder("p1", body, current_subject = "u")
    assert exc.value.status_code == 400


class _PlannerCalled(Exception):
    pass


@pytest.mark.parametrize("sandboxed", [True, False], ids = ["keeps-sandbox", "host-folder"])
def test_approved_host_path_call_in_a_sandboxed_project_stays_jailed(
    env, repo_parent, monkeypatch, sandboxed
):
    from core.inference import os_sandbox

    _use_repo(env)
    outside = repo_parent / "outside.txt"
    outside.write_text("host-secret")
    code = f"print(open({str(outside)!r}).read())"
    seen = []

    def planner(plan):
        seen.append(plan)
        raise _PlannerCalled()

    monkeypatch.setattr(os_sandbox, "prepare_tool_launch", planner)
    plan = os_sandbox.ToolLaunchPlan(
        argv = (sys.executable, "-c", code),
        workdir = str(env.repo),
        env = {},
        requested_mode = "auto",
        execution_kind = "python",
    )
    launch = lambda: env.tools._prepare_tool_launch(
        plan,
        host_access_approved = True,
        user_folder = True,
        host_paths = ("python", code),
        folder_sandboxed = sandboxed,
    )
    if not sandboxed:
        # A folder the owner did not ask to sandbox keeps running approved calls on the host.
        prepared = launch()
        assert prepared.execution_record.os_isolation is False
        assert seen == []
        return
    # The owner asked for the sandbox here: approval grants paths, it never unjails the call.
    with pytest.raises(os_sandbox.SandboxBuildError):
        launch()
    assert len(seen) == 1
    assert seen[0].requested_mode == "required"


def test_approval_card_lists_grants_for_a_sandboxed_project(env, monkeypatch):
    from core.inference import os_sandbox

    _use_repo(env)
    monkeypatch.setattr(os_sandbox, "cached_tool_capability", lambda name: (True, "test"))
    monkeypatch.setattr(env.tools, "_reaches_host_paths", lambda name, text: True)
    monkeypatch.setattr(
        env.tools, "_approved_host_grants", lambda name, text: (("/host/read",), (), ())
    )
    args = {"code": "print(open('/host/read').read())"}
    assert env.tools.approval_sandbox_paths("python", args, session_id = "project-p1") is None
    _keep_sandbox(env, True)
    paths = env.tools.approval_sandbox_paths("python", args, session_id = "project-p1")
    assert paths is not None and paths.card()["read"]
