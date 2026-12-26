# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows signs in to a share's host as soon as its path is touched, so record every touch."""

import asyncio
import ntpath
import os
import types
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest
from fastapi import HTTPException

from core.inference import audio_cpp_models, tools
from core.training import account_jobs
from hub.services.models import local_inventory
from hub.utils import hf_cache_state
from hub.utils import paths as hub_paths
from routes import export as export_routes
from routes import models as model_routes
from routes import settings as settings_routes
from routes import training
from utils.account_context import OWNER, AccountContext, run_as
from utils.paths import path_utils, storage_roots

ALICE = AccountContext("a" * 32, "alice")
HOST = "attacker.invalid"
SHARE = f"//{HOST}/share/m"
WINDOWS_SHARES = [
    rf"\\{HOST}\share\m",
    f"//{HOST}/share/m",
    rf"  \\{HOST}\share\m",
    rf"\\{HOST}",
    rf"\\?\UNC\{HOST}\share\m",
    rf"\\.\UNC\{HOST}\share\m",
]


@pytest.fixture
def touched(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    seen = []

    def record(module, name):
        real = getattr(module, name)

        def probe(path, *args, **kwargs):
            if HOST in str(path) and str(path).replace("\\", "/").startswith("//"):
                seen.append((name, str(path)))
            return real(path, *args, **kwargs)

        monkeypatch.setattr(module, name, probe)

    for name in ("stat", "lstat", "open", "mkdir", "scandir", "listdir"):
        record(os, name)
    for name in ("exists", "lexists", "isfile", "isdir", "realpath"):
        record(os.path, name)
    return seen


@pytest.fixture
def windows(monkeypatch):
    """storage_roots and tools under Windows path rules, with every disk call recorded."""
    seen = []

    def disk(name, answer):
        def call(path, *args, **kwargs):
            if HOST in str(path):
                seen.append((name, str(path)))
            return answer(path)

        return call

    class WinPath(PureWindowsPath):
        def expanduser(self):
            return self

    win = types.ModuleType("winpath")
    win.__dict__.update({k: v for k, v in vars(ntpath).items() if not k.startswith("__")})
    win.realpath = disk("realpath", lambda p: ntpath.normpath(str(p)))
    win.lexists = disk("lexists", lambda p: False)
    fake_os = types.SimpleNamespace(name = "nt", sep = "\\", path = win, environ = {})
    monkeypatch.setattr(storage_roots, "os", fake_os)
    monkeypatch.setattr(storage_roots, "Path", WinPath)
    monkeypatch.setattr(account_jobs, "Path", WinPath)
    home = WinPath(r"C:\studio\alice")
    monkeypatch.setattr(storage_roots, "workspace_root", lambda: home)
    monkeypatch.setattr(storage_roots, "project_workspaces_root", lambda: home / "projects")
    monkeypatch.setattr(storage_roots, "tmp_root", lambda: home / "tmp")
    return types.SimpleNamespace(
        seen = seen,
        os = fake_os,
        path = WinPath,
        set_home = (
            lambda root: monkeypatch.setattr(storage_roots, "workspace_root", lambda: WinPath(root))
        ),
    )


@pytest.mark.parametrize("share", WINDOWS_SHARES)
def test_managed_export_and_output_folders(windows, share):
    with pytest.raises(HTTPException) as info:
        run_as(ALICE, account_jobs.export_write_path, share)
    assert info.value.status_code == 403
    for resolve in (storage_roots.resolve_output_dir, storage_roots.resolve_export_write_dir):
        with pytest.raises(ValueError):
            run_as(ALICE, resolve, share)
    assert run_as(ALICE, storage_roots.within_account, windows.path(share.strip())) is False
    assert windows.seen == []


def test_owner_share_and_drive_still_export(windows):
    for path in (rf"\\{HOST}\share\m", r"Z:\exports\m"):
        assert run_as(OWNER, account_jobs.export_write_path, path) == path
        assert str(run_as(OWNER, storage_roots.resolve_export_write_dir, path)) == path


def test_a_studio_home_on_a_share_keeps_its_accounts(windows):
    windows.set_home(rf"\\{HOST}\share\studio\alice")
    inside = rf"\\{HOST}\share\studio\alice\outputs\run"
    assert str(run_as(ALICE, storage_roots.resolve_output_dir, inside)) == inside
    assert str(run_as(ALICE, storage_roots.resolve_output_dir, "run")) == inside
    with pytest.raises(ValueError):
        run_as(ALICE, storage_roots.resolve_output_dir, rf"\\{HOST}\share\studio\bob\outputs")


@pytest.mark.parametrize("account", [ALICE, OWNER], ids = ["managed", "owner"])
@pytest.mark.parametrize("share", [WINDOWS_SHARES[0], WINDOWS_SHARES[1], WINDOWS_SHARES[4]])
def test_reply_folder_file_name(windows, monkeypatch, account, share):
    monkeypatch.setattr(tools, "os", windows.os)
    monkeypatch.setattr(tools, "split_folder_session", lambda _id: ("project-p", "0"))
    monkeypatch.setattr(tools, "reply_workdir", lambda _id: r"C:\studio\sandbox\project-p")
    assert run_as(account, tools.reply_session, "project-p@0", share) == "project-p"
    assert windows.seen == []


def test_owner_reply_folder_on_a_share(windows, monkeypatch):
    folder = rf"\\{HOST}\share\repo"
    windows.os.path.lexists = lambda path: path == rf"{folder}\a.py"
    monkeypatch.setattr(tools, "os", windows.os)
    monkeypatch.setattr(tools, "split_folder_session", lambda _id: ("project-p", "0"))
    monkeypatch.setattr(tools, "reply_workdir", lambda _id: folder)
    for name in ("a.py", rf"{folder}\a.py"):
        assert run_as(OWNER, tools.reply_session, "project-p@0", name) == "project-p@0"


@pytest.mark.parametrize("module", [path_utils, hub_paths])
def test_a_managed_share_path_is_local_without_a_lookup(touched, module):
    assert run_as(ALICE, module.is_local_path, SHARE) is True
    assert touched == []
    assert run_as(OWNER, module.is_local_path, SHARE) is True


def test_managed_model_routes(touched):
    async def moe():
        await export_routes.get_moe_info(SHARE, None, "alice", False)

    async def size():
        await model_routes._require_model_access_or_caller_token(SHARE, "hf_x")

    for call in (moe, size):
        with pytest.raises(HTTPException) as info:
            run_as(ALICE, asyncio.run, call())
        assert info.value.status_code in (403, 404)
    assert touched == []


@pytest.mark.parametrize("field", ["output_dir", "cond_cache_dir"])
def test_managed_diffusion_start(touched, monkeypatch, field):
    monkeypatch.setattr(training, "get_training_backend", lambda: None)
    data = run_as(ALICE, lambda: storage_roots.dataset_uploads_root() / "pics")
    data.mkdir(parents = True)
    values = {"base_model": "org/m", "data_dir": str(data), "output_dir": "run", field: SHARE}
    body = training.DiffusionTrainingStartRequest(**values)
    with pytest.raises(HTTPException) as info:
        run_as(ALICE, asyncio.run, training.start_diffusion_training(body, "alice", False))
    assert info.value.status_code in (400, 403)
    assert touched == []


def test_managed_model_folder_listings(touched):
    async def models():
        await model_routes.list_local_models(SHARE, "alice", False)

    async def hub():
        await local_inventory.list_local_models_response(SHARE)

    for call in (models, hub):
        with pytest.raises(HTTPException) as info:
            run_as(ALICE, asyncio.run, call())
        assert info.value.status_code == 403
    assert touched == []


def test_managed_cache_copy(touched):
    copy = f"//{HOST}/share/models--org--m"
    assert run_as(ALICE, hf_cache_state.scoped_delete_root, "model", "org/m", copy) is None
    assert touched == []


def test_a_cache_on_a_share_still_deletes(touched, monkeypatch):
    root = PurePosixPath(f"//{HOST}/share/hub")
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda: [Path(root)])
    for account in (ALICE, OWNER):
        found = run_as(
            account, hf_cache_state.scoped_delete_root, "model", "org/m", f"{root}/models--org--m"
        )
        assert found == Path(root).resolve()


@pytest.mark.parametrize("model_id", [SHARE, f"{SHARE}:Q4_K_M"])
def test_managed_model_settings_key(touched, model_id):
    assert run_as(ALICE, settings_routes._folder_fallback_file_key, model_id) is None
    assert touched == []


def test_managed_speech_model(touched):
    model = f"{SHARE}.gguf"
    assert run_as(ALICE, audio_cpp_models.resolve, model, network = False) is None
    assert touched == []
    run_as(OWNER, audio_cpp_models.resolve, model, network = False)
    assert touched != []
