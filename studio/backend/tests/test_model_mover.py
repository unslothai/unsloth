# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tests for moving local and HF-cached models between custom folders (#21915)."""

from __future__ import annotations

import asyncio
import errno
import os
import stat
import threading
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from hub.routes import inventory as inventory_routes
from hub.schemas.inventory import LocalModelInfo, LocalModelListResponse
from hub.services.models import (
    account_access,
    deletion,
    downloads,
    local_inventory,
    local_model_actions,
    model_mover,
    move_cache,
    move_plan,
    move_storage,
    move_transaction,
)


def _row(
    path: Path,
    source: str,
    *,
    row_id: str | None = None,
    model_id: str | None = None,
    load_id: str | None = None,
) -> LocalModelInfo:
    return LocalModelInfo(
        id = row_id or model_id or str(path),
        load_id = load_id or model_id or str(path),
        display_name = path.name,
        path = str(path),
        source = source,
        model_id = model_id,
    )


def _write_hf_repo(
    hub_dir: Path,
    repo_folder_name: str,
    rev: str = "rev1",
    *,
    external_blob_path: Path | None = None,
) -> tuple[Path, Path]:
    repo_dir = hub_dir / repo_folder_name
    blobs = repo_dir / "blobs"
    refs = repo_dir / "refs"
    snap = repo_dir / "snapshots" / rev
    blobs.mkdir(parents = True, exist_ok = True)
    refs.mkdir(parents = True, exist_ok = True)
    snap.mkdir(parents = True, exist_ok = True)
    (refs / "main").write_text(rev)

    if external_blob_path is None:
        blob = blobs / "deadbeef"
        blob.write_bytes(b"weights-payload")
        (snap / "model.safetensors").symlink_to("../../blobs/deadbeef")
        return repo_dir, blob

    (snap / "model.safetensors").symlink_to(external_blob_path)
    return repo_dir, external_blob_path


@pytest.fixture
def move_env(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    hf_cache = tmp_path / "hf_cache"
    folder_a = tmp_path / "custom_a"
    folder_b = tmp_path / "custom_b"
    hf_cache.mkdir()
    folder_a.mkdir()
    folder_b.mkdir()

    registered_folders = [
        {"id": 1, "path": str(folder_a), "recursive": False},
        {"id": 2, "path": str(folder_b), "recursive": False},
    ]
    rows: list[LocalModelInfo] = []

    import time
    from hub.services.models import own_model_files

    async def fake_listing(models_dir: str = "./models"):
        own_model_files.remember(list(rows), list(registered_folders), time.monotonic())
        return LocalModelListResponse(models_dir = "", hf_cache_dir = str(hf_cache), models = rows)

    sources = local_inventory._LocalInventorySources(
        hf_cache,
        tmp_path / "legacy_hf",
        tmp_path / "default_hf",
        (tmp_path / "lmstudio",),
        (tmp_path / "ollama",),
        (tmp_path / "hermes",),
        (hf_cache,),
        (),
    )
    monkeypatch.setattr(own_model_files, "_last", None)
    monkeypatch.setattr(own_model_files, "list_scan_folders", lambda: list(registered_folders))
    monkeypatch.setattr(local_inventory, "list_local_models_response", fake_listing)
    monkeypatch.setattr(local_inventory, "_local_inventory_sources", lambda: sources)
    monkeypatch.setattr(local_inventory, "list_scan_folders", lambda: list(registered_folders))
    monkeypatch.setattr(account_access, "require_installation_owner", lambda: None)
    monkeypatch.setattr(local_model_actions, "_load_state_blocks_delete", lambda paths: None)
    monkeypatch.setattr(deletion, "_audio_cpp_blocks_delete", lambda path: None)
    from hub.utils.download_registry import DownloadRegistry

    monkeypatch.setattr(downloads, "registry", DownloadRegistry())

    return {
        "tmp_path": tmp_path,
        "hf_cache": hf_cache,
        "folder_a": folder_a,
        "folder_b": folder_b,
        "folders": registered_folders,
        "rows": rows,
        "sources": sources,
    }


def test_move_hf_cache_repo_materializes_blobs_and_relative_symlinks(move_env):
    hf_cache = move_env["hf_cache"]
    folder_b = move_env["folder_b"]
    repo_dir, _blob = _write_hf_repo(hf_cache, "models--org--demo")
    snap_dir = repo_dir / "snapshots" / "rev1"
    (repo_dir / "extra.txt").write_text("meta")
    move_env["rows"].append(_row(snap_dir, "hf_cache", model_id = "org/demo", load_id = str(repo_dir)))

    result = asyncio.run(model_mover.move_local_model_response(str(snap_dir), str(folder_b)))

    dst_repo = folder_b / "models--org--demo"
    assert result.status == "moved"
    assert result.source_path == str(repo_dir)
    assert result.destination_path == str(dst_repo)
    assert result.symlink_created is False
    assert not repo_dir.exists()
    assert (dst_repo / "blobs" / "deadbeef").read_bytes() == b"weights-payload"
    assert (dst_repo / "refs" / "main").read_text() == "rev1"
    assert (dst_repo / "extra.txt").read_text() == "meta"
    dst_link = dst_repo / "snapshots" / "rev1" / "model.safetensors"
    assert dst_link.is_symlink()
    assert os.readlink(dst_link) == "../../blobs/deadbeef"
    assert dst_link.read_bytes() == b"weights-payload"


def test_move_hf_repo_materializes_external_blobs_and_preserves_shared_ones(move_env):
    hf_cache = move_env["hf_cache"]
    folder_b = move_env["folder_b"]
    shared_store = hf_cache / ".blobs"
    shared_store.mkdir()
    unshared_blob = shared_store / "blob_unshared"
    shared_blob = shared_store / "blob_shared"
    unshared_blob.write_bytes(b"only-demo")
    shared_blob.write_bytes(b"used-by-both")

    repo_demo, _ = _write_hf_repo(hf_cache, "models--org--demo", external_blob_path = unshared_blob)
    (repo_demo / "snapshots" / "rev1" / "shared.bin").symlink_to(shared_blob)

    # Another HF repo references shared_blob so it must stay in shared_store.
    _write_hf_repo(hf_cache, "models--org--other", external_blob_path = shared_blob)

    move_env["rows"].append(
        _row(repo_demo, "hf_cache", model_id = "org/demo", load_id = str(repo_demo))
    )
    result = asyncio.run(model_mover.move_local_model_response(str(repo_demo), str(folder_b)))

    dst_repo = Path(result.destination_path)
    assert (dst_repo / "snapshots" / "rev1" / "model.safetensors").read_bytes() == b"only-demo"
    assert (dst_repo / "snapshots" / "rev1" / "shared.bin").read_bytes() == b"used-by-both"
    assert not os.path.isabs(os.readlink(dst_repo / "snapshots" / "rev1" / "model.safetensors"))
    # A snapshot link alone does not establish cache ownership.
    assert unshared_blob.read_bytes() == b"only-demo"
    assert shared_blob.is_file()


def test_move_with_leave_symlink_creates_valid_compatibility_link(move_env):
    hf_cache = move_env["hf_cache"]
    folder_b = move_env["folder_b"]
    repo_dir, _ = _write_hf_repo(hf_cache, "models--org--linked")
    move_env["rows"].append(
        _row(repo_dir, "hf_cache", model_id = "org/linked", load_id = str(repo_dir))
    )

    result = asyncio.run(
        model_mover.move_local_model_response(str(repo_dir), str(folder_b), leave_symlink = True)
    )

    assert result.symlink_created is True
    assert repo_dir.is_symlink()
    assert repo_dir.resolve() == (folder_b / "models--org--linked").resolve()
    assert (
        repo_dir / "snapshots" / "rev1" / "model.safetensors"
    ).read_bytes() == b"weights-payload"


def test_move_standalone_file_split_gguf_and_dir_between_custom_folders(move_env):
    folder_a = move_env["folder_a"]
    folder_b = move_env["folder_b"]

    shards = [folder_a / f"model-0000{i}-of-00002.gguf" for i in (1, 2)]
    for i, shard in enumerate(shards):
        shard.write_bytes(f"shard-{i}".encode())

    nested_dir = folder_a / "publisher" / "local-model"
    nested_dir.mkdir(parents = True)
    (nested_dir / "config.json").write_text("{}")

    move_env["rows"].extend([_row(shards[0], "custom"), _row(nested_dir, "custom")])

    res_gguf = asyncio.run(model_mover.move_local_model_response(str(shards[0]), str(folder_b)))
    assert res_gguf.destination_path == str(folder_b / shards[0].name)
    assert not shards[0].exists() and not shards[1].exists()
    assert (folder_b / shards[0].name).read_bytes() == b"shard-0"
    assert (folder_b / shards[1].name).read_bytes() == b"shard-1"

    res_dir = asyncio.run(
        model_mover.move_local_model_response(str(nested_dir), str(folder_a.parent / "custom_b"))
    )
    assert res_dir.destination_path == str(folder_b / "local-model")
    assert (folder_b / "local-model" / "config.json").read_text() == "{}"
    assert not (folder_a / "publisher").exists()
    assert folder_a.is_dir()


def test_move_guards_unlisted_source_destination_collision_load_and_download(move_env):
    folder_a = move_env["folder_a"]
    folder_b = move_env["folder_b"]
    tmp_path = move_env["tmp_path"]

    stray = tmp_path / "stray.gguf"
    stray.write_bytes(b"stray")
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(stray), str(folder_b)))
    assert exc.value.status_code == 404

    ollama_blob = folder_a / "ollama-blob"
    ollama_blob.write_bytes(b"o")
    move_env["rows"].append(_row(ollama_blob, "ollama"))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(ollama_blob), str(folder_b)))
    assert exc.value.status_code == 400

    move_env["rows"].append(_row(folder_a, "custom"))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(folder_a), str(folder_b)))
    assert exc.value.status_code == 400

    model_dir = folder_a / "valid-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    move_env["rows"].append(_row(model_dir, "custom"))

    unregistered = tmp_path / "unregistered"
    unregistered.mkdir()
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(model_dir), str(unregistered)))
    assert exc.value.status_code == 400

    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(model_dir), str(folder_a)))
    assert exc.value.status_code == 400

    # Moving a model directory into a scan folder inside itself must refuse cleanly.
    nested_self = model_dir / "nested"
    nested_self.mkdir()
    move_env["folders"].append({"id": 3, "path": str(nested_self), "recursive": False})
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(model_dir), str(nested_self)))
    assert exc.value.status_code == 400
    move_env["folders"].pop()

    # Target collision returns 409.
    (folder_b / "valid-model").mkdir()
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(model_dir), str(folder_b)))
    assert exc.value.status_code == 409
    (folder_b / "valid-model").rmdir()

    # Loaded model returns 409.
    original_guard = local_model_actions._load_state_blocks_delete
    local_model_actions._load_state_blocks_delete = lambda paths: "Unload the model before deleting"
    try:
        with pytest.raises(HTTPException) as exc:
            asyncio.run(model_mover.move_local_model_response(str(model_dir), str(folder_b)))
        assert exc.value.status_code == 409
    finally:
        local_model_actions._load_state_blocks_delete = original_guard

    # A repository already claimed by another worker returns 409.
    hf_repo, _ = _write_hf_repo(move_env["hf_cache"], "models--org--busy")
    move_env["rows"].append(_row(hf_repo, "hf_cache", model_id = "org/busy"))
    owner = object()
    assert downloads.registry.claim_repository_owner("org/busy", owner)[0]
    try:
        with pytest.raises(HTTPException) as exc:
            asyncio.run(model_mover.move_local_model_response(str(hf_repo), str(folder_b)))
        assert exc.value.status_code == 409
    finally:
        downloads.registry.release_repository_owner("org/busy", owner)


def test_move_cleans_up_staging_on_copy_failure_and_keeps_source(move_env, monkeypatch):
    hf_cache = move_env["hf_cache"]
    folder_b = move_env["folder_b"]
    repo_dir, _ = _write_hf_repo(hf_cache, "models--org--fail")
    move_env["rows"].append(_row(repo_dir, "hf_cache", model_id = "org/fail", load_id = str(repo_dir)))

    def boom(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(move_storage.shutil, "copy2", boom)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(repo_dir), str(folder_b)))
    assert exc.value.status_code == 500
    assert repo_dir.is_dir()
    assert not list(folder_b.iterdir())


def test_move_requires_owner_and_redacts_api_key_host_paths(move_env, monkeypatch):
    folder_a = move_env["folder_a"]
    folder_b = move_env["folder_b"]
    model_file = folder_a / "demo.gguf"
    model_file.write_bytes(b"GGUF")
    move_env["rows"].append(_row(model_file, "custom"))

    def forbid():
        raise HTTPException(status_code = 403, detail = "Owner required")

    monkeypatch.setattr(account_access, "require_installation_owner", forbid)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(model_file), str(folder_b)))
    assert exc.value.status_code == 403

    monkeypatch.setattr(account_access, "require_installation_owner", lambda: None)

    app = FastAPI()
    app.include_router(inventory_routes.router, prefix = "/api/hub")
    app.dependency_overrides[inventory_routes.get_current_subject] = lambda: "owner"
    app.dependency_overrides[inventory_routes.authenticated_via_api_key] = lambda: True

    client = TestClient(app)
    resp = client.post(
        "/api/hub/local/move",
        json = {"path": str(model_file), "destination_dir": str(folder_b)},
    )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["status"] == "moved"
    assert payload["source_path"] == ""
    assert payload["destination_path"] == ""
    assert (folder_b / "demo.gguf").is_file()


def test_move_file_collision_is_atomic_same_device_and_cross_device(move_env, monkeypatch):
    folder_a = move_env["folder_a"]
    folder_b = move_env["folder_b"]

    # Same-device race: destination file appears after planning right before commit.
    same_src = folder_a / "collide-same.gguf"
    same_src.write_bytes(b"source-same")
    move_env["rows"].append(_row(same_src, "custom"))

    real_check = model_mover._check_load_guards
    checks = 0

    def create_on_recheck(spellings):
        nonlocal checks
        checks += 1
        if checks == 2:
            (folder_b / "collide-same.gguf").write_bytes(b"existing-same")
        return real_check(spellings)

    monkeypatch.setattr(model_mover, "_check_load_guards", create_on_recheck)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(same_src), str(folder_b)))
    assert exc.value.status_code == 409
    assert (folder_b / "collide-same.gguf").read_bytes() == b"existing-same"
    assert same_src.read_bytes() == b"source-same"

    # Cross-device race: EXDEV falls back to staging, destination appears before publish.
    xdev_src = folder_a / "collide-xdev.gguf"
    xdev_src.write_bytes(b"source-xdev")
    move_env["rows"].append(_row(xdev_src, "custom"))
    monkeypatch.setattr(model_mover, "_check_load_guards", real_check)

    publish = move_storage._publish_file_no_replace

    def force_exdev(src, dst):
        if src != xdev_src:
            return publish(src, dst)
        raise OSError(errno.EXDEV, "cross-device link")

    monkeypatch.setattr(move_storage, "_publish_file_no_replace", force_exdev)
    real_stage_files = move_storage._stage_files_blocking

    def stage_then_collide(pairs, dst_parent):
        staged = real_stage_files(pairs, dst_parent)
        (folder_b / "collide-xdev.gguf").write_bytes(b"existing-xdev")
        return staged

    monkeypatch.setattr(move_storage, "_stage_files_blocking", stage_then_collide)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(xdev_src), str(folder_b)))
    assert exc.value.status_code == 409
    assert (folder_b / "collide-xdev.gguf").read_bytes() == b"existing-xdev"
    assert xdev_src.read_bytes() == b"source-xdev"
    leftover_staging = [p for p in folder_b.iterdir() if p.name.startswith(".unsloth-move-")]
    assert not leftover_staging


def test_concurrent_moves_into_same_destination_return_409_without_overwriting(
    move_env, monkeypatch
):
    folder_a = move_env["folder_a"]
    folder_b = move_env["folder_b"]
    folder_c = move_env["tmp_path"] / "custom_c"
    folder_c.mkdir()
    move_env["folders"].append({"id": 3, "path": str(folder_c), "recursive": False})

    src_1 = folder_a / "shared.gguf"
    src_2 = folder_c / "shared.gguf"
    src_1.write_bytes(b"first")
    src_2.write_bytes(b"second")
    move_env["rows"].extend([_row(src_1, "custom"), _row(src_2, "custom")])

    entered = threading.Event()
    release = threading.Event()
    real_commit = move_transaction.MoveTransaction.commit

    def blocked_first_commit(pairs, *args, **kwargs):
        if pairs.source == src_1:
            entered.set()
            assert release.wait(5)
        return real_commit(pairs, *args, **kwargs)

    monkeypatch.setattr(move_transaction.MoveTransaction, "commit", blocked_first_commit)

    outcome: list[object] = []

    def run_first():
        try:
            outcome.append(
                asyncio.run(model_mover.move_local_model_response(str(src_1), str(folder_b)))
            )
        except BaseException as err:  # pragma: no cover -- surfaced by assertions below
            outcome.append(err)

    worker = threading.Thread(target = run_first)
    worker.start()
    try:
        assert entered.wait(5)
        with pytest.raises(HTTPException) as exc:
            asyncio.run(model_mover.move_local_model_response(str(src_2), str(folder_b)))
        assert exc.value.status_code == 409
    finally:
        release.set()
        worker.join(timeout = 5)

    assert not worker.is_alive()
    assert len(outcome) == 1
    assert isinstance(outcome[0], model_mover.MoveLocalModelResponse)
    assert outcome[0].status == "moved"
    assert (folder_b / "shared.gguf").read_bytes() == b"first"
    assert src_2.read_bytes() == b"second"


def test_move_holds_load_gates_across_final_check_and_commit(move_env, monkeypatch):
    from core.inference import llama_keepwarm, stt_registry

    folder_a = move_env["folder_a"]
    folder_b = move_env["folder_b"]
    dir_model = folder_a / "gated-model"
    dir_model.mkdir()
    (dir_model / "config.json").write_text("{}")
    move_env["rows"].append(_row(dir_model, "custom"))

    observed_locks: list[tuple[bool, bool, bool]] = []
    real_publish_dir = move_storage._publish_dir_no_replace

    def spy_publish_dir(src_dir, dst_dir):
        observed_locks.append(
            (
                llama_keepwarm._load_lock.locked(),
                account_access.media_load_lock.locked(),
                stt_registry._load_lock.locked(),
            )
        )
        return real_publish_dir(src_dir, dst_dir)

    monkeypatch.setattr(move_storage, "_publish_dir_no_replace", spy_publish_dir)
    res = asyncio.run(model_mover.move_local_model_response(str(dir_model), str(folder_b)))
    assert res.status == "moved"
    assert observed_locks == [(True, True, True)]
    assert not llama_keepwarm._load_lock.locked()
    assert not account_access.media_load_lock.locked()
    assert not stt_registry._load_lock.locked()

    # If a load becomes active during HF staging, Phase 2 re-check under the gates aborts cleanly.
    monkeypatch.setattr(move_storage, "_publish_dir_no_replace", real_publish_dir)
    hf_repo, _ = _write_hf_repo(move_env["hf_cache"], "models--org--race")
    move_env["rows"].append(_row(hf_repo, "hf_cache", model_id = "org/race", load_id = str(hf_repo)))

    real_stage_hf = move_cache._stage_hf_repo_blocking

    def stage_then_activate_load(src_repo, dst_parent, work):
        staged = real_stage_hf(src_repo, dst_parent, work)
        monkeypatch.setattr(
            local_model_actions,
            "_load_state_blocks_delete",
            lambda _paths: "Unload the model before deleting",
        )
        return staged

    monkeypatch.setattr(move_cache, "_stage_hf_repo_blocking", stage_then_activate_load)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(hf_repo), str(folder_b)))
    assert exc.value.status_code == 409
    assert hf_repo.is_dir()
    assert not (folder_b / "models--org--race").exists()
    assert not any(p.name.startswith(".unsloth-move-") for p in folder_b.iterdir())


def test_non_hf_model_cannot_move_into_unregistered_hf_cache_root(move_env):
    hf_cache = move_env["hf_cache"]
    folder_a = move_env["folder_a"]

    custom_file = folder_a / "local-weights.gguf"
    custom_file.write_bytes(b"weights")
    move_env["rows"].append(_row(custom_file, "custom"))

    custom_dir = folder_a / "local-safetensors"
    custom_dir.mkdir()
    (custom_dir / "config.json").write_text("{}")
    move_env["rows"].append(_row(custom_dir, "models_dir"))

    # Moving non-HF rows into hf_cache is rejected unless hf_cache is a registered custom folder.
    for target in (custom_file, custom_dir):
        with pytest.raises(HTTPException) as exc:
            asyncio.run(model_mover.move_local_model_response(str(target), str(hf_cache)))
        assert exc.value.status_code == 400
    assert custom_file.is_file()
    assert custom_dir.is_dir()
    assert not (hf_cache / custom_file.name).exists()
    assert not (hf_cache / custom_dir.name).exists()

    # An hf_cache repo currently living inside a custom folder can still move back to hf_cache.
    relocated_hf, _ = _write_hf_repo(folder_a, "models--org--back")
    move_env["rows"].append(
        _row(relocated_hf, "hf_cache", model_id = "org/back", load_id = str(relocated_hf))
    )
    res_hf = asyncio.run(model_mover.move_local_model_response(str(relocated_hf), str(hf_cache)))
    assert res_hf.status == "moved"
    assert (hf_cache / "models--org--back").is_dir()

    # If the user explicitly registers hf_cache as a custom folder, non-HF moves into it work too.
    move_env["folders"].append({"id": 99, "path": str(hf_cache), "recursive": False})
    res_registered = asyncio.run(
        model_mover.move_local_model_response(str(custom_file), str(hf_cache))
    )
    assert res_registered.status == "moved"
    assert (hf_cache / "local-weights.gguf").read_bytes() == b"weights"


def test_move_gguf_moves_unshared_mmproj_and_preserves_shared_mmproj(move_env):
    from utils.models.model_config import detect_mmproj_file

    folder_a = move_env["folder_a"]
    folder_b = move_env["folder_b"]

    # 1. Unshared colocated mmproj moves alongside the GGUF weight.
    unshared_dir = folder_a / "unshared"
    unshared_dir.mkdir()
    weight = unshared_dir / "demo-Q4_K_M.gguf"
    mmproj = unshared_dir / "mmproj-demo-F16.gguf"
    weight.write_bytes(b"demo-weight")
    mmproj.write_bytes(b"demo-proj")
    move_env["rows"].append(_row(weight, "custom"))

    res_unshared = asyncio.run(model_mover.move_local_model_response(str(weight), str(folder_b)))
    assert res_unshared.status == "moved"
    assert res_unshared.destination_path == str(folder_b / "demo-Q4_K_M.gguf")
    assert not weight.exists()
    assert not mmproj.exists()
    assert (folder_b / "demo-Q4_K_M.gguf").read_bytes() == b"demo-weight"
    assert (folder_b / "mmproj-demo-F16.gguf").read_bytes() == b"demo-proj"
    detected = detect_mmproj_file(str(folder_b / "demo-Q4_K_M.gguf"))
    assert detected is not None
    assert Path(detected).resolve() == (folder_b / "mmproj-demo-F16.gguf").resolve()

    # 2. Shared mmproj is copied for the first quant, then unlinked when the last quant leaves.
    shared_dir = folder_a / "shared"
    shared_dir.mkdir()
    q4 = shared_dir / "shared-Q4_K_M.gguf"
    q8 = shared_dir / "shared-Q8_0.gguf"
    shared_mmproj = shared_dir / "mmproj-shared-F16.gguf"
    q4.write_bytes(b"q4-weight")
    q8.write_bytes(b"q8-weight")
    shared_mmproj.write_bytes(b"shared-proj")
    move_env["rows"].extend([_row(q4, "custom"), _row(q8, "custom")])

    res_q4 = asyncio.run(model_mover.move_local_model_response(str(q4), str(folder_b)))
    assert res_q4.destination_path == str(folder_b / "shared-Q4_K_M.gguf")
    assert not q4.exists()
    assert q8.is_file()
    assert shared_mmproj.read_bytes() == b"shared-proj"
    assert (folder_b / "mmproj-shared-F16.gguf").read_bytes() == b"shared-proj"

    res_q8 = asyncio.run(model_mover.move_local_model_response(str(q8), str(folder_b)))
    assert res_q8.destination_path == str(folder_b / "shared-Q8_0.gguf")
    assert not q8.exists()
    assert not shared_mmproj.exists()
    assert not shared_dir.exists()
    assert (folder_b / "shared-Q8_0.gguf").read_bytes() == b"q8-weight"
    assert (folder_b / "mmproj-shared-F16.gguf").read_bytes() == b"shared-proj"

    # 3. Conflicting mmproj already present at destination returns 409 without moving weight.
    conflict_dir = folder_a / "conflict"
    conflict_dir.mkdir()
    c_weight = conflict_dir / "conflict-Q4_K_M.gguf"
    c_mmproj = conflict_dir / "mmproj-conflict-F16.gguf"
    c_weight.write_bytes(b"conflict-weight")
    c_mmproj.write_bytes(b"source-mmproj")
    (folder_b / "mmproj-conflict-F16.gguf").write_bytes(b"existing-different-mmproj")
    move_env["rows"].append(_row(c_weight, "custom"))

    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(c_weight), str(folder_b)))
    assert exc.value.status_code == 409
    assert c_weight.is_file()
    assert c_mmproj.read_bytes() == b"source-mmproj"
    assert (folder_b / "mmproj-conflict-F16.gguf").read_bytes() == b"existing-different-mmproj"


def test_move_dir_rebases_external_relative_and_internal_absolute_symlinks(move_env, monkeypatch):
    folder_a = move_env["folder_a"]
    folder_b = move_env["folder_b"]

    sibling = folder_a / "sibling-shared.bin"
    sibling.write_bytes(b"external-payload")

    def _make_symlinked_dir(name: str) -> Path:
        src = folder_a / name
        src.mkdir()
        (src / "weights.bin").write_bytes(b"internal-payload")
        (src / "internal_abs.bin").symlink_to((src / "weights.bin").resolve())
        (src / "internal_rel.bin").symlink_to("weights.bin")
        (src / "external_rel.bin").symlink_to("../sibling-shared.bin")
        move_env["rows"].append(_row(src, "custom"))
        return src

    # Cross-device staging path
    src_xdev = _make_symlinked_dir("symlinked-xdev")
    real_prepare = move_plan._prepare_move_plan

    def force_cross_device_dir(row, source_target, dst_parent, protected):
        plan = real_prepare(row, source_target, dst_parent, protected)
        if source_target == src_xdev:
            return replace(plan, same_device = False)
        return plan

    monkeypatch.setattr(move_plan, "_prepare_move_plan", force_cross_device_dir)
    res_xdev = asyncio.run(model_mover.move_local_model_response(str(src_xdev), str(folder_b)))
    assert res_xdev.status == "moved"
    dst_xdev = folder_b / "symlinked-xdev"
    assert not src_xdev.exists()
    assert (dst_xdev / "internal_abs.bin").read_bytes() == b"internal-payload"
    assert (dst_xdev / "internal_rel.bin").read_bytes() == b"internal-payload"
    assert (dst_xdev / "external_rel.bin").read_bytes() == b"external-payload"
    assert os.readlink(dst_xdev / "internal_abs.bin") == "weights.bin"
    assert Path(os.readlink(dst_xdev / "external_rel.bin")).resolve() == sibling.resolve()

    # Same-device move path
    monkeypatch.setattr(move_plan, "_prepare_move_plan", real_prepare)
    src_same = _make_symlinked_dir("symlinked-same")
    res_same = asyncio.run(model_mover.move_local_model_response(str(src_same), str(folder_b)))
    assert res_same.status == "moved"
    dst_same = folder_b / "symlinked-same"
    assert not src_same.exists()
    assert (dst_same / "internal_abs.bin").read_bytes() == b"internal-payload"
    assert (dst_same / "internal_rel.bin").read_bytes() == b"internal-payload"
    assert (dst_same / "external_rel.bin").read_bytes() == b"external-payload"
    assert os.readlink(dst_same / "internal_abs.bin") == "weights.bin"
    assert Path(os.readlink(dst_same / "external_rel.bin")).resolve() == sibling.resolve()


def test_move_leave_symlink_preflights_and_handles_post_move_symlink_error(move_env, monkeypatch):
    folder_a = move_env["folder_a"]
    folder_b = move_env["folder_b"]

    # 1. Preflight failure aborts with 400 before touching files.
    real_symlink = os.symlink
    blocked_file = folder_a / "preflight-fail.gguf"
    blocked_file.write_bytes(b"keep-source")
    move_env["rows"].append(_row(blocked_file, "custom"))

    def fail_all_symlinks(*_args, **_kwargs):
        raise OSError(errno.EPERM, "symlink privilege required")

    monkeypatch.setattr(model_mover.os, "symlink", fail_all_symlinks)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            model_mover.move_local_model_response(
                str(blocked_file), str(folder_b), leave_symlink = True
            )
        )
    assert exc.value.status_code == 400
    assert blocked_file.read_bytes() == b"keep-source"
    assert not (folder_b / "preflight-fail.gguf").exists()
    assert not any(p.name.startswith(".unsloth-symlink-probe-") for p in folder_a.iterdir())

    # A failed requested alias must undo publication, even after a successful probe.
    moved_file = folder_a / "postmove-fail.gguf"
    moved_file.write_bytes(b"moved-payload")
    move_env["rows"].append(_row(moved_file, "custom"))

    def fail_real_compat_link(src, dst, *args, **kwargs):
        if Path(dst).name.startswith(".unsloth-symlink-probe-"):
            return real_symlink(src, dst, *args, **kwargs)
        raise OSError(errno.EPERM, "post-commit link failed")

    monkeypatch.setattr(model_mover.os, "symlink", fail_real_compat_link)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            model_mover.move_local_model_response(
                str(moved_file), str(folder_b), leave_symlink = True
            )
        )
    assert exc.value.status_code == 409
    assert moved_file.read_bytes() == b"moved-payload"
    assert not (folder_b / moved_file.name).exists()


def test_cross_device_staging_dir_excluded_from_inventory_scans(move_env, monkeypatch):
    from hub.utils import gguf as hub_gguf
    from utils.models import model_config
    from utils.paths.path_utils import MOVE_STAGING_PREFIX

    folder_a = move_env["folder_a"]
    folder_b = move_env["folder_b"]

    real_model = folder_b / "real-model"
    real_model.mkdir()
    (real_model / "config.json").write_text('{"model_type": "llama"}')
    (real_model / "model.safetensors").write_bytes(b"real-weights")

    staged_llm = folder_b / f"{MOVE_STAGING_PREFIX}staged-llm-deadbeef1234"
    staged_llm.mkdir()
    (staged_llm / "config.json").write_text('{"model_type": "llama"}')
    (staged_llm / "model.safetensors").write_bytes(b"partial-weights")

    staged_gguf = folder_b / f"{MOVE_STAGING_PREFIX}staged-gguf-cafebabe1234"
    staged_gguf.mkdir()
    (staged_gguf / "model-Q4_K_M.gguf").write_bytes(b"GGUF\x00\x00\x00\x03")

    publisher_dir = folder_b / "pub"
    publisher_dir.mkdir()
    nested_staged = publisher_dir / f"{MOVE_STAGING_PREFIX}nested-123456789abc"
    nested_staged.mkdir()
    (nested_staged / "config.json").write_text('{"model_type": "llama"}')
    (nested_staged / "model.safetensors").write_bytes(b"nested-partial")

    staged_publisher = folder_b / f"{MOVE_STAGING_PREFIX}pub-fedcba987654"
    staged_publisher.mkdir()
    staged_pub_model = staged_publisher / "nested-model"
    staged_pub_model.mkdir()
    (staged_pub_model / "config.json").write_text('{"model_type": "llama"}')
    (staged_pub_model / "model.safetensors").write_bytes(b"pub-partial")

    assert {Path(row.path).name for row in local_inventory._scan_models_dir(folder_b)} == {
        "real-model"
    }
    assert {Path(row.path).name for row in local_inventory._scan_lmstudio_dir(folder_b)} == {
        "real-model"
    }
    assert {Path(row.path).name for row in local_inventory._scan_custom_folder(folder_b)} == {
        "real-model"
    }
    assert list(hub_gguf.iter_gguf_files(folder_b, recursive = True)) == []
    assert list(model_config._iter_gguf_files(folder_b, recursive = True)) == []

    # Verify in-flight cross-device directory move exposes no transient staging row to inventory scans.
    src_xdev = folder_a / "moving-llm"
    src_xdev.mkdir()
    (src_xdev / "config.json").write_text('{"model_type": "llama"}')
    (src_xdev / "model.safetensors").write_bytes(b"moving-weights")
    move_env["rows"].append(_row(src_xdev, "custom"))

    real_prepare = move_plan._prepare_move_plan
    real_commit_staged = move_transaction.MoveTransaction.commit
    observed_during_commit: dict[str, object] = {}

    def force_cross_device_dir(row, source_target, dst_parent, protected):
        plan = real_prepare(row, source_target, dst_parent, protected)
        if source_target == src_xdev:
            return replace(plan, same_device = False)
        return plan

    def spy_commit_staged(transaction):
        staging = transaction.staged[transaction.plan.primary_destination]
        observed_during_commit["staging_exists"] = staging.is_dir()
        observed_during_commit["staging_name"] = staging.name
        observed_during_commit["models_dir_names"] = {
            Path(row.path).name for row in local_inventory._scan_models_dir(folder_b)
        }
        observed_during_commit["custom_names"] = {
            Path(row.path).name for row in local_inventory._scan_custom_folder(folder_b)
        }
        return real_commit_staged(transaction)

    monkeypatch.setattr(move_plan, "_prepare_move_plan", force_cross_device_dir)
    monkeypatch.setattr(move_transaction.MoveTransaction, "commit", spy_commit_staged)

    res = asyncio.run(model_mover.move_local_model_response(str(src_xdev), str(folder_b)))
    assert res.status == "moved"
    assert observed_during_commit["staging_exists"] is True
    assert str(observed_during_commit["staging_name"]).startswith(MOVE_STAGING_PREFIX)
    assert observed_during_commit["models_dir_names"] == {"real-model"}
    assert observed_during_commit["custom_names"] == {"real-model"}
    assert not src_xdev.exists()
    assert (folder_b / "moving-llm" / "model.safetensors").read_bytes() == b"moving-weights"
    assert {Path(row.path).name for row in local_inventory._scan_custom_folder(folder_b)} == {
        "real-model",
        "moving-llm",
    }


def test_move_hf_repo_preserves_external_blob_when_peer_scan_incomplete(move_env, monkeypatch):
    hf_cache = move_env["hf_cache"]
    folder_b = move_env["folder_b"]

    shared_dir = hf_cache / "shared"
    shared_dir.mkdir()
    shared_blob = shared_dir / "shared.safetensors"
    shared_blob.write_bytes(b"shared-external-blob")

    moving_repo, _ = _write_hf_repo(hf_cache, "models--org--moving", external_blob_path = shared_blob)
    moving_snap = moving_repo / "snapshots" / "rev1"
    peer_repo, _ = _write_hf_repo(hf_cache, "models--org--peer", external_blob_path = shared_blob)
    peer_snapshots = peer_repo / "snapshots"
    move_env["rows"].append(
        _row(moving_snap, "hf_cache", model_id = "org/moving", load_id = str(moving_repo))
    )

    # 1. Incomplete os.walk on peer repo must preserve shared_blob rather than unlinking it.
    real_walk = model_mover.os.walk

    def walk_failing_peer(
        top,
        *args,
        onerror = None,
        **kwargs,
    ):
        if Path(top) == peer_snapshots and onerror is not None:
            onerror(PermissionError(errno.EACCES, "unreadable peer snapshot"))
            return iter(())
        return real_walk(top, *args, onerror = onerror, **kwargs)

    monkeypatch.setattr(model_mover.os, "walk", walk_failing_peer)
    res = asyncio.run(model_mover.move_local_model_response(str(moving_snap), str(folder_b)))
    assert res.status == "moved"
    assert shared_blob.is_file()
    assert shared_blob.read_bytes() == b"shared-external-blob"

    # 2. Direct unit checks on _collect_other_hub_inodes fail-closed behavior.
    monkeypatch.setattr(model_mover.os, "walk", real_walk)
    # Dangling symlink in peer still returns a set (ENOENT cannot reference a live blob).
    dangling_peer_repo, _ = _write_hf_repo(hf_cache, "models--org--dangling-peer")
    (dangling_peer_repo / "snapshots" / "rev1" / "broken.bin").symlink_to("does-not-exist")
    assert isinstance(move_cache._collect_other_hub_inodes(moving_repo.resolve()), set)

    # Non-ENOENT stat failure on a peer file returns None.
    real_stat = model_mover.os.stat
    target_peer_file = peer_snapshots / "rev1" / "model.safetensors"

    def stat_denied(path, *args, **kwargs):
        if Path(path) == target_peer_file:
            raise PermissionError(errno.EACCES, "stat denied")
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(model_mover.os, "stat", stat_denied)
    assert move_cache._collect_other_hub_inodes(moving_repo.resolve()) is None

    # Unreadable hub_dir.iterdir() returns None.
    monkeypatch.setattr(model_mover.os, "stat", real_stat)
    real_iterdir = Path.iterdir

    def iterdir_denied(self):
        if self == hf_cache:
            raise PermissionError(errno.EACCES, "hub unreadable")
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", iterdir_denied)
    assert move_cache._collect_other_hub_inodes(moving_repo.resolve()) is None


def test_move_same_device_dir_preflights_and_rolls_back_symlink_rewrites(move_env, monkeypatch):
    from utils.paths.path_utils import MOVE_STAGING_PREFIX

    folder_a = move_env["folder_a"]
    folder_b = move_env["folder_b"]

    sibling = folder_a / "sibling-rollback.bin"
    sibling.write_bytes(b"external-payload")

    def _make_dir(name: str) -> tuple[Path, str, str]:
        src = folder_a / name
        src.mkdir()
        (src / "weights.bin").write_bytes(b"internal-payload")
        abs_target = str((src / "weights.bin").resolve())
        rel_target = "../sibling-rollback.bin"
        (src / "internal_abs.bin").symlink_to(abs_target)
        (src / "external_rel.bin").symlink_to(rel_target)
        move_env["rows"].append(_row(src, "custom"))
        return src, abs_target, rel_target

    real_symlink = os.symlink

    # Case A: Preflight refuses same-device move with leave_symlink=False when symlinks are denied.
    src_preflight, abs_a, rel_a = _make_dir("preflight-same-dir")

    def deny_all_symlinks(*_args, **_kwargs):
        raise OSError(errno.EPERM, "symlink denied")

    monkeypatch.setattr(model_mover.os, "symlink", deny_all_symlinks)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            model_mover.move_local_model_response(
                str(src_preflight), str(folder_b), leave_symlink = False
            )
        )
    assert exc.value.status_code == 400
    assert src_preflight.is_dir()
    assert not (folder_b / "preflight-same-dir").exists()
    assert os.readlink(src_preflight / "internal_abs.bin") == abs_a
    assert os.readlink(src_preflight / "external_rel.bin") == rel_a
    assert not any(p.name.startswith(MOVE_STAGING_PREFIX) for p in folder_b.iterdir())

    # Case B: Mid-rewrite symlink failure rolls back prior rewrites AND the directory rename.
    monkeypatch.setattr(model_mover.os, "symlink", real_symlink)
    src_rollback, abs_b, rel_b = _make_dir("rollback-same-dir")
    link_calls = 0

    def fail_second_rewrite_link(target, dst, *args, **kwargs):
        nonlocal link_calls
        dst_name = Path(dst).name
        if dst_name.startswith(f"{MOVE_STAGING_PREFIX}link-"):
            link_calls += 1
            if link_calls == 2:
                raise OSError(errno.EPERM, "denied mid-rewrite")
        return real_symlink(target, dst, *args, **kwargs)

    monkeypatch.setattr(model_mover.os, "symlink", fail_second_rewrite_link)
    with pytest.raises(HTTPException) as exc2:
        asyncio.run(
            model_mover.move_local_model_response(
                str(src_rollback), str(folder_b), leave_symlink = False
            )
        )
    assert exc2.value.status_code == 400
    assert src_rollback.is_dir()
    assert not (folder_b / "rollback-same-dir").exists()
    assert os.readlink(src_rollback / "internal_abs.bin") == abs_b
    assert os.readlink(src_rollback / "external_rel.bin") == rel_b
    assert (src_rollback / "internal_abs.bin").read_bytes() == b"internal-payload"
    assert (src_rollback / "external_rel.bin").read_bytes() == b"external-payload"
    assert not any(p.name.startswith(MOVE_STAGING_PREFIX) for p in src_rollback.iterdir())
    assert not any(p.name.startswith(MOVE_STAGING_PREFIX) for p in folder_b.iterdir())


def test_move_gguf_preserves_mmproj_when_sibling_inspection_fails(move_env, monkeypatch):
    folder_a = move_env["folder_a"]
    folder_b = move_env["folder_b"]

    moving = folder_a / "vlm-Q4_K_M.gguf"
    sibling = folder_a / "vlm-Q8_0.gguf"
    mmproj = folder_a / "mmproj-vlm-F16.gguf"
    moving.write_bytes(b"q4-payload")
    sibling.write_bytes(b"q8-payload")
    mmproj.write_bytes(b"mmproj-payload")
    move_env["rows"].append(_row(moving, "custom"))

    def inspect_companion(path: str, **kwargs):
        name = Path(path).name
        if name == moving.name:
            return str(mmproj)
        if name == sibling.name:
            raise OSError(errno.EACCES, "unreadable sibling")
        return None

    monkeypatch.setattr(move_plan, "detect_mmproj_file", inspect_companion)
    res = asyncio.run(model_mover.move_local_model_response(str(moving), str(folder_b)))
    assert res.status == "moved"
    assert (folder_b / moving.name).read_bytes() == b"q4-payload"
    assert (folder_b / mmproj.name).read_bytes() == b"mmproj-payload"
    assert sibling.read_bytes() == b"q8-payload"
    assert mmproj.read_bytes() == b"mmproj-payload"

    real_iterdir = Path.iterdir

    def iterdir_denied(self):
        if self == folder_a:
            raise PermissionError(errno.EACCES, "folder unreadable")
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", iterdir_denied)
    assert move_plan._companion_used_by_sibling_gguf(mmproj, (moving,)) is True


@pytest.mark.parametrize("hf_cache", [False, True])
def test_move_aborts_on_unreadable_subtree(move_env, monkeypatch, hf_cache):
    dst = move_env["folder_b"]
    if hf_cache:
        src, _ = _write_hf_repo(move_env["hf_cache"], "models--org--demo")
        nested = src / "snapshots" / "rev1"
    else:
        src = move_env["folder_a"] / "demo"
        nested = src / "weights"
        nested.mkdir(parents = True)
    payload = nested / "part.bin"
    payload.write_bytes(b"part")
    scandir = os.scandir

    def fail_once(path):
        if path == nested or path == str(nested):
            monkeypatch.setattr(os, "scandir", scandir)
            raise OSError(errno.EIO, "temporary read error")
        return scandir(path)

    monkeypatch.setattr(os, "scandir", fail_once)
    stage = move_cache._stage_hf_repo_blocking if hf_cache else move_storage._stage_dir_blocking
    with pytest.raises(OSError, match = "temporary read error"):
        stage(src, dst)
    assert payload.read_bytes() == b"part"
    assert not list(dst.iterdir())


@pytest.mark.parametrize("relative", [".", "blobs", "snapshots"])
def test_peer_stat_failure_disables_blob_cleanup(move_env, monkeypatch, relative):
    hub = move_env["hf_cache"]
    peer, _ = _write_hf_repo(hub, "models--org--peer")
    denied = peer / relative
    real_stat = Path.stat
    real_is_dir = Path.is_dir

    def stat(path, *args, **kwargs):
        if path == denied:
            raise PermissionError(errno.EACCES, "unreadable peer")
        return real_stat(path, *args, **kwargs)

    # Python 3.14 returns False for inaccessible directories.
    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr(Path, "is_dir", lambda p: p != denied and real_is_dir(p))
    assert move_cache._collect_other_hub_inodes(hub / "models--org--demo") is None


@pytest.mark.parametrize("cross_device", [False, True])
def test_move_quant_directory_keeps_shared_projector(move_env, monkeypatch, cross_device):
    from utils.models.model_config import detect_mmproj_file

    root = move_env["folder_a"]
    dst = move_env["folder_b"]
    src = root / "Q4_K_M"
    src.mkdir()
    for index in (1, 2):
        weight = src / f"demo-Q4_K_M-{index:05d}-of-00002.gguf"
        weight.write_bytes(b"weights")
    projector = root / "mmproj-demo-F16.gguf"
    projector.write_bytes(b"projector")
    assert detect_mmproj_file(str(weight), search_root = str(root)) == str(projector)
    move_env["rows"].append(_row(src, "custom"))
    if cross_device:
        publish = move_storage._publish_dir_no_replace

        def force_exdev(source, destination):
            if source == src:
                raise OSError(errno.EXDEV, "cross-device")
            return publish(source, destination)

        monkeypatch.setattr(move_storage, "_publish_dir_no_replace", force_exdev)

    asyncio.run(model_mover.move_local_model_response(str(src), str(dst)))
    moved = dst / src.name / weight.name
    assert moved.read_bytes() == b"weights"
    assert detect_mmproj_file(str(moved), search_root = str(dst)) == str(dst / projector.name)
    assert (dst / projector.name).read_bytes() == projector.read_bytes()


def test_move_quant_directory_preserves_conflicting_projector(move_env):
    root = move_env["folder_a"]
    dst = move_env["folder_b"]
    src = root / "Q4_K_M"
    src.mkdir()
    weight = src / "demo-Q4_K_M.gguf"
    weight.write_bytes(b"weights")
    projector = root / "mmproj-demo-F16.gguf"
    projector.write_bytes(b"projector")
    conflict = dst / projector.name
    conflict.write_bytes(b"other")
    move_env["rows"].append(_row(src, "custom"))

    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(src), str(dst)))
    assert exc.value.status_code == 409
    assert conflict.read_bytes() == b"other"
    assert weight.read_bytes() == b"weights"
    assert not (dst / src.name).exists()


def test_move_loose_weight_preserves_quant_directory_projector(move_env):
    root, dst = move_env["folder_a"], move_env["folder_b"]
    weight = root / "demo-Q4_K_M.gguf"
    weight.write_bytes(b"weights")
    sibling = root / "Q8_0" / "demo-Q8_0.gguf"
    sibling.parent.mkdir()
    sibling.write_bytes(b"other")
    projector = root / "mmproj-demo-F16.gguf"
    projector.write_bytes(b"shared")
    move_env["rows"].append(_row(weight, "custom"))

    asyncio.run(model_mover.move_local_model_response(str(weight), str(dst)))
    assert (dst / projector.name).read_bytes() == b"shared"
    assert move_plan.detect_mmproj_file(str(sibling), search_root = str(root)) == str(projector)


def test_move_keeps_symlinked_projector_filename(move_env):
    root, dst = move_env["folder_a"], move_env["folder_b"]
    weight = root / "demo-Q4_K_M.gguf"
    weight.write_bytes(b"weights")
    blob = root.parent / "deadbeef"
    blob.write_bytes(b"shared")
    projector = root / "mmproj-demo-F16.gguf"
    projector.symlink_to(blob)
    move_env["rows"].append(_row(weight, "custom"))

    asyncio.run(model_mover.move_local_model_response(str(weight), str(dst)))
    assert move_plan.detect_mmproj_file(str(dst / weight.name)) == str(dst / projector.name)
    assert (dst / projector.name).read_bytes() == projector.read_bytes()


def test_move_relative_symlink_shard(move_env):
    root, dst = move_env["folder_a"], move_env["folder_b"]
    src = root / "quant"
    src.mkdir()
    first = src / "demo-00001-of-00002.gguf"
    second = src / "demo-00002-of-00002.gguf"
    first.write_bytes(b"first")
    blob = root / "part2"
    blob.write_bytes(b"second")
    second.symlink_to("../part2")
    move_env["rows"].append(_row(first, "custom"))

    asyncio.run(model_mover.move_local_model_response(str(first), str(dst)))
    assert (dst / first.name).read_bytes() == b"first"
    assert (dst / second.name).read_bytes() == blob.read_bytes()


def test_move_removes_partial_staging_file(move_env, monkeypatch):
    root, dst = move_env["folder_a"], move_env["folder_b"]
    src = root / "model.gguf"
    src.write_bytes(b"weights")

    def fail_copy(source, target):
        target.write_bytes(b"partial")
        raise OSError(errno.ENOSPC, "full")

    monkeypatch.setattr(move_storage.shutil, "copy2", fail_copy)
    with pytest.raises(OSError, match = "full"):
        move_storage._stage_files_blocking(((src, dst / src.name),), dst)
    assert not list(dst.iterdir())
    assert src.read_bytes() == b"weights"


def test_move_hf_snapshot_preserves_unrelated_weights(move_env):
    hub = move_env["hf_cache"]
    local = hub / "local-model" / "model.safetensors"
    local.parent.mkdir()
    local.write_bytes(b"local")
    repo, _ = _write_hf_repo(hub, "models--org--demo", external_blob_path = local)
    move_env["rows"].append(_row(repo, "hf_cache", model_id = "org/demo"))
    dst = move_env["folder_b"]
    asyncio.run(model_mover.move_local_model_response(str(repo), str(dst)))
    assert local.read_bytes() == b"local"
    assert (dst / repo.name / "snapshots" / "rev1" / local.name).read_bytes() == b"local"


def test_move_hf_rebases_component_directory_alias(move_env):
    repo, _ = _write_hf_repo(move_env["hf_cache"], "models--org--demo")
    snap = repo / "snapshots" / "rev1"
    component = snap / "encoder"
    component.mkdir()
    (component / "config.json").write_bytes(b"{}")
    (snap / "alias").symlink_to(component, target_is_directory = True)
    move_env["rows"].append(_row(repo, "hf_cache", model_id = "org/demo"))
    dst = move_env["folder_b"]
    asyncio.run(model_mover.move_local_model_response(str(repo), str(dst)))
    alias = dst / repo.name / "snapshots" / "rev1" / "alias"
    assert (alias / "config.json").read_bytes() == b"{}"
    assert not list(repo.parent.glob(".unsloth-move-*"))
    assert not list((move_env["tmp_path"] / ".model-moves").glob("*.json"))


@pytest.mark.skipif(os.name == "nt", reason = "POSIX permission bits")
@pytest.mark.parametrize("hf_cache", [False, True])
def test_stage_preserves_private_directory_modes(move_env, hf_cache):
    dst = move_env["folder_b"]
    if hf_cache:
        src, _ = _write_hf_repo(move_env["hf_cache"], "models--org--demo")
        sub = Path("snapshots/rev1")
    else:
        src = move_env["folder_a"] / "demo"
        sub = Path("nested")
        (src / sub).mkdir(parents = True)
    src.chmod(0o700)
    (src / sub).chmod(0o750)
    if hf_cache:
        staged = move_cache._stage_hf_repo_blocking(src, dst)[0]
    else:
        staged = move_storage._stage_dir_blocking(src, dst)
    assert staged.stat().st_mode & 0o777 == 0o700
    assert (staged / sub).stat().st_mode & 0o777 == 0o750


def test_move_hf_sweeps_verified_shared_store_blob(move_env):
    hub = move_env["hf_cache"]
    repo, blob = _write_hf_repo(hub, "models--org--demo")
    store = hub / "blobs"
    key = "a" * 64
    payload = store / key[:2] / key
    payload.parent.mkdir(parents = True)
    (store / ".huggingface-shared-blobs").write_text("1\n")
    blob.replace(payload)
    payload.with_name(key + ".refs").write_text(f"{repo.name}/blobs/{blob.name}\n")
    blob.symlink_to(os.path.relpath(payload, blob.parent))
    move_env["rows"].append(_row(repo, "hf_cache", model_id = "org/demo"))
    dst = move_env["folder_b"]
    asyncio.run(model_mover.move_local_model_response(str(repo), str(dst)))
    assert (dst / repo.name / "blobs" / blob.name).read_bytes() == b"weights-payload"
    assert payload.exists() == (deletion.shared_blob_target is None)


@pytest.mark.parametrize("move_base", [False, True])
def test_move_refuses_to_separate_loose_lora_from_local_base(move_env, move_base):
    import struct

    from utils.models.gguf_lora import resolve_gguf_lora

    src, dst = move_env["folder_a"], move_env["folder_b"]
    base = src / "demo.gguf"
    base.write_bytes(b"base")
    adapter = src / "tuned.gguf"
    keys = {b"general.type": b"adapter", b"adapter.unsloth.base_gguf": base.name.encode()}
    with adapter.open("wb") as stream:
        stream.write(struct.pack("<4sIQQ", b"GGUF", 3, 0, len(keys)))
        for key, value in keys.items():
            stream.write(
                struct.pack("<Q", len(key)) + key + struct.pack("<IQ", 8, len(value)) + value
            )
    selected = base if move_base else adapter
    move_env["rows"].append(_row(selected, "custom"))
    assert resolve_gguf_lora(adapter).base_gguf == str(base)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(selected), str(dst)))
    assert exc.value.status_code == 409
    assert resolve_gguf_lora(adapter).base_gguf == str(base)
    assert not (dst / adapter.name).exists()


@pytest.mark.parametrize("gguf", [True, False])
def test_move_cache_management_only_row(move_env, monkeypatch, gguf):
    from hub.services.models import cache_inventory

    hub, dst = move_env["hf_cache"], move_env["folder_b"]
    repo, _ = _write_hf_repo(hub, "models--org--speech")
    row = {"repo_id": "org/speech", "cache_path": str(repo)}

    async def models():
        return {"cached": [] if gguf else [row]}

    async def variants():
        return {"cached": [row] if gguf else []}

    monkeypatch.setattr(cache_inventory, "list_cached_models_response", models)
    monkeypatch.setattr(cache_inventory, "list_cached_gguf_response", variants)
    unlisted, _ = _write_hf_repo(hub, "models--org--other")
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(unlisted), str(dst)))
    assert exc.value.status_code == 404
    asyncio.run(model_mover.move_local_model_response(str(repo), str(dst)))
    assert (dst / repo.name / "snapshots" / "rev1" / "model.safetensors").is_file()


def test_move_preserves_snapshot_selection(move_env):
    from hub.utils.hf_cache_state import latest_snapshot_dir

    src, _ = _write_hf_repo(move_env["hf_cache"], "models--org--demo")
    snapshots = src / "snapshots"
    (snapshots / "rev2").mkdir()
    first, second = snapshots.iterdir()
    os.utime(first, (200000, 200000))
    os.utime(second, (100000, 100000))
    staged = move_cache._stage_hf_repo_blocking(src, move_env["folder_b"])[0]
    assert latest_snapshot_dir(staged).name == latest_snapshot_dir(src).name
    assert (staged / "snapshots" / first.name).stat().st_mtime == first.stat().st_mtime


@pytest.mark.parametrize("variant", [None, "Q4_K_M"])
@pytest.mark.parametrize("cancelled", [True, False])
def test_move_preserves_interrupted_download_state(move_env, monkeypatch, variant, cancelled):
    from hub.utils import download_manifest, state_dir

    hub, dst = move_env["hf_cache"], move_env["folder_b"]
    monkeypatch.setattr(state_dir, "cache_root", lambda: move_env["tmp_path"] / "state")
    repo, _ = _write_hf_repo(hub, "models--org--demo")
    move_env["rows"].append(_row(repo, "hf_cache", model_id = "org/demo"))
    if cancelled:
        assert download_manifest.write_cancel_marker("model", "org/demo", variant, hub_cache = hub)
    else:
        assert download_manifest.write_manifest(
            "model",
            "org/demo",
            variant,
            [download_manifest.ExpectedFile("model.safetensors", 1000)],
            hub_cache = hub,
        )
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(repo), str(dst)))
    assert exc.value.status_code == 409
    assert repo.is_dir() and not (dst / repo.name).exists()


@pytest.mark.parametrize(
    "engine, model, repo",
    [
        ("transformers", "small", "unsloth/whisper-small"),
        ("gguf", "small", "unslothai/whisper-small-GGUF"),
        ("mtmd", "qwen3-asr-0.6b", "unslothai/Qwen3-ASR-0.6B-GGUF"),
    ],
)
def test_move_guards_dictation_aliases(monkeypatch, engine, model, repo):
    from types import SimpleNamespace
    from core.inference import stt_registry

    monkeypatch.setattr(
        stt_registry,
        "sidecar_for",
        lambda name: SimpleNamespace(
            loaded_model = model if name == engine else None,
            loading_model = None,
        ),
    )
    assert model_mover._stt_blocks_move(repo)
    assert not model_mover._stt_blocks_move("other/model")


def test_move_guards_every_resident_stt_engine(monkeypatch):
    from types import SimpleNamespace
    from core.inference import stt_registry

    models_by_engine = {
        "transformers": "small",
        "mtmd": "qwen3-asr-0.6b",
    }
    monkeypatch.setattr(
        stt_registry,
        "sidecar_for",
        lambda name: SimpleNamespace(
            loaded_model = models_by_engine.get(name),
            loading_model = None,
        ),
    )
    assert model_mover._stt_blocks_move("unsloth/whisper-small")
    assert model_mover._stt_blocks_move("unslothai/Qwen3-ASR-0.6B-GGUF")
    assert not model_mover._stt_blocks_move("other/model")


@pytest.mark.parametrize("kind", ["decision", "embedder"])
def test_cache_bound_models_need_a_compatibility_link(move_env, monkeypatch, kind):
    from utils import hf_cache_settings, hidden_models
    from utils.utils import _hf_cache_roots

    hub, dst = move_env["hf_cache"], move_env["folder_b"]
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: str(hub))
    repo_id = (
        next(iter(hidden_models.decision_api_repo_ids())) if kind == "decision" else "org/embedding"
    )
    monkeypatch.setattr(hidden_models, "is_selected_embedder", lambda repo: repo == "org/embedding")
    assert dst not in _hf_cache_roots()
    repo, _ = _write_hf_repo(hub, "models--" + repo_id.replace("/", "--"))
    move_env["rows"].append(_row(repo, "hf_cache", model_id = repo_id))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(repo), str(dst)))
    assert exc.value.status_code == 409
    asyncio.run(model_mover.move_local_model_response(str(repo), str(dst), leave_symlink = True))
    assert (repo / "snapshots" / "rev1" / "model.safetensors").read_bytes() == b"weights-payload"


@pytest.mark.parametrize("expert", ["high", "low"])
def test_move_both_video_experts(move_env, expert):
    src, dst = move_env["folder_a"], move_env["folder_b"]
    files = {key: src / f"Wan2.2-A14B-{key}_noise-Q4_K_M.gguf" for key in ("high", "low")}
    for key, path in files.items():
        path.write_bytes(key.encode())
    move_env["rows"].append(_row(files[expert], "custom"))
    asyncio.run(model_mover.move_local_model_response(str(files[expert]), str(dst)))
    for key, path in files.items():
        assert (dst / path.name).read_bytes() == key.encode()
        assert not path.exists()


@pytest.mark.skipif(os.name == "nt", reason = "POSIX permission bits")
def test_private_weights_stay_private_during_copy(move_env, monkeypatch):
    src = move_env["folder_a"] / "private.gguf"
    src.write_bytes(b"weights")
    src.chmod(0o600)
    dst = move_env["folder_b"]
    real_copy = move_storage.shutil.copyfile
    modes = []

    def observe(*args, **kwargs):
        target = real_copy(*args, **kwargs)
        modes.append(Path(target).stat().st_mode & 0o777)
        return target

    monkeypatch.setattr(move_storage.shutil, "copyfile", observe)
    move_storage._stage_files_blocking(((src, dst / src.name),), dst)
    assert modes == [0o600]


def test_hidden_speech_cache_requires_inventory_link(move_env):
    from hub.utils.hf_cache_state import hf_cache_roots

    hub, dst = move_env["hf_cache"], move_env["folder_b"]
    repo, _ = _write_hf_repo(hub, "models--unsloth--whisper-small")
    row = _row(repo, "hf_cache", model_id = "unsloth/whisper-small")
    move_env["rows"].append(row)
    assert not local_inventory._filter_hidden_models([row])
    assert dst not in hf_cache_roots()
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(repo), str(dst)))
    assert exc.value.status_code == 409
    assert repo.is_dir()


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_move_keeps_shared_speculative_drafter(move_env, directory, split):
    from utils.models.model_config import detect_mtp_file

    root, dst = move_env["folder_a"], move_env["folder_b"]
    parent = root / "Q4_K_M" if directory else root
    parent.mkdir(exist_ok = True)
    weight = parent / "model-Q4_K_M.gguf"
    weight.write_bytes(b"weights")
    sibling = root / "model-Q8_0.gguf"
    sibling.write_bytes(b"other")
    names = (
        ["mtp-model.gguf"] if not split else [f"mtp-model-0000{i}-of-00002.gguf" for i in (1, 2)]
    )
    for name in names:
        (root / name).write_bytes(b"draft")
    assert detect_mtp_file(str(weight), search_root = str(root)) == str(root / names[0])
    selected = parent if directory else weight
    move_env["rows"].append(_row(selected, "custom"))
    asyncio.run(model_mover.move_local_model_response(str(selected), str(dst)))
    moved = dst / weight.relative_to(root)
    assert detect_mtp_file(str(moved), search_root = str(dst)) == str(dst / names[0])
    assert detect_mtp_file(str(sibling)) == str(root / names[0])
    for name in names:
        assert (dst / name).read_bytes() == b"draft"


def test_moved_cache_gguf_opens_as_local_media(move_env):
    from core.inference.media_model_index import _loader_can_open

    repo, _ = _write_hf_repo(move_env["hf_cache"], "models--org--video")
    filename = "Wan2.1-Q4_K_M.gguf"
    (repo / "snapshots" / "rev1" / "model.safetensors").rename(
        repo / "snapshots" / "rev1" / filename
    )
    move_env["rows"].append(_row(repo, "hf_cache", model_id = "org/video"))
    dst = move_env["folder_b"]
    asyncio.run(model_mover.move_local_model_response(str(repo), str(dst)))
    snapshot = dst / repo.name / "snapshots" / "rev1"
    assert _loader_can_open(str(snapshot), filename)
    assert (snapshot / filename).read_bytes() == b"weights-payload"


def test_shared_pipeline_assets_require_cache_link(move_env, monkeypatch):
    from hub.services.models import companion_cleanup

    repo, _ = _write_hf_repo(move_env["hf_cache"], "models--org--pipeline")
    move_env["rows"].append(_row(repo, "hf_cache", model_id = "org/pipeline"))
    monkeypatch.setattr(companion_cleanup, "companion_dependents", lambda *a, **kw: ["org/video"])
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(repo), str(move_env["folder_b"])))
    assert exc.value.status_code == 409
    assert repo.is_dir()


def test_move_rejects_destination_that_is_a_model(move_env):
    src = move_env["folder_a"] / "model"
    dst = move_env["folder_b"]
    src.mkdir()
    for path in (src, dst):
        (path / "config.json").write_text("{}")
        (path / "model.safetensors").write_bytes(b"weights")
    assert local_inventory.nested_scan_roots(dst) == []
    move_env["rows"].append(_row(src, "custom"))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(src), str(dst)))
    assert exc.value.status_code == 400
    assert src.is_dir()


def test_cancelled_move_holds_gates_until_commit_worker_finishes(move_env, monkeypatch):
    from core.inference import llama_keepwarm, stt_registry

    src = move_env["folder_a"] / "model"
    src.mkdir()
    move_env["rows"].append(_row(src, "custom"))
    entered, release = threading.Event(), threading.Event()
    publish = move_storage._publish_dir_no_replace
    locked = []

    def delayed_publish(source, target):
        entered.set()
        assert release.wait(10)
        locked.append(
            all(
                lock.locked()
                for lock in (
                    llama_keepwarm._load_lock,
                    account_access.media_load_lock,
                    stt_registry._load_lock,
                )
            )
        )
        publish(source, target)

    monkeypatch.setattr(move_storage, "_publish_dir_no_replace", delayed_publish)

    async def run():
        task = asyncio.create_task(
            model_mover.move_local_model_response(str(src), str(move_env["folder_b"]))
        )
        assert await asyncio.to_thread(entered.wait, 10)
        task.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert locked == [True]


def test_move_keeps_trained_head_settings(move_env):
    from core.inference.llama_cpp import _trained_drafter_sidecar

    src, dst = move_env["folder_a"], move_env["folder_b"]
    weight = src / "trained.gguf"
    weight.write_bytes(b"weights")
    (src / "drafter.json").write_text(
        '{"strategy":"mtp","ggufs":["trained.gguf"],"mtp_trained":true,"draft_steps":8}'
    )
    move_env["rows"].append(_row(weight, "custom"))
    assert _trained_drafter_sidecar(str(weight)) == (None, True, 8)
    asyncio.run(model_mover.move_local_model_response(str(weight), str(dst)))
    assert _trained_drafter_sidecar(str(dst / weight.name)) == (None, True, 8)


def test_engram_tables_must_remain_discoverable(move_env, monkeypatch):
    from core.inference import engram_tables
    from hub.utils import hf_cache_state

    hub, dst = move_env["hf_cache"], move_env["folder_b"]
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda: [hub])
    repo, _ = _write_hf_repo(hub, "models--org--demo")
    snap = repo / "snapshots" / "rev1"
    (snap / "demo.gguf").write_bytes(b"weights")
    (snap / "engram").mkdir()
    table = snap / "engram" / "demo-engram-Q8_0.gguf"
    table.write_bytes(b"table")
    move_env["rows"].append(_row(repo, "hf_cache", model_id = "org/demo"))
    assert table in engram_tables.cached_engram_tables(snap)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(repo), str(dst)))
    assert exc.value.status_code == 409
    asyncio.run(model_mover.move_local_model_response(str(repo), str(dst), leave_symlink = True))
    assert snap in engram_tables.repo_snapshots("org/demo")
    assert table.read_bytes() == b"table"


def test_move_holds_exclusive_repository_ownership(move_env, monkeypatch):
    from hub.utils.download_registry import DownloadRegistry

    registry = DownloadRegistry()
    monkeypatch.setattr(downloads, "registry", registry)
    repo, _ = _write_hf_repo(move_env["hf_cache"], "models--org--demo")
    move_env["rows"].append(_row(repo, "hf_cache", model_id = "org/demo"))
    stage = move_cache._stage_hf_repo_blocking
    claims = []

    def during_move(*args):
        claims.append(registry.begin_delete("org/demo"))
        return stage(*args)

    monkeypatch.setattr(move_cache, "_stage_hf_repo_blocking", during_move)
    asyncio.run(model_mover.move_local_model_response(str(repo), str(move_env["folder_b"])))
    assert claims == [False]
    assert registry.begin_delete("org/demo")


def test_move_refuses_to_split_audio_package(move_env, monkeypatch):
    import json

    from core.inference import audio_cpp_models

    specs = json.loads(
        (Path(__file__).parent / "fixtures/audio_cpp_package_specs.json").read_text()
    )
    monkeypatch.setattr(audio_cpp_models, "runtime_specs", lambda: specs)
    src, dst = move_env["folder_a"], move_env["folder_b"]
    for name in ("backbone-ptq.gguf", "zac-keep2.gguf", "spk-encoder.gguf"):
        (src / name).write_bytes(b"weights")
    weight = src / "backbone-ptq.gguf"
    assert audio_cpp_models._local_package_complete(specs["zonos3"], str(weight))
    move_env["rows"].append(_row(weight, "custom"))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(weight), str(dst)))
    assert exc.value.status_code == 409
    assert audio_cpp_models._local_package_complete(specs["zonos3"], str(weight))


def test_move_peft_with_internal_absolute_base_requires_link(move_env):
    import json

    from utils.models.model_config import get_base_model_from_lora

    src, dst = move_env["folder_a"] / "adapter", move_env["folder_b"]
    base = src / "base"
    base.mkdir(parents = True)
    (base / "weights.safetensors").write_bytes(b"base")
    (src / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": str(base)}))
    move_env["rows"].append(_row(src, "custom"))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(src), str(dst)))
    assert exc.value.status_code == 409
    asyncio.run(model_mover.move_local_model_response(str(src), str(dst), leave_symlink = True))
    assert Path(get_base_model_from_lora(str(dst / src.name))).is_dir()


@pytest.mark.parametrize("kind", ["hf_cache", "dir", "files"])
def test_requested_alias_failure_restores_the_whole_move(move_env, monkeypatch, kind):
    root, dst = move_env["folder_a"], move_env["folder_b"]
    if kind == "hf_cache":
        src, _ = _write_hf_repo(move_env["hf_cache"], "models--org--demo")
        row = _row(src, "hf_cache", model_id = "org/demo")
        contents = [src / "snapshots" / "rev1" / "model.safetensors"]
    elif kind == "dir":
        src = root / "demo"
        src.mkdir()
        contents = [src / "weights.bin"]
        contents[0].write_bytes(b"weights")
        (src / "link").symlink_to(contents[0])
        row = _row(src, "custom")
    else:
        contents = [root / f"demo-0000{i}-of-00002.gguf" for i in (1, 2)]
        for item in contents:
            item.write_bytes(item.name.encode())
        src = contents[0]
        row = _row(src, "custom")
    move_env["rows"].append(row)
    expected = {path: path.read_bytes() for path in contents}
    fail_at = contents[-1] if kind == "files" else src
    original = os.symlink

    def fail_final_link(target, link, **kwargs):
        if Path(link) == fail_at:
            raise PermissionError(errno.EPERM, "cannot create link")
        original(target, link, **kwargs)

    monkeypatch.setattr(os, "symlink", fail_final_link)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(src), str(dst), leave_symlink = True))
    assert exc.value.status_code == 409
    assert not src.is_symlink()
    assert {path: path.read_bytes() for path in contents} == expected
    assert not list(dst.iterdir())
    assert not any(p.name.startswith(".unsloth-move-") for p in src.parent.iterdir())
    if kind == "dir":
        assert os.readlink(src / "link") == str(contents[0])


def test_changed_source_cancels_staged_move(move_env, monkeypatch):
    src, blob = _write_hf_repo(move_env["hf_cache"], "models--org--demo")
    move_env["rows"].append(_row(src, "hf_cache", model_id = "org/demo"))
    dst = move_env["folder_b"]
    stage = move_cache._stage_hf_repo_blocking

    def change_during_copy(*args):
        result = stage(*args)
        blob.write_bytes(b"replaced while copying")
        return result

    monkeypatch.setattr(move_cache, "_stage_hf_repo_blocking", change_during_copy)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(src), str(dst)))
    assert exc.value.status_code == 409
    assert blob.read_bytes() == b"replaced while copying"
    assert not list(dst.iterdir())


def test_short_copy_cannot_replace_the_source(move_env, monkeypatch):
    src, blob = _write_hf_repo(move_env["hf_cache"], "models--org--demo")
    move_env["rows"].append(_row(src, "hf_cache", model_id = "org/demo"))
    dst = move_env["folder_b"]
    monkeypatch.setattr(move_storage.shutil, "copy2", lambda src, dst: dst.write_bytes(b"x"))
    with pytest.raises(HTTPException):
        asyncio.run(model_mover.move_local_model_response(str(src), str(dst)))
    assert blob.read_bytes() == b"weights-payload"
    assert not list(dst.iterdir())


def test_reservations_exclude_ancestor_and_descendant_moves(tmp_path):
    model = tmp_path / "model"
    child = model / "weights.gguf"
    for first, second in ((model, child), (child, model)):
        with model_mover._reserve_move_paths([first]):
            with pytest.raises(HTTPException) as exc, model_mover._reserve_move_paths([second]):
                pytest.fail("conflicting reservation")
            assert exc.value.status_code == 409
            with model_mover._reserve_move_paths([tmp_path / "model2"]):
                pass


@pytest.mark.parametrize("fail_staged", [True, False])
def test_second_shard_exdev_rolls_back_before_staging(move_env, monkeypatch, fail_staged):
    root, dst = move_env["folder_a"], move_env["folder_b"]
    shards = [root / f"demo-0000{i}-of-00002.gguf" for i in (1, 2)]
    for path in shards:
        path.write_bytes(path.name.encode())
    move_env["rows"].append(_row(shards[0], "custom"))
    publish = move_storage._publish_file_no_replace
    attempts = []

    def interrupt_second(src, target):
        attempts.append(target.name)
        if len(attempts) == 2:
            assert shards[0].samefile(dst / shards[0].name)
            raise OSError(errno.EXDEV, "cross-device link")
        if len(attempts) == 3:
            assert all(path.exists() for path in shards)
            assert not (dst / shards[0].name).exists()
        if len(attempts) == 4 and fail_staged:
            raise OSError(errno.ENOSPC, "disk full")
        publish(src, target)

    monkeypatch.setattr(move_storage, "_publish_file_no_replace", interrupt_second)
    request = model_mover.move_local_model_response(str(shards[0]), str(dst))
    if fail_staged:
        with pytest.raises(HTTPException) as exc:
            asyncio.run(request)
        assert exc.value.status_code == 500
    else:
        asyncio.run(request)
    assert attempts == [path.name for path in shards] * 2
    kept, empty = (root, dst) if fail_staged else (dst, root)
    assert not list(empty.iterdir())
    assert {path.name: path.read_bytes() for path in kept.iterdir()} == {
        path.name: path.name.encode() for path in shards
    }


def test_reused_projector_must_still_match_at_commit(move_env, monkeypatch):
    root, dst = move_env["folder_a"], move_env["folder_b"]
    src = root / "Q4_K_M"
    src.mkdir()
    weight = src / "demo-Q4_K_M.gguf"
    weight.write_bytes(b"weights")
    projector = root / "mmproj-demo-F16.gguf"
    existing = dst / projector.name
    for path in (projector, existing):
        path.write_bytes(b"projector")
    move_env["rows"].append(_row(src, "custom"))
    stage = move_transaction.MoveTransaction.stage

    def replace_existing(transaction):
        stage(transaction)
        existing.write_bytes(b"other model")

    monkeypatch.setattr(move_transaction.MoveTransaction, "stage", replace_existing)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(src), str(dst)))
    assert exc.value.status_code == 409
    assert weight.read_bytes() == b"weights"
    assert existing.read_bytes() == b"other model"
    assert not (dst / src.name).exists()


def test_rebase_symlink_resolves_intermediate_symlinks_before_dotdot(tmp_path):
    store = tmp_path / "store"
    subdir = store / "subdir"
    subdir.mkdir(parents = True)
    external = store / "weights.safetensors"
    external.write_bytes(b"real-weights")

    src = tmp_path / "folder_a" / "model"
    src.mkdir(parents = True)
    (src / "shared").symlink_to(subdir)
    link = src / "model.safetensors"
    link.symlink_to("shared/../weights.safetensors")

    dst = tmp_path / "folder_b" / "model"
    rebased, resolved = move_storage._rebased_symlink_target(
        link, src.resolve(), dst / "model.safetensors", dst
    )
    assert resolved == external.resolve()
    assert rebased == str(external.resolve())

    # Internal symlink continues to rebase inside destination.
    internal_dir = src / "nested"
    internal_dir.mkdir()
    (internal_dir / "config.json").write_text("{}")
    internal_link = src / "cfg-link.json"
    internal_link.symlink_to("nested/config.json")
    rebased_internal, _ = move_storage._rebased_symlink_target(
        internal_link, src.resolve(), dst / "cfg-link.json", dst
    )
    assert rebased_internal == "nested/config.json"


def test_move_rekeys_server_side_auto_switch_overrides(move_env, tmp_path, monkeypatch):
    from storage import studio_db
    from utils import openai_auto_switch_settings as settings

    db_file = tmp_path / "studio.db"
    monkeypatch.setattr("utils.paths.studio_db_path", lambda: db_file)
    monkeypatch.setattr(studio_db, "studio_db_path", lambda: db_file)
    settings._invalidate(settings.MODEL_OVERRIDES_SETTING_KEY, settings.current_account())

    src_dir = move_env["folder_a"] / "local-model"
    src_dir.mkdir()
    weight = src_dir / "demo-Q4_K_M.gguf"
    weight.write_bytes(b"weights")
    move_env["rows"].append(_row(weight, "custom"))

    settings.set_model_override(str(weight), max_seq_length = 32768)
    settings.set_model_override(f"{weight}:Q4_K_M", max_seq_length = 16384)
    sibling_key = f"{weight}2"
    settings.set_model_override(sibling_key, max_seq_length = 8192)

    asyncio.run(model_mover.move_local_model_response(str(weight), str(move_env["folder_b"])))
    dst_weight = move_env["folder_b"] / weight.name

    assert settings.get_model_override(str(weight)) == {}
    assert settings.resolve_override_for_load(str(dst_weight))[1]["max_seq_length"] == 32768
    assert (
        settings.resolve_override_for_load(str(dst_weight), variant = "Q4_K_M")[1]["max_seq_length"]
        == 16384
    )
    assert settings.get_model_override(sibling_key)["max_seq_length"] == 8192

    # Directory moves also rekey descendant override keys.
    dir_src = move_env["folder_a"] / "bundle"
    dir_src.mkdir()
    desc_weight = dir_src / "child-Q4_K_M.gguf"
    desc_weight.write_bytes(b"child")
    move_env["rows"].append(_row(dir_src, "custom"))
    settings.set_model_override(str(desc_weight), max_seq_length = 24576)
    settings.set_model_override(f"{desc_weight}:Q4_K_M", max_seq_length = 12288)
    asyncio.run(model_mover.move_local_model_response(str(dir_src), str(move_env["folder_b"])))
    dst_child = move_env["folder_b"] / "bundle" / "child-Q4_K_M.gguf"
    assert settings.get_model_override(str(desc_weight)) == {}
    assert settings.resolve_override_for_load(str(dst_child))[1]["max_seq_length"] == 24576
    assert (
        settings.resolve_override_for_load(str(dst_child), variant = "Q4_K_M")[1]["max_seq_length"]
        == 12288
    )


def test_move_rejects_comfy_dit_when_destination_loses_encoders(move_env):
    comfy_root = move_env["folder_a"]
    dit_dir = comfy_root / "models" / "diffusion_models"
    enc_dir = comfy_root / "models" / "text_encoders"
    dit_dir.mkdir(parents = True)
    enc_dir.mkdir(parents = True)
    dit = dit_dir / "flux-dev.safetensors"
    dit.write_bytes(b"dit")
    (enc_dir / "t5xxl.safetensors").write_bytes(b"enc")
    move_env["rows"].append(_row(dit, "custom"))

    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(dit), str(move_env["folder_b"])))
    assert exc.value.status_code == 409
    assert dit.exists()
    assert not (move_env["folder_b"] / dit.name).exists()

    # Allowing a compatibility symlink keeps the encoder association intact.
    result = asyncio.run(
        model_mover.move_local_model_response(
            str(dit), str(move_env["folder_b"]), leave_symlink = True
        )
    )
    assert result.symlink_created is True
    assert dit.is_symlink()
    assert (move_env["folder_b"] / dit.name).is_file()


def test_move_preserves_discoverable_name_of_symlinked_drafter(move_env):
    from utils.models.model_config import detect_mtp_file

    root, dst = move_env["folder_a"], move_env["folder_b"]
    shared = move_env["folder_a"].parent / "shared"
    shared.mkdir()
    target_drafter = shared / "drafter.gguf"
    target_drafter.write_bytes(b"drafter-bytes")

    weight = root / "model-Q4_K_M.gguf"
    weight.write_bytes(b"main-weight")
    drafter_link = root / "mtp-model.gguf"
    drafter_link.symlink_to(target_drafter)
    move_env["rows"].append(_row(weight, "custom"))

    assert detect_mtp_file(str(weight)) == str(target_drafter.resolve())
    asyncio.run(model_mover.move_local_model_response(str(weight), str(dst)))

    dst_weight = dst / weight.name
    dst_drafter = dst / "mtp-model.gguf"
    assert dst_weight.is_file()
    assert dst_drafter.is_file() and dst_drafter.read_bytes() == b"drafter-bytes"
    assert not (dst / "drafter.gguf").exists()
    assert detect_mtp_file(str(dst_weight)) == str(dst_drafter.resolve())


def test_move_rejects_base_dir_with_external_peft_adapter(move_env):
    import json

    folder_a, folder_b = move_env["folder_a"], move_env["folder_b"]
    base_dir = folder_a / "base-model"
    base_dir.mkdir()
    (base_dir / "config.json").write_text("{}")
    adapter_dir = folder_a / "lora-adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"adapter")
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": str(base_dir.resolve())})
    )
    move_env["rows"].append(_row(base_dir, "custom"))
    move_env["rows"].append(_row(adapter_dir, "custom"))

    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(base_dir), str(folder_b)))
    assert exc.value.status_code == 409
    assert base_dir.is_dir()
    assert not (folder_b / base_dir.name).exists()

    # Leaving a compatibility symlink keeps the external PEFT adapter valid.
    result = asyncio.run(
        model_mover.move_local_model_response(str(base_dir), str(folder_b), leave_symlink = True)
    )
    assert result.symlink_created is True
    assert base_dir.is_symlink()
    assert (folder_b / base_dir.name).is_dir()


def test_move_rejects_comfy_dit_when_destination_encoder_differs(move_env):
    comfy_a = move_env["folder_a"]
    dit_dir_a = comfy_a / "models" / "diffusion_models"
    enc_dir_a = comfy_a / "models" / "text_encoders"
    dit_dir_a.mkdir(parents = True)
    enc_dir_a.mkdir(parents = True)
    dit = dit_dir_a / "flux-dev.safetensors"
    dit.write_bytes(b"dit")
    (enc_dir_a / "t5xxl.safetensors").write_bytes(b"encoder-version-a")

    comfy_b = move_env["folder_b"].parent / "comfy_b"
    dit_dir_b = comfy_b / "models" / "diffusion_models"
    enc_dir_b = comfy_b / "models" / "text_encoders"
    dit_dir_b.mkdir(parents = True)
    enc_dir_b.mkdir(parents = True)
    dst_enc = enc_dir_b / "t5xxl.safetensors"
    dst_enc.write_bytes(b"encoder-version-b")

    move_env["folders"].append({"id": 3, "path": str(comfy_b), "recursive": False})
    move_env["folders"].append({"id": 4, "path": str(dit_dir_b), "recursive": False})
    move_env["rows"].append(_row(dit, "custom"))

    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(dit), str(dit_dir_b)))
    assert exc.value.status_code == 409
    assert dit.is_file()
    assert not (dit_dir_b / dit.name).exists()

    # Matching encoder bytes allow the move without leaving a symlink.
    dst_enc.write_bytes(b"encoder-version-a")
    result = asyncio.run(model_mover.move_local_model_response(str(dit), str(dit_dir_b)))
    assert result.status == "moved"
    assert (dit_dir_b / dit.name).is_file()


def test_move_copies_server_side_overrides_when_leaving_symlink(move_env, tmp_path, monkeypatch):
    from storage import studio_db
    from utils import openai_auto_switch_settings as settings

    db_file = tmp_path / "studio-symlink.db"
    monkeypatch.setattr("utils.paths.studio_db_path", lambda: db_file)
    monkeypatch.setattr(studio_db, "studio_db_path", lambda: db_file)
    settings._invalidate(settings.MODEL_OVERRIDES_SETTING_KEY, settings.current_account())

    weight = move_env["folder_a"] / "demo-symlink-Q4_K_M.gguf"
    weight.write_bytes(b"weights")
    move_env["rows"].append(_row(weight, "custom"))
    settings.set_model_override(str(weight), max_seq_length = 32768)
    settings.set_model_override(f"{weight}:Q4_K_M", max_seq_length = 16384)

    result = asyncio.run(
        model_mover.move_local_model_response(
            str(weight), str(move_env["folder_b"]), leave_symlink = True
        )
    )
    dst_weight = move_env["folder_b"] / weight.name
    assert result.symlink_created is True
    assert settings.resolve_override_for_load(str(weight))[1]["max_seq_length"] == 32768
    assert settings.resolve_override_for_load(str(dst_weight))[1]["max_seq_length"] == 32768
    assert (
        settings.resolve_override_for_load(str(weight), variant = "Q4_K_M")[1]["max_seq_length"]
        == 16384
    )
    assert (
        settings.resolve_override_for_load(str(dst_weight), variant = "Q4_K_M")[1]["max_seq_length"]
        == 16384
    )


class _WinSymlinkPrivilegeError(OSError):
    winerror = 1314


@pytest.mark.parametrize("hardlink_fails", [False, True])
@pytest.mark.parametrize(
    "symlink_error",
    [
        PermissionError(errno.EPERM, "symlink privilege required"),
        _WinSymlinkPrivilegeError("A required privilege is not held by the client"),
    ],
)
def test_move_legacy_hf_cache_to_active_cache_falls_back_when_symlinks_unavailable(
    move_env, monkeypatch, hardlink_fails, symlink_error
):
    legacy_hub = move_env["sources"].legacy_hf
    legacy_hub.mkdir(parents = True, exist_ok = True)
    hf_cache = move_env["hf_cache"]

    repo = legacy_hub / "models--org--legacy"
    blobs = repo / "blobs"
    refs = repo / "refs"
    snap = repo / "snapshots" / "rev1"
    blobs.mkdir(parents = True)
    refs.mkdir(parents = True)
    snap.mkdir(parents = True)
    (refs / "main").write_text("rev1")

    blob_weights = blobs / "deadbeef"
    blob_weights.write_bytes(b"safetensors-weights")
    os.link(blob_weights, snap / "model.safetensors")

    blob_gguf = blobs / "cafebabe"
    blob_gguf.write_bytes(b"gguf-weights")
    os.link(blob_gguf, snap / "model-Q4_K_M.gguf")

    move_env["rows"].append(_row(repo, "hf_cache", model_id = "org/legacy", load_id = str(repo)))

    def fail_symlink(*_args, **_kwargs):
        raise symlink_error

    monkeypatch.setattr(move_cache.os, "symlink", fail_symlink)
    if hardlink_fails:

        def fail_hardlink(*_args, **_kwargs):
            raise OSError(errno.EOPNOTSUPP, "hardlinks unsupported")

        monkeypatch.setattr(move_cache.os, "link", fail_hardlink)

    result = asyncio.run(
        model_mover.move_local_model_response(str(repo), str(hf_cache), leave_symlink = False)
    )
    dst_repo = hf_cache / repo.name
    dst_snap = dst_repo / "snapshots" / "rev1"
    dst_blobs = dst_repo / "blobs"

    assert result.status == "moved"
    assert not repo.exists()
    assert not (dst_snap / "model.safetensors").is_symlink()
    assert not (dst_snap / "model-Q4_K_M.gguf").is_symlink()
    assert (dst_snap / "model.safetensors").read_bytes() == b"safetensors-weights"
    assert (dst_snap / "model-Q4_K_M.gguf").read_bytes() == b"gguf-weights"
    if hardlink_fails:
        assert not (dst_snap / "model.safetensors").samefile(dst_blobs / "deadbeef")
        assert not (dst_snap / "model-Q4_K_M.gguf").samefile(dst_blobs / "cafebabe")
    else:
        assert (dst_snap / "model.safetensors").samefile(dst_blobs / "deadbeef")
        assert (dst_snap / "model-Q4_K_M.gguf").samefile(dst_blobs / "cafebabe")


def test_move_hf_cache_does_not_swallow_non_privilege_symlink_errors(move_env, monkeypatch):
    legacy_hub = move_env["sources"].legacy_hf
    legacy_hub.mkdir(parents = True, exist_ok = True)
    hf_cache = move_env["hf_cache"]
    repo, blob = _write_hf_repo(legacy_hub, "models--org--enospc")
    move_env["rows"].append(_row(repo, "hf_cache", model_id = "org/enospc", load_id = str(repo)))

    def fail_enospc(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(move_cache.os, "symlink", fail_enospc)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(repo), str(hf_cache)))
    assert exc.value.status_code == 500
    assert blob.read_bytes() == b"weights-payload"
    assert not (hf_cache / repo.name).exists()


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason = "Requires non-root POSIX directory permissions",
)
def test_cross_device_move_cleans_up_readonly_backup_without_following_symlinks(
    move_env, monkeypatch
):
    folder_a, folder_b = move_env["folder_a"], move_env["folder_b"]
    external_dir = move_env["tmp_path"] / "external_ro_dir"
    external_dir.mkdir()
    external_secret = external_dir / "secret.bin"
    external_secret.write_bytes(b"external-secret")
    external_secret.chmod(0o444)
    external_dir.chmod(0o555)

    external_file = move_env["tmp_path"] / "external_ro_file.bin"
    external_file.write_bytes(b"external-file")
    external_file.chmod(0o444)

    src = folder_a / "readonly-model"
    ro_sub = src / "ro_sub"
    nested = ro_sub / "nested"
    nested.mkdir(parents = True)
    weights = nested / "weights.bin"
    weights.write_bytes(b"model-weights")
    weights.chmod(0o444)
    (ro_sub / "ext_dir_link").symlink_to(external_dir)
    (ro_sub / "ext_file_link").symlink_to(external_file)
    nested.chmod(0o555)
    ro_sub.chmod(0o555)

    move_env["rows"].append(_row(src, "custom"))
    real_prepare = move_plan._prepare_move_plan

    def force_cross_device(row, source_target, dst_parent, protected):
        plan = real_prepare(row, source_target, dst_parent, protected)
        return replace(plan, same_device = False)

    monkeypatch.setattr(move_plan, "_prepare_move_plan", force_cross_device)

    dst = folder_b / "readonly-model"
    try:
        result = asyncio.run(model_mover.move_local_model_response(str(src), str(folder_b)))
        assert result.status == "moved"
        assert not src.exists()
        assert (dst / "ro_sub" / "nested" / "weights.bin").read_bytes() == b"model-weights"
        assert stat.S_IMODE((dst / "ro_sub").lstat().st_mode) == 0o555
        assert stat.S_IMODE((dst / "ro_sub" / "nested").lstat().st_mode) == 0o555
        assert not list(folder_a.glob(".unsloth-move-*"))
        assert not list(folder_b.glob(".unsloth-move-*"))
        assert not list((move_env["tmp_path"] / ".model-moves").glob("*.json"))
        # Symlink targets outside the backup must never be modified or deleted.
        assert stat.S_IMODE(external_dir.lstat().st_mode) == 0o555
        assert external_secret.read_bytes() == b"external-secret"
        assert stat.S_IMODE(external_file.lstat().st_mode) == 0o444
        assert external_file.read_bytes() == b"external-file"
    finally:
        for d in (external_dir, dst / "ro_sub", dst / "ro_sub" / "nested", ro_sub, nested):
            if d.exists() and not d.is_symlink():
                d.chmod(0o755)
        for f in (external_secret, external_file):
            if f.exists() and not f.is_symlink():
                f.chmod(0o644)


def test_publish_file_no_replace_hardlink_fallback_is_atomic_against_existing_dst(
    tmp_path, monkeypatch
):
    def fail_hardlink(*_args, **_kwargs):
        raise OSError(errno.EOPNOTSUPP, "hardlinks unsupported")

    monkeypatch.setattr(move_storage.os, "link", fail_hardlink)
    if os.name != "nt":

        def forbid_plain_rename(*_args, **_kwargs):
            raise AssertionError("POSIX must not fall back to overwriting os.rename")

        monkeypatch.setattr(move_storage.os, "rename", forbid_plain_rename)

    # Unused destination succeeds and preserves inode.
    src_ok = tmp_path / "src-ok.gguf"
    src_ok.write_bytes(b"ok-payload")
    orig_ino = src_ok.lstat().st_ino
    dst_ok = tmp_path / "dst-ok.gguf"
    move_storage._publish_file_no_replace(src_ok, dst_ok)
    assert not src_ok.exists()
    assert dst_ok.read_bytes() == b"ok-payload"
    assert dst_ok.lstat().st_ino == orig_ino

    # Existing regular file at destination raises 409 without overwriting.
    src_conflict = tmp_path / "src-conflict.gguf"
    src_conflict.write_bytes(b"moving-payload")
    dst_conflict = tmp_path / "dst-conflict.gguf"
    dst_conflict.write_bytes(b"competing-writer")
    with pytest.raises(HTTPException) as exc:
        move_storage._publish_file_no_replace(src_conflict, dst_conflict)
    assert exc.value.status_code == 409
    assert src_conflict.read_bytes() == b"moving-payload"
    assert dst_conflict.read_bytes() == b"competing-writer"

    if os.name != "nt":
        # Existing dangling symlink at destination raises 409 without overwriting.
        dst_dangling = tmp_path / "dst-dangling.gguf"
        dst_dangling.symlink_to(tmp_path / "missing-target")
        with pytest.raises(HTTPException) as exc_dangling:
            move_storage._publish_file_no_replace(src_conflict, dst_dangling)
        assert exc_dangling.value.status_code == 409
        assert dst_dangling.is_symlink()
        assert os.readlink(dst_dangling) == str(tmp_path / "missing-target")

        # Moving a symlink onto an existing destination raises 409 without overwriting.
        src_link = tmp_path / "src-link.gguf"
        src_link.symlink_to(dst_ok)
        with pytest.raises(HTTPException) as exc_link:
            move_storage._publish_file_no_replace(src_link, dst_conflict)
        assert exc_link.value.status_code == 409
        assert src_link.is_symlink()
        assert dst_conflict.read_bytes() == b"competing-writer"


def test_publish_dir_no_replace_refuses_existing_empty_and_nonempty_dir_atomically(
    tmp_path, monkeypatch
):
    if os.name != "nt":

        def forbid_plain_rename(*_args, **_kwargs):
            raise AssertionError("POSIX must not fall back to overwriting os.rename")

        monkeypatch.setattr(move_storage.os, "rename", forbid_plain_rename)

    src_dir = tmp_path / "src-model"
    src_dir.mkdir()
    (src_dir / "weights.bin").write_bytes(b"model-data")

    # Existing EMPTY directory must raise 409 (plain POSIX os.rename would replace it).
    empty_dst = tmp_path / "empty-dst"
    empty_dst.mkdir()
    with pytest.raises(HTTPException) as exc_empty:
        move_storage._publish_dir_no_replace(src_dir, empty_dst)
    assert exc_empty.value.status_code == 409
    assert (src_dir / "weights.bin").read_bytes() == b"model-data"
    assert list(empty_dst.iterdir()) == []

    # Existing non-empty directory and file also raise 409.
    nonempty_dst = tmp_path / "nonempty-dst"
    nonempty_dst.mkdir()
    (nonempty_dst / "other.bin").write_bytes(b"other")
    with pytest.raises(HTTPException) as exc_nonempty:
        move_storage._publish_dir_no_replace(src_dir, nonempty_dst)
    assert exc_nonempty.value.status_code == 409
    assert (nonempty_dst / "other.bin").read_bytes() == b"other"

    file_dst = tmp_path / "file-dst"
    file_dst.write_bytes(b"file")
    with pytest.raises(HTTPException) as exc_file:
        move_storage._publish_dir_no_replace(src_dir, file_dst)
    assert exc_file.value.status_code == 409
    assert file_dst.read_bytes() == b"file"

    # Unused destination succeeds.
    ok_dst = tmp_path / "ok-dst"
    move_storage._publish_dir_no_replace(src_dir, ok_dst)
    assert not src_dir.exists()
    assert (ok_dst / "weights.bin").read_bytes() == b"model-data"


@pytest.mark.skipif(os.name == "nt", reason = "POSIX no-replace unsupported errno handling")
def test_publish_no_replace_fails_closed_when_atomic_rename_unsupported(tmp_path, monkeypatch):
    def fail_hardlink(*_args, **_kwargs):
        raise OSError(errno.EOPNOTSUPP, "hardlinks unsupported")

    def fail_noreplace(*_args, **_kwargs):
        raise OSError(errno.EOPNOTSUPP, "RENAME_NOREPLACE unsupported")

    monkeypatch.setattr(move_storage.os, "link", fail_hardlink)
    monkeypatch.setattr(move_storage, "rename_no_replace", fail_noreplace)

    src_file = tmp_path / "model.gguf"
    src_file.write_bytes(b"weights")
    dst_file = tmp_path / "dst.gguf"
    with pytest.raises(HTTPException) as exc_file:
        move_storage._publish_file_no_replace(src_file, dst_file)
    assert exc_file.value.status_code == 400
    assert src_file.read_bytes() == b"weights"
    assert not dst_file.exists()

    src_dir = tmp_path / "model-dir"
    src_dir.mkdir()
    (src_dir / "config.json").write_text("{}")
    dst_dir = tmp_path / "dst-dir"
    with pytest.raises(HTTPException) as exc_dir:
        move_storage._publish_dir_no_replace(src_dir, dst_dir)
    assert exc_dir.value.status_code == 400
    assert (src_dir / "config.json").read_text() == "{}"
    assert not dst_dir.exists()


@pytest.mark.parametrize("is_dir", [False, True])
def test_rename_no_replace_concurrent_creation_race_never_overwrites(move_env, monkeypatch, is_dir):
    folder_a, folder_b = move_env["folder_a"], move_env["folder_b"]
    if is_dir:
        src = folder_a / "race-model"
        src.mkdir()
        (src / "weights.bin").write_bytes(b"original-dir")
    else:
        src = folder_a / "race-model.gguf"
        src.write_bytes(b"original-file")
        monkeypatch.setattr(
            move_storage.os,
            "link",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                OSError(errno.EOPNOTSUPP, "no hardlinks")
            ),
        )
    move_env["rows"].append(_row(src, "custom"))

    real_rename_no_replace = move_storage.rename_no_replace
    dst = folder_b / src.name
    injected = False

    def race_before_rename(src_arg: Path, dst_arg: Path) -> None:
        nonlocal injected
        if not injected and dst_arg == dst:
            injected = True
            # Simulate another process creating the destination after _validate() checked it.
            if is_dir:
                dst.mkdir()
            else:
                dst.write_bytes(b"competing-process-data")
        real_rename_no_replace(src_arg, dst_arg)

    monkeypatch.setattr(move_storage, "rename_no_replace", race_before_rename)

    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(src), str(folder_b)))
    assert exc.value.status_code == 409
    assert injected is True
    if is_dir:
        assert (src / "weights.bin").read_bytes() == b"original-dir"
        assert dst.is_dir() and list(dst.iterdir()) == []
    else:
        assert src.read_bytes() == b"original-file"
        assert dst.read_bytes() == b"competing-process-data"
    assert not list((move_env["tmp_path"] / ".model-moves").glob("*.json"))


def _write_adapter_gguf(path: Path, base_name: str) -> None:
    import struct
    keys = {b"general.type": b"adapter", b"adapter.unsloth.base_gguf": base_name.encode()}
    with path.open("wb") as stream:
        stream.write(struct.pack("<4sIQQ", b"GGUF", 3, 0, len(keys)))
        for key, value in keys.items():
            stream.write(
                struct.pack("<Q", len(key)) + key + struct.pack("<IQ", 8, len(value)) + value
            )


@pytest.mark.parametrize("move_dir", [False, True])
def test_move_rejects_gguf_base_referenced_by_external_unsloth_lora_manifest(move_env, move_dir):
    import json

    from utils.models.gguf_lora import GGUF_LORA_MANIFEST, resolve_gguf_lora

    folder_a, folder_b = move_env["folder_a"], move_env["folder_b"]
    folder_c = move_env["tmp_path"] / "custom_c"
    folder_c.mkdir()
    move_env["folders"].append({"id": 3, "path": str(folder_c), "recursive": False})

    if move_dir:
        src = folder_a / "base-bundle"
        src.mkdir()
        base = src / "demo.gguf"
    else:
        src = folder_a / "demo.gguf"
        base = src
    base.write_bytes(b"base-weights")

    adapter_dir = folder_c / "my-lora"
    adapter_dir.mkdir()
    adapter_file = adapter_dir / "tuned.gguf"
    _write_adapter_gguf(adapter_file, base.name)
    (adapter_dir / GGUF_LORA_MANIFEST).write_text(
        json.dumps({"lora_gguf": adapter_file.name, "base_gguf": str(base.resolve())})
    )
    move_env["rows"].append(_row(src, "custom"))

    assert resolve_gguf_lora(adapter_dir).base_gguf == str(base.resolve())
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(src), str(folder_b)))
    assert exc.value.status_code == 409
    assert base.exists()
    assert not (folder_b / src.name).exists()

    # Leaving a compatibility symlink preserves the external manifest reference.
    result = asyncio.run(
        model_mover.move_local_model_response(str(src), str(folder_b), leave_symlink = True)
    )
    assert result.status == "moved"
    assert result.symlink_created is True
    assert src.is_symlink()
    resolved = resolve_gguf_lora(adapter_dir)
    assert resolved is not None and Path(resolved.base_gguf).read_bytes() == b"base-weights"


def test_move_rejects_gguf_base_referenced_by_external_export_metadata(move_env):
    import json

    from utils.models.gguf_lora import resolve_gguf_lora

    folder_a, folder_b = move_env["folder_a"], move_env["folder_b"]
    folder_c = move_env["tmp_path"] / "custom_c"
    folder_c.mkdir()
    move_env["folders"].append({"id": 3, "path": str(folder_c), "recursive": False})

    base = folder_a / "demo.gguf"
    base.write_bytes(b"base-weights")

    export_dir = folder_c / "exported-lora"
    gguf_subdir = export_dir / "gguf"
    gguf_subdir.mkdir(parents = True)
    (export_dir / "export_metadata.json").write_text(
        json.dumps({"base_model": str(base.resolve())})
    )
    adapter = gguf_subdir / "tuned.gguf"
    _write_adapter_gguf(adapter, base.name)
    move_env["rows"].append(_row(base, "custom"))

    assert resolve_gguf_lora(adapter).base_gguf == str(base.resolve())
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(base), str(folder_b)))
    assert exc.value.status_code == 409
    assert base.exists()
    assert not (folder_b / base.name).exists()

    result = asyncio.run(
        model_mover.move_local_model_response(str(base), str(folder_b), leave_symlink = True)
    )
    assert result.status == "moved"
    assert result.symlink_created is True
    assert base.is_symlink()
    resolved = resolve_gguf_lora(adapter)
    assert resolved is not None and Path(resolved.base_gguf).read_bytes() == b"base-weights"


@pytest.mark.parametrize("detection_mode", ["isjunction", "reparse_tag"])
def test_move_rejects_windows_directory_junction_alias(move_env, monkeypatch, detection_mode):
    folder_a, folder_b = move_env["folder_a"], move_env["folder_b"]
    junction = folder_a / "junction-model"
    junction.mkdir()
    (junction / "weights.bin").write_bytes(b"weights")
    move_env["rows"].append(_row(junction, "custom"))
    assert not junction.is_symlink()

    junction_str = os.fspath(junction)
    if detection_mode == "isjunction":
        monkeypatch.setattr(
            move_storage.os.path,
            "isjunction",
            lambda p: os.fspath(p) == junction_str,
            raising = False,
        )
    else:
        monkeypatch.setattr(move_storage.os.path, "isjunction", None, raising = False)
        real_lstat = os.lstat

        class _JunctionStat:
            st_reparse_tag = move_storage._IO_REPARSE_TAG_MOUNT_POINT

            def __init__(self, inner):
                self._inner = inner

            def __getattr__(self, name):
                return getattr(self._inner, name)

        def fake_lstat(path, *args, **kwargs):
            st = real_lstat(path, *args, **kwargs)
            if os.fspath(path) == junction_str:
                return _JunctionStat(st)
            return st

        monkeypatch.setattr(move_storage.os, "lstat", fake_lstat)

    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(junction), str(folder_b)))
    assert exc.value.status_code == 400
    assert "junction" in exc.value.detail.lower()
    assert (junction / "weights.bin").read_bytes() == b"weights"
    assert not (folder_b / junction.name).exists()


def _write_hf_repo_with_internal_gguf_lora(
    hub_dir: Path,
    repo_folder_name: str,
    *,
    base_repo: str | None = None,
    base_filename: str | None = None,
) -> tuple[Path, Path, Path]:
    import json
    from utils.models.gguf_lora import GGUF_LORA_MANIFEST

    repo = hub_dir / repo_folder_name
    blobs = repo / "blobs"
    refs = repo / "refs"
    snap = repo / "snapshots" / "rev1"
    base_dir = snap / "base"
    lora_dir = snap / "lora"
    blobs.mkdir(parents = True, exist_ok = True)
    refs.mkdir(parents = True, exist_ok = True)
    base_dir.mkdir(parents = True, exist_ok = True)
    lora_dir.mkdir(parents = True, exist_ok = True)
    (refs / "main").write_text("rev1")

    base_blob = blobs / "baseblob"
    base_blob.write_bytes(b"base-weights")
    base_snap = base_dir / "demo.gguf"
    base_snap.symlink_to("../../../blobs/baseblob")

    lora_blob = blobs / "lorablob"
    _write_adapter_gguf(lora_blob, base_snap.name)
    lora_snap = lora_dir / "tuned.gguf"
    lora_snap.symlink_to("../../../blobs/lorablob")

    manifest: dict[str, str] = {
        "lora_gguf": lora_snap.name,
        "base_gguf": str(base_snap.absolute()),
    }
    if base_repo is not None:
        manifest["base_repo"] = base_repo
    if base_filename is not None:
        manifest["base_filename"] = base_filename
    (lora_dir / GGUF_LORA_MANIFEST).write_text(json.dumps(manifest))
    return repo, base_snap, lora_dir


def test_move_hf_cache_rejects_internal_gguf_lora_manifest_without_symlink(move_env):
    from utils.models.gguf_lora import resolve_gguf_lora

    hf_cache, folder_b = move_env["hf_cache"], move_env["folder_b"]
    repo, base_snap, lora_dir = _write_hf_repo_with_internal_gguf_lora(
        hf_cache, "models--org--lora-cache"
    )
    move_env["rows"].append(_row(repo, "hf_cache", model_id = "org/lora-cache", load_id = str(repo)))

    assert resolve_gguf_lora(lora_dir).base_gguf == str(base_snap.absolute())
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(repo), str(folder_b)))
    assert exc.value.status_code == 409
    assert repo.is_dir() and not repo.is_symlink()
    assert not (folder_b / repo.name).exists()

    result = asyncio.run(
        model_mover.move_local_model_response(str(repo), str(folder_b), leave_symlink = True)
    )
    assert result.status == "moved"
    assert result.symlink_created is True
    assert repo.is_symlink()
    dst_lora_dir = folder_b / repo.name / "snapshots" / "rev1" / "lora"
    resolved = resolve_gguf_lora(dst_lora_dir)
    assert resolved is not None and Path(resolved.base_gguf).read_bytes() == b"base-weights"


def test_move_hf_cache_allows_internal_gguf_lora_with_base_repo_fallback_into_active_cache(
    move_env, monkeypatch
):
    from utils import hf_cache_settings
    from utils.models.gguf_lora import resolve_gguf_lora

    legacy_hub = move_env["sources"].legacy_hf
    legacy_hub.mkdir(parents = True, exist_ok = True)
    hf_cache, folder_b = move_env["hf_cache"], move_env["folder_b"]
    cache_paths = hf_cache_settings.HuggingFaceCachePaths(
        hf_cache.parent, hf_cache, hf_cache.parent / "xet", "environment"
    )
    monkeypatch.setattr(hf_cache_settings, "get_hf_cache_paths", lambda: cache_paths)

    repo, _base_snap, _lora_dir = _write_hf_repo_with_internal_gguf_lora(
        legacy_hub,
        "models--org--fallback",
        base_repo = "org/fallback",
        base_filename = "base/demo.gguf",
    )
    move_env["rows"].append(_row(repo, "hf_cache", model_id = "org/fallback", load_id = str(repo)))

    # Moving to a custom folder still breaks record_base_in_hf_cache() and must be refused.
    with pytest.raises(HTTPException) as exc:
        asyncio.run(model_mover.move_local_model_response(str(repo), str(folder_b)))
    assert exc.value.status_code == 409
    assert not (folder_b / repo.name).exists()

    # Moving into the active HF cache succeeds because base_repo + base_filename remain resolvable.
    result = asyncio.run(model_mover.move_local_model_response(str(repo), str(hf_cache)))
    assert result.status == "moved"
    assert not repo.exists()
    dst_repo = hf_cache / repo.name
    dst_lora_dir = dst_repo / "snapshots" / "rev1" / "lora"
    resolved = resolve_gguf_lora(dst_lora_dir)
    assert resolved is not None
    assert Path(resolved.base_gguf) == (dst_repo / "snapshots" / "rev1" / "base" / "demo.gguf")
    assert Path(resolved.base_gguf).read_bytes() == b"base-weights"
