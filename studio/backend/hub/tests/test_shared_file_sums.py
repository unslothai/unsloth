# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from hub.schemas.inventory import OrphanCompanionsResponse
from hub.services.models import cache_inventory, companion_cleanup
from hub.utils.gguf import gguf_variant_key

GGUF_REPO, GGUF_REPO_2 = "unsloth/FLUX.2-klein-4B-GGUF", "city96/FLUX.2-klein-4B-gguf"
BASE_REPO = "black-forest-labs/FLUX.2-klein-4B"
KLEIN_9B = "black-forest-labs/FLUX.2-klein-9B"
KLEIN_BASE_9B = "black-forest-labs/FLUX.2-klein-base-9B"
ENCODER_NAME = "text_encoder/model.safetensors"
VAE_NAME = "vae/diffusion_pytorch_model.safetensors"


@pytest.fixture(autouse = True)
def _isolated_state_root(monkeypatch, tmp_path_factory):
    folder = tmp_path_factory.mktemp("app-cache")
    monkeypatch.setattr("utils.paths.storage_roots.cache_root", lambda: folder)


def _install(monkeypatch, *repos):
    scans = [SimpleNamespace(repos = list(repos))]
    monkeypatch.setattr(cache_inventory, "all_hf_cache_scans", lambda: scans)


def _on_disk(
    root,
    repo_id: str,
    files: dict[str, int],
    shared: dict[str, str] | None = None,
):
    folder = root / f"models--{repo_id.replace('/', '--')}"
    snapshot = folder / "snapshots" / ("a" * 40)
    entries = []
    for name, size in files.items():
        path = snapshot / name
        path.parent.mkdir(parents = True, exist_ok = True)
        if shared and name in shared:
            os.link(root / shared[name], path)
        else:
            path.write_bytes(b"0" * size)
        entries.append(
            SimpleNamespace(
                file_name = path.name,
                file_path = str(path),
                blob_path = str(path),
                size_on_disk = size,
            )
        )
    return SimpleNamespace(
        repo_id = repo_id,
        repo_type = "model",
        repo_path = str(folder),
        revisions = [
            SimpleNamespace(commit_hash = "a" * 40, snapshot_path = str(snapshot), files = entries)
        ],
    )


def _two_with_one_encoder(root):
    encoder = f"models--{KLEIN_9B.replace('/', '--')}/snapshots/{'a' * 40}/{ENCODER_NAME}"
    first = _on_disk(root, KLEIN_9B, {ENCODER_NAME: 5000, VAE_NAME: 300})
    second = _on_disk(
        root, KLEIN_BASE_9B, {ENCODER_NAME: 5000, VAE_NAME: 70}, {ENCODER_NAME: encoder}
    )
    return first, second, root / encoder


def _freed_on_disk(root, repos) -> int:
    def used() -> int:
        files = {p.stat().st_ino: p.stat().st_size for p in root.rglob("*") if p.is_file()}
        return sum(files.values())

    before = used()
    for repo in repos:
        shutil.rmtree(repo.repo_path)
    return before - used()


@pytest.mark.parametrize("chosen", [(0,), (1,), (0, 1)])
def test_free_up_space_names_what_the_disk_gets_back(monkeypatch, tmp_path, chosen):
    first, second, _encoder = _two_with_one_encoder(tmp_path)
    _install(monkeypatch, first, second)
    result = asyncio.run(companion_cleanup.orphan_companions_response())
    OrphanCompanionsResponse(**result)
    rows = result["companions"]
    assert [(row["repo_id"], row["size_bytes"]) for row in rows] == [
        (KLEIN_9B, 300),
        (KLEIN_BASE_9B, 70),
    ]
    assert result["shared_files"] == [{"companions": [0, 1], "size_bytes": 5000}]
    assert result["total_bytes"] == 5370
    said = sum(rows[i]["size_bytes"] for i in chosen) + sum(
        group["size_bytes"]
        for group in result["shared_files"]
        if set(group["companions"]) <= set(chosen)
    )
    assert said == _freed_on_disk(tmp_path, [(first, second)[i] for i in chosen])


def test_free_up_space_leaves_out_what_an_installed_model_keeps(monkeypatch, tmp_path):
    first, second, encoder = _two_with_one_encoder(tmp_path)
    os.link(encoder, tmp_path / "used-by-another-model")
    _install(monkeypatch, first, second)
    result = asyncio.run(companion_cleanup.orphan_companions_response())
    assert result["shared_files"] == [] and result["total_bytes"] == 370
    (tmp_path / "second-name").hardlink_to(
        Path(second.repo_path) / "snapshots" / ("a" * 40) / VAE_NAME
    )
    result = asyncio.run(companion_cleanup.orphan_companions_response())
    assert [row["repo_id"] for row in result["companions"]] == [KLEIN_9B]


def test_models_deleted_together_count_a_shared_file_once(tmp_path):
    first, second, encoder = _two_with_one_encoder(tmp_path)
    third = _on_disk(
        tmp_path, "Org/Third", {"te.gguf": 5000}, {"te.gguf": str(encoder.relative_to(tmp_path))}
    )
    freed = companion_cleanup._Freed()
    assert freed.add(first) == 300
    assert freed.copy().add(second) == 70
    assert freed.add(second) == 70
    assert freed.add(third) == 5000
    assert freed.add(third) == 0
    assert freed.total() == 5370 == _freed_on_disk(tmp_path, [first, second, third])


def test_deleting_a_model_with_the_model_that_needs_it_names_the_shared_file_once(
    monkeypatch, tmp_path
):
    base = _on_disk(tmp_path, BASE_REPO, {ENCODER_NAME: 5000, VAE_NAME: 300})
    encoder = f"models--{BASE_REPO.replace('/', '--')}/snapshots/{'a' * 40}/{ENCODER_NAME}"
    gguf = _on_disk(
        tmp_path,
        GGUF_REPO,
        {"flux-2-klein-4b-Q2_K.gguf": 900, "encoder.safetensors": 5000},
        {"encoder.safetensors": encoder},
    )
    other = _on_disk(
        tmp_path,
        GGUF_REPO_2,
        {"flux-2-klein-4b-Q4_K_M.gguf": 800, "encoder.safetensors": 5000},
        {"encoder.safetensors": encoder},
    )
    _install(monkeypatch, base, gguf, other)
    impact = asyncio.run(companion_cleanup.delete_impact_response(BASE_REPO))
    together = [base, *(r for r in (gguf, other) if r.repo_id in impact["blocked_by"])]
    assert len(impact["delete_with"]) == len(together) - 1 > 0
    said = impact["reclaimed_bytes"] + sum(row["size_bytes"] for row in impact["delete_with"])
    assert said == _freed_on_disk(tmp_path, together)


def test_the_parts_that_a_last_quant_leaves_count_only_what_the_disk_gets_back(
    monkeypatch, tmp_path
):
    from hub.tests.test_companion_assets import H3_AUDIO, H3_GGUF, H3_QUANT_GGUF, H3_QWEN

    model = _on_disk(tmp_path, H3_GGUF, {H3_QUANT_GGUF[0]: 900, H3_QWEN: 5000, H3_AUDIO[0]: 70})
    os.link(model.revisions[0].files[1].file_path, tmp_path / "used-by-another-model")
    _install(monkeypatch, model)
    variant = gguf_variant_key(H3_QUANT_GGUF[0])
    impact = asyncio.run(companion_cleanup.delete_impact_response(H3_GGUF, variant))
    assert impact["reclaimed_bytes"] == 900
    assert [row["size_bytes"] for row in impact["freeable_companions"]] == [70]


@pytest.fixture
def shared_store(tmp_path):
    shared = pytest.importorskip("huggingface_hub.utils._shared_blobs")
    if not shared.shared_blobs_enabled():
        pytest.skip("the shared store is off")
    try:
        (tmp_path / "probe").symlink_to(tmp_path)
        (tmp_path / "probe").unlink()
    except OSError:
        pytest.skip("this account cannot make symlinks")
    root = tmp_path / "hub"
    root.mkdir()

    def model(repo_id: str, own: int):
        folder = root / f"models--{repo_id.replace('/', '--')}"
        snapshot = folder / "snapshots" / ("a" * 40)
        for name, etag, size in ((ENCODER_NAME, "e" * 64, 5000), (VAE_NAME, "f" * 64, own)):
            blob, path = folder / "blobs" / etag, snapshot / name
            blob.parent.mkdir(parents = True, exist_ok = True)
            path.parent.mkdir(parents = True, exist_ok = True)
            stored = {
                "blob_path": str(blob),
                "xet_hash": hashlib.sha256(f"{size}".encode()).hexdigest(),
                "cache_dir": root,
                "expected_size": size,
            }
            if not shared.try_link_from_shared_store(**stored):
                blob.write_bytes(b"0" * size)
                assert shared.publish_blob_to_shared_store(**stored)
            path.symlink_to(os.path.relpath(blob, path.parent))
        return folder

    model(KLEIN_9B, 300)
    model(KLEIN_BASE_9B, 70)
    return root


@pytest.mark.parametrize("chosen", [(0,), (1,), (0, 1)])
def test_the_store_that_models_share_is_counted_like_hard_links(monkeypatch, shared_store, chosen):
    from huggingface_hub import scan_cache_dir

    scan = scan_cache_dir(shared_store)
    _install(monkeypatch, *scan.repos)
    result = asyncio.run(companion_cleanup.orphan_companions_response())
    rows = result["companions"]
    assert [row["size_bytes"] for row in rows] == [300, 70]
    assert result["shared_files"] == [{"companions": [0, 1], "size_bytes": 5000}]

    def used() -> int:
        return sum(p.stat().st_size for p in shared_store.glob("blobs/*/*") if len(p.name) == 64)

    repos = {repo.repo_id: repo for repo in scan.repos}
    before = used()
    for i in chosen:
        _delete(repos[rows[i]["repo_id"]], shared_store)
    said = sum(rows[i]["size_bytes"] for i in chosen) + (5000 if len(chosen) == 2 else 0)
    assert said == before - used()


def _delete(repo, root) -> None:
    from huggingface_hub.utils import _shared_blobs as shared

    stored = [
        shared.shared_blob_target(blob, root) for blob in (repo.repo_path / "blobs").iterdir()
    ]
    shutil.rmtree(repo.repo_path)
    for path in stored:
        shared.sweep_shared_blob(path, cache_dir = root)
