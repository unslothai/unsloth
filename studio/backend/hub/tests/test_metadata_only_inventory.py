# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
from pathlib import Path

import pytest

from hub.services.models import local_inventory
from hub.utils import download_manifest


REPO_ID = "Org/Text-Model"
REV = "a" * 40
BLOBS_FROM_SNAPSHOT = Path("../../blobs")


def _repo(
    cache_dir,
    *,
    direct_files = False,
    filename = "tokenizer.json",
):
    repo = cache_dir / "models--Org--Text-Model"
    snapshot = repo / "snapshots" / REV
    snapshot.mkdir(parents = True)
    refs = repo / "refs"
    refs.mkdir()
    (refs / "main").write_text(REV, encoding = "utf-8")
    if direct_files:
        (snapshot / filename).write_text("{}", encoding = "utf-8")
    else:
        blobs = repo / "blobs"
        blobs.mkdir()
        (blobs / "metadata-blob").write_text("{}", encoding = "utf-8")
        (snapshot / filename).symlink_to(BLOBS_FROM_SNAPSHOT / "metadata-blob")
    return repo, snapshot


@pytest.mark.parametrize("direct_files", [False, True], ids = ["linked", "direct"])
@pytest.mark.parametrize("extra", ["tokenizer-only", "with-config", "sentencepiece-card"])
def test_hf_inventory_omits_metadata_only_cache(tmp_path, direct_files, extra):
    repo, snapshot = _repo(tmp_path, direct_files = direct_files)
    if extra == "with-config":
        (snapshot / "config.json").write_text('{"model_type":"llama"}', encoding = "utf-8")
        (snapshot / "tokenizer_config.json").write_text("{}", encoding = "utf-8")
    elif extra == "sentencepiece-card":
        (snapshot / "spiece.model").write_bytes(b"sp")
        (snapshot / "README.md").write_text("# card", encoding = "utf-8")
        (snapshot / "._tokenizer.json").write_bytes(b"\x00\x05\x16\x07" + bytes(28))

    assert local_inventory._scan_hf_cache(tmp_path) == []
    assert (snapshot / "tokenizer.json").is_file()
    assert repo.is_dir()


@pytest.mark.parametrize("direct_files", [False, True], ids = ["linked", "direct"])
@pytest.mark.parametrize(
    "filename", ["modules.json", "model_index.json", "modular_model_index.json"]
)
def test_hf_inventory_omits_model_metadata_probes(tmp_path, direct_files, filename):
    _, snapshot = _repo(tmp_path, direct_files = direct_files, filename = filename)
    if filename == "modules.json":
        (snapshot / filename).write_text(
            '[{"type":"sentence_transformers.models.Transformer","path":""}]', encoding = "utf-8"
        )
        (snapshot / "config.json").write_text('{"model_type":"bert"}', encoding = "utf-8")
    else:
        (snapshot / filename).write_text(
            '{"transformer":["diffusers","Transformer2DModel"]}', encoding = "utf-8"
        )

    assert local_inventory._scan_hf_cache(tmp_path) == []
    assert (snapshot / filename).is_file()


def test_embedding_probe_becomes_visible_when_download_starts(tmp_path):
    repo, snapshot = _repo(tmp_path, filename = "modules.json")
    (snapshot / "modules.json").write_text("[]", encoding = "utf-8")
    (snapshot / "config.json").write_text('{"model_type":"bert"}', encoding = "utf-8")
    assert local_inventory._scan_hf_cache(tmp_path) == []

    blob = repo / "blobs" / "model-blob.incomplete"
    blob.write_bytes(b"partial")
    (row,) = local_inventory._scan_hf_cache(tmp_path)
    assert row.model_id == REPO_ID and row.partial and not row.companion_prefetch

    blob.rename(repo / "blobs" / "model-blob")
    (snapshot / "model.safetensors").symlink_to(BLOBS_FROM_SNAPSHOT / "model-blob")
    (row,) = local_inventory._scan_hf_cache(tmp_path)
    assert row.model_id == REPO_ID and not row.partial


@pytest.mark.parametrize(
    "evidence",
    [
        "incomplete",
        "cancel-marker",
        "manifest",
        "variant",
        "index",
        "shard",
        "broken-link",
        "unknown-file",
        "older-weights",
        "orphan-blob",
        "dangling-ref",
    ],
)
def test_hf_inventory_preserves_metadata_with_possible_model_download(tmp_path, evidence):
    repo, snapshot = _repo(tmp_path)
    if evidence == "incomplete":
        (repo / "blobs" / "model-blob.incomplete").write_bytes(b"partial")
    elif evidence == "cancel-marker":
        assert download_manifest.write_cancel_marker(
            "model", REPO_ID, None, "http", hub_cache = tmp_path
        )
    elif evidence in {"manifest", "variant"}:
        variant = "Q4_K_M" if evidence == "variant" else None
        weight = "model-Q4_K_M.gguf" if variant else "model.safetensors"
        assert download_manifest.write_manifest(
            "model",
            REPO_ID,
            variant,
            [download_manifest.ExpectedFile(path = weight, size = 32)],
            hub_cache = tmp_path,
        )
    elif evidence == "index":
        (snapshot / "model.safetensors.index.json").write_text("{}", encoding = "utf-8")
    elif evidence == "shard":
        (snapshot / "model-00001-of-00002.safetensors").write_bytes(b"weights")
    elif evidence == "broken-link":
        (snapshot / "model.safetensors").symlink_to(BLOBS_FROM_SNAPSHOT / "missing")
    elif evidence == "unknown-file":
        (snapshot / "future-weights.blob").write_bytes(b"weights")
    elif evidence == "older-weights":
        older = snapshot.with_name("b" * 40)
        older.mkdir()
        (older / "model.safetensors").write_bytes(b"weights")
        os.utime(older, (1, 1))
    elif evidence == "orphan-blob":
        (repo / "blobs" / ("d" * 64)).write_bytes(b"weights")
    else:
        (repo / "refs" / "other").write_text("c" * 40, encoding = "utf-8")

    rows = local_inventory._scan_hf_cache(tmp_path)

    assert any(row.model_id == REPO_ID for row in rows)
    if evidence not in {"cancel-marker", "manifest", "variant"}:
        assert not local_inventory._hf_cache_contains_only_metadata(repo)
    if evidence in {"incomplete", "cancel-marker", "manifest", "variant"}:
        assert any(row.partial and not row.companion_prefetch for row in rows)
