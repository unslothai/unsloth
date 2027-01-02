# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A quant fetched with `hf download --include` beside companions an older Desktop download left."""

import asyncio
import hashlib
import os
from types import SimpleNamespace

import pytest
from huggingface_hub import HfApi

from hub.services.models import gguf_variants as GV
from hub.utils import inventory_scan, snapshot_reuse
from utils import hf_cache_settings
from .gguf_cache_location_fixtures import cache_locations  # noqa: F401

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
QUANT = "UD-Q4_K_XL"
SHARDS = [f"{QUANT}/Qwen4-35B-A3B-{QUANT}-0000{i}-of-00002.gguf" for i in (1, 2)]
DRAFTER = "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"
MMPROJ = "mmproj-BF16.gguf"
OLD, NEW, LATEST = "3" * 40, "b" * 40, "e" * 40


def _payload(name: str) -> bytes:
    return b"GGUF" + name.encode() * 64


def _sha(name: str) -> str:
    return hashlib.sha256(_payload(name)).hexdigest()


def _symlink_or_skip(src, dst):
    try:
        os.symlink(os.path.relpath(src, dst.parent), dst)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")


def test_quant_with_companions_in_an_older_snapshot_asks_only_for_the_drafter(
    cache_locations, monkeypatch
):
    repo = hf_cache_settings.get_hf_cache_paths().hub_cache / "models--unsloth--Qwen4-35B-A3B-GGUF"
    for name in (DRAFTER, MMPROJ):
        path = repo / "snapshots" / OLD / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(_payload(name))
    for name in SHARDS:
        blob = repo / "blobs" / _sha(name)
        blob.parent.mkdir(parents = True, exist_ok = True)
        blob.write_bytes(_payload(name))
        pointer = repo / "snapshots" / NEW / name
        pointer.parent.mkdir(parents = True, exist_ok = True)
        _symlink_or_skip(blob, pointer)
    (repo / "refs").mkdir(exist_ok = True)
    (repo / "refs" / "main").write_text(NEW)
    siblings = [
        SimpleNamespace(rfilename = n, size = len(_payload(n)), lfs = {"sha256": _sha(n)})
        for n in (*SHARDS, DRAFTER, MMPROJ)
    ]
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.setattr(
        HfApi,
        "model_info",
        lambda api, repo_id, **kwargs: SimpleNamespace(sha = LATEST, siblings = siblings),
    )
    inventory_scan.invalidate_hf_cache_scans()

    response = asyncio.run(GV.get_gguf_variants_response(REPO))

    variant = next(v for v in response.variants if v.quant == QUANT)
    assert variant.pending_drafter_filename == DRAFTER
    assert variant.pending_drafter_size_bytes == len(_payload(DRAFTER))


@pytest.mark.parametrize("symlinks", [False, True])
def test_a_finished_blob_is_linked_not_copied_where_symlinks_are_off(
    tmp_path, monkeypatch, symlinks
):
    import huggingface_hub.file_download as file_download

    monkeypatch.setattr(file_download, "are_symlinks_supported", lambda *a: symlinks)
    monkeypatch.setattr(snapshot_reuse, "_digest_cache_path", lambda: None)
    repo = tmp_path / "models--unsloth--Qwen4-35B-A3B-GGUF"
    name = SHARDS[0]
    blob = repo / "blobs" / _sha(name)
    blob.parent.mkdir(parents = True)
    blob.write_bytes(_payload(name))
    (repo / "snapshots" / NEW).mkdir(parents = True)
    expected = [SimpleNamespace(path = name, size = len(_payload(name)), sha256 = _sha(name))]

    result = snapshot_reuse.reuse_unchanged_snapshot_files(
        "model", REPO, LATEST, expected, hub_cache = tmp_path
    )

    target = repo / "snapshots" / LATEST / name
    if symlinks:
        assert result.reused == () and not target.exists()
        return
    assert result.reused == (name,) and result.linked == 1 and result.copied == 0
    assert os.path.samefile(target, blob)
