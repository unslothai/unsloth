# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GET /api/hub/cached-lora-adapters: the Hub downloads that Run settings offers under LoRA Adapter."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest
from fastapi import HTTPException

gguf = pytest.importorskip("gguf")
from huggingface_hub import scan_cache_dir  # noqa: E402

from hub.routes import inventory as inventory_routes  # noqa: E402
from hub.services.models import account_access, cache_inventory  # noqa: E402


def _cached(
    cache: Path,
    repo_id: str,
    filename: str,
    kind = "adapter",
    commit = "a" * 40,
) -> Path:
    """One finished file in an HF cache, laid out as a blob plus its snapshot link."""
    repo = cache / f"models--{repo_id.replace('/', '--')}"
    blob = repo / "blobs" / f"{commit}-{filename.replace('/', '-')}"
    blob.parent.mkdir(parents = True, exist_ok = True)
    writer = gguf.GGUFWriter(str(blob), arch = "qwen3")
    writer.add_type(kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()
    link = repo / "snapshots" / commit / filename
    link.parent.mkdir(parents = True, exist_ok = True)
    link.symlink_to(blob)
    return link


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_inventory, "all_hf_cache_scans", lambda: [scan_cache_dir(tmp_path)])
    return tmp_path


def _paths() -> list[str]:
    return [row["path"] for row in cache_inventory._scan_cached_lora_adapters()]


def test_every_adapter_is_listed_and_models_are_not(cache):
    files = [
        "formal-f16.gguf",
        "pirate-f16.gguf",
        "snapshots/100/lora.gguf",
        "snapshots/200/lora.gguf",
    ]
    links = [_cached(cache, "org/loras", name) for name in files]
    _cached(cache, "org/loras", "Qwen3-0.6B-Q8_0.gguf", "model")
    _cached(cache, "org/model", "Qwen3-0.6B-Q4_K_M.gguf", "model")

    assert cache_inventory._scan_cached_lora_adapters() == [
        {"repo_id": "org/loras", "filename": name, "path": str(link)}
        for name, link in zip(files, links)
    ]


def test_the_newest_copy_of_a_file_is_listed_once(cache):
    old = _cached(cache, "org/lora", "lora-f16.gguf", commit = "b" * 40)
    new = _cached(cache, "org/lora", "lora-f16.gguf", commit = "a" * 40)
    os.utime(old.parent, (1_000, 1_000))
    assert _paths() == [str(new)]


def test_a_cloud_only_file_is_never_opened(cache, monkeypatch):
    _cached(cache, "org/model", "Qwen3-0.6B-Q4_K_M.gguf", "model")
    monkeypatch.setattr(cache_inventory, "file_contents_available_locally", lambda path: False)
    monkeypatch.setattr(
        "utils.models.gguf_lora.is_adapter_gguf", lambda path: pytest.fail(f"opened {path}")
    )
    assert _paths() == []


def test_the_route_is_owner_only_and_hides_paths_from_api_keys(cache, monkeypatch):
    path = str(_cached(cache, "org/lora", "lora-f16.gguf"))

    def get(via_api_key):
        return asyncio.run(
            inventory_routes.list_cached_lora_adapters(
                current_subject = "test-user", via_api_key = via_api_key
            )
        )

    assert [row["path"] for row in get(False)["adapters"]] == [path]
    assert str(cache) not in str(get(True))

    monkeypatch.setattr(account_access, "managed_account", lambda: True)
    with pytest.raises(HTTPException) as refused:
        get(False)
    assert refused.value.status_code == 403
