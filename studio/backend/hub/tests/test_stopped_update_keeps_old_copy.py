# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A failed or cancelled update must not mark the intact copy it was replacing as partial."""

import asyncio
import hashlib
import os
from types import SimpleNamespace

import pytest

from hub.services.models import gguf_variants
from hub.utils import download_manifest, gguf_sources, inventory_scan, state_dir

REPO = "Org/Tiny-GGUF"
QUANT = "Q4_K_M"
MAIN = "Tiny-Q4_K_M.gguf"
MMPROJ = "mmproj-F16.gguf"
OLD, NEW = "a" * 40, "b" * 40
OLD_FILES = {MAIN: b"GGUF" + b"o" * 96, MMPROJ: b"GGUF" + b"p" * 16}
NEW_FILES = {MAIN: b"GGUF" + b"n" * 116, MMPROJ: OLD_FILES[MMPROJ]}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _expected(files):
    return [
        download_manifest.ExpectedFile(name, len(data), _sha(data)) for name, data in files.items()
    ]


def _no_network(*_args, **_kwargs):
    raise ConnectionError("offline")


class _Cache:
    def __init__(self, root):
        self.hub = root / "hub"
        self.repo = self.hub / "models--Org--Tiny-GGUF"
        (self.repo / "blobs").mkdir(parents = True)
        (self.repo / "refs").mkdir()
        (self.repo / "refs" / "main").write_text(OLD)
        self.old = self.repo / "snapshots" / OLD

    def place(
        self,
        name,
        data,
        copy = False,
    ):
        self.old.mkdir(parents = True, exist_ok = True)
        if copy:
            (self.old / name).write_bytes(data)
            return
        blob = self.repo / "blobs" / _sha(data)
        blob.write_bytes(data)
        (self.old / name).symlink_to(os.path.relpath(blob, self.old))

    def manifest(
        self,
        files,
        commit,
        *,
        recorded = True,
    ):
        """What the worker writes before it transfers anything."""
        older = (
            download_manifest.older_copies_for_update(REPO, QUANT, commit, self.repo)
            if recorded
            else None
        )
        assert download_manifest.write_manifest(
            "model",
            REPO,
            QUANT,
            _expected(files),
            "http",
            hub_cache = self.hub,
            commit_hash = commit,
            metadata_derived = True,
            older_copies = older,
        )

    def cancel(self):
        assert download_manifest.write_cancel_marker(
            "model", REPO, QUANT, "http", hub_cache = self.hub
        )

    def transfer_some(self):
        (self.repo / "snapshots" / NEW).mkdir()
        (self.repo / "blobs" / f"{_sha(NEW_FILES[MAIN])}.incomplete").write_bytes(b"GGUF")

    def row(self, **kwargs):
        gguf_variants._VARIANT_REQUIREMENT_CACHE.clear()
        inventory_scan.invalidate_hf_cache_scans()
        return asyncio.run(gguf_variants.get_gguf_variants_response(REPO, **kwargs)).variants[0]


@pytest.fixture
def cache(monkeypatch, tmp_path):
    from utils import hf_cache_settings

    built = _Cache(tmp_path)
    paths = SimpleNamespace(hub_cache = built.hub)
    monkeypatch.setattr(state_dir, "cache_root", lambda: tmp_path / "state")
    monkeypatch.setattr(hf_cache_settings, "get_hf_cache_paths", lambda: paths)
    monkeypatch.setattr("hub.utils.hf_cache_state.hf_cache_roots", lambda: [built.hub])
    monkeypatch.setattr("huggingface_hub.HfApi.model_info", _no_network)
    monkeypatch.setattr(
        gguf_variants,
        "list_gguf_variants",
        lambda *_args, **_kwargs: (
            [SimpleNamespace(filename = MAIN, quant = QUANT, display_label = None, size_bytes = 120)],
            True,
            [
                SimpleNamespace(
                    rfilename = name,
                    size = len(data),
                    lfs = SimpleNamespace(sha256 = _sha(data), size = len(data)),
                )
                for name, data in NEW_FILES.items()
            ],
        ),
    )
    return built


def _stop_update(cache, how):
    if how == "cancelled-before-manifest":
        cache.cancel()
        return
    cache.manifest(NEW_FILES, NEW, recorded = how != "older-studio-manifest")
    if how == "mid-transfer":
        cache.transfer_some()
    if how == "cancelled":
        cache.cancel()


@pytest.mark.parametrize("copies", [False, True], ids = ["symlinks", "copies"])
@pytest.mark.parametrize(
    "how",
    ["failed", "cancelled", "cancelled-before-manifest", "mid-transfer", "older-studio-manifest"],
)
def test_a_stopped_update_keeps_the_whole_older_copy(cache, how, copies):
    if copies and how == "older-studio-manifest":
        pytest.skip("a copied file has no blob hash, so only the recorded verdict vouches for it")
    for name, data in OLD_FILES.items():
        cache.place(name, data, copy = copies)
    cache.manifest(OLD_FILES, OLD)
    _stop_update(cache, how)

    picker = cache.row(prefer_local_cache = True)
    assert (picker.partial, picker.downloaded) == (False, True)
    card = cache.row()
    assert (card.partial, card.downloaded, card.update_available) == (False, True, True)
    assert inventory_scan.is_gguf_repo_partial(REPO, cache.repo) is False
    assert gguf_sources.cached_gguf_source_partial(REPO, QUANT, cache.old) is False


@pytest.mark.parametrize("recorded", [True, False], ids = ["recorded", "older-studio-manifest"])
def test_an_older_copy_missing_its_own_file_stays_partial(cache, recorded):
    cache.place(MAIN, OLD_FILES[MAIN])
    cache.manifest(OLD_FILES, OLD)
    cache.manifest(NEW_FILES, NEW, recorded = recorded)

    assert cache.row(prefer_local_cache = True).partial is True
    assert inventory_scan.is_gguf_repo_partial(REPO, cache.repo) is True


def test_a_retry_does_not_forget_what_the_first_attempt_recorded(cache):
    cache.place(MAIN, OLD_FILES[MAIN])
    cache.manifest(OLD_FILES, OLD)
    cache.manifest(NEW_FILES, NEW)
    cache.manifest(NEW_FILES, NEW)

    manifest = download_manifest.read_manifest("model", REPO, QUANT, hub_cache = cache.hub)
    assert manifest.older_copies == {OLD: False}


def test_a_cancelled_first_download_stays_partial(cache):
    cache.place(MMPROJ, OLD_FILES[MMPROJ])
    cache.manifest(OLD_FILES, OLD)
    cache.cancel()

    assert cache.row(prefer_local_cache = True).partial is True
