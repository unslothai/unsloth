# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A failed or cancelled update must not mark the intact copy it was replacing as partial."""

import asyncio
import hashlib
import os
from types import SimpleNamespace

import pytest

from hub.services.models import cache_inventory, gguf_variants
from hub.utils import download_manifest, gguf_sources, inventory_scan, state_dir

REPO = "unsloth/Qwen3.8-Flash-Next-GGUF"
QUANT = "Q4_K_M"
MAIN = "Qwen3.8-Flash-Next-Q4_K_M.gguf"
MMPROJ = "mmproj-F16.gguf"
OLD, NEW = "a" * 40, "b" * 40
OLD_FILES = {MAIN: b"GGUF" + b"o" * 96, MMPROJ: b"GGUF" + b"p" * 16}
NEW_FILES = {MAIN: b"GGUF" + b"n" * 116, MMPROJ: OLD_FILES[MMPROJ]}
DRAFTER = "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
WITH_DRAFTER = {**NEW_FILES, DRAFTER: b"GGUF" + b"d" * 36}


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
        self.repo = self.hub / "models--unsloth--Qwen3.8-Flash-Next-GGUF"
        (self.repo / "blobs").mkdir(parents = True)
        (self.repo / "refs").mkdir()
        (self.repo / "refs" / "main").write_text(OLD)
        self.old = self.repo / "snapshots" / OLD
        self.listing = NEW_FILES

    def place(
        self,
        name,
        data,
        copy = False,
        commit = OLD,
    ):
        snapshot = self.repo / "snapshots" / commit
        (snapshot / name).parent.mkdir(parents = True, exist_ok = True)
        if copy:
            (snapshot / name).write_bytes(data)
            return
        blob = self.repo / "blobs" / _sha(data)
        blob.write_bytes(data)
        (snapshot / name).symlink_to(os.path.relpath(blob, (snapshot / name).parent))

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
        unfinished = _sha(next(iter(self.listing.values())))
        (self.repo / "blobs" / f"{unfinished}.incomplete").write_bytes(b"GGUF")

    def surfaces(self):
        """How the Model Hub card, the chat picker and the On Device row each show the quant."""

        def label(row):
            return "partial" if row.partial else "downloaded" if row.downloaded else "absent"

        inventory_scan.invalidate_hf_cache_scans()
        (row,) = asyncio.run(cache_inventory.list_cached_gguf_response())["cached"]
        return {
            "hub": label(self.row()),
            "picker": label(self.row(prefer_local_cache = True)),
            "row": "partial" if row["partial"] else "downloaded",
        }

    def row(self, **kwargs):
        gguf_variants._VARIANT_REQUIREMENT_CACHE.clear()
        inventory_scan.invalidate_hf_cache_scans()
        return asyncio.run(gguf_variants.get_gguf_variants_response(REPO, **kwargs)).variants[0]


@pytest.fixture
def cache(monkeypatch, tmp_path):
    from utils import hf_cache_settings

    built = _Cache(tmp_path)
    paths = SimpleNamespace(hub_cache = built.hub, source = "environment")
    monkeypatch.setattr(state_dir, "cache_root", lambda: tmp_path / "state")
    monkeypatch.setattr(hf_cache_settings, "get_hf_cache_paths", lambda: paths)
    monkeypatch.setattr("hub.utils.hf_cache_state.hf_cache_roots", lambda *_a, **_k: [built.hub])
    monkeypatch.setattr(inventory_scan, "hf_cache_roots", lambda *_a, **_k: [built.hub])
    # Copied files carry no hash of their own, so Studio asks the Hub about their revision.
    monkeypatch.setattr(
        gguf_variants,
        "_snapshot_file_hashes",
        lambda _repo, commit, _token: {
            name: _sha(data)
            for name, data in (OLD_FILES if commit == OLD else built.listing).items()
        },
    )
    monkeypatch.setattr("huggingface_hub.HfApi.model_info", _no_network)
    monkeypatch.setattr(
        gguf_variants,
        "list_gguf_variants",
        lambda *_args, **_kwargs: (
            [
                SimpleNamespace(
                    filename = next(iter(built.listing)),
                    quant = QUANT,
                    display_label = None,
                    size_bytes = sum(
                        len(data) for name, data in built.listing.items() if QUANT in name
                    ),
                )
            ],
            True,
            [
                SimpleNamespace(
                    rfilename = name,
                    size = len(data),
                    lfs = SimpleNamespace(sha256 = _sha(data), size = len(data)),
                )
                for name, data in built.listing.items()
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


_NEW_MAIN = NEW_FILES[MAIN]
_PROJECTOR = {MMPROJ: OLD_FILES[MMPROJ]}
UPDATES = {
    "changed": NEW_FILES,
    "same-size": {MAIN: b"GGUF" + b"s" * 96, **_PROJECTOR},
    "renamed": {MAIN.replace("-Q4", "-v2-Q4"): _NEW_MAIN, **_PROJECTOR},
    "split": {
        MAIN.replace(".gguf", f"-0000{part}-of-00002.gguf"): _NEW_MAIN + bytes([part])
        for part in (1, 2)
    }
    | _PROJECTOR,
    "adds-drafter": WITH_DRAFTER,
}


@pytest.mark.parametrize("copies", [False, True], ids = ["symlinks", "copies"])
@pytest.mark.parametrize(
    ("update", "stopped"),
    [(update, stopped) for update in UPDATES for stopped in ("before-transfer", "mid-transfer")]
    + [("adds-drafter", "after-main-file")],
)
def test_every_surface_judges_the_older_copy_by_its_own_files(cache, update, stopped, copies):
    cache.listing = UPDATES[update]
    for name, data in OLD_FILES.items():
        cache.place(name, data, copy = copies)
    cache.manifest(OLD_FILES, OLD)
    cache.manifest(cache.listing, NEW)
    if stopped == "mid-transfer":
        cache.transfer_some()
    elif stopped == "after-main-file":
        for name, data in NEW_FILES.items():
            cache.place(name, data, copy = copies, commit = NEW)

    intact = dict.fromkeys(("hub", "picker", "row"), "downloaded")
    damaged = dict.fromkeys(intact, "partial")
    assert cache.surfaces() == intact
    with open(cache.old / MAIN, "r+b") as main:
        main.truncate(25)
    assert cache.surfaces() == damaged
    cache.cancel()
    assert cache.surfaces() == damaged
    (cache.old / MAIN).write_bytes(OLD_FILES[MAIN])
    assert cache.surfaces() == intact
    assert cache.row().update_available is True


def test_an_older_copy_whose_projector_moved_to_a_newer_snapshot_stays_ready(cache):
    cache.place(MAIN, OLD_FILES[MAIN])
    cache.manifest(OLD_FILES, OLD)
    cache.place(MMPROJ, OLD_FILES[MMPROJ], commit = NEW)

    assert cache.row(prefer_local_cache = True).downloaded is True
    assert gguf_sources.cached_gguf_source_partial(REPO, QUANT, cache.old) is False


def test_a_stopped_drafter_only_update_still_offers_just_the_drafter(cache):
    cache.listing = {**OLD_FILES, DRAFTER: WITH_DRAFTER[DRAFTER]}
    for name, data in OLD_FILES.items():
        cache.place(name, data)
    cache.manifest(OLD_FILES, OLD)
    cache.manifest(cache.listing, NEW)

    assert cache.row(prefer_local_cache = True).downloaded is True
    card = cache.row()
    assert (card.partial, card.pending_drafter_filename) == (True, DRAFTER)


def test_a_retry_does_not_forget_what_the_first_attempt_recorded(cache):
    cache.place(MAIN, OLD_FILES[MAIN])
    cache.manifest(OLD_FILES, OLD)
    cache.manifest(NEW_FILES, NEW)
    cache.manifest(NEW_FILES, NEW)

    manifest = download_manifest.read_manifest("model", REPO, QUANT, hub_cache = cache.hub)
    assert manifest.older_copies == {OLD: tuple(_expected(OLD_FILES))}


def test_a_cancelled_first_download_stays_partial(cache):
    cache.place(MMPROJ, OLD_FILES[MMPROJ])
    cache.manifest(OLD_FILES, OLD)
    cache.cancel()

    assert cache.row(prefer_local_cache = True).partial is True
