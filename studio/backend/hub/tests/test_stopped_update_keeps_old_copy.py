# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A failed or cancelled update must not mark the intact copy it was replacing as partial."""

import asyncio
import hashlib
import os
from types import SimpleNamespace

import pytest

from hub.services.models import cache_inventory, gguf_variants, local_inventory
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

    def manifest(self, files, commit):
        """What the worker writes before it transfers anything."""
        older = download_manifest.older_copies_for_update(REPO, QUANT, commit, self.repo)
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


_PROJECTOR = {MMPROJ: OLD_FILES[MMPROJ]}
_NEW_PROJECTOR = {"mmproj-BF16.gguf": b"GGUF" + b"q" * 16}
_NEW_MAIN = NEW_FILES[MAIN]
UPDATES = {
    "changed": NEW_FILES,
    "same-size": {MAIN: b"GGUF" + b"s" * 96, **_PROJECTOR},
    "renamed": {MAIN.replace("-Q4", "-v2-Q4"): _NEW_MAIN, **_PROJECTOR},
    "split": {
        MAIN.replace(".gguf", f"-0000{part}-of-00002.gguf"): _NEW_MAIN + bytes([part])
        for part in (1, 2)
    }
    | _PROJECTOR,
    "renamed-projector": {MAIN: OLD_FILES[MAIN], **_NEW_PROJECTOR},
    "changed-and-renamed-projector": {MAIN: _NEW_MAIN, **_NEW_PROJECTOR},
    "adds-drafter": WITH_DRAFTER,
}
INTACT = dict.fromkeys(("hub", "picker", "row"), "downloaded")


@pytest.mark.parametrize("copies", [False, True], ids = ["symlinks", "copies"])
@pytest.mark.parametrize(
    ("update", "stopped"),
    [(update, stopped) for update in UPDATES for stopped in ("before-transfer", "mid-transfer")]
    + [("adds-drafter", "after-main-file")],
)
def test_a_stopped_update_leaves_the_older_copy_as_it_was(cache, update, stopped, copies):
    cache.listing = UPDATES[update]
    for name, data in OLD_FILES.items():
        cache.place(name, data, copy = copies)
    cache.manifest(OLD_FILES, OLD)
    # Cancelled while the worker still fetches the listing.
    cache.cancel()
    assert (cache.surfaces(), cache.row().update_available) == (INTACT, True)
    download_manifest.clear_cancel_marker("model", REPO, QUANT, hub_cache = cache.hub)

    cache.manifest(cache.listing, NEW)
    if stopped == "mid-transfer":
        cache.transfer_some()
    elif stopped == "after-main-file":
        for name, data in NEW_FILES.items():
            cache.place(name, data, copy = copies, commit = NEW)
    assert (cache.surfaces(), cache.row().update_available) == (INTACT, True)
    cache.cancel()
    assert (cache.surfaces(), cache.row().update_available) == (INTACT, True)
    assert gguf_sources.cached_gguf_source_partial(REPO, QUANT, cache.old) is False


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (OLD_FILES, {**OLD_FILES, DRAFTER: WITH_DRAFTER[DRAFTER]}),
        ({MAIN: OLD_FILES[MAIN]}, OLD_FILES),
    ],
    ids = ["drafter", "projector"],
)
def test_an_update_that_only_adds_a_companion_still_asks_for_it(cache, old, new):
    cache.listing = new
    for name, data in old.items():
        cache.place(name, data)
    cache.manifest(old, OLD)
    before = cache.surfaces()
    assert before == {**INTACT, "hub": "partial"}

    cache.manifest(new, NEW)
    cache.transfer_some()
    assert cache.surfaces() == before


def test_the_recorded_hashes_find_the_update_without_the_old_revision_on_the_hub(
    cache, monkeypatch
):
    monkeypatch.setattr(gguf_variants, "_snapshot_file_hashes", lambda *_args: {})
    cache.listing = UPDATES["same-size"]
    for name, data in OLD_FILES.items():
        cache.place(name, data, copy = True)
    cache.manifest(OLD_FILES, OLD)
    cache.manifest(cache.listing, NEW)
    cache.transfer_some()

    assert (cache.surfaces(), cache.row().update_available) == (INTACT, True)


@pytest.mark.parametrize("copies", [False, True], ids = ["symlinks", "copies"])
@pytest.mark.parametrize("adds", [{}, {DRAFTER: WITH_DRAFTER[DRAFTER]}], ids = ["", "drafter"])
def test_a_record_without_hashes_does_not_hide_the_ones_on_disk(cache, adds, copies):
    cache.listing = {**UPDATES["same-size"], **adds}
    for name, data in OLD_FILES.items():
        cache.place(name, data, copy = copies)
    sizes = [download_manifest.ExpectedFile(name, len(data)) for name, data in OLD_FILES.items()]
    assert download_manifest.write_manifest(
        "model",
        REPO,
        QUANT,
        sizes,
        "http",
        hub_cache = cache.hub,
        commit_hash = OLD,
        metadata_derived = True,
    )
    assert (cache.surfaces(), cache.row().update_available) == (INTACT, True)

    cache.manifest(cache.listing, NEW)
    cache.transfer_some()
    assert (cache.surfaces(), cache.row().update_available) == (INTACT, True)


@pytest.mark.parametrize("copies", [False, True], ids = ["symlinks", "copies"])
@pytest.mark.parametrize("cancelled", [False, True], ids = ["", "after-a-cancelled-update"])
def test_an_update_finished_by_another_client_is_not_offered_again(cache, cancelled, copies):
    for name, data in OLD_FILES.items():
        cache.place(name, data, copy = copies)
    cache.manifest(OLD_FILES, OLD)
    if cancelled:
        cache.cancel()
    for name, data in NEW_FILES.items():
        cache.place(name, data, copy = copies, commit = NEW)
    (cache.repo / "refs" / "main").write_text(NEW)

    row = cache.row()
    assert (row.downloaded, row.partial, row.update_available) == (True, False, False)


@pytest.mark.parametrize("damage", ["truncated", "missing-projector"])
def test_an_older_copy_that_does_not_match_its_record_stays_partial(cache, damage):
    for name, data in OLD_FILES.items():
        cache.place(name, data)
    cache.manifest(OLD_FILES, OLD)
    cache.manifest(NEW_FILES, NEW)
    if damage == "truncated":
        os.truncate(cache.old / MAIN, 25)
    else:
        (cache.old / MMPROJ).unlink()

    assert set(cache.surfaces().values()) == {"partial"}


@pytest.mark.parametrize("copies", [False, True], ids = ["symlinks", "copies"])
def test_an_older_copy_published_without_all_its_shards_stays_partial(cache, copies):
    cache.listing = UPDATES["split"]
    first, second = (name for name in cache.listing if name != MMPROJ)
    old = {name: data for name, data in cache.listing.items() if name != second}
    for name, data in old.items():
        cache.place(name, data, copy = copies)
    cache.manifest(old, OLD)
    cache.manifest(cache.listing, NEW)
    for name, data in old.items():
        cache.place(name, data, copy = copies, commit = NEW)
    unfinished = cache.repo / "blobs" / f"{_sha(cache.listing[second])}.incomplete"
    unfinished.write_bytes(b"GGUF")
    assert set(cache.surfaces().values()) == {"partial"}

    unfinished.unlink()
    cache.place(second, cache.listing[second], copy = copies, commit = NEW)
    assert (cache.surfaces(), cache.row().update_available) == (INTACT, False)


def test_an_older_copy_without_a_record_is_not_called_whole(cache):
    for name, data in OLD_FILES.items():
        cache.place(name, data)
    cache.manifest(NEW_FILES, NEW)

    assert inventory_scan.whole_recorded_copy(REPO, QUANT, cache.repo) is None
    assert set(cache.surfaces().values()) == {"partial"}


def test_a_finished_update_is_judged_by_the_new_record(cache):
    for name, data in OLD_FILES.items():
        cache.place(name, data)
    cache.manifest(OLD_FILES, OLD)
    cache.manifest(NEW_FILES, NEW)
    for name, data in NEW_FILES.items():
        cache.place(name, data, commit = NEW)

    assert (cache.surfaces(), cache.row().update_available) == (INTACT, False)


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


@pytest.mark.parametrize("active", [True, False], ids = ["active-cache", "remembered-cache"])
@pytest.mark.parametrize(
    "stopped", ["mid-transfer", "after-projector", "after-main-file", "before-a-second-update"]
)
@pytest.mark.parametrize("update", ["changed-and-renamed-projector", "adds-drafter", "split"])
def test_the_rows_open_the_copy_that_is_whole(
    cache, monkeypatch, tmp_path, update, stopped, active
):
    from utils import hf_cache_settings

    current = cache.hub if active else tmp_path / "current"
    monkeypatch.setattr(
        hf_cache_settings,
        "get_hf_cache_paths",
        lambda: SimpleNamespace(hub_cache = current, source = "environment"),
    )
    cache.listing = UPDATES[update]
    for name, data in OLD_FILES.items():
        cache.place(name, data)
    cache.manifest(OLD_FILES, OLD)
    cache.manifest(cache.listing, NEW)
    if stopped == "mid-transfer":
        cache.transfer_some()
    else:
        done = next(n for n in cache.listing if ("mmproj" in n) == (stopped == "after-projector"))
        cache.place(done, cache.listing[done], commit = NEW)
    if stopped == "before-a-second-update":
        cache.manifest(cache.listing, "c" * 40)
    os.utime(cache.old, (1, 1))

    inventory_scan.invalidate_hf_cache_scans()
    (row,) = asyncio.run(cache_inventory.list_cached_gguf_response())["cached"]
    (local,) = local_inventory._scan_hf_cache(
        cache.hub, active_cache = active, active_hub_cache = current
    )
    assert (row["partial"], local.partial, local.model_format) == (False, False, "gguf")
    if not active:
        assert row["load_id"] == local.load_id == str(cache.old)
        variant = cache.row(prefer_local_cache = True, local_path = row["load_id"])
        assert (variant.downloaded, variant.partial) == (True, False)


def test_a_quant_the_newer_snapshot_serves_keeps_it_selected(cache):
    for name, data in OLD_FILES.items():
        cache.place(name, data)
    cache.manifest(OLD_FILES, OLD)
    cache.manifest(WITH_DRAFTER, NEW)
    cache.place(MAIN, NEW_FILES[MAIN], commit = NEW)
    new = cache.old.with_name(NEW)
    assert inventory_scan.kept_copy_snapshot(REPO, cache.repo, new) == cache.old

    cache.place(MAIN.replace(QUANT, "Q8_0"), b"GGUF" + b"8" * 40, commit = NEW)
    assert inventory_scan.kept_copy_snapshot(REPO, cache.repo, new) is None


def test_other_weights_in_the_newer_snapshot_keep_their_row(cache):
    for name, data in OLD_FILES.items():
        cache.place(name, data)
    cache.manifest(OLD_FILES, OLD)
    cache.manifest(NEW_FILES, NEW)
    cache.place("config.json", b'{"model_type": "llama"}', commit = NEW)
    cache.place("model.safetensors", b"w" * 64, commit = NEW)
    os.utime(cache.old, (1, 1))

    inventory_scan.invalidate_hf_cache_scans()
    rows = local_inventory._scan_hf_cache(cache.hub, active_hub_cache = cache.hub)
    assert "safetensors" in {row.model_format for row in rows}
