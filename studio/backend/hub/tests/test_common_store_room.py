# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The room check of a download, where huggingface_hub 1.32+ links files that another model has."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_shared_files import (  # noqa: E402, F401
    A,
    B,
    ENCODER,
    FILES,
    VAE,
    _download,
    _sha,
    _snapshot,
    hub,
)

ENCODER_B = "te/encoder.safetensors"
NEW = sum(map(len, FILES[B].values())) - len(ENCODER) - len(VAE)
ROOM = NEW + 1000


@pytest.fixture
def stored(tmp_path, hub):  # noqa: F811
    """The first model is on the disk, its encoder and VAE in the common store, as an Xet download leaves them."""
    shared = pytest.importorskip("huggingface_hub.utils._shared_blobs")
    try:
        (tmp_path / "probe").symlink_to(tmp_path)
    except OSError:
        pytest.skip(reason = "this account cannot make symlinks")
    _download(tmp_path, hub, A, symlinks = "yes")
    root = tmp_path / "hub"
    for data in (ENCODER, VAE):
        hub.xet[_sha(data)] = hashlib.sha256(b"xet" + data[:64]).hexdigest()
        assert shared.publish_blob_to_shared_store(
            blob_path = str(root / "models--Org--Family-Turbo" / "blobs" / _sha(data)),
            xet_hash = hub.xet[_sha(data)],
            cache_dir = root,
            expected_size = len(data),
        )
    return root


def _fetched(hub) -> int:  # noqa: F811
    return sum(n for (repo, _name), n in hub.fetched.items() if repo == B)


def _blobs(root) -> list[Path]:
    return list((root / "models--Org--Family-Base").glob("blobs/*"))


def test_a_download_that_fits_is_not_refused(tmp_path, hub, stored):  # noqa: F811
    _download(tmp_path, hub, B, symlinks = "yes", xet = True, free = ROOM)
    assert _fetched(hub) == NEW
    assert (_snapshot(tmp_path, B) / ENCODER_B).read_bytes() == ENCODER


def test_with_too_little_room_nothing_is_fetched_and_nothing_stays(tmp_path, hub, stored):  # noqa: F811
    said = _download(tmp_path, hub, B, symlinks = "yes", xet = True, free = NEW - 1, ok = False)
    assert "Not enough disk space" in said
    assert _fetched(hub) == 0 and not _blobs(stored)
    # The first model still has its files, and gives the room back when it is deleted.
    assert (_snapshot(tmp_path, A) / "text_encoder/model.safetensors").read_bytes() == ENCODER


@pytest.mark.parametrize("why", ["http", "size", "gated", "no xet"])
def test_a_file_that_will_not_be_linked_needs_its_room(tmp_path, hub, stored, why):  # noqa: F811
    if why == "size":
        for path in stored.glob("blobs/??/*"):
            if "." not in path.name:
                path.chmod(0o644)
                path.write_bytes(path.read_bytes()[:-1])
    elif why == "gated":
        hub.gated.add(B)
    elif why == "no xet":
        hub.xet.clear()
    said = _download(tmp_path, hub, B, symlinks = "yes", xet = why != "http", free = ROOM, ok = False)
    assert "Not enough disk space" in said
    assert _fetched(hub) == 0 and not _blobs(stored)


def test_a_change_to_http_after_the_check_fetches_no_linked_file(tmp_path, hub, stored):  # noqa: F811
    """Stopped after the check: the links stay, and the next try, over HTTP, needs no more room."""
    real, hub.files[B] = hub.files[B], _Vanishing(hub.files[B])
    _download(tmp_path, hub, B, symlinks = "yes", xet = True, free = ROOM, ok = False)
    hub.files[B] = real
    assert {blob.name for blob in _blobs(stored)} >= {_sha(ENCODER), _sha(VAE)}
    hub.fetched.clear()
    _download(tmp_path, hub, B, symlinks = "yes", xet = False, free = ROOM)
    assert _fetched(hub) <= NEW
    assert (_snapshot(tmp_path, B) / ENCODER_B).read_bytes() == ENCODER


class _Vanishing(dict):
    """The listing names the new weights, the Hub cannot send them."""

    def get(
        self,
        name,
        default = None,
    ):
        return default if name == "transformer.safetensors" else super().get(name, default)


def _link(
    root,
    hub,
    repo_type = "model",
    head = None,
):  # noqa: F811
    """What a worker does between the listing and the room check."""
    from hub.utils.common_store import link_stored_files

    files = [SimpleNamespace(path = _sha(d), size = len(d), sha256 = _sha(d)) for d in (ENCODER, VAE)]
    sizes = {item.sha256: item.size for item in files}

    def answer(sha):
        xet = SimpleNamespace(file_hash = hub.xet[sha])
        return SimpleNamespace(etag = sha, size = sizes[sha], xet_file_data = xet)

    return link_stored_files(repo_type, B, files, root, head = head or answer)


def _stored_files(root) -> int:
    from huggingface_hub.utils._shared_blobs import shared_store_blob_paths
    return len(shared_store_blob_paths(root))


@pytest.mark.parametrize("repo_type", ["model", "dataset"])
def test_a_killed_download_does_not_keep_the_files_for_ever(hub, stored, repo_type):  # noqa: F811
    from hub.utils.hf_cache_state import purge_repo_cache_dirs

    assert len(_link(stored, hub, repo_type)) == 2
    assert purge_repo_cache_dirs("model", A, root = stored)
    assert _stored_files(stored) == 2
    assert purge_repo_cache_dirs(repo_type, B, root = stored)
    assert _stored_files(stored) == 0


def test_a_refusal_keeps_a_file_that_another_variant_uses_by_now(hub, stored):  # noqa: F811
    from hub.utils.common_store import unlink_stored_files

    linked = _link(stored, hub)
    used = stored / "models--Org--Family-Base" / "snapshots" / ("b" * 40) / "encoder.safetensors"
    used.parent.mkdir(parents = True)
    used.symlink_to(os.path.relpath(linked[0], used.parent))
    unlink_stored_files(linked, stored)
    assert used.read_bytes() == ENCODER
    assert _blobs(stored) == [linked[0]]


def test_a_cancel_while_linking_takes_the_links_back(hub, stored, monkeypatch):  # noqa: F811
    from huggingface_hub.utils import _shared_blobs

    real, done = _shared_blobs.try_link_from_shared_store, []

    def cancelled_at_the_second(**kwargs):
        if done:
            raise SystemExit(130)
        done.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(_shared_blobs, "try_link_from_shared_store", cancelled_at_the_second)
    with pytest.raises(SystemExit):
        _link(stored, hub)
    assert done and not _blobs(stored)


def test_a_hub_that_does_not_answer_is_not_asked_for_every_file(hub, stored, monkeypatch):  # noqa: F811
    from hub.utils import common_store

    asked = []

    def fails(name):
        asked.append(name)
        raise OSError("no answer")

    files = [
        SimpleNamespace(path = str(i), size = len(VAE), sha256 = hashlib.sha256(b"%d" % i).hexdigest())
        for i in range(500)
    ]
    assert common_store.link_stored_files("dataset", B, files, stored, head = fails) == []
    assert 1 <= len(asked) <= 8
    monkeypatch.setattr(common_store, "_ASK_SECONDS", -1.0)
    asked.clear()
    assert _link(stored, hub, head = fails) == [] and not asked
