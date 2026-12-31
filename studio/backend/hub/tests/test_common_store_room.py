# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The room check of a download, where huggingface_hub 1.32+ links files that another model has."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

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
        pytest.skip("this account cannot make symlinks")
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
