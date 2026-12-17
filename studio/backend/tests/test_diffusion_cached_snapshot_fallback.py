# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Older-snapshot fallback for cached Qwen-Image-2.1 files: never trust a stale, damaged or tombstoned entry.
CPU, no network."""

from __future__ import annotations

import os
import time
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from core.inference.diffusion_compat import _cached_hub_snapshot_file

REPO = "unsloth/Qwen-Image-2.1-FP8"
FILE = "vae/qwen_image_2.1_vae_bf16.safetensors"


class _Cache:
    def __init__(self, root: Path):
        self.root = root
        self.repo = root / ("models--" + REPO.replace("/", "--"))
        (self.repo / "refs").mkdir(parents = True)
        (self.repo / "blobs").mkdir()
        self._stamp = time.time() - 1000

    def snapshot(
        self,
        rev: str,
        data: bytes | None = None,
        *,
        dangling: bool = False,
    ) -> Path:
        snap = self.repo / "snapshots" / rev
        snap.mkdir(parents = True, exist_ok = True)
        entry = snap / FILE
        if data is not None or dangling:
            entry.parent.mkdir(parents = True, exist_ok = True)
            blob = self.repo / "blobs" / (rev[:8] + "blob")
            if not dangling:
                blob.write_bytes(data)
            os.symlink(os.path.relpath(blob, entry.parent), entry)
        # Explicit, increasing mtimes so "newest" does not depend on the filesystem clock resolution.
        self._stamp += 10
        for p in (snap, entry):
            if p.exists() or p.is_symlink():
                os.utime(p, (self._stamp, self._stamp), follow_symlinks = False)
        return entry

    def tombstone(self, rev: str) -> None:
        t = self.repo / ".no_exist" / rev / FILE
        t.parent.mkdir(parents = True, exist_ok = True)
        t.write_bytes(b"")
        self._stamp += 10
        os.utime(t, (self._stamp, self._stamp))

    def main(self, rev: str) -> None:
        (self.repo / "refs" / "main").write_text(rev)


@pytest.fixture
def cache(tmp_path):
    return _Cache(tmp_path / "hub")


A, B, C = ("a" * 40, "b" * 40, "c" * 40)


def _find(cache, allow = True):
    return _cached_hub_snapshot_file(REPO, FILE, str(cache.root), allow_older_snapshots = allow)


def test_refs_main_entry_wins_and_no_fallback_without_opt_in(cache):
    cache.snapshot(A, b"old")
    cache.snapshot(B, b"new")
    cache.main(B)
    assert Path(_find(cache)).read_bytes() == b"new"
    cache.main(C)
    cache.snapshot(C)
    assert _find(cache, allow = False) is None
    # The newest older snapshot (B) wins over A.
    assert Path(_find(cache)).read_bytes() == b"new"


def test_older_snapshot_found_only_when_refs_main_has_no_entry(cache):
    cache.snapshot(A, b"old")
    cache.snapshot(B)
    cache.main(B)
    assert Path(_find(cache)).read_bytes() == b"old"
    assert _find(cache, allow = False) is None


def test_tombstone_at_refs_main_blocks_the_fallback(cache):
    cache.snapshot(A, b"old")
    cache.snapshot(B)
    cache.main(B)
    cache.tombstone(B)
    assert _find(cache) is None


def test_dangling_refs_main_entry_blocks_the_fallback(cache):
    cache.snapshot(A, b"old")
    cache.snapshot(B, dangling = True)
    cache.main(B)
    assert _find(cache) is None


def test_newest_older_snapshot_damaged_does_not_fall_through_to_an_older_one(cache):
    cache.snapshot(A, b"oldest-valid")
    cache.snapshot(B, dangling = True)  # newer than A, blob gone
    cache.snapshot(C)
    cache.main(C)
    assert _find(cache) is None


def test_newest_older_snapshot_tombstoned_does_not_fall_through(cache):
    cache.snapshot(A, b"oldest-valid")
    cache.snapshot(B)
    cache.tombstone(B)  # B said the file does not exist, after A had it
    cache.snapshot(C)
    cache.main(C)
    assert _find(cache) is None


def test_missing_refs_or_snapshots_is_none(cache):
    assert _find(cache) is None
    cache.main(B)
    assert _find(cache) is None


def test_gguf_vae_rejects_an_older_snapshot_with_the_wrong_layout(tmp_path, monkeypatch):
    """Same byte count, different tensors: the layout digest must refuse it for the GGUF and the offline pipeline."""
    from huggingface_hub import constants
    from safetensors.torch import save_file

    from core.inference import diffusion_hosted_vae as hv
    from core.inference.diffusion_dense_twins import tensor_digest
    from core.inference.diffusion_families import detect_family
    from core.inference.diffusion_te_prequant import TE_PREQUANT_MIRROR_ENV

    monkeypatch.delenv(TE_PREQUANT_MIRROR_ENV, raising = False)
    monkeypatch.delenv(hv.HOSTED_VAE_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_QWEN_CACHED_VAE_SNAPSHOT", raising = False)
    good = tmp_path / "good.safetensors"
    bad = tmp_path / "bad.safetensors"
    save_file({"w": torch.zeros(4, 4, dtype = torch.bfloat16)}, str(good))
    save_file({"v": torch.zeros(4, 4, dtype = torch.bfloat16)}, str(bad))
    assert good.stat().st_size == bad.stat().st_size
    monkeypatch.setattr(hv, "_QWEN21_VAE_BYTES", good.stat().st_size)
    monkeypatch.setattr(hv, "_QWEN21_VAE_LAYOUT", tensor_digest([str(good)]))
    cache = _Cache(tmp_path / "hub")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache.root))
    cache.snapshot(A, bad.read_bytes())
    cache.snapshot(B)
    cache.main(B)
    fam = detect_family("Qwen/Qwen-Image-2.1")
    kw = dict(kind = "gguf", dtype = torch.bfloat16, cache_dir = str(cache.root))
    with hv.cached_hosted_vae_scope():
        assert hv.hosted_vae_plan_files(fam, "Qwen/Qwen-Image-2.1", **kw) == {}
    # The control: the right layout in the same place is reused.
    (cache.repo / "blobs" / (A[:8] + "blob")).write_bytes(good.read_bytes())
    with hv.cached_hosted_vae_scope():
        assert hv.hosted_vae_plan_files(fam, "Qwen/Qwen-Image-2.1", **kw)


def test_older_encoder_with_a_foreign_header_is_not_reused(tmp_path, monkeypatch):
    import huggingface_hub
    from utils import hf_cache_settings

    import core.inference.diffusion_te_prequant as tpq
    from core.inference.diffusion_precision import resolve_te_quant_request

    from .test_diffusion_te_int8_convrot import (
        BASE,
        CUDA_BF16,
        FP8_NAME,
        _container,
        _encoder,
        get_family,
    )
    from .test_diffusion_te_int8_convrot import REPO as TE_REPO

    monkeypatch.delenv(tpq.TE_PREQUANT_MIRROR_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_QWEN_CACHED_TE_SNAPSHOT", raising = False)
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: str(tmp_path))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    repo = tmp_path / ("models--" + TE_REPO.replace("/", "--"))
    (repo / "refs").mkdir(parents = True)
    old, new = (repo / "snapshots" / (c * 40) for c in "ab")
    old.mkdir(parents = True)
    new.mkdir()
    enc = _encoder().to(torch.bfloat16)
    # A header from another scheme under the FP8 name (e.g. a partial re-upload): never reused.
    path = _container(old, FP8_NAME, enc.state_dict(), tpq.TE_PREQUANT_FORMAT, "int8")
    (repo / "refs" / "main").write_text(new.name)
    fam = get_family("qwen-image-2.1")
    mode = resolve_te_quant_request(None, fam.te_quant_auto)[0]
    with tpq.cached_te_pick_scope():
        sources = tpq.te_prequant_sources_for_base(fam, BASE, te_quant_mode = mode, target = CUDA_BF16)
        assert sources["text_encoder"].cached_bytes == 0
        assert (
            sources["text_encoder"].filename != path.name
            or not sources["text_encoder"].cached_bytes
        )
