# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A repo that files quants per vendor (``unsloth/UD-Q4_K_XL/*.gguf``) and projectors per vendor
(``other/mmproj-*.gguf``): the loader reuses whichever projector the snapshot holds, so the
auto-switch vision probe must accept the same snapshot instead of refusing image input."""

from __future__ import annotations

import hashlib
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.inference.llama_cpp import _companion_snapshot_sibling, _mmproj_picker  # noqa: E402
from core.inference.model_capabilities import unloaded_gguf_capabilities  # noqa: E402
from utils.models.model_config import ModelConfig, is_vision_model  # noqa: E402

_GGUF_MAGIC = 0x46554747
_WEIGHT = {
    "general.architecture": "qwen4exp",
    "general.type": "model",
    "general.name": "Qwen4-35B-A3B",
}
_PROJECTOR = {
    "general.architecture": "clip",
    "general.type": "mmproj",
    "general.name": "Qwen4 35B A3B",
}


def _gguf(path: Path, fields: dict) -> Path:
    body = b""
    for key, value in fields.items():
        kb = key.encode()
        body += struct.pack("<Q", len(kb)) + kb
        body += struct.pack("<IQ", 8, len(value.encode())) + value.encode()
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_bytes(struct.pack("<IIQQ", _GGUF_MAGIC, 3, 0, len(fields)) + body + b"\0" * 4096)
    return path


def _cached(snap: Path, name: str, fields: dict) -> Path:
    """The HF cache layout: a named symlink to a blob whose own name says nothing."""
    blob = _gguf(snap.parent.parent / "blobs" / hashlib.sha256(name.encode()).hexdigest(), fields)
    link = snap / name
    link.parent.mkdir(parents = True, exist_ok = True)
    try:
        link.symlink_to(blob)
    except OSError:
        pytest.skip("symlinks unavailable")
    return link


def _snapshot(tmp_path: Path) -> Path:
    return tmp_path / "hub" / "models--org--Qwen4-35B-A3B-abliterated-GGUF" / "snapshots" / "abc"


def test_probe_sees_the_projector_the_loader_reuses(tmp_path):
    snap = _snapshot(tmp_path)
    weight = _gguf(
        snap / "unsloth" / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", _WEIGHT
    )
    _gguf(snap / "unsloth" / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", _WEIGHT)
    projector = _gguf(snap / "vendor" / "mmproj-Qwen4-35B-A3B-BF16.gguf", _PROJECTOR)

    reused = _companion_snapshot_sibling(str(weight), _mmproj_picker("org/repo", str(weight)))
    assert reused == str(projector)
    assert is_vision_model(str(snap), gguf_variant = "UD-Q4_K_XL") is True
    assert (
        is_vision_model(str(snap), gguf_variant = "UD-Q4_K_XL", gguf_companion_roots = (str(snap),))
        is True
    )
    # The auto-switch reload loads the snapshot path, so it must launch with the projector too.
    config = ModelConfig.from_identifier(str(snap), gguf_variant = "UD-Q4_K_XL")
    assert config.gguf_mmproj_file == str(projector.resolve())
    assert config.is_vision is True
    refused = ModelConfig.from_identifier(
        str(snap), gguf_variant = "UD-Q4_K_XL", mmproj_accept = lambda _path, _weight: False
    )
    assert refused.gguf_mmproj_file is None


def test_another_models_projector_in_a_sibling_folder_is_refused(tmp_path):
    snap = _snapshot(tmp_path)
    _gguf(snap / "unsloth" / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL.gguf", _WEIGHT)
    _gguf(
        snap / "other" / "mmproj-gemma-4-E2B-it-BF16.gguf",
        {**_PROJECTOR, "general.name": "gemma-4"},
    )

    assert is_vision_model(str(snap), gguf_variant = "UD-Q4_K_XL") is False


def test_cached_symlinks_pair_by_their_snapshot_name(tmp_path):
    snap = _snapshot(tmp_path)
    weight = _cached(snap, "unsloth/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL.gguf", _WEIGHT)
    _cached(
        snap, "other/mmproj-gemma-4-E2B-it-BF16.gguf", {**_PROJECTOR, "general.name": "gemma-4"}
    )

    assert is_vision_model(str(snap), gguf_variant = "UD-Q4_K_XL") is False
    config = ModelConfig.from_identifier(str(snap), gguf_variant = "UD-Q4_K_XL")
    assert config.gguf_mmproj_file is None

    projector = _cached(snap, "vendor/mmproj-Qwen4-35B-A3B-BF16.gguf", _PROJECTOR)
    assert is_vision_model(str(snap), gguf_variant = "UD-Q4_K_XL") is True
    config = ModelConfig.from_identifier(str(snap), gguf_variant = "UD-Q4_K_XL")
    assert config.gguf_mmproj_file == str(projector.resolve())
    # /v1/models describes the unloaded model by the same lookup.
    capabilities = unloaded_gguf_capabilities(str(weight), "org/repo", load_path = str(snap))
    assert capabilities["vision"] is True


def test_text_only_snapshot_stays_text_only(tmp_path):
    snap = _snapshot(tmp_path)
    _gguf(snap / "unsloth" / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL.gguf", _WEIGHT)

    assert is_vision_model(str(snap), gguf_variant = "UD-Q4_K_XL") is False
