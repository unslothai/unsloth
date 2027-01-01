# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import hashlib
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.inference.llama_cpp import _companion_snapshot_sibling, _mmproj_picker  # noqa: E402
from core.inference.model_capabilities import unloaded_gguf_capabilities  # noqa: E402
from utils.models import model_config  # noqa: E402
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
    blob = _gguf(snap.parent.parent / "blobs" / hashlib.sha256(name.encode()).hexdigest(), fields)
    link = snap / name
    link.parent.mkdir(parents = True, exist_ok = True)
    try:
        link.symlink_to(blob)
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        link.write_bytes(blob.read_bytes())
    return link


def _snapshot(tmp_path: Path) -> Path:
    return tmp_path / "hub" / "models--org--Qwen4-35B-A3B-abliterated-GGUF" / "snapshots" / "abc"


def test_probe_sees_the_projector_the_loader_reuses(tmp_path):
    snap = _snapshot(tmp_path)
    weight = _gguf(
        snap / "unsloth" / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", _WEIGHT
    )
    _gguf(snap / "unsloth" / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", _WEIGHT)
    projector = _gguf(
        snap / "ukisai-Swift" / "mmproj-Qwen4-35B-A3B-BF16.gguf",
        {**_PROJECTOR, "general.name": "Qwen4 Vision"},
    )

    reused = _companion_snapshot_sibling(str(weight), _mmproj_picker("org/repo", str(weight)))
    assert reused == str(projector)
    assert model_config._hf_cached_local_mmproj(str(weight)) == str(projector.resolve())
    assert is_vision_model(str(snap), gguf_variant = "UD-Q4_K_XL") is True
    assert (
        is_vision_model(str(snap), gguf_variant = "UD-Q4_K_XL", gguf_companion_roots = (str(snap),))
        is True
    )
    config = ModelConfig.from_identifier(str(snap), gguf_variant = "UD-Q4_K_XL")
    assert config.gguf_mmproj_file == str(projector.resolve())
    assert config.is_vision is True
    refused = ModelConfig.from_identifier(
        str(snap), gguf_variant = "UD-Q4_K_XL", mmproj_accept = lambda _path, _weight: False
    )
    assert refused.gguf_mmproj_file is None


def test_only_the_current_snapshot_is_searched(tmp_path):
    snap = _snapshot(tmp_path)
    weight = _gguf(snap / "unsloth" / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL.gguf", _WEIGHT)
    _gguf(snap.parent / "other-revision" / "vendor" / "mmproj-F16.gguf", _PROJECTOR)
    _gguf(
        snap / "other" / "mmproj-gemma-4-E2B-it-BF16.gguf",
        {**_PROJECTOR, "general.name": "gemma-4"},
    )

    assert is_vision_model(str(snap), gguf_variant = "UD-Q4_K_XL") is False
    own = _gguf(snap / "vendor" / "mmproj-F16.gguf", _PROJECTOR)
    assert model_config.local_gguf_projector(str(weight), str(snap)) == str(own.resolve())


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
    capabilities = unloaded_gguf_capabilities(str(weight), "org/repo", load_path = str(snap))
    assert capabilities["vision"] is True


def test_cached_symlinks_rank_by_their_snapshot_name(tmp_path):
    url = {"general.base_model.0.repo_url": "https://huggingface.co/XiaomiMiMo/MiMo-VL-7B"}
    basename = {"general.basename": "MiMo-VL"}
    for i, (folder, identity, partial) in enumerate(
        (
            ("weights", {}, False),
            ("weights", basename, False),
            ("vendor", url, False),
            ("weights", {}, True),
        )
    ):
        snap = _snapshot(tmp_path / str(i))
        fields = {
            **identity,
            **_WEIGHT,
            "general.architecture": "qwen2vl",
            "general.name": "MiMo-VL-7B",
        }
        weight = _cached(snap, "weights/MiMo-VL-7B-Q4_K_M.gguf", fields)
        proj = {**identity, **_PROJECTOR, "general.name": "MiMo VL 7B"}
        _cached(snap, f"{folder}/mmproj-MiMo-VL-7B-F16.gguf", proj)
        if partial:
            safe = _cached(
                snap, f"{folder}/mmproj-MiMo-VL-7B-BF16.gguf", {"general.architecture": "clip"}
            )
        else:
            safe = _cached(
                snap, f"{folder}/mmproj-F32.gguf", {**proj, "general.description": "F32"}
            )
        assert model_config._hf_cached_local_mmproj(str(weight)) == str(safe.resolve())
        assert ModelConfig.from_identifier(str(weight)).gguf_mmproj_file == str(safe.resolve())


def test_same_family_and_size_do_not_make_a_text_model_multimodal(tmp_path):
    snap = _snapshot(tmp_path)
    weight = _gguf(
        snap / "text/Qwen3-8B-Q4_K_M.gguf",
        {**_WEIGHT, "general.architecture": "qwen3", "general.name": "Qwen3-8B"},
    )
    _gguf(
        snap / "vision/mmproj-Qwen3-VL-8B-F16.gguf", {**_PROJECTOR, "general.name": "Qwen3-VL-8B"}
    )
    assert not is_vision_model(str(weight))
    assert ModelConfig.from_identifier(str(weight)).gguf_mmproj_file is None
    vl = _gguf(
        snap / "vision-model/Qwen3-VL-8B-Q4_K_M.gguf",
        {"general.architecture": "qwen3vl", "general.type": "model"},
    )
    assert is_vision_model(str(vl))


def test_another_sizes_projector_is_refused(tmp_path):
    snap = _snapshot(tmp_path)
    shared = {"general.basename": "Qwen3-VL"}
    weight = {**shared, "general.architecture": "qwen3vl", "general.type": "model"}
    projector = {**shared, "general.architecture": "clip", "general.type": "mmproj"}
    _cached(snap, "8B/Qwen3-VL-8B-Instruct-Q4_K_M.gguf", weight)
    _cached(snap, "2B/mmproj-Qwen3-VL-2B-Instruct-F16.gguf", projector)

    assert is_vision_model(str(snap), gguf_variant = "Q4_K_M") is False
    assert ModelConfig.from_identifier(str(snap), gguf_variant = "Q4_K_M").gguf_mmproj_file is None

    own = _cached(
        snap, "projectors/mmproj-Qwen3-VL-8B-Instruct-F16.gguf", {**projector, "general.name": "8B"}
    )
    config = ModelConfig.from_identifier(str(snap), gguf_variant = "Q4_K_M")
    assert config.gguf_mmproj_file == str(own.resolve())


def test_smolvlm_projectors_are_not_interchangeable(tmp_path):
    snap = _snapshot(tmp_path)
    shared = {"general.basename": "SmolVLM"}
    weight = _cached(
        snap,
        "256M/SmolVLM-256M-Instruct-Q4_K_M.gguf",
        {**shared, "general.type": "model", "general.architecture": "smolvlm"},
    )
    proj = {**shared, "general.type": "mmproj", "general.architecture": "clip"}
    _cached(snap, "500M/mmproj-SmolVLM-500M-Instruct-F16.gguf", proj)
    _cached(snap, "500M/mmproj-F16.gguf", proj)
    _cached(snap, "other/mmproj-F16.gguf", {**proj, "general.name": "SmolVLM 500M Instruct"})
    assert not is_vision_model(str(weight))
    own = _cached(snap, "vendor/mmproj-SmolVLM-256M-Instruct-F16.gguf", proj)
    assert ModelConfig.from_identifier(str(weight)).gguf_mmproj_file == str(own.resolve())


def test_native_grant_never_opens_a_sibling_folder(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path)
    weight = _gguf(snap / "unsloth" / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL.gguf", _WEIGHT)
    projector = _gguf(snap / "vendor" / "mmproj-Qwen4-35B-A3B-BF16.gguf", _PROJECTOR)
    inspected = []
    original = model_config.is_appledouble_metadata
    monkeypatch.setattr(
        model_config,
        "is_appledouble_metadata",
        lambda path: inspected.append(Path(path).parent.name) or original(path),
    )

    config = ModelConfig.from_identifier(str(weight), mmproj_accept = lambda _path, _weight: True)
    assert config.gguf_mmproj_file is None
    assert "vendor" not in inspected
    assert ModelConfig.from_identifier(str(weight)).gguf_mmproj_file == str(projector.resolve())


def test_nearby_projector_wins_before_snapshot_search(tmp_path):
    snap = _snapshot(tmp_path)
    weight = _gguf(snap / "unsloth" / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL.gguf", _WEIGHT)
    assert is_vision_model(str(snap), gguf_variant = "UD-Q4_K_XL") is False
    _gguf(snap / "vendor" / "mmproj-Qwen4-35B-A3B-F16.gguf", _PROJECTOR)
    assert is_vision_model(str(snap), gguf_variant = "UD-Q4_K_XL") is True
    near = _gguf(weight.parent / "mmproj-F16.gguf", _PROJECTOR)
    assert model_config.local_gguf_projector(str(weight), str(snap)) == str(near.resolve())
