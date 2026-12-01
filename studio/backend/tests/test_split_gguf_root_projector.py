# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.models.model_config import ModelConfig  # noqa: E402

_GGUF_MAGIC = 0x46554747
_WEIGHT = {"general.architecture": "qwen3vl", "general.basename": "Qwen3-VL"}
_PROJECTOR = {
    "general.type": "mmproj",
    "general.architecture": "clip",
    "general.basename": "Qwen3-VL",
}


def _gguf(path: Path, fields: dict) -> Path:
    body = b""
    for key, value in fields.items():
        kb, vb = key.encode(), value.encode()
        body += struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 8)
        body += struct.pack("<Q", len(vb)) + vb
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_bytes(struct.pack("<IIQQ", _GGUF_MAGIC, 3, 0, len(fields)) + body + b"\0" * 4096)
    return path


def _split_model(
    model_dir: Path,
    shard_dir: str,
    quant: str,
    *,
    projector: bool = True,
) -> Path:
    stem = f"Qwen3-VL-8B-Instruct-{quant}"
    first = _gguf(model_dir / shard_dir / f"{stem}-00001-of-00002.gguf", _WEIGHT)
    _gguf(model_dir / shard_dir / f"{stem}-00002-of-00002.gguf", _WEIGHT)
    if projector:
        _gguf(model_dir / "mmproj-Qwen3-VL-8B-Instruct-F16.gguf", _PROJECTOR)
    return first


@pytest.fixture
def register_folder(tmp_path, monkeypatch):
    from storage import studio_db

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    monkeypatch.setattr(studio_db, "_denied_path_prefixes", lambda: [])
    yield lambda folder: studio_db.add_scan_folder(str(folder))
    studio_db.close_wal_keeper()


@pytest.mark.parametrize(
    ("shard_dir", "quant"),
    [
        ("Qwen3-VL-8B-Instruct-Q4_K_M", "Q4_K_M"),
        ("Qwen3-VL-8B-Instruct-UD-Q4_K_XL", "UD-Q4_K_XL"),
        ("Qwen3-VL-8B-Instruct-IQ4_XS-3.53bpw", "IQ4_XS"),
        ("Q4_K_M", "Q4_K_M"),
        ("UD-Q4_K_XL", "UD-Q4_K_XL"),
    ],
)
def test_imported_split_gguf_keeps_its_root_projector(tmp_path, register_folder, shard_dir, quant):
    model_dir = tmp_path / "Qwen3-VL-8B-Instruct-GGUF"
    first = _split_model(model_dir, shard_dir, quant)
    register_folder(model_dir)

    config = ModelConfig.from_identifier(str(first.parent), gguf_variant = quant)

    assert config.gguf_file == str(first)
    assert config.gguf_mmproj_file == str(model_dir / "mmproj-Qwen3-VL-8B-Instruct-F16.gguf")
    assert config.is_vision is True


def test_another_models_projector_stays_out_of_scope(tmp_path, register_folder):
    library = tmp_path / "models"
    first = _split_model(
        library / "Qwen3-VL-8B-Instruct-GGUF",
        "Qwen3-VL-8B-Instruct-Q4_K_M",
        "Q4_K_M",
        projector = False,
    )
    _split_model(library / "Other-VL-GGUF", "Other-VL-Q4_K_M", "Q4_K_M")
    register_folder(library)

    config = ModelConfig.from_identifier(str(first.parent), gguf_variant = "Q4_K_M")

    assert config.gguf_file == str(first)
    assert config.gguf_mmproj_file is None
    assert config.is_vision is False


@pytest.mark.parametrize("registered", [False, True])
def test_search_never_leaves_the_imported_folder(tmp_path, register_folder, registered):
    model_dir = tmp_path / "Qwen3-VL-8B-Instruct-GGUF"
    first = _split_model(model_dir, "Qwen3-VL-8B-Instruct-Q4_K_M", "Q4_K_M")
    if registered:
        register_folder(first.parent)

    config = ModelConfig.from_identifier(str(first.parent), gguf_variant = "Q4_K_M")

    assert config.gguf_file == str(first)
    assert config.gguf_mmproj_file is None
