# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.models.model_config import (  # noqa: E402
    ModelConfig,
    _detect_split_quant_root_mmproj,
    is_vision_model,
)

_GGUF_MAGIC = 0x46554747
_WEIGHT = {
    "general.architecture": "qwen3vl",
    "general.basename": "Qwen3-VL",
    "general.organization": "Qwen",
}
_PROJECTOR = {
    "general.type": "mmproj",
    "general.architecture": "clip",
    "general.basename": "Qwen3-VL",
}


def _gguf(path: Path, fields: dict) -> Path:
    body = b""
    for key, value in fields.items():
        kb = key.encode()
        body += struct.pack("<Q", len(kb)) + kb
        if isinstance(value, int):
            body += struct.pack("<II", 4, value)
        else:
            body += struct.pack("<IQ", 8, len(value.encode())) + value.encode()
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
        ("Qwen3-VL-8B-Instruct-IQ4_XS-3.53bpw", "IQ4_XS-3.53bpw"),
        ("Q4_K_M", "Q4_K_M"),
        ("UD-Q4_K_XL", "UD-Q4_K_XL"),
    ],
)
def test_imported_split_gguf_keeps_its_root_projector(
    tmp_path, register_folder, monkeypatch, shard_dir, quant
):
    model_dir = tmp_path / "Qwen3-VL-8B-Instruct-GGUF"
    first = _split_model(model_dir, shard_dir, quant)
    register_folder(model_dir)

    config = ModelConfig.from_identifier(str(first.parent), gguf_variant = quant)

    assert config.gguf_file == str(first)
    assert config.gguf_mmproj_file == str(model_dir / "mmproj-Qwen3-VL-8B-Instruct-F16.gguf")
    assert config.is_vision is True
    assert is_vision_model(str(first.parent), gguf_variant = quant) is True
    from utils.models import model_config

    # A native grant or explicit companion roots never reach the parent listing.
    monkeypatch.setattr(
        model_config,
        "_detect_split_quant_root_mmproj",
        lambda _gguf: pytest.fail("native grant reached the root projector fallback"),
    )
    refused = ModelConfig.from_identifier(
        str(first.parent), gguf_variant = quant, mmproj_accept = lambda _path, _weight: False
    )
    assert refused.gguf_mmproj_file is None
    granted_roots = (str(first.parent),)
    assert is_vision_model(str(first), gguf_companion_roots = granted_roots) is False
    granted = ModelConfig.from_identifier(str(first), gguf_companion_roots = granted_roots)
    assert granted.gguf_mmproj_file is None


@pytest.mark.parametrize("registered", [False, True])
def test_search_never_leaves_the_imported_folder(
    tmp_path, register_folder, monkeypatch, registered
):
    from utils.models import model_config

    model_dir = tmp_path / "Qwen3-VL-8B-Instruct-GGUF"
    first = _split_model(model_dir, "Qwen3-VL-8B-Instruct-Q4_K_M", "Q4_K_M")
    if registered:
        register_folder(first.parent)
    listed = []
    iter_gguf_files = model_config._iter_gguf_files
    monkeypatch.setattr(
        model_config,
        "_iter_gguf_files",
        lambda directory, **kw: listed.append(Path(directory)) or iter_gguf_files(directory, **kw),
    )

    config = ModelConfig.from_identifier(str(first.parent), gguf_variant = "Q4_K_M")

    assert config.gguf_file == str(first)
    assert config.gguf_mmproj_file is None
    assert model_dir.resolve() not in listed


def test_a_directory_alias_cannot_widen_the_search_above_the_scan_folder(
    tmp_path, register_folder, monkeypatch
):
    from utils.models import model_config

    scan = tmp_path / "scan"
    first = _split_model(scan / "real", "Qwen3-VL-8B-Instruct-Q4_K_M", "Q4_K_M")
    (tmp_path / "Qwen3-VL-8B-Instruct-Q4_K_M").symlink_to(first.parent)
    # Lexically inside the scan folder, but its parent resolves above it.
    (scan / "up").symlink_to(tmp_path)
    register_folder(scan)
    listed = []
    iter_gguf_files = model_config._iter_gguf_files
    monkeypatch.setattr(
        model_config,
        "_iter_gguf_files",
        lambda directory, **kw: listed.append(Path(directory)) or iter_gguf_files(directory, **kw),
    )

    aliased = scan / "up" / first.parent.name / first.name
    found = _detect_split_quant_root_mmproj(str(aliased))

    assert found == str((scan / "real" / "mmproj-Qwen3-VL-8B-Instruct-F16.gguf").resolve())
    assert tmp_path.resolve() not in listed


@pytest.mark.parametrize(
    "weight",
    [
        "gemma-3-4b-it-Q4_K_M/gemma-3-4b-it-Q4_K_M.gguf",
        "DeepSeek-V3-UD-Q2_K_XL/model-00001-of-00002.gguf",
        "my-finetune/my-finetune-00001-of-00002.gguf",
    ],
)
def test_a_quant_named_model_folder_borrows_nothing_from_its_library(
    tmp_path, register_folder, weight
):
    library = tmp_path / "models"
    first = _gguf(library / weight, _WEIGHT)
    _gguf(library / "mmproj-F16.gguf", {**_PROJECTOR, "general.organization": "Qwen"})
    register_folder(library)

    assert _detect_split_quant_root_mmproj(str(first)) is None


def test_a_symlink_then_dotdot_cannot_reach_outside_the_scan_folder(tmp_path, register_folder):
    outside = tmp_path / "outside"
    _split_model(outside, "Qwen3-VL-8B-Instruct-Q4_K_M", "Q4_K_M")
    (outside / "elsewhere").mkdir()
    library = tmp_path / "models"
    _gguf(library / "mmproj-Qwen3-VL-8B-Instruct-F16.gguf", _PROJECTOR)
    (library / "link").symlink_to(outside / "elsewhere")
    register_folder(library)
    selected = f"{library}/link/../Qwen3-VL-8B-Instruct-Q4_K_M"
    weight = f"{selected}/Qwen3-VL-8B-Instruct-Q4_K_M-00001-of-00002.gguf"

    assert _detect_split_quant_root_mmproj(weight) is None


def test_drafters_keep_the_quant_folder_as_their_root(tmp_path, register_folder):
    library = tmp_path / "models"
    first = _split_model(library, "Qwen3-VL-8B-Instruct-Q4_K_M", "Q4_K_M")
    _gguf(library / "dflash-kquant.gguf", {"general.architecture": "dflash"})
    register_folder(library)

    config = ModelConfig.from_identifier(str(first.parent), gguf_variant = "Q4_K_M")

    assert config.gguf_mmproj_file == str(library / "mmproj-Qwen3-VL-8B-Instruct-F16.gguf")
    assert config.gguf_dflash_file is None


@pytest.mark.parametrize(
    ("name", "fields", "paired"),
    [
        ("mmproj-F16.gguf", {"general.type": "mmproj"}, False),
        ("mmproj-F16.gguf", _PROJECTOR, False),
        ("mmproj-F16.gguf", {**_PROJECTOR, "general.organization": "Qwen"}, True),
        (
            "mmproj-Qwen3-VL-2B-Instruct-F16.gguf",
            {**_PROJECTOR, "general.organization": "Qwen"},
            False,
        ),
        (
            "mmproj-F16.gguf",
            {**_PROJECTOR, "general.organization": "Qwen", "general.name": "Qwen3 VL 2B Instruct"},
            False,
        ),
        ("mmproj-Qwen3-VL-8B-Instruct-F16.gguf", {"general.type": "mmproj"}, True),
        ("Qwen3-VL-8B-Instruct-mmproj-f16.gguf", {"general.type": "mmproj"}, True),
        ("mmproj-Qwen3-ASR-F16.gguf", {"general.type": "mmproj"}, False),
        ("mmproj-Qwen3-VL-8B-Instr-F16.gguf", {"general.type": "mmproj"}, False),
    ],
)
def test_a_library_root_lends_only_a_projector_paired_with_the_weight(
    tmp_path, register_folder, name, fields, paired
):
    library = tmp_path / "models"
    first = _split_model(library, "Qwen3-VL-8B-Instruct-Q4_K_M", "Q4_K_M", projector = False)
    _gguf(library / name, fields)
    register_folder(library)

    config = ModelConfig.from_identifier(str(first.parent), gguf_variant = "Q4_K_M")

    assert config.gguf_mmproj_file == (str(library / name) if paired else None)


def test_a_named_projector_refuted_by_metadata_lends_nothing(tmp_path, register_folder):
    library = tmp_path / "models"
    first = _split_model(library, "Qwen3-VL-8B-Instruct-Q4_K_M", "Q4_K_M", projector = False)
    foreign = {**_PROJECTOR, "general.basename": "Other"}
    _gguf(library / "mmproj-Qwen3-VL-8B-Instruct-F16.gguf", foreign)
    _gguf(library / "mmproj-F16.gguf", {"general.type": "mmproj"})
    register_folder(library)

    config = ModelConfig.from_identifier(str(first.parent), gguf_variant = "Q4_K_M")

    assert config.gguf_mmproj_file is None


@pytest.mark.parametrize(
    ("projection_dim", "name", "basename"),
    [
        (2048, "mmproj-F16.gguf", None),
        (4096, "mmproj-Qwen3.5-2B-Finetune-F16.gguf", None),
        (2048, "mmproj-Qwen3.5-2B-Finetune-F16.gguf", "Qwen3.6-2B"),
    ],
    ids = ["width-match-without-identity", "named-but-wrong-width", "named-but-another-release"],
)
def test_projector_width_alone_admits_nothing(
    tmp_path, register_folder, projection_dim, name, basename
):
    library = tmp_path / "models"
    quant_dir = library / "Qwen3.5-2B-Finetune-Q4_K_M"
    weight = {
        "general.architecture": "qwen35",
        "general.basename": "Qwen3.5-2B",
        "qwen35.embedding_length": 2048,
    }
    first = _gguf(quant_dir / "Qwen3.5-2B-Finetune-Q4_K_M-00001-of-00002.gguf", weight)
    _gguf(quant_dir / "Qwen3.5-2B-Finetune-Q4_K_M-00002-of-00002.gguf", weight)
    projector = library / name
    _gguf(
        projector,
        {
            "general.type": "mmproj",
            "general.architecture": "clip",
            "clip.vision.projector_type": "qwen3vl_merger",
            "clip.vision.projection_dim": projection_dim,
            **({"general.basename": basename} if basename else {}),
        },
    )
    # Metadata-free decoy: the picker keeps it, so only the evidence gate keeps it out.
    _gguf(library / "mmproj-BF16.gguf", {"general.type": "mmproj"})
    register_folder(library)

    config = ModelConfig.from_identifier(str(first.parent), gguf_variant = "Q4_K_M")

    assert config.gguf_mmproj_file is None


def test_a_projector_failing_the_match_never_outranks_one_passing_it(
    tmp_path, register_folder, monkeypatch
):
    from utils.models import model_config

    # F16 order ranks by raw shared prefix, where the qat name would win without the gate.
    monkeypatch.setattr(model_config, "mmproj_order", lambda *_names: None)
    library = tmp_path / "models"
    quant_dir = library / "gemma-3-4b-it-Q4_K_M"
    first = _gguf(quant_dir / "gemma-3-4b-it-Q4_K_M-00001-of-00002.gguf", {})
    _gguf(quant_dir / "gemma-3-4b-it-Q4_K_M-00002-of-00002.gguf", {})
    matching = _gguf(library / "mmproj-gemma-3-4b-it-f16.gguf", {"general.type": "mmproj"})
    _gguf(library / "mmproj-gemma-3-4b-it-qat-f16.gguf", {"general.type": "mmproj"})
    register_folder(library)

    assert _detect_split_quant_root_mmproj(str(first)) == str(matching)


def test_a_model_folder_symlinked_into_the_library_stays_text_only(tmp_path, register_folder):
    model_dir = tmp_path / "elsewhere" / "Qwen3-VL-8B-Instruct-GGUF"
    _split_model(model_dir, "Qwen3-VL-8B-Instruct-Q4_K_M", "Q4_K_M")
    library = tmp_path / "models"
    library.mkdir()
    (library / "Qwen3-VL-8B-Instruct-GGUF").symlink_to(model_dir)
    register_folder(library)
    quant_dir = library / "Qwen3-VL-8B-Instruct-GGUF" / "Qwen3-VL-8B-Instruct-Q4_K_M"
    weight = quant_dir / "Qwen3-VL-8B-Instruct-Q4_K_M-00001-of-00002.gguf"

    assert _detect_split_quant_root_mmproj(str(weight)) is None


def test_a_projector_symlinked_from_outside_the_scan_folder_is_ignored(tmp_path, register_folder):
    outside = _gguf(tmp_path / "elsewhere" / "mmproj-Qwen3-VL-8B-Instruct-F16.gguf", _PROJECTOR)
    library = tmp_path / "models"
    first = _split_model(library, "Qwen3-VL-8B-Instruct-Q4_K_M", "Q4_K_M", projector = False)
    (library / "mmproj-Qwen3-VL-8B-Instruct-F16.gguf").symlink_to(outside)
    register_folder(library)

    assert _detect_split_quant_root_mmproj(str(first)) is None


def test_a_later_shard_is_judged_by_the_first_shards_identity(tmp_path, register_folder):
    library = tmp_path / "models"
    quant_dir = library / "Qwen3-VL-8B-Instruct-Q4_K_M"
    _gguf(quant_dir / "Qwen3-VL-8B-Instruct-Q4_K_M-00001-of-00002.gguf", _WEIGHT)
    second = _gguf(quant_dir / "Qwen3-VL-8B-Instruct-Q4_K_M-00002-of-00002.gguf", {})
    foreign = {**_PROJECTOR, "general.basename": "Other"}
    _gguf(library / "mmproj-Qwen3-VL-8B-Instruct-F16.gguf", foreign)
    register_folder(library)

    assert _detect_split_quant_root_mmproj(str(second)) is None


def test_a_projector_beside_the_shards_still_wins(tmp_path, register_folder):
    model_dir = tmp_path / "Qwen3-VL-8B-Instruct-GGUF"
    first = _split_model(model_dir, "Qwen3-VL-8B-Instruct-Q4_K_M", "Q4_K_M")
    beside = _gguf(first.parent / "mmproj-Qwen3-VL-8B-Instruct-BF16.gguf", _PROJECTOR)
    register_folder(model_dir)

    config = ModelConfig.from_identifier(str(first.parent), gguf_variant = "Q4_K_M")

    assert config.gguf_mmproj_file == str(beside)


def test_other_weights_beside_the_quant_folder_are_never_opened(
    tmp_path, register_folder, monkeypatch
):
    from utils.models import model_config

    model_dir = tmp_path / "Qwen3-VL-8B-Instruct-GGUF"
    first = _split_model(model_dir, "Qwen3-VL-8B-Instruct-Q4_K_M", "Q4_K_M")
    other = _gguf(model_dir / "Qwen3-VL-8B-Instruct-Q8_0.gguf", _WEIGHT)
    register_folder(model_dir)
    read = model_config.read_gguf_general_metadata
    opened = []
    monkeypatch.setattr(
        model_config,
        "read_gguf_general_metadata",
        lambda path: opened.append(Path(path).name) or read(path),
    )

    found = _detect_split_quant_root_mmproj(str(first))

    assert found == str(model_dir / "mmproj-Qwen3-VL-8B-Instruct-F16.gguf")
    assert other.name not in opened


def test_a_first_shard_symlinked_from_outside_the_scan_folder_is_never_opened(
    tmp_path, register_folder, monkeypatch
):
    from utils.models import model_config

    shard = "Qwen3-VL-8B-Instruct-Q4_K_M-00001-of-00002.gguf"
    outside = _gguf(tmp_path / "elsewhere" / shard, _WEIGHT)
    model_dir = tmp_path / "Qwen3-VL-8B-Instruct-GGUF"
    second = _split_model(model_dir, "Qwen3-VL-8B-Instruct-Q4_K_M", "Q4_K_M").with_name(
        "Qwen3-VL-8B-Instruct-Q4_K_M-00002-of-00002.gguf"
    )
    first = second.with_name(outside.name)
    first.unlink()
    first.symlink_to(outside)
    register_folder(model_dir)
    read = model_config.read_gguf_general_metadata
    opened = []
    monkeypatch.setattr(
        model_config,
        "read_gguf_general_metadata",
        lambda path: opened.append(Path(path).resolve()) or read(path),
    )

    assert _detect_split_quant_root_mmproj(str(second)) is None
    assert outside.resolve() not in opened
