# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Tests for .strata model discovery, Hub variant/plan building, PLE filtering, and Strata engine launch."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from core.inference import engine_install, engine_specs, managed_engine
from hub.services.models import local_inventory
from hub.utils import gguf as hub_gguf
from hub.utils.gguf_plan import build_gguf_variant_plans
from utils import gguf_names
from utils.models import model_config


def _qwen4_strata_siblings():
    return [
        SimpleNamespace(
            rfilename = "Qwen4-35B-A3B-Balanced.strata",
            size = 22_640_000_000,
            lfs = {"sha256": "aaa"},
        ),
        SimpleNamespace(
            rfilename = "Qwen4-35B-A3B-Compact.strata",
            size = 11_490_000_000,
            lfs = {"sha256": "bbb"},
        ),
        SimpleNamespace(
            rfilename = "Qwen4-35B-A3B-Ultra.strata",
            size = 28_080_000_000,
            lfs = {"sha256": "ccc"},
        ),
        SimpleNamespace(
            rfilename = "Qwen4-35B-A3B-PLE-Q4.gguf",
            size = 11_520_000_000,
            lfs = {"sha256": "ddd"},
        ),
        SimpleNamespace(
            rfilename = "Qwen4-35B-A3B-PLE-Q8_0.gguf",
            size = 21_760_000_000,
            lfs = {"sha256": "eee"},
        ),
        SimpleNamespace(
            rfilename = "Qwen4-35B-A3B-MTP.strata",
            size = 380_000_000,
            lfs = {"sha256": "fff"},
        ),
        SimpleNamespace(
            rfilename = "Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata",
            size = 380_000_000,
            lfs = {"sha256": "ggg"},
        ),
        SimpleNamespace(
            rfilename = "Qwen4-35B-A3B-Vision.strata",
            size = 890_000_000,
            lfs = {"sha256": "hhh"},
        ),
        SimpleNamespace(
            rfilename = "Qwen4-35B-A3B-Loop.safetensors",
            size = 150_000_000,
            lfs = {"sha256": "iii"},
        ),
        SimpleNamespace(
            rfilename = "tokenizer/tokenizer.json",
            size = 10_000_000,
            lfs = {"sha256": "jjj"},
        ),
        SimpleNamespace(
            rfilename = "tokenizer/chat_template.jinja",
            size = 5_000,
            lfs = {"sha256": "kkk"},
        ),
        SimpleNamespace(
            rfilename = "tokenizer/SHA256SUMS.txt",
            size = 500,
            lfs = {"sha256": "lll"},
        ),
    ]


def test_strata_and_ple_filename_classification():
    assert gguf_names.is_ple_table_filename("Qwen4-35B-A3B-PLE-Q4.gguf")
    assert gguf_names.is_ple_table_filename("Qwen4-35B-A3B-PLE-Q8_0.gguf")
    assert not gguf_names.is_ple_table_filename("Qwen4-35B-A3B-UD-Q4_K_XL.gguf")
    assert not gguf_names.is_ple_table_filename("Simple-Model-Q4_K_M.gguf")

    assert gguf_names.is_main_strata_filename("Qwen4-35B-A3B-Balanced.strata")
    assert gguf_names.is_main_strata_filename("Ling-3.2-Air-SQ-96.strata.part-aa")
    assert not gguf_names.is_main_strata_filename("Qwen4-35B-A3B-MTP.strata")
    assert not gguf_names.is_main_strata_filename("Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata")
    assert not gguf_names.is_main_strata_filename("Qwen4-35B-A3B-Vision.strata")
    assert not gguf_names.is_main_strata_filename("Hy4-Flash-Engram-Q8.strata")
    assert gguf_names.is_strata_loop_filename("Qwen4-35B-A3B-Loop.safetensors")
    assert not gguf_names.is_strata_loop_filename("model.safetensors")

    assert gguf_names.extract_strata_variant_label("Qwen4-35B-A3B-Balanced.strata") == "Balanced"
    assert gguf_names.extract_strata_variant_label("Qwen4-35B-A3B-Compact.strata") == "Compact"
    assert gguf_names.extract_strata_variant_label("Qwen4-35B-A3B-Ultra.strata") == "Ultra"
    assert gguf_names.extract_strata_variant_label("Hy4-Flash-SQ-64.strata") == "SQ-64"
    assert gguf_names.extract_strata_variant_label("Inkling-2-Mini-SQv2-20.strata") == "SQv2-20"
    assert gguf_names.extract_strata_variant_label("Ling-3.2-Air-SQ-96.strata.part-ab") == "SQ-96"


def test_hub_listing_and_plans_show_strata_packs_and_hide_ple_tables(monkeypatch):
    siblings = _qwen4_strata_siblings()
    fake_info = SimpleNamespace(siblings = siblings)
    monkeypatch.setattr(hub_gguf, "_hub_model_info", lambda repo_id, hf_token: fake_info)
    monkeypatch.setattr(
        model_config,
        "_hub_model_info_slow_link",
        lambda repo_id, hf_token, files_metadata = True: fake_info,
    )

    variants, has_vision, _ = hub_gguf.list_gguf_variants("strata-engine/Qwen4-35B-A3B-Strata")
    assert has_vision is True
    assert [v.quant for v in variants] == ["Ultra", "Balanced", "Compact"]
    assert [v.filename for v in variants] == [
        "Qwen4-35B-A3B-Ultra.strata",
        "Qwen4-35B-A3B-Balanced.strata",
        "Qwen4-35B-A3B-Compact.strata",
    ]

    mc_variants, mc_vision = model_config.list_gguf_variants("strata-engine/Qwen4-35B-A3B-Strata")
    assert mc_vision is True
    assert [v.quant for v in mc_variants] == ["Ultra", "Balanced", "Compact"]

    plans = build_gguf_variant_plans(siblings)
    assert sorted(plans.keys()) == ["balanced", "compact", "ultra"]
    balanced = plans["balanced"]
    assert balanced.main_filenames == frozenset({"Qwen4-35B-A3B-Balanced.strata"})
    assert "Qwen4-35B-A3B-PLE-Q4.gguf" in balanced.target_filenames
    assert "Qwen4-35B-A3B-PLE-Q8_0.gguf" not in balanced.target_filenames
    assert "Qwen4-35B-A3B-MTP.strata" in balanced.target_filenames
    assert "Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata" not in balanced.target_filenames
    assert "Qwen4-35B-A3B-Vision.strata" in balanced.target_filenames
    assert "tokenizer/tokenizer.json" in balanced.target_filenames
    assert "tokenizer/SHA256SUMS.txt" not in balanced.target_filenames


def test_split_strata_shards_group_into_single_variant():
    siblings = [
        SimpleNamespace(
            rfilename = "Ling-3.2-Air-SQ-96.strata.part-aa", size = 10_000, lfs = {"sha256": "111"}
        ),
        SimpleNamespace(
            rfilename = "Ling-3.2-Air-SQ-96.strata.part-ab", size = 8_000, lfs = {"sha256": "222"}
        ),
        SimpleNamespace(
            rfilename = "Ling-3.2-Air-MTP.strata", size = 500, lfs = {"sha256": "333"}
        ),
    ]
    plans = build_gguf_variant_plans(siblings)
    assert list(plans.keys()) == ["sq-96"]
    assert plans["sq-96"].main_filenames == frozenset(
        {"Ling-3.2-Air-SQ-96.strata.part-aa", "Ling-3.2-Air-SQ-96.strata.part-ab"}
    )
    assert plans["sq-96"].main_size_bytes == 18_000
    assert "Ling-3.2-Air-MTP.strata" in plans["sq-96"].target_filenames


def test_local_and_custom_folder_discovery_for_strata_files(tmp_path):
    # Subfolder inside a Custom Folder holding .strata + companions + PLE + Loop.safetensors
    model_dir = tmp_path / "Qwen4-35B-A3B-Strata"
    model_dir.mkdir()
    balanced = model_dir / "Qwen4-35B-A3B-Balanced.strata"
    balanced.write_bytes(b"STRATA" * 16)
    (model_dir / "Qwen4-35B-A3B-MTP.strata").write_bytes(b"MTP" * 8)
    (model_dir / "Qwen4-35B-A3B-Vision.strata").write_bytes(b"VIS" * 8)
    (model_dir / "Qwen4-35B-A3B-Loop.safetensors").write_bytes(b"LOOP" * 8)
    (model_dir / "Qwen4-35B-A3B-PLE-Q4.gguf").write_bytes(b"GGUF" * 8)

    rows = local_inventory._scan_models_dir(tmp_path)
    assert len(rows) == 1
    row = rows[0]
    assert Path(row.path) == model_dir
    assert row.model_format == "gguf"
    assert row.capabilities.can_train is False

    variants, has_vision = hub_gguf.list_local_gguf_variants(str(model_dir))
    assert has_vision is True
    assert [(v.quant, v.filename) for v in variants] == [
        ("Balanced", "Qwen4-35B-A3B-Balanced.strata")
    ]

    mc_variants, mc_vision = model_config.list_local_gguf_variants(str(model_dir))
    assert mc_vision is True
    assert [(v.quant, v.filename) for v in mc_variants] == [
        ("Balanced", "Qwen4-35B-A3B-Balanced.strata")
    ]

    assert model_config.detect_gguf_model(str(model_dir)) == str(balanced)
    assert model_config.detect_gguf_model(str(balanced)) == str(balanced)
    assert model_config.detect_gguf_model(str(model_dir / "Qwen4-35B-A3B-PLE-Q4.gguf")) is None
    assert model_config.detect_gguf_model(str(model_dir / "Qwen4-35B-A3B-MTP.strata")) is None
    assert (
        model_config._find_local_gguf_by_variant(str(model_dir), "Balanced") == str(balanced)
    )

    # Loose .strata file directly inside a Custom Folder
    loose_dir = tmp_path / "loose"
    loose_dir.mkdir()
    loose_strata = loose_dir / "Qwen4-35B-A3B-Compact.strata"
    loose_strata.write_bytes(b"STRATA" * 16)
    (loose_dir / "Qwen4-35B-A3B-PLE-Q4.gguf").write_bytes(b"GGUF" * 8)
    (loose_dir / "Qwen4-35B-A3B-MTP.strata").write_bytes(b"MTP" * 8)

    loose_rows = local_inventory._scan_models_dir(loose_dir)
    assert len(loose_rows) == 1
    assert Path(loose_rows[0].path) == loose_strata
    assert loose_rows[0].format_variant == "Compact"


def test_strata_engine_accepts_strata_format_and_other_engines_refuse(tmp_path):
    strata_file = tmp_path / "Qwen4-35B-A3B-Balanced.strata"
    strata_file.write_bytes(b"STRATA")

    assert engine_specs.model_format(strata_file, str(strata_file)) == "strata"
    assert engine_specs.model_format(tmp_path, str(tmp_path)) == "strata"

    strata = engine_specs.SERVER_ENGINES["strata"]
    assert "strata" in strata.formats
    assert "gguf" in strata.formats

    cfg = SimpleNamespace(
        identifier = str(strata_file),
        path = str(strata_file),
        is_local = True,
        is_gguf = True,
        is_vision = False,
        gguf_file = str(strata_file),
        gguf_hf_repo = None,
        gguf_variant = None,
    )
    opts = managed_engine._validate_server_model(strata, cfg, hf_token = None)
    assert opts["model_format"] == "strata"

    # Non-Strata server engines (e.g. TabbyAPI) must refuse .strata files
    if "tabbyapi" in engine_specs.SERVER_ENGINES:
        with pytest.raises(ValueError, match = "STRATA"):
            managed_engine._validate_server_model(
                engine_specs.SERVER_ENGINES["tabbyapi"], cfg, hf_token = None
            )

    # Strata command passes --model-path pointing at the .strata file
    cmd = strata.command(
        engine_specs.Launch(
            env_path = tmp_path / "env",
            model_path = str(strata_file),
            served_name = "Qwen4-35B-A3B-Balanced",
            port = 8080,
            key = "secret",
            context = 8192,
            gpu_ids = [0],
            workdir = tmp_path / "work",
        )
    )
    assert "--model-path" in cmd.argv
    assert cmd.argv[cmd.argv.index("--model-path") + 1] == str(strata_file)
