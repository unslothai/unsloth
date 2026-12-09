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
    # A real non-Strata GGUF whose name carries "-PLE-" (DarkKitsune/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-PLE-50pct).
    assert not gguf_names.is_ple_table_filename("Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-PLE-50pct.gguf")

    assert gguf_names.is_main_strata_filename("Qwen4-35B-A3B-Balanced.strata")
    assert not gguf_names.is_strata_filename("Ling-3.2-Air-SQ-96.strata.part-aa")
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


def test_split_strata_parts_are_not_listed_or_planned(monkeypatch):
    # Strata's --model-path rejects .strata.part-* (plan_import), so a split pack is not a loadable variant.
    siblings = [
        SimpleNamespace(
            rfilename = "Ling-3.2-Air-SQ-96.strata.part-aa", size = 10_000, lfs = {"sha256": "111"}
        ),
        SimpleNamespace(
            rfilename = "Ling-3.2-Air-SQ-96.strata.part-ab", size = 8_000, lfs = {"sha256": "222"}
        ),
        SimpleNamespace(rfilename = "Ling-3.2-Air-MTP.strata", size = 500, lfs = {"sha256": "333"}),
    ]
    monkeypatch.setattr(
        hub_gguf, "_hub_model_info", lambda repo_id, hf_token: SimpleNamespace(siblings = siblings)
    )
    assert build_gguf_variant_plans(siblings) == {}
    assert hub_gguf.list_gguf_variants("strata-engine/Ling-3.2-Air-Strata")[0] == []


def _third_party_siblings(names):
    return [
        SimpleNamespace(rfilename = name, size = 1_000 + i, lfs = {"sha256": f"{i:03d}"})
        for i, name in enumerate(names)
    ]


@pytest.mark.parametrize(
    "names, pack, mtp",
    [
        (
            [
                "Qwen4-35B-A3B-PLE-Q4.gguf",
                "Qwen4-35B-A3B-PLE-Q8_0.gguf",
                "Qwen4-35B-A3B-Unbound-Balanced.strata",
                "Qwen4-35B-A3B-Unbound-Compact.strata",
                "Qwen4-35B-A3B-Unbound-MTP.strata",
                "Qwen4-35B-A3B-Vision.strata",
            ],
            "Qwen4-35B-A3B-Unbound-Compact.strata",
            "Qwen4-35B-A3B-Unbound-MTP.strata",
        ),
        (
            [
                "Qwen4-35B-A3B-Compact-abliterated.strata",
                "Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata",
                "Qwen4-35B-A3B-MTP.strata",
                "Qwen4-35B-A3B-PLE-Q4.gguf",
                "Qwen4-35B-A3B-PLE-Q8_0.gguf",
                "Qwen4-35B-A3B-Vision.strata",
            ],
            "Qwen4-35B-A3B-Compact-abliterated.strata",
            "Qwen4-35B-A3B-MTP.strata",
        ),
    ],
)
def test_derived_strata_packs_keep_the_base_sidecars(tmp_path, names, pack, mtp):
    # nokeepai/Qwen4-35B-A3B-Unbound-Strata and SC117/Qwen4-35B-A3B-abliterated-Strata ship the base model's
    # PLE table and Vision under the base family name; Strata needs the PLE table beside the pack.
    plans = build_gguf_variant_plans(_third_party_siblings(names))
    plan = next(p for p in plans.values() if p.main_filenames == frozenset({pack}))
    assert set(plan.target_filenames) == (
        {pack, "Qwen4-35B-A3B-PLE-Q4.gguf", mtp, "Qwen4-35B-A3B-Vision.strata"}
    )

    for name in names:
        (tmp_path / name).write_bytes(b"x" * 8)
    assert model_config.detect_gguf_model(str(tmp_path / pack)) == str(tmp_path / pack)
    cfg = model_config.ModelConfig.from_identifier(str(tmp_path / pack))
    assert cfg is not None and cfg.is_strata and cfg.is_vision


def test_non_strata_gguf_named_ple_stays_listed(monkeypatch):
    name = "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-PLE-50pct.gguf"
    info = SimpleNamespace(
        siblings = [SimpleNamespace(rfilename = name, size = 61_439_908_246, lfs = {"sha256": "1"})]
    )
    monkeypatch.setattr(hub_gguf, "_hub_model_info", lambda repo_id, hf_token: info)
    variants = hub_gguf.list_gguf_variants(
        "DarkKitsune/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-PLE-50pct"
    )[0]
    assert [v.filename for v in variants] == [name]
    assert list(build_gguf_variant_plans(info.siblings)) == ["iq3_xxs"]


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
    assert model_config._find_local_gguf_by_variant(str(model_dir), "Balanced") == str(balanced)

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


def test_remote_strata_variant_resolution_preserves_identity_and_skips_llama_preflight(monkeypatch):
    from routes import inference as inference_routes

    siblings = _qwen4_strata_siblings()
    fake_info = SimpleNamespace(siblings = siblings)
    monkeypatch.setattr(
        model_config,
        "_hub_model_info",
        lambda repo_id, hf_token, timeout = None: fake_info,
    )
    monkeypatch.setattr(
        model_config,
        "_hub_model_info_slow_link",
        lambda repo_id, hf_token, files_metadata = True: fake_info,
    )
    monkeypatch.setattr(model_config, "_cached_strata_for_load", lambda *args, **kwargs: None)
    monkeypatch.setattr(model_config, "hf_env_offline", lambda: False)

    def _boom_no_llama():
        raise RuntimeError("llama-server is not installed")

    monkeypatch.setattr(model_config, "_require_llama_server_for_remote_gguf", _boom_no_llama)

    import huggingface_hub

    monkeypatch.setattr(
        huggingface_hub,
        "list_repo_files",
        lambda repo_id, token = None: [s.rfilename for s in siblings],
    )

    cfg = model_config.ModelConfig.from_identifier(
        "strata-engine/Qwen4-35B-A3B-Strata",
        gguf_variant = "Balanced",
        require_llama_server = True,
    )
    assert cfg is not None
    assert cfg.is_strata is True
    assert cfg.is_gguf is True
    assert cfg.gguf_file is None
    assert cfg.gguf_variant == "Balanced"
    assert inference_routes._is_strata_config(cfg) is True

    strata = engine_specs.SERVER_ENGINES["strata"]
    opts = managed_engine._validate_server_model(strata, cfg, hf_token = None)
    assert opts["model_format"] == "strata"
    assert opts["gguf_file"] == "Qwen4-35B-A3B-Balanced.strata"

    # Unknown variant raises cleanly
    with pytest.raises(ValueError, match = "Strata pack 'Nonexistent' not found"):
        model_config.ModelConfig.from_identifier(
            "strata-engine/Qwen4-35B-A3B-Strata",
            gguf_variant = "Nonexistent",
            require_llama_server = True,
        )


def test_offline_hf_cache_detection_finds_cached_strata_pack(monkeypatch, tmp_path):
    snap = tmp_path / "models--strata-engine--Qwen4-35B-A3B-Strata" / "snapshots" / "rev1"
    snap.mkdir(parents = True)
    balanced = snap / "Qwen4-35B-A3B-Balanced.strata"
    balanced.write_bytes(b"STRATA" * 16)
    (snap / "Qwen4-35B-A3B-PLE-Q4.gguf").write_bytes(b"GGUF" * 8)

    monkeypatch.setattr(model_config, "_iter_hf_cache_snapshots", lambda repo_id: [snap])
    monkeypatch.setattr(model_config, "hf_env_offline", lambda: True)
    monkeypatch.setattr(
        model_config,
        "_require_llama_server_for_remote_gguf",
        lambda: (_ for _ in ()).throw(RuntimeError("llama-server is not installed")),
    )

    assert (
        model_config._detect_gguf_from_hf_cache("strata-engine/Qwen4-35B-A3B-Strata")
        == "Qwen4-35B-A3B-Balanced.strata"
    )
    assert (
        model_config.detect_gguf_model_remote("strata-engine/Qwen4-35B-A3B-Strata")
        == "Qwen4-35B-A3B-Balanced.strata"
    )

    cfg = model_config.ModelConfig.from_identifier(
        "strata-engine/Qwen4-35B-A3B-Strata",
        gguf_variant = "Balanced",
        require_llama_server = True,
    )
    assert cfg is not None
    assert cfg.is_strata is True
    assert cfg.gguf_file == str(balanced)
    assert cfg.gguf_variant == "Balanced"


def test_strata_companion_files_scoped_to_model_family():
    siblings = [
        SimpleNamespace(
            rfilename = "Qwen4-35B-A3B-Balanced.strata", size = 20_000, lfs = {"sha256": "a1"}
        ),
        SimpleNamespace(rfilename = "Qwen4-35B-A3B-PLE-Q4.gguf", size = 10_000, lfs = {"sha256": "a2"}),
        SimpleNamespace(rfilename = "Qwen4-35B-A3B-MTP.strata", size = 500, lfs = {"sha256": "a3"}),
        SimpleNamespace(rfilename = "Hy4-Flash-SQ-64.strata", size = 15_000, lfs = {"sha256": "b1"}),
        SimpleNamespace(rfilename = "Hy4-Flash-Engram-Q8.strata", size = 4_000, lfs = {"sha256": "b2"}),
        SimpleNamespace(rfilename = "Hy4-Flash-Vision.strata", size = 800, lfs = {"sha256": "b3"}),
    ]
    plans = build_gguf_variant_plans(siblings)
    assert set(plans["balanced"].target_filenames) == {
        "Qwen4-35B-A3B-Balanced.strata",
        "Qwen4-35B-A3B-PLE-Q4.gguf",
        "Qwen4-35B-A3B-MTP.strata",
    }
    assert set(plans["sq-64"].target_filenames) == {
        "Hy4-Flash-SQ-64.strata",
        "Hy4-Flash-Engram-Q8.strata",
        "Hy4-Flash-Vision.strata",
    }


def test_managed_engine_stages_complete_strata_plan(monkeypatch, tmp_path):
    siblings = _qwen4_strata_siblings()
    fake_info = SimpleNamespace(siblings = siblings)
    monkeypatch.setattr(hub_gguf, "_hub_model_info", lambda repo_id, hf_token: fake_info)
    monkeypatch.setattr(
        model_config,
        "_hub_model_info_slow_link",
        lambda repo_id, hf_token, files_metadata = True: fake_info,
    )

    strata = engine_specs.SERVER_ENGINES["strata"]
    cfg = SimpleNamespace(
        identifier = "strata-engine/Qwen4-35B-A3B-Strata",
        path = "strata-engine/Qwen4-35B-A3B-Strata",
        is_local = False,
        is_gguf = True,
        is_strata = True,
        is_vision = True,
        gguf_file = None,
        gguf_hf_repo = "strata-engine/Qwen4-35B-A3B-Strata",
        gguf_variant = "Balanced",
    )
    opts = managed_engine._validate_server_model(strata, cfg, hf_token = None)
    assert opts["model_format"] == "strata"
    assert opts["gguf_file"] == "Qwen4-35B-A3B-Balanced.strata"
    assert "Qwen4-35B-A3B-PLE-Q4.gguf" in opts["strata_plan_files"]
    assert "Qwen4-35B-A3B-MTP.strata" in opts["strata_plan_files"]
    assert "tokenizer/tokenizer.json" in opts["strata_plan_files"]

    import huggingface_hub

    snapshot_calls = []

    def _fake_snapshot(
        repo_id,
        *,
        allow_patterns = None,
        token = None,
        cache_dir = None,
    ):
        snapshot_calls.append((repo_id, allow_patterns))
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot)
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should use snapshot_download")),
    )

    eng = managed_engine.ManagedEngine("strata")
    staged = eng._local_snapshot("strata-engine/Qwen4-35B-A3B-Strata", {}, opts)
    assert staged == str(tmp_path / "Qwen4-35B-A3B-Balanced.strata")
    assert len(snapshot_calls) == 1
    assert set(snapshot_calls[0][1]) == set(opts["strata_plan_files"])


def test_cached_strata_rejects_truncated_packs(monkeypatch, tmp_path):
    snap = tmp_path / "models--strata-engine--Hy4-Flash-Strata" / "snapshots" / "rev1"
    snap.mkdir(parents = True)
    pack = snap / "Hy4-Flash-SQ-64.strata"
    pack.write_bytes(b"")

    monkeypatch.setattr(model_config, "_iter_hf_cache_snapshots", lambda repo_id: [snap])
    monkeypatch.setattr(model_config, "hf_env_offline", lambda: True)
    assert model_config._cached_strata_for_load("strata-engine/Hy4-Flash-Strata", "SQ-64") is None

    pack.write_bytes(b"A" * 100)
    assert model_config._cached_strata_for_load("strata-engine/Hy4-Flash-Strata", "SQ-64") == str(
        pack
    )

    # Online verify_sizes rejects a pack smaller than the remote plan says.
    monkeypatch.setattr(model_config, "hf_env_offline", lambda: False)
    remote = [SimpleNamespace(rfilename = "Hy4-Flash-SQ-64.strata", size = 200, lfs = {"sha256": "1"})]
    monkeypatch.setattr(
        hub_gguf, "_hub_model_info", lambda repo_id, hf_token: SimpleNamespace(siblings = remote)
    )
    assert (
        model_config._cached_strata_for_load(
            "strata-engine/Hy4-Flash-Strata", "SQ-64", verify_sizes = True
        )
        is None
    )


def test_local_strata_config_propagates_vision_from_sibling_sidecar(tmp_path):
    model_dir = tmp_path / "Qwen4-35B-A3B-Strata"
    model_dir.mkdir()
    balanced = model_dir / "Qwen4-35B-A3B-Balanced.strata"
    balanced.write_bytes(b"STRATA" * 16)
    (model_dir / "Qwen4-35B-A3B-PLE-Q4.gguf").write_bytes(b"GGUF" * 8)
    (model_dir / "Qwen4-35B-A3B-Vision.strata").write_bytes(b"VISION" * 8)

    cfg = model_config.ModelConfig.from_identifier(str(balanced))
    assert cfg is not None
    assert cfg.is_strata is True
    assert cfg.is_vision is True

    # Unrelated family vision sidecar must not flag vision on another pack
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other_pack = other_dir / "Qwen4-35B-A3B-Compact.strata"
    other_pack.write_bytes(b"STRATA" * 16)
    (other_dir / "Qwen4-35B-A3B-PLE-Q4.gguf").write_bytes(b"GGUF" * 8)
    (other_dir / "Hy4-Flash-Vision.strata").write_bytes(b"VISION" * 8)
    other_cfg = model_config.ModelConfig.from_identifier(str(other_pack))
    assert other_cfg is not None
    assert other_cfg.is_strata is True
    assert other_cfg.is_vision is False


def test_mixed_gguf_and_strata_repo_resolves_selected_strata_variant(monkeypatch):
    siblings = [
        SimpleNamespace(rfilename = "Qwen4-35B-A3B-Q4_K_M.gguf", size = 20_000, lfs = {"sha256": "g1"}),
        SimpleNamespace(
            rfilename = "Qwen4-35B-A3B-Balanced.strata", size = 22_000, lfs = {"sha256": "s1"}
        ),
        SimpleNamespace(rfilename = "Qwen4-35B-A3B-PLE-Q4.gguf", size = 11_000, lfs = {"sha256": "p1"}),
    ]
    fake_info = SimpleNamespace(siblings = siblings)
    monkeypatch.setattr(
        model_config, "_hub_model_info", lambda repo_id, hf_token, timeout = None: fake_info
    )
    monkeypatch.setattr(
        model_config,
        "_hub_model_info_slow_link",
        lambda repo_id, hf_token, files_metadata = True: fake_info,
    )
    monkeypatch.setattr(model_config, "_cached_strata_for_load", lambda *a, **k: None)
    monkeypatch.setattr(model_config, "hf_env_offline", lambda: False)
    monkeypatch.setattr(
        model_config,
        "_require_llama_server_for_remote_gguf",
        lambda: (_ for _ in ()).throw(RuntimeError("no llama-server")),
    )

    import huggingface_hub

    monkeypatch.setattr(
        huggingface_hub,
        "list_repo_files",
        lambda repo_id, token = None: [s.rfilename for s in siblings],
    )

    cfg = model_config.ModelConfig.from_identifier(
        "org/Qwen4-35B-A3B-Mixed",
        gguf_variant = "Balanced",
        require_llama_server = True,
    )
    assert cfg is not None
    assert cfg.is_strata is True
    assert cfg.gguf_variant == "Balanced"


def test_offline_cached_strata_requires_ple_table_and_online_rejects_unverified_cache(
    monkeypatch, tmp_path
):
    snap = tmp_path / "models--strata-engine--Qwen4-35B-A3B-Strata" / "snapshots" / "rev1"
    snap.mkdir(parents = True)
    balanced = snap / "Qwen4-35B-A3B-Balanced.strata"
    balanced.write_bytes(b"STRATA" * 16)

    monkeypatch.setattr(model_config, "_iter_hf_cache_snapshots", lambda repo_id: [snap])
    monkeypatch.setattr(model_config, "hf_env_offline", lambda: True)

    # Missing required PLE table for Qwen4 pack -> refused offline without manifest
    assert (
        model_config._cached_strata_for_load("strata-engine/Qwen4-35B-A3B-Strata", "Balanced")
        is None
    )

    # Adding non-empty matching PLE table satisfies offline companion check
    (snap / "Qwen4-35B-A3B-PLE-Q4.gguf").write_bytes(b"GGUF" * 8)
    assert model_config._cached_strata_for_load(
        "strata-engine/Qwen4-35B-A3B-Strata", "Balanced"
    ) == str(balanced)

    # Online verify_sizes=True with unavailable remote listing and no manifest -> refused
    monkeypatch.setattr(model_config, "hf_env_offline", lambda: False)
    monkeypatch.setattr(
        hub_gguf,
        "_hub_model_info",
        lambda repo_id, hf_token: (_ for _ in ()).throw(RuntimeError("hub down")),
    )
    assert (
        model_config._cached_strata_for_load(
            "strata-engine/Qwen4-35B-A3B-Strata", "Balanced", verify_sizes = True
        )
        is None
    )


def test_same_label_strata_families_preserve_distinct_keys_and_scoped_vision(monkeypatch):
    siblings = [
        SimpleNamespace(rfilename = "FamilyA-Balanced.strata", size = 20_000, lfs = {"sha256": "a1"}),
        SimpleNamespace(rfilename = "FamilyA-Vision.strata", size = 800, lfs = {"sha256": "a2"}),
        SimpleNamespace(rfilename = "FamilyB-Balanced.strata", size = 18_000, lfs = {"sha256": "b1"}),
    ]
    fake_info = SimpleNamespace(siblings = siblings)
    monkeypatch.setattr(hub_gguf, "_hub_model_info", lambda repo_id, hf_token: fake_info)
    monkeypatch.setattr(
        model_config, "_hub_model_info", lambda repo_id, hf_token, timeout = None: fake_info
    )
    monkeypatch.setattr(
        model_config,
        "_hub_model_info_slow_link",
        lambda repo_id, hf_token, files_metadata = True: fake_info,
    )
    monkeypatch.setattr(model_config, "_cached_strata_for_load", lambda *a, **k: None)
    monkeypatch.setattr(model_config, "hf_env_offline", lambda: False)

    import huggingface_hub

    monkeypatch.setattr(
        huggingface_hub,
        "list_repo_files",
        lambda repo_id, token = None: [s.rfilename for s in siblings],
    )

    variants, _, _ = hub_gguf.list_gguf_variants("org/MultiFamily-Strata")
    assert [v.quant for v in variants] == ["FamilyA-Balanced", "FamilyB-Balanced"]

    plans = build_gguf_variant_plans(siblings)
    assert sorted(plans.keys()) == ["familya-balanced", "familyb-balanced"]
    assert "FamilyA-Vision.strata" in plans["familya-balanced"].target_filenames
    assert "FamilyA-Vision.strata" not in plans["familyb-balanced"].target_filenames

    cfg_a = model_config.ModelConfig.from_identifier(
        "org/MultiFamily-Strata", gguf_variant = "FamilyA-Balanced", require_llama_server = False
    )
    cfg_b = model_config.ModelConfig.from_identifier(
        "org/MultiFamily-Strata", gguf_variant = "FamilyB-Balanced", require_llama_server = False
    )
    assert cfg_a is not None and cfg_a.is_strata is True and cfg_a.is_vision is True
    assert cfg_b is not None and cfg_b.is_strata is True and cfg_b.is_vision is False


def test_local_split_strata_parts_are_not_loadable(tmp_path):
    model_dir = tmp_path / "Ling-3.2-Air-Strata"
    model_dir.mkdir()
    part_a = model_dir / "Ling-3.2-Air-SQ-96.strata.part-aa"
    part_a.write_bytes(b"A" * 64)
    (model_dir / "Ling-3.2-Air-SQ-96.strata.part-ab").write_bytes(b"B" * 64)

    assert model_config.detect_gguf_model(str(part_a)) is None
    assert model_config.detect_gguf_model(str(model_dir)) is None
    assert model_config._find_local_gguf_by_variant(str(model_dir), "SQ-96") is None


def test_local_qwen4_strata_pack_requires_ple_table(tmp_path):
    model_dir = tmp_path / "Qwen4-No-PLE"
    model_dir.mkdir()
    balanced = model_dir / "Qwen4-35B-A3B-Balanced.strata"
    balanced.write_bytes(b"STRATA" * 16)

    assert model_config.detect_gguf_model(str(balanced)) is None
    assert model_config.detect_gguf_model(str(model_dir)) is None
    assert model_config._find_local_gguf_by_variant(str(model_dir), "Balanced") is None

    (model_dir / "Qwen4-35B-A3B-PLE-Q4.gguf").write_bytes(b"GGUF" * 8)
    assert model_config.detect_gguf_model(str(balanced)) == str(balanced)
    assert model_config.detect_gguf_model(str(model_dir)) == str(balanced)


def test_refused_repo_reuses_cached_strata_pack(monkeypatch, tmp_path):
    snap = tmp_path / "models--strata-engine--Qwen4-35B-A3B-Strata" / "snapshots" / "rev1"
    snap.mkdir(parents = True)
    balanced = snap / "Qwen4-35B-A3B-Balanced.strata"
    balanced.write_bytes(b"STRATA" * 16)
    (snap / "Qwen4-35B-A3B-PLE-Q4.gguf").write_bytes(b"GGUF" * 8)

    monkeypatch.setattr(model_config, "cache_reads_authorized", lambda *a, **k: True)
    monkeypatch.setattr(model_config, "_iter_hf_cache_snapshots", lambda repo_id: [snap])
    monkeypatch.setattr(model_config, "hf_env_offline", lambda: True)
    monkeypatch.setattr(model_config, "_hf_cache_main_gguf_files", lambda *a, **k: [])

    # Explicit variant
    res = model_config._refused_repo_cached_gguf(
        "strata-engine/Qwen4-35B-A3B-Strata", "Balanced", None, owner_session = True
    )
    assert res == (str(balanced), "Balanced")

    # Auto variant selection
    res_auto = model_config._refused_repo_cached_gguf(
        "strata-engine/Qwen4-35B-A3B-Strata", None, None, owner_session = True
    )
    assert res_auto == (str(balanced), "Balanced")


def test_mixed_repo_preserves_strata_plan_when_gguf_shares_selector(monkeypatch):
    siblings = [
        SimpleNamespace(rfilename = "Model-Q4_K_M.gguf", size = 10_000, lfs = {"sha256": "g1"}),
        SimpleNamespace(rfilename = "Model-Q4_K_M.strata", size = 12_000, lfs = {"sha256": "s1"}),
    ]
    fake_info = SimpleNamespace(siblings = siblings)
    monkeypatch.setattr(hub_gguf, "_hub_model_info", lambda repo_id, hf_token: fake_info)
    monkeypatch.setattr(
        model_config,
        "_hub_model_info_slow_link",
        lambda repo_id, hf_token, files_metadata = True: fake_info,
    )

    variants, _, _ = hub_gguf.list_gguf_variants("org/SameQuant-Mixed")
    assert sorted(v.quant for v in variants) == ["Model-Q4_K_M.strata", "Q4_K_M"]

    mc_variants, _ = model_config.list_gguf_variants("org/SameQuant-Mixed")
    assert sorted(v.quant for v in mc_variants) == ["Model-Q4_K_M.strata", "Q4_K_M"]

    plans = build_gguf_variant_plans(siblings)
    assert sorted(plans.keys()) == ["model-q4_k_m.strata", "q4_k_m"]
    assert plans["model-q4_k_m.strata"].main_filenames == frozenset({"Model-Q4_K_M.strata"})
    assert plans["q4_k_m"].main_filenames == frozenset({"Model-Q4_K_M.gguf"})


def test_lmstudio_and_omlx_scan_discovers_loose_and_publisher_strata_packs(tmp_path):
    # Top-level loose .strata pack + PLE companion
    loose = tmp_path / "Qwen4-35B-A3B-Compact.strata"
    loose.write_bytes(b"STRATA" * 16)
    (tmp_path / "Qwen4-35B-A3B-PLE-Q4.gguf").write_bytes(b"GGUF" * 8)

    # Publisher-level loose .strata pack + MTP sidecar (no config.json)
    pub = tmp_path / "strata-engine"
    pub.mkdir()
    pub_pack = pub / "Qwen4-35B-A3B-Balanced.strata"
    pub_pack.write_bytes(b"STRATA" * 16)
    (pub / "Qwen4-35B-A3B-MTP.strata").write_bytes(b"MTP" * 8)
    (pub / "Qwen4-35B-A3B-PLE-Q4.gguf").write_bytes(b"GGUF" * 8)

    rows = local_inventory._scan_lmstudio_dir(tmp_path)
    discovered = {Path(r.path) for r in rows}
    assert discovered == {loose, pub_pack}


def test_mixed_repo_gguf_selection_stays_gguf_and_ignores_strata_vision(monkeypatch):
    siblings = [
        SimpleNamespace(rfilename = "Model-Q4_K_M.gguf", size = 10_000, lfs = {"sha256": "g1"}),
        SimpleNamespace(rfilename = "Model-Q4_K_M.strata", size = 12_000, lfs = {"sha256": "s1"}),
        SimpleNamespace(rfilename = "Model-Vision.strata", size = 800, lfs = {"sha256": "v1"}),
    ]
    fake_info = SimpleNamespace(siblings = siblings)
    monkeypatch.setattr(
        model_config, "_hub_model_info", lambda repo_id, hf_token, timeout = None: fake_info
    )
    monkeypatch.setattr(
        model_config,
        "_hub_model_info_slow_link",
        lambda repo_id, hf_token, files_metadata = True: fake_info,
    )
    monkeypatch.setattr(model_config, "hf_env_offline", lambda: False)
    monkeypatch.setattr(
        model_config, "_from_audio_cpp_identifier", lambda *a, **k: None, raising = False
    )

    import huggingface_hub
    from core.inference import llama_cpp

    monkeypatch.setattr(llama_cpp, "cached_gguf_for_load", lambda *a, **k: None)
    monkeypatch.setattr(
        huggingface_hub,
        "list_repo_files",
        lambda repo_id, token = None: [s.rfilename for s in siblings],
    )

    # Selecting the advertised GGUF key Q4_K_M must stay GGUF and not inherit *-Vision.strata
    cfg_gguf = model_config.ModelConfig.from_identifier(
        "org/Mixed-SameQuant", gguf_variant = "Q4_K_M", require_llama_server = False
    )
    assert cfg_gguf is not None
    assert cfg_gguf.is_strata is False
    assert cfg_gguf.is_vision is False

    # Selecting the qualified Strata key routes as Strata with vision
    monkeypatch.setattr(model_config, "_cached_strata_for_load", lambda *a, **k: None)
    cfg_strata = model_config.ModelConfig.from_identifier(
        "org/Mixed-SameQuant", gguf_variant = "Model-Q4_K_M.strata", require_llama_server = False
    )
    assert cfg_strata is not None
    assert cfg_strata.is_strata is True
    assert cfg_strata.is_vision is True


def test_strata_auto_selection_preserves_qualified_family_key(monkeypatch):
    siblings = [
        SimpleNamespace(rfilename = "FamilyA-Balanced.strata", size = 20_000, lfs = {"sha256": "a1"}),
        SimpleNamespace(rfilename = "FamilyB-Balanced.strata", size = 18_000, lfs = {"sha256": "b1"}),
    ]
    fake_info = SimpleNamespace(siblings = siblings)
    monkeypatch.setattr(
        model_config, "_hub_model_info", lambda repo_id, hf_token, timeout = None: fake_info
    )
    monkeypatch.setattr(
        model_config,
        "_hub_model_info_slow_link",
        lambda repo_id, hf_token, files_metadata = True: fake_info,
    )
    monkeypatch.setattr(model_config, "_cached_strata_for_load", lambda *a, **k: None)
    monkeypatch.setattr(model_config, "hf_env_offline", lambda: False)

    cfg = model_config.ModelConfig.from_identifier(
        "org/MultiFamily-Strata", gguf_variant = None, require_llama_server = False
    )
    assert cfg is not None
    assert cfg.is_strata is True
    assert cfg.gguf_variant == "FamilyA-Balanced"


def test_nested_local_qwen4_strata_pack_finds_repo_root_ple(tmp_path):
    (tmp_path / "Qwen4-35B-A3B-PLE-Q4.gguf").write_bytes(b"GGUF" * 8)
    sub = tmp_path / "Balanced"
    sub.mkdir()
    pack = sub / "Qwen4-35B-A3B-Balanced.strata"
    pack.write_bytes(b"STRATA" * 16)

    assert model_config.detect_gguf_model(str(pack)) == str(pack)
    assert model_config._find_local_gguf_by_variant(
        str(tmp_path), "Balanced/Qwen4-35B-A3B-Balanced"
    ) == str(pack)


def test_cache_inventory_admits_strata_only_hf_snapshot(tmp_path):
    from hub.services.models import cache_inventory

    snap = tmp_path / "models--strata-engine--Qwen4-35B-A3B-Strata" / "snapshots" / "rev1"
    snap.mkdir(parents = True)
    balanced = snap / "Qwen4-35B-A3B-Balanced.strata"
    balanced.write_bytes(b"STRATA" * 16)
    ple = snap / "Qwen4-35B-A3B-PLE-Q4.gguf"
    ple.write_bytes(b"GGUF" * 8)

    fake_files = [
        SimpleNamespace(
            file_name = "Qwen4-35B-A3B-Balanced.strata",
            file_path = balanced,
            blob_path = balanced,
            size_on_disk = balanced.stat().st_size,
        ),
        SimpleNamespace(
            file_name = "Qwen4-35B-A3B-PLE-Q4.gguf",
            file_path = ple,
            blob_path = ple,
            size_on_disk = ple.stat().st_size,
        ),
    ]
    fake_rev = SimpleNamespace(commit_hash = "rev1", snapshot_path = snap, files = fake_files)
    fake_repo = SimpleNamespace(
        repo_id = "strata-engine/Qwen4-35B-A3B-Strata",
        repo_path = snap.parents[1],
        revisions = [fake_rev],
    )
    assert cache_inventory._repo_gguf_size_bytes(fake_repo) == balanced.stat().st_size
    assert cache_inventory._repo_has_gguf_files(fake_repo) is True


def test_refused_mixed_repo_reserves_gguf_selector_and_reuses_complete_strata_pack(
    monkeypatch, tmp_path
):
    snap = tmp_path / "models--org--Mixed-SameQuant" / "snapshots" / "rev1"
    snap.mkdir(parents = True)
    gguf_file = snap / "Model-Q4_K_M.gguf"
    gguf_file.write_bytes(b"G" * 16)
    strata_file = snap / "Model-Q4_K_M.strata"
    strata_file.write_bytes(b"S" * 32)

    from core.inference import llama_cpp

    monkeypatch.setattr(model_config, "cache_reads_authorized", lambda *a, **k: True)
    monkeypatch.setattr(model_config, "_iter_hf_cache_snapshots", lambda repo_id: [snap])
    monkeypatch.setattr(model_config, "hf_env_offline", lambda: True)
    monkeypatch.setattr(
        model_config, "_hf_cache_main_gguf_files", lambda *a, **k: ["Model-Q4_K_M.gguf"]
    )
    # Simulate incomplete/unusable GGUF so auto-selection falls through to Strata
    monkeypatch.setattr(llama_cpp, "cached_gguf_for_load", lambda *a, **k: None)

    res = model_config._refused_repo_cached_gguf(
        "org/Mixed-SameQuant", None, None, owner_session = True
    )
    assert res == (str(strata_file), "Model-Q4_K_M.strata")


def test_cached_strata_snapshot_is_ready_and_its_pack_deletes(tmp_path):
    from hub.services.models.deletion import _delete_gguf_variant_from_repos
    from hub.utils.inventory_scan import is_gguf_repo_partial

    names = [
        "Qwen4-35B-A3B-Compact.strata",
        "Qwen4-35B-A3B-PLE-Q4.gguf",
        "Qwen4-35B-A3B-MTP.strata",
        "Qwen4-35B-A3B-Vision.strata",
    ]
    repo_dir = tmp_path / "models--strata-engine--Qwen4-35B-A3B-Strata"
    snap = repo_dir / "snapshots" / "rev1"
    (repo_dir / "blobs").mkdir(parents = True)
    snap.mkdir(parents = True)
    files = []
    for index, name in enumerate(names):
        blob = repo_dir / "blobs" / f"sha{index}"
        blob.write_bytes(b"x" * 64)
        (snap / name).symlink_to(blob)
        files.append(
            SimpleNamespace(
                file_name = name, file_path = str(snap / name), blob_path = str(blob), size_on_disk = 64
            )
        )
    repo = SimpleNamespace(
        repo_id = "strata-engine/Qwen4-35B-A3B-Strata",
        repo_type = "model",
        repo_path = repo_dir,
        revisions = [SimpleNamespace(files = files, snapshot_path = str(snap))],
    )
    assert is_gguf_repo_partial(repo.repo_id, repo.repo_path, snapshot_dir = snap) is False

    _delete_gguf_variant_from_repos(repo.repo_id, "Compact", [repo], None, root = tmp_path)
    # The last pack is gone, so its sidecars cannot launch and are reclaimed with it.
    assert not any((snap / name).is_symlink() for name in names)
    assert not any((repo.repo_path / "blobs").iterdir())
