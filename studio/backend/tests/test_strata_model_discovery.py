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
    # The row reads as the pack name, not "GGUF · Qwen4-35B-A3B-Ultra.strata".
    assert [v.display_label for v in variants] == [None, None, None]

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
    assert {
        "Qwen4-35B-A3B-Balanced.strata",
        "Qwen4-35B-A3B-PLE-Q4.gguf",
        "Qwen4-35B-A3B-MTP.strata",
        "Qwen4-35B-A3B-Vision.strata",
        "tokenizer/tokenizer.json",
    } <= set(snapshot_calls[0][1])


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


def test_qwen4_pack_without_its_ple_table_is_not_a_completed_variant(tmp_path):
    from hub.utils.inventory_scan import _completed_gguf_variants

    (tmp_path / "Qwen4-35B-A3B-Balanced.strata").write_bytes(b"x" * 64)
    (tmp_path / "Hy4-Flash-SQ-64.strata").write_bytes(b"x" * 64)
    assert _completed_gguf_variants(tmp_path) == {"SQ-64"}
    (tmp_path / "Qwen4-35B-A3B-PLE-Q4.gguf").write_bytes(b"x" * 64)
    assert _completed_gguf_variants(tmp_path) == {"SQ-64", "Balanced"}


def test_appledouble_metadata_does_not_vouch_for_an_empty_pack(tmp_path):
    from hub.utils.inventory_scan import _completed_gguf_variants

    (tmp_path / "._Hy4-Flash-SQ-64.strata").write_bytes(b"\x00\x05\x16\x07" + b"\0" * 60)
    (tmp_path / "Hy4-Flash-SQ-64.strata").write_bytes(b"")
    assert _completed_gguf_variants(tmp_path) == set()


def test_online_variant_is_not_downloaded_without_its_ple_table(monkeypatch, tmp_path):
    import asyncio

    from hub.services.models import gguf_variants
    from hub.utils import inventory_scan

    sizes = {
        "Qwen4-35B-A3B-Compact.strata": 64,
        "Qwen4-35B-A3B-PLE-Q4.gguf": 32,
    }

    class _Api:
        def __init__(self, token = None):
            pass

        def model_info(
            self,
            repo_id,
            files_metadata = False,
            timeout = None,
            **kwargs,
        ):
            return SimpleNamespace(
                tags = ["gguf"],
                library_name = None,
                pipeline_tag = "text-generation",
                sha = "a" * 40,
                siblings = [
                    SimpleNamespace(rfilename = name, size = size, lfs = {"sha256": f"sha-{name}"})
                    for name, size in sizes.items()
                ],
            )

    hub_cache = tmp_path / "hub"
    repo_dir = hub_cache / "models--strata-engine--Qwen4-35B-A3B-Strata"
    snapshot = repo_dir / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents = True)
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text("a" * 40)
    (snapshot / "Qwen4-35B-A3B-Compact.strata").write_bytes(b"x" * 64)
    monkeypatch.setattr("huggingface_hub.HfApi", _Api)
    monkeypatch.setenv("HF_HUB_CACHE", str(hub_cache))
    monkeypatch.setattr(inventory_scan, "hf_cache_roots", lambda **_kw: [hub_cache])
    monkeypatch.setattr(
        "utils.hf_cache_settings.get_hf_cache_paths",
        lambda: SimpleNamespace(hub_cache = hub_cache),
    )
    inventory_scan.invalidate_hf_cache_scans()

    def _row():
        answer = asyncio.run(
            gguf_variants.get_gguf_variants_response("strata-engine/Qwen4-35B-A3B-Strata")
        )
        return next(row for row in answer.variants if row.quant == "Compact")

    assert _row().downloaded is False
    (snapshot / "Qwen4-35B-A3B-PLE-Q4.gguf").write_bytes(b"x" * 32)
    inventory_scan.invalidate_hf_cache_scans()
    assert _row().downloaded is True


def test_local_qwen4_pack_without_ple_table_is_refused_not_routed_elsewhere(tmp_path):
    pack = tmp_path / "Qwen4-35B-A3B-Compact.strata"
    pack.write_bytes(b"x" * 64)
    for target in (pack, tmp_path):
        with pytest.raises(ValueError, match = "PLE table"):
            model_config.ModelConfig.from_identifier(str(target))
    (tmp_path / "Qwen4-35B-A3B-PLE-Q4.gguf").write_bytes(b"x" * 64)
    assert model_config.ModelConfig.from_identifier(str(pack)).is_strata


def test_custom_folder_keeps_an_hf_cache_strata_repo(tmp_path):
    repo = tmp_path / "models--strata-engine--Qwen4-35B-A3B-Strata"
    snap = repo / "snapshots" / ("a" * 40)
    snap.mkdir(parents = True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("a" * 40)
    for name in ("Qwen4-35B-A3B-Balanced.strata", "Qwen4-35B-A3B-PLE-Q4.gguf"):
        (snap / name).write_bytes(b"x" * 4096)

    rows = local_inventory._scan_custom_folder(tmp_path)

    assert [(r.source, r.model_format) for r in rows] == [("hf_cache", "gguf")]


@pytest.mark.parametrize("indexed", [True, False])
def test_an_openai_pack_pin_matches_only_the_served_pack(monkeypatch, indexed):
    import routes.inference as inference_route

    repo = "strata-engine/Qwen4-35B-A3B-Strata"
    idle = SimpleNamespace(is_loaded = False, model_identifier = None, hf_variant = None)
    backend = SimpleNamespace(
        active_model_name = repo,
        _managed_engine = object(),
        models = {repo: {"engine": "strata", "gguf_variant": "Balanced", "gguf_hf_repo": repo}},
    )
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: idle)
    monkeypatch.setattr(inference_route, "get_inference_backend", lambda: backend)
    monkeypatch.setattr(inference_route, "_managed_engine_alive", lambda _b: True)
    monkeypatch.setattr(inference_route, "_unindexed_build_stem", lambda _v: False)
    monkeypatch.setattr(
        "core.inference.local_model_resolver.local_gguf_pinned_variant",
        lambda name, **_kw: name.rsplit(":", 1)[-1] if indexed else None,
    )
    monkeypatch.setattr(
        "core.inference.local_model_resolver.local_gguf_withheld", lambda _name: False
    )

    assert inference_route._loaded_satisfies(f"{repo}:Balanced") is True
    assert inference_route._loaded_satisfies(f"{repo}:Compact") is False
    assert inference_route._loaded_satisfies(repo) is True
    # A generic repo tag is not a pack pin.
    assert inference_route._loaded_satisfies(f"{repo}:latest") is not indexed


def test_repo_tags_still_reach_a_strata_served_gguf(monkeypatch):
    import routes.inference as inference_route

    repo = "unsloth/Qwen4-35B-A3B-GGUF"
    idle = SimpleNamespace(is_loaded = False, model_identifier = None, hf_variant = None)
    backend = SimpleNamespace(
        active_model_name = repo,
        _managed_engine = object(),
        models = {repo: {"engine": "strata", "gguf_variant": "UD-IQ4_XS", "gguf_hf_repo": repo}},
    )
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: idle)
    monkeypatch.setattr(inference_route, "get_inference_backend", lambda: backend)
    monkeypatch.setattr(inference_route, "_managed_engine_alive", lambda _b: True)
    monkeypatch.setattr(inference_route, "_unindexed_build_stem", lambda _v: False)
    monkeypatch.setattr(
        "core.inference.local_model_resolver.local_gguf_pinned_variant", lambda name, **_kw: None
    )
    monkeypatch.setattr(
        "core.inference.local_model_resolver.local_gguf_withheld", lambda _name: False
    )

    assert inference_route._loaded_satisfies(f"{repo}:latest") is True
    assert inference_route._loaded_satisfies(f"{repo}:UD-IQ4_XS") is True
    assert inference_route._loaded_satisfies(f"{repo}:UD-Q4_K_XL") is False


def test_a_loose_strata_pack_resolves_for_local_serving(tmp_path):
    from core.inference import local_model_resolver

    pack = tmp_path / "Qwen4-35B-A3B-Balanced.strata"
    pack.write_bytes(b"x" * 4096)
    info = SimpleNamespace(path = str(pack), source = "custom")
    assert local_model_resolver._local_gguf_entry("custom/pack", info) is None

    (tmp_path / "Qwen4-35B-A3B-PLE-Q4.gguf").write_bytes(b"x" * 4096)
    entry = local_model_resolver._local_gguf_entry("custom/pack", info)
    assert entry is not None and entry.load_path == str(pack)
    # A sidecar is never a servable model.
    mtp = tmp_path / "Qwen4-35B-A3B-MTP.strata"
    mtp.write_bytes(b"x" * 4096)
    assert (
        local_model_resolver._local_gguf_entry("custom/mtp", SimpleNamespace(path = str(mtp))) is None
    )
