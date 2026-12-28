# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import routes.models as models_module
from auth.authentication import get_current_subject
from routes.models import router as models_router
from storage import library_db
from utils.account_context import OWNER, run_as
from utils.models import model_config
from utils.paths import storage_roots


@pytest.fixture(autouse = True)
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))


@pytest.fixture()
def delete(monkeypatch):
    monkeypatch.setattr(
        models_module, "exports_root", lambda: run_as(OWNER, storage_roots.exports_root)
    )
    monkeypatch.setattr(models_module, "_active_diffusion_backend", lambda: None)
    monkeypatch.setattr(models_module, "_active_video_backend", lambda: None)
    monkeypatch.setattr(library_db, "delete_entry", lambda *_: None)
    monkeypatch.setattr(library_db, "list_entries", lambda: {})
    app = FastAPI()
    app.include_router(models_router, prefix = "/api/models")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    client = TestClient(app)

    def _delete(
        path,
        export_type = "merged",
        gguf_variant = None,
    ):
        return client.request(
            "DELETE",
            "/api/models/delete-finetuned",
            json = {
                "model_path": str(path),
                "source": "exported",
                "export_type": export_type,
                "gguf_variant": gguf_variant,
            },
        )

    return _delete


def _make_merged(
    directory: Path,
    *,
    base_model: str | None = None,
    shards: list[str] | None = None,
) -> Path:
    directory.mkdir(parents = True, exist_ok = True)
    (directory / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding = "utf-8")
    if base_model is not None:
        (directory / "export_metadata.json").write_text(
            json.dumps({"base_model": base_model}),
            encoding = "utf-8",
        )
    for name in shards if shards is not None else ["model.safetensors"]:
        (directory / name).write_bytes(b"weights")
    return directory


def _make_lora(directory: Path, *, base_model: str = "unsloth/Llama-3.2-1B") -> Path:
    directory.mkdir(parents = True, exist_ok = True)
    (directory / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": base_model}),
        encoding = "utf-8",
    )
    (directory / "adapter_model.safetensors").write_bytes(b"lora")
    return directory


def test_one_level_merged_and_lora_exports_are_listed():
    exports = run_as(OWNER, storage_roots.exports_root)
    merged = _make_merged(exports / "customer-support", base_model = "unsloth/Qwen3-4B")
    lora = _make_lora(exports / "support-adapter", base_model = "unsloth/Llama-3.2-1B")

    exported = run_as(OWNER, model_config.scan_exported_models)
    by_name = {name: (path, kind, base) for name, path, kind, base in exported}

    assert by_name["customer-support"] == (str(merged), "merged", "unsloth/Qwen3-4B")
    assert by_name["support-adapter"] == (str(lora), "lora", "unsloth/Llama-3.2-1B")


def test_one_level_sharded_merged_requires_all_shards():
    exports = run_as(OWNER, storage_roots.exports_root)
    merged = _make_merged(
        exports / "sharded-merged",
        shards = ["model-00001-of-00002.safetensors"],
    )
    index = {
        "metadata": {"total_size": 2},
        "weight_map": {
            "layer.0.weight": "model-00001-of-00002.safetensors",
            "layer.1.weight": "model-00002-of-00002.safetensors",
        },
    }
    (merged / "model.safetensors.index.json").write_text(json.dumps(index), encoding = "utf-8")

    assert run_as(OWNER, model_config.scan_exported_models) == []

    (merged / "model.safetensors.index.json").write_text("{not-json", encoding = "utf-8")
    assert run_as(OWNER, model_config.scan_exported_models) == []

    (merged / "model.safetensors.index.json").write_text(json.dumps(index), encoding = "utf-8")
    (merged / "model-00002-of-00002.safetensors").write_bytes(b"weights-2")

    exported = run_as(OWNER, model_config.scan_exported_models)
    assert [(name, path, kind) for name, path, kind, _base in exported] == [
        ("sharded-merged", str(merged), "merged"),
    ]


def test_one_level_export_with_nested_export_lists_only_children():
    exports = run_as(OWNER, storage_roots.exports_root)
    parent = _make_merged(exports / "customer-support")
    child = _make_lora(parent / "checkpoint-2-adapter", base_model = "unsloth/Qwen3-4B")

    exported = run_as(OWNER, model_config.scan_exported_models)

    assert [(name, path, kind, base) for name, path, kind, base in exported] == [
        ("customer-support / checkpoint-2-adapter", str(child), "lora", "unsloth/Qwen3-4B"),
    ]


def test_hub_upload_staging_prefix_skipped_only_for_one_level():
    exports = run_as(OWNER, storage_roots.exports_root)
    _make_merged(exports / "unsloth-hub-upload-abc")
    nested = _make_merged(exports / "unsloth-hub-upload-xyz" / "checkpoint-1")

    exported = run_as(OWNER, model_config.scan_exported_models)

    assert [(name, path, kind) for name, path, kind, _base in exported] == [
        ("unsloth-hub-upload-xyz / checkpoint-1", str(nested), "merged"),
    ]


def test_merged_export_with_eagle3_drafter_lists_once_as_merged():
    exports = run_as(OWNER, storage_roots.exports_root)
    merged = _make_merged(exports / "eagle-merged", base_model = "unsloth/Qwen3-4B")
    (merged / "drafter.json").write_text(
        json.dumps({"strategy": "eagle3", "files": ["eagle3"]}),
        encoding = "utf-8",
    )
    _make_merged(merged / "eagle3")

    exported = run_as(OWNER, model_config.scan_exported_models)

    assert [(name, path, kind, base) for name, path, kind, base in exported] == [
        ("eagle-merged", str(merged), "merged", "unsloth/Qwen3-4B"),
    ]


def test_unhashable_shard_in_an_index_hides_only_that_export():
    exports = run_as(OWNER, storage_roots.exports_root)
    bad = _make_merged(exports / "bad-index", shards = ["model-00001-of-00001.safetensors"])
    (bad / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": ["model-00001-of-00001.safetensors"]}}), encoding = "utf-8"
    )
    _make_lora(exports / "support-adapter")
    assert [name for name, *_ in run_as(OWNER, model_config.scan_exported_models)] == [
        "support-adapter"
    ]


def test_sharded_merged_without_its_index_is_still_being_written():
    # transformers writes the shard index after the shards.
    exports = run_as(OWNER, storage_roots.exports_root)
    merged = _make_merged(exports / "writing", shards = ["model-00001-of-00002.safetensors"])
    assert run_as(OWNER, model_config.scan_exported_models) == []

    (merged / "model-00002-of-00002.safetensors").write_bytes(b"weights-2")
    index = {
        "weight_map": {
            "a": "model-00001-of-00002.safetensors",
            "b": "model-00002-of-00002.safetensors",
        }
    }
    (merged / "model.safetensors.index.json").write_text(json.dumps(index), encoding = "utf-8")
    assert [name for name, *_ in run_as(OWNER, model_config.scan_exported_models)] == ["writing"]


def test_delete_refuses_export_that_gained_a_nested_export(delete):
    exports = run_as(OWNER, storage_roots.exports_root)
    target = _make_merged(exports / "customer-support", base_model = "unsloth/Qwen3-4B")
    assert [name for name, *_ in run_as(OWNER, model_config.scan_exported_models)] == [
        "customer-support"
    ]

    # Another tab saves a LoRA inside the folder while the delete dialog is open.
    nested = _make_lora(target / "checkpoint-2-adapter")

    response = delete(target)
    assert response.status_code == 409
    assert (target / "model.safetensors").is_file()
    assert (nested / "adapter_config.json").is_file()


def test_delete_refuses_while_a_nested_export_is_being_written(delete):
    # PEFT writes the adapter weights before adapter_config.json.
    exports = run_as(OWNER, storage_roots.exports_root)
    target = _make_merged(exports / "customer-support")
    partial = target / "checkpoint-2-adapter"
    partial.mkdir()
    (partial / "adapter_model.safetensors").write_bytes(b"lora")

    assert delete(target).status_code == 409
    assert (partial / "adapter_model.safetensors").is_file()


def test_delete_allows_plain_export_and_merged_with_eagle3_drafter(delete):
    exports = run_as(OWNER, storage_roots.exports_root)
    plain = _make_merged(exports / "plain-merged")
    with_eagle3 = _make_merged(exports / "eagle-merged")
    (with_eagle3 / "drafter.json").write_text(
        json.dumps({"strategy": "eagle3", "files": ["eagle3"]}),
        encoding = "utf-8",
    )
    _make_merged(with_eagle3 / "eagle3")
    two_level = _make_lora(exports / "run" / "checkpoint-1-adapter")

    for target, kind in ((plain, "merged"), (with_eagle3, "merged"), (two_level, "lora")):
        response = delete(target, kind)
        assert response.status_code == 200, response.text
        assert not target.exists()


def test_stray_or_hidden_subfolder_does_not_hide_the_export(delete):
    exports = run_as(OWNER, storage_roots.exports_root)
    stray = _make_merged(exports / "with-stray")
    (stray / "extra").mkdir()
    (stray / "extra" / "foo.bin").write_bytes(b"x")
    hidden = _make_merged(exports / "with-hidden")
    _make_merged(hidden / ".cache")

    names = sorted(name for name, *_ in run_as(OWNER, model_config.scan_exported_models))
    assert names == ["with-hidden", "with-stray"]
    # Removing the row would still take the stray weights: delete stays conservative.
    assert delete(stray).status_code == 409


def _make_vision_gguf(directory: Path, *quants: str) -> list[Path]:
    directory.mkdir(parents = True)
    for name in ("model.BF16-mmproj.gguf", "export_metadata.json", "Modelfile"):
        (directory / name).write_bytes(b"{}")
    weights = [directory / f"model.{quant}.gguf" for quant in quants]
    for weight in weights:
        weight.write_bytes(b"GGUF")
    return weights


def test_deleting_the_last_gguf_quant_removes_the_whole_export(delete):
    run = run_as(OWNER, storage_roots.exports_root) / "run"
    q4, q8 = _make_vision_gguf(run / "checkpoint-1", "Q4_K_M", "Q8_0")

    assert delete(q4, "gguf", "Q4_K_M").status_code == 200
    assert sorted(p.name for p in q8.parent.iterdir()) == [
        "Modelfile",
        "export_metadata.json",
        "model.BF16-mmproj.gguf",
        "model.Q8_0.gguf",
    ]

    assert delete(q8, "gguf", "Q8_0").status_code == 200
    assert not run.exists()


def test_deleting_the_last_gguf_quant_keeps_files_the_export_did_not_write(delete):
    export = run_as(OWNER, storage_roots.exports_root) / "run"
    (q4,) = _make_vision_gguf(export, "Q4_K_M")
    (export / "notes.txt").write_text("mine", encoding = "utf-8")
    (export / "mmproj-Other.F16.gguf").write_bytes(b"GGUF")
    (export / "mmproj-model.F16.gguf").write_bytes(b"GGUF")

    assert delete(q4, "gguf", "Q4_K_M").status_code == 200
    assert sorted(p.name for p in export.iterdir()) == [
        "Modelfile",
        "export_metadata.json",
        "mmproj-Other.F16.gguf",
        "notes.txt",
    ]


def test_projector_marker_inside_a_model_name_is_not_stripped(delete):
    export = run_as(OWNER, storage_roots.exports_root) / "run"
    export.mkdir(parents = True)
    weight = export / "a-model.Q4_K_M.gguf"
    other = export / "mmproj-a-mmproj-model.BF16.gguf"
    for path in (weight, other, export / "mmproj-a-model.BF16-00001-of-00001.gguf"):
        path.write_bytes(b"GGUF")
    assert delete(weight, "gguf", "Q4_K_M").status_code == 200
    assert list(export.iterdir()) == [other]


def test_eagle3_folder_before_its_manifest_is_written():
    # package_merged copies eagle3/ before it writes drafter.json.
    exports = run_as(OWNER, storage_roots.exports_root)
    merged = _make_merged(exports / "eagle-copying")
    _make_merged(merged / "eagle3")
    exported = run_as(OWNER, model_config.scan_exported_models)
    assert [(name, kind) for name, _path, kind, _base in exported] == [("eagle-copying", "merged")]


def test_unresolvable_export_name_does_not_blank_the_list():
    exports = run_as(OWNER, storage_roots.exports_root)
    odd = exports / "~no-such-user-22426"
    odd.mkdir(parents = True)
    (odd / "adapter_config.json").write_text("{}", encoding = "utf-8")
    _make_lora(exports / "support-adapter")
    names = sorted(name for name, *_ in run_as(OWNER, model_config.scan_exported_models))
    assert names == ["support-adapter", "~no-such-user-22426"]


def test_standalone_weights_win_over_a_stale_shard_index():
    # transformers never removes an old index when a later save is unsharded.
    exports = run_as(OWNER, storage_roots.exports_root)
    merged = _make_merged(exports / "resaved")
    index = {"weight_map": {"a": "model-00001-of-00002.safetensors"}}
    (merged / "model.safetensors.index.json").write_text(json.dumps(index), encoding = "utf-8")
    assert [name for name, *_ in run_as(OWNER, model_config.scan_exported_models)] == ["resaved"]
