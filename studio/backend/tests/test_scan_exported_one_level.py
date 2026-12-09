# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One-level merged and LoRA exports under exports/<name> are discovered safely."""

import json
from pathlib import Path

import pytest
from fastapi import HTTPException

from hub.services.models import local_model_actions as actions
from utils.account_context import OWNER, run_as
from utils.models import model_config
from utils.paths import storage_roots


@pytest.fixture(autouse = True)
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))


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

    # Missing second shard: must not be listed yet.
    assert run_as(OWNER, model_config.scan_exported_models) == []

    # Malformed index JSON: must not be listed.
    (merged / "model.safetensors.index.json").write_text("{not-json", encoding = "utf-8")
    assert run_as(OWNER, model_config.scan_exported_models) == []

    # Restore valid index and write the missing shard: now listed.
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


def test_delete_refuses_export_that_gained_a_nested_export():
    exports = run_as(OWNER, storage_roots.exports_root)
    target = _make_merged(exports / "customer-support", base_model = "unsloth/Qwen3-4B")

    # Initially listed as a single one-level export.
    exported = run_as(OWNER, model_config.scan_exported_models)
    assert [name for name, _p, _k, _b in exported] == ["customer-support"]

    # Another tab saves a LoRA inside the folder while the delete dialog is open.
    nested = _make_lora(target / "checkpoint-2-adapter")

    with pytest.raises(HTTPException) as caught:
        run_as(OWNER, actions._delete_blocking, target, set())
    assert caught.value.status_code == 409
    assert (target / "model.safetensors").is_file()
    assert (nested / "adapter_config.json").is_file()


def test_delete_allows_plain_export_and_merged_with_eagle3_drafter():
    exports = run_as(OWNER, storage_roots.exports_root)
    plain = _make_merged(exports / "plain-merged")
    with_eagle3 = _make_merged(exports / "eagle-merged")
    (with_eagle3 / "drafter.json").write_text(
        json.dumps({"strategy": "eagle3", "files": ["eagle3"]}),
        encoding = "utf-8",
    )
    _make_merged(with_eagle3 / "eagle3")

    run_as(OWNER, actions._delete_blocking, plain, set())
    assert not plain.exists()

    run_as(OWNER, actions._delete_blocking, with_eagle3, set())
    assert not with_eagle3.exists()


def test_delete_outside_exports_root_with_nested_weights_is_still_deleted(tmp_path):
    custom_root = tmp_path / "custom"
    target = _make_merged(custom_root / "my-model")
    _make_merged(target / "nested-weights")

    run_as(OWNER, actions._delete_blocking, target, {actions._identity(custom_root)})

    assert not target.exists()
    assert custom_root.is_dir()


def test_delete_refuses_plain_run_dir_inside_exports_root_with_nested_export():
    exports = run_as(OWNER, storage_roots.exports_root)
    run_dir = exports / "my-run"
    nested = _make_merged(run_dir / "checkpoint-1-merged")

    with pytest.raises(HTTPException) as caught:
        run_as(OWNER, actions._delete_blocking, run_dir, set())
    assert caught.value.status_code == 409
    assert (nested / "config.json").is_file()
    assert (nested / "model.safetensors").is_file()
