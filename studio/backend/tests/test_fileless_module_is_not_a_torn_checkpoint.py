# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""A downloaded embedder whose modules.json ends in a Normalize step has no folder for it."""

import json
import struct

import pytest

from utils.utils import checkpoint_directory_is_complete


def _embedder(root, *names):
    modules = [
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"}
    ]
    for i, name in enumerate(names, 1):
        modules.append(
            {
                "idx": i,
                "name": str(i),
                "path": f"{i}_{name}",
                "type": f"sentence_transformers.models.{name}",
            }
        )
    (root / "modules.json").write_text(json.dumps(modules), encoding = "utf-8")
    (root / "config.json").write_text("{}", encoding = "utf-8")
    header = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 4)
    return root


# sentence-transformers 5.4 moved the class, and saves name it by its new path.
@pytest.mark.parametrize("package", ["models", "sentence_transformer.modules.normalize"])
def test_missing_normalize_folder_is_complete(tmp_path, package):
    root = _embedder(tmp_path, "Pooling", "Normalize")
    modules = json.loads((root / "modules.json").read_text(encoding = "utf-8"))
    modules[-1]["type"] = f"sentence_transformers.{package}.Normalize"
    (root / "modules.json").write_text(json.dumps(modules), encoding = "utf-8")
    (root / "1_Pooling").mkdir()
    (root / "1_Pooling" / "config.json").write_text("{}", encoding = "utf-8")
    assert checkpoint_directory_is_complete(root)


@pytest.mark.parametrize("name", ["Pooling", "Dense"])
def test_missing_folder_of_a_module_with_files_is_torn(tmp_path, name):
    assert not checkpoint_directory_is_complete(_embedder(tmp_path, name))
