# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_export_gguf_discovery import _backend, _gguf  # noqa: E402


def _use_the_real_name_helper(export_mod, monkeypatch):
    path = Path(__file__).resolve().parents[3] / "unsloth" / "disk_utils.py"
    spec = importlib.util.spec_from_file_location("_disk_utils_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(export_mod, "gguf_folder_name", module.gguf_folder_name, raising = False)


@pytest.mark.parametrize(
    "push, repo_id, name",
    [
        (False, "", "export"),
        (False, "me/Ignored", "export"),
        (True, "me/My-Model-7B", "My-Model-7B"),
    ],
)
def test_gguf_export_converts_from_a_folder_with_the_users_name(
    monkeypatch, tmp_path, push, repo_id, name
):
    seen = []

    class _Model:
        def save_pretrained_gguf(self, model_save_path, tokenizer, quantization_method):
            seen.append(Path(model_save_path))
            return {"gguf_files": [str(_gguf(Path(f"{model_save_path}_gguf") / "m.Q8_0.gguf"))]}

    export_mod, backend, save_dir, _cwd = _backend(monkeypatch, tmp_path, _Model())
    _use_the_real_name_helper(export_mod, monkeypatch)
    monkeypatch.setattr(export_mod, "_hub_push_token", lambda token: None)
    backend.export_gguf(str(save_dir), "q8_0", push_to_hub = push, repo_id = repo_id)
    assert seen[0].name == name
    assert seen[0].parent.name.startswith("_tmp_model_") and seen[0].parent.parent == save_dir
    assert sorted(p.name for p in save_dir.iterdir() if p.suffix != ".json") == ["m.Q8_0.gguf"]


def test_mlx_adapter_is_staged_under_the_name_of_its_folder(monkeypatch, tmp_path):
    seen = []

    class _Model:
        def save_lora_adapters(
            self,
            path,
            adapter_format = "mlx",
        ):
            os.mkdir(path)
            seen.append(Path(path))

    export_mod, backend, _save_dir, _cwd = _backend(monkeypatch, tmp_path, _Model())
    _use_the_real_name_helper(export_mod, monkeypatch)
    backend.current_tokenizer = type("T", (), {"save_pretrained": lambda self, path: None})()
    backend._convert_peft_dir_to_gguf = lambda path, outtype, token: _gguf(Path(path) / "a.gguf")
    backend._save_mlx_adapter(str(tmp_path / "my-lora"), "peft", gguf_outtype = "f16")
    assert seen[0].name == "my-lora"
    assert os.listdir(tmp_path / "my-lora") == ["a.gguf"]


def test_the_module_imports_when_unsloth_refuses_the_host(monkeypatch):
    class _Refuses:
        def find_spec(
            self,
            name,
            path = None,
            target = None,
        ):
            if name == "unsloth":
                raise NotImplementedError("You need a GPU.")

    import core.export.export as real

    for name in [n for n in sys.modules if n == "unsloth" or n.startswith("unsloth.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_Refuses(), *sys.meta_path])
    spec = importlib.util.spec_from_file_location("_export_under_test", real.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert isinstance(module._UNSLOTH_IMPORT_ERROR, NotImplementedError)
    assert module.gguf_folder_name("me/x") == "model"
