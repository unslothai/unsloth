# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Slices offload_to_disk out of _utils with ast: importing _utils needs a GPU."""

import ast
import ntpath
import os
import pickle
import types
from pathlib import Path

import pytest
import torch

UTILS_PATH = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "_utils.py"


def _load(os_module = os):
    src = UTILS_PATH.read_text(encoding = "utf-8")
    ns = {"os": os_module, "pickle": pickle, "torch": torch}
    wanted = {"offload_to_disk", "_offload_location"}
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            exec(ast.get_source_segment(src, node), ns)
    assert "offload_to_disk" in ns, "offload_to_disk not found in _utils.py"
    return ns


def _offload_to_disk():
    return _load()["offload_to_disk"]


def _model(name_or_path):
    return types.SimpleNamespace(config = types.SimpleNamespace(_name_or_path = str(name_or_path)))


def _assert_offloaded_under_scratch(tmp_path, name_or_path):
    model_dir = tmp_path / "model_dir"
    model_dir.mkdir(exist_ok = True)
    scratch = tmp_path / "scratch"
    weight = torch.nn.Embedding(8, 4)

    offloaded = _offload_to_disk()(weight, _model(name_or_path), "input_embeddings", str(scratch))

    location = Path(offloaded._offloaded_file_location).resolve()
    assert location.is_relative_to(scratch.resolve())
    assert location.name == "input_embeddings.pt"
    assert torch.equal(offloaded, weight.weight)
    assert list(model_dir.iterdir()) == []
    assert not (tmp_path / "sibling").exists()


@pytest.mark.parametrize("name_or_path", ["unsloth/Llama-3.2-1B", "./local_model", "../sibling"])
def test_offload_stays_under_temporary_location(tmp_path, monkeypatch, name_or_path):
    (tmp_path / "work").mkdir()
    monkeypatch.chdir(tmp_path / "work")
    _assert_offloaded_under_scratch(tmp_path, name_or_path)


def test_absolute_model_dir_stays_clean(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _assert_offloaded_under_scratch(tmp_path, tmp_path / "model_dir")


def test_hub_id_keeps_its_org_model_layout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    offloaded = _offload_to_disk()(
        torch.nn.Embedding(8, 4), _model("unsloth/Llama-3.2-1B"), "output_embeddings", "tmp"
    )
    expected = Path("tmp") / "unsloth" / "Llama-3.2-1B" / "output_embeddings.pt"
    assert Path(offloaded._offloaded_file_location) == expected


def test_windows_paths_stay_under_temporary_location_and_keep_the_drive():
    # Run the path logic with ntpath so the Windows cases are checked on any OS.
    ns = _load(types.SimpleNamespace(path = ntpath, sep = "\\"))
    assert "_offload_location" in ns, "_offload_location not found in _utils.py"
    location = ns["_offload_location"]
    cases = {
        "C:\\models\\llama": "tmp\\C\\models\\llama",
        "D:\\models\\llama": "tmp\\D\\models\\llama",
        "C:/models/llama": "tmp\\C\\models\\llama",
        "\\\\server\\share\\llama": "tmp\\server\\share\\llama",
        "unsloth/Llama-3.2-1B": "tmp\\unsloth\\Llama-3.2-1B",
        "\\\\?\\C:\\models\\llama": "tmp\\C\\models\\llama",
        "\\\\.\\D:\\models\\llama": "tmp\\D\\models\\llama",
        "\\\\?\\UNC\\server\\share\\llama": "tmp\\UNC\\server\\share\\llama",
    }
    for name, expected in cases.items():
        assert location("tmp", name) == expected, name
    escaped = location("tmp", "..\\..\\evil")
    assert escaped.startswith("tmp\\") and ".." not in escaped.split("\\"), escaped
    assert escaped.endswith("\\evil"), escaped


def test_relative_local_paths_keep_distinct_live_offloads(tmp_path, monkeypatch):
    (tmp_path / "run").mkdir()
    monkeypatch.chdir(tmp_path / "run")
    offload = _offload_to_disk()
    scratch = str(tmp_path / "scratch")
    first = torch.nn.Embedding(8, 4)
    second = torch.nn.Embedding(8, 4)
    a = offload(first, _model("../checkpoint"), "input_embeddings", scratch)
    b = offload(second, _model("./checkpoint"), "input_embeddings", scratch)
    assert a._offloaded_file_location != b._offloaded_file_location
    assert torch.equal(a, first.weight)
    assert torch.equal(b, second.weight)
