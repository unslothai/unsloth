# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Slices offload_to_disk out of _utils with ast: importing _utils needs a GPU."""

import ast
import contextlib
import ntpath
import os
import pickle
import time
import types
import uuid
from pathlib import Path

import pytest
import torch

UTILS_PATH = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "_utils.py"


def _load(os_module = os):
    src = UTILS_PATH.read_text(encoding = "utf-8")
    ns = {
        "os": os_module,
        "pickle": pickle,
        "torch": torch,
        "contextlib": contextlib,
        "uuid": uuid,
        "time": time,
    }
    wanted = {
        "offload_to_disk",
        "_offload_location",
        "map_through_disk",
        "offload_output_embeddings",
    }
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
    assert location.name.startswith("input_embeddings.pt.")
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
    location = Path(offloaded._offloaded_file_location)
    assert location.parent == Path("tmp") / "unsloth" / "Llama-3.2-1B"
    assert location.name.startswith("output_embeddings.pt.")


def test_windows_paths_stay_under_temporary_location_and_keep_the_drive():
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


def _table(value):
    return torch.nn.Parameter(torch.full((64, 32), float(value)))


def test_a_table_in_use_survives_a_second_offload_of_that_name(tmp_path):
    offload = _offload_to_disk()
    first = offload(_table(1), _model("org/model"), "input_embeddings", str(tmp_path))
    second = offload(_table(2), _model("org/model"), "input_embeddings", str(tmp_path))
    assert torch.equal(first, _table(1)) and torch.equal(second, _table(2))
    if os.name != "nt":  # Windows keeps a file while it is mapped
        assert not _files(tmp_path)


def _files(folder):
    return sorted(p.name for p in folder.rglob("*") if p.is_file())


def test_files_left_by_ended_runs_are_deleted(tmp_path):
    folder = tmp_path / "org" / "model"
    folder.mkdir(parents = True)
    for name, age in (
        ("input_embeddings.pt.old", 7200),
        ("input_embeddings.pt.new", 0),
        ("notes", 7200),
    ):
        (folder / name).write_bytes(b"x")
        os.utime(folder / name, (time.time() - age,) * 2)
    _offload_to_disk()(_table(1), _model("org/model"), "input_embeddings", str(tmp_path))
    assert "input_embeddings.pt.old" not in _files(tmp_path)
    assert {"input_embeddings.pt.new", "notes"} <= set(_files(tmp_path))


def test_another_rank_may_write_between_save_and_load(tmp_path, monkeypatch):
    save, target = torch.save, tmp_path / "org" / "model" / "input_embeddings.pt"

    def save_then_other_rank_starts(*args, **kwargs):
        save(*args, **kwargs)
        target.write_bytes(b"PK")

    monkeypatch.setattr(torch, "save", save_then_other_rank_starts)
    table = _offload_to_disk()(_table(3), _model("org/model"), "input_embeddings", str(tmp_path))
    assert torch.equal(table, _table(3))


def test_a_failed_offload_leaves_no_file(tmp_path, monkeypatch):
    def full_disk(value, path, **kwargs):
        Path(path).write_bytes(b"half")
        raise OSError("No space left on device")

    monkeypatch.setattr(torch, "save", full_disk)
    with pytest.raises(OSError, match = "No space"):
        _offload_to_disk()(_table(1), _model("org/model"), "input_embeddings", str(tmp_path))
    assert not _files(tmp_path)


def test_a_head_that_decodes_its_weight_is_registered(tmp_path):
    class Head:
        reads = 0

        @property
        def weight(self):  # as a packed GGUF head: a new plain tensor each time
            self.reads += 1
            return torch.arange(32, dtype = torch.float16).view(8, 4)

    head, model = Head(), _model("org/model")
    model.get_output_embeddings = lambda: head
    model.set_output_embeddings = lambda layer: setattr(model, "lm_head", layer)
    _load()["offload_output_embeddings"](model, str(tmp_path))
    layer = model.lm_head
    assert [name for name, _ in layer.named_parameters()] == ["weight"]
    assert not layer.weight.requires_grad and head.reads == 1
    assert torch.equal(layer.weight, torch.arange(32, dtype = torch.float16).view(8, 4))
