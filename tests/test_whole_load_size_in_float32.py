# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A 16-bit checkpoint loaded as float32 takes twice its file size, so it is split over the GPUs sooner."""

import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file

import unsloth  # noqa: F401
from unsloth import import_fixes
from unsloth.models import tp_native

HALF, FULL, CODES = 1 << 20, 1 << 18, 1 << 19  # bytes


@pytest.fixture
def checkpoint(tmp_path):
    return _write(tmp_path)


def _write(tmp_path):
    save_file(
        {
            "a.weight": torch.zeros(HALF // 4, dtype = torch.bfloat16),
            "b.weight": torch.zeros(HALF // 4, dtype = torch.float16),
            "c.weight": torch.zeros(FULL // 4, dtype = torch.float32),
            "d.weight_packed": torch.zeros(CODES, dtype = torch.uint8),
        },
        str(tmp_path / "model.safetensors"),
    )
    return str(tmp_path), os.path.getsize(tmp_path / "model.safetensors")


@pytest.mark.parametrize("key", ["dtype", "torch_dtype"])
@pytest.mark.parametrize("dtype", [torch.float32, "float32"])
def test_only_16_bit_tensors_grow(checkpoint, key, dtype):
    name, size = checkpoint
    assert tp_native._checkpoint_load_bytes(name, {key: dtype}) == size + HALF


@pytest.mark.parametrize("kwargs", [{}, {"dtype": torch.bfloat16}, {"dtype": "auto"}])
def test_other_loads_take_the_file_size(checkpoint, kwargs):
    name, size = checkpoint
    assert tp_native._checkpoint_load_bytes(name, kwargs) == size


def _split(
    monkeypatch,
    name,
    free,
    votes = None,
    **kwargs,
):
    monkeypatch.setattr(tp_native, "_ACCELERATOR_TYPES", ("cpu",))
    monkeypatch.setattr(torch.cpu, "mem_get_info", lambda device: (free, free), raising = False)
    monkeypatch.setattr(
        dist, "all_reduce", lambda flag, **kwargs: votes is not None and flag.fill_(max(votes))
    )
    mesh = SimpleNamespace(get_group = lambda: None)
    return tp_native._whole_load_exceeds_device(name, kwargs, mesh, torch.device("cpu"))


@pytest.mark.parametrize("dtype, split", [(torch.bfloat16, False), (torch.float32, True)])
def test_a_float32_load_larger_than_the_gpu_is_split(checkpoint, monkeypatch, dtype, split):
    name, size = checkpoint
    free = int((size + HALF / 2) / 0.9)  # room for the files, not for the float32 weights
    assert _split(monkeypatch, name, free, dtype = dtype) is split


LAYER = 4 * (1 << 16)  # bytes of one layer's experts in 16-bit


def _experts(
    tmp_path,
    layers,
    stored = torch.bfloat16,
    prefix = "model.layers",
    **extra,
):
    size = LAYER // 4 // torch.bfloat16.itemsize
    tensors = {
        f"{prefix}.{i}.mlp.experts.{e}.up_proj.weight": torch.zeros(size, dtype = stored)
        for i in range(layers)
        for e in range(4)
    }
    save_file({**tensors, **extra}, str(tmp_path / "model.safetensors"))
    return str(tmp_path), os.path.getsize(tmp_path / "model.safetensors")


@pytest.fixture
def merging(monkeypatch):
    monkeypatch.setattr(import_fixes, "_is_transformers_5", lambda: True)


@pytest.mark.parametrize("prefix", ["model.layers", "vision_tower.blocks"])
@pytest.mark.parametrize("dtype, grow", [(torch.bfloat16, 1), (torch.float32, 2)])
def test_listed_experts_need_room_for_one_layer(
    tmp_path, monkeypatch, merging, prefix, dtype, grow
):
    name, _ = _experts(tmp_path, 4, prefix = prefix)
    nbytes, merge = tp_native._whole_load_bytes(name, {"dtype": dtype})
    assert merge == LAYER * grow
    assert _split(monkeypatch, name, nbytes + merge - 1, dtype = dtype)
    assert not _split(monkeypatch, name, nbytes + merge, dtype = dtype)


def test_a_deep_model_that_fits_still_loads_whole(tmp_path, monkeypatch, merging):
    name, size = _experts(tmp_path, 32)
    assert not _split(monkeypatch, name, int(size / 0.9) + 1, dtype = torch.bfloat16)
    assert _split(monkeypatch, name, int(size / 0.9) - 1, dtype = torch.bfloat16)


@pytest.mark.parametrize(
    "stored, extra",
    [
        (torch.uint8, {}),
        (torch.int8, {}),
        (torch.float8_e4m3fn, {}),
        (torch.float32, {}),
        (torch.bfloat16, {"a.weight": torch.zeros(8, dtype = torch.uint8)}),
    ],
)
def test_other_experts_need_no_room_in_16_bit(tmp_path, merging, stored, extra):
    name, size = _experts(tmp_path, 2, stored = stored, **extra)
    assert tp_native._whole_load_bytes(name, {"dtype": torch.bfloat16}) == (size, 0)


def test_transformers_4_merges_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(import_fixes, "_is_transformers_5", lambda: False)
    name, size = _experts(tmp_path, 2)
    assert tp_native._whole_load_bytes(name, {"torch_dtype": torch.bfloat16}) == (size, 0)


def test_only_transformers_5_merges(tmp_path):
    import transformers

    name, _ = _experts(tmp_path, 2)
    five = int(transformers.__version__.split(".")[0]) >= 5
    assert tp_native._whole_load_bytes(name, {})[1] == (LAYER if five else 0)


def test_an_unreadable_header_keeps_the_file_size(tmp_path, merging):
    (tmp_path / "broken.safetensors").write_bytes(b"x" * 100)
    weight_map = {"a.mlp.experts.0.w": "broken.safetensors"}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    assert tp_native._whole_load_bytes(str(tmp_path), {"dtype": torch.float32}) == (100, 0)


def test_the_index_is_resolved_once_per_decision(tmp_path, monkeypatch, merging):
    name, size = _experts(tmp_path, 2)
    calls, resolve = [], tp_native._checkpoint_index
    monkeypatch.setattr(
        tp_native, "_checkpoint_index", lambda *args: calls.append(1) or resolve(*args)
    )
    _split(monkeypatch, name, size, dtype = torch.float32)
    assert len(calls) == 1


@pytest.mark.parametrize("votes, split", [((0, 0), False), ((0, 1), True)])
def test_every_rank_follows_the_vote(checkpoint, monkeypatch, votes, split):
    name, size = checkpoint
    assert _split(monkeypatch, name, size * 4, votes = votes) is split


def test_no_safetensors_loads_whole(tmp_path, monkeypatch):
    torch.save({}, tmp_path / "pytorch_model.bin")
    assert not _split(monkeypatch, str(tmp_path), 1, dtype = torch.float32)
