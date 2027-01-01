# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A 16-bit checkpoint loaded as float32 takes twice its file size, so it is split over the GPUs sooner."""

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file

import unsloth  # noqa: F401
from unsloth.models import tp_native

HALF, FULL, CODES = 1 << 20, 1 << 18, 1 << 19  # bytes


@pytest.fixture
def checkpoint(tmp_path):
    return _write(tmp_path, "a.weight")


def _write(tmp_path, first):
    save_file(
        {
            first: torch.zeros(HALF // 4, dtype = torch.bfloat16),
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


def _split(monkeypatch, name, free, **kwargs):
    monkeypatch.setattr(tp_native, "_ACCELERATOR_TYPES", ("cpu",))
    monkeypatch.setattr(torch.cpu, "mem_get_info", lambda device: (free, free), raising = False)
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kwargs: None)
    mesh = SimpleNamespace(get_group = lambda: None)
    return tp_native._whole_load_exceeds_device(name, kwargs, mesh, torch.device("cpu"))


@pytest.mark.parametrize("dtype, split", [(torch.bfloat16, False), (torch.float32, True)])
def test_a_float32_load_larger_than_the_gpu_is_split(checkpoint, monkeypatch, dtype, split):
    name, size = checkpoint
    free = int((size + HALF / 2) / 0.9)  # room for the files, not for the float32 weights
    assert _split(monkeypatch, name, free, dtype = dtype) is split


@pytest.mark.parametrize("first, split", [("a.weight", False), ("mlp.experts.0.weight", True)])
def test_experts_stored_one_by_one_need_room_to_merge(tmp_path, monkeypatch, first, split):
    name, size = _write(tmp_path, first)
    assert _split(monkeypatch, name, int(size * 1.1 / 0.9)) is split
    assert not _split(monkeypatch, name, int(size * 1.3 / 0.9))
