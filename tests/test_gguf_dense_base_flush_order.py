# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
import json
import sys
import types

import safetensors.torch
import pytest
import torch
import transformers
from safetensors.torch import load_file
from torch.multiprocessing.reductions import StorageWeakRef

from unsloth.models import gguf_packed as gp
from unsloth.models import quantized_base_export as qbe


class _Decoded(torch.Tensor):
    # Stands in for a GPU-decoded weight and logs its host copy.
    log = None

    @classmethod
    def __torch_function__(
        cls,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        out = super().__torch_function__(func, types, args, kwargs or {})
        if func is torch.Tensor.cpu:
            cls.log.append(("host", args[0]._name))
            return out.as_subclass(torch.Tensor)
        if func is torch.Tensor.contiguous:
            out._name = args[0]._name
        return out


def test_full_shard_is_written_before_the_next_weight_reaches_the_host(monkeypatch, tmp_path):
    log = []
    _Decoded.log = log
    weights = {f"w{i}": torch.full((4, 64), float(i), dtype = torch.bfloat16) for i in range(3)}

    def items(model, dtype, *_):
        for name, value in weights.items():
            value = value.as_subclass(_Decoded)
            value._name = name
            yield name, value

    real_save = safetensors.torch.save_file

    def save_file(
        tensors,
        path,
        metadata = None,
    ):
        log.append(("flush", tuple(tensors)))
        return real_save(tensors, path, metadata = metadata)

    monkeypatch.setattr(gp, "_base_state_items", items)
    monkeypatch.setattr(safetensors.torch, "save_file", save_file)
    model = torch.nn.Module()
    model.config = transformers.PretrainedConfig()
    # 512 bytes per weight, two per shard.
    gp.write_gguf_dense_base(model, tmp_path, dtype = torch.bfloat16, max_shard_bytes = 1024)
    assert log == [
        ("host", "w0"),
        ("host", "w1"),
        ("flush", ("w0", "w1")),
        ("host", "w2"),
        ("flush", ("w2",)),
    ], log
    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    assert index["metadata"]["total_size"] == 3 * 512
    for name, file in index["weight_map"].items():
        assert torch.equal(load_file(tmp_path / file)[name], weights[name])


@pytest.mark.parametrize(
    "available, expected",
    [
        (3 << 30, 768 << 20),
        (8 << 30, 2 << 30),
        (32 << 30, 4 << 30),
        (1 << 20, 128 << 20),
        (0, 4 << 30),
    ],
)
def test_shards_hold_a_quarter_of_the_available_ram_at_most(monkeypatch, available, expected):
    monkeypatch.delenv("UNSLOTH_GGUF_ADAPTIVE_SHARDS", raising = False)
    monkeypatch.setattr(gp, "_host_available_bytes", lambda: available)
    monkeypatch.setattr(gp, "_write_gguf_dense_base", lambda model, directory, dtype, limit: limit)
    assert gp.write_gguf_dense_base(None, "x") == expected
    assert gp.write_gguf_dense_base(None, "x", max_shard_bytes = 4 << 30) == 4 << 30
    monkeypatch.setenv("UNSLOTH_GGUF_ADAPTIVE_SHARDS", "0")
    assert gp.write_gguf_dense_base(None, "x") == 4 << 30


def test_little_ram_writes_the_same_tensors_in_more_files(monkeypatch, tmp_path):
    weights = {
        f"w{i}": torch.full((64 << 10, 512), float(i), dtype = torch.bfloat16) for i in range(5)
    }
    monkeypatch.delenv("UNSLOTH_GGUF_ADAPTIVE_SHARDS", raising = False)
    monkeypatch.setattr(gp, "_base_state_items", lambda *_: iter(weights.items()))
    model = torch.nn.Module()
    model.config = transformers.PretrainedConfig()
    for available, files in ((64 << 30, 1), (1 << 20, 3)):  # 64 MiB per weight
        monkeypatch.setattr(gp, "_host_available_bytes", lambda: available)
        out = tmp_path / str(files)
        gp.write_gguf_dense_base(model, out, dtype = torch.bfloat16)
        index = json.loads((out / "model.safetensors.index.json").read_text())
        assert len(set(index["weight_map"].values())) == files
        for name, file in index["weight_map"].items():
            assert torch.equal(load_file(out / file)[name], weights[name])


def _alive_at_each_decode(decode, decoded):
    alive = []

    def spy(*args, **kwargs):
        alive.append(sum(not ref.expired() for ref in decoded))
        out = decode(*args, **kwargs)
        decoded.append(StorageWeakRef(out.untyped_storage()))
        return out

    return spy, alive


def test_a_decoded_weight_is_gone_before_the_next_one(monkeypatch):
    model, cls = torch.nn.Module(), gp.gguf_expert_param_class()
    # Q8_0: rows of one block with scale 1.
    for i, name in enumerate(("gate_up_proj", "down_proj", "up_proj"), 1):
        blocks = torch.full((2, 32, 34), i, dtype = torch.uint8)
        blocks[..., :2] = torch.tensor([0, 60], dtype = torch.uint8)
        setattr(model, name, cls(blocks, ggml_type = 8, packed_cols = 32))
    spy, alive = _alive_at_each_decode(cls.dequantize, [])
    monkeypatch.setattr(cls, "dequantize", spy)
    saved = {}
    for name, value in gp._base_state_items(model, torch.float16):
        saved[name] = value.clone()  # the copy in host memory
        del value
    assert [float(v.mean()) for v in saved.values()] == [1, 2, 3] and alive == [0, 0, 0]


def test_a_decoded_bitsandbytes_weight_is_gone_before_the_next_one(monkeypatch):
    functional = types.SimpleNamespace(dequantize_4bit = lambda data, state: data * 2.0)
    monkeypatch.setitem(sys.modules, "bitsandbytes", types.SimpleNamespace(functional = functional))
    monkeypatch.setitem(sys.modules, "bitsandbytes.functional", functional)
    spy, alive = _alive_at_each_decode(functional.dequantize_4bit, [])
    functional.dequantize_4bit = spy
    model = torch.nn.Sequential(*(torch.nn.Linear(4, 4, bias = False) for _ in range(3)))
    for m in model:
        m.weight.quant_state = object()
    monkeypatch.setattr(
        qbe, "_bnb_weights", lambda m: [(k, p, None) for k, p in m.named_parameters()]
    )
    out = qbe._dense_bnb_state_dict(model, torch.float16)
    assert alive == [0, 0, 0]
    assert all(torch.equal(out[k], (p.data * 2).half()) for k, p in model.named_parameters())
