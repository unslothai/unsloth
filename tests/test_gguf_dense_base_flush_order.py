# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""write_gguf_dense_base holds one shard in host RAM: a decoded weight (still on the GPU) that will not fit flushes the
filled shard before it is copied to the host, so the host never holds a full shard plus the next weight."""

import json

import safetensors.torch
import torch
import transformers
from safetensors.torch import load_file

from unsloth.models import gguf_packed as gp


class _Decoded(torch.Tensor):
    # Stands in for a weight decoded on the GPU: logs when it is copied to the host.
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

    def items(model, dtype):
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
    # 512 bytes per weight, room for two per shard.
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
