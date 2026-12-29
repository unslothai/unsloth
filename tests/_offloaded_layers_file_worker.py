# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Loads folders that hold two saves of a model with offload_layers and looks at the weights of the offloaded layer."""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
import test_trl_fake_train_cpu as _harness  # noqa: E402
from test_trl_fake_train_cpu import _cpu_only_torch, _require_stack  # noqa: E402, F401
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

# conftest undoes the harness's spoof after the first file that loads it.
_spoof.apply()
# FastLanguageModel builds its rotary tables on the current device, given as a number.
_is_cuda_device = _harness._is_cuda_dev
_harness._is_cuda_dev = lambda device: type(device) is int or _is_cuda_device(device)

TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"
SHARDS, SINGLE = "200KB", "1GB"


class _Offloaded(Exception):
    """Ends the load: the layer itself needs a GPU."""


@pytest.mark.parametrize(
    "saves, names",
    [
        ([SHARDS, SINGLE], None),  # the index of the first save is left, its shards are gone
        ([SINGLE, SHARDS], None),
        ([SINGLE, SHARDS], "model.safetensors.index.json"),
        ([SINGLE, SHARDS], "chat.safetensors"),
        ([SINGLE], None),
        ([SHARDS], None),
    ],
)
def test_the_offloaded_layer_comes_from_the_file_of_the_others(tmp_path, monkeypatch, saves, names):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from unsloth import FastLanguageModel
    from unsloth.models import _utils

    folder = tmp_path / "model"
    model = AutoModelForCausalLM.from_pretrained(TINY, dtype = torch.bfloat16)
    for size in saves:
        model.save_pretrained(folder, max_shard_size = size)
        with torch.no_grad():
            for p in model.parameters():
                p.mul_(0.5)
    AutoTokenizer.from_pretrained(TINY).save_pretrained(folder)
    if names is not None:
        config = json.loads((folder / "config.json").read_text())
        (folder / "config.json").write_text(json.dumps({**config, "transformers_weights": names}))
    if names == "chat.safetensors":
        model.save_pretrained(tmp_path / "chat", max_shard_size = SINGLE)
        (tmp_path / "chat" / "model.safetensors").rename(folder / names)
    want = AutoModelForCausalLM.from_pretrained(str(folder), dtype = torch.bfloat16).state_dict()

    seen = {}

    def build(make, first, count, tensors, **kwargs):
        assert (first, count) == (1, 1)
        for name in want:
            if name.startswith("model.layers.1."):
                seen[name] = tensors[name]()
        raise _Offloaded

    monkeypatch.setattr(_utils, "build_host_layers", build)
    with pytest.raises(_Offloaded):
        FastLanguageModel.from_pretrained(
            str(folder),
            load_in_4bit = False,
            dtype = torch.bfloat16,
            max_seq_length = 128,
            device_map = {"": "cpu"},
            offload_layers = 1,
        )
    assert seen and [n for n in seen if not torch.equal(seen[n], want[n])] == []
