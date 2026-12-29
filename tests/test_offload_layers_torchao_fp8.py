# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

loader = pytest.importorskip("unsloth.models.loader", exc_type = ImportError)
_utils = pytest.importorskip("unsloth.models._utils", exc_type = ImportError)


class _Reached(Exception):
    pass


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def fast_model(*args, **kwargs):
        seen.append(kwargs)
        return types.SimpleNamespace(), "tokenizer"

    def llama_path(*args, **kwargs):
        raise _Reached

    monkeypatch.setattr(loader.FastModel, "from_pretrained", staticmethod(fast_model))
    monkeypatch.setattr(loader, "_mark_requested_float32", lambda model, *args: model)
    monkeypatch.setattr(loader, "ALLOW_BITSANDBYTES", True)
    for name in ("FastLlamaModel", "FastMistralModel", "FastQwen3Model"):
        monkeypatch.setattr(getattr(loader, name), "from_pretrained", staticmethod(llama_path))
    monkeypatch.setattr(_utils, "_block_swap_wrapper_bytes", lambda p: p.nbytes)
    monkeypatch.setattr(_utils, "load_layers_to_host", lambda n, **kwargs: None)
    return seen


_TORCHAO = {
    "quant_method": "torchao",
    "quant_type": {"default": {"_type": "Float8DynamicActivationFloat8WeightConfig", "_data": {}}},
}
_INT4 = {
    "quant_method": "compressed-tensors",
    "format": "pack-quantized",
    "config_groups": {
        "group_0": {
            "targets": ["Linear"],
            "weights": {"num_bits": 4, "type": "int", "strategy": "group", "group_size": 32},
        }
    },
    "ignore": ["lm_head"],
}


def _checkpoint(
    folder,
    model_type,
    quantization = _TORCHAO,
):
    from transformers import AutoConfig

    config = AutoConfig.for_model(
        model_type,
        num_hidden_layers = 2,
        hidden_size = 64,
        num_attention_heads = 4,
        num_key_value_heads = 2,
    ).to_dict()
    config["quantization_config"] = quantization
    (folder / "config.json").write_text(json.dumps(config))
    return str(folder)


def _load(
    name,
    load_in_4bit = False,
    **kwargs,
):
    return loader.FastLanguageModel.from_pretrained(
        name, load_in_4bit = load_in_4bit, use_gradient_checkpointing = False, **kwargs
    )


@pytest.mark.parametrize("fp8", [True, "block"])
@pytest.mark.parametrize("layers", [3, "auto"])
def test_load_in_fp8_goes_to_fastmodel(calls, fp8, layers):
    model, tokenizer = _load("org/model", load_in_fp8 = fp8, offload_layers = layers)
    assert [(c["load_in_fp8"], c["offload_layers"]) for c in calls] == [(fp8, layers)]
    assert tokenizer == "tokenizer" and model._unsloth_llama_train_padding


@pytest.mark.parametrize("quantization", [_TORCHAO, _INT4], ids = ["torchao", "int4"])
@pytest.mark.parametrize("model_type", ["llama", "mistral", "qwen3"])
def test_quantized_checkpoint_goes_to_fastmodel_only_when_offloaded(
    calls, tmp_path, model_type, quantization
):
    four = quantization is _INT4
    if four:
        pytest.importorskip("compressed_tensors")
        from unsloth.models import compressed_tensors_bnb
        if not compressed_tensors_bnb._transformers_supports_weight_converters():
            pytest.skip("transformers 4 loads packed checkpoints as published")
    name = _checkpoint(tmp_path, model_type, quantization)
    model, _ = _load(name, four, offload_layers = 1)
    assert [c["offload_layers"] for c in calls] == [1] and model._unsloth_llama_train_padding
    with pytest.raises(_Reached):
        _load(name, four)
    assert len(calls) == 1


_FP8 = {
    "quant_method": "compressed-tensors",
    "format": "float-quantized",
    "config_groups": {
        "group_0": {
            "targets": ["Linear"],
            "weights": {"num_bits": 8, "type": "float", "strategy": "channel"},
        }
    },
}


@pytest.mark.parametrize("layers", [1, "auto"])
@pytest.mark.parametrize(
    "quantization, four",
    [(_FP8, True), (_FP8, False), (_INT4, False)],
    ids = ["fp8-4bit", "fp8", "int4-16bit"],
)
def test_other_compressed_tensors_loads_keep_the_old_route(
    calls, tmp_path, quantization, four, layers
):
    with pytest.raises(_Reached):
        _load(_checkpoint(tmp_path, "llama", quantization), four, offload_layers = layers)
    assert not calls


def test_an_older_unsloth_zoo_keeps_the_old_route(calls, monkeypatch, tmp_path):
    monkeypatch.setattr(_utils, "_block_swap_wrapper_bytes", None)
    with pytest.raises(_Reached):
        _load(_checkpoint(tmp_path, "qwen3"), offload_layers = 1)
    assert not calls


_OLD_ZOO = """
import sys, types
from unittest import mock
sys.path[:0] = [{tests!r}, {root!r}]
import conftest
import torch
from unsloth.models import _utils, loader, vision

card = types.SimpleNamespace(name = "GPU", total_memory = 2**34, major = 9, minor = 0)
for name, value in dict(
    is_available = True, device_count = 1, current_device = 0, get_device_properties = card,
    get_device_capability = (9, 0), mem_get_info = (2**34, 2**34),
).items():
    setattr(torch.cuda, name, mock.Mock(return_value = value))
vision.is_integrated_unified_memory_gpu = lambda: False
_utils._block_swap_wrapper_bytes = None
try:
    loader.FastLanguageModel.from_pretrained(
        {name!r}, load_in_4bit = False, use_gradient_checkpointing = False, offload_layers = 1,
        device_map = {{"": 0}},
    )
except ValueError as error:
    print("REFUSED", error)
"""


# In its own process: these loads patch the model classes for good.
@pytest.mark.parametrize("model_type", ["qwen3", "gemma3_text"])
def test_an_older_unsloth_zoo_stops_and_names_the_upgrade(tmp_path, model_type):
    tests = Path(__file__).resolve().parent
    code = _OLD_ZOO.format(
        tests = str(tests), root = str(tests.parent), name = _checkpoint(tmp_path, model_type)
    )
    run = subprocess.run(
        [sys.executable, "-c", code],
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 300,
    )
    refused = [line for line in run.stdout.splitlines() if line.startswith("REFUSED")]
    assert refused and "pip install --upgrade unsloth_zoo" in refused[0], run.stderr[-3000:]


@pytest.mark.parametrize(
    "free, device_map, expected",
    [
        ([300], "auto", None),
        ([150], "auto", 0),
        ([150, 150], "auto", None),
        ([20, 90], "auto", 1),
        ([90, 20], "auto", 0),
        ([300, 90], {"": 1}, 1),
        ([90, 300], {"": 1}, None),
    ],
)
def test_conversion_goes_through_host_ram_only_when_the_cards_are_too_small(
    monkeypatch, free, device_map, expected
):
    torch = pytest.importorskip("torch")
    loader_utils = pytest.importorskip("unsloth.models.loader_utils", exc_type = ImportError)
    monkeypatch.setattr(loader_utils, "DEVICE_TYPE_TORCH", "cuda")
    monkeypatch.setattr(
        loader_utils, "_fp8_meta_model", lambda *a, **k: torch.nn.Linear(10, 10, bias = False)
    )
    monkeypatch.setattr(_utils, "block_swap_takes_torchao", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(free))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda card: (free[card], 1000))
    assert loader_utils._fp8_convert_in_host_ram(device_map, None, None, "m", False) == expected
    monkeypatch.setattr(_utils, "block_swap_takes_torchao", lambda: False)
    assert loader_utils._fp8_convert_in_host_ram(device_map, None, None, "m", False) is None
