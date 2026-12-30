# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

"""Saving asks the device in use about bf16: torch.cuda answers False on Intel XPU and Ascend NPU."""

import os

import pytest

save_mod = pytest.importorskip("unsloth.save", reason = "needs torch + unsloth_zoo")

import torch
import transformers
from safetensors.torch import load_file

from unsloth.models import _utils

_OWN_PROBE = ("xpu", "npu")


@pytest.fixture(params = [True, False], ids = ["bf16", "no-bf16"])
def supported(request):
    return request.param


@pytest.fixture(params = ["xpu", "npu", "cuda", "hip", "mlx", "cpu"])
def device(request, monkeypatch, supported):
    """The probe that does not belong to the device gives the opposite answer."""
    own = request.param in _OWN_PROBE
    device_answer, cuda_answer = (supported, not supported) if own else (not supported, supported)
    monkeypatch.setattr(save_mod, "DEVICE_TYPE", request.param, raising = False)
    monkeypatch.setattr(_utils, "DEVICE_TYPE", request.param)
    monkeypatch.setattr(_utils, "SUPPORTS_BFLOAT16", device_answer)
    monkeypatch.setattr(_utils, "_BF16_BY_DEVICE", None)
    monkeypatch.setattr(_utils, "zoo_shares_xpu_bf16", lambda: True)
    monkeypatch.setattr(_utils, "xpu_supports_native_bf16", lambda: device_answer)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: cuda_answer)
    return request.param


def test_a_float32_model_merges_to_the_16bit_dtype_of_the_device(tmp_path, device, supported):
    config = transformers.LlamaConfig(
        vocab_size = 32,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    model = transformers.LlamaForCausalLM(config).float()
    save_mod.unsloth_generic_save(
        model, None, save_directory = str(tmp_path), save_method = "merged_16bit"
    )
    tensors = load_file(os.path.join(tmp_path, "model.safetensors"))
    expected = torch.bfloat16 if supported else torch.float16
    assert {t.dtype for t in tensors.values() if t.is_floating_point()} == {expected}


def test_the_gguf_hardware_fallback_follows_the_device(monkeypatch, device, supported):
    monkeypatch.delenv("UNSLOTH_GGUF_BF16_HARDWARE_FALLBACK", raising = False)
    assert save_mod._gguf_drops_bf16() is False
    monkeypatch.setenv("UNSLOTH_GGUF_BF16_HARDWARE_FALLBACK", "1")
    assert save_mod._gguf_drops_bf16() is not supported
