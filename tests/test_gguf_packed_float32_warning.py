# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""float32 requested + packed (quantized) GGUF experts: one warning naming the 16-bit expert compute."""

import importlib
import warnings

import pytest
import torch
from torch import nn

gp = pytest.importorskip("unsloth.models.gguf_packed")
pytest.importorskip("transformers.integrations.gguf.utils")

Q8_0 = 8


class _Config:
    tie_word_embeddings = False
    architectures = ["Tiny"]

    def get_text_config(self):
        return self


class _Experts(nn.Module):
    def __init__(self):
        super().__init__()
        cols, rows, experts = 32, 4, 2
        nbytes = gp._ref.row_bytes(Q8_0, cols)
        self.gate_up_proj = nn.Parameter(
            torch.zeros((experts, rows, nbytes), dtype = torch.uint8), requires_grad = False
        )
        self._unsloth_gguf_expert_types = {"gate_up_proj": (Q8_0, cols, False)}


class _Tiny(nn.Module):
    def __init__(self, moe):
        super().__init__()
        self.config = _Config()
        self.experts = _Experts() if moe else nn.Linear(4, 4)

    def get_output_embeddings(self):
        return None


def _convert(dtype, moe = True):
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        census = gp.convert_gguf_packed_model(_Tiny(moe), dtype)
    hits = [w for w in caught if "MoE expert stacks are quantized" in str(w.message)]
    return census, hits


@pytest.fixture(autouse = True)
def _fresh():
    if gp.gguf_expert_param_class() is None:
        pytest.skip(reason = "this unsloth_zoo cannot keep GGUF experts packed")
    flag = getattr(gp, "_FLOAT32_EXPERTS_WARNED", [False])
    flag[0] = False
    yield
    flag[0] = False


def test_float32_with_packed_experts_warns_once():
    census, hits = _convert(torch.float32)
    assert census["packed_experts"] == 1
    assert len(hits) == 1
    message = str(hits[0].message)
    assert "float32" in message and "bfloat16" in message
    _, again = _convert(torch.float32)
    assert again == []


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_16bit_with_packed_experts_is_quiet(dtype):
    census, hits = _convert(dtype)
    assert census["packed_experts"] == 1 and hits == []


def test_float32_without_packed_experts_is_quiet():
    census, hits = _convert(torch.float32, moe = False)
    assert census["packed_experts"] == 0 and hits == []


def _fake_zoo_cpu(monkeypatch, native_bf16):
    """The CPU route on a host with or without native bf16, as unsloth-zoo with `_cpu_float32_experts` sees it."""
    moe_utils = pytest.importorskip("unsloth_zoo.temporary_patches.moe_utils")
    if not hasattr(moe_utils, "_cpu_float32_experts"):
        pytest.skip(reason = "this unsloth_zoo computes CPU experts in bfloat16 everywhere")
    runtime = pytest.importorskip("unsloth_zoo.cpu.runtime")
    monkeypatch.setattr(importlib.import_module("unsloth.device_type"), "DEVICE_TYPE", "cpu")
    monkeypatch.setattr(runtime, "cpu_bf16_supported", lambda: native_bf16)
    monkeypatch.setattr(moe_utils, "_CPU_BF16_NATIVE", [None])


def test_float32_on_cpu_without_native_bf16_is_quiet(monkeypatch):
    # unsloth-zoo computes quantized experts in float32 there, so the 16-bit warning would be wrong.
    _fake_zoo_cpu(monkeypatch, native_bf16 = False)
    census, hits = _convert(torch.float32)
    assert census["packed_experts"] == 1 and hits == []


def test_float32_on_cpu_with_native_bf16_still_warns(monkeypatch):
    _fake_zoo_cpu(monkeypatch, native_bf16 = True)
    census, hits = _convert(torch.float32)
    assert census["packed_experts"] == 1 and len(hits) == 1


def test_float32_on_gpu_route_warns_even_without_native_cpu_bf16(monkeypatch):
    moe_utils = pytest.importorskip("unsloth_zoo.temporary_patches.moe_utils")
    runtime = pytest.importorskip("unsloth_zoo.cpu.runtime")
    monkeypatch.setattr(importlib.import_module("unsloth.device_type"), "DEVICE_TYPE", "cuda")
    monkeypatch.setattr(runtime, "cpu_bf16_supported", lambda: False)
    monkeypatch.setattr(moe_utils, "_CPU_BF16_NATIVE", [None], raising = False)
    census, hits = _convert(torch.float32)
    assert census["packed_experts"] == 1 and len(hits) == 1
