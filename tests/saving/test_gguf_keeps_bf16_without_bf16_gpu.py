# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A bf16 model's GGUF stays bf16 on hosts without a bf16 GPU (CPU-only, XPU, NPU, pre-Ampere).

llama.cpp's converter and llama-quantize run on the CPU, so the GPU's bf16 support has no bearing on a
bf16 GGUF. The export used to lower a bf16 conversion to f16 there, which writes |w| > 65504 as inf and
flushes weights under 6e-8 to zero. UNSLOTH_GGUF_BF16_HARDWARE_FALLBACK=1 restores that drop."""

from __future__ import annotations

import contextlib

import pytest

save_mod = pytest.importorskip("unsloth.save", reason = "needs torch + unsloth_zoo")


def _export(
    tmp_path,
    monkeypatch,
    methods,
    model_dtype = "bfloat16",
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model").mkdir()
    converted, quantized = [], []

    def _convert(**kwargs):
        converted.append(kwargs["quantization_type"])
        name = f"{kwargs['model_name']}.{kwargs['quantization_type'].upper()}.gguf"
        with open(name, "wb") as handle:
            handle.write(b"GGUF")
        return [name], False

    def _quantize(input_gguf, output_gguf, quant_type, **kw):
        quantized.append((input_gguf.rsplit(".", 2)[-2], quant_type))
        with open(output_gguf, "wb") as handle:
            handle.write(b"GGUF")
        return output_gguf

    monkeypatch.setattr(save_mod, "check_llama_cpp", lambda: ("llama-quantize", "convert.py"))
    monkeypatch.setattr(
        save_mod,
        "_download_convert_hf_to_gguf",
        lambda: ("convert.py", {"LlamaForCausalLM"}, set()),
    )
    monkeypatch.setattr(save_mod, "use_local_gguf", contextlib.nullcontext)
    monkeypatch.setattr(save_mod, "convert_to_gguf", _convert)
    monkeypatch.setattr(save_mod, "quantize_gguf", _quantize)
    save_mod.save_to_gguf(
        model_name = "MyModel",
        model_type = "llama",
        model_dtype = model_dtype,
        model_directory = str(tmp_path / "model"),
        quantization_method = methods,
        gguf_directory = str(tmp_path / "model_gguf"),
    )
    return converted, quantized


@pytest.fixture
def no_bf16_gpu(monkeypatch):
    monkeypatch.delenv("UNSLOTH_GGUF_BF16_HARDWARE_FALLBACK", raising = False)
    monkeypatch.setattr(save_mod.torch.cuda, "is_bf16_supported", lambda *a, **k: False)


def test_a_bf16_request_converts_straight_to_bf16(tmp_path, monkeypatch, no_bf16_gpu):
    converted, quantized = _export(tmp_path, monkeypatch, ["bf16"])
    assert converted == ["bf16"]
    assert quantized == []


def test_not_quantized_keeps_the_model_dtype(tmp_path, monkeypatch, no_bf16_gpu):
    converted, quantized = _export(tmp_path, monkeypatch, ["not_quantized"])
    assert converted == ["bf16"]
    assert quantized == []


@pytest.mark.parametrize("methods", [["q4_k_m"], ["q4_k_m", "q5_k_m"]])
def test_a_quantized_export_quantizes_from_a_bf16_intermediate(
    tmp_path, monkeypatch, no_bf16_gpu, methods
):
    converted, quantized = _export(tmp_path, monkeypatch, methods)
    assert converted == ["bf16"]
    assert quantized == [("BF16", m) for m in methods]


def test_an_fp16_model_is_unchanged(tmp_path, monkeypatch, no_bf16_gpu):
    converted, quantized = _export(tmp_path, monkeypatch, ["q4_k_m"], model_dtype = "float16")
    assert converted == ["f16"]
    assert quantized == [("F16", "q4_k_m")]


def test_the_fallback_switch_restores_the_f16_drop(tmp_path, monkeypatch, no_bf16_gpu):
    monkeypatch.setenv("UNSLOTH_GGUF_BF16_HARDWARE_FALLBACK", "1")
    converted, quantized = _export(tmp_path, monkeypatch, ["bf16"])
    assert converted == ["f16"]
    assert quantized == [("F16", "bf16")]


def test_the_fallback_switch_is_a_no_op_with_bf16_hardware(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_GGUF_BF16_HARDWARE_FALLBACK", "1")
    monkeypatch.setattr(save_mod.torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    converted, quantized = _export(tmp_path, monkeypatch, ["q4_k_m"])
    assert converted == ["bf16"]
    assert quantized == [("BF16", "q4_k_m")]


def test_the_preflight_names_the_dtype_the_export_writes(monkeypatch, no_bf16_gpu):
    import torch

    class _Config:
        torch_dtype = dtype = torch.bfloat16

    class _Model:
        config = _Config()

    assert save_mod._gguf_source_dtype(_Model()) == "bf16"
    monkeypatch.setenv("UNSLOTH_GGUF_BF16_HARDWARE_FALLBACK", "1")
    assert save_mod._gguf_source_dtype(_Model()) == "f16"
