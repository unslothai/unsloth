# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import json

import pytest

loader = pytest.importorskip("unsloth.models.loader")
loader_utils = pytest.importorskip("unsloth.models.loader_utils")

_TINY_LLAMA = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "num_hidden_layers": 1,
    "vocab_size": 64,
}

_NVFP4 = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
_NON_FP8 = {
    "modelopt_nvfp4": _NVFP4,
    "modelopt_nested_nvfp4": {"quant_method": "modelopt", "quantization": {"quant_algo": "NVFP4"}},
    "modelopt_mixed": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"},
    "mxfp4": {"quant_method": "mxfp4"},
    "compressed_tensors_nvfp4": {
        "quant_method": "compressed-tensors",
        "format": "nvfp4-pack-quantized",
        "config_groups": {
            "group_0": {"weights": {"type": "float", "num_bits": 4, "group_size": 16}}
        },
    },
    "compressed_tensors_w4a16": {
        "quant_method": "compressed-tensors",
        "config_groups": {
            "group_0": {"weights": {"type": "int", "num_bits": 4, "group_size": 128}}
        },
    },
    "bnb_4bit": {"quant_method": "bitsandbytes", "load_in_4bit": True},
    "bnb_8bit": {"quant_method": "bitsandbytes", "load_in_8bit": True},
    "gptq": {"quant_method": "gptq", "bits": 4},
}
_FP8 = {
    "fp8_block": {"quant_method": "fp8", "weight_block_size": [128, 128]},
    "fbgemm_fp8": {"quant_method": "fbgemm_fp8"},
    "modelopt_fp8": {"quant_method": "modelopt", "quant_algo": "FP8"},
    "compressed_tensors_fp8": {
        "quant_method": "compressed-tensors",
        "config_groups": {"group_0": {"weights": {"type": "float", "num_bits": 8}}},
    },
    "torchao_float8": {
        "quant_method": "torchao",
        "quant_type": {"default": {"_type": "Float8DynamicActivationFloat8WeightConfig"}},
    },
}


class _Reached(Exception):
    pass


def _checkpoint(
    path,
    quant,
    on_text_config = False,
):
    config = dict(_TINY_LLAMA)
    if on_text_config:
        config = {
            "model_type": "llava",
            "text_config": dict(_TINY_LLAMA, quantization_config = quant),
            "vision_config": {"model_type": "clip_vision_model"},
        }
    else:
        config["quantization_config"] = quant
    (path / "config.json").write_text(json.dumps(config))
    return str(path)


def _isolate(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(loader, "get_model_name", lambda name, **_kwargs: name)

    def check(*_args, **_kwargs):
        raise _Reached()

    monkeypatch.setattr(loader, "_get_fp8_mode_and_check_settings", check)
    monkeypatch.setattr(loader, "_offline_quantize_to_fp8", check)


_WARNING = "load_in_fp8 was NOT applied"


def _load(capsys, entry, path, **kwargs):
    """Run the load past the gate (it fails later: no weights) and return what it printed."""
    try:
        getattr(loader, entry).from_pretrained(
            path, load_in_4bit = False, fast_inference = False, **kwargs
        )
    except _Reached:
        pytest.fail("the checkpoint was sent to the fp8 quantizer")
    except Exception:
        pass
    return capsys.readouterr().out


@pytest.mark.parametrize("entry", ["FastLanguageModel", "FastModel"])
@pytest.mark.parametrize("fmt", sorted(_NON_FP8))
def test_load_in_fp8_on_a_non_fp8_checkpoint_warns(monkeypatch, tmp_path, capsys, entry, fmt):
    _isolate(monkeypatch)
    out = _load(capsys, entry, _checkpoint(tmp_path, _NON_FP8[fmt]), load_in_fp8 = True)
    assert out.count(_WARNING) == 1, out
    assert "16-bit (bf16) checkpoint with load_in_fp8 = True" in out
    assert "loads in its own format" in out


@pytest.mark.parametrize("entry", ["FastLanguageModel", "FastModel"])
def test_nvfp4_on_text_config_warns(monkeypatch, tmp_path, capsys, entry):
    _isolate(monkeypatch)
    out = _load(
        capsys, entry, _checkpoint(tmp_path, _NVFP4, on_text_config = True), load_in_fp8 = "block"
    )
    assert out.count(_WARNING) == 1, out
    assert "modelopt (NVFP4)" in out


@pytest.mark.parametrize("entry", ["FastLanguageModel", "FastModel"])
def test_every_load_warns_again(monkeypatch, tmp_path, capsys, entry):
    _isolate(monkeypatch)
    path = _checkpoint(tmp_path, _NVFP4)
    for _ in range(2):
        out = _load(capsys, entry, path, load_in_fp8 = True)
        assert out.count(_WARNING) == 1, out


@pytest.mark.parametrize("entry", ["FastLanguageModel", "FastModel"])
@pytest.mark.parametrize("fmt", sorted(_FP8))
def test_load_in_fp8_on_an_fp8_checkpoint_loads_quietly(monkeypatch, tmp_path, capsys, entry, fmt):
    _isolate(monkeypatch)
    out = _load(capsys, entry, _checkpoint(tmp_path, _FP8[fmt]), load_in_fp8 = True)
    assert _WARNING not in out


@pytest.mark.parametrize("entry", ["FastLanguageModel", "FastModel"])
def test_without_load_in_fp8_a_non_fp8_checkpoint_is_untouched(
    monkeypatch, tmp_path, capsys, entry
):
    _isolate(monkeypatch)
    out = _load(capsys, entry, _checkpoint(tmp_path, _NVFP4))
    assert _WARNING not in out


@pytest.mark.parametrize("entry", ["FastLanguageModel", "FastModel"])
@pytest.mark.parametrize("algo, warnings", [("FP8", 0), ("NVFP4", 1)])
def test_format_declared_only_in_hf_quant_config(
    monkeypatch, tmp_path, capsys, entry, algo, warnings
):
    # nvidia/Llama-3.1-8B-Instruct-FP8 has no quantization_config in config.json; it was quantized a second time.
    _isolate(monkeypatch)
    (tmp_path / "config.json").write_text(json.dumps(_TINY_LLAMA))
    block = {"quant_algo": algo, "kv_cache_quant_algo": "FP8", "exclude_modules": ["lm_head"]}
    (tmp_path / "hf_quant_config.json").write_text(
        json.dumps({"producer": {"name": "modelopt", "version": "0.27.0"}, "quantization": block})
    )
    out = _load(capsys, entry, str(tmp_path), load_in_fp8 = True)
    assert out.count(_WARNING) == warnings, out


def test_fp8_classifier():
    for fmt, quant in _FP8.items():
        assert loader_utils._is_fp8_weight_quant_config(quant), fmt
    for fmt, quant in _NON_FP8.items():
        assert not loader_utils._is_fp8_weight_quant_config(quant), fmt
