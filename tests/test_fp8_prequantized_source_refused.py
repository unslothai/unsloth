# SPDX-License-Identifier: AGPL-3.0-only
"""`load_in_fp8 = True` on a checkpoint that is already quantized to a non-FP8 format (NVFP4, MXFP4, int4
compressed-tensors, bitsandbytes) used to load it in its own format, or with NVFP4 / MXFP4 experts dequantized to
16 bit, with no FP8 anywhere and no message. It now refuses and says what to load instead. An FP8 checkpoint still
loads as it is. Only a tiny config is written; nothing is downloaded or loaded."""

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


@pytest.mark.parametrize("entry", ["FastLanguageModel", "FastModel"])
@pytest.mark.parametrize("fmt", sorted(_NON_FP8))
def test_load_in_fp8_on_a_non_fp8_checkpoint_refuses(monkeypatch, tmp_path, entry, fmt):
    _isolate(monkeypatch)
    with pytest.raises(ValueError, match = "load_in_fp8 cannot apply") as info:
        getattr(loader, entry).from_pretrained(
            _checkpoint(tmp_path, _NON_FP8[fmt]),
            load_in_4bit = False,
            load_in_fp8 = True,
            fast_inference = False,
        )
    assert "16-bit (bf16) checkpoint" in str(info.value)


@pytest.mark.parametrize("entry", ["FastLanguageModel", "FastModel"])
def test_nvfp4_on_text_config_refuses(monkeypatch, tmp_path, entry):
    _isolate(monkeypatch)
    with pytest.raises(ValueError, match = r"modelopt \(NVFP4\)"):
        getattr(loader, entry).from_pretrained(
            _checkpoint(tmp_path, _NVFP4, on_text_config = True),
            load_in_4bit = False,
            load_in_fp8 = "block",
            fast_inference = False,
        )


@pytest.mark.parametrize("entry", ["FastLanguageModel", "FastModel"])
@pytest.mark.parametrize("fmt", sorted(_FP8))
def test_load_in_fp8_on_an_fp8_checkpoint_loads_as_is(monkeypatch, tmp_path, entry, fmt):
    _isolate(monkeypatch)
    try:
        getattr(loader, entry).from_pretrained(
            _checkpoint(tmp_path, _FP8[fmt]),
            load_in_4bit = False,
            load_in_fp8 = True,
            fast_inference = False,
        )
    except _Reached:
        pytest.fail("an FP8 checkpoint was sent to the fp8 quantizer")
    except ValueError as error:
        assert "load_in_fp8 cannot apply" not in str(error)
    except Exception:
        pass  # No weights here: the load fails later, past the gate.


@pytest.mark.parametrize("entry", ["FastLanguageModel", "FastModel"])
def test_without_load_in_fp8_a_non_fp8_checkpoint_is_untouched(monkeypatch, tmp_path, entry):
    _isolate(monkeypatch)
    try:
        getattr(loader, entry).from_pretrained(
            _checkpoint(tmp_path, _NVFP4), load_in_4bit = False, fast_inference = False
        )
    except ValueError as error:
        assert "load_in_fp8 cannot apply" not in str(error)
    except Exception:
        pass


def test_fp8_classifier():
    for fmt, quant in _FP8.items():
        assert loader_utils._is_fp8_weight_quant_config(quant), fmt
    for fmt, quant in _NON_FP8.items():
        assert not loader_utils._is_fp8_weight_quant_config(quant), fmt
