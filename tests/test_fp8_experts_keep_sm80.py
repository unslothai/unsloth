# SPDX-License-Identifier: AGPL-3.0-only
"""Block-FP8 MoE checkpoints keep their experts FP8 on sm80 / sm86 instead of a whole-model 16-bit dequantize."""

import importlib
import json
import os

import pytest
import torch

transformers = pytest.importorskip("transformers")
fp8_quantizer = pytest.importorskip("transformers.quantizers.quantizer_finegrained_fp8")
from transformers.utils.quantization_config import FineGrainedFP8Config  # noqa: E402

if "dequantize" not in FineGrainedFP8Config.__init__.__code__.co_varnames:
    pytest.skip(
        reason = "transformers 4.x refuses FP8 below sm89: no dequantize flip to undo",
        allow_module_level = True,
    )

pytest.importorskip("unsloth_zoo.temporary_patches.moe_fp8_grouped")
keep = importlib.import_module("unsloth.models._fp8_experts_sm80")

EXPERTS_ONLY = {
    "model.layers.0.mlp.experts.0.gate_proj.weight": "a",
    "model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv": "a",
    "model.layers.0.mlp.experts.0.down_proj.weight": "a",
    "model.layers.0.mlp.experts.0.down_proj.weight_scale_inv": "a",
    "model.layers.0.self_attn.q_proj.weight": "a",
    "model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight": "a",
    "model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight_scale": "a",
}
DENSE_FP8 = dict(EXPERTS_ONLY)
DENSE_FP8["model.layers.0.self_attn.q_proj.weight_scale_inv"] = "a"


class _Config:
    def __init__(self, **quant):
        base = {
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
            "activation_scheme": "dynamic",
            "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
        }
        base.update(quant)
        self.quantization_config = base


@pytest.fixture
def gpu(monkeypatch):
    def set_capability(capability):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
        monkeypatch.setattr(torch.version, "hip", None, raising = False)

    for name in ("UNSLOTH_MOE_FP8_FUSED", "UNSLOTH_MOE_FP8_FUSED_SM80"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_FP8_EXPERTS_KEEP_SM80", "1")
    return set_capability


def _decide(
    config,
    weight_map = EXPERTS_ONLY,
    **kw,
):
    kw.setdefault("dtype", torch.bfloat16)
    return keep.fp8_experts_stay_fp8_below_sm89(config, weight_map, **kw)


@pytest.mark.parametrize("capability", [(8, 0), (8, 6), (8, 7)])
def test_experts_only_checkpoint_kept_on_sm80(gpu, capability):
    gpu(capability)
    assert _decide(_Config()) is True


@pytest.mark.parametrize("capability", [(7, 5), (8, 9), (9, 0), (12, 0)])
def test_other_capabilities_unchanged(gpu, capability):
    gpu(capability)
    assert _decide(_Config()) is False


def test_off_by_default(gpu, monkeypatch):
    gpu((8, 0))
    monkeypatch.delenv("UNSLOTH_FP8_EXPERTS_KEEP_SM80")
    assert _decide(_Config()) is False


def test_index_read_only_after_cheap_checks(gpu, monkeypatch):
    calls = []

    def weight_map():
        calls.append(1)
        return EXPERTS_ONLY

    gpu((9, 0))
    assert _decide(_Config(), weight_map) is False
    gpu((8, 0))
    monkeypatch.delenv("UNSLOTH_FP8_EXPERTS_KEEP_SM80")
    assert _decide(_Config(), weight_map) is False
    assert calls == []
    monkeypatch.setenv("UNSLOTH_FP8_EXPERTS_KEEP_SM80", "1")
    assert _decide(_Config(), weight_map) is True
    assert calls == [1]

    def unreadable():
        raise OSError("offline")

    assert _decide(_Config(), unreadable) is False


def test_refusals(gpu, monkeypatch):
    gpu((8, 0))
    assert _decide(_Config(), DENSE_FP8) is False  # dense FP8Linear needs FP8 hardware
    assert _decide(_Config(), {"a.weight": "x"}) is False  # nothing FP8
    assert _decide(_Config(), None) is False  # unreadable index
    assert _decide(_Config(weight_block_size = None)) is False
    assert _decide(_Config(dequantize = True)) is False
    assert _decide(_Config(), dtype = torch.float16) is False
    for flag in (
        "load_in_4bit",
        "load_in_8bit",
        "load_in_16bit",
        "full_finetuning",
        "fast_inference",
        "dequantize",
    ):
        assert _decide(_Config(), **{flag: True}) is False
    assert _decide(_Config(), quantization_config = object()) is False
    monkeypatch.setenv("UNSLOTH_FP8_EXPERTS_KEEP_SM80", "0")
    assert _decide(_Config()) is False
    monkeypatch.setenv("UNSLOTH_FP8_EXPERTS_KEEP_SM80", "1")
    monkeypatch.setenv("UNSLOTH_MOE_FP8_FUSED_SM80", "0")
    assert _decide(_Config()) is False
    monkeypatch.delenv("UNSLOTH_MOE_FP8_FUSED_SM80")
    monkeypatch.setattr(torch.version, "hip", "7.0", raising = False)
    assert _decide(_Config()) is False


def _quantizer():
    config = FineGrainedFP8Config(weight_block_size = (128, 128))
    quantizer = fp8_quantizer.FineGrainedFP8HfQuantizer(config, pre_quantized = True)
    return quantizer, config


def test_quantizer_keeps_fp8_under_context(gpu):
    gpu((8, 0))
    quantizer, config = _quantizer()
    with keep.keep_fp8_experts_below_sm89(True):
        quantizer.validate_environment(device_map = {"": 0})
    assert config.dequantize is False


def test_quantizer_unchanged_outside_context(gpu):
    gpu((8, 0))
    keep.patch_fp8_quantizer_keep_experts()
    quantizer, config = _quantizer()
    quantizer.validate_environment(device_map = {"": 0})
    assert config.dequantize is True
    quantizer, config = _quantizer()
    with keep.keep_fp8_experts_below_sm89(False):
        quantizer.validate_environment(device_map = {"": 0})
    assert config.dequantize is True


def test_quantizer_t4_still_dequantizes(gpu):
    gpu((7, 5))
    quantizer, config = _quantizer()
    with keep.keep_fp8_experts_below_sm89(True):
        quantizer.validate_environment(device_map = {"": 0})
    assert config.dequantize is True


def test_vision_loader_wires_the_context():
    import inspect
    from unsloth.models import vision

    source = inspect.getsource(vision.FastBaseModel.from_pretrained)
    assert "keep_fp8_experts_below_sm89(_keep_fp8_experts)" in source
    assert "fp8_experts_stay_fp8_below_sm89(" in source
    # The checkpoint's own FP8 config is rebuilt into kwargs before the decision: only the caller's may refuse.
    assert "quantization_config = user_quantization_config," in source


def test_real_qwen4_fp8_index_is_experts_only(gpu):
    # Index of the Qwen4-35B-A3B-FP8 layout: experts + MTP experts block-FP8, n-gram table per-tensor FP8.
    path = os.environ.get("UNSLOTH_TEST_QWEN4_FP8_INDEX")
    if not path or not os.path.exists(path):
        pytest.skip(
            reason = "real-checkpoint index check: set UNSLOTH_TEST_QWEN4_FP8_INDEX to a Qwen4 FP8 model.safetensors.index.json"
        )
    gpu((8, 0))
    weight_map = json.load(open(path))["weight_map"]
    config = _Config(
        **json.load(open(os.path.join(os.path.dirname(path), "config.json")))["quantization_config"]
    )
    assert _decide(config, weight_map) is True
