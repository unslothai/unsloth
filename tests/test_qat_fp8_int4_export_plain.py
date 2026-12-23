# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""fp8-int4 export (CPU): transformers 5 writes safetensors only, and torchao cannot write its preshuffled int4
weights there, so save_pretrained_torchao raised `Unsupported tensor type` after an fp8-int4 QAT run. The export now
writes torchao's plain int4 format, with exactly the weights the fake quantizer trained on."""

import importlib.util
import json

import pytest
import torch

pytest.importorskip("torchao.quantization.qat")
quant_api = pytest.importorskip("torchao.quantization.quant_api")
if not hasattr(quant_api, "Float8DynamicActivationInt4WeightConfig"):
    pytest.skip("torchao without fp8-int4", allow_module_level = True)

import transformers
import unsloth  # noqa: F401
from torchao.quantization import Float8DynamicActivationInt4WeightConfig, Int4Tensor
from unsloth.models._utils import _prepare_model_for_qat

packs_with_mslk = pytest.mark.skipif(
    int(transformers.__version__.split(".")[0]) < 5
    and importlib.util.find_spec("mslk") is not None,
    reason = "transformers 4 pickles MSLK's packed weights as before",
)
NAME = "model.layers.0.self_attn.q_proj.weight"


@pytest.fixture(autouse = True)
def packing_without_mslk(monkeypatch):
    """MSLK needs CUDA. Its packed layout does not matter here: what fails is writing the packed class."""
    from torchao.quantization.quantize_.workflows.int4 import int4_preshuffled_tensor as preshuffled

    def quantize(w, group_size, dtype):
        rows, columns = w.shape
        scale = torch.ones(columns // group_size // 8 or 1, 8, rows, dtype = torch.float8_e4m3fn)
        return torch.zeros(rows, columns // 2, dtype = torch.int8), (scale, torch.ones(rows))

    monkeypatch.setattr(preshuffled, "quantize_int4_preshuffle", quantize)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)


def _model(dtype = torch.bfloat16):
    torch.manual_seed(0)
    config = transformers.Qwen3Config(
        vocab_size = 256, hidden_size = 128, intermediate_size = 256, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 32, tie_word_embeddings = False,
    )  # fmt: skip
    return transformers.Qwen3ForCausalLM(config).to(dtype).eval()


def _tokenizer():
    from tokenizers import Tokenizer, models
    vocab = {f"t{i}": i for i in range(256)}
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(models.WordLevel(vocab, unk_token = "t0")), unk_token = "t0"
    )


def _dense(weight):
    """The values an Int4Tensor stands for."""
    low, high = weight.qdata & 0xF, (weight.qdata >> 4) & 0xF
    codes = torch.stack((low, high), -1).flatten(-2).to(torch.int8)
    codes = torch.where(codes > 7, codes - 16, codes)
    groups = codes.view(*codes.shape[:-1], weight.scale.shape[-2], -1)
    assert not weight.zero_point.any()
    return (groups * weight.scale.transpose(-2, -1)[..., None]).view(weight.shape)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_exported_weight_is_the_trained_weight(dtype):
    from unsloth.models._fp8_int4_export import fp8_int4_plain_tensor

    model = _prepare_model_for_qat(_model(dtype), "fp8-int4")
    linear = model.model.layers[0].self_attn.q_proj
    with torch.no_grad():
        linear.weight[3] = 0
        linear.weight[5, 7] = 9.0
        trained = linear.weight_fake_quantizer(linear.weight)
        packed = fp8_int4_plain_tensor(linear.weight)
        stacked = fp8_int4_plain_tensor(torch.stack((linear.weight, linear.weight * 2)))
    assert packed.activation_dtype == torch.float8_e4m3fn
    assert torch.equal(_dense(packed).to(dtype), trained)
    assert torch.equal(_dense(stacked)[0].to(dtype), trained)


def _check_saved(folder, trained):
    config = json.loads((folder / "config.json").read_text())["quantization_config"]
    assert "Float8DynamicActivationInt4WeightConfig" in json.dumps(config)
    reloaded = transformers.AutoModelForCausalLM.from_pretrained(folder)
    quantized = {n: p for n, p in reloaded.named_parameters() if isinstance(p, Int4Tensor)}
    assert quantized.keys() == trained.keys() and NAME in quantized
    for name, weight in quantized.items():
        assert torch.equal(_dense(weight).to(trained[name].dtype), trained[name]), name


def _trained_weights(model):
    model = _prepare_model_for_qat(model, "fp8-int4")
    with torch.no_grad():
        return model, {
            f"{n}.weight": m.weight_fake_quantizer(m.weight)
            for n, m in model.named_modules()
            if hasattr(m, "weight_fake_quantizer")
        }


@packs_with_mslk
def test_full_finetune_export_saves_and_reloads(tmp_path):
    from unsloth.save import _unsloth_save_torchao_with_attached_config

    model, trained = _trained_weights(_model())
    _unsloth_save_torchao_with_attached_config(model, str(tmp_path / "out"), _tokenizer())
    _check_saved(tmp_path / "out", trained)


@packs_with_mslk
@pytest.mark.parametrize("wrap", ["plain", "per_module", "hf"])
def test_given_config_saves_and_reloads(tmp_path, wrap):
    """The path a merged LoRA QAT export takes, and quantization without QAT."""
    from torchao.quantization import ModuleFqnToConfig
    from unsloth.save import _unsloth_save_torchao_with_given_config

    model = _model()
    config = Float8DynamicActivationInt4WeightConfig()
    if wrap == "per_module":
        names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
        config = ModuleFqnToConfig({n: config for n in names if n != "lm_head"})
    elif wrap == "hf":
        config = transformers.TorchAoConfig(quant_type = config)
    _unsloth_save_torchao_with_given_config(model, str(tmp_path / "out"), _tokenizer(), config)
    _, trained = _trained_weights(_model())
    trained.pop("lm_head.weight")
    _check_saved(tmp_path / "out-torchao", trained)


def test_other_configs_are_untouched():
    from torchao.quantization import Int4WeightOnlyConfig
    from unsloth.models._fp8_int4_export import savable_torchao_config
    for config in (
        Int4WeightOnlyConfig(group_size = 128),
        Float8DynamicActivationInt4WeightConfig(int4_packing_format = "plain"),
    ):
        assert savable_torchao_config(config) is config
