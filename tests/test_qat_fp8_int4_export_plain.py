# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import inspect
import json
import shutil
import sys
import warnings

import pytest
import torch

pytest.importorskip("torchao.quantization.qat")
quant_api = pytest.importorskip("torchao.quantization.quant_api")
if not hasattr(quant_api, "Float8DynamicActivationInt4WeightConfig"):
    pytest.skip(reason = "this torchao has no fp8-int4 config", allow_module_level = True)

import transformers
import unsloth  # noqa: F401
from torchao.quantization import Float8DynamicActivationInt4WeightConfig, Int4Tensor
from unsloth.models._utils import _prepare_model_for_qat

packs_with_mslk = pytest.mark.skipif(
    int(transformers.__version__.split(".")[0]) < 5
    and importlib.util.find_spec("mslk") is not None,
    reason = "transformers 4 pickles MSLK's packed weights as before",
)
needs_plain_fp8_int4 = pytest.mark.skipif(
    "activation_dtype" not in inspect.signature(Int4Tensor.__new__).parameters,
    reason = "torchao < 0.17 has no plain fp8-int4 weights; test_old_torchao_* covers it",
)
NAME = "model.layers.0.self_attn.q_proj.weight"


@pytest.fixture(autouse = True)
def packing_without_mslk(monkeypatch):
    from torchao.quantization.quantize_.workflows.int4 import int4_preshuffled_tensor as preshuffled

    def quantize(w, group_size, dtype):
        rows, columns = w.shape
        scale = torch.ones(columns // group_size // 8 or 1, 8, rows, dtype = torch.float8_e4m3fn)
        return torch.zeros(rows, columns // 2, dtype = torch.int8), (scale, torch.ones(rows))

    packed = preshuffled.Int4PreshuffledTensor
    from_hp = packed.from_hp

    def from_hp_on_cpu(*args, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "cuda", lambda self: self)
            return from_hp(*args, **kwargs)

    monkeypatch.setattr(preshuffled, "quantize_int4_preshuffle", quantize)
    monkeypatch.setattr(packed, "from_hp", from_hp_on_cpu)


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
    low, high = weight.qdata & 0xF, (weight.qdata >> 4) & 0xF
    codes = torch.stack((low, high), -1).flatten(-2).to(torch.int8)
    codes = torch.where(codes > 7, codes - 16, codes)
    groups = codes.view(*codes.shape[:-1], weight.scale.shape[-2], -1)
    assert not weight.zero_point.any()
    return (groups * weight.scale.transpose(-2, -1)[..., None]).view(weight.shape)


@needs_plain_fp8_int4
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


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_compiled_weight_op_is_the_eager_quantizer(dtype):
    from unsloth.models import _qat_fp8_ste as ste

    torch.manual_seed(0)
    w = torch.randn(64, 512) * 0.02
    w[3] = 0
    w[5, :128] = 0
    w[7, 130] = 3.0  # clamped to 7
    w[9, 256:384] = -0.01  # every element ties for the max
    w[11] = 1e-7
    grad = (torch.randn(64, 512) * 1e-3).to(dtype)
    results = []
    for quantize in (ste._fp8_int4_fake_quantize, ste._fp8_int4_op):
        leaf = w.to(dtype).requires_grad_()
        out = quantize(leaf, 128)
        out.backward(grad)
        results.append((out.detach(), leaf.grad))
    (out, got), (want_out, want) = results[1], results[0]
    assert torch.equal(out, want_out)
    torch.testing.assert_close(got, want, rtol = 0, atol = 0, equal_nan = True)


@pytest.mark.parametrize("fullgraph", [False, True])
@pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("g++") is None,
    reason = "Inductor's CPU backend needs g++",
)
def test_compiled_full_finetuning_trains_the_exported_weight(fullgraph):
    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.up = torch.nn.Linear(256, 256, bias = False, dtype = torch.bfloat16)
            self.down = torch.nn.Linear(256, 256, bias = False, dtype = torch.bfloat16)

        def forward(self, x):
            return self.down(torch.nn.functional.silu(self.up(x)))

    torch.manual_seed(0)
    model = _prepare_model_for_qat(MLP(), "fp8-int4").train()
    for name in ("up", "down"):
        getattr(model, name).activation_fake_quantizer = None
    x = torch.randn(4, 16, 256, dtype = torch.bfloat16)

    def step(forward):
        model.zero_grad(set_to_none = True)
        forward(x).float().square().mean().backward()
        return [p.grad.float() for p in model.parameters()]

    for got, want in zip(step(torch.compile(model, fullgraph = fullgraph)), step(model)):
        assert torch.isfinite(got).all()
        assert (got - want).norm() <= 0.02 * want.norm()


def _check_saved(folder, trained):
    config = json.loads((folder / "config.json").read_text())["quantization_config"]
    text = json.dumps(config)
    assert "Float8DynamicActivationInt4WeightConfig" in text
    assert '"int4_packing_format": "plain"' in text and "preshuffled" not in text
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


@needs_plain_fp8_int4
@packs_with_mslk
def test_full_finetune_export_saves_and_reloads(tmp_path):
    from unsloth.save import _unsloth_save_torchao_with_attached_config

    model, trained = _trained_weights(_model())
    _unsloth_save_torchao_with_attached_config(model, str(tmp_path / "out"), _tokenizer())
    _check_saved(tmp_path / "out", trained)


@needs_plain_fp8_int4
@packs_with_mslk
def test_lora_export_saves_the_merged_weight(tmp_path, monkeypatch):
    from peft import LoraConfig, get_peft_model
    from unsloth.models._qat_lora_merged import qat_lora_merged_weight
    from unsloth.save import unsloth_save_pretrained_torchao

    # conftest fakes a CUDA host for unsloth_zoo; the 16-bit merge asks for the device name.
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "")
    _model().save_pretrained(tmp_path / "base")
    _tokenizer().save_pretrained(tmp_path / "base")
    base = transformers.AutoModelForCausalLM.from_pretrained(
        tmp_path / "base", torch_dtype = torch.bfloat16
    )
    model = get_peft_model(
        base, LoraConfig(r = 4, target_modules = ["q_proj", "down_proj"], task_type = "CAUSAL_LM")
    )
    merged = _model()
    with torch.no_grad():
        for name, layer in model.base_model.model.named_modules():
            if hasattr(layer, "lora_B"):
                A, B = layer.lora_A["default"].weight, layer.lora_B["default"].weight
                B.normal_(0, 0.02)
                weight = merged.get_submodule(name).weight
                weight.copy_(qat_lora_merged_weight(weight, A, B, layer.scaling["default"]))
    _, trained = _trained_weights(merged)
    model = _prepare_model_for_qat(model, "fp8-int4", lora_default = "auto")
    unsloth_save_pretrained_torchao(model, str(tmp_path / "out"), _tokenizer())
    _check_saved(tmp_path / "out-torchao", trained)


@needs_plain_fp8_int4
@packs_with_mslk
@pytest.mark.parametrize("wrap", ["plain", "per_module", "hf"])
def test_given_config_saves_and_reloads(tmp_path, wrap):
    from torchao.quantization import ModuleFqnToConfig
    from unsloth.save import unsloth_save_pretrained_torchao

    model = _model()
    config = Float8DynamicActivationInt4WeightConfig()
    if wrap == "per_module":
        names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
        config = ModuleFqnToConfig({n: config for n in names if n != "lm_head"})
    elif wrap == "hf":
        config = transformers.TorchAoConfig(quant_type = config)
    unsloth_save_pretrained_torchao(model, str(tmp_path / "out"), _tokenizer(), config)
    _, trained = _trained_weights(_model())
    trained.pop("lm_head.weight")
    _check_saved(tmp_path / "out-torchao", trained)


@pytest.fixture
def old_torchao(monkeypatch):
    class OldInt4Tensor:
        def __new__(
            cls,
            qdata,
            scale,
            zero_point,
            block_size,
            shape,
            act_pre_scale = None,
        ):
            raise AssertionError("must not be built")

    monkeypatch.setattr("torchao.quantization.Int4Tensor", OldInt4Tensor)


@packs_with_mslk
def test_old_torchao_is_reported_before_training_and_before_the_model_changes(
    tmp_path, old_torchao
):
    from unsloth.save import unsloth_save_pretrained_torchao

    with pytest.warns(UserWarning, match = "needs torchao 0.17 or newer"):
        model = _prepare_model_for_qat(_model(), "fp8-int4")
    linear = model.model.layers[0].self_attn.q_proj
    weight = linear.weight.detach().clone()
    for config in (None, Float8DynamicActivationInt4WeightConfig()):
        with pytest.raises(ImportError, match = "pip install --upgrade torchao"):
            unsloth_save_pretrained_torchao(model, str(tmp_path / "out"), _tokenizer(), config)
        assert model.model.layers[0].self_attn.q_proj is linear
        assert hasattr(linear, "weight_fake_quantizer") and torch.equal(linear.weight, weight)
    assert not list(tmp_path.iterdir())


@needs_plain_fp8_int4
def test_a_savable_torchao_warns_about_nothing():
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message = ".*torchao 0.17.*")
        _prepare_model_for_qat(_model(), "fp8-int4")


def test_other_configs_are_untouched():
    from torchao.quantization import Int4WeightOnlyConfig
    from unsloth.models._fp8_int4_export import savable_torchao_config
    for config in (
        Int4WeightOnlyConfig(group_size = 128),
        Float8DynamicActivationInt4WeightConfig(int4_packing_format = "plain"),
    ):
        assert savable_torchao_config(config) is config
