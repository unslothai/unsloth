# SPDX-License-Identifier: AGPL-3.0-only
"""torchao FP8 checkpoints loaded by name, without load_in_fp8, must load and train."""

from __future__ import annotations

import types

import pytest
import torch

pytest.importorskip("torchao")
loader = pytest.importorskip("unsloth.models.loader")
loader_utils = pytest.importorskip("unsloth.models.loader_utils")

from unsloth.kernels import fp8 as F8  # noqa: E402
from unsloth.kernels import utils as U  # noqa: E402

if U.Float8Tensor is type(None):
    pytest.skip("this torchao has no Float8Tensor", allow_module_level = True)

MODES = pytest.mark.parametrize("mode", ["row", "block"])


@pytest.fixture
def no_hardware_check(monkeypatch):
    import torchao.float8.inference as hardware
    import torchao.quantization.quant_api as api
    for module in (hardware, api):
        for name in ("is_sm_at_least_89", "is_MI300", "is_MI350"):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, lambda: True)


@pytest.fixture
def fresh_allow_list(monkeypatch):
    """As in a session that never loaded with `load_in_fp8`."""
    from torchao.prototype.safetensors import safetensors_utils

    names = dict(safetensors_utils.ALLOWED_CLASSES)
    names.pop("PerBlock", None)
    monkeypatch.setattr(safetensors_utils, "ALLOWED_CLASSES", names)
    return safetensors_utils


def _checkpoint(folder, mode):
    from transformers import Qwen3Config, Qwen3ForCausalLM, TorchAoConfig

    config = Qwen3Config(
        vocab_size = 64,
        hidden_size = 128,
        intermediate_size = 256,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 64,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    Qwen3ForCausalLM(config).to(torch.bfloat16).save_pretrained(folder / "dense")
    model = Qwen3ForCausalLM.from_pretrained(
        folder / "dense",
        dtype = torch.bfloat16,
        quantization_config = TorchAoConfig(loader_utils._get_torchao_fp8_config(mode)),
    )
    # Transformers 4.57 cannot read newer torchao versions' safetensors form.
    model.save_pretrained(folder / mode, safe_serialization = False)
    return str(folder / mode)


def _adapter(folder, checkpoint):
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3ForCausalLM

    config = LoraConfig(r = 2, target_modules = ["q_proj"], task_type = "CAUSAL_LM")
    model = get_peft_model(Qwen3ForCausalLM.from_pretrained(folder / "dense"), config)
    model.peft_config["default"].base_model_name_or_path = checkpoint
    model.save_pretrained(folder / "adapter")
    return str(folder / "adapter")


@MODES
@pytest.mark.parametrize("entry", ["FastLanguageModel", "FastModel"])
@pytest.mark.parametrize("adapter", [False, True], ids = ["checkpoint", "adapter"])
def test_both_loaders_prepare_the_checkpoint(
    monkeypatch, tmp_path, no_hardware_check, fresh_allow_list, entry, mode, adapter
):
    from transformers import Qwen3ForCausalLM, Trainer

    checkpoint = _checkpoint(tmp_path, mode)
    name = _adapter(tmp_path, checkpoint) if adapter else checkpoint
    fresh_allow_list.ALLOWED_CLASSES.pop("PerBlock", None)

    def _fast_inner_training_loop(*_args, **_kwargs):
        raise AssertionError("no training here")

    monkeypatch.setenv("UNSLOTH_USE_NEW_MODEL", "0")
    if entry == "FastLanguageModel":
        monkeypatch.setattr(Trainer, "_inner_training_loop", _fast_inner_training_loop)

    def load(model_name, **_kwargs):
        model = Qwen3ForCausalLM.from_pretrained(model_name, dtype = torch.bfloat16)
        model.max_seq_length = 32
        return model, types.SimpleNamespace()

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    # PEFT moves the adapter to any card it sees, even one another test spoofed.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(loader.FastQwen3Model, "from_pretrained", staticmethod(load))
    monkeypatch.setattr(loader.FastBaseModel, "from_pretrained", staticmethod(load))
    model, _ = getattr(loader, entry).from_pretrained(
        name, max_seq_length = 32, dtype = None, load_in_4bit = False
    )
    if adapter:
        model = model.base_model.model
    layer = model.model.layers[0].self_attn.q_proj
    layer = getattr(layer, "base_layer", layer)
    assert isinstance(layer.weight.data, U.Float8Tensor)
    layer.weight.requires_grad_(False)
    x = torch.randn(3, 128, dtype = torch.bfloat16, requires_grad = True)
    grad = torch.randn(3, 128, dtype = torch.bfloat16)
    layer(x).backward(grad)
    want = grad @ layer.weight.dequantize().to(torch.bfloat16)
    torch.testing.assert_close(x.grad.float(), want.float(), rtol = 0.02, atol = 0.02)


def test_other_checkpoints_do_not_touch_torchao(fresh_allow_list):
    for quant in (None, {"quant_method": "bitsandbytes"}, {"quant_method": "fp8"}):
        loader_utils._allow_perblock_checkpoint(types.SimpleNamespace(quantization_config = quant))
        assert "PerBlock" not in fresh_allow_list.ALLOWED_CLASSES
    config = types.SimpleNamespace(quantization_config = {"quant_method": "torchao"})
    loader_utils._allow_perblock_checkpoint(config)
    assert "PerBlock" in fresh_allow_list.ALLOWED_CLASSES


@pytest.mark.parametrize("function", ["FP8BlockQuantLinear", "FP8_fbgemm_block_linear"])
def test_a_block_layer_on_the_cpu_runs_without_triton(function):
    torch.manual_seed(0)
    codes = torch.randn(256, 512).to(torch.float8_e4m3fn)
    scale = torch.rand(2, 4) + 0.5
    x = torch.randn(3, 512, requires_grad = True)
    weight = codes.float() * scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    tail = (None, [128, 128]) if function == "FP8_fbgemm_block_linear" else ([128, 128],)
    out = getattr(F8, function).apply(x, codes, scale, *tail)
    torch.testing.assert_close(out, x.detach() @ weight.t(), rtol = 1e-4, atol = 1e-3)
    grad = torch.randn_like(out)
    out.backward(grad)
    torch.testing.assert_close(x.grad, grad @ weight, rtol = 1e-4, atol = 1e-3)


def _hooked_layers(mode, offload):
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module
    from torchao.quantization import quantize_

    torch.manual_seed(0)
    layers = [torch.nn.Linear(256, 256, bias = False, dtype = torch.bfloat16) for _ in range(4)]
    model = torch.nn.Sequential(*layers).requires_grad_(False)
    quantize_(model, loader_utils._get_torchao_fp8_config(mode))
    dense = [layer.weight.dequantize().to(torch.bfloat16) for layer in model]
    for layer in model:
        weights = dict(layer.state_dict()) if offload else None
        hook = AlignDevicesHook(execution_device = "cpu", offload = offload, weights_map = weights)
        add_hook_to_module(layer, hook)
    return model, dense


@MODES
@pytest.mark.parametrize("offload", [False, True], ids = ["split", "offloaded"])
def test_layers_behind_an_accelerate_hook_keep_it(monkeypatch, no_hardware_check, mode, offload):
    model, dense = _hooked_layers(mode, offload)
    loader_utils._enable_float8_tensor_backward(model)
    taken = []
    kernel = U.fp8_linear
    monkeypatch.setattr(U, "fp8_linear", lambda *args: taken.append(1) or kernel(*args))
    x = torch.randn(3, 256, dtype = torch.bfloat16, requires_grad = True)
    model(x).sum().backward()
    assert len(taken) == (len(model) if mode == "block" else 0)

    want = x.detach().clone().requires_grad_(True)
    out = want
    for weight in dense:
        out = out @ weight.t()
    out.sum().backward()
    torch.testing.assert_close(x.grad.float(), want.grad.float(), rtol = 0.05, atol = 0.05)


@MODES
def test_a_hooked_layer_converted_to_16bit_leaves_the_fp8_forward(no_hardware_check, mode):
    from unsloth.models.float8_training import _fp8_linear_to_16bit

    model, dense = _hooked_layers(mode, False)
    loader_utils._enable_float8_tensor_backward(model)
    layer = _fp8_linear_to_16bit(model[0], torch.bfloat16)
    assert layer._old_forward.__func__ is torch.nn.Linear.forward
    x = torch.randn(3, 256, dtype = torch.bfloat16)
    torch.testing.assert_close(layer(x), x @ dense[0].t())


@MODES
def test_a_float16_model_gets_float16_weights(tmp_path, no_hardware_check, fresh_allow_list, mode):
    """A T4 has no bf16, but torchao saved its FP8 weights to unpack to it."""
    from transformers import Qwen3ForCausalLM

    checkpoint = _checkpoint(tmp_path, mode)
    loader_utils._allow_perblock_checkpoint(
        types.SimpleNamespace(quantization_config = {"quant_method": "torchao"})
    )
    ids = torch.arange(1, 17)[None]
    answers = []
    for dtype in (torch.bfloat16, torch.float16):
        model = Qwen3ForCausalLM.from_pretrained(checkpoint, dtype = dtype)
        loader_utils._enable_float8_tensor_backward(model)
        layer = model.model.layers[0].self_attn.q_proj
        assert isinstance(layer.weight.data, U.Float8Tensor)
        layer.weight.requires_grad_(False)
        assert layer.weight.dtype == layer.weight.dequantize().dtype == dtype
        x = torch.ones(3, 128, dtype = dtype, requires_grad = True)
        layer(x).sum().backward()
        assert x.grad.dtype == dtype
        with torch.no_grad():
            answers.append(model(input_ids = ids).logits.float())
    torch.testing.assert_close(*answers, rtol = 0.05, atol = 0.05)


def _float16_model(mode):
    """The FP8 layer comes first: its bf16 must not hide that the model is in float16."""
    from torchao.quantization import quantize_

    torch.manual_seed(0)
    layers = [torch.nn.Linear(256, 256, bias = False, dtype = torch.bfloat16) for _ in range(3)]
    model = torch.nn.Sequential(*layers, torch.nn.LayerNorm(256, dtype = torch.float16))
    model.requires_grad_(False)
    quantize_(model, loader_utils._get_torchao_fp8_config(mode))
    model[2].weight = model[0].weight
    return model


@MODES
def test_a_shared_float16_weight_stays_one(no_hardware_check, mode):
    model = _float16_model(mode)
    norm, number = model[3].weight, len(list(model.parameters()))
    loader_utils._enable_float8_tensor_backward(model)
    assert model[0].weight is model[2].weight and model[0].weight.dtype == torch.float16
    assert model[3].weight is norm and len(list(model.parameters())) == number


@MODES
def test_a_float16_model_saves_what_it_loaded(no_hardware_check, mode):
    """A GPU with bf16 opens the saved file with every other weight in bf16."""
    import copy

    model = _float16_model(mode)
    before = model.state_dict()
    loader_utils._enable_float8_tensor_backward(model)
    for one in (model, copy.deepcopy(model)):
        after = one.state_dict()
        assert list(after) == list(before)
        for name, weight in before.items():
            assert type(after[name]) is type(weight) and after[name].dtype == weight.dtype
            if isinstance(weight, U.Float8Tensor):
                assert torch.equal(after[name].qdata.float(), weight.qdata.float())
                assert torch.equal(after[name].scale, weight.scale)
        one.load_state_dict(before)
        one.load_state_dict(after)
        assert one[0].weight.dtype == torch.float16


@MODES
def test_a_bf16_model_keeps_its_weights(no_hardware_check, mode):
    model = _float16_model(mode)
    model[3].to(torch.bfloat16)
    weights = list(model.parameters())
    loader_utils._enable_float8_tensor_backward(model)
    assert all(new is old for new, old in zip(model.parameters(), weights, strict = True))
    assert not model[0]._state_dict_hooks and not model[0]._load_state_dict_pre_hooks


@MODES
@pytest.mark.parametrize("offload", [False, True], ids = ["split", "offloaded"])
def test_float16_layers_behind_an_accelerate_hook(monkeypatch, no_hardware_check, mode, offload):
    model, _ = _hooked_layers(mode, offload)
    model.append(torch.nn.LayerNorm(256, dtype = torch.float16))
    loader_utils._enable_float8_tensor_backward(model)
    used, run = [], loader_utils._float8_tensor_linear
    monkeypatch.setattr(
        loader_utils, "_float8_tensor_linear", lambda X, W, b: used.append(W.dtype) or run(X, W, b)
    )
    x = torch.randn(3, 256, dtype = torch.float16, requires_grad = True)
    for _ in range(2):
        out = model(x)
    out.sum().backward()
    assert used == [torch.float16] * 8
    assert out.dtype == x.grad.dtype == torch.float16
