# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import importlib.util
import pathlib

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = ROOT / "unsloth" / "models"

accelerate_hooks = pytest.importorskip("accelerate.hooks")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _load_onload():
    spec = importlib.util.spec_from_file_location(
        "_unsloth_accelerate_onload_adapters_under_test", MODELS / "_accelerate_onload.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(
        module, "adapters_on_execution_device"
    ), "adapters_on_execution_device is missing"
    return module


def _tiny_llama():
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 64,
    )
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(config).eval()


def _offload_layer(model, index):
    from accelerate.utils import OffloadedWeightsLoader

    layer = model.model.layers[index]
    state = {k: v.detach().clone() for k, v in layer.state_dict().items()}
    accelerate_hooks.attach_align_device_hook(
        layer,
        execution_device = "cpu",
        offload = True,
        weights_map = OffloadedWeightsLoader(state_dict = state),
    )
    assert layer.mlp.down_proj.weight.device.type == "meta"
    return layer


def _lora(model, context = None):
    config = peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = TARGETS, lora_dropout = 0.0)
    torch.manual_seed(1)
    if context is None:
        return peft.get_peft_model(model, config)
    with context:
        return peft.get_peft_model(model, config)


def _adapter_params(model, layer_index):
    prefix = f"layers.{layer_index}."
    return {n: p for n, p in model.named_parameters() if "lora_" in n and prefix in n}


def test_plain_peft_puts_offloaded_layer_adapters_on_meta():
    model = _tiny_llama()
    _offload_layer(model, 1)
    peft_model = _lora(model)
    params = _adapter_params(peft_model, 1)
    assert params and all(p.device.type == "meta" for p in params.values())


def test_offloaded_layer_adapters_keep_init_on_execution_device_and_train():
    onload = _load_onload()
    reference = _lora(_tiny_llama())
    expected = {n: p.detach().clone() for n, p in _adapter_params(reference, 1).items()}

    model = _tiny_llama()
    _offload_layer(model, 1)
    peft_model = _lora(model, onload.adapters_on_execution_device(model))
    params = _adapter_params(peft_model, 1)
    assert params.keys() == expected.keys()
    for name, param in params.items():
        assert param.device.type == "cpu", name
        assert param.requires_grad, name
        torch.testing.assert_close(param.detach(), expected[name], rtol = 0, atol = 0)
    layer = peft_model.base_model.model.model.layers[1]
    for name in ("q_proj", "o_proj"):
        base = layer.self_attn.get_submodule(name).base_layer
        assert base.weight.device.type == "meta" and base._hf_hook.offload is True
    for name in TARGETS[4:]:
        base = layer.mlp.get_submodule(name).base_layer
        assert base.weight.device.type == "meta" and base._hf_hook.offload is True

    ids = torch.randint(0, 64, (2, 8), generator = torch.Generator().manual_seed(0))
    with torch.no_grad():
        for n, p in reference.named_parameters():
            if "lora_B" in n:
                p.normal_(generator = torch.Generator().manual_seed(len(n)))
                dict(peft_model.named_parameters())[n].copy_(p)
        torch.testing.assert_close(
            peft_model(input_ids = ids).logits, reference(input_ids = ids).logits
        )
        for n, p in peft_model.named_parameters():
            if "lora_B" in n:
                p.zero_()

    loss = peft_model(input_ids = ids, labels = ids).loss
    loss.backward()
    assert torch.isfinite(loss)
    grads = [p.grad for n, p in params.items() if "lora_B" in n]
    assert grads and all(g is not None and g.abs().sum() > 0 for g in grads)


def test_patch_is_scoped_and_skipped_without_offload():
    onload = _load_onload()
    from peft.tuners.lora.model import LoraModel

    original = LoraModel.__dict__["_create_and_replace"]
    plain = _tiny_llama()
    with onload.adapters_on_execution_device(plain):
        assert LoraModel.__dict__["_create_and_replace"] is original
    offloaded = _tiny_llama()
    _offload_layer(offloaded, 0)
    with onload.adapters_on_execution_device(offloaded):
        assert LoraModel.__dict__["_create_and_replace"] is not original
    assert LoraModel.__dict__["_create_and_replace"] is original

    reference = _lora(_tiny_llama())
    model = _tiny_llama()
    patched = _lora(model, onload.adapters_on_execution_device(model))
    ref = dict(reference.named_parameters())
    for name, param in patched.named_parameters():
        torch.testing.assert_close(param, ref[name], rtol = 0, atol = 0)
        assert param.device == ref[name].device


def test_base_rewriting_init_on_offloaded_layer_refuses():
    onload = _load_onload()
    model = _tiny_llama()
    _offload_layer(model, 1)
    config = peft.LoraConfig(r = 4, target_modules = ["gate_proj"], init_lora_weights = "pissa")
    with pytest.raises(ValueError, match = "offloaded by the device_map"):
        with onload.adapters_on_execution_device(model):
            peft.get_peft_model(model, config)


@pytest.mark.parametrize("path", ["llama.py", "vision.py"])
def test_get_peft_model_wraps_peft_in_the_context(path):
    tree = ast.parse((MODELS / path).read_text(encoding = "utf-8"))
    found = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.With):
            continue
        names = [
            item.context_expr.func.id
            for item in node.items
            if isinstance(item.context_expr, ast.Call)
            and isinstance(item.context_expr.func, ast.Name)
        ]
        calls = {
            sub.func.id
            for sub in ast.walk(node)
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
        }
        if "_get_peft_model" in calls and "adapters_on_execution_device" in names:
            found = True
    assert found, f"{path}: _get_peft_model is not run under adapters_on_execution_device(model)"


class _Clippable(torch.nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.linear = linear

    def forward(self, x):
        return self.linear(x)


def test_wrapper_target_redirected_to_inner_linear_does_not_refuse(monkeypatch):
    # vision.py points PEFT at a Gemma4 ClippableLinear's inner .linear, so the outer target's parameter paths move.
    from peft.tuners.lora.model import LoraModel

    onload = _load_onload()
    original = LoraModel._create_and_replace

    def redirect(
        self,
        config,
        adapter_name,
        target,
        target_name,
        parent,
        current_key = None,
        **kwargs,
    ):
        if isinstance(target, _Clippable):
            return original(
                self,
                config,
                adapter_name,
                target.linear,
                "linear",
                target,
                current_key = current_key,
                **kwargs,
            )
        return original(
            self,
            config,
            adapter_name,
            target,
            target_name,
            parent,
            current_key = current_key,
            **kwargs,
        )

    monkeypatch.setattr(LoraModel, "_create_and_replace", redirect)
    model = _tiny_llama()
    mlp = model.model.layers[1].mlp
    mlp.gate_proj = _Clippable(mlp.gate_proj)
    _offload_layer(model, 1)
    config = peft.LoraConfig(r = 4, target_modules = ["gate_proj"], lora_dropout = 0.0)
    with onload.adapters_on_execution_device(model):
        peft_model = peft.get_peft_model(model, config)
    params = _adapter_params(peft_model, 1)
    assert params and all(p.device.type == "cpu" for p in params.values())
    inner = peft_model.base_model.model.model.layers[1].mlp.gate_proj.linear
    assert inner.base_layer.weight.device.type == "meta"
