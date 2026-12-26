# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Mamba, Falcon-Mamba and Jamba compute `self.dt_proj.weight @ x`, which quantized weights cannot do."""

import importlib

import pytest
import torch

peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from unsloth.models._mamba_lora import patch_mamba_fused_lora

IDS = torch.arange(12)[None]


def _undo_the_class_patches(monkeypatch, name):
    """patch_mamba_fused_lora changes the mixer class and the kernel for the whole process, other tests included."""
    model_type = getattr(transformers, f"{name}Config").model_type
    modeling = importlib.import_module(f"transformers.models.{model_type}.modeling_{model_type}")
    kernel = getattr(modeling, "mamba_inner_fn", None)
    if isinstance(kernel, torch.nn.Module):
        monkeypatch.setitem(kernel.__dict__, "forward", kernel.forward)
    elif kernel is not None:
        monkeypatch.setattr(modeling, "mamba_inner_fn", kernel)
    for cls in [c for n, c in vars(modeling).items() if n.endswith("Mixer")]:
        monkeypatch.setattr(cls, "forward", cls.forward)
        monkeypatch.setattr(cls, "__setattr__", cls.__setattr__)


def _one_step(model, targets):
    config = peft.LoraConfig(r = 4, lora_dropout = 0.0, target_modules = targets)
    model = patch_mamba_fused_lora(peft.get_peft_model(model, config))
    model.train()
    loss = model(input_ids = IDS, labels = IDS, use_cache = False).loss
    loss.backward()
    grads = [p.grad for n, p in model.named_parameters() if "lora_B" in n]
    assert grads and all(g is not None and g.abs().sum() > 0 for g in grads)
    return model, loss.item()


@pytest.mark.parametrize("name", ["Mamba", "FalconMamba", "Jamba"])
@pytest.mark.parametrize("targets", [["in_proj"], ["in_proj", "x_proj", "dt_proj"]])
def test_fp8_mamba_models_train_and_answer(monkeypatch, name, targets):
    pytest.importorskip("torchao")
    from torchao.quantization import quantize_
    import torchao.quantization.quant_api as quant_api
    from unsloth.models.loader_utils import _enable_float8_tensor_backward, _get_torchao_fp8_config

    monkeypatch.setattr(quant_api, "_check_hardware_support", lambda *a, **k: None, raising = False)
    _undo_the_class_patches(monkeypatch, name)
    config = dict(vocab_size = 64, hidden_size = 64, num_hidden_layers = 2)
    if name == "Jamba":
        config |= dict(intermediate_size = 64, num_attention_heads = 2, num_key_value_heads = 2)
        config |= dict(attn_layer_period = 2, attn_layer_offset = 1, mamba_dt_rank = 32)
        config |= dict(num_experts = 1, num_experts_per_tok = 1)
    else:
        config |= dict(state_size = 8, time_step_rank = 32)
    torch.manual_seed(0)
    model = getattr(transformers, f"{name}ForCausalLM")(
        getattr(transformers, f"{name}Config")(**config)
    )
    model = model.to(torch.bfloat16)
    want = model(input_ids = IDS, labels = IDS, use_cache = False).loss.item()
    quantize_(
        model,
        _get_torchao_fp8_config("row"),
        filter_fn = lambda m, n: isinstance(m, torch.nn.Linear) and "lm_head" not in n,
    )
    model.requires_grad_(False)
    _enable_float8_tensor_backward(model)
    kinds = {
        n.rpartition(".")[2]: type(m.weight.data).__name__
        for n, m in model.named_modules()
        if n.endswith("_proj")
    }
    assert kinds["dt_proj"] == "Tensor" and kinds["in_proj"] == kinds["out_proj"] == "Float8Tensor"
    model, loss = _one_step(model, targets)
    assert loss == pytest.approx(want, abs = 0.05)
    model.eval()
    with torch.no_grad():
        assert model(input_ids = IDS, labels = IDS).loss.item() == pytest.approx(want, abs = 0.05)


@pytest.mark.parametrize("name", ["Mamba", "FalconMamba"])
def test_nvfp4_and_mxfp4_on_the_fly_leave_that_layer_in_16_bit(name):
    from unsloth.models import onthefly_quant

    config = getattr(transformers, f"{name}Config")(num_hidden_layers = 1)
    skip = onthefly_quant._architecture_skips(config)
    layer = "backbone.layers.0.mixer."
    assert onthefly_quant._name_skipped(layer + "dt_proj", skip)
    assert not onthefly_quant._name_skipped(layer + "in_proj", skip)
