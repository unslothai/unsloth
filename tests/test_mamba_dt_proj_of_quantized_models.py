# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Quantized weights cannot do `self.dt_proj.weight @ x` (Mamba, Jamba)."""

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


OWN = dict(vocab_size = 64, hidden_size = 64, num_hidden_layers = 1, num_attention_heads = 2)
MOE = dict(OWN, intermediate_size = 64, num_key_value_heads = 2, num_local_experts = 16)


@pytest.mark.parametrize("offload", [False, True], ids = ["loaded", "offloaded"])
@pytest.mark.parametrize(
    "name, config, fp8",
    [
        ("Falcon", OWN, True),  # computes what nn.Linear does
        ("Phimoe", dict(MOE, num_experts_per_tok = 2, pad_token_id = 0), False),
        (
            "Llama4",
            dict(MOE, intermediate_size_mlp = 64, num_experts_per_tok = 1, moe_layers = [0], head_dim = 32),
            False,
        ),
        ("DeepseekV4Grouped", None, False),
    ],
)
def test_linears_with_their_own_forward_train_after_load_in_fp8(
    monkeypatch, name, config, fp8, offload
):
    pytest.importorskip("torchao")
    import accelerate
    import torchao.quantization.quant_api as quant_api
    from torchao.quantization import quantize_
    from unsloth.models.loader_utils import _enable_float8_tensor_backward, _get_torchao_fp8_config

    monkeypatch.setattr(quant_api, "_check_hardware_support", lambda *a, **k: None, raising = False)
    torch.manual_seed(0)
    if config is None:
        v4 = pytest.importorskip("transformers.models.deepseek_v4.modeling_deepseek_v4")
        model = torch.nn.Sequential(v4.DeepseekV4GroupedLinear(16, 32, 2)).to(torch.bfloat16)
        x, run = torch.randn(3, 2, 16, dtype = torch.bfloat16), model
    else:
        suffix = "TextConfig" if name == "Llama4" else "Config"
        model = getattr(transformers, f"{name}ForCausalLM")(
            getattr(transformers, name + suffix)(**config)
        )
        model = model.to(torch.bfloat16)
        x = model.get_input_embeddings()(IDS).detach()
        run = lambda x: model(inputs_embeds = x, use_cache = False).logits
    want = run(x).float()
    model.requires_grad_(False)
    own = [
        m
        for m in model.modules()
        if type(m).forward is not torch.nn.Linear.forward and isinstance(m, torch.nn.Linear)
    ]
    quantize_(
        model,
        _get_torchao_fp8_config("row"),
        filter_fn = lambda m, n: isinstance(m, torch.nn.Linear) and "lm_head" not in n,
    )
    # Phi-3.5-MoE's router is a plain Linear in transformers 4.
    assert own or name == "Phimoe"
    assert all(type(m.weight.data).__name__ == "Float8Tensor" for m in own)
    if offload:
        accelerate.cpu_offload(model, execution_device = "cpu")
        assert all(m.weight.device.type == "meta" for m in own)
    _enable_float8_tensor_backward(model)
    assert offload or all((type(m.weight.data).__name__ == "Float8Tensor") is fp8 for m in own)
    with torch.no_grad():
        assert (run(x).float() - want).norm() < 0.1 * want.norm()
    x.requires_grad_(True)
    got = run(x).float()
    got.square().sum().backward()
    assert x.grad.abs().sum() > 0
    assert (got - want).norm() < 0.1 * want.norm()


@pytest.mark.parametrize("name, copies", [("Linear", 0), ("FalconLinear", 1)])
@pytest.mark.parametrize("bits", ["fp8", "int8"])
def test_only_a_linear_with_its_own_forward_copies_the_output(monkeypatch, name, copies, bits):
    pytest.importorskip("torchao")
    import torchao.quantization as ao
    import torchao.quantization.quant_api as quant_api
    from torch.utils._python_dispatch import TorchDispatchMode
    from transformers.models.falcon.modeling_falcon import FalconLinear
    from unsloth.models.loader_utils import _enable_float8_tensor_backward, _get_torchao_fp8_config

    monkeypatch.setattr(quant_api, "_check_hardware_support", lambda *a, **k: None, raising = False)
    kind = FalconLinear if name == "FalconLinear" else torch.nn.Linear
    layer = kind(64, 32, bias = False, dtype = torch.bfloat16).requires_grad_(False)
    dense = layer.weight.detach().clone()
    model = torch.nn.Sequential(layer)
    config = _get_torchao_fp8_config("row") if bits == "fp8" else ao.Int8WeightOnlyConfig()
    ao.quantize_(model, config)
    _enable_float8_tensor_backward(model)
    clones = []

    class Count(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            clones.extend([func] if func is torch.ops.aten.clone.default else [])
            return func(*args, **(kwargs or {}))

    x = torch.randn(3, 64, dtype = torch.bfloat16, requires_grad = True)
    with Count():
        out = model(x)
    assert len(clones) == copies
    out.sum().backward()
    want = dense.float().sum(0).expand(3, -1)
    torch.testing.assert_close(x.grad.float(), want, rtol = 0.1, atol = 0.1)
