# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Mamba projections whose `.weight` looks like a 16-bit matrix but is not one: packed GGUF layers decode the whole
matrix at each read, torchao FP8 tensors have no `weight @ x`."""

import pytest
import torch

peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from unsloth.models._mamba_lora import patch_mamba_fused_lora

IDS = torch.arange(12)[None]


def _one_step(model, targets):
    config = peft.LoraConfig(r = 4, lora_dropout = 0.0, target_modules = targets)
    model = patch_mamba_fused_lora(peft.get_peft_model(model, config))
    model.train()
    loss = model(input_ids = IDS, labels = IDS, use_cache = False).loss
    loss.backward()
    grads = [p.grad for n, p in model.named_parameters() if "lora_B" in n]
    assert grads and all(g is not None and g.abs().sum() > 0 for g in grads)
    return model, loss.item()


@pytest.mark.parametrize("targets", [["in_proj"], ["in_proj", "x_proj"]])
def test_a_packed_gguf_projection_is_not_decoded_to_look_at_it(monkeypatch, targets):
    from unsloth.models.gguf_packed import UnslothGGUFLinear

    if not hasattr(transformers, "MambaForCausalLM"):
        pytest.skip("this transformers has no Mamba")
    config = transformers.MambaConfig(
        vocab_size = 64, hidden_size = 64, state_size = 8, num_hidden_layers = 2, time_step_rank = 32
    )
    torch.manual_seed(0)
    model = transformers.MambaForCausalLM(config)
    plain = transformers.MambaForCausalLM(config)
    plain.load_state_dict(model.state_dict())
    for reference, layer in zip(plain.backbone.layers, model.backbone.layers):
        for name in ("x_proj", "out_proj"):
            dense = getattr(layer.mixer, name)
            rows, cols = dense.weight.shape
            blocks = torch.randint(0, 256, (rows, cols // 32, 34), dtype = torch.uint8)
            blocks[..., :2] = torch.tensor(
                [0, 0x10], dtype = torch.uint8
            )  # Q8_0: a small fp16 scale, 32 codes
            packed = UnslothGGUFLinear.from_packed(
                blocks.reshape(rows, -1), 8, cols, rows, compute_dtype = torch.float32
            )
            getattr(reference.mixer, name).weight.data.copy_(packed.weight)
            setattr(layer.mixer, name, packed)
    decoded = []
    decode = UnslothGGUFLinear.dequantize_weight
    monkeypatch.setattr(
        UnslothGGUFLinear,
        "dequantize_weight",
        lambda self, *args, **kwargs: decoded.append(self) or decode(self, *args, **kwargs),
    )
    torch.manual_seed(1)
    model, loss = _one_step(model, targets)
    assert not decoded
    # A real read, right after the step, is a real matrix again.
    mixer = model.base_model.model.backbone.layers[0].mixer
    assert mixer.out_proj.weight.abs().sum() > 0 and len(decoded) == 1
    torch.manual_seed(1)
    assert _one_step(plain, targets)[1] == pytest.approx(loss, abs = 1e-4)


@pytest.mark.parametrize("name", ["Mamba", "FalconMamba", "Jamba"])
@pytest.mark.parametrize("targets", [["in_proj"], ["in_proj", "x_proj", "dt_proj"]])
def test_fp8_mamba_models_train_and_answer(monkeypatch, name, targets):
    pytest.importorskip("torchao")
    from torchao.quantization import quantize_
    import torchao.quantization.quant_api as quant_api
    from unsloth.models.loader_utils import _enable_float8_tensor_backward, _get_torchao_fp8_config

    monkeypatch.setattr(quant_api, "_check_hardware_support", lambda *a, **k: None, raising = False)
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
