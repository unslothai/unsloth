# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A Mamba layer whose projection is stored packed must train without the fused kernel, which reads `.weight` as a matrix."""

import importlib

import pytest
import torch
import torch.nn.functional as F

peft = pytest.importorskip("peft")

from unsloth.models._mamba_lora import patch_mamba_fused_lora

KERNEL = "mamba2_split_conv1d_scan_combined"


def _fp8_linear(monkeypatch, dense):
    pytest.importorskip("torchao")
    from torchao.quantization import quantize_
    import torchao.quantization.quant_api as quant_api
    from unsloth.models.loader_utils import _get_torchao_fp8_config

    monkeypatch.setattr(quant_api, "_check_hardware_support", lambda *a, **k: None, raising = False)
    holder = torch.nn.Sequential(dense)
    quantize_(holder, _get_torchao_fp8_config("row"))
    assert type(holder[0].weight.data).__name__ == "Float8Tensor"
    return holder[0].requires_grad_(False)


class PackedLinear(torch.nn.Linear):
    """A Linear that keeps 4-bit codes, two per byte, in `weight`."""

    def __init__(self, dense):
        super().__init__(dense.in_features, dense.out_features, bias = False, device = "meta")
        codes = (dense.weight.data * 100).round().clamp(-8, 7).to(torch.int8) & 15
        packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
        self.weight = torch.nn.Parameter(packed, requires_grad = False)

    def dense(self):
        codes = torch.stack([self.weight & 15, self.weight >> 4], -1).flatten(-2).float()
        return torch.where(codes > 7, codes - 16, codes) / 100

    def forward(self, x):
        return F.linear(x, self.dense())


def _model(monkeypatch):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "NemotronHForCausalLM"):
        pytest.skip("this transformers has no Nemotron-H")
    modeling = importlib.import_module("transformers.models.nemotron_h.modeling_nemotron_h")
    if not callable(getattr(modeling, KERNEL, None)):
        pytest.skip("this transformers has no fused Mamba-2 kernel")
    config = transformers.NemotronHConfig(
        vocab_size = 64,
        hidden_size = 32,
        layers_block_type = ["mamba", "mamba"],
        num_hidden_layers = 2,
        intermediate_size = 32,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = transformers.NemotronHForCausalLM(config)
    seen = []

    def kernel(
        projected,
        *args,
        outproj_weight = None,
        **kwargs,
    ):
        seen.append(outproj_weight)
        width = outproj_weight.shape[1]
        return F.linear(projected[..., :width], outproj_weight)

    slot = getattr(modeling, KERNEL)
    if isinstance(slot, torch.nn.Module):
        for module in [slot, *model.modules()]:
            if type(module) is type(slot):
                monkeypatch.setattr(module, "forward", kernel, raising = False)
    else:
        monkeypatch.setattr(modeling, KERNEL, kernel)
    return model, seen


def _train_step(model, targets):
    model = peft.get_peft_model(
        model, peft.LoraConfig(r = 4, lora_dropout = 0.0, target_modules = targets)
    )
    patch_mamba_fused_lora(model)
    model.train()
    ids = torch.arange(12)[None]
    loss = model(input_ids = ids, labels = ids, use_cache = False).loss
    loss.backward()
    grads = [p.grad for n, p in model.named_parameters() if "lora_B" in n]
    assert grads and all(g is not None and g.abs().sum() > 0 for g in grads)
    return loss.item()


def test_packed_out_proj_trains_without_the_fused_kernel(monkeypatch):
    model, seen = _model(monkeypatch)
    plain, _ = _model(monkeypatch)
    for a, b in zip(model.model.layers, plain.model.layers):
        a.mixer.out_proj = PackedLinear(a.mixer.out_proj)
        b.mixer.out_proj.weight.data = a.mixer.out_proj.dense()
    loss = _train_step(model, ["in_proj"])
    assert not seen
    plain.eval()
    ids = torch.arange(12)[None]
    want = plain(input_ids = ids, labels = ids, use_cache = False).loss.item()
    assert loss == pytest.approx(want, rel = 1e-5)


def test_dense_out_proj_keeps_the_fused_kernel(monkeypatch):
    model, seen = _model(monkeypatch)
    _train_step(model, ["in_proj"])
    assert len(seen) == 2 and all(w.is_floating_point() for w in seen)


@pytest.mark.parametrize("fp8", [False, True], ids = ["4bit", "fp8"])
@pytest.mark.parametrize("leaf", ["x_proj", "out_proj"])
def test_only_the_packed_mamba_layer_leaves_the_fused_kernel(monkeypatch, leaf, fp8):
    # Also covers transformers 4.x, which has no Nemotron-H.
    transformers = pytest.importorskip("transformers")
    modeling = importlib.import_module("transformers.models.mamba.modeling_mamba")
    mixer_cls = modeling.MambaMixer
    seen = []

    def kernel(xz, conv, conv_bias, x_proj, dt_proj, out_proj, *args, **kwargs):
        seen.append((x_proj, out_proj))
        x = xz.chunk(2, dim = 1)[0].transpose(1, 2)
        return F.linear(x, out_proj) + 1e-3 * F.linear(x, x_proj).sum()

    slot = modeling.mamba_inner_fn
    if isinstance(slot, torch.nn.Module):
        monkeypatch.setattr(slot, "forward", kernel)
    else:
        monkeypatch.setattr(modeling, "mamba_inner_fn", kernel)
    monkeypatch.setattr(mixer_cls, "__setattr__", mixer_cls.__setattr__)
    forward = mixer_cls.forward
    if hasattr(mixer_cls, "cuda_kernels_forward"):
        # 4.x picks this path only on CUDA with mamba_ssm.
        def forward(
            self,
            hidden_states,
            cache_params = None,
            cache_position = None,
            attention_mask = None,
        ):
            return self.cuda_kernels_forward(
                hidden_states, cache_params, cache_position, attention_mask
            )

    monkeypatch.setattr(mixer_cls, "forward", forward)
    # x_proj: 8 + 2 * 4 = 16 outputs, as torchao leaves widths that are not a multiple of 16 alone.
    config = transformers.MambaConfig(
        vocab_size = 64, hidden_size = 16, state_size = 4, time_step_rank = 8, num_hidden_layers = 3
    )
    torch.manual_seed(0)
    model = transformers.MambaForCausalLM(config)
    if fp8:
        model = model.to(torch.bfloat16)
    mixers = [layer.mixer for layer in model.backbone.layers]
    dense = getattr(mixers[1], leaf)
    packed = _fp8_linear(monkeypatch, dense) if fp8 else PackedLinear(dense)
    setattr(mixers[1], leaf, packed)
    if fp8:
        from unsloth.models.loader_utils import _enable_float8_tensor_backward
        _enable_float8_tensor_backward(model)
    _train_step(model, ["in_proj"])
    assert len(seen) == 2
    for mixer, (x_proj, out_proj) in zip((mixers[0], mixers[2]), seen):
        assert x_proj is mixer.x_proj.weight and out_proj is mixer.out_proj.weight
