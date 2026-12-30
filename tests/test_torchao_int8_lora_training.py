# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""torchao INT8 weights cannot be transposed: LoRA on them runs through the layer, and the adapter saves."""

import copy

import pytest
import torch
import torch.nn as nn

pytest.importorskip("torchao.quantization")
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from torchao.quantization import Int8WeightOnlyConfig, quantize_

from unsloth import save as unsloth_save
from unsloth.kernels import fast_lora
from unsloth.kernels.fast_lora import apply_lora_mlp_swiglu, apply_lora_o, apply_lora_qkv

try:
    from torchao.quantization import Int8Tensor
except ImportError:
    pytest.skip("this torchao has no Int8Tensor", allow_module_level = True)

DIM = 32


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (
            nn.Linear(DIM, DIM, bias = False) for _ in range(4)
        )


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(DIM, 2 * DIM, bias = False)
        self.up_proj = nn.Linear(DIM, 2 * DIM, bias = False)
        self.down_proj = nn.Linear(2 * DIM, DIM, bias = False)
        self.act_fn = nn.SiLU()


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn, self.mlp = Attention(), MLP()


def _lora_block():
    torch.manual_seed(0)
    block = Block()
    quantize_(block, Int8WeightOnlyConfig(version = 2))
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    model = get_peft_model(block, LoraConfig(r = 4, lora_alpha = 8, target_modules = targets))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(std = 0.1)
    assert isinstance(model.base_model.model.self_attn.o_proj.base_layer.weight, Int8Tensor)
    return model


def _grads(model):
    return {
        n: p.grad.clone()
        for n, p in model.named_parameters()
        if p.requires_grad and p.grad is not None
    }


@pytest.mark.parametrize("part", ["o", "qkv", "mlp"])
def test_int8_weights_train_through_their_layer(part):
    model = _lora_block()
    plain = copy.deepcopy(model)
    X = torch.randn(2, 5, DIM, generator = torch.Generator().manual_seed(1))

    def run(m, fused):
        block = m.base_model.model
        attn, mlp = block.self_attn, block.mlp
        x = X.clone().requires_grad_()
        if part == "o":
            out = apply_lora_o(attn, x) if fused else attn.o_proj(x)
        elif part == "qkv":
            q, k, v = (
                apply_lora_qkv(attn, x)
                if fused
                else (attn.q_proj(x), attn.k_proj(x), attn.v_proj(x))
            )
            out = q + 2 * k + 3 * v
        elif fused:
            out = apply_lora_mlp_swiglu(mlp, x)
        else:
            out = mlp.down_proj(mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x))
        out.square().sum().backward()
        return out.detach(), x.grad, _grads(m)

    got, want = run(model, True), run(plain, False)
    torch.testing.assert_close(got[0], want[0])
    torch.testing.assert_close(got[1], want[1])
    assert got[2] and got[2].keys() == want[2].keys()
    for name in want[2]:
        torch.testing.assert_close(got[2][name], want[2][name])


def test_other_weights_keep_the_fused_kernels():
    layer = nn.Linear(DIM, DIM, bias = False)
    assert not fast_lora._has_activation_fake_quantizer(layer)


@pytest.mark.parametrize("push", [False, True])
def test_the_adapter_of_an_int8_model_saves_and_pushes(push, tmp_path, monkeypatch):
    model = _lora_block()
    monkeypatch.setattr(unsloth_save, "upload_to_huggingface", lambda *args, **kwargs: "")
    monkeypatch.setattr("huggingface_hub.whoami", lambda *args, **kwargs: {"name": "user"})
    target = "user/int8-lora" if push else str(tmp_path / "lora")
    monkeypatch.setattr(
        model,
        "push_to_hub",
        lambda *args, **kwargs: model.save_pretrained(str(tmp_path / "lora")),
        raising = False,
    )
    unsloth_save.unsloth_save_model(
        model, None, target, save_method = "lora", push_to_hub = push, token = "token"
    )
    saved = load_file(tmp_path / "lora" / "adapter_model.safetensors")
    live = {n: p for n, p in model.named_parameters() if "lora_" in n}
    assert len(saved) == len(live) == 14
    for name, value in saved.items():
        assert torch.equal(value, live[name.replace(".weight", ".default.weight")])


def test_plain_weights_stay_in_inference_mode():
    with torch.inference_mode():
        with unsloth_save._dtensor_state_dict_outside_inference_mode(nn.Linear(4, 4)):
            assert torch.is_inference_mode_enabled()
