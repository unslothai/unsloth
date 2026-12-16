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

"""DoRA (and other options PEFT's expert ParamWrapper rejects) on a fused-expert MoE model: the GPU route
used to hand PEFT target_parameters for the expert stacks with use_dora = True, which raised
"lora.ParamWrapper does not work with use_dora=True." mid get_peft_model."""

import importlib.util
import os

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _helper():
    # Load the module file directly: importing the unsloth package needs a GPU.
    path = os.path.join(ROOT, "unsloth", "models", "_moe_lora_dropout.py")
    spec = importlib.util.spec_from_file_location("_moe_lora_dropout_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(module, "drop_blocked_expert_targets"), "drop_blocked_expert_targets is missing"
    return module.drop_blocked_expert_targets


def _tiny_moe():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    config = Qwen3MoeConfig(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        moe_intermediate_size = 8,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 8,
        num_experts = 4,
        num_experts_per_tok = 2,
    )
    torch.manual_seed(0)
    return Qwen3MoeForCausalLM(config)


def _expert_parameters(model):
    names = {
        n.split("layers.")[-1].split(".", 1)[-1]
        for n, _ in model.named_parameters()
        if ".experts." in n
    }
    if not any(n.endswith("gate_up_proj") for n in names):
        # transformers 4.x builds per-expert nn.Linear modules: no stacks, so nothing for the helper to drop.
        pytest.skip(reason = "this transformers keeps per-expert Linears, no fused expert stacks")
    return sorted(names)


@pytest.mark.parametrize(
    "target_modules",
    [
        ["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
        r".*\.(q_proj|v_proj)$",
        r".*\.(q_proj|v_proj|gate_proj|up_proj|down_proj)$",
        "all-linear",
    ],
)
def test_dora_drops_expert_stacks_and_trains(target_modules):
    drop = _helper()
    from peft import LoraConfig, get_peft_model

    model = _tiny_moe()
    targets = _expert_parameters(model)
    kwargs = {"use_dora": True}
    target_modules, target_parameters = drop(model, target_modules, targets, kwargs)
    assert target_parameters is None
    peft_model = get_peft_model(
        model,
        LoraConfig(
            r = 4, target_modules = target_modules, target_parameters = target_parameters, **kwargs
        ),
    )
    dora = [n for n, _ in peft_model.named_modules() if n.endswith("lora_magnitude_vector")]
    assert dora, "no DoRA layer was created"
    ids = torch.randint(0, 64, (2, 8))
    loss = peft_model(input_ids = ids, labels = ids).loss
    loss.backward()
    assert torch.isfinite(loss)


def test_plain_lora_keeps_expert_stacks():
    drop = _helper()
    model = _tiny_moe()
    targets = _expert_parameters(model)
    tm, tp = drop(model, ["q_proj"], targets, {"use_dora": False})
    assert tp == targets and tm == ["q_proj"]


def test_explicit_target_parameters_with_dora_is_a_worded_error():
    drop = _helper()
    model = _tiny_moe()
    targets = _expert_parameters(model)
    with pytest.raises(ValueError, match = "Unsloth: use_dora = True cannot apply"):
        drop(model, ["q_proj"], targets, {"use_dora": True}, user_given = True)
