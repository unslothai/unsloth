# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""merged_16bit of an Inkling 2 model loaded packed from a GGUF (`gguf_packed = True`).

`save_inkling2_merged_16bit` rereads the original Inkling 2 checkpoint (model.safetensors in its own layout); a
GGUF load's folder holds only the .gguf, so routing it there raised FileNotFoundError. The packed model merges onto
its dequantized base like every packed GGUF model: every saved tensor must be the fp32 merge of the same adapter on
the densified model, rounded once, and the folder must load back in transformers. CPU, a synthetic GGUF written
the way llama.cpp's Inkling 2 converter writes one (tests/test_gguf_packed_inkling2.py)."""

import copy
import os
import sys

import pytest
import torch

from unsloth.models import gguf_packed as gp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_gguf_packed_inkling2 import (  # noqa: E402
    _load,
    _quantized_file,
    _skip_unless_supported,
    _tiny_model,
)

_EXPERT_STACKS = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]


@pytest.fixture(scope = "module")
def inkling2_case(tmp_path_factory):
    _skip_unless_supported()
    peft = pytest.importorskip("peft")
    if gp.gguf_expert_param_class() is None:
        pytest.skip(reason = "this unsloth_zoo cannot keep GGUF expert stacks packed")
    folder = tmp_path_factory.mktemp("inkling2_gguf")
    _quantized_file(_tiny_model(loop = False), False, folder / "tiny.gguf")
    packed = _load(folder, "tiny.gguf", dtype = torch.bfloat16)
    assert gp.is_gguf_packed_model(packed)
    assert not os.path.exists(folder / "model.safetensors")
    lora = peft.get_peft_model(
        packed,
        peft.LoraConfig(
            r = 4, lora_alpha = 16, target_modules = ["linear"], target_parameters = _EXPERT_STACKS
        ),
    )
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, param in lora.named_parameters():
            if "lora_" in name:
                param.copy_(torch.randn(param.shape, generator = generator) * 0.05)
    # The oracle: the same adapter on the densified model, merged in float32.
    oracle = copy.deepcopy(lora)
    assert gp.densify_gguf_packed_model(oracle, dtype = torch.float32) > 0
    oracle = oracle.float()
    base = {
        k.replace("base_model.model.", "").replace(".base_layer", ""): v.detach().clone()
        for k, v in oracle.state_dict().items()
        if "lora_" not in k
    }
    merged = oracle.merge_and_unload().eval()
    return dict(
        folder = folder,
        lora = lora,
        base = base,
        merged = merged,
        want = {k: v.detach().clone() for k, v in merged.state_dict().items()},
    )


@pytest.fixture
def cpu_merge(monkeypatch):
    # The suite's CUDA spoof says DEVICE_TYPE == "cuda"; the merge's T4 probe would then initialise CUDA.
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **k: "NVIDIA A100-SPOOFED")


def _read(folder):
    from safetensors.torch import load_file

    tensors = {}
    for name in os.listdir(folder):
        if name.endswith(".safetensors"):
            tensors.update(load_file(os.path.join(folder, name)))
    return tensors


def _assert_merged(case, folder):
    got, want, base = _read(folder), case["want"], case["base"]
    assert set(got) == set(want), sorted(set(got) ^ set(want))[:10]
    changed = []
    for key, merged in want.items():
        delta = merged - base[key]
        dtype = got[key].dtype
        # The dense base is written in the compute dtype (bfloat16; Inkling's float32 modules stay float32) and
        # the delta is added to it in float32: base rounded once, delta added, rounded once.
        value = (base[key].to(dtype).float() + delta).to(dtype).float()
        # One 16-bit ulp of the merged value, plus the float32 rounding of B @ A (another summation order).
        spacing = torch.ldexp(
            torch.ones_like(value), torch.frexp(value.abs().clamp_min(1e-30))[1] - 8
        )
        rounding = (
            12 * torch.finfo(torch.float32).eps * float((base[key].abs() + delta.abs()).max())
        )
        tol = spacing + rounding
        err = (got[key].float() - value).abs() / tol
        assert float(err.max()) <= 1.0, (key, float(err.max()))
        if torch.any(delta):
            # A save that drops the adapter is off by |delta|, far outside the tolerance.
            assert float((delta.abs() / tol).max()) > 32, key
            changed.append(key)
    for layer in range(4):
        for stack in _EXPERT_STACKS:
            assert f"model.layers.{layer}.{stack}" in changed, (layer, stack)
    assert any(key.endswith("q_proj.linear.weight") for key in changed)
    assert not list(folder.parent.glob(".unsloth_gguf_dense_base_*"))


def _assert_loads_back(case, folder):
    from transformers import AutoModelForCausalLM

    reloaded = AutoModelForCausalLM.from_pretrained(
        folder, dtype = torch.float32, attn_implementation = "eager"
    ).eval()
    ids = torch.randint(0, 90, (1, 12), generator = torch.Generator().manual_seed(1))
    with torch.no_grad():
        got = reloaded(input_ids = ids).logits
        want = case["merged"](input_ids = ids).logits
    # bfloat16 weights against the float32 merge
    assert float((got - want).abs().max()) <= 0.05 * max(float(want.abs().max()), 1.0)


def test_generic_merged_16bit_save_of_packed_gguf_inkling2(inkling2_case, tmp_path, cpu_merge):
    from unsloth.save import unsloth_generic_save

    out = tmp_path / "merged"
    unsloth_generic_save(inkling2_case["lora"], None, str(out), save_method = "merged_16bit")
    _assert_merged(inkling2_case, out)
    _assert_loads_back(inkling2_case, out)
    assert gp.is_gguf_packed_model(inkling2_case["lora"])


def test_unsloth_save_model_merged_16bit_of_packed_gguf_inkling2(
    inkling2_case, tmp_path, cpu_merge
):
    # The Hub revision / MTP push stages its copy through unsloth_save_model.
    from unsloth.save import unsloth_save_model

    out = tmp_path / "merged"
    unsloth_save_model(inkling2_case["lora"], None, str(out), save_method = "merged_16bit")
    _assert_merged(inkling2_case, out)
