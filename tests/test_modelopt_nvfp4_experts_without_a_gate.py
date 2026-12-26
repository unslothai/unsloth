# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""ModelOpt NVFP4 checkpoints of models whose experts have no gate (Nemotron-3-Nano: one up and one down stack per layer).
Their experts were left at random numbers with a warning only. Now they are read, and a load that cannot read ModelOpt
experts stops."""

import json
import os

import pytest
import torch

pytest.importorskip("compressed_tensors")
pytest.importorskip("unsloth_zoo.packed_experts")
if not hasattr(torch, "float8_e4m3fn"):
    pytest.skip("needs FP8 tensors", allow_module_level = True)

import transformers

from unsloth_zoo.packed_experts import is_new_packed_expert_param

from unsloth.models import packed_expert_loader as loader
from unsloth.models.loader_utils import check_and_disable_bitsandbytes_loading

from .test_modelopt_nvfp4_loading import _quantize, _ws2, dequant

E, H, I = 4, 64, 32


def _nemotron():
    try:
        from transformers import NemotronHConfig, NemotronHForCausalLM
    except ImportError:
        pytest.skip("this transformers has no Nemotron-H")
    config = NemotronHConfig(
        vocab_size = 96,
        hidden_size = H,
        layers_block_type = ["mlp", "moe"],
        num_hidden_layers = 2,
        intermediate_size = 64,
        moe_intermediate_size = I,
        moe_shared_expert_intermediate_size = I,
        n_routed_experts = E,
        num_experts_per_tok = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = NemotronHForCausalLM(config).to(torch.bfloat16)
    if not any(n.endswith(".mixer.experts.up_proj") for n, _ in model.named_parameters()):
        pytest.skip("this transformers keeps one Linear per expert")
    return model


@pytest.fixture
def checkpoint(tmp_path):
    from safetensors.torch import save_file

    model = _nemotron()
    state, want, linears = {}, {}, []
    for name, value in model.state_dict().items():
        name = name.replace("model.", "backbone.", 1) if name.startswith("model.") else name
        if ".mixer.experts." in name:
            continue
        state[name] = value.contiguous()
        if name.endswith("proj.weight"):
            linears.append(name[: -len(".weight")])
    experts = model.model.layers[1].mixer.experts
    for stack in ("up_proj", "down_proj"):
        want[stack] = []
        for e in range(E):
            # The prediction layers of these repos count from 0 again: same layer number, other experts.
            for prefix, w in (
                ("backbone", getattr(experts, stack).data[e]),
                ("mtp", torch.randn_like(getattr(experts, stack).data[e])),
            ):
                key, scale = f"{prefix}.layers.1.mixer.experts.{e}.{stack}", _ws2([w])
                q = _quantize(w, scale)
                state |= {
                    f"{key}.weight": q["weight"],
                    f"{key}.weight_scale": q["weight_scale"],
                    f"{key}.weight_scale_2": scale.clone(),
                    f"{key}.input_scale": torch.tensor(0.01),
                }
                if prefix == "backbone":
                    want[stack].append(dequant(q["weight"], q["weight_scale"], scale))
    path = str(tmp_path)
    save_file(state, os.path.join(path, "model.safetensors"), metadata = {"format": "pt"})
    model.config.save_pretrained(path)
    quant = {
        "quant_algo": "NVFP4",
        "kv_cache_quant_algo": "FP8",
        "group_size": 16,
        "exclude_modules": ["lm_head", *linears],
    }
    with open(os.path.join(path, "hf_quant_config.json"), "w") as f:
        json.dump({"producer": {"name": "modelopt", "version": "0.29.0"}, "quantization": quant}, f)
    return path, {k: torch.stack(v) for k, v in want.items()}


def _load(path, **kwargs):
    config = transformers.AutoConfig.from_pretrained(path)
    assert (
        check_and_disable_bitsandbytes_loading(config, load_in_4bit = True, model_name = path)[2]
        == "compressed-tensors"
    )
    return transformers.AutoModelForCausalLM.from_pretrained(
        path, config = config, dtype = torch.bfloat16, output_loading_info = True, **kwargs
    )


def _keeps_packed(experts):
    """What this unsloth_zoo and this transformers can: packed stacks, else 16 bit."""
    try:
        from unsloth_zoo.temporary_patches.moe_experts_interface import runs_packed_ungated_experts
    except ImportError:
        return False
    return runs_packed_ungated_experts(experts)


@pytest.mark.parametrize("packed", ("1", "0"))
def test_the_experts_are_the_checkpoints(checkpoint, monkeypatch, packed):
    monkeypatch.setenv("UNSLOTH_PACKED_EXPERTS", packed)
    path, want = checkpoint
    model, info = _load(path)
    assert not info["missing_keys"]
    experts = model.model.layers[1].mixer.experts
    keeps = packed == "1" and _keeps_packed(experts)
    for stack, values in want.items():
        param = getattr(experts, stack)
        assert is_new_packed_expert_param(param) is keeps, stack
        got = param.dequantize(torch.bfloat16) if keeps else param.data
        assert torch.equal(got, values.to(torch.bfloat16)), stack
    assert torch.isfinite(
        model(input_ids = torch.tensor([[1, 2, 3, 4]]), use_cache = False).logits
    ).all()


def test_experts_nobody_can_read_stop_the_load(checkpoint, monkeypatch):
    path, _ = checkpoint
    monkeypatch.setattr(loader, "_plan", lambda *args: None)
    with pytest.raises(RuntimeError, match = "they would be random"):
        _load(path)


def test_offloaded_experts_stop_the_load(checkpoint, monkeypatch):
    path, _ = checkpoint
    monkeypatch.setattr(loader, "_offloads", lambda *args: True)
    with pytest.raises(RuntimeError, match = "they would be random"):
        _load(path)
