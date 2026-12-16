# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A qualified dense / shared-expert Linear target (mlp.shared_experts.down_proj) must not also put LoRA on the
routed expert stack. The GPU route keeps dotted targets out of PEFT's MoE conversion; the CPU route installs only
the preserve_parameter_targets wrapper (unsloth/_cpu_init.py) and has to match it."""

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
twc = pytest.importorskip("peft.utils.transformers_weight_conversion")

if not hasattr(twc, "convert_peft_config_for_transformers") or not hasattr(
    transformers, "DeepseekV3Config"
):
    pytest.skip(reason = "peft without the transformers v5 MoE conversion", allow_module_level = True)
if int(transformers.__version__.split(".")[0]) < 5:
    pytest.skip(
        reason = "transformers v4 keeps unfused experts, nothing is converted",
        allow_module_level = True,
    )

from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import LoraLayer, ParamWrapper

IMPORT_FIXES = Path(__file__).resolve().parents[1] / "unsloth" / "import_fixes.py"
_PATCHED_ATTRS = (
    "convert_peft_config_for_transformers",
    "_convert_peft_config_moe",
    "build_peft_weight_mapping",
    "_unsloth_moe_target_conversion_patch",
    "_unsloth_weight_converter_compat_patch",
)
_MISSING = object()


@pytest.fixture(params = ["cpu", "gpu"])
def route(request):
    saved = {name: getattr(twc, name, _MISSING) for name in _PATCHED_ATTRS}
    pattern_map = twc._MODEL_TO_CONVERSION_PATTERN
    saved_patterns = dict(pattern_map)
    spec = importlib.util.spec_from_file_location(
        "_unsloth_import_fixes_cpu_qualified", IMPORT_FIXES
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if request.param == "cpu":
        module._patch_peft_moe_keep_linear_targets(twc, preserve_parameter_targets = True)
    else:
        module.patch_peft_weight_converter_compatibility()
    yield request.param
    for name, value in saved.items():
        if value is _MISSING:
            if hasattr(twc, name):
                delattr(twc, name)
        else:
            setattr(twc, name, value)
    pattern_map.clear()
    pattern_map.update(saved_patterns)


def _deepseek_v3():
    torch.manual_seed(0)
    config = transformers.DeepseekV3Config(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 48,
        moe_intermediate_size = 16,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        q_lora_rank = 16,
        kv_lora_rank = 8,
        qk_nope_head_dim = 4,
        qk_rope_head_dim = 4,
        v_head_dim = 8,
        n_routed_experts = 4,
        n_shared_experts = 1,
        n_group = 1,
        topk_group = 1,
        num_experts_per_tok = 2,
        first_k_dense_replace = 1,
        max_position_embeddings = 64,
        use_cache = False,
        attn_implementation = "eager",
        experts_implementation = "eager",
    )
    return transformers.DeepseekV3ForCausalLM(config).eval()


def _targets(model):
    linears, stacks = set(), set()
    for name, module in model.named_modules():
        name = name.replace("base_model.model.", "", 1)
        if isinstance(module, ParamWrapper):
            stacks.add(name.replace(".base_layer", ""))
        elif isinstance(module, LoraLayer):
            linears.add(name)
    return linears, stacks


@pytest.mark.parametrize(
    "target_modules, expected",
    [
        (["mlp.shared_experts.down_proj"], {"model.layers.1.mlp.shared_experts.down_proj"}),
        (
            ["model.layers.1.mlp.shared_experts.down_proj"],
            {"model.layers.1.mlp.shared_experts.down_proj"},
        ),
        (["model.layers.0.mlp.down_proj"], {"model.layers.0.mlp.down_proj"}),
        # The shared gate is its own Linear: no fused gate_up_proj pairing applies to it.
        (["mlp.shared_experts.gate_proj"], {"model.layers.1.mlp.shared_experts.gate_proj"}),
    ],
)
def test_qualified_linear_targets_leave_routed_experts_alone(route, target_modules, expected):
    model = get_peft_model(
        _deepseek_v3(), LoraConfig(r = 4, lora_alpha = 8, target_modules = target_modules)
    )
    linears, stacks = _targets(model)
    assert linears == expected
    assert not stacks


def test_bare_leaf_still_reaches_the_routed_stack(route):
    model = get_peft_model(
        _deepseek_v3(), LoraConfig(r = 4, lora_alpha = 8, target_modules = ["o_proj", "down_proj"])
    )
    linears, stacks = _targets(model)
    assert {
        "model.layers.0.mlp.down_proj",
        "model.layers.1.mlp.shared_experts.down_proj",
    } <= linears
    assert any(name.startswith("model.layers.1.mlp.experts") for name in stacks)


def test_mixed_qualified_and_bare_targets(route):
    model = get_peft_model(
        _deepseek_v3(),
        LoraConfig(r = 4, lora_alpha = 8, target_modules = ["o_proj", "mlp.shared_experts.down_proj"]),
    )
    linears, stacks = _targets(model)
    assert "model.layers.1.mlp.shared_experts.down_proj" in linears
    assert {f"model.layers.{i}.self_attn.o_proj" for i in (0, 1)} <= linears
    assert "model.layers.0.mlp.down_proj" not in linears
    assert not stacks
