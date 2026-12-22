# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Qualified Linear targets must not also put LoRA on the routed expert stack, on either route."""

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


@pytest.mark.skipif(
    not hasattr(twc, "_resolve_string_target_modules"),
    reason = "PEFT before regex conversion",
)
def test_converted_moe_regex_preserves_per_layer_targets(route):
    config = transformers.Qwen3MoeConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        moe_intermediate_size = 16,
        num_hidden_layers = 3,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        num_experts = 4,
        num_experts_per_tok = 2,
    )
    # \W separators, not dots: PEFT converts regexes with no literal dots.
    regex = (
        r"model\Wlayers\W(?:1\Wmlp\Wexperts\W(gate_proj|up_proj)"
        r"|2\Wmlp\Wexperts\Wdown_proj|1\Wmlp\Wgate|1\Wself_attn\Wq_proj)"
    )
    model = get_peft_model(
        transformers.Qwen3MoeForCausalLM(config),
        LoraConfig(r = 4, lora_alpha = 8, target_modules = regex),
    )
    linears, stacks = _targets(model)
    assert linears == {"model.layers.1.self_attn.q_proj"}
    assert stacks == {
        "model.layers.1.mlp.experts",
        "model.layers.2.mlp.experts",
        "model.layers.1.mlp.gate",
    }
    assert set(model.peft_config["default"].target_parameters) == {
        "model.layers.1.mlp.experts.gate_up_proj",
        "model.layers.2.mlp.experts.down_proj",
        "model.layers.1.mlp.gate.weight",
    }


@pytest.mark.skipif(
    not hasattr(twc, "_resolve_string_target_modules"), reason = "PEFT before regex conversion"
)
def test_shared_only_regex_leaves_no_routed_targets_or_fused_patterns(route):
    regex = r"model\Wlayers\W1\Wmlp\Wshared_experts\W(gate_proj|up_proj|down_proj)"
    model = get_peft_model(_deepseek_v3(), LoraConfig(r = 4, lora_alpha = 8, target_modules = regex))
    linears, stacks = _targets(model)
    assert linears == {
        f"model.layers.1.mlp.shared_experts.{p}" for p in ("gate_proj", "up_proj", "down_proj")
    }
    assert not stacks
    config = model.peft_config["default"]
    assert not config.rank_pattern and not config.alpha_pattern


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
