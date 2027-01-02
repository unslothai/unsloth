# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU get_peft_model on stacked-expert MoE models keeps the requested layer scope and expert rank."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, re, sys
import torch
import unsloth
from unsloth import FastLanguageModel
from peft import PeftModel
from peft.tuners.lora.layer import ParamWrapper
result = {"device_type": unsloth.DEVICE_TYPE, "cases": {}}
cases = json.loads(sys.argv[2])
for name, kwargs in cases.items():
    model, tok = FastLanguageModel.from_pretrained(sys.argv[1], max_seq_length = 32, dtype = torch.float32,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 4, lora_alpha = 8, lora_dropout = 0,
                                             use_gradient_checkpointing = False, **kwargs)
    linears, experts = [], {}
    for n, m in model.named_modules():
        n = n.replace("base_model.model.", "", 1)
        if isinstance(m, ParamWrapper):
            experts[re.sub(r"(\.base_layer)+", "", n) + "." + m.parameter_name] = int(m.lora_A["default"].weight.shape[0])
        elif hasattr(m, "base_layer") and len(getattr(m, "lora_A", {})):
            linears.append(n)
    folder = f"{sys.argv[1]}-{name}"
    model.save_pretrained(folder)
    base, _ = FastLanguageModel.from_pretrained(sys.argv[1], max_seq_length = 32, dtype = torch.float32,
                                                load_in_4bit = False)
    opened, saved = PeftModel.from_pretrained(base, folder).state_dict(), model.state_dict()
    lora = [k for k in saved if ".lora_" in k]
    assert lora and all(torch.equal(saved[k], opened[k]) for k in lora), f"{name}: another LoRA after opening it"
    result["cases"][name] = {"linears": sorted(linears), "experts": experts}
print("PROBE " + json.dumps(result))
"""


def _run(*args):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_FORCE_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update({"CUDA_VISIBLE_DEVICES": "", "UNSLOTH_FORCE_GPU_PATH": "1", "HF_HUB_OFFLINE": "1"})
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, *args], capture_output = True, text = True, env = env, timeout = 1200
    )
    for line in out.stdout.splitlines():
        if line.startswith("PROBE "):
            return json.loads(line[6:])
    pytest.fail(out.stdout[-2000:] + out.stderr[-4000:])


def _tiny(path, arch):
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    pytest.importorskip("peft.utils.transformers_weight_conversion")
    import torch

    common = dict(
        vocab_size = 128,
        hidden_size = 64,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        num_hidden_layers = 2,
        max_position_embeddings = 64,
        tie_word_embeddings = False,
    )
    if arch == "qwen3_moe":
        config = transformers.Qwen3MoeConfig(
            **common,
            intermediate_size = 64,
            moe_intermediate_size = 32,
            num_experts = 4,
            num_experts_per_tok = 2,
        )
    else:
        config = transformers.MixtralConfig(
            **common, intermediate_size = 32, num_local_experts = 4, num_experts_per_tok = 2
        )
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(config)
    if not any(p.dim() == 3 for n, p in model.named_parameters() if ".experts." in n):
        pytest.skip(reason = "this transformers keeps per-expert Linears")
    model.save_pretrained(path)
    tok = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({f"t{i}": i for i in range(128)}, unk_token = "t0")
    )
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object = tok, unk_token = "t0", pad_token = "t1", eos_token = "t2"
    ).save_pretrained(path)
    return str(path)


_LAYER1_QV = r"model\.layers\.1\.self_attn\.(q_proj|v_proj)"
_QV_MLP = ["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"]


def _probe(tmp_path, arch, cases):
    probe = _run(_tiny(tmp_path / arch, arch), json.dumps(cases))
    if probe["device_type"] != "cpu":
        pytest.skip(reason = f"this host does not select the CPU backend ({probe['device_type']})")
    return probe["cases"]


@pytest.mark.parametrize("arch", ["qwen3_moe", "mixtral"])
def test_layer_scoped_regex_stays_in_that_layer(tmp_path, arch):
    cases = _probe(
        tmp_path,
        arch,
        {
            "layer1": {"target_modules": _LAYER1_QV},
            "every": {"target_modules": r".*\.self_attn\.(q_proj|v_proj)"},
        },
    )
    assert cases["layer1"]["linears"] == [
        "model.layers.1.self_attn.q_proj",
        "model.layers.1.self_attn.v_proj",
    ]
    assert not cases["layer1"]["experts"]
    assert len(cases["every"]["linears"]) == 4


def test_resolved_expert_parameters_keep_layer_scope_and_rank(tmp_path):
    cases = _probe(
        tmp_path,
        "qwen3_moe",
        {
            "layer1": {"target_modules": _QV_MLP, "layers_to_transform": [1]},
            "exclude0": {
                "target_modules": _QV_MLP,
                "exclude_modules": ["model.layers.0.mlp.experts"],
            },
            "plain": {"target_modules": _QV_MLP},
        },
    )
    layer1 = {"model.layers.1.mlp.experts.down_proj", "model.layers.1.mlp.experts.gate_up_proj"}
    assert set(cases["layer1"]["experts"]) == layer1
    assert set(cases["exclude0"]["experts"]) == layer1
    assert len(cases["plain"]["experts"]) == 4
    # One rank-r adapter per stack: gate_up_proj is not doubled by a second fused-target conversion.
    ranks = {rank for case in cases.values() for rank in case["experts"].values()}
    assert len(ranks) == 1, cases


@pytest.mark.parametrize("target", ["all-linear", r".*\.self_attn\.(q_proj|v_proj)"])
def test_a_pattern_is_not_split_into_characters(target):
    pytest.importorskip("peft")
    from types import SimpleNamespace

    from unsloth.import_fixes import _patch_peft_moe_keep_linear_targets

    def convert(
        peft_config,
        model,
        conversions = None,
    ):  # as PEFT 0.19 does
        peft_config.target_modules = set(peft_config.target_modules)

    conversion = SimpleNamespace(convert_peft_config_for_transformers = convert)
    _patch_peft_moe_keep_linear_targets(conversion, preserve_parameter_targets = True)
    config = SimpleNamespace(target_modules = target, target_parameters = None)
    conversion.convert_peft_config_for_transformers(config, SimpleNamespace())
    assert config.target_modules == target
