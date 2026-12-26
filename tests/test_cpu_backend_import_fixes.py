# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_TRL_PROBE = r"""
import importlib.util, json
import unsloth
import trl.import_utils as tiu
flags = {k: v for k, v in vars(tiu).items() if k.startswith("_") and k.endswith("_available")}
trainers = {}
for name in ("DPOTrainer", "GRPOTrainer"):
    try:
        getattr(__import__("trl"), name)
        trainers[name] = "ok"
    except Exception as error:
        trainers[name] = f"{type(error).__name__}: {error}"[:300]
print("PROBE " + json.dumps({
    "device_type": unsloth.DEVICE_TYPE,
    "tuples": sorted(k for k, v in flags.items() if isinstance(v, tuple)),
    "mergekit": [bool(tiu.is_mergekit_available()), importlib.util.find_spec("mergekit") is not None],
    "torchao_guard": bool(getattr(__import__("peft.import_utils", fromlist = ["x"]).is_torchao_available,
                                  "__unsloth_patched__", False)),
    "trainers": trainers,
}))
"""

_INKLING2_PROBE = r"""
import json, sys
import torch
import unsloth
from unsloth import FastLanguageModel
result = {"device_type": unsloth.DEVICE_TYPE}
try:
    model, tok = FastLanguageModel.from_pretrained(sys.argv[1], max_seq_length = 32, dtype = torch.float32,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 4, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"])
    ids = torch.arange(3, 19).unsqueeze(0)
    loss = model(input_ids = ids, labels = ids).loss
    loss.backward()
    result.update(ok = True, loss = float(loss), lora = [n for n, _ in model.named_parameters() if "lora_A" in n])
except Exception as error:
    result.update(ok = False, error = f"{type(error).__name__}: {error}"[:500])
print("PROBE " + json.dumps(result))
"""

_PLAIN_LORA_PROBE = r"""
import json
import torch
import unsloth
from peft import LoraConfig, get_peft_model
result = {"device_type": unsloth.DEVICE_TYPE}
try:
    model = torch.nn.Sequential()
    model.add_module("q_proj", torch.nn.Linear(8, 8, bias = False))
    built = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj"]))
    result.update(ok = True, layer = type(built.base_model.model.q_proj).__name__)
except Exception as error:
    result.update(ok = False, error = f"{type(error).__name__}: {error}"[:500])
dispatcher = getattr(__import__("peft.tuners.lora.model", fromlist = ["x"]), "dispatch_torchao", None)
result["dispatch_guard"] = None if dispatcher is None else bool(getattr(dispatcher, "__unsloth_patched__", False))
print("PROBE " + json.dumps(result))
"""


def _run(probe, *args):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_FORCE_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update({"CUDA_VISIBLE_DEVICES": "", "UNSLOTH_FORCE_GPU_PATH": "1", "HF_HUB_OFFLINE": "1"})
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", probe, *args],
        capture_output = True,
        text = True,
        env = env,
        timeout = 1200,
    )
    for line in out.stdout.splitlines():
        if line.startswith("PROBE "):
            return json.loads(line[6:])
    pytest.fail(out.stdout[-2000:] + out.stderr[-4000:])


def _zoo_cpu_backend():
    try:
        from unsloth_zoo.cpu import loader
    except Exception:
        return None
    return loader


@pytest.mark.skipif(_zoo_cpu_backend() is None, reason = "unsloth_zoo without the CPU backend")
def test_cpu_backend_installs_trl_and_peft_import_fixes():
    pytest.importorskip("trl")
    probe = _run(_TRL_PROBE)
    if probe["device_type"] != "cpu":
        pytest.skip(reason = f"this host does not select the CPU backend ({probe['device_type']})")
    assert probe["tuples"] == [], probe
    assert probe["mergekit"][0] == probe["mergekit"][1], probe
    assert probe["trainers"] == {"DPOTrainer": "ok", "GRPOTrainer": "ok"}, probe
    assert probe["torchao_guard"], probe


@pytest.mark.skipif(_zoo_cpu_backend() is None, reason = "unsloth_zoo without the CPU backend")
def test_cpu_backend_builds_plain_lora_when_torchao_dropped_a_tensor_subclass():
    pytest.importorskip("peft")
    probe = _run(_PLAIN_LORA_PROBE)
    if probe["device_type"] != "cpu":
        pytest.skip(reason = f"this host does not select the CPU backend ({probe['device_type']})")
    assert probe["ok"], probe
    assert probe["layer"] == "Linear", probe
    assert probe["dispatch_guard"] is not False, probe


def _tiny_inkling2_text(path):
    configuration = pytest.importorskip(
        "transformers.models.inkling2_loop.configuration_inkling2_loop"
    )
    tokenizers = pytest.importorskip("tokenizers")
    import torch
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

    config = configuration.Inkling2LoopTextConfig(
        hidden_size = 64,
        num_hidden_layers = 2,
        layer_types = ["hybrid_sliding", "hybrid"],
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        swa_head_dim = 16,
        swa_num_attention_heads = 4,
        swa_num_key_value_heads = 2,
        moe_intermediate_size = 32,
        n_routed_experts = 4,
        n_shared_experts = 0,
        num_experts_per_tok = 2,
        vocab_size = 256,
        unpadded_vocab_size = 256,
        d_rel = 16,
        eos_token_id = 2,
    )
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(config).save_pretrained(path)
    tok = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({f"t{i}": i for i in range(256)}, unk_token = "t0")
    )
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object = tok, unk_token = "t0", pad_token = "t1", eos_token = "t2"
    ).save_pretrained(path)
    return str(path)


@pytest.mark.skipif(_zoo_cpu_backend() is None, reason = "unsloth_zoo without the CPU backend")
def test_cpu_backend_inkling2_lora_targets_the_inner_linears(tmp_path):
    model_dir = _tiny_inkling2_text(tmp_path / "inkling2")
    probe = _run(_INKLING2_PROBE, model_dir)
    if probe["device_type"] != "cpu":
        pytest.skip(reason = f"this host does not select the CPU backend ({probe['device_type']})")
    assert probe["ok"], probe
    lora = probe["lora"]
    for leaf in (
        "q_proj.linear",
        "k_proj.linear",
        "v_proj.linear",
        "o_proj.linear",
        "o_proj.gate_proj",
    ):
        assert any(f"self_attn.{leaf}.lora_A" in n for n in lora), (leaf, lora)
