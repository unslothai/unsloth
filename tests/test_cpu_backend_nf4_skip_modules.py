# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""The CPU backend's NF4 load keeps the same modules out of 4-bit as the GPU loaders: SKIP_QUANTIZATION_MODULES plus
the per-architecture list (Qwen4 hyper-connections), and a caller's llm_int8_skip_modules. They stay in the bfloat16
asked for, or in float32 on a CPU without native bfloat16 (unsloth-zoo#4146)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
HYPER = ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight")

_PROBE = r"""
import json, sys
import torch
how, model_dir = sys.argv[1], sys.argv[2]
import unsloth
from unsloth import FastLanguageModel
kw = {}
if how == "user_skip":
    from transformers import BitsAndBytesConfig
    kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_quant_type = "nf4",
                                                   llm_int8_skip_modules = ["lm_head", "down_proj"])
model, tok = FastLanguageModel.from_pretrained(model_dir, max_seq_length = 64, dtype = torch.bfloat16,
                                               load_in_4bit = True, **kw)
from unsloth_zoo.cpu.runtime import cpu_bf16_supported
print("PROBE " + json.dumps({
    "device_type": unsloth.DEVICE_TYPE,
    "native_bf16": cpu_bf16_supported(),
    "nf4": sorted(n for n, m in model.named_modules() if type(m).__name__ == "Linear4bit"),
    "dense": {n: str(m.weight.dtype) for n, m in model.named_modules() if type(m) is torch.nn.Linear},
}))
"""


def _tokenizer(path):
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast

    tok = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({f"t{i}": i for i in range(256)}, unk_token = "t0")
    )
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object = tok, unk_token = "t0", pad_token = "t1", eos_token = "t2"
    ).save_pretrained(path)


def _tiny_qwen4(path):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen4ExpForCausalLM"):
        pytest.skip("transformers without Qwen4-Exp")
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.for_model(
        "qwen4_exp_text",
        vocab_size = 256,
        hidden_size = 128,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 32,
        linear_key_head_dim = 32,
        linear_value_head_dim = 32,
        linear_num_key_heads = 2,
        linear_num_value_heads = 4,
        moe_intermediate_size = 64,
        shared_expert_intermediate_size = 64,
        num_experts = 4,
        num_experts_per_tok = 2,
        hc_count = 2,
        hc_lowrank = 16,
        layer_types = ["linear_attention"],
        max_position_embeddings = 128,
        indexer_n_heads = 2,
        indexer_kv_heads = 1,
        indexer_head_dim = 32,
        indexer_budget = 64,
        indexer_compress_ratio = 4,
    )
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16).save_pretrained(path)
    _tokenizer(path)
    return str(path)


def _tiny_llama(path):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size = 256,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 128,
    )
    torch.manual_seed(0)
    LlamaForCausalLM(cfg).to(torch.bfloat16).save_pretrained(path)
    _tokenizer(path)
    return str(path)


def _run(how, model_dir, native_bf16):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_FORCE_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "UNSLOTH_FORCE_GPU_PATH": "1",
            "HF_HUB_OFFLINE": "1",
            # The tiny weights fit in RAM, which would load 16-bit instead: NF4 is under test.
            "UNSLOTH_CPU_LOAD_IN_4BIT": "1",
            # Decided here, not by the runner's CPU: hosted runners come with and without native bfloat16.
            "UNSLOTH_CPU_BF16": "1" if native_bf16 else "0",
        }
    )
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, how, model_dir],
        capture_output = True,
        text = True,
        env = env,
        timeout = 1200,
    )
    for line in out.stdout.splitlines():
        if line.startswith("PROBE "):
            return json.loads(line[6:])
    pytest.fail(out.stdout[-2000:] + out.stderr[-4000:])


def _zoo_cpu_nf4():
    try:
        from unsloth_zoo.cpu import loader
    except Exception:
        return False
    return loader.cpu_bnb_4bit_supported()


def _zoo_takes_architecture_skip_modules():
    import inspect

    try:
        from unsloth_zoo.cpu import loader
    except Exception:
        return False
    params = inspect.signature(loader.FastCPUModel.from_pretrained).parameters
    return "architecture_skip_modules" in params


def _leaf(name):
    return name.rsplit(".", 1)[-1]


@pytest.mark.skipif(
    not _zoo_cpu_nf4(), reason = "no unsloth_zoo CPU backend or no bitsandbytes CPU NF4"
)
@pytest.mark.skipif(
    not _zoo_takes_architecture_skip_modules(),
    reason = "unsloth_zoo predates the CPU loader's architecture_skip_modules (unsloth-zoo#3565)",
)
@pytest.mark.parametrize("native_bf16", [True, False], ids = ["native_bf16", "no_native_bf16"])
def test_cpu_nf4_load_keeps_architecture_and_caller_skip_modules_dense(tmp_path, native_bf16):
    qwen4 = _tiny_qwen4(tmp_path / "qwen4")
    default = _run("default", qwen4, native_bf16)
    if default["device_type"] != "cpu":
        pytest.skip(f"this host does not select the CPU backend ({default['device_type']})")
    user = _run("user_skip", qwen4, native_bf16)
    kept = "torch.bfloat16" if native_bf16 else "torch.float32"
    for probe in (default, user):
        assert probe["native_bf16"] is native_bf16, probe
        hyper = [n for n in probe["dense"] if _leaf(n) in HYPER]
        # Two hyper-connections per layer (attention, MLP) of three linears each, plus the final mixer's two.
        assert len(hyper) == 8 and all(probe["dense"][n] == kept for n in hyper), probe
        assert not any(_leaf(n) in HYPER for n in probe["nf4"]), probe["nf4"]
        assert "model.layers.0.linear_attn.in_proj_qkv" in probe["nf4"], probe["nf4"]
        assert probe["dense"].get("lm_head") == kept, probe["dense"]
    # The caller's list is kept: down_proj stays dense, while shared_expert_gate (default list only) is NF4.
    assert user["dense"].get("model.layers.0.mlp.shared_expert.down_proj") == kept, user
    assert "model.layers.0.mlp.shared_expert_gate" in user["nf4"], user["nf4"]
    assert "model.layers.0.mlp.shared_expert.down_proj" in default["nf4"], default["nf4"]

    # A model with no architecture entry: every decoder linear is NF4, only lm_head stays dense.
    llama = _run("default", _tiny_llama(tmp_path / "llama"), native_bf16)
    assert set(llama["dense"]) == {"lm_head"}, llama["dense"]
    assert len(llama["nf4"]) == 7, llama["nf4"]
