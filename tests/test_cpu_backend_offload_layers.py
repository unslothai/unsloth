# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""The CPU backend accepts the GPU loaders' offload_layers (and block_swap_layers) in from_pretrained and
get_peft_model: every layer is already in host RAM, so it is validated and dropped, never handed to the model
constructor (which raised TypeError)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, sys
import torch
model_dir, quant, how = sys.argv[1], sys.argv[2], sys.argv[3]
import unsloth
from unsloth import FastLanguageModel
key, _, value = how.partition("=")
kw = {} if how == "default" else {key: int(value) if value.isdigit() else value}
result = {"device_type": unsloth.DEVICE_TYPE}
try:
    model, tok = FastLanguageModel.from_pretrained(model_dir, max_seq_length = 64, dtype = torch.bfloat16,
                                                   load_in_4bit = quant == "4bit", **kw)
    model = FastLanguageModel.get_peft_model(model, r = 4, target_modules = ["q_proj", "v_proj"], **kw)
    ids = torch.arange(3, 19).unsqueeze(0)
    loss = model(input_ids = ids, labels = ids).loss
    loss.backward()
    result.update(ok = True, loss = float(loss),
                  nf4 = sum(type(m).__name__ == "Linear4bit" for m in model.modules()))
except Exception as error:
    result.update(ok = False, error = f"{type(error).__name__}: {error}"[:500])
print("PROBE " + json.dumps(result))
"""


def _tiny_llama(path):
    pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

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
    tok = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({f"t{i}": i for i in range(256)}, unk_token = "t0")
    )
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object = tok, unk_token = "t0", pad_token = "t1", eos_token = "t2"
    ).save_pretrained(path)
    return str(path)


def _run(model_dir, quant, how):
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
            "UNSLOTH_CPU_LOAD_IN_4BIT": "1",
        }
    )
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, model_dir, quant, how],
        capture_output = True,
        text = True,
        env = env,
        timeout = 1200,
    )
    for line in out.stdout.splitlines():
        if line.startswith("PROBE "):
            return json.loads(line[6:]), out.stdout
    pytest.fail(out.stdout[-2000:] + out.stderr[-4000:])


def _zoo_cpu_backend():
    try:
        from unsloth_zoo.cpu import loader
    except Exception:
        return None
    return loader


@pytest.mark.skipif(_zoo_cpu_backend() is None, reason = "unsloth_zoo without the CPU backend")
@pytest.mark.parametrize("quant", ["bf16", "4bit"])
def test_cpu_backend_accepts_offload_layers(tmp_path, quant):
    if quant == "4bit" and not _zoo_cpu_backend().cpu_bnb_4bit_supported():
        pytest.skip("bitsandbytes 4-bit does not run on this CPU")
    model_dir = _tiny_llama(tmp_path / "llama")
    default, _ = _run(model_dir, quant, "default")
    if default["device_type"] != "cpu":
        pytest.skip(f"this host does not select the CPU backend ({default['device_type']})")
    assert default["ok"], default
    for how in (
        "offload_layers=0",
        "offload_layers=auto",
        "block_swap_layers=0",
        "offload_layers=1",
    ):
        probe, stdout = _run(model_dir, quant, how)
        assert probe["ok"], (how, probe)
        # Same model and step as without the argument.
        assert probe["loss"] == pytest.approx(default["loss"], rel = 1e-5), (how, probe, default)
        assert probe["nf4"] == default["nf4"]
        assert ("is ignored" in stdout) == (how == "offload_layers=1"), stdout
    bad, _ = _run(model_dir, quant, "offload_layers=lots")
    assert not bad["ok"] and bad["error"].startswith("ValueError"), bad
