# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""A CPU load needs no Triton and leaves the GPU model package alone, also for a compressed-tensors checkpoint."""

import json
import os
import subprocess
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_SCRIPT = """
import importlib.machinery, importlib.util, json, os, sys
root, folder, kind = sys.argv[1:]
sys.path[:0] = [root, os.path.join(root, "tests")]

class NoTriton(importlib.machinery.PathFinder):
    @classmethod
    def find_spec(cls, name, path = None, target = None):
        return None if name.split(".")[0] == "triton" else super().find_spec(name, path, target)

sys.meta_path[sys.meta_path.index(importlib.machinery.PathFinder)] = NoTriton
assert importlib.util.find_spec("triton") is None
import torch, unsloth
from tokenizers import Tokenizer, models
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

assert unsloth.__file__.startswith(root) and unsloth._IS_CPU_BACKEND
torch.manual_seed(0)
config = LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
                     num_attention_heads = 2, num_key_value_heads = 2)
model = LlamaForCausalLM(config)
want = model.model.layers[0].mlp.up_proj.weight.detach().clone()
model.save_pretrained(folder)
vocab = {**{f"w{i}": i for i in range(62)}, "<unk>": 62, "</s>": 63}
PreTrainedTokenizerFast(tokenizer_object = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>")),
                        unk_token = "<unk>", eos_token = "</s>", pad_token = "</s>").save_pretrained(folder)
if kind == "fp8":
    from _nvfp4_fixtures import _FP8_W, fp8_channel_tensors
    from safetensors.torch import load_file, save_file
    file = os.path.join(folder, "model.safetensors")
    state = load_file(file)
    for name in [n for n in state if n.endswith("_proj.weight")]:
        state[name], state[name + "_scale"] = fp8_channel_tensors(state[name])
    name = "model.layers.0.mlp.up_proj.weight"
    want = state[name].float() * state[name + "_scale"].float()
    save_file(state, file, metadata = {"format": "pt"})
    path = os.path.join(folder, "config.json")
    saved = json.load(open(path))
    saved["quantization_config"] = {
        "config_groups": {"group_0": {"targets": ["Linear"], "weights": _FP8_W}},
        "format": "float-quantized", "ignore": ["lm_head"], "quant_method": "compressed-tensors",
        "quantization_status": "compressed"}
    json.dump(saved, open(path, "w"))
model, _ = unsloth.FastLanguageModel.from_pretrained(folder, load_in_4bit = False, max_seq_length = 32)
got = model.model.layers[0].mlp.up_proj.weight.float()
package = sys.modules.get("unsloth.models")
print("RESULT " + json.dumps({"close": torch.allclose(got, want.float(), rtol = 2**-7, atol = 1e-6),
                              "package": package is not None, "gpu": hasattr(package, "FastLlamaModel")}))
"""


@pytest.mark.parametrize("kind", ["plain", "fp8"])
def test_a_cpu_load_needs_no_triton(tmp_path, kind):
    if kind == "fp8":
        pytest.importorskip("compressed_tensors")
    env = dict(os.environ, UNSLOTH_FORCE_CPU = "1", CUDA_VISIBLE_DEVICES = "")
    run = subprocess.run(
        [sys.executable, "-c", _SCRIPT, _ROOT, str(tmp_path), kind],
        capture_output = True,
        text = True,
        env = env,
        timeout = 600,
    )
    lines = [line for line in run.stdout.splitlines() if line.startswith("RESULT ")]
    assert run.returncode == 0 and lines, run.stderr[-3000:]
    result = json.loads(lines[0][len("RESULT ") :])
    assert result["close"] and not result["gpu"]
    if kind == "plain":
        assert not result["package"]
