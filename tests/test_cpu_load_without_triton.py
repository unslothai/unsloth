# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""A CPU load needs no Triton and leaves the GPU model package alone, also for a compressed-tensors checkpoint."""

import json
import os
import subprocess
import sys
from importlib.metadata import version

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
from transformers import (LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast, Qwen3MoeConfig,
                          Qwen3MoeForCausalLM)

assert unsloth.__file__.startswith(root) and unsloth._IS_CPU_BACKEND
torch.manual_seed(0)
config = LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
                     num_attention_heads = 2, num_key_value_heads = 2)
model = LlamaForCausalLM(config)
if kind == "fp8 experts":
    model = Qwen3MoeForCausalLM(Qwen3MoeConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, moe_intermediate_size = 16, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2, head_dim = 16, num_experts = 4, num_experts_per_tok = 2))
want = model.model.layers[0].self_attn.o_proj.weight.detach().clone()
model.save_pretrained(folder)
vocab = {**{f"w{i}": i for i in range(62)}, "<unk>": 62, "</s>": 63}
PreTrainedTokenizerFast(tokenizer_object = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>")),
                        unk_token = "<unk>", eos_token = "</s>", pad_token = "</s>").save_pretrained(folder)
if kind != "plain":
    from _nvfp4_fixtures import _FP8_W, fp8_channel_tensors
    from safetensors.torch import load_file, save_file
    file = os.path.join(folder, "model.safetensors")
    state = load_file(file)
    for name in [n for n in state if n.endswith("_proj.weight")]:
        state[name], state[name + "_scale"] = fp8_channel_tensors(state[name])
    name = "model.layers.0.self_attn.o_proj.weight"
    want = state[name].float() * state[name + "_scale"].float()
    save_file(state, file, metadata = {"format": "pt"})
    path = os.path.join(folder, "config.json")
    saved = json.load(open(path))
    saved["quantization_config"] = {
        "config_groups": {"group_0": {"targets": ["Linear", "re:.*experts.*_proj$"], "weights": _FP8_W}},
        "format": "float-quantized", "ignore": ["lm_head"], "quant_method": "compressed-tensors",
        "quantization_status": "compressed"}
    json.dump(saved, open(path, "w"))
if kind == "fp8 plain transformers":
    model = LlamaForCausalLM.from_pretrained(folder)
    model(torch.tensor([[1, 2, 3]]))
    assert "unsloth.models" not in sys.modules
else:
    model, _ = unsloth.FastLanguageModel.from_pretrained(folder, load_in_4bit = False, max_seq_length = 32)
if kind == "fp8 experts":
    model.save_pretrained(folder + "/saved")
    saved = load_file(folder + "/saved/model.safetensors")
    assert saved.keys() == {name for name in state if not name.endswith("_scale")}, sorted(saved)
    for name, value in saved.items():
        dense = state[name].float() * state[name + "_scale"].float() if name + "_scale" in state else state[name]
        assert torch.allclose(value.float(), dense.float(), rtol = 2**-7, atol = 1e-6), name
got = model.model.layers[0].self_attn.o_proj.weight.float()
package = sys.modules.get("unsloth.models")
print("RESULT " + json.dumps({"close": torch.allclose(got, want.float(), rtol = 2**-7, atol = 1e-6),
                              "package": package is not None, "gpu": hasattr(package, "FastLlamaModel")}))
"""


@pytest.mark.parametrize("kind", ["plain", "fp8", "fp8 experts", "fp8 plain transformers"])
def test_a_cpu_load_needs_no_triton(tmp_path, kind):
    if kind != "plain":
        pytest.importorskip("compressed_tensors")
    if kind == "fp8 experts" and int(version("transformers").split(".")[0]) < 5:
        pytest.skip("transformers 4 loads one Linear per expert")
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


_HUB_SCRIPT = """
import importlib.machinery, importlib.util, json, os, sys, tempfile
from pathlib import Path
root = sys.argv[1]
sys.path[:0] = [root, os.path.join(root, "tests")]
from _shared.fake_hub import hub_for_this_process
hub, home = hub_for_this_process()

class NoTriton(importlib.machinery.PathFinder):
    @classmethod
    def find_spec(cls, name, path = None, target = None):
        return None if name.split(".")[0] == "triton" else super().find_spec(name, path, target)

sys.meta_path[sys.meta_path.index(importlib.machinery.PathFinder)] = NoTriton
import torch, unsloth
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer, models
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from unsloth import _cpu_init, _gguf_load

def files(*saved):
    with tempfile.TemporaryDirectory() as folder:
        for item in saved:
            item.save_pretrained(folder)
        return {p.name: p.read_bytes() for p in Path(folder).iterdir() if p.is_file()}

base = LlamaForCausalLM(LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64,
                                    num_hidden_layers = 1, num_attention_heads = 2, num_key_value_heads = 2))
vocab = {**{f"w{i}": i for i in range(62)}, "<unk>": 62, "</s>": 63}
tokenizer = PreTrainedTokenizerFast(tokenizer_object = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>")),
                                    unk_token = "<unk>", eos_token = "</s>", pad_token = "</s>")
hub.commit("org/base", {**files(base, tokenizer), "m.gguf": b"x"})
lora = get_peft_model(base, LoraConfig(r = 2, target_modules = ["q_proj"], task_type = "CAUSAL_LM"))
lora.peft_config["default"].base_model_name_or_path = "org/base"
for name, param in lora.named_parameters():
    if "lora_" in name:
        torch.nn.init.constant_(param, 3.0)
hub.commit("org/lora", {**files(lora), _gguf_load.ADAPTER_GGUF_RECORD: b'{"gguf_file": "m.gguf"}'})
model, _ = unsloth.FastLanguageModel.from_pretrained("org/lora", load_in_4bit = False, max_seq_length = 32)
packed = _cpu_init._gguf_packed_module()
print("RESULT " + json.dumps({
    "lora": sorted({p.flatten()[0].item() for n, p in model.named_parameters() if "lora_" in n}),
    "record": _gguf_load.adapter_gguf_load_kwargs("org/lora"),
    "gguf": os.path.basename(packed._gguf_first_shard("org/base", "m.gguf", {})),
    "gpu loader": "unsloth.models.loader_utils" in sys.modules,
}))
"""


def test_a_hub_lora_on_a_cpu_needs_no_triton():
    env = dict(os.environ, UNSLOTH_FORCE_CPU = "1", CUDA_VISIBLE_DEVICES = "")
    run = subprocess.run(
        [sys.executable, "-c", _HUB_SCRIPT, _ROOT],
        capture_output = True,
        text = True,
        env = env,
        timeout = 600,
    )
    lines = [line for line in run.stdout.splitlines() if line.startswith("RESULT ")]
    assert run.returncode == 0 and lines, run.stderr[-3000:]
    result = json.loads(lines[0][len("RESULT ") :])
    assert result["lora"] == [3.0]
    assert result["record"]["gguf_file"] == "m.gguf"
    assert result["gguf"] == "m.gguf"
    assert not result["gpu loader"]


_EXCLUDE_SCRIPT = """
import importlib.machinery, os, sys
sys.path.insert(0, sys.argv[1])

class NoTriton(importlib.machinery.PathFinder):
    @classmethod
    def find_spec(cls, name, path = None, target = None):
        return None if name.split(".")[0] == "triton" else super().find_spec(name, path, target)

sys.meta_path[sys.meta_path.index(importlib.machinery.PathFinder)] = NoTriton
import unsloth
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM

assert unsloth.__file__.startswith(sys.argv[1]) and unsloth._IS_CPU_BACKEND
common = dict(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
              num_attention_heads = 2, num_key_value_heads = 2)
experts = dict(head_dim = 16, moe_intermediate_size = 8, num_experts = 4, num_experts_per_tok = 2)
for kind, more in (("llama", {}), ("qwen3_moe", experts)):
    model = AutoModelForCausalLM.from_config(AutoConfig.for_model(kind, **common, **more))
    targets = ["q_proj", "gate_proj", "up_proj", "down_proj"]
    model = get_peft_model(
        model, LoraConfig(r = 2, target_modules = targets, exclude_modules = r".*\\.mlp(\\..*)?")
    )
    trained = {n.split(".lora_")[0].rsplit(".", 1)[-1] for n, _ in model.named_parameters() if ".lora_" in n}
    assert trained == {"q_proj"}, trained
assert "unsloth.models.llama" not in sys.modules
print("RESULT ok")
"""


def test_exclude_modules_on_a_cpu_needs_no_triton():
    env = dict(os.environ, UNSLOTH_FORCE_CPU = "1", CUDA_VISIBLE_DEVICES = "")
    run = subprocess.run(
        [sys.executable, "-c", _EXCLUDE_SCRIPT, _ROOT],
        capture_output = True,
        text = True,
        env = env,
        timeout = 600,
    )
    assert run.returncode == 0 and "RESULT ok" in run.stdout, run.stderr[-3000:]
