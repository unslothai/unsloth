# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""An ordinary model loads on the CPU without importing any module of unsloth.models, with or without Triton.

The __init__ of unsloth.models needs Triton, so one such import stops every CPU load on a machine without it. With
Triton it puts the GPU trainers into TRL, and DPO / GRPO then train in float16 on a CPU."""

import json
import os
import subprocess
import sys

import pytest
import transformers
from packaging.version import Version

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_SCRIPT = """
import importlib.machinery, importlib.util, json, os, sys
root, folder, kind, triton = sys.argv[1:]
sys.path.insert(0, root)

class NoTriton(importlib.machinery.PathFinder):
    @classmethod
    def find_spec(cls, name, path = None, target = None):
        return None if name.split(".")[0] == "triton" else super().find_spec(name, path, target)

if triton == "no_triton":
    sys.meta_path[sys.meta_path.index(importlib.machinery.PathFinder)] = NoTriton
    assert importlib.util.find_spec("triton") is None
import torch, trl, unsloth
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoConfig, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

assert unsloth.__file__.startswith(root) and unsloth._IS_CPU_BACKEND
before = trl.DPOTrainer.__init__.__module__
config = LlamaConfig(vocab_size = 64, hidden_size = 64, intermediate_size = 64, num_hidden_layers = 1,
                     num_attention_heads = 2, num_key_value_heads = 2, max_position_embeddings = 64)
model = LlamaForCausalLM(config)
vocab = {**{f"w{i}": i for i in range(60)}, "w": 60, "0": 61, "<unk>": 62, "</s>": 63}
words = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
words.pre_tokenizer = pre_tokenizers.Whitespace()
tokenizer = PreTrainedTokenizerFast(tokenizer_object = words, unk_token = "<unk>", eos_token = "</s>", pad_token = "</s>")
load = {}
if kind == "gguf":
    import gguf, numpy as np
    w = gguf.GGUFWriter(os.path.join(folder, "m.gguf"), "llama")
    w.add_context_length(64); w.add_embedding_length(64); w.add_block_count(1); w.add_feed_forward_length(64)
    w.add_head_count(2); w.add_head_count_kv(2); w.add_layer_norm_rms_eps(1e-6); w.add_vocab_size(64)
    w.add_rope_dimension_count(32); w.add_file_type(7)
    w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("llama-bpe"); w.add_token_list(sorted(vocab, key = vocab.get))
    w.add_token_types([1] * 62 + [2, 3]); w.add_token_merges(["w 0"]); w.add_eos_token_id(63); w.add_unk_token_id(62)
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.LLAMA, 1)
    for name, value in model.state_dict().items():
        value = value.numpy().astype(np.float32)
        name = names.get_name(name, try_suffixes = (".weight",))
        if value.ndim == 2 and "blk" in name:
            kept = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name, gguf.quants.quantize(value, kept), raw_dtype = kept)
        else:
            w.add_tensor(name, value)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    load = dict(gguf_file = "m.gguf", gguf_packed = True)
else:
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
model, _ = unsloth.FastLanguageModel.from_pretrained(folder, load_in_4bit = False, max_seq_length = 32, **load)
model = unsloth.FastLanguageModel.get_peft_model(model, r = 4, target_modules = ["q_proj", "v_proj"])
errors = []
try:
    AutoConfig.from_pretrained(os.path.join(folder, "missing"))
except Exception as error:
    errors.append(type(error).__name__)
imported = sorted(name for name in sys.modules if name.split(".")[:2] == ["unsloth", "models"])
args = trl.DPOConfig(output_dir = os.path.join(folder, "out"), max_steps = 1, report_to = "none", per_device_train_batch_size = 2,
                     save_strategy = "no")
rows = Dataset.from_list([dict(prompt = "w1 w2", chosen = " w3 w4", rejected = " w5 w6")] * 4)
trainer = trl.DPOTrainer(model = model, args = args, train_dataset = rows, processing_class = tokenizer)
trainer.train()
print("RESULT " + json.dumps(dict(
    fp16 = bool(trainer.args.fp16), before = before, after = trl.DPOTrainer.__init__.__module__, errors = errors, imported = imported,
    gpu = hasattr(sys.modules.get("unsloth.models"), "FastLlamaModel"),
    packed = any(type(m).__name__ == "UnslothGGUFLinear" for m in model.modules()))))
"""


@pytest.mark.parametrize("triton", ["triton", "no_triton"])
@pytest.mark.parametrize("kind", ["plain", "gguf"])
def test_a_cpu_load_keeps_the_cpu_trainers(tmp_path, kind, triton):
    pytest.importorskip("trl")
    if kind == "gguf":
        pytest.importorskip("gguf")
        if Version(transformers.__version__) < Version("5.18.0"):
            pytest.skip("packed GGUF loads need transformers >= 5.18.0")
    if triton == "triton":
        pytest.importorskip("triton")
    env = dict(os.environ, UNSLOTH_FORCE_CPU = "1", CUDA_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "2")
    run = subprocess.run(
        [sys.executable, "-c", _SCRIPT, _ROOT, str(tmp_path), kind, triton],
        capture_output = True,
        text = True,
        env = env,
        cwd = tmp_path,
        timeout = 900,
    )
    lines = [line for line in run.stdout.splitlines() if line.startswith("RESULT ")]
    assert run.returncode == 0 and lines, run.stdout[-2000:] + run.stderr[-4000:]
    result = json.loads(lines[0][len("RESULT ") :])
    if kind == "plain":
        assert (
            result["imported"] == []
        ), "a CPU load must import unsloth.models only for a model that needs it"
    assert not result["gpu"] and not result["fp16"], result
    assert result["before"] == result["after"]
    assert result["errors"] == ["OSError"]
    assert result["packed"] == (kind == "gguf")


_DEEPSEEK = """
import json, os, sys
root, folder = sys.argv[1:]
sys.path.insert(0, root)
import trl, unsloth
from transformers import AutoConfig

assert unsloth.__file__.startswith(root) and unsloth._IS_CPU_BACKEND
before = trl.DPOTrainer.__init__.__module__
with open(os.path.join(folder, "config.json"), "w") as file:
    json.dump({"model_type": "deepseek_v41"}, file)
assert AutoConfig.from_pretrained(folder).model_type == "deepseek_v41"
assert trl.DPOTrainer.__init__.__module__ == before
assert not hasattr(sys.modules.get("unsloth.models"), "FastLlamaModel")
"""


def test_a_deepseek_v41_config_keeps_the_cpu_trainers(tmp_path):
    pytest.importorskip("trl")
    env = dict(os.environ, UNSLOTH_FORCE_CPU = "1", CUDA_VISIBLE_DEVICES = "")
    run = subprocess.run(
        [sys.executable, "-c", _DEEPSEEK, _ROOT, str(tmp_path)],
        capture_output = True,
        text = True,
        env = env,
        cwd = tmp_path,
        timeout = 600,
    )
    assert run.returncode == 0, run.stderr[-3000:]
