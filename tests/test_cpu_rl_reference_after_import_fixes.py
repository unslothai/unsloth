# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU GRPO with beta > 0 must score against the in-memory policy, as the GPU route does. On TRL <= 0.28 with
transformers >= 5.3, trl.GRPOTrainer / RLOOTrainer / DPOTrainer only import after Unsloth's fix_trl_vllm_ascend; the
CPU init used to install its trainer patches before that fix, so the reference patch was skipped and TRL reloaded the
pre-training weights from disk as the reference."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("trl")
pytest.importorskip("datasets")

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import dataclasses, json, sys, tempfile
import torch
import unsloth
from unsloth import FastLanguageModel
assert unsloth.DEVICE_TYPE == "cpu"
import trl
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

V = 128
path = tempfile.mkdtemp()
torch.manual_seed(0)
Qwen3ForCausalLM(Qwen3Config(
    vocab_size = V, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 2,
    num_key_value_heads = 1, head_dim = 16, max_position_embeddings = 128, bos_token_id = 1, eos_token_id = 2,
    pad_token_id = 0,
)).save_pretrained(path)
vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{str(i): i for i in range(4, V)}}
backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
backend.pre_tokenizer = pre_tokenizers.Whitespace()
PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", bos_token = "<s>", eos_token = "</s>",
                        unk_token = "<unk>").save_pretrained(path)

model, tokenizer = FastLanguageModel.from_pretrained(path, dtype = torch.float32, load_in_4bit = False,
                                                     full_finetuning = True, use_gradient_checkpointing = False)
with torch.no_grad():  # stands in for earlier SFT steps
    g = torch.Generator().manual_seed(2)
    for p in model.parameters():
        p.add_(torch.randn(p.shape, generator = g, dtype = p.dtype) * 0.01)
policy = {k: v.detach().clone() for k, v in model.state_dict().items()}
had_warnings = isinstance(getattr(model, "warnings_issued", None), dict)
if not had_warnings:  # TRL <= 0.28 writes into it; not the subject of this test
    model.warnings_issued = {}
dataset = Dataset.from_list([{"prompt": " ".join(str(4 + (i * 7 + j) % 100) for j in range(5))} for i in range(8)])
values = dict(output_dir = tempfile.mkdtemp(), per_device_train_batch_size = 4, num_generations = 2,
              max_completion_length = 4, beta = 0.1, report_to = "none", use_cpu = True, bf16 = False, fp16 = False,
              max_steps = 1, use_vllm = False, disable_tqdm = True)
fields = {f.name for f in dataclasses.fields(trl.GRPOConfig)}
trainer = trl.GRPOTrainer(model = model, reward_funcs = [lambda completions, **kw: [float(len(c)) for c in completions]],
                          args = trl.GRPOConfig(**{k: v for k, v in values.items() if k in fields}),
                          train_dataset = dataset, processing_class = tokenizer)
reference = trainer.ref_model.state_dict()
stale = [k for k, v in policy.items() if not torch.equal(reference[k], v)]
print("PROBE " + json.dumps({"stale": len(stale), "total": len(policy), "first": stale[:1], "had_warnings_issued": had_warnings}))
"""


def test_cpu_grpo_implicit_reference_is_the_in_memory_policy(tmp_path):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK", "UNSLOTH_FORCE_GPU_PATH")
    }
    env.update({"CUDA_VISIBLE_DEVICES": "", "UNSLOTH_FORCE_CPU": "1", "HF_HUB_OFFLINE": "1"})
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    run = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output = True,
        text = True,
        env = env,
        timeout = 900,
        cwd = tmp_path,
    )
    lines = [l for l in run.stdout.splitlines() if l.startswith("PROBE ")]
    assert lines, run.stdout[-2000:] + run.stderr[-4000:]
    result = json.loads(lines[-1][6:])
    assert result["stale"] == 0, (
        f"{result['stale']} of {result['total']} reference tensors are the reloaded checkpoint, not the in-memory "
        f"policy (first {result['first']})"
    )
