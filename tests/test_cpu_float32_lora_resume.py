# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU backend: get_peft_model(lora_dtype = torch.bfloat16) with an optimizer that cannot round bfloat16 updates
stochastically (AdamW4bit) trains float32 adapters and saves them as float32. A Trainer resume reloads that
checkpoint before it builds the optimizer, so it used to copy the float32 values into the still bfloat16
adapters and round most small updates away. The resumed run now starts from the saved values exactly and
matches the uninterrupted run."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, os, sys
import unsloth
assert unsloth.DEVICE_TYPE == "cpu", unsloth.DEVICE_TYPE
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[2]))
from unsloth import FastLanguageModel
import torch
from safetensors.torch import load_file
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainerCallback, TrainingArguments
from unsloth.optimizers.adamw_4bit import AdamW4bit

out = sys.argv[1]
base = os.path.join(out, "base")
torch.manual_seed(0)
LlamaForCausalLM(LlamaConfig(
    vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 1,
    num_attention_heads = 2, num_key_value_heads = 2, max_position_embeddings = 32,
)).save_pretrained(base)
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
words = Tokenizer(models.WordLevel({f"w{i}": i for i in range(128)}, unk_token = "w0"))
words.pre_tokenizer = pre_tokenizers.Whitespace()
PreTrainedTokenizerFast(tokenizer_object = words, unk_token = "w0", pad_token = "w1", eos_token = "w2").save_pretrained(base)
rows = [{"input_ids": torch.arange(3, 19), "labels": torch.arange(3, 19)} for _ in range(8)]


def lora(model):
    return {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}


class Begin(TrainerCallback):
    state = None

    def on_train_begin(self, args, state, control, model = None, **kwargs):
        Begin.state = lora(model)


def make(output_dir):
    model, _ = FastLanguageModel.from_pretrained(base, dtype = torch.bfloat16, load_in_4bit = False,
                                                 max_seq_length = 32)
    model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 16, target_modules = ["q_proj", "v_proj"],
                                             lora_dtype = torch.bfloat16, random_state = 3407)
    args = TrainingArguments(
        output_dir = output_dir, per_device_train_batch_size = 2, max_steps = 3, learning_rate = 2e-5,
        save_strategy = "steps", save_steps = 1, report_to = "none", use_cpu = True, disable_tqdm = True,
        lr_scheduler_type = "constant", dataloader_num_workers = 0, seed = 3407,
    )
    return Trainer(model = model, args = args, train_dataset = rows, callbacks = [Begin()],
                   optimizer_cls_and_kwargs = (AdamW4bit, {"lr": 2e-5}))


full = make(os.path.join(out, "full"))
adapter_dtypes = sorted({str(p.dtype) for p in full.model.parameters() if p.requires_grad})
full.train()
uninterrupted = lora(full.model)
checkpoint = os.path.join(out, "full", "checkpoint-1")
saved = load_file(os.path.join(checkpoint, "adapter_model.safetensors"))

resumed = make(os.path.join(out, "resume"))
resumed.train(resume_from_checkpoint = checkpoint)
restore = []
for name, value in Begin.state.items():
    key = name.replace(".default", "")
    restore.append((value - saved[key].float()).abs().max().item())
final = [(uninterrupted[n] - v).abs().max().item() for n, v in lora(resumed.model).items()]
print("RESULT " + json.dumps({
    "adapter_dtypes": adapter_dtypes,
    "saved_dtypes": sorted({str(v.dtype) for v in saved.values()}),
    "restore_max": max(restore), "restore_n": len(restore), "final_max": max(final),
}))
"""


def test_float32_lora_checkpoint_resumes_exactly(tmp_path):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("UNSLOTH_TP_", "UNSLOTH_PP_", "UNSLOTH_EP_", "UNSLOTH_CP_"))
        and k not in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update(
        UNSLOTH_FORCE_CPU = "1",
        CUDA_VISIBLE_DEVICES = "",
        WANDB_DISABLED = "true",
        PYTHONPATH = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")])),
    )
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, str(tmp_path), str(_ROOT)],
        env = env,
        cwd = str(tmp_path),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    result = json.loads(lines[-1][7:])
    print(result)
    if result["adapter_dtypes"] != ["torch.bfloat16"]:
        pytest.skip(f"this CPU keeps float32 adapters for lora_dtype = torch.bfloat16: {result}")
    assert result["saved_dtypes"] == ["torch.float32"], result
    assert result["restore_n"] == 4, result
    assert result["restore_max"] == 0.0, result
    assert result["final_max"] == 0.0, result
