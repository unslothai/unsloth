# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CPU UnslothTrainer with embedding_learning_rate builds its own grouped optimizer, so Trainer.create_optimizer
skips its bitsandbytes 32-bit embedding override. Under adamw_8bit the trainable embedding must still get FP32
moments, as without embedding_learning_rate and as on the GPU path. Real flow: FastLanguageModel + LoRA with a
trainable embed_tokens + UnslothTrainer on CPU."""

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
sys.path.insert(0, sys.argv[2])
import unsloth
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[2])), unsloth.__file__
from unsloth import FastLanguageModel, UnslothTrainer, UnslothTrainingArguments
import torch, transformers as t, tokenizers
from datasets import Dataset

work = sys.argv[1]
fixture = os.path.join(work, "fixture")
torch.manual_seed(0)
t.Qwen3ForCausalLM(t.Qwen3Config(
    vocab_size = 512, hidden_size = 128, num_hidden_layers = 1, num_attention_heads = 4, num_key_value_heads = 2,
    head_dim = 32, intermediate_size = 256, max_position_embeddings = 128, bos_token_id = 1, eos_token_id = 2,
    pad_token_id = 0, tie_word_embeddings = False, use_cache = False,
)).save_pretrained(fixture)
vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{f"w{i}": i for i in range(4, 512)}}
backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token = "<unk>"))
backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
t.PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", bos_token = "<s>", eos_token = "</s>",
                          unk_token = "<unk>").save_pretrained(fixture)
rows = Dataset.from_list([{"text": f"w{13+i} w31 w122 w{37+i} w57 w{88+i} w98 w{201+i} </s>"} for i in range(8)])

def run(embedding_lr):
    model, tok = FastLanguageModel.from_pretrained(model_name = fixture, max_seq_length = 64, dtype = torch.float32,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 64, lora_alpha = 64,
                                             target_modules = ["q_proj", "v_proj", "embed_tokens"],
                                             use_gradient_checkpointing = False, random_state = 3407)
    args = UnslothTrainingArguments(output_dir = os.path.join(work, str(embedding_lr)), use_cpu = True,
                                    per_device_train_batch_size = 2, max_steps = 1, max_length = 64,
                                    learning_rate = 1e-3, embedding_learning_rate = embedding_lr,
                                    optim = "adamw_8bit", save_strategy = "no", report_to = "none", seed = 3407,
                                    disable_tqdm = True, bf16 = False, fp16 = False)
    trainer = UnslothTrainer(model = model, args = args, train_dataset = rows, processing_class = tok)
    trainer.train()
    opt = trainer.optimizer
    while hasattr(opt, "optimizer"):
        opt = opt.optimizer
    names = {id(p): n for n, p in model.named_parameters()}
    return {names[id(p)]: str(st["state1"].dtype) for p, st in opt.state.items() if st}

lr = None if sys.argv[3] == "None" else float(sys.argv[3])
kinds = run(lr)
import bitsandbytes as bnb
print("OPT", sys.argv[3], kinds, flush = True)
json.dump(kinds, open(os.path.join(work, "results.json"), "w"))
print("PROBE_DONE")
"""


def _run(tmp_path_factory, embedding_lr):
    pytest.importorskip("bitsandbytes")
    pytest.importorskip("trl")
    # One process per run: bitsandbytes' optimizer override registry is process-wide.
    work = tmp_path_factory.mktemp("cpu_embedding_lr_moments")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_FORCE_CPU = "1",
        ACCELERATE_USE_CPU = "true",
        UNSLOTH_CPU_8BIT_OPTIMIZER = "1",
        UNSLOTH_DISABLE_STATISTICS = "1",
        HF_HUB_OFFLINE = "1",
        UNSLOTH_COMPILE_LOCATION = str(work / "compiled"),
        WANDB_DISABLED = "true",
        UNSLOTH_DISABLE_AUTO_UPDATES = "1",
    )
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, str(work), str(_ROOT), embedding_lr],
        env = env,
        capture_output = True,
        text = True,
        timeout = 1500,
    )
    assert proc.returncode == 0 and "PROBE_DONE" in proc.stdout, (
        proc.stdout[-3000:] + proc.stderr[-6000:]
    )
    return json.loads((work / "results.json").read_text())


@pytest.mark.parametrize("embedding_lr", ["None", "0.001", "0.00025"])
def test_trainable_embedding_keeps_fp32_moments(tmp_path_factory, embedding_lr):
    kinds = _run(tmp_path_factory, embedding_lr)
    embeds = {n: k for n, k in kinds.items() if "embed_tokens" in n}
    assert embeds and set(embeds.values()) == {"torch.float32"}, kinds
    # q_proj LoRA A (64 x 128) is above the 4096-element floor and stays 8-bit.
    assert {k for n, k in kinds.items() if "q_proj.lora_A" in n} == {"torch.uint8"}, kinds
