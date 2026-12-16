# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""embedding_learning_rate also covers a LoRA adapter on the input embedding (lora_embedding_A / _B).

PEFT's Embedding.weight is the frozen base, so neither the getter's weight identity nor the
modules_to_save name ever matched the factors the optimizer steps: they trained at the base rate,
and embedding_learning_rate = 0 did not freeze the lookup."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
peft = pytest.importorskip("peft")


def _lora_llama(
    targets,
    tie = False,
    dora = False,
):
    import torch
    import transformers as t

    torch.manual_seed(0)
    model = t.LlamaForCausalLM(
        t.LlamaConfig(
            vocab_size = 64,
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 1,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            tie_word_embeddings = tie,
        )
    )
    config = peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = targets, use_dora = dora)
    return peft.get_peft_model(model, config)


def _rates(model, optimizer):
    names = {id(p): n for n, p in model.named_parameters()}
    out = {}
    for group in optimizer.param_groups:
        for p in group["params"]:
            out[names[id(p)]] = group["lr"]
    return out


@pytest.mark.parametrize(
    "targets",
    [["q_proj", "v_proj", "model.embed_tokens"], r".*\.(q_proj|v_proj|embed_tokens)$"],
)
@pytest.mark.parametrize("embedding_lr", [0.0, 2e-4])
@pytest.mark.parametrize("ratio", [None, 4.0])
@pytest.mark.parametrize("require_match", [False, True])
def test_gpu_optimizer_groups_give_embedding_lora_factors_the_embedding_rate(
    targets, embedding_lr, ratio, require_match
):
    # require_match is what UnslothTrainer passes when Trainer hands create_optimizer the model: the
    # factors used to match nothing there, so it raised instead of training at the base rate.
    import torch
    from unsloth.trainer import _create_unsloth_optimizer

    model = _lora_llama(targets)
    optimizer = _create_unsloth_optimizer(
        model,
        torch.optim.AdamW,
        {"lr": 2e-3},
        embedding_lr = embedding_lr,
        require_embedding_match = require_match,
        loraplus_lr_ratio = ratio,
    )
    rates = _rates(model, optimizer)
    assert set(rates) == {n for n, p in model.named_parameters() if p.requires_grad}
    factors = {n: lr for n, lr in rates.items() if ".lora_embedding_" in n}
    assert len(factors) == 2, rates
    assert set(factors.values()) == {embedding_lr}, factors
    for name, lr in rates.items():
        if ".lora_A." in name:
            assert lr == 2e-3, (name, lr)
        elif ".lora_B." in name:
            assert lr == 2e-3 * (ratio or 1.0), (name, lr)


def test_gpu_optimizer_groups_give_embedding_dora_magnitude_the_embedding_rate():
    # DoRA's magnitude also scales the lookup, so embedding_learning_rate = 0 must freeze it too.
    import torch
    from unsloth.trainer import _create_unsloth_optimizer

    model = _lora_llama(["q_proj", "v_proj", "model.embed_tokens"], dora = True)
    optimizer = _create_unsloth_optimizer(
        model, torch.optim.AdamW, {"lr": 2e-3}, embedding_lr = 0.0, loraplus_lr_ratio = 4.0
    )
    rates = _rates(model, optimizer)
    embed = {n: lr for n, lr in rates.items() if ".embed_tokens." in n}
    assert len(embed) == 3 and set(embed.values()) == {0.0}, embed
    assert {lr for n, lr in rates.items() if "q_proj.lora_magnitude_vector" in n} == {2e-3}


def test_gpu_optimizer_groups_leave_embedding_lora_alone_without_embedding_rate():
    import torch
    from unsloth.trainer import _create_unsloth_optimizer

    model = _lora_llama(["q_proj", "v_proj", "model.embed_tokens"])
    optimizer = _create_unsloth_optimizer(
        model, torch.optim.AdamW, {"lr": 2e-3}, embedding_lr = None, loraplus_lr_ratio = 4.0
    )
    rates = _rates(model, optimizer)
    assert {lr for n, lr in rates.items() if ".lora_embedding_" in n} == {2e-3}


def test_gpu_optimizer_groups_resume_a_checkpoint_saved_before_the_split(tmp_path):
    # A checkpoint from before this change had both factors in the base-rate group (no marker): its
    # moments must land on the same parameters, and the scheduler-free lr on the new rates.
    import torch
    from unsloth.trainer import _create_unsloth_optimizer

    model = _lora_llama(["q_proj", "v_proj", "model.embed_tokens"])
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    old = torch.optim.AdamW(
        [{"params": [p for _, p in trainable], "lr": 2e-3, "weight_decay": 0.0}]
    )
    for p in old.param_groups[0]["params"]:
        p.grad = torch.randn_like(p)
    old.step()
    moments = {n: old.state[p]["exp_avg"].clone() for n, p in trainable}
    saved = old.state_dict()

    optimizer = _create_unsloth_optimizer(model, torch.optim.AdamW, {"lr": 2e-3}, embedding_lr = 0.0)
    optimizer.load_state_dict(saved)
    names = {id(p): n for n, p in model.named_parameters()}
    for group in optimizer.param_groups:
        for p in group["params"]:
            torch.testing.assert_close(optimizer.state[p]["exp_avg"], moments[names[id(p)]])
    rates = _rates(model, optimizer)
    assert {lr for n, lr in rates.items() if ".lora_embedding_" in n} == {0.0}


_PROBE = r"""
import json, os, sys
sys.path.insert(0, sys.argv[2])
import unsloth
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[2])), unsloth.__file__
from unsloth import FastLanguageModel, UnslothTrainer, UnslothTrainingArguments
import torch, transformers as t, tokenizers
from datasets import Dataset

work, embedding_lr = sys.argv[1], json.loads(sys.argv[3])
fixture = os.path.join(work, "fixture")
torch.manual_seed(0)
t.LlamaForCausalLM(t.LlamaConfig(
    vocab_size = 512, hidden_size = 128, num_hidden_layers = 1, num_attention_heads = 4, num_key_value_heads = 2,
    intermediate_size = 256, max_position_embeddings = 128, bos_token_id = 1, eos_token_id = 2,
    pad_token_id = 0, tie_word_embeddings = False, use_cache = False,
)).save_pretrained(fixture)
vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{f"w{i}": i for i in range(4, 512)}}
backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token = "<unk>"))
backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
t.PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", bos_token = "<s>", eos_token = "</s>",
                          unk_token = "<unk>").save_pretrained(fixture)
rows = Dataset.from_list([{"text": f"w{13+i} w31 w122 w{37+i} w57 w{88+i} w98 w{201+i} </s>"} for i in range(8)])
args = UnslothTrainingArguments(output_dir = os.path.join(work, "out"), use_cpu = True,
                                per_device_train_batch_size = 2, max_steps = 2, max_length = 64,
                                learning_rate = 2e-3, embedding_learning_rate = embedding_lr, loraplus_lr_ratio = 4,
                                optim = "adamw_torch", lr_scheduler_type = "constant",
                                save_strategy = "no", report_to = "none", seed = 3407,
                                disable_tqdm = True, bf16 = False, fp16 = False)
model, tok = FastLanguageModel.from_pretrained(model_name = fixture, max_seq_length = 64, dtype = torch.float32,
                                               load_in_4bit = False)
model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 16,
                                         target_modules = ["q_proj", "v_proj", "model.embed_tokens"],
                                         use_gradient_checkpointing = False, random_state = 3407)
trainer = UnslothTrainer(model = model, args = args, train_dataset = rows, processing_class = tok)
names = {id(p): n for n, p in model.named_parameters()}
embed = model.get_input_embeddings()
ids = torch.arange(512)
with torch.no_grad():
    before = embed(ids).clone()
trainer.train()
with torch.no_grad():
    after = embed(ids)
out = {"lr": {}, "lookup_delta": (after - before).abs().max().item()}
for group in trainer.optimizer.param_groups:
    for p in group["params"]:
        out["lr"][names[id(p)]] = group["lr"]
json.dump(out, open(os.path.join(work, "results.json"), "w"))
print("PROBE_DONE")
"""


@pytest.mark.parametrize("embedding_lr", [0.0, 2e-4])
def test_cpu_trainer_gives_embedding_lora_factors_the_embedding_rate(tmp_path, embedding_lr):
    probe = tmp_path / "probe.py"
    probe.write_text(_PROBE)
    pytest.importorskip("trl")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_FORCE_CPU = "1",
        ACCELERATE_USE_CPU = "true",
        UNSLOTH_DISABLE_STATISTICS = "1",
        HF_HUB_OFFLINE = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
        WANDB_DISABLED = "true",
        UNSLOTH_DISABLE_AUTO_UPDATES = "1",
    )
    run = subprocess.run(
        [sys.executable, str(probe), str(tmp_path), str(_ROOT), json.dumps(embedding_lr)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 1500,
    )
    assert run.returncode == 0 and "PROBE_DONE" in run.stdout, (
        run.stdout[-3000:] + run.stderr[-6000:]
    )
    out = json.loads((tmp_path / "results.json").read_text())
    factors = {n: lr for n, lr in out["lr"].items() if ".lora_embedding_" in n}
    assert len(factors) == 2, out["lr"]
    assert set(factors.values()) == {embedding_lr}, factors
    assert {lr for n, lr in out["lr"].items() if ".lora_B." in n} == {8e-3}
    assert {lr for n, lr in out["lr"].items() if ".lora_A." in n} == {2e-3}
    if embedding_lr == 0.0:
        assert out["lookup_delta"] == 0.0, out["lookup_delta"]
    else:
        assert out["lookup_delta"] > 0.0
