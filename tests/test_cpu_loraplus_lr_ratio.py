# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CPU UnslothTrainer honours loraplus_lr_ratio like the GPU trainer: lora_B at lr * ratio."""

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

work, ratio, embedding_lr, custom_lr = sys.argv[1], json.loads(sys.argv[3]), json.loads(sys.argv[4]), json.loads(sys.argv[5])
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

out = {}
try:
    args = UnslothTrainingArguments(output_dir = os.path.join(work, "out"), use_cpu = True,
                                    per_device_train_batch_size = 2, max_steps = 1, max_length = 64,
                                    learning_rate = 1e-3, weight_decay = 0.01, loraplus_lr_ratio = ratio,
                                    embedding_learning_rate = embedding_lr, optim = "adamw_torch", lr_scheduler_type = "constant",
                                    save_strategy = "no", report_to = "none", seed = 3407,
                                    disable_tqdm = True, bf16 = False, fp16 = False)
except Exception as e:
    out["args_error"] = f"{type(e).__name__}: {e}"
else:
    model, tok = FastLanguageModel.from_pretrained(model_name = fixture, max_seq_length = 64, dtype = torch.float32,
                                                   load_in_4bit = False)
    targets = ["q_proj", "v_proj"] + (["embed_tokens"] if embedding_lr is not None else [])
    model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 16, target_modules = targets,
                                             use_gradient_checkpointing = False, random_state = 3407)
    custom = None if custom_lr is None else (torch.optim.AdamW, {"lr": custom_lr})
    trainer = UnslothTrainer(model = model, args = args, train_dataset = rows, processing_class = tok,
                             optimizer_cls_and_kwargs = custom)
    names = {id(p): n for n, p in model.named_parameters()}
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    trainer.train()
    seen = []
    for group in trainer.optimizer.param_groups:
        for p in group["params"]:
            seen.append(names[id(p)])
            out.setdefault("lr", {})[names[id(p)]] = group["lr"]
            out.setdefault("wd", {})[names[id(p)]] = group["weight_decay"]
    out["duplicates"] = len(seen) - len(set(seen))
    out["missing"] = sorted(set(before) - set(seen))
    out["delta"] = {n: (p.detach() - before[n]).abs().max().item() for n, p in model.named_parameters() if n in before}
json.dump(out, open(os.path.join(work, "results.json"), "w"))
print("PROBE_DONE")
"""


def _run(
    tmp_path_factory,
    ratio,
    embedding_lr = None,
    custom_lr = None,
):
    pytest.importorskip("trl")
    work = tmp_path_factory.mktemp("cpu_loraplus")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_FORCE_CPU = "1",
        ACCELERATE_USE_CPU = "true",
        UNSLOTH_DISABLE_STATISTICS = "1",
        HF_HUB_OFFLINE = "1",
        UNSLOTH_COMPILE_LOCATION = str(work / "compiled"),
        WANDB_DISABLED = "true",
        UNSLOTH_DISABLE_AUTO_UPDATES = "1",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _PROBE,
            str(work),
            str(_ROOT),
            json.dumps(ratio),
            json.dumps(embedding_lr),
            json.dumps(custom_lr),
        ],
        env = env,
        capture_output = True,
        text = True,
        timeout = 1500,
    )
    assert proc.returncode == 0 and "PROBE_DONE" in proc.stdout, (
        proc.stdout[-3000:] + proc.stderr[-6000:]
    )
    return json.loads((work / "results.json").read_text())


@pytest.mark.parametrize("embedding_lr", [None, 2e-4])
def test_cpu_loraplus_scales_lora_b_lr(tmp_path_factory, embedding_lr):
    out = _run(tmp_path_factory, 16.0, embedding_lr)
    assert "args_error" not in out, out
    assert out["duplicates"] == 0 and out["missing"] == [], out
    lrs = out["lr"]
    lora_b = {n: lr for n, lr in lrs.items() if ".lora_B." in n}
    lora_a = {n: lr for n, lr in lrs.items() if ".lora_A." in n}
    assert lora_b and all(lr == pytest.approx(1e-3 * 16) for lr in lora_b.values()), lrs
    assert lora_a and all(lr == pytest.approx(1e-3) for lr in lora_a.values()), lrs
    # Weight decay split is kept inside the LoRA+ group, as on GPU.
    assert {out["wd"][n] for n in lora_b} == {0.01}, out["wd"]
    if embedding_lr is not None:
        embeds = {n: lr for n, lr in lrs.items() if "embed_tokens" in n}
        assert embeds and all(lr == pytest.approx(embedding_lr) for lr in embeds.values()), lrs
    # lora_B starts at zero, so Adam's first step moves it by about its lr: 16x the lora_A rate.
    step_b = max(out["delta"][n] for n in lora_b)
    assert 1e-3 * 16 * 0.5 < step_b < 1e-3 * 16 * 1.5, (step_b, out["delta"])


@pytest.mark.parametrize("ratio", [0, -1.0])
def test_cpu_loraplus_rejects_non_positive_ratio(tmp_path_factory, ratio):
    out = _run(tmp_path_factory, ratio)
    assert out.get("args_error", "").startswith("ValueError"), out


def test_cpu_loraplus_uses_custom_optimizer_lr(tmp_path_factory):
    # optimizer_cls_and_kwargs' lr is the base rate, as on GPU; args.learning_rate is 1e-3.
    out = _run(tmp_path_factory, 16.0, custom_lr = 2e-4)
    lrs = out["lr"]
    lora_b = [lr for n, lr in lrs.items() if ".lora_B." in n]
    lora_a = [lr for n, lr in lrs.items() if ".lora_A." in n]
    assert lora_b and all(lr == pytest.approx(2e-4 * 16) for lr in lora_b), lrs
    assert lora_a and all(lr == pytest.approx(2e-4) for lr in lora_a), lrs
