# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Resume AdamW4bit with a separate embedding_learning_rate across embedding_bits, and into AdamWBF16.

Real UnslothTrainer save at step 2, then trainer.train(resume_from_checkpoint = ...) with another precision:
- full finetuning, 32 -> 4 / 8 bits: the embedding state takes the requested precision (it stayed float32);
- trainable token rows + a saved lm_head, 32 <-> 8 bits: one embedding group vs a trailing float32 one
  (it raised a parameter group count ValueError);
- AdamW4bit(embedding_bits = 32) -> AdamWBF16 (it raised the same ValueError).
Restored moments are checked per parameter name against the decoded checkpoint.
"""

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
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[2]))
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, TrainerCallback
from unsloth.optimizers.adamw_4bit import _dequantize_4bit, _dequantize_8bit, _table

out = sys.argv[1]
vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
tok = PreTrainedTokenizerFast(tokenizer_object = Tokenizer(WordLevel(vocab, unk_token = "<unk>")),
                              pad_token = "<pad>", eos_token = "<eos>", unk_token = "<unk>")
g = torch.Generator().manual_seed(0)
rows = Dataset.from_dict({"input_ids": [torch.randint(3, 512, (32,), generator = g).tolist() for _ in range(8)]})


def kind(st):
    return "4" if "m_codes" in st else "8" if "state1" in st else "32" if "exp_avg" in st else "?"


def decoded(st, n, eps):
    if "m_codes" in st:
        return _dequantize_4bit(dict(st), n, _table(), eps)
    if "state1" in st:
        return (_dequantize_8bit(st["state1"], st["absmax1"], st["qmap1"].float()),
                _dequantize_8bit(st["state2"], st["absmax2"], st["qmap2"].float()))
    return st["exp_avg"].reshape(-1).float(), st["exp_avg_sq"].reshape(-1).float()


class Names(TrainerCallback):
    def on_save(self, args, state, control, optimizer = None, model = None, **kw):
        name_of = {id(p): n for n, p in model.named_parameters()}
        with open(os.path.join(args.output_dir, f"checkpoint-{state.global_step}", "names.json"), "w") as f:
            json.dump([[name_of[id(p)] for p in g["params"]] for g in optimizer.param_groups], f)


class Begin(TrainerCallback):
    def on_train_begin(self, args, state, control, optimizer = None, model = None, **kw):
        inner = optimizer
        while hasattr(inner, "optimizer"):
            inner = inner.optimizer
        name_of = {id(p): n for n, p in model.named_parameters()}
        Begin.seen = {
            name_of[id(p)]: ({k: v.clone() if torch.is_tensor(v) else v for k, v in inner.state[p].items()},
                             p.numel(), group["eps"])
            for group in inner.param_groups for p in group["params"] if inner.state.get(p)
        }


def make(output_dir, mode, optim, steps):
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size = 512, hidden_size = 128, intermediate_size = 256, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 64, tie_word_embeddings = False,
    ))
    kw = {}
    if mode == "rows":
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r = 8, lora_alpha = 16, lora_dropout = 0.0, target_modules = ["q_proj", "v_proj"],
            trainable_token_indices = {"embed_tokens": list(range(4, 36))}, modules_to_save = ["lm_head"],
        ))
    if optim == "bf16":
        from unsloth.optimizers import AdamWBF16, prepare_bf16_training
        model = model.to(torch.bfloat16)
        prepare_bf16_training(model)
        kw["optimizer_cls_and_kwargs"] = (AdamWBF16, {"lr": 2e-3, "seed": 0})
        extra = dict(optim = "adamw_torch", bf16 = True)
    else:
        if mode == "bf16":
            model = model.to(torch.bfloat16)
        extra = dict(optim = "adamw_4bit_unsloth", optim_args = f"embedding_bits={optim}",
                     embedding_learning_rate = None if mode == "bf16" else 2e-4, bf16 = mode == "bf16")
    args = unsloth.UnslothTrainingArguments(
        output_dir = output_dir, use_cpu = True, report_to = "none", weight_decay = 0.01, learning_rate = 2e-3,
        per_device_train_batch_size = 2, max_steps = steps, save_steps = 2,
        save_strategy = "steps" if steps == 2 else "no", lr_scheduler_type = "constant", disable_tqdm = True,
        dataloader_num_workers = 0, seed = 0, dataset_kwargs = {"skip_prepare_dataset": True}, fp16 = False,
        **extra,
    )
    return unsloth.UnslothTrainer(model = model, args = args, train_dataset = rows, processing_class = tok,
                                  callbacks = [Names(), Begin()], **kw)


result = {}
for mode, save, resume in json.loads(sys.argv[3]):
    key = f"{mode}:{save}->{resume}"
    ckpt = os.path.join(out, f"w_{mode}_{save}", "checkpoint-2")
    if not os.path.isdir(ckpt):
        make(os.path.dirname(ckpt), mode, save, 2).train()
    saved = torch.load(os.path.join(ckpt, "optimizer.pt"), weights_only = False)
    with open(os.path.join(ckpt, "names.json")) as f:
        names = json.load(f)
    by_name = {n: (saved["state"].get(i), group["eps"])
               for group, ns in zip(saved["param_groups"], names) for i, n in zip(group["params"], ns)}
    trainer = make(os.path.join(out, f"r_{mode}_{save}_{resume}"), mode, resume, 3)
    try:
        trainer.train(resume_from_checkpoint = ckpt)
    except Exception as exc:
        result[key] = f"{type(exc).__name__}: {str(exc)[:160]}"
        continue
    kinds, errs = {}, {}
    for n, (st, numel, eps) in Begin.seen.items():
        m0, v0 = decoded(by_name[n][0], numel, by_name[n][1])
        m1, v1 = decoded(st, numel, eps)
        tag = "emb" if ("embed" in n or "lm_head" in n) else "other"
        kinds.setdefault(tag, set()).add(kind(st))
        err = max(float((m1 - m0).norm() / m0.norm().clamp_min(1e-30)),
                  float((v1 - v0).norm() / v0.norm().clamp_min(1e-30)))
        errs[tag] = max(errs.get(tag, 0.0), err)
    result[key] = {
        "kinds": {k: sorted(v) for k, v in kinds.items()}, "errs": errs, "step": trainer.state.global_step,
        "lrs": sorted({float(group["lr"]) for group in trainer.optimizer.param_groups}), "restored": len(Begin.seen),
    }
print("PROBE " + json.dumps(result))
"""

_CASES = [
    ["full", 32, 4],
    ["full", 32, 8],
    ["rows", 32, 8],
    ["rows", 8, 32],
    ["bf16", 32, "bf16"],
]


def test_resume_embedding_precision_with_embedding_lr(tmp_path):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("UNSLOTH_TP_", "UNSLOTH_PP_", "UNSLOTH_EP_", "UNSLOTH_CP_"))
        and k not in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "UNSLOTH_DISABLE_CPU_FALLBACK")
        and k != "UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS"
    }
    env.update(
        UNSLOTH_FORCE_CPU = "1",
        CUDA_VISIBLE_DEVICES = "",
        WANDB_DISABLED = "true",
        PYTHONPATH = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")])),
    )
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, str(tmp_path), str(_ROOT), json.dumps(_CASES)],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(tmp_path),
        timeout = 1200,
    )
    lines = [l for l in out.stdout.splitlines() if l.startswith("PROBE ")]
    if not lines:
        if "No module named 'unsloth_zoo.cpu'" in out.stderr:
            pytest.skip(reason = "installed unsloth_zoo predates the CPU backend")
        raise AssertionError(out.stdout[-4000:] + out.stderr[-4000:])
    result = json.loads(lines[-1][6:])
    # Requantizing costs at most the target precision's own error; equal or wider precision restores exactly.
    tolerance = {"4": 0.25, "8": 0.05, "32": 1e-6}
    failures = []
    for mode, save, resume in _CASES:
        key = f"{mode}:{save}->{resume}"
        seen = result[key]
        emb = "32" if resume == "bf16" else str(resume)
        ok = (
            isinstance(seen, dict)
            and seen["step"] == 3
            and seen["restored"] > 0
            and seen["kinds"]["emb"] == [emb]
            and seen["errs"]["emb"] <= tolerance[emb]
        )
        if ok and resume == "bf16":
            # 4-bit codes decode to the same float32 moments AdamWBF16 resumes from.
            ok = seen["kinds"]["other"] == ["32"] and seen["errs"]["other"] <= 1e-6
        elif ok:
            ok = seen["lrs"] == [2e-4, 2e-3]
        if not ok:
            failures.append((key, seen))
    assert not failures, failures


_SWITCH_PROBE = r"""
import json, os, sys
import unsloth
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[2]))
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, TrainerCallback
from unsloth.models.portable_resume import _normalize_entry
from unsloth.optimizers import AdamWBF16, prepare_bf16_training

out = sys.argv[1]
vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
tok = PreTrainedTokenizerFast(tokenizer_object = Tokenizer(WordLevel(vocab, unk_token = "<unk>")),
                              pad_token = "<pad>", eos_token = "<eos>", unk_token = "<unk>")
g = torch.Generator().manual_seed(0)
rows = Dataset.from_dict({"input_ids": [torch.randint(3, 512, (32,), generator = g).tolist() for _ in range(8)]})


def moments(st):
    st = _normalize_entry(dict(st))
    return st["exp_avg"].reshape(-1).float().clone(), st["exp_avg_sq"].reshape(-1).float().clone()


class Names(TrainerCallback):
    def on_save(self, args, state, control, optimizer = None, model = None, **kw):
        name_of = {id(p): n for n, p in model.named_parameters()}
        with open(os.path.join(args.output_dir, f"checkpoint-{state.global_step}", "names.json"), "w") as f:
            json.dump([[name_of[id(p)] for p in g["params"]] for g in optimizer.param_groups], f)


class Begin(TrainerCallback):
    def on_train_begin(self, args, state, control, optimizer = None, model = None, **kw):
        inner = optimizer
        while hasattr(inner, "optimizer"):
            inner = inner.optimizer
        name_of = {id(p): n for n, p in model.named_parameters()}
        Begin.kind = type(inner).__name__
        Begin.seen = {name_of[id(p)]: moments(inner.state[p])
                      for group in inner.param_groups for p in group["params"] if inner.state.get(p)}
        Begin.extra = sorted({k for p in inner.state for k in inner.state[p]} - {"exp_avg", "exp_avg_sq", "step",
                             "state1", "state2", "absmax1", "absmax2", "qmap1", "qmap2"})


def make(output_dir, optim, steps):
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size = 512, hidden_size = 128, intermediate_size = 256, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 64, tie_word_embeddings = False,
    )).to(torch.bfloat16)
    if optim == "bf16":
        prepare_bf16_training(model)
        cls = (AdamWBF16, {"lr": 2e-3, "seed": 0})
    elif optim == "bnb8":
        import bitsandbytes as bnb
        cls = (bnb.optim.AdamW8bit, {"lr": 2e-3})
    else:
        from torchao.optim import AdamW8bit
        cls = (AdamW8bit, {"lr": 2e-3})
    args = unsloth.UnslothTrainingArguments(
        output_dir = output_dir, use_cpu = True, report_to = "none", weight_decay = 0.01, learning_rate = 2e-3,
        per_device_train_batch_size = 2, max_steps = steps, save_steps = 2, optim = "adamw_torch", bf16 = True,
        save_strategy = "steps" if steps == 2 else "no", lr_scheduler_type = "constant", disable_tqdm = True,
        dataloader_num_workers = 0, seed = 0, dataset_kwargs = {"skip_prepare_dataset": True}, fp16 = False,
    )
    return unsloth.UnslothTrainer(model = model, args = args, train_dataset = rows, processing_class = tok,
                                  callbacks = [Names(), Begin()], optimizer_cls_and_kwargs = cls)


result = {}
for save, resume in json.loads(sys.argv[3]):
    key = f"{save}->{resume}"
    ckpt = os.path.join(out, f"w_{save}", "checkpoint-2")
    if not os.path.isdir(ckpt):
        make(os.path.dirname(ckpt), save, 2).train()
    saved = torch.load(os.path.join(ckpt, "optimizer.pt"), weights_only = False)
    with open(os.path.join(ckpt, "names.json")) as f:
        names = json.load(f)
    by_name = {n: saved["state"].get(i) for group, ns in zip(saved["param_groups"], names)
               for i, n in zip(group["params"], ns)}
    trainer = make(os.path.join(out, f"r_{save}_{resume}"), resume, 3)
    try:
        trainer.train(resume_from_checkpoint = ckpt)
    except Exception as exc:
        result[key] = f"{type(exc).__name__}: {str(exc)[:160]}"
        continue
    err = 0.0
    for n, (m1, v1) in Begin.seen.items():
        m0, v0 = moments(by_name[n])
        err = max(err, float((m1 - m0).norm() / m0.norm().clamp_min(1e-30)),
                  float((v1 - v0).norm() / v0.norm().clamp_min(1e-30)))
    result[key] = {"optimizer": Begin.kind, "restored": len(Begin.seen), "err": err, "extra": Begin.extra,
                   "step": trainer.state.global_step}
print("PROBE " + json.dumps(result))
"""

# (save, resume, worst relative moment error): float32 targets restore the decoded moments exactly.
_SWITCH_CASES = [["bnb8", "bf16", 1e-6], ["bf16", "bnb8", 0.05], ["tao8", "bf16", 1e-6]]


def test_resume_switches_into_and_out_of_adamw_bf16(tmp_path):
    pytest.importorskip("bitsandbytes")
    pytest.importorskip("torchao.optim")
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
    cases = [[a, b] for a, b, _ in _SWITCH_CASES]
    out = subprocess.run(
        [sys.executable, "-c", _SWITCH_PROBE, str(tmp_path), str(_ROOT), json.dumps(cases)],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(tmp_path),
        timeout = 1200,
    )
    lines = [l for l in out.stdout.splitlines() if l.startswith("PROBE ")]
    if not lines:
        if "No module named 'unsloth_zoo.cpu'" in out.stderr:
            pytest.skip(reason = "installed unsloth_zoo predates the CPU backend")
        raise AssertionError(out.stdout[-4000:] + out.stderr[-4000:])
    result = json.loads(lines[-1][6:])
    failures = []
    for save, resume, tolerance in _SWITCH_CASES:
        seen = result[f"{save}->{resume}"]
        ok = (
            isinstance(seen, dict)
            and seen["step"] == 3
            and seen["restored"] > 0
            and seen["err"] <= tolerance
        )
        if ok and resume != "bf16":
            ok = seen["extra"] == []  # no AdamWBF16 sr_seed left in another optimizer's state
        if not ok:
            failures.append((save, resume, seen))
    assert not failures, failures
