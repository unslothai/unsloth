# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Resume AdamW4bit across embedding_bits 32 <-> 4/8: map each weight's state by parameter, not by group position."""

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
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainerCallback, TrainingArguments
from unsloth.optimizers.adamw_4bit import AdamW4bitFromTrainer, _dequantize_4bit, _dequantize_8bit, _table

out, cases = sys.argv[1], json.loads(sys.argv[3])
rows = [{"input_ids": torch.arange(3, 19), "labels": torch.arange(3, 19)} for _ in range(8)]
EMB = 128 * 64


def make(output_dir, bits, callbacks = ()):
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size = 128, hidden_size = 64, intermediate_size = 96, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2, max_position_embeddings = 32,
        tie_word_embeddings = False,
    ))
    args = TrainingArguments(
        output_dir = output_dir, per_device_train_batch_size = 2, max_steps = 4, learning_rate = 1e-3,
        save_strategy = "steps", save_steps = 2, report_to = "none", use_cpu = True, disable_tqdm = True,
        lr_scheduler_type = "constant", optim = "adamw_torch", dataloader_num_workers = 0, weight_decay = 0.01,
    )
    kwargs = {"lr": 1e-3, "embedding_bits": bits, "embedding_numels": (EMB,)}
    return Trainer(model = model, args = args, train_dataset = rows, callbacks = list(callbacks),
                   optimizer_cls_and_kwargs = (AdamW4bitFromTrainer, kwargs))


def decoded(st, n, eps):
    if "m_codes" in st:
        return _dequantize_4bit(dict(st), n, _table(), eps)
    if "state1" in st:
        return (_dequantize_8bit(st["state1"], st["absmax1"], st["qmap1"].float()),
                _dequantize_8bit(st["state2"], st["absmax2"], st["qmap2"].float()))
    return st["exp_avg"].reshape(-1).float(), st["exp_avg_sq"].reshape(-1).float()


def kind(st):
    return "4" if "m_codes" in st else "8" if "state1" in st else "32" if "exp_avg" in st else "?"


class Names(TrainerCallback):
    def on_save(self, args, state, control, optimizer = None, model = None, **kw):
        name_of = {id(p): n for n, p in model.named_parameters()}
        path = os.path.join(args.output_dir, f"checkpoint-{state.global_step}", "names.json")
        with open(path, "w") as f:
            json.dump([[name_of[id(p)] for p in g["params"]] for g in optimizer.param_groups], f)


result = {}
for bits in sorted({b for pair in cases for b in pair}):
    make(os.path.join(out, f"w{bits}"), bits, [Names()]).train()
for save_bits, resume_bits in cases:
    ckpt = os.path.join(out, f"w{save_bits}", "checkpoint-2")
    saved = torch.load(os.path.join(ckpt, "optimizer.pt"), weights_only = False)
    with open(os.path.join(ckpt, "names.json")) as f:
        names = json.load(f)
    by_name = {n: (saved["state"][i], g["eps"]) for g, ns in zip(saved["param_groups"], names)
               for i, n in zip(g["params"], ns)}
    seen = {}

    class Probe(TrainerCallback):
        def on_train_begin(self, args, state, control, optimizer = None, model = None, **kw):
            if state.global_step != 2:
                return
            name_of = {id(p): n for n, p in model.named_parameters()}
            exact = close = total = 0
            for g in optimizer.param_groups:
                for p in g["params"]:
                    total += 1
                    st, eps = by_name[name_of[id(p)]]
                    m0, v0 = decoded(st, p.numel(), eps)
                    m1, v1 = decoded(optimizer.state[p], p.numel(), g["eps"])
                    exact += torch.equal(m0, m1) and torch.equal(v0, v1)
                    close += bool((m1 - m0).norm() <= 0.25 * m0.norm() and (v1 - v0).norm() <= 0.5 * v0.norm())
            seen["restored"] = [exact, close, total]
            seen["kinds"] = sorted(kind(optimizer.state[p]) for g in optimizer.param_groups for p in g["params"]
                                   if p.numel() == EMB)
            seen["before"] = {n: p.detach().clone() for n, p in model.named_parameters()}

        def on_step_end(self, args, state, control, model = None, **kw):
            if state.global_step == 3:
                seen["moved"] = sum(not torch.equal(p, seen["before"][n]) for n, p in model.named_parameters())

    trainer = make(os.path.join(out, f"r{save_bits}_{resume_bits}"), resume_bits, [Probe()])
    try:
        trainer.train(resume_from_checkpoint = ckpt)
        seen.pop("before")
        seen["groups"] = [len(g["params"]) for g in trainer.optimizer.param_groups]
        seen["saved_groups"] = [len(g["params"]) for g in saved["param_groups"]]
        result[f"{save_bits}->{resume_bits}"] = seen
    except Exception as exc:
        result[f"{save_bits}->{resume_bits}"] = repr(exc)[:300]
print("PROBE " + json.dumps(result))
"""

_CASES = [(32, 4), (4, 32), (32, 8), (8, 32), (4, 8)]


def test_resume_across_embedding_bits(tmp_path):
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
    for save_bits, resume_bits in _CASES:
        seen = result[f"{save_bits}->{resume_bits}"]
        assert isinstance(seen, dict), result
        exact, close, total = seen["restored"]
        assert total == 12 and close == total, result
        if resume_bits == 32:
            assert exact == total, result
        assert seen["moved"] == total, result
        assert seen["kinds"] == [str(resume_bits)] * 2, result
    assert result["32->4"]["saved_groups"] == [7, 3, 2] and result["32->4"]["groups"] == [
        9,
        3,
    ], result


_LR_PROBE = r"""
import json, os, sys
import unsloth
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[2]))
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

out = sys.argv[1]
vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
tok = PreTrainedTokenizerFast(tokenizer_object = Tokenizer(WordLevel(vocab, unk_token = "<unk>")),
                              pad_token = "<pad>", eos_token = "<eos>", unk_token = "<unk>")
rows = Dataset.from_dict({"input_ids": [list(range(3, 19))] * 8})


def make(output_dir, bits, embedding_lr, steps):
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size = 128, hidden_size = 64, intermediate_size = 96, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2, max_position_embeddings = 32,
        tie_word_embeddings = False,
    ))
    args = unsloth.UnslothTrainingArguments(
        output_dir = output_dir, use_cpu = True, report_to = "none", weight_decay = 0.01, learning_rate = 1e-3,
        embedding_learning_rate = embedding_lr, optim = "adamw_4bit_unsloth", optim_args = f"embedding_bits={bits}",
        per_device_train_batch_size = 2, max_steps = steps, save_steps = 4, save_strategy = "steps",
        lr_scheduler_type = "linear", disable_tqdm = True, dataloader_num_workers = 0,
        dataset_kwargs = {"skip_prepare_dataset": True}, bf16 = False, fp16 = False,
    )
    return unsloth.UnslothTrainer(model = model, args = args, train_dataset = rows, processing_class = tok)


make(os.path.join(out, "w"), 32, 1e-4, 4).train()
trainer = make(os.path.join(out, "r"), 8, None, 8)
try:
    trainer.train(resume_from_checkpoint = os.path.join(out, "w", "checkpoint-4"))
    result = [g["initial_lr"] for g in trainer.optimizer.param_groups]
except ValueError as exc:
    result = repr(exc)[:200]
print("PROBE " + json.dumps(result))
"""


def test_resume_refuses_merging_a_separate_embedding_lr(tmp_path):
    # Saved at 32 bits with embedding_learning_rate (lr decayed to 0 at the checkpoint), resumed at 8 bits without
    # it: merging the groups would hand the embedding's base lr to every weight of the decay group.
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
        [sys.executable, "-c", _LR_PROBE, str(tmp_path), str(_ROOT)],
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
    assert isinstance(result, str) and "parameter groups" in result, result


_LORAPLUS_PROBE = r"""
import json, os, sys
import unsloth
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[2]))
import peft
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast, TrainerCallback

out = sys.argv[1]
vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
tok = PreTrainedTokenizerFast(tokenizer_object = Tokenizer(WordLevel(vocab, unk_token = "<unk>")),
                              pad_token = "<pad>", eos_token = "<eos>", unk_token = "<unk>")
rows = Dataset.from_dict({"input_ids": [[3 + (i * 7 + j) % 120 for j in range(16)] for i in range(8)]})
EMB = 128 * 64


def kind(st):
    return 4 if "m_codes" in st else 8 if "state1" in st else 32 if "exp_avg" in st else 0


def make(output_dir, bits, steps, embedding_lr = None, callbacks = ()):
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size = 128, hidden_size = 64, intermediate_size = 96, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2, max_position_embeddings = 32,
        tie_word_embeddings = False,
    ))
    model = peft.get_peft_model(model, peft.LoraConfig(
        r = 8, lora_alpha = 16, target_modules = ["q_proj", "v_proj"], modules_to_save = ["lm_head"],
        init_lora_weights = False,
    ))
    args = unsloth.UnslothTrainingArguments(
        output_dir = output_dir, use_cpu = True, report_to = "none", weight_decay = 0.01, learning_rate = 2e-3,
        loraplus_lr_ratio = 4.0, embedding_learning_rate = embedding_lr,
        optim = "adamw_4bit_unsloth", optim_args = f"embedding_bits={bits}",
        per_device_train_batch_size = 2, max_steps = steps, save_steps = 2, save_strategy = "steps",
        lr_scheduler_type = "constant", disable_tqdm = True, dataloader_num_workers = 0,
        dataset_kwargs = {"skip_prepare_dataset": True}, bf16 = False, fp16 = False,
    )
    return unsloth.UnslothTrainer(model = model, args = args, train_dataset = rows, processing_class = tok,
                                  callbacks = list(callbacks))


class Probe(TrainerCallback):
    def __init__(self):
        self.seen = {}

    def on_train_begin(self, args, state, control, optimizer = None, model = None, **kw):
        inner = getattr(optimizer, "optimizer", optimizer)
        self.seen["kinds"] = sorted(kind(inner.state[p]) for g in inner.param_groups for p in g["params"]
                                    if p.numel() == EMB and p.requires_grad)
        self.seen["state"] = {n: {k: v.clone() for k, v in inner.state[p].items() if torch.is_tensor(v)}
                              for n, p in model.named_parameters() if p in inner.state}

    def on_step_end(self, args, state, control, model = None, **kw):
        if state.global_step == 3:
            self.seen["weights"] = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


make(os.path.join(out, "w"), 32, 2).train()
ckpt = os.path.join(out, "w", "checkpoint-2")
result = {}
for bits in (4, 8):
    probes = {}
    for mode, elr in (("plus", None), ("explicit", 2e-3)):
        probes[mode] = Probe()
        make(os.path.join(out, f"r{bits}{mode}"), bits, 3, elr, [probes[mode]]).train(resume_from_checkpoint = ckpt)
    a, b = probes["plus"].seen, probes["explicit"].seen
    same_state = a["state"].keys() == b["state"].keys() and all(
        a["state"][n].keys() == b["state"][n].keys() and all(torch.equal(a["state"][n][k], b["state"][n][k]) for k in a["state"][n])
        for n in a["state"])
    same_weights = all(torch.equal(a["weights"][n], b["weights"][n]) for n in a["weights"])
    result[bits] = dict(kinds = a["kinds"], reference_kinds = b["kinds"], same_state = same_state, same_weights = same_weights)
print("PROBE " + json.dumps(result))
"""


def test_loraplus_resume_honors_lower_embedding_bits(tmp_path):
    # Saved at 32 bits with loraplus_lr_ratio and no embedding_learning_rate, resumed at 4 / 8 bits. LoRA+ alone
    # already groups the lm_head copy apart at the base LR, so the saved optim_bits=32 group override used to win
    # and kept FP32 moments. The restore must match an explicit, equal embedding_learning_rate bit for bit.
    pytest.importorskip("peft")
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
        [sys.executable, "-c", _LORAPLUS_PROBE, str(tmp_path), str(_ROOT)],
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
    for bits in ("4", "8"):
        seen = result[bits]
        assert seen["kinds"] == seen["reference_kinds"] == [int(bits)], result
        assert seen["same_state"] and seen["same_weights"], result
