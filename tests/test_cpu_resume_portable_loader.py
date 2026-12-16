# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU backend: a plain Trainer resume goes through the layout-portable optimizer loader, like the GPU Trainer.
- AdamW4bit's packed 4-bit moments resumed by torch AdamW are decoded (they reached torch as codes, so the first
  step failed with KeyError: 'exp_avg').
- A tensor parallel checkpoint's name-keyed optimizer.pt, whose groups are split by tensor type and do not match
  the CPU Trainer's, loads by parameter name (torch's positional load refused the group sizes)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, os, shutil, sys
import unsloth
assert unsloth.DEVICE_TYPE == "cpu", unsloth.DEVICE_TYPE
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[2]))
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainerCallback, TrainingArguments
from unsloth.optimizers.adamw_4bit import AdamW4bit, _dequantize_4bit, _table

out = sys.argv[1]
rows = [{"input_ids": torch.arange(3, 19), "labels": torch.arange(3, 19)} for _ in range(8)]


def make(output_dir, callbacks = (), adamw_4bit = False):
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2, max_position_embeddings = 32,
    ))
    args = TrainingArguments(
        output_dir = output_dir, per_device_train_batch_size = 2, max_steps = 2, learning_rate = 1e-3,
        save_strategy = "steps", save_steps = 1, report_to = "none", use_cpu = True, disable_tqdm = True,
        lr_scheduler_type = "constant", optim = "adamw_torch", dataloader_num_workers = 0,
        adam_epsilon = 1e-5,
    )
    extra = {"optimizer_cls_and_kwargs": (AdamW4bit, {"lr": 1e-3, "eps": 1e-5})} if adamw_4bit else {}
    return Trainer(model = model, args = args, train_dataset = rows, callbacks = list(callbacks), **extra)


def decoded(state, eps = 1e-5):
    if "m_codes" in state:
        return _dequantize_4bit(dict(state), state["m_codes"].numel() * 2, _table(), eps)
    return state["exp_avg"].reshape(-1), state["exp_avg_sq"].reshape(-1)


# 1. AdamW4bit checkpoint (positional) resumed by torch AdamW.
make(os.path.join(out, "q4"), adamw_4bit = True).train()
q4 = os.path.join(out, "q4", "checkpoint-1")
saved_q4 = torch.load(os.path.join(q4, "optimizer.pt"), weights_only = False)
packed = sum("m_codes" in s for s in saved_q4["state"].values())

# 2. A tensor parallel style name-keyed optimizer.pt, its groups split [1, rest] (the CPU Trainer has its own).
writer = make(os.path.join(out, "torch"))
writer.train()
plain = os.path.join(out, "torch", "checkpoint-1")
saved = torch.load(os.path.join(plain, "optimizer.pt"), weights_only = False)
order = [i for g in saved["param_groups"] for i in g["params"]]
live_order = [p for g in writer.optimizer.param_groups for p in g["params"]]
name_of = {id(p): n for n, p in writer.model.named_parameters()}
by_index = {i: name_of[id(p)] for i, p in zip(order, live_order)}
hyper = {k: v for k, v in saved["param_groups"][0].items() if k != "params"}
flat = [by_index[i] for i in order]
named = {
    "state": {by_index[i]: s for i, s in saved["state"].items()},
    "param_groups": [dict(hyper, params = flat[:1]), dict(hyper, params = flat[1:])],
}
tp = os.path.join(out, "tp_named")
shutil.copytree(plain, tp)
os.makedirs(os.path.join(tp, "unsloth_tp"))
torch.save(named, os.path.join(tp, "optimizer.pt"))

result = {"packed": packed, "named_groups": [len(g["params"]) for g in named["param_groups"]]}
for case, ckpt, want in (("q4_to_torch", q4, saved_q4), ("tp_named", tp, named), ("plain", plain, saved)):
    seen = {}

    class Probe(TrainerCallback):
        def on_train_begin(self, args, state, control, optimizer = None, model = None, **kw):
            live = [p for g in optimizer.param_groups for p in g["params"]]
            names_live = {id(p): n for n, p in model.named_parameters()}
            if case == "tp_named":
                saved_of = {id(p): want["state"][names_live[id(p)]] for p in live}
            else:
                ids = [i for g in want["param_groups"] for i in g["params"]]
                saved_of = {id(p): want["state"][i] for p, i in zip(live, ids)}
            ok = 0
            for p in live:
                st = optimizer.state.get(p, {})
                if "exp_avg" not in st:
                    continue
                m, v = decoded(saved_of[id(p)])
                ok += torch.equal(st["exp_avg"].reshape(-1), m) and torch.equal(st["exp_avg_sq"].reshape(-1), v)
            seen["restored"] = [ok, len(live)]

        def on_step_end(self, args, state, control, optimizer = None, **kw):
            seen["steps"] = sorted({int(v["step"]) for v in optimizer.state.values()})

    trainer = make(os.path.join(out, "read_" + case), [Probe()])
    try:
        trainer.train(resume_from_checkpoint = ckpt)
        result[case] = seen
    except Exception as exc:
        result[case] = repr(exc)[:200]
print("PROBE " + json.dumps(result))
"""


def test_cpu_resume_uses_the_portable_loader(tmp_path):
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
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, str(tmp_path), str(_ROOT)],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(tmp_path),
        timeout = 1200,
    )
    lines = [l for l in out.stdout.splitlines() if l.startswith("PROBE ")]
    if not lines:
        if "unsloth_zoo" in out.stderr and "cpu" in out.stderr and "No module" in out.stderr:
            pytest.skip(reason = "installed unsloth_zoo predates the CPU backend")
        raise AssertionError(out.stdout[-4000:] + out.stderr[-4000:])
    result = json.loads(lines[-1][6:])
    assert result["packed"] > 0, result
    assert result["named_groups"][0] == 1, result
    # Every moment restored bit equal to the saved (decoded) one, and the resumed step runs.
    for case in ("q4_to_torch", "tp_named", "plain"):
        assert isinstance(result[case], dict), result
        ok, total = result[case]["restored"]
        assert ok == total and total > 0, result
        assert result[case]["steps"] == [2], result
