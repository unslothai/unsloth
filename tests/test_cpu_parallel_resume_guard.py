# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU backend: a plain resume of a tensor / pipeline / expert parallel checkpoint that holds only per-rank
optimizer shards (unsloth_tp/ or unsloth_ep/, no optimizer.pt) is refused instead of restarting AdamW."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import importlib.machinery, json, os, shutil, sys
if sys.argv[3] == "no_triton":
    class NoTriton(importlib.machinery.PathFinder):
        @classmethod
        def find_spec(cls, name, path = None, target = None):
            return None if name.split(".")[0] == "triton" else super().find_spec(name, path, target)
    sys.meta_path[sys.meta_path.index(importlib.machinery.PathFinder)] = NoTriton
import unsloth
assert unsloth.DEVICE_TYPE == "cpu", unsloth.DEVICE_TYPE
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[2]))
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainerCallback, TrainingArguments

out = sys.argv[1]
rows = [{"input_ids": torch.arange(3, 11), "labels": torch.arange(3, 11)} for _ in range(8)]


def make(output_dir, callbacks = ()):
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size = 32, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2, max_position_embeddings = 32,
    ))
    args = TrainingArguments(
        output_dir = output_dir, per_device_train_batch_size = 2, max_steps = 2, learning_rate = 1e-3,
        save_strategy = "steps", save_steps = 1, report_to = "none", use_cpu = True, disable_tqdm = True,
        lr_scheduler_type = "constant", optim = "adamw_torch", dataloader_num_workers = 0,
    )
    return Trainer(model = model, args = args, train_dataset = rows, callbacks = list(callbacks))


writer = make(os.path.join(out, "write"))
writer.train()
base = os.path.join(out, "write", "checkpoint-1")
names = {id(p): n for n, p in writer.model.named_parameters()}
order = [names[id(p)] for g in writer.optimizer.param_groups for p in g["params"]]
layouts = {}
for name, keep_opt, shard_dir in (
    ("ep_shards", False, "unsloth_ep"),
    ("tp_shards", False, "unsloth_tp"),
    ("ep_portable", "named", "unsloth_ep"),
    ("ep_positional", True, "unsloth_ep"),
    ("plain", True, None),
):
    dst = os.path.join(out, name)
    shutil.copytree(base, dst)
    if not keep_opt:
        os.remove(os.path.join(dst, "optimizer.pt"))
    elif keep_opt == "named":
        # What an expert parallel save writes: optimizer.pt keyed by parameter name.
        path = os.path.join(dst, "optimizer.pt")
        saved = torch.load(path, weights_only = False)
        saved["state"] = {order[i]: v for i, v in saved["state"].items()}
        for group in saved["param_groups"]:
            group["params"] = [order[i] for i in group["params"]]
        torch.save(saved, path)
    if shard_dir:
        os.makedirs(os.path.join(dst, shard_dir))
    layouts[name] = dst

result = {}
for name, ckpt in layouts.items():
    seen = {}

    class Steps(TrainerCallback):
        def on_step_end(self, args, state, control, optimizer = None, **kw):
            seen["steps"] = sorted({int(v["step"]) for v in optimizer.state.values()})

    trainer = make(os.path.join(out, "read_" + name), [Steps()])
    try:
        trainer.train(resume_from_checkpoint = ckpt)
        result[name] = seen.get("steps")
    except (RuntimeError, ImportError) as exc:
        result[name] = "refused" if "only resumes on the layout it was saved on" in str(exc) else repr(exc)
print("PROBE " + json.dumps(result))
"""


@pytest.mark.parametrize("triton", ["triton", "no_triton"])
def test_cpu_plain_resume_refuses_shard_only_parallel_checkpoint(tmp_path, triton):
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
        [sys.executable, "-c", _PROBE, str(tmp_path), str(_ROOT), triton],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(tmp_path),
        timeout = 1200,
    )
    lines = [l for l in out.stdout.splitlines() if l.startswith("PROBE ")]
    if not lines:
        if "No module named 'unsloth_zoo.cpu" in out.stderr:
            pytest.skip(reason = "installed unsloth_zoo predates the CPU backend")
        raise AssertionError(out.stdout[-4000:] + out.stderr[-4000:])
    result = json.loads(lines[-1][6:])
    # Shard-only parallel checkpoints: refused before training, not a silent AdamW restart (steps [1]).
    assert result["ep_shards"] == "refused", result
    assert result["tp_shards"] == "refused", result
    # A positional optimizer.pt beside expert parallel shards holds rank 0's experts only: refused.
    assert result["ep_positional"] == "refused", result
    # A name-keyed optimizer.pt beside the shards, and an ordinary checkpoint, resume as before.
    assert result["ep_portable"] == [2], result
    assert result["plain"] == [2], result
