# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU backend: optim = "adamw_8bit" is bitsandbytes AdamW8bit with UNSLOTH_CPU_8BIT_OPTIMIZER=1 and torch AdamW
without it, so toggling the opt-in between save and resume hands one backend's optimizer.pt to the other. The plain
Trainer loader now converts the moments (it passed bitsandbytes' wrapped state1 / state2 to torch AdamW, and torch's
exp_avg / exp_avg_sq to bitsandbytes, and the first resumed step raised KeyError), and the Trainer's 32-bit
embedding override holds for the imported state."""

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

out, _, phase, ckpt = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
rows = [{"input_ids": torch.arange(3 + i, 19 + i), "labels": torch.arange(3 + i, 19 + i)} for i in range(8)]
torch.manual_seed(0)
model = LlamaForCausalLM(LlamaConfig(
    vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 1,
    num_attention_heads = 2, num_key_value_heads = 2, max_position_embeddings = 32, tie_word_embeddings = False,
))
args = TrainingArguments(
    output_dir = out, per_device_train_batch_size = 2, max_steps = 3, learning_rate = 1e-3,
    save_strategy = "steps", save_steps = 2, report_to = "none", use_cpu = True, disable_tqdm = True,
    lr_scheduler_type = "linear", optim = "adamw_8bit", dataloader_num_workers = 0, weight_decay = 0.01,
)


def decode(entry):
    entry = dict(entry, **entry.get("__bnb_optimizer_quant_state__", {}))
    if "exp_avg" in entry:
        return entry["exp_avg"].float().reshape(-1), entry["exp_avg_sq"].float().reshape(-1)
    out = []
    for i in "12":
        s = entry["state" + i]
        if s.dtype == torch.uint8:
            out.append(entry["qmap" + i].float()[s.reshape(-1).long()]
                       * entry["absmax" + i].float().repeat_interleave(256)[: s.numel()])
        else:
            out.append(s.float().reshape(-1))
    return out


result = {}


class Check(TrainerCallback):
    def on_train_begin(self, args, state, control, optimizer = None, **kwargs):
        if phase != "resume":
            return
        inner = getattr(optimizer, "optimizer", optimizer)
        saved = torch.load(os.path.join(ckpt, "optimizer.pt"), weights_only = False)
        live = [p for g in inner.param_groups for p in g["params"]]
        ids = [i for g in saved["param_groups"] for i in g["params"]]
        embed = model.get_input_embeddings().weight
        rel, exact, dtypes = 0.0, 0, {}
        for i, p in zip(ids, live):
            if not {"state1", "exp_avg"} & inner.state[p].keys():
                result["unloadable"] = sorted(inner.state[p].keys())  # the first step fails on these
                return
            a = decode(saved["state"][i])
            b = decode({k: v for k, v in inner.state[p].items() if k != "step"})
            kind = str(inner.state[p].get("state1", inner.state[p].get("exp_avg")).dtype)
            dtypes[kind] = dtypes.get(kind, 0) + 1
            if p is embed:
                result["embed"] = kind
            if all(torch.equal(x, y) for x, y in zip(a, b)):
                exact += 1
            for x, y in zip(a, b):
                rel = max(rel, ((x - y).norm() / x.norm().clamp_min(1e-30)).item())
        result.update(n = len(live), exact = exact, rel = rel, dtypes = dtypes)


trainer = Trainer(model = model, args = args, train_dataset = rows, callbacks = [Check()])
trainer.train(resume_from_checkpoint = ckpt if phase == "resume" else None)
result["steps"] = trainer.state.global_step
inner = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
result["optimizer"] = type(inner).__module__.split(".")[0] + "." + type(inner).__name__
print("RESULT " + json.dumps(result))
"""


def _bnb_cpu_8bit():
    try:
        import bitsandbytes as bnb
        import torch

        w = torch.nn.Parameter(torch.zeros(4096))
        w.grad = torch.ones(4096)
        opt = bnb.optim.AdamW8bit([w], lr = 1e-3)
        opt.step()
        return opt.state[w]["state1"].dtype == torch.uint8
    except Exception:
        return False


def _run(
    tmp_path,
    phase,
    flag,
    out,
    ckpt = "",
):
    env = dict(os.environ)
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_NO_LOCAL_GPU = "1",
        UNSLOTH_FORCE_CPU = "1",
        UNSLOTH_CPU_COMPILE = "0",
        UNSLOTH_CPU_THREADS = "1",
        UNSLOTH_CPU_8BIT_OPTIMIZER = flag,
        OMP_NUM_THREADS = "1",
        MKL_NUM_THREADS = "1",
        WANDB_DISABLED = "true",
        HF_HUB_OFFLINE = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / f"compiled_{phase}_{flag}"),
        PYTHONPATH = os.pathsep.join([str(_ROOT), env.get("PYTHONPATH", "")]),
    )
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, str(out), str(_ROOT), phase, str(ckpt)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-6000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.mark.parametrize("writer,resumer", [("1", "0"), ("0", "1")])
def test_adamw_8bit_resume_across_cpu_8bit_opt_in(tmp_path, writer, resumer):
    if not _bnb_cpu_8bit():
        pytest.skip(
            reason = "the CPU 8-bit backend needs bitsandbytes >= 0.50 with CPU 8-bit optimizers"
        )
    saved = _run(tmp_path, "save", writer, tmp_path / "run")
    assert saved["optimizer"] == ("bitsandbytes.AdamW" if writer == "1" else "torch.AdamW"), saved
    got = _run(tmp_path, "resume", resumer, tmp_path / "resumed", tmp_path / "run" / "checkpoint-2")
    assert got["steps"] == 3, got
    assert got["optimizer"] == ("bitsandbytes.AdamW" if resumer == "1" else "torch.AdamW"), got
    if resumer == "0":
        # bitsandbytes 8-bit / 32-bit moments decode exactly into torch float32 moments
        assert got["exact"] == got["n"], got
    else:
        # torch moments quantize into 8-bit blocks; the Trainer's 32-bit embedding override is honoured
        assert got["embed"] == "torch.float32", got
        assert got["dtypes"].get("torch.uint8", 0) > 0, got
        assert got["rel"] < 0.05, got
