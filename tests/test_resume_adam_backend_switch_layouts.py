# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Positional torch AdamW <-> bitsandbytes AdamW resume: an empty per-parameter state entry does not block the
conversion, and UnslothTrainer's embedding_learning_rate group remap still applies to a converted checkpoint."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]

bnb = pytest.importorskip("bitsandbytes")


def _bnb_cpu_optim():
    try:
        w = torch.nn.Parameter(torch.zeros(8))
        w.grad = torch.ones(8)
        bnb.optim.AdamW([w], lr = 1e-3, optim_bits = 8).step()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _bnb_cpu_optim(), reason = "bitsandbytes without CPU optimizers (needs >= 0.50)"
)


def _portable_resume():
    sys.path.insert(0, str(ROOT / "tests" / "_shared"))
    from unsloth_models_loader import load_models_module
    return load_models_module("portable_resume")


class _Trainer:
    def __init__(self, model, optimizer, pr):
        self.model = model
        self.optimizer = optimizer
        assert pr.install_portable_resume(self)

    def _load_optimizer_and_scheduler(self, checkpoint, state_dict):
        return self.optimizer.load_state_dict(state_dict)


@pytest.mark.parametrize("source_bnb", [False, True])
def test_empty_state_entry_still_converts(source_bnb):
    pr = _portable_resume()
    bnb.optim.GlobalOptimManager.get_instance().initialize()
    torch.manual_seed(0)
    model = torch.nn.Module()
    model.w = torch.nn.Parameter(torch.randn(64, 80))
    model.b = torch.nn.Parameter(torch.randn(3))
    make = [
        lambda p: torch.optim.AdamW(p, lr = 1e-3),
        lambda p: bnb.optim.AdamW(p, lr = 1e-3, optim_bits = 8),
    ]
    src = make[int(source_bnb)](model.parameters())
    for _ in range(2):
        model.w.grad = torch.randn_like(model.w)
        src.step()
    assert not src.state[
        model.b
    ]  # the lookup leaves an empty entry, as a callback reading state would
    saved = copy.deepcopy(src.state_dict())
    assert {} in saved["state"].values()
    dst = make[int(not source_bnb)](model.parameters())
    _Trainer(model, dst, pr)._load_optimizer_and_scheduler(".", saved)
    model.b.grad = torch.ones_like(model.b)
    dst.step()
    assert float(dst.state[model.w]["step"]) == 3.0
    assert float(dst.state[model.b]["step"]) == 1.0
    assert torch.isfinite(model.w).all()


_LAYOUT = r"""
import json, os, sys
root, path, source_bnb, dest_bnb = sys.argv[1], sys.argv[2], sys.argv[3] == "1", sys.argv[4] == "1"
loader = sys.argv[5]
import unsloth
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
import torch, bitsandbytes as bnb
from transformers import Trainer, TrainingArguments, get_scheduler

model = torch.nn.Module()
model.a = torch.nn.Module()
model.a.modules_to_save = torch.nn.ModuleDict({"default": torch.nn.Linear(8, 8, bias = False)})
model.b = torch.nn.Module()
model.b.modules_to_save = torch.nn.ModuleDict({"second": torch.nn.Embedding(8, 8)})
a, b = model.parameters()
# The pre-module-identity layout: only modules_to_save.default counted as an embedding.
groups = [dict(params = [b], lr = 1e-3, weight_decay = 0.01), dict(params = [a], lr = 1e-4, weight_decay = 0.01)]
src = bnb.optim.AdamW(groups, optim_bits = 8) if source_bnb else torch.optim.AdamW(groups)
sch = get_scheduler("linear", src, num_warmup_steps = 0, num_training_steps = 4)
a.grad = torch.ones_like(a)
b.grad = torch.full_like(b, 3.0)
src.step()
sch.step()
torch.save(src.state_dict(), os.path.join(path, "optimizer.pt"))
torch.save(sch.state_dict(), os.path.join(path, "scheduler.pt"))
args = TrainingArguments(output_dir = path, use_cpu = True, optim = "adamw_8bit", learning_rate = 1e-3,
                         weight_decay = 0.01, report_to = "none")
args.embedding_learning_rate = 1e-4
trainer = unsloth.UnslothTrainer.__new__(unsloth.UnslothTrainer)
Trainer.__init__(trainer, model = model, args = args)
dst = trainer.create_optimizer()
assert isinstance(dst, bnb.optim.AdamW if dest_bnb else torch.optim.AdamW), type(dst)
assert dst.param_groups[0]["params"][0] is a and dst.param_groups[1]["params"][0] is b
trainer.create_scheduler(4)
if loader == "trainer":
    trainer._load_optimizer_and_scheduler(path)
else:
    # Expert / pipeline parallel rank loaders: the same positional checkpoint, outside the Trainer hook.
    from unsloth.models import ep_native, tp_native
    saved = torch.load(os.path.join(path, "optimizer.pt"), weights_only = True)
    if loader == "ep":
        ep_native._load_rank_optimizer(model, dst, path, {"optimizer": saved}, trainer)
    else:
        tp_native._load_optimizer_local_state(dst, dict(saved, dtensor = []))
key = "state1" if dest_bnb else "exp_avg"
print("RESULT " + json.dumps({
    "remap": getattr(dst, "_unsloth_previous_group_indices", None),
    "moments": [round(float(dst.state[p][key].reshape(-1)[0]), 5) for p in (a, b)],
}))
a.grad = torch.ones_like(a)
b.grad = torch.ones_like(b)
dst.step()  # the restored state steps
print("STEPPED")
"""


@pytest.mark.parametrize("loader", ["trainer", "ep", "pp"])
@pytest.mark.parametrize("source_bnb,dest_bnb", [(False, True), (True, False), (False, False)])
def test_backend_switch_keeps_embedding_group_remap(tmp_path, source_bnb, dest_bnb, loader):
    env = dict(os.environ)
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_NO_LOCAL_GPU = "1",
        UNSLOTH_FORCE_CPU = "1",
        UNSLOTH_CPU_COMPILE = "0",
        UNSLOTH_CPU_THREADS = "1",
        UNSLOTH_CPU_8BIT_OPTIMIZER = "1" if dest_bnb else "0",
        OMP_NUM_THREADS = "1",
        HF_HUB_OFFLINE = "1",
        WANDB_DISABLED = "true",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
        PYTHONPATH = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")]),
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _LAYOUT,
            str(ROOT),
            str(tmp_path),
            str(int(source_bnb)),
            str(int(dest_bnb)),
            loader,
        ],
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    assert proc.returncode == 0 and lines and "STEPPED" in proc.stdout, (
        proc.stdout[-3000:] + proc.stderr[-6000:]
    )
    got = json.loads(lines[-1][len("RESULT ") :])
    # Saved first moments: (1 - 0.9) * grad = 0.1 for a, 0.3 for b; the remap puts each back on its weight.
    assert got["remap"] == [1, 0], got
    assert got["moments"] == pytest.approx([0.1, 0.3], rel = 0.02), got
