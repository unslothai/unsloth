# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""optim = "adamw_torch_4bit" with optim_args = "block_size=128": transformers hands torchao the parsed string, and
torchao's `numel % block_size` raised TypeError on the first update of a weight of at least 4096 elements.
Fresh CPU interpreter with `import unsloth`; the update must match an explicit integer block_size = 128."""

import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("torchao")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BODY = r"""
import json, tempfile
import torch
import unsloth
import transformers
from torchao.optim import AdamW4bit

d = tempfile.mkdtemp()
out = {}
probe = transformers.TrainingArguments(output_dir = d, optim = "adamw_torch_4bit", optim_args = "block_size=128",
                                       report_to = "none")
if "block_size" not in transformers.Trainer.get_optimizer_cls_and_kwargs(probe)[1]:
    # transformers 4.x drops optim_args for torchao optimizers, so block_size never reaches torchao.
    print("OUT " + json.dumps({"skip": transformers.__version__}))
    raise SystemExit(0)

def run(optimizer_cls, optimizer_kwargs):
    torch.manual_seed(0)
    model = torch.nn.Linear(128, 64, bias = False)
    opt = optimizer_cls(model.parameters(), **optimizer_kwargs)
    for _ in range(2):
        model.weight.grad = torch.randn_like(model.weight)
        opt.step()
    return model.weight.detach().clone()

for optim_args in ("block_size=128,bf16_stochastic_round=False", "block_size=abc", "block_size=0"):
    args = transformers.TrainingArguments(output_dir = d, optim = "adamw_torch_4bit", optim_args = optim_args,
                                          report_to = "none", learning_rate = 1e-3, weight_decay = 0.0)
    try:
        cls, kwargs = transformers.Trainer.get_optimizer_cls_and_kwargs(args)
        weight = run(cls, kwargs)
    except Exception as error:
        out[optim_args] = {"error": type(error).__name__ + ": " + str(error)[:200]}
        continue
    control = run(AdamW4bit, {**kwargs, "block_size": 128})
    out[optim_args] = {"cls": cls.__name__, "block_size": repr(kwargs["block_size"]),
                       "matches_int_control": bool(torch.equal(weight, control))}
print("OUT " + json.dumps(out))
"""


def test_string_block_size_from_optim_args():
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_DISABLE_CPU_FALLBACK", "PYTEST_ADDOPTS")
    }
    env.update(CUDA_VISIBLE_DEVICES = "", UNSLOTH_FORCE_CPU = "1", HF_HUB_OFFLINE = "1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [REPO, env.get("PYTHONPATH")]))
    proc = subprocess.run(
        [sys.executable, "-c", BODY],
        capture_output = True,
        text = True,
        env = env,
        timeout = 600,
        cwd = REPO,
    )
    line = next((l for l in proc.stdout.splitlines() if l.startswith("OUT ")), None)
    assert line is not None, proc.stdout[-2000:] + proc.stderr[-4000:]
    out = json.loads(line[4:])
    if "skip" in out:
        pytest.skip(f"transformers {out['skip']} does not forward optim_args to torchao")
    good = out["block_size=128,bf16_stochastic_round=False"]
    assert good == {"cls": "AdamW4bit", "block_size": "128", "matches_int_control": True}, out
    for bad in ("block_size=abc", "block_size=0"):
        assert out[bad]["error"].startswith("ValueError") and "block_size" in out[bad]["error"], out
