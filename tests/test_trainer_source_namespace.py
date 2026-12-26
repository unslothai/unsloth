# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Patched Trainer code must not rebind Unsloth's module names, such as `logger`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from real_accelerator import has_real_cuda

from tests.test_cpu_backend_tiled_mlp import _tiny_checkpoint

_PROBE = r"""
import json, sys
import torch, unsloth
import transformers.trainer as trainer
from unsloth.models import _utils, llama
modules = {"_utils": _utils, "llama": llama}
before = {k: {n: v for n, v in vars(m).items() if n in vars(trainer) and not n.startswith("__")}
          for k, m in modules.items()}
result = {}
if sys.argv[1] == "patch":
    _utils.patch_gradient_accumulation_fix(trainer.Trainer)
    # A GPU load runs the loop with this one.
    result["loop_logger"] = llama.trainer_source_namespace(vars(llama))["logger"] is trainer.logger
else:
    from unsloth import FastLanguageModel
    model, _ = FastLanguageModel.from_pretrained(sys.argv[1], max_seq_length = 64, load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 4, lora_alpha = 4, target_modules = ["q_proj"])
    rows = [{"input_ids": torch.arange(3, 15) + i, "labels": torch.arange(3, 15) + i} for i in range(8)]
    args = trainer.TrainingArguments(output_dir = sys.argv[1] + "_out", per_device_train_batch_size = 2, max_steps = 2,
                                     gradient_accumulation_steps = 2, logging_steps = 1, report_to = "none",
                                     save_strategy = "no")
    run = trainer.Trainer(model = model, args = args, train_dataset = rows)
    run.train()
    result["loss"] = [h["loss"] for h in run.state.log_history if "loss" in h]
    result["loop"] = trainer.Trainer._inner_training_loop.__name__
result["step"] = "_unsloth_training_step" in _utils.inspect.unwrap(trainer.Trainer.training_step).__name__
result["replaced"] = {k: [n for n, v in before[k].items() if vars(m)[n] is not v] for k, m in modules.items()}
print("PROBE " + json.dumps(result))
"""


def _run(arg, **extra):
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_DISABLE_CPU_FALLBACK"}
    root = str(Path(__file__).resolve().parents[1])
    env.update(extra, HF_HUB_OFFLINE = "1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, arg],
        capture_output = True,
        text = True,
        encoding = "utf-8",
        env = env,
        timeout = 900,
    )
    line = next((x for x in out.stdout.splitlines() if x.startswith("PROBE ")), None)
    assert line is not None, out.stdout[-2000:] + out.stderr[-4000:]
    return json.loads(line[6:])


def test_patched_steps_leave_unsloths_names_alone():
    result = _run("patch", CUDA_VISIBLE_DEVICES = "", UNSLOTH_ALLOW_CPU = "1")
    assert result == {"step": True, "loop_logger": True, "replaced": {"_utils": [], "llama": []}}


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "only a GPU load replaces the training loop")
def test_loading_and_training_leaves_unsloths_names_alone(tmp_path):
    result = _run(_tiny_checkpoint(str(tmp_path / "ckpt")))
    assert result["loop"] == "_fast_inner_training_loop" and len(result["loss"]) == 2, result
    assert result["replaced"] == {"_utils": [], "llama": []}
