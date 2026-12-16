# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU backend: a fresh (not resuming) run with a user-passed AdEMAMix 8-bit optimizer records its row absmax1 layout in every optimizer.pt,
so a CUDA resume of a ragged tensor does not read the row scales as flat."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("bitsandbytes")

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import glob, json, os, sys
import unsloth
assert unsloth.DEVICE_TYPE == "cpu", unsloth.DEVICE_TYPE
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[2]))
import bitsandbytes as bnb
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments

out = sys.argv[1]
rows = [{"input_ids": torch.arange(3, 11), "labels": torch.arange(3, 11)} for _ in range(4)]
result = {}
for optim in ("ademamix_8bit", "adamw_torch"):
    # optim = "ademamix_8bit" falls back to AdamW on CPU, so the 8-bit AdEMAMix comes in as the user's optimizer.
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size = 32, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2, max_position_embeddings = 32,
    ))
    args = TrainingArguments(
        output_dir = os.path.join(out, optim), per_device_train_batch_size = 2, max_steps = 2,
        learning_rate = 1e-3, save_strategy = "steps", save_steps = 1, report_to = "none", use_cpu = True,
        disable_tqdm = True, optim = "adamw_torch", dataloader_num_workers = 0,
    )
    custom = optim == "ademamix_8bit"
    opt = bnb.optim.AdEMAMix8bit(model.parameters(), lr = 1e-3, min_8bit_size = 0) if custom else None
    trainer = Trainer(model = model, args = args, train_dataset = rows, optimizers = (opt, None))
    trainer.train()
    saved = [
        torch.load(p, weights_only = False).get("unsloth_ademamix_absmax1_flat", "absent")
        for p in sorted(glob.glob(os.path.join(out, optim, "checkpoint-*", "optimizer.pt")))
    ]
    result[optim] = {"saved": saved, "live": "unsloth_ademamix_absmax1_flat" in trainer.optimizer.state_dict()}
print("PROBE " + json.dumps(result))
"""


def test_cpu_ademamix_checkpoints_record_the_row_layout(tmp_path):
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
    assert result["ademamix_8bit"] == {"saved": [False, False], "live": False}, result
    # Other optimizers' checkpoints are byte for byte as before.
    assert result["adamw_torch"] == {"saved": ["absent", "absent"], "live": False}, result
