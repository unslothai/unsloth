# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU backend: trl.SFTConfig(optim = "muon") trains with UnslothMuon, bfloat16 weights rounded stochastically."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_cpu_backend_tiled_mlp import _tiny_checkpoint, _zoo_has_cpu_tiling

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, sys
import torch
import unsloth
from unsloth import FastLanguageModel
model_dir, out_dir, sr_env = sys.argv[1], sys.argv[2], sys.argv[3]
model, tok = FastLanguageModel.from_pretrained(model_dir, max_seq_length = 64, dtype = torch.bfloat16,
                                               load_in_4bit = False, full_finetuning = True)
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
cfg = SFTConfig(output_dir = out_dir, optim = "muon", per_device_train_batch_size = 2, max_steps = 4,
                learning_rate = 1e-5, weight_decay = 0.0, logging_steps = 1, report_to = "none",
                save_strategy = "no", seed = 0, max_length = 32, lr_scheduler_type = "constant",
                dataset_text_field = "text", packing = False)
rows = [{"text": " ".join(f"t{(3 * i + j) % 120 + 3}" for j in range(12))} for i in range(16)]
trainer = SFTTrainer(model = model, args = cfg, train_dataset = Dataset.from_list(rows), processing_class = tok)
before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
trainer.train()
inner = trainer.optimizer
while hasattr(getattr(inner, "optimizer", None), "param_groups"):
    inner = inner.optimizer
moved = {}
for n, p in model.named_parameters():
    if n in before and p.dim() == 2 and "embed" not in n and "lm_head" not in n:
        moved[n] = (p.detach() != before[n]).float().mean().item()
print("PROBE " + json.dumps({
    "device_type": unsloth.DEVICE_TYPE,
    "optimizer": type(inner).__name__,
    "dtype": str(next(iter(before.values())).dtype),
    "sr": "_unsloth_sr_muon" in inner.__dict__,
    "muon_rounds": inner.__dict__.get("_unsloth_sr_muon_float32", 0),
    "moved": sum(moved.values()) / max(1, len(moved)),
}))
"""


def _run(model_dir, tmp, sr):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_FORCE_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "UNSLOTH_FORCE_GPU_PATH": "1",
            "HF_HUB_OFFLINE": "1",
            "UNSLOTH_BF16_STOCHASTIC_ROUNDING": sr,
        }
    )
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, model_dir, str(tmp / f"out{sr}"), sr],
        capture_output = True,
        text = True,
        env = env,
        timeout = 900,
    )
    for line in out.stdout.splitlines():
        if line.startswith("PROBE "):
            return json.loads(line[6:])
    pytest.fail(out.stdout[-2000:] + out.stderr[-4000:])


@pytest.mark.skipif(not _zoo_has_cpu_tiling(), reason = "unsloth_zoo without the CPU backend")
def test_cpu_sftconfig_muon_trains_bf16_with_stochastic_rounding(tmp_path):
    pytest.importorskip("trl")
    model_dir = _tiny_checkpoint(str(tmp_path / "ckpt"))
    on = _run(model_dir, tmp_path, "1")
    if on["device_type"] != "cpu":
        pytest.skip(f"this host does not select the CPU backend ({on['device_type']})")
    off = _run(model_dir, tmp_path, "0")
    assert on["optimizer"] == off["optimizer"] == "UnslothMuon", (on, off)
    assert on["dtype"] == "torch.bfloat16", on
    assert on["sr"] and on["muon_rounds"] > 0, on
    assert not off["sr"] and off["muon_rounds"] == 0, off
    # lr 1e-5: round to nearest drops most Muon updates of bfloat16 weights; the rounded run keeps them.
    assert on["moved"] > 2 * off["moved"], (on, off)
