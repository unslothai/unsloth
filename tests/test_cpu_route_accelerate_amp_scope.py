# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU route: after Trainer.train() the model must compute like a fresh load, as on the GPU route."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json
import unsloth
import torch
from transformers import Trainer, TrainingArguments

class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.proj = torch.nn.Linear(16, 16).to(torch.bfloat16)
        self.gate = torch.nn.Linear(16, 16)  # float32 on purpose
    def forward(self, x, labels = None):
        logits = self.gate(self.proj(x.to(torch.bfloat16)).float())
        loss = None if labels is None else ((logits.float() - labels) ** 2).mean()
        return {"loss": loss, "logits": logits}

class Rows(torch.utils.data.Dataset):
    def __init__(self):
        g = torch.Generator().manual_seed(1)
        self.rows = [{"x": torch.randn(16, generator = g), "labels": torch.randn(16, generator = g)} for _ in range(8)]
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        return self.rows[i]

model = Toy()
x = torch.randn(3, 16, generator = torch.Generator().manual_seed(2))
with torch.no_grad():
    before = model(x)["logits"].float()
kw = dict(output_dir = OUT, per_device_train_batch_size = 4, max_steps = 2, learning_rate = 0.0, bf16 = True,
          report_to = "none", save_strategy = "no", remove_unused_columns = False)
try:
    args = TrainingArguments(use_cpu = True, **kw)
except TypeError:
    args = TrainingArguments(no_cuda = True, **kw)
trainer = Trainer(model = model, args = args, train_dataset = Rows())
trainer.train()
with torch.no_grad():
    after = model(x)["logits"].float()
print("PROBE " + json.dumps({
    "device_type": str(getattr(unsloth, "DEVICE_TYPE", "")),
    "cpu_init": "unsloth._cpu_init" in __import__("sys").modules,
    "scoped": bool(getattr(Trainer.train, "_unsloth_amp_scope", False)),
    "forward_wrapped": "forward" in model.__dict__,
    "max_diff": (before - after).abs().max().item(),
}))
"""


def _zoo_has_cpu_backend():
    import importlib.util
    spec = importlib.util.find_spec("unsloth_zoo")
    return bool(spec and spec.submodule_search_locations) and any(
        (Path(p) / "cpu" / "loader.py").is_file() for p in spec.submodule_search_locations
    )


@pytest.mark.skipif(not _zoo_has_cpu_backend(), reason = "unsloth_zoo without the CPU backend")
def test_cpu_route_trained_model_computes_like_a_fresh_load(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    for name in ("xpu", "npu"):
        try:
            if getattr(torch, name).is_available():
                pytest.skip(reason = f"{name} host: hiding CUDA leaves that accelerator selected")
        except Exception:
            pass
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "UNSLOTH_ALLOW_CPU",
            "UNSLOTH_FORCE_CPU",
            "UNSLOTH_DISABLE_CPU_FALLBACK",
            "UNSLOTH_KEEP_ACCELERATE_AUTOCAST",
        )
    }
    env.update({"CUDA_VISIBLE_DEVICES": "", "UNSLOTH_FORCE_GPU_PATH": "1"})
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    probe_src = f"OUT = {str(tmp_path)!r}\n" + _PROBE
    out = subprocess.run(
        [sys.executable, "-c", probe_src], capture_output = True, text = True, env = env, timeout = 1200
    )
    probe = next(
        (json.loads(x[6:]) for x in out.stdout.splitlines() if x.startswith("PROBE ")), None
    )
    if probe is None and "ROCm" in out.stderr:
        pytest.skip(reason = "ROCm runtime host without a ROCm torch keeps its install hint")
    assert probe is not None, out.stderr[-3000:]
    assert probe["cpu_init"], probe
    assert probe["scoped"], probe
    # accelerate's autocast + fp32-output wrapper must not outlive train() on the CPU route either.
    assert not probe["forward_wrapped"], probe
    assert probe["max_diff"] == 0.0, probe
