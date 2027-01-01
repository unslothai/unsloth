# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("trl")

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import importlib, json, sys, tempfile
import torch
import unsloth
assert unsloth.DEVICE_TYPE == "cpu" and not torch.cuda.is_available()
import trl
from transformers import Trainer
model = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.Linear(256, 8))
out = {}
for name in ("SFTConfig", "DPOConfig", "KTOConfig", "ORPOConfig", "CPOConfig", "GRPOConfig", "RLOOConfig", "RewardConfig", "DistillationConfig",
             "GKDConfig", "OnlineDPOConfig"):
    cls = getattr(trl, name, None)
    experimental = {"CPOConfig": "cpo", "ORPOConfig": "orpo", "GKDConfig": "gkd", "OnlineDPOConfig": "online_dpo"}
    if cls is None and name in experimental:
        path = "trl.experimental." + experimental[name]
        try:
            cls = getattr(importlib.import_module(path), name)
        except ModuleNotFoundError as error:
            if error.name not in ("trl.experimental", path):
                raise
    if cls is None:
        continue
    for optim in ("muon", "muon_8bit", "adamw_4bit_unsloth", "adamw_torch"):
        kwargs = dict(output_dir = tempfile.mkdtemp(), optim = optim, use_cpu = True, report_to = "none")
        if name in ("GRPOConfig", "RLOOConfig"):
            kwargs.update(per_device_train_batch_size = 2, num_generations = 2)
        try:
            args = cls(**kwargs)
            opt_cls, opt_kwargs = Trainer.get_optimizer_cls_and_kwargs(args, model)
            out[f"{name}:{optim}"] = [opt_cls.__name__, bool(opt_kwargs.get("momentum_8bit", False))]
        except Exception as error:
            out[f"{name}:{optim}"] = ["error", type(error).__name__]
print("PROBE " + json.dumps(out))
"""


def test_cpu_rl_configs_honour_unsloth_optimizers_like_sft(tmp_path):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK", "UNSLOTH_FORCE_GPU_PATH")
    }
    env.update({"CUDA_VISIBLE_DEVICES": "", "UNSLOTH_FORCE_CPU": "1", "HF_HUB_OFFLINE": "1"})
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    run = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output = True,
        text = True,
        env = env,
        timeout = 600,
        cwd = tmp_path,
    )
    lines = [l for l in run.stdout.splitlines() if l.startswith("PROBE ")]
    assert lines, run.stdout[-2000:] + run.stderr[-4000:]
    result = json.loads(lines[-1][6:])
    sft = {k.split(":")[1]: v for k, v in result.items() if k.startswith("SFTConfig:")}
    assert sft["muon"] == ["UnslothMuon", False], sft
    assert sft["muon_8bit"] == ["UnslothMuon", True], sft
    assert sft["adamw_4bit_unsloth"][0] != "error" and "4bit" in sft["adamw_4bit_unsloth"][0], sft
    checked = 0
    for key, value in result.items():
        name, optim = key.split(":")
        if name != "SFTConfig":
            assert value == sft[optim], f"{key}: got {value}, SFTConfig gives {sft[optim]}"
            checked += 1
    names = {key.split(":")[0] for key in result}
    missing = {"RewardConfig", "CPOConfig", "ORPOConfig", "GKDConfig"} - names
    experimental = importlib.util.find_spec("trl.experimental")  # TRL before 0.24 has none
    if experimental and importlib.util.find_spec(
        "trl.experimental.online_dpo"
    ):  # TRL 1.21 removed it
        missing |= {"OnlineDPOConfig"} - names
    assert not missing, f"configs not probed: {sorted(missing)}, probed {sorted(names)}"
    assert checked >= 4 * (
        len(names) - 1
    ), f"{checked} config / optimizer pairs checked for {sorted(names)}"
