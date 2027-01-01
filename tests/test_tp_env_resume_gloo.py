# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_env_gloo import _bnb_cpu, _spawn  # noqa: E402


@pytest.mark.parametrize(
    "world,env,optim",
    [
        (2, {}, "adamw_torch"),
        (4, {"UNSLOTH_FSDP2": "1"}, "adamw_torch"),
        (4, {}, "adamw_torch"),
        (2, {}, "adamw_8bit"),
        (2, {}, "lion_8bit"),
    ],
    ids = ["tp2", "tp2_fsdp2_dp2", "tp2_ddp_dp2", "tp2_adamw_8bit", "tp2_lion_8bit"],
)
def test_env_tp_checkpoint_resume_equals_uninterrupted(world, env, optim):
    if optim.endswith("_8bit") and not _bnb_cpu():
        pytest.skip("bitsandbytes not installed")
    results = _spawn(
        "env",
        world,
        {"UNSLOTH_TP_SIZE": "2", **env},
        bs = 2,
        optim = optim,
        resume = True,
        bnb_8bit = optim.endswith("_8bit"),
    )
    for rank, res in enumerate(results):
        a, b = res["a"], dict(res["b"])
        # The resumed log history starts with steps 1-2 restored from trainer_state.json.
        assert a["steps"] == [1, 2, 3, 4] and b["steps"] == [1, 2, 3, 4], (a["steps"], b["steps"])
        b["losses"], b["grad_norms"] = b["losses"][2:], b["grad_norms"][2:]
        assert "adapter_model.safetensors" in res["ckpt_files"], res["ckpt_files"]
        assert f"rank{rank:05d}.pt" in res["ckpt_files"], res["ckpt_files"]
        assert b["losses"] == a["losses"][2:], (rank, b["losses"], a["losses"])
        assert b["grad_norms"] == a["grad_norms"][2:], (rank, b["grad_norms"], a["grad_norms"])
        for key, value in a["state"].items():
            assert torch.equal(b["state"][key], value), key
        if optim == "lion_8bit":
            assert "optimizer.pt" not in res["ckpt_files"], res["ckpt_files"]
            continue
        assert "written on another layout" in (res["bad_layout"] or ""), res["bad_layout"]
