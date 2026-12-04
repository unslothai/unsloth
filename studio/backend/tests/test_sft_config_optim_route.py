# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Studio builds every SFT / diffusion config through build_training_args, so optim = "muon" and
"adamw_4bit_unsloth" work where the config class does not accept them (stock TRL on the CPU backend)."""

import ast
from pathlib import Path

_TRAINER = Path(__file__).resolve().parents[1] / "core" / "training" / "trainer.py"


def test_sft_and_diffusion_configs_go_through_build_training_args():
    tree = ast.parse(_TRAINER.read_text(encoding = "utf-8"))
    direct, routed = [], []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id in ("SFTConfig", "DiffusionConfig"):
            direct.append(node.lineno)
        if node.func.id == "build_training_args" and node.args:
            first = node.args[0]
            if isinstance(first, ast.Name):
                routed.append(first.id)
    assert direct == [], f"config built without build_training_args at lines {direct}"
    assert routed.count("SFTConfig") == 3 and routed.count("DiffusionConfig") == 1, routed
