# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto TP copies the denoiser's shards to the cards from the host weights. On ROCm a copy from a private file
mapping turns every page into anonymous memory, so the shared-mapping hook has to run before TP engages, not only
inside apply_memory_plan after it."""

import ast
from pathlib import Path

DIFFUSION = Path(__file__).resolve().parents[1] / "core" / "inference" / "diffusion.py"


def _call_name(node: ast.Call) -> str:
    f = node.func
    return f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")


def test_shared_mapping_hook_runs_before_tp2_engage():
    tree = ast.parse(DIFFUSION.read_text(encoding = "utf-8"))
    engages = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
        engage = [n.lineno for n in calls if _call_name(n) == "_tp2_engage"]
        if not engage:
            continue
        share = [n.lineno for n in calls if _call_name(n) == "share_pipeline_mapped_weights"]
        engages.append((fn.name, engage, share))
        for line in engage:
            assert any(
                s < line for s in share
            ), f"{fn.name}: _tp2_engage at line {line} runs before share_pipeline_mapped_weights"
    assert engages, "no _tp2_engage call found in diffusion.py"
