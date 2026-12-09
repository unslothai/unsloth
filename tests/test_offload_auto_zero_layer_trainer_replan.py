# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""from_pretrained(offload_layers = "auto") that planned no decoder layer (the model fit, or only the embedding moved)
still arms the trainer's re-plan, which sizes the reserve for the real batch and moves layers out only when it does not
fit. Distributed launches keep their own marks."""

import ast
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _from_pretrained():
    mod = ast.parse(
        open(os.path.join(HERE, "unsloth", "models", "vision.py"), encoding = "utf-8").read()
    )
    for cls in (n for n in mod.body if isinstance(n, ast.ClassDef) and n.name == "FastBaseModel"):
        for fn in cls.body:
            if isinstance(fn, ast.FunctionDef) and fn.name == "from_pretrained":
                return fn
    raise AssertionError("FastBaseModel.from_pretrained not found")


def test_a_zero_layer_auto_load_arms_the_trainer_replan():
    fn = _from_pretrained()
    marks = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.If)
        and any(
            isinstance(t, ast.Attribute) and t.attr == "_unsloth_offload_layers_auto"
            for s in n.body
            if isinstance(s, ast.Assign)
            for t in s.targets
        )
    ]
    assert len(marks) == 1
    test = ast.unparse(marks[0].test)
    for part in (
        "_offload_layers_auto",
        "_embedding_needed is not None",
        "not is_distributed()",
        "not _ddp_auto_swap",
    ):
        assert part in test, part
    assert "_unsloth_block_swap" in test
    finish = [
        n.lineno
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "finish_block_swap_load"
    ]
    assert finish and marks[0].lineno > max(finish)
