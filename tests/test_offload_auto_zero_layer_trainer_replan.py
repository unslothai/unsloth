# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""from_pretrained(offload_layers = "auto") that planned no decoder layer (the model fit, or only the embedding moved)
still arms the trainer's re-plan, which sizes the reserve for the real batch and moves layers out only when it does not
fit. Distributed launches keep their own marks."""

import ast
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_offload_auto_trainer_replan import GIB, _load, _Model, _trainer  # noqa: E402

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


def _load_marked(free):
    # What from_pretrained leaves on a model whose "auto" load swapped no layer.
    ns, state = _load(free = free)
    model = _Model()
    model._unsloth_offload_layers_auto = 2
    return ns, state, model


def test_a_zero_layer_auto_load_swaps_when_the_real_batch_does_not_fit(capsys):
    ns, state, model = _load_marked(5 * GIB)
    ns["install_block_swap"](model, 0)
    swapper = ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 8, max_length = 1024))
    assert swapper is model._unsloth_block_swap and len(swapper.indices) == 3
    assert "0 -> 3 decoder layers" in capsys.readouterr().out


def test_a_zero_layer_auto_load_without_checkpointing_never_swaps():
    ns, state, model = _load_marked(5 * GIB)
    ns["install_block_swap"](model, 0, use_gradient_checkpointing = False)
    assert not hasattr(model, "_unsloth_offload_layers_auto")
    assert ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 8)) is None
    assert not state.swaps
