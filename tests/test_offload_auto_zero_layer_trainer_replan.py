# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_offload_auto_trainer_replan import GIB, _load, _Model, _trainer  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _from_pretrained(file = "vision.py", owner = "FastBaseModel"):
    mod = ast.parse(open(os.path.join(HERE, "unsloth", "models", file), encoding = "utf-8").read())
    for cls in (n for n in mod.body if isinstance(n, ast.ClassDef) and n.name == owner):
        for fn in cls.body:
            if isinstance(fn, ast.FunctionDef) and fn.name == "from_pretrained":
                return fn
    raise AssertionError(f"{owner}.from_pretrained not found")


@pytest.mark.parametrize(
    "file, owner, distributed, swap_installer, checkpointing",
    [
        ("vision.py", "FastBaseModel", "not is_distributed()", "finish_block_swap_load", True),
        # Dense FastLanguageModel loads: get_peft_model drops the mark when checkpointing is off.
        ("llama.py", "FastLlamaModel", "not _is_distributed()", "attach_offload_layers", False),
    ],
)
def test_a_zero_layer_auto_load_arms_the_trainer_replan(
    file, owner, distributed, swap_installer, checkpointing
):
    fn = _from_pretrained(file, owner)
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
        distributed,
        "not _ddp_auto_swap",
        "getattr(model, '_unsloth_block_swap', None) is None",
    ) + (("use_gradient_checkpointing",) if checkpointing else ()):
        assert part in test, part
    finish = [
        n.lineno
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == swap_installer
    ]
    assert finish and marks[0].lineno > max(finish)


def _load_marked(free):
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
