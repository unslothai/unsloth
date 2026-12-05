# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Inkling-2-Mini's loop layers run once per pass, so under a reentrant gradient checkpoint each pass's backward
accumulates its own gradient into the same weights. The in-backward CPU optimizer step (UNSLOTH_CPU_OPTIMIZER_STEP)
must leave those weights to optimizer.step(), and auto_fit must budget them as reused. transformers' Inkling 2 loop
config keeps flat loop_num_passes / loop_layer_index_start / loop_layer_index_end fields (no loop_config). CPU."""

import importlib.util
import os
import re
import sys
import types

import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_tp_inkling2_gloo as ink  # noqa: E402

_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_OPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "optimizers"
)


def _opt(name):
    # By path under a stub package: importing unsloth needs a GPU stack; relative imports resolve through the stub.
    pkg = types.ModuleType("_ink_loop_opt")
    pkg.__path__ = [_OPT]
    sys.modules.setdefault("_ink_loop_opt", pkg)
    full = f"_ink_loop_opt.{name}"
    if full not in sys.modules:
        spec = importlib.util.spec_from_file_location(full, os.path.join(_OPT, f"{name}.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[full] = module
        spec.loader.exec_module(module)
    return sys.modules[full]


def _layer(name):
    m = _LAYER.search(name)
    return int(m.group(1)) if m else None


def test_loop_layers_read_from_transformers_flat_config():
    auto_fit = _opt("auto_fit")
    model = ink.build(True)
    assert auto_fit._loop_layer_ids(model) == set(range(6, 12))
    assert auto_fit._loop_layer_ids(ink.build(False)) == set()


def test_loop_layers_read_from_loop_config():
    auto_fit = _opt("auto_fit")

    class Text:
        loop_config = {"num_passes": 2, "core_start": 1, "core_end": 3}

    class Config:
        text_config = Text()

    class Model:
        config = Config()

    assert auto_fit._loop_layer_ids(Model()) == {1, 2}


def test_cpu_optimizer_step_leaves_loop_layer_weights_to_the_optimizer():
    step = _opt("cpu_offload_step")
    model = ink.build(True)
    shared = step._shared_params(model)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    loop = [p for n, p in trainable if _layer(n) in range(6, 12)]
    other = [p for n, p in trainable if _layer(n) is not None and _layer(n) not in range(6, 12)]
    assert loop and other
    assert all(id(p) in shared for p in loop)
    assert not any(id(p) in shared for p in other)
    # A model without loops keeps every decoder weight eligible.
    plain = ink.build(False)
    assert not step._shared_params(plain) & {id(p) for p in plain.parameters() if p.requires_grad}


def test_reentrant_checkpoint_gives_loop_weights_one_gradient_per_pass():
    """Why the loop layers are excluded: a post-accumulate-grad hook (where the CPU step runs) fires once per pass."""
    model = ink.build(True)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": True})
    model.train()
    calls = {}
    for n, p in model.named_parameters():
        if p.requires_grad and _layer(n) in (5, 6):
            p.register_post_accumulate_grad_hook(
                lambda p, n = n: calls.__setitem__(n, calls.get(n, 0) + 1)
            )
    ids = torch.randint(1, 250, (1, 8), generator = torch.Generator().manual_seed(0))
    model(input_ids = ids, labels = ids).loss.backward()
    assert {c for n, c in calls.items() if _layer(n) == 5} == {1}
    assert {c for n, c in calls.items() if _layer(n) == 6} == {3}
