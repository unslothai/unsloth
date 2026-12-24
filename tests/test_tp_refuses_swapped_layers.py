# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Tensor parallel refuses offload_layers (block swap) with a message that names it: a swapped layer is an empty
placeholder, and the shape checks used to report "expects a Linear (got Linear)"."""

import types

import pytest
import torch

from unsloth.models import tp_env, tp_native


def _model(swapped):
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    model[0]._unsloth_block_swap = types.SimpleNamespace(indices = list(range(swapped)))
    return model


@pytest.fixture
def layout(monkeypatch):
    """layout(tp, pp): the launch asks for that layout; a GPU is present."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def set_layout(tp, pp = 1):
        value = types.SimpleNamespace(tp = tp, pp = pp, env_vars = f"UNSLOTH_TP_SIZE={tp}")
        monkeypatch.setattr(tp_env, "env_layout", lambda: value)

    return set_layout


class _Called(Exception):
    pass


def _loader(
    model_name = None,
    offload_layers = 0,
    **kwargs,
):
    raise _Called


def _peft(
    model = None,
    offload_layers = None,
    **kwargs,
):
    raise _Called


WRAPPED = [
    pytest.param(tp_env.tensor_parallel_env_load, _loader, id = "from_pretrained"),
    pytest.param(tp_env.tensor_parallel_env_peft, _peft, id = "get_peft_model"),
]


@pytest.mark.parametrize("wrap, fn", WRAPPED)
@pytest.mark.parametrize("pp", [1, 2])
@pytest.mark.parametrize("key", ["offload_layers", "block_swap_layers"])
def test_a_layer_count_is_refused_before_the_call(layout, wrap, fn, pp, key):
    layout(2, pp)
    with pytest.raises(NotImplementedError, match = rf"offload_layers = 0.*DDP.*got {key} = 3"):
        wrap(fn)("m", **{key: 3})


@pytest.mark.parametrize("value", [0, None, False, "auto"])
def test_no_count_reaches_get_peft_model(layout, value):
    layout(2)
    with pytest.raises(_Called):
        tp_env.tensor_parallel_env_peft(_peft)("m", offload_layers = value)


def test_without_tensor_parallel_or_without_a_gpu_the_count_passes(layout, monkeypatch):
    layout(1, 2)
    with pytest.raises(_Called):
        tp_env.tensor_parallel_env_peft(_peft)("m", offload_layers = 3)
    layout(2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(_Called):  # the CPU loader ignores offload_layers
        tp_env.tensor_parallel_env_peft(_peft)("m", offload_layers = 3)


def test_swapped_layers_are_refused_before_the_shape_checks():
    """The "auto" plan swapped layers, or the model was swapped before apply_tensor_parallel was called."""
    with pytest.raises(NotImplementedError, match = r"empty placeholder.*2 layers are swapped"):
        tp_native.apply_tensor_parallel(_model(2))
    tp_native.tp_refuse_swapped_layers(_model(0))  # an "auto" plan that swapped nothing
    tp_native.tp_refuse_swapped_layers("not a model")
