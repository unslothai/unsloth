# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Pipeline parallel refuses an active QAT distillation (qat_distill coef > 0): Trainer.compute_loss mixes the KD
term in, and the pipeline schedule never calls it, so the run would silently train plain NLL."""

import types

import pytest
import torch.nn as nn

transformers = pytest.importorskip("transformers")
from transformers import Trainer, TrainingArguments

from unsloth.models import pp_env
from unsloth.models._qat_distill import set_qat_distill

_LAYOUT = types.SimpleNamespace(env_vars = "UNSLOTH_PP_SIZE=2")


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Linear(4, 4)


class _Wrapper(nn.Module):
    """A DDP-style wrapper: the config lives on `.module`."""

    def __init__(self, module):
        super().__init__()
        self.module = module


def _model(
    value,
    monkeypatch = None,
    env = None,
):
    if monkeypatch is not None:
        if env is None:
            monkeypatch.delenv("UNSLOTH_QAT_DISTILL", raising = False)
        else:
            monkeypatch.setenv("UNSLOTH_QAT_DISTILL", env)
    model = _Tiny()
    set_qat_distill(model, value)
    return model


def _refusal(model, args = None):
    try:
        pp_env.pp_trainer_refusals(Trainer, args, _LAYOUT, model = model)
    except NotImplementedError as error:
        return str(error)
    return None


def _args(tmp_path):
    return TrainingArguments(output_dir = str(tmp_path), report_to = "none", use_cpu = True)


@pytest.mark.parametrize("value", [1.0, 0.5, True, {"coef": 0.3, "beta": 0.5}])
@pytest.mark.parametrize("with_args", [False, True], ids = ["args_none", "args"])
def test_pp_refuses_active_qat_distill(value, with_args, tmp_path, monkeypatch):
    model = _model(value, monkeypatch)
    message = _refusal(model, _args(tmp_path) if with_args else None)
    assert message is not None, f"qat_distill = {value!r} was accepted under pipeline parallel"
    assert "qat_distill" in message and "UNSLOTH_PP_SIZE=2" in message


def test_pp_refuses_qat_distill_from_env(monkeypatch):
    message = _refusal(_model(None, monkeypatch, env = "0.7"))
    assert message is not None and "coef = 0.7" in message


def test_pp_refuses_qat_distill_on_wrapped_model(monkeypatch):
    assert _refusal(_Wrapper(_model(1.0, monkeypatch))) is not None


@pytest.mark.parametrize("value", [None, False, 0.0])
def test_pp_keeps_qat_without_distillation(value, tmp_path, monkeypatch):
    model = _model(value, monkeypatch)
    assert _refusal(model) is None
    assert _refusal(model, _args(tmp_path)) is None


def test_pp_keeps_no_model():
    assert _refusal(None) is None
