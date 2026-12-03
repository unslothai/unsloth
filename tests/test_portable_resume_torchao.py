# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Layout-portable resume with torchao's packed 8-bit / 4-bit Adam state (CPU)."""

import os
import sys
import warnings

import pytest
import torch

torchao_optim = pytest.importorskip("torchao.optim")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLASSES = ("AdamW8bit", "AdamW4bit")


def _portable():
    sys.path.insert(0, os.path.join(_ROOT, "tests", "_shared"))
    from unsloth_models_loader import load_models_module

    module = load_models_module("portable_resume")
    assert module.__file__.startswith(os.path.join(_ROOT, "unsloth")), module.__file__
    return module


def _stepped(name):
    torch.manual_seed(0)
    model = torch.nn.Linear(192, 64, bias = False)
    optimizer = getattr(torchao_optim, name)(model.parameters(), lr = 1e-2)
    for _ in range(2):
        model.weight.grad = torch.randn_like(model.weight)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            optimizer.step()
    return model, optimizer


@pytest.mark.parametrize("name", _CLASSES)
def test_packed_moments_are_written_as_plain_float32(name):
    pr = _portable()
    model, optimizer = _stepped(name)
    entry = optimizer.state_dict()["state"][0]
    out = pr._normalize_entry(entry)
    for key in ("exp_avg", "exp_avg_sq"):
        assert type(out[key]) is torch.Tensor and out[key].dtype == torch.float32
        assert torch.equal(out[key], entry[key].dequantize().float())
    # 96-column shard: runs are not whole quantization blocks.
    runs = torch.tensor([[r * 192 + 96, r * 96, 96] for r in range(64)]).t()
    local = torch.empty(64, 96)
    part = pr._to_local("w", out["exp_avg"], ((64, 192), runs, None, (64, 96)), local)
    assert torch.equal(part, out["exp_avg"][:, 96:])


@pytest.mark.parametrize("name", _CLASSES)
def test_named_load_requantizes_into_the_packed_state(name):
    pr = _portable()
    model, source = _stepped(name)
    entry = {
        k: v.dequantize().float() if k != "step" else v
        for k, v in source.state_dict()["state"][0].items()
    }
    named = {
        "state": {"weight": entry},
        "param_groups": [
            {
                **{k: v for k, v in source.param_groups[0].items() if k != "params"},
                "params": ["weight"],
            }
        ],
    }
    target = getattr(torchao_optim, name)(model.parameters(), lr = 1e-2)
    pr._load_named(model, target, named, None)
    state = target.state[model.weight]
    for key in ("exp_avg", "exp_avg_sq"):
        assert type(state[key]) is type(source.state[model.weight][key])
        ref = target._new_buffer(model.weight, key == "exp_avg")
        ref.copy_(entry[key])
        assert torch.equal(state[key].dequantize(), ref.dequantize())
        assert (state[key].dequantize() - entry[key]).abs().max() <= 0.1 * entry[key].abs().max()
    model.weight.grad = torch.randn_like(model.weight)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        target.step()
    assert type(target.state[model.weight]["exp_avg"]) is type(
        source.state[model.weight]["exp_avg"]
    )


@pytest.mark.parametrize("name", _CLASSES)
def test_float_lr_checkpoint_keeps_torchao_tensor_lr(name):
    # A checkpoint from torch's AdamW saves lr as a float; torchao keeps it as a tensor and refuses a step after
    # it was replaced by a float, so the load fills the live tensor instead.
    pr = _portable()
    torch.manual_seed(0)
    model = torch.nn.Linear(128, 64, bias = False)
    source = torch.optim.AdamW(model.parameters(), lr = 3e-3)
    model.weight.grad = torch.randn_like(model.weight)
    source.step()
    saved, why = pr.portable_optimizer_state(model, source)
    assert why is None and isinstance(saved["param_groups"][0]["lr"], float)
    target = getattr(torchao_optim, name)(model.parameters(), lr = 1e-2)
    pr.portable_load_optimizer(model, target, saved)
    lr = target.param_groups[0]["lr"]
    assert isinstance(lr, torch.Tensor) and lr.dtype == torch.float32, type(lr)
    assert lr.item() == pytest.approx(3e-3)
    model.weight.grad = torch.randn_like(model.weight)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        target.step()
    assert target.state[model.weight]["step"].item() == 2.0
    assert torch.isfinite(model.weight).all()


def test_torchao_tensor_lr_checkpoint_into_torch_adamw_is_a_float():
    pr = _portable()
    model, source = _stepped("AdamW8bit")
    saved, why = pr.portable_optimizer_state(model, source)
    assert why is None and isinstance(saved["param_groups"][0]["lr"], torch.Tensor)
    target = torch.optim.AdamW(model.parameters(), lr = 3e-3)
    pr.portable_load_optimizer(model, target, saved)
    lr = target.param_groups[0]["lr"]
    assert isinstance(lr, float) and lr == pytest.approx(1e-2), lr
    model.weight.grad = torch.randn_like(model.weight)
    target.step()
    assert torch.isfinite(model.weight).all()
