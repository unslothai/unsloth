# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Layout-portable resume with Unsloth's AdamW4bit (optim = "adamw_4bit_unsloth"), CPU: its 4-bit m / v codes are
written as float32 exp_avg / exp_avg_sq shaped like the parameter (they used to be refused as "not shaped like its
parameter", so expert / pipeline parallel and 1-GPU <-> distributed resumes skipped or failed), and load back into
4-bit state, from the portable file and from one GPU's own optimizer.pt."""

import importlib.util
import os
import sys

import pytest
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _portable():
    sys.path.insert(0, os.path.join(_ROOT, "tests", "_shared"))
    from unsloth_models_loader import load_models_module

    module = load_models_module("portable_resume")
    assert module.__file__.startswith(os.path.join(_ROOT, "unsloth")), module.__file__
    return module


def _adamw_4bit():
    spec = importlib.util.spec_from_file_location(
        "_test_adamw_4bit_portable", os.path.join(_ROOT, "unsloth", "optimizers", "adamw_4bit.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stepped(A, columns = True):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(256, 128), torch.nn.Linear(128, 64, bias = False))
    optimizer = A.AdamW4bit(model.parameters(), lr = 1e-2, min_4bit_numel = 4096)
    optimizer._columns = columns
    for _ in range(3):
        for p in model.parameters():
            p.grad = torch.randn_like(p)
        optimizer.step()
    return model, optimizer


@pytest.mark.parametrize("columns", [True, False])
def test_4bit_state_is_written_as_float32_moments_and_loads_back(columns):
    pr, A = _portable(), _adamw_4bit()
    model, source = _stepped(A, columns)
    assert (
        sum("m_codes" in st for st in source.state.values()) == 2
    )  # both weights 4-bit, the bias 32-bit
    saved, why = pr.portable_optimizer_state(model, source)
    assert why is None, why
    names = dict(model.named_parameters())
    for name, entry in saved["state"].items():
        assert sorted(k for k in entry if k != "step") == ["exp_avg", "exp_avg_sq"], (
            name,
            sorted(entry),
        )
        for key in ("exp_avg", "exp_avg_sq"):
            assert entry[key].dtype == torch.float32 and entry[key].shape == names[name].shape, (
                name,
                key,
            )
        st = source.state[names[name]]
        if "m_codes" in st:
            m, v = A._dequantize_4bit(st, names[name].numel(), A._table(), 1e-8)
            assert torch.equal(entry["exp_avg"].reshape(-1), m) and torch.equal(
                entry["exp_avg_sq"].reshape(-1), v
            )
    target = A.AdamW4bit(model.parameters(), lr = 1e-2, min_4bit_numel = 4096)
    target._columns = columns
    pr.portable_load_optimizer(model, target, saved)
    for name, p in names.items():
        a, b = source.state[p], target.state[p]
        assert sorted(a) == sorted(b), (name, sorted(a), sorted(b))
        assert int(b["step"]) == 3
        if "m_codes" in a:
            m0, v0 = A._dequantize_4bit(a, p.numel(), A._table(), 1e-8)
            m1, v1 = A._dequantize_4bit(b, p.numel(), A._table(), 1e-8)
            assert (m1 - m0).norm() <= 0.2 * m0.norm() and (v1 - v0).norm() <= 0.4 * v0.norm(), name
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    target.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_one_gpu_positional_4bit_checkpoint_maps_to_names():
    pr, A = _portable(), _adamw_4bit()
    model, source = _stepped(A)
    named = pr.as_named_state(model, source, source.state_dict())
    weight = dict(model.named_parameters())["0.weight"]
    entry = named["state"]["0.weight"]
    assert entry["exp_avg"].shape == weight.shape and entry["exp_avg"].dtype == torch.float32
