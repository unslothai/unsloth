# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A name-keyed optimizer.pt resumes by name into a torch.compile root or layer (`_orig_mod.` names)."""

import inspect
import os
import sys

import pytest
import torch

pytest.importorskip("transformers")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _portable():
    sys.path.insert(0, os.path.join(_ROOT, "tests", "_shared"))
    from unsloth_models_loader import load_models_module

    module = load_models_module("portable_resume")
    assert module.__file__.startswith(os.path.join(_ROOT, "unsloth")), module.__file__
    return module


def _model():
    return torch.nn.Sequential(torch.nn.Linear(1, 1, bias = False), torch.nn.Linear(1, 1, bias = False))


def _wrap(model, how):
    if how == "root":
        return torch.compile(model, backend = "eager")
    if how == "layer":
        model[0] = torch.compile(model[0], backend = "eager")
    return model


def _saved(
    pr,
    how,
    directory,
    legacy = False,
):
    src = _model()
    for p in src.parameters():
        p.data.zero_()
    wrapped = _wrap(src, how)
    opt = torch.optim.SGD(wrapped.parameters(), lr = 0.1, momentum = 0.9)
    for p, grad in zip(wrapped.parameters(), (2.0, -3.0)):
        p.grad = torch.full_like(p, grad)
    opt.step()
    saved, why = pr.portable_optimizer_state(wrapped, opt)
    assert why is None, why
    if legacy:
        # An older build saved a compiled root's names with `_orig_mod.`.
        saved = {
            "state": {"_orig_mod." + n: e for n, e in saved["state"].items()},
            "param_groups": [
                {**g, "params": ["_orig_mod." + n for n in g["params"]]}
                for g in saved["param_groups"]
            ],
        }
    torch.save(saved, os.path.join(directory, "optimizer.pt"))
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    torch.save(scheduler.state_dict(), os.path.join(directory, "scheduler.pt"))
    return [p.detach().clone() for p in wrapped.parameters()], saved


@pytest.mark.parametrize(
    "saved_as, resumed_as",
    [
        ("plain", "root"),
        ("plain", "layer"),
        ("root", "plain"),
        ("layer", "root"),
        ("legacy", "plain"),
    ],
)
def test_named_optimizer_resumes_by_name_under_torch_compile(
    saved_as, resumed_as, tmp_path, monkeypatch
):
    from transformers import Trainer, TrainingArguments

    # Once anything in this worker imports unsloth.models._utils, Trainer.__init__ is wrapped and installs
    # portable resume itself, so the install below would return False (already installed). Build the
    # trainer with the stock __init__ so the install under test is this one.
    monkeypatch.setattr(Trainer, "__init__", inspect.unwrap(Trainer.__init__))
    pr = _portable()
    weights, saved = _saved(pr, saved_as, str(tmp_path), legacy = saved_as == "legacy")
    names = [n for g in saved["param_groups"] for n in g["params"]]
    assert any("_orig_mod" in n for n in names) == (saved_as == "legacy"), names
    dst = _model()
    with torch.no_grad():
        for p, w in zip(dst.parameters(), weights):
            p.copy_(w)
    wrapped = _wrap(dst, resumed_as)
    # Reversed: a positional load would give each weight the other's momentum buffer.
    optimizer = torch.optim.SGD(reversed(list(dst.parameters())), lr = 0.1, momentum = 0.9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    trainer = Trainer(
        model = wrapped,
        args = TrainingArguments(output_dir = str(tmp_path), use_cpu = True, report_to = []),
        optimizers = (optimizer, scheduler),
    )
    assert pr.install_portable_resume(trainer)
    trainer._load_optimizer_and_scheduler(str(tmp_path))
    before = [p.detach().clone() for p in dst.parameters()]
    for p in dst.parameters():
        p.grad = torch.zeros_like(p)
    trainer.optimizer.step()
    deltas = [(p - b).item() for p, b in zip(dst.parameters(), before)]
    # Momentum 0.9 on a zero gradient: -lr * 0.9 * buffer, buffers 2 and -3.
    assert deltas == pytest.approx([-0.18, 0.27]), deltas
