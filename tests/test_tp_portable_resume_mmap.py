# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Tensor / expert parallel resume on another layout reads the 1-GPU optimizer.pt memory-mapped (as native
FSDP2 does), not eagerly: every rank reads the whole file, so an eager read costs ranks x file size of host
RAM. The restored state is unchanged and owns its memory: rewriting the checkpoint file after the resume does
not change it (CPU only)."""

import ast
import os
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import REPO, tpn  # noqa: E402


def _trained(seed):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Linear(16, 4))
    optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-2)
    for _ in range(2):
        model(torch.randn(3, 8)).square().sum().backward()
        optimizer.step()
        optimizer.zero_grad()
    return model, optimizer


def test_portable_optimizer_resume_is_memory_mapped(tmp_path, monkeypatch):
    from unsloth.models.portable_resume import PORTABLE_OPTIMIZER

    _, saved_opt = _trained(0)
    ckpt = str(tmp_path)
    path = os.path.join(ckpt, PORTABLE_OPTIMIZER)
    torch.save(saved_opt.state_dict(), path)  # one GPU's optimizer.pt (positional)
    want = {
        i: {k: v.clone() for k, v in s.items()} for i, s in saved_opt.state_dict()["state"].items()
    }

    calls = []
    load = torch.load

    def recording(f, *args, **kwargs):
        calls.append((os.fspath(f) if isinstance(f, (str, os.PathLike)) else f, kwargs.get("mmap")))
        return load(f, *args, **kwargs)

    monkeypatch.setattr(torch, "load", recording)
    model, optimizer = _trained(1)
    trainer = types.SimpleNamespace(model = model, optimizer = optimizer, lr_scheduler = None)
    trainer.__dict__["_unsloth_tp_resume"] = (ckpt, tpn._PORTABLE)
    tpn._tp_load_optimizer_and_scheduler(trainer, ckpt)

    reads = [mmap for f, mmap in calls if f == path]
    assert reads == [True], calls

    def snapshot():
        return {
            i: {k: v.clone() for k, v in s.items()}
            for i, s in optimizer.state_dict()["state"].items()
        }

    got = snapshot()
    assert got.keys() == want.keys()
    for i in want:
        for k in want[i]:
            assert torch.equal(got[i][k], want[i][k]), (i, k)
    # The next save of this checkpoint directory rewrites the file the state was read from.
    with open(path, "wb") as f:
        f.write(b"\0" * os.path.getsize(path))
    after = snapshot()
    for i in want:
        for k in want[i]:
            assert torch.equal(after[i][k], want[i][k]), (i, k)


def test_expert_parallel_portable_resume_uses_the_mapped_reader():
    """ep_native's portable branch reads optimizer.pt through tp_native's mapped reader, not torch.load."""
    with open(os.path.join(REPO, "unsloth", "models", "ep_native.py")) as f:
        tree = ast.parse(f.read())
    fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "ep_load_optimizer_and_scheduler"
    )
    called = {
        n.func.attr
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    }
    assert "_load_portable_optimizer" in called, called
    assert "portable_load_optimizer" not in called, called
