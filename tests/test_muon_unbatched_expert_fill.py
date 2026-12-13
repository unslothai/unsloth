# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import sys
import types
import weakref

import pytest
import torch

_OPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "optimizers"
)


def _muon():
    name = "_test_muon_unbatched_fill_pkg"
    pkg = types.ModuleType(name)
    pkg.__path__ = [_OPT]
    sys.modules[name] = pkg
    for mod in ("muon_8bit", "muon"):
        spec = importlib.util.spec_from_file_location(
            f"{name}.{mod}", os.path.join(_OPT, f"{mod}.py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("ns_dtype", [None, torch.float64])
@pytest.mark.parametrize("momentum_8bit", [False, True])
@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("shape", [(4, 12, 20), (3, 24, 10)])
def test_unbatched_expert_stack_matches_separate_matrices_and_keeps_one_result(
    monkeypatch, nesterov, shape, momentum_8bit, ns_dtype
):
    """batched = False: a 3-D expert stack steps like its matrices as separate 2-D weights, and the stack is filled
    as each expert finishes (the last matmul writes into the slice), so no earlier expert result is alive while the
    next one runs."""
    M = _muon()
    torch.manual_seed(0)
    data = torch.randn(shape)
    grads = [torch.randn(shape) for _ in range(2)]
    stack = torch.nn.Parameter(data.clone())
    mats = [torch.nn.Parameter(t.clone()) for t in data.unbind(0)]
    kw = dict(
        lr = 0.02,
        batched = False,
        nesterov = nesterov,
        momentum_8bit = momentum_8bit,
        ns_dtype = ns_dtype,
    )
    a = M.UnslothMuon([stack], **kw)
    b = M.UnslothMuon(mats, **kw)

    real, alive, most, direct = M._zeropower_2d, [], [0], [0]

    def tracked(*args, **kwargs):
        most[0] = max(most[0], sum(r() is not None for r in alive))
        out = real(*args, **kwargs)
        if out is kwargs.get("out"):
            direct[0] += 1
        else:
            alive.append(weakref.ref(out))
        return out

    monkeypatch.setattr(M, "_zeropower_2d", tracked)
    for g in grads:
        stack.grad = g.clone()
        a.step()
    assert most[0] == 0
    # Wide experts take the last product straight into their slice. A tall expert would write through a transposed
    # view, which BLAS rounds differently (MKL's AVX2 path), so it is copied instead and stays bitwise equal.
    tall = shape[1] > shape[2]
    assert direct[0] == (0 if tall else len(grads) * (shape[0] - 1))
    monkeypatch.setattr(M, "_zeropower_2d", real)
    for g in grads:
        for p, gi in zip(mats, g.unbind(0)):
            p.grad = gi.clone()
        b.step()
    assert torch.equal(stack.detach(), torch.stack([p.detach() for p in mats]))
    if not momentum_8bit:
        buf = a.state[stack]["momentum_buffer"]
        assert torch.equal(buf, torch.stack([b.state[p]["momentum_buffer"] for p in mats]))


@pytest.mark.parametrize("nesterov", [True, False])
def test_unbatched_column_major_wide_experts_match_separate_matrices(monkeypatch, nesterov):
    """A .mT expert stack has wide but column-major slices: writing the last product through them rounds
    differently from a separate 2-D step on MKL's AVX2 path, so they take the copy and stay bitwise equal."""
    M = _muon()
    torch.manual_seed(0)
    data = torch.randn(3, 33, 19).mT
    grads = [torch.randn(3, 33, 19).mT for _ in range(2)]
    keep = dict(memory_format = torch.preserve_format)
    stack = torch.nn.Parameter(data.clone(**keep))
    mats = [torch.nn.Parameter(t.clone(**keep)) for t in data.unbind(0)]
    assert not stack.is_contiguous()
    kw = dict(lr = 0.02, batched = False, nesterov = nesterov)
    a = M.UnslothMuon([stack], **kw)
    b = M.UnslothMuon(mats, **kw)
    real, direct = M._zeropower_2d, [0]

    def tracked(*args, **kwargs):
        out = real(*args, **kwargs)
        direct[0] += out is kwargs.get("out")
        return out

    for g in grads:
        stack.grad = g.clone(**keep)
        monkeypatch.setattr(M, "_zeropower_2d", tracked)
        a.step()
        monkeypatch.setattr(M, "_zeropower_2d", real)
        for p, gi in zip(mats, g.unbind(0)):
            p.grad = gi.clone(**keep)
        b.step()
    # Nesterov reuses the column-major update as the stack, so its slices must take the copy on every BLAS;
    # without it a fresh contiguous stack is allocated and its slices take the direct write.
    assert direct[0] == (0 if nesterov else len(grads) * (data.size(0) - 1))
    assert torch.equal(stack.detach(), torch.stack([p.detach() for p in mats]))
