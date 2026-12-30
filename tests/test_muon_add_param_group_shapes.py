# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import sys
import types

import pytest
import torch

_OPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "optimizers"
)


def _muon():
    name = "_test_muon_add_group_pkg"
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
    return module.UnslothMuon


@pytest.mark.parametrize("shape", [(16,), (2, 2, 4, 4)])
def test_explicit_muon_group_of_another_rank_is_rejected_when_added(shape):
    """An explicit Muon group added later was accepted, then the step raised after updating earlier groups."""
    Muon = _muon()
    W = torch.nn.Parameter(torch.randn(16, 32))
    bad = torch.nn.Parameter(torch.randn(shape))
    opt = Muon([W], lr = 0.02)
    with pytest.raises(ValueError, match = "Muon takes 2-D"):
        opt.add_param_group({"params": (p for p in [bad]), "use_muon": True})
    assert len(opt.param_groups) == 1
    with pytest.raises(ValueError, match = "Muon takes 2-D"):
        Muon([{"params": [W, bad], "use_muon": True}], lr = 0.02)


def test_valid_added_groups_match_constructor_groups():
    Muon = _muon()
    torch.manual_seed(0)
    data = [torch.randn(8, 12), torch.randn(3, 6, 10), torch.randn(8)]
    grads = [torch.randn_like(t) for t in data]
    a = [torch.nn.Parameter(t.clone()) for t in data]
    b = [torch.nn.Parameter(t.clone()) for t in data]
    ref = Muon([{"params": a[:2], "use_muon": True}, {"params": a[2:], "use_muon": False}], lr = 0.02)
    opt = Muon([b[0]], lr = 0.02)
    opt.add_param_group({"params": (p for p in [b[1]]), "use_muon": True})
    opt.add_param_group({"params": [b[2]]})
    for params, o in ((a, ref), (b, opt)):
        for p, g in zip(params, grads):
            p.grad = g.clone()
        o.step()
    for x, y in zip(a, b):
        assert torch.equal(x, y)


def test_named_params_in_explicit_groups():
    Muon = _muon()
    W = torch.nn.Parameter(torch.randn(16, 32))
    V = torch.nn.Parameter(torch.randn(16, 32))
    opt = Muon([{"params": [("w", W)], "use_muon": True}], lr = 0.02)
    opt.add_param_group({"params": [("v", V)], "use_muon": True})
    assert opt.param_groups[-1]["params"][0] is V
    assert opt.param_groups[-1]["param_names"] == ["v"]
    with pytest.raises(ValueError, match = "Muon takes 2-D"):
        opt.add_param_group(
            {"params": [("b", torch.nn.Parameter(torch.randn(16)))], "use_muon": True}
        )
