# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Resuming 32-bit bitsandbytes embedding moments (UNSLOTH_OWN_8BIT_EMBEDDING_STATE=0, or an older Unsloth) into
Unsloth's 8-bit embedding state must quantize the second moment with the same floor as the 8-bit kernel. A rare
token row shares its 256-element block's absmax with a frequent row, so without the floor its tiny positive v
encodes to 0 while its m does not, and the next step moves the row by lr * m / eps."""

import importlib.util
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")
bnb = pytest.importorskip("bitsandbytes")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(REPO, "unsloth", "models")
OWN = os.path.join(REPO, "unsloth", "optimizers", "own_8bit.py")
_PKG = "_unsloth_resume_v_floor_models"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.delenv("UNSLOTH_OWN_8BIT_OPTIM", raising = False)
    monkeypatch.delenv("UNSLOTH_OWN_8BIT_EMBEDDING_STATE", raising = False)
    # By path (importing unsloth needs a GPU stack); the relative fsdp2_bnb_optim import resolves via the stub package.
    pkg = types.ModuleType(_PKG)
    pkg.__path__ = [MODELS]
    monkeypatch.setitem(sys.modules, _PKG, pkg)
    resume = _load(os.path.join(MODELS, "portable_resume.py"), _PKG + ".portable_resume")
    own = _load(OWN, "_unsloth_resume_v_floor_own_8bit")
    # fsdp2_bnb_optim._v_floor_module reads the floor marks from this module name.
    monkeypatch.setitem(sys.modules, "unsloth.optimizers.own_8bit", own)
    monkeypatch.setattr(own, "_param_on_own_kernel_device", lambda p: True)
    return resume, own


def _optimizer(monkeypatch, own):
    torch.manual_seed(0)
    model = torch.nn.ModuleDict(
        dict(embed = torch.nn.Embedding(64, 64), proj = torch.nn.Linear(64, 64, bias = False))
    )
    opt = bnb.optim.AdamW8bit(list(model.parameters()), lr = 1e-3)
    mng = opt.mng  # the process-wide GlobalOptimManager: isolate its tables
    monkeypatch.setattr(mng, "pid2config", {})
    monkeypatch.setattr(mng, "index2config", {})
    monkeypatch.setattr(mng, "module_weight_config_triple", [])
    mng.register_module_override(
        model["embed"], "weight", {"optim_bits": 32}
    )  # as the HF Trainer does
    original = opt.get_config
    # As own_8bit.patch_bitsandbytes_optimizers' get_config wrapper.
    monkeypatch.setattr(
        opt,
        "get_config",
        lambda gi, pi, group: own.embedding_state_8bit(opt, gi, pi, original(gi, pi, group)),
    )
    return model, opt


def _moments():
    # Row 0: a frequent token. Row 1 (same 256-element block): a rare token seen once, gradient 1e-4.
    m = torch.zeros(64, 64)
    v = torch.zeros(64, 64)
    m[0], v[0] = 1e-2, 1e-4
    m[1], v[1] = 0.1 * 1e-4, 1e-3 * 1e-8
    return m, v


def _dense(entry, i):
    codes = entry["state" + i].long().reshape(-1)
    scale = entry["absmax" + i].repeat_interleave(256)[: codes.numel()]
    return (entry["qmap" + i][codes] * scale).reshape(entry["state" + i].shape)


def test_resume_into_8bit_embedding_state_floors_second_moment(modules, monkeypatch):
    resume, own = modules
    model, opt = _optimizer(monkeypatch, own)
    m, v = _moments()
    saved = opt.state_dict()
    saved["state"] = {
        index: dict(step = torch.tensor(20.0), state1 = m.clone(), state2 = v.clone()) for index in (0, 1)
    }
    out = resume._adapt_bnb_moment_precision(opt, saved)
    assert own.v_floor(model["embed"].weight) and not own.v_floor(model["proj"].weight)
    embed, proj = out["state"][0], out["state"][1]
    assert embed["state2"].dtype == torch.uint8 and proj["state2"].dtype == torch.uint8

    lr, eps, beta2 = 1e-3, 1e-8, 0.999

    def step(entry):
        # The first step after resume for rows whose token is not in the batch (gradient 0).
        m1, v1 = 0.9 * _dense(entry, "1"), beta2 * _dense(entry, "2")
        return (lr * m1 / (v1.sqrt() + eps)).abs()

    exact = float((lr * 0.9 * m[1] / ((beta2 * v[1]).sqrt() + eps)).abs().max())
    rare = float(step(embed)[1].max())
    zero_v = int(((_dense(embed, "2")[1] == 0) & (v[1] > 0)).sum())
    assert rare <= 2.0 * exact, (
        f"rare row moves {rare:.6g} on the next step (32-bit state: {exact:.6g}); "
        f"{zero_v} / 64 positive second moments quantized to 0"
    )
    assert zero_v == 0, f"{zero_v} / 64 positive rare-row second moments quantized to 0"
    assert float(step(embed)[0].max()) <= 2.0 * lr

    # A weight without 8-bit embedding state keeps bitsandbytes' plain rounding (bit-identical to v_floor = False).
    from importlib import import_module

    quant = import_module(_PKG + ".fsdp2_bnb_optim")._quantize_into
    codes = torch.empty(v.shape, dtype = torch.uint8)
    absmax = torch.empty(16)
    quant(v, proj["qmap2"], codes, absmax)
    assert torch.equal(codes, proj["state2"]) and torch.equal(absmax, proj["absmax2"])
