# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Unsloth Muon's 8-bit momentum (momentum_q codes + momentum_absmax block scales) through portable resume.

A pipeline / expert parallel save converts each rank's optimizer state to the 1-GPU form (_local_state); a 1-GPU
(int-keyed) optimizer.pt resumed on another layout is loaded by name (portable_load_optimizer). Both read the 8-bit
momentum as its float32 momentum_buffer: the decoded values exactly, which a float momentum receiver steps as is and
an 8-bit receiver packs back into the same codes. Native FSDP2 (as_named_state) keeps the codes for its own loader."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))
from unsloth_models_loader import load_models_module  # noqa: E402

portable = load_models_module("portable_resume")
import unsloth.optimizers.muon as muon  # noqa: E402  (the stub package from the loader)
from unsloth.optimizers.muon_8bit import q8_dequantize  # noqa: E402

# Rows of whole 256-value blocks (per-row absmax), a partial block, an expert stack.
_SHAPES = {"a": (4, 512), "b": (24, 300), "c": (3, 8, 70)}


@pytest.fixture(autouse = True)
def _quantize_every_weight(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MUON_8BIT_MIN_NUMEL", "0")


class _Model(torch.nn.Module):
    def __init__(self, dtype = torch.float32):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        for name, shape in _SHAPES.items():
            w = torch.randn(shape, generator = g) * 0.1
            setattr(self, name, torch.nn.Parameter(w.to(dtype)))


def _opt(model, eight_bit):
    return muon.UnslothMuon(
        [{"params": list(model.parameters()), "use_muon": True}],
        lr = 0.02,
        weight_decay = 0.1,
        momentum_8bit = eight_bit,
    )


def _step(model, opt, seed):
    g = torch.Generator().manual_seed(100 + seed)
    for p in model.parameters():
        p.grad = torch.randn(p.shape, generator = g).to(p.dtype)
    opt.step()


def _trained(steps = 2, dtype = torch.float32):
    model = _Model(dtype)
    opt = _opt(model, True)
    for s in range(steps):
        _step(model, opt, s)
    return model, opt


def _decoded(opt, p):
    state = opt.state[p]
    return q8_dequantize(state["momentum_q"], state["momentum_absmax"], torch.float32)


def test_parallel_save_converts_8bit_momentum():
    model, opt = _trained()
    assert all("momentum_q" in opt.state[p] for p in model.parameters())
    state, why = portable._local_state(opt)
    assert why is None, why  # it refused the whole optimizer state before
    for p in model.parameters():
        entry = state[p]
        assert not {"momentum_q", "momentum_absmax", "momentum_8bit_index"} & set(entry)
        assert entry["momentum_buffer"].dtype == torch.float32
        assert torch.equal(entry["momentum_buffer"], _decoded(opt, p))


@pytest.mark.parametrize("eight_bit", [False, True], ids = ["float_receiver", "8bit_receiver"])
def test_one_gpu_8bit_checkpoint_loads_by_name(eight_bit):
    src_model, src = _trained()
    saved = src.state_dict()
    model = _Model()
    model.load_state_dict(src_model.state_dict())
    dst = _opt(model, eight_bit)
    portable.portable_load_optimizer(model, dst, saved)
    for p, q in zip(src_model.parameters(), model.parameters()):
        if eight_bit:
            # The saved codes and block scales as they are (packing a decoded copy can move a scale by an ulp).
            for key in ("momentum_q", "momentum_absmax"):
                assert torch.equal(dst.state[q][key], src.state[p][key]), key
        else:
            assert torch.equal(dst.state[q]["momentum_buffer"], _decoded(src, p))
    # One more step with the same gradients. An 8-bit receiver packs the decoded momentum back into the saved
    # codes, so it steps as the uninterrupted 8-bit run; a float one as a float run handed the decoded values.
    if eight_bit:
        ref_model, ref = src_model, src
    else:
        ref_model = _Model()
        ref_model.load_state_dict(src_model.state_dict())
        ref = _opt(ref_model, False)
        for p, q in zip(src_model.parameters(), ref_model.parameters()):
            ref.state[q]["momentum_buffer"] = _decoded(src, p).clone()
    _step(ref_model, ref, 7)
    _step(model, dst, 7)
    for (n, p), q in zip(ref_model.named_parameters(), model.parameters()):
        keys = ("momentum_q", "momentum_absmax") if eight_bit else ("momentum_buffer",)
        for key in keys:
            assert torch.equal(dst.state[q][key], ref.state[p][key]), (n, key)
        assert torch.equal(q, p), n


def test_fsdp2_named_state_keeps_the_codes():
    model, opt = _trained()
    named = portable.as_named_state(model, opt, opt.state_dict())
    for n, p in model.named_parameters():
        assert torch.equal(named["state"][n]["momentum_q"], opt.state[p]["momentum_q"]), n
        assert "momentum_buffer" not in named["state"][n], n


def test_bf16_8bit_receiver_keeps_the_saved_blocks():
    # torch's loader casts momentum_buffer to the weight dtype; repacking a bf16 copy would move the block scales.
    src_model, src = _trained(dtype = torch.bfloat16)
    saved = src.state_dict()
    model = _Model(torch.bfloat16)
    model.load_state_dict(src_model.state_dict())
    dst = _opt(model, True)
    portable.portable_load_optimizer(model, dst, saved)
    _step(src_model, src, 7)
    _step(model, dst, 7)
    for (n, p), q in zip(src_model.named_parameters(), model.parameters()):
        for key in ("momentum_q", "momentum_absmax"):
            assert torch.equal(dst.state[q][key], src.state[p][key]), (n, key)
        assert torch.equal(q, p), n


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_8bit_receiver_loads_the_saved_codes_and_scales(dtype):
    # Decoding the codes and packing the float32 momentum back on the first step recomputes each block scale as
    # max |code * (scale / 127)|, which is not always the saved scale (here it is not), and on GPUs the next steps
    # then moved away from the uninterrupted run. The 8-bit receiver keeps the saved codes and scales.
    scale = 0.007796948775649071
    s = torch.tensor(scale, dtype = torch.float32)
    assert (torch.tensor(127.0) * (s / 127)) != s
    src_model, src = _trained(dtype = dtype)
    for p in src_model.parameters():
        src.state[p]["momentum_absmax"].fill_(scale)
    saved = src.state_dict()
    model = _Model(dtype)
    model.load_state_dict(src_model.state_dict())
    dst = _opt(model, True)
    portable.portable_load_optimizer(model, dst, saved)
    for (n, p), q in zip(src_model.named_parameters(), model.parameters()):
        assert "momentum_buffer" not in dst.state[q], n
        for key in ("momentum_q", "momentum_absmax", "momentum_8bit_step"):
            assert torch.equal(
                torch.as_tensor(dst.state[q][key]), torch.as_tensor(src.state[p][key])
            ), (n, key)
    for step in (7, 8):
        _step(src_model, src, step)
        _step(model, dst, step)
        for (n, p), q in zip(src_model.named_parameters(), model.parameters()):
            for key in ("momentum_q", "momentum_absmax"):
                assert torch.equal(dst.state[q][key], src.state[p][key]), (n, key, step)
            assert torch.equal(q, p), (n, step)
