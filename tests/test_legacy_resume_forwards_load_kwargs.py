# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import importlib.util
import os

import pytest
import torch
from real_accelerator import has_real_cuda

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, *parts):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, "unsloth", *parts))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Bnb(torch.optim.SGD):
    """bitsandbytes' Optimizer8bit.load_state_dict signature."""

    seen = None

    def load_state_dict(
        self,
        state_dict,
        move_to_device = True,
    ):
        type(self).seen = move_to_device
        return super().load_state_dict(state_dict)


def test_wrapped_loader_accepts_the_keyword_the_offloader_probe_reports():
    groups = _load("_rfx_optimizer_groups", "_optimizer_groups.py")
    offload = _load("_rfx_state_offload", "optimizers", "state_offload.py")
    w = torch.nn.Parameter(torch.randn(4, 4))
    optimizer = _Bnb([w], lr = 0.1)
    saved = optimizer.state_dict()
    groups._install_legacy_resume(optimizer)
    # The offloader passes move_to_device=False when this says the loader takes it.
    assert offload._takes_move_to_device(optimizer.load_state_dict, optimizer) is True
    optimizer.load_state_dict(saved, move_to_device = False)
    assert _Bnb.seen is False
    optimizer.load_state_dict(saved)
    assert _Bnb.seen is True


@pytest.mark.skipif(not has_real_cuda(), reason = "needs a real CUDA GPU")
def test_offloaded_bnb_resume_through_the_legacy_wrapper():
    bnb = pytest.importorskip("bitsandbytes")
    groups = _load("_rfx_optimizer_groups_gpu", "_optimizer_groups.py")
    offload = _load("_rfx_state_offload_gpu", "optimizers", "state_offload.py")
    w = torch.nn.Parameter(torch.randn(256, 64, device = "cuda"))
    optimizer = bnb.optim.AdamW8bit([w], lr = 1e-3)
    w.grad = torch.randn_like(w)
    optimizer.step()
    saved = optimizer.state_dict()
    groups._install_legacy_resume(optimizer)
    assert offload.offload_optimizer_state(optimizer, pin_memory = False) is not None
    optimizer.load_state_dict(saved)
    states = [
        v
        for s in optimizer.state.values()
        for v in s.values()
        if torch.is_tensor(v) and v.numel() > 1
    ]
    assert states and all(v.device.type == "cpu" for v in states)
    w.grad = torch.randn_like(w)
    optimizer.step()
