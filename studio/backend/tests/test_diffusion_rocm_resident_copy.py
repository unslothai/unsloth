# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Resident groups copy through a transient host clone on ROCm, so the copy does not lock the checkpoint pages.

ROCm keeps the host pages of a pageable host-to-device copy locked while their mapping lives. Krea-2-Turbo group
offload on a 30 GB R9700 host made 22.8 GB of the transformer resident straight from the checkpoint mapping, then
every render failed in ``pin_memory`` ("out of memory" at 192 MiB with 21.9 GB MemAvailable).
"""

from __future__ import annotations

import pytest
import torch

import core.inference.diffusion_memory as dm


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in ("UNSLOTH_ROCM_RESIDENT_COPY_STAGE", "UNSLOTH_DIFFUSION_PARTIAL_RESIDENT"):
        monkeypatch.delenv(name, raising = False)


def _rocm(monkeypatch, on: bool):
    monkeypatch.setattr(dm, "is_rocm_torch", lambda torch_mod = None: on)


def _offloaded():
    from diffusers.hooks import apply_group_offloading

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(16, 16) for _ in range(4)])
            self.proj = torch.nn.Linear(16, 16)

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return self.proj(x)

    model = Net()
    host = {name: p.data for name, p in model.named_parameters()}
    cpu = torch.device("cpu")
    apply_group_offloading(
        model,
        onload_device = cpu,
        offload_device = cpu,
        offload_type = "block_level",
        num_blocks_per_group = 1,
    )
    return model, host


@pytest.mark.parametrize("rocm", [True, False])
def test_resident_groups_copy_through_a_clone_only_on_rocm(rocm, monkeypatch):
    _rocm(monkeypatch, rocm)
    model, host = _offloaded()
    # host and device are both the CPU here: treat every tensor as not yet on the device, so each one is copied
    monkeypatch.setattr(dm, "_placed_on", lambda *args, **kwargs: False)
    dm._keep_groups_resident(model, 1 << 20, "cpu")
    groups = dm._offload_groups(model)
    assert len(groups) > 1 and all(getattr(g, "_unsloth_resident", False) for g in groups)
    for name, p in model.named_parameters():
        assert torch.equal(p.data, host[name]), name
        # ROCm: the copy came from a transient clone, never the host (checkpoint) storage; elsewhere: straight copy
        assert (p.data.data_ptr() != host[name].data_ptr()) is rocm, name


def test_the_env_turns_staging_off_on_rocm_and_on_anywhere(monkeypatch):
    src = torch.arange(8.0)
    _rocm(monkeypatch, True)
    monkeypatch.setenv(dm.ROCM_RESIDENT_STAGE_ENV, "0")
    assert dm._resident_device_copy(src, "cpu").data_ptr() == src.data_ptr()
    _rocm(monkeypatch, False)
    monkeypatch.setenv(dm.ROCM_RESIDENT_STAGE_ENV, "1")
    out = dm._resident_device_copy(src, "cpu")
    assert out.data_ptr() != src.data_ptr() and torch.equal(out, src)


def test_pinned_sources_are_not_cloned(monkeypatch):
    _rocm(monkeypatch, True)
    src = torch.arange(8.0)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    assert dm._resident_device_copy(src, "cpu").data_ptr() == src.data_ptr()
