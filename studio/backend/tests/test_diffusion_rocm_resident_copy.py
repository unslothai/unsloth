# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""On ROCm resident groups copy through a transient host clone, so the copy does not lock the checkpoint pages."""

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
    # Backend CI shards do not install diffusers; skip there like the other test_diffusion* files.
    apply_group_offloading = pytest.importorskip("diffusers.hooks").apply_group_offloading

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
    # host and device are both the CPU: treat every tensor as not yet on the device
    monkeypatch.setattr(dm, "_placed_on", lambda *args, **kwargs: False)
    dm._keep_groups_resident(model, 1 << 20, "cpu")
    groups = dm._offload_groups(model)
    assert len(groups) > 1 and all(getattr(g, "_unsloth_resident", False) for g in groups)
    for name, p in model.named_parameters():
        assert torch.equal(p.data, host[name]), name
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


def test_stream_group_sources_come_from_cpu_param_dict(monkeypatch):
    _rocm(monkeypatch, True)
    model, _ = _offloaded()
    monkeypatch.setattr(dm, "_placed_on", lambda *args, **kwargs: False)
    group = dm._offload_groups(model)[0]
    params = dm._resident_tensors(group)
    assert len(params) >= 2
    pageable, pinned = params[0], params[1]
    entries = {pageable: pageable.data.clone() + 1, pinned: pinned.data.clone() + 2}
    group.cpu_param_dict = entries
    pinned_ptr = entries[pinned].data_ptr()
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: self.data_ptr() == pinned_ptr)
    dm._keep_groups_resident(model, 1 << 20, "cpu")
    for t in (pageable, pinned):
        assert torch.equal(t.data, entries[t])
    assert pageable.data.data_ptr() != entries[pageable].data_ptr()
    assert pinned.data.data_ptr() == pinned_ptr


def test_an_oom_part_way_through_a_group_moves_it_back_and_keeps_it_streaming(monkeypatch):
    _rocm(monkeypatch, False)
    model, host = _offloaded()
    monkeypatch.setattr(dm, "_placed_on", lambda *args, **kwargs: False)
    calls = [0]

    def copy(src, device):
        calls[0] += 1
        if calls[0] == 4:
            raise RuntimeError("CUDA out of memory (simulated)")
        return src.detach().clone()

    monkeypatch.setattr(dm, "_resident_device_copy", copy)
    dm._keep_groups_resident(model, 1 << 20, "cpu")
    groups = dm._offload_groups(model)
    resident = [g for g in groups if getattr(g, "_unsloth_resident", False)]
    assert len(resident) == 1, "the group before the failure stays resident"
    params = dict(model.named_parameters())
    moved_ids = {id(t) for t in dm._resident_tensors(resident[0])}
    for name, p in params.items():
        if id(p) in moved_ids:
            assert p.data.data_ptr() != host[name].data_ptr(), name
        else:
            assert p.data.data_ptr() == host[name].data_ptr(), name


def test_a_wrapper_rollback_leaves_the_host_copy_alone(monkeypatch):
    from core.inference import diffusion_go_compat as go_compat

    _rocm(monkeypatch, False)
    model, host = _offloaded()
    groups = dm._offload_groups(model)
    entries = {}
    for g in groups:
        g.cpu_param_dict = {t: t.data for t in dm._resident_tensors(g)}
        entries.update(g.cpu_param_dict)
    entry_ptrs = {id(t): e.data_ptr() for t, e in entries.items()}

    def swap(
        param,
        source,
        go = None,
    ):
        param.data, source.data = source.data, param.data

    monkeypatch.setattr(go_compat, "is_wrapper_or_false", lambda go = None: (lambda t: True))
    monkeypatch.setattr(go_compat, "swap", swap)
    monkeypatch.setattr(dm, "_placed_on", lambda *args, **kwargs: False)
    calls = [0]

    def copy(src, device):
        calls[0] += 1
        if calls[0] == 4:
            raise RuntimeError("CUDA out of memory (simulated)")
        return src.detach().clone()

    monkeypatch.setattr(dm, "_resident_device_copy", copy)
    dm._keep_groups_resident(model, 1 << 20, "cpu")
    resident = [g for g in groups if getattr(g, "_unsloth_resident", False)]
    assert len(resident) == 1
    moved_ids = {id(t) for t in dm._resident_tensors(resident[0])}
    for name, p in model.named_parameters():
        assert entries[p].data_ptr() == entry_ptrs[id(p)], name
        if id(p) not in moved_ids:
            assert p.data.data_ptr() == host[name].data_ptr(), name


def test_gguf_weights_copy_through_a_clone_on_rocm_and_keep_their_quant_type(monkeypatch):
    # A copy straight from a GGUF checkpoint's file pages stalled on an RX 9060 XT with the host short of memory.
    GGUFParameter = pytest.importorskip("diffusers.quantizers.gguf.utils").GGUFParameter
    gguf = pytest.importorskip("gguf")
    quant = gguf.GGMLQuantizationType.Q8_0
    src = GGUFParameter(torch.arange(34 * 4, dtype = torch.uint8).view(4, 34), quant_type = quant)
    for rocm in (True, False):
        _rocm(monkeypatch, rocm)
        out = dm._resident_device_copy(src, "cpu")
        assert type(out) is GGUFParameter and out.quant_type == quant
        assert torch.equal(out.as_tensor(), src.as_tensor())
        assert (out.data_ptr() != src.data_ptr()) is rocm
