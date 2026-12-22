# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Default decode CUDA graphs skip a packed GGUF MoE below sm80 (Triton 3.3+); forced graphs and sm80+ unchanged."""

import pytest
import torch

import unsloth  # noqa: F401
import unsloth.models._decode_graphs as G
import unsloth.models._generic_decode_graphs as GG


class _Packed(torch.Tensor):
    packed_format = "gguf"


def _model(dims = 3):
    m = torch.nn.Module()
    m.experts = torch.nn.Module()
    t = torch.zeros((2, 4, 8) if dims == 3 else (4, 8), dtype = torch.uint8)
    m.experts.gate_up_proj = torch.nn.Parameter(t.as_subclass(_Packed), requires_grad = False)
    m.o_proj = torch.nn.Linear(8, 8)
    return m


@pytest.fixture
def cuda_cap(monkeypatch):
    monkeypatch.setattr(G, "ENABLED", None)
    monkeypatch.delenv("UNSLOTH_DECODE_CUDA_GRAPHS", raising = False)
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(G, "_triton_fma_below_sm80", lambda: True, raising = False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.delenv("UNSLOTH_GGUF_PRE_SM80_FUSED", raising = False)

    def set_cap(cap):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: cap)

    return set_cap


@pytest.mark.parametrize(
    "cap, covered",
    [((7, 5), False), ((7, 0), False), ((8, 0), True), ((8, 9), True), ((12, 0), True)],
)
def test_gguf_moe_default_by_capability(cuda_cap, cap, covered):
    cuda_cap(cap)
    assert G.default_covers(_model()) is covered


def test_dense_gguf_and_plain_models_keep_graphs(cuda_cap):
    cuda_cap((7, 5))
    assert G.default_covers(_model(dims = 2)) is True
    plain = torch.nn.Linear(8, 8)
    assert G.default_covers(plain) is True


def test_forced_graphs_still_capture(cuda_cap, monkeypatch):
    cuda_cap((7, 5))
    monkeypatch.setenv("UNSLOTH_DECODE_CUDA_GRAPHS", "1")
    assert G.default_covers(_model()) is True
    monkeypatch.delenv("UNSLOTH_DECODE_CUDA_GRAPHS")
    monkeypatch.setattr(G, "ENABLED", True)
    assert G.default_covers(_model()) is True


def test_generic_path_declines_too(cuda_cap, monkeypatch):
    cuda_cap((7, 5))
    monkeypatch.setattr(G, "enabled", lambda: True)
    monkeypatch.setattr(GG._BACKEND, "available", lambda: True)
    monkeypatch.setattr(GG, "_FULL_LAYERS", True)
    monkeypatch.setattr(GG, "_plain_forward", lambda model: True)
    model = _model()
    model.device = torch.device(GG._BACKEND.device_type, 0)
    assert GG.wanted(model) is False
    plain = torch.nn.Linear(8, 8)
    plain.device = torch.device(GG._BACKEND.device_type, 0)
    assert GG.wanted(plain) is True


def test_generic_path_honours_forced_graphs(cuda_cap, monkeypatch):
    cuda_cap((7, 5))
    monkeypatch.setattr(G, "enabled", lambda: True)
    monkeypatch.setattr(GG._BACKEND, "available", lambda: True)
    monkeypatch.setattr(GG, "_FULL_LAYERS", True)
    monkeypatch.setattr(GG, "_plain_forward", lambda model: True)
    model = _model()
    model.device = torch.device(GG._BACKEND.device_type, 0)
    monkeypatch.setenv("UNSLOTH_DECODE_CUDA_GRAPHS", "1")
    assert GG.wanted(model) is True


def test_every_expert_device_counts_and_placement_is_reread(cuda_cap, monkeypatch):
    caps = {0: (8, 9), 1: (7, 5)}
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        # Plain ints too: torch.device(0) raises on CPU-only wheels (no accelerator).
        lambda device = None: caps[device if isinstance(device, int) else torch.device(device).index],
    )
    model = torch.nn.Module()
    for i, idx in enumerate((0, 1)):
        p = torch.nn.Parameter(
            torch.zeros(2, 4, 8, dtype = torch.uint8).as_subclass(_Packed), requires_grad = False
        )
        setattr(model, f"e{i}", p)
    monkeypatch.setattr(
        torch.Tensor,
        "device",
        property(lambda self: torch.device("cuda", 0 if self is model.e0 else 1)),
    )
    assert G.default_covers(model) is False
    caps[1] = (8, 0)
    assert G.default_covers(model) is True


def test_triton_32_keeps_graphs(cuda_cap, monkeypatch):
    cuda_cap((7, 5))
    monkeypatch.setattr(G, "_triton_fma_below_sm80", lambda: False)
    assert G.default_covers(_model()) is True


def test_sm80_only_hosts_skip_the_scan(cuda_cap, monkeypatch):
    cuda_cap((8, 0))
    monkeypatch.setattr(torch.nn.Module, "parameters", lambda self, recurse = True: 1 / 0)
    assert G._fma_gguf_experts(_model()) is False


def test_triton_version_parse(monkeypatch):
    import types, sys
    for version, fma in (("3.2.0", False), ("3.3.0", True), ("3.8.0", True), ("4.0.0", True)):
        monkeypatch.setitem(sys.modules, "triton", types.SimpleNamespace(__version__ = version))
        assert G._triton_fma_below_sm80() is fma


@pytest.mark.parametrize(
    "value, covered", [("1", True), ("on", True), ("0", False), ("off", False)]
)
def test_forced_fused_grouped_kernel_keeps_graphs(cuda_cap, monkeypatch, value, covered):
    # Eager decode takes the same fused grouped kernel then: nothing to gain from declining graphs.
    cuda_cap((7, 5))
    monkeypatch.setenv("UNSLOTH_GGUF_PRE_SM80_FUSED", value)
    assert G.default_covers(_model()) is covered
