# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Pipeline parallel keep_replica: the kept copies of the other stages' layers move with their packed expert
stacks' scales (NVFP4 / MXFP8 block and global scales, MXFP4 scales), and the replica size counts them. A move of
`.data` alone left every other stage's scales on this GPU."""

import types

import pytest
import torch
import torch.nn as nn

from unsloth.models import pp_env

pe = pytest.importorskip("unsloth_zoo.packed_experts")
if not hasattr(pe, "quantize_experts_mxfp8"):
    pytest.skip("unsloth_zoo without packed NVFP4 / MXFP8 expert stacks", allow_module_level = True)


def _stack(fmt):
    rows = torch.randn(4, 32, 64, generator = torch.Generator().manual_seed(0))
    quantize = {
        "nvfp4": pe.quantize_experts_nvfp4,
        "mxfp8": pe.quantize_experts_mxfp8,
        "mxfp4": pe.quantize_experts_mxfp4,
    }[fmt]
    holder = nn.Module()
    holder.gate_up_proj = quantize(rows, torch.float32)
    return holder


def _scales(p):
    names = ("packed_scales", "packed_global", "mxfp4_scales")
    return [t for t in (p.__dict__.get(n) for n in names) if isinstance(t, torch.Tensor)]


@pytest.mark.parametrize("fmt", ("nvfp4", "mxfp8", "mxfp4"))
def test_kept_bytes_count_packed_scales(fmt):
    holder = _stack(fmt)
    p = holder.gate_up_proj
    scales = _scales(p)
    assert scales and all(t.device.type == "cpu" for t in scales)
    stage = types.SimpleNamespace(_kept = [(None, None, holder, None)])
    held = p.numel() * p.element_size() + sum(t.numel() * t.element_size() for t in scales)
    assert pp_env._kept_bytes(stage) == held


@pytest.mark.parametrize("fmt", ("nvfp4", "mxfp8", "mxfp4"))
def test_move_takes_packed_scales(fmt):
    # Codes already on the target device, scales left on the CPU: what a move of `.data` alone leaves (no
    # accelerator here, so meta stands in for the GPU a kept layer leaves or comes back to).
    holder = _stack(fmt)
    p = holder.gate_up_proj
    p = holder.gate_up_proj = type(p)(p.detach().to("meta"), **p._init_kwargs())
    assert p.device.type == "meta" and all(t.device.type == "cpu" for t in _scales(p))
    stage = types.SimpleNamespace(_kept = [(None, None, holder, None)])
    pp_env._move(holder, torch.device("meta"), set())
    assert holder.gate_up_proj is p
    assert all(t.device.type == "meta" for t in _scales(p)), [t.device for t in _scales(p)]
    assert pp_env._kept_bytes(stage) == 0  # nothing of it left on the CPU


def test_skipped_stack_keeps_its_scales():
    p = _stack("nvfp4").gate_up_proj
    holder = nn.Module()
    p = holder.gate_up_proj = type(p)(p.detach().to("meta"), **p._init_kwargs())
    pp_env._move(holder, torch.device("meta"), {id(p)})
    assert all(t.device.type == "cpu" for t in _scales(p))
