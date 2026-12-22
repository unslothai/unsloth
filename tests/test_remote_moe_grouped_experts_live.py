from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types

import torch
import torch.nn as nn


def _load_remote_moe_shims():
    root = Path(__file__).resolve().parents[1]
    if "unsloth" not in sys.modules:
        pkg = types.ModuleType("unsloth")
        pkg.__path__ = [str(root / "unsloth")]
        sys.modules["unsloth"] = pkg
    if "unsloth.models" not in sys.modules:
        mpkg = types.ModuleType("unsloth.models")
        mpkg.__path__ = [str(root / "unsloth" / "models")]
        sys.modules["unsloth.models"] = mpkg
    name = "unsloth.models.remote_moe_shims"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name,
        root / "unsloth" / "models" / "remote_moe_shims.py",
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _TinyExpert(nn.Module):
    def __init__(
        self,
        d: int = 16,
        h: int = 16,
    ):
        super().__init__()
        self.gate_proj = nn.Linear(d, h, bias = False, dtype = torch.bfloat16)
        self.up_proj = nn.Linear(d, h, bias = False, dtype = torch.bfloat16)
        self.down_proj = nn.Linear(h, d, bias = False, dtype = torch.bfloat16)
        self.act_fn = nn.SiLU()


class _TinyMoE(nn.Module):
    def __init__(self, num_experts: int = 4):
        super().__init__()
        self.experts = nn.ModuleList([_TinyExpert() for _ in range(num_experts)])


def test_grouped_experts_invalidates_when_non_first_expert_rebound(monkeypatch):
    rms = _load_remote_moe_shims()
    monkeypatch.setattr(rms, "_grouped_mm_for", lambda weights: "grouped_mm")

    block = _TinyMoE(num_experts = 4)
    first_stacked = rms._grouped_experts(block)
    assert first_stacked is not None

    # Replace only experts[1].down_proj.weight while keeping experts[0] untouched.
    new_weight = nn.Parameter(block.experts[1].down_proj.weight.detach() * 5.0)
    block.experts[1].down_proj.weight = new_weight

    rebound_stacked = rms._grouped_experts(block)
    assert rebound_stacked is not None
    assert rebound_stacked is not first_stacked
    assert block.experts[1].down_proj.weight.data_ptr() == rebound_stacked[2][1].data_ptr()
    assert torch.equal(rebound_stacked[2][1], new_weight.detach())


def test_grouped_experts_invalidates_when_non_first_expert_wrapped(monkeypatch):
    rms = _load_remote_moe_shims()
    monkeypatch.setattr(rms, "_grouped_mm_for", lambda weights: "grouped_mm")

    block = _TinyMoE(num_experts = 4)
    first_stacked = rms._grouped_experts(block)
    assert first_stacked is not None

    # Simulate LoRA-wrapping experts[2].gate_proj so it is no longer plain nn.Linear.
    block.experts[2].gate_proj = nn.Sequential(block.experts[2].gate_proj)

    assert rms._grouped_experts(block) is None
