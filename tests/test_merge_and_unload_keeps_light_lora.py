# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""merge_and_unload of 16-bit weights keeps a LoRA smaller than half a 16-bit step."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import unsloth  # noqa: F401
from unsloth.models import lora_rounding

peft = pytest.importorskip("peft")


def _share(new, base, delta):
    return float(((new - base) * delta).sum() / delta.square().sum())


class _Tiny(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.q_proj = layer


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_16_bit_rounding_is_right_on_average_and_leaves_exact_values(dtype):
    g = torch.Generator().manual_seed(6)
    base = (torch.randn(64, 512, generator = g) * 0.02).to(dtype).float()
    base[0, :4] = torch.tensor([0.0, 1.0, -0.5, 2.0**-14])
    size = 2e-5 if dtype == torch.bfloat16 else 2e-6
    delta = size * torch.randn(64, 1, generator = g) * torch.randn(1, 512, generator = g)
    rows = lora_rounding.sample_rows(base)
    assert torch.equal(lora_rounding.round_16bit(base, rows, dtype, "a"), base.to(dtype))
    rounded = [
        lora_rounding.round_16bit(base + delta, rows, dtype, str(i)).float() for i in range(200)
    ]
    assert not torch.equal(rounded[0], rounded[1])
    error = torch.stack(rounded).mean(0) - (base + delta)
    nearest = (base + delta).to(dtype).float() - (base + delta)
    assert error.norm() < 0.2 * nearest.norm()


def test_16_bit_rounding_keeps_near_zero_values_on_older_torch(monkeypatch):
    monkeypatch.setattr(torch, "ldexp", lambda x, n: x * torch.pow(2.0, n.float()))
    base = torch.tensor([[1e-35, 1e-37, 1e-38, -1e-38, 1e-39, 0.0, 0.5, 1e38]]).bfloat16()
    rounded = lora_rounding.round_16bit(base.float(), base.float(), torch.bfloat16, "a")
    assert torch.equal(rounded, base)


def test_16_bit_merge_and_unload_keeps_a_light_lora(monkeypatch):
    from peft import LoraConfig, get_peft_model

    shares = {}
    for mode in ("nearest", "auto"):
        monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", mode)
        torch.manual_seed(4)
        layer = nn.Linear(1024, 256, bias = False, dtype = torch.bfloat16)
        model = get_peft_model(
            _Tiny(layer), LoraConfig(r = 8, target_modules = ["q_proj"], init_lora_weights = False)
        )
        wrapped = model.base_model.model.q_proj
        base = layer.weight.detach().float().clone()
        with torch.no_grad():
            wrapped.lora_B["default"].weight *= (
                5e-4 * base.norm() / wrapped.get_delta_weight("default").float().norm()
            )
        delta = wrapped.lora_B["default"].weight.float() @ wrapped.lora_A["default"].weight.float()
        delta = delta.detach() * wrapped.scaling["default"]
        merged = model.merge_and_unload().q_proj.weight
        assert merged.dtype == torch.bfloat16
        shares[mode] = _share(merged.float(), base, delta)
    assert shares["nearest"] < 0.9
    assert 0.9 < shares["auto"] < 1.1


_CPU_PROBE = r"""
import json
import torch
from unsloth import _cpu_init
import peft

torch.manual_seed(4)
net = torch.nn.Sequential(torch.nn.Linear(1024, 256, bias = False, dtype = torch.bfloat16))
base = net[0].weight.detach().float().clone()
net = peft.get_peft_model(net, peft.LoraConfig(r = 8, target_modules = ["0"], init_lora_weights = False))
layer = net.base_model.model[0]
with torch.no_grad():
    layer.lora_B["default"].weight *= 5e-4 * base.norm() / layer.get_delta_weight("default").float().norm()
delta = (layer.lora_B["default"].weight.float() @ layer.lora_A["default"].weight.float()).detach()
change = net.merge_and_unload()[0].weight.detach().float() - base
print("PROBE " + json.dumps(float((change * delta).sum() / delta.square().sum())))
"""


def test_the_cpu_backend_keeps_a_light_lora():
    """In a subprocess, as importing unsloth._cpu_init installs the CPU backend for the whole process."""
    root = Path(__file__).resolve().parents[1]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_FORCE_CPU = "1",
        UNSLOTH_FORCE_GPU_PATH = "1",
        UNSLOTH_CPU_THREADS = "2",
    )
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", _CPU_PROBE],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(root),
        timeout = 600,
    )
    lines = [line for line in out.stdout.splitlines() if line.startswith("PROBE ")]
    assert lines, out.stdout[-2000:] + out.stderr[-4000:]
    assert 0.95 < json.loads(lines[0][6:]) < 1.05, out.stdout[-3000:] + out.stderr[-3000:]
