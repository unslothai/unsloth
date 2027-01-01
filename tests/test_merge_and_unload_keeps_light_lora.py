# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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


def _gguf_layer(columns, rows):
    import numpy as np
    from unsloth.models.gguf_packed import UnslothGGUFLinear

    # Q8_0: a float16 scale and 32 int8 codes per block.
    raw = np.random.default_rng(4).integers(0, 256, (rows * columns // 32, 34), np.uint8)
    raw[:, :2] = np.array([1.7e-4], np.float16).view(np.uint8)
    blocks = torch.from_numpy(raw.reshape(rows, -1))
    return UnslothGGUFLinear.from_packed(blocks, 8, columns, rows, compute_dtype = torch.bfloat16)


@pytest.mark.parametrize("packed", [False, True], ids = ["16_bit", "gguf"])
def test_merge_and_unload_keeps_a_light_lora(monkeypatch, packed):
    from peft import LoraConfig, get_peft_model

    shares = {}
    for mode in ("nearest", "auto"):
        monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", mode)
        torch.manual_seed(4)
        if packed:
            layer = _gguf_layer(1024, 256)
            base = layer.dequantize_weight(torch.float32)
        else:
            layer = nn.Linear(1024, 256, bias = False, dtype = torch.bfloat16)
            base = layer.weight.detach().float().clone()
        model = get_peft_model(
            _Tiny(layer), LoraConfig(r = 8, target_modules = ["q_proj"], init_lora_weights = False)
        )
        wrapped = model.base_model.model.q_proj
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


def _constant_lora(model, name, value):
    layer = model.base_model.model.q_proj
    with torch.no_grad():
        layer.lora_A[name].weight.fill_(1.0)
        layer.lora_B[name].weight.fill_(value / (layer.scaling[name] * layer.r[name]))


def test_a_lora_that_nearest_keeps_is_rounded_to_nearest(monkeypatch):
    """lora_bias takes the float32 merge, where PEFT adds in place."""
    from peft import LoraConfig, get_peft_model

    monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING", raising = False)
    torch.manual_seed(5)
    layer = nn.Linear(512, 64, dtype = torch.bfloat16)
    base = layer.weight.detach().float().clone()
    config = LoraConfig(r = 8, target_modules = ["q_proj"], lora_bias = True)
    model = get_peft_model(_Tiny(layer), config)
    _constant_lora(model, "default", 0.05)
    merged = model.merge_and_unload().q_proj.weight
    assert torch.equal(merged, (base + 0.05).bfloat16())


def test_two_light_loras_that_only_survive_together_are_kept(monkeypatch):
    from peft import LoraConfig, get_peft_model

    monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING", raising = False)
    layer = nn.Linear(512, 64, bias = False, dtype = torch.bfloat16)
    nn.init.ones_(layer.weight)
    config = LoraConfig(r = 8, target_modules = ["q_proj"])
    model = get_peft_model(_Tiny(layer), config)
    model.add_adapter("second", config)
    for name in ("default", "second"):
        _constant_lora(model, name, 0.45 * 2.0**-7)
    merged = model.merge_and_unload(adapter_names = ["default", "second"]).q_proj.weight
    assert (merged.float() - 1).mean().item() == pytest.approx(0.9 * 2.0**-7, rel = 0.15)


@pytest.mark.parametrize("safe_merge", [False, True])
def test_a_lora_is_not_lost_by_rounding_its_delta_first(monkeypatch, safe_merge):
    """PEFT rounds the delta of a 16-bit adapter, and any delta under safe_merge, before it adds it."""
    from peft import LoraConfig, get_peft_model

    monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING", raising = False)
    layer = nn.Linear(512, 64, bias = False, dtype = torch.bfloat16)
    nn.init.ones_(layer.weight)
    config = LoraConfig(r = 2, lora_alpha = 2, target_modules = ["q_proj"])
    model = get_peft_model(_Tiny(layer), config, autocast_adapter_dtype = safe_merge)
    wrapped = model.base_model.model.q_proj
    with torch.no_grad():
        wrapped.lora_A["default"].weight.fill_(1.0)
        wrapped.lora_B["default"].weight.copy_(torch.tensor([2.0**-8, 2.0**-20]))
    assert (wrapped.lora_B["default"].weight.dtype == torch.float32) == safe_merge
    merged = model.merge_and_unload(safe_merge = safe_merge).q_proj.weight
    assert (merged.float() - 1).mean().item() > 0.85 * 2.0**-8


@pytest.mark.parametrize("kind", ["dora", "two_adapters", "second_nan", "lora_bias"])
def test_safe_merge_refuses_a_broken_lora_and_leaves_the_layer(monkeypatch, kind):
    from peft import LoraConfig, get_peft_model

    monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING", raising = False)
    torch.manual_seed(1)
    layer = nn.Linear(512, 64, bias = kind == "lora_bias", dtype = torch.float16)
    config = LoraConfig(
        r = 8,
        target_modules = ["q_proj"],
        init_lora_weights = False,
        use_dora = kind == "dora",
        lora_bias = kind == "lora_bias",
    )
    model = get_peft_model(_Tiny(layer), config)
    names = ["default"]
    if kind in ("two_adapters", "second_nan"):
        model.add_adapter("second", config)
        names.append("second")
    wrapped = model.base_model.model.q_proj
    with torch.no_grad():
        for name in names:
            # PEFT 0.18 leaves the second adapter in float16, which cannot hold 1e6.
            wrapped.lora_A[name].float(), wrapped.lora_B[name].float()
            wrapped.lora_B[name].weight[0] = 1e6
        if kind == "second_nan":
            wrapped.lora_B["default"].weight[0] = 0.0
            wrapped.lora_B["second"].weight[0] = float("nan")
        if kind == "dora":
            wrapped.lora_magnitude_vector["default"].weight[0] = 1e7
    before = {name: value.clone() for name, value in layer.state_dict().items()}
    with pytest.raises(ValueError, match = "NaNs detected"):
        model.merge_and_unload(safe_merge = True, adapter_names = names)
    assert wrapped.merged_adapters == []
    after = layer.state_dict()
    assert all(after[k].dtype == v.dtype and torch.equal(after[k], v) for k, v in before.items())


_CPU_PROBE = r"""
import json
import threading
import torch
from unsloth import _cpu_init
import peft

if GGUF:  # its patches wrap the same PEFT methods
    _cpu_init._import_without_triton("models.gguf_packed").patch_peft_for_gguf_packed_linears()
torch.manual_seed(4)
start, shares = threading.Barrier(3), []


def model():
    net = torch.nn.Sequential(torch.nn.Linear(1024, 256, bias = False, dtype = torch.bfloat16))
    base = net[0].weight.detach().float().clone()
    net = peft.get_peft_model(net, peft.LoraConfig(r = 8, target_modules = ["0"], init_lora_weights = False))
    layer = net.base_model.model[0]
    with torch.no_grad():
        layer.lora_B["default"].weight *= 5e-4 * base.norm() / layer.get_delta_weight("default").float().norm()
    delta = (layer.lora_B["default"].weight.float() @ layer.lora_A["default"].weight.float()).detach()
    return net, base, delta


def merge(net, base, delta):
    start.wait()
    change = net.merge_and_unload()[0].weight.detach().float() - base
    shares.append(float((change * delta).sum() / delta.square().sum()))


threads = [threading.Thread(target = merge, args = model()) for _ in range(3)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
print("PROBE " + json.dumps(shares))
"""


@pytest.mark.parametrize("gguf", [False, True])
def test_the_cpu_backend_keeps_a_light_lora(gguf):
    """Runs in a subprocess: importing unsloth._cpu_init installs the CPU backend process-wide."""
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
        [sys.executable, "-c", f"GGUF = {gguf}\n{_CPU_PROBE}"],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(root),
        timeout = 600,
    )
    lines = [line for line in out.stdout.splitlines() if line.startswith("PROBE ")]
    assert lines, out.stdout[-2000:] + out.stderr[-4000:]
    shares = json.loads(lines[0][6:])
    assert len(shares) == 3 and all(0.95 < share < 1.05 for share in shares), (
        out.stdout[-3000:] + out.stderr[-3000:]
    )
