# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, sys
import unsloth
import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import dora as peft_dora

torch.manual_seed(0)
patched = peft_dora.DoraLinearLayer.forward
original = getattr(patched, "_unsloth_original", patched)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(96, 80, bias = False)

    def forward(self, x):
        return self.proj(x)


def build():
    torch.manual_seed(0)
    net = Net().to(torch.bfloat16)
    model = get_peft_model(net, LoraConfig(r = 8, lora_alpha = 16, target_modules = ["proj"], use_dora = True))
    lora = model.base_model.model.proj
    with torch.no_grad():
        lora.lora_B["default"].weight.normal_(0, 0.05)
    model.train()
    return model


def run(forward):
    peft_dora.DoraLinearLayer.forward = forward
    try:
        model = build()
        x = torch.randn(4, 96, dtype = torch.bfloat16, generator = torch.Generator().manual_seed(1))
        out = model(x)
        out.float().square().mean().backward()
        lora = model.base_model.model.proj
        grads = [lora.lora_A["default"].weight.grad, lora.lora_B["default"].weight.grad,
                 lora.lora_magnitude_vector["default"].weight.grad]
        return out.detach().float(), [g.detach().float() for g in grads]
    finally:
        peft_dora.DoraLinearLayer.forward = patched


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def fullgraph():
    # Plain Linear weights trace: PEFT's dequantize_module_weight would graph-break.
    model = build()
    x = torch.randn(2, 4, 96, dtype = torch.bfloat16)
    try:
        torch._dynamo.reset()
        torch.compile(model, fullgraph = True, backend = "eager")(x).float().sum().backward()
        return "ok"
    except Exception as exc:
        return f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"


def stale_after_public_invalidate():
    # unsloth.kernels.dora (a second copy of the file) must invalidate the CPU copy's cache too.
    import importlib.util
    import os

    model = build().eval()
    lora = model.base_model.model.proj
    x = torch.randn(2, 4, 96, dtype = torch.bfloat16)
    with torch.no_grad():
        model(x)
        lora.lora_B["default"].weight.data.mul_(3.0)  # skips the version counter
        path = os.path.join(os.path.dirname(unsloth.__file__), "kernels", "dora.py")
        spec = importlib.util.spec_from_file_location("_probe_second_dora", path)
        other = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(other)
        other.invalidate_dora_norm_cache()
        got = model(x)
        dora_mod._NORM_CACHE = False
        want = model(x)
        dora_mod._NORM_CACHE = True
    return not torch.equal(got, want)


dora_mod = sys.modules.get("unsloth._cpu_dora")
before = dict(getattr(dora_mod, "STATS", {}) or {})
out_f, grads_f = run(patched)
after = dict(getattr(dora_mod, "STATS", {}) or {})
out_p, grads_p = run(original)
extra = {}
if dora_mod is not None:
    extra = {"fullgraph": fullgraph(), "stale": stale_after_public_invalidate()}
print("PROBE " + json.dumps({
    "device_type": getattr(unsloth, "DEVICE_TYPE", None),
    "patched": bool(getattr(patched, "_unsloth_factored_norm", False)),
    "factored_calls": after.get("factored", 0) - before.get("factored", 0),
    "out_rel": rel(out_f, out_p),
    "grad_rel": [rel(a, b) for a, b in zip(grads_f, grads_p)],
    "modules": sorted(m for m in sys.modules if m.startswith("unsloth")),
    **extra,
}))
"""


def _probe(env_update):
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "UNSLOTH_ALLOW_CPU",
            "UNSLOTH_FORCE_CPU",
            "UNSLOTH_DISABLE_CPU_FALLBACK",
            "UNSLOTH_DORA_FACTORED_NORM",
        )
    }
    # UNSLOTH_FORCE_GPU_PATH keeps an Apple Silicon host off the MLX backend.
    env.update({"CUDA_VISIBLE_DEVICES": "", "UNSLOTH_FORCE_GPU_PATH": "1", **env_update})
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output = True,
        text = True,
        env = env,
        timeout = 1200,
    )
    for line in out.stdout.splitlines():
        if line.startswith("PROBE "):
            return json.loads(line[6:]), out
    return None, out


def _cpu_probe(env_update = None):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    for name in ("xpu", "npu"):
        try:
            if getattr(torch, name).is_available():
                pytest.skip(reason = f"{name} host: hiding CUDA leaves that accelerator selected")
        except Exception:
            pass
    probe, out = _probe(env_update or {})
    if probe is None and "ROCm" in out.stderr:
        pytest.skip(reason = "ROCm runtime host without a ROCm torch keeps its install hint")
    assert probe is not None, out.stderr[-3000:]
    if probe["device_type"] != "cpu":
        pytest.skip(reason = f"CPU backend not selected (device {probe['device_type']})")
    return probe


def test_cpu_backend_dora_takes_the_factored_norm():
    probe = _cpu_probe()
    assert probe["patched"], "the CPU backend left PEFT's dense DoRA norm in place"
    assert probe["factored_calls"] >= 1
    assert probe["out_rel"] < 2e-2, probe
    assert max(probe["grad_rel"]) < 3e-2, probe
    gpu = [
        m
        for m in probe["modules"]
        if m.split(".")[:2] in (["unsloth", "models"], ["unsloth", "kernels"], ["unsloth", "utils"])
    ]
    assert gpu == [], gpu
    assert probe["fullgraph"] == "ok", probe["fullgraph"]
    assert probe["stale"] is False


def test_cpu_backend_dora_factored_norm_switch_off():
    probe = _cpu_probe({"UNSLOTH_DORA_FACTORED_NORM": "0"})
    assert not probe["patched"]
    assert probe["factored_calls"] == 0
    # Opted out: dora.py is not loaded, so no optimizer hook or custom op is registered.
    assert "unsloth._cpu_dora" not in probe["modules"], probe["modules"]
