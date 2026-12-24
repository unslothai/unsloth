# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Windows installed Triton but refuses one of its files: `import unsloth` works, on plain PyTorch, and says so once."""

import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BODY = """
import importlib.machinery as machinery, os, sys
import torch
MESSAGE = "DLL load failed while importing libtriton: An Application Control policy has blocked this file."
refusals = %(refusals)d
class Refused:
    def create_module(self, spec):
        raise ImportError(MESSAGE, name = spec.name)
    def exec_module(self, module):
        pass
find = machinery.PathFinder.find_spec.__func__
def find_spec(cls, name, path = None, target = None):
    global refusals
    if name == "triton._C.libtriton" and refusals:
        refusals -= 1
        return machinery.ModuleSpec(name, Refused(), origin = "libtriton.pyd")
    return find(cls, name, path, target)
machinery.PathFinder.find_spec = classmethod(find_spec)

# Only _triton_off.py sees Windows here; the rest of the import stays this host's.
import types, importlib.util
sys.path.insert(0, %(root)r)
windows = types.ModuleType("windows_sys")
windows.__dict__.update({k: v for k, v in vars(sys).items() if not k.startswith("__")})
windows.platform = "win32"
load = machinery.SourceFileLoader.exec_module
def exec_module(self, module):
    load(self, module)
    if module.__name__ == "unsloth._triton_off":
        module.sys = windows
machinery.SourceFileLoader.exec_module = exec_module
import unsloth
machinery.SourceFileLoader.exec_module = load
from unsloth import _triton_off
from unsloth.kernels import cross_entropy_loss
import bitsandbytes as bnb
w = torch.randn(8, 128)
layer = bnb.nn.Linear4bit(128, 8, bias = False, quant_type = "nf4", compute_dtype = torch.float32)
layer.weight = bnb.nn.Params4bit(w.clone(), requires_grad = False, quant_type = "nf4", module = layer).to("cpu")
x = torch.randn(3, 128, requires_grad = True)
layer(x).sum().backward()
error = float((bnb.functional.dequantize_4bit(layer.weight.data, layer.weight.quant_state) - w).norm() / w.norm())
print("R", _triton_off.IS_OFF, sys.modules.get("triton", 0) is None, error < 0.15, bool(x.grad.abs().sum() > 0))
"""


@pytest.mark.parametrize("refusals,off", [(1, False), (10_000, True)], ids = ["once", "always"])
def test_import_unsloth_when_libtriton_is_refused(refusals, off):
    pytest.importorskip("triton")
    env = dict(os.environ, UNSLOTH_ALLOW_CPU = "1", CUDA_VISIBLE_DEVICES = "", UNSLOTH_BNB_SHIM = "1")
    env.pop("TRITON_INTERPRET", None)
    out = subprocess.run(
        [sys.executable, "-c", BODY % {"refusals": refusals, "root": ROOT}],
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    line = [x for x in out.stdout.splitlines() if x.startswith("R ")]
    assert line == [f"R {off} {off} True True"], out.stdout[-1500:] + out.stderr[-3000:]
    assert out.stdout.count("Windows did not let Triton load") == int(off)
