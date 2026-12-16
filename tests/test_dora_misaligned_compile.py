# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""DoRA layers whose output width Inductor's pad_mm pads (e.g. Qwen4's 4-wide block_inject_weight) run their combine
eagerly under torch.compile: the padded output's strided slice is saved for backward, and with dynamic shapes the
compiled backward asserted its stride from the first traced length ("expected size 2==2, stride 376==512")."""

import importlib.util
import os
import sys

import pytest
import torch
import torch.nn.functional as F
from real_accelerator import has_real_cuda  # tests/_shared, on sys.path via tests/conftest.py

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.path.join(_ROOT, "unsloth", "kernels", "dora.py")


def _load(monkeypatch):
    peft = pytest.importorskip("peft")
    from peft.tuners.lora import dora as peft_dora

    original = peft_dora.DoraLinearLayer.forward
    monkeypatch.setattr(
        peft_dora.DoraLinearLayer, "forward", getattr(original, "_unsloth_original", original)
    )
    monkeypatch.delenv("UNSLOTH_DORA_FACTORED_NORM", raising = False)
    monkeypatch.delenv("UNSLOTH_DORA_TRACED_DEQUANT", raising = False)
    spec = importlib.util.spec_from_file_location("_unsloth_kernels_dora_misaligned", _PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    assert mod.patch_peft_dora_factored_norm()
    return peft, mod


def _dora_layer(peft, out_features, dtype, device):
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(64, out_features, bias = False))
    cfg = peft.LoraConfig(
        r = 8, lora_alpha = 16, use_dora = True, target_modules = ["0"], init_lora_weights = False
    )
    model = peft.get_peft_model(net, cfg).to(device = device, dtype = dtype)
    return model.base_model.model[0]


def _fn(layer):
    def fn(x):
        # PEFT's LoRA Linear.forward: the base result is computed in the same graph and passed to DoRA.
        base = layer.base_layer(x)
        out = layer.lora_magnitude_vector["default"](
            x,
            lora_A = layer.lora_A["default"],
            lora_B = layer.lora_B["default"],
            scaling = layer.scaling["default"],
            base_layer = layer.base_layer,
            base_result = base,
        )
        return 2 * torch.sigmoid((base + out) / 4)

    return fn


@pytest.mark.parametrize(
    "out_features, dtype, eager",
    [
        (4, torch.float16, True),
        (12, torch.bfloat16, True),
        (6, torch.float32, True),
        (48, torch.float16, False),
        (8, torch.bfloat16, False),
        (4, torch.float32, False),
    ],
)
def test_pad_mm_misaligned_width(monkeypatch, out_features, dtype, eager):
    _, mod = _load(monkeypatch)
    assert mod._pad_mm_slices(torch.empty(2, 3, out_features, dtype = dtype)) is eager


@pytest.mark.parametrize("out_features, breaks", [(4, True), (48, False)])
def test_misaligned_layer_leaves_the_graph(monkeypatch, out_features, breaks):
    peft, mod = _load(monkeypatch)
    layer = _dora_layer(peft, out_features, torch.bfloat16, "cpu")
    x = torch.randn(2, 5, 64, dtype = torch.bfloat16)
    fn = _fn(layer)
    eager = fn(x)
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    traced = torch.compile(fn, backend = "eager")(x)
    torch.testing.assert_close(traced, eager)
    assert (sum(counters["graph_break"].values()) > 0) is breaks


def test_misaligned_layer_stays_traced_under_fullgraph(monkeypatch):
    # A graph break is Unsupported under fullgraph=True, so the layer keeps the traced path there.
    peft, mod = _load(monkeypatch)
    layer = _dora_layer(peft, 4, torch.bfloat16, "cpu")
    x = torch.randn(2, 5, 64, dtype = torch.bfloat16)
    fn = _fn(layer)
    eager = fn(x)
    torch._dynamo.reset()
    traced = torch.compile(fn, backend = "eager", fullgraph = True)(x)
    torch.testing.assert_close(traced, eager)


@pytest.mark.skipif(not has_real_cuda(), reason = "Inductor pad_mm on CUDA")
def test_misaligned_dora_compiles_backward_across_lengths(monkeypatch):
    peft, mod = _load(monkeypatch)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(1024, 4, bias = False))
    cfg = peft.LoraConfig(
        r = 8, lora_alpha = 16, use_dora = True, target_modules = ["0"], init_lora_weights = False
    )
    layer = peft.get_peft_model(net, cfg).to(device = "cuda", dtype = torch.float16).base_model.model[0]
    pre = torch.nn.Linear(1024, 1024, bias = False).to(device = "cuda", dtype = torch.float16)
    dora = _fn(layer)

    def fn(h):
        return dora(F.silu(pre(h)))

    # force_shape_pad makes pad_mm pad the 4-wide matmul on any GPU (otherwise it benchmarks first). On main the
    # second length failed with "expected size 2==2, stride 376==512 at dim=0".
    torch._dynamo.reset()
    compiled = torch.compile(
        fn, dynamic = True, options = {"shape_padding": True, "force_shape_pad": True}
    )
    for length in (64, 47, 51, 128, 37):
        h = torch.randn(2, length, 1024, dtype = torch.float16, device = "cuda", requires_grad = True)
        compiled(h).float().sum().backward()
        assert torch.isfinite(h.grad).all()
