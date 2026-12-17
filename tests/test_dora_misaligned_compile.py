# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""DoRA layers whose output width Inductor's pad_mm pads (e.g. Qwen4's 4-wide block_inject_weight) copy the base result
through an opaque op under torch.compile: otherwise the padded output's strided slice is saved for backward, and with
dynamic shapes the compiled backward asserted its stride from the first traced length ("expected size 2==2, stride
376==512"). The layer stays in the graph (no graph break)."""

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


@pytest.mark.parametrize("out_features", [4, 48])
@pytest.mark.parametrize("fullgraph", [False, True])
@pytest.mark.parametrize("slice_bug", [True, False])
def test_misaligned_layer_stays_in_the_graph(monkeypatch, out_features, fullgraph, slice_bug):
    peft, mod = _load(monkeypatch)
    assert mod._HAS_BASE_COPY_OP
    monkeypatch.setattr(mod, "_COPY_ON_CPU", True)  # take the GPU path on CPU
    # torch >= 2.15 has no saved-slice stride bug: the plain combine, without copies
    monkeypatch.setattr(mod, "_PAD_MM_SLICE_BUG", slice_bug)
    layer = _dora_layer(peft, out_features, torch.bfloat16, "cpu")
    x = torch.randn(2, 5, 64, dtype = torch.bfloat16, requires_grad = True)
    fn = _fn(layer)
    eager = fn(x)
    eager.float().sum().backward()
    eager_grads = [x.grad.clone(), layer.lora_magnitude_vector["default"].weight.grad.clone()]
    x.grad = None
    layer.lora_magnitude_vector["default"].weight.grad = None
    from torch._dynamo.utils import counters

    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    counters.clear()
    traced = torch.compile(fn, backend = backend, fullgraph = fullgraph)(x)
    torch.testing.assert_close(traced, eager)
    traced.float().sum().backward()
    torch.testing.assert_close(x.grad, eager_grads[0])
    torch.testing.assert_close(layer.lora_magnitude_vector["default"].weight.grad, eager_grads[1])
    assert sum(counters["graph_break"].values()) == 0
    assert len(graphs) == 1
    copied = any(
        "dora_contiguous_base" in str(node.target) for gm in graphs for node in gm.graph.nodes
    )
    assert copied is (out_features == 4 and slice_bug)


def test_base_copy_op_is_contiguous_identity():
    from torch.library import opcheck

    spec = importlib.util.spec_from_file_location("_unsloth_kernels_dora_copy_op", _PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    assert mod._HAS_BASE_COPY_OP
    padded = torch.randn(2, 7, 8, requires_grad = True)
    base = padded[..., :4]  # the strided slice pad_mm hands back
    out = torch.ops.unsloth.dora_contiguous_base(base)
    assert out.is_contiguous() and torch.equal(out, base)
    (out * torch.arange(4.0)).sum().backward()
    torch.testing.assert_close(padded.grad[..., :4], torch.arange(4.0).expand(2, 7, 4))
    assert not padded.grad[..., 4:].any()
    opcheck(
        torch.ops.unsloth.dora_contiguous_base.default, (torch.randn(3, 8)[:, :5].requires_grad_(),)
    )


def test_misaligned_peft_fallback_runs_eagerly(monkeypatch):
    # A float32 base keeps PEFT's own combine, which cannot copy the saved results: the misaligned layer runs eagerly.
    peft, mod = _load(monkeypatch)
    monkeypatch.setattr(mod, "_COPY_ON_CPU", True)
    monkeypatch.setattr(mod, "_PAD_MM_SLICE_BUG", True)
    layer = _dora_layer(peft, 6, torch.float32, "cpu")
    x = torch.randn(2, 5, 64)
    fn = _fn(layer)
    eager = fn(x)
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    traced = torch.compile(fn, backend = "eager")(x)
    torch.testing.assert_close(traced, eager)
    assert sum(counters["graph_break"].values()) > 0


def test_misaligned_peft_fallback_stays_traced_under_fullgraph(monkeypatch):
    # A graph break is Unsupported under fullgraph=True, so the fallback keeps PEFT's traced forward there.
    peft, mod = _load(monkeypatch)
    from peft.tuners.lora import dora as peft_dora

    monkeypatch.setattr(mod, "_COPY_ON_CPU", True)
    monkeypatch.setattr(mod, "_PAD_MM_SLICE_BUG", True)
    # PEFT's own dequantize_module_weight is not traceable on every torch: read the plain weight instead.
    monkeypatch.setattr(peft_dora, "dequantize_module_weight", lambda module: module.weight)
    layer = _dora_layer(peft, 6, torch.float32, "cpu")
    x = torch.randn(2, 5, 64)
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


def test_misaligned_dora_compiles_backward_across_lengths_cpu_pad_mm(monkeypatch):
    # The same failure on CPU: let Inductor's pad_mm pad CPU matmuls (it only pads CUDA / XPU) and take the copy path.
    pad_mm = pytest.importorskip("torch._inductor.fx_passes.pad_mm")
    if not hasattr(pad_mm, "check_device") or not hasattr(pad_mm, "has_triton"):
        pytest.skip(
            reason = "pad_mm internals moved: no check_device / has_triton to let it pad CPU matmuls"
        )
    monkeypatch.setattr(pad_mm, "check_device", lambda a, b: True)
    monkeypatch.setattr(pad_mm, "has_triton", lambda: True)
    peft, mod = _load(monkeypatch)
    monkeypatch.setattr(mod, "_COPY_ON_CPU", True)
    monkeypatch.setattr(mod, "_PAD_MM_SLICE_BUG", True)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(256, 4, bias = False))
    cfg = peft.LoraConfig(
        r = 8, lora_alpha = 16, use_dora = True, target_modules = ["0"], init_lora_weights = False
    )
    layer = peft.get_peft_model(net, cfg).to(dtype = torch.float16).base_model.model[0]
    pre = torch.nn.Linear(256, 256, bias = False).to(dtype = torch.float16)
    dora = _fn(layer)

    def fn(h):
        return dora(F.silu(pre(h)))

    torch._dynamo.reset()
    compiled = torch.compile(
        fn, dynamic = True, options = {"shape_padding": True, "force_shape_pad": True}
    )
    for length in (64, 47, 51):
        h = torch.randn(2, length, 256, dtype = torch.float16, requires_grad = True)
        compiled(h).float().sum().backward()
        ref = h.detach().clone().requires_grad_(True)
        fn(ref).float().sum().backward()
        torch.testing.assert_close(h.grad, ref.grad, rtol = 1e-2, atol = 1e-3)
