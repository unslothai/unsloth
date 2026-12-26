# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DoRA on weights that load_in_fp8 converted: torchao's Float8Tensor has no storage of its own, and the norm cache read
its address. The first training step stopped, eager and compiled."""

import importlib.util
import os
import sys

import pytest
import torch
from torch.optim import optimizer as torch_optimizer

pytest.importorskip("peft")
torchao = pytest.importorskip("torchao.quantization")
if not hasattr(torchao, "Float8WeightOnlyConfig"):
    pytest.skip("this torchao has no FP8 weights", allow_module_level = True)
from peft import LoraConfig, get_peft_model  # noqa: E402
from peft.tuners.lora import dora as peft_dora  # noqa: E402

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def factored(monkeypatch):
    hooks = torch_optimizer._global_optimizer_post_hooks.copy()  # the loaded module adds its own
    monkeypatch.setattr(torch_optimizer, "_global_optimizer_post_hooks", hooks)
    original = peft_dora.DoraLinearLayer.forward
    original = getattr(original, "_unsloth_original", original)
    monkeypatch.setattr(peft_dora.DoraLinearLayer, "forward", original)
    for name in ("UNSLOTH_DORA_FACTORED_NORM", "UNSLOTH_DORA_NORM_CACHE"):
        monkeypatch.delenv(name, raising = False)
    path = os.path.join(_ROOT, "unsloth", "kernels", "dora.py")
    spec = importlib.util.spec_from_file_location("_unsloth_kernels_dora_fp8", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)

    def patch():
        assert module.patch_peft_dora_factored_norm()
        return module

    return patch


def _model():
    torch.manual_seed(0)
    base = torch.nn.Sequential()
    base.add_module("q_proj", torch.nn.Linear(64, 32, bias = False, dtype = torch.bfloat16))
    torchao.quantize_(base, torchao.Float8WeightOnlyConfig())
    assert hasattr(type(base.q_proj.weight), "__tensor_flatten__"), type(base.q_proj.weight)
    config = LoraConfig(
        r = 4, lora_alpha = 8, use_dora = True, target_modules = ["q_proj"], init_lora_weights = False
    )
    model = get_peft_model(base, config)
    for name, parameter in model.named_parameters():
        if "lora_" in name:
            parameter.data = parameter.data.to(torch.bfloat16)
    return model.train()


def _step(model, run):
    x = torch.randn(3, 64, dtype = torch.bfloat16, generator = torch.Generator().manual_seed(1))
    outputs = []
    for _ in range(2):  # the second pass is the one a cache would serve
        model.zero_grad(set_to_none = True)
        out = run(x)
        out.float().square().mean().backward()
        outputs.append(out.detach().float())
    grads = {n: p.grad.float() for n, p in model.named_parameters() if p.grad is not None}
    assert torch.equal(outputs[0], outputs[1])
    return outputs[0], grads


@pytest.mark.parametrize("compiled", [False, True], ids = ["eager", "compiled"])
def test_dora_trains_on_fp8_weights_like_peft(factored, compiled):
    model = _model()
    want, want_grads = _step(model, model)
    module = factored()
    model = _model()
    got, grads = _step(model, torch.compile(model, backend = "aot_eager") if compiled else model)
    assert compiled or module.STATS["factored"] > 0, module.STATS
    assert torch.allclose(got, want, rtol = 2e-2, atol = 2e-2)
    assert len(grads) == 3 and grads.keys() == want_grads.keys()
    for name in grads:
        cosine = torch.nn.functional.cosine_similarity(
            grads[name].flatten(), want_grads[name].flatten(), dim = 0
        )
        assert cosine > 0.999, (name, float(cosine))
