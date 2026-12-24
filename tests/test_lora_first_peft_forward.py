# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""LoRA layers on PEFT's forward (vision models, FastModel) add the LoRA before the base output is rounded to bfloat16:
a small LoRA keeps its effect in the output and in the input gradient."""

from __future__ import annotations

import copy
import pickle

import pytest
import torch
import unsloth  # noqa: F401

peft = pytest.importorskip("peft")

from unsloth.kernels import fast_lora as FL  # noqa: E402
from unsloth_zoo import compiler  # noqa: E402

IN, OUT, RANK = 256, 192, 8
SMALL = 0.0002  # LoRA size over weight size


@pytest.fixture(autouse = True)
def _unsloth_peft_forwards(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("UNSLOTH_LORA_FIRST_PEFT", raising = False)
    saved = [(cls, cls.__dict__.get("forward")) for cls, _, _ in compiler.get_lora_layer_modules()]
    compiler.patch_lora_forwards({})
    FL.LORA_FIRST_PEFT_STATS.clear()
    yield
    for cls, forward in saved:
        if forward is not None:
            cls.forward = forward


class _Net(torch.nn.Module):
    def __init__(self, bias = True):
        super().__init__()
        self.proj = torch.nn.Linear(IN, OUT, bias = bias)

    def forward(self, x):
        return self.proj(x)


def _model(
    size = SMALL,
    dtype = torch.bfloat16,
    bias = True,
    enable = True,
    **config,
):
    torch.manual_seed(0)
    net = _Net(bias).to(dtype).requires_grad_(False)
    config = {"r": RANK, "lora_alpha": RANK, "target_modules": ["proj"], **config}
    model = peft.get_peft_model(net, peft.LoraConfig(**config))
    layer = model.base_model.model.proj
    a, b = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    with torch.no_grad():
        b.normal_()
        b.mul_(size * layer.base_layer.weight.float().norm() / (b @ a).norm())
    if enable:
        assert FL.enable_lora_first_peft_forward(model) == 1
    return model, layer


def _x(*shape, dtype = torch.bfloat16):
    return torch.randn(*(shape or (8, 512)), IN, generator = torch.Generator().manual_seed(1)).to(
        dtype
    )


def _run(
    layer,
    x,
    autocast = False,
    seed = 3,
):
    for p in layer.parameters():
        p.grad = None
    x = x.clone().requires_grad_(True)
    torch.manual_seed(seed)
    with torch.autocast("cpu", torch.bfloat16, enabled = autocast):
        y = layer(x)
    dy = torch.randn(y.shape, generator = torch.Generator().manual_seed(2))
    y.backward(dy.to(y.dtype))
    return (
        y.detach(),
        x.grad,
        {n: p.grad for n, p in layer.named_parameters() if p.grad is not None},
    )


def _share(change, exact):
    return float((change.double() * exact.double()).sum() / exact.double().square().sum())


def _kept(layer, x, **kw):
    """Shares of the exact LoRA term left in the output and in the input gradient."""
    b = layer.lora_B["default"].weight
    y1, g1, grads = _run(layer, x, **kw)
    saved = b.detach().clone()
    with torch.no_grad():
        b.zero_()
    y0, g0, _ = _run(layer, x, **kw)
    with torch.no_grad():
        b.copy_(saved)
    a, b, s = layer.lora_A["default"].weight.double(), saved.double(), layer.scaling["default"]
    dy = torch.randn(y1.shape, generator = torch.Generator().manual_seed(2)).to(y1.dtype).double()
    out = _share(y1.double() - y0.double(), s * (x.double() @ a.T) @ b.T)
    return out, _share(g1.double() - g0.double(), s * (dy @ b) @ a), grads, dy


@pytest.mark.parametrize("base_bias", [False, True])
@pytest.mark.parametrize("shape", [(4096,), (8, 512), (4, 8, 128)])
def test_a_small_lora_keeps_its_effect(base_bias, shape):
    _, layer = _model(bias = base_bias)
    out, dx, grads, dy = _kept(layer, _x(*shape))
    assert FL.LORA_FIRST_PEFT_STATS == {"fused": 2}
    if base_bias:
        # The base's own bias is one more rounding, after the sum.
        assert out > 0.9
    else:
        assert out == pytest.approx(1, abs = 0.02)
    assert dx == pytest.approx(1, abs = 0.02)
    a, b = layer.lora_A["default"].weight.double(), layer.lora_B["default"].weight.double()
    x, dy = _x(*shape).double().flatten(0, -2), dy.flatten(0, -2)
    for name, exact in (("lora_A", (dy @ b).T @ x), ("lora_B", dy.T @ (x @ a.T))):
        grad = grads[f"{name}.default.weight"].double()
        assert float((grad - exact).norm() / exact.norm()) < 0.01


def test_peft_order_drops_most_of_it():
    """What the marked layer replaces, so the test above can fail."""
    _, layer = _model(enable = False)
    out, dx, _, _ = _kept(layer, _x())
    assert out < 0.6 and dx < 0.6
    assert not FL.LORA_FIRST_PEFT_STATS


def test_float32_input_and_weight_under_autocast():
    for dtype in (torch.bfloat16, torch.float32):
        FL.LORA_FIRST_PEFT_STATS.clear()
        _, layer = _model(dtype = dtype, bias = False)
        x = _x(dtype = torch.float32)
        y, gx, _ = _run(layer, x, autocast = True)
        assert y.dtype is torch.bfloat16 and gx.dtype is torch.float32
        # x itself is rounded to bfloat16 by autocast: compare against that x.
        out, _, _, _ = _kept(layer, _x().float(), autocast = True)
        assert out == pytest.approx(1, abs = 0.02)
        assert set(FL.LORA_FIRST_PEFT_STATS) == {"fused"}


@pytest.mark.parametrize("dropout,lora_bias", [(0.25, False), (0.0, True), (0.25, True)])
def test_dropout_and_lora_bias(dropout, lora_bias):
    _, layer = _model(bias = False, lora_dropout = dropout, lora_bias = lora_bias)
    layer.train()
    x = _x()
    y1, g1, grads = _run(layer, x)
    b = layer.lora_B["default"].weight
    saved = b.detach().clone()
    with torch.no_grad():
        b.zero_()
    y0, g0, _ = _run(layer, x)
    with torch.no_grad():
        b.copy_(saved)
    assert FL.LORA_FIRST_PEFT_STATS == {"fused": 2}
    a = layer.lora_A["default"].weight.double()
    torch.manual_seed(3)
    dropped = torch.nn.functional.dropout(x, dropout, True).double()
    dy = torch.randn(y1.shape, generator = torch.Generator().manual_seed(2)).to(x.dtype).double()
    exact = (dropped @ a.T) @ saved.double().T
    assert _share(y1.double() - y0.double(), exact) == pytest.approx(1, abs = 0.03)
    mask = (dropped != 0) / (1 - dropout) if dropout else 1.0
    exact = (dy @ saved.double()) @ a * mask
    assert _share(g1.double() - g0.double(), exact) == pytest.approx(1, abs = 0.03)
    exact = (dy @ saved.double()).flatten(0, 1).T @ dropped.flatten(0, 1)
    grad = grads["lora_A.default.weight"].double()
    assert float((grad - exact).norm() / exact.norm()) < 0.01
    if lora_bias:
        assert torch.allclose(grads["lora_B.default.bias"].double(), dy.sum((0, 1)), rtol = 0.02)


def _hook(module):
    module.register_forward_hook(lambda *_: None)


def _pre_hook(module):
    module.register_forward_pre_hook(lambda *_: None)


def _replaced_forward(module):
    forward = module.forward
    module.forward = lambda x: forward(x)


def _accelerate_hook(module):
    # Offload for the base only: the compiled PEFT forward reads lora_A / lora_B without calling them.
    hooks = pytest.importorskip("accelerate.hooks")
    offload = module.weight.shape == (OUT, IN) if hasattr(module, "weight") else False
    hooks.add_hook_to_module(
        module, hooks.AlignDevicesHook(execution_device = "cpu", offload = offload)
    )


@pytest.mark.parametrize("which", ["base_layer", "lora_A", "lora_B", "lora_dropout"])
@pytest.mark.parametrize("install", [_hook, _pre_hook, _replaced_forward, _accelerate_hook])
def test_hooks_and_replaced_forwards_keep_peft(which, install):
    results = []
    for enable in (False, True):
        _, layer = _model(enable = enable)
        target = getattr(layer, which)
        install(target if which == "base_layer" else target["default"])
        FL.LORA_FIRST_PEFT_STATS.clear()
        x = _x()
        results.append(layer(x).detach())
    assert torch.equal(*results)
    assert "fused" not in FL.LORA_FIRST_PEFT_STATS and sum(FL.LORA_FIRST_PEFT_STATS.values()) == 1


def _second_adapter(model, layer):
    model.add_adapter("other", peft.LoraConfig(r = 4, target_modules = ["proj"]))
    model.base_model.set_adapter(["default", "other"])


CASES = {
    "disabled": (lambda model, layer: model.base_model.disable_adapter_layers(), {}),
    "merged": (lambda model, layer: layer.merge(), {}),
    "two adapters": (_second_adapter, {}),
    "dora": (lambda model, layer: None, {"use_dora": True}),
    "trainable base": (lambda model, layer: layer.base_layer.weight.requires_grad_(True), {}),
    "global hook": (lambda model, layer: None, {}),
}


@pytest.mark.parametrize("case", CASES)
def test_everything_else_keeps_peft_bit_for_bit(case):
    change, config = CASES[case]
    results = []
    for enable in (False, True):
        model, layer = _model(size = 0.05, enable = enable, **config)
        change(model, layer)
        FL.LORA_FIRST_PEFT_STATS.clear()
        handle = None
        if case == "global hook":
            handle = torch.nn.modules.module.register_module_forward_hook(lambda *_: None)
        try:
            results.append(layer(_x()).detach())
        finally:
            if handle is not None:
                handle.remove()
    assert torch.equal(*results)
    assert "fused" not in FL.LORA_FIRST_PEFT_STATS and FL.LORA_FIRST_PEFT_STATS


def test_other_dtypes_arguments_and_one_token_keep_peft():
    _, layer = _model(dtype = torch.float32)
    layer(_x(dtype = torch.float32))
    _, layer = _model()
    layer(_x(), adapter_names = ["default", "default"])
    with torch.no_grad():
        layer(_x(1, 1))
    assert "fused" not in FL.LORA_FIRST_PEFT_STATS
    layer(_x(1, 1))
    assert FL.LORA_FIRST_PEFT_STATS["fused"] == 1


@pytest.mark.parametrize("config", [{}, {"lora_dropout": 0.25}, {"lora_bias": True}])
def test_an_input_without_gradient_costs_no_base_gemm(config):
    """The first trained layer: PEFT's forward never computes that input gradient either."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class _BaseGemms(TorchDispatchMode):
        count = 0

        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            shapes = [tuple(a.shape) for a in args if isinstance(a, torch.Tensor)]
            if "mm" in func.overloadpacket.__name__ and (OUT, IN) in shapes:
                self.count += 1
            return func(*args, **(kwargs or {}))

    grads = []
    for needs_grad in (True, False):
        _, layer = _model(size = 0.05, **config)
        layer.train()
        torch.manual_seed(3)
        y = layer(_x().requires_grad_(needs_grad))
        with _BaseGemms() as gemms:
            y.sum().backward()
        assert gemms.count == needs_grad
        grads.append({n: p.grad for n, p in layer.named_parameters() if p.grad is not None})
    assert FL.LORA_FIRST_PEFT_STATS == {"fused": 2}
    assert grads[0].keys() == grads[1].keys()
    assert all(torch.equal(grads[0][n], grads[1][n]) for n in grads[0])


def test_a_meta_model_keeps_peft():
    model, layer = _model()
    model.to("meta")
    y = layer(torch.empty(2, 4, IN, device = "meta", dtype = torch.bfloat16))
    assert y.shape == (2, 4, OUT) and FL.LORA_FIRST_PEFT_STATS == {"devices": 1}


def test_the_vllm_rounding_scope_keeps_peft():
    from unsloth.kernels.utils import vllm_lora_rounding

    _, layer = _model()
    with vllm_lora_rounding():
        layer(_x())
    assert dict(FL.LORA_FIRST_PEFT_STATS) == {"weight format": 1}


def test_switch_and_fsdp_mark_nothing(monkeypatch):
    model, layer = _model()
    monkeypatch.setenv("UNSLOTH_LORA_FIRST_PEFT", "0")
    assert FL.enable_lora_first_peft_forward(model) == 0
    assert "_unsloth_fused_lora_forward" not in layer.base_layer.__dict__
    monkeypatch.delenv("UNSLOTH_LORA_FIRST_PEFT")
    monkeypatch.setenv("ACCELERATE_USE_FSDP", "true")
    assert FL.enable_lora_first_peft_forward(model) == 0


def test_an_fp8_base_keeps_its_own_forward():
    model, layer = _model(enable = False)
    layer.base_layer.__dict__.update(_unsloth_fp8_lora = object(), _unsloth_fused_lora_forward = "own")
    assert FL.enable_lora_first_peft_forward(model) == 0
    assert layer.base_layer.__dict__["_unsloth_fused_lora_forward"] == "own"


def test_the_output_can_be_changed_in_place():
    _, layer = _model(size = 0.05, bias = False)
    for shape in ((64,), (2, 32), (2, 4, 8)):
        y = layer(_x(*shape))
        y += 1
        y.sum().backward()
    assert FL.LORA_FIRST_PEFT_STATS == {"fused": 3}


@pytest.mark.parametrize("reentrant", [False, True])
def test_checkpointing_with_dropout(reentrant):
    from torch.utils.checkpoint import checkpoint

    _, layer = _model(size = 0.05, lora_dropout = 0.25)
    layer.train()
    plain = _run(layer, _x())
    forward = layer.forward
    for p in layer.parameters():
        p.grad = None
    x = _x().requires_grad_(True)
    torch.manual_seed(3)
    y = checkpoint(forward, x, use_reentrant = reentrant)
    y.backward(torch.randn(y.shape, generator = torch.Generator().manual_seed(2)).to(y.dtype))
    assert torch.equal(y, plain[0]) and torch.equal(x.grad, plain[1])
    assert torch.equal(layer.lora_A["default"].weight.grad, plain[2]["lora_A.default.weight"])


def test_a_layer_called_twice_keeps_both_gradients():
    """Tied modules: the op keeps nothing on the module."""
    _, layer = _model(size = 0.05, bias = False)
    x1, x2 = _x(), _x() * 2
    parts = [_run(layer, x)[2]["lora_A.default.weight"] for x in (x1, x2)]
    for p in layer.parameters():
        p.grad = None
    ys = [layer(x) for x in (x1, x2)]
    for y in ys:
        y.backward(torch.randn(y.shape, generator = torch.Generator().manual_seed(2)).to(y.dtype))
    assert torch.allclose(
        layer.lora_A["default"].weight.grad, parts[0] + parts[1], rtol = 1e-2, atol = 1e-4
    )


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("base_bias", [False, True])
@pytest.mark.parametrize(
    "config",
    [{}, {"lora_dropout": 0.25}, {"lora_bias": True}, {"lora_dropout": 0.25, "lora_bias": True}],
)
def test_compiled(config, base_bias, backend):
    _, layer = _model(size = 0.05, bias = base_bias, **config)
    layer.train()
    eager = _run(layer, _x())
    compiled = _run_compiled(layer, backend)
    # Before torch 2.11 the compiled layer runs PEFT's order, as without the mark.
    # A compiled dropout may draw another mask: the LoRA weights' gradients then differ by it, but never vanish.
    dropout = "lora_dropout" in config
    for got, want in zip(compiled[:2], eager[:2]):
        assert float((got - want).norm() / want.norm()) < (0.1 if dropout else 0.02)
    assert compiled[2].keys() == eager[2].keys() and len(eager[2]) == 2 + ("lora_bias" in config)
    for name, grad in eager[2].items():
        assert float((compiled[2][name] - grad).norm() / grad.norm()) < (
            0.9 if dropout else 0.02
        ), name


def _run_compiled(layer, backend):
    for p in layer.parameters():
        p.grad = None
    x = _x().requires_grad_(True)
    torch.manual_seed(3)
    torch._dynamo.reset()
    y = torch.compile(layer, backend = backend)(x)
    y.backward(torch.randn(y.shape, generator = torch.Generator().manual_seed(2)).to(y.dtype))
    grads = {n: p.grad for n, p in layer.named_parameters() if p.grad is not None}
    return y.detach(), x.grad, grads


@pytest.mark.skipif(
    not FL.TRACE_LORA_FUNCTIONS, reason = "PEFT's forward runs while compiling before torch 2.11"
)
@pytest.mark.parametrize("shape", [(64,), (2, 32)])
@pytest.mark.parametrize(
    "config",
    [{}, {"lora_dropout": 0.25}, {"lora_bias": True}, {"lora_dropout": 0.25, "lora_bias": True}],
)
def test_dynamic_shapes_compile_without_falling_back_to_eager(config, shape):
    """Vision blocks compile with dynamic = True: a layer that cannot be traced would run eager, and slower."""
    _, layer = _model(size = 0.05, **config)
    layer.train()
    torch._dynamo.reset()
    compiled = torch.compile(layer, backend = "aot_eager", dynamic = True, fullgraph = True)
    FL.LORA_FIRST_PEFT_STATS.clear()
    for scale in (1, 2):
        y = compiled(_x(shape[0] * scale, *shape[1:]).requires_grad_(True))
        y.sum().backward()
    assert not FL.LORA_FIRST_PEFT_STATS  # counts eager calls only


def test_merge_copy_and_state_dict_are_as_before():
    marked, plain = _model(size = 0.05)[0], _model(size = 0.05, enable = False)[0]
    assert list(marked.state_dict()) == list(plain.state_dict())
    copied = copy.deepcopy(marked)
    assert torch.equal(copied(_x()), marked(_x()))
    pickle.dumps(marked.base_model.model.proj.base_layer)
    merged = [m.merge_and_unload().state_dict() for m in (marked, plain)]
    assert all(torch.equal(merged[0][k], merged[1][k]) for k in merged[1])
