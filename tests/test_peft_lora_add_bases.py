# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import copy
import types

import pytest
import torch

pytest.importorskip("triton")

import unsloth  # noqa: E402, F401
from unsloth.kernels import bnb_override as BNB  # noqa: E402
from unsloth.kernels import fp8_lora, int8_lora  # noqa: E402

BF16 = torch.bfloat16
K, N, M = 128, 192, 2048


@pytest.fixture
def tensors():
    g = torch.Generator().manual_seed(0)
    w = (torch.randn(N, K, generator = g) * 0.02).to(BF16)
    x = torch.randn(M, K, generator = g).to(BF16)
    exact = x.float() @ w.float().t()
    # Under half a bf16 step of the base output.
    delta = (torch.randn(M, N, generator = g) * exact.abs().mean() * 4e-4).to(BF16)
    return w, x, delta, exact, torch.randn(M, N, generator = g).to(BF16)


def _check(add, w, x, delta, exact, dy):
    x, start = x.clone().requires_grad_(True), delta.clone().requires_grad_(True)
    y = add(x, start * 1)
    dx, dd = torch.autograd.grad(y, (x, start), dy)
    term = delta.float()
    base = exact.to(BF16).float()
    kept = ((y.detach().float() - base) * term).sum() / term.square().sum()
    assert 0.8 < kept < 1.2
    first = exact.to(BF16) + delta
    lost = ((first.float() - base) * term).sum() / term.square().sum()
    assert lost < 0.6  # the order it replaces
    assert torch.equal(dd, dy)
    assert (dx.float() - dy.float() @ w.float()).norm() < 0.01 * dx.float().norm()
    y = add(x.detach(), start * 1)
    assert torch.equal(torch.autograd.grad(y, start, dy)[0], dy)


@pytest.mark.parametrize("storage", [torch.uint8, BF16, torch.float16, torch.float32])
def test_4bit(tensors, monkeypatch, storage):
    w, x, delta, exact, dy = tensors
    packed = torch.zeros(N * K // 2, dtype = torch.uint8).view(storage).reshape(-1, 1)
    packed.quant_state = types.SimpleNamespace(dtype = BF16)
    layer = types.SimpleNamespace(weight = packed, compute_type_is_set = True)

    def dequantize(weight, qs, dtype):
        assert weight.dtype is torch.uint8 and weight.data_ptr() == packed.data_ptr()
        assert qs is packed.quant_state
        return w

    monkeypatch.setattr(BNB._U, "fast_dequantize", dequantize)
    monkeypatch.setattr(BNB, "_eligible", lambda module, x, weight, *_: weight.dtype is torch.uint8)
    monkeypatch.setattr(BNB, "_BNB_FUSED", False)
    _check(lambda x, delta: BNB._nf4_lora_add(layer, x)(delta), w, x, delta, exact, dy)
    with torch.no_grad():
        assert torch.equal(BNB._nf4_lora_add(layer, x)(delta.clone()), torch.addmm(delta, x, w.t()))
    # bitsandbytes' own product for a few rows: only decode steps keep it.
    monkeypatch.setattr(BNB, "_BNB_FUSED", True)
    monkeypatch.setattr(BNB, "_bnb_fused_takes", lambda *args: True)
    monkeypatch.setattr(BNB, "_LORA_ADD_MIN_ROWS", x.shape[0] + 1)
    assert BNB._nf4_lora_add(layer, x) is None
    monkeypatch.setattr(BNB, "_LORA_ADD_MIN_ROWS", x.shape[0])
    _check(lambda x, delta: BNB._nf4_lora_add(layer, x)(delta), w, x, delta, exact, dy)
    # No row limit while blocks are traced, so no guard on rows.
    monkeypatch.setattr(BNB, "_LORA_ADD_MIN_ROWS", x.shape[0] + 1)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    for name, value in dict(_TRACE = True, _CACHEABLE = True, _TRACE_BF16 = True).items():
        monkeypatch.setattr(BNB, name, value)
    monkeypatch.setattr(BNB, "_traced_weight", lambda *args: w)
    assert torch.equal(BNB._nf4_lora_add(layer, x)(delta.clone()), torch.addmm(delta, x, w.t()))


def test_4bit_loaded_in_float32_under_a_bf16_autocast(tensors, monkeypatch):
    w, x, delta, exact, dy = tensors
    device = types.SimpleNamespace(type = "cuda", index = 0)
    qs = types.SimpleNamespace(
        quant_type = "nf4", shape = (N, K), dtype = torch.float32, blocksize = 64, nested = False,
        state2 = None,
    )  # fmt: skip
    weight = types.SimpleNamespace(
        dtype = torch.uint8, device = device, quant_state = qs, numel = lambda: N * K // 2
    )
    layer = types.SimpleNamespace(
        weight = weight, bias = None, compute_dtype = torch.float32, compute_type_is_set = True
    )
    card = lambda dtype: types.SimpleNamespace(  # noqa: E731
        device = device, dtype = dtype, shape = (M, K), numel = lambda: M * K
    )
    monkeypatch.setattr(BNB, "_ROCM", False)
    monkeypatch.setattr(BNB, "_BNB_FUSED", False)
    monkeypatch.setattr(BNB._U, "_USE_NF4_KERNELS", True)
    assert BNB._nf4_lora_add(layer, card(BF16)) is None
    with monkeypatch.context() as m:
        m.setattr(torch, "is_autocast_enabled", lambda device_type: True)
        m.setattr(torch, "get_autocast_dtype", lambda device_type: BF16)
        assert BNB._nf4_lora_add(layer, card(BF16)) is not None
        with monkeypatch.context() as off:
            off.setattr(BNB, "_LINEAR", "0")
            assert BNB._nf4_lora_add(layer, card(BF16)) is None
        with monkeypatch.context() as rocm:
            rocm.setattr(BNB, "_ROCM", True)
            for adds in (False, True):
                rocm.setattr(BNB, "_rocm_adds", lambda index: adds)
                assert (BNB._nf4_lora_add(layer, card(BF16)) is not None) is adds
        assert BNB._nf4_lora_add(layer, card(torch.float32)) is None
        with monkeypatch.context() as traced:
            traced.setattr(torch.compiler, "is_compiling", lambda: True)
            for name in ("_TRACE", "_CACHEABLE", "_TRACE_BF16"):
                traced.setattr(BNB, name, True)
            assert BNB._nf4_lora_add(layer, card(torch.float32)) is not None
        assert not BNB._eligible(layer, card(BF16), weight, qs)
        m.setattr(torch, "get_autocast_dtype", lambda device_type: torch.float16)
        assert BNB._nf4_lora_add(layer, card(BF16)) is None

    packed = torch.zeros(N * K // 2, 1, dtype = torch.uint8)
    packed.quant_state = qs
    layer.weight = packed
    monkeypatch.setattr(BNB, "_eligible", lambda *_: True)
    monkeypatch.setattr(BNB._U, "fast_dequantize", lambda weight, qs, dtype: w.float())
    _check(lambda x, delta: BNB._nf4_lora_add(layer, x)(delta), w, x, delta, exact, dy)


def _traced_4bit(monkeypatch, dtype):
    """A 4-bit layer whose weight decodes to `dtype`, and its add(delta) compiled."""
    packed = torch.arange(N * K // 2).remainder(251).to(torch.uint8).view(-1, 1)
    packed.quant_state = types.SimpleNamespace(dtype = dtype)
    layer = types.SimpleNamespace(weight = packed, compute_type_is_set = True)

    def decode(weight, qs, dtype):
        half = weight.view(N, K // 2).float() * 1.7e-4
        return torch.cat((half, -half.flip(0)), dim = 1).to(qs.dtype)

    monkeypatch.setattr(BNB, "_eligible", lambda *_: True)
    monkeypatch.setattr(BNB, "_ROCM", False)
    monkeypatch.setattr(BNB, "_BNB_FUSED", False)
    monkeypatch.setattr(BNB._U, "fast_dequantize", decode)
    for name in ("_TRACE", "_CACHEABLE", "_TRACE_BF16"):
        monkeypatch.setattr(BNB, name, True)
    run = torch.compile(
        lambda x, delta: BNB._nf4_lora_add(layer, x)(delta),
        backend = "aot_eager_decomp_partition",
        fullgraph = True,
    )
    return layer, run, decode(packed, packed.quant_state, None)


@pytest.mark.parametrize("dtype", [BF16, torch.float32])
def test_a_compiled_4bit_layer_saves_no_decoded_weight(tensors, monkeypatch, dtype):
    _, x, delta, _, dy = tensors
    _, run, w = _traced_4bit(monkeypatch, dtype)
    x, delta = x.clone().requires_grad_(True), delta.clone().requires_grad_(True)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved.append(t), t)[1], lambda t: t):
        y = run(x, delta)
    assert torch.equal(y, torch.addmm(delta.to(dtype), x.to(dtype), w.t()).to(BF16))
    assert not [t for t in saved if t.is_floating_point() and t.numel() == N * K]
    dx, dd = torch.autograd.grad(y, (x, delta), dy)
    assert torch.equal(dx, (dy.to(dtype) @ w).to(BF16)) and torch.equal(dd, dy)


@pytest.mark.parametrize("x_dtype", [BF16, torch.float32])
def test_a_compiled_4bit_layer_loaded_in_float32_multiplies_in_float32(
    tensors, monkeypatch, x_dtype
):
    """Autocast rounds neither the weight nor x, only the sum; the output keeps x's dtype."""
    delta = tensors[2]
    x, dy = (t.float() * 1.0001 for t in (tensors[1], tensors[4]))
    x, dy = x.to(x_dtype), dy.to(x_dtype)
    layer, run, w = _traced_4bit(monkeypatch, torch.float32)
    x = x.requires_grad_(True)
    with torch.autocast("cpu", BF16):
        y = run(x, delta)
    want = delta.float() + x.detach().float() @ w.t()
    dx = torch.autograd.grad(y, x, dy)[0]
    assert y.dtype is x_dtype and dx.dtype is x_dtype
    assert torch.equal(y.detach(), want.to(BF16).to(x_dtype))
    exact = dy.float() @ w  # torch runs the compiled backward under autocast: bf16
    assert (dx.float() - exact).norm() < 0.01 * exact.norm()
    if x_dtype is BF16:
        # A layer that is not compiled keeps the faster bf16 product.
        with torch.no_grad():
            eager = BNB._nf4_lora_add(layer, x)(delta.clone())
        assert torch.equal(eager, torch.addmm(delta, x.detach(), w.to(BF16).t()))


class Params4bit(torch.nn.Parameter):
    pass


def _tp_layer(tp, outputs = N):
    layer = torch.nn.Module()
    layer.base_layer = torch.nn.Linear(K, outputs, bias = False)
    layer.base_layer.compute_type_is_set, layer.base_layer.compute_dtype = True, BF16
    layer.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(K, 8, bias = False)})
    layer.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(8, outputs, bias = False)})
    layer.lora_dropout = torch.nn.ModuleDict({"default": torch.nn.Identity()})
    layer.active_adapters, layer.scaling = ["default"], {"default": 2.0}
    layer.disable_adapters, layer.merged = False, False
    layer._unsloth_tp_style = tp.COLWISE
    return layer


def test_every_tensor_parallel_layer_of_a_chain_keeps_the_fast_path_and_its_mode(tensors):
    tp = pytest.importorskip("unsloth.models.tp_native")
    chain, seen = [_tp_layer(tp, outputs = K) for _ in range(4)], []
    for layer in chain:
        W = torch.nn.Parameter(tensors[0][:K].clone(), requires_grad = False)
        layer.base_layer.weight = W
        local = torch.nn.Linear(K, K, bias = False, dtype = BF16)
        local.weight = W

        def add(
            rows,
            local = local,
            W = W,
        ):
            seen.append(local.training)
            return lambda delta: torch.addmm(delta, rows, W.t())

        local._unsloth_lora_add = add
        build = lambda base, shard: None  # noqa: E731
        build.unsloth_name = "weight"
        layer.base_layer.__dict__[tp._LOCAL_BASE] = (local, W, build)
    for training, tokens in ((True, 64), (False, 64), (False, 1), (True, 64)):
        x = tensors[1][:tokens].view(1, tokens, K)
        seen.clear()
        for layer in chain:
            layer.train(training)
            x = tp._tp_projection_compute(layer, x)
        assert seen == ([] if tokens == 1 else [training] * len(chain))


def test_tensor_parallel_keeps_pefts_order_for_qat(tensors, monkeypatch):
    tp = pytest.importorskip("unsloth.models.tp_native")
    layer, x = _tp_layer(tp), tensors[1].view(2, M // 2, K)
    layer.base_layer.weight = torch.nn.Parameter(tensors[0], requires_grad = False)
    first = tp._tp_projection_compute(layer, x)
    layer.base_layer.weight_fake_quantizer = torch.nn.Identity()
    qat = tp._tp_projection_compute(layer, x)
    monkeypatch.setattr(tp, "_TP_LORA_FIRST", False)
    assert torch.equal(qat, tp._tp_projection_compute(layer, x)) and not torch.equal(qat, first)


@pytest.mark.parametrize("kind", ["4bit", "dense", "stand-in"])
def test_tensor_parallel_keeps_a_small_lora(tensors, monkeypatch, kind):
    tp = pytest.importorskip("unsloth.models.tp_native")
    w, x, _, exact, dy = tensors
    x = x.view(2, M // 2, K)
    layer = _tp_layer(tp)
    A, B = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    with torch.no_grad():
        B.mul_(2e-4 * exact.norm() / (2 * x.view(-1, K).float() @ A.t() @ B.t()).norm())
    if kind == "4bit":
        packed = Params4bit(torch.zeros(N * K // 2, 1, dtype = torch.uint8), requires_grad = False)
        packed.quant_state = types.SimpleNamespace(dtype = BF16, shape = (N, K))
        layer.base_layer.weight = packed
        monkeypatch.setattr(BNB, "_eligible", lambda *_: True)
        monkeypatch.setattr(BNB, "_ROCM", False)
        monkeypatch.setattr(BNB, "_BNB_FUSED", False)
        for name in ("_TRACE", "_CACHEABLE", "_TRACE_BF16"):
            monkeypatch.setattr(BNB, name, True)
        monkeypatch.setattr(BNB._U, "fast_dequantize", lambda weight, qs, dtype: w)
        bnb = pytest.importorskip("bitsandbytes")
        monkeypatch.setattr(bnb, "matmul_4bit", lambda x, *args, **kwargs: x @ w.t())
    else:
        layer.base_layer.weight = torch.nn.Parameter(w, requires_grad = False)
    if kind == "stand-in":
        local = torch.nn.Linear(K, N, bias = False, dtype = BF16)
        local.weight = layer.base_layer.weight
        local._unsloth_lora_add = lambda rows: lambda delta: torch.addmm(delta, rows, w.t())
        monkeypatch.setattr(tp, "_local_base", lambda base: local)

    def kept(compute = tp._tp_projection_compute):
        rows = x.clone().requires_grad_(True)
        y = compute(layer, rows)
        assert y.shape == (2, M // 2, N) and y.dtype is BF16
        dx, da, db = torch.autograd.grad(y, (rows, A, B), dy.view_as(y))
        flat, d = x.view(-1, K).float(), 2 * dy.float()
        for got, want in (
            (dx.view(-1, K), dy.float() @ w.float()),
            (da, (d @ B).t() @ flat),
            (db, d.t() @ (flat @ A.t())),
        ):
            assert (got.float() - want).norm() < 0.02 * want.norm()
        term = 2 * flat @ A.t() @ B.t()
        change = y.detach().view(-1, N).float() - exact.to(BF16).float()
        return float(((change * term).sum() / term.square().sum()).detach())

    assert 0.9 < kept() < 1.1
    if not tp._TP_LORA_NO_COMPILED_ADDMM:
        compiled = torch.compile(tp._tp_projection_compute, backend = "aot_eager", fullgraph = True)
        assert 0.9 < kept(compiled) < 1.1
    monkeypatch.setattr(BNB._U, "LORA_FUSED_PASSES", False)
    assert kept() < 0.6


def test_a_compiled_tensor_parallel_4bit_layer_loaded_in_float32(tensors, monkeypatch):
    tp = pytest.importorskip("unsloth.models.tp_native")
    if tp._TP_LORA_NO_COMPILED_ADDMM:
        pytest.skip("this torch keeps PEFT's order while compiling")
    single, _, w = _traced_4bit(monkeypatch, torch.float32)
    layer, x = _tp_layer(tp), (tensors[1].float() * 1.0001).view(2, M // 2, K)
    packed = Params4bit(single.weight, requires_grad = False)
    packed.quant_state = types.SimpleNamespace(dtype = torch.float32, shape = (N, K))
    layer.base_layer.weight, layer.base_layer.compute_dtype = packed, torch.float32
    with torch.no_grad():
        layer.lora_B["default"].weight.zero_()
    run = torch.compile(tp._tp_projection_compute, backend = "aot_eager", fullgraph = True)
    with torch.autocast("cpu", BF16):
        y = run(layer, x)
    assert y.dtype is torch.float32
    assert torch.equal(y.detach(), (x.view(-1, K) @ w.t()).to(BF16).float().view(2, M // 2, N))


def test_fp8_from_load_in_fp8(tensors, monkeypatch):
    pytest.importorskip("torchao")
    import torchao.float8.inference as hardware
    from torchao.quantization import quantize_
    from unsloth.models import float8_training, loader_utils

    for check in ("is_sm_at_least_89", "is_MI300"):
        monkeypatch.setattr(hardware, check, lambda: True)
    _, x, delta, _, dy = tensors
    layers = {}
    for mode in ("row", "block"):
        layer = torch.nn.Linear(K, 256, bias = False, dtype = BF16)
        layer.weight.data = tensors[0][torch.arange(256) % N].clone()
        quantize_(layer, loader_utils._get_torchao_fp8_config(mode))
        layer.weight.requires_grad_(False)
        loader_utils._enable_float8_tensor_backward(torch.nn.Sequential(layer))
        layers[mode] = layer
    row = layers["row"]
    w, pick = row.weight.dequantize(), torch.arange(256) % N
    exact = x.float() @ w.float().t()
    _check(
        lambda x, delta: row._unsloth_lora_add(x)(delta), w, x, delta[:, pick], exact, dy[:, pick]
    )
    start = delta[:, pick].clone().requires_grad_(True)
    y = row._unsloth_lora_add(x)(start * 1)
    with monkeypatch.context() as m:
        m.setattr(type(row.weight), "dequantize", lambda *args: pytest.fail("decoded the weight"))
        assert torch.equal(torch.autograd.grad(y, start, dy[:, pick])[0], dy[:, pick])
    assert layers["block"]._unsloth_lora_add(x) is None
    own = row.forward
    row.forward = lambda x: 2 * own(x)
    assert row._unsloth_lora_add(x) is None
    row.forward = own
    assert row._unsloth_lora_add(x) is not None
    float8_training._fp8_linear_to_16bit(row, BF16)
    assert not hasattr(row, "_unsloth_lora_add")


def _int8_layer(
    w,
    fp8 = True,
    wq = True,
):
    state = types.SimpleNamespace(
        wq = w if wq else None, ws = w[:, 0], wqt = None, proxy = w, _use_fp8 = lambda x: fp8,
        _dense = lambda weight: w,
    )  # fmt: skip
    state.refresh = lambda weight: state
    layer = types.SimpleNamespace(weight = w)
    layer.__dict__["_unsloth_fp8_lora"] = state
    return layer


@pytest.mark.parametrize("fp8", [True, False])
def test_int8(tensors, monkeypatch, fp8):
    w, x, delta, exact, dy = tensors
    monkeypatch.setattr(
        int8_lora, "int8_lora_fwd", lambda x, wq, ws, delta: torch.addmm(delta, x, w.t())
    )
    monkeypatch.setattr(int8_lora, "int8_lora_dgrad", lambda dy, *rest: dy @ w)
    layer = _int8_layer(w, fp8)
    _check(lambda x, delta: int8_lora._int8_nf4_lora_add(layer, x)(delta), w, x, delta, exact, dy)
    assert int8_lora._int8_nf4_lora_add(_int8_layer(w, wq = False), x) is None


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("fp8", [True, False])
def test_int8_shard_of_tensor_parallel(tensors, monkeypatch, fp8, compiled):
    from peft import LoraConfig, inject_adapter_in_model
    from unsloth.models import tp_native as tp

    if compiled and tp._TP_LORA_NO_COMPILED_ADDMM:
        pytest.skip("compiled layers keep the old order on this torch")
    w, x, _, exact, dy = tensors
    monkeypatch.setattr(
        int8_lora, "int8_lora_fwd", lambda x, wq, ws, delta: torch.addmm(delta, x, w.t())
    )
    monkeypatch.setattr(int8_lora, "int8_lora_dgrad", lambda dy, *rest: dy @ w)
    model = torch.nn.Sequential(torch.nn.Linear(K, N, bias = False, dtype = BF16))
    layer = inject_adapter_in_model(LoraConfig(r = 8, target_modules = ["0"]), model)[0].train()
    base, local = layer.base_layer, torch.nn.Linear(K, N, bias = False, dtype = BF16)
    for linear in (base, local):
        linear.weight = torch.nn.Parameter(w.clone(), requires_grad = False)
    local.__dict__["_unsloth_fp8_lora"] = _int8_layer(w, fp8).__dict__["_unsloth_fp8_lora"]
    local._unsloth_lora_add = types.MethodType(int8_lora.int8_lora_add, local)
    tp._set_local_base(base, "weight", lambda base, shard: local)
    layer._unsloth_tp_style = tp.COLWISE
    A, B = (lora["default"].weight for lora in (layer.lora_A, layer.lora_B))
    with torch.no_grad():
        for p in (A, B):
            p.data = p.data.to(BF16)
        B.normal_(std = 1e-4)
    term = ((x.float() @ A.float().t()) @ B.float().t() * layer.scaling["default"]).detach()
    run = tp._tp_projection_compute
    if compiled:
        run = torch.compile(run, backend = "aot_eager", fullgraph = True)

    def kept(y):
        return float(((y.float() - exact.to(BF16).float()) * term).sum() / term.square().sum())

    x = x.clone().requires_grad_(True)
    y = run(layer, x)
    grads = torch.autograd.grad(y, (x, A, B), dy)
    del local._unsloth_lora_add
    old = tp._tp_projection_compute(layer, x)
    assert 0.8 < kept(y.detach()) < 1.2 and kept(old.detach()) < 0.6
    for a, b in zip(grads, torch.autograd.grad(old, (x, A, B), dy)):
        assert (a.float() - b.float()).norm() < 0.02 * b.float().norm()


def _own_forward(self, x):
    return x


@pytest.mark.parametrize("compiled", [False, True])
def test_a_forward_replaced_after_the_load_is_seen(compiled):
    accelerate_hooks = pytest.importorskip("accelerate.hooks")
    from unsloth.kernels.utils import forward_replaced

    def seen(layer):
        run = lambda x: x + int(forward_replaced(layer, _own_forward))
        if compiled:
            torch._dynamo.reset()
            run = torch.compile(run, backend = "eager", fullgraph = True)
        return bool(run(torch.zeros(1)))

    layer = torch.nn.Linear(4, 4)
    assert not seen(layer)
    layer.forward = types.MethodType(_own_forward, layer)
    assert not seen(layer)
    assert not seen(copy.deepcopy(layer))
    accelerate_hooks.add_hook_to_module(layer, accelerate_hooks.AlignDevicesHook("cpu"))
    assert not seen(layer), "accelerate runs Unsloth's forward inside its own"
    layer._old_forward = types.MethodType(lambda self, x: x, layer)
    assert seen(layer)
    layer = torch.nn.Linear(4, 4)
    layer.forward = lambda x: 2 * x
    assert seen(layer)


def test_a_replaced_forward_keeps_the_layers_own_order(tensors, monkeypatch):
    w, x, *_ = tensors
    int8 = _int8_layer(w)
    assert int8_lora._int8_nf4_lora_add(int8, x) is not None
    int8.forward = lambda x: x
    assert int8_lora._int8_nf4_lora_add(int8, x) is None


def test_detaching_the_int8_base_removes_it(tensors):
    layer = torch.nn.Linear(K, N, bias = False)
    layer.__dict__["_unsloth_fp8_lora"] = types.SimpleNamespace(
        offloaded = False, restore = lambda module: None
    )
    layer.forward = layer._unsloth_lora_add = lambda x: x
    fp8_lora.detach_fp8_lora_base(layer)
    assert "_unsloth_lora_add" not in layer.__dict__ and "forward" not in layer.__dict__


@pytest.mark.parametrize(
    "card, linear, forward, lora_add",
    [
        ((12, 0), "auto", True, True),
        ((8, 6), "auto", False, True),  # bitsandbytes >= 0.50 keeps its forward
        ((8, 6), "0", False, False),
        ((7, 0), "auto", False, False),
        ("gfx1201", "auto", False, True),
        ("gfx1201:xnack-", "auto", False, True),
        ("gfx1151", "auto", False, False),  # slower at 512 tokens
        ("gfx1151", "1", True, True),
        ("gfx1201", "0", False, False),
        ("gfx1200", "auto", False, False),  # not timed
        ("", "auto", False, False),
        (("gfx1201", "gfx1036"), "auto", False, True),
        (("gfx1036", "gfx1201"), "auto", False, True),
        (("gfx1036", "gfx1200"), "auto", False, False),
    ],
)
def test_every_card_adds_the_lora_term_first(monkeypatch, card, linear, forward, lora_add):
    from unsloth.kernels import bnb_override as O

    Linear4bit = pytest.importorskip("bitsandbytes").nn.Linear4bit
    O.uninstall_bnb_nf4_override()
    before = Linear4bit.forward
    monkeypatch.setattr(O, "_LINEAR", linear)
    chips = (card,) if isinstance(card, str) else card if isinstance(card[0], str) else ()
    monkeypatch.setattr(O, "_ROCM", bool(chips))
    monkeypatch.setattr(O, "_ROCM_ADDS", {})
    monkeypatch.setattr(O, "is_rocm_torch", lambda _: bool(chips))
    monkeypatch.setattr(O, "_bnb_has_fused_gemm", lambda: True)
    monkeypatch.setattr(O._U, "_USE_NF4_KERNELS", True)
    monkeypatch.setattr(O._U, "_SHIM_ROWS", False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(chips) or 1)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda index = None: (11, 5) if chips else card,
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index = 0: types.SimpleNamespace(gcnArchName = chips[index]),
    )
    try:
        assert O.install_bnb_nf4_override() is forward
        assert (Linear4bit.forward is not before) is forward
        assert hasattr(Linear4bit, "_unsloth_lora_add") is lora_add
    finally:
        O.uninstall_bnb_nf4_override()
    assert Linear4bit.forward is before and not hasattr(Linear4bit, "_unsloth_lora_add")


@pytest.mark.parametrize(
    "chips, index, adds",
    [
        ((), 0, True),
        (("gfx1151",), 0, False),
        (("gfx1201",), 0, True),
        (("gfx1201", "gfx1036"), 0, True),
        (("gfx1201", "gfx1036"), 1, False),
        (("gfx1036", "gfx1201"), 0, False),
        (("gfx1036", "gfx1201"), 1, True),
        ((None, "gfx1201"), 0, False),
        ((None, "gfx1201"), 1, True),
    ],
)
def test_on_radeon_only_the_lora_sum_takes_the_kernels(monkeypatch, chips, index, adds):
    from unsloth.kernels import dora
    from unsloth.models import _block_compile as B

    bnb = pytest.importorskip("bitsandbytes")
    device = types.SimpleNamespace(type = "cuda", index = index)
    qs = types.SimpleNamespace(
        quant_type = "nf4", shape = (N, K), dtype = BF16, blocksize = 64, nested = False, state2 = None
    )
    weight = types.SimpleNamespace(
        dtype = torch.uint8, device = device, quant_state = qs, numel = lambda: N * K // 2
    )
    layer = types.SimpleNamespace(
        weight = weight, bias = None, compute_dtype = BF16, compute_type_is_set = True
    )
    x = types.SimpleNamespace(
        device = device, dtype = BF16, shape = (M, K), numel = lambda: M * K, to = lambda dtype: x
    )
    rocm, reads = bool(chips), []

    def properties(i):
        reads.append(i)
        if chips[i] is None:
            raise RuntimeError("unreadable")
        return types.SimpleNamespace(gcnArchName = chips[i])

    monkeypatch.setattr(BNB, "_ROCM", rocm)
    monkeypatch.setattr(BNB, "_ROCM_ADDS", {})
    monkeypatch.setattr(BNB, "is_rocm_torch", lambda _: rocm)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(BNB, "_BNB_FUSED", False)
    monkeypatch.setattr(BNB, "_LINEAR", "auto")
    monkeypatch.setattr(BNB._U, "_USE_NF4_KERNELS", True)
    monkeypatch.setitem(BNB._FALLBACK, "forward", lambda module, x: "bitsandbytes")
    monkeypatch.setattr(BNB, "_linear", lambda *args: types.SimpleNamespace(to = lambda _: "ours"))
    theirs = "bitsandbytes" if rocm else "ours"
    assert (BNB._nf4_lora_add(layer, x) is not None) is adds
    assert BNB._forward(layer, x) == theirs

    for name in ("_TRACE", "_TRACE_BF16", "_CACHEABLE"):
        monkeypatch.setattr(BNB, name, True)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(dora, "_NF4", (BNB, BNB._U))
    monkeypatch.setattr(dora, "_TRACED_DEQUANT", True)
    monkeypatch.setattr(B, "_IN_BLOCK", [B._FULL])
    monkeypatch.setattr(bnb.nn.Linear4bit, "forward", lambda self, x: "bitsandbytes")
    B._nf4_in_blocks()
    assert (BNB._nf4_lora_add(layer, x) is not None) is adds
    assert (dora._traced_nf4(layer, x) is None) is rocm
    assert bnb.nn.Linear4bit.forward(layer, x) == theirs
    assert reads == [index] * rocm


def test_the_card_is_a_constant_in_a_compiled_graph(monkeypatch):
    monkeypatch.setattr(BNB, "_ROCM_ADDS", {0: True, 1: False})

    def step(x):
        return x + 1 if BNB._rocm_adds(0) and not BNB._rocm_adds(1) else x - 1

    names = []

    def backend(graph, inputs):
        names.extend(str(node.target) for node in graph.graph.nodes if node.op == "call_function")
        return graph

    assert torch.compile(step, backend = backend, fullgraph = True)(torch.ones(2)).tolist() == [
        2.0,
        2.0,
    ]
    assert len(names) == 1, names


@pytest.mark.skipif(not BNB._TRACE, reason = "compiled blocks keep bitsandbytes before torch 2.11")
@pytest.mark.parametrize("training", [True, False])
def test_a_layer_moved_to_the_other_card_after_compiling(monkeypatch, tmp_path, training):
    peft = pytest.importorskip("peft")
    from torch._subclasses.fake_tensor import FakeTensorMode
    from unsloth_zoo import compiler

    class Packed(torch.nn.Linear):
        compute_type_is_set, compute_dtype = True, BF16

        def forward(self, x):
            return torch.tanh(x)  # stands for bitsandbytes

    chips = ("gfx1201", "gfx1036")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        # With a real card, autocast reads major to check for bf16.
        lambda index: types.SimpleNamespace(gcnArchName = chips[index], major = 12),
    )
    monkeypatch.setattr(BNB, "_ROCM", True)
    monkeypatch.setattr(BNB, "_ROCM_ADDS", {})
    monkeypatch.setattr(BNB, "_LINEAR", "auto")
    monkeypatch.setattr(BNB, "_BNB_FUSED", False)
    monkeypatch.setattr(BNB, "_TRACE_BF16", True)
    monkeypatch.setattr(BNB, "_CACHEABLE", True)
    monkeypatch.setattr(BNB._U, "_USE_NF4_KERNELS", True)
    monkeypatch.setattr(
        BNB, "_traced_weight", lambda weight, qs, dtype: weight.new_zeros((K, K), dtype = dtype)
    )
    monkeypatch.chdir(tmp_path)
    saved = [(cls, cls.__dict__.get("forward")) for cls, _, _ in compiler.get_lora_layer_modules()]
    compiler.patch_lora_forwards({})

    def place(model, device):
        for module in model.modules():
            for name, p in list(module._parameters.items()):
                if p is None:
                    continue
                packed = name == "weight" and isinstance(module, Packed)
                shape, dtype = ((K * K // 2, 1), torch.uint8) if packed else (p.shape, p.dtype)
                moved = torch.nn.Parameter(
                    torch.zeros(shape, dtype = dtype, device = device), requires_grad = not packed
                )
                if packed:
                    moved.quant_state = types.SimpleNamespace(
                        quant_type = "nf4", shape = (K, K), dtype = BF16, blocksize = 64, nested = False,
                        state2 = None,
                    )  # fmt: skip
                module._parameters[name] = moved

    def run(devices):
        ran, traced = [], []

        def backend(graph, inputs):
            graph.graph.eliminate_dead_code()
            names = [
                getattr(node.target, "__name__", str(node.target))
                for node in graph.graph.nodes
                if node.op.startswith("call")
            ]
            traced.append(names)
            return lambda *args: ran.append(names) or graph(*args)

        model = peft.get_peft_model(
            torch.nn.Sequential(*(Packed(K, K, bias = False) for _ in range(3))),
            peft.LoraConfig(r = 8, target_modules = ["0", "1", "2"]),
        ).train(training)
        step = torch.compile(lambda model, x: model(x), backend = backend)
        # Autograd on a fake cuda:1 aborts the process without CUDA in torch, or with one real card.
        grad = training and torch.backends.cuda.is_built() and not torch.cuda.device_count()
        with FakeTensorMode(allow_non_fake_inputs = True), torch.set_grad_enabled(grad):
            for device in devices:
                place(model, device)
                with torch.autocast("cuda", dtype = BF16):
                    step(model, torch.zeros(1, 130, K, dtype = BF16, device = device))
        return ran, len(traced)

    try:
        without, _ = run(["cuda:1"])
        monkeypatch.setattr(Packed, "_unsloth_lora_add", BNB._nf4_lora_add, raising = False)
        ran, traced = run(["cuda:0", "cuda:1", "cuda:0", "cuda:1"])
    finally:
        for cls, forward in saved:
            if forward is not None:
                cls.forward = forward
    assert traced == 2 and len(ran) == 4
    assert "tanh" not in ran[0] and ran[0].count("addmm") == 6
    assert ran[1].count("tanh") == 3 and [ran[1]] == without
    assert ran[2:] == ran[:2]


@pytest.mark.parametrize("gfx12", [False, True])
def test_every_layer_of_a_radeon_model_adds_the_term_first(monkeypatch, tmp_path, gfx12):
    peft = pytest.importorskip("peft")
    from unsloth_zoo import compiler, rocm_gemm_ktail

    class Packed(torch.nn.Linear):
        compute_type_is_set = True
        _unsloth_lora_add = BNB._nf4_lora_add

        def forward(self, x):
            raise AssertionError("rounded before the LoRA")

    g = torch.Generator().manual_seed(0)
    layers, dense = [], {}
    for _ in range(3):
        layer = Packed(K, K, bias = False)
        qs = types.SimpleNamespace(dtype = BF16)
        dense[id(qs)] = (torch.randn(K, K, generator = g) * 0.09).to(BF16)
        packed = torch.zeros(K * K // 2, 1, dtype = torch.uint8)
        layer.weight = torch.nn.Parameter(packed, requires_grad = False)
        layer.weight.quant_state = qs
        layers.append(layer)
    padded, tokens_mm = [], rocm_gemm_ktail.tokens_mm
    monkeypatch.setattr(BNB, "_ROCM", True)
    monkeypatch.setattr(BNB, "_rocm_adds", lambda index: True)
    monkeypatch.setattr(BNB, "_BNB_FUSED", False)
    monkeypatch.setattr(BNB, "_eligible", lambda module, x, weight, qs, lora_add = False: lora_add)
    monkeypatch.setattr(BNB._U, "fast_dequantize", lambda weight, qs, dtype: dense[id(qs)])
    monkeypatch.setattr(rocm_gemm_ktail, "KTAIL_FORCE", gfx12)
    monkeypatch.setattr(
        rocm_gemm_ktail, "tokens_mm", lambda *args: padded.append(1) or tokens_mm(*args)
    )
    monkeypatch.chdir(tmp_path)
    saved = [(cls, cls.__dict__.get("forward")) for cls, _, _ in compiler.get_lora_layer_modules()]
    compiler.patch_lora_forwards({})
    try:
        model = peft.get_peft_model(
            torch.nn.Sequential(*layers),
            peft.LoraConfig(r = 8, target_modules = ["0", "1", "2"], init_lora_weights = False),
        ).train()
        x = torch.randn(1, 130, K, generator = g).to(BF16)
        with torch.autocast("cpu", dtype = BF16):
            model(x).float().square().mean().backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        assert len(grads) == 6 and all(grad.abs().sum() > 0 for grad in grads)
        assert len(padded) == (6 if gfx12 else 0)
    finally:
        for cls, forward in saved:
            if forward is not None:
                cls.forward = forward
