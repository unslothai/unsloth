# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""load_in_fp8 = "block" layers run in fp8_linear like an FP8 repository, never in torchao's 48-variant kernel."""

import copy
import io
import pickle
import sys
import types
import weakref

import pytest
import torch
from packaging.version import Version

torchao = pytest.importorskip("torchao")

from unsloth.kernels import fp8 as F8, utils as U
from unsloth.models import loader_utils

if U.Float8Tensor is type(None):
    pytest.skip("this torchao has no Float8Tensor", allow_module_level = True)


def _weight(monkeypatch, mode, out_features, in_features):
    import torchao.float8.inference as hardware
    from torchao.quantization import quant_api, quantize_

    for check in ("is_sm_at_least_89", "is_MI300"):  # quantizing itself runs on the CPU
        for module in (hardware, quant_api):  # quant_api asks only when a card is visible
            monkeypatch.setattr(module, check, lambda: True, raising = False)
    torch.manual_seed(out_features)
    layer = torch.nn.Linear(in_features, out_features, bias = False, dtype = torch.bfloat16)
    quantize_(layer, loader_utils._get_torchao_fp8_config(mode))
    layer.weight.requires_grad_(False)
    assert isinstance(layer.weight, U.Float8Tensor)
    return layer


@pytest.fixture
def no_torchao_kernel(monkeypatch):
    # Without a card fp8_linear decodes the weight, as it does on cards without FP8 cores.
    monkeypatch.setattr(F8, "_fp8_kernel_unsupported", lambda *_args, **_kwargs: True)

    def refuse(*_args, **_kwargs):
        raise AssertionError("torchao's block kernel ran")

    owners = [
        module
        for name, module in list(sys.modules.items())
        if name.startswith("torchao.") and callable(vars(module).get("blockwise_fp8_gemm"))
    ]
    assert owners
    for module in owners:
        monkeypatch.setattr(module, "blockwise_fp8_gemm", refuse)


SHAPES = [(256, 512), (512, 256), (256, 256)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_a_block_layer_matches_its_dequantized_weight(monkeypatch, no_torchao_kernel, shape, dtype):
    layer = _weight(monkeypatch, "block", *shape)
    dense = layer.weight.dequantize().to(torch.bfloat16)
    X = torch.randn(2, 5, shape[1], dtype = dtype, requires_grad = True)
    out = loader_utils._float8_tensor_linear_forward(layer, X)
    assert out.dtype == torch.bfloat16 and out.shape == (2, 5, shape[0])
    want = X.detach().to(torch.bfloat16) @ dense.t()
    torch.testing.assert_close(out.float(), want.float(), rtol = 0.02, atol = 0.02)
    dY = torch.randn_like(out)
    out.backward(dY)
    torch.testing.assert_close(X.grad.float(), (dY @ dense).float(), rtol = 0.02, atol = 0.02)
    with torch.no_grad():
        assert torch.equal(loader_utils._float8_tensor_linear_forward(layer, X), out)


@pytest.mark.parametrize("shape", SHAPES)
def test_lora_matmul_reads_block_weights_in_both_orientations(
    monkeypatch, no_torchao_kernel, shape
):
    W = _weight(monkeypatch, "block", *shape).weight
    dense = W.dequantize().to(torch.bfloat16)
    A = torch.randn(4, shape[1], dtype = torch.bfloat16)
    B = torch.randn(shape[0], 4, dtype = torch.bfloat16)
    X = torch.randn(7, shape[1], dtype = torch.bfloat16)
    got = U.matmul_lora(X, W, None, A, B, 0.5)
    want = X @ dense.t() + 0.5 * (X @ A.t()) @ B.t()
    torch.testing.assert_close(got.float(), want.float(), rtol = 0.02, atol = 0.05)
    dY = torch.randn(7, shape[0], dtype = torch.bfloat16)
    back = U.matmul_lora(dY, W.t(), None, None, None, None)
    torch.testing.assert_close(back.float(), (dY @ dense).float(), rtol = 0.02, atol = 0.05)


def test_the_codes_and_scales_are_those_of_an_fp8_repository(monkeypatch):
    seen = []
    monkeypatch.setattr(
        U, "fp8_linear", lambda X, w, s: seen.append((w, s)) or X @ w.float().to(X.dtype).t()
    )
    W = _weight(monkeypatch, "block", 256, 512).weight
    U.float8_block_linear(torch.zeros(1, 512, dtype = torch.bfloat16), W)
    U.float8_block_linear(torch.zeros(1, 256, dtype = torch.bfloat16), W.t())
    (codes, scale), (codes_t, scale_t) = seen
    assert codes.shape == (256, 512) and codes_t.shape == (512, 256)
    assert scale.shape == scale_t.shape == (2, 4) and torch.equal(scale, scale_t)
    assert codes.dtype == torch.float8_e4m3fn


def test_row_scales_stay_with_torchao(monkeypatch):
    W = _weight(monkeypatch, "row", 256, 512).weight
    assert U.float8_block_linear(torch.zeros(1, 512, dtype = torch.bfloat16), W) is None


def test_an_eager_row_layer_runs_in_unsloths_kernel(monkeypatch):
    layer = _weight(monkeypatch, "row", 256, 512)
    seen = []

    def kernel(X, codes, scale, bias, use_fast_accum, smallest):
        W = layer.weight
        assert use_fast_accum == W.mm_config.use_fast_accum
        assert smallest == W.act_quant_kwargs.hp_value_lb
        seen.append((codes, scale))
        return X.to(torch.float32) @ (codes.float() * scale).t()

    monkeypatch.setattr(F8, "fp8_rowwise_eager_linear", kernel)
    X = torch.randn(2, 5, 512, dtype = torch.bfloat16)
    layer.weight.requires_grad_(True)
    with torch.no_grad():
        out = loader_utils._float8_tensor_linear_forward(layer, X)
    ((codes, scale),) = seen
    assert codes.dtype == torch.float8_e4m3fn and codes.shape == (256, 512)
    assert scale.shape == (256, 1)
    want = X.float() @ layer.weight.dequantize().float().t()
    torch.testing.assert_close(out, want, rtol = 0.02, atol = 0.02)
    assert U.float8_row_linear(X[..., :256], layer.weight.t()) is None and len(seen) == 1
    monkeypatch.setattr(U, "_is_compiling", lambda: True)
    assert U.float8_row_linear(X, layer.weight) is None and len(seen) == 1


@pytest.mark.parametrize(
    "backend, shape, card, runs",
    [
        ("scaled_mm", (256, 512), (8, 9), True),
        ("scaled_mm", (256, 512), (12, 0), True),
        ("tensorwise", (256, 512), (12, 0), True),
        ("scaled_mm", (250, 512), (8, 9), False),
        ("fbgemm", (256, 512), (8, 9), False),
        ("dequant", (256, 512), (8, 9), False),
        ("scaled_mm", (256, 512), (9, 0), False),
        ("scaled_mm", (256, 512), (10, 0), False),
    ],
)
def test_the_row_kernel_never_decodes_the_weight(monkeypatch, backend, shape, card, runs):
    routes, probes = [], []
    timed = F8._fp8_eager_rows_timed.__wrapped__
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: card)
    monkeypatch.setattr(F8, "_is_rocm_torch", lambda torch: False)
    monkeypatch.setattr(F8, "_fp8_eager_rows_timed", lambda device: timed(torch.device("cuda", 0)))
    monkeypatch.setattr(
        F8, "_fp8_rowwise_direct_route", lambda *a, **k: probes.append(card) or "dequant"
    )
    monkeypatch.setattr(F8, "_fp8_rowwise_backend", lambda device: backend)
    monkeypatch.setattr(
        F8, "_fp8_rowwise_direct", lambda X, w, s, b, route, *_: routes.append(route)
    )
    codes = torch.zeros(shape, dtype = torch.float8_e4m3fn)
    X = torch.zeros(1, shape[1], dtype = torch.bfloat16)
    F8.fp8_rowwise_eager_linear(X, codes, torch.ones(shape[0], 1))
    assert routes == ([backend] if runs else [])
    assert bool(probes) == (card in F8._FP8_EAGER_ROWS_TIMED_ON)


def test_an_amd_card_with_the_same_number_keeps_torchaos_launches(monkeypatch):
    timed = F8._fp8_eager_rows_timed.__wrapped__
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (12, 0))
    monkeypatch.setattr(F8, "_is_rocm_torch", lambda torch: False)
    assert timed(torch.device("cuda", 0))
    assert not timed(torch.device("cpu"))
    monkeypatch.setattr(F8, "_is_rocm_torch", lambda torch: True)
    assert not timed(torch.device("cuda", 0))


@pytest.fixture
def row_kernel_calls(monkeypatch):
    calls = []

    def multiply(X, codes, scale, bias, route, settings):
        calls.append(codes.shape)
        out = X.float() @ (codes.float() * scale).t()
        return (out if bias is None else out + bias).to(X.dtype)

    monkeypatch.setattr(F8, "_fp8_rowwise_direct_route", lambda *a, **k: "dequant")
    monkeypatch.setattr(F8, "_fp8_rowwise_backend", lambda device: "scaled_mm")
    monkeypatch.setattr(F8, "_fp8_eager_rows_timed", lambda device: True)
    monkeypatch.setattr(F8, "_fp8_rowwise_direct", multiply)
    return calls


@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("tokens", [1, 5])
def test_every_row_layer_of_a_chain_takes_the_row_kernel(
    monkeypatch, row_kernel_calls, lora, tokens
):
    from peft import LoraConfig, get_peft_model

    model = torch.nn.Sequential(*[_weight(monkeypatch, "row", *s) for s in SHAPES[:2] * 3])
    for layer in model:
        layer.weight.requires_grad_(not lora)
    loader_utils._enable_float8_tensor_backward(model)
    run = [lambda X, layer = layer: layer(X) for layer in model]
    if lora:
        config = LoraConfig(r = 4, target_modules = [str(i) for i in range(len(model))])
        wrapped = get_peft_model(model, config).base_model.model
        run = [lambda X, layer = layer: U.fast_linear_forward(layer, X) for layer in wrapped]
    X = torch.randn(2, tokens, 512, dtype = torch.bfloat16)
    with torch.no_grad():
        for step in run:
            X = torch.tanh(step(X))
    assert row_kernel_calls == [torch.Size(s) for s in SHAPES[:2] * 3]


def test_compiled_layers_between_eager_ones_share_one_graph(monkeypatch, row_kernel_calls):
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.up = _weight(monkeypatch, "row", 512, 256)
            self.down = _weight(monkeypatch, "row", 256, 512)

        def forward(self, X):
            return self.down(torch.tanh(self.up(X)))

    blocks = torch.nn.ModuleList(Block() for _ in range(6))
    eager = torch.nn.ModuleList(_weight(monkeypatch, "row", 256, 256) for _ in range(6))
    loader_utils._enable_float8_tensor_backward(torch.nn.ModuleList([blocks, eager]))
    graphs = []

    def multiply(x, w, scale_a, scale_b, out_dtype, **_):
        return ((x.float() * scale_a) @ (w.float() * scale_b)).to(out_dtype)

    monkeypatch.setattr(torch, "_scaled_mm", multiply)
    compiled = torch.compile(
        Block.forward, dynamic = True, backend = lambda graph, _: graphs.append(graph) or graph
    )
    with torch.no_grad():
        for tokens in (5, 7):
            X = torch.randn(1, tokens, 256, dtype = torch.bfloat16)
            for block, layer in zip(blocks, eager):
                X = compiled(block, layer(X))
    assert len(graphs) == 1 and len(row_kernel_calls) == 12


@pytest.mark.parametrize("own", ["mslk on this card", "asked for", "e5m2 activations"])
def test_layers_torchao_computes_another_way_stay_with_it(monkeypatch, row_kernel_calls, own):
    W = _weight(monkeypatch, "row", 256, 512).weight
    X = torch.randn(3, 512, dtype = torch.bfloat16)
    assert U.float8_row_linear(X, W) is not None
    if own == "mslk on this card":
        monkeypatch.setattr(U, "_mslk_multiplies_rows", lambda device: True)
    elif own == "asked for":
        monkeypatch.setattr(W, "kernel_preference", "mslk")
    else:
        monkeypatch.setattr(W.act_quant_kwargs, "float8_dtype", torch.float8_e5m2)
    assert U.float8_row_linear(X, W) is None
    if own == "mslk on this card":
        monkeypatch.setattr(W, "kernel_preference", "torch")
        assert U.float8_row_linear(X, W) is not None


@pytest.mark.parametrize("capability, uses", [((8, 9), False), ((9, 0), True), ((12, 0), True)])
def test_mslk_counts_only_where_torchao_runs_it(monkeypatch, capability, uses):
    from types import SimpleNamespace

    probe = U._mslk_multiplies_rows.__wrapped__
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: capability)
    monkeypatch.setattr(torch.ops, "mslk", SimpleNamespace(), raising = False)
    assert not probe(torch.device("cuda", 0))
    monkeypatch.setattr(torch.ops, "mslk", SimpleNamespace(f8f8bf16_rowwise = 1))
    assert probe(torch.device("cuda", 0)) is uses


@pytest.mark.parametrize("gradients", [False, True])
def test_a_trainable_block_weight_only_generates_in_unsloths_kernel(monkeypatch, gradients):
    layer = _weight(monkeypatch, "block", 256, 512)
    layer.weight.requires_grad_(True)
    ran = []
    monkeypatch.setattr(U, "fp8_linear", lambda X, *a: ran.append("unsloth") or X)
    monkeypatch.setattr(torch.nn.functional, "linear", lambda *a: ran.append("torchao"))
    with torch.set_grad_enabled(gradients):
        loader_utils._float8_tensor_linear_forward(layer, torch.zeros(2, 512, dtype = torch.bfloat16))
    assert ran == ["torchao" if gradients else "unsloth"]


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("route", ["scaled_mm", "tensorwise"])
def test_the_accumulation_setting_of_a_layer_reaches_the_multiply(monkeypatch, route, fast):
    used = []

    class Kernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: None

    def multiply(
        x,
        w,
        use_fast_accum = False,
        **kwargs,
    ):
        used.append(use_fast_accum)
        return torch.zeros(x.shape[0], w.shape[1], dtype = kwargs["out_dtype"])

    monkeypatch.setattr(F8, "_fp8_act_quant_per_row_kernel", Kernel())
    monkeypatch.setattr(F8, "_fp8_rowwise_rn_cast", lambda device: False)
    monkeypatch.setattr(F8, "_fp8_unit_scale_epilogue", lambda acc, x, w, dtype: acc.to(dtype))
    monkeypatch.setattr(torch, "_scaled_mm", multiply)
    X = torch.zeros(3, 512, dtype = torch.bfloat16)
    codes = torch.zeros(256, 512, dtype = torch.float8_e4m3fn)
    F8._fp8_rowwise_direct(X, codes, torch.ones(256, 1), None, route, (fast, 0.0))
    F8._fp8_rowwise_direct(X, codes, torch.ones(256, 1), None, route)
    assert used == [fast, True]


@pytest.mark.gpu
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("tokens", [1, 40, 5000])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_the_row_kernel_answers_like_torchao(monkeypatch, dtype, tokens, bias):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("needs a card with FP8 cores")
    if dtype == torch.float16 and F8._SCALED_MM_FP16_OUT_BROKEN:
        pytest.skip("this torch writes wrong fp16 rows")
    layer = _weight(monkeypatch, "row", 256, 512).to("cuda")
    X = torch.randn(1, tokens, 512, dtype = dtype, device = "cuda")
    X *= torch.logspace(-4, 1, tokens, device = "cuda")[:, None].to(dtype)
    if dtype == torch.float16:
        X[0, 0] = X[0, 0].clamp(-1, 1) * 1e-4
        X[0, 0, 0] = 0.0001735687255859375
    added = torch.randn(256, dtype = dtype, device = "cuda") if bias else None
    with torch.no_grad():
        got = U.float8_row_linear(X, layer.weight, added)
        if got is None:
            pytest.skip("this card uses another FP8 kernel")
        if F8._fp8_rowwise_backend(X.device) == "tensorwise":
            # PyTorch for Windows has no FP8 multiply with row scales, so torchao stops: compare with the plain product.
            want = X.float() @ layer.weight.dequantize().float().t()
            error = (got.float() - (want if added is None else want + added.float())).norm(dim = -1)
            assert (
                got.dtype == dtype
                and (error <= 0.1 * want.norm(dim = -1) + 0.01 * got.float().norm(dim = -1)).all()
            )
            return
        want = torch.nn.functional.linear(X, layer.weight, added)
    assert got.dtype == want.dtype and torch.equal(got, want)


def test_torchao_searches_for_its_kernel_package_only_once(monkeypatch):
    import torchao.utils
    from torchao.quantization.quantize_.workflows.float8 import float8_tensor

    name = "_is_mslk_available"
    if not hasattr(float8_tensor, name):
        pytest.skip("this torchao does not look for mslk")
    searches = []
    search = lambda: bool(searches.append(1))
    monkeypatch.setattr(torchao.utils, name, search)
    monkeypatch.setattr(float8_tensor, name, search)
    for _ in range(2):
        loader_utils._remember_torchao_kernel_package()
    assert not any(getattr(float8_tensor, name)() for _ in range(3))
    assert getattr(torchao.utils, name) is getattr(float8_tensor, name)
    assert len(searches) == 1


def _placed_model(monkeypatch, layout, **options):
    if layout in ("row", "block"):
        layer = _weight(monkeypatch, layout, 128, 256)
    else:
        import torchao.quantization as tq

        layer = torch.nn.Linear(256, 128, bias = False, dtype = torch.bfloat16)
        tq.quantize_(layer, getattr(tq, layout)(**options))
        layer.weight.requires_grad_(False)
    layer.bias = torch.nn.Parameter(torch.zeros(128, dtype = torch.bfloat16))
    model = torch.nn.Sequential(layer)
    for _ in range(2):
        loader_utils._enable_float8_tensor_backward(model)
    return model


LAYOUTS = pytest.mark.parametrize(
    "layout", ["row", "block", "Int8WeightOnlyConfig", "IntxWeightOnlyConfig"]
)


@LAYOUTS
def test_a_second_training_run_can_place_the_model_again(monkeypatch, layout):
    model = copy.deepcopy(_placed_model(monkeypatch, layout))
    layer = model[0]
    layer.bias.grad = torch.ones_like(layer.bias)
    weight, seen = layer.weight, weakref.ref(layer.weight)
    assert model.to("cpu") is model
    assert layer.weight is weight is seen()
    del seen
    model.to(torch.float16)
    assert layer.weight is weight and not weight.requires_grad
    assert layer.bias.dtype == layer.bias.grad.dtype == torch.float16 and layer.bias.requires_grad
    assert list(layer._parameters) == list(layer.state_dict()) == ["weight", "bias"]

    def fail_on_the_bias(t):
        if t is layer.bias:
            raise ValueError("no room")
        return t.to("cpu")

    with pytest.raises(ValueError, match = "no room"):
        model._apply(fail_on_the_bias)
    assert layer.weight is weight


@LAYOUTS
def test_a_real_move_still_moves_the_weight_once(monkeypatch, layout):
    model = _placed_model(monkeypatch, layout)
    layer = model[0]
    weight, dense, calls = layer.weight, layer.weight.dequantize(), []

    def move(t):
        calls.append(t is weight)
        return t.clone()

    before = loader_utils._torchao_storage(weight)
    model._apply(move)
    assert sum(calls) == 1 and layer.weight is weight
    assert not set(before) & set(loader_utils._torchao_storage(weight))
    assert torch.equal(weight.dequantize(), dense)
    model.to("meta")
    assert {place[0].type for place in loader_utils._torchao_storage(layer.weight)} == {"meta"}
    assert layer.bias.is_meta and list(layer._parameters) == ["weight", "bias"]


@LAYOUTS
def test_a_placed_layer_can_still_be_saved_whole(monkeypatch, layout):
    import torchao.quantization as tq

    old = Version(torchao.__version__) < Version("0.17.0")
    options = {}
    if (
        layout == "Int8WeightOnlyConfig"
    ):  # version 1, the default before torchao 0.18, is not placed
        if old and "version" not in tq.Int8WeightOnlyConfig.__dataclass_fields__:
            pytest.skip("this torchao only makes version 1 weights, nothing of ours is saved")
        options["version"] = 2
    model = _placed_model(monkeypatch, layout, **options)
    text = vars(model[0]).get("extra_repr")
    if old and isinstance(text, types.MethodType) and not hasattr(model[0], text.__name__):
        pytest.skip("this torchao's own layers cannot be loaded again after torch.save")
    assert "_unsloth_lora_add" in model[0].__dict__
    file = io.BytesIO()
    torch.save(model, file)
    file.seek(0)
    copies = [torch.load(file, weights_only = False)]
    if layout not in ("row", "block"):  # plain pickle has no FP8 storage
        copies.append(pickle.loads(pickle.dumps(model)))
    for loaded in copies:
        loaded = loaded.to("cpu")
        assert torch.equal(loaded[0].weight.dequantize(), model[0].weight.dequantize())
        assert getattr(loaded[0], "_unsloth_lora_add", None) is None
        assert loaded[0].forward.__func__ is torch.nn.Linear.forward
        loader_utils._enable_float8_tensor_backward(loaded)
        assert loaded[0]._unsloth_lora_add.__func__ is model[0]._unsloth_lora_add.__func__


def test_the_bias_is_added_once(monkeypatch, no_torchao_kernel):
    layer = _weight(monkeypatch, "block", 256, 256)
    X = torch.randn(3, 256, dtype = torch.bfloat16)
    plain = loader_utils._float8_tensor_linear_forward(layer, X)
    layer.bias = torch.nn.Parameter(torch.ones(256, dtype = torch.bfloat16), requires_grad = False)
    assert torch.equal(loader_utils._float8_tensor_linear_forward(layer, X), plain + 1)


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("tokens", [1, 5])
def test_every_layer_of_a_generating_chain_takes_fp8_linear(
    monkeypatch, no_torchao_kernel, rows, tokens
):
    from peft import LoraConfig, get_peft_model

    model = torch.nn.Sequential(
        *[_weight(monkeypatch, "block", *shape) for shape in SHAPES[:2] * 2]
    )
    dense = [layer.weight.dequantize().to(torch.bfloat16) for layer in model]
    names = [str(i) for i in range(len(model))]
    layers = list(
        get_peft_model(
            model, LoraConfig(r = 4, target_modules = names, init_lora_weights = "gaussian")
        ).base_model.model
    )
    calls = []
    real = U.fp8_linear
    monkeypatch.setattr(U, "fp8_linear", lambda X, w, s: calls.append(w.shape) or real(X, w, s))
    X = torch.randn(rows, tokens, 512, dtype = torch.bfloat16)
    with torch.no_grad():
        for layer, W in zip(layers, dense):
            torch.nn.init.normal_(layer.lora_B["default"].weight, std = 0.1)
            A, B = layer.lora_A["default"].weight, layer.lora_B["default"].weight
            got = U.fast_linear_forward(layer, X)
            want = X.float() @ (W.float() + layer.scaling["default"] * B.float() @ A.float()).t()
            assert got.dtype == X.dtype and got.shape == want.shape
            assert (got.float() - want).norm() < 0.02 * want.norm()
            X = torch.tanh(got)
    assert calls == [W.shape for W in dense]
