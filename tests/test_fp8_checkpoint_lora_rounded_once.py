# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""FP8 checkpoints with 128 x 128 blocks (Qwen's own): base + LoRA is rounded once, so small updates arrive."""

import copy
import functools
import types

import pytest
import torch

peft = pytest.importorskip("peft")

import unsloth  # noqa: E402, F401
from peft.tuners.lora.layer import Linear as LoraLinear  # noqa: E402
from real_accelerator import has_real_cuda  # noqa: E402
from unsloth.kernels import fp8  # noqa: E402
from unsloth_zoo.compiler import patch_lora_forwards  # noqa: E402

if fp8.FP8Linear is None:
    pytest.skip("transformers has no FP8Linear", allow_module_level = True)

BF16 = torch.bfloat16
R = 16
DEVICES = ["cpu"] + (["cuda"] if has_real_cuda() else [])


@pytest.fixture(autouse = True)
def _patched_peft():
    before = LoraLinear.forward
    patch_lora_forwards({})
    yield
    LoraLinear.forward = before


def _layer(
    device,
    N = 512,
    K = 2048,
    bias = False,
    block = 128,
):
    gen = torch.Generator().manual_seed(0)
    W = torch.randn(N, K, generator = gen) * 0.02
    tiles = W.view(N // block, block, K // block, block)
    scale = tiles.abs().amax((1, 3)) / 448
    codes = (tiles / scale[:, None, :, None]).reshape(N, K).to(torch.float8_e4m3fn)
    with torch.device("meta"):
        base = fp8.FP8Linear(K, N, block_size = (block, block))
    base.weight = torch.nn.Parameter(codes.to(device), requires_grad = False)
    base.weight_scale_inv = torch.nn.Parameter(scale.to(device), requires_grad = False)
    values = 0.01 * torch.randn(N, generator = gen).to(device, BF16)
    base.bias = torch.nn.Parameter(values, requires_grad = False) if bias else None
    model = torch.nn.Module()
    model.proj = base
    config = peft.LoraConfig(r = R, lora_alpha = R, target_modules = ["proj"])
    layer = peft.inject_adapter_in_model(config, model).proj.to(device)
    # As get_peft_model leaves them; the injection alone copies the FP8 dtype of the base.
    layer.lora_A["default"].weight.data = (0.02 * torch.randn(R, K, generator = gen)).to(device)
    layer.lora_B["default"].weight.data = torch.zeros(N, R, device = device)
    return layer.train()


def _share(layer, x):
    """How much of a small update reaches the output."""
    B = layer.lora_B["default"].weight
    signs = torch.sign(torch.randn(B.shape, generator = torch.Generator().manual_seed(1))).to(B)
    out = []
    with torch.no_grad(), torch.autocast(x.device.type, dtype = BF16, cache_enabled = False):
        for size in (4e-5, 4e-3):
            B.copy_(size * signs)
            up = layer(x).float()
            B.copy_(-size * signs)
            out.append(up - layer(x).float())
    big = out[1] / 100
    return float((out[0] * big).sum() / big.square().sum())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("block", [64, 128])
def test_a_small_update_arrives(device, block):
    layer = _layer(device, block = block)
    x = torch.randn(4, 512, 2048, generator = torch.Generator().manual_seed(2)).to(device, BF16)
    assert _share(layer, x) > 0.9
    add = fp8.FP8Linear._unsloth_lora_add
    del fp8.FP8Linear._unsloth_lora_add
    try:
        assert _share(layer, x) < 0.4, "the old order must show the loss"
    finally:
        fp8.FP8Linear._unsloth_lora_add = add


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("rows", [800, 1000, 1500])
def test_output_and_gradients_match_the_old_order(device, compiled, rows):
    if compiled and tuple(int(v) for v in torch.__version__.split(".")[:2]) < (2, 10):
        pytest.skip("compiled layers keep PEFT's order before torch 2.10")
    layer = _layer(device, bias = True)
    gen = torch.Generator().manual_seed(3)
    with torch.no_grad():
        B = layer.lora_B["default"].weight
        B.copy_((0.1 * torch.randn(B.shape, generator = gen)).to(B))
    x = torch.randn(1, rows, 2048, generator = gen).to(device, BF16).requires_grad_()
    dy = torch.randn(1, rows, 512, generator = gen).to(device, BF16)
    wanted = [x, layer.lora_A["default"].weight, layer.lora_B["default"].weight]

    def run(forward):
        with torch.autocast(device, dtype = BF16, cache_enabled = False):
            out = forward(x)
        return out.detach(), *torch.autograd.grad(out, wanted, dy)

    calls = []
    add = fp8._fp8_block_lora_add
    fp8.FP8Linear._unsloth_lora_add = lambda self, x: calls.append(1) or add(self, x)
    try:
        new = run(torch.compile(layer, backend = "aot_eager") if compiled else layer)
        assert calls, "the new order did not run"
        fp8.FP8Linear._unsloth_lora_add = lambda self, x: None
        old = run(layer)
    finally:
        fp8.FP8Linear._unsloth_lora_add = add
    for a, b in zip(new, old):
        assert a.dtype == b.dtype and (a - b).float().norm() < 0.01 * b.float().norm()


def test_narrow_layers_and_few_rows_keep_the_faster_order():
    x = torch.randn(1000, 2048, dtype = BF16)
    assert _layer("cpu", K = 384).base_layer._unsloth_lora_add is None
    wide = _layer("cpu").base_layer
    assert wide._unsloth_lora_add(x) is not None
    assert wide._unsloth_lora_add(x[:512]) is None


@pytest.mark.parametrize("K,asked", [(384, 0), (2048, 1)])
def test_narrow_layers_are_not_asked_in_every_step(K, asked, monkeypatch):
    calls, add = [], fp8._fp8_block_lora_add
    monkeypatch.setattr(
        fp8.FP8Linear, "_unsloth_lora_add", lambda self, x: calls.append(1) or add(self, x)
    )
    layer = copy.deepcopy(_layer("cpu", K = K))
    x = torch.randn(1, 1000, K).to(BF16)
    with torch.autocast("cpu", dtype = BF16, cache_enabled = False):
        for _ in range(3):
            layer(x)
    assert len(calls) == 3 * asked


def _resized(base, K):
    """The base of a layer with K inputs, in a layer that was made with another width."""
    source = _layer("cpu", K = K).base_layer
    base.in_features, base.out_features = K, source.out_features
    base.weight, base.weight_scale_inv = source.weight, source.weight_scale_inv
    base.bias = None
    return base


def test_a_width_set_after_init_decides():
    def asked(base, K):
        add = base._unsloth_lora_add
        return add is not None and add(torch.randn(1000, K, dtype = BF16)) is not None

    def empty():  # as unsloth_zoo makes the layers of a model taken from vLLM
        return fp8.FP8Linear(0, 0, block_size = (128, 128))

    assert asked(_resized(empty(), 2048), 2048)
    assert not asked(_resized(empty(), 384), 384)
    assert not asked(_resized(_layer("cpu").base_layer, 384), 384)


@pytest.mark.parametrize("K", [384, 2048])
def test_a_layer_turned_into_16_bit_forgets_the_decision(K):
    from unsloth.models.float8_training import _fp8_linear_to_16bit
    base = _fp8_linear_to_16bit(_layer("cpu", K = K).base_layer, BF16)
    assert type(base) is torch.nn.Linear and not hasattr(base, "_unsloth_lora_add")


@pytest.mark.parametrize("made_empty", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_every_layer_of_a_chain_takes_the_new_order(compiled, made_empty, monkeypatch):
    if compiled and tuple(int(v) for v in torch.__version__.split(".")[:2]) < (2, 10):
        pytest.skip("compiled layers keep PEFT's order before torch 2.10")
    fp8.resolve_fp8_block_quant_linear()
    layers = [_layer("cpu", N = 2048, bias = i % 2 == 1) for i in range(4)]
    if made_empty:
        for layer in layers:
            made = fp8.FP8Linear(0, 0, block_size = (128, 128))
            made.__dict__.update(
                {k: v for k, v in layer.base_layer.__dict__.items() if k != "_unsloth_lora_add"}
            )
            layer.base_layer = made
    taken = []
    add = fp8._fp8_block_lora_add

    def counted(self, x):
        out = add(self, x)
        taken.append(out is not None)
        return out

    monkeypatch.setattr(fp8.FP8Linear, "_unsloth_lora_add", counted)
    model = torch.nn.Sequential(*layers)
    run = torch.compile(model, backend = "aot_eager", fullgraph = True) if compiled else model
    x = torch.randn(2, 400, 2048).to(BF16).requires_grad_()
    with torch.autocast("cpu", dtype = BF16, cache_enabled = False):
        run(x).float().sum().backward()
    assert len(taken) >= 4 and all(taken)
    assert all(layer.lora_B["default"].weight.grad.norm() > 0 for layer in layers)


@pytest.mark.parametrize("where", ["layer", "class"])
def test_a_forward_replaced_after_the_load_runs_once(where, monkeypatch):
    layer = _layer("cpu")
    base, own, ran = layer.base_layer, fp8.FP8Linear.forward, []

    @functools.wraps(own)
    def other(self, x):
        ran.append(1)
        return own(self, x) + 1000

    if where == "layer":
        base.forward = types.MethodType(other, base)
    else:
        monkeypatch.setattr(fp8.FP8Linear, "forward", other)
    with torch.autocast("cpu", dtype = BF16, cache_enabled = False):
        out = layer(torch.randn(1, 1000, 2048).to(BF16))
    assert len(ran) == 1 and out.float().mean() > 900


@pytest.mark.skipif(not has_real_cuda(), reason = "the FP8 kernels need CUDA")
@pytest.mark.parametrize("rows", [17, 64, 100, 1000])
@pytest.mark.parametrize("N,K", [(512, 2048), (1024, 3072)])
def test_the_kernel_adds_before_it_rounds(rows, N, K, monkeypatch):
    monkeypatch.setattr(fp8, "_FP8_BLOCK_ADD_MIN_ROWS", 17)
    layer = _layer("cuda", N, K)
    base = layer.base_layer
    x = torch.randn(rows, K, device = "cuda", dtype = BF16)
    add = base._unsloth_lora_add(x)
    if add is None:
        pytest.skip("this card multiplies blocks with cuBLASLt")
    delta = 1e-3 * torch.randn(rows, N, device = "cuda", dtype = BF16)
    kept = delta.clone()
    if fp8._fp8_kernel_unsupported(base.weight, torch.float8_e4m3fn):
        pytest.skip("no FP8 kernels on this card")
    qx, sx = fp8.act_quant(x, 128)
    exact = fp8.w8a8_block_fp8_matmul_triton(
        qx, base.weight, sx, base.weight_scale_inv, [128, 128], torch.float32
    )
    assert torch.equal(add(delta), (exact + delta.float()).to(BF16))
    assert torch.equal(delta, kept)
