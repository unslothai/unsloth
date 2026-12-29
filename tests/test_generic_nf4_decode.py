# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""FastModel's Linear4bit takes Unsloth's NF4 kernel for one-token steps where it was measured faster."""

from types import SimpleNamespace

import pytest
import torch
from real_accelerator import has_real_cuda

from unsloth.kernels import nf4_generic_decode as D

IN, OUT = 128, 32


@pytest.fixture
def route(monkeypatch):
    calls = []

    def gemv(
        x,
        weight,
        quant_state,
        out = None,
    ):
        calls.append(("gemv", x.shape[0]))
        return torch.ones(x.shape[0], 1, OUT, dtype = x.dtype)

    monkeypatch.setattr(D.K, "_USE_NF4_KERNELS", True)
    monkeypatch.setattr(D.K, "_TRITON_GEMV_EAGER", True)
    monkeypatch.setattr(D.K, "_gemv_rows_cap", lambda device: 4)
    monkeypatch.setattr(D, "_own_from", lambda device: (3, 0))
    monkeypatch.setattr(D.K, "_gemv_rows", gemv)
    monkeypatch.setattr(D.K, "_nf4_lora_linear", None)  # also on a card where the one launch is on
    return calls


def _module(
    dtype = torch.bfloat16,
    bias = False,
    **state,
):
    weight = torch.zeros(IN * OUT // 2, 1, dtype = torch.uint8)
    qs = dict(quant_type = "nf4", shape = torch.Size([OUT, IN]), blocksize = 64, dtype = dtype)
    return (
        SimpleNamespace(
            weight = weight,
            bias = torch.full((OUT,), 2.0, dtype = dtype) if bias else None,
            compute_dtype = dtype,
        ),
        SimpleNamespace(**{**qs, **state}),
    )


def _call(x, module, state):
    return D._own_kernel(module, x, state, lambda x: True, lambda x: True)


@pytest.mark.parametrize("rows", [3, 4])
def test_one_token_steps_take_our_kernel(route, rows):
    out = _call(torch.zeros(rows, 1, IN, dtype = torch.bfloat16), *_module(bias = True))
    assert route == [("gemv", rows)]
    assert out.shape == (rows, 1, OUT) and (out == 3).all()


def test_flat_rows_of_an_moe_layer_take_our_kernel(route):
    out = _call(torch.zeros(3, IN, dtype = torch.bfloat16), *_module(bias = True))
    assert route == [("gemv", 3)]
    assert out.shape == (3, OUT) and (out == 3).all()


def test_a_layer_without_lora_takes_the_one_launch_kernel_up_to_its_rows(route, monkeypatch):
    def one_launch(x, weight, quant_state, A, B, scale, bias, out, base_only):
        assert A is B is out is None and base_only
        route.append(("one launch", x.shape[0]))
        return x.new_full((x.shape[0], 1, OUT), 5.0) if x.shape[0] != 7 else None

    monkeypatch.setattr(D.K, "_nf4_lora_linear", one_launch)
    monkeypatch.setattr(D.K, "_shim_remember", lambda *args: None)
    monkeypatch.setattr(
        D.K, "_nf4_lora_takes", lambda rows, index, lora = True: not lora and rows <= 8
    )
    for rows in (1, 8):
        out = _call(torch.zeros(rows, 1, IN, dtype = torch.bfloat16), *_module(bias = True))
        assert out.shape == (rows, 1, OUT) and (out == 5).all()
    assert _call(torch.zeros(7, 1, IN, dtype = torch.bfloat16), *_module()) is None
    assert _call(torch.zeros(9, 1, IN, dtype = torch.bfloat16), *_module()) is None
    assert route == [("one launch", 1), ("one launch", 8), ("one launch", 7)]
    # What the one launch leaves alone still meets the kernel for few rows.
    monkeypatch.setattr(D.K, "_nf4_lora_linear", lambda *args: None)
    out = _call(torch.zeros(3, 1, IN, dtype = torch.bfloat16), *_module(bias = True))
    assert route.pop() == ("gemv", 3) and (out == 3).all()
    monkeypatch.setattr(D.K, "_nf4_lora_linear", one_launch)
    monkeypatch.setattr(D, "_on_cuda", lambda x: True)
    with torch.no_grad():
        mlp = _MLP(_Child("nf4"))
        assert [D._compiled_forward_steps_aside((mlp, _rows(n)), {}) for n in (1, 8, 9)] == [
            True,
            True,
            False,
        ]


@pytest.mark.parametrize(
    "shape,state",
    [
        ((5, 1, IN), {}),  # more rows than this GPU's cap
        ((2, 1, IN), {}),  # fewer rows than our kernel needs to win
        ((1, 7, IN), {}),  # prompt
        ((5, IN), {}),
        ((IN,), {}),
        ((4, 1, IN), {"quant_type": "fp4"}),
        ((4, 1, IN), {"shape": torch.Size([OUT, IN * 2])}),
        ((4, 1, IN), {"dtype": torch.float16}),
    ],
)
def test_other_calls_stay_with_bitsandbytes(route, shape, state):
    assert _call(torch.zeros(shape, dtype = torch.bfloat16), *_module(**state)) is None
    assert route == []


def test_a_step_that_needs_gradients_stays_with_bitsandbytes(route):
    x = torch.zeros(4, 1, IN, dtype = torch.bfloat16, requires_grad = True)
    assert _call(x, *_module()) is None
    with torch.no_grad():
        assert _call(x, *_module()) is not None


def test_a_gpu_that_wins_only_on_wide_layers_leaves_the_others(route, monkeypatch):
    x = torch.zeros(4, 1, IN, dtype = torch.bfloat16)
    monkeypatch.setattr(D, "_own_from", lambda device: (4, IN * OUT + 1))
    assert _call(x, *_module()) is None
    monkeypatch.setattr(D, "_own_from", lambda device: (4, IN * OUT))
    assert _call(x, *_module()) is not None


def test_install_wraps_the_zoo_hook_once_and_falls_through(monkeypatch, route):
    zoo = pytest.importorskip("unsloth_zoo.temporary_patches.bitsandbytes")
    seen = []
    monkeypatch.setattr(zoo, "_bnb_4bit_direct", lambda *args: seen.append(args) or "bitsandbytes")
    monkeypatch.setattr(D.K, "_is_rocm_torch", lambda torch: False)
    monkeypatch.setenv("UNSLOTH_GENERIC_NF4_DECODE", "0")
    assert not D.install_generic_nf4_decode()
    monkeypatch.delenv("UNSLOTH_GENERIC_NF4_DECODE")
    assert D.install_generic_nf4_decode()
    hook = zoo._bnb_4bit_direct
    assert D.install_generic_nf4_decode() and zoo._bnb_4bit_direct is hook
    module, state = _module()
    assert hook(module, torch.zeros(1, 7, IN, dtype = torch.bfloat16), state) == "bitsandbytes"
    assert len(seen) == 1


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("rows", [1, 2, 4])
def test_output_matches_the_dequantized_weight(rows, bias, monkeypatch):
    bnb = pytest.importorskip("bitsandbytes")
    if not D.install_generic_nf4_decode():
        pytest.skip(reason = "Triton NF4 kernels need CUDA and a supported Triton")
    monkeypatch.setattr(D, "_own_from", lambda device: (2, 0))
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(False) else torch.float16
    layer = bnb.nn.Linear4bit(
        512, 256, bias = bias, compute_dtype = dtype, quant_type = "nf4", compress_statistics = True
    ).cuda()
    x = torch.randn(rows, 1, 512, dtype = dtype, device = "cuda")
    weight = bnb.functional.dequantize_4bit(layer.weight.data, layer.weight.quant_state).float()
    want = x.float() @ weight.t() + (layer.bias.float() if bias else 0)
    layer.weight.quant_state.dtype = dtype  # as on a loaded model; fresh layers keep float32
    before = D.GENERIC_NF4_DECODE_STATS["own"]
    with torch.inference_mode():
        out = layer(x)
    if 2 <= rows <= D.K._gemv_rows_cap(x.device):
        assert D.GENERIC_NF4_DECODE_STATS["own"] == before + 1
    assert (out.float() - want).norm() / want.norm() < 1e-2


class _Child(torch.nn.Module):
    def __init__(self, quant_type):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(2), requires_grad = False)
        self.weight.quant_state = SimpleNamespace(quant_type = quant_type, shape = (OUT, IN))


class _Packed(torch.nn.Module):
    @property
    def weight(self):
        pytest.fail("decoded a packed weight")


class _Lora(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base_layer = base


class _MLP(torch.nn.Module):
    def __init__(self, child):
        super().__init__()
        self.act = torch.nn.Identity()
        self.proj = child


@pytest.fixture
def aside(route, monkeypatch):
    monkeypatch.setattr(D, "_on_cuda", lambda x: True)
    return D._compiled_forward_steps_aside


def _rows(n):
    return torch.zeros(n, 1, IN, dtype = torch.bfloat16)


@pytest.mark.parametrize("wrap", [lambda c: c, _Lora])
def test_a_compiled_mlp_with_4bit_layers_steps_aside_for_one_token(aside, wrap):
    mlp = _MLP(wrap(_Child("nf4")))
    with torch.no_grad():
        assert aside((mlp, _rows(4)), {}) and aside((mlp,), {"x": _rows(3)})
        # Compiled is faster below the GPU's row floor; above the cap our kernel does not run.
        assert not any(aside((mlp, _rows(n)), {}) for n in (1, 2, 5))


def test_a_compiled_mlp_with_small_layers_stays_compiled(aside, monkeypatch):
    monkeypatch.setattr(D, "_own_from", lambda device: (3, IN * OUT + 1))
    with torch.no_grad():
        assert not aside((_MLP(_Child("nf4")), _rows(4)), {})


def test_a_compiled_mlp_stays_compiled_after_our_kernels_failed(aside, monkeypatch):
    monkeypatch.setattr(D.K, "_USE_NF4_KERNELS", False)
    with torch.no_grad():
        assert not aside((_MLP(_Child("nf4")), _rows(4)), {})


def test_other_compiled_calls_stay_compiled(aside):
    nf4, x = _MLP(_Child("nf4")), _rows(4)
    with torch.no_grad():
        for module, value in (
            (_MLP(_Child("fp4")), x),
            (_MLP(torch.nn.Linear(2, 2)), x),
            (_MLP(_Packed()), x),
            (_MLP(_Lora(_Packed())), x),
            (nf4, x.expand(4, 3, IN)),  # prompt
            (nf4, x.float()),
        ):
            assert not aside((module, value), {})
        assert not aside((x, x), {})  # a function, not a module
        assert not aside((nf4, x, x), {})
    assert not aside((nf4, x), {})  # training


@pytest.mark.parametrize(
    "arch,geforce,wide,narrow",
    [
        ((12, 0), True, 4, 4),
        ((8, 9), True, 4, None),
        ((8, 9), False, None, None),
        ((7, 5), False, None, None),
    ],
)
def test_only_measured_gpus_and_sizes_take_our_kernel(monkeypatch, arch, geforce, wide, narrow):
    """wide: the 3840 x 15360 MLP of Gemma 4 12B, narrow: the 2560 x 10240 one of E4B."""
    monkeypatch.setattr(D, "_OWN_FROM_DEVICE", {})
    monkeypatch.setattr(D.torch.cuda, "get_device_capability", lambda device: arch)
    monkeypatch.setattr(D.K, "_is_geforce_device", lambda device: geforce)
    rows, elements = D._own_from(torch.device("cuda", 0))
    for want, size in ((wide, 3840 * 15360), (narrow, 2560 * 10240)):
        assert (rows if rows <= 64 and size >= elements else None) == want


def test_install_gives_unsloth_zoo_the_hook(monkeypatch):
    from unsloth_zoo.temporary_patches import bitsandbytes as zoo
    from unsloth_zoo.temporary_patches import utils as zoo_utils

    if not hasattr(zoo_utils, "EAGER_FORWARD_HOOK"):
        pytest.skip(reason = "older unsloth_zoo without EAGER_FORWARD_HOOK")
    monkeypatch.setattr(D.K, "_is_rocm_torch", lambda torch_: False)
    monkeypatch.setattr(D.K, "_USE_NF4_KERNELS", True)
    monkeypatch.setattr(zoo, "_bnb_4bit_direct", lambda self, x, state: None)
    monkeypatch.setattr(zoo_utils, "EAGER_FORWARD_HOOK", [None])
    assert D.install_generic_nf4_decode()
    assert zoo_utils.EAGER_FORWARD_HOOK[0] is D._compiled_forward_steps_aside


class _Layer(torch.nn.Module):
    """A 4-bit layer whose config computes in bf16, asking the fp16 way first."""

    def __init__(self):
        super().__init__()
        self.weight, self.bias, self.compute_dtype = torch.eye(IN), None, torch.bfloat16

    def forward(self, x):
        out = D._in_fp16(self, x, None)
        return x * 1 if out is None else out


@pytest.fixture
def fp16_launches(monkeypatch):
    taken = []

    def launch(x, weight, quant_state, bias):
        taken.append(x.dtype)
        return x.unsqueeze(1).clone()

    monkeypatch.setattr(D.K, "_SHIM_T4", {None})  # the index of a CPU tensor's device
    monkeypatch.setattr(D.K, "shim_one_launch_again", lambda *args: None)
    monkeypatch.setattr(D.K, "_shim_one_launch", launch)
    return taken


def test_every_layer_of_an_fp16_model_answers_in_fp16_on_a_card_without_bf16(fp16_launches):
    model = torch.nn.Sequential(*(_Layer() for _ in range(5))).eval()
    x = torch.randn(2, 3, IN, dtype = torch.float16)
    with torch.no_grad():
        assert torch.equal(model(x), x)
    assert fp16_launches == [torch.float16] * 5


@pytest.mark.parametrize("reentrant", [True, False])
def test_checkpointed_training_never_answers_in_fp16(fp16_launches, reentrant):
    from torch.utils.checkpoint import checkpoint

    model = torch.nn.Sequential(_Layer(), _Layer()).train()
    x = torch.randn(2, 3, IN, dtype = torch.float16, requires_grad = True)
    checkpoint(model, x, use_reentrant = reentrant).sum().backward()
    assert x.grad is not None and fp16_launches == []


@pytest.mark.parametrize("case", ["fp16", "bf16", "grad", "input", "compute", "card", "bias"])
def test_everything_else_stays_in_bf16(fp16_launches, monkeypatch, case):
    layer, x = _Layer().eval(), torch.randn(1, IN, dtype = torch.float16)
    if case == "input":
        x = x.to(torch.bfloat16)
    elif case == "compute":
        layer.compute_dtype = torch.float16
    elif case == "card":
        monkeypatch.setattr(D.K, "_SHIM_T4", set())
    elif case == "bias":
        layer.bias = torch.zeros(IN, dtype = torch.bfloat16)
    autocast = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(case)
    with (
        torch.set_grad_enabled(case == "grad"),
        torch.autocast("cpu", dtype = autocast or torch.bfloat16, enabled = autocast is not None),
    ):
        layer(x)
    assert fp16_launches == []
