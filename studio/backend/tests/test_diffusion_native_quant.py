# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Torchao-free int8 / fp8 (AMD, ROCm stub) and NVIDIA int8 W8A8 under offload; ROCm is monkeypatched."""

from __future__ import annotations

import shutil
import sys
import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_native_quant as nq
import core.inference.diffusion_transformer_quant as tq
import core.inference.rocm_bf16 as rocm_bf16


def _target(device = "cuda", dtype = None):
    return types.SimpleNamespace(device = device, dtype = torch.bfloat16 if dtype is None else dtype)


@pytest.fixture
def rocm(monkeypatch):
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: True)
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)
    # the measured RDNA arch (rdna_explicit_w8a8_reason reads the target card's gfx arch)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: "gfx1151")


@pytest.fixture
def win_stub(monkeypatch):
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    monkeypatch.setattr(tq, "is_stubbed", lambda name: name == "torchao")


@pytest.fixture
def nvidia(monkeypatch):
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)


class _Block(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.to_q = torch.nn.Linear(dim, dim)
        self.ff = torch.nn.Linear(dim, 2 * dim, bias = False)
        self.out = torch.nn.Linear(2 * dim, dim)
        self.small = torch.nn.Linear(dim, 8)

    def forward(self, x):
        return self.out(torch.nn.functional.gelu(self.ff(self.to_q(x)))) + self.small(x).sum(
            -1, keepdim = True
        )


class _Toy(torch.nn.Module):
    def __init__(
        self,
        dim = 128,
        depth = 2,
    ):
        super().__init__()
        self.blocks = torch.nn.ModuleList(_Block(dim) for _ in range(depth))

    def forward(self, x):
        for b in self.blocks:
            x = x + b(x)
        return x


def _toy(dtype = torch.bfloat16):
    torch.manual_seed(0)
    return _Toy().to(dtype)


@pytest.mark.parametrize("scheme", ["int8", "fp8", "INT8", " fp8 "])
def test_rocm_and_stub_hosts_take_explicit_int8_and_fp8(rocm, scheme):
    assert tq.native_quant_host(_target())
    assert tq.native_quant_scheme(_target(), scheme) == scheme.strip().lower()


def test_windows_stub_host_is_native(win_stub):
    assert tq.native_quant_host(_target())
    assert tq.native_quant_scheme(_target(), "int8") == "int8"


@pytest.mark.parametrize("scheme", [None, "auto", "none", "off", "nvfp4", "mxfp8"])
def test_auto_and_other_schemes_never_go_native(rocm, scheme):
    assert tq.native_quant_scheme(_target(), scheme) is None


@pytest.mark.parametrize(
    "target",
    [
        _target(device = "cpu"),
        _target(device = "xpu"),
        _target(dtype = torch.float16),
        _target(dtype = torch.float32),
    ],
)
def test_non_cuda_or_non_bf16_is_never_native_even_on_rocm(rocm, target):
    assert not tq.native_quant_host(target)
    assert tq.native_quant_scheme(target, "int8") is None


@pytest.mark.parametrize("device", ["cuda", "cpu", "xpu"])
def test_nvidia_and_other_hosts_are_never_native_without_offload(nvidia, device):
    assert not tq.native_quant_host(_target(device = device))
    for scheme in ("int8", "fp8", "nvfp4", "mxfp8", "auto"):
        assert tq.native_quant_scheme(_target(device = device), scheme) is None
        assert tq.native_quant_scheme(_target(device = device), scheme, offload = False) is None


_NVIDIA_TABLE = [
    ("int8", True, "int8"),
    ("INT8", True, "int8"),
    ("int8", False, None),
    ("fp8", True, None),
    ("fp8", False, None),
    ("nvfp4", True, None),
    ("mxfp8", True, None),
    ("auto", True, None),
    (None, True, None),
    ("none", True, None),
]


@pytest.mark.parametrize("scheme,offload,expect", _NVIDIA_TABLE)
def test_nvidia_takes_native_int8_only_under_offload(nvidia, scheme, offload, expect):
    assert tq.native_offload_host(_target())
    assert tq.native_quant_scheme(_target(), scheme, offload = offload) == expect


@pytest.mark.parametrize(
    "target",
    [
        _target(device = "cpu"),
        _target(device = "xpu"),
        _target(dtype = torch.float16),
        _target(dtype = torch.float32),
    ],
)
def test_the_offload_route_needs_a_bf16_cuda_target(nvidia, target):
    assert not tq.native_offload_host(target)
    assert tq.native_quant_scheme(target, "int8", offload = True) is None


def test_amd_hosts_are_not_the_nvidia_offload_host(rocm):
    assert not tq.native_offload_host(_target())
    for scheme in ("int8", "fp8"):
        assert tq.native_quant_scheme(_target(), scheme, offload = True) == scheme
        assert tq.native_quant_scheme(_target(), scheme, offload = False) == scheme


def test_windows_stub_is_not_the_nvidia_offload_host(win_stub):
    assert not tq.native_offload_host(_target())
    assert tq.native_quant_scheme(_target(), "fp8", offload = True) == "fp8"


def test_nvidia_offload_route_respects_the_family_deny_list(nvidia, monkeypatch):
    monkeypatch.setitem(tq._FAMILY_SCHEME_DENY, "toy-family", frozenset({tq.TQ_INT8}))
    assert tq.native_quant_scheme(_target(), "int8", family = "toy-family", offload = True) is None
    assert (
        tq.native_quant_scheme(_target(), "int8", family = "qwen-image-2.1", offload = True) == "int8"
    )


@pytest.mark.parametrize(
    "env,expect_amd,expect_nvidia",
    [
        (None, False, True),
        ("1", True, True),
        ("0", False, False),
        ("yes", False, True),
    ],
)
def test_w8a8_default_differs_by_route(monkeypatch, env, expect_amd, expect_nvidia):
    if env is None:
        monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV, raising = False)
    else:
        monkeypatch.setenv(nq.NATIVE_INT8_ACT_ENV, env)
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: True)
    assert tq.native_int8_act(_target()) is expect_amd
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    assert tq.native_int8_act(_target()) is expect_nvidia


def test_explicit_int8_keeps_its_weight_only_default_on_rdna(rocm, monkeypatch):
    monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV, raising = False)
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: True)
    assert tq.native_int8_act(_target()) is False


def test_rdna_auto_w8a8_reason_is_per_family_with_a_kill_switch(rocm, monkeypatch):
    monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV, raising = False)
    monkeypatch.setattr(tq._sys, "platform", "linux")
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: True)
    monkeypatch.setitem(tq._FAMILY_RDNA_AUTO_W8A8, "toy-family", "measured")
    assert tq.rdna_auto_w8a8_reason(_target(), "toy-family") == "measured"
    assert tq.rdna_auto_w8a8_reason(_target(), "Toy-Family ") == "measured"
    assert tq.rdna_auto_w8a8_reason(_target(), "other-family") is None
    assert tq.rdna_auto_w8a8_reason(_target(dtype = torch.float16), "toy-family") is None
    assert tq.rdna_auto_w8a8_reason(_target("cpu"), "toy-family") is None
    monkeypatch.setenv(nq.NATIVE_INT8_ACT_ENV, "0")
    assert tq.rdna_auto_w8a8_reason(_target(), "toy-family") is None
    monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV)
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: False)
    assert tq.rdna_auto_w8a8_reason(_target(), "toy-family") is None
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: True)
    monkeypatch.setitem(tq._FAMILY_SCHEME_DENY, "toy-family", frozenset({tq.TQ_INT8}))
    assert tq.rdna_auto_w8a8_reason(_target(), "toy-family") is None


def test_rdna_explicit_int8_reason_covers_every_family_with_the_same_gates(rocm, monkeypatch):
    monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV, raising = False)
    monkeypatch.setattr(tq._sys, "platform", "linux")
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: True)
    assert tq.rdna_explicit_int8_reason(_target(), "toy-family") is not None
    assert tq.rdna_explicit_int8_reason(_target(), "flux.3-klein") is not None
    assert tq.rdna_explicit_int8_reason(_target(dtype = torch.float16), "toy-family") is None
    assert tq.rdna_explicit_int8_reason(_target("cpu"), "toy-family") is None
    monkeypatch.setenv(nq.NATIVE_INT8_ACT_ENV, "0")
    assert tq.rdna_explicit_int8_reason(_target(), "toy-family") is None
    monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV)
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: False)
    assert tq.rdna_explicit_int8_reason(_target(), "toy-family") is None
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: True)
    monkeypatch.setitem(tq._FAMILY_SCHEME_DENY, "toy-family", frozenset({tq.TQ_INT8}))
    assert tq.rdna_explicit_int8_reason(_target(), "toy-family") is None
    _compile_probe(monkeypatch, False)
    monkeypatch.setattr(tq._sys, "platform", "win32")
    assert tq.rdna_explicit_int8_reason(_target(), "flux.3-klein") is None


def test_rdna_explicit_int8_reason_is_rocm_only(nvidia, monkeypatch):
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: True)
    monkeypatch.setattr(tq._sys, "platform", "linux")
    assert tq.rdna_explicit_int8_reason(_target(), "toy-family") is None


def test_rdna_auto_w8a8_ships_only_for_the_measured_families():
    # Wan, small DiTs, edit / layered stay bf16; FLUX.3 Klein, MOSS-Image and Z-Image only on gfx1151
    # (RDNA_AUTO_W8A8_MEASURED_ARCH_ONLY); Krea-2 only on gfx1151 with the resident build cache on
    # (RDNA_AUTO_W8A8_CACHED_BUILD).
    assert set(tq._FAMILY_RDNA_AUTO_W8A8) == {
        "qwen-image",
        "qwen-image-2.1",
        "flux.3-klein",
        "moss-image",
        "moss-image-base",
        "z-image",
        "krea-2",
    }


def _compile_probe(monkeypatch, verdict):
    """Stub the ROCm regional compile probe; returns the list of ordinals it was asked about."""
    from core.inference import diffusion_rocm_compile as rc

    asked: list = []

    def probe(device = None):
        asked.append(device)
        if isinstance(verdict, BaseException):
            raise verdict
        return verdict

    monkeypatch.setattr(rc, "rocm_block_compile_works", probe)
    return asked


@pytest.mark.parametrize("platform", ["win32", "cygwin"])
@pytest.mark.parametrize(
    "verdict,expect", [(True, True), (False, False), (RuntimeError("probe"), False)]
)
def test_rdna_tiers_off_linux_follow_the_compile_probe(
    rocm, monkeypatch, platform, verdict, expect
):
    # Windows ROCm: the compiled RDNA int8 tiers engage only once the regional compile probe passed on this card.
    monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV, raising = False)
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: True)
    monkeypatch.setitem(tq._FAMILY_RDNA_AUTO_W8A8, "toy-family", "measured")
    monkeypatch.setattr(tq._sys, "platform", platform)
    asked = _compile_probe(monkeypatch, verdict)
    target = types.SimpleNamespace(device = "cuda", dtype = torch.bfloat16, ordinal = 0)
    assert (tq.rdna_auto_w8a8_reason(target, "toy-family") == "measured") is expect
    assert (tq.rdna_explicit_int8_reason(target, "flux.3-klein") is not None) is expect
    assert (tq.rdna_explicit_w8a8_reason(target, "flux.3-klein") is not None) is expect
    assert asked and set(asked) == {0}


def test_rdna_tiers_off_linux_check_the_cheap_gates_before_probing(rocm, monkeypatch):
    # A host whose RDNA kernels are not ready (or the kill switch) never pays for the compile probe.
    monkeypatch.setattr(tq._sys, "platform", "win32")
    asked = _compile_probe(monkeypatch, True)
    monkeypatch.setitem(tq._FAMILY_RDNA_AUTO_W8A8, "toy-family", "measured")
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: False)
    assert tq.rdna_auto_w8a8_reason(_target(), "toy-family") is None
    assert tq.rdna_explicit_int8_reason(_target(), "toy-family") is None
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: True)
    monkeypatch.setenv(nq.NATIVE_INT8_ACT_ENV, "0")
    assert tq.rdna_auto_w8a8_reason(_target(), "toy-family") is None
    assert tq.rdna_explicit_int8_reason(_target(), "toy-family") is None
    assert asked == []


def test_rdna_tiers_on_linux_never_run_the_probe_at_decision_time(rocm, monkeypatch):
    # Linux keeps its measured behaviour: the probe still runs when the compile tier engages, not here.
    monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV, raising = False)
    monkeypatch.setattr(tq._sys, "platform", "linux")
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: True)
    monkeypatch.setitem(tq._FAMILY_RDNA_AUTO_W8A8, "toy-family", "measured")
    asked = _compile_probe(monkeypatch, False)
    assert tq.rdna_auto_w8a8_reason(_target(), "toy-family") == "measured"
    assert tq.rdna_explicit_int8_reason(_target(), "toy-family") is not None
    assert asked == []


def test_rdna_compile_probe_kill_switch_keeps_windows_eager(rocm, monkeypatch):
    from core.inference import diffusion_rocm_compile as rc

    monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV, raising = False)
    monkeypatch.setattr(tq._sys, "platform", "win32")
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: True)
    monkeypatch.setenv(rc.ENV, "0")
    assert tq.rdna_explicit_int8_reason(_target(), "flux.3-klein") is None


def test_rdna_auto_w8a8_reason_is_rocm_only(nvidia, monkeypatch):
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda *_a: True)
    monkeypatch.setitem(tq._FAMILY_RDNA_AUTO_W8A8, "toy-family", "measured")
    assert tq.rdna_auto_w8a8_reason(_target(), "toy-family") is None


def test_rocm_rdna_w8a8_ready_is_false_without_a_rocm_gpu(monkeypatch):
    monkeypatch.setattr(nq, "_FUSED_STATE", {"fn": None, "failed": None})
    monkeypatch.setenv(nq.NATIVE_INT8_FUSED_ENV, "0")
    assert nq.rocm_rdna_w8a8_ready() is False


def test_family_deny_list_still_applies(rocm, monkeypatch):
    monkeypatch.setitem(tq._FAMILY_SCHEME_DENY, "toy-family", frozenset({tq.TQ_INT8}))
    assert tq.native_quant_scheme(_target(), "int8", family = "toy-family") is None
    assert tq.native_quant_scheme(_target(), "fp8", family = "toy-family") == "fp8"
    # The shipped deny list only fences nvfp4 / mxfp8 off qwen-image.
    assert tq.native_quant_scheme(_target(), "int8", family = "qwen-image") == "int8"
    assert tq.native_quant_scheme(_target(), "fp8", family = "qwen-image-2.1") == "fp8"


def test_the_shared_selector_is_untouched_on_rocm(rocm):
    # Hosted prequant planners read this selector; AMD must never get a torchao checkpoint.
    for scheme in ("int8", "fp8", "auto"):
        assert tq.select_transformer_quant_scheme(_target(), scheme, unproven_ok = True) is None
    assert not tq.dense_transformer_supported(_target())


@pytest.mark.parametrize("scheme,bound", [("int8", 0.01), ("fp8", 0.04)])
def test_native_layer_reconstructs_the_weight(scheme, bound):
    torch.manual_seed(0)
    lin = torch.nn.Linear(256, 512).to(torch.bfloat16)
    err = nq.native_weight_error(lin, scheme)
    assert err is not None and err < bound
    layer = nq.native_linear_class()(lin, scheme)
    assert layer.weight_q.dtype == (torch.int8 if scheme == "int8" else torch.uint8)
    assert layer.weight_scale.dtype == torch.int32 and layer.weight_scale.shape == (512,)
    assert layer.weight_q.element_size() == 1
    assert layer.bias is lin.bias
    x = torch.randn(4, 256, dtype = torch.bfloat16)
    ref = lin(x).float()
    got = layer(x).float()
    assert layer(x).dtype == torch.bfloat16
    assert ((got - ref).norm() / ref.norm()).item() < bound * 2


def test_native_layer_rejects_an_unknown_scheme():
    with pytest.raises(ValueError):
        nq.native_linear_class()(torch.nn.Linear(8, 8), "nvfp4")


def test_zero_rows_do_not_divide_by_zero():
    lin = torch.nn.Linear(16, 4, bias = False).to(torch.bfloat16)
    with torch.no_grad():
        lin.weight.zero_()
    for scheme in ("int8", "fp8"):
        layer = nq.native_linear_class()(lin, scheme)
        assert torch.isfinite(layer.dequantized_weight(torch.float32)).all()
        assert layer(torch.ones(2, 16, dtype = torch.bfloat16)).abs().max().item() == 0


def test_native_buffers_move_with_module_to_and_state_dict():
    lin = torch.nn.Linear(64, 64).to(torch.bfloat16)
    layer = nq.native_linear_class()(lin, "int8")
    keys = set(layer.state_dict())
    assert {"weight_q", "weight_scale", "bias"} <= keys and "weight" not in keys
    layer.to("meta")
    assert layer.weight_q.device.type == "meta" and layer.weight_q.dtype == torch.int8
    assert layer.weight_scale.dtype == torch.int32


@pytest.mark.parametrize("scheme", ["int8", "fp8"])
def test_a_module_wide_dtype_cast_leaves_the_stored_weights_alone(scheme):
    """A module ``.to(dtype)`` must not cast the integer-view payload or scales."""
    torch.manual_seed(0)
    lin = torch.nn.Linear(128, 64).to(torch.bfloat16)
    layer = nq.native_linear_class()(lin, scheme)
    x = torch.randn(3, 128, dtype = torch.bfloat16)
    before = layer(x).clone()
    q_before = layer.weight_q.clone()
    layer.to(torch.float16)
    assert layer.weight_q.dtype == q_before.dtype and torch.equal(layer.weight_q, q_before)
    assert layer.weight_scale.dtype == torch.int32
    assert torch.allclose(layer(x.to(torch.float16)).float(), before.float(), rtol = 1e-2, atol = 1e-2)


def _int_mm_on_cpu():
    try:
        torch._int_mm(torch.ones(32, 8, dtype = torch.int8), torch.ones(8, 8, dtype = torch.int8))
        return True
    except (RuntimeError, AttributeError, NotImplementedError):
        return False


def test_int8_activation_path_is_off_by_default(monkeypatch):
    monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV, raising = False)
    assert not nq.int8_act_requested()
    monkeypatch.setenv(nq.NATIVE_INT8_ACT_ENV, "0")
    assert not nq.int8_act_requested()
    monkeypatch.setenv(nq.NATIVE_INT8_ACT_ENV, "1")
    assert nq.int8_act_requested()


def test_int8_activation_flag_is_ignored_for_fp8():
    lin = torch.nn.Linear(64, 64).to(torch.bfloat16)
    assert nq.native_linear_class()(lin, "int8", act_int8 = True).act_int8
    assert not nq.native_linear_class()(lin, "fp8", act_int8 = True).act_int8
    assert not nq.native_linear_class()(lin, "int8").act_int8


def test_int_mm_shape_gate():
    cls = nq.native_linear_class()
    layer = cls(torch.nn.Linear(64, 64).to(torch.bfloat16), "int8", act_int8 = True)
    assert not layer._int_mm_ok(16) and layer._int_mm_ok(17)
    odd = cls(torch.nn.Linear(64, 12).to(torch.bfloat16), "int8", act_int8 = True)
    assert not odd._int_mm_ok(4096)


def test_cpu_inputs_keep_the_weight_only_path(monkeypatch):
    torch.manual_seed(0)
    lin = torch.nn.Linear(64, 64).to(torch.bfloat16)
    layer = nq.native_linear_class()(lin, "int8", act_int8 = True)
    monkeypatch.setattr(
        layer, "_forward_int_mm", lambda x: pytest.fail("int_mm used on a CPU input")
    )
    x = torch.randn(32, 64, dtype = torch.bfloat16)
    assert torch.equal(
        layer(x), torch.nn.functional.linear(x, layer.dequantized_weight(x.dtype), lin.bias)
    )


@pytest.mark.skipif(not _int_mm_on_cpu(), reason = "torch._int_mm has no CPU kernel in this build")
def test_int_mm_matches_the_dense_layer():
    torch.manual_seed(0)
    lin = torch.nn.Linear(256, 128).to(torch.bfloat16)
    layer = nq.native_linear_class()(lin, "int8", act_int8 = True)
    x = torch.randn(2, 24, 256, dtype = torch.bfloat16)
    ref = lin(x).float()
    got = layer._forward_int_mm(x)
    assert got.shape == ref.shape and got.dtype == torch.bfloat16
    assert ((got.float() - ref).norm() / ref.norm()).item() < 0.03


@pytest.mark.skipif(not _int_mm_on_cpu(), reason = "torch._int_mm has no CPU kernel in this build")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("bias", [True, False])
@torch.no_grad()
def test_int_mm_chunks_write_one_output_without_a_cat(monkeypatch, dtype, bias):
    torch.manual_seed(0)
    lin = torch.nn.Linear(64, 48, bias = bias).to(dtype)
    layer = nq.native_linear_class()(lin, "int8", act_int8 = True)
    x = torch.randn(3, 101, 64, dtype = dtype)  # 303 rows: uneven chunks
    whole = layer._forward_int_mm(x)
    seen = []
    rows = layer._int_mm_rows
    monkeypatch.setattr(
        layer, "_int_mm_rows", lambda part: seen.append(part.shape[0]) or rows(part)
    )
    monkeypatch.setattr(nq, "_INT_MM_CHUNK_ELEMS", 64 * 40)
    cat = torch.cat
    cats = []
    monkeypatch.setattr(torch, "cat", lambda *a, **k: cats.append(1) or cat(*a, **k))
    got = layer._forward_int_mm(x)
    assert len(seen) > 1 and sum(seen) == 303 and min(seen) >= 17
    assert not cats
    assert got.dtype == dtype and got.shape == (3, 101, 48) and got.is_contiguous()
    assert torch.equal(got, whole)
    monkeypatch.setenv(nq.NATIVE_INT8_OUT_BUFFER_ENV, "0")  # kill switch
    assert torch.equal(layer._forward_int_mm(x), whole) and cats


@pytest.mark.skipif(not _int_mm_on_cpu(), reason = "torch._int_mm has no CPU kernel in this build")
def test_int_mm_keeps_the_cat_under_autograd(monkeypatch):
    # slice writes would add one full-size CopySlices per chunk to the bias backward
    torch.manual_seed(0)
    layer = nq.native_linear_class()(
        torch.nn.Linear(64, 48).to(torch.bfloat16), "int8", act_int8 = True
    )
    x = torch.randn(303, 64, dtype = torch.bfloat16)
    whole = layer._forward_int_mm(x)
    monkeypatch.setattr(nq, "_INT_MM_CHUNK_ELEMS", 64 * 40)
    monkeypatch.setenv(nq.NATIVE_INT8_OUT_BUFFER_ENV, "0")
    layer._forward_int_mm(x).float().sum().backward()
    ref = layer.bias.grad.clone()
    layer.bias.grad = None
    monkeypatch.delenv(nq.NATIVE_INT8_OUT_BUFFER_ENV)
    cat = torch.cat
    cats = []
    monkeypatch.setattr(torch, "cat", lambda *a, **k: cats.append(1) or cat(*a, **k))
    got = layer._forward_int_mm(x)
    assert cats and torch.equal(got, whole)
    got.float().sum().backward()
    assert torch.equal(layer.bias.grad, ref)


@pytest.mark.skipif(not _int_mm_on_cpu(), reason = "torch._int_mm has no CPU kernel in this build")
def test_int_mm_keeps_the_cat_where_one_chunk_outweighs_the_output(monkeypatch):
    # wide input, narrow output: one chunk's temporaries outweigh the whole output
    torch.manual_seed(0)
    layer = nq.native_linear_class()(
        torch.nn.Linear(512, 16).to(torch.bfloat16), "int8", act_int8 = True
    )
    x = torch.randn(80, 512, dtype = torch.bfloat16)
    whole = layer._forward_int_mm(x)
    monkeypatch.setattr(nq, "_INT_MM_CHUNK_ELEMS", 512 * 40)
    cat = torch.cat
    cats = []
    monkeypatch.setattr(torch, "cat", lambda *a, **k: cats.append(1) or cat(*a, **k))
    assert torch.equal(layer._forward_int_mm(x), whole) and cats


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA torch._int_mm")
@pytest.mark.parametrize("compiled", [False, True])
def test_int_mm_takes_a_transposed_activation_without_rotation(compiled):
    # cuBLASLt runs int8 GEMMs only on a row-major activation. A patch-embed style [B, C, S] -> [B, S, C] view is
    # column-major, and Inductor keeps that layout for the int8 codes even through an explicit .contiguous().
    torch.manual_seed(0)
    lin = torch.nn.Linear(256, 128).to("cuda", torch.bfloat16)
    layer = nq.native_linear_class()(lin, "int8", act_int8 = True)

    def run(x):
        return layer(x.flatten(2).transpose(1, 2).contiguous())

    x = torch.randn(1, 256, 5, 7, 31, device = "cuda", dtype = torch.bfloat16)  # 1085 tokens, odd
    ref = lin(x.flatten(2).transpose(1, 2)).float()
    if compiled:
        torch._dynamo.reset()
        run = torch.compile(run)
    got = run(x) if compiled else layer(x.flatten(2).transpose(1, 2))
    assert got.shape == ref.shape and got.dtype == torch.bfloat16
    assert ((got.float() - ref).norm() / ref.norm()).item() < 0.03


def test_rotation_only_applies_to_w8a8_and_divisible_inputs():
    cls = nq.native_linear_class()
    lin = torch.nn.Linear(512, 64).to(torch.bfloat16)
    assert cls(lin, "int8", act_int8 = True, rot_group = 256).rot_group == 256
    assert cls(lin, "int8", rot_group = 256).rot_group == 0
    assert cls(lin, "fp8", act_int8 = True, rot_group = 256).rot_group == 0
    odd = torch.nn.Linear(320, 64).to(torch.bfloat16)
    assert cls(odd, "int8", act_int8 = True, rot_group = 256).rot_group == 0


def test_rotated_layer_keeps_the_model_basis():
    torch.manual_seed(0)
    lin = torch.nn.Linear(512, 128).to(torch.bfloat16)
    layer = nq.native_linear_class()(lin, "int8", act_int8 = True, rot_group = 256)
    assert "rot_h" not in layer.state_dict()
    w = lin.weight.float()
    assert ((layer.weight.float() - w).norm() / w.norm()).item() < 0.01
    x = torch.randn(4, 512, dtype = torch.bfloat16)
    ref = lin(x).float()
    got = layer(x).float()
    assert ((got - ref).norm() / ref.norm()).item() < 0.02


@pytest.mark.skipif(not _int_mm_on_cpu(), reason = "torch._int_mm has no CPU kernel in this build")
def test_rotation_cuts_the_int8_activation_error_on_outlier_channels():
    torch.manual_seed(0)
    lin = torch.nn.Linear(512, 256).to(torch.bfloat16)
    cls = nq.native_linear_class()
    plain = cls(lin, "int8", act_int8 = True)
    rot = cls(lin, "int8", act_int8 = True, rot_group = 256)
    x = torch.randn(64, 512, dtype = torch.bfloat16)
    x[:, :5] *= 30.0
    ref = lin(x).float()
    err = lambda y: ((y.float() - ref).norm() / ref.norm()).item()  # noqa: E731
    assert err(rot._forward_int_mm(rot._rotate(x))) < 0.5 * err(plain._forward_int_mm(x))


def test_rotation_env_switch(monkeypatch):
    monkeypatch.delenv(nq.NATIVE_INT8_ROT_ENV, raising = False)
    assert nq.int8_rotation_group() == 256
    monkeypatch.setenv(nq.NATIVE_INT8_ROT_ENV, "0")
    assert nq.int8_rotation_group() == 0


def test_apply_native_weight_quant_takes_act_from_the_caller_not_the_env(monkeypatch):
    for env, act, scheme, expect in (
        ("", True, "int8", True),
        ("1", False, "int8", False),
        ("0", True, "int8", True),
        ("1", True, "fp8", False),
    ):
        monkeypatch.setenv(nq.NATIVE_INT8_ACT_ENV, env)
        model = _toy()
        n = nq.apply_native_weight_quant(
            model, scheme, filter_fn = lambda m, name: isinstance(m, torch.nn.Linear), act_int8 = act
        )
        assert n > 0
        flags = {m.act_int8 for m in model.modules() if hasattr(m, "act_int8")}
        assert flags == {expect}


def test_int8_act_kill_switch_reads_only_zero(monkeypatch):
    for value, disabled in (("", False), ("1", False), ("0", True), (" 0 ", True), ("off", False)):
        monkeypatch.setenv(nq.NATIVE_INT8_ACT_ENV, value)
        assert nq.int8_act_disabled() is disabled


def _block_torchao(monkeypatch):
    # peft caches is_torchao_available() per process: a True from an earlier test on this worker would send its torchao
    # LoRA dispatcher into the blocked import. Answer as peft does with torchao absent (monkeypatch restores it).
    try:
        import importlib
        importlib.import_module("peft.tuners.lora.torchao")
    except Exception:  # noqa: BLE001 - no peft: nothing caches the answer
        pass
    for name in ("peft.import_utils", "peft.tuners.lora.torchao"):
        module = sys.modules.get(name)
        if module is not None and hasattr(module, "is_torchao_available"):
            monkeypatch.setattr(module, "is_torchao_available", lambda: False)
    # A None sys.modules entry makes any torchao import raise, proving the branch never reaches it.
    monkeypatch.setitem(sys.modules, "torchao", None)
    monkeypatch.setitem(sys.modules, "torchao.quantization", None)
    # peft caches is_torchao_available() per process: an earlier True in this worker would send its
    # LoRA dispatcher into the blocked import, so peft must see torchao as absent too.
    for name in ("peft.import_utils", "peft.tuners.lora.torchao"):
        module = sys.modules.get(name)
        if module is not None and hasattr(module, "is_torchao_available"):
            monkeypatch.setattr(module, "is_torchao_available", lambda: False)


@pytest.mark.parametrize("scheme", ["int8", "fp8"])
def test_quantize_transformer_goes_native_on_rocm(rocm, monkeypatch, scheme):
    _block_torchao(monkeypatch)
    model = _toy()
    x = torch.randn(3, 128, dtype = torch.bfloat16)
    with torch.no_grad():
        ref = model(x).float()
    pipe = types.SimpleNamespace(transformer = model)
    logs = []
    logger = types.SimpleNamespace(
        info = lambda *a: logs.append(a), warning = lambda *a: pytest.fail(f"warned: {a}")
    )
    got = tq.quantize_transformer(pipe, _target(), mode = scheme, min_features = 64, logger = logger)
    assert got == scheme
    assert model._unsloth_runtime_quant == scheme
    swapped = {n for n, m in model.named_modules() if nq.is_native_linear(m)}
    assert swapped == {f"blocks.{i}.{n}" for i in range(2) for n in ("to_q", "ff", "out")}
    assert isinstance(model.blocks[0].small, torch.nn.Linear)
    assert tq.transformer_is_quantised(model) and nq.is_native_quantised(model)
    assert tq.dense_quant_blocker(pipe) is not None
    assert any("torchao-free" in str(a[0]) for a in logs)
    with torch.no_grad():
        out = model(x).float()
    assert ((out - ref).norm() / ref.norm()).item() < 0.05


def test_quantize_transformer_leaves_non_bf16_linears_dense(rocm, monkeypatch):
    _block_torchao(monkeypatch)
    model = _toy()
    model.blocks[1].ff.float()  # a deliberately fp32 layer, as Wan and Hunyuan keep
    tq.quantize_transformer(
        types.SimpleNamespace(transformer = model), _target(), mode = "int8", min_features = 64
    )
    assert isinstance(model.blocks[1].ff, torch.nn.Linear)
    assert nq.is_native_linear(model.blocks[0].ff)


def test_quantize_transformer_skips_lora_side_paths(rocm, monkeypatch):
    _block_torchao(monkeypatch)
    model = _toy()
    model.blocks[0].lora_A = torch.nn.Linear(128, 128).to(torch.bfloat16)
    tq.quantize_transformer(
        types.SimpleNamespace(transformer = model), _target(), mode = "fp8", min_features = 64
    )
    assert isinstance(model.blocks[0].lora_A, torch.nn.Linear)


def test_quantize_transformer_auto_on_rocm_stays_dense(rocm, monkeypatch):
    _block_torchao(monkeypatch)
    model = _toy()
    got = tq.quantize_transformer(
        types.SimpleNamespace(transformer = model), _target(), mode = "auto", min_features = 64
    )
    assert got is None and not tq.transformer_is_quantised(model)


def test_quantize_transformer_failure_is_reported_as_dirty(rocm, monkeypatch):
    model = _toy()
    real = nq.native_linear_class()
    calls = []

    def _boom(linear, scheme, **kw):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("out of memory")
        return real(linear, scheme, **kw)

    monkeypatch.setattr(nq, "native_linear_class", lambda: _boom)
    warned = []
    logger = types.SimpleNamespace(info = lambda *a: None, warning = lambda *a: warned.append(a))
    got = tq.quantize_transformer(
        types.SimpleNamespace(transformer = model),
        _target(),
        mode = "int8",
        min_features = 64,
        logger = logger,
    )
    assert got is None and warned
    assert tq.transformer_is_quantised(model)
    assert not getattr(model, "_unsloth_runtime_quant", None)


def test_the_pass_does_not_hold_every_dense_layer_alive(rocm, monkeypatch):
    import weakref

    model = _toy()
    dense_ff = weakref.ref(model.blocks[0].ff)
    tq.quantize_transformer(
        types.SimpleNamespace(transformer = model), _target(), mode = "int8", min_features = 64
    )
    assert dense_ff() is None


def test_quantize_transformer_on_nvidia_never_reaches_the_native_branch(nvidia, monkeypatch):
    monkeypatch.setattr(
        tq, "_quantize_native", lambda *a, **k: pytest.fail("native branch on an NVIDIA host")
    )
    seen = []
    monkeypatch.setattr(
        tq, "select_transformer_quant_scheme", lambda *a, **k: seen.append(a) or None
    )
    model = _toy()
    for scheme in ("int8", "fp8", "auto"):
        assert (
            tq.quantize_transformer(
                types.SimpleNamespace(transformer = model), _target(), mode = scheme
            )
            is None
        )
    assert len(seen) == 3


def _logger(logs):
    return types.SimpleNamespace(
        info = lambda *a: logs.append(a[0] % a[1:]), warning = lambda *a: pytest.fail(f"warned: {a}")
    )


def test_quantize_transformer_on_nvidia_under_offload_runs_w8a8_convrot(nvidia, monkeypatch):
    _block_torchao(monkeypatch)
    monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV, raising = False)
    monkeypatch.delenv(nq.NATIVE_INT8_ROT_ENV, raising = False)
    monkeypatch.setattr(
        tq, "select_transformer_quant_scheme", lambda *a, **k: pytest.fail("torchao selector asked")
    )
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(512, 512), torch.nn.GELU(), torch.nn.Linear(512, 512)
    )
    model = model.to(torch.bfloat16)
    x = torch.randn(4, 512, dtype = torch.bfloat16)
    with torch.no_grad():
        ref = model(x).float()
    logs = []
    got = tq.quantize_transformer(
        types.SimpleNamespace(transformer = model),
        _target(),
        mode = "int8",
        min_features = 64,
        logger = _logger(logs),
        offload = True,
    )
    assert got == "int8"
    layers = [m for m in model.modules() if nq.is_native_linear(m)]
    assert len(layers) == 2
    assert all(m.act_int8 and m.rot_group == 256 for m in layers)
    assert any("W8A8 torch._int_mm ConvRot g256" in line for line in logs)
    assert nq.native_quant_signature(model) == "int8-w8a8-rot256"
    assert nq.native_quant_reason(model, "int8").startswith("W8A8")
    with torch.no_grad():
        out = model(x).float()
    assert ((out - ref).norm() / ref.norm()).item() < 0.05


def test_quantize_transformer_honours_the_kill_switches_on_nvidia(nvidia, monkeypatch):
    _block_torchao(monkeypatch)
    monkeypatch.setenv(nq.NATIVE_INT8_ACT_ENV, "0")
    model = _toy()
    assert (
        tq.quantize_transformer(
            types.SimpleNamespace(transformer = model),
            _target(),
            mode = "int8",
            min_features = 64,
            offload = True,
        )
        == "int8"
    )
    assert {m.act_int8 for m in model.modules() if nq.is_native_linear(m)} == {False}
    assert nq.native_quant_signature(model) == "int8-wo"
    assert nq.native_quant_reason(model, "int8").startswith("weight-only")

    monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV)
    monkeypatch.setenv(nq.NATIVE_INT8_ROT_ENV, "0")
    model = _toy()
    tq.quantize_transformer(
        types.SimpleNamespace(transformer = model),
        _target(),
        mode = "int8",
        min_features = 64,
        offload = True,
    )
    layers = [m for m in model.modules() if nq.is_native_linear(m)]
    assert layers and all(m.act_int8 and m.rot_group == 0 for m in layers)
    assert nq.native_quant_signature(model) == "int8-w8a8"


def test_an_explicit_act_argument_overrides_the_host_default(nvidia, monkeypatch):
    _block_torchao(monkeypatch)
    monkeypatch.delenv(nq.NATIVE_INT8_ACT_ENV, raising = False)
    model = _toy()
    tq.quantize_transformer(
        types.SimpleNamespace(transformer = model),
        _target(),
        mode = "int8",
        min_features = 64,
        offload = True,
        act_int8 = False,
    )
    assert {m.act_int8 for m in model.modules() if nq.is_native_linear(m)} == {False}


@pytest.mark.parametrize("scheme", ["fp8", "auto", "nvfp4"])
def test_other_schemes_under_offload_on_nvidia_stay_on_torchao(nvidia, monkeypatch, scheme):
    monkeypatch.setattr(
        tq, "_quantize_native", lambda *a, **k: pytest.fail("native branch for a non-int8 scheme")
    )
    seen = []
    monkeypatch.setattr(
        tq, "select_transformer_quant_scheme", lambda *a, **k: seen.append(a) or None
    )
    assert (
        tq.quantize_transformer(
            types.SimpleNamespace(transformer = _toy()), _target(), mode = scheme, offload = True
        )
        is None
    )
    assert len(seen) == 1


def test_amd_quantize_keeps_its_opt_in_w8a8(rocm, monkeypatch):
    _block_torchao(monkeypatch)
    for env, expect in (("", False), ("1", True)):
        monkeypatch.setenv(nq.NATIVE_INT8_ACT_ENV, env)
        model = _toy()
        tq.quantize_transformer(
            types.SimpleNamespace(transformer = model), _target(), mode = "int8", min_features = 64
        )
        assert {m.act_int8 for m in model.modules() if nq.is_native_linear(m)} == {expect}


def test_compile_cache_keys_native_apart_from_torchao():
    from core.inference.diffusion_compile_cache import model_fingerprint

    dense = _toy()
    native = _toy()
    nq.apply_native_weight_quant(
        native, "int8", filter_fn = lambda m, name: isinstance(m, torch.nn.Linear), act_int8 = True
    )

    def fp(module, quant):
        return model_fingerprint(
            family = "toy",
            transformer = module,
            dtype = torch.bfloat16,
            quant = quant,
            attention_backend = None,
            compile_kwargs = {},
        )["quant"]

    assert fp(dense, "int8") == "int8"
    assert fp(dense, None) == "none"
    assert fp(native, "int8").startswith("int8-w8a8")


@pytest.mark.parametrize("scheme", ["int8", "fp8"])
def test_reading_weight_gives_the_dense_weight_without_storing_it(scheme):
    """PEFT DoRA reads ``base_layer.weight``: dense, rebuilt per read, not in the state dict."""
    torch.manual_seed(0)
    lin = torch.nn.Linear(128, 64).to(torch.bfloat16)
    layer = nq.native_linear_class()(lin, scheme)
    weight = layer.weight
    assert weight.dtype == torch.bfloat16 and weight.shape == (64, 128)
    assert torch.equal(weight, layer.dequantized_weight(torch.bfloat16))
    assert "weight" not in set(layer.state_dict())
    assert all(p is not weight for p in layer.parameters())


def test_a_dora_adapter_runs_on_a_native_base_layer(rocm, monkeypatch):
    peft = pytest.importorskip("peft")
    _block_torchao(monkeypatch)
    torch.manual_seed(0)
    model = _toy()
    cfg = peft.LoraConfig(r = 4, target_modules = ["to_q"], use_dora = True, init_lora_weights = False)
    wrapped = peft.inject_adapter_in_model(cfg, model)
    x = torch.randn(2, 128, dtype = torch.bfloat16)
    with torch.no_grad():
        ref = wrapped(x).float()
    tq.quantize_transformer(
        types.SimpleNamespace(transformer = wrapped), _target(), mode = "int8", min_features = 64
    )
    assert nq.is_native_linear(wrapped.blocks[0].to_q.base_layer)
    with torch.no_grad():
        out = wrapped(x).float()
    assert torch.isfinite(out).all()
    assert float((out - ref).norm() / ref.norm()) < 0.05


def test_peft_wrapped_base_layer_runs_native(rocm, monkeypatch):
    peft = pytest.importorskip("peft")
    _block_torchao(monkeypatch)
    model = _toy()
    cfg = peft.LoraConfig(r = 4, target_modules = ["to_q"], lora_alpha = 4)
    wrapped = peft.inject_adapter_in_model(cfg, model)
    x = torch.randn(2, 128, dtype = torch.bfloat16)
    tq.quantize_transformer(
        types.SimpleNamespace(transformer = wrapped), _target(), mode = "int8", min_features = 64
    )
    to_q = wrapped.blocks[0].to_q
    assert nq.is_native_linear(to_q.base_layer)
    assert isinstance(to_q.lora_A["default"], torch.nn.Linear)
    with torch.no_grad():
        assert torch.isfinite(wrapped(x)).all()


def _image_family(name):
    from core.inference.diffusion_families import _FAMILIES
    return next(f for f in _FAMILIES if f.name == name)


def _video_family(name):
    from core.inference.video_families import _FAMILIES
    return next(f for f in _FAMILIES if f.name == name)


def _image_gate(
    monkeypatch,
    fam,
    pinned,
    *,
    model_kind = "pipeline",
    memory_mode = None,
    cpu_offload = False,
):
    import core.inference.diffusion as d
    monkeypatch.setattr(d, "effective_te_quant", lambda *a, **k: None)
    d.DiffusionBackend._assert_precision_for_target(
        None,
        fam,
        _target(),
        model_kind = model_kind,
        pinned = pinned,
        te_mode = None,
        memory_mode = memory_mode,
        cpu_offload = cpu_offload,
    )


def _video_gate(
    monkeypatch,
    fam,
    pinned,
    *,
    model_kind = "pipeline",
    memory_mode = None,
):
    import core.inference.video as v
    monkeypatch.setattr(v, "effective_te_quant", lambda *a, **k: None)
    v._assert_video_precision_for_target(
        fam, _target(), model_kind = model_kind, transformer_quant = pinned, memory_mode = memory_mode
    )


@pytest.mark.parametrize("pinned", ["int8", "fp8"])
@pytest.mark.parametrize("memory_mode", [None, "balanced", "low_vram"])
def test_image_gate_admits_native_int8_fp8_on_rocm(rocm, monkeypatch, pinned, memory_mode):
    _image_gate(monkeypatch, _image_family("qwen-image-2.1"), pinned, memory_mode = memory_mode)


@pytest.mark.parametrize("pinned", ["nvfp4", "mxfp8"])
def test_image_gate_still_refuses_torchao_only_schemes_on_rocm(rocm, monkeypatch, pinned):
    with pytest.raises(RuntimeError, match = "transformer_quant"):
        _image_gate(monkeypatch, _image_family("qwen-image-2.1"), pinned)


@pytest.mark.parametrize("kind", ["gguf", "single_file"])
def test_image_gate_still_refuses_native_on_non_pipeline_loads(rocm, monkeypatch, kind):
    with pytest.raises(RuntimeError, match = "transformer_quant"):
        _image_gate(monkeypatch, _image_family("qwen-image-2.1"), "int8", model_kind = kind)


def test_image_gate_refuses_a_unet_family_on_rocm(rocm, monkeypatch):
    with pytest.raises(RuntimeError, match = "transformer_quant"):
        _image_gate(monkeypatch, _image_family("sdxl"), "int8")


def test_image_gate_refuses_a_denied_family_on_rocm(rocm, monkeypatch):
    monkeypatch.setitem(tq._FAMILY_SCHEME_DENY, "qwen-image-2.1", frozenset({tq.TQ_INT8}))
    with pytest.raises(RuntimeError, match = "transformer_quant"):
        _image_gate(monkeypatch, _image_family("qwen-image-2.1"), "int8")
    _image_gate(monkeypatch, _image_family("qwen-image-2.1"), "fp8")


def test_image_gate_on_nvidia_never_consults_the_native_scheme(nvidia, monkeypatch):
    import core.inference.diffusion as d

    monkeypatch.setattr(d, "native_quant_scheme", lambda *a, **k: pytest.fail("native on NVIDIA"))
    monkeypatch.setattr(d, "dense_transformer_supported", lambda target: False)
    with pytest.raises(RuntimeError, match = "transformer_quant"):
        _image_gate(monkeypatch, _image_family("qwen-image-2.1"), "int8")


@pytest.mark.parametrize("pinned", ["int8", "fp8"])
@pytest.mark.parametrize("memory_mode", [None, "balanced"])
def test_video_gate_admits_native_int8_fp8_on_rocm(rocm, monkeypatch, pinned, memory_mode):
    _video_gate(monkeypatch, _video_family("wan2.2-ti2v-5b"), pinned, memory_mode = memory_mode)


def test_video_gate_keeps_the_modular_workflow_off_the_native_path(rocm, monkeypatch):
    with pytest.raises(RuntimeError, match = "transformer_quant"):
        _video_gate(monkeypatch, _video_family("minimax-h3"), "int8")


@pytest.mark.parametrize("pinned", ["nvfp4", "mxfp8"])
def test_video_gate_still_refuses_torchao_only_schemes_on_rocm(rocm, monkeypatch, pinned):
    with pytest.raises(RuntimeError, match = "transformer_quant"):
        _video_gate(monkeypatch, _video_family("wan2.2-ti2v-5b"), pinned)


def test_video_gate_refuses_native_on_gguf_loads(rocm, monkeypatch):
    with pytest.raises(RuntimeError, match = "transformer_quant"):
        _video_gate(monkeypatch, _video_family("wan2.2-ti2v-5b"), "int8", model_kind = "gguf")


def _torchao_gate_answers(
    monkeypatch,
    module,
    *,
    supported = True,
):
    monkeypatch.setattr(module, "dense_transformer_supported", lambda target: supported)
    monkeypatch.setattr(module, "select_transformer_quant_scheme", lambda target, mode, **k: mode)
    if hasattr(module, "_pipeline_quant_uncompilable_reason"):
        monkeypatch.setattr(module, "_pipeline_quant_uncompilable_reason", lambda *a, **k: None)


@pytest.mark.parametrize(
    "memory",
    [{"memory_mode": "balanced"}, {"memory_mode": "low_vram"}, {"cpu_offload": True}],
)
def test_image_gate_admits_int8_under_offload_on_nvidia(nvidia, monkeypatch, memory):
    import core.inference.diffusion as d
    _torchao_gate_answers(monkeypatch, d)
    _image_gate(monkeypatch, _image_family("qwen-image-2.1"), "int8", **memory)


@pytest.mark.parametrize("pinned", ["fp8", "nvfp4", "mxfp8"])
def test_image_gate_still_refuses_other_schemes_under_balanced_on_nvidia(
    nvidia, monkeypatch, pinned
):
    import core.inference.diffusion as d
    _torchao_gate_answers(monkeypatch, d)
    with pytest.raises(RuntimeError, match = "hooks torchao weights do not survive"):
        _image_gate(monkeypatch, _image_family("qwen-image-2.1"), pinned, memory_mode = "balanced")


@pytest.mark.parametrize("pinned", ["fp8", "nvfp4", "mxfp8"])
@pytest.mark.parametrize("memory", [{"memory_mode": "low_vram"}, {"cpu_offload": True}])
def test_image_gate_admits_other_schemes_under_whole_module_offload_on_nvidia(
    nvidia, monkeypatch, pinned, memory
):
    import core.inference.diffusion as d
    _torchao_gate_answers(monkeypatch, d)
    _image_gate(monkeypatch, _image_family("qwen-image-2.1"), pinned, **memory)


@pytest.mark.parametrize("kind", ["gguf", "single_file"])
def test_image_gate_keeps_non_pipeline_int8_under_offload_refused_on_nvidia(
    nvidia, monkeypatch, kind
):
    import core.inference.diffusion as d
    _torchao_gate_answers(monkeypatch, d)
    with pytest.raises(RuntimeError, match = "transformer_quant"):
        _image_gate(
            monkeypatch,
            _image_family("qwen-image-2.1"),
            "int8",
            model_kind = kind,
            memory_mode = "balanced",
        )


def test_image_gate_refuses_a_denied_family_under_offload_on_nvidia(nvidia, monkeypatch):
    import core.inference.diffusion as d

    _torchao_gate_answers(monkeypatch, d)
    monkeypatch.setitem(tq._FAMILY_SCHEME_DENY, "qwen-image-2.1", frozenset({tq.TQ_INT8}))
    with pytest.raises(RuntimeError, match = "ruled out"):
        _image_gate(monkeypatch, _image_family("qwen-image-2.1"), "int8", memory_mode = "balanced")


@pytest.mark.parametrize("memory_mode", [None, "fast", "auto"])
def test_image_gate_on_nvidia_without_a_named_offload_never_asks_native(
    nvidia, monkeypatch, memory_mode
):
    import core.inference.diffusion as d

    _torchao_gate_answers(monkeypatch, d)
    monkeypatch.setattr(
        d, "native_quant_scheme", lambda *a, **k: pytest.fail("native on a resident request")
    )
    for pinned in ("int8", "fp8"):
        _image_gate(monkeypatch, _image_family("qwen-image-2.1"), pinned, memory_mode = memory_mode)


def test_image_gate_offload_route_needs_no_compile(nvidia, monkeypatch):
    import core.inference.diffusion as d

    _torchao_gate_answers(monkeypatch, d)
    monkeypatch.setattr(
        d, "_pipeline_quant_uncompilable_reason", lambda *a, **k: "no compile (stub)"
    )
    _image_gate(monkeypatch, _image_family("qwen-image-2.1"), "int8", memory_mode = "low_vram")
    with pytest.raises(RuntimeError, match = "no compile"):
        _image_gate(monkeypatch, _image_family("qwen-image-2.1"), "int8", memory_mode = "fast")


@pytest.mark.parametrize("memory_mode", ["balanced", "low_vram"])
def test_video_gate_admits_int8_under_offload_on_nvidia(nvidia, monkeypatch, memory_mode):
    import core.inference.video as v
    _torchao_gate_answers(monkeypatch, v)
    _video_gate(monkeypatch, _video_family("wan2.2-ti2v-5b"), "int8", memory_mode = memory_mode)


@pytest.mark.parametrize("pinned", ["fp8", "nvfp4", "mxfp8"])
def test_video_gate_still_refuses_other_schemes_under_offload_on_nvidia(
    nvidia, monkeypatch, pinned
):
    import core.inference.video as v
    _torchao_gate_answers(monkeypatch, v)
    with pytest.raises(RuntimeError, match = "cannot be moved by the offload hooks"):
        _video_gate(monkeypatch, _video_family("wan2.2-ti2v-5b"), pinned, memory_mode = "balanced")


def test_video_gate_refuses_a_denied_family_under_offload_on_nvidia(nvidia, monkeypatch):
    import core.inference.video as v

    _torchao_gate_answers(monkeypatch, v)
    monkeypatch.setitem(tq._FAMILY_SCHEME_DENY, "wan2.2-ti2v-5b", frozenset({tq.TQ_INT8}))
    with pytest.raises(RuntimeError, match = "ruled out"):
        _video_gate(monkeypatch, _video_family("wan2.2-ti2v-5b"), "int8", memory_mode = "balanced")


def test_video_gate_keeps_gguf_int8_under_offload_refused_on_nvidia(nvidia, monkeypatch):
    import core.inference.video as v
    _torchao_gate_answers(monkeypatch, v)
    with pytest.raises(RuntimeError, match = "transformer_quant"):
        _video_gate(
            monkeypatch,
            _video_family("wan2.2-ti2v-5b"),
            "int8",
            model_kind = "gguf",
            memory_mode = "balanced",
        )


@pytest.mark.parametrize("memory_mode", [None, "fast"])
def test_video_gate_on_nvidia_resident_keeps_the_torchao_answer(nvidia, monkeypatch, memory_mode):
    import core.inference.video as v

    _torchao_gate_answers(monkeypatch, v)
    monkeypatch.setattr(
        v, "native_quant_scheme", lambda *a, **k: pytest.fail("native on a resident request")
    )
    for pinned in ("int8", "fp8"):
        _video_gate(monkeypatch, _video_family("wan2.2-ti2v-5b"), pinned, memory_mode = memory_mode)


def _native_block(features = 64):
    lin = torch.nn.Linear(features, features, dtype = torch.bfloat16)
    return nq.native_linear_class()(lin, "int8", act_int8 = True, rot_group = 0)


def test_stream_group_offload_puts_native_weight_buffers_back_on_the_host():
    go = pytest.importorskip("diffusers.hooks.group_offloading")
    from core.inference.diffusion_memory import install_group_offload_buffer_restore

    install_group_offload_buffer_restore()
    layer = _native_block()
    host = {b: b.data for b in layer.buffers()}
    host.update({p: p.data for p in layer.parameters()})
    group = object.__new__(go.ModuleGroup)
    group.modules, group.parameters, group.buffers = [layer], [], []
    group.stream, group.record_stream = object(), True
    group.cpu_param_dict = dict(host)
    for tensor in list(layer.buffers()) + list(layer.parameters()):
        tensor.data = tensor.data.clone()
    group._offload_to_memory()
    assert all(b.data_ptr() == host[b].data_ptr() for b in layer.buffers())
    assert all(p.data_ptr() == host[p].data_ptr() for p in layer.parameters())


def test_buffer_restore_install_is_idempotent():
    go = pytest.importorskip("diffusers.hooks.group_offloading")
    from core.inference.diffusion_memory import install_group_offload_buffer_restore

    install_group_offload_buffer_restore()
    patched = go.ModuleGroup._offload_to_memory
    assert install_group_offload_buffer_restore() is False
    assert go.ModuleGroup._offload_to_memory is patched
    assert getattr(patched, "__wrapped__", None) is not None


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason = "stream group offload needs a CUDA device"
)
def test_native_int8_under_real_stream_group_offload_leaves_nothing_resident():
    pytest.importorskip("diffusers.hooks.group_offloading")
    from diffusers.hooks import apply_group_offloading

    from core.inference.diffusion_memory import install_group_offload_buffer_restore

    install_group_offload_buffer_restore()

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([_native_block(), _native_block()])

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return x

    model = Model()
    apply_group_offloading(
        model,
        onload_device = torch.device("cuda"),
        offload_device = torch.device("cpu"),
        offload_type = "block_level",
        num_blocks_per_group = 1,
        use_stream = True,
        non_blocking = True,
        record_stream = True,
    )
    with torch.inference_mode():
        out = model(torch.randn(32, 64, device = "cuda", dtype = torch.bfloat16))
    torch.cuda.synchronize()
    assert out.device.type == "cuda"
    assert {b.device.type for b in model.buffers()} == {"cpu"}


def _torchao_int8_blocks(n = 3, features = 256):
    quant = pytest.importorskip("torchao.quantization")

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList(
                [torch.nn.Linear(features, features, dtype = torch.bfloat16) for _ in range(n)]
            )

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return x

    model = Model()
    quant.quantize_(model, quant.Int8WeightOnlyConfig())
    return model.requires_grad_(False)


def test_unpinned_torchao_host_copy_is_a_distinct_wrapper_over_the_same_data():
    go = pytest.importorskip("diffusers.hooks.group_offloading")
    from core.inference.diffusion_memory import install_group_offload_buffer_restore

    install_group_offload_buffer_restore()
    weight = _torchao_int8_blocks(n = 1).blocks[0].weight
    copy = go.ModuleGroup._to_cpu(weight, True)
    assert copy is not weight
    assert type(copy) is type(weight)
    assert copy.qdata.data_ptr() == weight.qdata.data_ptr()
    assert copy.scale.data_ptr() == weight.scale.data_ptr()
    plain = torch.zeros(4)
    assert go.ModuleGroup._to_cpu(plain, True).data_ptr() == plain.data_ptr()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason = "stream group offload needs a CUDA device"
)
def test_unpinned_torchao_stream_group_offload_leaves_nothing_resident():
    pytest.importorskip("diffusers.hooks.group_offloading")
    from diffusers.hooks import apply_group_offloading

    from core.inference.diffusion_memory import install_group_offload_buffer_restore

    install_group_offload_buffer_restore()
    model = _torchao_int8_blocks()
    resident = _torchao_int8_blocks()
    resident.load_state_dict(model.state_dict(), assign = True)
    resident.cuda()
    apply_group_offloading(
        model,
        onload_device = torch.device("cuda"),
        offload_device = torch.device("cpu"),
        offload_type = "block_level",
        num_blocks_per_group = 1,
        use_stream = True,
        low_cpu_mem_usage = True,
        non_blocking = True,
        record_stream = True,
    )
    x = torch.randn(8, 256, device = "cuda", dtype = torch.bfloat16)
    with torch.no_grad():
        expected = resident(x)
        for _ in range(2):  # the second pass reuses the host copies after offloading
            out = model(x)
            torch.cuda.synchronize()
            assert {b.weight.qdata.device.type for b in model.blocks} == {"cpu"}
            assert torch.equal(out, expected)


class _GateSeen(Exception):
    pass


@pytest.mark.parametrize(
    "memory", [{"memory_mode": "balanced"}, {"memory_mode": "low_vram"}, {"cpu_offload": True}]
)
def test_image_begin_load_rechecks_with_the_offload_request(monkeypatch, memory):
    import core.inference.diffusion as d

    seen = {}

    def gate(self, fam, **kwargs):
        seen.update(kwargs)
        raise _GateSeen

    monkeypatch.setattr(d.DiffusionBackend, "validate_load_request", lambda self, *a, **k: None)
    monkeypatch.setattr(d.DiffusionBackend, "assert_precision_available", gate)
    with pytest.raises(_GateSeen):
        d.DiffusionBackend().begin_load(
            "some/repo", transformer_quant = "int8", speed_mode = "eager", **memory
        )
    assert seen.get("memory_mode") == memory.get("memory_mode")
    assert seen.get("cpu_offload", False) == memory.get("cpu_offload", False)


@pytest.mark.parametrize("memory_mode", ["balanced", "low_vram"])
def test_video_begin_load_rechecks_with_the_memory_request(monkeypatch, memory_mode):
    import core.inference.video as v

    seen = {}

    def gate(fam, **kwargs):
        seen.update(kwargs)
        raise _GateSeen

    monkeypatch.setattr(v.VideoBackend, "validate_load_request", lambda self, *a, **k: None)
    monkeypatch.setattr(v, "assert_video_precision_available", gate)
    with pytest.raises(_GateSeen):
        v.VideoBackend().begin_load("some/repo", transformer_quant = "int8", memory_mode = memory_mode)
    assert seen.get("memory_mode") == memory_mode


def test_qkv_fusion_skips_a_native_quantised_denoiser():
    from core.inference import diffusion_speed

    calls = []

    class _Dit(torch.nn.Module):
        def __init__(self, native):
            super().__init__()
            lin = torch.nn.Linear(64, 64).to(torch.bfloat16)
            self.to_q = nq.native_linear_class()(lin, "int8") if native else lin

        def fuse_qkv_projections(self):
            calls.append(self)

    native = types.SimpleNamespace(transformer = _Dit(native = True))
    assert diffusion_speed._fuse_qkv(native, None) is False and not calls
    dense = types.SimpleNamespace(transformer = _Dit(native = False))
    assert diffusion_speed._fuse_qkv(dense, None) is True and len(calls) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "the W8A8 path runs on CUDA inputs only")
def test_eager_w8a8_chunks_long_inputs_without_changing_the_result(monkeypatch):
    torch.manual_seed(0)
    layer = nq.native_linear_class()(
        torch.nn.Linear(64, 32).to(torch.bfloat16), "int8", act_int8 = True
    ).cuda()
    x = torch.randn(300, 64, dtype = torch.bfloat16, device = "cuda")
    whole = layer(x)
    seen = []
    rows = layer._int_mm_rows
    monkeypatch.setattr(
        layer, "_int_mm_rows", lambda part: seen.append(part.shape[0]) or rows(part)
    )
    monkeypatch.setattr(nq, "_INT_MM_CHUNK_ELEMS", 64 * 40)
    assert torch.equal(layer(x), whole)
    assert len(seen) > 1 and sum(seen) == 300 and min(seen) >= 17


def test_signature_sees_rotation_past_an_unrotated_first_layer():
    cls = nq.native_linear_class()
    model = torch.nn.Sequential(
        cls(torch.nn.Linear(320, 256).to(torch.bfloat16), "int8", act_int8 = True, rot_group = 256),
        cls(torch.nn.Linear(256, 64).to(torch.bfloat16), "int8", act_int8 = True, rot_group = 256),
    )
    assert model[0].rot_group == 0 and model[1].rot_group == 256
    assert nq.native_quant_signature(model) == "int8-w8a8-rot256"
    assert "g256 ConvRot" in nq.native_quant_reason(model, "int8")


def test_a_rotated_layer_passes_an_empty_input_through():
    layer = nq.native_linear_class()(
        torch.nn.Linear(256, 64).to(torch.bfloat16), "int8", act_int8 = True, rot_group = 256
    )
    out = layer(torch.zeros(2, 0, 256, dtype = torch.bfloat16))
    assert out.shape == (2, 0, 64)


@pytest.mark.parametrize("fmt", ["float8_e4m3fn", "float8_e5m2"])
def test_fp8_integer_decode_equals_the_cast_bit_for_bit(fmt):
    """Integer decode equals the eager cast on all 256 codes."""
    from core.inference.diffusion_native_quant import fp8_bits_to_float32

    bits = torch.arange(256, dtype = torch.int32).to(torch.uint8)
    want = bits.view(getattr(torch, fmt)).to(torch.float32)
    got = fp8_bits_to_float32(bits, fmt)
    nan = want.isnan()
    assert torch.equal(got.isnan(), nan)
    assert torch.equal(got[~nan].view(torch.int32), want[~nan].view(torch.int32))


@pytest.mark.parametrize("fmt", ["float8_e4m3fn", "float8_e5m2"])
def test_fp8_codes_layer_matches_the_dequant_formula_eager_and_compiled(fmt):
    """A native fp8 layer built from checkpoint codes + per-row scale: its forward equals F.linear on
    ``(codes.float() * scale).to(dtype)`` (the load-time dequant) in eager, and the compiled forward (integer
    decode) matches eager exactly with no graph break."""
    from core.inference.diffusion_native_quant import NATIVE_FP8, native_linear_class

    torch.manual_seed(0)
    fp8 = getattr(torch, fmt)
    base = torch.nn.Linear(64, 48).to(torch.bfloat16)
    w = torch.randn(48, 64)
    scale = w.abs().amax(dim = 1, keepdim = True) / torch.finfo(fp8).max
    codes = (w / scale).to(fp8)
    layer = native_linear_class()(base, NATIVE_FP8, codes = codes, scale = scale)
    assert layer.weight_q.dtype is torch.uint8 and layer.fp8_format == fmt
    dense = (codes.to(torch.float32) * scale).to(torch.bfloat16)
    x = torch.randn(3, 64, dtype = torch.bfloat16)
    want = torch.nn.functional.linear(x, dense, base.bias)
    assert torch.equal(layer.weight, dense)
    assert torch.equal(layer(x), want)
    torch._dynamo.reset()
    explained = torch._dynamo.explain(layer)(x)
    assert explained.graph_break_count == 0
    if sys.platform == "win32" and shutil.which("cl") is None:
        # Inductor's CPU backend builds C++ with MSVC, which a plain Windows runner does not have on PATH.
        pytest.skip(
            "compiled half needs MSVC (cl) on Windows; the eager and graph-break checks above ran"
        )
    compiled = torch.compile(layer, fullgraph = True)
    assert torch.equal(compiled(x), layer(x))


def test_blocked_torchao_holds_after_peft_cached_it_available(monkeypatch):
    """An earlier test on the same worker can leave peft's cached ``is_torchao_available()`` True; the blocked tests
    must still keep peft's torchao dispatcher off the import (it raised ``torchao.quantization halted`` in CI)."""
    peft = pytest.importorskip("peft")
    import peft.tuners.lora.torchao as peft_torchao

    monkeypatch.setattr(peft_torchao, "is_torchao_available", lambda: True)
    _block_torchao(monkeypatch)
    monkeypatch.setitem(
        sys.modules, "torchao.utils", None
    )  # newer peft's dispatcher imports this one instead
    model = _toy()
    peft.inject_adapter_in_model(peft.LoraConfig(r = 4, target_modules = ["to_q"]), model)


@pytest.mark.parametrize("scheme", [nq.NATIVE_FP8, nq.NATIVE_INT8])
def test_the_eager_stored_widen_allocates_no_full_float32_matrix(scheme):
    """Stored fp8/int8 eager widen: no full-layer float32 temporary (the old widen held two)."""
    from torch.utils._python_dispatch import TorchDispatchMode

    rows, cols = 2048, 4096
    gen = torch.Generator().manual_seed(0)
    codes = torch.randint(-127, 128, (rows, cols), dtype = torch.int8, generator = gen)
    if scheme == nq.NATIVE_FP8:
        codes = torch.randint(0, 0x7F, (rows, cols), dtype = torch.uint8, generator = gen).view(
            torch.float8_e4m3fn
        )
    scale = torch.rand(rows, generator = gen) * 1e-2
    lin = torch.nn.Linear(cols, rows, bias = False, dtype = torch.bfloat16)
    layer = nq.native_linear_class()(lin, scheme, codes = codes, scale = scale)
    want = (codes.to(torch.float32) * scale.reshape(-1, 1)).to(torch.bfloat16)

    class FullFloat32(TorchDispatchMode):
        count = 0

        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            out = func(*args, **(kwargs or {}))
            if (
                torch.is_tensor(out)
                and out.dtype == torch.float32
                and out.numel() >= rows * cols
                and func is not torch.ops.aten.view.default
            ):
                FullFloat32.count += 1
            return out

    with torch.no_grad(), FullFloat32():
        got = layer._stored_weight(torch.bfloat16)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    assert FullFloat32.count == 0, FullFloat32.count
