# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_fp8_dequant as fd  # noqa: E402
import core.inference.diffusion_native_quant as nq  # noqa: E402

ENV = "UNSLOTH_DIFFUSION_INT8_DEQUANT_ONE_PASS"
DTYPES = (torch.bfloat16, torch.float16, torch.float32)
SCALES = (1.0, 2.0**-20, 2.0**20, 1 / 127, 0.7, 3.3e-3, 1e-40, 2.0**-140, -1.5, 2.0**100, 7.1e-5)


def test_imports_own_tree():
    root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    assert os.path.realpath(fd.__file__).startswith(root + os.sep), fd.__file__


def _codes_and_scales():
    codes = torch.arange(-128, 128, dtype = torch.int16).to(torch.int8).repeat(len(SCALES), 1)
    scale = torch.tensor(SCALES, dtype = torch.float32)
    return codes, scale


@pytest.mark.parametrize("dtype", DTYPES)
def test_one_pass_is_bitwise_the_old_formula(dtype):
    codes, scale = _codes_and_scales()
    got = fd.int8_one_pass(codes, scale, dtype)
    want = (codes.to(torch.float32) * scale[:, None]).to(dtype)
    assert got.dtype == dtype and got.shape == codes.shape
    assert torch.equal(
        got.view(torch.int16 if dtype != torch.float32 else torch.int32),
        want.view(torch.int16 if dtype != torch.float32 else torch.int32),
    )


def test_one_pass_takes_a_broadcast_per_tensor_scale():
    codes = torch.randint(-127, 128, (37, 64), dtype = torch.int8)
    scale = torch.tensor([3.3e-3], dtype = torch.float32).expand(37)
    got = fd.int8_one_pass(codes, scale, torch.bfloat16)
    assert torch.equal(got, (codes.float() * scale[:, None]).to(torch.bfloat16))


def _gpu_codes():
    return types.SimpleNamespace(dtype = torch.int8, is_cuda = True, dim = lambda: 2)


@pytest.fixture
def win_rocm(monkeypatch):
    monkeypatch.setattr(fd.sys, "platform", "win32")
    monkeypatch.setattr(torch.version, "hip", "7.14.60850", raising = False)
    monkeypatch.delenv(ENV, raising = False)


def test_gate_is_windows_rocm_int8_on_the_gpu(win_rocm):
    assert fd.int8_one_pass_ok(_gpu_codes(), torch.bfloat16, None)
    assert fd.int8_one_pass_ok(_gpu_codes(), torch.float16, None)


@pytest.mark.parametrize("platform", ["linux", "darwin", "cygwin"])
def test_gate_is_off_off_windows(win_rocm, monkeypatch, platform):
    monkeypatch.setattr(fd.sys, "platform", platform)
    assert not fd.int8_one_pass_ok(_gpu_codes(), torch.bfloat16, None)


def test_gate_is_off_on_nvidia(win_rocm, monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch, "__version__", "2.11.0+cu130")
    assert not fd.int8_one_pass_ok(_gpu_codes(), torch.bfloat16, None)


def test_gate_opens_on_amd_sdk_wheels_without_version_hip(win_rocm, monkeypatch):
    # AMD SDK / Radeon Windows wheels leave torch.version.hip unset; the ROCm tag is in __version__.
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch, "__version__", "2.11.0+rocm7.14.0")
    assert fd.int8_one_pass_ok(_gpu_codes(), torch.bfloat16, None)


def test_gate_is_off_for_fp8_cpu_and_odd_shapes(win_rocm):
    assert not fd.int8_one_pass_ok(_gpu_codes(), torch.bfloat16, "float8_e4m3fn")
    fp8_bits = types.SimpleNamespace(dtype = torch.uint8, is_cuda = True, dim = lambda: 2)
    assert not fd.int8_one_pass_ok(fp8_bits, torch.bfloat16, None)
    assert not fd.int8_one_pass_ok(torch.zeros(4, 4, dtype = torch.int8), torch.bfloat16, None)
    three_d = types.SimpleNamespace(dtype = torch.int8, is_cuda = True, dim = lambda: 3)
    assert not fd.int8_one_pass_ok(three_d, torch.bfloat16, None)
    assert not fd.int8_one_pass_ok(_gpu_codes(), torch.float64, None)


@pytest.mark.parametrize("value", ["0", "off", "false", "no"])
def test_kill_switch(win_rocm, monkeypatch, value):
    monkeypatch.setenv(ENV, value)
    assert not fd.int8_one_pass_ok(_gpu_codes(), torch.bfloat16, None)


def test_dequant_rows_routes_int8_through_one_pass_when_the_gate_opens(monkeypatch):
    # Shape past the chunk budget: the old path would chunk, the one-pass path must not.
    monkeypatch.setattr(fd, "CHUNK_SCRATCH_BYTES_CPU", 1 << 10)
    codes = torch.randint(-127, 128, (300, 96), dtype = torch.int8)
    scale = torch.rand(300, dtype = torch.float32) * 1e-2
    want = fd.dequant_rows(
        codes, scale, torch.bfloat16, lambda c: c.to(torch.float32), triton_ok = False
    )
    calls = []

    # Forward every argument: dequant_rows also passes the row pitch (#23481), and a spy that drops or
    # rejects a new argument would test the spy, not the routing.
    def one_pass(c, *args, **kwargs):
        calls.append(c.shape)
        return fd.__dict__["_orig_one_pass"](c, *args, **kwargs)

    monkeypatch.setitem(fd.__dict__, "_orig_one_pass", fd.int8_one_pass)
    monkeypatch.setattr(fd, "int8_one_pass", one_pass)
    monkeypatch.setattr(fd, "int8_one_pass_ok", lambda c, d, f: f is None and c.dtype is torch.int8)

    def widen(_c):
        raise AssertionError("the chunked widen ran")

    got = fd.dequant_rows(codes, scale, torch.bfloat16, widen, triton_ok = False)
    assert calls == [codes.shape]
    assert torch.equal(got, want)


def test_native_weight_only_forward_is_bitwise_with_the_one_pass(monkeypatch):
    torch.manual_seed(0)
    cls = nq.native_linear_class()
    lin = torch.nn.Linear(256, 192, bias = True, dtype = torch.bfloat16)
    layer = cls(lin, "int8", act_int8 = False)
    x = torch.randn(33, 256, dtype = torch.bfloat16)
    with torch.inference_mode():
        old = layer(x)
        monkeypatch.setattr(
            fd, "int8_one_pass_ok", lambda c, d, f: f is None and c.dtype is torch.int8
        )
        new = layer(x)
    assert torch.equal(old, new)
