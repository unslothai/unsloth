# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Every family Auto runs in int8 on a Turing card builds its W8A8 Linears on the card, not on the CPU. Capability
and ROCm are monkeypatched, so this runs without a GPU."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_native_quant as nq
import core.inference.diffusion_transformer_quant as tq

# Literal names: the behavioural tests must also run against a tree without them.
WIDE_ENV = "UNSLOTH_FP16_CARD_W8A8_ON_CARD_AUTO_FAMILIES"
TURING_AUTO_FAMILIES = ("z-image", "flux.2-klein", "flux.3-klein", "flux.3-klein-base")


def _target(dtype = torch.float16, device = "cuda"):
    return types.SimpleNamespace(device = device, dtype = dtype)


@pytest.fixture
def turing(monkeypatch):
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)
    monkeypatch.setattr(tq, "_capability", lambda ordinal = None: (7, 5))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for name in (
        "UNSLOTH_DIFFUSION_FP16_CARD_INT8",
        "UNSLOTH_NATIVE_QUANT_ON_DEVICE",
        "UNSLOTH_NATIVE_INT8_ACT",
        WIDE_ENV,
    ):
        monkeypatch.delenv(name, raising = False)


@pytest.mark.parametrize("family", TURING_AUTO_FAMILIES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_turing_auto_int8_families_build_on_the_card(turing, family, dtype):
    assert tq.turing_auto_int8_reason(_target(dtype), family) is not None
    device = tq.fp16_card_w8a8_host_quant_device(_target(dtype), family, "int8")
    assert device is not None and torch.device(device).type == "cuda"


def test_every_family_auto_puts_on_int8_on_a_t4_builds_on_the_card(turing):
    from core.inference.diffusion_families import _FAMILIES

    names = sorted({getattr(f, "name", None) for f in _FAMILIES} - {None})
    auto = [n for n in names if tq.turing_auto_int8_reason(_target(), n) is not None]
    assert set(TURING_AUTO_FAMILIES) <= set(auto)
    host_built = [
        n for n in auto if tq.fp16_card_w8a8_host_quant_device(_target(), n, "int8") is None
    ]
    assert host_built == []


@pytest.mark.parametrize("family", ["krea-2", "wan2.2-ti2v-5b", "sdxl", "", None])
def test_families_without_a_turing_auto_row_keep_the_host_build(turing, family):
    assert tq.fp16_card_w8a8_host_quant_device(_target(), family, "int8") is None


@pytest.mark.parametrize("raw", ["0", "off", "false", "no"])
def test_kill_switch_keeps_the_on_card_build_to_qwen_image(turing, monkeypatch, raw):
    monkeypatch.setenv(WIDE_ENV, raw)
    for family in TURING_AUTO_FAMILIES:
        assert tq.fp16_card_w8a8_host_quant_device(_target(), family, "int8") is None
    device = tq.fp16_card_w8a8_host_quant_device(_target(), "qwen-image-2.1", "int8")
    assert device is not None and torch.device(device).type == "cuda"


@pytest.mark.parametrize("family", TURING_AUTO_FAMILIES)
def test_the_existing_gates_still_apply(turing, monkeypatch, family):
    # not int8, a bf16 pipeline, the act and on-device kill switches, other capabilities: unchanged (None)
    assert tq.fp16_card_w8a8_host_quant_device(_target(), family, "fp8") is None
    assert tq.fp16_card_w8a8_host_quant_device(_target(), family, None) is None
    assert tq.fp16_card_w8a8_host_quant_device(_target(torch.bfloat16), family, "int8") is None
    for env in (
        "UNSLOTH_NATIVE_INT8_ACT",
        "UNSLOTH_NATIVE_QUANT_ON_DEVICE",
        "UNSLOTH_DIFFUSION_FP16_CARD_INT8",
    ):
        monkeypatch.setenv(env, "0")
        assert tq.fp16_card_w8a8_host_quant_device(_target(), family, "int8") is None
        monkeypatch.delenv(env)
    for cap in ((7, 0), (8, 0), (8, 6), (8, 9), (12, 0), None):
        monkeypatch.setattr(tq, "_capability", lambda ordinal = None, c = cap: c)
        assert tq.fp16_card_w8a8_host_quant_device(_target(), family, "int8") is None


class _Toy(torch.nn.Module):
    def __init__(self, dim = 256):
        super().__init__()
        self.to_q = torch.nn.Linear(dim, dim)
        self.ff = torch.nn.Linear(dim, 2 * dim)
        self.out = torch.nn.Linear(2 * dim, dim)


def test_the_mover_engages_for_z_image_and_matches_the_host_codes(turing, monkeypatch):
    """The load's call: ``quantise_host_linears_on(fp16_card_w8a8_host_quant_device(...))`` around the native build.
    The card is stood in by the CPU device so the mover's staged build runs here; its codes equal the host build's."""
    device = tq.fp16_card_w8a8_host_quant_device(_target(), "z-image", "int8")
    assert device is not None
    torch.manual_seed(0)
    host = _Toy().half()
    staged = _Toy().half()
    staged.load_state_dict(host.state_dict())
    keep = lambda mod, name: isinstance(mod, torch.nn.Linear)  # noqa: E731
    built: list = []
    real_mover = nq._HostLinearMover

    class _Mover(real_mover):
        def __init__(self, dev):
            built.append(torch.device(dev).type)
            super().__init__("cpu")

    monkeypatch.setattr(nq, "_HostLinearMover", _Mover)
    with nq.quantise_host_linears_on(device):
        n = nq.apply_native_weight_quant(staged, nq.NATIVE_INT8, filter_fn = keep, act_int8 = True)
    assert built == ["cuda"] and n == 3
    nq.apply_native_weight_quant(host, nq.NATIVE_INT8, filter_fn = keep, act_int8 = True)
    for name in ("to_q", "ff", "out"):
        a, b = getattr(host, name), getattr(staged, name)
        assert torch.equal(a.weight_q, b.weight_q)
        assert torch.equal(a.weight_scale, b.weight_scale)
