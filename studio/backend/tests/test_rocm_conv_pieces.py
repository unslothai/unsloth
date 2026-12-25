# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Discrete Radeon cards: a VAE convolution whose workspace is refused runs in pieces with the same result."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from core.inference import diffusion_speed
from core.inference import rocm_card_room
from core.inference import rocm_conv_pieces as P


class _Memory:
    """A card that hands out blocks of up to ``largest`` bytes; every convolution on it is counted."""

    def __init__(self, monkeypatch):
        self.largest, self.asked, self.frames, self.rows = 1 << 60, [], [], []
        empty = torch.empty

        def hand_out(*size, **kwargs):
            if kwargs.get("dtype") is not torch.uint8:
                return empty(*size, **kwargs)
            self.asked.append(size[0])
            if size[0] > self.largest:
                raise torch.OutOfMemoryError("HIP out of memory")
            return empty(1, dtype = torch.uint8)

        monkeypatch.setattr(torch, "empty", hand_out)
        real = torch.nn.functional.conv3d
        monkeypatch.setattr(torch.nn.functional, "conv3d", self._count(real))
        monkeypatch.setattr(P, "_on_card", lambda x: True)
        monkeypatch.setattr(P, "MIN_WORK_BYTES", 0)
        monkeypatch.setattr(P, "COUNTS", dict.fromkeys(P.COUNTS, 0))
        monkeypatch.setattr(rocm_card_room, "discrete_rocm_card", lambda device: 0)

    def _count(self, real):
        def conv(x, *args, **kwargs):
            self.frames.append(x.shape[2])
            self.rows.append(x.shape[3])
            return real(x, *args, **kwargs)

        return conv


@pytest.fixture
def memory(monkeypatch):
    return _Memory(monkeypatch)


_CONVS = {
    "ltx": (torch.nn.Conv3d(4, 6, 3, padding = (0, 1, 1)), (1, 4, 35, 8, 6)),
    "padded frames": (torch.nn.Conv3d(4, 4, 3, padding = 1), (2, 4, 33, 8, 6)),
    "one frame wide": (torch.nn.Conv3d(4, 8, 1), (1, 4, 32, 8, 6)),
    "groups and dilation": (
        torch.nn.Conv3d(4, 4, 3, padding = 2, dilation = 2, groups = 2),
        (1, 4, 40, 8, 6),
    ),
    "picture": (torch.nn.Conv3d(4, 6, 3, padding = (0, 1, 1)), (1, 4, 3, 64, 48)),
    "picture, wide kernel": (
        torch.nn.Conv3d(4, 3, 5, padding = (2, 1, 2), bias = False),
        (1, 4, 1, 67, 48),
    ),
}


@pytest.mark.parametrize("name", list(_CONVS))
@pytest.mark.parametrize("last", [False, True])
def test_a_refused_workspace_gives_the_same_numbers_in_pieces(memory, name, last):
    conv, shape = _CONVS[name]
    x = torch.randn(shape)
    if last:
        x = x.to(memory_format = torch.channels_last_3d)
    with torch.no_grad():
        want = conv(x)
        taken, given, held = x.numel() * 4, want.numel() * 4, conv.weight.numel() * 4
        along = memory.rows if name.startswith("picture") else memory.frames
        length = x.shape[3 if name.startswith("picture") else 2]
        assert P.install(torch.nn.Sequential(conv)) == 1
        try:
            memory.frames.clear()
            assert torch.equal(conv(x), want)
            assert memory.frames == [x.shape[2]] and memory.asked == [
                given,
                given + (1 + last) * (taken + held),
            ]
            memory.largest = (1 + last) * max(taken, given)  # the workspace no longer fits
            along.clear()
            got = conv(x)
        finally:
            del conv.__dict__["_conv_forward"]
    assert len(along) == 4 and max(along) < length / 2
    assert torch.allclose(got, want, atol = 1e-5) and got.shape == want.shape
    assert got.is_contiguous(
        memory_format = torch.channels_last_3d if last else torch.contiguous_format
    )
    assert P.COUNTS == {"whole": 1, "pieces": 1, "refused": 0}


_MIB = 1 << 20
# Input, output channels, channels_last, and the workspace MIOpen took (gfx1151, bf16, MiB).
_MEASURED = [
    ((1, 128, 123, 176, 152), 128, False, 1594),
    ((1, 128, 123, 176, 152), 128, True, 2399),
    ((1, 128, 123, 176, 128), 128, False, 1343),
    ((1, 128, 123, 176, 128), 128, True, 2021),
    ((1, 256, 63, 88, 76), 512, False, 611),
    ((1, 256, 63, 88, 76), 512, True, 824),
]


@pytest.mark.parametrize("shape, channels, last, workspace", _MEASURED)
def test_it_tries_what_miopen_asks_for_and_the_pieces_need_far_less(
    monkeypatch, shape, channels, last, workspace
):
    """Never less than the real request: a try that passes and a request that is refused is the slow method again."""
    monkeypatch.setattr(P, "_on_card", lambda x: True)
    monkeypatch.setattr(rocm_card_room, "discrete_rocm_card", lambda device: 0)
    conv = torch.nn.Conv3d(
        shape[1], channels, 3, padding = (0, 1, 1), device = "meta", dtype = torch.bfloat16
    )
    x = torch.empty(shape, device = "meta", dtype = torch.bfloat16)
    if last:
        x = x.to(memory_format = torch.channels_last_3d)
        conv.weight.data = conv.weight.data.to(memory_format = torch.channels_last_3d)
    P.install(torch.nn.Sequential(conv))
    tries, steps = [], []
    monkeypatch.setattr(
        P, "_fits", lambda torch, like, given, *work: tries.append(work) or len(tries) > 1
    )
    monkeypatch.setattr(P, "_in_pieces", lambda *args: steps.append(args[-1]))
    with torch.no_grad():
        conv(x)
    (whole,), (piece, _) = tries
    assert workspace - 1 <= whole / _MIB <= workspace + 1
    assert piece < whole / 3
    if shape[-1] == 152:
        assert steps == [31] and piece / _MIB >= (
            636 if last else 419
        )  # 33 frames in, 31 out took this


def test_smaller_pieces_when_a_quarter_does_not_fit_either(memory):
    conv = torch.nn.Conv3d(4, 4, 3, padding = (0, 1, 1))
    x = torch.randn(1, 4, 130, 8, 8)
    with torch.no_grad():
        want = conv(x)
        P.install(torch.nn.Sequential(conv))
        memory.frames.clear()
        memory.largest = want.numel() * 4  # the output itself always has to fit
        memory.asked.clear()
        P._fits, fits = (
            lambda torch, like, given, *work: fits(torch, like, given, *[5 * w for w in work]),
            P._fits,
        )
        try:
            got = conv(x)
        finally:
            P._fits = fits
    assert len(memory.frames) == 16 and torch.allclose(got, want, atol = 1e-5)


def test_a_card_with_no_room_at_all_goes_pytorchs_own_way(memory):
    """It takes the slow solution, or raises for the output and the decode's own retries take over."""
    conv, x = torch.nn.Conv3d(4, 4, 3, padding = 1), torch.randn(1, 4, 33, 8, 8)
    P.install(torch.nn.Sequential(conv))
    memory.largest = 0
    with torch.no_grad():
        assert conv(x).shape == x.shape
    assert memory.frames == [33] and P.COUNTS["refused"] == 1


@pytest.mark.parametrize("case", ["small", "stride", "grad", "reflect", "same", "compiling"])
def test_other_convolutions_are_left_alone(memory, monkeypatch, case):
    options = {"stride": {"stride": 2}, "reflect": {"padding_mode": "reflect"}}.get(case, {})
    conv = torch.nn.Conv3d(4, 4, 3, padding = "same" if case == "same" else 1, **options)
    P.install(torch.nn.Sequential(conv))
    if case == "small":
        monkeypatch.setattr(P, "MIN_WORK_BYTES", 1 << 40)
    if case == "compiling":
        monkeypatch.setattr(P, "_thread_compiling", lambda: True)
    memory.largest = 0
    with torch.set_grad_enabled(case == "grad"):
        conv(torch.randn(1, 4, 33, 8, 8))
    assert not memory.asked and len(memory.frames) == 1


def test_only_on_a_discrete_radeon_card_and_once(memory, monkeypatch):
    vae = torch.nn.Sequential(torch.nn.Conv3d(4, 4, 1), torch.nn.SiLU(), torch.nn.Conv2d(4, 4, 1))
    monkeypatch.setenv(P.PIECES_ENV, "0")
    assert P.install(vae) == 0
    monkeypatch.delenv(P.PIECES_ENV)
    monkeypatch.setattr(rocm_card_room, "discrete_rocm_card", lambda device: None)
    assert P.install(vae) == 0 and P.install(None) == 0
    monkeypatch.setattr(rocm_card_room, "discrete_rocm_card", lambda device: 0)
    assert P.install(vae) == 1 and P.install(vae) == 0  # never the 2D one


@pytest.mark.parametrize("mode", ["off", "default"])
def test_a_load_installs_it_whatever_the_speed_setting(memory, monkeypatch, mode):
    seen = []
    monkeypatch.setattr(P, "install", lambda vae, logger = None: seen.append(vae) or 1)
    pipe = SimpleNamespace(vae = torch.nn.Conv2d(4, 4, 1))
    target = SimpleNamespace(backend = "rocm", device = "cuda", dtype = torch.bfloat16)
    family = SimpleNamespace(name = "x", supports_torch_compile = False)
    applied = diffusion_speed.apply_speed_optims(
        pipe, target, speed_mode = mode, family = family, is_gguf = False, logger = None
    )
    assert seen == [pipe.vae] and applied["rocm_conv_pieces"] == 1
