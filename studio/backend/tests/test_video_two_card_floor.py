# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_multigpu as dmg
from core.inference.video import _video_offload_vram_floor_mib


class _Pipe:
    """The placement registry is a WeakKeyDictionary."""

    def __init__(self, components):
        self.components = components


def _module(mib, hooked = False):
    module = torch.nn.Module()
    module.register_buffer("w", torch.zeros(mib * 1024 * 1024 // 2, dtype = torch.bfloat16))
    if hooked:
        # what diffusers' group offloading leaves on a module it streams
        module._diffusers_hook = types.SimpleNamespace(hooks = {"group_offloading": object()})
    return module


def _pipe():
    return _Pipe(
        {
            "transformer": _module(10, hooked = True),
            "transformer_2": _module(10, hooked = True),
            "text_encoder": _module(12),
            "vae": _module(1),
            "scheduler": object(),
        }
    )


def _plan(parked = ()):
    return types.SimpleNamespace(
        offload_policy = "group",
        stream_text_encoders = True,
        stream_transformer = True,
        device_memory = types.SimpleNamespace(backend = "mps"),  # no prefetch: one streamed unit
        parked_ordinal = 1 if parked else None,
        parked_components = tuple(parked),
    )


def _park(pipe, names):
    dmg._PLACEMENTS[pipe] = {
        "placement": {n: ("cuda:1" if n in names else "cuda:0") for n in pipe.components},
        "primary": "cuda:0",
        "secondary": "cuda:1",
        "moved": list(names),
        dmg._PARKED_KEY: True,
    }


def test_parked_text_encoder_is_not_counted_on_the_streaming_card():
    pipe = _pipe()
    plan = _plan(parked = ("text_encoder",))
    _park(pipe, ("text_encoder",))
    try:
        assert _video_offload_vram_floor_mib(pipe, plan, applied = True) == 11
        assert _video_offload_vram_floor_mib(pipe, plan, applied = True, phase = "decode") == 1
        assert _video_offload_vram_floor_mib(pipe, plan) == 11
    finally:
        dmg._PLACEMENTS.pop(pipe, None)


def test_planned_park_that_did_not_happen_counts_the_encoder_where_it_landed():
    pipe = _pipe()
    plan = _plan(parked = ("text_encoder",))
    assert _video_offload_vram_floor_mib(pipe, plan, applied = True) == 23
    assert _video_offload_vram_floor_mib(pipe, plan, applied = True, phase = "decode") == 13


def test_one_card_floor_is_unchanged():
    pipe = _pipe()
    plan = _plan()
    assert _video_offload_vram_floor_mib(pipe, plan, applied = True) == 23
    assert _video_offload_vram_floor_mib(pipe, plan, applied = True, phase = "decode") == 13
    assert _video_offload_vram_floor_mib(pipe, plan) == 13
    no_attr = types.SimpleNamespace(
        offload_policy = "group",
        stream_text_encoders = True,
        stream_transformer = True,
        device_memory = types.SimpleNamespace(backend = "mps"),
    )
    assert _video_offload_vram_floor_mib(pipe, no_attr) == 13
    assert _video_offload_vram_floor_mib(pipe, no_attr, applied = True) == 23
