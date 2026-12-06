# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The offload VRAM floor counts only what sits on the card it is checked against. A text encoder parked resident on
a second card beside a denoiser streamed on the first (Wan2.2-A14B INT8 on 2x T4) carries no offload hook, and was
counted as weights on the first card, so a load one card accepts was refused on two."""

import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_multigpu as dmg
from core.inference.video import _video_offload_vram_floor_mib


class _Pipe:
    """Weak-referenceable, like a diffusers pipeline (the placement registry is a WeakKeyDictionary)."""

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
    # A14B-shaped: two streamed DiTs, a 12 GiB text encoder, a small VAE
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
        # cuda:0 holds the VAE plus the largest streamed DiT unit; the encoder lives on cuda:1
        assert _video_offload_vram_floor_mib(pipe, plan, applied = True) == 11
        assert _video_offload_vram_floor_mib(pipe, plan, applied = True, phase = "decode") == 1
        # the planned floor agrees with what landed, so the post-apply re-check does not refuse
        assert _video_offload_vram_floor_mib(pipe, plan) == 11
    finally:
        dmg._PLACEMENTS.pop(pipe, None)


def test_planned_park_that_did_not_happen_counts_the_encoder_where_it_landed():
    # the plan parked the encoder but park_beside_stream declined (card busy): it stays on the primary, unhooked
    pipe = _pipe()
    plan = _plan(parked = ("text_encoder",))
    assert _video_offload_vram_floor_mib(pipe, plan, applied = True) == 23
    assert _video_offload_vram_floor_mib(pipe, plan, applied = True, phase = "decode") == 13


def test_one_card_floor_is_unchanged():
    pipe = _pipe()
    plan = _plan()
    # nothing parked: an unhooked encoder is resident on the only card, as before
    assert _video_offload_vram_floor_mib(pipe, plan, applied = True) == 23
    assert _video_offload_vram_floor_mib(pipe, plan, applied = True, phase = "decode") == 13
    # planned: the encoder streams, so only its largest unit joins the residents
    assert _video_offload_vram_floor_mib(pipe, plan) == 13
    no_attr = types.SimpleNamespace(
        offload_policy = "group",
        stream_text_encoders = True,
        stream_transformer = True,
        device_memory = types.SimpleNamespace(backend = "mps"),
    )
    assert _video_offload_vram_floor_mib(pipe, no_attr) == 13
    assert _video_offload_vram_floor_mib(pipe, no_attr, applied = True) == 23
