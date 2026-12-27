# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Balanced keeps the text encoder on the card: a clip or load refused because of it streams the encoder instead."""

from __future__ import annotations

import dataclasses
import sys
import types

import pytest

import core.inference.video as V
from core.inference.video import VideoBackend

from .test_video_backend import (  # noqa: F401 -- fixtures
    _assume_the_restricted_load_is_available,
    _load_gguf,
    fake_runtime,
)


def _card(monkeypatch, free_gib):
    torch = sys.modules["torch"]
    monkeypatch.setattr(
        torch,
        "device",
        lambda kind, index = None: types.SimpleNamespace(type = kind, index = index),
        raising = False,
    )
    monkeypatch.setattr(
        torch,
        "cuda",
        types.SimpleNamespace(
            is_available = lambda: False,
            mem_get_info = lambda device = None: (int(free_gib * 1024**3), 12 * 1024**3),
            memory_reserved = lambda device = None: 0,
        ),
    )


def _balanced(backend):
    backend._state = dataclasses.replace(
        backend._state,
        device = "cuda",
        offload_policy = "group",
        vram_floor_mib = 9428,
        vram_decode_floor_mib = 9011,
    )


CLIP = dict(prompt = "a sloth", width = 1280, height = 704, num_frames = 49, fps = 8)


def test_a_clip_the_resident_encoder_keeps_out_is_made(fake_runtime, monkeypatch, tmp_path):
    backend = VideoBackend()
    _load_gguf(backend, tmp_path)
    _card(monkeypatch, 11.4)
    _balanced(backend)
    asked = []

    def stream(
        state,
        device,
        fits,
        logger = None,
    ):
        asked.append(state.vram_floor_mib)
        assert fits(3500, 1400) and not fits(11000, 9000)
        object.__setattr__(state, "vram_floor_mib", 3500)
        object.__setattr__(state, "vram_decode_floor_mib", 1400)
        return True

    monkeypatch.setattr(V, "_stream_encoder_for_clip", stream)
    backend.generate(**CLIP)
    assert asked == [9428]
    backend.generate(**CLIP)
    assert asked == [9428], "the encoder moves once"


def test_the_refusal_stands_when_the_encoder_cannot_move(fake_runtime, monkeypatch, tmp_path):
    backend = VideoBackend()
    _load_gguf(backend, tmp_path)
    _card(monkeypatch, 11.4)
    _balanced(backend)
    monkeypatch.setattr(V, "_stream_encoder_for_clip", lambda *a, **k: False)
    with pytest.raises(RuntimeError, match = "needs about"):
        backend.generate(**CLIP)


def test_a_clip_that_fits_leaves_the_encoder_alone(fake_runtime, monkeypatch, tmp_path):
    backend = VideoBackend()
    _load_gguf(backend, tmp_path)
    _card(monkeypatch, 15.5)
    _balanced(backend)
    monkeypatch.setattr(V, "_stream_encoder_for_clip", lambda *a, **k: pytest.fail("moved"))
    backend.generate(**CLIP)


class _Pipe:
    def __init__(self, components):
        self.components = components


def _module(
    torch,
    mib,
    hooked = False,
):
    module = torch.nn.Module()
    module.register_buffer("w", torch.zeros(mib * 1024 * 1024 // 2, dtype = torch.bfloat16))
    if hooked:
        module._diffusers_hook = types.SimpleNamespace(hooks = {"group_offloading": object()})
    return module


def _pipe(torch, encoder_hooked = False):
    return _Pipe(
        {
            "transformer": _module(torch, 10, hooked = True),
            "text_encoder": _module(torch, 12, hooked = encoder_hooked),
            "vae": _module(torch, 1),
        }
    )


@pytest.mark.parametrize(
    "policy, stream_encoders, split, budget, moves",
    [
        ("group", False, None, 14, True),
        ("group", False, None, 5, False),  # the denoiser alone does not fit either
        ("group", True, None, 14, False),
        ("group", False, 1, 14, False),
        ("model", False, None, 14, False),
    ],
)
def test_a_refused_load_streams_the_encoder_only_if_that_makes_it_fit(
    policy, stream_encoders, split, budget, moves
):
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "nn"):
        pytest.skip(reason = "the suite replaced torch with a stub that has no nn")

    @dataclasses.dataclass(frozen = True)
    class _Plan:
        offload_policy: str = policy
        stream_text_encoders: bool = stream_encoders
        stream_transformer: bool = True
        secondary_ordinal: object = split
        layer_split: object = None
        reasons: tuple = ()
        device_memory: object = dataclasses.field(
            default_factory = lambda: types.SimpleNamespace(backend = "mps")
        )

    plan = _Plan()
    out = V._stream_encoder_plan(
        _pipe(torch), plan, lambda floor: None if floor <= budget else "needs about"
    )
    assert (out is not plan) is moves
    if moves:
        assert out.stream_text_encoders and out.reasons


def _state(pipe, policy = "group"):
    @dataclasses.dataclass(frozen = True)
    class _State:
        pipe: object
        offload_policy: str = policy
        vram_floor_mib: int = 23
        vram_decode_floor_mib: int = 13
        vram_split_cards: object = None

    return _State(pipe)


def _discrete(
    monkeypatch,
    torch,
    integrated = False,
):
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device = None: types.SimpleNamespace(is_integrated = integrated),
    )


def test_the_floors_drop_by_the_encoder(monkeypatch):
    torch = pytest.importorskip("torch")
    from core.inference import diffusion_te_residency as residency

    _discrete(monkeypatch, torch)
    pipe = _pipe(torch)

    def release(
        self,
        reason,
        short_mib = None,
    ):
        pipe.components["text_encoder"]._diffusers_hook = types.SimpleNamespace(
            hooks = {"group_offloading": object()}
        )
        return 12

    monkeypatch.setattr(residency, "_placement_kind", lambda *a: residency.KIND_PLAIN)
    monkeypatch.setattr(residency.EncoderResidency, "release", release)
    state = _state(pipe)
    assert V._stream_encoder_for_clip(state, "cuda:0", lambda *floors: floors == (13, 1))
    assert (state.vram_floor_mib, state.vram_decode_floor_mib) == (13, 1)


@pytest.mark.parametrize("why", ["integrated", "env", "model offload", "still too large"])
def test_the_encoder_stays_where_moving_it_does_not_help(monkeypatch, why):
    torch = pytest.importorskip("torch")
    from core.inference import diffusion_te_residency as residency

    _discrete(monkeypatch, torch, integrated = why == "integrated")
    if why == "env":
        monkeypatch.setenv(V.GROUP_STREAM_ENCODER_ENV, "0")
    monkeypatch.setattr(residency, "_placement_kind", lambda *a: residency.KIND_PLAIN)
    monkeypatch.setattr(residency.EncoderResidency, "release", lambda *a, **k: pytest.fail("moved"))
    state = _state(_pipe(torch), "model" if why == "model offload" else "group")
    assert not V._stream_encoder_for_clip(state, "cuda:0", lambda *floors: why != "still too large")
    assert state.vram_floor_mib == 23


def test_a_move_that_frees_nothing_is_undone(monkeypatch):
    torch = pytest.importorskip("torch")
    from core.inference import diffusion_te_residency as residency

    _discrete(monkeypatch, torch)
    undone = []
    monkeypatch.setattr(residency, "_placement_kind", lambda *a: residency.KIND_PLAIN)
    monkeypatch.setattr(residency.EncoderResidency, "release", lambda *a, **k: 12)
    monkeypatch.setattr(residency.EncoderResidency, "restore", lambda self, why: undone.append(why))
    pipe = _pipe(torch)
    state = _state(pipe)
    assert not V._stream_encoder_for_clip(state, "cuda:0", lambda *floors: True)
    assert undone and (state.vram_floor_mib, state.vram_decode_floor_mib) == (23, 13)
    assert not hasattr(pipe, V._ENCODER_STREAMED_ATTR)


@pytest.mark.parametrize("hooked", [True, False])
def test_a_streamed_torchao_encoder_beside_a_gguf_denoiser_renders_under_no_grad(
    monkeypatch, hooked
):
    torch = pytest.importorskip("torch")
    from core.inference import diffusion_te_residency as residency

    pipe = _pipe(torch, encoder_hooked = hooked)
    state = types.SimpleNamespace(pipe = pipe, offload_policy = "group", transformer_quant = None)
    assert not V._render_under_no_grad(state)
    monkeypatch.setattr(
        residency, "_holds_subclass_weights", lambda m: m is pipe.components["text_encoder"]
    )
    assert V._render_under_no_grad(state) is hooked


def test_a_real_encoder_streams_with_the_same_output(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip(reason = "streams a real module onto a CUDA device")
    from diffusers.hooks import apply_group_offloading

    _discrete(monkeypatch, torch)  # the CI card is integrated; the path is the same

    class _Blocks(torch.nn.Module):
        def __init__(self, width, count):
            super().__init__()
            self.blocks = torch.nn.ModuleList(torch.nn.Linear(width, width) for _ in range(count))

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return x

    torch.manual_seed(0)
    encoder, denoiser, vae = _Blocks(1024, 8), _Blocks(512, 4), _Blocks(256, 1)
    encoder.to("cuda"), vae.to("cuda")
    apply_group_offloading(
        denoiser,
        onload_device = torch.device("cuda"),
        offload_device = torch.device("cpu"),
        offload_type = "block_level",
        num_blocks_per_group = 1,
    )
    pipe = _Pipe({"transformer": denoiser, "text_encoder": encoder, "vae": vae})
    x = torch.randn(2, 1024, device = "cuda")
    with torch.no_grad():
        before = encoder(x)
        held = torch.cuda.memory_allocated()
        state = _state(pipe)
        object.__setattr__(state, "vram_floor_mib", 40)
        object.__setattr__(state, "vram_decode_floor_mib", 33)
        assert V._stream_encoder_for_clip(state, torch.device("cuda", 0), lambda *floors: True)
        assert held - torch.cuda.memory_allocated() > 30 << 20
        assert torch.equal(encoder(x), before)
        assert all(p.device.type == "cpu" for p in encoder.parameters())
    assert state.vram_floor_mib < 10 and state.vram_decode_floor_mib == 0
    assert not V._stream_encoder_for_clip(state, torch.device("cuda", 0), lambda *floors: True)
