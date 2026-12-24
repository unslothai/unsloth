# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5 on ROCm: Auto runs INT8 attention in the video self-attention of the full-size second stage, and nowhere
else (half-size stage, audio, text, one-stage loads, other cards). CPU: a tiny real denoiser, a faked card."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import torch

pytest.importorskip("diffusers.models.transformers.transformer_ltx2")

_TESTS = str(Path(__file__).resolve().parent)
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)
from test_diffusion_int8_attention_dispatch import (  # noqa: E402, F401 - fixtures by name
    _clean,
    _fake_cuda,
    _rocm_arch,
    card,
)
from test_video_backend import (  # noqa: E402, F401
    _assume_the_restricted_load_is_available,
    _pin_video_fetch_to_the_named_repo,
    _roomy_host_ram,
    fake_runtime,
)

from core.inference import diffusion_attention as A  # noqa: E402
from core.inference import diffusion_int8_attention as I  # noqa: E402
from core.inference import diffusion_int8_attention_dispatch as D  # noqa: E402
from core.inference.diffusion_native_quant import apply_native_weight_quant  # noqa: E402

LAYERS = 2
TARGET = types.SimpleNamespace(device = "cuda", dtype = torch.bfloat16, torch_device = "cuda:0")
SWITCH = "UNSLOTH_LTX25_INT8_ATTENTION_ROCM"


def _denoiser():
    from diffusers import LTX2VideoTransformer3DModel
    torch.manual_seed(0)
    return (
        LTX2VideoTransformer3DModel(
            in_channels = 4,
            out_channels = 4,
            patch_size = 1,
            patch_size_t = 1,
            num_attention_heads = 2,
            attention_head_dim = 16,
            cross_attention_dim = 32,
            audio_in_channels = 4,
            audio_out_channels = 4,
            audio_num_attention_heads = 2,
            audio_attention_head_dim = 8,
            audio_cross_attention_dim = 16,
            num_layers = LAYERS,
            qk_norm = "rms_norm_across_heads",
            caption_channels = 32,
            rope_double_precision = False,
            rope_type = "split",
        )
        .to(torch.bfloat16)
        .eval()
    )


class _Pipe:
    """The loaded pipe as ``attach_to_pipeline`` leaves it: the two-stage recipe holds the latent upsampler."""

    def __init__(
        self,
        upsampler = "upsampler",
        quant = "int8",
    ):
        self.transformer = _denoiser()
        if quant:
            assert apply_native_weight_quant(
                self.transformer,
                quant,
                filter_fn = lambda m, name: name.endswith("proj_out"),
                act_int8 = False,
            )
        self.components = {"transformer": self.transformer}
        self._unsloth_ltx25_upsampler = upsampler


def _load_attention(
    pipe,
    requested = None,
    speed_active = True,
):
    return A.apply_attention_backend(
        pipe, None, target = TARGET, requested = requested, speed_active = speed_active
    )


def _routed(pipe):
    return {
        name: m.processor._attention_backend.min_tokens
        for name, m in pipe.transformer.named_modules()
        if isinstance(
            getattr(getattr(m, "processor", None), "_attention_backend", None), D.Int8Route
        )
    }


@pytest.fixture
def radeon(monkeypatch):
    def use(arch, platform = "linux"):
        seen = _fake_cuda(monkeypatch, found = {"ok": True, "min_tokens": 0}, impl = "triton")
        _rocm_arch(monkeypatch, arch)
        monkeypatch.setattr(D.sys, "platform", platform)
        # the picks before the INT8 route read a real card
        monkeypatch.setattr(A, "_apply_attention_backend", lambda *a, **k: None)
        return seen

    return use


def _render(
    pipe,
    frames,
    height,
    width,
    audio = 6,
    text = 5,
):
    g = torch.Generator().manual_seed(1)

    def rand(*shape):
        return torch.randn(*shape, generator = g).to(torch.bfloat16)

    with torch.no_grad():
        pipe.transformer(
            hidden_states = rand(1, frames * height * width, 4),
            audio_hidden_states = rand(1, audio, 4),
            encoder_hidden_states = rand(1, text, 32),
            audio_encoder_hidden_states = rand(1, text, 32),
            timestep = torch.tensor([500.0]),
            num_frames = frames,
            height = height,
            width = width,
            fps = 24.0,
            audio_num_frames = audio,
            return_dict = False,
        )


@pytest.mark.parametrize("arch", ["gfx1151", "gfx1201"])
def test_auto_routes_the_video_self_attention_from_8192_tokens(radeon, arch):
    pipe = _Pipe()
    seen = radeon(arch)
    assert _load_attention(pipe) == I.BACKEND
    assert _routed(pipe) == {f"transformer_blocks.{i}.attn1": 8192 for i in range(LAYERS)}
    # raced, never forced, and only the video geometry: no kernel is built for the audio heads
    assert {(s["heads"], s["head_dim"], s["timed"]) for s in seen} == {(2, 16, True)}


def test_a_two_stage_clip_uses_it_in_the_full_size_stage_only(radeon, card, monkeypatch):  # noqa: F811
    """Real forwards at both sizes, 32 and 128 video tokens, with the floor moved between them."""
    monkeypatch.setattr(D, "LTX2_MIN_TOKENS", 100)
    pipe = _Pipe()
    radeon("gfx1151")
    _load_attention(pipe)
    _render(pipe, 4, 2, 4)
    assert not card
    _render(pipe, 4, 4, 8)
    # the video's own attention in each block: the text (5) and audio (6) calls never reach the kernel
    assert card == [((1, 128, 2, 16), (1, 128, 2, 16))] * LAYERS


def test_compiled_blocks_take_it_with_no_graph_break(radeon, card, monkeypatch):  # noqa: F811
    """The default load compiles the blocks: one graph per size, and only the full-size one holds the kernel."""
    monkeypatch.setattr(D, "LTX2_MIN_TOKENS", 100)
    pipe = _Pipe()
    radeon("gfx1201")
    _load_attention(pipe)
    monkeypatch.setattr(
        torch.cuda, "is_available", lambda: False
    )  # dynamo would ask the faked card
    graphs = []

    def capture(gm, _inputs):
        graphs.append(sum("int8_attention" in str(n.target) for n in gm.graph.nodes))
        return gm

    torch._dynamo.reset()
    for block in pipe.transformer.transformer_blocks:
        block.compile(backend = capture, fullgraph = True)
    _render(pipe, 4, 2, 4)
    half = len(graphs)
    assert half and not any(graphs)
    _render(pipe, 4, 4, 8)
    assert graphs[half:] and set(graphs[half:]) == {1}
    assert card == [((1, 128, 2, 16), (1, 128, 2, 16))] * LAYERS
    torch._dynamo.reset()


def test_default_size_floor_sits_between_the_stages():
    """Latents are 32x smaller per side and 8x in time: 1280x704 and 1920x1088, 121 frames."""
    frames = (121 - 1) // 8 + 1
    for width, height in ((1280, 704), (1920, 1088)):
        full = frames * (width // 32) * (height // 32)
        half = frames * (width // 64) * (height // 64)
        assert half < D.LTX2_MIN_TOKENS <= full, (width, height)


@pytest.mark.parametrize(
    "arch, platform",
    [("gfx1200", "linux"), ("gfx1100", "linux"), ("gfx1151", "win32"), ("gfx1201", "win32")],
)
def test_cards_not_measured_keep_their_attention(radeon, arch, platform):
    pipe = _Pipe()
    seen = radeon(arch, platform)
    assert _load_attention(pipe) is None
    assert not _routed(pipe) and not seen


def test_nvidia_keeps_its_attention(monkeypatch):
    pipe = _Pipe()
    seen = _fake_cuda(monkeypatch)
    monkeypatch.setattr(A, "_apply_attention_backend", lambda *a, **k: None)
    assert _load_attention(pipe) is None
    assert not _routed(pipe) and not seen


def test_a_one_stage_load_keeps_its_attention(radeon):
    pipe = _Pipe(upsampler = None)
    seen = radeon("gfx1151")
    assert _load_attention(pipe) is None
    assert not _routed(pipe) and not seen


@pytest.mark.parametrize("quant", [None, "fp8"])
def test_a_denoiser_that_is_not_int8_keeps_its_attention(radeon, quant):
    pipe = _Pipe(quant = quant)
    seen = radeon("gfx1151")
    assert _load_attention(pipe) is None
    assert not _routed(pipe) and not seen


@pytest.mark.parametrize("wins, floor", [((), None), ((16384,), 12288), ((16384, 8192), 8192)])
def test_a_later_crossover_raises_the_floor_and_none_keeps_it_off(radeon, monkeypatch, wins, floor):
    pipe = _Pipe()
    radeon("gfx1151")
    monkeypatch.setattr(
        I, "verdict", lambda *a, **k: {"impl": "triton", "ok": True, "min_tokens": None}
    )
    monkeypatch.setattr(D, "_race_wins", lambda *a: a[-1] in wins)
    _load_attention(pipe)
    assert set(_routed(pipe).values()) == ({floor} if floor else set())


def test_a_mixed_load_routes_on_the_listed_card_only(radeon, monkeypatch):
    pipe = _Pipe()
    radeon("gfx1151")
    archs = {0: "gfx1151", 1: "gfx1100"}
    monkeypatch.setattr(I, "_gfx_arch", lambda index: archs[int(index)])
    monkeypatch.setattr(D, "_secondary_cards", lambda *a: (1,))
    assert _load_attention(pipe) == I.BACKEND
    attn = pipe.transformer.transformer_blocks[0].attn1
    assert attn.processor._attention_backend.cards == {0: 8192}
    archs[1] = "gfx1201"
    assert _load_attention(pipe) == I.BACKEND
    assert attn.processor._attention_backend.cards == {0: 8192, 1: 8192}
    archs[0] = "gfx1100"
    assert _load_attention(pipe) is None and not _routed(pipe)


def test_the_switch_and_speed_off_keep_it(radeon, monkeypatch):
    pipe = _Pipe()
    seen = radeon("gfx1151")
    assert _load_attention(pipe, speed_active = False) is None
    monkeypatch.setenv(SWITCH, "0")
    assert _load_attention(pipe) is None
    assert not _routed(pipe) and not seen


def test_asked_by_name_it_still_routes_every_attention(radeon):
    pipe = _Pipe()
    radeon("gfx1151")
    assert _load_attention(pipe, requested = I.BACKEND) == I.BACKEND
    routed = _routed(pipe)
    assert len(routed) == 6 * LAYERS and set(routed.values()) == {D.MIN_TOKENS}


def test_the_load_marks_the_recipe_before_it_picks_the_attention(fake_runtime, monkeypatch):  # noqa: F811
    """The real ``load_pipeline``: the rule above reads the upsampler, so it has to be on the pipe by then."""
    import core.inference.video as video_mod

    upsampler = types.SimpleNamespace(to = lambda *_a, **_k: None)

    def attach(pipe, _client, *, dev, **_kwargs):
        pipe._unsloth_ltx25_upsampler = None if dev else upsampler

    asked = []

    def apply(view, backend, **kwargs):
        asked.append((getattr(view, "_unsloth_ltx25_upsampler", None), kwargs["requested"]))
        return None

    monkeypatch.setattr("core.inference.video_ltx25.attach_to_pipeline", attach)
    monkeypatch.setattr(video_mod, "apply_attention_backend", apply)
    try:
        video_mod.VideoBackend().load_pipeline(
            "Lightricks/LTX-2.5-Diffusers", model_kind = "pipeline"
        )
    finally:
        from core.inference.video_ltx25_stg_gates import processor_class
        processor_class.cache_clear()
    assert asked == [(upsampler, None)]
