# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Larger clips keep the blocks their streamed decode leaves room for."""

import functools
import os
import platform
import re
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(__file__))

torch = pytest.importorskip("torch")
pytest.importorskip("av")

import core.inference.video as v  # noqa: E402
from core.inference import diffusion_memory  # noqa: E402
from core.inference import video_minimax_h3 as vmh3  # noqa: E402
from core.inference import video_minimax_h3_vae as h3_vae  # noqa: E402
from test_h3_8gb_int8_row import FLOOR, VAES_GB, _vae  # noqa: E402
from test_h3_released_host_floor import _linux_nvidia, _Residency  # noqa: E402,F401
from test_h3_video_carve_out_host_ram import _Admitted  # noqa: E402
from test_h3_video_preload_host_ram import GB, host  # noqa: E402,F401
from utils import hardware  # noqa: E402
from utils.paths import path_utils  # noqa: E402

# RTX 5070 Ti, 31 GB RAM: free card GB, blocks on card, free RAM
CARD_GB, ON_CARD, RAM_GB = 15.82, 15, 29.9


def _pc(
    host,
    total_gb = 31.9,
    ram_gb = RAM_GB,
):
    host(total_gb = total_gb, available_gb = ram_gb - 24.0, held_gb = 24.0)


class _Pipe(types.SimpleNamespace):
    def __call__(self, **_kwargs):
        raise AssertionError("no model here")


def _render(
    monkeypatch,
    size,
    *,
    streams = True,
    card_gb = CARD_GB,
    on_card = ON_CARD,
    given_back = True,
):
    """Up to the first step; returns the block moves."""
    from diffusers.video_processor import VideoProcessor

    residency = _Residency(on_card = on_card)
    if not given_back:
        residency.released_bytes = 0
    vae = _vae()

    def free(*_a, **_k):
        return int(card_gb * GB) - residency.resident_bytes()

    total = int(card_gb * GB) + (1 << 29)
    monkeypatch.setitem(h3_vae._DECODE_LOOP_KNOWN, type(vae), streams)
    monkeypatch.setattr(v, "_h3_vae_device_gb", lambda pipe: VAES_GB)
    monkeypatch.setattr(v, "_request_available_bytes", free)
    monkeypatch.setattr(v, "_h3_signed_free_device_bytes", free)
    monkeypatch.setattr(diffusion_memory, "cuda_reusable_cache_bytes", lambda *a, **k: 0)
    monkeypatch.setattr(hardware, "trusted_mem_get_info", lambda *a, **k: (free(), total))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    backend = v.VideoBackend()
    backend._state = v._VideoLoadState(
        pipe = _Pipe(
            vae = vae,
            video_processor = VideoProcessor(vae_scale_factor = 4),
            pixel_mean = (0.5, 0.5, 0.5),
            pixel_std = (0.5, 0.5, 0.5),
            audio_sampling_rate = 48_000,
            _execution_device = torch.device("cuda"),
        ),
        family = v.detect_video_family("minimax-h3"),
        repo_id = "MiniMaxAI/MiniMax-H3",
        base_repo = "MiniMaxAI/MiniMax-H3",
        device = "cuda",
        dtype = "bfloat16",
        kind = "pipeline",
        transformer_quant = "int8",
        text_encoder_quant = "int8",
        offload_policy = "model",
        denoiser_streamed = True,
        te_streamed = True,
        h3_residency = residency,
    )

    def started(*_a, **_k):
        raise _Admitted

    monkeypatch.setattr(v, "_skip_pipe", started)
    width, height, frames = size
    try:
        backend.generate(prompt = "a fox", steps = 2, width = width, height = height, num_frames = frames)
    except _Admitted:
        return residency.moves
    except RuntimeError as exc:
        assert all(a == b for a, b in residency.moves), "blocks moved before the refusal"
        assert v.video_failure_detail(exc) == f"Video generation failed. {exc}"
        return str(exc)
    raise AssertionError("the render reached neither the refusal nor its first step")


LARGER = {
    (1344, 768, 124): 15,
    (768, 1344, 124): 15,
    (1536, 672, 124): 15,
    (1024, 1024, 124): 15,
    (960, 544, 243): 15,
    (864, 480, 345): 13,
}


@pytest.mark.parametrize("size", sorted(LARGER))
def test_a_16_gb_card_renders_the_sizes_a_12_gb_card_does(host, monkeypatch, size):
    _pc(host)
    assert _render(monkeypatch, size) == [(ON_CARD, LARGER[size])]


@pytest.mark.parametrize("size", [(1344, 768, 124), (864, 480, 345)])
def test_the_12_gb_card_in_the_same_pc_keeps_its_blocks(host, monkeypatch, size):
    """Passes without the lower price, so nothing changes."""
    _pc(host, total_gb = 32.25, ram_gb = 31.0)
    monkeypatch.setattr(_Residency, "budgeted_pins", True)
    blocks = 1 if size == (1344, 768, 124) else 0
    assert _render(monkeypatch, size, card_gb = 12.0, on_card = 5) == [(5, blocks)]


@pytest.mark.parametrize(
    "size, blocks", [((864, 480, 124), 15), ((960, 544, 124), 14), ((1024, 768, 124), 11)]
)
def test_clips_that_render_today_keep_their_blocks(host, monkeypatch, size, blocks):
    _pc(host)
    assert _render(monkeypatch, size) == [(ON_CARD, blocks)]


@pytest.mark.parametrize("size, blocks", [((1024, 768, 124), 11), ((864, 480, 243), 11)])
def test_a_first_fit_keeps_the_blocks_of_a_clip_that_renders_today(host, monkeypatch, size, blocks):
    """What the plan gives back is only known after the fit."""
    _pc(host)
    assert _render(monkeypatch, size, on_card = 0, given_back = False) == [(0, blocks)]


def test_a_first_fit_makes_room_for_a_larger_clip_too(host, monkeypatch):
    _pc(host)
    size = (1344, 768, 124)
    assert _render(monkeypatch, size, on_card = 0, given_back = False) == [(0, 9), (9, 15)]


def test_a_refusal_after_a_long_clip_moves_no_block_up(host, monkeypatch):
    _pc(host)
    assert "GB available system RAM" in _render(monkeypatch, (1344, 768, 243), on_card = 5)


@pytest.mark.parametrize("size", [(1344, 768, 243), (1344, 768, 345)])
def test_a_24_gb_card_plans_as_before(host, monkeypatch, size):
    _pc(host, ram_gb = 26.0)
    assert "GB available system RAM" in _render(monkeypatch, size, card_gb = 24.8, on_card = 50)


@pytest.mark.parametrize("size, asked", [((864, 480, 124), 0), ((1344, 768, 124), 1)])
def test_the_encode_session_is_asked_once_and_not_for_the_default_clip(
    host, monkeypatch, size, asked
):
    from core.inference import video_stream_encode as vse

    made = []
    real = vse.H3StreamEncode
    monkeypatch.setattr(
        vse, "H3StreamEncode", lambda *a, **k: made.append(real(*a, **k)) or made[-1]
    )
    _pc(host)
    assert _render(monkeypatch, size) == [(ON_CARD, 15)]
    assert len(made) == asked
    assert not any(os.path.exists(session.path) for session in made)


def test_a_pc_with_64_gb_plans_as_before(host, monkeypatch):
    _pc(host, total_gb = 67.4, ram_gb = 50.0)
    assert _render(monkeypatch, (1344, 768, 124)) == [(ON_CARD, 9)]


def test_with_too_little_ram_the_refusal_names_what_closing_programs_must_free(host, monkeypatch):
    _pc(host, ram_gb = 27.5)
    message = _render(monkeypatch, (1344, 768, 124))
    assert "needs about 29 GB available system RAM" in message


@pytest.mark.parametrize(
    "size, fits",
    [
        ((1344, 768, 243), "A clip of 5 s at 1344x768 fits."),
        ((960, 544, 345), "A clip of 10 s at 960x544 fits."),
        ((768, 1344, 243), "A clip of 5 s at 768x1344 fits."),
    ],
)
def test_a_clip_that_is_still_refused_names_one_that_renders(host, monkeypatch, size, fits):
    _pc(host)
    message = _render(monkeypatch, size)
    assert "GB available system RAM" in message
    assert message.endswith(f"GB is available. {fits}")
    seconds, width, height = (int(n) for n in re.findall(r"\d+", fits))
    frames = {5: 124, 10: 243}[seconds]
    assert len(_render(monkeypatch, (width, height, frames))) == 1


def test_the_default_size_is_named_when_no_shorter_clip_fits(host, monkeypatch):
    _pc(host, ram_gb = 27.9)
    monkeypatch.setattr(
        vmh3, "h3_gguf_host_advice", lambda room: " Load the GGUF artifact instead."
    )
    message = _render(monkeypatch, (768, 1344, 124))
    assert message.endswith(" A clip of 5 s at 480x864 fits. Or load the GGUF artifact instead.")
    assert _render(monkeypatch, (480, 864, 124))


def test_no_clip_is_named_when_none_fits(host, monkeypatch):
    _pc(host, ram_gb = 18.0)
    message = _render(monkeypatch, (1344, 768, 243))
    assert "GB available system RAM" in message and " fits." not in message


@pytest.mark.parametrize(
    "case", ["whole-clip decode", "decode switch", "RAM switch", "AMD", "Windows", "WSL2"]
)
def test_elsewhere_the_refusal_stays(host, monkeypatch, case):
    _pc(host)
    if case == "decode switch":
        monkeypatch.setenv(FLOOR, "0")
    if case == "RAM switch":
        monkeypatch.setenv(vmh3.H3_HOST_RELEASED_SET_ENV, "0")
    monkeypatch.setattr(diffusion_memory, "_torch_is_rocm", lambda torch: case == "AMD")
    monkeypatch.setattr(platform, "system", lambda: "Windows" if case == "Windows" else "Linux")
    monkeypatch.setattr(path_utils, "_is_wsl", lambda: case == "WSL2")
    message = _render(monkeypatch, (1344, 768, 124), streams = case != "whole-clip decode")
    assert "GB available system RAM" in message
    assert "about 29 GB" not in message


def test_references_and_batches_get_no_lower_price(host, monkeypatch):
    _pc(host)
    monkeypatch.setattr(v, "_h3_vae_device_gb", lambda pipe: VAES_GB)
    monkeypatch.setattr(v, "h3_decode_streams_to_host", lambda pipe, fps: True)
    monkeypatch.setattr(hardware, "trusted_mem_get_info", lambda *a, **k: (16 * GB, 16 * GB))
    state = types.SimpleNamespace(pipe = object(), device = "cuda", family = None)
    refs = vmh3.MiniMaxH3References(images = (object(),))
    price = functools.partial(
        v._h3_sink_decode_vae_gb, state, 24, below_gib = vmh3.H3_SMALL_HOST_CLIP_GPU_GIB
    )
    assert price() == VAES_GB
    assert price(references = refs) is None
    assert price(rows = 2) is None
    assert v._h3_sink_decode_vae_gb(state, 24) is None
    fit = dict(width = 1344, height = 768, frames = 124)
    assert v._h3_small_host_clip_budget(state, None, lambda: None, **fit) == 0


def test_the_price_of_a_larger_clip_covers_the_peaks_measured_on_a_12_gb_card():
    """Whole-card MiB on an RTX 3080 Ti, no block on the card, decode included."""
    from core.inference.video_minimax_h3_residency import h3_phase_need_gb
    for size, peak_mib in {(1344, 768, 124): 7552, (864, 480, 345): 7472}.items():
        need = h3_phase_need_gb(*size, te_streamed_gb = 3.0, sink_vae_gb = VAES_GB)
        assert need > peak_mib * 2**20 / 1e9 + 1.0


@pytest.mark.parametrize("size", [(864, 480, 124), (1344, 768, 124)])
def test_other_programs_on_a_windows_card_never_refuse_a_clip(host, monkeypatch, size):
    _pc(host)
    assert isinstance(_render(monkeypatch, size, card_gb = 5.0, on_card = 0), str)
    monkeypatch.setattr(hardware, "other_programs_bytes", lambda *_a: int((CARD_GB - 5.0) * GB))
    assert isinstance(_render(monkeypatch, size, card_gb = 5.0, on_card = 0), list)
