# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import platform
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(__file__))

torch = pytest.importorskip("torch")
pytest.importorskip("av")

import utils.paths.path_utils as path_utils  # noqa: E402
from core.inference import video as vid  # noqa: E402
from core.inference import video_minimax_h3 as h3  # noqa: E402
from core.inference import video_minimax_h3_residency as res  # noqa: E402
from core.inference import video_minimax_h3_vae as h3_vae  # noqa: E402

# After video: it hides an unusable xFormers before diffusers looks for it.
diffusers = pytest.importorskip("diffusers")

FLOOR = "UNSLOTH_H3_SINK_DECODE_FLOOR"
ROW_12GB = "UNSLOTH_H3_DIFFUSERS_12GB_TIER"
SINK = "UNSLOTH_H3_VAE_U8_SINK"
# Built int8 VAEs: video 4.00 + audio 0.61 GB.
VAES_GB = 4.61
RTX_3070_FREE_GB = 8.0
# Whole-card peak GB with no block resident, per (width, height, frames).
MEASURED = {(960, 544, 124): 6.88, (1344, 768, 124): 7.60, (1344, 768, 260): 11.80}


class _PastTheGuard(Exception):
    pass


@pytest.fixture(autouse = True)
def _linux(monkeypatch):
    for name in (FLOOR, ROW_12GB, SINK, "UNSLOTH_H3_DIFFUSERS_WIDE_TIERS"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(path_utils, "_is_wsl", lambda: False)


def _run_on(monkeypatch, system):
    if system == "WSL2":
        monkeypatch.setattr(path_utils, "_is_wsl", lambda: True)
    else:
        monkeypatch.setattr(platform, "system", lambda: system)


def _offered(
    gpu_gib,
    ram_gib,
    nvidia = True,
    name = "NVIDIA GeForce RTX 4060",
):
    import main
    with pytest.MonkeyPatch.context() as m:
        m.setattr(main, "_nvidia_backend", lambda: nvidia)
        rows = main._diffusers_offload_tiers({"devices": [{"name": name}]})["minimaxai/minimax-h3"]
    return any(gpu_gib >= r["gpu_gb"] and ram_gib >= r["system_ram_gb"] for r in rows)


@pytest.mark.parametrize("card_mib", [8188, 8192, 10240, 12227])
def test_the_int8_row_is_offered_in_a_64_gb_pc(card_mib):
    assert _offered(card_mib / 1024, 54.0)


@pytest.mark.parametrize(
    "gpu_gib, ram_gib, nvidia, name",
    [
        (8.0, 25.0, True, "NVIDIA GeForce RTX 4060"),
        (6.0, 54.0, True, "NVIDIA GeForce RTX 2060"),
        (8.0, 54.0, False, "AMD Radeon RX 7600"),
        (8.0, 54.0, True, "NVIDIA GeForce RTX 4060 Laptop GPU"),
    ],
)
def test_the_others_keep_the_gguf(gpu_gib, ram_gib, nvidia, name):
    assert not _offered(gpu_gib, ram_gib, nvidia, name)


def test_the_switch_hides_the_row_and_keeps_the_12_gb_one(monkeypatch):
    monkeypatch.setenv(FLOOR, "0")
    assert not _offered(8.0, 54.0)
    assert _offered(12.0, 54.0)


def _switches():
    from core.inference import video_encode, video_frames, video_nvenc, video_stream_encode
    return [
        (SINK, "0"),
        (video_stream_encode.STREAM_ENCODE_ENV, "0"),
        (video_encode.FRAME_THREADS_ENV, "0"),
        (video_frames.NONFINITE_CHECK_ENV, "0"),
        (video_nvenc.ENCODER_ENV, "nvenc"),
    ]


@pytest.mark.parametrize("name, value", _switches())
def test_a_switch_that_stops_the_streamed_decode_hides_the_row_too(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    assert not _offered(8.0, 54.0)
    assert _offered(12.0, 54.0)
    assert not _render(monkeypatch, RTX_3070_FREE_GB, 864, 480, 124)[0]


@pytest.mark.parametrize("system", ["Windows", "WSL2"])
def test_windows_and_wsl_keep_their_rows(monkeypatch, system):
    _run_on(monkeypatch, system)
    monkeypatch.setenv(ROW_12GB, "1")
    assert not _offered(8.0, 54.0)
    assert _offered(12.0, 54.0)


@pytest.mark.parametrize("shape", sorted(MEASURED))
def test_the_price_covers_the_measured_peaks(shape):
    need = res.h3_phase_need_gb(
        *shape, te_streamed_gb = 3.0, fragmentation = False, top_gb = 0.81, sink_vae_gb = VAES_GB
    )
    assert MEASURED[shape] <= need <= MEASURED[shape] + 0.6


def test_vaes_that_were_not_quantised_never_raise_the_price():
    kw = dict(te_streamed_gb = 3.0, fragmentation = False, top_gb = 1.0)
    full = res.h3_phase_need_gb(864, 480, 124, **kw)
    assert res.h3_phase_need_gb(864, 480, 124, sink_vae_gb = 40.0, **kw) == full
    assert res.h3_phase_need_gb(864, 480, 124, sink_vae_gb = VAES_GB, **kw) < full


class _Residency:
    top_bytes = 810_000_000
    released_bytes = 0

    def __init__(self):
        self.fits: list = []

    def resident_bytes(self):
        return 0

    def device_bytes(self):
        return 0

    def planned_release_bytes(self, _budget):
        return 0

    def fit(self, budget, **_kwargs):
        self.fits.append(int(budget))


def _vae():
    return diffusers.AutoencoderKLMiniMaxH3(
        block_out_channels = (16, 32),
        layers_per_block = 1,
        spatial_downsample_factors = (2, 2),
        temporal_downsample_factors = (2, 1),
        norm_num_groups = 8,
        latent_channels = 8,
        decoder_num_layers = 1,
        decoder_num_attention_heads = 2,
        decoder_attention_head_dim = 16,
        decoder_num_register_tokens = 2,
        decoder_ffn_mult = 2,
        clip_length = 9,
        token_drop = 1,
    ).eval()


def _render(
    monkeypatch,
    free_gb,
    width,
    height,
    frames,
    card_mib = 8192,
    pictures = None,
    **request,
):
    """Runs generate up to the host-RAM check, which follows the VRAM refusal."""
    from diffusers.video_processor import VideoProcessor

    from utils import hardware

    vae = _vae()
    # The installed diffusers' stock decode loop counts as the known one.
    monkeypatch.setitem(h3_vae._DECODE_LOOP_KNOWN, type(vae), True)
    monkeypatch.setattr(vid, "_h3_vae_device_gb", lambda pipe: VAES_GB)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a, **k: 0)
    free = int(free_gb * 1e9)
    monkeypatch.setattr(hardware, "trusted_mem_get_info", lambda *a, **k: (free, card_mib << 20))
    monkeypatch.setattr(vid, "_user_reserve_bytes", lambda *a, **k: 0)
    monkeypatch.setattr(
        "core.inference.diffusion_memory._user_budget_reserve_mib", lambda *a, **k: 0
    )
    monkeypatch.setattr("core.inference.diffusion_memory.cuda_reusable_cache_bytes", lambda *a: 0)

    def past(*_a, **_k):
        raise _PastTheGuard

    monkeypatch.setattr(h3, "h3_host_ram_shortfall", past)
    residency = _Residency()
    backend = vid.VideoBackend()
    backend._state = vid._VideoLoadState(
        pipe = types.SimpleNamespace(
            vae = vae,
            video_processor = VideoProcessor(vae_scale_factor = 4),
            pixel_mean = (0.5, 0.5, 0.5),
            pixel_std = (0.5, 0.5, 0.5),
            audio_sampling_rate = 48_000,
            _execution_device = torch.device("cuda"),
        ),
        family = vid.detect_video_family("minimax-h3"),
        repo_id = "MiniMaxAI/MiniMax-H3",
        base_repo = "MiniMaxAI/MiniMax-H3",
        device = "cuda",
        dtype = "bfloat16",
        kind = "pipeline",
        transformer_quant = "int8",
        text_encoder_quant = "int8",
        denoiser_streamed = True,
        te_streamed = True,
        h3_residency = residency,
        h3_task = "ref2va" if pictures else "fl2va",
    )
    try:
        backend.generate(
            prompt = "a dog",
            width = width,
            height = height,
            num_frames = frames,
            reference_images = pictures,
            **request,
        )
    except _PastTheGuard:
        return True, residency
    except RuntimeError as exc:
        assert "MiniMax-H3 needs about" in str(exc), exc
        return False, residency
    raise AssertionError("the render reached neither check")


@pytest.mark.parametrize("shape", [(864, 480, 124), (960, 544, 124), (864, 480, 243)])
def test_an_8_gb_card_renders_the_default_clip(monkeypatch, shape):
    admitted, residency = _render(monkeypatch, RTX_3070_FREE_GB, *shape)
    assert admitted
    assert residency.fits == [0]


def test_with_a_desktop_on_the_card_too(monkeypatch):
    assert _render(monkeypatch, 7.2, 864, 480, 124)[0]


def test_a_clip_whose_steps_do_not_fit_is_still_refused(monkeypatch):
    assert not _render(monkeypatch, RTX_3070_FREE_GB, 1344, 768, 243)[0]
    assert not _render(monkeypatch, 6.0, 864, 480, 124)[0]


@pytest.mark.parametrize("card_mib, admitted", [(10240, True), (11264, True), (12227, False)])
def test_cards_from_12_gb_on_keep_the_full_price(monkeypatch, card_mib, admitted):
    assert _render(monkeypatch, 10.0, 960, 544, 243, card_mib)[0] is admitted


@pytest.mark.parametrize("fails", [False, True])
def test_asking_the_encode_session_leaves_nothing_behind(monkeypatch, fails):
    from core.inference import video_stream_encode as vse

    made = []
    real = vse.H3StreamEncode

    def build(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]

    def ready(*_args):
        if fails:
            raise RuntimeError("probe")
        return True

    monkeypatch.setattr(vse, "H3StreamEncode", build)
    monkeypatch.setattr(vse, "_h3_sink_ready", ready)
    assert _render(monkeypatch, RTX_3070_FREE_GB, 864, 480, 124)[0] is not fails
    assert len(made) == 1
    assert not os.path.exists(made[0].path)
    assert made[0]._thread is None and made[0]._container is None


def test_with_the_floor_switch_off_the_refusal_stands(monkeypatch):
    monkeypatch.setenv(FLOOR, "0")
    assert not _render(monkeypatch, RTX_3070_FREE_GB, 864, 480, 124)[0]


@pytest.mark.parametrize("system", ["Windows", "WSL2"])
def test_windows_and_wsl_keep_the_refusal(monkeypatch, system):
    _run_on(monkeypatch, system)
    assert not _render(monkeypatch, RTX_3070_FREE_GB, 864, 480, 124)[0]


def test_amd_keeps_the_refusal(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.2", raising = False)
    assert not _render(monkeypatch, RTX_3070_FREE_GB, 864, 480, 124)[0]


@pytest.mark.parametrize("picture", [(1280, 720), (1179, 2556), (1024, 1024)])
@pytest.mark.parametrize("size", [(864, 480), (480, 864)])
def test_one_reference_picture_with_the_default_clip(monkeypatch, size, picture):
    from test_video_h3_portrait_canvas import _picture

    pictures = [_picture(*picture)]
    admitted, residency = _render(monkeypatch, 7.9, *size, 124, pictures = pictures)
    assert admitted and residency.fits == [0]
    assert not _render(monkeypatch, 6.0, *size, 124, pictures = pictures)[0]
    monkeypatch.setenv(FLOOR, "0")
    assert not _render(monkeypatch, 7.9, *size, 124, pictures = pictures)[0]


@pytest.mark.parametrize(
    "width,height,frames,count",
    [(864, 480, 124, 2), (960, 544, 124, 1), (864, 480, 243, 1)],
)
def test_more_references_or_larger_clips_keep_the_full_price(
    monkeypatch, width, height, frames, count
):
    from test_video_h3_portrait_canvas import _picture
    pictures = [_picture(640, 384)] * count
    assert not _render(monkeypatch, 7.9, width, height, frames, pictures = pictures)[0]


def test_a_reference_picture_kept_at_its_full_size_keeps_the_full_price(monkeypatch):
    from test_video_h3_portrait_canvas import _picture

    pictures = [_picture(1280, 720)]
    fits = dict(pictures = pictures, reference_image_size = "max")
    assert not _render(monkeypatch, 7.9, 864, 480, 124, **fits)[0]


def test_only_the_measured_reference_case_gets_the_lower_price(monkeypatch):
    from core.inference import diffusion_memory
    from utils import hardware

    card = {"mib": 8192, "rocm": False}
    monkeypatch.setattr(vid, "_h3_vae_device_gb", lambda pipe: VAES_GB)
    monkeypatch.setattr(vid, "h3_decode_streams_to_host", lambda pipe, fps: True)
    monkeypatch.setattr(hardware, "trusted_mem_get_info", lambda *a, **k: (0, card["mib"] << 20))
    monkeypatch.setattr(diffusion_memory, "_torch_is_rocm", lambda torch: card["rocm"])
    picture = types.SimpleNamespace(size = (864, 480))
    loaded = dict(transformer_quant = "int8", denoiser_streamed = True, te_streamed = True)

    def price(
        refs = None,
        below_gib = None,
        **state,
    ):
        return vid._h3_sink_decode_vae_gb(
            types.SimpleNamespace(
                pipe = object(),
                device = "cuda",
                family = vid.detect_video_family("minimax-h3"),
                **{**loaded, **state},
            ),
            24,
            references = h3.MiniMaxH3References(**{"images": (picture,), **(refs or {})}),
            clip = (864, 480, 124),
            below_gib = below_gib,
        )

    assert price() == VAES_GB
    assert price(refs = {"videos": (object(),)}) is None
    assert price(refs = {"audios": (object(),)}) is None
    assert price(below_gib = h3.H3_SMALL_HOST_CLIP_GPU_GIB) is None
    assert price(transformer_quant = None) is None
    assert price(denoiser_streamed = False) is None
    assert price(te_streamed = False) is None
    for card["mib"], expected in ((6144, None), (10240, VAES_GB), (12288, None)):
        assert price() == expected
    card.update(mib = 8192, rocm = True)
    assert price() is None


def test_references_and_batches_keep_the_full_price():
    state = types.SimpleNamespace(pipe = object())
    refs = h3.MiniMaxH3References(images = (object(),))
    assert vid._h3_sink_decode_vae_gb(state, 24, references = refs) is None
    assert vid._h3_sink_decode_vae_gb(state, 24, rows = 2) is None
