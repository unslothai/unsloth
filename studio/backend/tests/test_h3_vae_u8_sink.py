# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 uint8 sink decode: the session's frames equal the full-clip export, no whole clip is built, and the
kill switch restores the full-clip path."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("av")
diffusers = pytest.importorskip("diffusers")

try:
    from diffusers.video_processor import VideoProcessor  # noqa: E402
except (ImportError, RuntimeError) as exc:
    pytest.skip(f"diffusers is not importable here: {type(exc).__name__}", allow_module_level = True)

from core.inference import video_stream_encode as vse  # noqa: E402
from core.inference.video_frames import NonFiniteFramesError, uint8_video_frames  # noqa: E402

_RATE = 16000
_PIXEL = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
SINK_ENV = "UNSLOTH_H3_VAE_U8_SINK"


@pytest.fixture(autouse = True)
def _few_threads(monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(min(4, threads))
    monkeypatch.delenv(SINK_ENV, raising = False)
    yield
    torch.set_num_threads(threads)


def _vae(clip_length = 9, token_drop = 1):
    cls = getattr(diffusers, "AutoencoderKLMiniMaxH3", None)
    if cls is None:
        pytest.skip("diffusers without AutoencoderKLMiniMaxH3")
    torch.manual_seed(0)
    vae = cls(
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
        clip_length = clip_length,
        token_drop = token_drop,
    ).eval()
    vae.tile_sample_min_height = vae.tile_sample_min_width = 16
    vae.tile_sample_min_overlap_height = vae.tile_sample_min_overlap_width = 4
    return vae


class _Pipe:
    """MiniMaxH3VideoDecodeStep's tail: decode, ImageNet denormalise, postprocess_video (pil, Studio's default)."""

    pixel_mean, pixel_std = _PIXEL
    audio_sampling_rate = _RATE

    def __init__(self, vae):
        self.vae = vae
        self.video_processor = VideoProcessor(vae_scale_factor = 16, do_normalize = False)
        self.decoded = []

    def __call__(self, z):
        video = self.vae.decode(z, return_dict = False)[0]
        self.decoded.append(tuple(video.shape))
        mean = torch.tensor(self.pixel_mean, device = video.device).view(1, -1, 1, 1, 1)
        std = torch.tensor(self.pixel_std, device = video.device).view(1, -1, 1, 1, 1)
        video = (video.float() * std + mean).clamp(0, 1)
        return self.video_processor.postprocess_video(video, output_type = "pil")[0]


def _latents(frames, seed = 1):
    torch.manual_seed(seed)
    return torch.randn(1, 8, frames, 4, 6)


def _reference(pipe, z):
    with torch.inference_mode(), uint8_video_frames(pipe):
        return pipe(z)


def _open(pipe):
    return vse.H3StreamEncode(
        pipe.vae,
        pipe.video_processor,
        8,
        audio_sample_rate = _RATE,
        pixel_mean = pipe.pixel_mean,
        pixel_std = pipe.pixel_std,
        sink = True,
    )


def test_open_h3_stream_encode_opens_a_sink(monkeypatch):
    pipe = _Pipe(_vae())
    pipe._execution_device = "cuda"
    seen = {}

    class _Session:
        def __init__(self, *args, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(vse, "H3StreamEncode", _Session)
    assert isinstance(vse.open_h3_stream_encode(pipe, 8, engage = True), _Session)
    assert seen["sink"] is True


def _render(pipe, session, z):
    with torch.inference_mode(), uint8_video_frames(pipe), session.hooks():
        return pipe(z)


@pytest.mark.parametrize("clip_length,token_drop", [(9, 1), (17, 3)])
@pytest.mark.parametrize("latent_frames", [7, 9, 12, 14, 20])
def test_sink_frames_equal_the_full_clip_export(clip_length, token_drop, latent_frames):
    from core.inference.video_minimax_h3_vae import h3_sink_frames

    pipe = _Pipe(_vae(clip_length, token_drop))
    z = _latents(latent_frames)
    reference = _reference(pipe, z)
    session = _open(pipe)
    frames = _render(pipe, session, z)
    # the decode handed the pipeline an empty placeholder: no float clip of the whole video was built
    assert pipe.decoded[-1][-1] == 0 and pipe.decoded[-1][2] == len(reference)
    assert session.sink_passes == 1
    assert h3_sink_frames(pipe.vae, latent_frames) == len(reference)
    assert frames.dtype == torch.uint8 and torch.equal(frames, reference)
    # the streamed file is the sink's own frames: every frame streamed, the tail included
    assert sum(chunk.frames for chunk in session.chunks) == len(frames)
    audio = (torch.rand(2, _RATE * len(frames) // 8) * 2 - 1) * 0.5
    data = session.take(frames, 8, audio, _RATE)
    assert data is not None, vse.STATS["last"]
    assert vse._mp4_frame_count(data, frames.shape[1:3]) == len(frames)
    assert "_decode" not in vars(pipe.vae) and "postprocess_video" not in vars(pipe.video_processor)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason = "the side-stream / pinned copy path needs CUDA"
)
@pytest.mark.parametrize("latent_frames", [9, 20])
def test_cuda_sink_frames_equal_the_full_clip_export(latent_frames):
    pipe = _Pipe(_vae().to("cuda"))
    z = _latents(latent_frames).to("cuda")
    reference = _reference(pipe, z)
    session = _open(pipe)
    frames = _render(pipe, session, z)
    assert pipe.decoded[-1][-1] == 0 and session.sink_passes == 1
    assert frames.device.type == "cpu" and torch.equal(frames, reference.cpu())
    audio = (torch.rand(2, _RATE * len(frames) // 8) * 2 - 1) * 0.5
    data = session.take(frames, 8, audio, _RATE)
    assert data is not None, vse.STATS["last"]
    assert vse._mp4_frame_count(data, frames.shape[1:3]) == len(frames)


def test_kill_switch_restores_the_full_clip_path(monkeypatch):
    monkeypatch.setenv(SINK_ENV, "0")
    pipe = _Pipe(_vae())
    z = _latents(14)
    reference = _reference(pipe, z)
    session = _open(pipe)
    frames = _render(pipe, session, z)
    # today's path: the decode returns the whole clip, the stream replays it passively
    assert pipe.decoded[-1][-1] > 0 and session.sink_passes == 0
    assert torch.equal(frames, reference)
    streamed = sum(chunk.frames for chunk in session.chunks)
    assert 0 < streamed < len(frames)
    assert (
        session.take(frames, 8, (torch.rand(2, _RATE * len(frames) // 8) - 0.5), _RATE) is not None
    )


def test_a_layered_decode_keeps_the_full_clip_path():
    pipe = _Pipe(_vae())
    vae = pipe.vae
    stock = vae._decode
    # a Sol decoder or an OOM ladder layered on _decode: the sink must not bypass it
    vae._decode = lambda z, *a, **k: stock(z, *a, **k)
    z = _latents(14)
    reference = _reference(pipe, z)
    session = _open(pipe)
    frames = _render(pipe, session, z)
    assert pipe.decoded[-1][-1] > 0 and session.sink_passes == 0
    assert torch.equal(frames, reference)


def test_a_restarted_decode_keeps_the_last_pass_frames():
    pipe = _Pipe(_vae())
    vae = pipe.vae
    z = _latents(14)
    reference = _reference(pipe, z)
    session = _open(pipe)
    stock_decode = type(vae).decode

    def retried(
        self,
        z,
        return_dict = True,
    ):
        # an OOM retry: a second _decode pass inside one outermost decode
        self._decode(z)
        return (self._decode(z),)

    vae.decode = retried.__get__(vae)
    try:
        frames = _render(pipe, session, z)
    finally:
        del vae.decode
    assert stock_decode is type(vae).decode
    assert session.sink_passes == 2 and torch.equal(frames, reference)
    # the streamed file is dropped, the frames are still exported
    assert session.take(frames, 8, (torch.rand(2, _RATE * len(frames) // 8) - 0.5), _RATE) is None
    assert vse.STATS["last"] == "decoder restarted"


def test_a_non_finite_chunk_is_refused():
    pipe = _Pipe(_vae())
    z = _latents(14)
    z[:, :, 9] = float("nan")
    session = _open(pipe)
    with pytest.raises(NonFiniteFramesError):
        _render(pipe, session, z)


def _refuse_thread_start(monkeypatch):
    import threading
    import types

    class _NoThread(threading.Thread):
        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(
        vse, "threading", types.SimpleNamespace(**{**vars(threading), "Thread": _NoThread})
    )


def test_a_refused_encoder_thread_keeps_the_sink_decode(monkeypatch):
    pipe = _Pipe(_vae())
    z = _latents(14)
    reference = _reference(pipe, z)
    session = _open(pipe)
    _refuse_thread_start(monkeypatch)
    frames = _render(pipe, session, z)
    assert session.sink_passes == 1 and torch.equal(frames, reference)
    assert session.take(frames, 8, (torch.rand(2, _RATE * len(frames) // 8) - 0.5), _RATE) is None
    assert vse.STATS["last"] == "encoder start failed: RuntimeError"


def test_a_refused_encoder_thread_keeps_the_passive_stream_closable(monkeypatch):
    monkeypatch.setenv(SINK_ENV, "0")
    pipe = _Pipe(_vae())
    z = _latents(14)
    reference = _reference(pipe, z)
    session = _open(pipe)
    _refuse_thread_start(monkeypatch)
    frames = _render(pipe, session, z)
    assert session.sink_passes == 0 and torch.equal(frames, reference)
    assert session.take(frames, 8, (torch.rand(2, _RATE * len(frames) // 8) - 0.5), _RATE) is None
    assert vse.STATS["last"] == "encoder start failed: RuntimeError"


def test_a_refused_pin_keeps_the_pixel_constants(monkeypatch):
    pipe = _Pipe(_vae())
    session = _open(pipe)
    cuda = torch.device("cuda")
    real_to = torch.Tensor.to

    def refuse_pin(self, *args, **kwargs):
        raise RuntimeError("host pin refused")

    def to(self, *args, **kwargs):
        # this host has no CUDA: the copy to the card is the identity
        if args and args[0] == cuda:
            return self
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(vse, "host_pinning_allowed", lambda device: True)
    monkeypatch.setattr(torch.Tensor, "pin_memory", refuse_pin)
    monkeypatch.setattr(torch.Tensor, "to", to)
    mean, std = session._pixel_tensors(cuda)
    monkeypatch.undo()
    assert mean.flatten().tolist() == pytest.approx(list(_PIXEL[0]))
    assert std.flatten().tolist() == pytest.approx(list(_PIXEL[1]))
    session.close()


@pytest.mark.parametrize("stream", ["sink", "passive", "none"])
@pytest.mark.parametrize("at", ["first", "last"])
def test_a_stop_between_chunks_ends_the_decode(monkeypatch, stream, at):
    import contextlib
    import os

    from core.inference.video import _h3_decode_stop

    if stream != "sink":
        monkeypatch.setenv(SINK_ENV, "0")
    pipe = _Pipe(_vae())
    vae = pipe.vae
    z = _latents(20)
    reference = _reference(pipe, z)
    calls = []
    vae.decoder.register_forward_pre_hook(lambda *_: calls.append(1))
    seen = []
    with torch.inference_mode(), uint8_video_frames(pipe), _open(pipe).hooks():
        with _h3_decode_stop(pipe, lambda: seen.append(len(calls))):
            pipe(z)
    # checked before and after every clip: the decoder calls each clip took
    boundaries = sorted(set(seen))
    assert boundaries[0] == 0 and len(boundaries) > 3
    stop_at = boundaries[1] if at == "first" else boundaries[-1]

    class _Stopped(Exception):
        pass

    def check_cancel():
        if len(calls) >= stop_at:
            raise _Stopped()

    calls.clear()
    session = _open(pipe)
    hooks = session.hooks() if stream != "none" else contextlib.nullcontext()
    with pytest.raises(_Stopped):
        with torch.inference_mode(), uint8_video_frames(pipe), hooks:
            with _h3_decode_stop(pipe, check_cancel):
                pipe(z)
    # no decoder call after the Stop, and the stream file is gone
    assert len(calls) == stop_at
    if stream != "none":
        assert not os.path.exists(session.path)
    else:
        session.close()
    assert "_decode_clip" not in vars(vae) and "_decode" not in vars(vae)
    # the next render through the same VAE is the full, unchanged clip
    assert torch.equal(_render(pipe, _open(pipe), z), reference)
