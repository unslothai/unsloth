# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import functools
import gc
import io
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
av = pytest.importorskip("av")
Image = pytest.importorskip("PIL.Image")

from core.inference import video_color, video_gallery, video_restyle  # noqa: E402
from core.inference import video_minimax_h3 as VM  # noqa: E402
from core.inference.video_color import HDR_TO_SDR_ENV, sdr_image  # noqa: E402
from core.inference.video_cosmos3 import decode_continuation_clip  # noqa: E402
from core.rag.media import _video_items  # noqa: E402

HLG, PQ = 18, 16
# light in nits -> what Chrome 156 draws for a 10-bit VP9 clip of it (HLG, PQ)
_CHART = (
    ((43.8, 43.8, 43.8), (92, 92, 92), (92, 92, 92)),
    ((203, 203, 203), (187, 187, 187), (187, 187, 187)),
    ((400, 400, 400), (222, 222, 222), (222, 222, 222)),
    ((1000, 1000, 1000), (254, 254, 254), (254, 254, 254)),
    ((137.8, 97.6, 61.0), (166, 131, 103), (165, 130, 101)),
)
_BAND, _WIDTH = 32, 320
_HEIGHT = _BAND * len(_CHART)


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(HDR_TO_SDR_ENV, raising = False)
    monkeypatch.setattr(video_restyle, "fit_frame", lambda image, *a, **k: image)


def _signal(nits, transfer):
    light = np.asarray(nits, float)
    if transfer == PQ:
        p = (light / 10000) ** (2610 / 16384)
        return ((3424 / 4096 + 2413 / 128 * p) / (1 + 2392 / 128 * p)) ** (2523 / 32)
    scene = light / 1000
    scene = scene * (scene @ [0.2627, 0.6780, 0.0593]) ** (1 / 1.2 - 1)
    high = 0.17883277 * np.log(np.maximum(12 * scene - 0.28466892, 1e-9)) + 0.55991073
    return np.where(scene <= 1 / 12, np.sqrt(3 * scene), high)


def _clip(
    path,
    transfer,
    primaries = 9,
    codec = "libx264",
    audio = False,
):
    if codec not in av.codec.codecs_available:
        pytest.skip(f"no {codec} encoder")
    planes = [np.zeros((_HEIGHT, _WIDTH)), *(np.zeros((_HEIGHT // 2, _WIDTH // 2)) for _ in "uv")]
    for i, (nits, *_) in enumerate(_CHART):
        r, g, b = _signal(nits, transfer if transfer in (HLG, PQ) else HLG)
        y = 0.2627 * r + 0.6780 * g + 0.0593 * b
        for plane, value in zip(
            planes, (64 + 876 * y, 512 + 896 * (b - y) / 1.8814, 512 + 896 * (r - y) / 1.4746)
        ):
            band = len(plane) // len(_CHART)
            plane[i * band : (i + 1) * band] = round(value)
    options = {"crf": "4"}
    if codec == "libx265":
        options["x265-params"] = "log-level=error" + (":atc-sei=18" if transfer == 14 else "")
    with av.open(str(path), "w", format = "mp4") as out:
        stream = out.add_stream(codec, rate = 24, options = options)
        stream.width, stream.height, stream.pix_fmt = _WIDTH, _HEIGHT, "yuv420p10le"
        context = stream.codec_context
        context.colorspace, context.color_range = 9, 1
        context.color_primaries, context.color_trc = primaries, transfer
        sound = out.add_stream("aac", rate = 32000, layout = "stereo") if audio else None
        for _ in range(60):
            frame = av.VideoFrame(_WIDTH, _HEIGHT, "yuv420p10le")
            frame.colorspace, frame.color_range = 9, 1
            for target, plane in zip(frame.planes, planes):
                rows = np.zeros((target.height, target.line_size // 2), "<u2")
                rows[:, : plane.shape[1]] = plane
                target.update(rows.tobytes())
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
        if sound is not None:
            tone = av.AudioFrame.from_ndarray(
                np.full((2, 32000), 0.1, np.float32), format = "fltp", layout = "stereo"
            )
            tone.sample_rate = 32000
            out.mux(sound.encode(tone))
            out.mux(sound.encode())
    return path


def _training_frame(path):
    from core.training.diffusion_h3_clips import decode_clip
    return decode_clip(path, num_frames = 1, width = _WIDTH, height = _HEIGHT)[0][0]


_READERS = {
    "h3_reference": lambda p: VM.decode_h3_reference_video(p.read_bytes(), decode_audio = False)[0][
        0
    ],
    "restyle": lambda p: video_restyle.frames_from_video(p.read_bytes(), limit = 1)[0],
    "continuation": lambda p: decode_continuation_clip(
        p.read_bytes(), keep = "first", fps = 24, count = 1
    )[0],
    "h3_training": _training_frame,
    "rag": lambda p: Image.open(io.BytesIO(_video_items(str(p), "clip")[0].jpeg)),
    "thumbnail": lambda p: Image.open(io.BytesIO(video_gallery.first_frame_webp(p))),
}


def _pixels(image):
    return np.asarray(image.convert("RGB") if hasattr(image, "convert") else image).astype(int)


def _bands(image):
    rgb = _pixels(image)
    step = len(rgb) / len(_CHART)
    return np.stack([rgb[int((i + 0.5) * step), rgb.shape[1] // 2] for i in range(len(_CHART))])


@pytest.mark.parametrize("transfer,column", [(HLG, 1), (PQ, 2)])
@pytest.mark.parametrize("reader", _READERS)
def test_hdr_clips_are_read_in_the_colours_chrome_shows(tmp_path, reader, transfer, column):
    path = _clip(tmp_path / "c.mp4", transfer, audio = reader == "h3_training")
    expected = np.array([row[column] for row in _CHART])
    assert np.abs(_bands(_READERS[reader](path)) - expected).max() <= 6


def test_a_phone_hevc_clip(tmp_path):
    path = _clip(tmp_path / "c.mp4", HLG, codec = "libx265")
    expected = np.array([row[1] for row in _CHART])
    assert np.abs(_bands(_READERS["restyle"](path)) - expected).max() <= 6


@pytest.mark.parametrize("transfer,primaries", [(1, 1), (14, 9), (2, 2), (13, 1), (HLG, 12)])
@pytest.mark.parametrize("reader", _READERS)
def test_every_other_clip_keeps_its_pixels(tmp_path, monkeypatch, reader, transfer, primaries):
    path = _clip(tmp_path / "c.mp4", transfer, primaries, audio = reader == "h3_training")
    now = _pixels(_READERS[reader](path))
    monkeypatch.setenv(HDR_TO_SDR_ENV, "0")
    np.testing.assert_array_equal(now, _pixels(_READERS[reader](path)))


def test_cached_training_latents_follow_the_conversion(tmp_path, monkeypatch):
    from core.training.diffusion_h3_trainer import _h3_clip_key
    from core.training.diffusion_train_extras import PersistentConditioningCache

    cache = PersistentConditioningCache(str(tmp_path / "cache"), "h3", 256)

    def keys(transfer):
        path = _clip(tmp_path / "c.mp4", transfer)
        monkeypatch.delenv(HDR_TO_SDR_ENV, raising = False)
        now = _h3_clip_key(cache, path, 256, 256, 1, 1)
        monkeypatch.setenv(HDR_TO_SDR_ENV, "0")
        return now, _h3_clip_key(cache, path, 256, 256, 1, 1)

    for transfer in (HLG, PQ):
        now, flat = keys(transfer)
        assert now and flat and now != flat
    now, flat = keys(1)
    assert now and now == flat


def test_an_hlg_tag_in_the_frame_data_alone_is_converted_and_keyed(tmp_path):
    from core.training.diffusion_h3_trainer import _reading_key

    path = _clip(tmp_path / "c.mp4", 14, codec = "libx265")
    expected = np.array([row[1] for row in _CHART])
    assert np.abs(_bands(_READERS["restyle"](path)) - expected).max() <= 6
    assert _reading_key(path) == (f"sdr{HLG}",)


def _stream(transfer):
    return SimpleNamespace(codec_context = SimpleNamespace(color_trc = transfer, color_primaries = 9))


@pytest.mark.parametrize("transfer", [HLG, PQ])
def test_grey_ramps_stay_grey_and_never_step_back(transfer):
    ramp = np.arange(256, dtype = np.uint8)[None, :, None].repeat(40, 0).repeat(3, 2)
    out = _pixels(sdr_image(Image.fromarray(ramp), _stream(transfer)))
    assert np.ptp(out, axis = 2).max() == 0 and (out == out[:1]).all()
    assert np.diff(out[0, :, 0]).min() >= 0 and out[0, 0, 0] == 0 and out[0, -1, 0] == 255


def test_mixed_clips_and_threads_get_the_same_pixels_as_one_frame_alone():
    rng = np.random.default_rng(0)
    jobs = []
    for index in range(24):
        size = ((96, 64), (64, 96))[index // 4 % 2]
        image = Image.fromarray(rng.integers(0, 256, (*size, 3), dtype = "uint8"))
        jobs.append((image, _stream((HLG, PQ)[index // 2 % 2])))
    alone = []
    for job in jobs:
        video_color._idle_graph.clear()
        alone.append(sdr_image(*job).tobytes())
    assert [sdr_image(*job).tobytes() for job in jobs] == alone
    assert len(video_color._idle_graph) == 1
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda job: sdr_image(*job).tobytes(), jobs * 4)) == alone * 4


def test_a_stream_without_tags_is_left_alone():
    image = Image.new("RGB", (8, 8))
    assert sdr_image(image, SimpleNamespace()) is image


@pytest.mark.parametrize("reader", _READERS)
def test_an_ffmpeg_without_the_filter_reads_the_coded_values(tmp_path, monkeypatch, reader):
    from core.training.diffusion_h3_trainer import _reading_key

    path = _clip(tmp_path / "c.mp4", HLG, audio = reader == "h3_training")
    monkeypatch.setenv(HDR_TO_SDR_ENV, "0")
    coded = _pixels(_READERS[reader](path))
    monkeypatch.delenv(HDR_TO_SDR_ENV)
    assert _reading_key(path)

    def missing(*_args):
        raise ValueError("no filter 'haldclut'")

    probe = functools.lru_cache(video_color._can_convert.__wrapped__)
    monkeypatch.setattr(video_color, "_can_convert", probe)
    monkeypatch.setattr(video_color, "_hdr_graph", missing)
    video_color._idle_graph.clear()
    np.testing.assert_array_equal(_pixels(_READERS[reader](path)), coded)
    assert _reading_key(path) == ("rgb",)


def test_a_large_frame_is_not_kept_alive():
    sdr_image(Image.new("RGB", (64, 64)), _stream(HLG))
    assert len(video_color._idle_graph) == 1
    sdr_image(Image.new("RGB", (3840, 2160)), _stream(HLG))
    assert not video_color._idle_graph


def _live_graphs():
    return sum(issubclass(type(o), av.filter.Graph) for o in gc.get_objects())


@pytest.fixture
def _no_collector():
    video_color._idle_graph.clear()
    gc.collect()
    gc.disable()
    yield
    gc.enable()


def _hdr(index):
    sdr_image(Image.new("RGB", ((64, 48), (48, 64))[index % 2]), _stream(HLG))


def _h3_padding(index):
    VM.h3_video_frame_rgb(av.VideoFrame((50, 70)[index % 2], 32, "yuv420p"))


@pytest.mark.parametrize("use", [_hdr, _h3_padding])
def test_frames_of_changing_size_leave_no_filter_graph_behind(_no_collector, use):
    before = _live_graphs()
    for index in range(12):
        use(index)
    assert _live_graphs() <= before + 1


@pytest.mark.parametrize("filters", [["haldclut"], ["no such filter"]])
def test_a_graph_that_fails_is_not_left_behind(_no_collector, filters):
    before = _live_graphs()
    for _ in range(3):
        with pytest.raises(Exception), video_color.filter_graph() as graph:
            graph.add_buffer(width = 64, height = 48, format = "rgb24", time_base = 1)
            for name in filters:
                graph.add(name)
        del graph
    assert _live_graphs() == before


def test_a_gif_export_leaves_no_filter_graph_behind(tmp_path, _no_collector):
    if not video_gallery._gif_palette_supported():
        pytest.skip("no palette filters")
    path = _clip(tmp_path / "c.mp4", 1, 1)
    before = _live_graphs()
    assert video_gallery._transcode_gif(path).startswith(b"GIF8")
    assert _live_graphs() == before
