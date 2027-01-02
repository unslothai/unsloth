# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import errno
import hashlib
import json
import threading
from fractions import Fraction

import pytest

from core.inference import video_gallery
from utils.account_context import run_as

from .test_account_media_isolation import ALICE, BOB, _client, isolated  # noqa: F401

av = pytest.importorskip("av")
torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

URL = "/api/inference/video/gallery/join"
RATE = 48_000


def _meta(name, width, height, frames, fps, **more):
    return {
        "prompt": name,
        "width": width,
        "height": height,
        "num_frames": frames,
        "fps": round(fps),
        "duration_s": float(frames / fps),
        "steps": 1,
        "guidance": 1.0,
        "seed": 7,
        "model": "test/none",
        "created_at": "2026-01-01T00:00:00Z",
        **more,
    }


def _clip(
    tmp_path,
    name,
    *,
    frames = 33,
    size = (64, 48),
    fps = 24,
    sound = True,
    reference = False,
    **meta,
):
    pytest.importorskip("diffusers")
    from core.inference.video_encode import encode_x264

    width, height = size
    ramp = np.arange(width)[None, None, :, None] * 2 + np.arange(frames)[:, None, None, None] * 5
    pictures = np.broadcast_to(ramp + sum(map(ord, name)), (frames, height, width, 3)) % 256
    wave = None
    if sound:
        wave = torch.zeros(2, round(frames / fps * RATE))
        wave[:, RATE // 2 : RATE // 2 + 48] = 0.9
    raw = tmp_path / f"{name}.mp4"
    assert encode_x264(
        torch.from_numpy(pictures.astype(np.uint8)),
        fps,
        str(raw),
        wave,
        RATE if sound else None,
        reference = reference,
    )
    record = _meta(name, width, height, frames, fps, has_audio = sound, **meta)
    run_as(ALICE, video_gallery.save, raw, record, name)
    return name


def _cloud(
    tmp_path,
    name,
    *,
    codec = "libx264",
    pix_fmt = "yuv420p",
    rate = Fraction(24),
    clock = None,
    tone = False,
):
    raw = tmp_path / f"{name}.mp4"
    options = {"video_track_timescale": str(clock)} if clock else {}
    with av.open(str(raw), "w", options = options) as out:
        stream = out.add_stream(codec, rate = rate)
        stream.width, stream.height, stream.pix_fmt = 64, 48, pix_fmt
        if pix_fmt.endswith("10le"):
            context = stream.codec_context
            context.color_trc, context.color_primaries, context.colorspace = 16, 9, 9
        sound = out.add_stream("aac", rate = 44_100, layout = "mono") if tone else None
        for i in range(24):
            grey = np.full((48, 64, 3), i * 8, np.uint8)
            frame = av.VideoFrame.from_ndarray(grey, format = "rgb24").reformat(format = pix_fmt)
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
        if tone:
            wave = np.sin(np.arange(44_100) / 44_100 * 2 * np.pi * 440) * 0.125
            frame = av.AudioFrame.from_ndarray(wave[None].astype("f4"), "fltp", "mono")
            frame.sample_rate = 44_100
            for packet in [*sound.encode(frame), *sound.encode()]:
                out.mux(packet)
    record = _meta(name, 64, 48, 24, rate, steps = None, guidance = None, seed = None)
    run_as(ALICE, video_gallery.save, raw, record, name)
    return name


def _path(video_id):
    return run_as(ALICE, video_gallery.owned_video_path, video_id)


def _frames(video_id):
    with av.open(str(_path(video_id))) as clip:
        stream = clip.streams.video[0]
        return [
            (float(f.time), hashlib.md5(bytes(f.planes[0])).hexdigest())
            for f in clip.decode(stream)
        ], float(stream.duration * stream.time_base)


def _clicks(video_id):
    with av.open(str(_path(video_id))) as clip:
        frames = list(clip.decode(clip.streams.audio[0]))
    loud = np.abs(np.concatenate([f.to_ndarray() for f in frames], 1)[0]) > 0.3
    times = np.flatnonzero(loud) / RATE + float(frames[0].time)
    return [float(t) for t, before in zip(times, [-1, *times]) if t - before > 0.1]


def _join(ids, **body):
    with _client(ALICE) as client:
        return client.post(URL, json = {"clip_ids": ids, **body})


def test_matching_clips_keep_their_exact_pictures(tmp_path):
    ids = [_clip(tmp_path, name) for name in ("a", "b", "c")]
    plan = _join(ids, check = True).json()
    assert (plan["encodes"], plan["note"], plan["num_frames"]) == (False, None, 99)
    assert run_as(ALICE, lambda: len(video_gallery.list_videos())) == 3

    joined = _join(ids).json()
    assert joined["prompt"] == "Joined from 3 clips"
    assert joined["joined_from"] == ids
    assert (joined["num_frames"], joined["fps"], joined["duration_s"]) == (99, 24, 4.125)
    shown, seconds = _frames(joined["id"])
    assert [h for _, h in shown] == [h for name in ids for _, h in _frames(name)[0]]
    assert seconds == pytest.approx(99 / 24, abs = 1e-3)
    assert run_as(ALICE, lambda: len(video_gallery.list_videos())) == 4
    assert not list(_path("a").parent.glob(".join-*"))


def test_sound_does_not_drift_over_ten_continued_clips(tmp_path):
    ids = [
        _clip(tmp_path, f"k{i}", **({"continued_from": f"k{i - 1}"} if i else {}))
        for i in range(10)
    ]
    plan = _join(["k9"], with_previous = True, check = True).json()
    assert (plan["clip_ids"], plan["num_frames"]) == (ids, 10 * 32 + 1)
    joined = _join(["k9"], with_previous = True).json()
    shown, seconds = _frames(joined["id"])
    assert seconds == pytest.approx(321 / 24, abs = 1e-3)
    gaps = [b - a for (a, _), (b, _) in zip(shown, shown[1:])]
    assert len(shown) == 330 and sum(0 < gap < 1e-3 for gap in gaps) == 9
    assert _clicks(joined["id"]) == pytest.approx([0.5 + i * 32 / 24 for i in range(10)], abs = 1e-3)


def test_a_joined_clip_joins_again_without_encoding(tmp_path):
    _clip(tmp_path, "a")
    for before, name in (("a", "b"), ("b", "c"), ("c", "d")):
        _clip(tmp_path, name, continued_from = before)
    first = _join(["a", "b", "c"]).json()["id"]
    plan = _join([first, "d"], check = True).json()
    assert (plan["encodes"], plan["num_frames"], plan["fps"]) == (False, 4 * 32 + 1, 24)
    assert _frames(_join([first, "d"]).json()["id"])[1] == pytest.approx(129 / 24, abs = 1e-3)


def test_a_different_clip_is_named_and_fitted_to_the_first(tmp_path):
    _clip(tmp_path, "wide")
    _clip(tmp_path, "tall", frames = 17, size = (48, 64), fps = 16, sound = False)
    plan = _join(["wide", "tall"], check = True).json()
    assert plan["note"] == (
        "Clip 2 is 48 x 64 at 16 frames per second. "
        "It is fitted to clip 1: 64 x 48 at 24 frames per second."
    )
    joined = _join(["wide", "tall"]).json()
    frames = 33 + round(17 / 16 * 24)
    shown, seconds = _frames(joined["id"])
    assert (joined["width"], joined["height"], len(shown)) == (64, 48, frames)
    assert seconds == pytest.approx(frames / 24, abs = 1e-3)
    assert _clicks(joined["id"]) == pytest.approx([0.5], abs = 1e-3)


def test_other_encoder_settings_at_the_same_size_are_encoded_again(tmp_path):
    ids = [_clip(tmp_path, "a"), _clip(tmp_path, "b", reference = True)]
    plan = _join(ids, check = True).json()
    assert plan["encodes"] and "saved in different ways" in plan["note"]
    assert len(_frames(_join(ids).json()["id"])[0]) == 66


def test_a_silent_clip_can_come_before_one_with_sound(tmp_path):
    from core.inference import video_join

    ids = [_cloud(tmp_path, "a"), _cloud(tmp_path, "b", tone = True)]
    clips = run_as(ALICE, video_join.read_clips, ids)
    done = []
    joining = threading.Thread(
        target = lambda: done.append(run_as(ALICE, video_join.join, clips)), daemon = True
    )
    joining.start()
    joining.join(60)
    assert done and done[0]["has_audio"] is True
    with av.open(str(_path(done[0]["id"]))) as clip:
        wave = np.concatenate([f.to_ndarray() for f in clip.decode(audio = 0)], 1)[0]
    assert abs(wave[:40_000]).max() < 1e-4 and abs(wave[50_000:80_000]).max() > 0.1


def test_silent_clips_stay_silent(tmp_path):
    ids = [_clip(tmp_path, name, sound = False) for name in ("a", "b")]
    joined = _join(ids).json()
    assert joined["has_audio"] is False
    with av.open(str(_path(joined["id"]))) as clip:
        assert not clip.streams.audio


@pytest.mark.parametrize("rate", [Fraction(24_000, 1001), Fraction(30)])
def test_cloud_clips_keep_their_frame_rate(tmp_path, rate):
    ids = [_cloud(tmp_path, name, rate = rate) for name in ("a", "b")]
    joined = _join(ids).json()
    shown, seconds = _frames(joined["id"])
    assert len(shown) == 48 and seconds == pytest.approx(float(48 / rate), abs = 1e-3)
    assert _join([joined["id"], "a"], check = True).json()["encodes"] is False


@pytest.mark.parametrize("clocks", [(600, 600), (12288, 600), (600, 90000), (90000, 600)])
def test_clips_with_other_clocks_keep_their_times(tmp_path, clocks):
    first, second = (_cloud(tmp_path, name, clock = c) for name, c in zip("ab", clocks))
    record = _meta("c", 64, 48, 24, 24, continued_from = "a")
    run_as(ALICE, video_gallery.save, _path(second), record, "c")
    joined = _join([first, second]).json()["id"]
    shown, seconds = _frames(_join([joined, second]).json()["id"])
    assert [time for time, _ in shown] == pytest.approx([i / 24 for i in range(72)], abs = 2e-3)
    assert seconds == pytest.approx(3, abs = 2e-3)
    assert _join([joined, second], check = True).json()["encodes"] is False
    shown, seconds = _frames(_join([first, "c"]).json()["id"])
    times = [time for time, _ in shown]
    assert len(shown) == 48 and seconds == pytest.approx(47 / 24, abs = 2e-3)
    assert times == sorted(set(times)) and 0 < times[24] - times[23] < 2e-3


def test_hdr_clips_stay_hdr_together_and_become_sdr_beside_others(tmp_path):
    try:
        av.codec.Codec("libx265", "w")
    except Exception:
        pytest.skip("this PyAV build has no HEVC encoder")
    hdr = [_cloud(tmp_path, name, codec = "libx265", pix_fmt = "yuv420p10le") for name in "ab"]
    _clip(tmp_path, "plain", frames = 24)
    for ids, expected in ((hdr, ("yuv420p10le", 16)), (["plain", "a"], ("yuv420p", 13))):
        with av.open(str(_path(_join(ids).json()["id"]))) as clip:
            context = clip.streams.video[0].codec_context
            assert (context.pix_fmt, int(context.color_trc)) == expected


def test_refusals_name_the_clip(tmp_path):
    _clip(tmp_path, "a", sound = False)
    assert "at least two" in _join(["a"]).json()["detail"]
    gone = _join(["a", "gone"])
    assert (gone.status_code, "Clip 2 is no longer" in gone.json()["detail"]) == (400, True)
    assert _join([]).status_code == 422
    assert _join(["../a", "a"]).status_code == 422
    # A clip still being written has no record yet, so it counts as gone.
    folder = _path("a").parent
    (folder / "half.mp4").write_bytes(_path("a").read_bytes()[:900])
    assert "Clip 2 is no longer" in _join(["a", "half"]).json()["detail"]
    with _client(BOB) as client:
        other = client.post(URL, json = {"clip_ids": ["a", "a"]})
    assert (other.status_code, "no longer in your videos" in other.json()["detail"]) == (400, True)


def test_archived_clips_can_be_joined_and_the_result_is_not_archived(tmp_path):
    ids = [_clip(tmp_path, name, sound = False) for name in ("a", "b")]
    run_as(ALICE, lambda: video_gallery.set_flags("a", archived = True))
    joined = _join(ids).json()
    assert joined["joined_from"] == ids and joined["archived"] is False
    assert run_as(ALICE, video_gallery.get_record, "a")["archived"] is True


def test_a_chain_cannot_reach_another_account(tmp_path):
    _clip(tmp_path, "a", sound = False)
    raw = _path("a")
    record = _meta("mine", 64, 48, 33, 24, continued_from = "a")
    run_as(BOB, video_gallery.save, raw.read_bytes(), record, "mine")
    with _client(BOB) as client:
        plan = client.post(URL, json = {"clip_ids": ["mine"], "with_previous": True, "check": True})
    assert (plan.status_code, "at least two" in plan.json()["detail"]) == (400, True)


def test_the_hidden_frame_does_not_reach_an_export_or_the_next_clip(tmp_path):
    from core.inference.video_cosmos3 import decode_continuation_clip
    from core.inference.video_minimax_h3 import decode_h3_reference_video
    from core.inference.video_restyle import frames_from_video

    ids = [
        _clip(tmp_path, f"k{i}", **({"continued_from": f"k{i - 1}"} if i else {})) for i in range(3)
    ]
    path = _path(_join(ids).json()["id"])
    blob = path.read_bytes()
    assert len(frames_from_video(blob, limit = 400, fps = 24)) == 97
    assert len(decode_h3_reference_video(blob)[0]) == 97
    assert len(decode_continuation_clip(blob, keep = "last", fps = 24, count = 5)) == 5
    assert video_gallery.frame_png(path, "last") == video_gallery.frame_png(_path("k2"), "last")
    exported = run_as(ALICE, video_gallery.transcode_to_file, path.stem, "webm")
    try:
        with av.open(str(exported)) as clip:
            times = [frame.time for frame in clip.decode(video = 0)]
    finally:
        exported.unlink()
    assert times[-1] == pytest.approx(96 / 24, abs = 2e-3) and times == sorted(times)


@pytest.mark.parametrize("continued", [True, False])
def test_an_exported_join_shows_every_picture_once(tmp_path, continued):
    from PIL import Image

    ids = [
        _clip(tmp_path, f"k{i}", **({"continued_from": f"k{i - 1}"} if i and continued else {}))
        for i in range(4)
    ]
    first = _join(ids[:3]).json()["id"]
    joined = _join([first, ids[3]]).json()
    count = 4 * 33 - 3 * continued
    assert joined["num_frames"] == count
    exports = {}
    with _client(ALICE) as client:
        for kind in ("webm", "gif"):
            url = f"/api/inference/video/gallery/{joined['id']}/export?format={kind}"
            exports[kind] = tmp_path / f"joined.{kind}"
            exports[kind].write_bytes(client.get(url).content)
    with av.open(str(exports["webm"])) as clip:
        shown = [(f.time, f.to_ndarray(format = "gray")) for f in clip.decode(video = 0)]
    assert [t for t, _ in shown] == pytest.approx([i / 24 for i in range(count)], abs = 6e-4)
    with av.open(str(_path("k1"))) as clip:
        want = next(clip.decode(video = 0)).to_ndarray(format = "gray")
    at = 33 - continued
    assert np.abs(shown[at][1].astype(int) - want.astype(int)).mean() < 3
    with Image.open(exports["gif"]) as gif:
        lengths = []
        for i in range(gif.n_frames):
            gif.seek(i)
            lengths.append(gif.info["duration"])
    assert len(lengths) == (count + 1) // 2
    assert max(lengths) <= 90 and sum(lengths) == pytest.approx(1000 * len(lengths) / 12, abs = 20)


def test_a_chain_stops_at_a_deleted_clip(tmp_path):
    _clip(tmp_path, "b", sound = False, continued_from = "deleted")
    _clip(tmp_path, "c", sound = False, continued_from = "b")
    assert _join(["c"], with_previous = True, check = True).json()["clip_ids"] == ["b", "c"]


def test_progress_lines_end_with_the_video_or_the_reason(tmp_path, monkeypatch):
    ids = [_clip(tmp_path, "a", sound = False), _clip(tmp_path, "b", sound = False, fps = 16)]
    lines = [json.loads(line) for line in _join(ids, progress = True).text.splitlines()]
    assert all(0 <= line["progress"] <= 1 for line in lines[:-1])
    assert lines[-1]["video"]["joined_from"] == ids

    def full(*_a, **_k):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(video_gallery, "save", full)
    last = json.loads(_join(ids, progress = True).text.splitlines()[-1])
    assert "not enough free disk space" in last["error"]
    assert not list(_path("a").parent.glob(".join-*"))


def test_stop_leaves_nothing_behind(tmp_path):
    from core.inference import video_join

    ids = [_clip(tmp_path, "a", sound = False), _clip(tmp_path, "b", sound = False, fps = 16)]
    stop = threading.Event()

    def run():
        with pytest.raises(video_join.JoinStopped):
            video_join.join(video_join.read_clips(ids), lambda done: stop.set(), stop.is_set)
        return len(video_gallery.list_videos())

    assert run_as(ALICE, run) == 2
    assert not list(_path("a").parent.glob(".*join-*"))
    assert not video_join._encoding.locked()


def test_a_continued_clip_remembers_its_parent(tmp_path):
    raw = _path(_clip(tmp_path, "a", sound = False))

    def save():
        video_gallery.note_continued("next", "a")
        first = video_gallery.save(raw, _meta("next", 64, 48, 33, 24), "next")
        again = video_gallery.save(raw, _meta("other", 64, 48, 33, 24), "other")
        return first.get("continued_from"), again.get("continued_from")

    assert run_as(ALICE, save) == ("a", None)
