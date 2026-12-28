# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations


import unicodedata
import wave
from pathlib import Path

import av
import numpy as np
import pytest

import core.inference.audio_gallery as gallery
from core.inference import audio_process, audio_pronounce
from core.inference.audio_inputs import AudioInputError

RATE = 24000


def _write(
    path: Path,
    samples: np.ndarray,
    rate: int = RATE,
) -> Path:
    samples = samples.reshape(len(samples), -1)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(samples.shape[1])
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def _read(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path)) as reader:
        data = np.frombuffer(reader.readframes(reader.getnframes()), dtype = "<i2")
        return data.reshape(-1, reader.getnchannels()) / 32768, reader.getframerate()


def _noise(
    seconds: float,
    level: float = 0.1,
    channels: int = 1,
    rate: int = RATE,
) -> np.ndarray:
    return np.random.default_rng(1).normal(0, level, (int(seconds * rate), channels))


def _sine(
    seconds: float,
    freq: float,
    level: float = 0.3,
    rate: int = RATE,
) -> np.ndarray:
    return level * np.sin(2 * np.pi * freq * np.arange(int(seconds * rate)) / rate)


def _share(
    samples: np.ndarray,
    low: float,
    high: float,
    rate: int = RATE,
) -> float:
    power = np.abs(np.fft.rfft(samples[:, 0])) ** 2
    freqs = np.fft.rfftfreq(len(samples), 1 / rate)
    return float(power[(freqs >= low) & (freqs < high)].sum() / power.sum())


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.square(samples).mean()))


def _run(
    tmp_path: Path,
    samples: np.ndarray,
    rate: int = RATE,
    **spec,
) -> np.ndarray:
    src = _write(tmp_path / "src.wav", samples, rate)
    before = src.read_bytes()
    info = audio_process.process(src, tmp_path / "out.wav", spec)
    out, got = _read(tmp_path / "out.wav")
    assert src.read_bytes() == before
    assert (got, out.shape[1]) == (rate, samples.reshape(len(samples), -1).shape[1])
    assert info == {
        "duration_s": round(len(out) / rate, 3),
        "sample_rate": rate,
        "channels": out.shape[1],
    }
    assert not [p for p in tmp_path.iterdir() if p.name not in ("src.wav", "out.wav")]
    return out


RAMP = round(audio_process._RAMP_SECONDS * RATE)


def test_a_trim_copies_the_samples_exactly_but_for_its_cut_edges(tmp_path):
    samples = _noise(3.0, channels = 2)
    out = _run(tmp_path, samples, start_s = 0.5, end_s = 2.25)
    source, _rate = _read(tmp_path / "src.wav")
    kept = source[RATE // 2 : int(2.25 * RATE)]
    assert np.array_equal(out[RAMP:-RAMP], kept[RAMP:-RAMP])
    assert not out[0].any() and not out[-1].any()
    assert np.all(np.abs(out) <= np.abs(kept) + 1e-4)
    whole = _run(tmp_path, samples, start_s = 0.5)
    assert np.array_equal(whole[RAMP:], source[RATE // 2 :][RAMP:]) and not whole[0].any()


@pytest.mark.parametrize("effect, ring", [("hall", 1.8), ("far", 0.0)])
def test_a_cut_does_not_click_into_an_effect(tmp_path, effect, ring):
    samples = np.full((RATE, 1), 0.5)
    out = _run(tmp_path, samples, start_s = 0.2, end_s = 0.4, effect = effect, amount = 0.2)
    assert len(out) == RATE // 5 + int(ring * RATE)
    assert float(np.abs(np.diff(out[:, 0])).max()) < 0.02


def test_an_end_past_the_clip_keeps_the_rest_and_a_start_past_it_is_refused(tmp_path):
    assert len(_run(tmp_path, _noise(1.0), start_s = 0.5, end_s = 90)) == RATE // 2
    with pytest.raises(AudioInputError, match = "after the clip ends"):
        _run(tmp_path, _noise(1.0), start_s = 1.0)


def test_fades_start_and_end_silent_and_leave_the_middle(tmp_path):
    samples = np.full((RATE * 2, 1), 0.5)
    out = _run(tmp_path, samples, fade_in_s = 0.5, fade_out_s = 0.25)
    assert out[0, 0] == out[-1, 0] == 0
    assert np.all(np.diff(out[: RATE // 2, 0]) >= 0)
    assert out[RATE // 4, 0] == pytest.approx(0.25, abs = 0.002)
    assert np.all(np.abs(out[RATE // 2 : int(1.75 * RATE) - 2, 0] - 0.5) < 1e-4)


@pytest.mark.parametrize("effect, low, high", [("phone", 300, 3400), ("radio", 150, 5000)])
def test_phone_and_radio_keep_only_their_band_and_the_loudness(tmp_path, effect, low, high):
    samples = _noise(4.0)
    out = _run(tmp_path, samples, effect = effect)
    assert len(out) == len(samples)
    assert _share(out, low * 0.8, high * 1.2) > 0.95
    assert _share(out, 0, low * 0.5) < 0.005
    assert _share(out, high * 1.5, RATE) < 0.01
    assert _rms(out) == pytest.approx(_rms(samples), rel = 0.1)


def test_the_radio_crackles_where_the_clip_is_silent(tmp_path):
    samples = _noise(4.0)
    samples[RATE : 3 * RATE] = 0
    quiet = _run(tmp_path, samples, effect = "radio")[int(1.5 * RATE) : int(2.8 * RATE)]
    assert 0 < _rms(quiet) < 0.02
    assert float(np.abs(quiet).max()) > 6 * _rms(quiet)


@pytest.mark.parametrize("effect, ring", [("room", 0.4), ("hall", 1.8)])
def test_an_echo_rings_on_after_the_clip_and_dies_away(tmp_path, effect, ring):
    out = _run(tmp_path, _noise(1.0), effect = effect)
    assert len(out) == RATE + int(ring * RATE)
    tail = out[RATE:]
    early, late = _rms(tail[: len(tail) // 8]), _rms(tail[-len(tail) // 8 :])
    assert early > 0.005 and late < early / 10


def test_the_hall_rings_longer_than_the_room(tmp_path):
    hit = np.zeros((RATE * 2, 1))
    hit[100] = 0.9
    after = slice(RATE // 2, RATE * 3 // 4)
    room = _rms(_run(tmp_path, hit, effect = "room")[after])
    assert _rms(_run(tmp_path, hit, effect = "hall")[after]) > 10 * max(room, 1e-5)


def test_far_is_quieter_and_duller(tmp_path):
    samples = _noise(3.0)
    near, far = (_run(tmp_path, samples, effect = "far", amount = a) for a in (0.2, 0.9))
    assert _rms(far) < _rms(near) < _rms(samples)
    assert _share(far, 5000, RATE) < _share(near, 5000, RATE) < _share(samples, 5000, RATE)


def test_warm_lifts_the_lows_over_the_highs(tmp_path):
    samples = _noise(3.0, level = 0.05)
    out = _run(tmp_path, samples, effect = "warm")
    assert _share(out, 50, 200) > 1.5 * _share(samples, 50, 200)
    assert _share(out, 9000, RATE) < _share(samples, 9000, RATE)


@pytest.mark.parametrize("effect", audio_process.EFFECTS)
@pytest.mark.parametrize("rate, channels", [(8000, 1), (44100, 2)])
def test_effects_never_clip_or_shift_a_loud_clip(tmp_path, effect, rate, channels):
    samples = np.sign(_noise(1.0, channels = channels, rate = rate)) * 0.99
    out = _run(tmp_path, samples, rate, effect = effect, amount = 1.0, background = "rain")
    assert 0.1 < float(np.abs(out).max()) <= 0.975
    lag = np.correlate(out[2000:6000, 0], samples[1900:6100, 0], "valid")
    assert abs(int(np.argmax(np.abs(lag))) - 100) <= max(3, rate // 1000)


def test_no_effect_at_strength_zero(tmp_path):
    samples = _noise(1.0)
    out = _run(tmp_path, samples, effect = "hall", amount = 0)
    assert np.array_equal(out, _read(tmp_path / "src.wav")[0])


def test_long_clips_are_seamless_across_blocks(tmp_path):
    out = _run(tmp_path, _sine(8.0, 1000.0), effect = "phone")
    assert _share(out[RATE:-RATE], 990, 1010) + _share(out[RATE:-RATE], 2990, 3010) > 0.999


@pytest.mark.parametrize("kind", audio_process.BACKGROUNDS)
def test_a_background_fills_the_silence_by_its_level(tmp_path, kind):
    samples = _noise(3.0)
    samples[RATE : 2 * RATE] = 0
    gap = slice(RATE, 2 * RATE)
    soft, loud = (
        _rms(_run(tmp_path, samples, background = kind, background_level = level)[gap])
        for level in (0.2, 0.8)
    )
    assert 0.003 < soft < loud < _rms(samples)
    assert loud == pytest.approx(4 * soft, rel = 0.1)
    assert np.array_equal(
        _run(tmp_path, samples, background = kind, background_level = 0),
        _read(tmp_path / "src.wav")[0],
    )


@pytest.mark.parametrize("kind", audio_process.BACKGROUNDS)
def test_a_background_starts_and_ends_silent(tmp_path, kind):
    samples = np.zeros((RATE, 1))
    out = _run(tmp_path, samples, background = kind, background_level = 1.0)
    assert out[0, 0] == out[-1, 0] == 0
    assert _rms(out[: RAMP // 4]) < 0.2 * _rms(out)
    assert _rms(out[RAMP : 4 * RAMP]) > 0.3 * _rms(out)


@pytest.mark.parametrize("effect", audio_process.EFFECTS)
def test_an_effect_leaves_the_voice_as_far_over_the_background(tmp_path, effect):
    samples = _noise(4.0)
    voice = _run(tmp_path, samples, effect = effect, amount = 0.9)
    both = _run(tmp_path, samples, effect = effect, amount = 0.9, background = "rain")
    inside = slice(RATE, 3 * RATE)
    plain = _run(tmp_path, samples, background = "rain")
    before = _rms(samples[inside]) / _rms((plain - _read(tmp_path / "src.wav")[0])[inside])
    after = _rms(voice[inside]) / _rms((both - voice)[inside])
    assert after == pytest.approx(before, rel = 0.15)


def test_a_check_stops_the_work_between_blocks(tmp_path):
    src = _write(tmp_path / "src.wav", _noise(8.0))
    seen = []

    def check():
        seen.append(None)
        if len(seen) == 3:
            raise KeyError("left")

    with pytest.raises(KeyError):
        audio_process.process(src, tmp_path / "out.wav", {"effect": "room"}, check)
    assert len(seen) == 3 and {p.name for p in tmp_path.iterdir()} == {"src.wav"}


def test_a_background_repeats_without_a_seam():
    loop = audio_process._background("cafe", 8000, 1)
    size = audio_process._LOOP_SECONDS * 8000
    joined = np.abs(np.diff(loop.at(size - 400, 800)[:, 0]))
    assert joined[399] < 3 * np.sort(joined)[-20]


def test_a_float_stem_is_read_too(tmp_path):
    samples = _noise(1.0, channels = 2).astype(np.float32)
    with av.open(str(tmp_path / "stem.wav"), "w") as out:
        stream = out.add_stream("pcm_f32le", rate = RATE, layout = "stereo")
        frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format = "flt", layout = "stereo")
        frame.sample_rate = RATE
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            out.mux(packet)
    audio_process.process(tmp_path / "stem.wav", tmp_path / "cut.wav", {"start_s": 0.25})
    out, rate = _read(tmp_path / "cut.wav")
    assert (rate, out.shape) == (RATE, (RATE * 3 // 4, 2))
    assert np.allclose(out[RAMP:], samples[RATE // 4 :][RAMP:], atol = 1e-4)


def test_a_file_that_is_not_audio_is_refused(tmp_path):
    (tmp_path / "bad.wav").write_bytes(b"not audio at all" * 40)
    with pytest.raises(AudioInputError, match = "could not be read"):
        audio_process.process(tmp_path / "bad.wav", tmp_path / "out.wav", {"start_s": 0})


def test_joining_keeps_order_gaps_and_exact_times(tmp_path):
    one = _write(tmp_path / "one.wav", _sine(0.5, 440))
    two = _write(tmp_path / "two.wav", _sine(0.25, 880))
    parts = [audio_process.JoinPart(one, 0.2), audio_process.JoinPart(two, 0.0)]
    parts.append(audio_process.JoinPart(one, 9.0))
    info, spans = audio_process.join(parts, tmp_path / "out.wav")
    assert spans == [(0.0, 0.5), (0.7, 0.95), (0.95, 1.45)]
    assert info == {"duration_s": 1.45, "sample_rate": RATE, "channels": 1}
    out, _rate = _read(tmp_path / "out.wav")
    assert np.array_equal(out[: RATE // 2], _read(one)[0])
    assert not out[RATE // 2 : int(0.7 * RATE)].any()
    assert np.array_equal(out[int(0.7 * RATE) : int(0.95 * RATE)], _read(two)[0])
    assert {p.name for p in tmp_path.iterdir()} == {"one.wav", "two.wav", "out.wav"}


def test_joining_brings_parts_to_the_highest_rate_and_to_stereo(tmp_path):
    low = _write(tmp_path / "low.wav", _sine(0.5, 440, rate = 16000), 16000)
    high = _write(tmp_path / "high.wav", _noise(0.5, channels = 2, rate = 44100), 44100)
    parts = [audio_process.JoinPart(low, 0.1), audio_process.JoinPart(high, 0.1)]
    info, spans = audio_process.join(parts, tmp_path / "out.wav")
    assert (info["sample_rate"], info["channels"]) == (44100, 2)
    out, _rate = _read(tmp_path / "out.wav")
    assert spans[0] == (0.0, pytest.approx(0.5, abs = 0.002))
    assert spans[1][1] == pytest.approx(len(out) / 44100, abs = 1e-4)
    first = out[2000 : int(0.45 * 44100)]
    assert np.allclose(first[:, 0], first[:, 1], atol = 1e-4)
    assert _share(first, 400, 480, 44100) > 0.99
    assert _rms(first) == pytest.approx(_rms(_read(low)[0]), rel = 0.01)


def test_a_mono_part_is_as_loud_beside_a_stereo_one(tmp_path):
    mono = _write(tmp_path / "mono.wav", _sine(0.5, 440))
    stereo = _write(tmp_path / "stereo.wav", _noise(0.25, channels = 2))
    parts = [audio_process.JoinPart(mono, 0.1), audio_process.JoinPart(stereo, 0.0)]
    info, spans = audio_process.join(parts, tmp_path / "out.wav")
    assert info["channels"] == 2 and spans == [(0.0, 0.5), (0.6, 0.85)]
    out, _rate = _read(tmp_path / "out.wav")
    assert np.array_equal(out[: RATE // 2], np.repeat(_read(mono)[0], 2, axis = 1))
    assert np.array_equal(out[int(0.6 * RATE) :], _read(stereo)[0])


def _loud(samples: np.ndarray) -> float:
    return 20 * np.log10(np.sqrt(np.square(samples).mean()))


def test_the_voices_of_a_story_are_brought_together_and_a_whisper_stays_one(tmp_path):
    part = audio_process.JoinPart
    lines = [("Alba", 0.12), ("Bill", 0.03), ("Bill", 0.006), ("Alba", 0.12)]
    parts = [
        part(_write(tmp_path / f"{n}.wav", _noise(1.0, level)), 0.2, voice)
        for n, (voice, level) in enumerate(lines)
    ]
    out = tmp_path / "out.wav"
    _info, spans = audio_process.join(parts, out)
    samples, rate = _read(out)
    alba, bill, whisper, again = [
        _loud(samples[int(start * rate) : int(end * rate)]) for start, end in spans
    ]
    assert abs(alba - bill) < 3 and abs(alba - again) < 0.1
    assert bill - whisper == pytest.approx(14, abs = 0.5)
    assert np.abs(samples).max() < 0.98


@pytest.mark.parametrize("voices", [("Alba", "Alba"), (None, None), ("Alba", None)])
def test_one_voice_is_joined_sample_for_sample(tmp_path, voices):
    loud, quiet = _noise(0.5, 0.2), _noise(0.5, 0.01)
    parts = [
        audio_process.JoinPart(_write(tmp_path / f"{n}.wav", samples), 0.0, voice)
        for n, (samples, voice) in enumerate(zip((loud, quiet), voices))
    ]
    out = tmp_path / "out.wav"
    audio_process.join(parts, out)
    whole = np.concatenate([_read(part.path)[0] for part in parts])
    assert np.array_equal(_read(out)[0], whole)


def test_line_times_follow_a_trim():
    lines = [
        {"text": "a", "start_s": 0.0, "end_s": 1.0},
        {"text": "b", "start_s": 1.5, "end_s": 2.5},
        {"text": "c", "start_s": 3.0, "end_s": 4.0},
    ]
    assert audio_process.shifted_lines(lines, 1.2, 3.25) == [
        {"text": "b", "start_s": 0.3, "end_s": 1.3},
        {"text": "c", "start_s": 1.8, "end_s": 2.05},
    ]


def _say(text: str, *pairs) -> str:
    return audio_pronounce.apply(text, [{"word": w, "say": s} for w, s in pairs])


@pytest.mark.parametrize(
    "text, pairs, said",
    [
        ("GIF, gif and gifs.", [("gif", "jif")], "jif, jif and gifs."),
        ("New York is new.", [("new", "nu"), ("New York", "Noo Yawk")], "Noo Yawk is nu."),
        ("new yorkers", [("new york", "x"), ("new", "nu")], "nu yorkers"),
        (
            "I read C++ and C.",
            [("c", "see"), ("c++", "see plus plus")],
            "I read see plus plus and see.",
        ),
        ("Le CAFÉ, cafés", [("café", "ka-fay")], "Le ka-fay, cafés"),
        ("naïve", [("na", "x")], "naïve"),
        ("हिन्दी हि", [("हि", "hi")], "हिन्दी hi"),
        ("我在北京工作", [("北京", "Bay Jing")], "我在Bay Jing工作"),
        ("用Unsloth训练", [("unsloth", "un sloth")], "用un sloth训练"),
        ("a_b a", [("a", "ay")], "a_b ay"),
        ("one two", [("one", "two"), ("two", "one")], "two one"),
        ("back\\1slash", [("back", "\\1 $&")], "\\1 $&\\1slash"),
        ("Unsloth's", [("unsloth", "un sloth")], "un sloth's"),
        ("nothing here", [("word", "x")], "nothing here"),
        (
            "Who knows it? WHO's IT.",
            [("WHO", "W H O"), ("IT", "I T")],
            "Who knows it? W H O's I T.",
        ),
        ("us, US", [("us", "uz"), ("US", "you ess")], "uz, you ess"),
        ("2.5 km, then 5 km", [("5 km", "five kilometres")], "2.5 km, then five kilometres"),
        ("1,500 m at 10:30, 500 m", [("500 m", "x"), ("10", "ten")], "1,500 m at 10:30, x"),
        ("At 10, 3.10 or 10.", [("10", "ten")], "At ten, 3.10 or ten."),
        ("[sad] so sad <sad> <|x:sad|>", [("sad", "sed")], "[sad] so sed <sad> <|x:sad|>"),
        ("3 < Bo > 1", [("Bo", "Beau")], "3 < Beau > 1"),
        ("看https://bo.ai/Bo然后Bo", [("Bo", "x")], "看https://bo.ai/Bo然后x"),
        ("O’Shea, O'Shea", [("O'Shea", "oh shay")], "oh shay, oh shay"),
        ("O’Shea, O'Shea", [("O’Shea", "oh shay")], "oh shay, oh shay"),
        ("삼성은 삼성에서도 삼성전자", [("삼성", "Samsung")], "Samsung은 Samsung에서도 삼성전자"),
        ("Unsloth는 김치", [("Unsloth", "언슬로스"), ("김", "Kim")], "언슬로스는 김치"),
    ],
)
def test_words_are_said_as_asked(text, pairs, said):
    assert _say(text, *pairs) == said
    decomposed = [(unicodedata.normalize("NFD", w), s) for w, s in pairs]
    assert (
        unicodedata.normalize("NFC", _say(unicodedata.normalize("NFD", text), *decomposed)) == said
    )


def test_pronunciations_are_saved_clean_and_a_run_overrides_them(monkeypatch, tmp_path):
    monkeypatch.setattr(gallery, "studio_root", lambda: tmp_path)
    assert audio_pronounce.load() == []
    saved = audio_pronounce.save(
        [
            {"word": " Qwen ", "say": "kwen"},
            {"word": "GGUF", "say": "gee guff"},
            {"word": "qwen", "say": "chwen"},
            {"word": "", "say": "x"},
        ]
    )
    assert saved == [{"word": "qwen", "say": "chwen"}, {"word": "GGUF", "say": "gee guff"}]
    assert audio_pronounce.load() == saved
    text = "Qwen as GGUF"
    assert audio_pronounce.spoken(text) == "chwen as gee guff"
    assert (
        audio_pronounce.spoken(text, [{"word": "Qwen", "say": "kew wen"}]) == "kew wen as gee guff"
    )
    assert audio_pronounce.spoken(text, [{"word": "as", "say": "x"}], False) == text
    with pytest.raises(AudioInputError, match = "200"):
        audio_pronounce.save([{"word": f"w{i}", "say": "x"} for i in range(201)])
    assert audio_pronounce.load() == saved
    audio_pronounce._path().write_text("{broken", encoding = "utf-8")
    assert audio_pronounce.spoken(text) == text
