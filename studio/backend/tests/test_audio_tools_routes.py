# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import io
import json
import os
import sys
import threading
import time
import wave
from pathlib import Path
from urllib.parse import unquote

import av
import numpy as np
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from auth.authentication import authenticated_via_api_key, get_current_subject
from core import library
from core.inference import audio_gallery, audio_inputs, audio_process, audio_voices
from routes import audio_tools, inference
from storage import library_db
from utils.account_context import OWNER, bind_account, reset_account, run_as

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_account_media_isolation import ALICE, BOB, isolated  # noqa: E402,F401
from test_audio_run_route import (  # noqa: E402,F401
    _KOKORO,
    _clone_info,
    _connection,
    _input,
    _voice,
    stub,
)

AUDIO = "/api/inference/audio"
GROUP = "ab" * 16


def _client(account = ALICE) -> TestClient:
    app = FastAPI()

    async def subject():
        token = bind_account(account)
        try:
            yield account.username
        finally:
            reset_account(token)

    app.dependency_overrides[get_current_subject] = subject
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    app.include_router(inference.router, prefix = "/api/inference")
    app.include_router(inference.studio_router, prefix = "/api/inference")
    app.include_router(audio_tools.router, prefix = "/api/inference")
    return TestClient(app)


def _wav(
    seconds: float = 1.0,
    freq: float = 440.0,
    rate: int = 24000,
) -> bytes:
    tone = 0.3 * np.sin(2 * np.pi * freq * np.arange(int(seconds * rate)) / rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((tone * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def _clip(
    seconds: float = 1.0,
    account = ALICE,
    rate: int = 24000,
    **meta,
) -> str:
    record = {
        "prompt": "Hello there.",
        "model": "kokoro",
        "audio_type": "audiocpp_tts",
        "sample_rate": rate,
        "duration_s": seconds,
        "created_at": "2026-12-01T00:00:00Z",
        **meta,
    }
    return run_as(account, lambda: audio_gallery.save(_wav(seconds, rate = rate), record))["id"]


def _meta(clip_id: str, account = ALICE) -> dict:
    return run_as(account, lambda: audio_gallery._read_meta(audio_gallery._sidecar_path(clip_id)))


def _frames(data: bytes) -> int:
    with wave.open(io.BytesIO(data)) as reader:
        return reader.getnframes()


def _ids(client) -> set[str]:
    return {clip["id"] for clip in client.get(f"{AUDIO}/gallery").json()["audio"]}


def _leftovers(account = ALICE) -> list[str]:
    names = run_as(account, lambda: [p.name for p in audio_inputs.inputs_dir().iterdir()])
    return [name for name in names if name.endswith(".tmp")]


@pytest.fixture
def client():
    with _client() as made:
        yield made


def test_a_clip_that_starts_silent_is_saved_as_aac(tmp_path):
    source, saved = tmp_path / "in.wav", []
    tone = np.sin(np.arange(24000) / 24000 * 2 * np.pi * 440) * 4000

    def save():
        for extra in range(0, 1024, 128):
            samples = np.concatenate([np.zeros(24000 + extra), tone]).astype("<i2")
            with wave.open(str(source), "wb") as out:
                out.setparams((1, 2, 24000, 0, "NONE", None))
                out.writeframes(samples.tobytes())
            data = io.BytesIO()
            audio_inputs.encode_file(str(source), data, "aac", to_keep = True)
            saved.append(data.getvalue())

    saving = threading.Thread(target = save, daemon = True)
    saving.start()
    saving.join(60)
    assert len(saved) == 8
    for data in saved:
        with av.open(io.BytesIO(data), format = "aac") as clip:
            decoded = np.concatenate([f.to_ndarray() for f in clip.decode(audio = 0)], 1)[0]
        assert not decoded[6000:18000].any()
        assert abs(decoded[30000:42000]).max() > 0.1


def test_a_kept_mp3_is_not_the_encoders_32_kbit_default(tmp_path):
    rng = np.random.default_rng(1)
    noise = (rng.normal(0, 3000, 24000 * 2)).astype("<i2")
    with wave.open(str(tmp_path / "in.wav"), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(noise.tobytes())
    out = tmp_path / "out.tmp"
    kind = audio_inputs.encode_file(str(tmp_path / "in.wav"), str(out), "mp3", to_keep = True)
    assert kind == "audio/mpeg" and 80 < out.stat().st_size * 8 / 2 / 1000 < 130


def test_every_offered_format_downloads_and_decodes(client):
    clip = _clip(prompt = 'Say "café": now/then')
    formats = client.get(f"{AUDIO}/formats").json()["formats"]
    assert formats[0] == "wav" and set(formats) <= {"wav", "mp3", "flac", "opus", "aac"}
    assert {"mp3", "flac"} <= set(formats)
    for fmt in formats:
        got = client.get(f"{AUDIO}/gallery/{clip}/download", params = {"format": fmt})
        assert got.status_code == 200, got.text
        assert got.headers["content-type"].startswith("audio/")
        named = got.headers["content-disposition"]
        assert named.startswith("attachment; ")
        name = unquote(named.split("filename*=UTF-8''")[1])
        assert name.endswith(f".{fmt}") and "café" in name and not set(name) & set('/"')
        with av.open(io.BytesIO(got.content)) as container:
            seconds = sum(f.samples / f.sample_rate for f in container.decode(audio = 0))
        assert seconds == pytest.approx(1.0, abs = 0.1)
    assert _leftovers() == []


@pytest.mark.parametrize("ask", ["download", "preview"])
def test_work_nobody_waits_for_stops_and_leaves_nothing(client, monkeypatch, ask):
    clip = _clip()
    started = []

    async def gone(_request):
        return True

    def forever(_source, out, *_args, check, **_kwargs):
        Path(out).write_bytes(b"half")
        started.append(out)
        until = time.monotonic() + 10
        while time.monotonic() < until:
            check()
            time.sleep(0.01)

    monkeypatch.setattr(Request, "is_disconnected", gone)
    if ask == "download":
        monkeypatch.setattr(audio_inputs, "encode_file", forever)
        got = client.get(f"{AUDIO}/gallery/{clip}/download?format=mp3")
    else:
        monkeypatch.setattr(
            audio_process,
            "process",
            lambda src, dst, _spec, check: forever(src, dst, check = check),
        )
        got = client.post(f"{AUDIO}/gallery/{clip}/process/preview", json = {"effect": "room"})
    assert got.status_code == 499 and len(started) <= 1
    assert _leftovers() == []


def test_a_format_this_machine_cannot_make_is_a_plain_400(client, monkeypatch):
    clip = _clip()
    monkeypatch.setattr(audio_inputs, "speech_formats", lambda: ["wav", "flac", "pcm"])
    assert client.get(f"{AUDIO}/formats").json() == {"formats": ["wav", "flac"]}
    got = client.get(f"{AUDIO}/gallery/{clip}/download?format=mp3")
    assert got.status_code == 400
    assert got.json()["detail"] == "This computer cannot make MP3 files. Pick WAV, FLAC."


def test_a_clip_the_encoder_refuses_is_a_400_too(client):
    clip = _clip(0.2, rate = 96000)
    got = client.get(f"{AUDIO}/gallery/{clip}/download?format=mp3")
    assert got.status_code == 400 and "WAV instead" in got.json()["detail"]
    assert _leftovers() == []


def test_processing_saves_a_new_clip_that_keeps_the_recipe(client):
    settings = {"seed": 7, "options": {"speed": 1.2}, "voice": "af_heart"}
    source = _clip(2.0, workflow = "clone", settings = settings, voice_id = "v1", reference_name = "Ada")
    before = client.get(f"{AUDIO}/gallery/{source}/file").content
    body = {"start_s": 0.5, "end_s": 1.5, "fade_in_s": 0.1, "fade_out_s": 0, "effect": "phone"}
    preview = client.post(f"{AUDIO}/gallery/{source}/process/preview", json = body)
    assert preview.status_code == 200 and preview.headers["content-type"] == "audio/wav"
    assert _ids(client) == {source}
    made = client.post(f"{AUDIO}/gallery/{source}/process", json = body)
    assert made.status_code == 200, made.text
    clip = made.json()
    assert client.get(clip["url"]).content == preview.content
    assert _frames(preview.content) == 24000
    kept = {k: clip[k] for k in ("prompt", "model", "audio_type", "workflow", "voice_id")}
    assert kept == {
        "prompt": "Hello there.",
        "model": "kokoro",
        "audio_type": "audiocpp_tts",
        "workflow": "clone",
        "voice_id": "v1",
    }
    assert (clip["role"], clip["source_clip_id"]) == ("effect", source)
    assert (clip["reference_name"], clip["duration_s"]) == ("Ada", 1.0)
    process = {"start_s": 0.5, "end_s": 1.5, "fade_in_s": 0.1, "effect": "phone", "amount": 0.6}
    assert clip["settings"] == {**settings, "cut": True, "process": process}
    again = client.post(f"{AUDIO}/gallery/{clip['id']}/process", json = {"effect": "warm"}).json()
    assert again["settings"]["cut"] is True
    whole = client.post(
        f"{AUDIO}/gallery/{source}/process", json = {"start_s": 0, "end_s": 2.0, "effect": "warm"}
    )
    assert "cut" not in whole.json()["settings"]
    for made_after in (again, whole.json()):
        client.delete(f"{AUDIO}/gallery/{made_after['id']}")
    assert client.get(f"{AUDIO}/gallery/{source}/file").content == before
    assert _ids(client) == {source, clip["id"]} and _leftovers() == []


@pytest.mark.parametrize("saved", [None, 0, 2.0004])
def test_a_wrong_saved_length_does_not_stop_a_change(client, saved):
    lines = [{"text": "a", "start_s": 0, "end_s": 1}, {"text": "b", "start_s": 1, "end_s": 2}]
    source = _clip(2.0, duration_s = saved, settings = {"lines": lines})
    whole = client.post(f"{AUDIO}/gallery/{source}/process", json = {"effect": "warm"})
    assert whole.status_code == 200, whole.text
    assert "cut" not in whole.json()["settings"] and whole.json()["settings"]["lines"] == lines
    half = client.post(f"{AUDIO}/gallery/{source}/process", json = {"start_s": 1}).json()
    assert half["settings"]["cut"] is True
    assert half["settings"]["lines"] == [{"text": "b", "start_s": 0, "end_s": 1}]


@pytest.mark.parametrize(
    "body, status",
    [
        ({}, 400),
        ({"fade_in_s": 0}, 400),
        ({"start_s": 5}, 400),
        ({"start_s": 1, "end_s": 0.5}, 422),
        ({"effect": "robot"}, 422),
        ({"background": "/etc/passwd"}, 422),
        ({"effect": "hall", "amount": 1.5}, 422),
        ({"effect": "hall", "path": "x"}, 422),
    ],
)
def test_a_bad_change_is_refused_and_leaves_nothing(client, body, status):
    source = _clip()
    got = client.post(f"{AUDIO}/gallery/{source}/process", json = body)
    assert got.status_code == status, got.text
    assert _ids(client) == {source} and _leftovers() == []


def test_joining_a_talk_saves_the_lines_with_their_times_and_drops_the_parts(client):
    said = {"language": "en", "options": {"speed": 1.1}}
    one = _clip(0.5, role = "part", settings = {**said, "seed": 1})
    two = _clip(0.25, role = "part", settings = {**said, "seed": 2})
    other = _clip()
    lines = [
        {"clip_id": one, "text": "Hi.", "speaker": "Ada", "voice": "af_heart", "gap_s": 0.5},
        {"clip_id": two, "text": "Hello."},
        {"clip_id": one, "text": "Hi again.", "speaker": "Ada", "voice": "af_heart"},
    ]
    body = {"lines": lines, "title": "Two friends", "prompt": "Hi. Hello.", "kind": "talk"}
    made = client.post(f"{AUDIO}/gallery/join", json = body)
    assert made.status_code == 200, made.text
    clip = made.json()
    assert (clip["workflow"], clip["role"], clip["prompt"]) == ("speak", "talk", "Hi. Hello.")
    assert (clip["model"], clip["sample_rate"], clip["duration_s"]) == ("kokoro", 24000, 2.0)
    settings = clip["settings"]
    assert settings["title"] == "Two friends"
    assert library._audio_name(clip) == "Two friends.wav"
    assert (settings["language"], settings["options"]) == ("en", {"speed": 1.1})
    assert "seed" not in settings
    assert settings["lines"][0] == {
        "text": "Hi.",
        "speaker": "Ada",
        "voice": "af_heart",
        "start_s": 0.0,
        "end_s": 0.5,
    }
    assert [(line["start_s"], line["end_s"]) for line in settings["lines"]] == [
        (0.0, 0.5),
        (1.0, 1.25),
        (1.5, 2.0),
    ]
    assert (settings["lines"][1]["speaker"], settings["lines"][1]["voice"]) == (None, None)
    assert _frames(client.get(clip["url"]).content) == 48000
    assert _ids(client) == {other, clip["id"]} and _leftovers() == []
    assert _meta(one) is None and _meta(two) is None

    cut = client.post(f"{AUDIO}/gallery/{clip['id']}/process", json = {"start_s": 1.0}).json()
    assert [(line["text"], line["start_s"]) for line in cut["settings"]["lines"]] == [
        ("Hello.", 0.0),
        ("Hi again.", 0.5),
    ]
    treated = client.post(f"{AUDIO}/gallery/{cut['id']}/process", json = {"effect": "hall"}).json()
    for made in (cut, treated):
        assert (made["role"], library._audio_name(made)) == ("talk", "Two friends.wav")


def test_joining_can_keep_the_parts_and_never_drops_a_clip_from_history(client):
    part, clip = _clip(0.1, role = "part"), _clip(0.1)
    lines = [{"clip_id": c, "text": "x"} for c in (part, clip)]
    body = {"lines": lines, "prompt": "x", "kind": "story"}
    kept = client.post(f"{AUDIO}/gallery/join", json = {**body, "keep_parts": True}).json()
    assert _ids(client) == {clip, kept["id"]} and _meta(part) is not None
    joined = client.post(f"{AUDIO}/gallery/join", json = body).json()
    assert _ids(client) == {clip, kept["id"], joined["id"]} and _meta(part) is None


def test_a_long_storys_lines_stay_out_of_the_list(client, monkeypatch):
    monkeypatch.setattr(audio_gallery, "_LISTED_LINES_MAX", 2)
    clip = _clip(0.1)
    for count in (2, 3):
        lines = [
            {
                "clip_id": clip,
                "text": "x",
                "speaker": "Ada",
                "voice": "Heart",
                "voice_id": "made:af_heart",
            }
        ] * count
        body = {"lines": lines, "prompt": "x", "kind": "story", "title": "T"}
        made = client.post(f"{AUDIO}/gallery/join", json = body).json()
        assert [line["voice_id"] for line in made["settings"]["lines"]] == ["made:af_heart"] * count
        listed = {c["id"]: c for c in client.get(f"{AUDIO}/gallery").json()["audio"]}[made["id"]]
        assert listed["settings"]["lines"] == (made["settings"]["lines"] if count == 2 else None)
        assert listed["settings"]["title"] == "T"
        assert client.get(f"{AUDIO}/gallery/{made['id']}").json() == made
    with _client(BOB) as other:
        assert other.get(f"{AUDIO}/gallery/{made['id']}").status_code == 404
    assert client.get(f"{AUDIO}/gallery/{'0' * 32}").status_code == 404


def test_a_very_long_title_is_cut_and_stops_no_story(client):
    body = {"lines": [{"clip_id": _clip(0.1), "text": "x"}], "prompt": "x", "kind": "long"}
    made = client.post(f"{AUDIO}/gallery/join", json = {**body, "title": "Long " * 80})
    assert made.status_code == 200, made.text
    assert made.json()["settings"]["title"] == ("Long " * 80)[:300]


def test_a_failed_join_keeps_every_part(client, monkeypatch):
    parts = [_clip(0.1), _clip(0.1)]
    lines = [{"clip_id": p, "text": "x"} for p in parts]
    body = {"lines": lines, "prompt": "x", "kind": "long"}
    gone = {"clip_id": "f" * 32, "text": "x"}
    got = client.post(f"{AUDIO}/gallery/join", json = {**body, "lines": [lines[0], gone]})
    assert got.status_code == 404 and "line 2" in got.json()["detail"]

    def full(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(audio_gallery, "save_file", full)
    got = client.post(f"{AUDIO}/gallery/join", json = body)
    assert got.status_code == 500 and "free space" in got.json()["detail"]
    assert _ids(client) == set(parts) and _leftovers() == []
    assert client.post(f"{AUDIO}/gallery/join", json = {**body, "lines": []}).status_code == 422


def test_joining_makes_no_room_by_dropping_older_clips(client, monkeypatch):
    older = [_clip(0.1) for _ in range(2)]
    monkeypatch.setenv("UNSLOTH_AUDIO_GALLERY_MAX_CLIPS", "3")
    parts = [_clip(0.1, role = "part"), _clip(0.1, role = "part")]
    body = {"lines": [{"clip_id": p, "text": "x"} for p in parts], "prompt": "x", "kind": "story"}
    joined = client.post(f"{AUDIO}/gallery/join", json = body).json()
    assert _ids(client) == {*older, joined["id"]}


def test_another_accounts_clip_is_out_of_reach(client):
    clip = _clip(account = BOB)
    assert client.get(f"{AUDIO}/gallery/{clip}/download").status_code == 404
    for path in ("process", "process/preview"):
        got = client.post(f"{AUDIO}/gallery/{clip}/{path}", json = {"start_s": 0.1})
        assert got.status_code == 404
    body = {"lines": [{"clip_id": clip, "text": "x"}], "prompt": "x", "kind": "story"}
    assert client.post(f"{AUDIO}/gallery/join", json = body).status_code == 404
    assert _meta(clip, BOB) is not None


def test_pronunciations_belong_to_the_account(client):
    entries = [{"word": "Qwen", "say": "chwen"}]
    saved = client.put(f"{AUDIO}/pronunciations", json = {"entries": entries})
    assert saved.status_code == 200 and saved.json() == {"entries": entries}
    assert client.get(f"{AUDIO}/pronunciations").json() == {"entries": entries}
    with _client(BOB) as bob:
        assert bob.get(f"{AUDIO}/pronunciations").json() == {"entries": []}
    many = [{"word": f"w{i}", "say": "x"} for i in range(201)]
    assert client.put(f"{AUDIO}/pronunciations", json = {"entries": many}).status_code == 400
    blank = client.put(f"{AUDIO}/pronunciations", json = {"entries": [{"word": " ", "say": "x"}]})
    assert blank.status_code == 422
    assert client.get(f"{AUDIO}/voices").json() == {"voices": []}


def _generate(
    client,
    text = "Qwen says GGUF.",
    **body,
):
    messages = [{"role": "user", "content": text}]
    got = client.post(f"{AUDIO}/generate", json = {"messages": messages, **body})
    assert got.status_code == 200, got.text
    return got.json()


def test_the_model_reads_the_respelling_and_history_keeps_the_text(client, stub):
    backend = stub["use"](*_KOKORO)
    client.put(f"{AUDIO}/pronunciations", json = {"entries": [{"word": "qwen", "say": "chwen"}]})
    text = "Qwen says GGUF."
    mine = [{"word": "GGUF", "say": "gee guff"}]
    plain, extra, off = (
        _generate(client, text),
        _generate(client, text, pronunciations = mine),
        _generate(client, text, pronunciations = mine, use_pronunciations = False),
    )
    heard = [call["text"] for call in backend.calls]
    assert heard == ["chwen says GGUF.", "chwen says gee guff.", text]
    assert plain["choices"][0]["message"]["content"] == text
    for reply in (plain, extra, off):
        assert _meta(reply["clip_id"])["prompt"] == text
    assert _meta(extra["clip_id"])["settings"]["pronunciations"] == mine
    assert _meta(off["clip_id"])["settings"]["use_pronunciations"] is False

    backend = stub["use"]("VoxCPM2-GGUF", _clone_info(("speak", "clone"), "optional"))
    ref = {"reference": {"input_id": _input(ALICE)}}
    for workflow in ("speak", "clone"):
        body = {"workflow": workflow, "text": text, "inputs": ref, "pronunciations": mine}
        got = client.post(f"{AUDIO}/run", json = body)
        assert got.status_code == 200, got.text
        assert _meta(got.json()["clips"][0]["id"])["prompt"] == text
    voice = _voice(ALICE, _input(ALICE))
    _generate(client, text, voice_id = voice["id"], pronunciations = mine)
    assert {call["text"] for call in backend.calls} == {"chwen says gee guff."}


def test_two_takes_share_a_group_and_reach_the_library(client, stub):
    stub["use"](*_KOKORO)
    ids = [_generate(client, take = n, group_id = GROUP)["clip_id"] for n in (1, 2)]
    stub["use"]("VoxCPM2-GGUF", _clone_info(("speak", "clone"), "optional"))
    ref = {"reference": {"input_id": _input(ALICE)}}
    body = {"workflow": "clone", "text": "Hi.", "inputs": ref, "take": 3, "group_id": GROUP}
    got = client.post(f"{AUDIO}/run", json = body)
    assert got.status_code == 200, got.text
    (clip,) = got.json()["clips"]
    assert (got.json()["group_id"], clip["role"]) == (GROUP, "variation")
    ids.append(clip["id"])
    for number, clip_id in enumerate(ids, 1):
        meta = _meta(clip_id)
        assert (meta["group_id"], meta["role"]) == (GROUP, "variation")
        assert meta["settings"]["variation"] == number
        shown = library._audio_details(meta)
        assert (shown["variation"], shown["role"], shown["groupId"]) == (number, "variation", GROUP)
    for path, bad in (("generate", {"take": 1}), ("generate", {"take": 5, "group_id": GROUP})):
        body = {"messages": [{"role": "user", "content": "x"}], **bad}
        assert client.post(f"{AUDIO}/{path}", json = body).status_code == 422
    bad = {"workflow": "convert", "take": 1, "group_id": GROUP}
    assert client.post(f"{AUDIO}/run", json = bad).status_code == 422


def test_a_generated_clip_stores_what_it_was_sent(client, stub, tmp_path):
    name, info = _KOKORO
    options = [{"name": "voice", "values": ["af_heart"]}, {"name": "speed"}]
    stub["use"](name, {**info, "audio_options": options})
    reply = _generate(
        client,
        voice = "af_heart",
        temperature = 0.4,
        audio_language = "en",
        audio_instructions = "Warmly.",
        max_tokens = 900,
        seed = 3,
        audio_options = {"speed": 1.2, "voice_ref": str(tmp_path / "x.wav"), "list": [1]},
    )
    settings = _meta(reply["clip_id"])["settings"]
    assert settings == {
        "voice": "af_heart",
        "language": "en",
        "instructions": "Warmly.",
        "options": {"speed": 1.2, "voice": "af_heart"},
        "temperature": 0.4,
        "max_tokens": 900,
    }
    unknown = _generate(client, voice = "nobody")
    assert "voice" not in _meta(unknown["clip_id"])["settings"]


def test_a_library_clip_names_its_voice_and_source():
    record = {"workflow": "clone", "reference_name": "Ada", "source_clip_id": "c1", "settings": {}}
    assert library._audio_details(record)["voiceName"] == "Ada"
    assert library._audio_details(record)["sourceClipId"] == "c1"
    spoken = {"workflow": "speak", "settings": {"options": {"voice": "af_heart"}}}
    assert library._audio_details(spoken)["voiceName"] == "af_heart"
    for workflow in ("music", "edit", "separate"):
        assert library._audio_details({**record, "workflow": workflow})["voiceName"] is None
    assert library._audio_details({"workflow": "speak", "settings": None})["voiceName"] is None


def test_a_described_voice_is_listed_by_its_description():
    def style(workflow, instructions):
        settings = {"instructions": instructions}
        return library._audio_details({"workflow": workflow, "settings": settings})["style"]

    assert style("speak", " An old sailor ") == "An old sailor"
    assert len(style("speak", "a" * 500)) == 200
    assert style("music", "Slow piano") is None
    assert style("speak", "  ") is None and style("speak", 3) is None


def test_a_voice_carries_a_description_and_tags(client):
    voices = f"{AUDIO}/voices"
    body = {"source": {"input_id": _input(ALICE)}, "name": "Ada"}
    plain = client.post(voices, json = body).json()
    assert (plain["description"], plain["tags"]) == (None, [])
    tagged = {"description": " Calm, low. ", "tags": ["Calm", "calm", " UK  accent ", ""]}
    voice = client.post(voices, json = {**body, **tagged}).json()
    assert (voice["description"], voice["tags"]) == ("Calm, low.", ["Calm", "UK accent"])
    listed = {v["id"]: v for v in client.get(voices).json()["voices"]}
    assert listed[voice["id"]]["tags"] == ["Calm", "UK accent"]
    url = f"{voices}/{voice['id']}"
    renamed = client.patch(url, json = {"name": "Ada L."}).json()
    assert (renamed["description"], renamed["tags"]) == ("Calm, low.", ["Calm", "UK accent"])
    cleared = client.patch(url, json = {"description": None, "tags": []}).json()
    assert (cleared["description"], cleared["tags"]) == (None, [])
    assert client.patch(url, json = {"description": "x" * 161}).status_code == 422
    assert client.patch(url, json = {"tags": ["x"] * 9}).status_code == 422
    meta = run_as(ALICE, lambda: audio_voices._read(voice["id"]))
    old = {k: v for k, v in meta.items() if k not in ("description", "tags")}
    path = run_as(ALICE, lambda: audio_voices._sidecar(voice["id"]))
    path.write_text(json.dumps(old), encoding = "utf-8")
    assert {v["id"]: v["tags"] for v in client.get(voices).json()["voices"]}[voice["id"]] == []


def test_a_connection_reads_the_respelling_and_keeps_the_take(stub, monkeypatch):
    import httpx

    sent = []

    def handler(request):
        sent.append(json.loads(request.content)["input"])
        return httpx.Response(200, content = _wav(), headers = {"content-type": "audio/wav"})

    _connection(monkeypatch, handler)
    body = {
        "workflow": "speak",
        "text": "Qwen.",
        "provider_id": "conn-1",
        "model": "kokoro",
        "voice": "af_heart",
        "pronunciations": [{"word": "qwen", "say": "chwen"}],
        "take": 2,
        "group_id": GROUP,
    }
    with _client(OWNER) as owner:
        got = owner.post(f"{AUDIO}/run", json = body)
    assert got.status_code == 200, got.text
    assert sent == ["chwen."]
    meta = _meta(got.json()["clips"][0]["id"], OWNER)
    assert (meta["prompt"], meta["group_id"], meta["settings"]["variation"]) == ("Qwen.", GROUP, 2)


def _parts(client, count: int) -> list[str]:
    return [_generate(client, f"Line {n}.", part = True)["clip_id"] for n in range(count)]


def _age(clip_id: str, days: float) -> None:
    then = time.time() - days * 24 * 3600
    path = run_as(ALICE, lambda: audio_gallery.audio_path(clip_id))
    os.utime(path, (then, then))


def _library() -> set[str]:
    return {item["id"].removeprefix("audio:") for item in run_as(ALICE, library._audio_items)}


def test_a_part_is_never_listed_but_is_reached_by_id(client, stub):
    stub["use"](*_KOKORO)
    shown = _generate(client)["clip_id"]
    (part,) = _parts(client, 1)
    assert _meta(part)["role"] == "part" and _meta(part)["settings"] is not None
    page = client.get(f"{AUDIO}/gallery?limit=1").json()
    assert [clip["id"] for clip in page["audio"]] == [shown] and page["has_more"] is False
    assert client.get(f"{AUDIO}/gallery?archived=true").json()["audio"] == []
    assert _ids(client) == _library() == {shown}
    assert client.get(f"{AUDIO}/gallery/{part}/file").status_code == 200
    assert client.get(f"{AUDIO}/gallery/{part}/download?format=flac").status_code == 200
    assert client.delete(f"{AUDIO}/gallery").json() == {"removed": 1}
    assert client.get(f"{AUDIO}/gallery/{part}/file").status_code == 200
    assert client.delete(f"{AUDIO}/gallery/{part}").json() == {"deleted": True}
    assert client.get(f"{AUDIO}/gallery/{part}/file").status_code == 404


def test_run_makes_parts_for_speak_and_clone_and_a_joined_story_is_a_normal_clip(client, stub):
    stub["use"]("VoxCPM2-GGUF", _clone_info(("speak", "clone"), "optional"))
    ref = {"reference": {"input_id": _input(ALICE)}}
    parts = []
    for workflow in ("speak", "clone"):
        body = {"workflow": workflow, "text": "Hi.", "inputs": ref, "part": True}
        got = client.post(f"{AUDIO}/run", json = body).json()
        assert [clip["role"] for clip in got["clips"]] == ["part"]
        parts.append(got["clips"][0]["id"])
    assert _ids(client) == set()
    body = {"lines": [{"clip_id": p, "text": "Hi."} for p in parts], "prompt": "x", "kind": "story"}
    story = client.post(f"{AUDIO}/gallery/join", json = body).json()
    assert story["role"] == "story" and _ids(client) == _library() == {story["id"]}
    assert all(client.get(f"{AUDIO}/gallery/{p}/file").status_code == 404 for p in parts)


def test_a_full_gallery_loses_no_clip_while_a_story_is_made(client, stub, monkeypatch):
    stub["use"](*_KOKORO)
    older = [_clip(0.1) for _ in range(4)]
    monkeypatch.setenv("UNSLOTH_AUDIO_GALLERY_MAX_CLIPS", "4")
    monkeypatch.setenv("UNSLOTH_AUDIO_GALLERY_MAX_BYTES", "30000")
    parts = _parts(client, 50)
    assert _ids(client) == set(older)
    for n, clip_id in enumerate(older):
        _age(clip_id, 1 - n / 100)
    newest = _clip(0.1)
    assert _ids(client) == {*older[1:], newest}
    assert all(_meta(p) is not None for p in parts)


@pytest.mark.parametrize("next_is_a_part", [False, True])
def test_parts_a_week_old_go_when_the_next_clip_is_saved(client, stub, next_is_a_part):
    stub["use"](*_KOKORO)
    clip = _clip(0.1)
    old, recent = _parts(client, 2)
    _age(clip, 30)
    _age(old, 7.1)
    _age(recent, 6.9)
    assert _meta(old) is not None
    _generate(client, part = next_is_a_part)
    assert _meta(old) is None and _meta(recent) is not None and _meta(clip) is not None


def test_parts_over_the_size_cap_go_oldest_first_but_never_new_ones(client, monkeypatch):
    clip = _clip(0.1)
    oldest, older, old, new = (_clip(0.5, role = "part") for _ in range(4))
    for part, days in ((oldest, 3), (older, 2), (old, 1)):
        _age(part, days)
    size = run_as(ALICE, lambda: audio_gallery.audio_path(new)).stat().st_size
    monkeypatch.setattr(audio_gallery, "_PART_MAX_BYTES", size * 5 // 2)
    _clip(0.1)
    assert [_meta(p) is not None for p in (oldest, older, old, new)] == [False, False, True, True]
    monkeypatch.setattr(audio_gallery, "_PART_MAX_BYTES", 0)
    _clip(0.1)
    assert _meta(old) is None and _meta(new) is not None and _meta(clip) is not None


def test_a_join_under_way_keeps_its_old_parts(client, monkeypatch):
    parts = [_clip(0.1, role = "part") for _ in range(2)]
    for part in parts:
        _age(part, 7.1)
    real = audio_process.join

    def join(*args):
        _clip(0.1)
        return real(*args)

    monkeypatch.setattr(audio_process, "join", join)
    body = {"lines": [{"clip_id": p, "text": "x"} for p in parts], "prompt": "x", "kind": "story"}
    got = client.post(f"{AUDIO}/gallery/join", json = body)
    assert got.status_code == 200, got.text


@pytest.mark.parametrize(
    "path, body",
    [
        ("generate", {"part": True, "take": 1, "group_id": GROUP}),
        ("run", {"workflow": "speak", "text": "x", "part": True, "take": 1, "group_id": GROUP}),
        ("run", {"workflow": "music", "mode": "song", "text": "x", "part": True}),
        ("run", {"workflow": "separate", "part": True}),
    ],
)
def test_a_part_is_speech_and_not_a_take(client, path, body):
    messages = {"messages": [{"role": "user", "content": "x"}]} if path == "generate" else {}
    assert client.post(f"{AUDIO}/{path}", json = {**messages, **body}).status_code == 422


def test_a_model_says_what_it_can_be_set_to_before_it_is_opened(isolated, monkeypatch):
    from core.inference import audio_cpp_backend, audio_cpp_models

    asked = []

    class Model:
        unsupported = None
        audio_type = "audiocpp_music"

    def resolve(identifier, *, network = True):
        asked.append(network)
        return Model() if network else None

    monkeypatch.setattr(audio_cpp_models, "resolve", resolve)
    monkeypatch.setattr(
        audio_cpp_backend, "model_info_fields", lambda model: {"audio_options": [{"name": "seed"}]}
    )
    monkeypatch.setattr(audio_tools.account_access, "require_model_access", lambda name: None)
    monkeypatch.setattr(audio_cpp_models, "vouched_repos", lambda: {"zyphra/zonos2-gguf": "zonos2"})
    client = _client()
    for known in ("audio-cpp/audio.cpp-gguf/ACE-Step1.5-GGUF", "Zyphra/ZONOS2-GGUF"):
        answer = client.get(f"{AUDIO}/model-options", params = {"model": known})
        assert answer.status_code == 200
        assert answer.json() == {
            "audio_type": "audiocpp_music",
            "audio_options": [{"name": "seed"}],
            "active_model": known,
        }
        assert asked == [False, True]
        asked.clear()
    not_here = Model()
    not_here.unsupported = "Variant 'Q8_0' not found. Available variants: BF16"
    monkeypatch.setattr(
        audio_cpp_models, "resolve", lambda _id, *, network = True: Model() if network else not_here
    )
    answer = client.get(f"{AUDIO}/model-options", params = {"model": "Zyphra/ZONOS2-GGUF"})
    assert answer.status_code == 200
    monkeypatch.setattr(audio_cpp_models, "resolve", resolve)
    for other in ("/etc/passwd", "audio-cpp/audio.cpp-gguf/../secret", "someone/else"):
        assert client.get(f"{AUDIO}/model-options", params = {"model": other}).status_code == 404
    assert asked == []
