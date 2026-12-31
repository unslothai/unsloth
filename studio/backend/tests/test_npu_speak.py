# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Speech from the NPU: the real routes and flm_host.py over a fake FastFlowLM, POSIX only."""

from __future__ import annotations

import io
import json
import sys
import threading
import wave
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))

from auth.authentication import authenticated_via_api_key, get_current_subject  # noqa: E402
from core.inference import audio_gallery, model_slots, npu_speech, npu_tts  # noqa: E402
from core.inference import npu_backend as nb  # noqa: E402
from routes import inference, npu as npu_routes  # noqa: E402
from test_npu_dictation import (  # noqa: E402, F401 -- npu is a fixture
    ASR_TAG,
    CHAT,
    _chat,
    _wait_until,
    npu,
    pytestmark,
)

CUSTOM, BASE = npu_tts.CUSTOM_VOICE_MODEL, npu_tts.BASE_MODEL
CUSTOM_TAG, BASE_TAG = nb.NPU_TTS_CHECKPOINTS
CLIP_BYTES = 1920 * 2 * 4


@pytest.fixture
def speech(npu):  # noqa: F811
    """The dictation fixture with both speech models downloaded."""
    flm = npu.root / "cache" / "bin" / "flm" / "npu"
    listing = json.loads((flm / "model_list.json").read_text())
    files = json.loads((flm / "model_info.json").read_text())
    installed = json.loads((npu.fake.folder / "installed.json").read_text())
    listing["models"]["qwen3-tts"] = {}
    for tag, model in ((CUSTOM_TAG, CUSTOM), (BASE_TAG, BASE)):
        name = model.split("/")[1]
        entry = {"name": name, "url": f"https://huggingface.co/{model}", "files": ["model.q4nx"]}
        listing["models"]["qwen3-tts"][tag.split(":")[1]] = entry
        files[tag] = [{"path": "model.q4nx", "size": 4, "oid": "x"}]
        weights = npu._flm_model_dir / "models" / name / "model.q4nx"
        weights.parent.mkdir(parents = True)
        weights.write_bytes(b"data")
        installed.append(tag)
    (flm / "model_list.json").write_text(json.dumps(listing))
    (flm / "model_info.json").write_text(json.dumps(files))
    (npu.fake.folder / "installed.json").write_text(json.dumps(installed))
    return npu


@pytest.fixture(params = [False, True], ids = ["one_model", "kept_models"])
def multi_model(request, monkeypatch):
    from utils import multi_model_settings
    monkeypatch.setattr(multi_model_settings, "get_multi_model_enabled", lambda: request.param)


@pytest.fixture
def client(speech, monkeypatch):
    saved = []

    def save(wav_bytes, meta):
        saved.append(meta)
        clip = {"id": "clip", "url": "/clip", "sample_rate": 24000, "duration_s": 1.0}
        return {**clip, **meta}

    monkeypatch.setattr(audio_gallery, "save", save)
    app = FastAPI()
    app.include_router(inference.router, prefix = "/v1")
    app.include_router(npu_routes.router, prefix = "/npu")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    with TestClient(app) as http:
        http.saved = saved
        yield http


def _frames(wav: bytes) -> tuple[int, int]:
    with wave.open(io.BytesIO(wav)) as clip:
        return clip.getframerate(), clip.getnframes() * clip.getsampwidth()


def _clip(path: Path, seconds: float) -> Path:
    with wave.open(str(path), "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(24000)
        clip.writeframes(b"\0\0" * int(24000 * seconds))
    return path


def test_the_speech_api_speaks_without_a_chat_model(client, speech):
    loaded = client.post("/v1/load", json = {"model_path": CUSTOM})
    assert loaded.status_code == 200, loaded.text
    assert loaded.json()["is_npu"] and loaded.json()["audio_workflows"] == ["speak"]
    (serve,) = speech.fake.rows("serve")
    assert serve[0] == CUSTOM_TAG and "--tts" not in serve

    reply = client.post(
        "/v1/audio/speech",
        json = {
            "input": "Hello from the NPU.", "voice": "ryan", "language": "en-US", "speed": 1.25,
            "instructions": "Speak happily.", "response_format": "wav",
        },
    )  # fmt: skip
    assert reply.status_code == 200, reply.text
    assert _frames(reply.content) == (24000, CLIP_BYTES)
    (body,) = speech.fake.rows("speech")
    assert isinstance(body.pop("seed"), int)
    # No speed: FastFlowLM refuses any but 1.0. No frame limit: it speaks to the end of the text.
    assert body == {
        "model": CUSTOM_TAG, "response_format": "pcm", "input": "Hello from the NPU.",
        "voice": "ryan", "language": "english", "instructions": "Speak happily.",
    }  # fmt: skip


def test_speech_loads_beside_the_chat_model_and_leaves_without_it(client, speech, multi_model):
    speech.load(CHAT, 4096, "--pmode turbo")
    before = speech.resident()
    # What the Speak page and read-aloud send.
    ask = {"model_path": CUSTOM, "alongside": True, "load_request_id": "one"}
    assert client.post("/v1/load", json = ask).status_code == 200
    assert model_slots.slots == []
    beside = speech.fake.rows("serve")[-1]
    assert beside[0] == "qwen3:0.6b" and beside[beside.index("--tts") + 1] == CUSTOM_TAG
    assert beside[-4:] == ["--ctx-len", "4096", "--pmode", "turbo"]
    assert speech.resident() == before and _chat(speech).json() == {"model": "qwen3:0.6b"}

    assert client.post("/v1/unload", json = {"model_path": CUSTOM}).status_code == 200
    assert "--tts" not in speech.fake.rows("serve")[-1]
    assert npu_tts.loaded_model() is None and speech.resident() == before
    assert _chat(speech).json() == {"model": "qwen3:0.6b"}


def test_the_two_speech_models_swap_and_dictation_stays(speech):
    speech.load_speech(ASR_TAG)
    npu_tts.load(CUSTOM)
    npu_tts.load(BASE)
    assert npu_tts.loaded_model() == BASE
    serve = speech.fake.rows("serve")[-1]
    assert serve[0] == BASE_TAG and serve[-2:] == ["--asr", ASR_TAG]
    assert len(speech.fake.rows("serve")) == 3


def test_a_failed_speech_load_brings_the_chat_model_back(client, speech):
    speech.load(CHAT, 4096)
    before = speech.resident()
    speech.fake.flag("tts_fails")
    refused = client.post("/v1/load", json = {"model_path": CUSTOM})
    assert refused.status_code == 400 and "out of NPU memory" in refused.text
    assert npu_tts.loaded_model() is None and speech.resident() == before
    assert _chat(speech).json() == {"model": "qwen3:0.6b"}


def test_a_running_reply_refuses_the_speech_model(client, speech):
    speech.load(CHAT, 4096)
    speech.fake.flag("hold_chat")
    chat = threading.Thread(target = _chat, args = (speech,))
    chat.start()
    _wait_until(lambda: speech.fake.rows("chat"))
    assert client.post("/v1/load", json = {"model_path": CUSTOM}).status_code == 409
    speech.fake.flag("release")
    chat.join(30)
    assert len(speech.fake.rows("serve")) == 1


def test_long_text_goes_out_in_whole_sentences_that_a_chat_can_run_between(speech):
    npu_tts.load(CUSTOM)
    sentences = [f"Sentence {i} is here to fill the page with words." for i in range(40)]
    stats: dict = {}
    wav, rate = npu_tts.synthesize(CUSTOM, " ".join(sentences), seed = 7, stats = stats)
    sent = [row["input"] for row in speech.fake.rows("speech")]
    assert len(sent) > 1 and " ".join(sent) == " ".join(sentences)
    assert all(len(piece) <= 600 and piece.endswith(".") for piece in sent)
    assert {row["seed"] for row in speech.fake.rows("speech")} == {7}
    assert (rate, _frames(wav)) == (24000, (24000, CLIP_BYTES * len(sent)))
    assert stats["stats"] == {"seed": 7, "ignored_options": [], "truncated": False}


@pytest.mark.parametrize("text", ["你好。" * 400, "word " * 400, "x" * 1500])
def test_text_without_latin_sentence_ends_is_still_split_and_kept_whole(text):
    pieces = npu_tts._pieces(text)
    assert all(0 < len(piece) <= 600 for piece in pieces)
    assert "".join("".join(pieces).split()) == "".join(text.split())


def test_stopping_closes_the_request_so_the_next_chat_runs(speech):
    speech.load(CHAT, 4096)
    npu_tts.load(CUSTOM)
    speech.fake.flag("hold_tts")
    cancel, outcome = threading.Event(), []

    def speak():
        try:
            npu_tts.synthesize(CUSTOM, "A sentence. " * 200, cancel_event = cancel)
        except Exception as exc:  # noqa: BLE001 - asserted below
            outcome.append(exc)

    speaking = threading.Thread(target = speak)
    speaking.start()
    _wait_until(lambda: speech.fake.rows("speech"))
    cancel.set()
    speaking.join(30)
    assert isinstance(outcome[0], npu_speech.SpeechCancelled)
    _wait_until(lambda: speech.fake.rows("cancelled") == ["/v1/audio/speech"])
    assert len(speech.fake.rows("speech")) == 1
    assert _chat(speech).json() == {"model": "qwen3:0.6b"}


def test_a_forced_unload_stops_the_speech_and_a_plain_one_waits(client, speech):
    speech.load(CHAT, 4096)
    npu_tts.load(CUSTOM)
    speech.fake.flag("hold_tts")
    replies = []
    ask = {"input": "Hello.", "response_format": "wav", "model": CUSTOM}
    speaking = threading.Thread(
        target = lambda: replies.append(client.post("/v1/audio/speech", json = ask).status_code)
    )
    speaking.start()
    _wait_until(lambda: speech.fake.rows("speech"))
    unload = {"model_path": CUSTOM}
    assert client.post("/v1/unload", json = unload).status_code == 409
    assert (
        client.post("/v1/unload", json = {**unload, "force_cancel_active": True}).status_code == 200
    )
    speaking.join(30)
    assert replies == [499] and npu_tts.loaded_model() is None
    assert _chat(speech).json() == {"model": "qwen3:0.6b"}


def test_a_clone_sends_the_clip_and_its_transcript(client, speech, tmp_path, monkeypatch):
    from core.inference import audio_inputs

    reference = _clip(tmp_path / "ref.wav", 2)
    source = audio_inputs.Source("voice", "v1", reference, "My voice")
    monkeypatch.setattr(audio_inputs, "prepare_reference", lambda ref: (source, reference))
    assert client.post("/v1/load", json = {"model_path": BASE}).json()["audio_tools"] == ["clone"]
    run = {
        "workflow": "clone", "text": "Hello.", "language": "German", "seed": 3,
        "inputs": {"reference": {"voice_id": "v1"}, "reference_text": "What I said."},
    }  # fmt: skip
    reply = client.post("/v1/audio/run", json = run)
    assert reply.status_code == 200, reply.text
    (body,) = speech.fake.rows("speech")
    assert body.pop("ref_audio")
    assert body == {
        "model": BASE_TAG, "response_format": "pcm", "input": "Hello.", "seed": 3,
        "language": "german", "ref_text": "What I said.", "x_vector_only": False,
    }  # fmt: skip
    assert client.saved[0]["workflow"] == "clone"

    run["options"] = {"x_vector_only_mode": True}
    assert client.post("/v1/audio/run", json = run).status_code == 200
    assert speech.fake.rows("speech")[-1]["x_vector_only"] is True
    assert "ref_text" not in speech.fake.rows("speech")[-1]


def test_what_the_model_cannot_do_is_said_before_it_is_asked(client, speech, tmp_path):
    client.post("/v1/load", json = {"model_path": BASE})
    plain = client.post("/v1/audio/speech", json = {"input": "Hi", "response_format": "wav"})
    assert plain.status_code == 400 and "cloned from a recording" in plain.text
    with pytest.raises(nb.NpuError, match = "between half a second and 30 seconds"):
        npu_tts.synthesize(BASE, "Hi", reference = _clip(tmp_path / "short.wav", 0.2))

    client.post("/v1/load", json = {"model_path": CUSTOM})
    ask = {"input": "Hi", "response_format": "wav"}
    assert client.post("/v1/audio/speech", json = {**ask, "language": "uk"}).status_code == 400
    odd = client.post("/v1/audio/speech", json = {**ask, "audio_options": {"voice": "nobody"}})
    assert odd.status_code == 400 and "vivian" in odd.text
    assert speech.fake.rows("speech") == []


def test_a_model_that_is_not_loaded_is_named(client, speech):
    reply = client.post("/v1/audio/speech", json = {"input": "Hi", "model": CUSTOM})
    assert reply.status_code == 404 and "is not loaded" in reply.text


def test_status_and_the_model_list_offer_it_to_read_aloud(client, speech):
    assert {row["id"] for row in client.get("/npu/status").json()["tts_models"]} == {CUSTOM, BASE}
    speech.load(CHAT, 4096)
    client.post("/v1/load", json = {"model_path": CUSTOM})
    answer = client.get("/v1/status")
    assert answer.status_code == 200, answer.text
    status = answer.json()
    # Chat stays the active model.
    assert status["active_model"] != CUSTOM and CUSTOM in status["serving_checkpoints"]
    assert len(status["serving"]) == len(status["serving_quants"]) == 2
    own = client.get("/v1/status", params = {"model": CUSTOM}).json()
    assert own["audio_type"] == "npu_tts" and own["audio_workflows"] == ["speak"]
    rows = [m for m in client.get("/v1/models").json()["data"] if m["id"] == CUSTOM]
    assert len(rows) == 1 and rows[0]["audio_workflows"] == ["speak"]
    assert "vivian" in json.dumps(rows[0]["audio_voices"])
    speech.unload()
    assert client.get("/v1/status").json()["active_model"] == CUSTOM


def test_a_take_cut_at_the_frame_limit_says_so(client, speech):
    client.post("/v1/load", json = {"model_path": CUSTOM})
    speech.fake.flag("cut_short")
    message = {"messages": [{"role": "user", "content": "Hello."}], "max_tokens": 50}
    reply = client.post("/v1/audio/generate", json = message).json()
    assert reply["choices"][0]["finish_reason"] == "length"
    assert speech.fake.rows("speech")[0]["max_new_tokens"] == 50
