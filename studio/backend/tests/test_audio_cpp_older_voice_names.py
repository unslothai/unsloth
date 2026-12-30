# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Requests that name a speaker or a described voice the way an older clip, client or GGUF does."""

import sys
from pathlib import Path

import pytest

from core.inference import audio_cpp_models as acm

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_audio_cpp_models import SPEECH_WAV, _backend_with  # noqa: E402
from test_audio_cpp_option_table import SPECS, _resolved, catalog_hub  # noqa: E402, F401

OLDER_NAMES = ("voice_id", "speaker")


def _spoken(
    model,
    options = None,
    **kw,
):
    """The request to the engine, and what the reply lists as ignored."""
    app, server = _backend_with(model, SPEECH_WAV)
    app.generate_audio_response("Hello there", audio_options = options, seed = 7, **kw)
    return server.calls[-1][1], app.last_generation_stats["ignored_options"]


def _model(folder):
    return _resolved(f"{acm.AUDIO_CPP_REPO}/{folder}")[0]


def _speakers():
    """Models that list ready-made voices while their GGUF calls that option something else."""
    for model_id in SPECS:
        declared = ((SPECS[model_id].get("spec") or {}).get("options") or {}).get("request") or ()
        older = [o["name"] for o in declared if o["name"] in OLDER_NAMES and o.get("values")]
        for model in _resolved(model_id) if older else ():
            offered = {o["name"]: o for o in acm.workflow_options(model, "speak")}
            if older[0] not in offered and "voice" in offered:
                yield model, older[0], offered["voice"]["values"]


def test_an_older_speaker_name_sends_the_same_request(catalog_hub):
    seen = set()
    for model, older, voices in _speakers():
        for voice in voices:
            wanted = _spoken(model, {"voice": voice})
            assert voice in str(wanted[0]) and wanted[1] == []
            assert _spoken(model, {older: voice}) == wanted, (model.id, voice)
        seen.add(model.family)
    assert seen >= {"neutts", "magpie_tts", "voxtral_tts"}, seen


def test_the_current_name_wins_and_an_unknown_speaker_is_reported(catalog_hub):
    model = _model("NeuTTS-2E-GGUF")
    body, ignored = _spoken(model, {"voice": "greta", "voice_id": "dave"})
    assert body["voice"] == "greta" and ignored == ["voice_id"]
    body, ignored = _spoken(model, {"voice_id": "nobody"})
    assert "voice" not in body and ignored == ["voice_id"]


@pytest.mark.parametrize(
    "folder, option",
    [
        ("Irodori-TTS-600M-v3-VoiceDesign-GGUF", "caption"),
        ("Irodori-TTS-v4-Small-GGUF", "instruction"),
    ],
)
def test_a_described_voice_reaches_the_engine(catalog_hub, folder, option):
    looks = ("A deep slow voice", "A bright quick voice")
    bodies = [_spoken(_model(folder), instructions = look)[0] for look in looks]
    assert [body["options"][option] for body in bodies] == list(looks)


def test_a_model_without_voice_design_gets_no_description(catalog_hub):
    model = _model("Irodori-TTS-500M-v3-GGUF")
    assert "caption" in model.request_keys
    body, _ = _spoken(model, instructions = "A deep slow voice")
    assert "A deep slow voice" not in str(body)
