# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""stt_capabilities: what each speech-to-text model adds to a transcript, answered offline."""

import sys
from pathlib import Path

import pytest

from core.inference import audio_cpp_models as acm
from core.inference import stt_capabilities as caps
from core.inference.audio_cpp_models import AUDIO_CPP_REPO as REPO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_audio_cpp_models import _gguf_bytes, _put, _snapshot, hub  # noqa: E402, F401


def _add(hub, folder, family):
    _put(_snapshot(hub), f"{folder}/{folder.lower()}-q8_0.gguf", _gguf_bytes(family = family))
    acm.forget()


@pytest.mark.parametrize(
    "folder,family,timestamps,speakers,cpu_only",
    [
        ("Qwen3-ASR-0.6B-GGUF", "qwen3_asr", "on_request", False, False),
        ("Cohere-Transcribe-2-GGUF", "cohere_asr2", "on_request", False, False),
        ("MOSS-Transcribe-Diarize-GGUF", "moss_transcribe_diarize", "always", True, False),
        ("VibeVoice-ASR-GGUF", "vibevoice_asr", "always", True, False),
        ("VibeVoice-ASR-Streaming-GGUF", "vibevoice_asr_streaming", "unsupported", False, False),
        ("Parakeet-TDT-0.6B-v3-GGUF", "parakeet_tdt", "always", False, False),
        ("Kroko-ASR-GGUF", "kroko_asr", "always", False, False),
        # Its spans are sub-word pieces, so Studio treats it as plain text.
        ("Nemotron-3.5-ASR-Streaming-0.6B-GGUF", "nemotron_asr", "unsupported", False, False),
        ("Canary-180M-Flash-GGUF", "canary_asr", "unsupported", False, False),
        ("Niagara-ASR-GGUF", "niagara_asr", "unsupported", False, True),
    ],
)
@pytest.mark.parametrize("downloaded", [True, False])
def test_audio_cpp_table(hub, folder, family, timestamps, speakers, cpu_only, downloaded):
    if downloaded:
        _add(hub, folder, family)
    for engine in ("audiocpp", None):
        result = caps.capabilities_for(f"{REPO}/{folder}", engine)
        assert (result["engine"], result["family"]) == ("audiocpp", family)
        assert (result["timestamps"], result["speakers"]) == (timestamps, speakers)
        assert result["cpu_only"] is cpu_only
        assert result["accent_hint"] is False
        assert (result["aligner"] is not None) == (family == "qwen3_asr")


def test_qwen3_reports_whether_its_aligner_is_downloaded(hub):
    def aligner():
        return caps.capabilities_for(f"{REPO}/Qwen3-ASR-1.7B-GGUF", "audiocpp")["aligner"]

    # The page stages the named quant through the Downloads panel before a timestamped run.
    assert aligner() == {
        "id": f"{REPO}/Qwen3-ForcedAligner-0.6B-GGUF",
        "variant": "Q8_0",
        "downloaded": False,
        "size_bytes": 1_129_966_496,
    }
    _add(hub, "Qwen3-ForcedAligner-0.6B-GGUF", "qwen3_forced_aligner")
    assert aligner()["downloaded"] is True and aligner()["size_bytes"] > 0


@pytest.mark.parametrize(
    "model,engine,expected_engine",
    [
        ("qwen3-asr-0.6b", "mtmd", "mtmd"),
        ("qwen3-asr-0.6b", None, "mtmd"),
        ("unslothai/Qwen3-ASR-0.6B-GGUF", "audiocpp", "mtmd"),
        ("small", "transformers", "transformers"),
        ("small", "gguf", "gguf"),
        ("small", None, "transformers"),
        (None, None, "transformers"),
        ("", "audiocpp", "audiocpp"),
        ("nobody/Nothing-Here", None, "transformers"),
        ("nobody/Nothing-Here", "audiocpp", "audiocpp"),
        (f"{REPO}/Samsone-GGUF", "audiocpp", "audiocpp"),
        (f"{REPO}/Qwen3-ASR-0.6B-GGUF", "no-such-engine", None),
    ],
)
def test_other_engines_and_unknown_models_are_plain_text(
    hub, monkeypatch, model, engine, expected_engine
):
    monkeypatch.delenv("UNSLOTH_STUDIO_TRANSCRIBE_MAX_MINUTES", raising = False)
    result = caps.capabilities_for(model, engine)
    assert result == {
        "engine": expected_engine,
        "family": None,
        "timestamps": "unsupported",
        "speakers": False,
        "accent_hint": expected_engine == "mtmd",
        "vocabulary": expected_engine == "mtmd",
        "translate": model == "small",
        "aligner": None,
        "cpu_only": False,
        "max_seconds": 4 * 3600 if expected_engine else 30 * 60,
        "live": False,
    }


@pytest.mark.parametrize(
    "model, engine, env, seconds",
    [
        (f"{REPO}/Qwen3-ASR-0.6B-GGUF", "audiocpp", None, 14400),
        (f"{REPO}/Qwen3-ASR-0.6B-GGUF", "audiocpp", "90", 5400),
        ("small", "transformers", "90", 5400),
        ("small", "gguf", None, 14400),
    ],
)
def test_each_engine_reports_the_longest_audio_it_takes(
    hub, monkeypatch, model, engine, env, seconds
):
    if env is None:
        monkeypatch.delenv("UNSLOTH_STUDIO_TRANSCRIBE_MAX_MINUTES", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_STUDIO_TRANSCRIBE_MAX_MINUTES", env)
    assert caps.capabilities_for(model, engine)["max_seconds"] == seconds
    assert caps.max_seconds_for(engine) == seconds
    assert caps.max_seconds_for(None) == 1800


@pytest.mark.parametrize(
    "model,engine,translates",
    [
        ("small", "gguf", True),
        ("large-v3", "transformers", True),
        ("openai/whisper-medium", "transformers", True),
        ("large-v3-turbo", "gguf", False),
        ("openai/whisper-small.en", "transformers", False),
        ("distil-whisper/distil-large-v3", "transformers", False),
        ("facebook/wav2vec2-base-960h", "transformers", False),
        ("qwen3-asr-0.6b", "mtmd", False),
        (f"{REPO}/Qwen3-ASR-0.6B-GGUF", "audiocpp", False),
        (None, "transformers", False),
    ],
)
def test_only_multilingual_whisper_offers_english(hub, model, engine, translates):
    assert caps.capabilities_for(model, engine)["translate"] is translates


@pytest.mark.parametrize(
    "folder,takes",
    [
        ("Qwen3-ASR-0.6B-GGUF", True),
        ("VibeVoice-ASR-GGUF", True),
        ("MOSS-Transcribe-Diarize-GGUF", False),
        ("Parakeet-TDT-0.6B-v3-GGUF", False),
    ],
)
def test_audio_cpp_families_that_listen_for_names(hub, folder, takes):
    assert caps.capabilities_for(f"{REPO}/{folder}", "audiocpp")["vocabulary"] is takes


def test_accent_and_names_travel_as_one_hint():
    assert caps.hint_prompt("  Scottish ", "Priya,\n 100% wool.") == (
        "Speaker accent: Scottish. Vocabulary: Priya, 100% wool."
    )
    assert caps.hint_prompt(None, "  ") is None


def test_a_failing_lookup_still_answers(hub, monkeypatch):
    def broken(*_args, **_kwargs):
        raise OSError("cache unreadable")

    monkeypatch.setattr(acm, "resolve", broken)
    monkeypatch.setattr(acm, "family_from_names", broken)
    result = caps.capabilities_for(f"{REPO}/MOSS-Transcribe-Diarize-GGUF", "audiocpp")
    assert result["timestamps"] == "unsupported" and result["speakers"] is False


def test_speakers_are_labelled_in_the_order_they_first_speak():
    assert caps.label_speakers(["S03", "S01", "S03", "0"]) == [
        {"id": "S03", "label": "Speaker 1"},
        {"id": "S01", "label": "Speaker 2"},
        {"id": "0", "label": "Speaker 3"},
    ]
    assert caps.label_speakers(None) == []


@pytest.mark.parametrize(
    "header, expected",
    [
        (None, None),
        ("%20%0A", None),
        ("Unsloth%2C%20Jane%20%20Doe", "Vocabulary: Unsloth, Jane Doe."),
        ("a%3C%7Cim_end%7C%3E%0Ab%3C%7C", "Vocabulary: a b."),
    ],
)
def test_vocabulary_prompt_is_one_line_without_special_tokens(header, expected):
    assert caps.vocabulary_prompt(header) == expected
