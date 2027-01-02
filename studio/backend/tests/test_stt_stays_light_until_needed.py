# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A dictation and a /v1/models listing import transformers only when their answer depends on it."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import core.inference.stt_ggml_sidecar as ggml_module
import core.inference.stt_sidecar as stt_sidecar_module
import routes.inference as inf
from core.inference.stt_ggml_sidecar import GgmlSttSidecar
from core.inference.stt_sidecar import (
    SttLanguageError,
    _WHISPER_LANGUAGE_ALIASES,
    _known_whisper_languages,
)

_BACKEND_DIR = Path(__file__).resolve().parent.parent

_FIRST_USE = r"""
import sys
import numpy as np
import core.inference.stt_ggml_sidecar as ggml

ggml.ensure_engine_available = lambda: "whisper-server"
ggml._cached_model_path = lambda *args, **kwargs: "ggml.bin"
ggml._decode_audio_bounded = lambda audio, cancel_event = None: np.full(16000, 0.1, dtype = np.float32)
sidecar = ggml.GgmlSttSidecar()
sidecar.load = lambda *args, **kwargs: None
sidecar._post_inference = lambda *args, **kwargs: {"text": "hello"}
for language in (None, "en-US", "yue"):
    assert sidecar.transcribe(b"clip", language = language)["text"] == "hello"
assert "transformers" not in sys.modules, "the first dictation imported transformers"

import routes.inference as inf
assert inf._stt_model_objects(1) == []
assert "transformers" not in sys.modules, "a listing without a Whisper copy imported transformers"
assert "torch" not in sys.modules, "a listing without a Whisper copy imported torch"
print("STAYS_LIGHT")
"""


def test_first_dictation_and_listing_do_not_import_transformers(tmp_path):
    env = {
        **os.environ,
        "UNSLOTH_HOME": str(tmp_path / "unsloth"),
        "UNSLOTH_STUDIO_HOME": str(tmp_path / "unsloth" / "studio"),
        "HF_HOME": str(tmp_path / "hf"),
        "HF_HUB_CACHE": str(tmp_path / "hf" / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(tmp_path / "hf" / "hub"),
        # The listing also scans the default cache, which may hold real models.
        "XDG_CACHE_HOME": str(tmp_path / "xdg"),
        "HF_HUB_OFFLINE": "1",
    }
    result = subprocess.run(
        [sys.executable, "-c", _FIRST_USE],
        cwd = _BACKEND_DIR,
        env = env,
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr[-5000:]}"
    assert "STAYS_LIGHT" in result.stdout


def test_language_codes_match_the_installed_transformers():
    pytest.importorskip("transformers")
    from transformers.models.whisper.tokenization_whisper import LANGUAGES

    codes = stt_sidecar_module.WHISPER_LANGUAGE_CODES
    assert codes == frozenset(LANGUAGES) == _known_whisper_languages()


def test_language_aliases_name_known_codes():
    assert set(_WHISPER_LANGUAGE_ALIASES.values()) <= stt_sidecar_module.WHISPER_LANGUAGE_CODES


@pytest.fixture
def dictate(monkeypatch):
    monkeypatch.setattr(ggml_module, "ensure_engine_available", lambda: "whisper-server")
    monkeypatch.setattr(ggml_module, "_cached_model_path", lambda *args, **kwargs: "ggml.bin")
    monkeypatch.setattr(
        ggml_module,
        "_decode_audio_bounded",
        lambda audio, cancel_event = None: np.full(16000, 0.1, dtype = np.float32),
    )
    sidecar = GgmlSttSidecar()
    monkeypatch.setattr(sidecar, "load", lambda *args, **kwargs: None)
    monkeypatch.setattr(sidecar, "_post_inference", lambda *args, **kwargs: {"text": "hello"})
    return lambda language: sidecar.transcribe(b"clip", language = language)["language"]


def test_only_an_unlisted_language_asks_transformers(monkeypatch, dictate):
    asked = []
    known = frozenset({"en", "xx"})
    monkeypatch.setattr(
        ggml_module, "_known_whisper_languages", lambda: asked.append(True) or known
    )
    assert [dictate(code) for code in (None, "auto", "en-US", "nb")] == [None, None, "en", "no"]
    assert asked == []
    # A code only a newer transformers knows still passes, any other one is refused as before.
    assert dictate("xx") == "xx"
    with pytest.raises(SttLanguageError, match = "'qq-QQ' is not supported"):
        dictate("qq-QQ")
    assert len(asked) == 2


def test_no_language_is_refused_without_transformers(monkeypatch, dictate):
    monkeypatch.setitem(sys.modules, "transformers.models.whisper.tokenization_whisper", None)
    assert ggml_module._known_whisper_languages() is None
    assert dictate("qq") == "qq"


_CUSTOM = "org/whisper-custom"


@pytest.mark.parametrize(
    "curated, custom, resident, asks",
    [
        ((), (), None, False),
        (("small",), (), None, True),
        ((), (_CUSTOM,), None, True),
        ((), (), "tiny", True),
        ((), (), _CUSTOM, True),
    ],
)
@pytest.mark.parametrize("ready", [True, False])
def test_the_runtime_is_asked_only_for_a_copy_or_a_resident_model(
    monkeypatch, curated, custom, resident, asks, ready
):
    from core.inference import stt_audiocpp_sidecar, stt_mtmd_sidecar

    asked = []
    for module in (ggml_module, stt_mtmd_sidecar, stt_audiocpp_sidecar):
        monkeypatch.setattr(module, "is_available", lambda: False)
    monkeypatch.setattr(
        stt_sidecar_module, "is_available", lambda model = None: asked.append(model) or ready
    )
    monkeypatch.setattr(stt_sidecar_module, "is_model_downloaded", lambda model: model in curated)
    monkeypatch.setattr(
        stt_sidecar_module, "get_stt_sidecar", lambda: SimpleNamespace(loaded_model = resident)
    )
    monkeypatch.setattr(inf, "_downloaded_custom_stt_ids", lambda catalog_at: custom)

    rows = [(row["id"], row["loaded"]) for row in inf._stt_model_objects(1)]
    assert bool(asked) is asks
    expected = [("unsloth/whisper-small", False)] if curated else [(id_, False) for id_ in custom]
    if resident:
        expected = [(stt_sidecar_module.STT_MODELS.get(resident, resident), True)]
    assert rows == (expected if ready else [])
