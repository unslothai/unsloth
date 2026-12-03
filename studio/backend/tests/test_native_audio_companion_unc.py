# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Hub audio metadata must not point the pre-consent review at a Windows network share."""

import sys
import types
from pathlib import Path

import pytest

if "structlog" not in sys.modules:

    class _DummyLogger:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: None

    sys.modules["structlog"] = types.SimpleNamespace(
        BoundLogger = _DummyLogger,
        get_logger = lambda *args, **kwargs: _DummyLogger(),
    )

from core.inference import native_audio as na
from utils.datasets import remote_images

SHARE = r"\\evil.example\share\codec"


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setattr(remote_images, "_WINDOWS", True)
    touched = []
    for name in ("is_dir", "is_file", "exists", "stat", "iterdir"):
        real = getattr(Path, name)

        def spy(
            self,
            *a,
            _real = real,
            **k,
        ):
            touched.append(str(self))
            return _real(self, *a, **k)

        monkeypatch.setattr(Path, name, spy)
    return touched


def _metadata(monkeypatch, files):
    monkeypatch.setattr(
        na,
        "_read_audio_metadata",
        lambda model, filename, hf_token = None, **kw: files.get((model, filename), {}),
    )


def test_hub_codec_on_a_share_is_refused_before_it_is_touched(windows, monkeypatch):
    _metadata(monkeypatch, {("someone/tts", "config.json"): {"audio_tokenizer_id": SHARE}})
    with pytest.raises(ValueError, match = "network share"):
        na.native_audio_security_targets("someone/tts", "higgs_tts3")
    assert not [t for t in windows if "evil.example" in t]


def test_hub_companion_adapter_base_on_a_share_is_refused(windows, monkeypatch):
    _metadata(
        monkeypatch,
        {
            ("someone/tts", "config.json"): {"audio_tokenizer_id": "someone/codec"},
            ("someone/codec", "adapter_config.json"): {"base_model_name_or_path": SHARE},
        },
    )
    with pytest.raises(ValueError, match = "network share"):
        na.native_audio_security_targets("someone/tts", "higgs_tts3")
    assert not [t for t in windows if "evil.example" in t]


def test_hub_codec_and_local_folder_are_unchanged(windows, monkeypatch, tmp_path):
    _metadata(
        monkeypatch, {("someone/tts", "config.json"): {"audio_tokenizer_id": "someone/codec"}}
    )
    assert na.native_audio_security_targets("someone/tts", "higgs_tts3") == [
        "someone/tts",
        "someone/codec",
    ]
    # The user's own folder may name a codec on their own NAS.
    _metadata(monkeypatch, {(str(tmp_path), "config.json"): {"audio_tokenizer_id": SHARE}})
    monkeypatch.setattr(na, "_companion_adapter_base", lambda companion, hf_token = None: None)
    assert na.native_audio_security_targets(str(tmp_path), "higgs_tts3") == [str(tmp_path), SHARE]
