# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import random
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from core.inference import tools
from utils.account_context import OWNER, AccountContext, run_as
from utils.media_playlist import PlaylistRefused
from utils.security import dataset_media

ALICE = AccountContext("a" * 32, "alice")
LINK = "https://audio.example/clips/one.wav?size=full"
CLIP = b"RIFF" + bytes(range(256))


@pytest.fixture
def opened():
    return []


@pytest.fixture
def loaders(opened):
    """A stand-in for transformers.audio_utils that notes what it is given."""

    def note(audio, options):
        is_file = isinstance(audio, str) and os.path.isfile(audio)
        opened.append((audio, Path(audio).read_bytes() if is_file else None, options))
        return "samples"

    def load_audio(
        audio,
        sampling_rate = 16000,
        **kwargs,
    ):
        return note(audio, {"sampling_rate": sampling_rate, **kwargs})

    def load_audio_as(audio, return_format, **kwargs):
        return note(audio, {"return_format": return_format, **kwargs})

    module = types.ModuleType("transformers.audio_utils")
    module.load_audio, module.load_audio_as = load_audio, load_audio_as
    dataset_media._patch(module)
    return module


@pytest.fixture
def fetch(monkeypatch):
    """Answers the guarded fetch from a list of (error, body, headers); the last one repeats."""
    calls, waits = [], []
    answers = [(None, CLIP, [])]

    def fetch_url_raw(
        url,
        meta_out = None,
        **kwargs,
    ):
        error, body, headers = answers[min(len(calls), len(answers) - 1)]
        calls.append((url, kwargs))
        if error is None:
            meta_out["headers"] = headers
        return error, body, ""

    monkeypatch.setattr(tools, "_fetch_url_raw", fetch_url_raw)
    monkeypatch.setattr(time, "sleep", waits.append)
    return types.SimpleNamespace(calls = calls, answers = answers, waits = waits)


def test_a_link_is_fetched_by_studio_and_opened_as_a_file(loaders, fetch, opened):
    assert run_as(ALICE, loaders.load_audio, LINK, sampling_rate = 8000) == "samples"
    assert run_as(ALICE, loaders.load_audio, audio = LINK) == "samples"
    assert run_as(ALICE, loaders.load_audio_as, LINK, "base64", force_mono = True) == "samples"

    assert [url for url, _ in fetch.calls] == [LINK] * 3
    assert all(kwargs["raw_bytes_max"] for _, kwargs in fetch.calls)
    assert [body for _, body, _ in opened] == [CLIP] * 3
    assert [options for *_, options in opened] == [
        {"sampling_rate": 8000},
        {"sampling_rate": 16000},
        {"return_format": "base64", "force_mono": True},
    ]
    for path, *_ in opened:
        assert path.endswith(".wav")
        assert not os.path.exists(path)


def test_a_refused_link_never_reaches_the_loader(loaders, fetch, opened):
    fetch.answers[:] = [("Blocked: not a public address", "", [])]
    for load, args in ((loaders.load_audio, ()), (loaders.load_audio_as, ("base64",))):
        with pytest.raises(OSError, match = "Blocked"):
            run_as(ALICE, load, LINK, *args)
    assert len(fetch.calls) == 2
    assert not opened and not fetch.waits


def test_the_real_fetch_refuses_a_local_address_and_keeps_the_seed(loaders, opened):
    before = random.getstate()
    with pytest.raises(OSError, match = "Blocked"):
        run_as(ALICE, loaders.load_audio, "http://127.0.0.1:9/clip.wav")
    assert not opened
    assert random.getstate() == before


@pytest.mark.parametrize("source", [LINK, "http://127.0.0.1:9/clip.wav"])
def test_the_owner_keeps_the_original_loader(loaders, fetch, opened, source):
    run_as(OWNER, loaders.load_audio, source)
    assert opened == [(source, None, {"sampling_rate": 16000})]
    assert not fetch.calls


@pytest.mark.parametrize("source", [[0.0, 0.5], "clips/one.wav", "data:audio/wav;base64,UklGRg=="])
def test_audio_that_is_not_a_link_is_left_alone(loaders, fetch, opened, source):
    run_as(ALICE, loaders.load_audio, source)
    assert opened[0][0] is source
    assert not fetch.calls


def test_a_playlist_is_not_opened(loaders, fetch, opened):
    fetch.answers[:] = [(None, b"#EXTM3U\nhttps://audio.example/other.ts\n", [])]
    with pytest.raises(PlaylistRefused):
        run_as(ALICE, loaders.load_audio, LINK)
    assert not opened


def test_a_failed_or_cut_off_download_is_tried_again(loaders, fetch, opened):
    length = [("Content-Length", str(len(CLIP)))]
    fetch.answers[:] = [
        ("Failed to fetch URL: timed out", "", []),
        (None, CLIP[:20], length),
        (None, CLIP, length),
    ]
    run_as(ALICE, loaders.load_audio, LINK)
    assert [body for _, body, _ in opened] == [CLIP]
    assert fetch.waits == [1, 2]


def test_a_decoder_error_is_not_hidden_by_the_cleanup(fetch, monkeypatch):
    held = []

    def load_audio(audio):
        held.append(audio)
        raise ValueError("not a sound file")

    module = types.ModuleType("transformers.audio_utils")
    module.load_audio = load_audio
    dataset_media._patch(module)
    remove = os.unlink

    def in_use(path, *args, **kwargs):
        raise PermissionError(f"in use: {path}")

    monkeypatch.setattr(os, "unlink", in_use)
    try:
        with pytest.raises(ValueError, match = "not a sound file"):
            run_as(ALICE, module.load_audio, LINK)
    finally:
        remove(held[0])


def test_a_download_that_keeps_failing_ends_with_its_reason(loaders, fetch, opened):
    fetch.answers[:] = [("Failed to fetch URL: HTTP 503", "", [])]
    with pytest.raises(OSError, match = "HTTP 503"):
        run_as(ALICE, loaders.load_audio, LINK)
    assert len(fetch.calls) == 5
    assert not opened


@pytest.mark.parametrize(
    "importer, name",
    [
        ("transformers.processing_utils", "load_audio"),
        ("transformers.audio_utils", "load_audio_as"),
    ],
)
def test_the_library_is_guarded_wherever_it_is_imported(importer, name):
    pytest.importorskip("transformers")
    snippet = (
        "import importlib\n"
        "from utils.security import dataset_media\n"
        "dataset_media.install()\n"
        f"load = getattr(importlib.import_module({importer!r}), {name!r})\n"
        "assert getattr(load, dataset_media._MARK, False)\n"
        "dataset_media.install()\n"
        f"assert getattr(importlib.import_module('transformers.audio_utils'), {name!r}) is load\n"
        "print('GUARDED')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd = Path(__file__).resolve().parents[1],
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "GUARDED" in result.stdout
