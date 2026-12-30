# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from collections import Counter
from pathlib import Path

import pytest

from core.inference import audio_cpp_files, audio_cpp_server
from core.inference import audio_cpp_models as acm
from hub.services.models import cache_inventory
from studio.backend.tests.test_audio_cpp_models import _gguf_bytes
from utils.scan_memo import scan_memo

SPEC = {"family": "kokoro_tts", "tasks": ["tts"]}


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(acm, "_hub_cache", lambda: tmp_path)
    monkeypatch.setattr(audio_cpp_files, "_hub_cache", lambda: tmp_path)
    monkeypatch.setattr(audio_cpp_server, "find_audio_cpp_server_binary", lambda: None)
    monkeypatch.setattr(acm, "_known_audio_cpp_ids", set())
    acm.forget()
    yield tmp_path
    acm.forget()


def _add(cache, repo_id, **files):
    snapshot = cache / ("models--" + repo_id.replace("/", "--")) / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents = True)
    for name, data in files.items():
        (snapshot / f"{name}-q8_0.gguf").write_bytes(data)
    return {repo_id.lower(): {"repo_id": repo_id, "capabilities": {"can_chat": True}, "task": None}}


def test_every_cached_repo_is_searched_for_audio_once(cache, monkeypatch):
    chat, voice = _gguf_bytes("llama"), _gguf_bytes(family = "kokoro_tts", spec = SPEC)
    rows = {}
    for n in range(12):
        rows |= _add(cache, f"Someone/Chat-{n}-GGUF", chat = chat)
    rows |= _add(cache, "Ann/Voice-GGUF", kokoro = voice)
    # Cached in another folder: this one does not hold them.
    rows |= {
        f"else/chat-{n}": {"repo_id": f"Else/Chat-{n}", "capabilities": {"can_chat": True}}
        for n in range(4)
    }
    searched, listed = Counter(), []
    glob, iterdir = Path.glob, Path.iterdir

    def counted_glob(self, pattern, **kwargs):
        searched[self.parent.parent.name, pattern] += 1
        return glob(self, pattern, **kwargs)

    def counted_iterdir(self):
        if self == cache:
            listed.append(self)
        return iterdir(self)

    monkeypatch.setattr(Path, "glob", counted_glob)
    monkeypatch.setattr(Path, "iterdir", counted_iterdir)
    with scan_memo():
        cache_inventory._apply_audio_cpp_models(rows)
    found = rows.pop("ann/voice-gguf")
    assert (found["audio_tools"], found["load_id"]) == (["speak"], "Ann/Voice-GGUF")
    assert found["capabilities"]["can_chat"] is False
    assert all(row["capabilities"] == {"can_chat": True} for row in rows.values())
    assert not any("audio_tools" in row for row in rows.values())
    assert len(searched) == 13 * 3 and set(searched.values()) == {1}
    # Once for the models, once to look up the repos that are not here.
    assert len(listed) <= 2


def test_a_repo_folder_is_found_whatever_the_case_of_its_name(cache):
    _add(cache, "Ann/Voice-GGUF", kokoro = _gguf_bytes(family = "kokoro_tts", spec = SPEC))
    with scan_memo():
        assert acm.snapshot_dirs("ann/missing") == []
        for name in ("Ann/Voice-GGUF", "ann/voice-gguf"):
            assert [p.name for p in acm.snapshot_dirs(name)] == ["a" * 40]
            assert acm.is_audio_cpp_repo(name)
    assert [p.name for p in acm.snapshot_dirs("ann/VOICE-gguf")] == ["a" * 40]
