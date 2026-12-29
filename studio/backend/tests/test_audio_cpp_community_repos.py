# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from types import SimpleNamespace

import pytest

from core.inference import audio_cpp_files, audio_cpp_search, audio_cpp_server
from core.inference import audio_cpp_models as acm
from core.inference.audio_cpp_models import AudioCppHeader, RepoFile
from hub.utils import state_dir

CHAT = AudioCppHeader("llama", None, None)


def _header(family, *tasks):
    return AudioCppHeader("audiocpp", family, {"family": family, "tasks": list(tasks)})


@pytest.fixture(autouse = True)
def no_runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(acm, "_hub_cache", lambda: tmp_path)
    monkeypatch.setattr(audio_cpp_files, "_hub_cache", lambda: tmp_path)
    monkeypatch.setattr(state_dir, "cache_root", lambda: tmp_path / "studio-cache")
    monkeypatch.setattr(audio_cpp_server, "find_audio_cpp_server_binary", lambda: None)
    monkeypatch.setattr(acm, "runtime_knows_family", lambda family: None)
    monkeypatch.setattr(acm, "_listing_cache", {})
    monkeypatch.setattr(acm, "_known_audio_cpp_ids", set())
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    acm.forget()
    audio_cpp_search.forget_searches()
    yield
    acm.forget()
    audio_cpp_search.forget_searches()


def test_public_listing_stays_anonymous_after_an_ordinary_lookup(monkeypatch):
    seen = []

    def api(token):
        seen.append(token)
        return SimpleNamespace(list_repo_tree = lambda *a, **kw: [])

    monkeypatch.setattr("huggingface_hub.HfApi", api)
    for token in (None, False, False):
        assert acm.list_files("someone/mixed", hf_token = token) == ([], True)
    assert seen == [None, False]


def test_each_file_of_a_mixed_repo_is_what_its_own_header_says():
    repo = {
        "Kokoro/kokoro-q8_0.gguf": _header("kokoro_tts"),
        "ASR/parakeet-q8_0.gguf": _header("parakeet_tdt"),
        "Demucs/htdemucs-f16.gguf": _header("htdemucs"),
        "Chat/chat-Q4_K_M.gguf": CHAT,
    }

    def build(wanted = None):
        ref = acm.parse_identifier("someone/mixed")
        files = [RepoFile(path, 100) for path in repo]
        return acm.build_model(ref, files, lambda group: repo[group[0].path], wanted = wanted)

    model = build()
    assert model.tool_variants == {
        "speak": "Kokoro/kokoro-q8_0",
        "separate": "Demucs/htdemucs-f16",
        "transcribe": "ASR/parakeet-q8_0",
    }
    assert [f.path for f in model.others] == ["Chat/chat-Q4_K_M.gguf"]
    assert build("ASR/parakeet-q8_0").tools == ("transcribe",)
    assert build("Chat/chat-Q4_K_M") is None


def test_search_finds_repos_by_tag_and_by_file_and_keeps_look_alikes_out(monkeypatch):
    voice, chat = ("kokoro-q8_0.gguf", _header("kokoro_tts")), ("chat-Q4_K_M.gguf", CHAT)
    hub = {
        "ann/tagged": (voice, "audiocpp", ["gguf", "audio.cpp"], 5),
        "bob/untagged": (voice, "audiocpp", ["gguf"], 9),
        "eve/chat": (chat, "llama", ["gguf"], 99),
        "eve/look-alike": (chat, "llama", ["audio.cpp"], 99),
    }

    def list_models(*, search, filter, **_kwargs):
        return [
            SimpleNamespace(
                id = repo,
                sha = repo,
                tags = tags,
                gguf = {"architecture": architecture},
                siblings = [SimpleNamespace(rfilename = path)],
                downloads = downloads,
                gated = False,
            )
            for repo, ((path, _header), architecture, tags, downloads) in hub.items()
            if filter in tags
        ]

    monkeypatch.setattr(
        "huggingface_hub.HfApi", lambda token: SimpleNamespace(list_models = list_models)
    )
    monkeypatch.setattr(acm, "_hub_listing", lambda repo, *_a: [RepoFile(hub[repo][0][0], 1000)])
    monkeypatch.setattr(acm, "read_remote_header", lambda repo, *_a, **_kw: hub[repo][0][1])
    found = audio_cpp_search.search("kokoro")
    assert [(row.id, row.tools) for row in found.models] == [
        ("bob/untagged", {"speak": "Q8_0"}),
        ("ann/tagged", {"speak": "Q8_0"}),
    ]
    assert [row.id for row in audio_cpp_search.search("").models] == ["ann/tagged"]
