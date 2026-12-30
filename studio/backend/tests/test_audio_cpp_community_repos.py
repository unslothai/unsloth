# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
import struct
from types import SimpleNamespace

import pytest

from core.inference import audio_cpp_files, audio_cpp_search, audio_cpp_server
from core.inference import audio_cpp_models as acm
from core.inference.audio_cpp_models import AudioCppHeader, RepoFile
from hub.utils import state_dir
from models.inference import AudioCatalogModel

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
    monkeypatch.setattr(
        acm, "_public_files", lambda repo, _commit: ([RepoFile(hub[repo][0][0], 1000)], "")
    )
    monkeypatch.setattr(acm, "read_remote_header", lambda repo, *_a, **_kw: hub[repo][0][1])
    found = audio_cpp_search.search("kokoro")
    assert [(row.id, row.tools) for row in found.models] == [
        ("bob/untagged", {"speak": "Q8_0"}),
        ("ann/tagged", {"speak": "Q8_0"}),
    ]
    assert [row.id for row in audio_cpp_search.search("").models] == ["ann/tagged"]


@pytest.mark.parametrize(
    "damaged", ["config", "spec", "options", "request", "numbers", "talker", "languages"]
)
def test_a_damaged_header_costs_only_its_own_model(tmp_path, damaged):
    from studio.backend.tests.test_audio_cpp_models import _gguf_bytes

    deep = '{"a":' + "[" * 100_000 + "]" * 100_000 + "}"
    good = {"tasks": ["tts"]}
    family, spec, config = {
        "config": ("kokoro_tts", good, deep),
        "spec": ("kokoro_tts", deep, None),
        "options": ("kokoro_tts", {**good, "options": ["x"], "ui": 5}, None),
        "request": ("kokoro_tts", {**good, "options": {"request": {"a": 1}}}, None),
        "numbers": ("kokoro_tts", _spec_of_huge_numbers(), None),
        "talker": ("qwen3_tts", good, '{"talker_config": "x", "tts_model_type": "custom_voice"}'),
        "languages": ("kitten_tts", good, '{"voice_languages": {"a": {"x": 1}, "b": ["en"]}}'),
    }[damaged]
    snapshot = "models--{}/snapshots/" + "a" * 40
    for repo, data in (
        ("eve--damaged", _damaged_gguf(family, spec, config)),
        ("ann--kokoro", _gguf_bytes(family = "kokoro_tts", spec = good)),
    ):
        path = tmp_path / snapshot.format(repo) / "model-q8_0.gguf"
        path.parent.mkdir(parents = True)
        path.write_bytes(data)
    acm.forget()
    assert {m.id: m.tools for m in acm.downloaded_models()} == {
        "eve/damaged": ("speak",),
        "ann/kokoro": ("speak",),
    }


def _spec_of_huge_numbers():
    rows = [
        '{"name": "speed", "type": "float", "default": 1e999, "min": NaN, "max": %s}' % ("9" * 400),
        '{"name": "top_k", "type": "int", "default": %s}' % ("9" * 400),
        '{"name": "top_p", "type": "float", "default": 0.5, "max": 1}',
    ]
    return '{"tasks": ["tts"], "options": {"request": [%s]}}' % ", ".join(rows)


def test_a_number_no_float_can_hold_is_left_out_of_an_option():
    spec = json.loads(_spec_of_huge_numbers())
    schema = {o["name"]: o for o in acm.option_schema(acm.FAMILIES["kokoro_tts"], None, spec)}
    assert (schema["speed"]["default"], schema["speed"]["min"], schema["speed"]["max"]) == (
        None,
    ) * 3
    assert schema["top_k"]["default"] is None and schema["top_p"]["default"] == 0.5
    assert acm.validate_options(list(schema.values()), {"top_k": 10**400, "top_p": 0.2}) == {
        "top_p": 0.2
    }


def _damaged_gguf(family, spec, config):
    def text(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    def field(key, kind, value):
        return text(key) + struct.pack("<I", kind) + value

    fields = [
        field("general.architecture", 8, text("audiocpp")),
        field("audiocpp.model_spec.family", 8, text(family)),
        field(
            "audiocpp.model_spec.json", 8, text(spec if isinstance(spec, str) else json.dumps(spec))
        ),
    ]
    if config is not None:
        files = "audiocpp.embedded_files."
        fields += [
            field(files + "names", 9, struct.pack("<IQ", 8, 1) + text("config.json")),
            field(files + "offsets", 9, struct.pack("<IQQ", 10, 1, 0)),
            field(files + "data", 9, struct.pack("<IQ", 0, len(config)) + config.encode()),
        ]
    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(fields)) + b"".join(fields)


def test_the_umbrella_repo_itself_names_no_tool_for_another_models_file(tmp_path, monkeypatch):
    from hub.services.models import gguf_variants

    monkeypatch.setattr(
        acm, "_hub_listing", lambda *_a: pytest.fail("one family cannot describe the whole repo")
    )
    listed = gguf_variants.VariantsAnswer(None, None)

    async def generic(*_a):
        return listed

    monkeypatch.setattr(gguf_variants, "_listed_variants_answer", generic)
    assert asyncio.run(gguf_variants.get_gguf_variants_answer(acm.AUDIO_CPP_REPO)) is listed


VOICES = [f"voices/{name}{audio_cpp_files.SPEAKER_FILE_SUFFIX}" for name in ("ann", "bob", "cid")]


def _with_voices():
    ref = acm.parse_identifier("someone/zonos3")
    variant = acm.AudioCppVariant(
        "Q4", tuple(RepoFile(p, 1) for p in ("backbone.gguf", *VOICES)), "backbone.gguf"
    )
    facts = dict(family = "zonos3", task = "tts", server_task = "tts")
    return acm.AudioCppModel(
        id = ref.id,
        repo_id = ref.repo_id,
        folder = "",
        display_name = "zonos3",
        variant = variant,
        variants = (variant,),
        default_variant = "Q4",
        **facts,
    )


@pytest.mark.parametrize("refused", [True, False])
def test_a_refused_voice_does_not_stop_the_voices_after_it(monkeypatch, refused):
    import httpx
    from huggingface_hub.errors import HfHubHTTPError

    from core.inference.audio_cpp_backend import AudioCppBackend

    asked = []

    def download(_repo, path, **_kw):
        asked.append(path)
        if path == VOICES[0]:
            if refused:
                request = httpx.Request("GET", "https://huggingface.co")
                raise HfHubHTTPError("403", response = httpx.Response(403, request = request))
            raise OSError("no connection")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    monkeypatch.setattr(AudioCppBackend, "_rebuild_header_only", staticmethod(lambda *_a: False))
    assert AudioCppBackend._download_missing(_with_voices(), None) is True
    assert asked == ["backbone.gguf", *(VOICES if refused else VOICES[:1])]


def test_windows_leaves_out_a_voice_whose_path_is_too_long(monkeypatch):
    model = _with_voices()
    monkeypatch.setattr(audio_cpp_files, "missing_files", lambda _model: [])
    monkeypatch.setattr(audio_cpp_files.sys, "platform", "win32")
    farm = audio_cpp_files._link_farm_root(audio_cpp_files._hub_cache()) / model.key
    longest = len(str(farm / VOICES[0]))
    monkeypatch.setattr(audio_cpp_files, "_WINDOWS_MAX_MODEL_PATH", longest)
    assert audio_cpp_files.with_voices_here(model) == model
    monkeypatch.setattr(audio_cpp_files, "_WINDOWS_MAX_MODEL_PATH", longest - 1)
    kept = audio_cpp_files.with_voices_here(model).variant.files
    assert [f.path for f in kept] == ["backbone.gguf"]


def test_a_hub_that_stalls_does_not_hold_the_search(monkeypatch):
    import threading

    from core.inference import audio_cpp_catalog

    never = threading.Event()
    monkeypatch.setattr(audio_cpp_catalog, "_DEADLINE_SECONDS", 0.2)
    monkeypatch.setattr(audio_cpp_search, "_list", lambda *_a: never.wait(30))
    try:
        with pytest.raises(audio_cpp_search.HubUnreachable):
            audio_cpp_search.search("kokoro")
        assert not never.is_set()
    finally:
        never.set()


@pytest.mark.parametrize("header", [_header("kokoro_tts"), None])
def test_only_a_header_marks_a_found_repo_as_audio(monkeypatch, header):
    info = SimpleNamespace(id = "ann/tagged", tags = ["audio.cpp"], gated = False, downloads = 1)
    monkeypatch.setattr(
        acm, "_public_files", lambda *_a: ([RepoFile("kokoro-q8_0.gguf", 1000)], "")
    )
    monkeypatch.setattr(acm, "read_remote_header", lambda *_a, **_kw: header)
    row, answered = audio_cpp_search._row(info)
    assert row.id == "ann/tagged" and answered is (header is not None)
    assert acm.looks_like_audio_cpp("ann/tagged") is (header is not None)


def test_a_repo_whose_config_was_cut_off_is_read_again(monkeypatch):
    info = SimpleNamespace(id = "ann/cut-row", tags = ["audio.cpp"], gated = False, downloads = 1)
    cut = AudioCppHeader("audiocpp", "qwen3_tts", {"tasks": ["tts"]}, complete = False)
    monkeypatch.setattr(acm, "_public_files", lambda *_a: ([RepoFile("weights.gguf", 1000)], ""))
    monkeypatch.setattr(acm, "read_remote_header", lambda *_a, **_kw: cut)
    row, answered = audio_cpp_search._row(info)
    assert row.id == "ann/cut-row" and answered is False


def test_a_package_copied_to_a_new_folder_gets_its_own_id():
    from core.inference import audio_cpp_spec_packages as spec_packages

    spec = {
        "packages": [
            {
                "id": "tts_main",
                "format": "gguf",
                "precision": "q4_0",
                "files": ["models/small/small-q4.gguf", "models/small/codec.gguf"],
                "strip_prefix": "models/small",
            }
        ]
    }
    names = [
        *("models/small/small-q4.gguf", "models/small/codec.gguf"),
        *("models/large/large-q4.gguf", "models/large/codec.gguf"),
    ]
    found = spec_packages.with_new_folders(spec_packages.spec_packages(spec), names)
    assert len(found) == 2 and len(set(spec_packages.variant_keys(found).values())) == 2
    other = {"id": "tts_main_large", "files": ["b/x.gguf"], "strip_prefix": "b"}
    spec["packages"].append({**spec["packages"][0], **other})
    found = spec_packages.with_new_folders(spec_packages.spec_packages(spec), names)
    assert len(found) == 3 and len(set(spec_packages.variant_keys(found).values())) == 3


def test_a_search_that_was_only_partly_answered_says_so(monkeypatch):
    info = SimpleNamespace(
        id = "ann/voices",
        sha = "1",
        downloads = 1,
        siblings = [SimpleNamespace(rfilename = "voices.gguf")],
    )
    lanes = {tag: [] for tag in acm.REPO_TAGS}
    monkeypatch.setattr(audio_cpp_search, "hf_env_offline", lambda: False)
    monkeypatch.setattr(audio_cpp_search, "mark_downloaded", lambda rows: rows)
    monkeypatch.setattr(audio_cpp_search, "_list", lambda _query, lane: lanes.get(lane))
    with pytest.raises(audio_cpp_search.HubUnreachable):
        audio_cpp_search.search("voices")
    row = AudioCatalogModel(
        id = "ann/voices", repo_id = "ann/voices", source = "community", display_name = "voices"
    )
    monkeypatch.setattr(audio_cpp_search, "_row", lambda _info: (row, True))
    lanes[next(iter(acm.REPO_TAGS))] = [info]
    assert audio_cpp_search.search("voices").complete is False
    lanes["gguf"] = []
    answer = audio_cpp_search.search("voices")
    assert answer.complete and [m.id for m in answer.models] == ["ann/voices"]


@pytest.mark.parametrize(
    "family, voice, name, language",
    [
        ("zonos3", "Bella_xx-American_F_1", "Bella", None),
        ("qwen3_tts", "en_sarah_female", "En Sarah Female", None),
    ],
)
def test_a_voice_with_an_unknown_language_still_has_a_name(family, voice, name, language):
    from core.inference.audio_cpp_voices import Listed, voices_for
    [described], _default = voices_for(family, listed = [Listed((voice,))])
    assert (described.name, described.gender, described.language) == (name, "female", language)


def test_searching_many_repos_keeps_the_listing_cache_bounded(monkeypatch):
    monkeypatch.setattr(acm, "_hub_listing", lambda *_a: [])
    monkeypatch.setattr(acm, "_LISTING_CACHE_MAX", 3)
    for n in range(5):
        acm.list_files(f"ann/repo-{n}", "", False)
    assert [key[0] for key in acm._listing_cache] == ["ann/repo-2", "ann/repo-3", "ann/repo-4"]


def test_a_header_without_its_config_is_never_kept(monkeypatch):
    from core.inference import diffusion_compat

    config = json.dumps({"tts_model_type": "voice_design", "pad": "x" * (1 << 17)})
    data = _damaged_gguf("qwen3_tts", {"tasks": ["tts"]}, config)
    broken = [True]

    def read(_repo, _file, _token, *, max_bytes, **_kw):
        return b"" if broken[0] and max_bytes > 1 << 16 else data[:max_bytes]

    monkeypatch.setattr(diffusion_compat, "_read_gguf_header", read)

    def header():
        return acm.read_remote_header("ann/cut", "w.gguf", False, size = 10**9, sha256 = "c" * 64)

    assert header().family == "qwen3_tts" and header().config is None
    assert acm._saved_header("c" * 64, "anon") is None
    broken[0] = False
    assert header().config["tts_model_type"] == "voice_design"
    assert acm._saved_header("c" * 64, "anon").config["tts_model_type"] == "voice_design"


@pytest.mark.parametrize(
    "main, vision, expected",
    [
        ("chat-Q4_K_M.gguf", ["gguf/mmproj-F16.gguf"], "gguf/mmproj-F16.gguf"),
        ("b/chat-Q4_K_M.gguf", ["gguf/mmproj-F16.gguf"], None),
        ("gguf/chat-Q4_K_M.gguf", ["gguf/mmproj-F16.gguf"], "gguf/mmproj-F16.gguf"),
        ("chat-Q4_K_M.gguf", ["gguf/mmproj-F16.gguf", "b/mmproj-F16.gguf"], None),
        (
            "chat-Q4_K_M.gguf",
            ["gguf/mmproj-F16.gguf", "gguf/mmproj-F32.gguf"],
            "gguf/mmproj-F16.gguf",
        ),
        ("chat-Q4_K_M.gguf", ["gguf/ann-mmproj-F16.gguf", "gguf/bob-mmproj-F16.gguf"], None),
        ("chat-Q4_K_M.gguf", ["gguf/mmproj.gguf", "b/mmproj.gguf"], None),
        ("chat-Q4_K_M.gguf", ["gguf/mmproj.gguf", "gguf/mmproj-F16.gguf"], "gguf/mmproj-F16.gguf"),
    ],
)
def test_a_model_in_the_root_keeps_the_only_vision_file(main, vision, expected):
    from hub.utils.gguf_plan import build_gguf_variant_plans

    names = [main, "gguf/other-Q8_0.gguf", "b/third-Q8_0.gguf", *vision]
    siblings = [SimpleNamespace(rfilename = n, size = 5, lfs = None) for n in dict.fromkeys(names)]
    plans = build_gguf_variant_plans(siblings, "ann/chat")
    plan = next(p for p in plans.values() if main in p.main_filenames)
    assert [f.path for f in plan.expected_files if "mmproj" in f.path] == (
        [expected] if expected else []
    )


def _found(name, sha, downloads):
    siblings = [SimpleNamespace(rfilename = f"{name}-q8_0.gguf")]
    return SimpleNamespace(
        id = f"ann/{name}",
        sha = sha * 40,
        tags = ["audio.cpp"],
        gguf = None,
        siblings = siblings,
        downloads = downloads,
        gated = False,
    )


def test_first_rows_come_early_and_later_ones_only_join_at_the_end(monkeypatch):
    import threading
    import time

    listed = [_found("a", "1", 9), _found("slow", "2", 8), _found("c", "3", 7)]
    monkeypatch.setattr(
        audio_cpp_search, "_list", lambda _q, lane: listed if lane == "audio.cpp" else []
    )
    go = threading.Event()

    def row(info):
        if info.id == "ann/slow":
            go.wait(30)
        name = info.id.partition("/")[2]
        found = AudioCatalogModel(
            id = info.id, repo_id = info.id, source = "community", display_name = name
        )
        return found, True

    monkeypatch.setattr(audio_cpp_search, "_row", row)
    try:
        started = time.monotonic()
        first = audio_cpp_search.search("voice")
        assert time.monotonic() - started < 5
        assert [m.id for m in first.models] == ["ann/a"] and first.pending == 1
        # One slow repo holds back the rows below it for a while only.
        monkeypatch.setattr(audio_cpp_search, "_IN_ORDER_SECONDS", 0.0)
        assert [m.id for m in audio_cpp_search.search("voice").models] == ["ann/a", "ann/c"]
    finally:
        go.set()
    last = audio_cpp_search.search("voice")
    assert [m.id for m in last.models] == ["ann/a", "ann/slow", "ann/c"] and last.pending == 0


def test_polls_of_a_partly_answered_search_do_not_ask_for_the_list_again(monkeypatch):
    import threading
    from concurrent.futures import wait

    asked, go = [], threading.Event()

    def lane(_query, name):
        asked.append(name)
        return [_found("a", "1", 9)] if name == "audio.cpp" else None

    monkeypatch.setattr(audio_cpp_search, "_list", lane)
    monkeypatch.setattr(audio_cpp_search, "_IN_ORDER_SECONDS", 0.0)
    monkeypatch.setattr(audio_cpp_search, "_row", lambda _info: (go.wait(30) and None, True))
    try:
        for _poll in range(3):
            found = audio_cpp_search.search("voice", wait_seconds = 0.01)
            assert found.pending == 1 and found.complete is False
        assert len(asked) == len(set(asked))
    finally:
        go.set()
    wait([job for _asked, job in list(audio_cpp_search._reading.values())])
    before = len(asked)
    with pytest.raises(audio_cpp_search.HubUnreachable):
        audio_cpp_search.search("voice")
    assert len(asked) == 2 * before


def test_after_a_restart_an_unchanged_public_repo_is_not_listed_again(tmp_path, monkeypatch):
    public = [_found("a", "1", 9), _found("b", "2", 8)]
    asked = []

    class Api:
        def __init__(self, token = None):
            assert token is False

        def list_models(self, *, filter, **_kwargs):
            return public if filter == "audio.cpp" else []

        def model_info(self, repo_id, *, revision, files_metadata, timeout):
            assert files_metadata and timeout
            asked.append((repo_id, revision))
            name = f"{repo_id.partition('/')[2]}-q8_0.gguf"
            files = [SimpleNamespace(rfilename = name, size = 1000, lfs = None)]
            return SimpleNamespace(sha = revision, siblings = files)

    headers = []

    def header(
        repo_id,
        _path,
        _token,
        *,
        revision = None,
        **_kw,
    ):
        headers.append((repo_id, revision))
        return _header("kokoro_tts", "tts")

    monkeypatch.setattr("huggingface_hub.HfApi", Api)
    monkeypatch.setattr(acm, "read_remote_header", header)

    def after_restart():
        asked.clear()
        acm.forget()
        acm._listing_cache.clear()
        audio_cpp_search.forget_searches()
        return [(m.id, m.size_bytes, m.tools) for m in audio_cpp_search.search("").models]

    both = after_restart()
    assert [m[0] for m in both] == ["ann/a", "ann/b"]
    # Files and headers are those of the commit the list is saved under.
    assert sorted(asked) == sorted(headers) == [("ann/a", "1" * 40), ("ann/b", "2" * 40)]
    assert after_restart() == both and asked == []
    # A new commit is listed again.
    public[0] = _found("a", "3", 9)
    assert after_restart() == both and asked == [("ann/a", "3" * 40)]
    # A repo that is no longer public is not shown, saved list or not.
    gone = public.pop(0)
    assert [m[0] for m in after_restart()] == ["ann/b"] and asked == []
    public.insert(0, gone)
    for saved in (tmp_path / "studio-cache").rglob("audio_cpp_listings/*.json"):
        saved.write_text("{damaged")
    assert after_restart() == both and len(asked) == 2


def test_a_header_longer_than_the_read_is_kept_but_a_broken_read_is_not(monkeypatch):
    from core.inference import diffusion_compat

    whole = bytearray(_damaged_gguf("kokoro_tts", {"tasks": ["tts"]}, None))
    whole[16:24] = struct.pack("<Q", 5)
    whole += struct.pack("<Q", 13) + b"general.words" + struct.pack("<IQ", 8, 5 << 20)
    whole += b"x" * (5 << 20)
    cut, reads = [100_000], []

    def read(
        _repo,
        _file,
        _token,
        *,
        max_bytes,
        revision = None,
        **_kw,
    ):
        reads.append((max_bytes, revision))
        return bytes(whole[: min(max_bytes, cut[0])])

    monkeypatch.setattr(diffusion_compat, "_read_gguf_header", read)

    def header():
        reads.clear()
        monkeypatch.setattr(acm, "_header_cache", {})
        return acm.read_remote_header(
            "ann/long", "w.gguf", False, size = 10**9, sha256 = "d" * 64, revision = "e" * 40
        )

    assert header().family == "kokoro_tts" and len(reads) == 2
    cut[0] = 1 << 30
    first = header()
    assert reads == [(1 << 16, "e" * 40), (1 << 22, "e" * 40)] and first.complete is False
    again = header()
    assert reads == [] and again == first and again.spec == first.spec
