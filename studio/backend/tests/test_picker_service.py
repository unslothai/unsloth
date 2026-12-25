# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
from types import SimpleNamespace

import pytest

from picker.service import (
    MAX_TEMPLATE_METADATA_BYTES,
    _chat_template_from_dir,
    _chat_template_from_processor_json,
    _chat_template_from_tokenizer_config,
    _chat_template_from_tokenizer_dir,
    _find_gguf_in_dir,
    _iter_ggufs,
    read_default_chat_template,
    validate_chat_template,
)


def test_iter_ggufs_skips_gguf_companions(tmp_path):
    mtp_dir = tmp_path / "MTP"
    mtp_dir.mkdir()
    dspark_dir = tmp_path / "dspark"
    dspark_dir.mkdir()
    main = tmp_path / "model-Q8_0.gguf"
    main.write_bytes(b"")
    (tmp_path / "mmproj-F16.gguf").write_bytes(b"")
    (tmp_path / "mtp-model-Q8_0.gguf").write_bytes(b"")
    (mtp_dir / "model-Q8_0-MTP.gguf").write_bytes(b"")
    # A DSpark drafter has its own chat template; probing it reads the wrong one.
    (dspark_dir / "dspark-model-Q8_0.gguf").write_bytes(b"")
    (tmp_path / "model-Q8_0-be.gguf").write_bytes(b"")

    assert _iter_ggufs(tmp_path) == [main]


def test_find_gguf_in_dir_matches_quant_label(tmp_path):
    mtp_dir = tmp_path / "MTP"
    mtp_dir.mkdir()
    main = tmp_path / "model-Q8_0.gguf"
    main.write_bytes(b"")
    (mtp_dir / "model-Q8_0-MTP.gguf").write_bytes(b"")
    (tmp_path / "model-Q4_K_M.gguf").write_bytes(b"")

    assert _find_gguf_in_dir(tmp_path, "Q8_0") == main
    assert _find_gguf_in_dir(tmp_path, "Q4_K") is None


def test_find_gguf_in_dir_matches_a_same_quant_build_key(tmp_path):
    alpha = tmp_path / "alpha-Q4_K_M.gguf"
    beta = tmp_path / "beta-Q4_K_M-00001-of-00002.gguf"
    alpha.write_bytes(b"GGUF")
    beta.write_bytes(b"GGUF")
    (tmp_path / "beta-Q4_K_M-00002-of-00002.gguf").write_bytes(b"GGUF")

    assert _find_gguf_in_dir(tmp_path, "beta-Q4_K_M") == beta
    assert _find_gguf_in_dir(tmp_path, "Q4_K_M") == alpha


def test_find_gguf_in_dir_matches_a_filename_build_key(tmp_path):
    first = tmp_path / "0-model-Q4_K_M.gguf"
    bare = tmp_path / "Q4_K_M.gguf"
    first.write_bytes(b"GGUF")
    bare.write_bytes(b"GGUF")

    assert _find_gguf_in_dir(tmp_path, "Q4_K_M.gguf") == bare
    assert _find_gguf_in_dir(tmp_path, "Q4_K_M") == first


def test_find_gguf_in_dir_without_variant_prefers_largest_model(tmp_path):
    smaller = tmp_path / "a-model-Q4_K_M.gguf"
    larger = tmp_path / "z-model-Q8_0.gguf"
    smaller.write_bytes(b"0")
    larger.write_bytes(b"00")

    assert _find_gguf_in_dir(tmp_path, None) == larger


def test_find_gguf_in_dir_without_variant_prefers_first_split(tmp_path):
    first = tmp_path / "model-Q4_K_M-00001-of-00003.gguf"
    second = tmp_path / "model-Q4_K_M-00002-of-00003.gguf"
    third = tmp_path / "model-Q4_K_M-00003-of-00003.gguf"
    first.write_bytes(b"0")
    second.write_bytes(b"000")
    third.write_bytes(b"00")

    assert _find_gguf_in_dir(tmp_path, None) == first

    first.unlink()
    assert _find_gguf_in_dir(tmp_path, None) == second


def test_find_gguf_in_dir_matches_bpw_variant_base_label(tmp_path):
    target = tmp_path / "model-IQ4_XS-3.53bpw.gguf"
    target.write_bytes(b"")
    (tmp_path / "model-Q4_K_M.gguf").write_bytes(b"")

    assert _find_gguf_in_dir(tmp_path, "IQ4_XS") == target
    assert _find_gguf_in_dir(tmp_path, "IQ4_XS-3.53bpw") == target
    assert _find_gguf_in_dir(tmp_path, "Q4_K") is None


def test_validate_chat_template_accepts_valid_and_empty():
    assert validate_chat_template("{{ messages[0].content }}").valid is True
    assert validate_chat_template("").valid is True
    assert validate_chat_template("   ").valid is True


def test_validate_chat_template_reports_syntax_error_with_line():
    result = validate_chat_template("{% if %}{% endif %}")
    assert result.valid is False
    assert result.error is not None
    assert result.error.startswith("Line ")


def test_chat_template_from_tokenizer_config_reads_string():
    assert _chat_template_from_tokenizer_config({"chat_template": "HELLO"}) == "HELLO"
    assert _chat_template_from_tokenizer_config({"chat_template": "   "}) is None
    assert _chat_template_from_tokenizer_config({}) is None


def test_chat_template_from_tokenizer_config_prefers_named_default():
    config = {
        "chat_template": [
            {"name": "tool_use", "template": "TOOL"},
            {"name": "default", "template": "DEFAULT"},
        ]
    }
    assert _chat_template_from_tokenizer_config(config) == "DEFAULT"


def test_chat_template_from_tokenizer_config_falls_back_to_first_entry():
    config = {
        "chat_template": [
            {"name": "tool_use", "template": "TOOL"},
            {"name": "other", "template": "OTHER"},
        ]
    }
    assert _chat_template_from_tokenizer_config(config) == "TOOL"


def test_chat_template_from_tokenizer_dir_prefers_jinja_file(tmp_path):
    (tmp_path / "chat_template.jinja").write_text("FROM_JINJA", encoding = "utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "FROM_CONFIG"}), encoding = "utf-8"
    )
    assert _chat_template_from_tokenizer_dir(tmp_path) == "FROM_JINJA"


def test_chat_template_from_tokenizer_dir_reads_tokenizer_config(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "FROM_CONFIG"}), encoding = "utf-8"
    )
    assert _chat_template_from_tokenizer_dir(tmp_path) == "FROM_CONFIG"


def test_chat_template_from_dir_without_variant_prefers_tokenizer(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "FROM_CONFIG"}), encoding = "utf-8"
    )
    assert _chat_template_from_dir(tmp_path) == "FROM_CONFIG"


def test_chat_template_from_dir_with_variant_still_prefers_tokenizer(tmp_path, monkeypatch):
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "FROM_CONFIG"}), encoding = "utf-8"
    )
    (tmp_path / "model-Q4_K_M.gguf").write_bytes(b"")
    monkeypatch.setattr("picker.service.read_gguf_chat_template", lambda _path: "FROM_GGUF")
    assert _chat_template_from_dir(tmp_path, "Q4_K_M") == "FROM_CONFIG"


def test_chat_template_from_dir_with_variant_falls_back_to_gguf(tmp_path, monkeypatch):
    (tmp_path / "model-Q4_K_M.gguf").write_bytes(b"")
    monkeypatch.setattr("picker.service.read_gguf_chat_template", lambda _path: "FROM_GGUF")
    assert _chat_template_from_dir(tmp_path, "Q4_K_M") == "FROM_GGUF"


def test_chat_template_from_dir_returns_none_when_absent(tmp_path):
    assert _chat_template_from_dir(tmp_path) is None


def test_read_default_chat_template_direct_gguf_prefers_sidecar(tmp_path, monkeypatch):
    gguf = tmp_path / "model-Q4_K_M.gguf"
    gguf.write_bytes(b"")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "FROM_CONFIG"}), encoding = "utf-8"
    )
    monkeypatch.setattr("picker.service._build_browse_allowlist", lambda: [tmp_path])
    monkeypatch.setattr("picker.service.read_gguf_chat_template", lambda _path: "FROM_GGUF")
    assert read_default_chat_template(str(gguf)) == "FROM_CONFIG"


def test_read_default_chat_template_direct_gguf_falls_back_to_embedded(tmp_path, monkeypatch):
    gguf = tmp_path / "model-Q4_K_M.gguf"
    gguf.write_bytes(b"")
    monkeypatch.setattr("picker.service._build_browse_allowlist", lambda: [tmp_path])
    monkeypatch.setattr("picker.service.read_gguf_chat_template", lambda _path: "FROM_GGUF")
    assert read_default_chat_template(str(gguf)) == "FROM_GGUF"


def test_tokenizer_config_over_size_limit_is_skipped_not_parsed(tmp_path):
    # Skip an oversized tokenizer_config.json before json.loads (hostile sidecar).
    padding = "x" * (MAX_TEMPLATE_METADATA_BYTES + 1024)
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "HELLO", "_pad": padding}), encoding = "utf-8"
    )
    assert _chat_template_from_tokenizer_dir(tmp_path) is None


def test_processor_json_over_size_limit_is_skipped_not_parsed(tmp_path):
    padding = "x" * (MAX_TEMPLATE_METADATA_BYTES + 1024)
    (tmp_path / "chat_template.json").write_text(
        json.dumps({"default": "HELLO", "_pad": padding}), encoding = "utf-8"
    )
    assert _chat_template_from_processor_json(tmp_path) is None


def test_tokenizer_config_at_size_limit_is_still_read(tmp_path):
    # The bound is inclusive: a file of exactly MAX_TEMPLATE_METADATA_BYTES is read.
    body = json.dumps({"chat_template": "FROM_CONFIG", "_pad": ""})
    body = body[:-2] + "x" * (MAX_TEMPLATE_METADATA_BYTES - len(body)) + body[-2:]
    assert len(body.encode("utf-8")) == MAX_TEMPLATE_METADATA_BYTES
    (tmp_path / "tokenizer_config.json").write_text(body, encoding = "utf-8", newline = "")
    assert _chat_template_from_tokenizer_dir(tmp_path) == "FROM_CONFIG"


def test_remote_template_over_size_limit_is_skipped_before_download(monkeypatch):
    import huggingface_hub

    monkeypatch.setattr("picker.service.resolve_cached_repo_id_case", lambda name: name)
    monkeypatch.setattr(
        "picker.service.iter_snapshots_preferring_whole", lambda resolved, variant: []
    )

    def _fail_download(*args, **kwargs):
        raise AssertionError("oversized remote template must not be downloaded")

    def _fake_get_paths_info(self, repo_id, paths, **kwargs):
        return [SimpleNamespace(path = p, size = MAX_TEMPLATE_METADATA_BYTES + 1) for p in paths]

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fail_download)
    monkeypatch.setattr(huggingface_hub.HfApi, "get_paths_info", _fake_get_paths_info)

    assert read_default_chat_template("org/oversized-model") is None


def test_remote_oversized_jinja_falls_through_to_tokenizer_template(tmp_path, monkeypatch):
    # A Jinja between MAX_CHAT_TEMPLATE_BYTES and MAX_TEMPLATE_METADATA_BYTES is dropped by the
    # route, so fall through to tokenizer_config.json.
    import huggingface_hub
    from picker.schemas import MAX_CHAT_TEMPLATE_BYTES

    selected_cache = tmp_path / "selected-cache" / "hub"
    # Downloads land in the cache they were asked for; the picker reads nothing outside it.
    snapshot = selected_cache / "models--org--big-jinja-model" / "snapshots" / "rev"
    snapshot.mkdir(parents = True)
    big_jinja = snapshot / "chat_template.jinja"
    big_jinja.write_text("{{ x }}" * (MAX_CHAT_TEMPLATE_BYTES // 4), encoding = "utf-8")
    assert MAX_CHAT_TEMPLATE_BYTES < big_jinja.stat().st_size < MAX_TEMPLATE_METADATA_BYTES
    tokenizer_config = snapshot / "tokenizer_config.json"
    tokenizer_config.write_text(json.dumps({"chat_template": "SMALL_TEMPLATE"}), encoding = "utf-8")
    files = {
        "chat_template.jinja": big_jinja,
        "tokenizer_config.json": tokenizer_config,
    }
    observed_cache_dirs = []

    monkeypatch.setattr("picker.service.resolve_cached_repo_id_case", lambda name: name)
    monkeypatch.setattr(
        "picker.service.iter_snapshots_preferring_whole", lambda resolved, variant: []
    )
    monkeypatch.setattr("picker.service.active_hf_hub_cache", lambda: str(selected_cache))

    def _fake_download(repo_id, rel, **kwargs):
        observed_cache_dirs.append(kwargs.get("cache_dir"))
        target = files.get(rel)
        if target is None:
            raise FileNotFoundError(rel)
        return str(target)

    def _fake_get_paths_info(self, repo_id, paths, **kwargs):
        return [
            SimpleNamespace(
                path = p,
                size = files[p].stat().st_size if p in files else 0,
            )
            for p in paths
        ]

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)
    monkeypatch.setattr(huggingface_hub.HfApi, "get_paths_info", _fake_get_paths_info)

    assert read_default_chat_template("org/big-jinja-model") == "SMALL_TEMPLATE"
    assert observed_cache_dirs
    assert set(observed_cache_dirs) == {str(selected_cache)}


_TEMPLATE_PATHS = [
    "chat_template.jinja",
    "LLM/chat_template.jinja",
    "tokenizer_config.json",
    "LLM/tokenizer_config.json",
    "chat_template.json",
    "LLM/chat_template.json",
]


def _template_hub(
    monkeypatch,
    tmp_path,
    files,
    *,
    failures = 0,
):
    """A Hub holding *files*; the lookups it got, and the files fetched from it."""
    import huggingface_hub

    cache = tmp_path / "hub"
    snapshot = cache / "models--org--m" / "snapshots" / "rev"
    lookups, fetched = [], []

    def get_paths_info(self, repo_id, paths, **kwargs):
        lookups.append(list(paths))
        if len(lookups) <= failures:
            raise ConnectionError("no answer")
        return [SimpleNamespace(path = p, size = len(files[p])) for p in paths if p in files]

    def hf_hub_download(repo_id, rel, **kwargs):
        fetched.append(rel)
        if rel not in files:
            raise FileNotFoundError(rel)
        (snapshot / rel).parent.mkdir(parents = True, exist_ok = True)
        (snapshot / rel).write_text(files[rel], encoding = "utf-8")
        return str(snapshot / rel)

    monkeypatch.setattr("picker.service.resolve_cached_repo_id_case", lambda name: name)
    monkeypatch.setattr("picker.service.iter_snapshots_preferring_whole", lambda *_a: [])
    monkeypatch.setattr("picker.service.active_hf_hub_cache", lambda: str(cache))
    monkeypatch.setattr(huggingface_hub.HfApi, "get_paths_info", get_paths_info)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    return lookups, fetched


@pytest.mark.parametrize(
    "files, template",
    [
        ({}, None),
        ({"LLM/chat_template.jinja": "NESTED"}, "NESTED"),
        ({"tokenizer_config.json": '{"chat_template": "TOKENIZER"}'}, "TOKENIZER"),
        (
            {"tokenizer_config.json": "{}", "chat_template.json": '{"chat_template": "PROCESSOR"}'},
            "PROCESSOR",
        ),
    ],
)
def test_one_lookup_covers_every_template_file(monkeypatch, tmp_path, files, template):
    lookups, fetched = _template_hub(monkeypatch, tmp_path, files)
    assert read_default_chat_template("org/m") == template
    assert lookups == [_TEMPLATE_PATHS]
    assert fetched == [path for path in _TEMPLATE_PATHS if path in files]


def test_a_failed_lookup_is_asked_again_for_the_next_file(monkeypatch, tmp_path):
    files = {"tokenizer_config.json": '{"chat_template": "TOKENIZER"}'}
    lookups, fetched = _template_hub(monkeypatch, tmp_path, files, failures = 1)
    assert read_default_chat_template("org/m") == "TOKENIZER"
    assert len(lookups) == 2
    # Unanswered, so the Hub itself was asked for the file; answered, so absent files were not.
    assert fetched == ["chat_template.jinja", "tokenizer_config.json"]
