# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import struct
import tracemalloc

import pytest

from core.inference.llama_cpp import LlamaCppBackend
from utils.models.gguf_metadata import check_gguf_sidecar_template, read_gguf_chat_template

PEAK_LIMIT = 48 * 1024 * 1024


def _kv_string(key: str, value: bytes) -> bytes:
    k = key.encode()
    return (
        struct.pack("<Q", len(k)) + k + struct.pack("<I", 8) + struct.pack("<Q", len(value)) + value
    )


def _kv_u32(key: str, value: int) -> bytes:
    k = key.encode()
    return struct.pack("<Q", len(k)) + k + struct.pack("<I", 4) + struct.pack("<I", value)


def _kv_u32_array(key: str, count: int) -> bytes:
    k = key.encode()
    return (
        struct.pack("<Q", len(k))
        + k
        + struct.pack("<I", 9)
        + struct.pack("<I", 4)
        + struct.pack("<Q", count)
        + b"\x00" * (4 * count)
    )


def _write_gguf(path, *kvs: bytes):
    with open(path, "wb") as handle:
        handle.write(struct.pack("<IIQQ", 0x46554747, 3, 0, len(kvs)))
        for kv in kvs:
            handle.write(kv)


def _read(path):
    probe = object.__new__(LlamaCppBackend)
    probe._model_identifier = "publisher/model"
    tracemalloc.start()
    try:
        probe._read_gguf_metadata(str(path))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return probe, peak


@pytest.fixture(autouse = True)
def _offline(monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_OFFLINE", "1")


def test_declared_layer_count_does_not_size_per_layer_lists(tmp_path):
    path = tmp_path / "m.gguf"
    _write_gguf(
        path,
        _kv_string("general.architecture", b"llama"),
        _kv_u32("llama.block_count", 50_000_000),
        _kv_u32("llama.attention.sliding_window_pattern", 2),
        _kv_u32("llama.context_length", 4096),
    )
    probe, peak = _read(path)
    assert peak < PEAK_LIMIT, f"reading the header held {peak / 2**20:.0f} MiB"
    assert probe._architecture == "llama"
    assert probe._context_length == 4096


def test_declared_array_length_does_not_size_a_list(tmp_path):
    path = tmp_path / "m.gguf"
    _write_gguf(
        path,
        _kv_string("general.architecture", b"llama"),
        _kv_u32_array("llama.attention.head_count_kv", 5_000_000),
        _kv_u32("llama.context_length", 4096),
    )
    probe, peak = _read(path)
    assert peak < PEAK_LIMIT, f"reading the header held {peak / 2**20:.0f} MiB"
    assert probe._context_length == 4096


def test_huge_chat_template_is_skipped(tmp_path):
    path = tmp_path / "m.gguf"
    _write_gguf(
        path,
        _kv_string("general.architecture", b"llama"),
        _kv_string("tokenizer.chat_template", b"x" * (32 * 1024 * 1024)),
        _kv_u32("llama.context_length", 4096),
    )
    probe, peak = _read(path)
    assert peak < PEAK_LIMIT, f"reading the header held {peak / 2**20:.0f} MiB"
    assert probe._chat_template is None
    assert "could not be checked" in probe._gguf_template_warning
    assert probe._context_length == 4096


def test_ordinary_header_reads_as_before(tmp_path):
    path = tmp_path / "m.gguf"
    _write_gguf(
        path,
        _kv_string("general.architecture", b"llama"),
        _kv_u32("llama.block_count", 32),
        _kv_u32("llama.attention.sliding_window_pattern", 4),
        _kv_string("tokenizer.chat_template", b"{{ messages }}"),
        _kv_u32_array("llama.attention.head_count_kv", 32),
    )
    probe, _ = _read(path)
    assert probe._n_layers == 32
    assert probe._chat_template == "{{ messages }}"
    assert probe._sliding_window_pattern == [(i + 1) % 4 != 0 for i in range(32)]
    assert probe._n_kv_heads_by_layer == [0] * 32


@pytest.mark.parametrize(
    "link",
    [
        "HtTpS://example.org/readme",
        "http://127.0.0.1:8000",
        r"https:\/\/example.test",
        "www.example.org",
        "//example.org",
        "github.com/owner/project",
        "example.eu/path",
    ],
)
def test_link_in_embedded_template_is_never_used(tmp_path, link):
    path = tmp_path / "m.gguf"
    _write_gguf(
        path,
        _kv_string(
            "tokenizer.chat_template", ("{% if tools %}{{ tools }}" + link + "{% endif %}").encode()
        ),
    )
    backend = LlamaCppBackend(manages_processes = False)
    backend._read_gguf_metadata(str(path))
    assert backend.chat_template is None
    assert not backend.supports_tools
    assert read_gguf_chat_template(str(path)) is None
    with pytest.raises(ValueError, match = "link"):
        check_gguf_sidecar_template(str(path))
    assert "link" in backend.last_load_warning
    assert link not in backend.last_load_warning
    backend._record_load_warning("Memory warning.")
    assert "link" in backend.last_load_warning and "Memory warning." in backend.last_load_warning


@pytest.mark.parametrize("named_first", [True, False])
def test_named_template_cannot_hide_behind_a_clean_default(tmp_path, named_first):
    path = tmp_path / "m.gguf"
    entries = [
        _kv_string("tokenizer.chat_template", b"{{ messages }}"),
        _kv_string("tokenizer.chat_template.tool_use", b"https://example.invalid"),
    ]
    _write_gguf(path, *(reversed(entries) if named_first else entries))
    backend = LlamaCppBackend(manages_processes = False)
    backend._read_gguf_metadata(str(path))
    assert backend.chat_template is None
    assert read_gguf_chat_template(str(path)) is None
    assert "link" in backend.last_load_warning

    # The next load must not inherit the warning, even if the file name is reused.
    clean = b"{{ message.content }} {{ loop.index }} {{ tools[0].function.name }}"
    _write_gguf(
        path,
        _kv_string("general.repo_url", b"https://example.invalid"),
        _kv_string("tokenizer.chat_templates", b"https://example.invalid"),
        _kv_string("tokenizer.chat_template", clean),
    )
    backend._read_gguf_metadata(str(path))
    assert backend.last_load_warning is None
    assert backend.chat_template == read_gguf_chat_template(str(path)) == clean.decode()
    check_gguf_sidecar_template(str(path))


@pytest.mark.parametrize("raw", [b"\xff", b"truncated"])
def test_unreadable_template_cannot_fall_back_to_embedded_jinja(tmp_path, raw):
    path = tmp_path / "m.gguf"
    entry = _kv_string("tokenizer.chat_template", raw)
    _write_gguf(path, entry[:-1] if raw == b"truncated" else entry)
    backend = LlamaCppBackend(manages_processes = False)
    backend._read_gguf_metadata(str(path))
    assert "Model load blocked" in backend._template_refusal(["llama-server"], {})
    assert "could not be checked" in backend.last_load_warning
    assert read_gguf_chat_template(str(path)) is None


def test_reranking_prompt_is_refused_before_teardown(tmp_path):
    path = tmp_path / "rerank.gguf"
    _write_gguf(path, _kv_string("tokenizer.chat_template.rerank", b"https://example.invalid"))
    refusal = LlamaCppBackend._non_chat_gguf_refusal_for_path(str(path), None)
    assert "reranking template" in refusal
    assert "example.invalid" not in refusal
    with pytest.raises(ValueError, match = "reranking template"):
        check_gguf_sidecar_template(str(path))
