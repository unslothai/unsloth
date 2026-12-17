# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The original Nemo export used 160 for RoPE despite having 128-wide heads."""

import struct

import pytest

from core.inference.llama_cpp import LlamaCppBackend


def _string(s):
    data = s.encode()
    return struct.pack("<Q", len(data)) + data


def _nemo(*, wrong_projection = False, **overrides):
    metadata = {
        "general.architecture": "llama",
        "general.name": "Mistral Nemo Instruct 2407",
        "general.organization": "Unsloth",
        "llama.block_count": 40,
        "llama.embedding_length": 5120,
        "llama.attention.head_count": 32,
        "llama.attention.head_count_kv": 8,
        "llama.rope.dimension_count": 160,
        **overrides,
    }
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 363, len(metadata)))
    for key, value in metadata.items():
        header += _string(key)
        if isinstance(value, str):
            header += struct.pack("<I", 8) + _string(value)
        else:
            header += struct.pack("<II", 4, value)
    for layer in range(40):
        for projection, width in (("q", 4096), ("k", 1024), ("v", 1024)):
            if wrong_projection and layer == 39 and projection == "k":
                width = 1280
            header += _string(f"blk.{layer}.attn_{projection}.weight")
            header += struct.pack("<IQQIQ", 2, 5120, width, 0, 0)
    for i in range(363 - 120):
        header += _string(f"other.{i}") + struct.pack("<IQIQ", 1, 5120, 0, 0)
    return header


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_OFFLINE", "1")
    backend = object.__new__(LlamaCppBackend)
    backend._model_identifier = "renamed.gguf"
    return backend


def test_nemo_repair_matches_cache_estimate_and_resets_on_model_switch(tmp_path, probe):
    path = tmp_path / "model.gguf"
    path.write_bytes(_nemo())
    probe._read_gguf_metadata(str(path))
    assert (probe._kv_key_length, probe._kv_value_length) == (128, 128)
    assert probe._nemo_head_flags(None) == [
        "--override-kv",
        "llama.attention.key_length=int:128",
        "--override-kv",
        "llama.attention.value_length=int:128",
        "--override-kv",
        "llama.rope.dimension_count=int:128",
    ]
    assert probe._nemo_head_flags(
        [
            "--override-kv=llama.attention.key_length=int:64",
            "--override-kv",
            "other=int:1,llama.rope.dimension_count=int:64",
        ]
    ) == ["--override-kv", "llama.attention.value_length=int:128"]
    assert path.read_bytes() == _nemo()
    path.write_bytes(_nemo(**{"general.organization": "another publisher"}))
    probe._read_gguf_metadata(str(path))
    assert probe._nemo_head_flags(None) == []
    assert probe._kv_key_length is None


@pytest.mark.parametrize(
    "changes",
    [
        {"llama.attention.key_length": 128},
        {"llama.attention.value_length": 128},
        {"llama.rope.dimension_count": 128},
        {"llama.attention.head_count": 40},
        {"general.name": "Another model"},
        {"wrong_projection": True},
    ],
)
def test_do_not_guess_from_filename_or_inconsistent_tensors(tmp_path, probe, changes):
    path = tmp_path / "Mistral-Nemo-Instruct-2407.Q4_K_M.gguf"
    path.write_bytes(_nemo(**changes))
    probe._read_gguf_metadata(str(path))
    assert probe._nemo_head_flags(None) == []


def test_incomplete_tensor_directory(tmp_path, probe):
    path = tmp_path / "partial.gguf"
    path.write_bytes(_nemo()[:-1])
    probe._read_gguf_metadata(str(path))
    assert probe._nemo_head_flags(None) == []
