# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#20647: a speculative-decoding draft head picked as the chat model is refused before llama-server starts."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from core.inference.llama_cpp import LlamaCppBackend
from core.inference.llama_server_args import validate_extra_args
from utils.gguf_archs import is_drafter_only_gguf_architecture

GGUF_MAGIC = 0x46554747


def _write_gguf(path: Path, strings: dict[str, str]) -> Path:
    """Minimal GGUF header with string KVs only; the parser never reads tensor data."""
    body = b""
    for key, value in strings.items():
        k, v = key.encode(), value.encode()
        body += struct.pack("<Q", len(k)) + k
        body += struct.pack("<I", 8)
        body += struct.pack("<Q", len(v)) + v
    header = struct.pack("<II", GGUF_MAGIC, 3) + struct.pack("<QQ", 1, len(strings))
    path.write_bytes(header + body)
    return path


def _refusal(path: Path):
    return LlamaCppBackend._non_chat_gguf_refusal_for_path(str(path), None)


@pytest.mark.parametrize(
    "arch, expected",
    [
        ("dflash", True),
        ("eagle3", True),
        (" DFlash ", True),
        ("llama", False),
        ("inkling2", False),
        ("", False),
        (None, False),
    ],
)
def test_drafter_only_architectures(arch, expected):
    assert is_drafter_only_gguf_architecture(arch) is expected


def test_dflash_drafter_names_its_target_model(tmp_path):
    # Same header keys as maternion/Inkling-2-Mini-DFlash2-GGUF (the file in the report).
    path = _write_gguf(
        tmp_path / "Inkling-2-Mini-DFlash2-Draft-BF16.gguf",
        {
            "general.architecture": "dflash",
            "general.type": "model",
            "general.name": "Inkling 2 Mini DFlash2",
            "general.base_model.0.name": "Inkling 2 Mini",
        },
    )
    message = _refusal(path)
    assert message is not None
    assert "DFlash speculative-decoding drafter" in message
    assert "architecture 'dflash'" in message
    assert "(Inkling 2 Mini)" in message
    assert "--spec-type draft-dflash --model-draft" in message


def test_eagle3_drafter_without_a_base_model_still_refused(tmp_path):
    path = _write_gguf(tmp_path / "eagle3-draft.gguf", {"general.architecture": "eagle3"})
    message = _refusal(path)
    assert message is not None
    assert "EAGLE-3 speculative-decoding drafter" in message
    assert "next to the model it drafts for. " in message
    assert "--spec-type draft-eagle3 --model-draft" in message


def test_the_suggested_custom_args_pass_validation():
    # The refusal tells the user to add these flags, so Studio's custom-args check must accept them.
    for arch in ("dflash", "eagle3"):
        args = ["--spec-type", f"draft-{arch}", "--model-draft", "/models/draft.gguf"]
        assert validate_extra_args(args) == args


def test_chat_model_with_a_base_model_is_not_refused(tmp_path):
    path = _write_gguf(
        tmp_path / "Inkling-2-Mini-Q4_K_M.gguf",
        {"general.architecture": "inkling2", "general.base_model.0.name": "Inkling 2 Mini"},
    )
    assert _refusal(path) is None


def test_reading_a_chat_model_clears_the_previous_base_model_name(tmp_path):
    drafter = _write_gguf(
        tmp_path / "draft.gguf",
        {"general.architecture": "dflash", "general.base_model.0.name": "Inkling 2 Mini"},
    )
    chat = _write_gguf(tmp_path / "chat.gguf", {"general.architecture": "llama"})
    backend = LlamaCppBackend()
    backend._model_identifier = None
    backend._read_gguf_metadata(str(drafter))
    assert backend._base_model_name == "Inkling 2 Mini"
    backend._read_gguf_metadata(str(chat))
    assert backend._base_model_name is None
    assert backend._non_chat_gguf_refusal(str(chat)) is None


def test_a_partial_prefix_that_declares_dflash_is_refused(tmp_path):
    # Remote preflight reads only a header prefix; the arch is KV 0, so it decides even unparsed.
    backend = object.__new__(LlamaCppBackend)
    backend._gguf_type = None
    backend._decision_type = None
    backend._architecture = "dflash"
    backend._base_model_name = None
    backend._gguf_header_parsed = False
    backend._model_identifier = None
    message = backend._non_chat_gguf_refusal(str(tmp_path / "remote.gguf"))
    assert message is not None
    assert "DFlash speculative-decoding drafter" in message
