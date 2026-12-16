# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend
from core.inference.llama_server_args import owner_only_path_args, validate_extra_args

GGUF_MAGIC = 0x46554747


def _write_gguf(
    path: Path,
    strings: dict[str, str],
    *,
    truncated: bool = False,
) -> Path:
    body = b""
    for key, value in strings.items():
        k, v = key.encode(), value.encode()
        body += struct.pack("<Q", len(k)) + k
        body += struct.pack("<I", 8)
        body += struct.pack("<Q", len(v)) + v
    header = struct.pack("<II", GGUF_MAGIC, 3) + struct.pack("<QQ", 1, len(strings) + truncated)
    path.write_bytes(header + body)
    return path


def _refusal(path: Path):
    return LlamaCppBackend._non_chat_gguf_refusal_for_path(str(path), None)


@pytest.mark.parametrize(
    "arch, expected",
    [
        ("dflash", True),
        ("eagle3", True),
        ("gemma4-assistant", True),
        ("gemma4", False),
        (" DFlash ", True),
        ("llama", False),
        ("inkling2", False),
        ("", False),
        (None, False),
    ],
)
def test_drafter_only_architectures(arch, expected):
    from utils.gguf_archs import is_drafter_only_gguf_architecture
    assert is_drafter_only_gguf_architecture(arch) is expected


def test_dflash_drafter_names_its_target_model_before_teardown(tmp_path, monkeypatch):
    path = _write_gguf(
        tmp_path / "Inkling-2-Mini-DFlash2-Draft-BF16.gguf",
        {
            "general.architecture": "dflash",
            "general.type": "model",
            "general.name": "Inkling 2 Mini DFlash2",
            "general.base_model.0.name": "Inkling 2 Mini",
        },
    )
    backend = LlamaCppBackend()
    monkeypatch.setattr(backend, "_find_llama_server_binary", lambda: None)

    def fail_teardown():
        pytest.fail("The drafter reached model teardown")

    monkeypatch.setattr(backend, "_kill_process", fail_teardown)
    intent = GgufLoadIntent(
        model_identifier = str(path), gguf_path = str(path), gpu_memory_mode = "manual", gpu_layers = 0
    )
    with pytest.raises(ValueError) as exc_info:
        backend.load_model(intent)
    message = str(exc_info.value)
    assert "DFlash speculative-decoding drafter" in message
    assert "(Inkling 2 Mini)" in message
    assert "Studio owner" in message
    assert "--spec-type draft-dflash --model-draft" in message


def test_eagle3_drafter_without_a_base_model_still_refused(tmp_path):
    path = _write_gguf(tmp_path / "eagle3-draft.gguf", {"general.architecture": "eagle3"})
    message = _refusal(path)
    assert message is not None
    assert "EAGLE-3 speculative-decoding drafter" in message
    assert "For chat, load the model it drafts for." in message
    assert "--spec-type draft-eagle3 --model-draft" in message


def test_gemma4_assistant_points_at_draft_mtp(tmp_path):
    path = _write_gguf(
        tmp_path / "gemma-4-assistant.gguf",
        {"general.architecture": "gemma4-assistant", "general.base_model.0.name": "Gemma 4 E4B It"},
    )
    message = _refusal(path)
    assert message is not None
    assert "Gemma 4 assistant speculative-decoding drafter" in message
    assert "(Gemma 4 E4B It)" in message
    assert "--spec-type draft-mtp --model-draft" in message


def test_the_suggested_custom_args_pass_validation():
    for spec_type in ("draft-dflash", "draft-eagle3", "draft-mtp"):
        args = ["--spec-type", spec_type, "--model-draft", "/models/draft.gguf"]
        assert validate_extra_args(args) == args
        assert owner_only_path_args(args) == [("--model-draft", "/models/draft.gguf")]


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
    path = _write_gguf(tmp_path / "remote.gguf", {"general.architecture": "dflash"}, truncated = True)
    message = _refusal(path)
    assert message is not None
    assert "DFlash speculative-decoding drafter" in message
