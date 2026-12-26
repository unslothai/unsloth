# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from core.inference.llama_cpp import _subsequence_index, LlamaCppBackend

_SPEC_FLAGS = ["--spec-type", "mtp", "--draft-max", "16"]

_CMD = [
    "llama-server",
    "-m",
    "model.gguf",
    "--gpu-layers",
    "99",
    "--fit",
    "off",
    "--tensor-split",
    "3,1",
    "--split-mode",
    "tensor",
    *_SPEC_FLAGS,
    "--chat-template-file",
    "t.jinja",
    "--api-key",
    "SECRET",
    "--cache-ram",
    "0",
]
_HINT = _CMD.index("--spec-type")


def _fallback(cmd, hint = _HINT):
    at = _subsequence_index(cmd, _SPEC_FLAGS, hint)
    return cmd[:at] + ["--spec-default"] + cmd[at + len(_SPEC_FLAGS) :]


def _narrowed(*flags):
    return LlamaCppBackend._without_flags(_CMD, flags)


def test_the_hint_still_works_when_nothing_narrowed():
    assert _fallback(_CMD) == [
        "llama-server",
        "-m",
        "model.gguf",
        "--gpu-layers",
        "99",
        "--fit",
        "off",
        "--tensor-split",
        "3,1",
        "--split-mode",
        "tensor",
        "--spec-default",
        "--chat-template-file",
        "t.jinja",
        "--api-key",
        "SECRET",
        "--cache-ram",
        "0",
    ]


def test_the_api_key_survives_the_four_token_narrowing():
    fb = _fallback(_narrowed("--split-mode", "-sm", "--tensor-split", "-ts"))
    assert fb[fb.index("--api-key") + 1] == "SECRET"
    assert "--chat-template-file" in fb and "t.jinja" in fb


def test_the_failed_drafter_is_not_re_run_after_narrowing():
    """llama.cpp accumulates spec types: --spec-default can't undo --spec-type."""
    for flags in (
        ("--tensor-split", "-ts"),
        ("--split-mode", "-sm"),
        ("--split-mode", "-sm", "--tensor-split", "-ts"),
    ):
        fb = _fallback(_narrowed(*flags))
        assert "--spec-type" not in fb, flags
        assert "--draft-max" not in fb, flags
        assert fb.count("--spec-default") == 1, flags


def test_no_token_is_lost_by_any_narrowing():
    for flags in (
        ("--tensor-split", "-ts"),
        ("--split-mode", "-sm"),
        ("--split-mode", "-sm", "--tensor-split", "-ts"),
    ):
        narrowed = _narrowed(*flags)
        fb = _fallback(narrowed)
        kept = [t for t in narrowed if t not in _SPEC_FLAGS]
        assert [t for t in fb if t != "--spec-default"] == kept, flags


def test_the_block_is_found_even_if_it_moved_right():
    padded = ["--threads", "8", *_CMD]
    fb = _fallback(padded)
    # Compare the whole list: a slice cut early would eat --split-mode.
    assert [t for t in fb if t != "--spec-default"] == [t for t in padded if t not in _SPEC_FLAGS]
    assert fb.count("--spec-default") == 1
    assert fb[fb.index("--api-key") + 1] == "SECRET"


def test_an_absent_block_does_not_raise():
    stripped = [t for t in _CMD if t not in _SPEC_FLAGS]
    at = _subsequence_index(stripped, _SPEC_FLAGS, _HINT)
    assert 0 <= at <= len(stripped)
