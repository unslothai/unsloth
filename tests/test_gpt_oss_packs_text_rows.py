# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""gpt-oss packs text rows like other models once unsloth_zoo's gpt-oss attention keeps documents apart."""

import sys
import types

import pytest


def _zoo(monkeypatch, installed, documents):
    sink = types.ModuleType("unsloth_zoo.flex_attention.flash_sink")
    if documents:
        sink.packed_documents = lambda *args: None
    patch = types.ModuleType("unsloth_zoo.temporary_patches.gpt_oss")
    patch._GPT_OSS_FLEX_SINK_ATTENTION_INSTALLED = installed
    import unsloth_zoo.temporary_patches

    monkeypatch.setitem(sys.modules, sink.__name__, sink)
    monkeypatch.setitem(sys.modules, patch.__name__, patch)
    monkeypatch.setattr(unsloth_zoo.temporary_patches, "gpt_oss", patch, raising = False)


@pytest.mark.parametrize(
    "installed, documents, blocked",
    [(True, True, False), (False, True, True), (True, False, True)],
)
def test_gpt_oss_packs_only_with_document_borders(monkeypatch, installed, documents, blocked):
    from unsloth.trainer import _in_padding_free_blocklist
    _zoo(monkeypatch, installed, documents)
    assert _in_padding_free_blocklist(["gpt_oss"]) is blocked


def test_other_models_are_judged_by_name(monkeypatch):
    from unsloth.trainer import _in_padding_free_blocklist

    _zoo(monkeypatch, True, True)
    assert _in_padding_free_blocklist(["gemma2"])
    assert _in_padding_free_blocklist(["gemma2", "gpt_oss"])
    assert not _in_padding_free_blocklist(["qwen3"])
