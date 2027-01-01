# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A vLLM engine that TRL builds itself also keeps token ids that already hold every picture token."""

import sys
import types

import pytest


def test_helper_asks_the_installed_zoo(monkeypatch):
    from unsloth.models.rl_replacements import _unsloth_vllm_keeps_expanded_prompts as keeps

    calls = []
    zoo = types.ModuleType("unsloth_zoo.vllm_utils")
    monkeypatch.setitem(sys.modules, "unsloth_zoo.vllm_utils", zoo)
    assert keeps() is False  # an older unsloth_zoo
    zoo.patch_vllm_expanded_prompts = lambda: calls.append(1) or True
    assert keeps() is True and calls == [1]


def test_engine_still_starts_when_zoo_cannot_import_its_vllm_part(monkeypatch):
    from unsloth.models.rl_replacements import _unsloth_vllm_keeps_expanded_prompts as keeps

    class Broken(types.ModuleType):
        def __getattr__(self, name):
            raise RuntimeError(name)

    monkeypatch.setitem(sys.modules, "unsloth_zoo.vllm_utils", Broken("unsloth_zoo.vllm_utils"))
    assert keeps() is False


def test_trl_engine_is_built_after_the_patch():
    generation = pytest.importorskip("trl.generation.vllm_generation")
    from unsloth.models import rl_replacements

    rl_replacements.vllm_generation_init_patch()
    names = generation.VLLMGeneration._init_vllm.__code__.co_names
    assert names.index("_unsloth_vllm_keeps_expanded_prompts") < names.index("LLM")
    assert (
        generation._unsloth_vllm_keeps_expanded_prompts
        is rl_replacements._unsloth_vllm_keeps_expanded_prompts
    )
