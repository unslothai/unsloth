# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""TRL's truncate_with_protected_tokens needs 0.20.0."""

from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

# daily-fresh-fetch installs only pytest here.
if importlib.util.find_spec("torch") is None:
    pytest.skip("torch not installed", allow_module_level = True)

_SPOOF_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SPOOF_DIR))
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

_spoof.apply()


_TRL_0_18_BLOCK = """
    def _generate_and_score_completions(self, inputs):
        device = self.accelerator.device
        prompts = [x["prompt"] for x in inputs]
        if self.max_prompt_length is not None:
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]
            prompt_mask = prompt_mask[:, -self.max_prompt_length :]
        if self.use_vllm:
            pass
        return inputs
"""

_TRL_0_22_BLOCK = """
    def _generate_and_score_completions(self, inputs):
        device = self.accelerator.device
        prompts = [x["prompt"] for x in inputs]
        if self.max_prompt_length is not None:
            protected = [self.image_token_id, self.vision_start_token_id, self.vision_end_token_id]
            protected = [token for token in protected if token is not None]
            prompt_ids, prompt_mask = truncate_with_protected_tokens(
                prompt_ids, prompt_mask, self.max_prompt_length, protected
            )
            prompts_text = [re.sub(rf"^({re.escape(self.pad_token)})+", "", text) for text in prompts_text]
        if self.use_vllm:
            pass
        return inputs
"""


def _injected(source: str) -> str:
    from unsloth.models.rl_replacements import grpo_trainer__generate_and_score_completions
    return grpo_trainer__generate_and_score_completions("_generate_and_score_completions", source)


class _TrainerWithoutVisionIds:
    max_prompt_length = 8
    # Every TRL trainer has one; a text model's tokenizer names no image token.
    processing_class = SimpleNamespace()


def _protected_lines(emitted: str) -> str:
    match = re.search(
        r"^(\s*)protected = \[.*?^\1protected = \[token for token in protected if token is not None\]",
        emitted,
        re.DOTALL | re.MULTILINE,
    )
    assert match, (
        "the substitution no longer emits the two `protected` statements this test drives. "
        "If the block was rewritten, retarget the test; do not delete it."
    )
    indent = match.group(1)
    return "\n".join(line[len(indent) :] for line in match.group(0).split("\n"))


def test_the_pre_0_20_block_is_left_alone() -> None:
    source = _TRL_0_18_BLOCK
    emitted = _injected(source)
    assert "truncate_with_protected_tokens" not in emitted, (
        "the substitution fired on a block with no truncate_with_protected_tokens in it, so "
        "the emitted call has no definition to reach and training raises NameError"
    )
    assert (
        "prompt_ids = prompt_ids[:, -self.max_prompt_length :]" in emitted
    ), "TRL's own prompt slicing was removed on a release that cannot host the replacement"
    for absent in ("self.pad_token", "self.image_token", "protected"):
        assert absent not in emitted, f"{absent!r} was injected into a release that lacks it"


def test_the_substitution_still_fires_on_the_0_20_shape() -> None:
    emitted = _injected(_TRL_0_22_BLOCK)
    assert 'getattr(self, "image_token_id", None)' in emitted, (
        "the prompt-trim substitution did not fire on the trl 0.20.0+ block shape, so the "
        "rest of this file proves nothing about it"
    )


def test_the_emitted_block_runs_without_the_vision_token_ids() -> None:
    lines = _protected_lines(_injected(_TRL_0_22_BLOCK))
    scope = {"self": _TrainerWithoutVisionIds()}
    exec(lines, scope)  # noqa: S102 - executing our own generated source is the point
    assert scope["protected"] == [], (
        f"with none of the three ids set, nothing should be protected, got "
        f"{scope['protected']!r}"
    )


def test_the_ids_are_still_protected_when_trl_does_set_them() -> None:
    class _TrainerWithVisionIds(_TrainerWithoutVisionIds):
        image_token_id = 151655
        vision_start_token_id = 151652
        vision_end_token_id = 151653

    lines = _protected_lines(_injected(_TRL_0_22_BLOCK))
    scope = {"self": _TrainerWithVisionIds()}
    exec(lines, scope)  # noqa: S102
    assert scope["protected"] == [151655, 151652, 151653], (
        f"the vision token ids must still reach truncate_with_protected_tokens, got "
        f"{scope['protected']!r}"
    )


def test_one_missing_id_does_not_discard_the_others() -> None:
    class _TrainerWithOneId(_TrainerWithoutVisionIds):
        image_token_id = 151655

    lines = _protected_lines(_injected(_TRL_0_22_BLOCK))
    scope = {"self": _TrainerWithOneId()}
    exec(lines, scope)  # noqa: S102
    assert scope["protected"] == [151655], f"got {scope['protected']!r}"


def test_the_processors_own_picture_token_is_protected() -> None:
    """Transformers 5: Gemma 3's image_token_id on the trainer is only the start marker."""

    class _Gemma3Trainer(_TrainerWithoutVisionIds):
        image_token_id = 255999
        processing_class = SimpleNamespace(tokenizer = SimpleNamespace(image_token_id = 262144))

    scope = {"self": _Gemma3Trainer()}
    exec(_protected_lines(_injected(_TRL_0_22_BLOCK)), scope)  # noqa: S102
    assert scope["protected"] == [255999, 262144], f"got {scope['protected']!r}"


def test_bare_attribute_access_would_still_have_failed() -> None:
    """Must raise, else the tests above pass trivially."""
    pre_fix = (
        "protected = [self.image_token_id, self.vision_start_token_id, self.vision_end_token_id]\n"
        "protected = [token for token in protected if token is not None]\n"
    )
    with pytest.raises(AttributeError, match = "image_token_id"):
        exec(pre_fix, {"self": _TrainerWithoutVisionIds()})  # noqa: S102
