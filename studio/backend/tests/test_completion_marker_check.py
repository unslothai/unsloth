# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Completion markers are scored on a probe conversation before training: a pair that skips the
reply's end-of-turn tokens or trains user text is rejected with a sticky warning."""

import types

import pytest

from ._chat_template_fixtures import FAMILIES, byte_level_tokenizer, family_tokenizer
from utils.datasets.completion_masking import (
    apply_completion_masking,
    build_marker_probe,
    marker_problems,
)

zoo = pytest.importorskip("unsloth_zoo.dataset_utils")

INKLING = "unsloth/Inkling-2-Mini"
ROLE_TOKENS = {"instruction_part": "<|message_user|>", "response_part": "<|message_model|>"}
# unsloth_zoo 2026.11.3 auto-detection: the previous turn's end tokens glued onto both markers.
INKLING_GLUED = (
    "<|end_message|><|content_model_end_sampling|><|message_user|><|content_text|>",
    "<|end_message|><|message_model|><|content_text|>",
)
GPT_OSS_GLUED = (
    "<|end|><|start|>user<|message|>",
    "<|end|><|start|>assistant<|channel|>final<|message|>",
)

CONVERSATION = [
    {"role": "user", "content": "First question about tides"},
    {"role": "assistant", "content": "Tides follow the moon"},
    {"role": "user", "content": "Second question about rivers"},
    {"role": "assistant", "content": "Rivers flow downhill"},
    {"role": "user", "content": "Third question about clouds"},
    {"role": "assistant", "content": "Clouds hold water"},
]


def _run(
    tokenizer,
    model_name,
    detect_fn = None,
):
    """apply_completion_masking with zoo's real label function; returns (calls, notes, trainer)."""
    calls, notes = [], []

    def train_fn(trainer, **kwargs):
        calls.append(kwargs)
        kwargs.pop("num_proc", None)
        mask = zoo.train_on_responses_only(
            None, tokenizer = trainer.processing_class, return_function = True, **kwargs
        )
        trainer.mask = mask
        return trainer

    trainer = types.SimpleNamespace(processing_class = tokenizer)
    trainer, applied = apply_completion_masking(
        trainer,
        model_name,
        train_fn,
        notify = lambda level, message: notes.append((level, message)),
        detect_fn = detect_fn,
    )
    assert applied is True
    return calls, notes, trainer


def _trained_text(
    tokenizer,
    mask,
    conversation = CONVERSATION,
):
    text = tokenizer.apply_chat_template(conversation, tokenize = False)
    ids = tokenizer(text, add_special_tokens = False)["input_ids"]
    labels = mask({"input_ids": [ids]})["labels"][0]
    return text, tokenizer.decode([t for t, label in zip(ids, labels) if label != -100])


def _objective_warnings(notes):
    return [m for level, m in notes if level == "objective_warning"]


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_family_markers_train_replies_and_end_of_turn_only(name):
    tokenizer = family_tokenizer(name)
    # Whatever the installed zoo auto-detects, the markers used must pass the probe.
    calls, notes, trainer = _run(tokenizer, name)

    probe = build_marker_probe(tokenizer, tokenizer)
    assert probe is not None and probe["eot"]
    chosen = calls[0]
    assert (
        marker_problems(tokenizer, probe, chosen["instruction_part"], chosen["response_part"]) == []
    )

    text, trained = _trained_text(tokenizer, trainer.mask)
    for message in CONVERSATION:
        assert (message["content"] in trained) == (message["role"] == "assistant"), message
    # Every assistant turn's end-of-turn text is trained, the non-final ones included.
    eot = probe["eot"]
    first_end = text.index("Tides follow the moon") + len("Tides follow the moon")
    following = text[first_end:].lstrip()
    closer = eot if following.startswith(eot) else following[: following.index(">") + 1]
    assert trained.count(closer) >= 2 or trained.count(eot) >= 3, (closer, trained)


def test_inkling_content_tag_is_dropped_from_corrected_auto_markers():
    # unsloth_zoo 2026.11.13 auto-detection, which stops at the role token but keeps <|content_text|>.
    fixed = ("<|message_user|><|content_text|>", "<|message_model|><|content_text|>")
    calls, notes, _ = _run(family_tokenizer(INKLING), INKLING, detect_fn = lambda p: fixed)
    assert calls == [ROLE_TOKENS]
    assert _objective_warnings(notes) == []


def test_inkling_glued_auto_markers_are_rejected_for_role_tokens():
    tokenizer = family_tokenizer(INKLING)
    calls, notes, trainer = _run(tokenizer, INKLING, detect_fn = lambda p: INKLING_GLUED)

    assert calls == [ROLE_TOKENS]
    warnings = _objective_warnings(notes)
    assert len(warnings) == 1 and "end-of-turn tokens" in warnings[0], warnings
    _, trained = _trained_text(tokenizer, trainer.mask)
    assert trained.count("<|end_message|><|content_model_end_sampling|>") == 3


def test_inkling_role_tokens_keep_reasoning_trained():
    tokenizer = family_tokenizer(INKLING)
    _, _, trainer = _run(tokenizer, INKLING, detect_fn = lambda p: INKLING_GLUED)
    conversation = [
        {"role": "user", "content": "Plan a trip"},
        {"role": "assistant", "reasoning_content": "Weigh the options", "content": "Go north"},
        {"role": "user", "content": "Why"},
        {"role": "assistant", "content": "It is cooler"},
    ]
    _, trained = _trained_text(tokenizer, trainer.mask, conversation)
    assert "Weigh the options" in trained and "Go north" in trained
    assert "Plan a trip" not in trained


def test_gpt_oss_glued_auto_markers_fall_back_to_correct_markers():
    """Fails on main: the glued pair masked every non-final <|end|>, silently."""
    name = "unsloth/gpt-oss-20b"
    tokenizer = family_tokenizer(name)
    calls, notes, trainer = _run(tokenizer, name, detect_fn = lambda p: GPT_OSS_GLUED)

    assert calls[0] != dict(zip(("instruction_part", "response_part"), GPT_OSS_GLUED))
    assert any("<|end|>" in w for w in _objective_warnings(notes))
    _, trained = _trained_text(tokenizer, trainer.mask)
    assert trained.count("<|end|>") == 2 and "question" not in trained


_NEW_FAMILY = (
    "{% for m in messages %}<|turn_{{ m.role }}|>{{ m.content }}<|close|>"
    "{% if m.role == 'assistant' %}<|stop|>{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|turn_assistant|>{% endif %}"
)


def test_unknown_template_with_glued_detection_gets_template_markers():
    """A family no table knows: markers read off the template replace the glued detection."""
    specials = ["<|turn_system|>", "<|turn_user|>", "<|turn_assistant|>", "<|close|>", "<|stop|>"]
    tokenizer = byte_level_tokenizer(_NEW_FAMILY, specials, eos_token = "<|stop|>")
    glued = ("<|close|><|stop|><|turn_user|>", "<|close|><|turn_assistant|>")
    calls, notes, trainer = _run(tokenizer, "org/new-family", detect_fn = lambda p: glued)

    assert calls == [{"instruction_part": "<|turn_user|>", "response_part": "<|turn_assistant|>"}]
    assert _objective_warnings(notes)
    _, trained = _trained_text(tokenizer, trainer.mask)
    assert trained.count("<|close|><|stop|>") == 3 and "question" not in trained


def test_no_verified_pair_keeps_previous_choice_with_warning():
    # Roles render identically, so no marker pair can tell a reply from a question.
    template = "{% for m in messages %}<|msg|>{{ m.content }}<|end|>{% endfor %}"
    tokenizer = byte_level_tokenizer(template, ["<|msg|>", "<|end|>"], eos_token = "<|end|>")
    calls, notes, _ = _run(tokenizer, "org/roleless", detect_fn = lambda p: ("<|msg|>", "<|end|>"))

    assert calls == [{"instruction_part": "<|msg|>", "response_part": "<|end|>"}]
    assert any("no marker pair passed" in w for w in _objective_warnings(notes))


def test_unrenderable_template_skips_the_check():
    tokenizer = byte_level_tokenizer("{{ raise_exception('no') }}", [], eos_token = "</s>")
    assert build_marker_probe(tokenizer, tokenizer) is None
    calls, notes, _ = _run(tokenizer, "org/broken", detect_fn = lambda p: ("<a>", "<b>"))
    assert calls == [{"instruction_part": "<a>", "response_part": "<b>"}]
    assert _objective_warnings(notes) == []


def test_preset_markers_are_checked_but_kept():
    tokenizer = family_tokenizer(INKLING)
    tokenizer._unsloth_input_part, tokenizer._unsloth_output_part = INKLING_GLUED
    calls, notes, _ = _run(tokenizer, INKLING)
    assert calls == [{}]
    assert any("tokenizer preset" in w for w in _objective_warnings(notes))


PHI35_TEMPLATE = (
    "{% for message in messages %}{% if message['role'] == 'system' and message['content'] %}"
    "{{'<|system|>\n' + message['content'] + '<|end|>\n'}}{% elif message['role'] == 'user' %}"
    "{{'<|user|>\n' + message['content'] + '<|end|>\n'}}{% elif message['role'] == 'assistant' %}"
    "{{'<|assistant|>\n' + message['content'] + '<|end|>\n'}}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% else %}{{ eos_token }}{% endif %}"
)


def test_end_of_turn_sharing_a_prefix_with_the_next_role_token_is_not_flagged():
    # Phi-3.5: "<|end|>\n<|endoftext|>" and "<|end|>\n<|user|>" share "<|end|>\n<|", which ends
    # inside <|user|>; the correct markers must pass without a warning.
    tokenizer = byte_level_tokenizer(
        PHI35_TEMPLATE,
        ["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"],
        "<s>",
        "<|endoftext|>",
    )
    calls, notes, _ = _run(
        tokenizer,
        "unsloth/Phi-3.5-mini-instruct",
        detect_fn = lambda p: ("<|user|>\n", "<|assistant|>\n"),
    )
    assert calls == [{"instruction_part": "<|user|>\n", "response_part": "<|assistant|>\n"}]
    assert [n for n in notes if n[0] != "info"] == []
