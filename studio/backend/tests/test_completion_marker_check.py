# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
    calls, notes, trainer = _run(tokenizer, name)

    probe = build_marker_probe(tokenizer, tokenizer)
    assert probe is not None and probe["eot"]
    assert (
        marker_problems(
            tokenizer, probe, calls[0].get("instruction_part"), calls[0].get("response_part")
        )
        == []
    )

    text, trained = _trained_text(tokenizer, trainer.mask)
    for message in CONVERSATION:
        assert (message["content"] in trained) == (message["role"] == "assistant"), message
    # Non-final assistant turns' end-of-turn text must be trained.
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
    specials = ["<|turn_system|>", "<|turn_user|>", "<|turn_assistant|>", "<|close|>", "<|stop|>"]
    tokenizer = byte_level_tokenizer(_NEW_FAMILY, specials, eos_token = "<|stop|>")
    glued = ("<|close|><|stop|><|turn_user|>", "<|close|><|turn_assistant|>")
    calls, notes, trainer = _run(tokenizer, "org/new-family", detect_fn = lambda p: glued)

    assert calls == [{"instruction_part": "<|turn_user|>", "response_part": "<|turn_assistant|>"}]
    assert _objective_warnings(notes)
    _, trained = _trained_text(tokenizer, trainer.mask)
    assert trained.count("<|close|><|stop|>") == 3 and "question" not in trained


def test_harmony_trains_assistant_call_and_answer_but_not_result(monkeypatch):
    import sys
    from core.training.token_preview_worker import _mask

    tokenizer = family_tokenizer("unsloth/gpt-oss-20b")
    tokenizer.add_tokens(["<|call|>"], special_tokens = True)
    _, _, trainer = _run(tokenizer, "org/renamed")
    call = {"type": "function", "function": {"name": "lookup", "arguments": {"id": 72}}}
    text, trained = _trained_text(
        tokenizer,
        trainer.mask,
        [
            {"role": "user", "content": "My question"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "content": "External result"},
            {"role": "assistant", "content": "My answer"},
        ],
    )
    assert "72}<|call|>" in trained and "My answer<|return|>" in trained
    assert "External result" not in trained and "My question" not in trained
    monkeypatch.setitem(sys.modules, "unsloth.chat_templates", zoo)
    batch = {"input_ids": [tokenizer(text, add_special_tokens = False)["input_ids"]]}
    labels, info = _mask(tokenizer, "org/renamed", batch)
    assert labels == trainer.mask(batch)["labels"]
    assert (info["instruction_part"], info["response_part"]) == zoo.get_chat_template_parts(
        tokenizer
    )


def test_roleless_chat_template_stops_when_no_pair_passes():
    template = "{% for m in messages %}<|msg|>{{ m.content }}<|end|>{% endfor %}"
    tokenizer = byte_level_tokenizer(template, ["<|msg|>", "<|end|>"], eos_token = "<|end|>")
    with pytest.raises(ValueError, match = "no marker pair passed"):
        _run(tokenizer, "org/roleless", detect_fn = lambda p: ("<|msg|>", "<|end|>"))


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


def _inkling_gguf_tokenizer():
    # The Inkling 2 GGUF ships its template without a generation prompt: the model writes the header.
    tokenizer = family_tokenizer(INKLING)
    template = tokenizer.chat_template
    tail = '{%- if add_generation_prompt -%}\n    {{- "<|message_model|>" -}}\n{%- endif -%}'
    assert tail in template
    tokenizer.chat_template = template.replace(tail, "")
    return tokenizer


def _inkling_gguf_labels(
    detect_fn,
    conversation = CONVERSATION[:2],
    eval_labels = None,
):
    tokenizer = _inkling_gguf_tokenizer()
    text = tokenizer.apply_chat_template(conversation, tokenize = False)
    ids = tokenizer(text, add_special_tokens = False)["input_ids"]
    datasets = pytest.importorskip("datasets")
    calls, notes = [], []

    def train_fn(trainer, **kwargs):
        calls.append(kwargs)
        kwargs.pop("num_proc", None)
        mask = zoo.train_on_responses_only(
            None, tokenizer = trainer.processing_class, return_function = True, **kwargs
        )
        trainer.train_dataset = trainer.train_dataset.map(mask, batched = True)
        return trainer

    trainer = types.SimpleNamespace(
        processing_class = tokenizer,
        train_dataset = datasets.Dataset.from_dict({"input_ids": [ids]}),
        eval_dataset = None
        if eval_labels is None
        else datasets.Dataset.from_dict({"input_ids": [ids], "labels": [eval_labels(ids)]}),
    )
    trainer, applied = apply_completion_masking(
        trainer, INKLING, train_fn, notify = lambda *a: notes.append(a), detect_fn = detect_fn
    )
    assert applied is True
    labels = trainer.train_dataset["labels"][0]
    prompt = tokenizer.apply_chat_template(
        conversation[:1], tokenize = False, add_generation_prompt = True
    )
    prompt_len = len(tokenizer(prompt, add_special_tokens = False)["input_ids"])
    _inkling_gguf_labels.trainer = trainer
    return tokenizer, ids, labels, prompt, prompt_len, calls, notes


@pytest.mark.parametrize(
    "detected",
    [
        ("<|message_user|><|content_text|>", "<|message_model|><|content_text|>"),
        INKLING_GLUED,
    ],
)
def test_inkling_gguf_template_trains_the_reply_header_the_model_emits(detected):
    """Fails before the fix: the prompt ends at the user's <|end_message|>, the header after it
    was masked, so the only trained transition out of <|end_message|> was end-of-sequence."""
    tokenizer, ids, labels, prompt, prompt_len, calls, notes = _inkling_gguf_labels(
        lambda p: detected
    )
    assert prompt.endswith("<|end_message|>")
    assert ids[prompt_len] == tokenizer.convert_tokens_to_ids("<|message_model|>")
    # The first token generated at inference is trained, and so is everything after it.
    assert all(label == token for token, label in zip(ids[prompt_len:], labels[prompt_len:]))
    assert all(label == -100 for label in labels[:prompt_len])
    assert any("no generation prompt" in message for _, message in notes)


def test_template_with_a_generation_prompt_keeps_the_header_masked():
    tokenizer = family_tokenizer(INKLING)
    probe = build_marker_probe(tokenizer, tokenizer)
    assert probe["header"] == "<|message_model|>" and probe["emitted_header"] == ""
    assert build_marker_probe(*[_inkling_gguf_tokenizer()] * 2)["emitted_header"] == (
        "<|message_model|><|content_text|>"
    )


_AUTO_PAIR = ("<|message_user|><|content_text|>", "<|message_model|><|content_text|>")


@pytest.mark.parametrize(
    "reply",
    [
        {"role": "assistant", "reasoning_content": "Weigh the options", "content": "Go north"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
                }
            ],
        },
    ],
    ids = ["reasoning", "tool_call"],
)
@pytest.mark.parametrize("detected", [_AUTO_PAIR, INKLING_GLUED], ids = ["auto", "glued"])
def test_inkling_gguf_template_trains_the_first_token_of_reasoning_and_tool_replies(
    reply, detected
):
    """The text-reply header alone left <|message_model|> masked before reasoning or a tool call."""
    conversation = [{"role": "user", "content": "Plan a trip"}, reply]
    if "tool_calls" in reply:
        conversation += [
            {"role": "tool", "content": "Sunny skies"},
            {"role": "assistant", "content": "It is sunny"},
        ]
    tokenizer, ids, labels, prompt, prompt_len, calls, _ = _inkling_gguf_labels(
        lambda p: detected, conversation
    )
    assert calls[0] == ROLE_TOKENS
    assert ids[prompt_len] == tokenizer.convert_tokens_to_ids("<|message_model|>")
    assert labels[prompt_len] == ids[prompt_len]
    trained = tokenizer.decode([t for t, label in zip(ids, labels) if label != -100])
    assert "Plan a trip" not in trained and "Sunny skies" not in trained
    assert (
        ("Weigh the options" in trained) if "reasoning_content" in reply else ("Paris" in trained)
    )


def test_inkling_gguf_header_pass_keeps_labels_an_eval_split_brought():
    """A pre-tokenized eval split that excludes the header keeps it excluded; train still learns it."""
    header_id = _inkling_gguf_tokenizer().convert_tokens_to_ids("<|message_model|>")
    tokenizer, ids, labels, _, prompt_len, _, _ = _inkling_gguf_labels(
        lambda p: _AUTO_PAIR,
        eval_labels = lambda ids: [-100 if token == header_id else token for token in ids],
    )
    assert ids[prompt_len] == header_id and labels[prompt_len] == header_id
    eval_row = _inkling_gguf_labels.trainer.eval_dataset["labels"][0]
    assert eval_row[prompt_len] == -100
    assert eval_row[prompt_len + 1] == ids[prompt_len + 1]


def test_inkling_gguf_header_notice_only_when_a_labels_column_was_edited():
    """Collate-time maskers keep no labels column, so nothing claims the header is trained."""
    _, notes, _ = _run(_inkling_gguf_tokenizer(), INKLING, detect_fn = lambda p: _AUTO_PAIR)
    assert not any("no generation prompt" in message for _, message in notes)
