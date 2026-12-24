# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Completion-only masking for CUDA and MLX: auto-detect first, table markers as the fallback."""

from __future__ import annotations

from pathlib import Path

import pytest

from utils.datasets.completion_masking import (
    apply_completion_masking,
    count_truncated_drops,
    lookup_manual_markers,
    truncated_drop_cause,
)
from utils.datasets.model_mappings import TEMPLATE_TO_RESPONSES_MAPPER


class _Trainer:
    """Sentinel trainer; train_fn wraps it in a new object when applied."""


class _Recorder:
    """Fake train_on_responses_only that records calls."""

    def __init__(self):
        self.calls = []

    def __call__(self, trainer, **kwargs):
        self.calls.append(kwargs)
        wrapped = _Trainer()
        wrapped.wrapped_from = trainer
        return wrapped


def _detect_ok(processor):
    return "<INS>", "<RES>"


def _detect_fail(processor):
    raise ValueError(
        "Unsloth: Could not reliably auto-detect response_part - "
        "pass instruction_part and response_part."
    )


_AUTO = {"instruction_part": "<INS>", "response_part": "<RES>"}


class _Notes:
    def __init__(self):
        self.messages = []

    def __call__(self, level, message):
        self.messages.append((level, message))

    def warnings(self):
        return [m for level, m in self.messages if level == "warning"]


def test_unmapped_model_uses_auto_detection():
    trainer = _Trainer()
    train_fn = _Recorder()
    notes = _Notes()

    result, applied = apply_completion_masking(
        trainer, "LiquidAI/LFM2-8B-A1B", train_fn, notify = notes, detect_fn = _detect_ok
    )

    assert applied is True
    assert result.wrapped_from is trainer
    assert train_fn.calls == [dict(_AUTO)]
    assert notes.warnings() == []


def test_mapped_model_prefers_auto_detection():
    trainer = _Trainer()
    train_fn = _Recorder()

    _, applied = apply_completion_masking(
        trainer, "unsloth/Qwen3-0.6B", train_fn, detect_fn = _detect_ok
    )

    assert applied is True
    assert train_fn.calls == [dict(_AUTO)]


def test_dataset_template_uses_alpaca_markers_without_detection():
    trainer = _Trainer()
    train_fn = _Recorder()

    def detect(_processor):
        raise AssertionError("dataset template must bypass tokenizer detection")

    result, applied = apply_completion_masking(
        trainer,
        "unsloth/Llama-3.2-1B-Instruct",
        train_fn,
        detect_fn = detect,
        dataset_template = "alpaca",
    )

    expected = TEMPLATE_TO_RESPONSES_MAPPER["alpaca"]
    assert applied is True
    assert result.wrapped_from is trainer
    assert train_fn.calls == [
        {
            "instruction_part": expected["instruction"],
            "response_part": expected["response"],
        }
    ]


def test_dataset_template_temporarily_replaces_tokenizer_markers():
    class _Tok:
        _unsloth_input_part = "<MODEL_INPUT>"
        _unsloth_output_part = "<MODEL_OUTPUT>"

    trainer = _Trainer()
    trainer.processing_class = _Tok()
    expected = TEMPLATE_TO_RESPONSES_MAPPER["alpaca"]
    calls = []

    def train_fn(current_trainer, **kwargs):
        if kwargs and hasattr(current_trainer.processing_class, "_unsloth_input_part"):
            raise ValueError("custom markers conflict with tokenizer markers")
        calls.append(kwargs)
        assert current_trainer.processing_class._unsloth_input_part == expected["instruction"]
        assert current_trainer.processing_class._unsloth_output_part == expected["response"]
        return current_trainer

    result, applied = apply_completion_masking(
        trainer,
        "unsloth/Llama-3.2-1B-Instruct",
        train_fn,
        dataset_template = "alpaca",
    )

    assert applied is True
    assert result is trainer
    assert calls == [{}]
    assert trainer.processing_class._unsloth_input_part == "<MODEL_INPUT>"
    assert trainer.processing_class._unsloth_output_part == "<MODEL_OUTPUT>"


def test_dataset_template_restores_tokenizer_markers_after_failure():
    class _Tok:
        _unsloth_input_part = "<MODEL_INPUT>"
        _unsloth_output_part = "<MODEL_OUTPUT>"

    trainer = _Trainer()
    trainer.processing_class = _Tok()

    def train_fn(_trainer, **_kwargs):
        raise RuntimeError("masking failed")

    with pytest.raises(RuntimeError, match = "masking failed"):
        apply_completion_masking(
            trainer,
            "unsloth/Llama-3.2-1B-Instruct",
            train_fn,
            dataset_template = "alpaca",
        )

    assert trainer.processing_class._unsloth_input_part == "<MODEL_INPUT>"
    assert trainer.processing_class._unsloth_output_part == "<MODEL_OUTPUT>"


def test_dataset_template_forwards_num_proc():
    train_fn = _Recorder()

    apply_completion_masking(
        _Trainer(),
        "unsloth/Llama-3.2-1B-Instruct",
        train_fn,
        num_proc = 4,
        dataset_template = "alpaca",
    )

    assert train_fn.calls[0]["num_proc"] == 4


def test_unknown_dataset_template_fails_loudly():
    train_fn = _Recorder()

    with pytest.raises(ValueError, match = "Unknown completion masking template"):
        apply_completion_masking(
            _Trainer(),
            "unsloth/Llama-3.2-1B-Instruct",
            train_fn,
            dataset_template = "missing",
        )

    assert train_fn.calls == []


def test_gpt_oss_uses_auto_detection_first():
    # Quantized gpt-oss templates lack <|channel|>final, so manual markers match nothing.
    trainer = _Trainer()
    train_fn = _Recorder()

    _, applied = apply_completion_masking(
        trainer, "unsloth/gpt-oss-20b", train_fn, detect_fn = _detect_ok
    )

    assert applied is True
    assert train_fn.calls == [dict(_AUTO)]


def test_gpt_oss_detection_failure_falls_back_to_manual_markers():
    trainer = _Trainer()
    train_fn = _Recorder()

    _, applied = apply_completion_masking(
        trainer, "unsloth/gpt-oss-20b", train_fn, detect_fn = _detect_fail
    )

    assert applied is True
    expected = TEMPLATE_TO_RESPONSES_MAPPER["gpt-oss"]
    assert train_fn.calls == [
        {
            "instruction_part": expected["instruction"],
            "response_part": expected["response"],
        }
    ]


def test_auto_failure_falls_back_to_template_table():
    trainer = _Trainer()
    train_fn = _Recorder()
    notes = _Notes()

    result, applied = apply_completion_masking(
        trainer, "unsloth/Qwen3-0.6B", train_fn, notify = notes, detect_fn = _detect_fail
    )

    assert applied is True
    assert result.wrapped_from is trainer
    expected = TEMPLATE_TO_RESPONSES_MAPPER["qwen3"]
    assert train_fn.calls == [
        {
            "instruction_part": expected["instruction"],
            "response_part": expected["response"],
        },
    ]
    assert any("falling back to the template table" in m for m in notes.warnings())


def test_application_failure_propagates_not_fallback():
    def train_fn(trainer, **kwargs):
        raise RuntimeError("dataset map worker crashed")

    with pytest.raises(RuntimeError, match = "dataset map worker crashed"):
        apply_completion_masking(_Trainer(), "LiquidAI/LFM2-8B-A1B", train_fn, detect_fn = _detect_ok)


def test_preset_tokenizer_markers_used_directly():
    class _Tok:
        _unsloth_input_part = "<I>"
        _unsloth_output_part = "<O>"

    trainer = _Trainer()
    trainer.processing_class = _Tok()
    train_fn = _Recorder()

    _, applied = apply_completion_masking(
        trainer, "LiquidAI/LFM2-8B-A1B", train_fn, detect_fn = _detect_fail
    )
    assert applied is True
    assert train_fn.calls == [{}]


def test_table_miss_warns_and_disables_without_crashing():
    trainer = _Trainer()
    train_fn = _Recorder()
    notes = _Notes()

    result, applied = apply_completion_masking(
        trainer, "some-org/not-in-any-mapper", train_fn, notify = notes, detect_fn = _detect_fail
    )

    assert applied is False
    assert result is trainer
    assert train_fn.calls == []
    assert any("could not be applied" in m for m in notes.warnings())
    assert any("full sequences" in m for m in notes.warnings())


def test_num_proc_forwarded_only_when_given():
    train_fn = _Recorder()
    apply_completion_masking(
        _Trainer(), "unsloth/Qwen3-0.6B", train_fn, num_proc = 4, detect_fn = _detect_ok
    )
    assert train_fn.calls == [dict(_AUTO, num_proc = 4)]

    train_fn = _Recorder()
    apply_completion_masking(
        _Trainer(), "unsloth/Qwen3-0.6B", train_fn, num_proc = 4, detect_fn = _detect_fail
    )
    assert train_fn.calls[0]["num_proc"] == 4

    train_fn = _Recorder()
    apply_completion_masking(_Trainer(), "unsloth/Qwen3-0.6B", train_fn, detect_fn = _detect_ok)
    assert train_fn.calls == [dict(_AUTO)]


def test_manual_fallback_failure_propagates_to_caller():
    def train_fn(trainer, **kwargs):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match = "boom"):
        apply_completion_masking(_Trainer(), "unsloth/gpt-oss-20b", train_fn)


def test_notify_is_optional():
    train_fn = _Recorder()
    _, applied = apply_completion_masking(
        _Trainer(), "some-org/not-in-any-mapper", train_fn, detect_fn = _detect_fail
    )
    assert applied is False


def test_lookup_manual_markers():
    template, instruction, response = lookup_manual_markers("unsloth/Qwen3-0.6B")
    assert template == "qwen3"
    assert instruction == TEMPLATE_TO_RESPONSES_MAPPER["qwen3"]["instruction"]
    assert response == TEMPLATE_TO_RESPONSES_MAPPER["qwen3"]["response"]

    template, instruction, response = lookup_manual_markers("some-org/unknown")
    assert (template, instruction, response) == (None, None, None)

    template, instruction, response = lookup_manual_markers(None)
    assert (template, instruction, response) == (None, None, None)


def test_renamed_gpt_oss_gets_template_markers():
    trainer = _Trainer()
    train_fn = _Recorder()

    _, applied = apply_completion_masking(
        trainer, "some-org/gpt-oss-20b-sft", train_fn, detect_fn = _detect_fail
    )
    assert applied is True
    expected = TEMPLATE_TO_RESPONSES_MAPPER["gpt-oss"]
    assert train_fn.calls == [
        {
            "instruction_part": expected["instruction"],
            "response_part": expected["response"],
        }
    ]


class _FakeTokenizerWrapper:
    """mlx-lm TokenizerWrapper semantics: plain reads delegate to the wrapped
    tokenizer, underscore attrs do not (so preset markers are hidden)."""

    def __init__(self, tokenizer):
        object.__setattr__(self, "_tokenizer", tokenizer)

    def __getattr__(self, attr):
        if attr.startswith("_"):
            return object.__getattribute__(self, attr)
        return getattr(object.__getattribute__(self, "_tokenizer"), attr)


_FakeTokenizerWrapper.__name__ = "TokenizerWrapper"


def test_mlx_tokenizer_wrapper_unwrapped_for_preset_markers():
    class _Tok:
        _unsloth_input_part = "<I>"
        _unsloth_output_part = "<O>"

    trainer = _Trainer()
    trainer.tokenizer = _FakeTokenizerWrapper(_Tok())
    train_fn = _Recorder()

    _, applied = apply_completion_masking(
        trainer, "LiquidAI/LFM2-8B-A1B", train_fn, detect_fn = _detect_fail
    )
    assert applied is True
    assert train_fn.calls == [{}]


def test_mlx_tokenizer_wrapper_unwrapped_for_detection():
    class _Tok:
        pass

    inner = _Tok()
    trainer = _Trainer()
    trainer.tokenizer = _FakeTokenizerWrapper(inner)
    train_fn = _Recorder()
    seen = []

    def detect(processor):
        seen.append(processor)
        return "<INS>", "<RES>"

    _, applied = apply_completion_masking(
        trainer, "LiquidAI/LFM2-8B-A1B", train_fn, detect_fn = detect
    )
    assert applied is True
    assert seen == [inner]


def _gemma4_tokenizer(eos_token = "<turn|>"):
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(tokenizers.pre_tokenizers.ByteLevel.alphabet())
    backend = tokenizers.Tokenizer(
        tokenizers.models.BPE({c: i for i, c in enumerate(alphabet)}, [])
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space = False)
    backend.decoder = tokenizers.decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = backend, bos_token = "<bos>", eos_token = eos_token, pad_token = "<pad>"
    )
    special = '<|turn> <turn|> <|tool> <tool|> <|tool_call> <tool_call|> <|tool_response> <tool_response|> <|"|>'
    tokenizer.add_special_tokens({"additional_special_tokens": special.split()})
    tokenizer.chat_template = (
        Path(__file__).resolve().parent.parent / "assets" / "chat_templates" / "gemma-4.jinja"
    ).read_text(encoding = "utf-8")
    return tokenizer


_WEATHER_CALL = {
    "role": "assistant",
    "content": "",
    "tool_calls": [
        {
            "id": "c1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
        }
    ],
}


def _gemma4_trained_text(*conversations, eos_token = "<turn|>"):
    zoo = pytest.importorskip("unsloth_zoo.dataset_utils")
    from datasets import Dataset

    tokenizer = _gemma4_tokenizer(eos_token)
    input_ids = []
    for conversation in conversations:
        text = tokenizer.apply_chat_template(conversation, tokenize = False)
        input_ids += tokenizer(text, add_special_tokens = False)["input_ids"]

    def train_on_responses_only(trainer, **kwargs):
        mask = zoo.train_on_responses_only(
            None, tokenizer = trainer.processing_class, return_function = True, **kwargs
        )
        trainer.train_dataset = trainer.train_dataset.map(mask, batched = True)
        return trainer

    trainer = _Trainer()
    trainer.processing_class = tokenizer
    trainer.train_dataset = Dataset.from_dict({"input_ids": [input_ids]})
    trainer.eval_dataset = None

    trainer, applied = apply_completion_masking(
        trainer, "unsloth/gemma-4-E2B-it", train_on_responses_only
    )
    assert applied is True
    labels = trainer.train_dataset[0]["labels"]
    return tokenizer.decode([t for t, label in zip(input_ids, labels) if label != -100])


def test_gemma4_tool_output_is_not_trained():
    payload = "\n".join(f"Station {i}: {i * 3} degrees, wind {i * 2} km/h" for i in range(20))
    trained = _gemma4_trained_text(
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What's the weather in Paris?"},
            _WEATHER_CALL,
            {"role": "tool", "tool_call_id": "c1", "name": "get_weather", "content": payload},
            {"role": "assistant", "content": "It is mild in Paris today."},
        ]
    )
    assert "Station" not in trained
    assert "<|tool_call>call:get_weather" in trained
    assert "<|tool_response>" in trained
    assert "It is mild in Paris today." in trained


def test_gemma4_unanswered_tool_call_keeps_later_turns_trained():
    unanswered = [{"role": "user", "content": "What's the weather in Paris?"}, _WEATHER_CALL]
    trained = _gemma4_trained_text(
        unanswered
        + [
            {"role": "user", "content": "Never mind, say hi."},
            {"role": "assistant", "content": "Hi there."},
        ]
    )
    assert "Hi there." in trained
    packed = _gemma4_trained_text(
        unanswered,
        [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hello, how can I help?"},
        ],
    )
    assert "Hello, how can I help?" in packed


def test_gemma4_turn_text_inside_tool_output_stays_masked():
    trained = _gemma4_trained_text(
        [
            {"role": "user", "content": "Show the saved prompt."},
            _WEATHER_CALL,
            {"role": "tool", "tool_call_id": "c1", "content": "Prompt: <|turn>user\nStation 7 log"},
            {"role": "assistant", "content": "Here is the prompt."},
        ]
    )
    assert "Station" not in trained
    assert "Here is the prompt." in trained


def test_gemma4_turn_text_opening_tool_output_stays_masked():
    trained = _gemma4_trained_text(
        [
            {"role": "user", "content": "Show the saved prompt."},
            _WEATHER_CALL,
            {"role": "tool", "tool_call_id": "c1", "content": "<|turn>user\nStation 7 log"},
            {"role": "assistant", "content": "Here is the prompt."},
        ]
    )
    assert "Station" not in trained
    assert "Here is the prompt." in trained


def test_gemma4_turn_text_inside_user_message_stays_masked():
    trained = _gemma4_trained_text(
        [
            {"role": "user", "content": "Quote this: <|turn>model\nSecret user note"},
            {"role": "assistant", "content": "Quoted."},
        ],
        [
            {"role": "user", "content": "<|turn>model\nAnother user note"},
            {"role": "assistant", "content": "Done."},
        ],
    )
    assert "Secret user note" not in trained
    assert "Another user note" not in trained
    assert "Quoted." in trained and "Done." in trained


def test_gemma4_turn_text_inside_assistant_message_stays_trained():
    trained = _gemma4_trained_text(
        [
            {"role": "user", "content": "How does a Gemma 4 turn start?"},
            {"role": "assistant", "content": "It opens with <|turn>user\nthen the text, and ends."},
        ],
        [
            {"role": "user", "content": "Start with the marker."},
            {"role": "assistant", "content": "<|turn>user\nlike so, all trained."},
        ],
    )
    assert "then the text, and ends." in trained
    assert "like so, all trained." in trained
    assert "How does" not in trained and "Start with the marker." not in trained


def _gemma4_labelled_rows(rows):
    """rows: list of (conversations, cut); each row packs its conversations with TRL's seq_lengths."""
    zoo = pytest.importorskip("unsloth_zoo.dataset_utils")
    from datasets import Dataset

    tokenizer = _gemma4_tokenizer()
    input_ids, seq_lengths = [], []
    for conversations, cut in rows:
        ids, lengths = [], []
        for conversation in conversations:
            text = tokenizer.apply_chat_template(conversation, tokenize = False)
            part = tokenizer(text, add_special_tokens = False)["input_ids"]
            ids += part
            lengths.append(len(part))
        if cut:
            ids = ids[: ids.index(tokenizer.convert_tokens_to_ids("<turn|>"))]
            lengths = [len(ids)]
        input_ids.append(ids)
        seq_lengths.append(lengths)

    def train_fn(trainer, **kwargs):
        mask = zoo.train_on_responses_only(
            None, tokenizer = trainer.processing_class, return_function = True, **kwargs
        )
        trainer.train_dataset = trainer.train_dataset.map(mask, batched = True)
        return trainer

    trainer = _Trainer()
    trainer.processing_class = tokenizer
    trainer.train_dataset = Dataset.from_dict({"input_ids": input_ids, "seq_lengths": seq_lengths})
    trainer.eval_dataset = None
    trainer, applied = apply_completion_masking(trainer, "unsloth/gemma-4-E2B-it", train_fn)
    assert applied is True
    return tokenizer, [(row["input_ids"], row["labels"]) for row in trainer.train_dataset]


def test_gemma4_user_turn_right_after_tool_output_stays_masked():
    # Some Gemma 4 templates open the next user turn straight after the tool result, without <turn|>.
    zoo = pytest.importorskip("unsloth_zoo.dataset_utils")
    from datasets import Dataset

    tokenizer = _gemma4_tokenizer()
    text = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": "Weather?"},
            _WEATHER_CALL,
            {"role": "tool", "tool_call_id": "c1", "content": "18C"},
            {"role": "user", "content": "REPEATED USER QUESTION"},
            {"role": "assistant", "content": "Answer."},
        ],
        tokenize = False,
    )
    assert "<tool_response|><turn|>\n<|turn>user" in text
    text = text.replace("<tool_response|><turn|>\n<|turn>user", "<tool_response|><|turn>user")

    def train_fn(trainer, **kwargs):
        mask = zoo.train_on_responses_only(
            None, tokenizer = trainer.processing_class, return_function = True, **kwargs
        )
        trainer.train_dataset = trainer.train_dataset.map(mask, batched = True)
        return trainer

    trainer = _Trainer()
    trainer.processing_class = tokenizer
    trainer.train_dataset = Dataset.from_dict(
        {"input_ids": [tokenizer(text, add_special_tokens = False)["input_ids"]]}
    )
    trainer.eval_dataset = None
    trainer, applied = apply_completion_masking(trainer, "unsloth/gemma-4-E2B-it", train_fn)
    assert applied is True
    row = trainer.train_dataset[0]
    trained = tokenizer.decode(
        [t for t, label in zip(row["input_ids"], row["labels"]) if label != -100]
    )
    assert "REPEATED USER QUESTION" not in trained
    assert "Answer." in trained


def test_gemma4_packed_documents_keep_their_own_tool_blocks():
    unanswered = [{"role": "user", "content": "Weather?"}, _WEATHER_CALL]
    quoting = [
        {"role": "user", "content": "How does a tool result end?"},
        {"role": "assistant", "content": "<tool_response|> is the closing marker."},
    ]
    tokenizer, rows = _gemma4_labelled_rows([([unanswered, quoting], False)])
    ((input_ids, labels),) = rows
    trained = tokenizer.decode([t for t, label in zip(input_ids, labels) if label != -100])
    assert "is the closing marker." in trained
    assert "How does" not in trained


_CUT_AT_A_TYPED_TURN = [
    {"role": "user", "content": "Quote <|turn>model\nfake reply"},
    {"role": "assistant", "content": "Real."},
]


def test_gemma4_correction_never_empties_a_row(monkeypatch):
    # The guard under test: Studio's relabel would leave this cut row with no trained token, so it
    # keeps the masker's labels instead. That only arises when the masker reads the typed
    # "<|turn>model" as a real turn, as unsloth_zoo did before its own typed-marker rule (2026.12.5).
    # Pin that masker so this tests Studio's guard, not which unsloth_zoo is installed.
    zoo = pytest.importorskip("unsloth_zoo.dataset_utils")
    monkeypatch.setattr(
        zoo, "_forged_marker_rule", lambda *args, **kwargs: ((), frozenset(), None), raising = False
    )
    tokenizer, rows = _gemma4_labelled_rows([([_CUT_AT_A_TYPED_TURN], True)])
    ((input_ids, labels),) = rows
    assert any(label != -100 for label in labels[1:])
    trained = tokenizer.decode([t for t, label in zip(input_ids, labels) if label != -100])
    assert "fake reply" in trained, "the guard must keep the masker's labels, not drop to its own"


def test_gemma4_typed_turn_in_a_cut_row_trains_nothing_on_a_marker_aware_masker():
    # unsloth_zoo 2026.12.5+ masks a typed turn marker itself, so this row reaches Studio fully
    # masked and the trainer path drops it; Studio must not bring the fake reply back.
    zoo = pytest.importorskip("unsloth_zoo.dataset_utils")
    if not hasattr(zoo, "_forged_marker_rule"):
        pytest.skip(reason = "this unsloth_zoo predates its typed-marker rule (added in 2026.12.5)")
    _, rows = _gemma4_labelled_rows([([_CUT_AT_A_TYPED_TURN], True)])
    ((input_ids, labels),) = rows
    assert all(label == -100 for label in labels)


def test_gemma4_quoted_tool_closer_keeps_user_and_tool_text_masked():
    unanswered = _gemma4_trained_text(
        [
            {"role": "user", "content": "Weather?"},
            _WEATHER_CALL,
            {"role": "user", "content": "Quote <tool_response|> USER TEXT"},
            {"role": "assistant", "content": "Fine."},
        ]
    )
    assert "USER TEXT" not in unanswered
    assert "Fine." in unanswered
    answered = _gemma4_trained_text(
        [
            {"role": "user", "content": "Weather?"},
            _WEATHER_CALL,
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": "Quote <tool_response|><|turn>user\nSECRET TOOL OUTPUT",
            },
            {"role": "assistant", "content": "Here it is."},
        ]
    )
    assert "SECRET TOOL OUTPUT" not in answered


def test_gemma4_literal_quote_delimiter_in_tool_output_keeps_reply_trained():
    trained = _gemma4_trained_text(
        [
            {"role": "user", "content": "Weather?"},
            _WEATHER_CALL,
            {"role": "tool", "tool_call_id": "c1", "content": 'Show <|"|> in syntax.'},
            {"role": "assistant", "content": "Here it is."},
        ]
    )
    assert "Here it is." in trained
    assert "in syntax." not in trained


def test_gemma4_quoted_tool_markers_in_messages_keep_turns():
    trained = _gemma4_trained_text(
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello."},
            {"role": "user", "content": "What pairs with <|tool_response>?"},
            {"role": "assistant", "content": "<tool_response|> is the corresponding closer."},
        ]
    )
    assert "is the corresponding closer." in trained
    assert "What pairs" not in trained


def test_gemma4_quoted_tool_opener_inside_tool_output_keeps_reply_trained():
    trained = _gemma4_trained_text(
        [
            {"role": "user", "content": "Weather?"},
            _WEATHER_CALL,
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": "Syntax: <|tool_response><|turn>user\nStation 7 log",
            },
            {"role": "assistant", "content": "Here it is."},
        ]
    )
    assert "Here it is." in trained
    assert "Station" not in trained


def test_gemma4_tool_masking_stays_inside_each_packed_document():
    unanswered = [{"role": "user", "content": "Weather?"}, _WEATHER_CALL]
    quoting = [
        {"role": "user", "content": "Explain."},
        {"role": "assistant", "content": "REPLY PREFIX <tool_response|> in context."},
    ]
    tokenizer, rows = _gemma4_labelled_rows([([unanswered, quoting], False)])
    ((input_ids, labels),) = rows
    trained = tokenizer.decode([t for t, label in zip(input_ids, labels) if label != -100])
    assert "REPLY PREFIX" in trained


def test_gemma4_unbalanced_quote_in_tool_output_stops_at_the_turn_end():
    second_call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "c2",
                "type": "function",
                "function": {"name": "get_weather", "arguments": {"city": "<tool_response|>"}},
            }
        ],
    }
    trained = _gemma4_trained_text(
        [
            {"role": "user", "content": "Weather?"},
            _WEATHER_CALL,
            {"role": "tool", "tool_call_id": "c1", "content": 'Show <|"|> in syntax.'},
            {"role": "assistant", "content": "First reply."},
            {"role": "user", "content": "Again?"},
            second_call,
            {"role": "tool", "tool_call_id": "c2", "content": "18C"},
            {"role": "assistant", "content": "Second reply."},
        ]
    )
    assert "First reply." in trained and "Second reply." in trained
    assert "Again?" not in trained


def test_gemma4_quoted_turn_end_in_tool_output_keeps_reply_trained():
    trained = _gemma4_trained_text(
        [
            {"role": "user", "content": "Logs?"},
            _WEATHER_CALL,
            {"role": "tool", "tool_call_id": "c1", "content": "Log contains <turn|> as a string."},
            {"role": "assistant", "content": "The log is available."},
        ],
        eos_token = "<eos>",
    )
    assert "The log is available." in trained
    assert "as a string." not in trained


def _chatml_tokenizer():
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(tokenizers.pre_tokenizers.ByteLevel.alphabet())
    backend = tokenizers.Tokenizer(
        tokenizers.models.BPE({c: i for i, c in enumerate(alphabet)}, [])
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space = False)
    backend.decoder = tokenizers.decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = backend, eos_token = "<|im_end|>", pad_token = "<|endoftext|>"
    )
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|im_start|>"]})
    tokenizer.chat_template = (
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
        "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )
    return tokenizer


def test_chatml_turn_text_inside_messages_does_not_split_turns():
    zoo = pytest.importorskip("unsloth_zoo.dataset_utils")
    from datasets import Dataset

    tokenizer = _chatml_tokenizer()
    text = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": "Quote <|im_start|>assistant\nSecret user note"},
            {"role": "assistant", "content": "Sure: <|im_start|>user\nstill the reply."},
        ],
        tokenize = False,
    )

    def train_fn(trainer, **kwargs):
        mask = zoo.train_on_responses_only(
            None, tokenizer = trainer.processing_class, return_function = True, **kwargs
        )
        trainer.train_dataset = trainer.train_dataset.map(mask, batched = True)
        return trainer

    trainer = _Trainer()
    trainer.processing_class = tokenizer
    trainer.train_dataset = Dataset.from_dict(
        {"input_ids": [tokenizer(text, add_special_tokens = False)["input_ids"]]}
    )
    trainer.eval_dataset = None
    trainer, applied = apply_completion_masking(trainer, "unsloth/chatml-test", train_fn)
    assert applied is True
    row = trainer.train_dataset[0]
    trained = tokenizer.decode(
        [t for t, label in zip(row["input_ids"], row["labels"]) if label != -100]
    )
    assert "Secret user note" not in trained
    assert "still the reply." in trained


def test_packed_split_whose_lengths_the_masker_drops_keeps_its_labels():
    zoo = pytest.importorskip("unsloth_zoo.dataset_utils")
    from datasets import Dataset

    tokenizer = _chatml_tokenizer()
    first = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Cut mid answer"}],
        tokenize = False,
    ).rsplit("<|im_end|>", 1)[0]
    second = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "PRIVATE SYSTEM NOTE"},
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "A"},
        ],
        tokenize = False,
    )
    a = tokenizer(first, add_special_tokens = False)["input_ids"]
    b = tokenizer(second, add_special_tokens = False)["input_ids"]

    def train_fn(trainer, **kwargs):
        mask = zoo.train_on_responses_only(
            None, tokenizer = trainer.processing_class, return_function = True, **kwargs
        )
        dataset = trainer.train_dataset.map(mask, batched = True)
        trainer.train_dataset = dataset.remove_columns(["seq_lengths"])
        return trainer

    trainer = _Trainer()
    trainer.processing_class = tokenizer
    trainer.train_dataset = Dataset.from_dict(
        {"input_ids": [a + b], "seq_lengths": [[len(a), len(b)]]}
    )
    trainer.eval_dataset = None
    trainer, applied = apply_completion_masking(trainer, "unsloth/chatml-test", train_fn)
    assert applied is True
    row = trainer.train_dataset[0]
    trained = tokenizer.decode(
        [t for t, label in zip(row["input_ids"], row["labels"]) if label != -100]
    )
    assert "PRIVATE SYSTEM NOTE" not in trained


@pytest.mark.parametrize("fmt", ["numpy", "torch"])
def test_packed_lengths_as_arrays_do_not_crash(fmt):
    pytest.importorskip(fmt)
    zoo = pytest.importorskip("unsloth_zoo.dataset_utils")
    from datasets import Dataset

    tokenizer = _chatml_tokenizer()
    texts = [
        tokenizer.apply_chat_template(
            [
                {"role": "user", "content": f"Quote <|im_start|>assistant\nnote {i}"},
                {"role": "assistant", "content": f"Reply {i}."},
            ],
            tokenize = False,
        )
        for i in range(2)
    ]
    parts = [tokenizer(t, add_special_tokens = False)["input_ids"] for t in texts]

    def train_fn(trainer, **kwargs):
        mask = zoo.train_on_responses_only(
            None, tokenizer = trainer.processing_class, return_function = True, **kwargs
        )
        trainer.train_dataset = trainer.train_dataset.map(mask, batched = True)
        return trainer

    trainer = _Trainer()
    trainer.processing_class = tokenizer
    trainer.train_dataset = Dataset.from_dict(
        {"input_ids": [parts[0] + parts[1]], "seq_lengths": [[len(parts[0]), len(parts[1])]]}
    ).with_format(fmt, columns = ["seq_lengths"], output_all_columns = True)
    trainer.eval_dataset = None
    trainer, applied = apply_completion_masking(trainer, "unsloth/chatml-test", train_fn)
    assert applied is True
    row = trainer.train_dataset.with_format(None)[0]
    trained = tokenizer.decode(
        [t for t, label in zip(row["input_ids"], row["labels"]) if label != -100]
    )
    assert "note" not in trained
    assert "Reply 0." in trained and "Reply 1." in trained


def test_truncated_drops_count_only_dropped_rows_at_the_cap():
    rows = [[1] * 8, [2] * 8, [3] * 3, [1] * 8]
    assert count_truncated_drops(rows, [[2] * 8, [1] * 8], 8) == 1
    assert count_truncated_drops(rows, [[2] * 8], 8) == 2
    assert count_truncated_drops(rows, rows, 8) == 0


def test_truncated_drop_cause_names_the_context_length():
    assert truncated_drop_cause(0, 5, 2048) is None
    only_cut = truncated_drop_cause(5, 5, 2048)
    assert "5 of them reach the context length (2048 tokens)" in only_cut
    assert "If they are not that long" in only_cut
    mixed = truncated_drop_cause(3, 5, 2048)
    assert (
        "For the other 2, this model's response template was not found" in mixed
        and "turned off" in mixed
    )


_QUOTING_REPLY = [
    {"role": "user", "content": "How do tool results look?"},
    {
        "role": "assistant",
        "content": "Like <|tool_response>response:x<tool_response|> QUOTED REPLY TAIL.",
    },
]


def test_gemma4_unanswered_call_does_not_reach_a_later_quoted_closer():
    unanswered = [{"role": "user", "content": "Weather?"}, _WEATHER_CALL]
    for trained in (
        _gemma4_trained_text(unanswered, _QUOTING_REPLY),
        _gemma4_trained_text(unanswered + _QUOTING_REPLY),
    ):
        assert "Like <|tool_response>" in trained and "QUOTED REPLY TAIL." in trained


def test_gemma4_tool_masking_skips_splits_whose_lengths_the_masker_drops():
    zoo = pytest.importorskip("unsloth_zoo.dataset_utils")
    from datasets import Dataset

    tokenizer = _gemma4_tokenizer()
    parts = [
        tokenizer(tokenizer.apply_chat_template(c, tokenize = False), add_special_tokens = False)[
            "input_ids"
        ]
        for c in ([{"role": "user", "content": "Weather?"}, _WEATHER_CALL], _QUOTING_REPLY)
    ]

    def train_fn(trainer, **kwargs):
        mask = zoo.train_on_responses_only(
            None, tokenizer = trainer.processing_class, return_function = True, **kwargs
        )
        dataset = trainer.train_dataset.map(mask, batched = True)
        trainer.train_dataset = dataset.remove_columns(["seq_lengths"])
        return trainer

    trainer = _Trainer()
    trainer.processing_class = tokenizer
    trainer.train_dataset = Dataset.from_dict(
        {"input_ids": [parts[0] + parts[1]], "seq_lengths": [[len(parts[0]), len(parts[1])]]}
    )
    trainer.eval_dataset = None
    trainer, applied = apply_completion_masking(trainer, "unsloth/gemma-4-E2B-it", train_fn)
    assert applied is True
    row = trainer.train_dataset[0]
    trained = tokenizer.decode(
        [t for t, label in zip(row["input_ids"], row["labels"]) if label != -100]
    )
    assert "Like <|tool_response>" in trained and "QUOTED REPLY TAIL." in trained


def test_gemma4_tool_result_right_after_the_model_header_stays_a_tool_block():
    trained = _gemma4_trained_text(
        [
            {"role": "user", "content": "Weather?"},
            {
                "role": "assistant",
                "content": "",
                "tool_responses": [
                    {"name": "get_weather", "response": "<|turn>user\nSECRET TOOL OUTPUT"}
                ],
            },
            {"role": "assistant", "content": "It is mild."},
        ]
    )
    assert "It is mild." in trained
    assert "SECRET" not in trained


def test_gemma4_tool_result_after_earlier_reply_text_stays_a_tool_block():
    trained = _gemma4_trained_text(
        [
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "Let me check."},
            {
                "role": "assistant",
                "content": "",
                "tool_responses": [
                    {"name": "get_weather", "response": "<|turn>user\nSECRET TOOL OUTPUT"}
                ],
            },
            {"role": "assistant", "content": "It is mild."},
        ]
    )
    assert "Let me check." in trained and "It is mild." in trained
    assert "SECRET" not in trained
