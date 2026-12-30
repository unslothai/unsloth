# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Granite Speech and Voxtral take no audio parts in their chat template: Studio writes their prompts itself."""

from __future__ import annotations

import base64
import importlib.util
import json
import types

import pytest

torch = pytest.importorskip("torch")
jinja2 = pytest.importorskip("jinja2")

from test_audio_vlm_completion_masking import _collate as _collate_block
from utils.datasets import audio_chat
from utils.datasets.audio_rows import audio_transcription_messages

PAD, EOS, AUDIO = 0, 1, 2
# The turns of the published templates of Granite Speech 4.1 and 3.3.
GRANITE_4 = (
    "{% for m in messages %}{% if m['role'] == 'user' %}USER: {{ m['content'] }}\n ASSISTANT:"
    "{% elif m['role'] == 'assistant' %}{{ m['content'] }}{% endif %}{% endfor %}"
)
GRANITE_3 = (
    "{% for m in messages %}{{ '<|start_of_role|>' + m['role'] + '<|end_of_role|>' + m['content'] + '<|eos|>\n' }}"
    "{% if loop.last and add_generation_prompt %}{{ '<|start_of_role|>assistant<|end_of_role|>' }}{% endif %}{% endfor %}"
)
PARTS = (
    "{% for m in messages %}<{{ m['role'] }}>{% for p in m['content'] %}"
    "{% if p['type'] == 'audio' %}<|audio|>{% else %}{{ p['text'] }}{% endif %}{% endfor %}{% endfor %}"
)
MUTE = "{% for m in messages %}{{ m['role'] }}{% endfor %}"


class _Tokenizer:
    """One id per character; the special words have one id each."""

    pad_token_id, eos_token_id, unk_token_id, eos_token = PAD, EOS, 3, "<|eos|>"
    specials = {"<|eos|>": EOS, "<|audio|>": AUDIO}

    def convert_tokens_to_ids(self, token):
        return self.specials.get(token, 3)

    def encode(
        self,
        text,
        add_special_tokens = True,
    ):
        assert not add_special_tokens
        ids = []
        while text:
            word = next((w for w in self.specials if text.startswith(w)), text[0])
            ids.append(self.specials.get(word, ord(word[0])))
            text = text[len(word) :]
        return ids

    def decode(self, ids):
        names = {EOS: "<|eos|>", AUDIO: "<|audio|>", PAD: ""}
        return "".join(names.get(int(i), chr(int(i))) for i in ids)


def _left_padded(rows):
    width = max(map(len, rows))
    ids = torch.tensor([[PAD] * (width - len(row)) + row for row in rows])
    mask = torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in rows])
    return {"input_ids": ids, "attention_mask": mask}


class _Granite:
    audio_token = "<|audio|>"

    def __init__(self, template):
        self.tokenizer = _Tokenizer()
        self.template = jinja2.Environment().from_string(template)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return self.template.render(messages = messages, add_generation_prompt = add_generation_prompt)

    def __call__(self, text, audio, return_tensors, padding):
        clips = iter(audio)
        rows = [
            "".join(
                "<|audio|>" * len(next(clips)) if piece == "<|audio|>" else piece
                for piece in _split(line)
            )
            for line in text
        ]
        encode = self.tokenizer.encode
        batch = _left_padded([encode(row, add_special_tokens = False) for row in rows])
        return {**batch, "input_features": torch.zeros(len(audio), 4)}


def _split(line):
    before, *rest = line.split("<|audio|>")
    return [before, *(piece for part in rest for piece in ("<|audio|>", part))]


class VoxtralProcessor:
    audio_token, audio_token_id = "<|audio|>", AUDIO

    def __init__(self):
        self.tokenizer = _Tokenizer()
        self.clips = []

    def apply_chat_template(
        self,
        conversations,
        chat_template = None,
    ):
        assert chat_template is not None
        rows = []
        for turns in conversations:
            assert [turn["role"] for turn in turns][-1] == "user"
            assert "system" not in [turn["role"] for turn in turns]
            row = ""
            for turn in turns:
                for part in turn["content"]:
                    if part["type"] == "audio":
                        self.clips.append(base64.b64decode(part["base64"]))
                        row += "<|audio|>" * 5
                    else:
                        row += part["text"]
            rows.append(self.tokenizer.encode(f"[INST]{row}[/INST]", add_special_tokens = False))
        return {**_left_padded(rows), "input_features": torch.zeros(len(rows), 4)}


def _batch(
    processor,
    samples = (3, 7),
    **training_args,
):
    clips, answers = [[0.0] * n for n in samples], ["one", "a longer answer"]
    # Studio's own collator, cut out of the trainer.
    return _collate_block(
        processor,
        examples = [
            {"messages": audio_transcription_messages(clip, answer), "speech": {"array": clip}}
            for clip, answer in zip(clips, answers)
        ],
        **training_args,
    )


@pytest.mark.parametrize(
    "template, prompt",
    [
        (GRANITE_4, "USER: Please transcribe this audio.\n ASSISTANT:"),
        (
            GRANITE_3,
            "<|start_of_role|>system<|end_of_role|>You are an assistant that transcribes speech accurately."
            "<|eos|>\n<|start_of_role|>user<|end_of_role|>Please transcribe this audio.<|eos|>\n"
            "<|start_of_role|>assistant<|end_of_role|>",
        ),
    ],
)
@pytest.mark.parametrize("completions_only", [True, False])
def test_granite_speech_trains_with_audio_tokens_and_an_end_token(
    template, prompt, completions_only
):
    processor = _Granite(template)
    batch = _batch(processor, train_on_completions = completions_only)
    assert (batch["input_ids"] == AUDIO).sum(1).tolist() == [3, 7]
    assert batch["input_features"].shape[0] == 2
    for ids, labels, answer in zip(batch["input_ids"], batch["labels"], ("one", "a longer answer")):
        text = processor.tokenizer.decode(ids)
        assert text.replace("<|audio|>", "") == prompt + answer + "<|eos|>"
        trained = processor.tokenizer.decode(labels[labels != -100])
        assert trained == (answer + "<|eos|>" if completions_only else prompt + answer + "<|eos|>")


def test_voxtral_trains_on_its_own_prompt_and_an_end_token():
    pytest.importorskip("soundfile")
    processor = VoxtralProcessor()
    batch = _batch(processor, train_on_completions = True)
    assert all(clip.startswith(b"RIFF") for clip in processor.clips) and len(processor.clips) == 2
    assert (batch["input_ids"] == AUDIO).sum(1).tolist() == [5, 5]
    texts = [processor.tokenizer.decode(ids).replace("<|audio|>", "") for ids in batch["input_ids"]]
    assert texts[0] == "[INST]Please transcribe this audio.[/INST]one<|eos|>"
    trained = [processor.tokenizer.decode(row[row != -100]) for row in batch["labels"]]
    assert trained == ["one<|eos|>", "a longer answer<|eos|>"]


def test_a_template_with_audio_parts_keeps_the_usual_path():
    assert not audio_chat.takes_plain_turns(_Granite(PARTS))
    assert not audio_chat.takes_plain_turns(types.SimpleNamespace())


def test_a_batch_without_audio_tokens_is_refused():
    batch = {"input_ids": torch.tensor([[AUDIO, 9], [8, 9]])}
    second = [0.0] * 16000
    with pytest.raises(ValueError, match = "text alone"):
        audio_chat.require_audio_tokens(batch, {AUDIO}, [second, second])
    # An almost empty clip has no token, and a processor may not name one.
    audio_chat.require_audio_tokens(batch, {AUDIO}, [second, [0.0] * 100])
    audio_chat.require_audio_tokens(batch, set(), [second, second])


def test_the_collator_refuses_a_template_that_drops_the_audio():
    processor = _Granite(MUTE)
    with pytest.raises(ValueError, match = "text alone"):
        _batch(processor, samples = (1600, 1600))


def test_voxtral_is_an_audio_model_without_tokenizer_config(tmp_path):
    from utils.models.model_config import detect_audio_type_checked, is_voxtral_model

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "voxtral", "audio_config": {}}))
    (tmp_path / "tekken.json").write_text("{}")
    assert detect_audio_type_checked(str(tmp_path)) == ("audio_vlm", True)
    assert is_voxtral_model(str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mistral3"}))
    assert not is_voxtral_model(str(tmp_path))


@pytest.mark.parametrize(
    "package, version, words",
    [
        (False, "5.27.1", "mistral-common"),
        (True, "4.57.6", "Transformers 5"),
        (True, "5.27.1", None),
    ],
)
def test_voxtral_names_what_is_missing(monkeypatch, package, version, words):
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(transformers, "__version__", version)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if package else None)
    problem = audio_chat.voxtral_problem()
    assert problem is None if words is None else words in problem
