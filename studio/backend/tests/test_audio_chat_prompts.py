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


def test_a_transient_config_error_leaves_the_audio_type_open(monkeypatch, tmp_path):
    from test_audio_token_detection import _Resp, _cached_snapshot, _detect_against_cache

    repo_dir, _ = _cached_snapshot(tmp_path, "acme/tts-model", {"README.md": ""})
    missing = [_Resp(404)] * 3
    config = {"model_type": "voxtral"}
    for last, expected in (
        (_Resp(503), (None, False)),
        (_Resp(404), (None, True)),
        (_Resp(200, config), ("audio_vlm", True)),
    ):
        answer, reads, _ = _detect_against_cache(monkeypatch, repo_dir, responses = [*missing, last])
        assert answer == expected and len(reads) == 4


def test_a_cached_config_answers_without_the_hub(monkeypatch):
    from utils.models import model_config

    reads = []

    def read(name, token, local_files_only, revision):
        reads.append(local_files_only)
        if cached is None and local_files_only:
            raise FileNotFoundError(name)
        return cached or {"model_type": "voxtral"}

    monkeypatch.setattr(model_config, "_read_raw_config_json", read)
    cached = {"model_type": "gemma3n"}
    assert not model_config.is_voxtral_model("org/model") and reads == [True]
    cached = None
    assert model_config.is_voxtral_model("org/model") and reads == [True, True, False]


@pytest.mark.parametrize(
    "saved",
    [
        {"processor_class": "GraniteSpeechProcessor", "audio_token": "<|audio|>"},
        {"processor_class": "VoxtralProcessor"},
    ],
)
def test_a_checkpoint_saved_by_transformers_5_still_hears(tmp_path, saved):
    from utils.models.model_config import detect_audio_type_checked

    (tmp_path / "config.json").write_text(json.dumps({"encoder_config": {}}))
    (tmp_path / "processor_config.json").write_text(json.dumps(saved))
    assert detect_audio_type_checked(str(tmp_path)) == ("audio_vlm", True)


def test_several_clips_in_one_granite_prompt_become_one():
    turns = [{"role": "user", "content": [{"type": "audio"}] * 2 + [{"type": "text", "text": "x"}]}]
    processor = _Granite(GRANITE_4)
    batch = audio_chat.audio_prompt_inputs(processor, [turns], [[[0.0] * 3, [0.0] * 4]])
    text = processor.tokenizer.decode(batch["input_ids"][0])
    assert text == "USER: " + "<|audio|>" * 7 + "x\n ASSISTANT:"
    assert batch["input_features"].shape[0] == 1


@pytest.fixture
def chat_backend(monkeypatch):
    inference = pytest.importorskip("core.inference.inference")
    return inference, inference.InferenceBackend()


def test_chat_names_what_voxtral_misses_before_it_loads(monkeypatch, chat_backend):
    inference, backend = chat_backend
    monkeypatch.setattr(inference, "is_voxtral_model", lambda *a: True)
    monkeypatch.setattr(audio_chat, "voxtral_problem", lambda: "install mistral-common")
    monkeypatch.setattr(inference, "get_device_map", lambda *a: pytest.fail("the load went on"))
    config = types.SimpleNamespace(
        identifier = "org/vox", path = "org/vox", audio_type = "audio_vlm", is_lora = False
    )
    with pytest.raises(Exception, match = "install mistral-common"):
        backend.load_model(config)
    assert not backend.models and not backend.loading_models


def test_voxtral_chat_drops_the_tool_turns_of_another_model(monkeypatch, chat_backend):
    pytest.importorskip("soundfile")
    inference, backend = chat_backend
    processor = VoxtralProcessor()
    backend.models = {"vox": {"model": types.SimpleNamespace(device = "cpu"), "processor": processor}}
    backend.active_model_name = "vox"
    seen = []

    def inputs(processor, conversations, clips):
        seen.extend(audio_chat._voxtral_turns(conversations[0], clips[0]))
        raise StopAsyncIteration

    monkeypatch.setattr(audio_chat, "audio_prompt_inputs", inputs)
    messages = [
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function"}]},
        {"role": "tool", "tool_call_id": "1", "content": "sunny"},
        {"role": "assistant", "content": "Sunny."},
        {"role": "user", "content": "And here?"},
    ]
    with pytest.raises(StopAsyncIteration):
        list(
            backend.generate_audio_input_response(
                messages, "", [0.0] * 160, 0, 1, 0, 0, 4, 1.0, tools = []
            )
        )
    assert [turn["role"] for turn in seen] == ["user", "assistant", "user"]
