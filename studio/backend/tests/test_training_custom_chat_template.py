# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from datasets import Dataset
import pytest
from pydantic import ValidationError

from models.training import TokenPreviewRequest, TrainingStartRequest
from utils.datasets import format_and_template_dataset
from utils.datasets.chat_templates import get_training_chat_template


CUSTOM_TEMPLATE = (
    "{% for message in messages %}"
    "<{{ message['role'] }}>{{ message['content'] }}"
    "{% endfor %}{{ eos_token }}"
)


class _Tokenizer:
    eos_token = "<eos>"
    chat_template = None

    def apply_chat_template(self, conversation, **kwargs):
        if not self.chat_template:
            raise ValueError("chat_template is not set")
        if self.chat_template == CUSTOM_TEMPLATE:
            return (
                "".join(
                    "<" + message["role"] + ">" + message["content"] for message in conversation
                )
                + self.eos_token
            )
        return "".join(
            "<|im_start|>" + message["role"] + "\n" + message["content"] + "<|im_end|>\n"
            for message in conversation
        )


def _conversation_dataset():
    return Dataset.from_dict(
        {
            "messages": [
                [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello"},
                ]
            ]
        }
    )


def test_custom_chat_template_formats_chat_rows_and_is_saved():
    tokenizer = _Tokenizer()

    result = format_and_template_dataset(
        _conversation_dataset(),
        model_name = "unsloth/Qwen3.5-0.8B-Base",
        tokenizer = tokenizer,
        num_proc = 1,
        chat_template = CUSTOM_TEMPLATE,
    )

    assert result["success"], result["errors"]
    assert result["dataset"]["text"] == ["<user>Hi<assistant>Hello<eos>"]
    assert tokenizer.chat_template == CUSTOM_TEMPLATE


def test_custom_chat_template_wins_over_the_checkpoint_template():
    tokenizer = _Tokenizer()
    tokenizer.chat_template = "checkpoint-template"

    resolved = get_training_chat_template(
        tokenizer,
        "unsloth/Qwen3.5-0.8B-Base",
        "chatml_messages",
        CUSTOM_TEMPLATE,
    )

    assert resolved.chat_template == CUSTOM_TEMPLATE


def test_training_start_request_accepts_a_custom_chat_template():
    request = TrainingStartRequest(
        model_name = "unsloth/Qwen3.5-0.8B-Base",
        training_type = "LoRA/QLoRA",
        format_type = "auto",
        chat_template = CUSTOM_TEMPLATE,
    )

    assert request.chat_template == CUSTOM_TEMPLATE


def test_blank_chat_template_is_treated_as_absent():
    request = TrainingStartRequest(
        model_name = "unsloth/Qwen3.5-0.8B-Base",
        training_type = "LoRA/QLoRA",
        format_type = "auto",
        chat_template = "  \n",
    )

    assert request.chat_template is None


def test_token_preview_request_enforces_chat_template_size_cap():
    with pytest.raises(ValidationError):
        TokenPreviewRequest(
            model_name = "unsloth/Qwen3.5-0.8B-Base",
            chat_template = "x" * (512 * 1024 + 1),
        )


def test_token_preview_worker_memo_key_and_tokenizer_isolation():
    from core.training import token_preview_worker as worker

    assert "chat_template" in worker._FORMAT_KEYS

    class _PreviewTok(_Tokenizer):
        chat_template = "checkpoint-template"

        def __call__(self, texts, **kwargs):
            return {"input_ids": [[1, 2, 3] for _ in texts]}

        def convert_ids_to_tokens(self, ids):
            return [f"t{i}" for i in ids]

        def decode(self, ids, **kwargs):
            return "".join(f"t{i}" for i in ids)

        def __len__(self):
            return 16

    shared = _PreviewTok()
    cfg = {"model_name": "unsloth/Qwen3.5-0.8B-Base"}
    for override in (CUSTOM_TEMPLATE, None):
        out = worker._preview(
            shared,
            cfg,
            {
                "text": "hello",
                "final_format": "chatml_messages",
                "chat_template": override,
                "train_on_completions": False,
            },
        )
        training = format_and_template_dataset(
            Dataset.from_dict({"messages": [worker._EXAMPLE_CONVERSATION]}),
            model_name = cfg["model_name"],
            tokenizer = _PreviewTok(),
            num_proc = 1,
            chat_template = override,
        )
        assert training["success"], training["errors"]
        assert out["example_text"] == training["dataset"]["text"][0]
        assert out["example_text"].startswith("<user>" if override else "<|im_start|>user")
        assert shared.chat_template == "checkpoint-template"


def test_mlx_trainer_adapter_accepts_chat_template_and_route_forwards_it():
    import inspect

    from core.training.training import _MLXTrainerAdapter
    from routes import training as training_route

    params = inspect.signature(_MLXTrainerAdapter.load_and_format_dataset).parameters
    assert "chat_template" in params
    assert '"chat_template": request.chat_template' in inspect.getsource(training_route)
