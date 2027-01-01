# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import importlib  # noqa: E402
import types  # noqa: E402
from unittest.mock import MagicMock  # noqa: E402

import jinja2  # noqa: E402
import pytest  # noqa: E402
from datasets import Dataset, IterableDataset  # noqa: E402


_STUBBED: list[str] = []


def _stub_if_missing(name, attrs):
    if name in sys.modules:
        return
    try:
        importlib.import_module(name)
        return
    except Exception:  # noqa: BLE001 - stub unusable imports
        pass
    _STUBBED.append(name)
    mod = types.ModuleType(name)
    mod.__spec__ = None
    for attr in attrs:
        setattr(mod, attr, MagicMock())
    sys.modules[name] = mod
    parent, _, child = name.rpartition(".")
    if parent and parent in sys.modules:
        setattr(sys.modules[parent], child, mod)


_stub_if_missing("unsloth", ("FastLanguageModel", "FastVisionModel", "is_bfloat16_supported"))
_stub_if_missing("unsloth.chat_templates", ("get_chat_template",))
_stub_if_missing("trl", ("SFTTrainer", "SFTConfig"))

from core.training import trainer as tmod  # noqa: E402
from utils.datasets import format_and_template_dataset  # noqa: E402
from utils.datasets.format_detection import without_columns_read_before_text  # noqa: E402

for _name in reversed(_STUBBED):
    sys.modules.pop(_name, None)


BASE_EOS = "<|end_of_text|>"


class _BaseModelTokenizer:
    eos_token = BASE_EOS
    chat_template = None

    def apply_chat_template(self, conversation, **_kwargs):
        if not self.chat_template:
            raise ValueError(
                "Cannot use chat template functions because tokenizer.chat_template is not set"
            )
        if self.chat_template == "alpaca":
            raise ValueError("alpaca renders instruction rows, not conversations")
        return "".join(f"<|im_start|>{t['role']}\n{t['content']}<|im_end|>\n" for t in conversation)


def _get_chat_template(
    tokenizer,
    chat_template = "chatml",
    **_kwargs,
):
    rebuilt = _BaseModelTokenizer()
    rebuilt.chat_template = chat_template
    if chat_template == "chatml":
        rebuilt.eos_token = "<|im_end|>"
    return rebuilt


@pytest.fixture
def trainer(monkeypatch):
    unsloth = types.ModuleType("unsloth")
    unsloth.chat_templates = types.ModuleType("unsloth.chat_templates")
    unsloth.chat_templates.get_chat_template = _get_chat_template
    monkeypatch.setitem(sys.modules, "unsloth", unsloth)
    monkeypatch.setitem(sys.modules, "unsloth.chat_templates", unsloth.chat_templates)

    monkeypatch.setattr(tmod, "should_use_mlx_training_backend", lambda *a, **k: False)
    t = tmod.UnslothTrainer()
    t.model_name = "unsloth/Llama-3.2-1B"
    t.tokenizer = _BaseModelTokenizer()
    return t


def _train_with(
    trainer,
    dataset,
    tmp_path,
    monkeypatch,
    own_template = None,
    captured = None,
    format_type = "auto",
    with_eval = False,
    train_on_completions = False,
    is_cpt = False,
):
    captured = {} if captured is None else captured
    monkeypatch.setattr(tmod, "SFTConfig", lambda **kwargs: kwargs, raising = False)
    monkeypatch.setattr(tmod, "SFTTrainer", lambda **kwargs: captured.update(kwargs), raising = False)
    monkeypatch.setattr(tmod, "resolve_output_dir", lambda p: tmp_path, raising = True)

    trainer.tokenizer.chat_template = own_template
    dataset_info = format_and_template_dataset(
        dataset,
        model_name = trainer.model_name,
        tokenizer = trainer.tokenizer,
        format_type = format_type,
        num_proc = 1,
    )
    assert dataset_info["success"], dataset_info["errors"]

    # load_model swaps in the checkpoint's own tokenizer after the dataset is formatted.
    trainer.model = object()
    trainer.tokenizer = _BaseModelTokenizer()
    trainer.tokenizer.chat_template = own_template

    with contextlib.suppress(AttributeError, TypeError, ValueError, KeyError):
        trainer._train_worker(
            dataset_info,
            batch_size = 1,
            gradient_accumulation_steps = 1,
            max_steps = 1,
            output_dir = str(tmp_path),
            eval_dataset = dataset_info["dataset"] if with_eval else None,
            train_on_completions = train_on_completions,
            is_cpt = is_cpt,
        )
    assert captured, "SFTTrainer was never built, so this asserts nothing"
    assert captured["tokenizer"] is trainer.tokenizer
    return dataset_info


CONVERSATION = Dataset.from_dict(
    {"messages": [[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]]}
)


def test_base_model_trains_and_saves_with_the_chatml_template_its_rows_used(
    trainer, tmp_path, monkeypatch
):
    dataset_info = _train_with(trainer, CONVERSATION, tmp_path, monkeypatch)

    assert dataset_info["dataset"]["text"][0].startswith("<|im_start|>user\nHi<|im_end|>")
    assert trainer.tokenizer.chat_template == "chatml"
    assert trainer.tokenizer.eos_token == "<|im_end|>"


def test_base_model_trains_and_saves_with_the_alpaca_template_its_rows_used(
    trainer, tmp_path, monkeypatch
):
    rows = Dataset.from_dict({"instruction": ["Say hi"], "input": [""], "output": ["Hello!"]})

    dataset_info = _train_with(trainer, rows, tmp_path, monkeypatch)

    row = dataset_info["dataset"]["text"][0]
    assert row.endswith(f"Hello!{BASE_EOS}")
    template = jinja2.Environment().from_string(trainer.tokenizer.chat_template)
    render = lambda messages, **kw: template.render(
        messages = messages, bos_token = "", eos_token = BASE_EOS, **kw
    )
    user = {"role": "user", "content": "Say hi"}
    assert render([user, {"role": "assistant", "content": "Hello!"}]) == row
    prompt = render([user], add_generation_prompt = True)
    assert row.startswith(prompt) and row[len(prompt) :] == f"Hello!{BASE_EOS}"
    assert trainer.tokenizer.eos_token == BASE_EOS


def test_a_model_with_its_own_template_keeps_it(trainer, tmp_path, monkeypatch):
    _train_with(trainer, CONVERSATION, tmp_path, monkeypatch, own_template = "own-template")

    assert trainer.tokenizer.chat_template == "own-template"
    assert trainer.tokenizer.eos_token == BASE_EOS


@pytest.mark.parametrize("masks", [False, True])
@pytest.mark.parametrize(
    "rows, format_type, dropped",
    [
        (
            {"prompt": ["Hi"], "prompt_id": ["a1"], "messages": CONVERSATION["messages"]},
            "auto",
            ["prompt"],
        ),
        ({"text": ["A plain document."], "prompt": ["web"]}, "raw", ["prompt"]),
        (
            {
                "prompt": ["Hi"],
                "chosen": CONVERSATION["messages"],
                "rejected": CONVERSATION["messages"],
                "messages": CONVERSATION["messages"],
            },
            "auto",
            ["prompt", "chosen", "rejected"],
        ),
        (CONVERSATION.to_dict(), "auto", []),
        ({"prompt": ["Say hi"], "completion": ["Hello!"]}, "auto", ["prompt", "completion"]),
        (
            {**CONVERSATION.to_dict(), "prompt": ["Hi"], "completion": ["Hello!"]},
            "auto",
            ["prompt", "completion"],
        ),
        (
            {"text": ["A plain document."], "prompt": ["web"], "completion": ["page"]},
            "raw",
            ["prompt", "completion"],
        ),
        (
            {
                "text": ["A plain document."],
                "prompt": [[{"role": "user", "content": "Hi"}]],
                "completion": [[{"role": "assistant", "content": "Hello!"}]],
            },
            "raw",
            ["prompt", "completion"],
        ),
        ({"input_ids": [[1, 2, 3]], "labels": [[-100, 2, 3]], "text": ["Hi"]}, "auto", []),
        ({"text": ["A plain document."], "source": ["web"]}, "raw", []),
    ],
)
def test_sft_trainer_gets_no_column_it_reads_before_text(
    rows, format_type, dropped, masks, trainer, tmp_path, monkeypatch
):
    captured = {}
    dataset_info = _train_with(
        trainer,
        Dataset.from_dict(rows),
        tmp_path,
        monkeypatch,
        captured = captured,
        format_type = format_type,
        with_eval = True,
        train_on_completions = masks,
    )

    kept = [c for c in dataset_info["dataset"].column_names if c not in dropped]
    assert captured["train_dataset"].column_names == kept
    assert captured["eval_dataset"].column_names == kept


@pytest.mark.parametrize("masks", [False, True])
def test_a_pair_of_messages_reaches_the_sft_trainer_only_to_mask_its_history(
    masks, trainer, tmp_path, monkeypatch
):
    history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]
    rows = {
        "prompt": [[*history, {"role": "user", "content": "Sky?"}]],
        "completion": [[{"role": "assistant", "content": "Blue"}]],
    }
    captured = {}
    _train_with(
        trainer,
        Dataset.from_dict(rows),
        tmp_path,
        monkeypatch,
        captured = captured,
        with_eval = True,
        train_on_completions = masks,
    )

    for split in ("train_dataset", "eval_dataset"):
        assert "assistant\nBlue" in captured[split]["text"][0]
        assert ({"prompt", "completion"} <= set(captured[split].column_names)) is masks


def test_continued_pretraining_trains_the_text_beside_a_pair(trainer, tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(
        sys.modules["unsloth"], "UnslothTrainer", lambda **kw: captured.update(kw), raising = False
    )
    monkeypatch.setattr(
        sys.modules["unsloth"], "UnslothTrainingArguments", lambda **kw: kw, raising = False
    )
    rows = {"text": ["A plain document."], "prompt": ["web"], "completion": ["page"]}
    _train_with(
        trainer,
        Dataset.from_dict(rows),
        tmp_path,
        monkeypatch,
        captured = captured,
        format_type = "raw",
        with_eval = True,
        is_cpt = True,
    )
    assert captured["train_dataset"].column_names == ["text"]
    assert captured["eval_dataset"].column_names == ["text"]


_CHAT_PROMPT = [{"role": "user", "content": "Hi"}]
_CHAT_ANSWER = [{"role": "assistant", "content": "Hello!"}]


@pytest.mark.parametrize(
    "pairs, kept",
    [
        ([(_CHAT_PROMPT, _CHAT_ANSWER), (_CHAT_PROMPT, "Hello!")], True),
        ([(_CHAT_PROMPT, _CHAT_ANSWER), ("Hi", "Hello!")], False),
        ([("Hi", "Hello!"), ("Hi", _CHAT_ANSWER)], False),
        ([(_CHAT_PROMPT, _CHAT_ANSWER), ([], _CHAT_ANSWER)], False),
        ([("Hi", None), (None, "Hello!")], False),
    ],
)
def test_masking_keeps_a_pair_only_if_every_prompt_is_a_chat(pairs, kept):
    def rows():
        for prompt, completion in pairs:
            yield {"text": "shown", "prompt": prompt, "completion": completion}

    stream = IterableDataset.from_generator(rows)
    columns = set(next(iter(without_columns_read_before_text(stream, True))))
    assert columns == ({"text", "prompt", "completion"} if kept else {"text"})
    assert set(next(iter(without_columns_read_before_text(stream, False)))) == {"text"}
