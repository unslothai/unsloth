# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest

from core.training import token_preview_worker as worker


class _Tokenizer:
    chat_template = "x"
    bos_token = eos_token = None

    def __init__(self):
        self.copies = 0

    def __deepcopy__(self, memo):
        self.copies += 1
        return self

    def __call__(self, texts, **kwargs):
        return {"input_ids": [[len(text) % 7 + 1, 2] for text in texts]}

    def convert_ids_to_tokens(self, ids):
        return [f"t{i}" for i in ids]

    def decode(self, ids):
        return " ".join(f"t{i}" for i in ids)

    def __len__(self):
        return 100


ROWS = [
    {"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]}
    for i in range(20)
]
CONFIG = {"model_name": "org/model", "tokenizer_source": "org/model", "hf_token": None}


@pytest.fixture(autouse = True)
def formatted(monkeypatch):
    from utils.datasets import chat_templates

    worker._FORMAT_MEMO.clear()
    calls = []

    def format_rows(tokenizer, config, rows):
        calls.append(config.get("format_type"))
        return (
            [f"{config.get('format_type')}:{row['messages'][0]['content']}" for row in rows],
            "chatml",
            None,
        )

    monkeypatch.setattr(worker, "_format_rows", format_rows)
    monkeypatch.setattr(chat_templates, "get_training_chat_template", lambda tok, *args: tok)
    yield calls
    worker._FORMAT_MEMO.clear()


def _request(
    seed = 0,
    rows = ROWS,
    **overrides,
):
    request = {
        "rows": rows,
        "text": None,
        "dataset_name": "org/data",
        "format_type": "auto",
        "custom_format_mapping": None,
        "raw_text": False,
        "is_cpt": False,
        "train_on_completions": False,
        "max_seq_length": 64,
        "num_samples": 3,
        "seed": seed,
    }
    request.update(overrides)
    return request


def test_shuffle_reuses_the_formatted_pool_and_keeps_the_seeded_draw(formatted):
    tokenizer = _Tokenizer()
    outputs = [worker._preview(tokenizer, CONFIG, _request(seed)) for seed in (1, 2, 1)]

    assert formatted == ["auto"]
    assert tokenizer.copies == 1
    assert outputs[0] == outputs[2]
    assert [s["text"] for s in outputs[0]["samples"]] != [s["text"] for s in outputs[1]["samples"]]
    expected = worker._sample([f"auto:q{i}" for i in range(20)], 3, 2)
    assert [s["text"] for s in outputs[1]["samples"]] == expected


@pytest.mark.parametrize(
    "change",
    [
        {"format_type": "chatml"},
        {"dataset_name": "org/other"},
        {"custom_format_mapping": {"messages": "conversation"}},
        {"raw_text": True},
        {"is_cpt": True},
        {"model_name": "org/other-model"},
        {"rows": ROWS[:-1]},
        {"rows": [dict(ROWS[0], extra = 1)] + ROWS[1:]},
    ],
)
def test_a_changed_setting_or_pool_formats_again(formatted, change):
    tokenizer = _Tokenizer()
    worker._preview(tokenizer, CONFIG, _request())
    worker._preview(tokenizer, CONFIG, _request(**change))
    assert len(formatted) == 2


def test_another_tokenizer_formats_again(formatted):
    worker._preview(_Tokenizer(), CONFIG, _request())
    worker._preview(_Tokenizer(), CONFIG, _request())
    assert len(formatted) == 2


def test_settings_that_do_not_reach_formatting_still_reuse_it(formatted):
    tokenizer = _Tokenizer()
    worker._preview(tokenizer, CONFIG, _request())
    worker._preview(
        tokenizer, CONFIG, _request(max_seq_length = 8, num_samples = 5, train_on_completions = False)
    )
    assert len(formatted) == 1


def test_the_reused_result_is_a_copy():
    tokenizer = _Tokenizer()
    request = {**CONFIG, **_request()}
    first = worker._format_pool(tokenizer, request, ROWS)
    first[0].append("mutated")
    second = worker._format_pool(tokenizer, request, ROWS)
    second[0].append("mutated again")
    assert worker._format_pool(tokenizer, request, ROWS)[0] == [f"auto:q{i}" for i in range(20)]


@pytest.mark.parametrize(
    "rows",
    [
        # A file-name column is opened to sniff images, so it is read on every request.
        [dict(row, file_name = "/tmp/a.png") for row in ROWS],
        [dict(row, image = {"bytes": b"\x89PNG", "path": None}) for row in ROWS],
        [dict(row, pair = ("a", "b")) for row in ROWS],
    ],
)
def test_pools_formatting_may_read_beyond_are_never_reused(formatted, rows):
    tokenizer = _Tokenizer()
    worker._preview(tokenizer, CONFIG, _request(rows = rows))
    worker._preview(tokenizer, CONFIG, _request(rows = rows))
    assert len(formatted) == 2


def test_a_failed_format_is_not_remembered(monkeypatch):
    calls = []

    def failing(tokenizer, config, rows):
        calls.append(1)
        raise ValueError("Dataset formatting failed")

    monkeypatch.setattr(worker, "_format_rows", failing)
    tokenizer = _Tokenizer()
    for _ in range(2):
        with pytest.raises(ValueError):
            worker._preview(tokenizer, CONFIG, _request())
    assert len(calls) == 2


def test_the_memo_stays_bounded(formatted):
    tokenizer = _Tokenizer()
    for index in range(worker._FORMAT_MEMO_SIZE + 3):
        worker._preview(tokenizer, CONFIG, _request(dataset_name = f"org/data{index}"))
    assert len(worker._FORMAT_MEMO) == worker._FORMAT_MEMO_SIZE
    worker._preview(tokenizer, CONFIG, _request(dataset_name = "org/data0"))
    assert len(formatted) == worker._FORMAT_MEMO_SIZE + 4
