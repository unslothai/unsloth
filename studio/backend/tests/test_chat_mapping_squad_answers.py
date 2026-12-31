# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest
from datasets import Dataset

from utils.datasets import apply_chat_template_to_dataset, format_dataset
from utils.datasets.cells import cell_text


def _squad_rows():
    return Dataset.from_dict(
        {
            "context": ["Architecturally, the school has a Catholic character."],
            "question": ["To whom did the Virgin Mary allegedly appear in 1858?"],
            "answers": [{"text": ["Saint Bernadette Soubirous"], "answer_start": [515]}],
        }
    )


_MAPPING = {"context": "system", "question": "user", "answers": "assistant"}


@pytest.mark.parametrize("mapping", [None, _MAPPING], ids = ["auto_mapping", "user_mapping"])
def test_chat_mapping_trains_the_squad_answer_not_the_dict(mapping):
    result = format_dataset(_squad_rows(), custom_format_mapping = mapping)

    reply = result["dataset"][0]["conversations"][-1]
    assert reply == {"role": "assistant", "content": "Saint Bernadette Soubirous"}


class _TurnTokenizer:
    chat_template = "{{ messages }}"
    eos_token = "</s>"

    def apply_chat_template(self, conversation, **_kwargs):
        return "".join(f"<{turn['role']}>{turn['content']}" for turn in conversation)


def test_template_mapping_trains_the_squad_answer_not_the_dict():
    info = {
        "dataset": _squad_rows(),
        "final_format": "unknown",
        "chat_column": None,
        "is_standardized": False,
        "warnings": [],
        "custom_format_mapping": _MAPPING,
    }
    result = apply_chat_template_to_dataset(info, _TurnTokenizer(), custom_format_mapping = _MAPPING)

    assert result["success"], result["errors"]
    assert result["dataset"]["text"][0].endswith("<assistant>Saint Bernadette Soubirous")


@pytest.mark.parametrize("source", ["article", "paragraph"])
def test_race_question_keeps_labeled_options_in_the_user_turn(source):
    from hub.utils import dataset_format

    for name in ("options", "choices"):
        rows = Dataset.from_list(
            [
                {source: "It rained.", "question": "Weather?", name: choices, "answer": label}
                for choices, label in [(["Dry", "Wet"], "B"), (["Wet", "Dry"], "A")]
            ]
        )
        hint = dataset_format.check_dataset_format(rows)["suggested_mapping"]
        for mapping in (None, hint, {**hint, "__system_prompt": "Read."}):
            data = format_dataset(rows, custom_format_mapping = mapping)["dataset"]
            for row, expected in zip(data, ("A. Dry\nB. Wet", "A. Wet\nB. Dry")):
                system, question, answer = row["conversations"]
                assert system["content"].endswith("It rained.")
                assert question == {"role": "user", "content": "Weather?\n\n" + expected}
                assert answer["content"] == ("B" if expected.startswith("A. Dry") else "A")
        manual = {source: "system", "question": "user", "answer": "assistant"}
        data = format_dataset(rows, custom_format_mapping = manual)["dataset"]
        assert data[0]["conversations"][1]["content"] == "Weather?"

    mixed = Dataset.from_list(
        [
            {"options": opts, source: "It rained.", "question": q, "answer": "B"}
            for q, opts in [
                ("Weather?", ["A. Dry", "B. Wet"]),
                ("Weather?\n\nA. Dry\nB. Wet", ["Dry", "Wet"]),
                ("Weather?", None),
            ]
        ]
    )
    for size in (1, 3):
        data = format_dataset(mixed, batch_size = size)["dataset"]
        assert [row["conversations"][1]["content"] for row in data] == [
            "Weather?\n\nA. Dry\nB. Wet",
            "Weather?\n\nA. Dry\nB. Wet",
            "Weather?",
        ]


def test_a_paragraph_beside_an_article_changes_nothing():
    from hub.utils import dataset_format

    row = {
        "article": "It rained.",
        "question": "Weather?",
        "options": ["Dry", "Wet"],
        "answer": "B",
    }
    plain, both = (
        Dataset.from_list([{**row, **extra}] * 2) for extra in ({}, {"paragraph": "Other."})
    )
    mapping = dataset_format.check_dataset_format(plain)["suggested_mapping"]
    want = format_dataset(plain, custom_format_mapping = mapping)["dataset"]["conversations"]
    assert "A. Dry" in want[0][1]["content"]
    got = format_dataset(both, custom_format_mapping = mapping)["dataset"]["conversations"]
    assert list(got) == list(want)
    # Only the paragraph is the text here, so the article's rule does not join the options.
    manual = {"paragraph": "system", "question": "user", "options": "user", "answer": "assistant"}
    data = format_dataset(both, custom_format_mapping = manual)["dataset"]
    assert "A. Dry" not in str(data[0]["conversations"])


def test_a_paragraph_prompt_that_was_right_stays_the_same():
    from hub.utils import dataset_format

    roles = {"paragraph": "system", "question": "user", "options": "user", "answer": "assistant"}
    row = {"paragraph": "It rained.", "question": "Weather?", "options": ["Dry", "Wet"]}
    texts = Dataset.from_list([{**row, "answer": "Wet"}] * 2)
    for mapping, users in (
        (roles, ["Weather?", '["Dry", "Wet"]']),
        ({**roles, "__system_prompt": "Read."}, ["Weather?\nDry, Wet"]),
    ):
        data = format_dataset(texts, custom_format_mapping = mapping)["dataset"]
        turns = data[0]["conversations"]
        assert [turn["content"] for turn in turns if turn["role"] == "user"] == users

    for listed in ("Weather?\nA) Dry\nB) Wet", "Weather? (A) Dry (B) Wet"):
        rows = Dataset.from_list([{**row, "question": listed, "answer": "B"}] * 2)
        hint = dataset_format.check_dataset_format(rows)["suggested_mapping"]
        assert "options" not in hint
        mixed = Dataset.from_list(
            [{**row, "answer": "B"}, {**row, "question": listed, "answer": "B"}]
        )
        for data in (rows, mixed):
            for size in (1, 2):
                turns = format_dataset(data, batch_size = size)["dataset"][1]["conversations"]
                assert [turn["content"] for turn in turns] == ["It rained.", listed, "B"]


def test_cell_text_reads_the_text_of_an_answer_dict():
    assert cell_text({"text": ["first", "second"], "answer_start": [1, 9]}) == "first"
    assert cell_text({"text": [], "answer_start": []}) == ""
    assert cell_text({"label": 1}) == '{"label": 1}'
    assert cell_text({"label": ["A", "B"], "text": ["x", "y"]}) == (
        '{"label": ["A", "B"], "text": ["x", "y"]}'
    )
