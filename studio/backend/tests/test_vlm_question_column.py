# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest
from datasets import Dataset
from PIL import Image

from utils.datasets import format_and_template_dataset, llm_assist

HELPER_SENTENCE = "Solve the math problem shown in the image."
GENERIC_SENTENCE = "Describe this image in detail."
PICTURE_QUESTION = "Answer the question in this image."


@pytest.fixture(autouse = True)
def _helper_writes_one_sentence(monkeypatch):
    monkeypatch.setattr(
        llm_assist,
        "llm_generate_vlm_instruction",
        lambda **kwargs: {"instruction": HELPER_SENTENCE, "confidence": 0.85},
    )


def _format(rows, mapping = None):
    images = [Image.new("RGB", (8, 8), (i * 40, 0, 0)) for i in range(2)]
    ds = Dataset.from_dict({"image": images, **rows})
    info = format_and_template_dataset(
        ds,
        model_name = "unsloth/Qwen2.5-VL-3B-Instruct",
        tokenizer = None,
        is_vlm = True,
        dataset_name = "org/ds",
        custom_format_mapping = mapping,
    )
    assert info["success"], info["errors"]
    return info["dataset"]


def _turns(sample):
    user, assistant = sample["messages"]
    user_text = next(part["text"] for part in user["content"] if part["type"] == "text")
    return user_text, assistant["content"][0]["text"]


@pytest.mark.parametrize(
    "question_col, answer_col, mapping",
    [
        ("problem", "solution", True),
        ("problem", "answer", False),
        ("Question", "Answer", False),
        ("inputs", "outputs", True),
        ("input", "output", False),
    ],
)
def test_each_row_keeps_its_own_question(question_col, answer_col, mapping):
    questions = ["Find x in the triangle.", "How many red cubes are left?"]
    answers = ["x = 42", "3"]
    out = _format(
        {question_col: questions, answer_col: answers},
        {"image": "image", answer_col: "text"} if mapping else None,
    )

    assert [_turns(sample) for sample in out] == list(zip(questions, answers))


def test_answer_column_is_not_reused_as_the_question():
    prompts = ["a red square", "a dark red square"]
    out = _format({"prompt": prompts}, {"image": "image", "prompt": "text"})

    assert [_turns(sample) for sample in out] == [(HELPER_SENTENCE, p) for p in prompts]


def test_exact_question_column_wins_over_a_case_variant():
    questions = ["Find x in the triangle.", "How many red cubes are left?"]
    answers = ["x = 42", "3"]
    out = _format(
        {"Question": ["upper one", "upper two"], "question": questions, "answer": answers}
    )

    assert [_turns(sample) for sample in out] == list(zip(questions, answers))


def test_populated_case_variant_wins_over_an_empty_exact_column():
    questions = ["Find x in the triangle.", "How many red cubes are left?"]
    answers = ["x = 42", "3"]
    out = _format({"Question": questions, "question": [None, None], "answer": answers})

    assert [_turns(sample) for sample in out] == list(zip(questions, answers))


def test_structured_input_column_is_not_used_as_the_question():
    answers = ["a red square", "a dark red square"]
    out = _format({"inputs": [[101, 102], [103]], "caption": answers})

    assert [_turns(sample) for sample in out] == [(HELPER_SENTENCE, a) for a in answers]


def test_missing_question_value_asks_for_the_question_in_the_picture():
    questions = ["Find x in the triangle.", None]
    answers = ["x = 42", "3"]
    out = _format({"problem": questions, "answer": answers})

    assert [_turns(sample) for sample in out] == [
        (questions[0], answers[0]),
        (PICTURE_QUESTION, answers[1]),
    ]


def test_later_question_value_is_kept_when_the_first_is_missing():
    questions = [None, "How many red cubes are left?"]
    answers = ["x = 42", "3"]
    out = _format({"problem": questions, "answer": answers})

    assert [_turns(sample) for sample in out] == [
        (PICTURE_QUESTION, answers[0]),
        (questions[1], answers[1]),
    ]


def test_mathvista_keeps_choices_in_the_question():
    questions = [r"Find $m\angle H$", "what is the total volume of the measuring cup?"]
    out = _format(
        {
            "question": questions,
            "question_type": ["multi_choice", "free_form"],
            "choices": [["97", "102", "107", "122"], None],
            "query": [
                "Hint: Please answer the question and provide the correct option letter, "
                "e.g., A, B, C, D, at the end.\n"
                f"Question: {questions[0]}\nChoices:\n(A) 97\n(B) 102\n(C) 107\n(D) 122",
                "Hint: Please answer the question requiring an integer answer and provide the "
                f"final value, e.g., 1, 2, 3, at the end.\nQuestion: {questions[1]} (Unit: g)",
            ],
            "answer": ["97", "1000"],
        }
    )

    assert [_turns(sample) for sample in out] == [
        (questions[0] + "\nChoices:\n97\n102\n107\n122", "97"),
        (questions[1], "1000"),
    ]


def test_an_answer_column_with_a_prefix_is_found():
    rows = {
        "question_type": ["none", "none"],
        "multiple_choice_answer": ["down", "red"],
        "question": ["Where is he looking?", "What color is it?"],
    }
    assert [_turns(row) for row in _format(rows)] == [
        ("Where is he looking?", "down"),
        ("What color is it?", "red"),
    ]


@pytest.mark.parametrize("empty", ["", "  ", None])
def test_a_split_whose_questions_are_all_in_the_pictures_asks_for_answers(empty):
    rows = {"question": [empty, ""], "answer": ["D", "11.8"]}
    assert [_turns(row) for row in _format(rows)] == [
        (PICTURE_QUESTION, "D"),
        (PICTURE_QUESTION, "11.8"),
    ]


def test_a_filled_prompt_wins_over_an_empty_question():
    prompts = ["Read the sign.", "Read the other sign."]
    rows = {"question": ["", ""], "prompt": prompts, "answer": ["5", "C"]}
    assert [_turns(row) for row in _format(rows)] == list(zip(prompts, ["5", "C"]))


@pytest.mark.parametrize(
    "question_col, text_col",
    [("prompt", "caption"), ("instruction", "text"), ("question", "caption")],
)
def test_a_caption_with_an_empty_prompt_is_still_a_caption(question_col, text_col):
    rows = {question_col: ["Name the color.", ""], text_col: ["red", "a dark red square"]}
    assert [_turns(row) for row in _format(rows)] == [
        ("Name the color.", "red"),
        (GENERIC_SENTENCE, "a dark red square"),
    ]
