# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto trains the answer that a Data Recipes run wrote, not its grade or its topic."""

import json
from pathlib import Path

import pytest
from datasets import Dataset

from hub.schemas.datasets import CheckFormatRequest
from hub.services.datasets.formatting import check_format_response
from hub.utils.dataset_format import check_dataset_format
from utils.paths import recipe_datasets_root

_RECIPES = (
    Path(__file__).resolve().parents[2] / "frontend/src/features/data-recipes/learning-recipes"
)
_GRADE = {"Correctness": {"score": "3", "reasoning": "It runs."}}
_VALUES = {
    "llm-judge": _GRADE,
    "validation": {"is_valid": True, "error_messages": ""},
    "llm-structured": {"response": "Restart the app.", "next_action": "ask_logs"},
}
_SEEDS = {
    "github-support-bot": {
        "item_type": "issue",
        "repo": "org/repo",
        "title": "Crash",
        "body": "It stops.",
        "url": "https://example.com",
        "labels": "bug",
    },
    "instruction-from-answer": {"output": "Eat fruit and sleep well."},
    "books-and-documents": {"source_file": "a.pdf"},
}


@pytest.fixture(autouse = True)
def _studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))


def _run(
    name,
    columns,
    seed = None,
):
    """The folder that a finished run leaves, with one text per column."""
    row = dict(seed or {})
    for column in columns:
        if not column.get("drop"):
            row[column["name"]] = _VALUES.get(column["column_type"], f"Text of {column['name']}.")
    folder = recipe_datasets_root() / f"recipe_{name}"
    (folder / "parquet-files").mkdir(parents = True)
    seeds = [{"name": key, "column_type": "seed-dataset"} for key in seed or {}]
    config = {"data_designer": {"columns": [*columns, *seeds]}}
    (folder / "builder_config.json").write_text(json.dumps(config), encoding = "utf-8")
    Dataset.from_list([row] * 3).to_parquet(str(folder / "parquet-files" / "batch_00000.parquet"))
    return folder / "parquet-files"


def _check(folder):
    return check_format_response(CheckFormatRequest(dataset_name = str(folder)))


@pytest.mark.parametrize(
    "name, detected, mapping",
    [
        (
            "text-to-python",
            "custom_heuristic",
            {"instruction": "user", "code_implementation": "assistant"},
        ),
        ("text-to-sql", "custom_heuristic", {"sql_prompt": "user", "sql": "assistant"}),
        (
            "structured-outputs-jinja",
            "custom_heuristic",
            {"ticket": "user", "agent_reply": "assistant"},
        ),
        ("github-support-bot", "custom_heuristic", {"User": "user", "Assistant": "assistant"}),
        (
            "instruction-from-answer",
            "custom_heuristic",
            {"generated_instruction": "user", "output": "assistant"},
        ),
        ("pdf-grounded-qa", "alpaca", None),
        # Its note says to train on `text`; continued pretraining picks it.
        ("books-and-documents", "unknown", None),
    ],
)
def test_every_shipped_text_recipe_suggests_what_it_wrote(name, detected, mapping):
    recipe = json.loads((_RECIPES / f"{name}.json").read_text(encoding = "utf-8"))["recipe"]
    reply = _check(_run(name, recipe["columns"], _SEEDS.get(name)))
    assert (reply.detected_format, reply.suggested_mapping) == (detected, mapping)


def test_every_shipped_recipe_is_known_here():
    pictures = {"product-photos", "ocr-document-extraction"}
    texts = {
        case.values[0] if hasattr(case, "values") else case[0]
        for mark in test_every_shipped_text_recipe_suggests_what_it_wrote.pytestmark
        for case in mark.args[1]
    }
    assert {path.stem for path in _RECIPES.glob("*.json")} == pictures | texts


def test_the_ocr_recipe_writes_a_column_that_auto_finds():
    from PIL import Image

    recipe = json.loads((_RECIPES / "ocr-document-extraction.json").read_text(encoding = "utf-8"))
    (column,) = recipe["recipe"]["columns"]
    row = {"image": Image.new("RGB", (8, 8)), "label": 1, column["name"]: "Total: 12"}
    checked = check_dataset_format(Dataset.from_list([row]), is_vlm = True)
    assert (checked["detected_image_column"], checked["detected_text_column"]) == ("image", "text")


def _text(
    name,
    prompt,
    column_type = "llm-text",
):
    return {"name": name, "column_type": column_type, "prompt": prompt}


@pytest.mark.parametrize(
    "columns, mapping",
    [
        # Names of your own: the prompts say which column answers which.
        (
            [
                {"name": "area", "column_type": "sampler"},
                _text("aufgabe", "A task about {{ area }}."),
                _text("programm", "Solve {{ aufgabe }}", "llm-code"),
                _text("note", "Grade {{ aufgabe }} {{ programm }}", "llm-judge"),
            ],
            {"aufgabe": "user", "programm": "assistant"},
        ),
        # Clear names win over a later column that is made from the answer.
        (
            [
                _text("question", "Ask something."),
                _text("answer", "Answer {{ question }}"),
                _text("title", "A title for {{ answer }}"),
            ],
            {"question": "user", "answer": "assistant"},
        ),
        (
            [
                {"name": "system_prompt", "column_type": "sampler"},
                _text("frage", "Ask as {{ system_prompt }}"),
                _text("antwort", "{% if frage %}{{ frage }}{% endif %}"),
            ],
            {"system_prompt": "system", "frage": "user", "antwort": "assistant"},
        ),
    ],
    ids = ["own_names", "clear_names", "system"],
)
def test_a_recipe_of_your_own(columns, mapping):
    assert _check(_run("own", columns)).suggested_mapping == mapping


@pytest.mark.parametrize("config", ["", "[]", '{"data_designer": {"columns": [1]}}'])
def test_an_unreadable_recipe_leaves_the_guess_by_name(config):
    folder = _run("broken", [_text("question", ""), _text("answer", "")])
    (folder.parent / "builder_config.json").write_text(config, encoding = "utf-8")
    assert _check(folder).suggested_mapping == {"question": "user", "answer": "assistant"}


@pytest.mark.parametrize("grade", [_GRADE, {"score": 2}, {"is_valid": False, "error": "x"}])
def test_a_grade_is_never_the_answer(grade):
    def mapping(**row):
        return check_dataset_format(Dataset.from_list([row]))["suggested_mapping"]

    assert mapping(instruction = "Write a sort.", result = grade) is None
    assert mapping(instruction = "Write a sort.", result = grade, answer = "sorted(x)") == {
        "instruction": "user",
        "answer": "assistant",
    }
    assert mapping(instruction = "Describe it.", result = {"name": "a"}) == {
        "instruction": "user",
        "result": "assistant",
    }


@pytest.mark.parametrize(
    "answer",
    [{"team": "A", "score": 3}, {"first": {"name": "x", "rating": 1}, "second": {"name": "y"}}],
)
def test_an_answer_with_a_score_in_it_stays_the_answer(answer):
    rows = [{"question": "Who won?", "answer": answer}] * 3
    checked = check_dataset_format(Dataset.from_list(rows))
    assert checked["suggested_mapping"] == {"question": "user", "answer": "assistant"}


def test_a_run_without_a_mapping_trains_the_same_columns(monkeypatch):
    trainer_module = pytest.importorskip("core.training.trainer")
    recipe = json.loads((_RECIPES / "text-to-python.json").read_text(encoding = "utf-8"))["recipe"]
    folder = _run("text-to-python", recipe["columns"])
    seen = []

    def formatted(
        dataset,
        custom_format_mapping = None,
        **kwargs,
    ):
        seen.append(custom_format_mapping)
        return {"dataset": dataset, "success": True}

    monkeypatch.setattr(trainer_module, "format_and_template_dataset", formatted)
    trainer = trainer_module.UnslothTrainer()
    trainer.model_name = "org/model"
    for mapping in (None, {"domain": "user", "instruction": "assistant"}):
        assert trainer.load_and_format_dataset(
            None,
            format_type = "auto",
            local_datasets = [str(folder)],
            custom_format_mapping = mapping,
        )
    assert seen == [
        {"instruction": "user", "code_implementation": "assistant"},
        {"domain": "user", "instruction": "assistant"},
    ]
