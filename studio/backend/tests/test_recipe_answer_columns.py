# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import ast
import importlib
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from datasets import Dataset

from hub.schemas.datasets import CheckFormatRequest
from hub.services.datasets.formatting import check_format_response
from hub.utils.dataset_format import check_dataset_format
from utils.datasets.recipe_columns import run_mapping
from utils.paths import recipe_datasets_root

_STUBBED: list[str] = []


def _stub_if_missing(name, attrs):
    """__spec__ None keeps the shadow guard inert."""
    if name in sys.modules:
        return
    try:
        importlib.import_module(name)
        return
    except Exception:  # noqa: BLE001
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

import core.training.trainer as trainer_module  # noqa: E402

for _name in reversed(_STUBBED):
    sys.modules.pop(_name, None)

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


def test_an_explanation_written_beside_the_answer_is_not_the_answer():
    columns = [
        {"name": "question", "column_type": "llm-text", "prompt": "Ask something."},
        {"name": "answer", "column_type": "llm-text", "prompt": "Answer {{ question }}"},
        {
            "name": "explanation",
            "column_type": "llm-text",
            "prompt": "Explain {{ question }} {{ answer }}",
        },
    ]
    folder = _run("qa", columns)
    mapping = {"question": "user", "answer": "assistant"}
    assert _check(folder).suggested_mapping == mapping
    dataset = Dataset.from_parquet(str(folder / "batch_00000.parquet"))
    assert run_mapping([str(folder)], dataset) == mapping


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
        (
            [
                {"name": "area", "column_type": "sampler"},
                _text("aufgabe", "A task about {{ area }}."),
                _text("programm", "Solve {{ aufgabe }}", "llm-code"),
                _text("note", "Grade {{ aufgabe }} {{ programm }}", "llm-judge"),
            ],
            {"aufgabe": "user", "programm": "assistant"},
        ),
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
        (
            [
                {"name": "context", "column_type": "seed-dataset"},
                _text("question", "Ask about {{ context }}"),
                _text("answer", "{{ context }} {{ question }}"),
            ],
            {"context": "system", "question": "user", "answer": "assistant"},
        ),
        (
            [
                {"name": "passage", "column_type": "seed-dataset"},
                {"name": "topic", "column_type": "sampler"},
                _text("frage", "Ask about {{ passage }}"),
                _text("antwort", "{{ topic }} {{ passage }} {{ frage }}"),
            ],
            {"passage": "system", "frage": "user", "antwort": "assistant"},
        ),
        (
            [
                {"name": "context", "column_type": "seed-dataset"},
                _text("question", "Ask about {{ context }}"),
                _text("answer", "Answer {{ question }}"),
            ],
            {"question": "user", "answer": "assistant"},
        ),
        (
            [
                {"name": "system_prompt", "column_type": "sampler"},
                {"name": "passage", "column_type": "seed-dataset"},
                _text("frage", "Ask about {{ passage }}"),
                _text("antwort", "{{ system_prompt }} {{ passage }} {{ frage }}"),
            ],
            None,
        ),
        (
            [
                {"name": "system_prompt", "column_type": "sampler"},
                _text("frage", "Ask something."),
                _text("antwort", "{{ system_prompt }} {{ frage }}"),
            ],
            {"system_prompt": "system", "frage": "user", "antwort": "assistant"},
        ),
        (
            [
                {"name": "question", "column_type": "seed-dataset"},
                _text("reasoning", "Think about {{ question }}"),
                _text("answer", "{{ question }} {{ reasoning }}"),
            ],
            {"question": "user", "answer": "assistant"},
        ),
        (
            [
                {"name": "question", "column_type": "sampler"},
                _text("reasoning", "Think about {{ question }}"),
                _text("answer", "{{ question }} {{ reasoning }}"),
            ],
            {"question": "user", "answer": "assistant"},
        ),
        (
            [
                {"name": "frage", "column_type": "seed-dataset"},
                _text("entwurf", "Draft an answer to {{ frage }}"),
                _text("antwort", "Improve {{ entwurf }}"),
            ],
            None,
        ),
        (
            [
                _text("ticket", "Write a ticket."),
                _text("draft", "Draft a reply to {{ ticket }}"),
                _text("response", "{{ ticket }} {{ draft }}"),
            ],
            {"ticket": "user", "response": "assistant"},
        ),
        (
            [
                _text("frage", "Ask something."),
                _text("final_answer", "Answer {{ frage }}"),
                _text("title", "A title for {{ final_answer }}"),
            ],
            {"frage": "user", "final_answer": "assistant"},
        ),
        (
            [
                _text("original_question", "Ask something."),
                _text("generated_question", "Change the numbers of {{ original_question }}"),
                _text("answer", "Answer {{ generated_question }}"),
            ],
            {"generated_question": "user", "answer": "assistant"},
        ),
        (
            [
                _text("frage", "Ask something."),
                _text("neue_frage", "Make {{ frage }} harder."),
                _text("antwort", "Answer {{ neue_frage }}"),
            ],
            None,
        ),
        (
            [
                {"name": "user", "column_type": "sampler"},
                _text("reasoning", "Think about {{ user }}"),
                _text("response", "Conclude {{ reasoning }}"),
            ],
            {"user": "user", "response": "assistant"},
        ),
        (
            [
                {"name": "bitte", "column_type": "sampler"},
                _text("reasoning", "Think about {{ bitte }}"),
                _text("programm", "Conclude {{ reasoning }}"),
            ],
            None,
        ),
    ],
    ids = [
        "own_names",
        "clear_names",
        "system",
        "passage",
        "passage_own_names",
        "unseen_passage",
        "system_and_passage",
        "system_shown",
        "seed_question",
        "drawn_question",
        "seed_question_own_names",
        "draft",
        "title_of_the_answer",
        "rewritten_question",
        "rewritten_question_own_names",
        "drawn_user",
        "reasoning_is_no_question",
    ],
)
def test_a_recipe_of_your_own(columns, mapping):
    assert _check(_run("own", columns)).suggested_mapping == mapping


_LOOP = [
    {"name": "question", "column_type": "expression", "expr": "{{ answer }}"},
    {"name": "answer", "column_type": "expression", "expr": "{{ question }}"},
]


@pytest.mark.parametrize(
    "config",
    [
        "",
        "[]",
        '{"data_designer": {"columns": [1]}}',
        "[" * 200_000,
        json.dumps({"data_designer": {"columns": _LOOP}}),
    ],
    ids = ["empty", "list", "no_names", "deep", "loop"],
)
def test_an_unreadable_recipe_leaves_the_guess_by_name(config):
    folder = _run("broken", [_text("question", ""), _text("answer", "")])
    (folder.parent / "builder_config.json").write_text(config, encoding = "utf-8")
    assert _check(folder).suggested_mapping == {"question": "user", "answer": "assistant"}


def _own_recipe(folder = "own"):
    """Names that say nothing, so only the saved recipe can pair them."""
    return _run(folder, [_text("aufgabe", "A task."), _text("programm", "Solve {{ aufgabe }}")])


_OWN = {"aufgabe": "user", "programm": "assistant"}


def test_the_recipe_is_found_from_its_folder_a_file_and_after_a_move():
    parquet = _own_recipe()
    first = parquet / "batch_00000.parquet"
    (parquet / "batch_00001.parquet").write_bytes(first.read_bytes())
    moved = parquet.parent.with_name("my renamed run")
    for picked in (parquet.parent, parquet, first):
        assert _check(picked).suggested_mapping == _OWN
    parquet.parent.rename(moved)
    assert _check(moved).suggested_mapping == _OWN


def test_renamed_or_dropped_columns_never_come_back():
    parquet = _own_recipe()
    file = parquet / "batch_00000.parquet"
    rows = Dataset.from_parquet(str(file)).to_list()
    for names in ({"aufgabe": "a", "programm": "b"}, {"aufgabe": "aufgabe"}):
        Dataset.from_list(
            [{new: row[old] for old, new in names.items()} for row in rows]
        ).to_parquet(str(file))
        assert _check(parquet).suggested_mapping is None


def test_a_recipe_outside_the_dataset_folders_is_not_read(tmp_path):
    parquet = _own_recipe()
    config = parquet.parent / "builder_config.json"
    outside = tmp_path / "builder_config.json"
    config.rename(outside)
    try:
        config.symlink_to(outside)
    except OSError:
        pytest.skip("no links here")
    assert _check(parquet).suggested_mapping is None

    uploads = recipe_datasets_root().parent
    loose = uploads / "rows.parquet"
    loose.write_bytes((parquet / "batch_00000.parquet").read_bytes())
    (uploads.parent / "builder_config.json").write_bytes(outside.read_bytes())
    assert _check(loose).suggested_mapping is None


def test_a_grade_that_was_not_suggested_changes_nothing():
    row = {"instruction": "Write a sort.", "result": {"score": 2}, "answer": "sorted(x)"}
    assert check_dataset_format(Dataset.from_list([row]))["suggested_mapping"] is None


@pytest.mark.parametrize(
    "grade",
    [
        _GRADE,
        {"score": 2},
        {"is_valid": False, "error": "x"},
        {"is_valid": True, "error_messages": ""},
        {"is_valid": True, "python_linter_score": 9.5, "python_linter_messages": []},
        {"is_valid": True, "error_count": 0, "code": None, "labels": [], "codeframe": None},
    ],
)
def test_a_grade_is_never_the_answer(grade):
    def mapping(**row):
        return check_dataset_format(Dataset.from_list([row]))["suggested_mapping"]

    assert mapping(instruction = "Write a sort.", result = grade) is None
    code = "def sort(x):\n    return sorted(x)\n" * 8
    assert mapping(instruction = "Write a sort.", result = grade, answer = code) == {
        "instruction": "user",
        "answer": "assistant",
    }
    assert mapping(instruction = "Describe it.", result = {"name": "a"}) == {
        "instruction": "user",
        "result": "assistant",
    }


@pytest.mark.parametrize(
    "answer",
    [
        {"team": "A", "score": 3},
        {"first": {"name": "x", "rating": 1}, "second": {"name": "y"}},
        {"is_valid": True, "normalized_document": {"name": "Alice"}, "errors": []},
        {"is_valid": True, "code": "print(1)"},
    ],
)
def test_an_answer_with_a_score_in_it_stays_the_answer(answer):
    rows = [{"question": "Who won?", "answer": answer}] * 3
    checked = check_dataset_format(Dataset.from_list(rows))
    assert checked["suggested_mapping"] == {"question": "user", "answer": "assistant"}


def _formatter():
    seen = []

    def formatted(
        dataset,
        custom_format_mapping = None,
        **kwargs,
    ):
        seen.append(custom_format_mapping)
        return {"dataset": dataset, "success": True}

    return seen, formatted


def test_a_run_without_a_mapping_trains_the_same_columns(monkeypatch):
    recipe = json.loads((_RECIPES / "text-to-python.json").read_text(encoding = "utf-8"))["recipe"]
    folder = _run("text-to-python", recipe["columns"])
    seen, formatted = _formatter()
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


def _files(train, evals):
    file = recipe_datasets_root().parent / "uploads" / "eval.jsonl"
    file.parent.mkdir(parents = True, exist_ok = True)
    file.write_text("".join(json.dumps(evals) + "\n" for _ in range(3)), encoding = "utf-8")
    return [str(train)], [str(file)]


_EVALS = [
    ({"aufgabe": "Add.", "programm": "a + b"}, _OWN),
    ({"instruction": "Add.", "output": "a + b"}, None),
    ({"question": "Add?", "answer": "a + b"}, None),
]


@pytest.mark.parametrize("evals, mapping", _EVALS, ids = ["same", "alpaca", "other_names"])
def test_eval_rows_only_get_columns_that_they_have(monkeypatch, evals, mapping):
    train, held_out = _files(_own_recipe(), evals)
    seen, formatted = _formatter()
    monkeypatch.setattr(trainer_module, "format_and_template_dataset", formatted)
    trainer = trainer_module.UnslothTrainer()
    trainer.model_name = "org/model"
    assert trainer.load_and_format_dataset(
        None,
        local_datasets = train,
        local_eval_datasets = held_out,
        eval_steps = 1,
    )
    assert seen == [_OWN, mapping]


@pytest.mark.parametrize("evals, mapping", _EVALS, ids = ["same", "alpaca", "other_names"])
def test_a_run_on_a_mac_trains_the_same_columns(evals, mapping):
    from test_mlx_dataset_format_failure import _format_block, _worker

    train, held_out = _files(_own_recipe(), evals)
    seen, formatted = _formatter()
    from utils.datasets.recipe_columns import run_mapping

    names = {
        **vars(_worker),
        "format_type": "auto",
        "dataset": Dataset.from_parquet(str(Path(train[0]) / "*.parquet")),
        "eval_dataset": Dataset.from_json(held_out[0]),
        "model_name": "org/model",
        "tokenizer": object(),
        "hf_dataset": "",
        "custom_format_mapping": None,
        "prefer_native_alpaca": False,
        "config": {"local_datasets": train, "local_eval_datasets": held_out},
        "eval_enabled": True,
        "_fmt_progress": None,
        "_send": lambda *_a, **_k: None,
        "format_and_template_dataset": formatted,
        "run_mapping": run_mapping,
    }
    block = compile(
        ast.Module(body = _format_block("format_type").body, type_ignores = []), "<mlx>", "exec"
    )
    exec(block, names)
    assert seen == [_OWN, mapping]
