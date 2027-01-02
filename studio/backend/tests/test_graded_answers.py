# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import ast
import inspect
import json
import sys
import textwrap
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import pytest  # noqa: E402

datasets = pytest.importorskip("datasets")

from datasets import ClassLabel, Dataset  # noqa: E402
from test_trainer_saved_dataset_dir import tmod, trainer  # noqa: E402, F401

GRPO = {
    "rewards": [{"type": "numeric_match", "weight": 2.0}, {"type": "xml_format", "weight": 0.5}]
}


def _multirc(count = 2, first = 0):
    return [
        {
            "paragraph": f"The farm number {q} has many sheep.",
            "question": "How many sheep are there?",
            "answer": str(a * 10),
            "idx": {"paragraph": q, "question": 0, "answer": a},
            "label": int(a % 2 == 0),
        }
        for q in range(first, first + count)
        for a in range(1, 5)
    ]


def _wikiqa(count = 2):
    return [
        {
            "question_id": f"Q{q}",
            "question": f"how are caves {q} formed",
            "document_title": "Cave",
            "answer": f"{a} by water.",
            "label": int(a == 1),
        }
        for q in range(count)
        for a in range(4)
    ]


def _graded(count = 2, **more):
    return [
        {"question": f"What is {q} + 1?", "answer": str(q + a), "is_correct": a == 1, **more}
        for q in range(count)
        for a in range(4)
    ]


def _save(
    tmp_path,
    name,
    rows,
    kind = "parquet",
):
    path = tmp_path / f"{name}.{kind}"
    data = Dataset.from_list(rows)
    if kind == "jsonl":
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding = "utf-8")
    elif kind == "csv":
        data.to_csv(str(path), index = False)
    else:
        if "label" in rows[0]:
            names = ["False", "True"] if "paragraph" in rows[0] else ["0", "1"]
            data = data.cast_column("label", ClassLabel(names = names))
        data.to_parquet(str(path))
    return str(path)


@pytest.fixture
def load(trainer, tmp_path, monkeypatch):  # noqa: F811
    formatted = []
    monkeypatch.setattr(
        tmod,
        "format_and_template_dataset",
        lambda dataset, **kwargs: {"dataset": dataset, "success": True},
    )

    def run(
        rows,
        evals = None,
        kind = "parquet",
        **options,
    ):
        trainer.training_progress.warnings = []
        result = trainer.load_and_format_dataset(
            None,
            local_datasets = [_save(tmp_path, f"train{len(formatted)}", rows, kind)],
            local_eval_datasets = [_save(tmp_path, f"eval{len(formatted)}", evals, kind)]
            if evals
            else None,
            eval_steps = 0.5 if evals else 0,
            **options,
        )
        formatted.append(result)
        if result is None:
            return None, None, trainer.training_progress.error
        info, held = result
        return info["dataset"], held, list(trainer.training_progress.warnings)

    return run


@pytest.mark.parametrize("kind", ["parquet", "jsonl", "csv"])
@pytest.mark.parametrize("grpo", [GRPO, None], ids = ["grpo", "sft"])
@pytest.mark.parametrize(
    "rows, right, column",
    [
        (_multirc(), ["20", "40"] * 2, "label"),
        (_wikiqa(), ["1 by water."] * 2, "label"),
    ],
    ids = ["multirc", "wikiqa"],
)
def test_only_right_answers_are_references(load, rows, right, column, grpo, kind):
    train, held, warnings = load(rows, rows[:4], kind, grpo = grpo)
    assert list(train["answer"]) == right
    assert list(held["answer"]) == right[: len(right) // 2]
    left = len(rows) - len(right)
    assert warnings == [
        f"Left out {left} of 8 training rows: column '{column}' does not mark their answer as right.",
        f"Left out {left // 2} of 4 evaluation rows: column '{column}' does not mark their answer as right.",
    ]


@pytest.mark.parametrize("grpo", [GRPO, None], ids = ["grpo", "sft"])
def test_no_right_answer_is_an_error_but_only_a_warning_for_the_evaluation(load, grpo):
    wrong = [row for row in _multirc() if not row["label"]]
    unlabelled = [{**row, "label": -1} for row in _multirc()]
    for rows in (wrong, unlabelled):
        train, _, error = load(rows, kind = "jsonl", grpo = grpo)
        assert train is None
        assert "marks no answer in the training data as right" in error
        train, held, warnings = load(_multirc(), rows, kind = "jsonl", grpo = grpo)
        assert len(train) == 4 and held is None
        assert "This run has no evaluation" in warnings[-1]


def test_a_bounded_run_fills_up_with_right_answers_and_a_range_does_not(load):
    rows = _multirc(6)
    assert len(load(rows, grpo = GRPO, max_train_rows = 10)[0]) == 10
    bounded = load(rows, grpo = GRPO, max_train_rows = 10)[0]
    assert set(bounded["answer"]) == {"20", "40"}
    ranged = load(rows, grpo = GRPO, dataset_slice_start = 0, dataset_slice_end = 2)[0]
    assert list(ranged["answer"]) == ["20"]


def test_columns_chosen_by_hand_keep_every_row(load):
    for options in (
        {"grpo": {**GRPO, "answer_column": "answer"}},
        {"grpo": {**GRPO, "prompt_column": "question"}},
        {"custom_format_mapping": {"question": "user", "answer": "assistant"}},
    ):
        train, _, (warning, *_) = load(_multirc(), **options)
        assert len(train) == 8
        assert "right in 4 of 8 training rows. They are used all the same" in warning
        assert "chose or confirmed the columns" in warning
    roles = {"question": "user", "answer": "user", "label": "assistant"}
    train, _, warnings = load(_multirc(), custom_format_mapping = roles)
    assert len(train) == 8 and not warnings


def test_a_stream_leaves_wrong_answers_out_too(load):
    train, _, warnings = load(_wikiqa(), dataset_streaming = True)
    assert [row["answer"] for row in train] == ["1 by water."] * 2
    assert len(warnings) == 1


_RIGHT = {"question": "What is 1 + 1?", "answer": "2"}
_ORDINARY = {
    "who wrote the answer": [
        {"question": f"q{i // 2}", "answer": str(i), "label": ["human", "model"][i % 2]}
        for i in range(8)
    ],
    "grades of a reply beside the reference": [
        {**_RIGHT, "response": str(i), "is_correct": i == 2} for i in range(8)
    ],
    "the same, where a few questions come back with another reference": [
        {"question": f"q{i}", "answer": "1", "response": "1", "is_correct": i % 2 == 0}
        for i in range(8)
    ]
    + [{"question": "q0", "answer": "2", "response": "1", "is_correct": False}],
    "one answer per question": [
        {"question": f"q{i}", "answer": str(i), "is_correct": i % 2 == 0} for i in range(8)
    ],
    "other grades": [{**row, "is_correct": 3 * row["is_correct"]} for row in _graded()],
    "nothing graded": [{"question": f"q{i}", "answer": str(i)} for i in range(8)],
}


@pytest.mark.parametrize("grpo", [GRPO, None], ids = ["grpo", "sft"])
@pytest.mark.parametrize("rows", _ORDINARY.values(), ids = _ORDINARY)
def test_ordinary_columns_with_such_names_leave_no_row_out(load, rows, grpo):
    train, held, warnings = load(rows, rows, kind = "jsonl", grpo = grpo)
    assert len(train) == len(held) == len(rows)
    assert not warnings


@pytest.mark.parametrize("grpo", [GRPO, None], ids = ["grpo", "sft"])
@pytest.mark.parametrize("more", [{}, {"paragraph": "Text.", "idx": 3}], ids = ["plain", "paragraph"])
def test_an_unknown_grade_of_candidate_answers_only_warns(load, grpo, more):
    train, _, (warning,) = load([{**more, **row} for row in _graded()], grpo = grpo)
    assert len(train) == 8
    assert "Column 'is_correct' is 0 or false in 6 of 8 training rows" in warning
    rows = [{**more, **_RIGHT, "answer": str(i), "label": i == 2} for i in range(8)]
    train, held, warnings = load(rows, rows[:1], kind = "jsonl", grpo = grpo)
    assert (len(train), len(held)) == (8, 1)
    assert "is 0 or false in 7 of 8 training rows" in warnings[0]


def _attempts(
    count = 4,
    key = "ground_truth",
    right = 1,
):
    return [
        {
            "question": f"What is {q} + 1?",
            "answer": f"It is {q + 1 + a}.",
            key: str(q + 1),
            "is_correct": a == 0,
        }
        for q in range(count)
        for a in range(0 if q < right else 1, 4)
    ]


@pytest.mark.parametrize("kind", ["parquet", "jsonl", "csv"])
@pytest.mark.parametrize("key", ["ground_truth", "expected_answer"])
def test_a_key_beside_graded_attempts_is_the_reference_and_keeps_every_row(load, key, kind):
    rows = _attempts(key = key)
    train, held, warnings = load(rows, rows[1:3], kind, grpo = GRPO)
    assert list(train["answer"]) == [row[key] for row in rows]
    assert list(held["answer"]) == ["1", "1"]
    assert not warnings
    bounded = load(rows, kind = kind, grpo = GRPO, max_train_rows = 5)[0]
    assert len(bounded) == 5 and not any("It is" in answer for answer in bounded["answer"])


def test_the_answer_column_chosen_by_hand_goes_before_the_key(load):
    rows = _attempts()
    train, held, _ = load(rows, rows, grpo = {**GRPO, "answer_column": "answer"})
    assert list(train["answer"]) == list(held["answer"]) == [row["answer"] for row in rows]
    # Only the prompt was chosen, so the reference is still found.
    train, _, warnings = load(rows, grpo = {**GRPO, "prompt_column": "question"})
    assert list(train["answer"]) == [row["ground_truth"] for row in rows] and not warnings


def test_a_key_that_is_empty_in_some_rows_is_not_used(load):
    for blank in ("", None):
        rows = _attempts(900, right = 3)
        rows[-1]["ground_truth"] = blank
        assert len(rows) > 2_000
        train, held, warnings = load(_attempts(), rows, kind = "jsonl", grpo = GRPO)
        assert set(train["answer"]) == {"1", "2", "3", "4"}
        assert list(held["answer"]) == ["It is 1.", "It is 2.", "It is 3."]
        train, _, warnings = load(rows, kind = "jsonl", grpo = GRPO)
        assert list(train["answer"]) == ["It is 1.", "It is 2.", "It is 3."]
        assert "Left out" in warnings[0]
    rows = [{**row, "ground_truth": None} for row in _graded()]
    train, _, (warning,) = load(rows, kind = "jsonl", grpo = GRPO)
    assert len(train) == 8 and "is 0 or false in 6 of 8" in warning


def _graded_replies(count = 40):
    return [
        {
            "question": f"What is half of {q}?",
            "answer": f"{q}/2",
            "ground_truth": "One half of it.",
            "response": "x",
            "is_correct": q % 3 == 0,
        }
        for q in range(1, count, 2)
    ]


@pytest.mark.parametrize("grpo", [GRPO, None], ids = ["grpo", "sft"])
def test_references_in_two_wordings_beside_a_graded_reply_only_warn(load, grpo):
    rows = _graded_replies()
    train, held, warnings = load(rows, rows, grpo = grpo)
    assert list(train["answer"]) == list(held["answer"]) == [row["answer"] for row in rows]
    if grpo is None:
        # With such columns fine-tuning does not take `answer` as the reply.
        assert not warnings
    else:
        assert "or set the answer column to 'ground_truth'" in warnings[0]


def test_right_attempts_late_in_the_file_still_prove_the_key(load):
    wrong = _attempts(900, right = 0)
    rows = [*wrong, *_attempts(3, right = 3)]
    assert len(wrong) > 2_000
    train, _, warnings = load(rows, grpo = GRPO)
    assert list(train["answer"]) == [row["ground_truth"] for row in rows] and not warnings
    train, _, (warning,) = load(wrong, grpo = GRPO)
    assert list(train["answer"]) == [row["answer"] for row in wrong]
    assert "set the answer column to 'ground_truth'" in warning


def test_a_run_that_started_before_the_check_resumes_on_the_same_rows(load, tmp_path):
    from core.training.dataset_bounds import (
        ROW_BOUND_MARKER_FILE,
        record_row_bound,
        resumes_ungraded_run,
    )

    assert not resumes_ungraded_run(None)
    checkpoint = tmp_path / "run" / "checkpoint-5"
    checkpoint.mkdir(parents = True)
    marker = checkpoint.parent / ROW_BOUND_MARKER_FILE
    assert resumes_ungraded_run(str(checkpoint))
    for text in ('{"max_train_rows": null, "seed": 1}', "[]", "no json"):
        marker.write_text(text, encoding = "utf-8")
        assert resumes_ungraded_run(str(checkpoint))
    for reads_grades in (False, True):
        record_row_bound(str(checkpoint), None, 1, reads_grades)
        assert resumes_ungraded_run(str(checkpoint)) is not reads_grades

    for rows, grpo in ((_multirc(), None), (_multirc(), GRPO), (_attempts(), GRPO)):
        train, held, warnings = load(rows, rows, grpo = grpo, resumes_ungraded_run = True)
        assert list(train["answer"]) == list(held["answer"]) == [row["answer"] for row in rows]
        assert len(warnings) == 2 and all("Start a new run" in text for text in warnings)


def test_a_stream_is_only_looked_at_when_it_has_a_grade():
    from datasets import IterableDataset
    from utils.datasets.graded_answers import keep_right_answers

    read = []

    def stream(rows):
        def generate():
            for row in rows:
                read.append(row)
                yield row

        return IterableDataset.from_generator(generate, features = Dataset.from_list(rows).features)

    plain = stream([{"question": "a", "answer": "b"}] * 5_000)
    assert keep_right_answers(plain, None, pytest.fail)[0] is plain
    assert not read
    graded = stream(_wikiqa(2_000))
    assert keep_right_answers(graded, None, pytest.fail, grpo = GRPO)[0] is graded
    assert not read
    keep_right_answers(graded, None, lambda message: None)
    assert len(read) < 2_500


def test_each_file_of_a_run_finds_its_own_reference(load):
    rows, plain = _attempts(), [{"question": "What is 2 + 2?", "answer": "4"}] * 2
    unkeyed = [{k: v for k, v in row.items() if k != "ground_truth"} for row in rows[:4]]
    renamed = _attempts(key = "expected_answer")
    keys = [row["ground_truth"] for row in rows]
    for train, evals, want in (
        (rows, plain, (keys, ["4", "4"])),
        (plain, rows, (["4", "4"], keys)),
        (rows, unkeyed, (keys, [row["answer"] for row in unkeyed])),
        (rows, renamed, (keys, keys)),
        (rows, [{**row, "ground_truth": None} for row in plain], (keys, ["4", "4"])),
        (rows, [{**row, "ground_truth": "5"} for row in plain], (keys, ["5", "5"])),
    ):
        data, held, _ = load(train, evals, kind = "jsonl", grpo = GRPO)
        assert (list(data["answer"]), list(held["answer"])) == want


@pytest.mark.parametrize("grpo", [GRPO, None], ids = ["grpo", "sft"])
def test_the_training_file_does_not_decide_what_the_evaluation_file_grades(load, grpo):
    replies = [{**_RIGHT, "response": str(i), "is_correct": i == 2} for i in range(8)]
    _, held, warnings = load(_attempts(), replies, grpo = grpo)
    assert list(held["answer"]) == ["2"] * 8
    assert not any("evaluation" in text for text in warnings)


def test_each_file_is_read_with_its_own_recipe(monkeypatch):
    from utils.datasets import recipe_columns
    from utils.datasets.graded_answers import keep_right_answers

    recipes = {
        "answers": {"question": "user", "answer": "assistant"},
        "replies": {"question": "user", "response": "assistant"},
    }
    monkeypatch.setattr(
        recipe_columns,
        "run_mapping",
        lambda files, rows, trained = None: recipes.get(files and files[0]) or trained,
    )
    rows = Dataset.from_list([{**row, "response": "x"} for row in _wikiqa()])
    for files, left in (
        ((["answers"], ["replies"]), (2, 8)),
        ((["replies"], ["answers"]), (8, 2)),
        ((["answers"], None), (2, 2)),
    ):
        kept = keep_right_answers(rows, rows, print, sources = files[0], eval_sources = files[1])
        assert tuple(map(len, kept[:2])) == left


@pytest.mark.parametrize("options", [{}, {"dataset_streaming": True}], ids = ["file", "stream"])
def test_fine_tuning_leaves_attempts_marked_as_wrong_out(load, options):
    train, _, (warning,) = load(_attempts(), **options)
    assert [row["answer"] for row in train] == ["It is 1."]
    assert "'is_correct'" in warning


@pytest.mark.parametrize(
    "rows",
    [
        [
            {"question": f"q{i}", "answer": "7", "ground_truth": "7.0", "is_correct": i % 2 == 0}
            for i in range(8)
        ],
        [
            {**_RIGHT, "ground_truth": "One more is two.", "reply": "x", "is_correct": i % 2 == 0}
            for i in range(8)
        ],
        [
            {**_RIGHT, "answer": f"{2 + i}.0", "ground_truth": str(2 + i), "is_correct": i % 2 == 0}
            for i in range(8)
        ],
    ],
    ids = ["wrong ones agree with the key", "one answer with both grades", "other forms of the key"],
)
def test_a_grade_of_another_column_changes_nothing(load, rows):
    for grpo in (GRPO, None):
        train, held, warnings = load(rows, rows, grpo = grpo)
        assert list(train["answer"]) == list(held["answer"]) == [row["answer"] for row in rows]
        assert not warnings


def test_training_that_does_not_read_the_answers_keeps_every_row(load):
    assert len(load(_multirc(), grpo = {"rewards": [{"type": "xml_format"}]})[0]) == 8
    unpaid = {"rewards": [{"type": "exact_match", "weight": 0.0}, {"type": "xml_format"}]}
    assert len(load(_multirc(), grpo = unpaid)[0]) == 8
    chat = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    chats = [{**row, "messages": chat} for row in _multirc()]
    assert len(load(chats)[0]) == 8
    train, held, warnings = load(_multirc(), chats)
    assert (len(train), len(held), len(warnings)) == (4, 8, 1)
    other = [{**_RIGHT, "label": 0}] * 3
    train, held, _ = load(_wikiqa(), other, grpo = GRPO)
    assert (len(train), len(held)) == (2, 3)
    train, _, _ = load(_multirc(), preference = {"method": "kto"})
    assert list(train["label"]) == [False, True] * 4


@pytest.mark.parametrize("bound", [None, 3])
def test_the_mac_trainer_leaves_the_same_rows_out(bound):
    from core.training import worker

    body = ast.parse(textwrap.dedent(inspect.getsource(worker._run_mlx_training))).body[0].body
    parts = [
        node
        for node in body
        if getattr(node, "name", None) in ("_on_bound", "_slice", "_right_answers")
        or ast.unparse(node).startswith(("dataset = _slice(", "mlx_kept_row_fraction = "))
    ]
    assert len(parts) == 5
    names = ("dataset", "eval_dataset", "eval_enabled")
    done = ast.parse(f"return {', '.join(names)}").body
    function = ast.parse(f"def run({', '.join(names)}): pass").body[0]
    function.body = [*parts, *done]
    sent = []
    scope = {
        **vars(worker),
        "config": {"format_type": "auto"},
        "slice_start": None,
        "slice_end": None,
        "dataset_streaming": False,
        "mlx_split_names_rows": False,
        "mlx_max_train_rows": bound,
        "mlx_max_train_rows_seed": 3407,
        "mlx_raw_text_mode": False,
        "resume_from_checkpoint": None,
        "is_vlm": False,
        "is_dataset_audio": False,
        "_send": lambda kind, **values: sent.append((kind, values)),
    }
    exec(compile(ast.Module([function], []), "<mlx>", "exec"), scope)

    rows = Dataset.from_list(_multirc())
    train, held, evaluates = scope["run"](rows, rows, True)
    assert set(train["answer"]) == {"20", "40"}
    assert (len(train), len(held), evaluates) == (bound or 4, 4, True)
    assert [kind for kind, _ in sent].count("warning") == 2
    train, held, evaluates = scope["run"](rows, rows.select([0]), True)
    assert (len(train), held, evaluates) == (bound or 4, None, False)
