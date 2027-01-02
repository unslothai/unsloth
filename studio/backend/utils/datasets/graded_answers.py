# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Question datasets with one candidate answer per row and a column that says whether it is right."""

from functools import partial
from itertools import islice
from typing import Any, Callable, Iterable, Optional

from .iterable import is_streaming_dataset
from .raw_text import resolve_column_names

_PASSAGES = ("context", "passage", "article", "paragraph", "document")
_SAMPLE_ROWS = 2_000
# Beside a graded attempt in `answer`, one of these holds the reference answer.
_KEYS = ("ground_truth", "expected_answer")


def _grade(cell: Any, names: Optional[list] = None) -> Optional[bool]:
    """None is neither, such as the -1 of a test split without labels."""
    if names and isinstance(cell, int) and 0 <= cell < len(names):
        cell = names[cell]
    grades = {"true": True, "1": True, "1.0": True, "false": False, "0": False, "0.0": False}
    return grades.get(str(cell).strip().lower())


def _is_right(cell: Any, names: Optional[list] = None) -> bool:
    return _grade(cell, names) is True


def _class_names(dataset, column: str) -> Optional[list]:
    return getattr((getattr(dataset, "features", None) or {}).get(column), "names", None)


def _is_known_form(columns: set, rows: list, names: Optional[list]) -> bool:
    """MultiRC and WikiQA, where `label` grades the answer."""
    multirc = "paragraph" in columns and "'answer':" in str(rows[0].get("idx")).replace('"', "'")
    if not multirc and not {"question_id", "document_title"} <= columns:
        return False
    return all(
        _grade(row["label"], names) is not None
        or str(row["label"]).strip() in ("-1", "-1.0", "", "None")
        for row in rows
    )


def _rows_by_grade(rows: list, prompt: Iterable[str], column: str, names: Optional[list]) -> tuple:
    """How many rows ask a question with right and wrong answers, and how many of a question that has
    one answer with both grades: then the grade is about something else, such as a reply beside it."""
    questions: dict = {}
    for row in rows:
        answers = questions.setdefault(tuple(str(row.get(c)) for c in prompt), [])
        answers.append((str(row["answer"]), _grade(row[column], names)))
    clear = both = 0
    for answers in questions.values():
        right = {text for text, grade in answers if grade is True}
        wrong = {text for text, grade in answers if grade is False}
        if right & wrong:
            both += len(answers)
        elif right and wrong:
            clear += len(answers)
    return clear, both


def _key_text(cell: Any, key: str) -> str:
    from core.training.grpo import _answer_text, _AutoReference
    return _answer_text(cell, _AutoReference(key)).strip()


def _share_like_key(rows: list, key: str) -> float:
    from core.training.grpo import _answer_text, build_reward_functions

    rewards, _ = build_reward_functions([{"type": "numeric_match"}, {"type": "exact_match"}])
    answers = [_answer_text(row["answer"]) for row in rows]
    keys = [_key_text(row[key], key) for row in rows]
    paid = [reward(completions = answers, answer = keys) for reward in rewards]
    return sum(map(any, zip(*paid))) / len(rows)


def _rows(
    dataset,
    columns: Iterable[str],
    indices = None,
) -> list:
    if is_streaming_dataset(dataset):
        return list(islice(iter(dataset), _SAMPLE_ROWS))
    if indices is None:
        indices = range(min(len(dataset), _SAMPLE_ROWS))
    return dataset.select(indices).select_columns(list(columns)).with_format(None).to_list()


def _cells(dataset, column: str) -> list:
    return dataset.select_columns([column]).with_format(None)[:][column]


def _both_grades(dataset, head: list, key: str, names: Optional[list]) -> tuple[list, list]:
    """Right and wrong rows from the whole file: its first rows can all be wrong ones."""
    if is_streaming_dataset(dataset):
        return tuple(
            [r for r in head if _grade(r["is_correct"], names) is g] for g in (True, False)
        )
    grades = [_grade(cell, names) for cell in _cells(dataset, "is_correct")]
    picked = (
        islice((i for i, g in enumerate(grades) if g is want), 1_000) for want in (True, False)
    )
    return tuple(_rows(dataset, ("answer", key), list(indices)) for indices in picked)


def graded_answer_column(dataset) -> tuple[Optional[str], bool, Optional[str]]:
    """The column, whether it surely grades `answer`, and the column with the reference beside it.

    `is_correct` can also grade a reply in another column, and `label` say who wrote the answer."""
    columns = set(resolve_column_names(dataset))
    found = [c for c in ("is_correct", "label") if c in columns]
    if not found or not {"question", "answer"} <= columns:
        return None, False, None
    prompt = [c for c in ("question", *_PASSAGES) if c in columns]
    head = _rows(dataset, columns & {"answer", "idx", *found, *_KEYS, *prompt})
    if head and "label" in found and _is_known_form(columns, head, _class_names(dataset, "label")):
        return "label", True, None
    for column in found:
        names = _class_names(dataset, column)
        clear, both = _rows_by_grade(head, prompt, column, names)
        key = next(
            (k for k in _KEYS if k in columns and all(_key_text(r[k], k) for r in head)), None
        )
        if column != "is_correct" or not key:
            if 2 * clear > len(head):
                return column, False, None
            continue
        right, wrong = _both_grades(dataset, head, key, names)
        # Wrong answers that agree with the key are references too: the grade is about another column.
        if not wrong or both > clear or (share := _share_like_key(wrong, key)) > 0.5:
            continue
        return column, bool(right) and _share_like_key(right, key) - share > 0.5, key
    return None, False, None


def evaluation_answer_column(columns: Iterable[str], trained: Optional[str], keys: tuple):
    """Of a training and an evaluation file, each can be a plain one or one with graded attempts."""
    key, eval_key = keys
    if eval_key and trained in ("answer", *_KEYS):
        return eval_key
    return "answer" if key and key not in columns and "answer" in columns else trained


def _trains_answers(dataset, column: str, mapping, sources, format_type) -> bool:
    """Whether fine-tuning takes `answer` as the reply to `question`."""
    from .dataset_utils import _TO_CHATML
    from .format_detection import detect_custom_format_heuristic, detect_dataset_format
    from .recipe_columns import run_mapping

    if not mapping and format_type == "auto":
        mapping = run_mapping(sources, dataset)
    if not mapping and detect_dataset_format(dataset)["format"] == "unknown":
        mapping = detect_custom_format_heuristic(dataset)
    roles = {name: _TO_CHATML.get(str(role)) for name, role in (mapping or {}).items()}
    return (roles.get("question"), roles.get("answer")) == ("user", "assistant") and (
        column not in roles
    )


def _prompt_of(dataset, grpo: dict) -> Optional[str]:
    from core.training.grpo import _default_prompt_column
    return grpo.get("prompt_column") or _default_prompt_column(resolve_column_names(dataset))


def _rewards_answers(grpo: dict) -> bool:
    from core.training.grpo import needs_answer_column
    return needs_answer_column(
        r for r in grpo.get("rewards") or () if float(r.get("weight", 1)) != 0
    )


def _right_rows(dataset, split: str, graded: tuple, kept_because: str, grpo: bool, warn: Callable):
    column, sure, key = graded
    names = _class_names(dataset, column)
    keep = None
    count = f"{split} rows"
    if not is_streaming_dataset(dataset):
        keep = [
            i
            for i, c in enumerate(_cells(dataset, column))
            if _is_right(c, names) or not sure and _grade(c, names) is None
        ]
        if len(keep) == len(dataset):
            return dataset
        count = f"{len(dataset) - len(keep):,} of {len(dataset):,} {split} rows"
    if not sure:
        other = f", or set the answer column to '{key}'" if grpo and key else ""
        warn(
            f"Column '{column}' is 0 or false in {count}. If that means a wrong answer, remove these rows from "
            f"the dataset{other}: every answer is used as a right one."
        )
        return dataset
    if kept_because:
        where = f"in {count}" if keep is not None else f"in some {count}"
        warn(f"Column '{column}' does not mark the answer as right {where}. {kept_because}")
        return dataset
    if keep is None:
        warn(f"Left out the {count} whose answer is not marked as right in column '{column}'.")
        return dataset.filter(partial(_is_right, names = names), input_columns = [column])
    if keep:
        warn(f"Left out {count}: column '{column}' does not mark their answer as right.")
    return dataset.select(keep)


def keep_right_answers(
    dataset,
    eval_dataset,
    warn: Callable[[str], None],
    grpo: Optional[dict] = None,
    mapping: Optional[dict] = None,
    sources: Optional[list] = None,
    format_type: str = "auto",
    resumes_older_run: bool = False,
):
    """Both datasets without the rows whose answer is marked as wrong: they would be trained or rewarded
    as the right one. Columns that the user chose keep every row, with a warning. So does GRPO when the
    dataset has the reference in a column of its own; the third value names it for each dataset."""
    if grpo is not None and is_streaming_dataset(dataset):
        return dataset, eval_dataset, (None, None)
    kept_because = ""
    if resumes_older_run:
        kept_because = (
            "This run started before Studio looked at that column, so it goes on with the same rows and "
            "answers. Start a new run to train without the wrong ones."
        )
    elif mapping if grpo is None else grpo.get("prompt_column") or grpo.get("answer_column"):
        kept_because = (
            "They are used all the same, because you chose or confirmed the columns of this run. Remove these "
            "rows from the dataset if the model must not learn their answers."
        )

    def graded(rows):
        column, sure, key = graded_answer_column(rows)
        if not column:
            return None, False, None
        if grpo is None:
            reads = _trains_answers(rows, column, mapping, sources, format_type)
        else:
            reads = _prompt_of(rows, grpo) == "question" and (
                grpo.get("answer_column") in (None, "", "answer") and _rewards_answers(grpo)
            )
        return (column, sure, key) if reads else (None, False, None)

    compares = grpo is not None and not grpo.get("answer_column") and not resumes_older_run

    def right(rows, split, found):
        column, sure, key = found
        if compares and sure and key:
            from core.training.grpo import _AutoReference
            return rows, _AutoReference(key)
        if column:
            rows = _right_rows(rows, split, found, kept_because, grpo is not None, warn)
        return rows, None

    found = graded(dataset)
    dataset, key = right(dataset, "training", found)
    if found[0] and not is_streaming_dataset(dataset) and not len(dataset):
        raise ValueError(
            f"Column '{found[0]}' marks no answer in the training data as right, so no row is left to "
            "train on. Use a split with right answers, or choose the columns by hand to use every row."
        )
    eval_key = None
    if eval_dataset is not None:
        # A few evaluation rows cannot show what the column grades, so the training rows decide.
        names = set(resolve_column_names(eval_dataset)) if found[0] else set()
        if {"question", "answer", found[0]} <= names:
            found = (*found[:2], found[2] if found[2] in names else None)
        else:
            found = graded(eval_dataset)
        eval_dataset, eval_key = right(eval_dataset, "evaluation", found)
        if found[0] and not is_streaming_dataset(eval_dataset) and not len(eval_dataset):
            warn(
                f"This run has no evaluation: column '{found[0]}' marks no answer in the evaluation "
                "data as right."
            )
            eval_dataset = None
    return dataset, eval_dataset, (key, eval_key)
