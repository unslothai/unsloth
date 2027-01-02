# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Question datasets with one candidate answer per row and a column that says whether it is right."""

from functools import partial
from itertools import islice
from typing import Any, Callable, Iterable, Optional

from .iterable import is_streaming_dataset
from .raw_text import resolve_column_names

_PASSAGES = ("context", "passage", "article", "paragraph", "document")
_SAMPLE_ROWS = 10_000
_KEY_ROWS = 2_000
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


def _key_column(rows: list) -> Optional[str]:
    for name in _KEYS:
        if sum(map(bool, (_key_text(row.get(name), name) for row in rows))) * 2 > len(rows):
            return name
    return None


def _key_text(cell: Any, key: str) -> str:
    from core.training.grpo import _answer_text, _AutoReference
    return _answer_text(cell, _AutoReference(key)).strip()


def _matches_key(rows: list, key: str, names: Optional[list]) -> dict:
    """For right and for wrong answers, the share that agrees with the key; no entry without such rows."""
    from core.training.grpo import _answer_text, build_reward_functions

    rewards, _ = build_reward_functions([{"type": "numeric_match"}, {"type": "exact_match"}])
    shares = {}
    for grade in (True, False):
        found = [row for row in rows if _grade(row["is_correct"], names) is grade]
        answers = [_answer_text(row["answer"]) for row in found]
        keys = [_key_text(row[key], key) for row in found]
        paid = [reward(completions = answers, answer = keys) for reward in rewards]
        if found:
            shares[grade] = sum(map(any, zip(*paid))) / len(found)
    return shares


def _sample(dataset, columns: set, names: Iterable[str]) -> list:
    if is_streaming_dataset(dataset):
        return list(islice(iter(dataset), _KEY_ROWS))
    used = [c for c in columns if c in {"answer", "label", "is_correct", *_KEYS, *names}]
    rows = dataset.select(range(min(len(dataset), _SAMPLE_ROWS))).select_columns(used)
    return rows.with_format(None).to_list()


def key_beside_attempts(dataset, prompt: Iterable[str] = ("question",)) -> Optional[str]:
    """The column with the reference answer, when `answer` is a model's attempt that `is_correct` grades."""
    columns = set(resolve_column_names(dataset))
    if not {"answer", "is_correct"} <= columns or not columns & set(_KEYS) - set(prompt):
        return None
    rows = _sample(dataset, columns, prompt)
    names = _class_names(dataset, "is_correct")
    key = _key_column(rows)
    if key is None or key in prompt or all(_grade(r["is_correct"], names) is None for r in rows):
        return None
    clear, both = _rows_by_grade(rows, prompt, "is_correct", names)
    # Wrong answers that agree with the key are references too: the grade is about another column.
    about_another = both > clear or _matches_key(rows[:_KEY_ROWS], key, names).get(False, 0) > 0.5
    return None if about_another else key


def evaluation_answer_column(dataset, eval_dataset, trained: Optional[str], prompt, grpo: dict):
    """Of a training and an evaluation file, each can be a plain one or one with graded attempts."""
    from core.training.grpo import _AutoReference

    columns = resolve_column_names(eval_dataset)
    if (
        trained not in ("answer", *_KEYS)
        or grpo.get("answer_column")
        or not _rewards_answers(grpo)
        or "answer" not in dataset.column_names
        or (trained in _KEYS and trained in columns)
    ):
        return trained
    key = key_beside_attempts(eval_dataset, prompt if isinstance(prompt, tuple) else (prompt,))
    if key:
        return _AutoReference(key)
    return "answer" if "answer" in columns else trained


def graded_answer_column(dataset) -> tuple[Optional[str], bool]:
    """The column and whether it surely grades the answer: an unknown `label` can also say who wrote it."""
    columns = set(resolve_column_names(dataset))
    found = [c for c in ("is_correct", "label") if c in columns]
    if not found or not {"question", "answer"} <= columns:
        return None, False
    prompt = [c for c in ("question", *_PASSAGES) if c in columns]
    rows = _sample(dataset, columns, [*prompt, "idx"])
    if rows and "label" in found and _is_known_form(columns, rows, _class_names(dataset, "label")):
        return "label", True
    for column in found:
        names = _class_names(dataset, column)
        key = _key_column(rows) if column == "is_correct" else None
        shares = _matches_key(rows[:_KEY_ROWS], key, names) if key else {}
        if shares.get(False, 0) > 0.5:
            # As in `key_beside_attempts`: these answers are references, whatever their grade.
            continue
        clear, _ = _rows_by_grade(rows, prompt, column, names)
        # Most questions can have only wrong attempts; then the key shows that the grade is about them.
        if 2 * clear > len(rows) or (False in shares and shares.get(True, 0) > 0.5):
            return column, column == "is_correct"
    return None, False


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


def _right_rows(dataset, column: str, split: str, sure: bool, chosen: bool, warn: Callable):
    names = _class_names(dataset, column)
    keep = None
    if is_streaming_dataset(dataset):
        count = f"{split} rows"
    else:
        cells = dataset.select_columns([column]).with_format(None)[:][column]
        keep = [
            i
            for i, c in enumerate(cells)
            if _is_right(c, names) or not sure and _grade(c, names) is None
        ]
        if len(keep) == len(dataset):
            return dataset
        count = f"{len(dataset) - len(keep):,} of {len(dataset):,} {split} rows"
    if not sure:
        warn(
            f"Column '{column}' is 0 or false in {count}. If that means a wrong answer, remove these rows from "
            "the dataset: every answer is used as a right one."
        )
        return dataset
    if chosen:
        warn(
            f"Column '{column}' does not mark the answer as right in {count}. They are used all the same, "
            "because the columns were chosen by hand. Remove them from the dataset if the model must not "
            "learn these answers."
            if keep is not None
            else f"Column '{column}' says which answers are right, but all {count} are used, because the "
            "columns were chosen by hand."
        )
        return dataset
    if keep is None:
        warn(f"Left out the {count} whose answer is not marked as right in column '{column}'.")
        return dataset.filter(partial(_is_right, names = names), input_columns = [column])
    if keep:
        warn(f"Left out {count}: column '{column}' does not mark their answer as right.")
    return dataset.select(keep)


def _with_key_or_right(dataset, key: str, split: str, warn: Callable):
    """The key is the reference, so an attempt marked as wrong only matters where the key is empty."""
    names = _class_names(dataset, "is_correct")
    cells = dataset.select_columns([key, "is_correct"]).with_format(None)[:]
    keep = [
        i
        for i, (cell, grade) in enumerate(zip(cells[key], cells["is_correct"]))
        if _key_text(cell, key) or _is_right(grade, names)
    ]
    if len(keep) == len(dataset):
        return dataset
    warn(
        f"Left out {len(dataset) - len(keep):,} of {len(dataset):,} {split} rows: '{key}' is empty, and "
        "column 'is_correct' does not mark their answer as right."
    )
    return dataset.select(keep)


def keep_right_answers(
    dataset,
    eval_dataset,
    warn: Callable[[str], None],
    grpo: Optional[dict] = None,
    mapping: Optional[dict] = None,
    sources: Optional[list] = None,
    format_type: str = "auto",
):
    """Both datasets without the rows whose answer is marked as wrong: they would be trained or rewarded
    as the right one. Columns that the user chose keep every row, with a warning, and so does GRPO when the
    dataset has the reference in a column of its own (`key_beside_attempts`)."""
    chosen = bool(
        mapping if grpo is None else grpo.get("prompt_column") or grpo.get("answer_column")
    )

    def graded(rows):
        column, sure = graded_answer_column(rows)
        if not column:
            return None, False
        if grpo is None:
            reads = _trains_answers(rows, column, mapping, sources, format_type)
        else:
            reads = _prompt_of(rows, grpo) == "question" and (
                grpo.get("answer_column") in (None, "", "answer") and _rewards_answers(grpo)
            )
        return (column, sure) if reads else (None, False)

    def key_of(rows):
        if grpo is None or grpo.get("answer_column") or is_streaming_dataset(rows):
            return None
        prompt = _prompt_of(rows, grpo)
        return key_beside_attempts(rows, (prompt,)) if prompt and _rewards_answers(grpo) else None

    def is_empty(rows):
        return not is_streaming_dataset(rows) and not len(rows)

    key = key_of(dataset)
    column, sure = ("is_correct", True) if key else graded(dataset)
    if key:
        dataset = _with_key_or_right(dataset, key, "training", warn)
    elif column:
        dataset = _right_rows(dataset, column, "training", sure, chosen, warn)
        if is_empty(dataset):
            raise ValueError(
                f"Column '{column}' marks no answer in the training data as right, so no row is left to "
                "train on. Use a split with right answers, or choose the columns by hand to use every row."
            )
    if eval_dataset is not None:
        # A few evaluation rows cannot show what the column grades, so the training rows decide.
        names = set(resolve_column_names(eval_dataset))
        same = column and {"question", "answer", column} <= names
        eval_key = key if key in names and "is_correct" in names else key_of(eval_dataset)
        eval_column, eval_sure = (column, sure) if same else graded(eval_dataset)
        if eval_key:
            eval_dataset = _with_key_or_right(eval_dataset, eval_key, "evaluation", warn)
        elif eval_column:
            eval_dataset = _right_rows(
                eval_dataset, eval_column, "evaluation", eval_sure, chosen, warn
            )
            if is_empty(eval_dataset):
                warn(
                    f"This run has no evaluation: column '{eval_column}' marks no answer in the evaluation "
                    "data as right."
                )
                eval_dataset = None
    return dataset, eval_dataset
