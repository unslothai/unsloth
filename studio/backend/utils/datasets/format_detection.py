# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import re
from itertools import islice
from typing import Optional

from .cells import (
    _NA_CELLS,
    cell_text,
    letter_names_option,
    letter_needs_options,
    reading_columns,
    typed_csv_columns,
    wrapped_messages,
)
from .chat_media import chat_media, first_media_row
from .raw_text import resolve_column_names
from .vlm_processing import INSTRUCTION_COLUMNS


def _keyword_in_column(keyword: str, col_name: str) -> bool:
    return re.search(r"\b" + re.escape(keyword) + r"\b", col_name, re.IGNORECASE) is not None


def _keyword_in_column_part(keyword: str, col_name: str) -> bool:
    """Like _keyword_in_column, but an underscore also separates words, so 'long_caption' matches."""
    pattern = r"(?<![^\W_])" + re.escape(keyword) + r"(?![^\W_])"
    return re.search(pattern, col_name, re.IGNORECASE) is not None


CONVERSATION_COLUMNS = ("messages", "conversations", "texts")
_CHATML_KEYS = frozenset({"role", "content"})
_SHAREGPT_KEYS = frozenset({"from", "value"})
PAIR_KEYS = frozenset({"user", "assistant"})
_MODEL_IMAGE_TOKEN = re.compile(
    r"<\|image(_pad|_start)?\|>|<start_of_image>|<image_soft_token>|<IMG_CONTEXT>|\[IMG\]"
)
_TRACE_SUFFIXES = ("__trace", "_trace")
_PLAIN_TEXT_SAMPLE_ROWS = 10


def _sample_dataset_rows(dataset, limit: int = 100) -> list[dict]:
    try:
        total = min(len(dataset), limit)
        return [dataset[index] for index in range(total)]
    except Exception:
        rows = []
        try:
            for index, row in enumerate(dataset):
                if index >= limit:
                    break
                rows.append(row)
        except Exception:
            return []
        return rows


def _get_dataset_column_names(dataset, sample: dict) -> list[str]:
    column_names = getattr(dataset, "column_names", None)
    if isinstance(column_names, list):
        return [str(column) for column in column_names]
    return [str(column) for column in sample.keys()]


def _is_trace_conversation_name(column_name: str) -> bool:
    return column_name.lower().endswith(_TRACE_SUFFIXES)


def _inspect_conversation_column(
    rows: list[dict],
    column_name: str,
    unwrap: bool = False,
) -> dict | None:
    turn_keys: set[str] = set()
    has_chatml = False
    has_sharegpt = False

    for row in rows:
        if not isinstance(row, dict) or column_name not in row:
            continue
        chat_data = wrapped_messages(row[column_name]) if unwrap else row[column_name]
        if not isinstance(chat_data, list) or len(chat_data) == 0:
            continue
        for turn in chat_data:
            if not isinstance(turn, dict):
                continue
            keys = {str(key) for key in turn.keys()}
            turn_keys.update(keys)
            if _SHAREGPT_KEYS.issubset(keys):
                has_sharegpt = True
            if _CHATML_KEYS.issubset(keys):
                has_chatml = True

    if has_sharegpt:
        return {
            "format": "sharegpt",
            "chat_column": column_name,
            "needs_standardization": True,
            "sample_keys": sorted(turn_keys),
        }
    if has_chatml:
        return {
            "format": "chatml",
            "chat_column": column_name,
            "needs_standardization": False,
            "sample_keys": sorted(turn_keys),
        }
    if turn_keys:
        return {
            "format": "unknown",
            "chat_column": column_name,
            "needs_standardization": None,
            "sample_keys": sorted(turn_keys),
        }
    return None


# Turns that never hold an answer; an unknown role may be one.
_ASKING_ROLES = frozenset({"user", "human", "input", "system", "developer"})


def _column_roles(rows, column_name) -> set[str]:
    """Roles over all rows; empty if a row holds something other than a chat."""
    roles = set()
    for row in rows:
        turns = wrapped_messages(row.get(column_name)) if isinstance(row, dict) else None
        if turns is None:
            continue
        if not isinstance(turns, list) or not all(isinstance(turn, dict) for turn in turns):
            return set()
        roles.update(str(turn.get("role") or turn.get("from")).strip().lower() for turn in turns)
    return roles


def _is_question_column(rows, column_name) -> bool:
    """Chats without an answer: the question side of a row, not a chat to train on."""
    roles = _column_roles(rows, column_name)
    return bool(roles) and roles <= _ASKING_ROLES


def _has_message_prompt_completion(
    rows: list[dict],
    column_names: list[str],
    unwrap: bool = False,
) -> bool:
    if not {"prompt", "completion"} <= set(column_names):
        return False
    for column_name in ("prompt", "completion"):
        inspected = _inspect_conversation_column(rows, column_name, unwrap)
        if inspected and inspected["format"] in {"sharegpt", "chatml"}:
            return True
    return False


def has_message_prompt_completion(dataset) -> bool:
    rows = _sample_dataset_rows(dataset)
    return bool(rows) and _has_message_prompt_completion(
        rows, _get_dataset_column_names(dataset, rows[0]), unwrap = True
    )


def without_columns_read_before_text(dataset, answers_only):
    """Drop the prompt/completion pair that SFT trainers read before "text", unless masking and every prompt is
    a chat (which tells the answer from the history). `messages` always stays, or TRL adds a second BOS."""
    if dataset is None:
        return dataset
    columns = resolve_column_names(dataset)
    if "text" not in columns or "input_ids" in columns:
        return dataset
    if answers_only and {"prompt", "completion"} <= set(columns):
        prompts = [row.get("prompt") for row in _sample_dataset_rows(dataset)]
        if prompts and all(isinstance(p, list) and p and isinstance(p[0], dict) for p in prompts):
            return dataset
    unused = [c for c in ("prompt", "completion", "chosen", "rejected") if c in columns]
    return dataset.remove_columns(unused) if unused else dataset


def _detect_conversation_column(
    rows: list[dict],
    column_names: list[str],
    unwrap: bool = False,
) -> dict | None:
    column_name_set = set(column_names)
    if _has_message_prompt_completion(rows, column_names, unwrap):
        return None

    unknown_exact = None
    questions = []
    for column_name in CONVERSATION_COLUMNS:
        if column_name not in column_name_set:
            continue
        inspected = _inspect_conversation_column(rows, column_name, unwrap)
        if inspected and inspected["format"] in {"sharegpt", "chatml"}:
            if not _is_question_column(rows, column_name):
                return inspected
            questions.append(inspected)
            continue
        if inspected and unknown_exact is None:
            unknown_exact = inspected

    structural_candidates = []
    for column_name in column_names:
        if column_name in CONVERSATION_COLUMNS:
            continue
        inspected = _inspect_conversation_column(rows, column_name, unwrap)
        if inspected and inspected["format"] in {"sharegpt", "chatml"}:
            asks = _is_question_column(rows, column_name)
            (questions if asks else structural_candidates).append(inspected)

    trace_candidates = [
        candidate
        for candidate in structural_candidates
        if _is_trace_conversation_name(candidate["chat_column"])
    ]
    if len(trace_candidates) == 1:
        return trace_candidates[0]
    if len(trace_candidates) > 1:
        return unknown_exact
    if not questions and len(structural_candidates) == 1:
        return structural_candidates[0]
    if questions:
        exact = [q for q in questions if q["chat_column"] in CONVERSATION_COLUMNS]
        found = exact[:1] or (questions if not structural_candidates else [])
        if len(structural_candidates) == 1:
            # A reply without its question is the other half of the row, not the chat.
            if _column_roles(rows, structural_candidates[0]["chat_column"]) & _ASKING_ROLES:
                found = structural_candidates
        if len(found) == 1:
            return {**found[0], "columns_first": True}
    if unknown_exact is not None:
        return unknown_exact
    return None


def is_plain_text_dataset(dataset) -> bool:
    """One string column, any name; blank and null cells are skipped unless typed CSV columns exist."""
    column_names = getattr(dataset, "column_names", None)
    if column_names is not None and len(list(column_names)) != 1:
        return False
    has_text = False
    for row in _sample_dataset_rows(dataset, limit = _PLAIN_TEXT_SAMPLE_ROWS):
        if not isinstance(row, dict) or len(row) != 1:
            return False
        col_name, value = next(iter(row.items()))
        if value is not None and not isinstance(value, str):
            return False
        text = (value or "").strip()
        if not text:
            if typed_csv_columns(dataset):
                return False
            continue
        if (
            _is_image_value(value)
            or text.lower().endswith(_AUDIO_EXTENSIONS)
            or (_is_video_value(value) and not _is_prose_cell(col_name, value))
        ):
            return False
        has_text = True
    return has_text


def detect_dataset_format(dataset):
    sample_rows = _sample_dataset_rows(dataset)
    if not sample_rows:
        return {
            "format": "unknown",
            "chat_column": None,
            "needs_standardization": None,
            "sample_keys": [],
        }

    column_names = _get_dataset_column_names(dataset, sample_rows[0])
    column_name_set = set(column_names)

    alpaca_columns = {"instruction", "output"}
    if alpaca_columns.issubset(column_name_set):
        return {
            "format": "alpaca",
            "chat_column": None,
            "needs_standardization": False,
            "sample_keys": [],
        }

    conversation = _detect_conversation_column(sample_rows, column_names)
    if conversation is None or conversation["format"] == "unknown":
        # A chat wrapped in a one-field object counts only when no plain chat column does.
        wrapped = _detect_conversation_column(sample_rows, column_names, unwrap = True)
        if wrapped and wrapped["format"] != "unknown":
            conversation = wrapped
    if conversation:
        # Every label of a chat without an answer is masked, so another column with the answer goes first.
        if conversation.pop("columns_first", False) and detect_custom_format_heuristic(dataset):
            conversation = None
    if conversation:
        return conversation

    return {
        "format": "unknown",
        "chat_column": None,
        "needs_standardization": None,
        "sample_keys": [],
    }


_OPTION_COLUMN = re.compile(
    r"(?i)(?:(choice|option|opt|op|alternative|candidate|ending|answer|ans|solution|sol)s?[ _-]?(\d|[a-z])|([a-z]))"
)
_OPTION_ANSWERS = ("label", "answer", "target", "correct", "correct_answer", "answerkey", "gold")


def option_columns(columns) -> tuple[str, ...]:
    groups = {}
    for column in columns:
        if match := _OPTION_COLUMN.fullmatch(column):
            stem, end, letter = match.groups()
            mark = end or letter
            index = int(mark) if mark.isdecimal() else ord(mark.lower()) - ord("a")
            groups.setdefault(((stem or "").lower(), mark.isdecimal()), []).append((index, column))
    found = []
    for (_, numbered), group in groups.items():
        indices = sorted(index for index, _ in group)
        start = indices[0]
        if (
            len(group) > 1
            and start <= numbered
            and indices == list(range(start, start + len(group)))
        ):
            found.append(tuple(column for _, column in sorted(group)))
    return found[0] if len(found) == 1 else ()


def _answer_names_option(rows, options) -> bool:
    from core.training.grpo import mostly_solved
    for column, value in rows[0].items():
        if column.lower() in _OPTION_ANSWERS and column not in options:
            known = [row for row in rows if row[column] not in (None, "")]
            if mostly_solved(([row[o] for o in options], row[column]) for row in known):
                return False
            name = str(value).strip().upper()
            if name.isdecimal():
                return int(name) <= len(options)
            return len(name) == 1 and 0 <= ord(name) - ord("A") < len(options)
    return False


def hidden_option_columns(dataset, sample, mapping) -> tuple[str, ...]:
    options = option_columns(sample)
    if options and not set(options) <= set(mapping):
        rows = _sample_dataset_rows(dataset, limit = _PLAIN_TEXT_SAMPLE_ROWS)
        if _answer_names_option(rows or [sample], options):
            return options
    return ()


_MARKS = {"score", "rating", "grade"}
_REASONS = {"reasoning", "reason", "rationale", "explanation", "feedback", "comment"}
_REPORT = re.compile(
    r"is_valid|errors?|error_(count|messages?)|warning_count|severity|python_linter_\w+"
)


def _is_grade(value) -> bool:
    """Only the marks of a judge or the report of a validator: {"team": ..., "score": ...} is an answer."""
    if not isinstance(value, dict) or not value:
        return False

    def is_mark(part):
        return isinstance(part, dict) and part.keys() & _MARKS and part.keys() <= _MARKS | _REASONS

    if "is_valid" in value:
        # Only the JavaScript validator writes "codeframe", beside a "code" and "labels" of its own.
        return "codeframe" in value or all(k in _REASONS or _REPORT.fullmatch(k) for k in value)
    return bool(is_mark(value)) or all(map(is_mark, value.values()))


def detect_custom_format_heuristic(dataset, skip = ()):
    """Assistant first, then strong user words, then system (including "task"); "task" as user is last."""
    try:
        sample = next(iter(dataset))
    except StopIteration:
        return None
    rows = _sample_dataset_rows(dataset)
    message_pair = bool(rows) and _has_message_prompt_completion(rows, list(sample), unwrap = True)
    question_chats = [
        column
        for column in sample
        if not message_pair
        and _is_question_column(rows, column)
        and _column_roles(rows, column) - {"system", "developer"}
    ]
    all_columns = [column for column in sample if column not in skip]

    mapping = {}

    assistant_words = [
        "output",
        "answer",
        "response",
        "assistant",
        "completion",
        "expected",
        "recommendation",
        "reply",
        "result",
        "target",
        "solution",
        "explanation",
        "solve",
    ]

    user_words_high_priority = [
        "input",
        "question",
        "query",
        "prompt",
        "instruction",
        "request",
        "snippet",
        "user",
        "text",
        "problem",
        "exercise",
    ]
    user_words_low_priority = ["task"]
    user_words = user_words_high_priority + user_words_low_priority

    system_words = [
        "system",
        "context",
        "description",
        "persona",
        "role",
        "template",
        "task",
    ]

    role_words = assistant_words + user_words + system_words

    metadata_exact_match = {
        "id",
        "idx",
        "index",
        "key",
        "timestamp",
        "date",
        "metadata",
        "source",
        "kind",
        "type",
        "category",
        "score",
        "label",
        "tag",
        "inference_mode",
    }

    metadata_prefix_patterns = [
        "problem_type",
        "problem_source",
        "generation_model",
        "pass_rate",
    ]

    priority_patterns = {
        "generated": 100,
        "gen_": 90,
        "model_": 80,
        "predicted": 70,
        "completion": 60,
    }

    def has_keyword(
        col_name,
        keywords,
        apply_shadowing = True,
    ):
        """Ignores a keyword matching only inside a longer role word in the name ("text" in "context")."""
        col_lower = col_name.lower()
        col_normalized = col_lower.replace("_", "").replace("-", "").replace(" ", "")

        for keyword in keywords:
            if keyword in col_lower or keyword in col_normalized:
                if not apply_shadowing:
                    return True
                shadowed = any(
                    keyword != other and keyword in other and other in col_normalized
                    for other in role_words
                )
                if not shadowed:
                    return True
        return False

    def is_metadata(col_name):
        col_lower = col_name.lower()

        if col_lower in metadata_exact_match:
            return True

        if col_lower in metadata_prefix_patterns:
            return True

        for pattern in metadata_prefix_patterns:
            if col_lower.startswith(pattern.split("_")[0] + "_") and col_lower != pattern:
                if "_" in col_lower:
                    prefix = col_lower.split("_")[0]
                    if prefix in ["generation", "pass", "inference"]:
                        return True

        if len(col_lower) <= 2 and not col_lower in ["qa", "q", "a"]:
            return True

        return False

    def get_priority_score(col_name):
        col_lower = col_name.lower()
        score = 0

        for pattern, pattern_score in priority_patterns.items():
            if pattern in col_lower:
                score += pattern_score

        return score

    def get_content_length(col_name):
        try:
            if col_name in sample and sample[col_name]:
                content = str(sample[col_name])
                return len(content)
            return 0
        except:
            return 0

    def score_column(
        col_name,
        keywords,
        role_type,
        num_candidates,
        apply_shadowing = True,
    ):
        if not has_keyword(col_name, keywords, apply_shadowing = apply_shadowing):
            return 0

        score = 0
        score += 10

        # Penalize ambiguous "task" so other user columns win.
        if role_type == "user":
            col_lower = col_name.lower()
            if "task" in col_lower and not any(kw in col_lower for kw in user_words_high_priority):
                score -= 15

        priority_bonus = get_priority_score(col_name)
        score += priority_bonus

        if role_type in ["assistant", "user"]:
            avg_length = get_content_length(col_name)

            if num_candidates > 1:
                if avg_length > 1000:
                    score += 50
                elif avg_length > 200:
                    score += 30
                elif avg_length > 50:
                    score += 10
                elif avg_length < 50:
                    score -= 20
            else:
                if avg_length > 1000:
                    score += 50
                elif avg_length > 200:
                    score += 30
                elif avg_length > 50:
                    score += 10

        return score

    context_words = {
        "input",
        "passage",
        "text",
        "document",
        "article",
        "contract",
        "evidence",
        "story",
        "paragraph",
        "definition",
        "background",
        "knowledge",
        "choices",
        "options",
    }

    meta_tokens = {"id", "ids", "idx", "type", "category", "label", "title", "tag"}

    def name_tokens(col_name):
        separated_name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", col_name)
        return set(re.findall(r"[a-z]+", separated_name.lower()))

    def is_non_metadata_column(col_name):
        return not meta_tokens & name_tokens(col_name)

    def is_prompt_content_column(col_name):
        return is_non_metadata_column(col_name) and not isinstance(
            sample.get(col_name), (bool, int, float)
        )

    def is_context_column(col_name):
        tokens = name_tokens(col_name)
        return (
            any(token in context_words or token[:-1] in context_words for token in tokens)
            and is_prompt_content_column(col_name)
            and not has_keyword(col_name, assistant_words)
        )

    content_columns = [col for col in all_columns if not is_metadata(col)]
    system_named = [
        col
        for col in content_columns
        if has_keyword(col, ["system"])
        and is_prompt_content_column(col)
        and not has_keyword(col, assistant_words)
    ]

    assistant_potential = [
        col
        for col in content_columns
        if col not in question_chats and has_keyword(col, assistant_words)
    ]
    user_potential = [
        col
        for col in content_columns
        if col not in system_named and is_non_metadata_column(col) and has_keyword(col, user_words)
    ]
    features = getattr(dataset, "features", None) or {}
    answers = [
        col
        for col in assistant_potential
        if _ANSWER_COLUMN.fullmatch(col)
        and not hasattr(features.get(col), "int2str")
        and sample[col] not in ([], {})
        and cell_text(sample[col]).strip()
    ]
    options = option_columns(sample)
    if answers and user_potential and not (options and _answer_names_option(rows, options)):
        assistant_potential = [
            col for col in assistant_potential if not has_keyword(col, ["explanation"])
        ]
    assistant_candidates = []
    for col in assistant_potential:
        score = score_column(col, assistant_words, "assistant", len(assistant_potential))
        if score > 0:
            assistant_candidates.append((col, score))

    if assistant_candidates:
        assistant_candidates.sort(key = lambda x: x[1], reverse = True)
        assistant_col = assistant_candidates[0][0]
        mapping[assistant_col] = "assistant"
    else:
        assistant_col = None

    user_candidates = []
    named_chats = [col for col in question_chats if col in user_potential]
    if question_chats and not (named_chats and _column_roles(rows, assistant_col)):
        # A text question goes before its chat; a passage beside the chat is only context.
        texts = [
            col
            for col in user_potential
            if col.lower() in user_words_high_priority
            and isinstance(sample[col], str)
            and not is_context_column(col)
        ]
        user_potential = texts or (named_chats or question_chats)[:1]
        if not texts:
            user_candidates.append((user_potential[0], 0))
        content_columns = [
            col for col in content_columns if col not in question_chats or col in user_potential
        ]

    for col in user_potential:
        if col == assistant_col:
            continue
        score = score_column(col, user_words, "user", len(user_potential))
        if score > 0:
            user_candidates.append((col, score))

    if not user_candidates and not any(col != assistant_col for col in user_potential):
        # "text" only matches inside "context", still the best user column if nothing else fits.
        shadowed_potential = [
            col
            for col in content_columns
            if col not in system_named
            and col not in user_potential
            and is_non_metadata_column(col)
            and has_keyword(col, user_words, apply_shadowing = False)
        ]
        for col in shadowed_potential:
            if col == assistant_col:
                continue
            score = score_column(
                col, user_words, "user", len(shadowed_potential), apply_shadowing = False
            )
            if score > 0:
                user_candidates.append((col, score))

    if user_candidates:
        user_candidates.sort(key = lambda x: x[1], reverse = True)
        user_col = user_candidates[0][0]
        mapping[user_col] = "user"
    else:
        user_col = None

    remaining_columns = [col for col in content_columns if col not in mapping]

    if user_col is not None and is_context_column(user_col):
        for col in remaining_columns:
            if (
                has_keyword(col, user_words_high_priority)
                and isinstance(sample.get(col), str)
                and not meta_tokens & name_tokens(col)
                and not is_context_column(col)
                and not has_keyword(col, assistant_words)
            ):
                del mapping[user_col]
                mapping[col] = "user"
                remaining_columns = [c for c in remaining_columns if c != col] + [user_col]
                user_col = col
                break

    non_task_system_words = [word for word in system_words if word != "task"]
    system_tiers = [
        lambda col: col in system_named,
        lambda col: has_keyword(col, non_task_system_words) and is_prompt_content_column(col),
        lambda col: user_col is not None and is_context_column(col),
        lambda col: has_keyword(col, system_words) and is_prompt_content_column(col),
    ]
    system_col = next(
        (col for tier in system_tiers for col in remaining_columns if tier(col)), None
    )
    if system_col:
        mapping[system_col] = "system"
        remaining_columns = [col for col in remaining_columns if col != system_col]

    if len(remaining_columns) >= 1:
        remaining_col = remaining_columns[0]

        if (
            user_col is None
            and has_keyword(remaining_col, user_words)
            and not has_keyword(remaining_col, assistant_words + system_words)
            and is_non_metadata_column(remaining_col)
        ):
            mapping[remaining_col] = "user"

    has_user = any(role == "user" for role in mapping.values())
    has_assistant = any(role == "assistant" for role in mapping.values())

    if not has_user and len(remaining_columns) > 0:
        for col in remaining_columns[1:]:
            if (
                col not in mapping
                and is_prompt_content_column(col)
                and not has_keyword(col, assistant_words + system_words)
            ):
                mapping[col] = "user"
                has_user = True
                break

    if system_col is None:
        for col in remaining_columns:
            if col not in mapping and is_context_column(col):
                mapping[col] = "system"
                break

    if message_pair:
        mapping = {
            col: role
            for col, role in mapping.items()
            if role == "system" and col not in CONVERSATION_COLUMNS
        }
        mapping.update({"prompt": "user", "completion": "assistant"})
        has_user = has_assistant = True

    # A letter answer means nothing without its options, so they join the question's user turn.
    if mapping.get("question") == "user" and mapping.get("answer") == "assistant":
        names = reading_columns(sample)
        needs_options = letter_needs_options if "paragraph" in names else letter_names_option
        passages = [c for c in names if isinstance(sample.get(c), str)]
        choices = [c for c in ("options", "choices") if isinstance(sample.get(c), list)]
        if len(passages) == len(choices) == 1 and system_col in (passages[0], choices[0]):
            if needs_options(sample["question"], sample[choices[0]], sample["answer"]):
                mapping[passages[0]] = "system"
                mapping[choices[0]] = "user"

    if (
        has_user
        and has_assistant
        and not set(hidden_option_columns(dataset, sample, mapping)) & set(mapping)
    ):
        grades = [column for column in sample if _is_grade(sample[column])]
        if not skip and any(mapping.get(column) == "assistant" for column in grades):
            return detect_custom_format_heuristic(dataset, grades)
        return mapping

    return None


# A real transcript beats TTS line names (SparkTTS "prompt", LJSpeech "normalized_text").
AUDIO_TEXT_COLUMNS = (
    ("text", "sentence", "transcript", "transcription", "label"),
    ("prompt", "normalized_text"),
)
SPEAKER_COLUMNS = ("source", "speaker", "speaker_id")


def first_column_named(columns, *name_groups):
    for names in name_groups:
        for column in columns:
            if column.lower() in names:
                return column
    return None


def detect_multimodal_dataset(dataset):
    try:
        sample = next(iter(dataset))
    except StopIteration:
        return {
            "is_image": False,
            "is_video": False,
            "multimodal_columns": [],
            "modality_types": [],
            "is_audio": False,
            "audio_columns": [],
            "detected_audio_column": None,
            "detected_text_column": None,
            "detected_speaker_column": None,
        }
    column_names = list(sample.keys())

    image_keywords = [
        "image",
        "images",
        "img",
        "pixel",
        "jpg",
        "jpeg",
        "png",
        "webp",
        "bmp",
        "gif",
        "tiff",
        "svg",
        "photo",
        "pic",
        "picture",
        "visual",
    ]

    audio_keywords = ["audio", "speech", "wav", "waveform", "sound"]

    multimodal_columns = []
    audio_columns = []
    modality_types = set()

    for col_name in column_names:
        for keyword in image_keywords:
            if _keyword_in_column(keyword, col_name):
                multimodal_columns.append(col_name)
                modality_types.add(keyword)
                break

    already_detected = set(multimodal_columns)
    for col_name in column_names:
        if col_name in already_detected:
            continue
        value = sample[col_name]
        if (
            _is_image_value(value)
            or _holds_images(value)
            or (_is_file_name_column(col_name) and _names_local_image(value))
        ):
            multimodal_columns.append(col_name)
            modality_types.add("image")

    in_chats = _kinds_in_chats(dataset, sample)
    for col_name, kinds in in_chats.items():
        if "image" in kinds and col_name not in multimodal_columns:
            multimodal_columns.append(col_name)
            modality_types.add("image")

    for col_name in column_names:
        for keyword in audio_keywords:
            if _keyword_in_column(keyword, col_name):
                audio_columns.append(col_name)
                modality_types.add("audio")
                break

    already_audio = set(audio_columns)
    for col_name in column_names:
        if col_name in already_audio:
            continue
        value = sample[col_name]
        if _is_audio_value(value):
            audio_columns.append(col_name)
            modality_types.add("audio")

    # A {"bytes","path"} audio column can also match _is_image_value.
    if audio_columns:
        audio_set = set(audio_columns)
        multimodal_columns = [c for c in multimodal_columns if c not in audio_set]

    # A {"bytes","path"} video cell would otherwise read as an image, a .webm one as audio.
    video_columns = detect_video_columns(video_sample(dataset, sample))
    audio_columns = [c for c in audio_columns if c not in video_columns]
    if video_columns:
        multimodal_columns = [c for c in multimodal_columns if c not in video_columns]
        multimodal_columns += video_columns
        modality_types.add("video")

    detected_text_col = detected_speaker_col = None
    if audio_columns:
        detected_text_col = first_column_named(column_names, *AUDIO_TEXT_COLUMNS)
        detected_speaker_col = first_column_named(column_names, SPEAKER_COLUMNS)

    return {
        "is_image": len(multimodal_columns) > 0,
        "is_video": bool(video_columns),
        "multimodal_columns": multimodal_columns,
        "modality_types": list(modality_types),
        "is_audio": bool(audio_columns) or any("audio" in kinds for kinds in in_chats.values()),
        "audio_columns": audio_columns,
        "detected_audio_column": audio_columns[0] if audio_columns else None,
        "detected_text_column": detected_text_col,
        "detected_speaker_column": detected_speaker_col,
    }


def _kinds_in_chats(
    dataset,
    sample,
    rows = 10,
) -> dict:
    """A first chat of plain text says nothing about the next ones."""
    chats = [
        col
        for col, value in sample.items()
        if isinstance(value, list) and (not value or isinstance(value[0], dict))
    ]
    found = {}
    for row in islice(dataset, rows) if chats else ():
        for col in chats:
            kinds = {kind for kind, _ in chat_media(row.get(col))}
            if kinds:
                found.setdefault(col, set()).update(kinds)
    return found


# A file-name column names documents as often as images: only its value decides.
def _is_file_name_column(col_name) -> bool:
    return _keyword_in_column("file_name", col_name) or _keyword_in_column("filename", col_name)


def _names_local_image(value) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    import os
    import stat

    from utils.security.dataset_media import require_readable_media

    from .remote_images import is_network_share

    path = os.path.expanduser(value.strip())
    # Opening a share signs Windows in to its host (NTLM).
    if is_network_share(path):
        return False
    try:
        require_readable_media(path)
        # Nonblocking, then regular files only: opening a FIFO would hang the request.
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return False
            head = os.read(fd, 12)
        finally:
            os.close(fd)
    except (OSError, ValueError):
        return False
    return _has_image_header(head) or head[:4] in (b"II*\x00", b"MM\x00*")


def _is_decoded_image_value(value) -> bool:
    try:
        from PIL.Image import Image as PILImage
        if isinstance(value, PILImage):
            return True
    except ImportError:
        pass
    return False


def _is_image_value(value) -> bool:
    if value is None:
        return False
    if _is_decoded_image_value(value):
        return True

    # HF Image is PIL or {"bytes","path"}; decoded audio dicts have "array" + "sampling_rate".
    if isinstance(value, dict):
        if "array" in value and "sampling_rate" in value:
            return False
        if "bytes" in value and "path" in value:
            path = value.get("path") or ""
            if isinstance(path, str) and any(
                path.lower().endswith(ext) for ext in _AUDIO_EXTENSIONS
            ):
                return False
            return True

    if isinstance(value, (bytes, bytearray)):
        return _has_image_header(value)

    _IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".svg")
    # A file name under these keys names another page, not the image this URL serves.
    _PAGE_QUERY_KEYS = (
        r"(next|redirect|return|callback|continue|goto|back|dest|destination)([_-]?(to|url|uri|path))?"
        r"|ref|referr?er|from|to|q|query|search|utm_\w+"
    )
    # Only these may be followed by more parameters: "?title=File:a.jpg&action=edit" is a page.
    _IMAGE_QUERY_KEYS = (
        r"file|filename|image|img|src|path|asset|photo|picture|attachment|name|key|object|blob|url"
    )
    if isinstance(value, str) and len(value) < 1000:
        lower = value.strip().lower()
        # Local names and prose use "?" and "#" literally: "photo#1.png", "How do I make a .png?".
        if not lower.startswith(("http://", "https://")) and not re.fullmatch(
            r"/[^\s?#]*\?[^\s=]+=\S*", lower
        ):
            return lower.endswith(_IMAGE_EXTS)
        # Not urlsplit: it raises on "http://[your-host]/docs".
        has_space = re.search(r"\s", lower)
        url = lower if has_space else lower.partition("#")[0]
        path, _, query = url.partition("?")
        if path.endswith(_IMAGE_EXTS):
            return True
        if url == lower and url.endswith(_IMAGE_EXTS):
            last_key = query.rpartition("&")[2].partition("=")[0]
            return not re.fullmatch(_PAGE_QUERY_KEYS, last_key)
        from urllib.parse import parse_qsl

        return not has_space and any(
            re.fullmatch(_IMAGE_QUERY_KEYS, key) and val.partition("?")[0].endswith(_IMAGE_EXTS)
            for key, val in parse_qsl(query)
        )

    return False


def _is_image_list_item(value) -> bool:
    if isinstance(value, (dict, bytes, bytearray)):
        return False
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized.startswith(("http://", "https://")) or normalized.endswith(".svg"):
            return False
    return _is_image_value(value)


def _holds_images(value) -> bool:
    if not isinstance(value, list) or not value:
        return False
    if all(_is_image_list_item(item) for item in value):
        return True
    for item in value:
        content = item.get("content") if isinstance(item, dict) else None
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") == "image" and part.get("image") is not None
            for part in content
        ):
            return True
    return False


_AUDIO_EXTENSIONS = (
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
    ".opus",
    ".m4a",
    ".aac",
    ".wma",
    ".webm",
)


# .webm is also an audio container, so it counts as video only in a column named video.
_VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".avi", ".m4v", ".mpeg", ".mpg")
_VIDEO_TEXT_KEYWORDS = (
    "answer",
    "completion",
    "text",
    "caption",
    "description",
    "output",
    "response",
    "label",
)
_ANSWER_COLUMN = re.compile(
    r"(?i)((multiple_choice|correct|final|gold|ground_truth|short)[ _-])?answers?"
    r"|outputs?|responses?|completion|solution"
)
_CAPTION_WORDS = ("caption", "captions", "description", "text")


def _names_hidden_option(sample, cell) -> bool:
    options = next((v for k, v in sample.items() if k.lower() in ("options", "choices")), None)
    if options is None:
        options = [sample[column] for column in option_columns(sample)]
    if isinstance(cell, (bool, list)) or not isinstance(options, list) or not options:
        return False
    answer = cell_text(cell).strip()
    if answer in [cell_text(option).strip() for option in options]:
        return False
    if answer.isdecimal():
        return int(answer) <= len(options)
    question = next(
        cell
        for column, cell in sample.items()
        if column.lower() in INSTRUCTION_COLUMNS and isinstance(cell, str) and cell.strip()
    )
    return letter_needs_options(question, options, answer)


def _answers_beside(
    sample,
    text_column,
    is_text = lambda column, cell: True,
) -> list:
    if not any(_keyword_in_column(word, text_column) for word in _CAPTION_WORDS) or not any(
        column.lower() in INSTRUCTION_COLUMNS and isinstance(cell, str) and cell.strip()
        for column, cell in sample.items()
    ):
        return []

    def is_filled(column, cell):
        if _is_image_value(cell) or _is_video_value(cell) or _names_hidden_option(sample, cell):
            return False
        if isinstance(cell, list):
            return bool(cell) and isinstance(cell[0], str) and bool(cell[0].strip())
        if isinstance(cell, str) and not is_text(column, cell) and cell in _NA_CELLS:
            return False
        return isinstance(cell, (str, int, float)) and bool(cell_text(cell).strip())

    filled = [column for column, cell in sample.items() if is_filled(column, cell)]
    answers = [column for column in filled if _ANSWER_COLUMN.fullmatch(column)]
    if not answers and not _keyword_in_column("text", text_column):
        # A CSV number in "label" is a class, not an answer.
        answers = [
            column
            for column in filled
            if column.lower() == "label"
            and isinstance(sample[column], str)
            and (is_text(column, sample[column]) or not sample[column].strip().isdecimal())
        ]
    return sorted(answers, key = lambda column: "answer" not in column.lower())


def encoded_video(value):
    """A decoded datasets Video cell as its source {"path", "bytes"}, which datasets keeps on the decoder."""
    encoded = getattr(value, "_hf_encoded", None)
    return encoded if isinstance(encoded, dict) else value


def _is_hf_video(value) -> bool:
    # datasets' Audio cells are torchcodec AudioDecoders carrying the same _hf_encoded source.
    return (
        isinstance(getattr(value, "_hf_encoded", None), dict)
        and "video" in type(value).__name__.lower()
    )


def _is_video_value(value, extensions = _VIDEO_EXTENSIONS) -> bool:
    if hasattr(value, "_hf_encoded") and not _is_hf_video(value):
        return False
    # A decoded audio dict (soundfile / PyAV fallback) can keep an .mp4 path.
    if isinstance(value, dict) and ("array" in value or "sampling_rate" in value):
        return False
    value = encoded_video(value)
    if isinstance(value, dict):
        value = value.get("path")
    if not isinstance(value, str) or len(value) >= 1000:
        return False
    return value.strip().lower().split("?")[0].endswith(extensions)


def video_sample(
    dataset,
    sample: dict,
    rows: int = 32,
) -> dict:
    """Fills each null or blank cell from later rows, so a sparse first row still shows its columns."""
    import itertools

    def _missing(key, value):
        # A text-only messages row says nothing about whether later rows carry video.
        if key == "messages" and isinstance(value, list):
            return not video_parts(value)
        return value is None or (isinstance(value, str) and not value.strip())

    missing = [k for k, v in sample.items() if _missing(k, v)]
    if not missing:
        return sample

    def _fill(source):
        filled = dict(sample)
        for row in itertools.islice(iter(source), 1, rows):
            for key, value in row.items():
                if _missing(key, filled.get(key)) and not _missing(key, value):
                    filled[key] = value
            if not any(_missing(k, v) for k, v in filled.items()):
                break
        return filled

    def _is_media(value):
        if isinstance(value, (list, tuple)):
            return bool(value) and _is_media(value[0])
        if isinstance(value, dict):
            return any(k in value for k in ("bytes", "array", "path")) or any(
                map(_is_media, value.values())
            )
        return value is not None and not isinstance(value, (str, int, float, bool))

    # Whole rows decode every media cell; a schema mismatch or custom transform could change a subset's view.
    missing_keys = set(missing)
    if len(missing) < len(sample) and any(
        _is_media(v) for k, v in sample.items() if k not in missing_keys
    ):
        try:
            columns = dataset.column_names
            fmt = getattr(dataset, "format", None)
            if (
                isinstance(columns, list)
                and set(columns) == set(sample)
                and not (isinstance(fmt, dict) and fmt.get("type") == "custom")
            ):
                return _fill(dataset.select_columns(missing))
        except Exception:  # noqa: BLE001 -- no column subset: read whole rows
            pass
    try:
        return _fill(dataset)
    except Exception:  # noqa: BLE001 -- unreadable rows: detect from the first one
        return sample


def video_parts(messages) -> list:
    if not isinstance(messages, list):
        return []
    return [
        part
        for message in messages
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        for part in message["content"]
        if isinstance(part, dict) and part.get("type") == "video" and part.get("video") is not None
    ]


_MEDIA_WORDS = frozenset(
    "video videos clip clips movie movies media image images img file files filename filepath path paths url urls".split()
)


def _is_prose_cell(col_name, value) -> bool:
    if not isinstance(value, str) or not _is_video_value(value) or len(value.split()) < 2:
        return False
    words = re.findall(r"[A-Z]?[a-z]+|[A-Z]+", str(col_name))
    if not _MEDIA_WORDS.isdisjoint(word.lower() for word in words):
        return False
    import os

    from utils.security.dataset_media import require_readable_media

    from .remote_images import is_network_share

    path = value.strip()
    # Opening a share signs Windows in to its host (NTLM); training refuses it with its own message.
    if is_network_share(path):
        return False
    try:
        require_readable_media(path)
    except (OSError, ValueError):
        return True
    return not os.path.isfile(path)


def detect_video_columns(sample: dict) -> list:
    columns = []
    for col_name, value in sample.items():
        if _is_prose_cell(col_name, value):
            continue
        if _is_video_value(value) or video_parts(value) or _is_hf_video(value):
            columns.append(col_name)
        elif _keyword_in_column("video", col_name) and _is_video_value(
            value, _VIDEO_EXTENSIONS + (".webm",)
        ):
            columns.append(col_name)
    return columns


def detect_video_structure(sample: dict, is_text = lambda column, cell: True):
    if video_parts(sample.get("messages")):
        return {
            "format": "vlm_messages",
            "needs_conversion": False,
            "messages_column": "messages",
            "image_column": None,
            "video_column": None,
            "text_column": None,
        }
    flat = [col for col in detect_video_columns(sample) if not isinstance(sample[col], list)]
    if not flat:
        return None

    def _pick(keywords, scalars = False):
        for keyword in keywords:
            for col_name, value in sample.items():
                usable = (isinstance(value, str) and value.strip()) or (
                    scalars and isinstance(value, (int, float)) and not isinstance(value, bool)
                )
                if col_name in flat or not usable:
                    continue
                if _keyword_in_column(keyword, col_name):
                    return col_name
        return None

    text_col = _pick(_VIDEO_TEXT_KEYWORDS, scalars = True)
    if text_col:
        answers = _answers_beside(sample, text_col, is_text)
        answers = [col for col in answers if not isinstance(sample[col], list)]
        text_col = (answers or [text_col])[0]
    question_col = _pick(INSTRUCTION_COLUMNS)
    return {
        "format": "video_text" if text_col else "unknown",
        "needs_conversion": True if text_col else None,
        "messages_column": None,
        "image_column": None,
        "video_column": flat[0],
        "video_columns": flat,
        "image_columns": [
            col
            for col, value in sample.items()
            if col not in flat and (_is_image_value(value) or _holds_images(value))
        ],
        "text_column": text_col,
        "question_column": question_col if question_col != text_col else None,
    }


def _is_audio_value(value) -> bool:
    if value is None:
        return False

    if isinstance(value, dict):
        if "array" in value and "sampling_rate" in value:
            return True
        if "bytes" in value or "path" in value:
            path = value.get("path") or ""
            if isinstance(path, str) and any(
                path.lower().endswith(ext) for ext in _AUDIO_EXTENSIONS
            ):
                return True

    return False


def _has_image_header(data: bytes) -> bool:
    if len(data) < 4:
        return False
    if data[:2] == b"\xff\xd8":
        return True
    if data[:4] == b"\x89PNG":
        return True
    if data[:3] == b"GIF":
        return True
    if data[:4] == b"RIFF" and len(data) >= 12 and data[8:12] == b"WEBP":
        return True
    if data[:2] == b"BM":
        return True
    return False


def first_cell(
    dataset,
    column,
    rows = None,
):
    for row in islice(dataset, rows):
        cell = row[column]
        if any(item is not None for item in (cell if isinstance(cell, list) else [cell])):
            return cell
    return None


def is_text_chat(
    value,
    part_types = ("text",),
    own_tokens = False,
) -> bool:
    if not isinstance(value, list) or not value:
        return False
    for turn in value:
        if not isinstance(turn, dict) or not any(
            keys <= turn.keys() and any(turn[key] is not None for key in keys)
            for keys in (_CHATML_KEYS, _SHAREGPT_KEYS, PAIR_KEYS)
        ):
            return False
        if not own_tokens and _MODEL_IMAGE_TOKEN.search(str(turn)):
            return False
        content = turn.get("content")
        for part in content if isinstance(content, list) else []:
            if not isinstance(part, dict) or part.get("type") not in part_types:
                return False
            if part.get("image") is not None or part.get("index") is not None:
                return False
    return True


def is_image_chat(
    value,
    image_column,
    chat_column,
    part_types = ("text",),
) -> bool:
    # The collator itself pairs a model's own token with `images`, for the two chat columns it reads.
    collated = image_column == "images" and chat_column in ("messages", "conversations")
    return is_text_chat(value, part_types, own_tokens = not collated)


def _image_column(row, columns):
    def _holds_picture(value):
        if isinstance(value, dict) and "bytes" in value and not value["bytes"]:
            return False
        return _is_image_value(value) and not isinstance(value, str)

    cells = {
        col: [
            value
            for value in (row[col] if isinstance(row[col], list) else [row[col]])
            if value is not None
        ]
        for col in columns
    }
    count = len(cells[columns[0]])
    for col, images in cells.items():
        # Under any other name it can be another picture, such as a mask.
        if (
            col.lower() in ("image", "images", "img")
            and len(images) == count
            and all(_holds_picture(value) for value in images)
        ):
            return col
    return columns[0]


def only_empty_image_lists(rows) -> bool:
    cells = [row.get("images") for row in rows]
    return any(isinstance(cell, list) for cell in cells) and all(
        (cell is None or isinstance(cell, list) and not cell)
        and is_image_chat(row.get("messages"), "images", "messages")
        for cell, row in zip(cells, rows)
    )


def rows_with_images(dataset, start):
    import pyarrow as pa
    import pyarrow.compute as pc

    # A stream or a transform has no table to look into.
    if (
        not hasattr(dataset, "select_columns")
        or not hasattr(dataset, "__len__")
        or dataset.format["type"] == "custom"
    ):
        return
    size = 1000
    view = dataset.select_columns(["images"]).with_format("arrow")
    for index in range(start, len(dataset), size):
        cells = view[index : index + size].column("images")
        if isinstance(cells.type, pa.BaseExtensionType):
            # Lists of mixed kinds are stored as JSON text.
            texts = pc.fill_null(pa.chunked_array([c.storage for c in cells.chunks]), "null")
            found = pc.invert(pc.is_in(texts, pa.array(["[]", "null", '""'], texts.type)))
        else:
            found = pc.fill_null(pc.list_value_length(cells), 0)
        for offset in pc.indices_nonzero(found).to_pylist():
            yield dataset[index + offset]


def _picture_row_after_text_chats(dataset):
    first = []
    for row in islice(dataset, 32):
        if "images" not in row:
            return None
        cell = row["images"]
        if cell is not None and not (isinstance(cell, list) and not cell):
            return row if only_empty_image_lists(first) else None
        first.append(row)
    return (
        next(rows_with_images(dataset, len(first)), None) if only_empty_image_lists(first) else None
    )


def _find_image_chat(rows):
    def _is_picture(value, named):
        if named and isinstance(value, str) and value.startswith(("http://", "https://")):
            return True
        return _is_image_value(value) and (named or not isinstance(value, dict))

    for row in rows:
        if not any(col in row for col in CONVERSATION_COLUMNS):
            return None
        chat_col = next(
            (col for col in CONVERSATION_COLUMNS if is_text_chat(row.get(col), own_tokens = True)),
            None,
        )
        if chat_col is None:
            continue
        named = [
            col
            for col in row
            if any(_keyword_in_column(keyword, col) for keyword in ("image", "images", "img"))
        ]
        found = []
        for col in named + [col for col in row if col not in named]:
            cell = row[col] if isinstance(row[col], list) else [row[col]]
            images = [value for value in cell if value is not None]
            if images and all(_is_picture(value, col in named) for value in images):
                found.append(col)
        image_col = _image_column(row, found) if found else None
        if image_col and is_image_chat(row[chat_col], image_col, chat_col):
            return image_col, chat_col
    return None


def _is_own_picture(name, pictures):
    try:
        own = pictures.open(name) if pictures is not None else None
    except (OSError, ValueError):
        return False
    if own is not None:
        own.close()
    return own is not None


def _decoded_start(text) -> bytes:
    import base64
    try:
        return base64.b64decode(text[:64], validate = True)
    except ValueError:
        return b""


def _picture_problem(value) -> Optional[str]:
    if _is_decoded_image_value(value) or isinstance(value, (bytes, bytearray)):
        return None
    if not isinstance(value, str):
        return "data that is not a picture"
    if value.startswith("data:image") and "base64," in value[:100]:
        return None
    path = value
    if value.startswith("file://"):
        from .format_conversion import _file_uri_path
        path = _file_uri_path(value)
    if value.startswith(("http://", "https://")) or _names_local_image(path):
        return None
    if len(value) > 100 and _has_image_header(_decoded_start(value)):
        return None
    shown = value if len(value) <= 60 else value[:60] + "..."
    return f"'{shown}', which is no file that Studio can read"


def _detect_pictures_in_chats(dataset, sample):
    chat_col = next((col for col in ("messages", "conversations") if col in sample), None)
    if chat_col is None or sample.get("images") is not None:
        return None
    rows = list(islice(dataset, 32))
    if not any(kind == "image" for row in rows for kind, _ in chat_media(row.get(chat_col))):
        later = first_media_row(dataset)
        rows = [later[1]] if later else []
    # The collator takes an images column instead of the pictures in the turns.
    if any(row.get("images") is not None for row in rows):
        return None
    media = [found for row in rows for found in chat_media(row.get(chat_col))]
    pictures = [value for kind, value in media if kind == "image"]
    if not pictures:
        return None
    found = {
        "format": "vlm_messages_own_pictures",
        "needs_conversion": False,
        "messages_column": chat_col,
        "image_column": None,
        "text_column": None,
    }
    problem = next(filter(None, map(_picture_problem, pictures)), None)
    if problem:
        found["format"], found["needs_conversion"] = "unknown", None
        found["warning"] = (
            f"The chats in '{chat_col}' name a picture that cannot be used: {problem}. Put the picture itself "
            "into the file as data:image/png;base64,... or use a link (https://...) or the full path of a file."
        )
    elif any(isinstance(v, str) and v.startswith(("http://", "https://")) for v in pictures):
        found["warning"] = (
            f"The chats in '{chat_col}' hold links to pictures. They are downloaded during training, which can "
            "be slow, and a link that does not answer stops the run."
        )
    return found


def detect_vlm_dataset_structure(dataset, pictures = None):
    # Imported here: this module is also loaded on its own by file path.
    from .cells import text_cell_check

    try:
        sample = next(iter(dataset))
    except StopIteration:
        return {
            "format": "unknown",
            "needs_conversion": None,
            "image_column": None,
            "text_column": None,
            "messages_column": None,
        }

    is_text = text_cell_check(dataset)
    video_structure = detect_video_structure(video_sample(dataset, sample), is_text)
    if video_structure is not None:
        return video_structure

    picture_row = _picture_row_after_text_chats(dataset)
    if picture_row is not None:
        sample = picture_row

    # In order, so that a tie has one winner in the check and in training.
    column_names = list(sample)

    if "messages" in column_names:
        messages = sample["messages"]
        message_rows = messages if isinstance(messages, list) else []
        image_parts = [
            part
            for message in message_rows
            if isinstance(message, dict) and isinstance(message.get("content"), list)
            for part in message["content"]
            if isinstance(part, dict) and part.get("type") == "image"
        ]
        if image_parts:
            embedded_images = [
                part.get("image") for part in image_parts if part.get("image") is not None
            ]
            if embedded_images:
                if len(embedded_images) == len(image_parts) and all(
                    _is_decoded_image_value(image) for image in embedded_images
                ):
                    return {
                        "format": "vlm_messages",
                        "needs_conversion": False,
                        "messages_column": "messages",
                        "image_column": None,
                        "text_column": None,
                    }
            else:
                images = sample.get("images")
                if (
                    isinstance(images, list)
                    and images
                    and all(_is_image_list_item(image) for image in images)
                ):
                    return {
                        "format": "vlm_messages_llava",
                        "needs_conversion": True,
                        "messages_column": "messages",
                        "image_column": "images",
                        "text_column": None,
                    }

    for chat_col in ("conversations", "messages"):
        if chat_col not in column_names:
            continue
        chat_data = sample[chat_col]
        if not isinstance(chat_data, list) or len(chat_data) == 0:
            continue
        first_msg = chat_data[0]
        if not isinstance(first_msg, dict):
            continue
        msg_text = first_msg.get("value") or first_msg.get("content")
        if not isinstance(msg_text, str):
            continue
        has_image_placeholder = any(
            "<image>" in str(m.get("value", "") or m.get("content", ""))
            for m in chat_data
            if isinstance(m, dict)
        )
        if not has_image_placeholder:
            continue
        # Row order keeps the pick hash-seed independent; the word-boundary match misses plural `images`.
        image_cols = [
            col
            for col in sample
            if col != chat_col
            and any(_keyword_in_column(keyword, col) for keyword in ("image", "images", "img"))
        ]
        if image_cols:
            return {
                "format": "sharegpt_with_images",
                "needs_conversion": True,
                "image_column": _image_column(sample, image_cols),
                "text_column": None,
                "messages_column": chat_col,
            }

    own_pictures = _detect_pictures_in_chats(dataset, sample)
    if own_pictures:
        return own_pictures

    image_chat = _find_image_chat(islice(dataset, 32))
    if not image_chat and picture_row is not None:
        # Conversion reports the pictures it cannot read.
        image_chat = ("images", "messages")
    if image_chat:
        return {
            "format": "sharegpt_with_images",
            "needs_conversion": True,
            "image_column": image_chat[0],
            "text_column": None,
            "messages_column": image_chat[1],
        }

    metadata_patterns = {
        "suffixes": [
            "_id",
            "_url",
            "_name",
            "_filename",
            "_uri",
            "_link",
            "_key",
            "_index",
        ],
        "prefixes": [
            "id_",
            "url_",
            "name_",
            "filename_",
            "uri_",
            "link_",
            "key_",
            "index_",
        ],
    }

    image_keywords = [
        "image",
        "img",
        "photo",
        "picture",
        "pic",
        "visual",
        "scan",
        "file_name",
        "filename",
    ]

    text_keywords = [
        "text",
        "caption",
        "captions",
        "description",
        "answer",
        "output",
        "response",
        "label",
    ]

    def is_metadata_column(col_name):
        col_lower = col_name.lower()

        if any(col_lower.endswith(suffix) for suffix in metadata_patterns["suffixes"]):
            return True
        if any(col_lower.startswith(prefix) for prefix in metadata_patterns["prefixes"]):
            return True

        return False

    def _score_image_candidate(col, sample_value):
        if hasattr(sample_value, "size") and hasattr(sample_value, "mode"):
            return 100

        if isinstance(sample_value, dict) and ("bytes" in sample_value or "path" in sample_value):
            return 75

        if isinstance(sample_value, str) and is_text(col, sample_value):
            if sample_value.startswith(("http://", "https://")):
                return 70 if not is_metadata_column(col) else 55
            if is_metadata_column(col):
                return 30
            return 50

        return 0

    def _probe_image_candidate(col, sample_value):
        """Row URLs are untrusted, so they go through the web tool's SSRF guard."""
        import os

        if not isinstance(sample_value, str):
            return True

        from .remote_images import (
            guard_url,
            is_network_share,
            open_opted_in_url,
            private_sources_allowed,
        )

        if not sample_value.startswith(("http://", "https://")):
            if is_network_share(sample_value) and not private_sources_allowed():
                return False
            return _is_own_picture(sample_value, pictures) or os.path.exists(sample_value)
        if private_sources_allowed():
            # Still probe, so a broken column loses to a working one.
            try:
                with open_opted_in_url(sample_value, method = "HEAD", timeout = 3) as response:
                    return response.status < 400
            except Exception:
                return False

        try:
            import time

            from core.inference.tools import _fetch_url_raw

            error, _, _ = _fetch_url_raw(
                guard_url(sample_value),
                timeout = 3,
                deadline = time.monotonic() + 3,
                method = "HEAD",
                raw_bytes_max = 0,
            )
            return error is None
        except Exception:
            return False

    def find_image_column():
        candidates = []

        for col in column_names:
            if any(_keyword_in_column(keyword, col) for keyword in image_keywords):
                sample_value = sample[col]
                score = _score_image_candidate(col, sample_value)
                if score > 0:
                    candidates.append((col, score))

        already = {c[0] for c in candidates}
        for col in column_names:
            if col in already:
                continue
            sample_value = sample[col]
            if _is_image_value(sample_value):
                score = _score_image_candidate(col, sample_value)
                # Penalise non-keyword columns so keyword matches win on ties.
                candidates.append((col, max(score - 5, 1)))

        if not candidates:
            return None

        candidates.sort(key = lambda x: x[1], reverse = True)

        if len(candidates) == 1 or candidates[0][1] >= 75:
            return candidates[0][0]

        for col, score in candidates:
            sample_value = sample[col]
            if _probe_image_candidate(col, sample_value):
                return col

        # None probed OK: return the highest-scored, since conversion may still resolve it.
        return candidates[0][0]

    def find_text_column():
        candidates = []

        for col in column_names:
            if is_metadata_column(col):
                continue

            if any(_keyword_in_column_part(keyword, col) for keyword in text_keywords):
                sample_value = sample[col]

                if (
                    isinstance(sample_value, str)
                    and len(sample_value) > 0
                    and is_text(col, sample_value)
                ):
                    priority = min(len(sample_value), 1000)
                    candidates.append((col, priority))
                elif (
                    isinstance(sample_value, list)
                    and len(sample_value) > 0
                    and isinstance(sample_value[0], str)
                ):
                    priority = min(len(sample_value[0]), 1000) // 2
                    candidates.append((col, priority))

        if candidates:
            candidates.sort(key = lambda x: x[1], reverse = True)
            answers = _answers_beside(sample, candidates[0][0], is_text)
            named = [col for col, _ in candidates if col in answers]
            return (named or answers or [candidates[0][0]])[0]

        # `multiple_choice_answer` of VQAv2: a keyword match stops at an underscore.
        for col, value in sample.items():
            if (
                col.lower().endswith("_answer")
                and isinstance(value, str)
                and value
                and is_text(col, value)
            ):
                return col

        return None

    found_image = find_image_column()
    found_text = find_text_column()

    if found_image and found_text:
        return {
            "format": "simple_image_text",
            "needs_conversion": True,
            "image_column": found_image,
            "text_column": found_text,
            "messages_column": None,
        }

    return {
        "format": "unknown",
        "needs_conversion": None,
        "image_column": found_image,
        "text_column": found_text,
        "messages_column": None,
    }
