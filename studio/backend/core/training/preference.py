# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Preference training (DPO, ORPO, KTO); importing this module must not need torch."""

from __future__ import annotations

import json
import math
import re
from contextlib import contextmanager
from os.path import commonprefix
from typing import Any, Iterable, Optional

from .grpo import (
    READING_PROMPTS,
    _TOOL_FIELDS,
    _content_text,
    _finite,
    _is_empty,
    _messages,
    _row_system_prompt,
    _turn_keys,
    map_rows,
    reading_column,
    row_tools_kwargs,
    text_token_count,
    tools_cell,
    turn_features,
)

METHODS = ("dpo", "orpo", "kto")
METHOD_LABELS = {"dpo": "DPO", "orpo": "ORPO", "kto": "KTO"}
# Loss variants present in DPOConfig from TRL 0.18 through 1.x.
DPO_LOSS_TYPES = ("sigmoid", "ipo", "hinge")
KTO_LOSS_TYPES = ("kto", "apo_zero_unpaired")
PROMPT_COLUMN_CANDIDATES = ("prompt", "question", "instruction", "query", "input")
CHOSEN_COLUMN_CANDIDATES = ("chosen", "chosen_response", "response_chosen", "accepted")
REJECTED_COLUMN_CANDIDATES = ("rejected", "rejected_response", "dispreferred", "response_rejected")
COMPLETION_COLUMN_CANDIDATES = ("completion", "response", "output", "answer")
LABEL_COLUMN_CANDIDATES = ("label", "desirable", "is_desirable", "preferred")
_TRUE = frozenset({"true", "1", "yes", "y", "good", "desirable", "chosen", "positive"})
_FALSE = frozenset({"false", "0", "no", "n", "bad", "undesirable", "rejected", "negative"})


class PreferenceConfigError(ValueError):
    """A preference request the worker cannot run; shown to the user as the run's error."""


class EmptyRowError(PreferenceConfigError):
    """A row with an empty prompt or response is left out; the dataset is not refused."""


def method_label(method: Optional[str]) -> str:
    return METHOD_LABELS.get(str(method or ""), "Preference")


def _pick(columns: list[str], explicit: Optional[str], candidates: Iterable[str], what: str):
    if explicit:
        if explicit not in columns:
            raise PreferenceConfigError(
                f"The {what} column {explicit!r} is not in the dataset (columns: {', '.join(columns)})."
            )
        return explicit
    lowered = {c.lower(): c for c in columns}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    return None


def _holds_replies(feature: Any) -> bool:
    """`accepted` can also be a flag, a vote count or a date; an unknown type goes by its name."""
    turn = (
        feature[0] if isinstance(feature, list) and feature else getattr(feature, "feature", None)
    )
    if turn is not None:
        return isinstance(turn, dict) or type(turn).__name__ == "Json"
    dtype = getattr(feature, "dtype", None)
    return dtype is None or "string" in str(dtype)


def resolve_columns(
    method: str,
    column_names: Iterable[str],
    settings: dict,
    features: Optional[dict] = None,
) -> dict:
    """KTO reads {prompt, completion, label}, or paired chosen / rejected columns split into two rows."""
    columns = list(column_names or [])
    settings = settings or {}
    prompt = _pick(columns, settings.get("prompt_column"), PROMPT_COLUMN_CANDIDATES, "prompt")
    paired = settings.get("chosen_column") or settings.get("rejected_column")
    labelled = settings.get("completion_column") or settings.get("label_column")
    if method == "kto" and paired and labelled:
        raise PreferenceConfigError(
            "KTO accepts only one response format. Clear either chosen_column and rejected_column "
            "or completion_column and label_column."
        )
    if method == "kto" and not paired:
        completion = _pick(
            columns,
            settings.get("completion_column"),
            [c for c in COMPLETION_COLUMN_CANDIDATES if c != prompt],
            "completion",
        )
        label = _pick(columns, settings.get("label_column"), LABEL_COLUMN_CANDIDATES, "label")
        if completion is not None and label is not None:
            return {"prompt": prompt, "completion": completion, "label": label}
        if labelled:
            missing = "completion" if completion is None else "label"
            raise PreferenceConfigError(
                f"KTO needs a {missing} column. Set preference.{missing}_column."
            )

    chosen = _pick(columns, settings.get("chosen_column"), CHOSEN_COLUMN_CANDIDATES, "chosen")
    if not settings.get("chosen_column") and str(chosen).lower() == "accepted":
        chosen = chosen if _holds_replies((features or {}).get(chosen)) else None
    rejected = _pick(
        columns, settings.get("rejected_column"), REJECTED_COLUMN_CANDIDATES, "rejected"
    )
    if chosen is not None and rejected is not None:
        if chosen == rejected:
            raise PreferenceConfigError("The chosen and rejected columns must differ.")
        return {"prompt": prompt, "chosen": chosen, "rejected": rejected}
    if method == "kto":
        if paired:
            missing = "chosen" if chosen is None else "rejected"
            raise PreferenceConfigError(
                f"KTO needs a {missing} column. Set preference.{missing}_column."
            )
        raise PreferenceConfigError(
            "KTO needs a completion column and a true / false label column (set preference.completion_column "
            "and preference.label_column), or paired chosen / rejected columns. Columns: "
            + ", ".join(columns)
        )
    raise PreferenceConfigError(
        f"{method_label(method)} needs a chosen and a rejected column; set preference.chosen_column and "
        "preference.rejected_column. Columns: " + ", ".join(columns)
    )


def _same_turn(left: dict, right: dict) -> bool:
    """Arrow types each column on its own, so 5 may be 5.0 or the keys reordered."""
    from core.inference.chat_template_helpers import _normalize_tool_call_arguments
    return _normalize_tool_call_arguments([left]) == _normalize_tool_call_arguments([right])


def _nine_char_call_ids(turns: list[dict]) -> list[dict]:
    """An id depends only on earlier turns, so a prompt renders the same alone as before a reply."""
    from core.inference.chat_template_helpers import _NINE_CHAR_ID, _nine_char_id

    def fixed(value):
        return value if _NINE_CHAR_ID.fullmatch(value) else _nine_char_id(value)

    out, pending, count = [], [], 0
    for turn in turns:
        if turn.get("tool_calls"):
            calls = []
            for call in turn["tool_calls"]:
                calls.append({**call, "id": fixed(call.get("id") or f"missing id {count}")})
                count += 1
            pending += [call["id"] for call in calls]
            turn = {**turn, "tool_calls": calls}
        elif turn["role"] == "tool":
            result_id = turn.get("tool_call_id")
            result_id = fixed(result_id) if result_id else (pending[0] if pending else "call00000")
            if result_id in pending:
                pending.remove(result_id)
            turn = {**turn, "tool_call_id": result_id}
        out.append(turn)
    return out


def _null_call_content(turns: list[dict]) -> list[dict]:
    return [
        {**turn, "content": None}
        if turn.get("tool_calls") and not _content_text(turn.get("content")).strip()
        else turn
        for turn in turns
    ]


def _call_reasoning_in_content(turns: list[dict]) -> list[dict]:
    out = []
    for turn in turns:
        reasoning = turn.get("reasoning_content") or turn.get("thinking")
        if turn.get("tool_calls") and reasoning:
            parts = [reasoning, _content_text(turn.get("content"))]
            turn = {k: v for k, v in turn.items() if k not in ("reasoning_content", "thinking")}
            turn["content"] = "\n\n".join(part for part in parts if part.strip())
        out.append(turn)
    return out


def _tool_call_form(render):
    """A function that puts tool calls in the form this chat template renders, or None if it has none."""
    from core.inference.chat_template_helpers import (
        _normalize_tool_call_arguments,
        _split_parallel_tool_calls,
    )

    marks = ["unslothcall00", "unslothcall01"]
    calls = [
        {
            "id": f"call{i:05d}",
            "type": "function",
            "function": {"name": f"{mark}name", "arguments": json.dumps({"probe": f"{mark}value"})},
        }
        for i, mark in enumerate(marks)
    ]
    probe = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": calls},
    ]
    for form in (
        _normalize_tool_call_arguments,
        lambda turns: turns,
        lambda turns: _split_parallel_tool_calls(_normalize_tool_call_arguments(turns)),
        lambda turns: _null_call_content(_normalize_tool_call_arguments(turns)),
        _null_call_content,
    ):
        try:
            text = render(form(probe), tokenize = False)
        except Exception:
            continue
        if all(f"{mark}name" in text and f"{mark}value" in text for mark in marks):
            break
    else:
        return None

    def refuses(form, calls, **fields):
        try:
            render(form([probe[0], {**probe[1], "tool_calls": calls, **fields}]), tokenize = False)
        except Exception:
            return True
        return False

    # Mistral's templates raise on a missing id, and some on any id that is not nine characters.
    any_ids = [
        {**calls[0], "id": "call_0123456789"},
        {k: v for k, v in calls[1].items() if k != "id"},
    ]
    adapted = form
    if refuses(form, any_ids):
        adapted = lambda turns: _nine_char_call_ids(form(turns))
    # gpt-oss raises on text and thinking next to a call; transformers 5 fills in thinking itself.
    if refuses(adapted, calls, content = "text", reasoning_content = "why", thinking = "why"):
        return lambda turns: adapted(_call_reasoning_in_content(turns))
    return adapted


def _without_tool_calls(turns: list[dict]) -> list[dict]:
    return [{k: v for k, v in turn.items() if k != "tool_calls"} for turn in turns]


def _check_pairs_render_apart(dataset, render) -> None:
    """Refuse a pair whose only difference is something the chat template drops."""

    def only_call_turns_differ(chosen, rejected):
        return len(chosen) == len(rejected) and all(
            left == right
            or (left.get("tool_calls") and right.get("tool_calls"))
            or (
                (left.get("tool_calls") or right.get("tool_calls"))
                and left["content"] == right["content"]
            )
            for left, right in zip(chosen, rejected)
        )

    previous: dict = {}
    for row in dataset:
        if "chosen" in row:
            pair = row["chosen"], row["rejected"]
        elif (row["prompt"], row["label"]) == (previous.get("prompt"), not previous.get("label")):
            pair = previous["completion"], row["completion"]
        else:
            pair = None
        previous = row
        if not pair or pair[0] == pair[1] or not only_call_turns_differ(*pair):
            continue
        try:
            texts = [
                render(row["prompt"] + reply, tokenize = False, **row_tools_kwargs(row))
                for reply in pair
            ]
        except PreferenceConfigError:
            raise
        except Exception:
            continue  # TRL renders the same rows next and reports the error.
        if texts[0] == texts[1]:
            raise PreferenceConfigError(
                "A chosen and rejected response differ only in their tool calls or the text next "
                "to them, which this model's chat template does not render."
            )


def text_tokenizer(tokenizer):
    """The tokenizer inside a vision model's processor, with the processor's chat template; else the tokenizer itself."""
    inner = getattr(tokenizer, "tokenizer", None)
    if not callable(inner):
        return tokenizer
    if getattr(tokenizer, "chat_template", None):
        inner.chat_template = tokenizer.chat_template
    return inner


def _typed_text(turns):
    if turns and isinstance(turns[0], list):
        return [_typed_text(chat) for chat in turns]
    return [
        {**turn, "content": [{"type": "text", "text": turn["content"]}]}
        if isinstance(turn.get("content"), str)
        else turn
        for turn in turns
    ]


def _typed_text_render(tokenizer):
    """The renderer for a vision model whose chat template skips plain text content, else None."""
    if "type" not in str(getattr(tokenizer, "chat_template", None)):
        return None
    render = tokenizer.apply_chat_template

    def typed(conversation, *args, **kwargs):
        return render(_typed_text(conversation), *args, **kwargs)

    def shows_text(form):
        try:
            return "probe" in form([{"role": "user", "content": "probe"}], tokenize = False)
        except Exception:
            return False

    return typed if not shows_text(render) and shows_text(typed) else None


@contextmanager
def tool_call_rendering(tokenizer, *datasets):
    """Adapt tool calls and text content to the chat template while TRL renders."""
    from utils.datasets.chat_templates import _drop_none_values

    features = str([getattr(dataset, "features", None) for dataset in datasets])
    has_tools = any(f"'{key}'" in features for key in _TOOL_FIELDS)
    typed = _typed_text_render(tokenizer)
    if not has_tools and typed is None:
        yield
        return
    own = vars(tokenizer).get("apply_chat_template")
    render = typed or tokenizer.apply_chat_template
    form = _tool_call_form(render) if has_tools else None

    def apply_chat_template(conversation, *args, **kwargs):
        if conversation and isinstance(conversation[0], list):
            chats = [adapted(_drop_none_values(turns)) for turns in conversation]
            return render(chats, *args, **kwargs)
        turns = _drop_none_values(conversation)
        if turns[-1].get("tool_calls") and kwargs.get("continue_final_message"):
            # A call has no text to continue; TRL cuts the prompt to what the reply shares with it.
            kwargs["continue_final_message"] = False
        return render(adapted(turns), *args, **kwargs)

    def adapted(turns):
        if form is not None:
            return form(turns)
        if turns[-1].get("tool_calls") and not _content_text(turns[-1].get("content")).strip():
            raise PreferenceConfigError(
                "A response is only a tool call, which this model's chat template does not render."
            )
        return _without_tool_calls(turns)

    for dataset in datasets if has_tools else ():
        columns = getattr(dataset, "column_names", ("chosen",))
        if dataset is not None and {"chosen", "completion"} & set(columns):
            _check_pairs_render_apart(dataset, apply_chat_template)
    tokenizer.apply_chat_template = apply_chat_template if has_tools else typed
    try:
        yield
    finally:
        del tokenizer.apply_chat_template
        if own is not None:
            tokenizer.apply_chat_template = own


def _prompt_messages(value: Any, system_prompt: Optional[str]) -> list[dict]:
    messages = _messages(value)
    if messages is None:
        text = _content_text(value).strip()
        if not text:
            raise EmptyRowError("A prompt row is empty.")
        messages = [{"role": "user", "content": text}]
    elif all(map(_is_empty, messages)):
        raise EmptyRowError("A prompt row is empty.")
    if system_prompt and messages[0]["role"] != "system":
        messages = [{"role": "system", "content": system_prompt}] + messages
    return messages


_TRANSCRIPT_TURN = re.compile(r"(?:^|\n\n)(Human|Assistant):[ \t]*")


def _conversation(value: Any) -> Optional[list[dict]]:
    """Chat turns, also from the plain "Human: ... Assistant: ..." text of HH-RLHF."""
    if not isinstance(value, str):
        return _messages(value)
    parts = _TRANSCRIPT_TURN.split(value.strip())
    if len(parts) < 5 or parts[0] or parts[1] != "Human":
        return None
    if parts[-2] == "Human":
        raise EmptyRowError("A transcript ends without a reply.")
    return [
        {"role": "user" if who == "Human" else "assistant", "content": text.strip()}
        for who, text in zip(parts[1::2], parts[2::2])
    ]


def _split_conversation(value: Any) -> tuple[Optional[list[dict]], list[dict]]:
    """A response column that holds the whole conversation: (prompt turns, final assistant reply)."""
    messages = _conversation(value)
    if messages is None:
        return None, _assistant(_content_text(value))
    if messages[-1]["role"] != "assistant":
        raise PreferenceConfigError(
            "A chosen / rejected conversation does not end on an assistant turn."
        )
    return messages[:-1] or None, messages[-1:]


def _assistant(text: str) -> list[dict]:
    return [{"role": "assistant", "content": text}]


def label_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value in (0, 1):
        return bool(value)
    text = str(value).strip().lower() if value is not None else ""
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise PreferenceConfigError(f"A KTO label must be true / false (or 1 / 0); got {value!r}.")


def _shared_prefix_row(
    chosen_messages: list[dict], rejected_messages: list[dict], system_prompt: Optional[str]
) -> dict:
    """The prompt is the longest shared prefix, never a final turn; each side keeps everything after it."""
    for messages in (chosen_messages, rejected_messages):
        if messages[-1]["role"] != "assistant":
            raise PreferenceConfigError(
                "A chosen / rejected conversation does not end on an assistant turn."
            )
    limit = min(len(chosen_messages), len(rejected_messages)) - 1
    # When the replies differ, a shared turn may have its reasoning in one of the two copies only.
    replies_differ = not _same_turn(chosen_messages[-1], rejected_messages[-1])
    history = []
    for left, right in zip(chosen_messages[:limit], rejected_messages):
        if replies_differ and not (left.get("thinking") and right.get("thinking")):
            same = _same_turn(_without_reasoning(left), _without_reasoning(right))
        else:
            same = _same_turn(left, right)
        if not same:
            break
        history.append({**right, **left})
    shared = len(history)
    if shared == 0:
        raise PreferenceConfigError(
            "No prompt column was found and the chosen / rejected conversations share no opening turns; "
            "set preference.prompt_column."
        )
    chosen, rejected = chosen_messages[shared:], rejected_messages[shared:]
    if _is_empty(chosen[-1]) or _is_empty(rejected[-1]):
        raise EmptyRowError("A chosen or rejected response is empty.")
    return {
        "prompt": _prompt_messages(history, system_prompt),
        "chosen": chosen,
        "rejected": rejected,
    }


def _without_reasoning(turn: dict) -> dict:
    """The prompt column may leave out the reasoning of its earlier turns."""
    return {k: v for k, v in turn.items() if k not in ("reasoning_content", "thinking")}


def _repeats(turn: dict, prompt_turn: dict) -> bool:
    left, right = (
        {**_without_reasoning(t), "content": t["content"].strip()} for t in (turn, prompt_turn)
    )
    return _same_turn(left, right)


def _after_system(turns: list[dict]) -> list[dict]:
    return turns[1:] if turns[0]["role"] == "system" else turns


def _after_whole_prompt(turns: list[dict], prompts: list[list[dict]], start: int) -> list[dict]:
    """The turns after one of `prompts` repeated at `start`, or none. Its system turn may differ."""
    for opening in map(_after_system, prompts):
        end = start + len(opening)
        if opening and end < len(turns) and all(map(_repeats, turns[start:end], opening)):
            # Two turns of one role in a row are still the prompt, such as an Alpaca input sent apart.
            if turns[end]["role"] != opening[-1]["role"]:
                return turns[end:]
    return []


def _completion_after_prompt(value: Any, prompts: list[list[dict]]) -> list[dict]:
    """A conversation that repeats one of `prompts` keeps every turn after it, not just the last reply."""
    messages = _messages(value)
    if messages is None:
        text = _content_text(value)
        if not text.strip():
            raise EmptyRowError("A chosen, rejected or completion response is empty.")
        return _assistant(text)
    if messages[-1]["role"] != "assistant":
        raise PreferenceConfigError("A response conversation does not end on an assistant turn.")
    if _is_empty(messages[-1]):
        raise EmptyRowError("A chosen, rejected or completion response is empty.")
    turns = _after_system(messages)
    if reply := _after_whole_prompt(turns, prompts, 0):
        return reply
    shared = 0
    for prompt_turns in prompts:
        limit, matched = min(len(prompt_turns), len(messages) - 1), 0
        while matched < limit and _same_turn(
            _without_reasoning(messages[matched]), _without_reasoning(prompt_turns[matched])
        ):
            matched += 1
        shared = max(shared, matched)
    if shared or messages[0]["role"] == "assistant":
        return messages[shared:]
    if turns[0]["role"] == "assistant":
        # A greeting may come before the prompt.
        for start in range(1, len(turns)):
            if reply := _after_whole_prompt(turns, prompts, start):
                return reply
        if not any(_repeats(turn, prompt_turns[-1]) for turn in turns for prompt_turns in prompts):
            return turns
    # Turns unrelated to the prompt column: only the final reply answers it.
    return messages[-1:]


def _responses_system(values: tuple, prompts: list[list[dict]]) -> Optional[str]:
    found = set()
    for messages in filter(None, map(_messages, values)):
        turns = _after_system(messages)
        system = "" if turns is messages else messages[0]["content"].strip()
        opens_on_reply = system and turns and turns[0]["role"] == "assistant"
        if opens_on_reply or any(
            _after_whole_prompt(turns, prompts, start) for start in range(len(turns))
        ):
            found.add(system)
    return found.pop() or None if len(found) == 1 else None


def _text_goes_first(cols: dict) -> bool:
    return str(cols.get("context")).lower() != "input"


def _prompt_cell(example: dict, cols: dict) -> Any:
    value, context = example[cols["prompt"]], example.get(cols.get("context"))
    if isinstance(context, str) and context.strip() and isinstance(value, (str, type(None))):
        value_text, context = (value or "").strip(), context.strip()
        if not _text_goes_first(cols):
            return f"{value_text}\n\n{context}".strip()
        if value_text and context not in value_text:
            return f"{context}\n\n{value_text}"
    return value


def _prompt_turns(
    example: dict, cols: dict, responses: tuple, system_prompt: Optional[str]
) -> tuple[list[dict], list[list[dict]]]:
    raw = _prompt_cell(example, cols)
    prompts = _prompt_prefixes(example, cols, raw)
    system_prompt = system_prompt or _responses_system(responses, prompts)
    if cols.get("context") and _text_goes_first(cols) and system_prompt:
        if (example[cols["context"]] or "").strip() in system_prompt:
            raw = example[cols["prompt"]]
    return _prompt_messages(raw, system_prompt), prompts


def _prompt_prefixes(example: dict, cols: dict, raw: Any) -> list[list[dict]]:
    """Prompt turns a response may repeat: the training prompt, and the bare cell if a text was joined."""
    prefixes = [_prompt_messages(raw, None)]
    value = example[cols["prompt"]]
    if value != raw and isinstance(value, str) and value.strip():
        prefixes.append(_prompt_messages(value, None))
    return prefixes


def _paired_row(example: dict, cols: dict, system_prompt: Optional[str]) -> dict:
    if cols.get("prompt") is not None:
        chosen, rejected = example[cols["chosen"]], example[cols["rejected"]]
        prompt, prompts = _prompt_turns(example, cols, (chosen, rejected), system_prompt)
        return {
            "prompt": prompt,
            "chosen": _completion_after_prompt(chosen, prompts),
            "rejected": _completion_after_prompt(rejected, prompts),
        }
    chosen_messages = _conversation(example[cols["chosen"]])
    rejected_messages = _conversation(example[cols["rejected"]])
    if chosen_messages is not None and rejected_messages is not None:
        return _shared_prefix_row(chosen_messages, rejected_messages, system_prompt)
    chosen_prompt, chosen = _split_conversation(example[cols["chosen"]])
    rejected_prompt, rejected = _split_conversation(example[cols["rejected"]])
    if _is_empty(chosen[0]) or _is_empty(rejected[0]):
        raise EmptyRowError("A chosen or rejected response is empty.")
    # Implicit prompt from the one side that is a conversation; the other is a plain reply.
    shared = chosen_prompt or rejected_prompt
    if shared is None:
        raise PreferenceConfigError(
            "No prompt column was found and the chosen / rejected values are plain text; set "
            "preference.prompt_column."
        )
    prompt = _prompt_messages(shared, system_prompt)
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


def _kto_row(example: dict, cols: dict, system_prompt: Optional[str]) -> dict:
    if cols.get("prompt") is not None:
        value = example[cols["completion"]]
        prompt, prompts = _prompt_turns(example, cols, (value,), system_prompt)
        completion = _completion_after_prompt(value, prompts)
    else:
        turns, completion = _split_conversation(example[cols["completion"]])
        if _is_empty(completion[0]):
            raise EmptyRowError("A KTO completion is empty.")
        if turns is None:
            raise PreferenceConfigError(
                "No prompt column was found and the completions are plain text; set preference.prompt_column."
            )
        prompt = _prompt_messages(turns, system_prompt)
    return {
        "prompt": prompt,
        "completion": completion,
        "label": label_value(example[cols["label"]]),
    }


def _row_features(dataset, cols: dict, method: str) -> dict:
    """The mapped columns; fixed, so an optional field may first appear after the first map batch."""
    from datasets import Value

    turns = turn_features(dataset, cols.values(), _turn_keys(dataset, cols.values(), _TOOL_FIELDS))
    if method == "kto":
        return {"prompt": turns, "completion": turns, "label": Value("bool")}
    return {"prompt": turns, "chosen": turns, "rejected": turns}


def _graded_reply(dataset, cols: dict) -> str:
    """Return the reply column a KTO label grades; `answer` can be the reference beside a graded attempt."""
    columns = list(dataset.column_names)
    completion = cols["completion"]
    rejected = _pick(columns, None, REJECTED_COLUMN_CANDIDATES, "rejected")
    if rejected is None or _pick(columns, None, CHOSEN_COLUMN_CANDIDATES, "chosen") is None:
        return completion
    features = dataset.features
    texts = [
        name
        for name in columns
        if name not in (cols["prompt"], cols["label"])
        and getattr(features[name], "dtype", None) in ("string", "large_string")
    ]
    replies = [name for name in texts if name != rejected]
    if rejected not in texts or completion not in replies or len(replies) < 2:
        return completion
    # A reply with a false label must be the rejected one (index True); a mere copy of the rejected
    # column matches the other rows too.
    seen, same = [0, 0], [dict.fromkeys(replies, 0) for _ in range(2)]
    rows = dataset.select(range(min(len(dataset), 10_000)))
    for row in rows.select_columns([cols["label"], *texts]):
        if row[rejected]:
            wrong = str(row[cols["label"]]).strip().lower() in _FALSE | {"0.0"}
            seen[wrong] += 1
            for name in replies:
                same[wrong][name] += row[name] == row[rejected]
    found = [
        name
        for name in replies
        if 2 * same[True][name] > seen[True] and 2 * same[False][name] <= seen[False]
    ]
    return found[0] if len(found) == 1 and not same[True][completion] else completion


def build_preference_dataset(
    dataset,
    method: str,
    settings: Optional[dict] = None,
):
    """Map a Hugging Face Dataset to TRL's conversational preference layout; returns (dataset, columns)."""
    from datasets import Value

    settings = settings or {}
    if method not in METHODS:
        raise PreferenceConfigError(f"Unknown preference method {method!r}.")
    columns = list(getattr(dataset, "column_names", None) or [])
    cols = resolve_columns(method, columns, settings, getattr(dataset, "features", None))
    if "completion" in cols and not settings.get("completion_column") and len(dataset):
        cols["completion"] = _graded_reply(dataset, cols)
    asked = "" if settings.get("prompt_column") else str(cols["prompt"]).lower()
    context = next((c for c in columns if c.lower() == "input"), None)
    if asked == "instruction" and context is not None:
        # Alpaca rows keep the text an instruction refers to in `input`; SFT and GRPO join them too.
        first_row = dataset[0] if len(dataset) else {}
        text_pair = all(
            isinstance(first_row.get(c), (str, type(None))) for c in (cols["prompt"], context)
        )
        if context not in cols.values() and text_pair:
            cols["context"] = context
    elif asked in READING_PROMPTS and len(dataset):
        # Two pairs can share the chosen reply and differ in the rejected one.
        text = reading_column(dataset, cols.values(), rejected = cols.get("rejected"))
        question = dataset.select_columns([cols["prompt"]])[0][cols["prompt"]]
        if text is not None and isinstance(question, (str, type(None))):
            cols["context"] = text
    system_prompt = (settings.get("system_prompt") or "").strip() or None
    desc = f"Building {method_label(method)} pairs"

    # `datasets` keys its cache on this function's code, not its callees: edit it when the rows change.
    def _rows(example):
        system = _row_system_prompt(example, system_prompt, cols.values())
        if method == "kto" and "completion" in cols:
            return [_kto_row(example, cols, system)]
        row = _paired_row(example, cols, system)
        if method != "kto":
            return [row]
        return [
            {"prompt": row["prompt"], "completion": row[key], "label": label}
            for key, label in (("chosen", True), ("rejected", False))
        ]

    features = _row_features(dataset, cols, method)
    if "tools" not in columns or "tools" in cols.values():
        return map_rows(dataset, _rows, features, EmptyRowError, desc), cols

    def _rows_with_tools(example):
        tools = tools_cell(example)
        return [{**row, "tools": tools} for row in _rows(example)]

    features["tools"] = Value("string")
    mapped = map_rows(dataset, _rows_with_tools, features, EmptyRowError, desc)
    return mapped, {**cols, "tools": "tools"}


def fit_rows_with_tools(
    dataset,
    tokenizer,
    config: dict,
    max_prompt_length: Optional[int] = None,
):
    """Drops tool rows that overflow the context; the limits in `config` may grow."""
    limit = config["max_length"]
    longest = {"max_prompt_length": 0, "max_completion_length": 0}
    kept = []
    for index, row in enumerate(dataset):
        if not row["tools"]:
            kept.append(index)
            continue

        def render(turns, **kwargs):
            return tokenizer.apply_chat_template(
                turns, tokenize = False, **row_tools_kwargs(row), **kwargs
            )

        ends_on_reply = row["prompt"][-1]["role"] == "assistant"
        prompt_text = render(row["prompt"], add_generation_prompt = not ends_on_reply)
        # One token of room at each end: older TRL adds a BOS and an EOS.
        prompt, answer = text_token_count(tokenizer, prompt_text) + 1, 0
        for key in ("chosen", "rejected", "completion"):
            if row.get(key):
                text = render(row["prompt"] + row[key])
                start = len(commonprefix([prompt_text, text]))
                answer = max(answer, text_token_count(tokenizer, text[start:]) + 1)
        if prompt + answer > limit or prompt > (max_prompt_length or limit):
            continue
        kept.append(index)
        longest["max_prompt_length"] = max(longest["max_prompt_length"], prompt)
        longest["max_completion_length"] = max(longest["max_completion_length"], answer)
    if not kept:
        raise PreferenceConfigError(
            f"In every row the tools, the prompt and the answer are longer than the context length ({limit:,} "
            "tokens). Raise the context length, or shorten the tool descriptions."
        )
    for key, tokens in longest.items():
        if config.get(key) is not None:
            config[key] = max(config[key], tokens)
    dropped = len(dataset) - len(kept)
    return (dataset.select(kept) if dropped else dataset), dropped


def long_prompt_warning(given: int, dataset, config: dict) -> Optional[str]:
    """Warns about long prompts TRL dropped or cut; `dataset` must be the trainer's own."""
    if not hasattr(dataset, "__len__"):
        return None
    dropped = given - len(dataset)
    if dropped > 0:
        return (
            f"Left out {dropped:,} of {given:,} rows: the prompt alone fills the context length "
            f"({config['max_length']:,} tokens). Raise the context length to train on them."
        )
    limit, column = config.get("max_prompt_length"), "prompt_input_ids"
    if not limit or column not in (getattr(dataset, "column_names", None) or ()):
        return None
    import pyarrow.compute as pc

    cut = 0
    for table in dataset.select_columns([column]).with_format("arrow").iter(1000):
        lengths = pc.list_value_length(table[column])
        # A cut prompt has the limit as its length, and one more where TRL adds a BOS.
        cut += sum(limit <= length <= limit + 1 for length in lengths.to_pylist())
    if not cut:
        return None
    return (
        f"The start of {cut:,} of {given:,} prompts is cut off: they are longer than the {limit:,} tokens kept "
        "for a prompt. Raise the context length, or max_prompt_length if you set it, to train on whole prompts."
    )


def skipped_rows(dataset, mapped, method: str, columns: dict) -> int:
    per_row = 2 if method == "kto" and "completion" not in columns else 1
    return len(dataset) - len(mapped) // per_row


def preference_config_kwargs(
    method: str, settings: Optional[dict], max_seq_length: int, config_fields: Iterable[str]
) -> dict:
    """Keeps only fields the installed TRL defines: TRL 1.x dropped max_prompt_length from DPO and KTO."""
    settings = settings or {}
    fields = set(config_fields or ())
    max_length = int(max_seq_length)
    max_prompt = settings.get("max_prompt_length")
    if max_prompt is None:
        max_prompt = max(8, max_length // 2)
    kwargs: dict[str, Any] = {
        "max_length": max_length,
        "max_prompt_length": int(max_prompt),
        "max_completion_length": max(8, max_length - int(max_prompt)),
        "remove_unused_columns": False,
    }
    if settings.get("beta") is not None:
        kwargs["beta"] = float(settings["beta"])
    if method == "dpo" and settings.get("loss_type") is not None:
        kwargs["loss_type"] = settings["loss_type"]
    if method == "kto":
        if settings.get("loss_type") is not None:
            kwargs["loss_type"] = settings["loss_type"]
        for key in ("desirable_weight", "undesirable_weight"):
            if settings.get(key) is not None:
                kwargs[key] = float(settings[key])
    if fields:
        kwargs = {k: v for k, v in kwargs.items() if k in fields}
    return kwargs


def total_preference_steps(
    num_rows: int, batch_size: int, grad_accum: int, epochs: float, max_steps: int
) -> int:
    if max_steps and max_steps > 0:
        return int(max_steps)
    per_step = max(1, int(batch_size) * int(grad_accum))
    per_epoch = math.ceil(max(0, int(num_rows)) / per_step)
    return max(1, math.ceil(per_epoch * float(epochs or 1)))


# TRL log keys (DPO, ORPO, KTO) to the names Studio streams in rl_metrics.
_PREFERENCE_KEYS = {
    "rewards/chosen": "chosen_reward",
    "rewards/rejected": "rejected_reward",
    "rewards/margins": "reward_margin",
    "rewards/accuracies": "reward_accuracy",
    "logps/chosen": "chosen_logp",
    "logps/rejected": "rejected_logp",
    "kl": "kl",
    "log_odds_ratio": "log_odds_ratio",
    "nll_loss": "nll_loss",
}


def is_preference_log(logs: Optional[dict]) -> bool:
    return bool(logs) and any(
        key in logs for key in ("rewards/chosen", "rewards/rejected", "rewards/margins")
    )


def preference_metrics_from_logs(logs: Optional[dict]) -> Optional[dict]:
    if not logs:
        return None
    out: dict[str, Any] = {}
    for prefix, out_prefix in (("", ""), ("eval_", "eval_")):
        for key, name in _PREFERENCE_KEYS.items():
            value = _finite(logs.get(prefix + key))
            if value is not None:
                out[out_prefix + name] = value
    if not any(k in out for k in ("chosen_reward", "rejected_reward", "eval_chosen_reward")):
        return None
    if "reward_margin" not in out and "chosen_reward" in out and "rejected_reward" in out:
        out["reward_margin"] = out["chosen_reward"] - out["rejected_reward"]
    return out
