# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Preference training in Studio (DPO, ORPO, KTO): column resolution, the dataset mapping to TRL's
conversational layouts, the trainer config fields and the preference metrics.

Importing this module needs no torch, so the route validates with the same code the worker runs.
"""

from __future__ import annotations

import json
import math
import re
from contextlib import contextmanager
from typing import Any, Iterable, Optional

from .grpo import (
    _content_text,
    _finite,
    _messages as _chat_messages,
    _reasoning_message_features,
    _row_system_prompt,
    _turn_keys,
    map_rows,
)

METHODS = ("dpo", "orpo", "kto")
METHOD_LABELS = {"dpo": "DPO", "orpo": "ORPO", "kto": "KTO"}
# Loss variants present in DPOConfig from TRL 0.18 through 1.x.
DPO_LOSS_TYPES = ("sigmoid", "ipo", "hinge")
KTO_LOSS_TYPES = ("kto", "apo_zero_unpaired")
PROMPT_COLUMN_CANDIDATES = ("prompt", "question", "instruction", "query", "input")
CHOSEN_COLUMN_CANDIDATES = ("chosen", "chosen_response", "response_chosen")
REJECTED_COLUMN_CANDIDATES = ("rejected", "rejected_response", "dispreferred", "response_rejected")
COMPLETION_COLUMN_CANDIDATES = ("completion", "response", "output", "answer")
LABEL_COLUMN_CANDIDATES = ("label", "desirable", "is_desirable", "preferred")
_TOOL_FIELDS = ("name", "tool_call_id", "tool_calls")
_TRUE = frozenset({"true", "1", "yes", "y", "good", "desirable", "chosen", "positive"})
_FALSE = frozenset({"false", "0", "no", "n", "bad", "undesirable", "rejected", "negative"})


class PreferenceConfigError(ValueError):
    """A preference request the worker cannot run; shown to the user as the run's error."""


class EmptyRowError(PreferenceConfigError):
    """One row with an empty prompt or response: it is left out, not a reason to refuse the dataset."""


def method_label(method: Optional[str]) -> str:
    return METHOD_LABELS.get(str(method or ""), "Preference")


# ---------------------------------------------------------------- columns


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


def resolve_columns(method: str, column_names: Iterable[str], settings: dict) -> dict:
    """The dataset columns a run reads: {prompt, chosen, rejected} for DPO / ORPO; KTO reads
    {prompt, completion, label}, or paired chosen / rejected columns that it splits into two rows."""
    columns = list(column_names or [])
    settings = settings or {}
    prompt = _pick(columns, settings.get("prompt_column"), PROMPT_COLUMN_CANDIDATES, "prompt")
    chosen = _pick(columns, settings.get("chosen_column"), CHOSEN_COLUMN_CANDIDATES, "chosen")
    rejected = _pick(
        columns, settings.get("rejected_column"), REJECTED_COLUMN_CANDIDATES, "rejected"
    )
    if method == "kto":
        completion = _pick(
            columns,
            settings.get("completion_column"),
            [c for c in COMPLETION_COLUMN_CANDIDATES if c != prompt],
            "completion",
        )
        label = _pick(columns, settings.get("label_column"), LABEL_COLUMN_CANDIDATES, "label")
        if completion is not None and label is not None:
            return {"prompt": prompt, "completion": completion, "label": label}
        if chosen is not None and rejected is not None:
            return {"prompt": prompt, "chosen": chosen, "rejected": rejected}
        raise PreferenceConfigError(
            "KTO needs a completion column and a true / false label column (set preference.completion_column "
            "and preference.label_column), or paired chosen / rejected columns. Columns: "
            + ", ".join(columns)
        )
    if chosen is None or rejected is None:
        raise PreferenceConfigError(
            f"{method_label(method)} needs a chosen and a rejected column; set preference.chosen_column and "
            "preference.rejected_column. Columns: " + ", ".join(columns)
        )
    if chosen == rejected:
        raise PreferenceConfigError("The chosen and rejected columns must differ.")
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


# ---------------------------------------------------------------- rows


def _iso_text(value: Any) -> str:
    """The JSON loader reads date strings as timestamps; write them back as dates."""
    text = value.isoformat() if hasattr(value, "isoformat") else str(value)
    return text.removesuffix("T00:00:00")


def _tool_calls(calls: Any) -> list[dict]:
    from utils.datasets.chat_templates import _drop_none_values, _json_cell

    # Only a JSON string can hold a null the dataset wrote; Arrow adds nulls to loaded dicts.
    clean = (lambda value: value) if isinstance(calls, str) else _drop_none_values
    calls = _json_cell(calls)
    out = []
    for call in calls if isinstance(calls, list) else ():
        function = (call.get("function") or call) if isinstance(call, dict) else None
        if not isinstance(function, dict):
            continue
        arguments = function.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(clean(arguments or {}), ensure_ascii = False, default = _iso_text)
        out.append(
            {
                "id": call.get("id"),
                "type": "function",
                "function": {"name": function.get("name"), "arguments": arguments},
            }
        )
    return out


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
            texts = [render(row["prompt"] + reply, tokenize = False) for reply in pair]
        except PreferenceConfigError:
            raise
        except Exception:
            continue  # TRL renders the same rows next and reports the error.
        if texts[0] == texts[1]:
            raise PreferenceConfigError(
                "A chosen and rejected response differ only in their tool calls or the text next "
                "to them, which this model's chat template does not render."
            )


@contextmanager
def tool_call_rendering(tokenizer, dataset):
    """Adapt the tool calls to the chat template while TRL renders the pairs."""
    from utils.datasets.chat_templates import _drop_none_values

    features = str(getattr(dataset, "features", None))
    if not any(f"'{key}'" in features for key in _TOOL_FIELDS):
        yield
        return
    own = vars(tokenizer).get("apply_chat_template")
    render = tokenizer.apply_chat_template
    form = _tool_call_form(render)

    def apply_chat_template(conversation, *args, **kwargs):
        turns = _drop_none_values(conversation)
        if turns[-1].get("tool_calls") and kwargs.get("continue_final_message"):
            # A call has no text to continue; TRL cuts the prompt to what the reply shares with it.
            kwargs["continue_final_message"] = False
        if form is not None:
            return render(form(turns), *args, **kwargs)
        if turns[-1].get("tool_calls") and not _content_text(turns[-1].get("content")).strip():
            raise PreferenceConfigError(
                "A response is only a tool call, which this model's chat template does not render."
            )
        return render(_without_tool_calls(turns), *args, **kwargs)

    _check_pairs_render_apart(dataset, apply_chat_template)
    tokenizer.apply_chat_template = apply_chat_template
    try:
        yield
    finally:
        del tokenizer.apply_chat_template
        if own is not None:
            tokenizer.apply_chat_template = own


def _messages(value: Any) -> Optional[list[dict]]:
    messages = _chat_messages(value)
    if messages is None:
        return None
    for source, message in zip(value, messages):
        if message["role"] == "assistant" and source.get("tool_calls"):
            tool_calls = _tool_calls(source["tool_calls"])
            if tool_calls:
                message["tool_calls"] = tool_calls
        if message["role"] == "tool":
            for key in ("tool_call_id", "name"):
                if source.get(key) not in (None, ""):
                    message[key] = str(source[key])
    return messages


def _is_empty(message: dict) -> bool:
    """No text (missing or only whitespace) and no tool call."""
    return not message["content"].strip() and not message.get("tool_calls")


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
    """A KTO label: booleans, 0 / 1, and words like true / false, good / bad."""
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
    """Implicit prompt from two conversations: their longest shared prefix (never a final turn);
    each side keeps everything after it, so histories that diverge early are not rewritten."""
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
    """The same turn, though its reasoning and the whitespace around its text may differ."""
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
    """A response next to an explicit prompt column. A conversation that repeats one of `prompts` keeps
    every turn after it, so multi-turn completions are not cut down to their last reply."""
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


def _prompt_cell(example: dict, cols: dict) -> Any:
    value, context = example[cols["prompt"]], example.get(cols.get("context"))
    if isinstance(context, str) and context.strip() and isinstance(value, (str, type(None))):
        return f"{(value or '').strip()}\n\n{context.strip()}".strip()
    return value


def _prompt_prefixes(example: dict, cols: dict, raw: Any) -> list[list[dict]]:
    """Prompt turns a response conversation may repeat: the training prompt, or the instruction alone
    when an Alpaca input was joined to it."""
    prefixes = [_prompt_messages(raw, None)]
    value = example[cols["prompt"]]
    if value != raw and isinstance(value, str) and value.strip():
        prefixes.append(_prompt_messages(value, None))
    return prefixes


def _paired_row(example: dict, cols: dict, system_prompt: Optional[str]) -> dict:
    if cols.get("prompt") is not None:
        raw = _prompt_cell(example, cols)
        prompts = _prompt_prefixes(example, cols, raw)
        return {
            "prompt": _prompt_messages(raw, system_prompt),
            "chosen": _completion_after_prompt(example[cols["chosen"]], prompts),
            "rejected": _completion_after_prompt(example[cols["rejected"]], prompts),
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
        raw = _prompt_cell(example, cols)
        prompt = _prompt_messages(raw, system_prompt)
        completion = _completion_after_prompt(
            example[cols["completion"]], _prompt_prefixes(example, cols, raw)
        )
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

    text = Value("string")
    turns = _reasoning_message_features(dataset, cols.values())
    turn = turns[0] if turns else {"role": text, "content": text}
    call = {"id": text, "type": text, "function": {"name": text, "arguments": text}}
    for key in sorted(_turn_keys(dataset, cols.values(), _TOOL_FIELDS)):
        turn = {**turn, key: [call] if key == "tool_calls" else text}
    if method == "kto":
        return {"prompt": [turn], "completion": [turn], "label": Value("bool")}
    return {"prompt": [turn], "chosen": [turn], "rejected": [turn]}


def build_preference_dataset(
    dataset,
    method: str,
    settings: Optional[dict] = None,
):
    """Map a Hugging Face Dataset to TRL's conversational preference layout:
    DPO / ORPO prompt, chosen, rejected; KTO prompt, completion, label. Returns (dataset, columns)."""
    settings = settings or {}
    if method not in METHODS:
        raise PreferenceConfigError(f"Unknown preference method {method!r}.")
    columns = list(getattr(dataset, "column_names", None) or [])
    cols = resolve_columns(method, columns, settings)
    if not settings.get("prompt_column") and str(cols["prompt"]).lower() == "instruction":
        # Alpaca rows keep the text an instruction refers to in `input`; SFT and GRPO join them too.
        context = next((c for c in columns if c.lower() == "input"), None)
        first_row = dataset[0] if len(dataset) else {}
        text_pair = all(
            isinstance(first_row.get(c), (str, type(None))) for c in (cols["prompt"], context)
        )
        if context is not None and context not in cols.values() and text_pair:
            cols["context"] = context
    system_prompt = (settings.get("system_prompt") or "").strip() or None
    desc = f"Building {method_label(method)} pairs"

    def _system(example):
        return _row_system_prompt(example, system_prompt, cols.values())

    def _rows(example):
        if method == "kto" and "completion" in cols:
            return [_kto_row(example, cols, _system(example))]
        row = _paired_row(example, cols, _system(example))
        if method != "kto":
            return [row]
        # Paired data for KTO: every pair becomes a desirable and an undesirable row.
        return [
            {"prompt": row["prompt"], "completion": row[key], "label": label}
            for key, label in (("chosen", True), ("rejected", False))
        ]

    features = _row_features(dataset, cols, method)
    return map_rows(dataset, _rows, features, EmptyRowError, desc), cols


def skipped_rows(dataset, mapped, method: str, columns: dict) -> int:
    """Rows of `dataset` that build_preference_dataset left out."""
    per_row = 2 if method == "kto" and "completion" not in columns else 1
    return len(dataset) - len(mapped) // per_row


# ---------------------------------------------------------------- trainer arguments and metrics


def preference_config_kwargs(
    method: str, settings: Optional[dict], max_seq_length: int, config_fields: Iterable[str]
) -> dict:
    """The DPOConfig / ORPOConfig / KTOConfig fields Studio sets, kept to the ones the installed TRL
    defines (TRL 1.x dropped max_prompt_length from DPO and KTO). An unset optional keeps TRL's default."""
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
    """The preference numbers in one trainer log record; eval_ keys land as eval_<name>."""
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
