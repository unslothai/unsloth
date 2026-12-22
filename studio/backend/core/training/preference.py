# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Preference training in Studio (DPO, ORPO, KTO): column resolution, the dataset mapping to TRL's
conversational layouts, the trainer config fields and the preference metrics.

Importing this module needs no torch, so the route validates with the same code the worker runs.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional

from .grpo import _content_text, _finite, _message_text, _row_system_prompt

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
_TRUE = frozenset({"true", "1", "yes", "y", "good", "desirable", "chosen", "positive"})
_FALSE = frozenset({"false", "0", "no", "n", "bad", "undesirable", "rejected", "negative"})


class PreferenceConfigError(ValueError):
    """A preference request the worker cannot run; shown to the user as the run's error."""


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


def _messages(value: Any) -> Optional[list[dict]]:
    """Normalize roles and content, retaining the assistant reasoning used by chat templates."""
    if not (isinstance(value, (list, tuple)) and value and all(isinstance(m, dict) for m in value)):
        return None
    out = []
    for m in value:
        role = str(m.get("role") or m.get("from") or "user").strip().lower()
        role = {"human": "user", "gpt": "assistant"}.get(role, role)
        message = {"role": role, "content": _message_text(m)}
        # Preference pairs can differ only in their reasoning. Let the model's
        # chat template decide how to render it, including the thinking tags.
        reasoning = m.get("reasoning_content")
        if role == "assistant" and isinstance(reasoning, str) and reasoning:
            message["reasoning_content"] = reasoning
        out.append(message)
    return out


def _prompt_messages(value: Any, system_prompt: Optional[str]) -> list[dict]:
    messages = _messages(value)
    if messages is None:
        text = _content_text(value).strip()
        if not text:
            raise PreferenceConfigError("A prompt row is empty.")
        messages = [{"role": "user", "content": text}]
    if system_prompt and messages[0]["role"] != "system":
        messages = [{"role": "system", "content": system_prompt}] + messages
    return messages


def _split_conversation(value: Any) -> tuple[Optional[list[dict]], list[dict]]:
    """A response column that holds the whole conversation: (prompt turns, final assistant reply)."""
    messages = _messages(value)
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
    shared = 0
    while shared < limit and chosen_messages[shared] == rejected_messages[shared]:
        shared += 1
    if shared == 0:
        raise PreferenceConfigError(
            "No prompt column was found and the chosen / rejected conversations share no opening turns; "
            "set preference.prompt_column."
        )
    chosen, rejected = chosen_messages[shared:], rejected_messages[shared:]
    if not chosen[-1]["content"].strip() or not rejected[-1]["content"].strip():
        raise PreferenceConfigError("A chosen or rejected response is empty.")
    return {
        "prompt": _prompt_messages(chosen_messages[:shared], system_prompt),
        "chosen": chosen,
        "rejected": rejected,
    }


def _trimmed(turns: list[dict]) -> list[dict]:
    return [{**turn, "content": turn["content"].strip()} for turn in turns]


def _after_system(turns: list[dict]) -> list[dict]:
    return turns[1:] if turns[0]["role"] == "system" else turns


def _after_whole_prompt(turns: list[dict], prompts: list[list[dict]], start: int) -> list[dict]:
    """The turns after one of `prompts` repeated at `start`, or none. Its system turn and the whitespace
    around a turn may differ."""
    for opening in map(_after_system, prompts):
        end = start + len(opening)
        if opening and _trimmed(turns[start:end]) == _trimmed(opening) and end < len(turns):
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
            raise PreferenceConfigError("A chosen, rejected or completion response is empty.")
        return _assistant(text)
    if messages[-1]["role"] != "assistant":
        raise PreferenceConfigError("A response conversation does not end on an assistant turn.")
    if not messages[-1]["content"].strip():
        raise PreferenceConfigError("A chosen, rejected or completion response is empty.")
    turns = _after_system(messages)
    if reply := _after_whole_prompt(turns, prompts, 0):
        return reply
    shared = 0
    for prompt_turns in prompts:
        limit, matched = min(len(prompt_turns), len(messages) - 1), 0
        while matched < limit and messages[matched] == prompt_turns[matched]:
            matched += 1
        shared = max(shared, matched)
    if shared or messages[0]["role"] == "assistant":
        return messages[shared:]
    if turns[0]["role"] == "assistant":
        # A greeting may come before the prompt.
        for start in range(1, len(turns)):
            if reply := _after_whole_prompt(turns, prompts, start):
                return reply
        asked = [_trimmed(prompt_turns)[-1] for prompt_turns in prompts]
        if not any(turn in asked for turn in _trimmed(turns)):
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
    chosen_messages = _messages(example[cols["chosen"]])
    rejected_messages = _messages(example[cols["rejected"]])
    if chosen_messages is not None and rejected_messages is not None:
        return _shared_prefix_row(chosen_messages, rejected_messages, system_prompt)
    chosen_prompt, chosen = _split_conversation(example[cols["chosen"]])
    rejected_prompt, rejected = _split_conversation(example[cols["rejected"]])
    # Implicit prompt from the one side that is a conversation; the other is a plain reply.
    shared = chosen_prompt or rejected_prompt
    if shared is None:
        raise PreferenceConfigError(
            "No prompt column was found and the chosen / rejected values are plain text; set "
            "preference.prompt_column."
        )
    prompt = _prompt_messages(shared, system_prompt)
    if not chosen[0]["content"].strip() or not rejected[0]["content"].strip():
        raise PreferenceConfigError("A chosen or rejected response is empty.")
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


def _reasoning_schema(dataset, cols: dict, method: str) -> dict:
    """Keep the Arrow schema stable when reasoning first appears after the first map batch."""
    features = getattr(dataset, "features", None) or {}
    for name in cols.values():
        column = features.get(name)
        turn = (
            column[0] if isinstance(column, list) and column else getattr(column, "feature", None)
        )
        if isinstance(turn, dict) and "reasoning_content" in turn:
            from datasets import Features, Value

            messages = [
                {
                    "role": Value("string"),
                    "content": Value("string"),
                    "reasoning_content": Value("string"),
                }
            ]
            if method == "kto":
                output = {"prompt": messages, "completion": messages, "label": Value("bool")}
            else:
                output = {"prompt": messages, "chosen": messages, "rejected": messages}
            return {"features": Features(output)}
    return {}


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

    if method != "kto":
        mapped = dataset.map(
            lambda example: _paired_row(example, cols, _system(example)),
            remove_columns = columns,
            desc = desc,
            **_reasoning_schema(dataset, cols, method),
        )
        return mapped, cols

    if "completion" in cols:

        def _kto_row(example):
            if cols.get("prompt") is not None:
                raw = _prompt_cell(example, cols)
                return {
                    "prompt": _prompt_messages(raw, _system(example)),
                    "completion": _completion_after_prompt(
                        example[cols["completion"]], _prompt_prefixes(example, cols, raw)
                    ),
                    "label": label_value(example[cols["label"]]),
                }
            completion_prompt, completion = _split_conversation(example[cols["completion"]])
            if completion_prompt is not None:
                prompt = _prompt_messages(completion_prompt, _system(example))
            else:
                raise PreferenceConfigError(
                    "No prompt column was found and the completions are plain text; set preference.prompt_column."
                )
            if not completion[0]["content"].strip():
                raise PreferenceConfigError("A KTO completion is empty.")
            return {
                "prompt": prompt,
                "completion": completion,
                "label": label_value(example[cols["label"]]),
            }

        return dataset.map(
            _kto_row, remove_columns = columns, desc = desc, **_reasoning_schema(dataset, cols, method)
        ), cols

    # Paired data for KTO: every pair becomes a desirable and an undesirable row.
    def _unpair(batch):
        out = {"prompt": [], "completion": [], "label": []}
        n = len(batch[columns[0]]) if columns else 0
        for i in range(n):
            example = {c: batch[c][i] for c in columns}
            row = _paired_row(example, cols, _system(example))
            for key, label in (("chosen", True), ("rejected", False)):
                out["prompt"].append(row["prompt"])
                out["completion"].append(row[key])
                out["label"].append(label)
        return out

    mapped = dataset.map(
        _unpair,
        batched = True,
        remove_columns = columns,
        desc = desc,
        **_reasoning_schema(dataset, cols, method),
    )
    return mapped, cols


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
