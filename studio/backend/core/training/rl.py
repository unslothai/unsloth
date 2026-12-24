# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""DPO, ORPO and GRPO for Studio: dataset shaping and trainer construction.

No vLLM: Unsloth uses it only when the model has a ``vllm_engine``, which Studio never loads.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

OBJECTIVES = ("sft", "dpo", "orpo", "grpo")
PREFERENCE_OBJECTIVES = ("dpo", "orpo")
RL_ROLES = {
    "dpo": ("prompt", "chosen", "rejected", "system"),
    "orpo": ("prompt", "chosen", "rejected", "system"),
    "grpo": ("prompt", "answer", "system"),
}
_REQUIRED_ROLES = {
    "dpo": ("chosen", "rejected"),
    "orpo": ("chosen", "rejected"),
    "grpo": ("prompt",),
}
_AUTO_ROLE_NAMES = {
    "prompt": ("prompt", "question", "instruction", "problem", "query", "input"),
    "answer": (
        "answer",
        "solution",
        "final_answer",
        "target",
        "label",
        "output",
        "response",
        "completion",
    ),
    "chosen": ("chosen", "accepted", "preferred"),
    "rejected": ("rejected", "dispreferred"),
    "system": ("system", "system_prompt"),
}
_RL_ROW_KEYS = ("prompt", "answer", "chosen", "rejected")
_TRL_SCHEMA_KEYS = ("messages", "completion", "label")
# GRPOTrainer feeds a column with one of these names to the processor as images; RL here is
# text-only (image datasets are refused), so such a column is not real image data.
_TRL_IMAGE_KEYS = ("image", "images")
# Names TRL's GRPOTrainer passes to every reward itself (grpo_trainer.py, the reward_func call and
# the reward_kwargs it adds), so a dataset column with one of them collides or is overwritten.
_REWARD_CALL_KEYS = (
    "prompts",
    "completions",
    "completion_ids",
    "trainer_state",
    "log_extra",
    "log_metric",
    "environments",
)
REWARD_ISOLATION_METRIC = "sandbox/python_rewards_os_isolation"
DEFAULT_BETA = {"dpo": 0.1, "orpo": 0.1, "grpo": 0.0}
# variant -> (loss_type, importance_sampling_level); gspo = sequence-level dr_grpo.
GRPO_VARIANTS = {
    "dapo": ("dapo", "token"),
    "dr_grpo": ("dr_grpo", "token"),
    "bnpo": ("bnpo", "token"),
    "grpo": ("grpo", "token"),
    "gspo": ("dr_grpo", "sequence"),
}
# Unsloth's GRPO patch still logs the pre-0.20 TRL key completion_length next to completions/*.
_RL_LOG_PREFIXES = (
    "reward",
    "rewards/",
    "kl",
    "completions/",
    "completion_length",
    "frac_reward_zero_std",
    "logps/",
    "nll_loss",
    "log_odds",
)


def install_fsdp_import_stub() -> bool:
    """Stub FSDP for torch wheels lacking ``torch._C._distributed_c10d`` (Windows ROCm).

    GRPO never wraps the model in FSDP. Call before importing unsloth."""
    import sys
    import types

    try:
        import torch.distributed.fsdp  # noqa: F401
        return False
    except Exception:
        for name in [n for n in sys.modules if n.startswith("torch.distributed.fsdp")]:
            sys.modules.pop(name, None)

    class FullyShardedDataParallel:  # never instantiated without a process group
        pass

    stub = types.ModuleType("torch.distributed.fsdp")
    stub.FullyShardedDataParallel = FullyShardedDataParallel
    sys.modules["torch.distributed.fsdp"] = stub
    try:
        import torch.distributed as dist
        dist.fsdp = stub
    except Exception:
        pass
    return True


def _is_reward_mean(key: Any) -> bool:
    return isinstance(key, str) and key.startswith("rewards/") and key.endswith("/mean")


def rl_log_metrics(logs: dict) -> Optional[dict]:
    """RL log keys the fixed progress fields have no slot for. A reward that scored nothing (TRL
    logs NaN) stays as None, so its chart series shows the gap instead of disappearing."""
    out = {}
    for key, value in logs.items():
        if not isinstance(key, str) or not key.startswith(_RL_LOG_PREFIXES):
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            if _is_reward_mean(key) and isinstance(value, float) and math.isnan(value):
                out[key] = None
            continue
        out[key] = float(value)
    return out or None


UNSCORED_STEP_WARNING = (
    "Every reward returned no score (None) for a whole step, so that step had no learning "
    "signal. Check that each reward returns a number for every completion."
)


def rl_unscored_step(logs: dict) -> bool:
    """True when the step logged per-reward means and every one is NaN: TRL's "All reward
    functions returned None", which otherwise only reaches the server log."""
    means = [v for k, v in logs.items() if _is_reward_mean(k)]
    return bool(means) and all(v is None or (isinstance(v, float) and math.isnan(v)) for v in means)


_TRL_ROW_COLUMNS = ("tools", "chat_template_kwargs")
_STUDIO_COLUMN_PREFIX = "_studio_"
_RL_OUTPUT_COLUMNS = {
    "grpo": frozenset({"prompt", "answer"}),
    "dpo": frozenset({"prompt", "chosen", "rejected"}),
    "orpo": frozenset({"prompt", "chosen", "rejected"}),
}


def normalize_objective(value: Any) -> str:
    objective = str(value or "sft").strip().lower()
    return objective if objective in OBJECTIVES else "sft"


_IGNORE_ROLE = "ignore"


def resolve_role_columns(
    columns: list[str],
    objective: str,
    mapping: Optional[dict] = None,
) -> dict[str, str]:
    """role -> column. Explicit mapping wins; otherwise match common column names."""
    roles = RL_ROLES[objective]
    resolved: dict[str, str] = {}
    for column, role in (mapping or {}).items():
        if isinstance(column, str) and column in columns and role in roles and role not in resolved:
            resolved[role] = column
    for role in roles:
        if role in resolved:
            continue
        for name in _AUTO_ROLE_NAMES[role]:
            match = next(
                (
                    c
                    for c in columns
                    if c.lower() == name and (mapping or {}).get(c) != _IGNORE_ROLE
                ),
                None,
            )
            if match and match not in resolved.values():
                resolved[role] = match
                break
    missing = [r for r in _REQUIRED_ROLES[objective] if r not in resolved]
    if missing:
        raise ValueError(
            f"{objective.upper()} needs dataset columns for: {', '.join(missing)}. "
            f"Map them under Column roles (found columns: {', '.join(columns)})."
        )
    return resolved


# function_call/observation stay for _sharegpt_tool_turns.
_SHAREGPT_ROLES = {"human": "user", "gpt": "assistant"}


def _content_text(content):
    """A message's text: text parts of a content list joined by newlines, else the cell as text."""
    from utils.datasets.cells import cell_text

    if isinstance(content, list):
        return "\n".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and part.get("type") == "text" and part.get("text")
        )
    return cell_text(content)


def _as_messages(value: Any, role: str) -> list[dict]:
    if isinstance(value, dict) and ({"content", "role", "from", "value"} & value.keys()):
        value = [value]  # one message per cell, as some preference sets store chosen/rejected
    if (
        isinstance(value, list)
        and value
        and all(isinstance(m, dict) and m.get("from") is not None and "value" in m for m in value)
    ):
        from utils.datasets.chat_templates import _sharegpt_tool_turns
        value, _ = _sharegpt_tool_turns(
            [
                {"role": _SHAREGPT_ROLES.get(speaker, speaker), "content": m["value"]}
                for m in value
                for speaker in [str(m["from"]).strip().lower()]
            ]
        )
    if isinstance(value, list) and all(
        isinstance(m, dict) and ("content" in m or "role" in m) for m in value
    ):
        # Extra fields (tool_calls, tool_call_id) carry the answer when content is null or absent.
        return [
            {
                **{k: v for k, v in m.items() if v is not None},
                "role": str(m.get("role") or role),
                "content": None if m.get("content") is None else _content_text(m["content"]),
            }
            for m in value
        ]
    return [{"role": role, "content": "" if value is None else str(value)}]


def prompt_turns(value: Any, system_prompt: Optional[str] = None) -> list[dict]:
    """A row's prompt as the reward sees it in training: its turns, the system prompt first."""
    prompt = _as_messages(value, "user")
    if system_prompt and not any(m["role"] == "system" for m in prompt):
        prompt = [{"role": "system", "content": str(system_prompt)}] + prompt
    return prompt


def _has_reply(messages: list[dict]) -> bool:
    """Some assistant turn says something: text, or a tool call."""
    return any(
        m.get("role") == "assistant"
        and (m.get("tool_calls") or str(m.get("content") or "").strip())
        for m in messages
    )


def _split_conversation(value: Any) -> tuple[list[dict], list[dict]]:
    """(context, reply): preference datasets often store chosen/rejected as the whole conversation."""
    messages = _as_messages(value, "assistant")
    last_other = max((i for i, m in enumerate(messages) if m["role"] != "assistant"), default = -1)
    return messages[: last_other + 1], messages[last_other + 1 :] or [
        {"role": "assistant", "content": ""}
    ]


def reward_keep_columns(reward_specs) -> tuple[str, ...]:
    """Columns the selected rewards read by name, which format_rl_dataset must keep."""
    # "*": a Python reward can read any column.
    return tuple(
        "*" if spec.get("kind") == "python" else spec["rule"]["compare_to"]
        for spec in reward_specs or []
        if spec.get("kind") == "python" or (spec.get("rule") or {}).get("compare_to")
    )


def grpo_reward_inputs(
    row: dict,
    reward_specs,
    mapping: Optional[dict] = None,
    system_prompt: Optional[str] = None,
    answer: Optional[str] = None,
) -> tuple[list, dict[str, list]]:
    """(prompts, kwargs) a GRPO reward gets for ``row`` in training: the row run through
    format_rl_dataset as a one-row dataset (Arrow types included), each column but the prompt
    as a list, as TRL passes them. ``answer`` replaces the answer role's cell (Try it's edit)."""
    from datasets import Dataset

    if answer is not None:
        roles = resolve_role_columns(list(row), "grpo", mapping)
        if "answer" in roles:
            row = {**row, roles["answer"]: answer}
    formatted, _ = format_rl_dataset(
        Dataset.from_list([row]),
        "grpo",
        mapping,
        reward_keep_columns(reward_specs),
        system_prompt = system_prompt,
    )
    out = formatted[0]
    if any(spec.get("kind") == "python" for spec in reward_specs or []):
        out.update(python_reward_columns(out, keep_tools = "tools" in out))
    out.pop("tools", None)
    prompt = out["prompt"]
    if isinstance(prompt, list) and prompt and prompt[-1].get("role") == "assistant":
        from core.training.rewards import PREFILL_COLUMN

        # Training continues an assistant-ended prompt and scores that prefill plus the reply.
        out[PREFILL_COLUMN] = prompt[-1].get("content") or ""
    return [out.pop("prompt")], {k: [v] for k, v in out.items()}


class _EmptyPreference(ValueError):
    """A preference row whose chosen or rejected reply has nothing in it."""


def format_rl_dataset(
    dataset,
    objective: str,
    mapping: Optional[dict] = None,
    keep_columns: tuple[str, ...] = (),
    num_proc: Optional[int] = None,
    system_prompt: Optional[str] = None,
    on_warning: Optional[Callable[[str], None]] = None,
):
    """Shape a raw dataset into TRL conversational rows; ``system_prompt`` fills rows lacking one.
    Preference rows with an empty chosen or rejected reply are skipped (and counted in a warning);
    only a dataset with no usable row is refused."""
    columns = list(getattr(dataset, "column_names", None) or [])
    if not columns:
        raise ValueError(f"{objective.upper()} training needs a dataset with known columns.")
    roles = resolve_role_columns(columns, objective, mapping)
    # Rewards read columns by name ("*": any), so keep them even when they also fill a role, except
    # names TRL or reward_call_inputs would read as their own.
    wanted = (
        [
            c
            for c in columns
            if c not in _RL_ROW_KEYS + _TRL_SCHEMA_KEYS + _TRL_IMAGE_KEYS
            and not c.startswith(_STUDIO_COLUMN_PREFIX)
        ]
        if "*" in keep_columns
        else keep_columns
    )
    extra = [
        c
        for c in wanted
        if c in columns
        and c not in _RL_OUTPUT_COLUMNS[objective]
        and c not in _REWARD_CALL_KEYS
        and not c.startswith(_STUDIO_COLUMN_PREFIX)
    ]
    used = set(roles.values())
    extra += [c for c in _TRL_ROW_COLUMNS if c in columns and c not in used and c not in extra]
    if objective == "grpo":
        present = set(extra) | {"prompt"} | ({"answer"} if "answer" in roles else set())
        absent = sorted({c for c in keep_columns if c != "*" and c not in present})
        if absent:
            raise ValueError(
                f"A selected reward compares against {', '.join(absent)}, which this dataset does "
                f"not have (found columns: {', '.join(columns)}). Map the answer column under "
                "Column roles."
            )

    from core.training.rewards import reference_text

    def convert(row: dict) -> dict:
        value = row[roles["prompt"]] if "prompt" in roles else []
        extra_input = row.get("input")
        if (
            roles.get("prompt") == "instruction"
            and "input" not in roles.values()
            and (mapping or {}).get("input") != _IGNORE_ROLE
            and isinstance(value, str)
            and isinstance(extra_input, str)
            and extra_input.strip()
        ):
            value = f"{value}\n\n{extra_input}"
        mapped = _as_messages(value, "user") if "prompt" in roles else []
        system = row.get(roles["system"]) if "system" in roles else None
        system = system or system_prompt
        out: dict[str, Any] = {"prompt": prompt_turns(value, system)}
        if objective == "grpo":
            if "answer" in roles:
                # Kept as None: "" would let an empty <answer></answer> match a missing label.
                out["answer"] = reference_text(row[roles["answer"]])
        else:
            chosen_cell, rejected_cell = row[roles["chosen"]], row[roles["rejected"]]
            if "prompt" not in roles:
                chosen_cell, rejected_cell = _implicit_text_prompt(chosen_cell, rejected_cell)
            chosen = _as_messages(chosen_cell, "assistant")
            rejected = _as_messages(rejected_cell, "assistant")
            for name, branch, cell in (
                ("chosen", chosen, chosen_cell),
                ("rejected", rejected, rejected_cell),
            ):
                if not _has_reply(branch) or cell is None:
                    # An empty cell (null, blank, [], replies with no text) has nothing to prefer.
                    raise _EmptyPreference(name)
            from utils.datasets.chat_templates import _drop_none_values

            shared = 0
            # Ignore nulls: Arrow pads tool arguments with other calls' keys.
            while shared < min(len(chosen), len(rejected)) and _drop_none_values(
                chosen[shared]
            ) == _drop_none_values(rejected[shared]):
                shared += 1
            if shared == min(len(chosen), len(rejected)):
                shared -= 1
            # Branches repeating the mapped prompt are full conversations, even if assistant-first.
            repeats_prompt = 0 < len(mapped) <= shared and _drop_none_values(
                chosen[: len(mapped)]
            ) == _drop_none_values(mapped)
            if (
                not repeats_prompt
                and "prompt" in roles
                and chosen[0]["role"] == "assistant"
                and rejected[0]["role"] == "assistant"
            ):
                out["chosen"], out["rejected"] = chosen, rejected
            elif 0 < shared < min(len(chosen), len(rejected)) and any(
                m["role"] != "assistant" for m in chosen[:shared]
            ):
                system = system or next(
                    (m["content"] for m in out["prompt"] if m["role"] == "system"), None
                )
                prompt = chosen[:shared]
                if system and not any(m["role"] == "system" for m in prompt):
                    prompt = [{"role": "system", "content": str(system)}] + prompt
                out["prompt"] = prompt
                out["chosen"], out["rejected"] = chosen[shared:], rejected[shared:]
            else:
                out["chosen"] = _split_conversation(row[roles["chosen"]])[1]
                out["rejected"] = _split_conversation(row[roles["rejected"]])[1]
            # An empty earlier assistant turn stays: dropping it would put two user turns together.
            for name in ("chosen", "rejected"):
                if not _has_reply(out[name]):
                    raise _EmptyPreference(name)
        if not any(
            m["role"] != "system" and (m.get("tool_calls") or str(m.get("content") or "").strip())
            for m in out["prompt"]
        ):
            if "prompt" in roles:
                raise ValueError(
                    f"{objective.upper()} needs a prompt in every row; a row has an empty "
                    f"'{roles['prompt']}' cell."
                )
            raise ValueError(
                f"{objective.upper()} needs a prompt: map a prompt column under Column roles, or use "
                "chosen and rejected conversations that share their opening turns."
            )
        for column in extra:
            out[column] = row[column]
        if "chat_template_kwargs" in out and out["chat_template_kwargs"] is None:
            out["chat_template_kwargs"] = {}
        return out

    parallel = {"num_proc": num_proc} if num_proc and num_proc > 1 else {}
    if objective != "grpo":

        def usable(row: dict) -> bool:
            try:
                convert(row)
            except _EmptyPreference:
                return False
            return True

        source, total = dataset, len(dataset)
        dataset = dataset.filter(usable, **parallel)
        skipped = total - len(dataset)
        if skipped and not len(dataset):
            try:
                convert(source[0])
                empty = "chosen or rejected"
            except _EmptyPreference as exc:
                empty = str(exc)
            raise ValueError(
                f"{objective.upper()} needs a chosen and a rejected reply; every row has an empty "
                f"one (the first has an empty {empty} reply)."
            )
        if skipped and on_warning is not None:
            on_warning(
                f"Skipped {skipped:,} of {total:,} rows with an empty chosen or rejected reply."
            )

    drop = [c for c in columns if c not in extra]
    out = dataset.map(convert, remove_columns = drop, **parallel)
    if objective == "grpo":
        out = _reference_columns_as_text(out, {"answer", *keep_columns})
    return out, roles


def _reference_columns_as_text(dataset, names):
    # map() keeps a reused column's numeric type, which would turn "72" back into 72.0.
    from datasets import Value

    from core.training.rewards import reference_text

    features = dataset.features.copy()
    numeric = [c for c in names if c in features and features[c] != Value("string")]
    if not numeric:
        return dataset
    for column in numeric:
        features[column] = Value("string")
    return dataset.map(lambda row: {c: reference_text(row[c]) for c in numeric}, features = features)


def _has_tool_ended_prompts(dataset) -> bool:
    # TRL before 1.x refuses a prompt whose last message is a tool result.
    prompts = (
        dataset["prompt"] if "prompt" in (getattr(dataset, "column_names", None) or []) else []
    )
    return any(
        isinstance(p, list) and p and isinstance(p[-1], dict) and p[-1].get("role") == "tool"
        for p in prompts
    )


def _holds_padding(value: Any) -> bool:
    # What _without_nulls drops: a None at any depth, except inside tool-call arguments.
    if value is None:
        return True
    if isinstance(value, dict):
        return any(v is None or (k != "arguments" and _holds_padding(v)) for k, v in value.items())
    if isinstance(value, list):
        return any(_holds_padding(v) for v in value)
    return False


def _has_null_fields(dataset) -> bool:
    prompts = (
        dataset["prompt"] if "prompt" in (getattr(dataset, "column_names", None) or []) else []
    )
    return any(
        isinstance(m, dict) and any(_holds_padding(v) for k, v in m.items() if k != "content")
        for p in prompts
        if isinstance(p, list)
        for m in p
    )


def python_reward_columns(row: dict, keep_tools: bool) -> dict:
    """The prompt turns (and tool schemas) Python rewards read, as JSON since Arrow would pad
    them again. The turns are already set when the system turn was folded."""
    from core.training.rewards import PROMPT_TURNS_COLUMN, TOOLS_COLUMN

    row_tools = _row_tools(row)
    out = {}
    if PROMPT_TURNS_COLUMN not in row:
        messages = _clean_turns(row["prompt"], row_tools)
        out[PROMPT_TURNS_COLUMN] = json.dumps(messages, default = str)
    if keep_tools:
        out[TOOLS_COLUMN] = json.dumps(row_tools)
    return out


def render_grpo_prompts(
    dataset,
    tokenizer,
    enable_thinking: Optional[bool],
    num_proc: Optional[int] = None,
    keep_turns: bool = False,
    keep_tools: Optional[bool] = None,
):
    """Render GRPO prompts to text: TRL templates with no kwargs, and Arrow pads messages with None keys."""
    template = getattr(tokenizer, "chat_template", None) or ""
    thinking = enable_thinking is not None and "enable_thinking" in template
    columns = getattr(dataset, "column_names", None) or []
    text_only = not {"image", "images"} & set(columns)
    nulls = text_only and _has_null_fields(dataset)
    # TRL's GRPO reads no per-row tools: rendered here, or the model never sees the schemas.
    tools = (
        text_only and "tools" in columns and any(_row_tools({"tools": t}) for t in dataset["tools"])
    )
    # TRL's GRPO reads no per-row template kwargs either (enable_thinking set by row).
    row_kwargs = "chat_template_kwargs" in columns and any(
        _row_template_kwargs({"chat_template_kwargs": k}) for k in dataset["chat_template_kwargs"]
    )
    drop = [c for c in ("tools", "chat_template_kwargs") if c in columns]
    from core.training.rewards import PREFILL_COLUMN, TOOLS_COLUMN
    from utils.datasets.chat_templates import _thinking_as_reasoning_content

    keep_tools = (keep_turns if keep_tools is None else keep_tools) and "tools" in drop
    # TRL drops an assistant prefill's continuation, so render it here and keep it for the rewards.
    prefills = any(
        isinstance(p, list) and p and isinstance(p[-1], dict) and p[-1].get("role") == "assistant"
        for p in dataset["prompt"]
    )
    renames_thinking = any(
        isinstance(p, list) and _thinking_as_reasoning_content(tokenizer, p) is not p
        for p in dataset["prompt"]
    )
    if not (
        thinking
        or nulls
        or tools
        or row_kwargs
        or prefills
        or renames_thinking
        or _has_tool_ended_prompts(dataset)
    ):
        if keep_tools:
            dataset = dataset.map(lambda row: {TOOLS_COLUMN: json.dumps(_row_tools(row))})
        return (dataset.remove_columns(drop) if drop else dataset), False
    kwargs = {"enable_thinking": bool(enable_thinking)} if thinking else {}

    def render(row: dict) -> dict:
        row_tools = _row_tools(row)
        prompt = row["prompt"]
        prefill = (
            isinstance(prompt, list) and bool(prompt) and prompt[-1].get("role") == "assistant"
        )
        messages = _clean_turns(prompt, row_tools)
        if isinstance(messages, list):
            messages = _thinking_as_reasoning_content(tokenizer, messages)
        tool_kwargs = {"tools": row_tools} if row_tools else {}
        # The row's own kwargs win over the run's thinking switch, as for preference rows.
        template_kwargs = {**kwargs, **_row_template_kwargs(row)}
        variants = _template_variants(tokenizer, [messages], **tool_kwargs, **template_kwargs)
        out = {
            "prompt": _first_rendering(
                variants,
                lambda fix: tokenizer.apply_chat_template(
                    fix(messages),
                    tokenize = False,
                    add_generation_prompt = not prefill,
                    **({"continue_final_message": True} if prefill else {}),
                    **tool_kwargs,
                    **template_kwargs,
                ),
            )
        }
        if prefills:
            out[PREFILL_COLUMN] = (prompt[-1].get("content") or "") if prefill else ""
        if keep_turns:
            out.update(python_reward_columns(row, keep_tools))
        return out

    map_kwargs = {"num_proc": num_proc} if num_proc and num_proc > 1 else {}
    return dataset.map(render, remove_columns = drop, **map_kwargs), True


def reasoning_format_refusal(dataset) -> Optional[str]:
    """The reasoning template renders only user and assistant text: no tool schemas or turns."""
    columns = getattr(dataset, "column_names", None) or []
    if "tools" in columns and any(_row_tools({"tools": t}) for t in dataset["tools"]):
        has_tools = True
    else:
        has_tools = any(
            isinstance(m, dict)
            and (
                m.get("role") in ("tool", "function")
                or m.get("tool_calls")
                or m.get("function_call")
            )
            for p in (dataset["prompt"] if "prompt" in columns else [])
            if isinstance(p, list)
            for m in p
        )
    if has_tools:
        return (
            "The reasoning format renders only user and assistant text, so this dataset's tool "
            "schemas and tool turns would be lost. Turn the reasoning format off for it."
        )
    dropped = sorted(
        {
            str(m.get("role"))
            for p in (dataset["prompt"] if "prompt" in columns else [])
            if isinstance(p, list)
            for i, m in enumerate(p)
            if isinstance(m, dict)
            and m.get("role") not in ("user", "assistant")
            and not (i == 0 and m.get("role") == "system")
        }
    )
    if dropped:
        return (
            "The reasoning format renders a leading system turn and user and assistant text only, "
            f"so this dataset's {', '.join(dropped)} turns would be lost. Turn the reasoning "
            "format off for it."
        )
    return None


def _row_tools(row: dict):
    from utils.datasets.chat_templates import _row_tools as sft_row_tools
    return sft_row_tools(row.get("tools"))


def _implicit_text_prompt(chosen: Any, rejected: Any) -> tuple[Any, Any]:
    """Split prompt-less text pairs at their shared start, as TRL's extract_prompt does."""
    if not (isinstance(chosen, str) and isinstance(rejected, str)):
        return chosen, rejected
    cut = 0
    while cut < min(len(chosen), len(rejected)) and chosen[cut] == rejected[cut]:
        cut += 1
    if cut and cut < min(len(chosen), len(rejected)) and chosen[cut - 1] == " ":
        cut -= 1  # the space starts each completion, as TRL leaves it
    if not chosen[:cut].strip():
        return chosen, rejected
    prompt = {"role": "user", "content": chosen[:cut]}
    return (
        [prompt, {"role": "assistant", "content": chosen[cut:]}],
        [prompt, {"role": "assistant", "content": rejected[cut:]}],
    )


def _row_template_kwargs(row: dict) -> dict:
    """Arrow fills a key only some rows set with None; a template would read it as given."""
    return {k: v for k, v in (row.get("chat_template_kwargs") or {}).items() if v is not None}


def _allows_null(schema: Any) -> bool:
    if not isinstance(schema, dict):
        return False
    kind = schema.get("type")
    return (
        "type" not in schema
        and not any(k in schema for k in ("anyOf", "oneOf", "allOf", "enum", "const"))
        or kind == "null"
        or (isinstance(kind, list) and "null" in kind)
        or schema.get("nullable") is True
        or None in (schema.get("enum") or ())
        or ("const" in schema and schema["const"] is None)
        or any(_allows_null(s) for k in ("anyOf", "oneOf") for s in schema.get(k) or ())
        or ("type" not in schema and bool(schema.get("allOf")))
        and all(_allows_null(s) for s in schema["allOf"])
    )


def _resolved(
    schema: Any,
    root: dict,
    depth: int = 0,
) -> Any:
    """The schema with its local $ref, and those of its anyOf/oneOf/allOf members, followed."""
    if not isinstance(schema, dict) or depth > 16:
        return schema
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/"):
        target: Any = root
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            target = target.get(part) if isinstance(target, dict) else None
        if isinstance(target, dict):
            rest = {k: v for k, v in schema.items() if k != "$ref"}
            return _resolved({**target, **rest}, root, depth + 1)
    members = {
        k: [_resolved(s, root, depth + 1) for s in schema[k]]
        for k in ("anyOf", "oneOf", "allOf")
        if isinstance(schema.get(k), list)
    }
    return {**schema, **members} if members else schema


def _with_members(schema: Any) -> list[dict]:
    if not isinstance(schema, dict):
        return []
    members = [s for k in ("anyOf", "oneOf", "allOf") for s in schema.get(k) or ()]
    return [schema] + [s for m in members for s in _with_members(m)]


def _without_padding_in(value: Any, schemas: list, root: dict) -> Any:
    """Drop the nulls no schema allows, at any depth. Objects whose schema names no keys stay."""
    known = [s for schema in schemas for s in _with_members(_resolved(schema, root))]
    if isinstance(value, list):
        items = [s["items"] for s in known if isinstance(s.get("items"), dict)]
        return [_without_padding_in(v, items, root) for v in value]
    if not isinstance(value, dict):
        return value
    declared = [s["properties"] for s in known if isinstance(s.get("properties"), dict)]
    others = [s.get("additionalProperties") for s in known]
    others = [{} if s is True else s for s in others if s is True or isinstance(s, dict)]
    if not declared and not others:
        return value
    out = {}
    for k, v in value.items():
        own = [props[k] for props in declared if k in props] or others
        if v is not None:
            out[k] = _without_padding_in(v, own, root)
        elif any(_allows_null(_resolved(s, root)) for s in own):
            out[k] = v
    return out


def _without_padded_arguments(messages: Any, tools: Any) -> Any:
    """Drop null arguments the tool schema does not allow (Arrow padding); nullable ones keep theirs."""
    if not isinstance(messages, list) or not isinstance(tools, list):
        return messages
    declared = {}
    for tool in tools:
        fn = tool.get("function", tool) if isinstance(tool, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            parameters = fn.get("parameters") or {}
            declared[fn["name"]] = {**parameters, "properties": parameters.get("properties") or {}}

    def prune(call: Any) -> Any:
        fn = call.get("function") if isinstance(call, dict) else None
        args = fn.get("arguments") if isinstance(fn, dict) else None
        if not isinstance(args, dict) or fn.get("name") not in declared:
            return call
        schema = declared[fn["name"]]
        args = _without_padding_in(args, [schema], schema)
        return {**call, "function": {**fn, "arguments": args}}

    return [
        {**m, "tool_calls": [prune(c) for c in m["tool_calls"]]}
        if isinstance(m, dict) and isinstance(m.get("tool_calls"), list)
        else m
        for m in messages
    ]


def _clean_turns(messages: Any, tools: Any) -> Any:
    # Padding first: _without_nulls parses JSON-string arguments, whose nulls are never padding.
    return _without_nulls(_without_padded_arguments(messages, tools))


def _without_nulls(value: Any) -> Any:
    if isinstance(value, list):
        from core.inference.chat_template_helpers import _normalize_tool_call_arguments
        from utils.datasets.chat_templates import _drop_none_values

        # JSON-string arguments as mappings: templates `tojson` a string twice.
        return _normalize_tool_call_arguments(
            [
                # Tool-call arguments stay as given: a null there can be the answer (nullable).
                {**_drop_none_values(m, verbatim = ("arguments",)), "content": m.get("content")}
                if isinstance(m, dict)
                else m
                for m in value
            ]
        )
    return value


def _shows_every_call(tokenizer, messages: list, **kwargs) -> bool:
    if not isinstance(messages, list) or not any(
        isinstance(m, dict) and len(m.get("tool_calls") or []) > 1 for m in messages
    ):
        return True
    names, marked = [], []
    for m in messages:
        calls = m.get("tool_calls") if isinstance(m, dict) else None
        if calls:
            renamed = []
            for call in calls:
                fn = call.get("function") if isinstance(call, dict) else None
                if isinstance(fn, dict):
                    names.append(f"unslothcall{len(names)}end")
                    call = {**call, "function": {**fn, "name": names[-1]}}
                renamed.append(call)
            m = {**m, "tool_calls": renamed}
        marked.append(m)
    try:
        text = tokenizer.apply_chat_template(marked, tokenize = False, **kwargs)
    except Exception:
        return False
    return all(name in text for name in names)


def _template_variants(tokenizer, conversations: list, **kwargs) -> list[Callable]:
    """Message fixes to try in order: one call per message (gpt-oss), then null content omitted, then kept."""
    from utils.datasets.chat_templates import _one_call_per_message

    split = not all(_shows_every_call(tokenizer, c, **kwargs) for c in conversations)
    base = _one_call_per_message if split else (lambda m: m)

    def without_null_content(m: Any) -> Any:
        m = base(m)
        if not isinstance(m, list):
            return m
        return [
            {k: v for k, v in x.items() if k != "content" or v is not None}
            if isinstance(x, dict)
            else x
            for x in m
        ]

    return [without_null_content, base]


def _first_rendering(variants: list[Callable], render: Callable) -> Any:
    for i, fix in enumerate(variants):
        try:
            return render(fix)
        except Exception:
            if i == len(variants) - 1:
                raise


def render_preference_rows(
    dataset,
    tokenizer,
    trl_appends_eos: bool = False,
):
    """Template preference rows here so each keeps its tools/kwargs (TRL before 1.x reads neither)."""
    columns = getattr(dataset, "column_names", None) or []
    if tokenizer is None or not columns:
        return dataset

    from utils.datasets.chat_templates import _thinking_as_reasoning_content

    def messages(value: Any, tools: Any) -> Any:
        value = _clean_turns(value, tools)
        return (
            _thinking_as_reasoning_content(tokenizer, value) if isinstance(value, list) else value
        )

    eos = getattr(getattr(tokenizer, "tokenizer", tokenizer), "eos_token", None)

    def ends_at_eos(completion: str) -> str:
        # TRL appends EOS to text not ending in it; DPO before 0.29 always does, so drop the template's.
        trimmed = completion.rstrip()
        if not (eos and trimmed.endswith(eos)):
            return completion
        return trimmed[: -len(eos)] if trl_appends_eos else trimmed

    def render(row: dict) -> dict:
        tools, kwargs = _row_tools(row), _row_template_kwargs(row)
        # Passed explicitly, never left in the row: TRL 0.25+ would expand it a second time.
        row = {
            k: messages(v, tools) if k in ("prompt", "chosen", "rejected") else v
            for k, v in row.items()
            if k not in _TRL_ROW_COLUMNS
        }
        prompt = row.get("prompt")
        if not (isinstance(prompt, list) and prompt):
            return row
        # Slice once from the shared prompt: TRL shortens it for rejected (Qwen3 think block),
        # refuses tool-ended prompts and, before 0.21, takes no template kwargs.
        render_kwargs = {"tools": tools, "tokenize": False, **kwargs}
        prefill = prompt[-1].get("role") == "assistant"
        keys = ("chosen", "rejected")

        def rendered(fix: Callable) -> tuple[str, dict]:
            text = tokenizer.apply_chat_template(
                fix(prompt),
                add_generation_prompt = not prefill,
                continue_final_message = prefill,
                **render_kwargs,
            )
            return text, {
                key: tokenizer.apply_chat_template(fix(prompt + row[key]), **render_kwargs)
                for key in keys
            }

        variants = _template_variants(
            tokenizer, [prompt + row[key] for key in keys], tools = tools, **kwargs
        )
        text, full = _first_rendering(variants, rendered)
        text = os.path.commonprefix([text, *full.values()])
        return {
            **row,
            "prompt": text,
            **{key: ends_at_eos(f[len(text) :]) for key, f in full.items()},
        }

    return dataset.map(render, remove_columns = [c for c in _TRL_ROW_COLUMNS if c in columns])


def drop_long_prompts(
    dataset,
    tokenizer,
    max_prompt_length: int,
    split: str = "training",
    on_warning: Optional[Callable[[str], None]] = None,
):
    """TRL 0.28 removed max_prompt_length: drop overlong prompts so prompt + completion fits.
    ``split`` names the data in the warning and the error ("training" or "eval")."""
    if tokenizer is None or not hasattr(dataset, "filter"):
        return dataset
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)

    def fits(row: dict) -> bool:
        prompt = row["prompt"]
        if not isinstance(prompt, str):
            tools = _row_tools(row)
            kwargs = _row_template_kwargs(row)
            if tools:
                kwargs["tools"] = tools
            if prompt and isinstance(prompt[-1], dict) and prompt[-1].get("role") == "assistant":
                kwargs["continue_final_message"] = True
            prompt = tokenizer.apply_chat_template(
                _clean_turns(prompt, tools),
                tokenize = False,
                add_generation_prompt = not kwargs.get("continue_final_message"),
                **kwargs,
            )
        return (
            len(text_tokenizer(prompt, add_special_tokens = False)["input_ids"]) <= max_prompt_length
        )

    kept = dataset.filter(fits)
    if len(kept) == 0:
        raise ValueError(
            f"Every {split} prompt is longer than the prompt budget ({max_prompt_length} tokens). "
            "Raise the max prompt length or the context length."
        )
    dropped = len(dataset) - len(kept)
    if dropped and on_warning is not None:
        on_warning(
            f"Skipped {dropped:,} of {len(dataset):,} {split} rows whose prompt is longer than "
            f"the prompt budget ({max_prompt_length} tokens)."
        )
    return kept


def _template_takes_system(tokenizer) -> bool:
    try:
        tokenizer.apply_chat_template(
            [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
            tokenize = False,
            add_generation_prompt = True,
        )
        return True
    except Exception:
        return False


def fold_system_into_user(dataset, keep_turns: bool = False):
    """Fold the system text into the first user message for templates rejecting it (Gemma 2).
    ``keep_turns``: Python rewards still get the unfolded turns, as Try it gives them."""

    def fold(row: dict) -> dict:
        prompt = row["prompt"]
        out = {}
        if keep_turns and isinstance(prompt, list):
            from core.training.rewards import PROMPT_TURNS_COLUMN
            turns = _clean_turns(prompt, _row_tools(row))
            out[PROMPT_TURNS_COLUMN] = json.dumps(turns, default = str)
        if not isinstance(prompt, list) or not prompt or prompt[0].get("role") != "system":
            return out
        system, rest = prompt[0], list(prompt[1:])
        for i, message in enumerate(rest):
            if message.get("role") == "user":
                rest[i] = {**message, "content": f"{system['content']}\n\n{message['content']}"}
                return {**out, "prompt": rest}
        return {**out, "prompt": [{"role": "user", "content": system["content"]}] + rest}

    return dataset.map(fold)


def _trl_older_than(version: str) -> bool:
    try:
        import trl
        from packaging.version import Version
        return Version(trl.__version__) < Version(version)
    except Exception:
        return False


def _config_kwargs(config_cls, config_args: dict) -> dict:
    allowed = {f.name for f in dataclasses.fields(config_cls)}
    ratio = config_args.get("warmup_ratio")
    if ratio and "warmup_ratio" not in allowed and not config_args.get("warmup_steps"):
        # Transformers 5 folds warmup_ratio into warmup_steps: a float below 1 is a ratio.
        config_args = {**config_args, "warmup_steps": float(ratio)}
    # Unsloth's configs take the LoRA+ ratio as an init argument, not as a dataclass field.
    allowed.add("loraplus_lr_ratio")
    return {k: v for k, v in config_args.items() if k in allowed}


_UNSLOTH_OPTIMIZERS = frozenset({"adamw_4bit_unsloth", "muon", "muon_8bit"})


def _build_config(config_cls, **kwargs):
    # Unsloth's 4-bit AdamW and Muon are not TRL optimizer names: build them as SFT does.
    if str(kwargs.get("optim") or "").strip().lower() not in _UNSLOTH_OPTIMIZERS:
        return config_cls(**kwargs)
    from unsloth.optimizers.muon import build_training_args
    return build_training_args(config_cls, **kwargs)


def rl_lengths(
    objective: str,
    max_seq_length: int,
    settings: dict,
    warn: Optional[Callable[[str], None]] = None,
) -> tuple[int, int]:
    """(max_prompt_length, max_completion_length) within max_seq_length. A set completion
    length with no set prompt length keeps its value and the prompt gets the rest."""
    max_seq_length = max(int(max_seq_length or 2048), 64)
    asked_prompt = settings.get("max_prompt_length")
    asked_completion = settings.get("max_completion_length")
    asked_prompt = int(asked_prompt) if asked_prompt else None
    asked_completion = int(asked_completion) if asked_completion else None
    if asked_completion is not None and asked_prompt is None:
        completion = min(max(asked_completion, 16), max_seq_length - 16)
        prompt = max_seq_length - completion
    else:
        default_prompt = max_seq_length // (4 if objective == "grpo" else 2)
        prompt = min(max(asked_prompt or default_prompt, 16), max_seq_length - 16)
        completion = asked_completion or max_seq_length - prompt
        completion = max(16, min(completion, max_seq_length - prompt))
    if warn is not None:
        for name, asked, used in (
            ("max prompt length", asked_prompt, prompt),
            ("max completion length", asked_completion, completion),
        ):
            if asked is not None and asked != used:
                warn(
                    f"The {name} {asked} doesn't fit a max sequence length of "
                    f"{max_seq_length} (prompt + completion); training uses {used}."
                )
    return prompt, completion


def start_reward_worker(
    reward_specs,
    settings: Optional[dict] = None,
    worker_cls = None,
):
    """Start the sandboxed worker for the run's Python rewards, or None when it has none.
    Started before the format warm-up, so a reward that can't load costs no SFT steps."""
    from core.inference.os_sandbox import SandboxUnavailableError
    from core.training.python_rewards import PythonRewardError, RewardWorker, sandbox_refusal

    python = [s for s in reward_specs or [] if s.get("kind") == "python"]
    if not python:
        return None
    settings = settings or {}
    mode = "auto" if settings.get("python_reward_isolation") == "auto" else "required"
    try:
        worker = (worker_cls or RewardWorker)(python, mode = mode).start()
    except SandboxUnavailableError as exc:
        raise PythonRewardError(sandbox_refusal(str(exc), exc.remediation)) from exc
    if worker.isolation.get("os_isolation"):
        logger.info("Python rewards run with %s", worker.isolation)
    else:
        logger.warning("Python rewards run WITHOUT OS isolation (%s)", worker.isolation)
    return worker


def _reward_funcs(
    reward_specs,
    worker_cls,
    make_python,
    make_rule,
    *,
    mode = "required",
    isolation = None,
    worker = None,
) -> list:
    """In ``reward_specs`` order, since TRL pairs ``reward_weights`` with them by position.
    ``mode`` is the os_sandbox mode: ``required`` refuses a host without OS isolation, ``auto``
    is the user's opt-in to software safeguards. ``worker`` is one already started for these
    rewards. The worker's isolation is copied into ``isolation``."""
    python = [s for s in reward_specs if s.get("kind") == "python"]
    python_funcs = {}
    if python:
        if worker is None:
            worker = start_reward_worker(
                python, {"python_reward_isolation": mode}, worker_cls = worker_cls
            )
        if isolation is not None:
            isolation.update(worker.isolation)
        python_funcs = dict(zip((s["name"] for s in python), make_python(python, worker)))
    return [
        python_funcs[s["name"]] if s.get("kind") == "python" else make_rule(s) for s in reward_specs
    ]


def with_reward_isolation(metrics: Optional[dict], isolation: Optional[dict]) -> Optional[dict]:
    """Add the Python reward worker's isolation (1 = OS sandbox, 0 = software safeguards only)
    to a step's RL metrics, so /status and the stored history say which one the run had."""
    if not metrics or not isolation:
        return metrics
    return {**metrics, REWARD_ISOLATION_METRIC: 1.0 if isolation.get("os_isolation") else 0.0}


def _track_evaluation(trainer, rollout: dict) -> None:
    """Sets ``rollout["evaluating"]`` while the trainer evaluates. ``model.training`` can't tell:
    Unsloth puts the model back in training mode before an eval batch is scored."""
    evaluate = trainer.evaluate

    def tracked(*args, **kwargs):
        rollout["evaluating"] = True
        try:
            return evaluate(*args, **kwargs)
        finally:
            rollout["evaluating"] = False

    trainer.evaluate = tracked


def build_rl_trainer(
    objective: str,
    *,
    model,
    tokenizer,
    train_dataset,
    eval_dataset,
    config_args: dict,
    settings: dict,
    reward_specs: Optional[list[dict]] = None,
    sample_sink: Optional[Callable[[dict], None]] = None,
    on_warning: Optional[Callable[[str], None]] = None,
    continues_adapter: bool = False,
    reward_worker = None,
):
    """Build the TRL trainer for a non-SFT objective (PatchFastRL already swapped the classes).
    ``sample_sink`` receives GRPO sample answers. ``reward_worker`` is the run's Python reward
    worker, when the caller started it already."""
    import trl

    max_seq_length = int(config_args.get("max_seq_length") or 2048)
    max_prompt_length, max_completion_length = rl_lengths(
        objective, max_seq_length, settings, on_warning
    )
    beta = settings.get("beta")
    beta = DEFAULT_BETA[objective] if beta is None else float(beta)
    reward_isolation: dict = {}
    rollout = {"evaluating": False}

    base = {
        k: v
        for k, v in config_args.items()
        if k not in ("dataset_text_field", "packing", "max_seq_length", "dataset_kwargs")
    }

    # Python rewards read the turns and tool schemas; sample answers read only the turns.
    python_rewards = objective == "grpo" and any(
        s.get("kind") == "python" for s in reward_specs or []
    )
    keep_turns = python_rewards or (objective == "grpo" and sample_sink is not None)
    if (
        tokenizer is not None
        and train_dataset is not None
        and not _template_takes_system(tokenizer)
    ):
        train_dataset = fold_system_into_user(train_dataset, keep_turns = keep_turns)
        if eval_dataset is not None:
            eval_dataset = fold_system_into_user(eval_dataset, keep_turns = keep_turns)

    if objective in PREFERENCE_OBJECTIVES:
        try:
            from unsloth import PatchDPOTrainer
            PatchDPOTrainer()
        except ImportError:
            pass
        if objective == "dpo":
            config_cls, trainer_cls = trl.DPOConfig, trl.DPOTrainer
        elif hasattr(trl, "ORPOConfig"):
            config_cls, trainer_cls = trl.ORPOConfig, trl.ORPOTrainer
        else:  # TRL 1.x moved ORPO to trl.experimental
            from trl.experimental.orpo import ORPOConfig as config_cls, ORPOTrainer as trainer_cls
        appends_eos = objective == "dpo" and _trl_older_than("0.29.0")
        train_dataset = render_preference_rows(train_dataset, tokenizer, appends_eos)
        if eval_dataset is not None:
            eval_dataset = render_preference_rows(eval_dataset, tokenizer, appends_eos)
        if "max_prompt_length" not in {f.name for f in dataclasses.fields(config_cls)}:
            train_dataset = drop_long_prompts(
                train_dataset, tokenizer, max_prompt_length, "training", on_warning
            )
            if eval_dataset is not None:
                eval_dataset = drop_long_prompts(
                    eval_dataset, tokenizer, max_prompt_length, "eval", on_warning
                )
        args = _build_config(
            config_cls,
            **_config_kwargs(
                config_cls,
                {
                    **base,
                    "beta": beta,
                    "max_length": max_seq_length,
                    "max_prompt_length": max_prompt_length,
                },
            ),
        )
        kwargs = {
            "model": model,
            "args": args,
            "train_dataset": train_dataset,
            "processing_class": tokenizer,
        }
        if objective == "dpo":
            kwargs["ref_model"] = None
            # Every LoRA run has a peft_config by now; only a loaded adapter changes the reference.
            if continues_adapter and on_warning is not None:
                on_warning(
                    "DPO's reference here is the base model, not the LoRA adapter this run "
                    "continues from."
                )
    elif objective == "grpo":
        from core.training.python_rewards import RewardWorker, make_python_reward_funcs
        from core.training.rewards import make_reward_func
        from core.training.rl_samples import record_samples

        if not reward_specs:
            raise ValueError("GRPO needs at least one reward selected.")
        if settings.get("reasoning_format"):
            for rows in (train_dataset, eval_dataset):
                refusal = reasoning_format_refusal(rows) if rows is not None else None
                if refusal:
                    raise ValueError(refusal)
        if tokenizer is not None:
            thinking = settings.get("enable_thinking")
            train_dataset, _ = render_grpo_prompts(
                train_dataset,
                tokenizer,
                thinking,
                keep_turns = keep_turns,
                keep_tools = python_rewards,
            )
            if eval_dataset is not None:
                eval_dataset, _ = render_grpo_prompts(
                    eval_dataset,
                    tokenizer,
                    thinking,
                    keep_turns = keep_turns,
                    keep_tools = python_rewards,
                )
        loss_type, sampling_level = GRPO_VARIANTS.get(
            settings.get("variant") or "dapo", GRPO_VARIANTS["dapo"]
        )
        if loss_type == "dapo" and _trl_older_than("0.22"):
            # TRL before 0.22 passes no num_items_in_batch, which DAPO needs; Unsloth picks BNPO there too.
            loss_type = "bnpo"
            if on_warning is not None:
                on_warning("DAPO needs TRL 0.22 or newer; this run uses BNPO instead.")
        if sampling_level == "sequence" and "importance_sampling_level" not in {
            f.name for f in dataclasses.fields(trl.GRPOConfig)
        }:
            # Dropping it would run plain Dr. GRPO under the GSPO name.
            raise ValueError("GSPO needs a newer TRL (sequence-level importance sampling).")
        variant_args = _config_kwargs(
            trl.GRPOConfig,
            {
                "loss_type": loss_type,
                "importance_sampling_level": sampling_level,
                "mask_truncated_completions": bool(settings.get("mask_truncated_completions")),
                # Empty means the regular clip: Unsloth reads an explicit dapo with None as DAPO's 0.28.
                "epsilon_high": settings.get("epsilon_high")
                or next(
                    (f.default for f in dataclasses.fields(trl.GRPOConfig) if f.name == "epsilon"),
                    0.2,
                ),
            },
        )
        # TRL 0.24+ (with Unsloth's generate rewrite) no longer truncates GRPO prompts at all.
        train_dataset = drop_long_prompts(
            train_dataset, tokenizer, max_prompt_length, "training", on_warning
        )
        if eval_dataset is not None:
            eval_dataset = drop_long_prompts(
                eval_dataset, tokenizer, max_prompt_length, "eval", on_warning
            )
        num_generations = int(settings.get("num_generations") or 4)
        grpo_base = {**base, "max_prompt_length": max_prompt_length}
        if base.get("fp16"):
            # Gemma 3 fp16 sampling (T4) gives non-finite logits that crash multinomial: drop them.
            grpo_base["generation_kwargs"] = {
                **(grpo_base.get("generation_kwargs") or {}),
                "remove_invalid_values": True,
            }
        try:
            world = max(int(os.environ.get("WORLD_SIZE") or 1), 1)
        except ValueError:
            world = 1
        from core.training.parallel_launch import data_parallel_size, world_size

        # Tensor or context parallel peers train the same rows, so each rank needs whole groups.
        peers = max(world_size() // data_parallel_size(), 1)
        spread = world if peers == 1 else 1
        device_batch = int(grpo_base.get("per_device_train_batch_size") or 1)
        accumulation = int(grpo_base.get("gradient_accumulation_steps") or 1)
        if (
            device_batch * spread * accumulation
        ) % num_generations and device_batch < num_generations:
            # As Unsloth's GRPOConfig does: a step trains whole prompt groups, as the notebooks do.
            device_batch = grpo_base["per_device_train_batch_size"] = num_generations
            if on_warning is not None:
                on_warning(
                    f"GRPO trains whole groups of {num_generations} generations per step, so the "
                    f"batch size was raised to {num_generations}."
                )
        batch = device_batch * spread
        per_step = batch * accumulation
        if per_step % num_generations:
            # TRL wants a generation batch divisible by both the global batch and num_generations.
            group = batch * num_generations // math.gcd(batch, num_generations)
            per_step = -(-per_step // group) * group
            grpo_base["generation_batch_size"] = per_step * (world // spread)
        prompts = per_step * (world // peers // spread) // num_generations
        try:
            rows = len(train_dataset)
        except TypeError:
            rows = None
        # TRL's sampler drops incomplete prompt groups: fewer rows than one batch trains nothing.
        if rows is not None and rows < prompts:
            raise ValueError(
                f"GRPO needs at least {prompts} prompts per step (batch size x gradient "
                f"accumulation / generations) but the dataset has {rows}. Lower the batch size or "
                "gradient accumulation, or add rows."
            )
        eval_batch = grpo_base.get("per_device_eval_batch_size")
        if eval_batch:
            step = num_generations // math.gcd(spread, num_generations)
            grpo_base["per_device_eval_batch_size"] = -(-int(eval_batch) // step) * step
        args = _build_config(
            trl.GRPOConfig,
            **_config_kwargs(trl.GRPOConfig, grpo_base),
            **variant_args,
            use_vllm = False,
            beta = beta,
            temperature = float(settings.get("temperature") or 1.0),
            num_generations = num_generations,
            max_completion_length = max_completion_length,
            reward_weights = [float(s.get("weight", 1.0)) for s in reward_specs],
            log_completions = False,
        )
        kwargs = {
            "model": model,
            "args": args,
            "train_dataset": train_dataset,
            "processing_class": tokenizer,
            "reward_funcs": record_samples(
                _reward_funcs(
                    reward_specs,
                    RewardWorker,
                    make_python_reward_funcs,
                    make_reward_func,
                    mode = "auto"
                    if settings.get("python_reward_isolation") == "auto"
                    else "required",
                    isolation = reward_isolation,
                    worker = reward_worker,
                ),
                reward_specs,
                sample_sink,
                args.num_generations,
                active = lambda: not rollout["evaluating"],
            ),
        }
        trainer_cls = trl.GRPOTrainer
    else:
        raise ValueError(f"Unknown RL objective: {objective}")

    if eval_dataset is not None:
        kwargs["eval_dataset"] = eval_dataset
    trainer = trainer_cls(**kwargs)
    if objective == "grpo" and sample_sink is not None:
        _track_evaluation(trainer, rollout)
    if reward_isolation:
        trainer._unsloth_reward_isolation = reward_isolation
    return trainer
