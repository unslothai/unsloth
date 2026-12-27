# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import functools
import importlib
import itertools
import json
import os
import re
import sys
import warnings

import torch

from .import_fixes import _decode_tool_schemas

__all__ = [
    "row_tools",
    "drop_row_settings",
    "row_template_options",
    "patch_trl_row_tools",
    "grpo_batch_tools",
    "grpo_chat_template",
    "prompts_with_tools",
    "row_prompt_text",
    "row_tool_suffix_ids",
    "tool_loop_rows",
]

# Thinking switches read from a plain dataset column. Any other variable goes in `chat_template_kwargs`.
_OPTION_COLUMNS = (
    "reasoning_effort",
    "reasoning_strength",
    "enable_thinking",
    "thinking_budget",
    "thinking",
)
# Set by the trainer: a row must not change them.
_TRAINER_ONLY = {
    "add_generation_prompt",
    "chat_template",
    "continue_final_message",
    "conversation",
    "conversations",
    "messages",
    "padding",
    "processor_kwargs",
    "return_dict",
    "return_tensors",
    "tokenize",
    "tokenizer_kwargs",
    "tools",
    "truncation",
}

_ORIGINAL = {}
_TRL_RENDERS_TOOL_RESULT = (0, 26)


def _version(text):
    return tuple(int(part) for part in text.split(".")[:2])


def _without_nulls(value):
    # Arrow gives every function the parameter names of all the others, as nulls.
    if isinstance(value, dict):
        return {k: _without_nulls(v) for k, v in value.items() if v is not None}
    if isinstance(value, (list, tuple)):
        return [_without_nulls(v) for v in value]
    return value


def _json(value):
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return None


def row_tools(value):
    tools = _json(value) if isinstance(value, str) else _without_nulls(value)
    if not isinstance(tools, list):
        return None
    tools = [_json(tool) for tool in _decode_tool_schemas(tools)]
    return tools if tools and all(isinstance(tool, dict) for tool in tools) else None


def _ends_on_tool_result(example):
    prompt = example.get("prompt")
    return isinstance(prompt, list) and bool(prompt) and prompt[-1].get("role") == "tool"


def _render_tool_result_prompt(
    example,
    tokenizer,
    tools = None,
    **template_kwargs,
):
    # TRL 0.26.0 `apply_chat_template` for a prompt that ends on a tool result.
    # Arrow leaves the options null on a row that sets none, and adds the keys of the other rows as nulls.
    options = _without_nulls(_json(example.get("chat_template_kwargs"))) or {}

    def render(messages, **kwargs):
        return tokenizer.apply_chat_template(
            messages,
            tools = tools,
            tokenize = False,
            **kwargs,
            **options,
            **template_kwargs,
        )

    prompt = render(example["prompt"], continue_final_message = False, add_generation_prompt = True)
    output = {}
    for key in ("chosen", "rejected", "completion"):
        if key in example:
            full = render(example["prompt"] + example[key])
            prompt = "".join(
                x
                for x, _ in itertools.takewhile(lambda pair: pair[0] == pair[1], zip(prompt, full))
            )
            output[key] = full[len(prompt) :]
    output = {"prompt": prompt, **output}
    if "label" in example:
        output["label"] = example["label"]
    return output


def _maybe_apply_chat_template(example, *args, **kwargs):
    own = row_tools(example.get("tools"))
    if own is not None and len(args) < 2:
        kwargs["tools"] = own
    if not _ORIGINAL["renders_tool_result"] and _ends_on_tool_result(example):
        # TRL 0.18.2 to 0.25.1 raise "Invalid role in the last message: tool".
        return _render_tool_result_prompt(example, *args, **kwargs)
    return _ORIGINAL["maybe_apply_chat_template"](example, *args, **kwargs)


def patch_trl_row_tools():
    try:
        data_utils = importlib.import_module("trl.data_utils")
        original = data_utils.maybe_apply_chat_template
    except (ImportError, AttributeError):
        return
    if original is _maybe_apply_chat_template:
        return
    _ORIGINAL["maybe_apply_chat_template"] = original
    _ORIGINAL["renders_tool_result"] = _TRL_RENDERS_TOOL_RESULT <= _version(
        importlib.import_module("trl").__version__
    )
    # A trainer module imported earlier holds the function under its own name.
    for name, module in list(sys.modules.items()):
        if name.partition(".")[0] == "trl" and module is not None:
            if vars(module).get("maybe_apply_chat_template") is original:
                module.maybe_apply_chat_template = _maybe_apply_chat_template


def _spoken(prompt):
    # For a vision model TRL adds content blocks and images after the batch is read.
    if not isinstance(prompt, list):
        return prompt
    turns = []
    for turn in prompt:
        content = turn.get("content")
        if isinstance(content, list):
            content = "".join(part.get("text") or "" for part in content if isinstance(part, dict))
        turns.append((turn.get("role"), content or ""))
    return turns


def _asked_options(row):
    if os.environ.get("UNSLOTH_ROW_TEMPLATE_OPTIONS", "1") == "0":
        return {}
    options = {}
    for key in _OPTION_COLUMNS:
        value = row.get(key)
        # A text column called "thinking" is a reasoning trace, not a switch.
        if isinstance(value, bool if key == "thinking" else (str, bool, int, float)):
            options[key] = value
    nested = _json(row.get("chat_template_kwargs"))
    if isinstance(nested, dict):
        options.update(_without_nulls(nested))
    return {key: value for key, value in options.items() if value != ""}


@functools.lru_cache(maxsize = 32)
def _template_variables(template):
    try:
        from jinja2 import meta
        from transformers.utils import chat_template_utils

        env = chat_template_utils._compile_jinja_template(template).environment
        names = meta.find_undeclared_variables(env.parse(template)) - set(env.globals)
    except Exception:
        names = set(re.findall(r"[A-Za-z_]\w*", template))
    return frozenset(
        name for name in names if name not in _TRAINER_ONLY and not name.endswith("_token")
    )


def _readable(options, template):
    if isinstance(template, dict):
        template = "\n".join(text for text in template.values() if isinstance(text, str))
    if not options or not isinstance(template, str):
        return {}
    names = _template_variables(template)
    return {key: value for key, value in options.items() if key in names}


def row_template_options(row, template):
    """The variables of `template` this dataset row sets, from its `chat_template_kwargs` or a thinking column."""
    return _readable(_asked_options(row), template)


def grpo_batch_tools(inputs):
    if isinstance(inputs, dict):
        # OnlineDPO hands over its columns.
        columns = {
            key: inputs[key]
            for key in ("prompt", "tools", "chat_template_kwargs", *_OPTION_COLUMNS)
            if isinstance(inputs.get(key), list)
        }
        inputs = [dict(zip(columns, row)) for row in zip(*columns.values())]
    if not all(isinstance(row, dict) for row in inputs):
        return None
    rows = [
        (_spoken(row.get("prompt")), row_tools(row.get("tools")), _asked_options(row))
        for row in inputs
    ]
    return rows if any(tools or options for _, tools, options in rows) else None


def _chat_template_text(trainer):
    processing_class = trainer.processing_class
    for owner in (trainer, processing_class, getattr(processing_class, "tokenizer", None)):
        template = getattr(owner, "chat_template", None)
        if template:
            return template
    return None


class tool_loop_rows(list):
    """The prompts of a tool loop with the batch rows they belong to: rows may ask the same question."""

    def __init__(self, prompts, rows):
        super().__init__(prompts)
        self.rows = rows


def _row_settings(trainer, prompts):
    """(tools, template options) of each prompt, or None when no row sets any."""
    batch = getattr(trainer, "_unsloth_batch_tools", None)
    if not batch:
        return None
    template = _chat_template_text(trainer)
    own_tools = not getattr(trainer, "tools", None)
    settings = []
    rows = getattr(prompts, "rows", None)
    for index, prompt in enumerate(map(_spoken, prompts)):
        if rows is not None:
            row = batch[rows[index]]
        elif index < len(batch) and batch[index][0] == prompt:
            row = batch[index]
        else:
            row = next((entry for entry in batch if entry[0] == prompt), None)
            if row is None and len(batch) == len(prompts):
                # SDFT asks the same rows again with a teacher's context added to the prompt.
                row = batch[index]
        _, tools, options = row or (None, None, {})
        settings.append((tools if own_tools else None, _readable(options, template)))
    return settings if any(tools or options for tools, options in settings) else None


def prompts_with_tools(trainer, prompts):
    settings = _row_settings(trainer, prompts) or [(None, {})] * len(prompts)
    rows = []
    for prompt, (tools, options) in zip(prompts, settings):
        row = {"prompt": prompt, "tools": tools}
        if options:
            row["chat_template_kwargs"] = options
        rows.append(row)
    return rows


def _token_key(key):
    return key in ("input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids")


def _join(key, values, pad_token_id):
    if not torch.is_tensor(values[0]):
        return [row for value in values for row in value]
    if _token_key(key):
        # Each prompt was rendered alone, so TRL's left padding is added here.
        width = max(value.shape[-1] for value in values)
        fill = pad_token_id if key == "input_ids" else 0
        values = [
            torch.nn.functional.pad(value, (width - value.shape[-1], 0), value = fill)
            for value in values
        ]
    return torch.cat(values)


def _joins(key, values):
    # A processor may pad pictures to the largest of the call, so rows rendered alone can differ in shape.
    return (
        _token_key(key)
        or not torch.is_tensor(values[0])
        or all(value.shape[1:] == values[0].shape[1:] for value in values)
    )


def grpo_chat_template(
    trainer,
    prompts,
    index = None,
):
    """`apply_chat_template` for these prompts, each with its own row's tools and template options.
    `index` names the row when the caller renders the batch prompt by prompt."""
    render = trainer.processing_class.apply_chat_template
    settings = _row_settings(trainer, prompts)
    if settings is None:
        return render
    if index is not None:
        settings = settings[index : index + 1]
    tokenizer = getattr(trainer.processing_class, "tokenizer", trainer.processing_class)

    def each(
        conversation,
        tools = None,
        **kwargs,
    ):
        first_tools, first_options = settings[0]
        if not any(menu for menu, _ in settings) and all(
            options == first_options for _, options in settings
        ):
            return render(conversation = conversation, tools = tools, **{**kwargs, **first_options})
        parts, bare = {}, []
        for prompt, (menu, options) in zip(conversation, settings):
            row = render(conversation = [prompt], tools = tools or menu, **{**kwargs, **options})
            if not hasattr(row, "items"):  # return_dict=False
                bare.extend(row)
                continue
            for key, value in row.items():
                parts.setdefault(key, []).append(value)
        if bare:
            return bare
        pad_token_id = getattr(tokenizer, "pad_token_id", None) or 0
        joined = {
            key: _join(key, values, pad_token_id)
            for key, values in parts.items()
            if _joins(key, values)
        }
        if len(joined) < len(parts):
            # The template options never touch the pictures: take those from one render of the whole batch.
            whole = render(conversation = conversation, tools = tools, **kwargs)
            joined = {key: joined[key] if key in joined else whole[key] for key in parts}
        return joined

    return each


def row_prompt_text(trainer, prompts):
    """TRL's `apply_chat_template`, called once per prompt in order, with each row's tools and template options."""
    from trl.data_utils import apply_chat_template

    settings = _row_settings(trainer, prompts)
    if settings is None:
        return apply_chat_template
    rows = itertools.cycle(settings)

    def text(
        example,
        processing_class,
        tools = None,
        **kwargs,
    ):
        menu, options = next(rows)
        return apply_chat_template(
            example, processing_class, tools = tools or menu, **{**kwargs, **options}
        )

    return text


def drop_row_settings(trainer):
    """For TRL 0.25 to 0.29 with vLLM, whose `chat` call takes one setting: every later render must match it."""
    if getattr(trainer, "_unsloth_batch_tools", None):
        warnings.warn(
            "Unsloth: with vLLM, this TRL version ignores the tools and the chat template options of single "
            "dataset rows (reasoning_effort, enable_thinking, chat_template_kwargs). TRL 1.0 or newer reads them."
        )
        trainer._unsloth_batch_tools = None


def row_tool_suffix_ids(trainer, tool_messages, index):
    """TRL's tool result tokens for one row: they end in the next generation prompt, which the options change."""
    batch = getattr(trainer, "_unsloth_batch_tools", None)
    options = {}
    if batch and index < len(batch):
        options = _readable(batch[index][2], _chat_template_text(trainer))
    shared = getattr(trainer, "chat_template_kwargs", None)
    if not options or shared is None:
        return trainer._get_tool_suffix_ids(tool_messages)
    trainer.chat_template_kwargs = {**shared, **options}
    try:
        return trainer._get_tool_suffix_ids(tool_messages)
    finally:
        trainer.chat_template_kwargs = shared
