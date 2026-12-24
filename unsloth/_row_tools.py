# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A dataset's `tools` column (the functions each row offers, a list or its JSON text) in the preference trainers and
GRPO. TRL reads it for DPO and KTO from 1.x on; older TRL, ORPO, CPO and GRPO rendered the prompt without it."""

from __future__ import annotations

import importlib
import json
import sys

import torch

__all__ = ["row_tools", "patch_trl_row_tools", "grpo_batch_tools", "grpo_chat_template"]

_ORIGINAL = {}


def _without_nulls(value):
    # Arrow gives every function the parameter names of all the others, as nulls.
    if isinstance(value, dict):
        return {k: _without_nulls(v) for k, v in value.items() if v is not None}
    if isinstance(value, (list, tuple)):
        return [_without_nulls(v) for v in value]
    return value


def _json(value):
    if not isinstance(value, str):
        return _without_nulls(value)
    try:
        return json.loads(value)
    except ValueError:
        return None


def row_tools(value):
    """The function schemas in one `tools` cell, or None when it is empty or holds anything else."""
    tools = _json(value)
    if not isinstance(tools, list):
        return None
    tools = [_json(tool) for tool in tools]
    return tools if tools and all(isinstance(tool, dict) for tool in tools) else None


def _maybe_apply_chat_template(example, *args, **kwargs):
    own = row_tools(example.get("tools"))
    if own is not None and len(args) < 2:
        kwargs["tools"] = own
    return _ORIGINAL["maybe_apply_chat_template"](example, *args, **kwargs)


def patch_trl_row_tools():
    """Make TRL's maybe_apply_chat_template, which these trainers render a row with, show the row's own functions."""
    try:
        data_utils = importlib.import_module("trl.data_utils")
        original = data_utils.maybe_apply_chat_template
    except (ImportError, AttributeError):
        return
    if original is _maybe_apply_chat_template:
        return
    _ORIGINAL["maybe_apply_chat_template"] = original
    # A trainer module imported earlier holds the function under its own name.
    for name, module in list(sys.modules.items()):
        if name.partition(".")[0] == "trl" and module is not None:
            if vars(module).get("maybe_apply_chat_template") is original:
                module.maybe_apply_chat_template = _maybe_apply_chat_template


def grpo_batch_tools(inputs):
    """[(prompt, functions)] of a GRPO batch, or None when no row offers any."""
    rows = [(row["prompt"], row_tools(row.get("tools"))) for row in inputs if isinstance(row, dict)]
    return rows if len(rows) == len(inputs) and any(tools for _, tools in rows) else None


def grpo_chat_template(trainer, prompts):
    """processing_class.apply_chat_template, rendering each prompt with its own row's functions when it has some. The
    trainer's own `tools`, which it runs, win."""
    render = trainer.processing_class.apply_chat_template
    batch = getattr(trainer, "_unsloth_batch_tools", None)
    if not batch or getattr(trainer, "tools", None):
        return render
    menus = []
    for index, prompt in enumerate(prompts):
        if index < len(batch) and batch[index][0] == prompt:
            menus.append(batch[index][1])
        else:
            menus.append(next((tools for seen, tools in batch if seen == prompt), None))
    if not any(menus):
        return render

    def each(
        conversation,
        tools = None,
        **kwargs,
    ):
        parts = {}
        for prompt, menu in zip(conversation, menus):
            for key, value in render(conversation = [prompt], tools = menu, **kwargs).items():
                parts.setdefault(key, []).append(value)
        return {
            key: torch.cat(values)
            if torch.is_tensor(values[0])
            else [row for value in values for row in value]
            for key, values in parts.items()
        }

    return each
