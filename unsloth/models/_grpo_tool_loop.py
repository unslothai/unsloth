# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import asyncio
import contextlib
import os

__all__ = [
    "concurrent_tools_enabled",
    "post_tool_budget_enabled",
    "run_tool_rows",
    "post_tool_budget_scope",
    "POST_TOOL_BUDGET_STATS",
]

_OFF = ("0", "false", "no", "off")

POST_TOOL_BUDGET_STATS = {"applied": 0, "skipped": 0, "tokens_capped": 0}


def concurrent_tools_enabled():
    return os.environ.get("UNSLOTH_GRPO_CONCURRENT_TOOLS", "1").strip().lower() not in _OFF


def post_tool_budget_enabled():
    return os.environ.get("UNSLOTH_GRPO_POST_TOOL_BUDGET", "1").strip().lower() not in _OFF


def run_tool_rows(loop, rows):
    """Gather every row's coroutines on `loop`; per row, return [(name, result_or_exception)] as TRL's per-row loop does."""
    if not any(rows):
        return [[] for _ in rows]

    async def _gather_rows():
        flat = [coro for row in rows for _, coro in row]
        results = await asyncio.gather(*flat, return_exceptions = True)
        out = []
        start = 0
        for row in rows:
            out.append(
                [
                    (name, result)
                    for (name, _), result in zip(row, results[start : start + len(row)])
                ]
            )
            start += len(row)
        return out

    return asyncio.run_coroutine_threadsafe(_gather_rows(), loop).result()


def _colocated_llm(trainer):
    if not getattr(trainer, "use_vllm", False) or getattr(trainer, "vllm_mode", None) != "colocate":
        return None
    # Every TP rank generates the gathered rows; one with no tool rows would not cap, so skip TP.
    tp = getattr(getattr(trainer, "args", None), "vllm_tensor_parallel_size", None)
    if (tp or getattr(trainer, "vllm_tensor_parallel_size", 1) or 1) > 1:
        return None
    llm = getattr(getattr(trainer, "vllm_generation", None), "llm", None)
    if llm is None:
        llm = getattr(trainer, "llm", None)
    # Unsloth's own tensor parallel engine (UNSLOTH_TP_SIZE) leaves TRL's arg at 1 but gathers the same way.
    if (getattr(llm, "_unsloth_tensor_parallel", None) or 1) > 1:
        return None
    return llm


def _per_row_params(params, budgets):
    """Returns (per-row SamplingParams, tokens capped), or None when no row needs a cap or the params are unsupported."""
    if params is None or isinstance(params, (list, tuple)):
        return None
    max_tokens = getattr(params, "max_tokens", None)
    if max_tokens is None or getattr(params, "n", 1) != 1 or not hasattr(params, "clone"):
        return None
    per_row = []
    capped = 0
    for budget in budgets:
        # vLLM needs max_tokens >= 1; TRL's slice after the call still trims a zero budget row to nothing.
        limit = max(1, int(budget))
        if limit >= max_tokens:
            per_row.append(params)
            continue
        clone = params.clone()
        clone.max_tokens = limit
        # TRL suppresses EOS for min_tokens and keeps the first `limit` tokens, so the kept tokens are the same.
        if (getattr(clone, "min_tokens", 0) or 0) > limit:
            clone.min_tokens = limit
        capped += max_tokens - limit
        per_row.append(clone)
    if not capped:
        return None
    return per_row, capped


@contextlib.contextmanager
def post_tool_budget_scope(trainer, used_lengths):
    """Cap the first `llm.generate` in the scope at each row's remaining budget if it has one prompt per row; TRL's slice keeps the same tokens."""
    limit = getattr(trainer, "max_completion_length", None)
    llm = _colocated_llm(trainer) if post_tool_budget_enabled() else None
    if llm is None or limit is None or not used_lengths:
        yield
        return
    budgets = [int(limit) - int(used) for used in used_lengths]
    had_own = "generate" in getattr(llm, "__dict__", {})
    original = getattr(llm, "generate", None)
    if original is None:
        yield
        return
    state = {"done": False}

    def generate(*args, **kwargs):
        if state["done"]:
            return original(*args, **kwargs)
        state["done"] = True
        prompts = args[0] if args else kwargs.get("prompts", None)
        in_kwargs = "sampling_params" in kwargs
        params = (
            kwargs.get("sampling_params") if in_kwargs else (args[1] if len(args) > 1 else None)
        )
        per_row = None
        if isinstance(prompts, (list, tuple)) and len(prompts) == len(budgets):
            per_row = _per_row_params(params, budgets)
        if per_row is None:
            POST_TOOL_BUDGET_STATS["skipped"] += 1
            return original(*args, **kwargs)
        POST_TOOL_BUDGET_STATS["applied"] += 1
        POST_TOOL_BUDGET_STATS["tokens_capped"] += per_row[1]
        if in_kwargs:
            kwargs["sampling_params"] = per_row[0]
        else:
            args = (args[0], per_row[0]) + tuple(args[2:])
        return original(*args, **kwargs)

    try:
        llm.generate = generate
    except (AttributeError, TypeError):
        yield
        return
    try:
        yield
    finally:
        try:
            if had_own:
                llm.generate = original
            else:
                del llm.generate
        except AttributeError:
            pass
