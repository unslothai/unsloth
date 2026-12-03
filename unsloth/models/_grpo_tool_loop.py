# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Helpers for the TRL `_tool_call_loop` source rewrites in rl_replacements.py (GRPO and distillation).

run_tool_rows: TRL awaits each row's async tool calls before it starts the next row's, so one tool round costs the
sum of the rows' tool latencies. The rewritten loop still calls the sync tools and builds the coroutines row by row,
then awaits every row's coroutines in one gather and appends the results row by row. Results, message order,
error strings and failure counts are unchanged. Only the interleaving across rows moves: a later row's sync tools
now run before an earlier row's async tools finish, as rows' async tools already overlap each other within one row.
UNSLOTH_GRPO_CONCURRENT_TOOLS=0 keeps TRL's per-row loop.

post_tool_budget_scope: after a tool call TRL decodes up to max_completion_length new tokens for every row, then
slices off whatever exceeds that row's remaining budget. With a colocated vLLM engine each row now asks for at most
its remaining budget (per-request SamplingParams), so the kept tokens are the same and the excess is never decoded.
UNSLOTH_GRPO_POST_TOOL_BUDGET=0 keeps TRL's full-length post-tool decode.
"""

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
    """rows: one [(name, coroutine), ...] list per tool row. Await every coroutine together on `loop` and return one
    [(name, result_or_exception), ...] list per row, the same value TRL's per-row `_run_async_tools` returns."""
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
    # Tensor parallel ranks all generate the gathered rows with identical params; a rank with no tool rows would not cap.
    tp = getattr(getattr(trainer, "args", None), "vllm_tensor_parallel_size", None)
    if (tp or getattr(trainer, "vllm_tensor_parallel_size", 1) or 1) > 1:
        return None
    llm = getattr(getattr(trainer, "vllm_generation", None), "llm", None)
    if llm is None:
        llm = getattr(trainer, "llm", None)
    return llm


def _per_row_params(params, budgets):
    """One SamplingParams per row with max_tokens = min(max_tokens, remaining budget); None when not applicable."""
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
    """Around TRL's post-tool `_generate_single_turn`: used_lengths[i] = completion + tool tokens row i already holds.
    The first colocated `llm.generate` call over exactly these rows gets one SamplingParams per row capped at that
    row's remaining budget; any other call (server mode, transformers generate, a tensor parallel gather that changes
    the row count) is left as it was, and TRL's slice after the call keeps outputs identical in every case."""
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
