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
    "rollout_sleep_scope",
    "ROLLOUT_SLEEP_STATS",
]

_OFF = ("0", "false", "no", "off")

POST_TOOL_BUDGET_STATS = {"applied": 0, "skipped": 0, "tokens_capped": 0}
ROLLOUT_SLEEP_STATS = {"rollouts": 0, "deferred": 0}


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


def rollout_sleep_once_enabled():
    return os.environ.get("UNSLOTH_VLLM_SLEEP_ONCE_PER_ROLLOUT", "1").strip().lower() not in _OFF


_SLEEPS_PER_CALL = {}


def _sleeps_per_call(has_sleep_method, generate_source):
    return not has_sleep_method and "self.llm.sleep(" in generate_source


def _generate_sleeps_per_call(cls):
    """TRL <= 1.20: `VLLMGeneration.generate` sleeps the engine after every call and the class has no `sleep` method.
    Later TRL sleeps once per rollout through `VLLMGeneration.sleep`, so there is nothing to defer."""
    if cls in _SLEEPS_PER_CALL:
        return _SLEEPS_PER_CALL[cls]
    import inspect

    try:
        source = inspect.getsource(inspect.unwrap(cls.generate))
    except (AttributeError, OSError, TypeError):
        source = ""
    result = _sleeps_per_call(getattr(cls, "sleep", None) is not None, source)
    _SLEEPS_PER_CALL[cls] = result
    return result


class _RolloutEndSleep:
    """Issues the deferred sleep from a method of an object that owns the engine (`self.llm`), and records it as the
    caller of this rollout, so Unsloth Zoo's standby keep-awake decision treats it as the rollout-ending sleep, as it
    did each per-turn sleep. The rollout shape is the per-dimension maximum over turns (rows, prompt, completion), so
    it is never smaller than the last turn the per-turn sleep was sized by."""

    def __init__(self, llm):
        self.llm = llm

    def sleep(self, args, kwargs, shape):
        try:
            from unsloth_zoo import vllm_utils as _zoo

            owner_call = getattr(_zoo, "_standby_owner_call", None)
            state = getattr(_zoo, "_standby_state", None)
            if owner_call is not None and state is not None:
                s = state(self.llm)
                s["rollout_caller"] = owner_call(self.llm)
                if shape is not None:
                    s["rollout_shape"] = shape
        except Exception:
            pass
        return self.llm.sleep(*args, **kwargs)


def _output_shape(outputs):
    # Same (rows, prompt max, completion max) shape Unsloth Zoo sizes a rollout by: trainers pad each separately.
    rows, prompt_max, completion_max = 0, 0, 0
    for out in outputs if isinstance(outputs, (list, tuple)) else ():
        prompt = len(getattr(out, "prompt_token_ids", None) or ())
        for completion in getattr(out, "outputs", None) or ():
            rows += 1
            prompt_max = max(prompt_max, prompt)
            completion_max = max(completion_max, len(getattr(completion, "token_ids", None) or ()))
    return rows, prompt_max, completion_max


@contextlib.contextmanager
def rollout_sleep_scope(trainer):
    """Keep a standby (sleep mode) engine awake across the turns of one tool-calling rollout and sleep it once at the
    end. TRL <= 1.20 sleeps it (level 2) after every generate call and wakes it again for the next turn, so each turn
    unmaps and remaps the KV cache and drops the prefix cache. Nothing trains between turns, so keeping the engine
    awake costs no memory. UNSLOTH_VLLM_SLEEP_ONCE_PER_ROLLOUT=0 restores the per-turn sleep."""
    vg = getattr(trainer, "vllm_generation", None)
    llm = getattr(vg, "llm", None)
    if (
        llm is None
        or not rollout_sleep_once_enabled()
        or not getattr(trainer, "use_vllm", False)
        or not getattr(trainer, "tools", None)
        or getattr(trainer, "rollout_func", None) is not None
        or getattr(vg, "mode", None) != "colocate"
        or not getattr(vg, "enable_sleep_mode", False)
        or getattr(llm, "_unsloth_rollout_sleep_scope", False)
        or not _generate_sleeps_per_call(type(vg))
    ):
        yield
        return
    state = {"deferred": None, "shape": (0, 0, 0)}
    saved = []

    def override(obj, name, make):
        original = getattr(obj, name, None)
        if original is None:
            return
        had_own = name in getattr(obj, "__dict__", {})
        try:
            setattr(obj, name, make(original))
        except (AttributeError, TypeError):
            return
        saved.append((obj, name, had_own, original))

    def make_sleep(original):
        def sleep(*args, **kwargs):
            level = kwargs.get("level", args[0] if args else 1)
            try:
                level = int(level)
            except (TypeError, ValueError):
                level = 1
            if level < 1:
                return original(*args, **kwargs)
            state["deferred"] = (args, kwargs)
            ROLLOUT_SLEEP_STATS["deferred"] += 1
            return None

        return sleep

    def make_wake_up(original):
        def wake_up(*args, **kwargs):
            if state["deferred"] is not None:
                return None  # never slept: the engine is still awake
            return original(*args, **kwargs)

        return wake_up

    def make_engine_call(original):
        def call(*args, **kwargs):
            outputs = original(*args, **kwargs)
            state["shape"] = tuple(map(max, state["shape"], _output_shape(outputs)))
            return outputs

        return call

    def make_vg_generate(original):
        def generate(*args, **kwargs):
            try:
                return original(*args, **kwargs)
            finally:
                if state["deferred"] is not None:
                    # TRL marks the weights asleep after its sleep; they are not, so the next turn needs no re-sync.
                    vg._llm_weights_sleeping = False

        return generate

    override(llm, "sleep", make_sleep)
    override(llm, "wake_up", make_wake_up)
    override(llm, "generate", make_engine_call)
    override(llm, "chat", make_engine_call)
    override(vg, "generate", make_vg_generate)
    try:
        llm._unsloth_rollout_sleep_scope = True
    except (AttributeError, TypeError):
        pass
    ROLLOUT_SLEEP_STATS["rollouts"] += 1
    try:
        yield
    finally:
        for obj, name, had_own, original in reversed(saved):
            try:
                if had_own:
                    setattr(obj, name, original)
                else:
                    delattr(obj, name)
            except AttributeError:
                pass
        try:
            llm._unsloth_rollout_sleep_scope = False
        except (AttributeError, TypeError):
            pass
        if state["deferred"] is not None:
            args, kwargs = state["deferred"]
            shape = state["shape"] if state["shape"][0] else None
            _RolloutEndSleep(llm).sleep(args, kwargs, shape)
            vg._llm_weights_sleeping = True
