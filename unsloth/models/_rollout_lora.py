# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import contextlib
import functools
import inspect
import os
import threading
import types

_ROLLOUT_LOCK = threading.Lock()


def vllm_gen_lora_name():
    name = "vllm_gen_lora"
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        name += "_" + os.environ.get("CUDA_VISIBLE_DEVICES", "0").replace(",", "")
    return name


def _lora_position(bound, args):
    """Index of lora_request among the positional arguments, or None."""
    try:
        signature = inspect.signature(bound)
        if "lora_request" in signature.bind_partial(*args).arguments:
            return list(signature.parameters).index("lora_request")
    except (TypeError, ValueError):
        pass
    return None


def with_lora(bound, load_lora):
    @functools.wraps(bound)
    def generate_with_lora(*args, **kwargs):
        if load_lora is None or kwargs.get("lora_request", None) is not None:
            return bound(*args, **kwargs)
        # None is no request of the caller: on a shared engine it means base-model rollouts.
        position = _lora_position(bound, args)
        if position is None:
            kwargs["lora_request"] = load_lora(vllm_gen_lora_name(), load_tensors = True)
        elif args[position] is None:
            request = load_lora(vllm_gen_lora_name(), load_tensors = True)
            args = (*args[:position], request, *args[position + 1 :])
        return bound(*args, **kwargs)

    return generate_with_lora


def without_reload(bound):
    """Skip reload_weights: it would overwrite the shared live weights with the checkpoint."""

    @functools.wraps(bound)
    def collective_rpc(method, *args, **kwargs):
        return None if method == "reload_weights" else bound(method, *args, **kwargs)

    return collective_rpc


@contextlib.contextmanager
def engine_methods(llm, replacements):
    saved = []
    try:
        for name, replace in replacements.items():
            bound = getattr(llm, name, None)
            if bound is None:
                continue
            had_own = name in getattr(llm, "__dict__", {})
            try:
                setattr(llm, name, replace(bound))
            except (AttributeError, TypeError):
                continue
            saved.append((name, had_own, bound))
        yield llm
    finally:
        for name, had_own, bound in reversed(saved):
            with contextlib.suppress(AttributeError):
                setattr(llm, name, bound) if had_own else delattr(llm, name)


def _runs_before_training_forward(model):
    """Modules every training forward goes through; compiled inner layers ignore late hooks."""
    found, inner = {}, model
    for _ in range(6):
        if not hasattr(inner, "register_forward_pre_hook"):
            break
        found[id(inner)] = inner
        inner = getattr(inner, "base_model", None) or getattr(inner, "model", None)
    with contextlib.suppress(Exception):
        embedding = model.get_input_embeddings()
        found[id(embedding)] = embedding
    return [module for module in found.values() if hasattr(module, "register_forward_pre_hook")]


@contextlib.contextmanager
def _one_load_per_rollout(llm, model):
    """vLLM may fold the LoRA into shared weights, so a training forward first pauses vLLM."""
    pause = scope = None
    if os.environ.get("UNSLOTH_VLLM_ROLLOUT_SCOPE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    ):
        with contextlib.suppress(ImportError):
            # An older unsloth_zoo has no pause, and its scope blocks calls from other threads.
            from unsloth_zoo.vllm_utils import vllm_rollout_scope as scope
            from unsloth_zoo.vllm_utils import vllm_rollout_scope_pause as pause
    if pause is None:
        yield
        return
    hooks = [
        module.register_forward_pre_hook(lambda *_: pause(llm))
        for module in _runs_before_training_forward(model)
    ]
    try:
        with scope(llm):
            yield
    finally:
        for hook in hooks:
            hook.remove()


@contextlib.contextmanager
def _one_rollout_per_engine(llm, parts):
    with _ROLLOUT_LOCK:
        rollout = getattr(llm, "__dict__", {}).get("_unsloth_rollout_lora")
        if rollout is None:
            with contextlib.ExitStack() as stack:
                for part in parts:
                    stack.enter_context(part)
                rollout = types.SimpleNamespace(users = 0, parts = stack.pop_all())
            llm._unsloth_rollout_lora = rollout
        rollout.users += 1
    try:
        yield
    finally:
        with _ROLLOUT_LOCK:
            rollout.users -= 1
            if rollout.users == 0:
                llm._unsloth_rollout_lora = None
                rollout.parts.close()


@contextlib.contextmanager
def rollout_lora(trainer):
    """Direct llm.generate/chat calls skip VLLMGeneration.generate, which adds the training LoRA."""
    generation = getattr(trainer, "vllm_generation", None)
    llm = getattr(generation, "llm", None) or getattr(trainer, "llm", None)
    model = getattr(trainer, "model", None)
    load_lora = getattr(generation, "_unsloth_load_lora", None) or getattr(model, "load_lora", None)
    shared = getattr(trainer, "use_vllm", False) and getattr(llm, "shared_weights", False)
    if not shared or load_lora is None:
        yield
        return
    several_ranks = getattr(getattr(trainer, "accelerator", None), "num_processes", 1) > 1

    def load(*args, **kwargs):
        if several_ranks:
            from unsloth_zoo.vllm_utils import _lora_is_sharded
            if _lora_is_sharded(model):
                # Loading gathers on all ranks, but episodes end after different numbers of turns.
                raise NotImplementedError(
                    "Unsloth: a rollout_func that calls vLLM needs the whole LoRA on every GPU. "
                    "Use one GPU or DDP instead of a sharded model."
                )
        return load_lora(*args, **kwargs)

    add_lora = functools.partial(with_lora, load_lora = load)
    replacements = {"generate": add_lora, "chat": add_lora, "collective_rpc": without_reload}
    parts = (_one_load_per_rollout(llm, model), engine_methods(llm, replacements))
    with _one_rollout_per_engine(llm, parts):
        yield


def call_rollout_func(trainer, *args, **kwargs):
    with rollout_lora(trainer):
        return trainer.rollout_func(*args, **kwargs)


def openenv_with_lora(function):
    @functools.wraps(function)
    def rollout_completions(trainer, *args, **kwargs):
        with rollout_lora(trainer):
            return function(trainer, *args, **kwargs)

    rollout_completions._unsloth_rollout_lora = True
    return rollout_completions
