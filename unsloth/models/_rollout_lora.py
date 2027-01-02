# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""A shared vLLM engine (fast_inference) holds the base weights: a call without a lora_request samples the base model."""

import contextlib
import functools
import inspect
import os


def vllm_gen_lora_name():
    """Per device, so two ranks on one node do not race on one adapter directory."""
    name = "vllm_gen_lora"
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        name += "_" + os.environ.get("CUDA_VISIBLE_DEVICES", "0").replace(",", "")
    return name


def _caller_bound_a_lora(bound, args, kwargs):
    """A keyword lora_request = None does not count: on a shared engine it means base-model rollouts."""
    if kwargs.get("lora_request", None) is not None:
        return True
    try:
        positional = inspect.signature(bound).bind_partial(*args).arguments
    except (TypeError, ValueError):
        # The callable cannot be introspected, so injecting the adapter is the safe default.
        return False
    return "lora_request" in positional


def with_lora(bound, load_lora):
    """`bound` (the engine's generate or chat), asking for the LoRA in training unless the caller names one."""

    @functools.wraps(bound)
    def generate_with_lora(*args, **kwargs):
        if load_lora is not None and not _caller_bound_a_lora(bound, args, kwargs):
            kwargs["lora_request"] = load_lora(vllm_gen_lora_name(), load_tensors = True)
        return bound(*args, **kwargs)

    return generate_with_lora


def without_reload(bound):
    """collective_rpc of an engine that shares the live weights: reload_weights would restore the checkpoint."""

    @functools.wraps(bound)
    def collective_rpc(method, *args, **kwargs):
        return None if method == "reload_weights" else bound(method, *args, **kwargs)

    return collective_rpc


@contextlib.contextmanager
def engine_methods(llm, replacements):
    """Swaps methods of this engine object, name -> function of the bound method, until the block ends."""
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


def rollout_lora(trainer):
    """While a custom rollout runs, every direct call of a shared engine samples with the LoRA in training.

    TRL merges the LoRA into its own engine before rollout_func. We skip that sync for a shared engine, and
    rollout_func, like trl.experimental.openenv, calls llm.generate / llm.chat past VLLMGeneration.generate.
    """
    generation = getattr(trainer, "vllm_generation", None)
    llm = getattr(generation, "llm", None) or getattr(trainer, "llm", None)
    if not getattr(trainer, "use_vllm", False) or not getattr(llm, "shared_weights", False):
        return contextlib.nullcontext()
    model = getattr(trainer, "model", None)
    load_lora = getattr(generation, "_unsloth_load_lora", None) or getattr(model, "load_lora", None)
    if load_lora is None:
        return contextlib.nullcontext()
    several_ranks = getattr(getattr(trainer, "accelerator", None), "num_processes", 1) > 1

    def load(*args, **kwargs):
        if several_ranks:
            from unsloth_zoo.vllm_utils import _lora_is_sharded
            if _lora_is_sharded(model):
                # Loading gathers on every rank, but episodes can end after different numbers of turns.
                raise NotImplementedError(
                    "Unsloth: a rollout_func that calls vLLM needs the whole LoRA on every GPU. "
                    "Use one GPU or DDP instead of a sharded model."
                )
        return load_lora(*args, **kwargs)

    add_lora = functools.partial(with_lora, load_lora = load)
    return engine_methods(
        llm, {"generate": add_lora, "chat": add_lora, "collective_rpc": without_reload}
    )


def call_rollout_func(trainer, *args, **kwargs):
    with rollout_lora(trainer):
        return trainer.rollout_func(*args, **kwargs)


def openenv_with_lora(function):
    """TRL's openenv helper, also right when it is called outside of rollout_func (an evaluation after training)."""

    @functools.wraps(function)
    def rollout_completions(trainer, *args, **kwargs):
        with rollout_lora(trainer):
            return function(trainer, *args, **kwargs)

    rollout_completions._unsloth_rollout_lora = True
    return rollout_completions
