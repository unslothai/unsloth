# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Length-sorted scoring for GRPO / RLOO / OnlineDPO model-based rewards.

TRL scores every completion of a generation batch with one right-padded forward of the reward model
(``reward_func(**reward_inputs).logits[:, 0]`` under ``torch.inference_mode``), so a batch padded to its longest
prompt + completion spends most of the forward on padding. The wrapper sorts the rows by length and runs them in
micro-batches of at most ``UNSLOTH_REWARD_MODEL_BATCH_TOKENS`` padded tokens (default 8192; 0 turns it off), each
trimmed to its own longest row, then puts the scores back in the original order. Right padding means the trimmed
columns are padding only, so every row keeps all of its tokens and positions. With no padding to trim, only an
explicit budget (the ``budget`` argument or the environment variable) splits the rows; a row over it runs alone.
"""

import functools
import inspect
import os

import torch

__all__ = ["wrap_reward_models", "length_sorted_forward"]

_WRAPPED_ATTR = "_unsloth_length_sorted_forward"
_DEFAULT_BUDGET = 8192
# Scored batches and micro-batches, for tests and logs.
COUNTS = {"batches": 0, "chunks": 0}


def _token_budget():
    value = os.environ.get("UNSLOTH_REWARD_MODEL_BATCH_TOKENS", str(_DEFAULT_BUDGET))
    try:
        return int(value)
    except ValueError:
        return _DEFAULT_BUDGET


def _token_budget_is_set():
    # A valid positive UNSLOTH_REWARD_MODEL_BATCH_TOKENS is the user's own limit, not the default heuristic.
    try:
        return int(os.environ.get("UNSLOTH_REWARD_MODEL_BATCH_TOKENS", "")) > 0
    except ValueError:
        return False


def _right_padded_lengths(attention_mask):
    # Lengths when every row is ones then zeros (right padding), else None.
    if not torch.is_tensor(attention_mask) or attention_mask.dim() != 2:
        return None
    lengths = attention_mask.sum(dim = 1)
    positions = torch.arange(attention_mask.shape[1], device = attention_mask.device)
    if not torch.equal(positions.unsqueeze(0) < lengths.unsqueeze(1), attention_mask.bool()):
        return None
    return lengths


def _forwards_are_collective(module):
    # FSDP / ZeRO-3 / expert / tensor parallel forwards run collectives, and each rank picks its micro-batches
    # from its own lengths, so ranks would run different numbers of forwards and hang. Read live per call: ZeRO-3
    # can go live after the trainer is built. Distributed with no way to tell: assume collective.
    import torch.distributed as dist

    if (
        module is None
        or not (dist.is_available() and dist.is_initialized())
        or dist.get_world_size() == 1
    ):
        return False
    try:
        from unsloth_zoo.rl_replacements import grpo_forwards_are_collective
    except Exception:
        return True
    try:
        return bool(grpo_forwards_are_collective(module))
    except Exception:
        return True


def _chunks(lengths, budget):
    # Greedy over rows sorted longest first: a chunk's padded size is its row count times its first row's length.
    order = sorted(range(len(lengths)), key = lambda i: -lengths[i])
    chunk = []
    for i in order:
        if chunk and (len(chunk) + 1) * max(lengths[chunk[0]], 1) > budget:
            yield chunk
            chunk = []
        chunk.append(i)
    if chunk:
        yield chunk


def _accepts_use_cache(forward):
    try:
        return "use_cache" in inspect.signature(forward).parameters
    except (TypeError, ValueError):
        return False


def length_sorted_forward(
    forward,
    budget = None,
    module = None,
):
    accepts_use_cache = _accepts_use_cache(forward)

    @functools.wraps(forward)
    def wrapped(*args, **kwargs):
        limit = _token_budget() if budget is None else budget
        if (
            not args
            and limit > 0
            and not torch.is_grad_enabled()
            and accepts_use_cache
            and "use_cache" not in kwargs
        ):
            kwargs["use_cache"] = False
        input_ids = kwargs.get("input_ids")
        attention_mask = kwargs.get("attention_mask")
        if (
            args
            or limit <= 0
            or torch.is_grad_enabled()
            or not torch.is_tensor(input_ids)
            or input_ids.dim() != 2
            or input_ids.numel() <= limit
            or _forwards_are_collective(module)
        ):
            return forward(*args, **kwargs)
        batch, width = input_ids.shape
        # Every other argument must be a [batch, width] tensor sliced alongside (token_type_ids), else pass through.
        for key, value in kwargs.items():
            if key in ("input_ids", "attention_mask"):
                continue
            if key == "use_cache" and value is False:
                continue
            if not (torch.is_tensor(value) and tuple(value.shape[:2]) == (batch, width)):
                return forward(*args, **kwargs)
        lengths = _right_padded_lengths(attention_mask)
        if lengths is None:
            return forward(*args, **kwargs)
        lengths = lengths.tolist()
        # No padding to trim: the default keeps one forward; an explicit budget still splits the rows (full width).
        if min(lengths) == width and budget is None and not _token_budget_is_set():
            return forward(*args, **kwargs)
        output_type, logits = None, None
        for chunk in _chunks(lengths, limit):
            index = torch.tensor(chunk, device = input_ids.device)
            length = max(max(lengths[i] for i in chunk), 1)
            out = forward(
                **{
                    key: (value[index, :length] if torch.is_tensor(value) else value)
                    for key, value in kwargs.items()
                }
            )
            COUNTS["chunks"] += 1
            chunk_logits = getattr(out, "logits", None)
            if not torch.is_tensor(chunk_logits) or chunk_logits.dim() != 2:
                # Not a pooled [rows, labels] head (a token-level model): score the batch as TRL would.
                out = chunk_logits = None
                return forward(*args, **kwargs)
            if logits is None:
                output_type = type(out)
                logits = chunk_logits.new_empty((batch, chunk_logits.shape[1]))
            logits[index] = chunk_logits
            out = chunk_logits = None
        COUNTS["batches"] += 1
        return output_type(logits = logits)

    setattr(wrapped, _WRAPPED_ATTR, True)
    return wrapped


def wrap_reward_models(trainer):
    if _token_budget() <= 0:
        return 0
    wrapped = 0
    for reward_func in getattr(trainer, "reward_funcs", None) or []:
        if not isinstance(reward_func, torch.nn.Module) or not hasattr(reward_func, "config"):
            continue
        forward = getattr(reward_func, "forward", None)
        if forward is None or getattr(forward, _WRAPPED_ATTR, False):
            continue
        reward_func.forward = length_sorted_forward(forward, module = reward_func)
        wrapped += 1
    return wrapped
