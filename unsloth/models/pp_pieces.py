# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""How many micro-batches a pipeline parallel step runs as (UNSLOTH_PP_MICROBATCHES unset).

More micro-batches let the stages overlap, but each one launches every layer again. Measured on two RTX 3090, 4 rows:
Qwen4 takes 0.27 s with one micro-batch and 0.42 s with four (up to 600 tokens), 0.48 / 0.46 / 0.52 s with 1 / 2 / 4
(up to 1900). The count is chosen once, before the first step, because a change later compiles the layers again: from
the usual row length of the dataset, and only if a micro-batch of its longest rows fits the free memory of every stage."""

import torch

# Multiply-adds in one layer that take as long as launching it once more; mixtures of experts launch more kernels.
LAUNCH_WORK = 4e10
LAUNCH_WORK_EXPERTS = 1.6e11
_PLAN = "_unsloth_pieces"
_RESERVE = 2 << 30


def layer_work(layer, config):
    """Work of one decoder layer per token, in launches of that layer; of the experts, those a token visits count."""
    work, experts = 0, False
    for name, module in layer.named_modules():
        path = set(name.split("."))
        experts = experts or "experts" in path
        wide = getattr(module, "in_features", None), getattr(module, "out_features", None)
        if all(isinstance(n, int) for n in wide) and not (
            {"lora_A", "lora_B", "experts", "base_layer"} & path
        ):
            work += wide[0] * wide[1]
    if not experts:
        return work / LAUNCH_WORK
    names = ("num_experts_per_tok", "top_k_experts", "moe_k")
    visits = next((v for v in (getattr(config, n, None) for n in names) if v), 1)
    wide = getattr(config, "moe_intermediate_size", None) or config.intermediate_size
    hidden = getattr(config, "moe_latent_size", None) or config.hidden_size
    return (work + 3 * visits * hidden * wide) / LAUNCH_WORK_EXPERTS


def pieces_worth(
    work,
    counts,
    stages,
    batches = 1,
):
    """Of `counts`, the micro-batches per batch that take the least time. `work`: layer_work times the batch's tokens;
    `batches` run in one step (gradient accumulation). m micro-batches pass p stages in m + p - 1 turns."""
    return min(sorted(counts), key = lambda m: (m * batches + stages - 1) * (1 + work / m))


def _applies(stage):
    from .pp_env import _gpipe_needs_stage_count
    from .pp_native import _gradient_checkpointing_on

    layout = getattr(stage, "env_layout", None)
    return (
        layout is not None
        and layout.microbatches is None
        and getattr(stage, "schedule_auto", False)
        and not getattr(getattr(stage, "spec", None), "multi", False)
        and not stage.composed  # data and tensor parallel ranks would have to agree too
        and not _gpipe_needs_stage_count()
        # without it a stage keeps the activations of more layers
        and _gradient_checkpointing_on(stage.model)
    )


def _usable_bytes(stage):
    from ._utils import usable_cuda_bytes
    return usable_cuda_bytes(stage.device) if stage.device.type == "cuda" else 0


def _tokens_that_fit(stage, config):
    """Tokens of one micro-batch the free memory takes for sure: 256 values of the hidden size per token in one layer
    (the copies above needed up to 200), the logits where the loss needs them whole, gradients and optimizer state."""
    from .pp_native import _is_causal_lm_loss

    inner = stage.parts.inner
    each = 512 * config.hidden_size
    if stage.is_last and not (
        getattr(inner, "lm_head", None) is not None
        and _is_causal_lm_loss(getattr(inner, "loss_function", None))
    ):
        each += 10 * config.vocab_size
    state = sum(12 * p.numel() for p in stage.module.parameters() if p.requires_grad)
    return max(0, _usable_bytes(stage) - state - _RESERVE) // each


def _row_tokens(trainer, rows, length):
    """(longest, usual) row of the training batches in tokens, or None when a longer row could come unannounced. A
    dataset that does not tell (streaming) counts as full rows; its first batch, of `length` tokens, as usual."""
    from ._utils import _known_row_tokens, _trainer_batch

    args = trainer.args
    cut = any(getattr(args, name, None) for name in ("max_length", "max_seq_length"))
    limit = _trainer_batch(trainer)[2] if cut else 1 << 40
    known = _known_row_tokens(trainer, rows, limit)
    return known or ((limit, length) if cut else None)


def plan_pieces(
    trainer,
    stage,
    length,
    batches = 1,
):
    """Before the first training step, alike on every stage: the micro-batches of each batch from now on. `batches` of
    them make one step (gradient accumulation)."""
    if _PLAN in stage.__dict__:
        return
    stage.__dict__[_PLAN] = None
    if not _applies(stage):
        return
    import torch.distributed as dist

    from .pp_env import _comm_device

    rows = int(getattr(trainer.args, "per_device_train_batch_size", None) or 0)
    longest, usual = (_row_tokens(trainer, rows, length) if rows else None) or (0, 0)
    config = getattr(stage.parts.decoder, "config", None)
    layers = stage.parts.layers[stage.start : stage.end]
    each = max((layer_work(layer, config) for layer in layers), default = 0.0)
    plan = torch.tensor(
        [each, usual, longest, -_tokens_that_fit(stage, config)],
        dtype = torch.float64,
        device = _comm_device(stage),
    )
    dist.all_reduce(plan, op = dist.ReduceOp.MAX, group = stage.group)  # one answer on all stages
    each, usual, longest, fits = plan.tolist()
    counts = [
        m
        for m in range(1, stage.n_microbatches + 1)
        if rows % m == 0 and rows // m * longest <= -fits
    ]
    if each and usual and longest and counts:
        m = pieces_worth(each * usual * rows, counts, stage.num_stages, batches)
        stage.__dict__[_PLAN] = (m, rows // m, int(1 / each))


def planned_pieces(stage, rows, default):
    """Micro-batches for a batch of `rows` rows (None: packed documents, cut anywhere), at most `default`: never more
    rows in one than planned."""
    plan = stage.__dict__.get(_PLAN)
    if not plan:
        return default
    count, most, _ = plan
    if rows is None:
        return min(count, default)
    return next((m for m in range(1, default + 1) if rows % m == 0 and rows // m <= most), default)


def launch_tokens(stage):
    """Tokens whose work takes as long as launching one more micro-batch, for the plans of packed and accumulated
    batches (0: the default count stays)."""
    plan = stage.__dict__.get(_PLAN)
    return plan[2] if plan else 0
