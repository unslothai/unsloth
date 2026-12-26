# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Micro-batches per pipeline step when UNSLOTH_PP_MICROBATCHES is unset, chosen once per trainer before its first step
(a later change compiles the layers again)."""

import os

import torch

# Multiply-adds worth one more launch of a layer; mixtures of experts launch more kernels.
LAUNCH_WORK = 4e10
LAUNCH_WORK_EXPERTS = 1.6e11
_PLAN = "_unsloth_pieces"
_RESERVE = 2 << 30


def layer_work(layer, config):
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


def _whole_logits(inner):
    from .fused_label_smoothing import output_head_not_fusable
    from .pp_native import _is_causal_lm_loss

    head = getattr(inner, "lm_head", None)
    off = os.environ.get("UNSLOTH_PP_FUSED_CE", "1").strip().lower() in ("0", "false", "no", "off")
    return (
        off
        or head is None
        or not _is_causal_lm_loss(getattr(inner, "loss_function", None))
        or output_head_not_fusable(head)
    )


def _tokens_that_fit(stage, config):
    """Tokens of one micro-batch the free memory takes for sure: 512 bytes per hidden unit and token in one layer
    (256 values of 2 bytes, measured up to 200), the logits if the loss needs them whole, gradients, optimizer state."""
    each = 512 * config.hidden_size
    if stage.is_last and _whole_logits(stage.parts.inner):
        each += 10 * config.vocab_size
    state = sum(12 * p.numel() for p in stage.module.parameters() if p.requires_grad)
    return max(0, _usable_bytes(stage) - state - _RESERVE) // each


def _row_tokens(trainer, rows, length):
    """(longest, usual) row in tokens, or None if a longer row may come unannounced; a stream counts as full rows."""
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
    padded = True,
):
    stage.__dict__[_PLAN] = trainer.__dict__.get(_PLAN)
    if _PLAN in trainer.__dict__:
        return
    trainer.__dict__[_PLAN] = None
    if not _applies(stage):
        return
    import torch.distributed as dist

    from .pp_env import _comm_device

    rows = int(getattr(trainer.args, "per_device_train_batch_size", None) or 0)
    longest, usual = (_row_tokens(trainer, rows, length) if rows else None) or (0, 0)
    if padded and longest:
        longest = max(longest, length)  # a collator may pad further than the longest row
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
        plan = (m, rows // m, int(1 / each), int(rows // m * longest))
        stage.__dict__[_PLAN] = trainer.__dict__[_PLAN] = plan


def planned_pieces(stage, rows, default):
    """Micro-batches for `rows` (None: packed documents), at most `default`; never more rows in one than planned."""
    plan = stage.__dict__.get(_PLAN)
    if not plan:
        return default
    count, most = plan[:2]
    if rows is None:
        return min(count, default)
    return next((m for m in range(1, default + 1) if rows % m == 0 and rows // m <= most), default)


def launch_tokens(stage):
    """Tokens whose work takes as long as launching one more micro-batch (0: the default count stays)."""
    plan = stage.__dict__.get(_PLAN)
    return plan[2] if plan else 0


def planned_tokens(stage):
    plan = stage.__dict__.get(_PLAN)
    return plan[3] if plan else 0


def forget_pieces(stage):
    stage.__dict__.pop(_PLAN, None)
