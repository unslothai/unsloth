# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Stages pick the int8 base for their own layers at the first step; they need not agree, and a checkpoint keeps it."""

import os

import torch

_PENDING = "_unsloth_int8_lora_stage"
_SETTLED = "_unsloth_int8_lora_stage_settled"
_LAYERS = "_unsloth_int8_lora_stage_layers"
_ASKED = "_unsloth_int8_lora_stage_asked"


def plain_pipeline_launch():
    try:
        from .ep_native import ep_env_size
        from .tp_env import env_layout

        layout = env_layout()
        if layout is None or layout.pp < 2 or ep_env_size() > 1:
            return False
        return (
            layout.tp == 1
            and layout.dp == 1
            and not getattr(layout, "fsdp2", False)
            and (getattr(layout, "stages_per_rank", None) or 1) == 1
        )
    except Exception:
        return False


def note_load(
    model,
    full_finetuning = False,
    qat_scheme = None,
    fast_inference = False,
):
    from . import float8_training as f8t

    if (
        full_finetuning
        or qat_scheme is not None
        or fast_inference
        or getattr(model, "peft_config", None)
        or not plain_pipeline_launch()
    ):
        return False
    try:
        kind = f8t._loaded_base_kind(model)
        if kind == "float32" or (kind is not None and f8t._fp8_base_convertible(model)):
            return False
        model.__dict__[_PENDING] = True
    except Exception:
        return False
    return True


def ask(model):
    """load_in_8bit = "int8" by name: no speed floor and no list of measured cards, as on one GPU."""
    model.__dict__[_PENDING] = model.__dict__[_ASKED] = True


def _asked(model):
    from .float8_training import _model_attr
    return _model_attr(model, _ASKED, bool) is True


def _pending(model):
    from .float8_training import _model_attr
    return _model_attr(model, _PENDING, bool) is True


def _spike_layers(trainer, stage):
    import torch.distributed as dist

    from . import float8_training as f8t
    from .pp_driver import _DRIVER, PipelineDriver
    from .pp_env import _driver_blocker

    model, parts = stage.model, stage.parts
    hidden = f8t._model_hidden_size(model)
    if len(parts.layers) < f8t._INT8_SPIKE_MIN_BLOCKS:
        return {}
    if hidden is None or _driver_blocker(getattr(stage, "env_layout", None), model) is not None:
        return None
    names = {id(module): name for name, module in model.named_modules()}
    writers, peaks, hooks = {}, {}, []

    def watch(index):
        def hook(module, args, output):
            output = output[0] if isinstance(output, (tuple, list)) else output
            top = output.detach().abs().reshape(output.shape[0], -1).amax(1).float().cpu()
            peaks.setdefault(index, []).append(top)

        return hook

    config = getattr(model, "config", None)
    vocab = (getattr(config, "text_config", None) or config).vocab_size
    dtype = next(
        (p.dtype for p in stage.parameters() if p.dtype in (torch.bfloat16, torch.float16)),
        torch.bfloat16,
    )
    rows = torch.tensor(f8t._first_token_ids(model, vocab), device = stage.device)[:, None]
    stats = stage.__dict__.get("_unsloth_driver_stats")
    driver = stage.__dict__.get(_DRIVER) or PipelineDriver(stage, trainer)
    training = model.training
    try:
        for index in range(stage.start, stage.end):
            for child in parts.layers[index].children():
                found = [m for m in child.modules() if f8t._mlp_output_linear(m, hidden)]
                if found and "attn" not in names[id(child)].rsplit(".", 1)[-1]:
                    writers.setdefault(index, []).extend(found)
                    hooks.append(child.register_forward_hook(watch(index)))
        model.eval()  # no gradient checkpointing: its offload buffers expect a backward
        device = stage.device
        with (
            torch.no_grad(),
            torch.random.fork_rng(devices = [device] if device.type == "cuda" else []),
            torch.autocast(device.type, dtype = dtype),
            f8t._nothing_compiles(),
        ):
            driver.run(lambda: (parts.decoder(input_ids = rows, use_cache = False), None)[1])
    finally:
        model.train(training)
        for hook in hooks:
            hook.remove()
        if stats is not None:
            stage.__dict__["_unsloth_driver_stats"] = stats
        elif _DRIVER not in stage.__dict__:
            stage.__dict__.pop("_unsloth_driver_stats", None)
    every = [None] * stage.num_stages
    own = {index: torch.cat(tops).tolist() for index, tops in peaks.items()}
    dist.all_gather_object(every, (own, len(writers)), group = stage.group)
    whole = {index: tops for part, _ in every for index, tops in part.items()}
    if len(whole) != sum(count for _, count in every):
        return None
    order = sorted(whole)
    spikes = f8t._int8_spike_blocks([list(row) for row in zip(*(whole[i] for i in order))])
    return {id(m): names[id(m)] for k in spikes for m in writers.get(order[k], ())}


def _tokens(stage, inputs):
    from .float8_training import _micro_batch_tokens
    from .pp_driver import _DRIVER

    tokens = _micro_batch_tokens(inputs)
    if tokens is None:
        return None
    driver = stage.__dict__.get(_DRIVER)
    if driver is not None:
        parts = driver._parts(tokens)
    else:
        from .pp_env import resolve_microbatches

        note = stage.__dict__.get("_unsloth_mb_note")
        stage.__dict__["_unsloth_mb_note"] = True
        try:
            parts, _ = resolve_microbatches(stage, int(inputs["input_ids"].shape[0]))
        finally:
            if note is None:
                stage.__dict__.pop("_unsloth_mb_note", None)
    return -(-tokens // max(parts, 1))


def _refusal(trainer, stage, inputs, recorded):
    """(why this stage trains on the base as loaded, whether the base is 4-bit, whether to say so)."""
    from . import float8_training as f8t
    from ._utils import _trainer_generates_or_teaches

    model = stage.model
    asked = _asked(model)
    if _trainer_generates_or_teaches(trainer):
        return "this trainer also generates or runs a second model", False, asked
    why = f8t.int8_lora_auto_reason(model, stage = True, asked = asked)
    nf4 = f8t._loaded_base_kind(model) is not None
    if why is not None:
        return why, nf4, asked
    if recorded == 0:
        return "as in the checkpoint this run resumes", nf4, True
    if recorded < 0 and not asked:
        tokens = _tokens(stage, inputs)
        if tokens is None:
            return "the micro-batch size is unknown", nf4, True
        device = f8t._single_cuda_device(model)
        floor = f8t.int8_lora_auto_min_tokens(
            f8t._model_hidden_size(model),
            f8t._multiprocessor_count(device),
            None if nf4 else device,
        )
        if tokens < floor:
            return f"{tokens} tokens per micro-batch, below the int8 floor {floor}", nf4, True
    return None, nf4, False


def _recorded(trainer, stage):
    """[layers this stage had in int8 in the resumed checkpoint (-1: unknown), how many it chose if not all fit]"""
    from .int8_lora_ddp import RECORD_KEY, _recorded_layers

    record = (getattr(trainer.state, "stateful_callbacks", None) or {}).get(RECORD_KEY) or {}
    stages = record.get("stages") or ()
    if len(stages) == stage.num_stages:
        return stages[stage.stage_index]
    return [_recorded_layers(trainer), None]


def _convert(trainer, stage, inputs, nf4, most):
    from . import float8_training as f8t
    from .int8_lora_ddp import INT8_LORA_DDP_ON, _mark

    model = stage.model
    owner = f8t._fp8_lora_owner(model)
    for target in (model, owner):
        target._unsloth_fp8_lora_recipe = f8t.INT8_LORA_RECIPE
        target._unsloth_int8_lora_auto = True
        if nf4:
            target._unsloth_int8_lora_nf4 = f8t.INT8_LORA_NF4_PENDING
    _mark(model, INT8_LORA_DDP_ON)  # this rank owns its layers' weights whole, as under DDP
    if nf4:
        f8t.note_longest_int8_batch(trainer)
        f8t._settle_int8_lora_nf4(model, inputs, floor = 0, most = most)
    else:
        f8t.enable_fp8_lora(model, f8t.INT8_LORA_RECIPE)
    part = owner.__dict__.get("_unsloth_int8_lora_nf4_part") if nf4 else None
    count = sum("_unsloth_fp8_lora" in m.__dict__ for m in model.modules())
    return [count, None if part is None else len(part)]


def settle(trainer, stage, inputs):
    if trainer.__dict__.get(_SETTLED):
        from .int8_lora_ddp import keep_record
        return keep_record(trainer)
    trainer.__dict__[_SETTLED] = True
    model = getattr(stage, "model", None)
    if not _pending(model):
        return None
    if any(count for count, _ in model.__dict__.get(_LAYERS, ())):
        return _note_layers(trainer, model.__dict__[_LAYERS])
    import torch.distributed as dist

    from . import float8_training as f8t

    inputs = f8t._whole_batch(inputs)
    try:
        recorded, most = _recorded(trainer, stage)
        why, nf4, told = _refusal(trainer, stage, inputs, recorded)
    except Exception as error:
        why, nf4, told = f"{type(error).__name__}: {error}", False, True
    every = [None] * stage.num_stages
    dist.all_gather_object(every, (why, told), group = stage.group)
    own = [0, None]
    if any(reason is None for reason, _ in every):
        found = None
        if os.environ.get("UNSLOTH_INT8_LORA_EXACT", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        ):
            try:
                found = _spike_layers(trainer, stage)
            except NotImplementedError:
                found = None
            f8t._fp8_lora_owner(model).__dict__[f8t._INT8_EXACT] = (
                f8t._kept_16bit_writers(model) if found is None else found
            )
        if why is None:
            own = _convert(trainer, stage, inputs, nf4, most)
    stages = [None] * stage.num_stages
    dist.all_gather_object(stages, own, group = stage.group)
    if stage.stage_index == 0:
        _report(every, [count for count, _ in stages])
    model.__dict__[_LAYERS] = stages
    _note_layers(trainer, stages)
    return own[0]


def _note_layers(trainer, stages):
    from .int8_lora_ddp import keep_record

    total = sum(count for count, _ in stages)
    if total:
        # The last stage runs the trainer's own step too, which would decide once more.
        trainer.__dict__["_unsloth_int8_lora_auto_settled"] = True
    trainer.__dict__["_unsloth_int8_lora_ddp_layers"] = total
    trainer.__dict__[_LAYERS] = stages
    keep_record(trainer)


def _report(reasons, counts):
    if any(counts):
        parts = ", ".join(f"stage {i}: {n}" for i, n in enumerate(counts))
        print(
            f"Unsloth: pipeline stages train on the faster int8 LoRA base, layers in int8: {parts}. "
            "UNSLOTH_LORA_BASE_INT8=0 keeps the base as loaded."
        )
        return
    why = next((reason for reason, told in reasons if told), None)
    if why is not None:
        print(f"Unsloth: every pipeline stage keeps the LoRA base as loaded ({why}).")
