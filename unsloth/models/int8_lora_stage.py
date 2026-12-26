# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The automatic int8 LoRA base on pipeline stages (UNSLOTH_PARALLEL=pp=2).

At load a rank knows neither its layers nor its batch, so nothing converts there. At the first training step every stage
decides for its own layers as one GPU does for a whole model: its card, its free memory, the tokens of a micro-batch. The
stages need not agree, since a layer computes the same whatever base the other stages use. A checkpoint keeps the
decision, so a resumed run does not decide again from another first batch."""

import os

import torch

_PENDING = "_unsloth_int8_lora_stage"
_SETTLED = "_unsloth_int8_lora_stage_settled"
_LAYERS = "_unsloth_int8_lora_stage_layers"  # of every stage: on the model, and on each trainer that trains it


def plain_pipeline_launch():
    """UNSLOTH_PARALLEL asks for pipeline stages of one GPU each, and nothing else."""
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
    """After loading under a pipeline layout: remember that the stages may train on an int8 base."""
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


def _pending(model):
    from .float8_training import _model_attr
    return _model_attr(model, _PENDING, bool) is True


def _spike_layers(trainer, stage):
    """{id: name} of this stage's Linears to keep out of int8 (float8_training.int8_exact_linears), or None when they
    cannot be measured. One process probes the whole decoder; here a few first tokens go through all stages."""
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


def _as_batch(inputs):
    """`inputs` with `input_ids` of the size one forward sees. Older TRL versions keep the prompts and answers of DPO,
    KTO, ORPO and CPO apart until the loss; only the shape is read here."""
    from .float8_training import _micro_batch_tokens

    if _micro_batch_tokens(inputs) is not None or not hasattr(inputs, "get"):
        return inputs

    def size(key):
        ids = inputs.get(key)
        return tuple(ids.shape) if isinstance(ids, torch.Tensor) and ids.dim() == 2 else (0, 0)

    chosen, rejected = size("chosen_input_ids"), size("rejected_input_ids")
    # With labels of their own the answers hold the prompt already.
    prompt = 0 if "chosen_labels" in inputs else size("prompt_input_ids")[1]
    rows, length = chosen[0] + rejected[0], prompt + max(chosen[1], rejected[1])
    if not rows:
        rows, length = size("completion_input_ids")
    if not rows:
        return inputs
    return {"input_ids": torch.zeros((), dtype = torch.long).expand(rows, length)}


def _tokens(stage, inputs):
    """Tokens a frozen layer sees at once: a batch is cut into micro-batches. None: unknown."""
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
        stage.__dict__["_unsloth_mb_note"] = True  # quiet: the step prints it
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
    if _trainer_generates_or_teaches(trainer):
        return "this trainer also generates or runs a second model", False, False
    why = f8t.int8_lora_auto_reason(model, stage = True)
    nf4 = f8t._loaded_base_kind(model) is not None
    if why is not None:
        return why, nf4, False
    if recorded == 0:
        return "as in the checkpoint this run resumes", nf4, True
    if recorded < 0:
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


def _convert(trainer, stage, inputs, nf4):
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
        f8t._settle_int8_lora_nf4(model, inputs, floor = 0)
    else:
        f8t.enable_fp8_lora(model, f8t.INT8_LORA_RECIPE)
    return sum("_unsloth_fp8_lora" in m.__dict__ for m in model.modules())


def settle(trainer, stage, inputs):
    """Every rank, before its first training step."""
    if trainer.__dict__.get(_SETTLED):
        from .int8_lora_ddp import keep_record
        return keep_record(trainer)
    trainer.__dict__[_SETTLED] = True
    model = stage.model
    if not _pending(model):
        return None
    if any(model.__dict__.get(_LAYERS, ())):
        return _note_layers(trainer, model.__dict__[_LAYERS])  # converted under an earlier trainer
    inputs = _as_batch(inputs)
    import torch.distributed as dist

    from . import float8_training as f8t
    from .int8_lora_ddp import _recorded_layers

    try:
        recorded = _recorded_layers(trainer, stage.stage_index, stage.num_stages)
        why, nf4, told = _refusal(trainer, stage, inputs, recorded)
    except Exception as error:
        why, nf4, told = f"{type(error).__name__}: {error}", False, True
    every = [None] * stage.num_stages
    dist.all_gather_object(every, (why, told), group = stage.group)
    count = 0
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
            count = _convert(trainer, stage, inputs, nf4)
    counts = [None] * stage.num_stages
    dist.all_gather_object(counts, count, group = stage.group)
    if stage.stage_index == 0:
        _report(every, counts)
    model.__dict__[_LAYERS] = counts
    _note_layers(trainer, counts)
    return count


def _note_layers(trainer, counts):
    from .int8_lora_ddp import keep_record

    if any(counts):
        # The last stage runs the trainer's own step too, which would decide once more.
        trainer.__dict__["_unsloth_int8_lora_auto_settled"] = True
    trainer.__dict__["_unsloth_int8_lora_ddp_layers"] = sum(counts)
    trainer.__dict__[_LAYERS] = counts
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
