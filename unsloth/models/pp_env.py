# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Pipeline parallelism from the environment (UNSLOTH_PP_SIZE) for unmodified Trainer scripts."""

from __future__ import annotations

import collections.abc
import functools
import gc
import itertools
import os
import types

import torch
import torch.nn as nn

from ._block_compile import pipeline_row_length, pipeline_step_begins, steps_left
from .pp_pieces import forget_pieces, launch_tokens, plan_pieces, planned_pieces, planned_tokens

__all__ = [
    "pipeline_parallel_env_apply",
    "offload_kept",
    "gather_replica",
    "release_replica",
    "replica_generate",
    "pp_for_inference",
    "pp_for_training",
    "pp_collective",
    "pp_copy_saved_adapter",
    "pp_push_adapter",
    "pp_save_adapter",
    "pp_trainer_refusals",
    "pp_trainer_setup",
]

_MiB = 1 << 20
_GENERATE_DEPTH = [0]
# Trainers whose loss the pipeline computes the way they do (causal LM loss on `labels`).
_ALLOWED_TRAINERS = {
    "Trainer",
    "Seq2SeqTrainer",
    "SFTTrainer",
    "UnslothSFTTrainer",
    "_UnslothSFTTrainer",
}
# Batch keys the pipeline carries; the dropped ones only shaped `labels` in the collator.
_BATCH_KEYS = ("input_ids", "labels", "attention_mask", "position_ids", "packed_seq_lengths")
_DROPPED_KEYS = ("completion_mask", "assistant_masks", "return_loss", "num_items_in_batch")
# These restate packed_seq_lengths / position_ids; each stage derives its own.
_PACKED_KEYS = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k", "seq_idx")
# Which tokens of a packed batch are real: a mask [rows, seq], or a count on a one-row batch.
_ROUTER_KEYS = ("_unsloth_router_mask", "_unsloth_router_real_tokens")
_REAL_TOKENS = "_unsloth_pp_real_tokens"  # pp_native._REAL_TOKENS
_TEXT_ONLY = "_unsloth_pp_text_only"
_MEDIA_COLUMNS = ("image", "images", "video", "videos", "audio", "audios") + (
    "pixel_values",
    "pixel_values_videos",
    "image_grid_thw",
    "input_features",
)
_MEDIA_PART_TYPES = ("image", "image_url", "video", "audio", "input_audio")


def _dist():
    import torch.distributed as dist
    return dist if dist.is_available() and dist.is_initialized() else None


def _rank():
    dist = _dist()
    return dist.get_rank() if dist is not None else 0


def _print_rank0(message):
    if _rank() == 0:
        print(message)


def _gib(n):
    return f"{n / (1 << 30):.2f} GiB" if n >= (1 << 30) // 10 else f"{n / _MiB:.1f} MiB"


def _hint():
    from .tp_env import env_hint
    return env_hint()


def _stage_of(model):
    from .pp_native import PipelineParallel, pipeline_stage_of
    return model if isinstance(model, PipelineParallel) else pipeline_stage_of(model)


def _env_vars(stage):
    layout = getattr(stage, "env_layout", None)
    return layout.env_vars if layout is not None else f"UNSLOTH_PP_SIZE={stage.num_stages}"


def pipeline_parallel_env_apply(model, layout):
    """Split `model` over mesh["pp"] once and attach the DDP-style dp dimension."""
    from .pp_native import PPConfig, apply_pipeline_parallel, pipeline_stage_of

    stage = pipeline_stage_of(model)
    if stage is not None:
        if getattr(stage, "env_layout", None) is None:
            raise RuntimeError(
                "Unsloth: this model was split by apply_pipeline_parallel already; under "
                f"{layout.env_vars} pass the Trainer the model loaded and given LoRA as usual."
            )
        return stage
    keep = os.environ.get("UNSLOTH_PP_KEEP_REPLICA", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    from .pp_load import _preload_info

    if _preload_info(model)[1] is not None:
        keep = False  # loaded per stage (larger than the GPU): there is no whole model to keep
    default = layout.microbatches or 2 * layout.pp
    schedule = layout.schedule
    if getattr(layout, "schedule_auto", False) and schedule == "1f1b" and default < layout.pp:
        schedule = "gpipe"
    text_only = None
    for level in _model_levels(model):
        text_only = level.__dict__.get(_TEXT_ONLY, text_only)
    from .layout_offload import shaped

    try:
        with shaped(
            model
        ):  # layers a stage read into host RAM still weigh what they do in the split
            stage = apply_pipeline_parallel(
                model,
                layout.pp_mesh,
                n_microbatches = default,
                schedule = schedule,
                config = PPConfig(
                    keep_replica = keep,
                    text_only = text_only,
                    stages_per_rank = getattr(layout, "stages_per_rank", None),
                    replicas = layout.tp == 1 and not layout.fsdp2,
                    sync_tied = layout.tp == 1 and not layout.fsdp2,
                ),
            )
    except (ValueError, RuntimeError, NotImplementedError) as exc:
        from .tp_env import _reraise_with_hint
        _reraise_with_hint(exc)
    stage.env_layout = layout
    stage.schedule_auto = bool(getattr(layout, "schedule_auto", False))
    if layout.dp > 1 and not layout.fsdp2:
        from .tp_env import _broadcast_trainable

        dp_mesh = layout.data_mesh
        _broadcast_trainable(model, dp_mesh)  # DDP's start: dp rank 0's adapter on every replica
        stage.ddp_mesh = dp_mesh
        from .ep_native import ep_env_apply, ep_env_size

        if ep_env_size() > 1:
            import torch.distributed as dist

            ep_env_apply(model)
            split = [None] * dist.get_world_size()
            dist.all_gather_object(split, stage.expert_parallel > 1)
            stage.shared_experts = any(split)
    if layout.cp > 1:
        _attach_context_parallel(stage, layout)
    return stage


def _attach_context_parallel(stage, layout):
    import torch.distributed as dist

    from ..context_parallel import (
        ContextParallelManager,
        _check_cp_model,
        resolve_cp_backend,
    )
    from ..nccl_env import apply_ulysses_graph_register_env
    from .tp_env import _broadcast_trainable

    backend = resolve_cp_backend(layout.cp_backend or "auto", layout.cp, stage.model, tp = layout.tp)
    if backend != "ulysses" or layout.fsdp2:
        raise NotImplementedError(
            f"Unsloth: {layout.env_vars}: context parallel inside pipeline stages runs the ulysses backend with "
            f"replicated data parallel ranks (UNSLOTH_FSDP2=0).{_hint()}"
        )
    error = None
    try:
        _check_cp_model(stage.model, layout.cp, backend, tp = layout.tp, stage = True)
    except NotImplementedError as exc:
        error = str(exc)
    # One stage may hold a layer the others do not: every rank stops, or none.
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    for error in filter(None, errors):
        raise NotImplementedError(error)
    apply_ulysses_graph_register_env(ulysses = True)
    manager = ContextParallelManager(layout.cp, backend, layout = layout)
    manager.attach_attention_hooks(stage.model)
    _broadcast_trainable(stage.model, layout.cp_mesh)
    stage.cp, stage.sync_mesh, stage.ctx.shards = manager, layout.dp_mesh, manager.group


@functools.lru_cache(maxsize = None)
def _gpipe_needs_stage_count():
    """torch 2.10's single-stage schedules (GPipe too) refuse fewer micro-batches than stages."""
    import inspect

    from torch.distributed.pipelining import ScheduleGPipe

    for cls in ScheduleGPipe.__mro__:
        init = cls.__dict__.get("__init__")
        if init is None:
            continue
        try:
            if "must be greater than" in inspect.getsource(init):
                return True
        except (OSError, TypeError):
            continue
    return False


def resolve_microbatches(
    stage,
    batch_size,
    train = True,
):
    """(n_microbatches, padded rows) for `batch_size` rows; padded rows add no loss. The default may be below 2 x pp."""
    layout = getattr(stage, "env_layout", None)
    explicit = layout.microbatches if layout is not None else None
    want = int(explicit or stage.n_microbatches)
    m, pad = _plan_microbatches(
        want,
        explicit,
        stage.num_stages,
        stage.schedule,
        batch_size,
        train,
        auto = getattr(stage, "schedule_auto", False),
    )
    if explicit is None and not pad:
        m = planned_pieces(stage, batch_size, m)
    if m == want and not pad:
        return m, 0
    if train and not stage.__dict__.get("_unsloth_mb_note"):
        stage.__dict__["_unsloth_mb_note"] = True
        rows = batch_size + pad
        floor = m if pad else 1
        note = (
            f", padded with {pad} fully masked row(s) (this schedule needs {floor} micro-batches; a "
            f"per_device_train_batch_size of {floor} or more avoids the extra compute)"
            if pad
            else ""
        )
        _print_rank0(
            f"Unsloth: pipeline parallel: {m} micro-batch(es) of {rows // m} row(s) per step (batch of "
            f"{batch_size}{note}; UNSLOTH_PP_MICROBATCHES sets the count)."
        )
    return m, pad


def _plan_microbatches(
    want,
    explicit,
    num_stages,
    schedule,
    batch_size,
    train,
    auto = False,
):
    """Also used by Trainer init checks; `auto`: fewer micro-batches than stages run as GPipe instead of padding."""
    floor = (
        num_stages
        if (schedule == "1f1b" and train and not auto) or _gpipe_needs_stage_count()
        else 1
    )
    if batch_size % want == 0:
        m = want
    elif explicit is not None and train:
        raise ValueError(
            f"Unsloth: UNSLOTH_PP_MICROBATCHES={explicit} must divide the Trainer batch size ({batch_size} rows "
            "per device): set per_device_train_batch_size to a multiple of it, or unset UNSLOTH_PP_MICROBATCHES."
        )
    else:
        m = max(d for d in range(1, min(want, batch_size) + 1) if batch_size % d == 0)
    pad = 0
    if m < floor:
        # Whole filler micro-batches go after the real rows, which keep their micro-batch shape.
        pad = (floor - m) * (batch_size // m)
        m = floor
    return m, pad


def _pad_rows(input_ids, labels, extra, pad):
    """Filler rows ignore every label but keep attention on, so no row is fully masked."""
    if not pad:
        return input_ids, labels, extra
    rows = input_ids.shape[0]

    def take(t):
        return t[:1].expand(pad, *t.shape[1:])

    out = {}
    for key, value in extra.items():
        if isinstance(value, torch.Tensor) and value.dim() and value.shape[0] == rows:
            filler = take(value)
            if key in ("attention_mask", _REAL_TOKENS):
                filler = torch.full_like(filler, int(key == "attention_mask"))
            value = torch.cat([value, filler])
        out[key] = value
    labels = torch.cat([labels, torch.full_like(take(labels), -100)])
    return torch.cat([input_ids, take(input_ids)]), labels, out


# Scale tensors of unsloth_zoo's packed expert stacks: a move of `.data` leaves them behind.
_STACK_COMPANIONS = ("packed_scales", "packed_global", "mxfp4_scales")


def _companions(param):
    found = ((name, param.__dict__.get(name)) for name in _STACK_COMPANIONS)
    return [(name, t) for name, t in found if isinstance(t, torch.Tensor)]


def _move(module, device, skip):
    """Moves in place, except ids in `skip`; a packed expert stack moves with its scales."""
    for sub in module.modules():
        for param in sub._parameters.values():
            if param is None or id(param) in skip:
                continue
            if param.device != device:
                param.data = param.data.to(device)
            state = getattr(param, "quant_state", None)
            if state is not None and hasattr(state, "to"):
                state.to(device)
            for name, t in _companions(param):
                if t.device != device:
                    setattr(param, name, t.to(device))
        for name, buf in list(sub._buffers.items()):
            if buf is not None and id(buf) not in skip and buf.device != device:
                sub._buffers[name] = buf.to(device)


def _put(container, key, module):
    if isinstance(container, nn.ModuleList):
        container[key] = module
    else:
        setattr(container, key, module)


def _live_ids(stage):
    out = {id(p) for p in stage.model.parameters()}
    out.update(id(b) for b in stage.model.buffers())
    return out


def _host_ids(stage):
    return stage.__dict__.get("_unsloth_host_ids", frozenset())


def offload_kept(stage):
    """Moves the kept modules to the CPU; tensors this stage still uses (tied weights) stay."""
    if "_unsloth_host_ids" not in stage.__dict__ and stage.device.type != "cpu":
        # Before the first move: afterwards every kept weight is in host RAM.
        stage.__dict__["_unsloth_host_ids"] = {
            id(t)
            for _, _, module, _ in stage._kept or ()
            for t in list(module.parameters()) + list(module.buffers())
            if t.device.type == "cpu"
        }
    live = _live_ids(stage)
    for _, _, module, _ in stage._kept or ():
        _move(module, torch.device("cpu"), live)


def _tensor_bytes(t):
    return t.numel() * t.element_size() if isinstance(t, torch.Tensor) else 0


def _kept_bytes(stage):
    seen, total = set(_host_ids(stage)), 0
    for _, _, module, _ in stage._kept or ():
        for t in list(module.parameters()) + list(module.buffers()):
            if id(t) in seen:
                continue
            seen.add(id(t))
            total += sum(_tensor_bytes(c) for _, c in _companions(t) if c.device.type == "cpu")
            if t.device.type != "cpu":
                continue
            total += _tensor_bytes(t)
            state = getattr(t, "quant_state", None)
            if state is not None:
                for value in vars(state).values():
                    total += _tensor_bytes(value)
    return total


def _free_bytes(device):
    if device.type != "cuda":
        return None
    free, _ = torch.cuda.mem_get_info(device)
    return free + max(torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device), 0)


def _comm_device(stage):
    from .tp_replica import _comm_device
    return _comm_device(stage.group, stage.device)


def replica_refusal(stage, what):
    """None when the whole model can be put back on each rank for `what`, else why not."""
    if stage is None:
        return f"Unsloth: `{what}` found no pipeline stage on this model."
    hint = _hint()
    if stage._kept is None:
        return (
            f"Unsloth: `{what}` needs the whole model, but this pipeline parallel model dropped the other "
            "stages' layers (apply_pipeline_parallel without PPConfig(keep_replica = True), or "
            "UNSLOTH_PP_KEEP_REPLICA=0). Save the adapter (model.save_pretrained / PipelineParallel.save_adapter) "
            f"and run `{what}` on one GPU.{hint}"
        )
    if stage.tp_mesh is not None or stage.dp_mesh is not None or stage.shared_experts:
        dim = (
            "tensor parallel (UNSLOTH_TP_SIZE)"
            if stage.tp_mesh is not None
            else "expert parallel (UNSLOTH_EP_SIZE)"
            if stage.dp_mesh is None
            else "native FSDP2 data parallel"
        )
        return (
            f"Unsloth: `{what}` is not supported yet on a pipeline parallel x {dim} model (each stage's weights "
            "are sharded over its other ranks). Save the adapter (model.save_pretrained, on every rank) and run "
            f"`{what}` on one GPU, or launch with UNSLOTH_PP_SIZE alone (DDP-style data parallel).{hint}"
        )
    return None


def gather_replica(
    model,
    what = "generate",
    persistent = True,
):
    """Collective: restore the whole model on every rank; all ranks refuse alike if any lacks room."""
    dist = _dist()
    stage = _stage_of(model)
    refusal = replica_refusal(stage, what)
    if refusal is not None:
        raise RuntimeError(refusal)
    if stage.replica is not None:
        if persistent:
            stage.replica["persistent"] = True
        return stage
    device = stage.device
    need = _kept_bytes(stage)
    free = _free_bytes(device)
    margin = max(512 * _MiB, need // 10)
    fits = free is None or need + margin <= free
    if dist is not None:
        comm = _comm_device(stage)
        row = torch.tensor(
            [float(need), float(free if free is not None else -1), 1.0 if fits else 0.0],
            dtype = torch.float64,
            device = comm,
        )
        rows = [torch.empty_like(row) for _ in range(dist.get_world_size())]
        dist.all_gather(rows, row)
        rows = [r.cpu().tolist() for r in rows]
    else:
        rows = [[float(need), float(free if free is not None else -1), 1.0 if fits else 0.0]]
    short = [(rank, r) for rank, r in enumerate(rows) if r[2] < 1]
    if short:
        detail = "; ".join(
            f"rank {rank} needs {_gib(int(r[0]))} (+ {_gib(max(512 * _MiB, int(r[0]) // 10))} margin) and has "
            f"{_gib(int(r[1]))} free"
            for rank, r in short[:4]
        )
        raise RuntimeError(
            f"Unsloth: `{what}` on a pipeline parallel model puts the whole model back on every GPU, which does "
            f"not fit: {detail}. Save the adapter (model.save_pretrained) and run `{what}` on one GPU, or free "
            f"memory first.{_hint()}"
        )
    owned = _trained_names(stage)
    adapters = _adapter_state(stage.model)
    for container, key, module, _ in stage._kept:
        _move(module, device, _host_ids(stage))
        # Detached while the caller set the mode (model.eval() before generate): follow the root's mode.
        module.train(stage.model.training)
        # PEFT adapter switches made while these modules were detached did not reach them.
        _apply_adapter_state(module, adapters)
        _put(container, key, module)
    stage.replica = {"persistent": persistent}
    try:
        _sync_trained(stage, owned)
    except BaseException:
        release_replica(stage)
        raise
    if _rank() == 0 and not stage.__dict__.get("_unsloth_replica_note"):
        stage.__dict__["_unsloth_replica_note"] = True
        print(
            f"Unsloth: pipeline parallel `{what}`: the whole model is back on every rank ({_gib(need)} from the "
            "CPU copies of the other stages); the next training step splits it again."
        )
    return stage


def _adapter_state(model):
    try:
        from peft.tuners.trainable_tokens.layer import TrainableTokensLayer
        from peft.tuners.tuners_utils import BaseTunerLayer
    except ImportError:
        return None
    state = None
    for module in model.modules():
        if isinstance(module, BaseTunerLayer):
            state = bool(module.disable_adapters), module.active_adapter
            # Trained tokens have no active adapter where the model's has none for them: LoRA layers know it.
            if not isinstance(module, TrainableTokensLayer):
                break
    return state


def _apply_adapter_state(root, state):
    # PEFT's private fields: enable_adapters / set_adapter also flip requires_grad on the adapters.
    if state is None:
        return
    from peft.tuners.trainable_tokens.layer import TrainableTokensLayer
    from peft.tuners.tuners_utils import BaseTunerLayer
    from peft.utils.other import AuxiliaryTrainingWrapper

    disabled, active = state
    names = [active] if isinstance(active, str) else list(active)
    for module in root.modules():
        # modules_to_save and trained tokens: without one of these adapters they are the original module.
        if isinstance(module, AuxiliaryTrainingWrapper):
            own = [name for name in names if name in module._adapters]
        elif isinstance(module, TrainableTokensLayer):
            own = [name for name in names if name in module.trainable_tokens_delta]
        elif isinstance(module, BaseTunerLayer):
            own = active
        else:
            continue
        module._disable_adapters = disabled
        module._active_adapter = own


def _note_trained(stage):
    """Remember trained params; a later requires_grad_(False) must not drop them from the sync."""
    seen = stage.__dict__.setdefault("_unsloth_trained_names", set())
    seen.update(name for name, p in stage.model.named_parameters() if p.requires_grad)


def _trained_names(stage):
    seen = stage.__dict__.get("_unsloth_trained_names", ())
    return [name for name, p in stage.model.named_parameters() if p.requires_grad or name in seen]


def _sync_trained(stage, owned):
    """Collective: broadcast every trained parameter from the stage that trained it."""
    dist = _dist()
    if dist is None or stage.num_stages == 1:
        return
    from .tp_native import _collective

    names = [None] * stage.num_stages
    dist.all_gather_object(names, owned, group = stage.group)
    owner = {}
    for index, part in enumerate(names):
        for name in part:
            owner.setdefault(name, index)
    with torch.no_grad():
        for name, param in stage.model.named_parameters():
            src = owner.get(name)
            if src is None:
                continue
            data = param.data
            work = data if data.is_contiguous() else data.contiguous()
            root = stage._global_ranks[src]
            _collective(work, stage.group, lambda t: dist.broadcast(t, src = root, group = stage.group))
            if work is not data:
                data.copy_(work)


def release_replica(model):
    """Back to this rank's stage (local, no collective)."""
    stage = _stage_of(model)
    if stage is None or stage.replica is None:
        return False
    stage.replica = None
    for container, key, _, stub in stage._kept:
        _put(container, key, stub)
    offload_kept(stage)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return True


def _sync_generation_rng(stage):
    """Global rank 0's RNG states everywhere: every rank samples the same tokens."""
    dist = _dist()
    if dist is None:
        return
    comm = _comm_device(stage)
    cpu = torch.get_rng_state().to(comm)
    dist.broadcast(cpu, src = 0)
    torch.set_rng_state(cpu.cpu())
    device = stage.device
    if device.type == "cuda":
        state = torch.cuda.get_rng_state(device).to(comm)
        dist.broadcast(state, src = 0)
        torch.cuda.set_rng_state(state.cpu(), device)


def replica_generate(level, prior):
    """Every rank restores the whole model, which stays until the next training step, then generates locally."""

    def generate(*args, **kwargs):
        if _GENERATE_DEPTH[0] == 0:
            stage = gather_replica(level, "generate")
            _sync_generation_rng(stage)
        if prior is not None:
            fn = prior
        elif hasattr(type(level), "generate"):
            fn = types.MethodType(type(level).generate, level)
        else:  # a forwarding wrapper (PEFT LoraModel): what its __getattr__ resolves, the level below
            fn = type(level).__getattr__(level, "generate")
        _GENERATE_DEPTH[0] += 1
        try:
            return fn(*args, **kwargs)
        finally:
            _GENERATE_DEPTH[0] -= 1

    generate._unsloth_pp_generate = True
    return generate


def pp_for_inference(model):
    gather_replica(model, "for_inference")


def pp_for_training(model):
    release_replica(model)


def pp_collective(model, what, call):
    """Every rank must call this: rank 0 runs `call`, the others wait on the store for its result."""
    from . import tp_replica

    if tp_replica._ACTIVE or _dist() is None:
        return call()
    stage = _stage_of(model)
    gathered = stage is not None and stage.replica is None
    gather_replica(model, what, persistent = False)
    key = tp_replica._key("pp_save")
    try:
        return tp_replica._on_rank0(key, what, call, model)
    finally:
        if gathered and stage.replica is not None and not stage.replica["persistent"]:
            release_replica(stage)


def pp_save_adapter(
    model,
    args,
    kwargs,
    cast_lora = False,
):
    """Collective: rank 0 writes the 1-GPU adapter; `cast_lora` casts LoRA to the input embedding dtype."""
    import inspect

    from peft import PeftModel

    stage = _stage_of(model)
    try:
        bound = inspect.signature(PeftModel.save_pretrained).bind(model, *args, **kwargs)
    except TypeError:
        bound = None
    if bound is None:
        raise TypeError(
            f"Unsloth: save_pretrained{args} could not be read as PeftModel.save_pretrained."
        )
    values = dict(bound.arguments)
    values.pop("self", None)
    extra = values.pop("kwargs", {}) or {}
    directory = values.pop("save_directory")
    for key in (
        "push_to_hub",
        "token",
        "state_dict",
        "save_function",
        "max_shard_size",
        "tokenizer",
    ):
        extra.pop(key, None)
    if values.get("safe_serialization", True) is None:
        values["safe_serialization"] = True
    values.pop("is_main_process", None)
    if cast_lora:
        extra["_unsloth_cast_lora"] = True
    stage.save_adapter(directory, **values, **extra)
    return None


def pp_push_adapter(model, push, options):
    """Collective: every rank calls it; agreeing the folder keeps a rank without room from hanging the gather."""
    import tempfile

    from . import tp_replica
    from .tp_native import _agree_write

    stage = _stage_of(model)
    with _agree_write(tempfile.TemporaryDirectory) as directory:
        pp_save_adapter(model, (directory,), options)
        stage._saved_adapter = directory
        try:
            key = tp_replica._key("pp_save")
            return tp_replica._on_rank0(key, "push_to_hub", push, model)
        finally:
            stage._saved_adapter = None


def pp_copy_saved_adapter(model, directory):
    saved = getattr(_stage_of(model), "_saved_adapter", None)
    if saved is None:
        return False
    import shutil

    shutil.copytree(saved, directory, dirs_exist_ok = True)
    return True


def pp_saves_whole(model):
    stage = _stage_of(model)
    return stage is not None and stage.dp_mesh is None and stage.full_finetuning


def _model_levels(model):
    from .pp_native import _model_chain
    try:
        return _model_chain(model)
    except Exception:
        return [model]


def _media_in_rows(dataset, rows = 16):
    try:
        n = min(len(dataset), rows)
    except TypeError:
        return None
    for i in range(n):
        try:
            row = dataset[i]
        except Exception:
            return None
        if not isinstance(row, collections.abc.Mapping):
            return None
        for key in ("messages", "conversations", "prompt", "completion"):
            turns = row.get(key)
            if not isinstance(turns, (list, tuple)):
                continue
            for turn in turns:
                content = turn.get("content") if isinstance(turn, collections.abc.Mapping) else None
                for part in content if isinstance(content, (list, tuple)) else ():
                    kind = part.get("type") if isinstance(part, collections.abc.Mapping) else None
                    if kind in _MEDIA_PART_TYPES:
                        return f"row {i} {key} holds a {kind!r} part"
    return None


def media_evidence(
    train_dataset = None,
    eval_dataset = None,
    data_collator = None,
):
    if data_collator is not None:
        name = type(data_collator).__name__
        if any(word in name for word in ("Vision", "Audio", "MultiModal", "Multimodal")):
            return f"data_collator {name}"
    for what, dataset in (("train_dataset", train_dataset), ("eval_dataset", eval_dataset)):
        datasets = dataset.items() if isinstance(dataset, dict) else [(None, dataset)]
        for split, ds in datasets:
            if ds is None:
                continue
            label = what if split is None else f"{what}[{split!r}]"
            columns = getattr(ds, "column_names", None)
            if isinstance(columns, (list, tuple)):
                media = [c for c in columns if c in _MEDIA_COLUMNS]
                if media:
                    return f"{label} column {media[0]!r}"
            found = _media_in_rows(ds)
            if found is not None:
                return f"{label} {found}"
    return None


def _resolve_text_only(layout, model, train_dataset, eval_dataset, data_collator):
    """UNSLOTH_PP_TEXT_ONLY=1 / 0 decides; unset, the dataset and collator do."""
    if not isinstance(model, nn.Module):
        return
    from .pp_native import _media_keys, _unwrap

    inner = _unwrap(model)
    media = _media_keys(inner)
    if not media:
        return
    flag = os.environ.get("UNSLOTH_PP_TEXT_ONLY", "").strip().lower()
    evidence = media_evidence(train_dataset, eval_dataset, data_collator)
    if flag in ("0", "false", "no", "off") or (
        evidence is not None and flag not in ("1", "true", "yes", "on")
    ):
        why = (
            f"the run feeds media ({evidence})"
            if evidence is not None
            else "UNSLOTH_PP_TEXT_ONLY=0"
        )
        raise NotImplementedError(
            f"Unsloth: {layout.env_vars} (pipeline parallel) trains {type(inner).__name__} on text only (its "
            f"{', '.join(media)} towers stay out of the pipeline), but {why}. Use native FSDP2 (UNSLOTH_FSDP2=1) "
            f"for multimodal training.{_hint()}"
        )
    for level in _model_levels(model):
        level.__dict__[_TEXT_ONLY] = True


def _trainer_classes(cls):
    return [c for c in cls.__mro__ if c is not object]


def _is_shipped_unsloth_trainer(cls):
    """unsloth's UnslothTrainer only adds optimizer groups and keeps the SFT loss."""
    return cls.__name__ == "UnslothTrainer" and cls.__module__ in (
        "unsloth.trainer",
        "unsloth._cpu_init",
    )


def _refuse_unmatched_lr_groups(args, model, layout):
    """Checked on the whole model before the split: a single stage may lack LoRA B or an embedding."""
    ratio = getattr(args, "loraplus_lr_ratio", None)
    embedding_lr = getattr(args, "embedding_learning_rate", None)
    if (ratio is None and embedding_lr is None) or not isinstance(model, nn.Module):
        return
    from .._optimizer_groups import _lr_group_presence

    has_lora_b, has_embedding = _lr_group_presence(model)
    if ratio is not None and not has_lora_b:
        raise ValueError(
            f"Unsloth: {layout.env_vars} (pipeline parallel): loraplus_lr_ratio was set but no trainable LoRA B "
            "parameter was found on any pipeline stage, so LoRA+ would do nothing. Add LoRA adapters with "
            "get_peft_model, or drop loraplus_lr_ratio."
        )
    if embedding_lr is not None and not has_embedding:
        raise ValueError(
            f"Unsloth: {layout.env_vars} (pipeline parallel): embedding_learning_rate was set but no trainable "
            "embedding parameter was found on any pipeline stage, so it would apply to nothing. Add "
            'modules_to_save = ["embed_tokens", "lm_head"] (or trainable_token_indices) in get_peft_model, or '
            "drop embedding_learning_rate."
        )


def driver_reason(
    trainer_cls,
    args,
    compute_loss_func = None,
):
    """Why this trainer's own step must run on the last stage's rank; None: the pipeline schedule runs it."""
    builtin = ("transformers.", "trl.", "unsloth", "Unsloth")
    classes = _trainer_classes(trainer_cls)
    kind = next(
        (
            c
            for c in classes
            if (c.__module__.startswith(builtin) or c.__name__.startswith("Unsloth"))
            # UnslothTrainer only adds optimizer groups: judge the SFTTrainer below it.
            and not _is_shipped_unsloth_trainer(c)
        ),
        None,
    )
    if kind is not None and kind.__name__ not in _ALLOWED_TRAINERS:
        return f"{kind.__name__} computes its own loss"
    for cls in classes:
        if cls.__name__ in _ALLOWED_TRAINERS:
            break
        for method in ("compute_loss", "training_step"):
            if method in cls.__dict__:
                return f"{cls.__name__} overrides {method}"
    if compute_loss_func is not None:
        return "Trainer(compute_loss_func = ...) computes the loss"
    if getattr(args, "label_smoothing_factor", 0) or 0:
        return "label_smoothing_factor changes the loss"
    loss_type = getattr(args, "loss_type", None)
    loss_type = getattr(loss_type, "value", loss_type)
    if (
        isinstance(loss_type, str)
        and loss_type.lower() != "nll"
        and any("SFT" in cls.__name__ for cls in type(args).__mro__)
    ):
        # MRO: UnslothTrainingArguments lacks "SFT".
        return f'SFTConfig(loss_type = "{loss_type}") changes the loss'
    return None


def _driver_blocker(layout, model):
    """What a trainer step on the last stage (models/pp_driver.py) does not run with, or None."""
    from .pp_schedules import schedule_spec

    if getattr(layout, "fsdp2", False) and getattr(layout, "dp", 1) > 1:
        return "native FSDP2 over the replicas (DDP replicas run)"
    try:
        spec = schedule_spec(layout.schedule)
    except Exception:
        return None  # the split names an unknown schedule
    if spec.multi:
        return f"the {spec.name} schedule (use gpipe or 1f1b)"
    if isinstance(model, nn.Module):
        from .pp_native import _find_parts
        try:
            parts = _find_parts(model)
        except Exception:
            return None  # the split says what it cannot find
        if parts.adapter is not None:
            return f"{type(parts.inner).__name__} (its stages run through a forward of their own)"
    return None


def pp_trainer_refusals(
    trainer_cls,
    args,
    layout,
    compute_loss_func = None,
    model = None,
    train_dataset = None,
    eval_dataset = None,
    data_collator = None,
):
    """Must run before Trainer.__init__ splits the model."""
    hint = _hint()
    needs = driver_reason(trainer_cls, args, compute_loss_func)
    blocked = needs and _driver_blocker(layout, model)
    if blocked:
        raise NotImplementedError(
            f"Unsloth: {layout.env_vars} (pipeline parallel): {needs}, so the last stage runs the trainer's own "
            f"step and the other stages serve it, which does not support {blocked} yet.{hint}"
        )
    from ._qat_distill import qat_distill_config

    qad = qat_distill_config(model) or getattr(
        getattr(model, "module", None), "_unsloth_qat_distill", None
    )
    if qad is not None and qad.get("coef", 0) > 0:
        raise NotImplementedError(
            f"Unsloth: {layout.env_vars} (pipeline parallel): qat_distill (coef = {qad['coef']:g}) would be "
            "skipped, the pipeline schedule computes the plain causal LM loss on `labels` without "
            "Trainer.compute_loss. Train with qat_scheme alone (qat_distill = 0) or without pipeline "
            f"parallel.{hint}"
        )
    _resolve_text_only(layout, model, train_dataset, eval_dataset, data_collator)
    problems = []
    if args is None:
        return
    if getattr(args, "q_galore_config", None) is not None and any(
        _is_shipped_unsloth_trainer(c) for c in _trainer_classes(trainer_cls)
    ):
        problems.append(
            "UnslothTrainer with q_galore_config (Q-GaLore is not verified on pipeline stages)"
        )
    if getattr(args, "deepspeed", None):
        problems.append("DeepSpeed")
    if getattr(args, "fsdp", None) or getattr(args, "parallelism_config", None) is not None:
        problems.append(
            "accelerate FSDP / ParallelismConfig (UNSLOTH_FSDP2=1 shards the dp dimension)"
        )
    if getattr(args, "load_best_model_at_end", False) and getattr(args, "save_only_model", False):
        problems.append(
            "load_best_model_at_end with save_only_model = True (no per-rank checkpoints)"
        )
    if getattr(args, "push_to_hub", False):
        problems.append("push_to_hub")
    config = getattr(args, "accelerator_config", None)
    if getattr(config, "dispatch_batches", None):
        problems.append("accelerator_config.dispatch_batches")
    if problems:
        raise NotImplementedError(
            f"Unsloth: the Trainer under {layout.env_vars} (pipeline parallel) does not support "
            + "; ".join(problems)
            + "."
            + hint
        )
    if needs is None:
        _refuse_split_router_aux_at_init(
            trainer_cls, args, layout, model, train_dataset, eval_dataset
        )
    _refuse_uncarried_router_aux_at_init(trainer_cls, args, model)
    _refuse_reentrant_router_aux_at_init(trainer_cls, args, model)
    _refuse_unmatched_lr_groups(args, model, layout)


def _refuse_uncarried_router_aux_at_init(trainer_cls, args, model):
    """TRL >= 1.x sets the router aux loss later in __init__, so the stage forward re-checks."""
    if not isinstance(model, nn.Module):
        return
    from ..parallel_capabilities import RL_TRAINERS, _trainer_kind
    from .pp_native import (
        _router_aux_coef_of,
        _text_config,
        _uncarried_moe_owner,
        _uncarried_router_aux_message,
    )

    try:
        inner = _uncarried_moe_owner(model)
    except Exception:
        return  # the split reports what it cannot find
    if inner is None:
        return
    text = _text_config(model)
    on = bool(getattr(text, "output_router_logits", False))
    trl = (
        args is not None
        and _trainer_kind(trainer_cls) in ("sft", *RL_TRAINERS)
        and hasattr(args, "router_aux_loss_coef")
        and hasattr(text, "router_aux_loss_coef")
    )
    if trl:
        coef = args.router_aux_loss_coef
        coef = (getattr(text, "router_aux_loss_coef", 0) or 0) if coef is None else coef
        on = hasattr(text, "output_router_logits") and bool(coef)
    if not on or _router_aux_coef_of(inner, text) == 0:
        return
    raise NotImplementedError(
        _uncarried_router_aux_message(
            inner,
            "this Trainer turns it on"
            + (
                f" (router_aux_loss_coef = {args.router_aux_loss_coef!r} in {type(args).__name__})"
                if trl
                else " (config.output_router_logits = True)"
            ),
        )
        + _hint()
    )


def _router_aux_coef_at_init(trainer_cls, args, model):
    """TRL rewrites the router aux config in its __init__, after this check, from args.router_aux_loss_coef."""
    from ..parallel_capabilities import RL_TRAINERS, _trainer_kind
    from .pp_native import _PP_MOE_AUX_FAMILIES

    if not isinstance(model, nn.Module):
        return 0
    owner = next((m for m in model.modules() if type(m).__name__ in _PP_MOE_AUX_FAMILIES), None)
    config = getattr(owner, "config", None)
    if config is None:
        return 0  # the split refuses other MoE models
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    coef = getattr(owner, "router_aux_loss_coef", getattr(text, "router_aux_loss_coef", 0)) or 0
    on = bool(getattr(text, "output_router_logits", False))
    if (
        _trainer_kind(trainer_cls) in ("sft", *RL_TRAINERS)
        and args is not None
        and hasattr(args, "router_aux_loss_coef")
        and hasattr(text, "router_aux_loss_coef")
    ):
        trl = args.router_aux_loss_coef
        coef = (getattr(text, "router_aux_loss_coef", 0) or 0) if trl is None else trl
        on = hasattr(text, "output_router_logits") and bool(coef)
    return coef if on else 0


def _largest_batch(dataset, batch_size, dp, packing):
    """`batch_size` when every rank surely gets a full batch from `dataset`, else None (the step decides)."""
    batch_size = int(batch_size or 0)
    if dataset is None or batch_size < 1 or packing:
        return None
    if isinstance(dataset, dict):
        sizes = [_largest_batch(d, batch_size, dp, packing) for d in dataset.values()]
        return max((size for size in sizes if size), default = None)
    try:
        rows = len(dataset)
    except TypeError:
        return None
    return batch_size if rows >= batch_size * max(int(dp or 1), 1) else None


def _refuse_split_router_aux_at_init(
    trainer_cls,
    args,
    layout,
    model,
    train_dataset = None,
    eval_dataset = None,
):
    """Refuses a split router aux loss before the stage split; the per-step check covers what only the step knows."""
    if args is None or not _router_aux_coef_at_init(trainer_cls, args, model):
        return
    try:
        from .pp_schedules import schedule_spec
        schedule = schedule_spec(layout.schedule).name
    except Exception:
        schedule = layout.schedule
    want = int(layout.microbatches or 2 * layout.pp)
    dp = getattr(layout, "dp", 1)
    packing = bool(getattr(args, "packing", False))
    eval_packing = getattr(args, "eval_packing", None)
    batches = [
        (
            _largest_batch(
                train_dataset, getattr(args, "per_device_train_batch_size", 0), dp, packing
            ),
            True,
        )
    ]
    strategy = getattr(args, "eval_strategy", getattr(args, "evaluation_strategy", "no"))
    if str(getattr(strategy, "value", strategy) or "no").lower() != "no":
        packed = packing if eval_packing is None else bool(eval_packing)
        batches.append(
            (
                _largest_batch(
                    eval_dataset, getattr(args, "per_device_eval_batch_size", 0), dp, packed
                ),
                False,
            )
        )
    for batch_size, train in batches:
        if not batch_size:
            continue
        try:
            m, pad = _plan_microbatches(
                want,
                layout.microbatches,
                layout.pp,
                schedule,
                batch_size,
                train,
                auto = getattr(layout, "schedule_auto", False),
            )
        except ValueError:
            continue  # the step raises its own error
        if pad and layout.microbatches:
            continue  # the split refuses this UNSLOTH_PP_MICROBATCHES itself
        # GPipe forms the aux loss over the whole batch, and the default schedule falls back to it.
        whole = schedule == "gpipe" or (
            getattr(layout, "schedule_auto", False) and schedule == "1f1b"
        )
        if m > 1 and train and not whole:
            raise NotImplementedError(_split_router_aux_message(layout.env_vars, m))


def _refuse_reentrant_router_aux_at_init(trainer_cls, args, model):
    """The Trainer turns checkpointing on in train(), after the split's own check."""
    options = getattr(args, "gradient_checkpointing_kwargs", None) or {}
    if (
        not getattr(args, "gradient_checkpointing", False)
        or options.get("use_reentrant") is not True
        or getattr(args, "_unsloth_pinned_reentrant", False)  # undone after init (models/rl.py)
        or not _router_aux_coef_at_init(trainer_cls, args, model)
    ):
        return
    from .pp_native import _REENTRANT_ROUTER_AUX

    raise ValueError(_REENTRANT_ROUTER_AUX)


def _dp_info(stage):
    mesh = getattr(stage, "dp_mesh", None)
    mesh = mesh if mesh is not None else getattr(stage, "ddp_mesh", None)
    return (mesh.size(), mesh.get_local_rank(), mesh) if mesh is not None else (1, 0, None)


def _batch(stage, inputs):
    if not isinstance(inputs, collections.abc.Mapping):  # dict, BatchEncoding
        raise RuntimeError(
            f"Unsloth: {_env_vars(stage)} (pipeline parallel) needs dict batches from the Trainer's collator, "
            f"got {type(inputs).__name__}.{_hint()}"
        )
    known = _BATCH_KEYS + _DROPPED_KEYS + _ROUTER_KEYS
    if inputs.get("packed_seq_lengths") is not None or inputs.get("position_ids") is not None:
        known += _PACKED_KEYS
    other = sorted(k for k in inputs if k not in known)
    from .pp_native import _MEDIA_INPUT_KEYS

    media = [k for k in other if k in _MEDIA_INPUT_KEYS and inputs[k] is not None]
    if media:
        raise NotImplementedError(
            f"Unsloth: {_env_vars(stage)} (pipeline parallel) trains multimodal checkpoints on text only, but this "
            f"Trainer batch carries {media}: it is not dropped, training stops. Use native FSDP2 "
            f"(UNSLOTH_FSDP2=1) for multimodal training.{_hint()}"
        )
    if other:
        raise NotImplementedError(
            f"Unsloth: {_env_vars(stage)} (pipeline parallel): the Trainer batch has {other}, which the pipeline "
            f"does not carry between stages yet. Use text rows.{_hint()}"
        )
    input_ids, labels = inputs.get("input_ids"), inputs.get("labels")
    if input_ids is None or labels is None:
        raise NotImplementedError(
            f"Unsloth: {_env_vars(stage)} (pipeline parallel) needs input_ids and labels in every batch (the last "
            f"stage computes the causal LM loss).{_hint()}"
        )
    extra = {
        k: inputs[k]
        for k in ("attention_mask", "position_ids", "packed_seq_lengths")
        if inputs.get(k) is not None
    }
    positions = extra.get("position_ids")
    if torch.is_tensor(positions) and positions.dim() == 2 and len(positions) == 1 < len(input_ids):
        # One row of positions for the whole batch: every row has these documents.
        extra["position_ids"] = positions.expand(len(input_ids), -1)
    mask, count = (inputs.get(k) for k in _ROUTER_KEYS)
    if mask is None and count is not None:
        mask = (torch.arange(input_ids.shape[1]) < int(count))[None]
    if mask is not None and mask.shape[-1] == input_ids.shape[1]:
        extra[_REAL_TOKENS] = mask.to(device = input_ids.device, dtype = torch.int64).expand_as(
            input_ids
        )
    return input_ids, labels, extra


def _document_starts(positions):
    """Per row, [(start, length)] when `positions` count 0, 1, 2, ... inside every document, else None."""
    if not torch.is_tensor(positions) or positions.dim() != 2 or not positions.shape[1]:
        return None
    first = positions == 0
    steps = positions[:, 1:] - positions[:, :-1]
    if not bool(first[:, 0].all()) or not bool(((steps == 1) | first[:, 1:]).all()):
        return None
    seq, out = positions.shape[1], []
    for row in first.cpu():
        starts = row.nonzero().flatten().tolist() + [seq]
        out.append([(a, b - a) for a, b in zip(starts, starts[1:])])
    return out


def _packed_documents(input_ids, extra):
    """Documents [(start, length)] per row, or None for ordinary rows; left padding does not count as a document."""
    rows, seq = input_ids.shape
    lengths = extra.get("packed_seq_lengths")
    if lengths is not None and rows == 1:
        out, start = [], 0
        for length in torch.as_tensor(lengths).reshape(-1).tolist():
            if length > 0:
                out.append((start, int(length)))
                start += int(length)
        if start > seq:
            raise ValueError(
                f"Unsloth: packed_seq_lengths sum to {start} but the packed row has {seq} tokens."
            )
        return [out]
    mask = extra.get("attention_mask")
    found = None
    if mask is None or (torch.is_tensor(mask) and mask.dim() == 2 and bool((mask != 0).all())):
        found = _document_starts(extra.get("position_ids"))
        if found is not None and lengths is None and all(len(row) == 1 for row in found):
            found = None
    if found is None and lengths is not None:
        raise ValueError(
            f"Unsloth: pipeline parallel got packed_seq_lengths for a batch of {rows} rows without position_ids "
            "that restart at every document: it cannot tell the documents apart."
        )
    return found


def _document_rows(
    input_ids,
    labels,
    documents,
    keep_unlabelled = False,
    real = None,
):
    """A document's first token is never a target: the token before it is another document's."""
    if real is not None:
        used = real.sum(dim = 1).tolist()  # padding is a tail
        documents = [
            [(a, min(n, end - a)) for a, n in row if a < end] for row, end in zip(documents, used)
        ]
    rows, spare = [], []
    for i, row in enumerate(documents):
        for start, length in row:
            part = slice(start, start + length)
            doc_labels = labels[i : i + 1, part].clone()
            doc_labels[:, 0] = -100
            ids = input_ids[i : i + 1, part]
            entry = (length, ids, doc_labels, {"attention_mask": torch.ones_like(ids)})
            (rows if keep_unlabelled else spare).append(entry)
    if not keep_unlabelled:
        used = torch.stack([(entry[2] != -100).any() for entry in spare]).tolist() if spare else []
        rows = [entry for entry, keep in zip(spare, used) if keep] or spare[:1]
    return rows


def _refuse_split_router_aux(stage, n_microbatches):
    """The router loss is a product of batch means, so a split batch needs every forward before any backward."""
    moe = getattr(getattr(stage, "ctx", None), "moe", None)
    if n_microbatches <= 1 or moe is None:
        return
    from .pp_native import _router_aux_coef, _router_aux_requested

    if not _router_aux_requested(stage.ctx, moe.config) or not _router_aux_coef(moe):
        return
    if _whole_batch_aux_schedule(stage, n_microbatches):
        return
    raise NotImplementedError(_split_router_aux_message(_env_vars(stage), n_microbatches))


def _whole_batch_aux_schedule(stage, n_microbatches):
    """True when the schedule runs every forward before any backward."""
    if getattr(getattr(stage, "spec", None), "multi", False):
        return False
    step_schedule = getattr(stage, "step_schedule", None)
    if callable(step_schedule) and getattr(stage.ctx, "aux_batch_rows", None) is not None:
        return step_schedule(n_microbatches) == "gpipe"
    schedule = getattr(stage, "schedule", None)
    return schedule == "gpipe" or (getattr(stage, "schedule_auto", False) and schedule == "1f1b")


def _split_router_aux_message(env_vars, n_microbatches):
    return (
        f"Unsloth: {env_vars} (pipeline parallel) splits each Trainer batch into {n_microbatches} "
        "micro-batches. The router load-balancing loss is formed over the whole batch, as the Trainer does on one "
        "GPU (not as a sum of per micro-batch losses), which needs every micro-batch forward before the first "
        "backward: only the GPipe schedule does that, and this run asked for another one. Leave "
        "UNSLOTH_PP_SCHEDULE unset or set it to gpipe, set UNSLOTH_PP_MICROBATCHES=1, or turn the auxiliary loss "
        "off (router_aux_loss_coef = 0.0 in SFTConfig, or model.config.output_router_logits = False with a plain "
        "Trainer)."
        f"{_hint()}"
    )


def _first_stage_batch(stage, input_ids, labels, extra, count):
    """Stages must share one batch: a stochastic collator draws from each rank's own RNG."""
    import torch.distributed as dist

    if getattr(stage, "num_stages", 1) <= 1 or not dist.is_available() or not dist.is_initialized():
        return input_ids, labels, extra, count
    tp_mesh = getattr(stage, "tp_mesh", None)
    cp = getattr(stage, "cp", None)
    for mesh in (tp_mesh, None if cp is None else cp.mesh):
        if mesh is None or mesh.size() <= 1:
            continue
        group = mesh.get_group()
        src = dist.get_process_group_ranks(group)[0]
        input_ids, labels, extra, count = _broadcast_batch(
            stage, src, group, input_ids, labels, extra, count
        )
    return _broadcast_batch(
        stage, stage._global_ranks[0], stage.group, input_ids, labels, extra, count
    )


def _broadcast_batch(stage, src, group, input_ids, labels, extra, count):
    import torch.distributed as dist

    payload = [None]
    if dist.get_rank() == src:
        tensors = {"input_ids": input_ids, "labels": labels, **extra}
        payload = [({k: v.detach().cpu() for k, v in tensors.items()}, count)]
    dist.broadcast_object_list(payload, src = src, group = group, device = _comm_device(stage))
    tensors, count = payload[0]
    device = input_ids.device
    tensors = {k: v.to(device) for k, v in tensors.items()}
    input_ids, labels = tensors.pop("input_ids"), tensors.pop("labels")
    return input_ids, labels, tensors, count


def _global_items(trainer, stage, num_items_in_batch):
    """Token count of the whole accumulation window over every dp replica."""
    if num_items_in_batch is None:
        return None
    if torch.is_tensor(num_items_in_batch):
        value = int(num_items_in_batch.detach().reshape(-1)[0])
    else:
        value = int(num_items_in_batch)
    if (
        getattr(trainer.args, "average_tokens_across_devices", False)
        and trainer.args.world_size > 1
    ):
        return value  # already summed over the dp replicas
    dp, _, mesh = _dp_info(stage)
    if dp == 1:
        return value
    import torch.distributed as dist

    count = torch.tensor([value], dtype = torch.int64, device = _comm_device(stage))
    dist.all_reduce(count, group = mesh.get_group())
    return int(count[0])


def _cpu_chunked_ce_model(trainer, model):
    """The pipeline schedule never calls compute_loss, which would arm the chunked CE."""
    if not getattr(getattr(type(trainer), "compute_loss", None), "_unsloth_cpu", False):
        return None
    loss_type = getattr(trainer.args, "loss_type", None)
    if str(getattr(loss_type, "value", loss_type) or "nll") != "nll":
        return None
    accelerator = getattr(trainer, "accelerator", None)
    unwrapped = accelerator.unwrap_model(model) if accelerator is not None else model
    base = getattr(unwrapped, "base_model", None)
    for candidate in (unwrapped, base, getattr(base, "model", None)):
        # vars(): PEFT forwards attribute reads to the inner model.
        if candidate is not None and vars(candidate).get("_unsloth_cpu_chunked_ce", False):
            return candidate
    return None


def _compute_loss_adds_router_aux(compute_loss):
    """TRL >= 1.15 compute_loss adds the router aux loss itself; 1.14 has the attribute but does not."""
    for _ in range(8):
        names = getattr(getattr(compute_loss, "__code__", None), "co_names", ())
        if "router_aux_loss_coef" in names and "current_gradient_accumulation_steps" in names:
            return True
        compute_loss = getattr(compute_loss, "__wrapped__", None)
        if compute_loss is None:
            return False
    return False


def _trainer_router_aux(
    trainer,
    stage,
    num_items_in_batch,
    chunked,
    train = True,
):
    """(coef, divisor) when TRL's compute_loss adds the router aux loss in one process, else None."""
    if getattr(getattr(stage, "ctx", None), "moe", None) is None or (train and chunked is not None):
        return None
    compute_loss = getattr(type(trainer), "compute_loss", None)
    if not getattr(compute_loss, "_unsloth_cpu", False):
        return None
    if not _compute_loss_adds_router_aux(compute_loss):
        return None
    if not getattr(trainer, "aux_loss_enabled", False):
        return None
    coef = getattr(trainer, "router_aux_loss_coef", None)
    if coef is None:
        return None
    steps = 1
    if train and num_items_in_batch is not None:
        steps = int(
            getattr(trainer, "current_gradient_accumulation_steps", 0)
            or trainer.args.gradient_accumulation_steps
        )
    return float(coef), float(max(steps, 1))


def _set_trainer_aux(stage, value):
    ctx = getattr(stage, "ctx", None)
    if ctx is not None:
        ctx.trainer_aux = value


def _router_aux_request(trainer):
    """TRL >= 1.18 passes output_router_logits per forward, not via the config."""
    return True if getattr(trainer, "aux_loss_enabled", False) else None


def _set_router_aux_request(stage, value):
    ctx = getattr(stage, "ctx", None)
    if ctx is not None:
        ctx.output_router_logits = value


def _apply_trainer_aux_coef(trainer, stage):
    """TRL >= 1.18 does not write the coef into the model; Qwen3's CausalLM has its own copy. Undo after the step."""
    moe = getattr(getattr(stage, "ctx", None), "moe", None)
    coef = getattr(trainer, "router_aux_loss_coef", None)
    if coef is None or moe is None:
        return None
    places = (getattr(moe, "config", None), getattr(moe, "owner", None))
    old = [
        (place, place.router_aux_loss_coef)
        for place in places
        if hasattr(place, "router_aux_loss_coef") and place.router_aux_loss_coef != coef
    ]
    for place, _ in old:
        place.router_aux_loss_coef = coef
    return old


def _restore_trainer_aux_coef(applied):
    for place, old in applied or ():
        place.router_aux_loss_coef = old


_FOLD = "_unsloth_pp_fold"


def _fold_requested():
    return os.environ.get("UNSLOTH_PP_FOLD_GA", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _router_aux_on(trainer, stage):
    moe = getattr(getattr(stage, "ctx", None), "moe", None)
    if moe is None:
        return False
    from .pp_native import _router_aux_coef

    on = _router_aux_request(trainer)
    if on is None:
        on = getattr(stage.ctx, "output_router_logits", None)
    if on is None:
        on = getattr(getattr(moe, "config", None), "output_router_logits", False)
    if not on:
        return False
    try:
        return bool(_router_aux_coef(moe))
    except AttributeError:
        return True  # unknown coefficient: keep one schedule step per batch


# These RoPE frequencies follow the batch's max(position_ids) + 1, so regrouping rows would change them.
_LENGTH_DEPENDENT_ROPE = ("dynamic", "longrope")


def _rope_types(config, depth = 0):
    """transformers 5 may hold one rope dict per layer type."""
    if config is None or depth > 3:
        return set()
    get = config.get if isinstance(config, dict) else lambda key: getattr(config, key, None)
    found = set()
    for name in ("rope_scaling", "rope_parameters"):
        value = get(name)
        if not isinstance(value, dict):
            continue
        for entry in (value, *value.values()):
            kind = entry.get("rope_type", entry.get("type")) if isinstance(entry, dict) else None
            if isinstance(kind, str):
                found.add(kind.lower())
    for sub in ("text_config", "language_config", "llm_config"):
        found |= _rope_types(get(sub), depth + 1)
    return found


def _length_dependent_rope(stage):
    """Read from the config, which every stage holds alike, so all pp ranks decide the same."""
    cached = stage.__dict__.get("_unsloth_length_rope")
    if cached is None:
        kinds = _rope_types(getattr(getattr(stage, "model", None), "config", None))
        cached = any(kind in _LENGTH_DEPENDENT_ROPE for kind in kinds)
        stage.__dict__["_unsloth_length_rope"] = cached
    return cached


def _foldable(
    trainer,
    stage,
    input_ids,
    extra,
    n,
    alone = False,
):
    """`alone`: the batch is a whole optimizer step, asked whether its rows may be regrouped."""
    from .pp_native import PipelineParallel

    if not _fold_requested() or n is None or not isinstance(stage, PipelineParallel):
        return False
    if not alone and int(getattr(trainer.args, "gradient_accumulation_steps", 1) or 1) <= 1:
        return False
    if getattr(getattr(stage, "spec", None), "multi", False) or _router_aux_on(trainer, stage):
        return False
    if _length_dependent_rope(stage):
        return False
    from ..utils.token_budget import _exactness_blocker

    # The loss always divides by the window's num_items_in_batch here, so the step_loss check is skipped.
    if _exactness_blocker(trainer, step_loss = False) is not None:
        return False
    rows, seq = input_ids.shape
    for value in extra.values():
        if not torch.is_tensor(value) or value.dim() != 2 or value.shape[1] != seq:
            return False
        if value.shape[0] not in (1, rows):
            return False
    return True


def _row_lengths(labels, extra):
    """Row length up to the last attended or labelled token; right padding after it reaches no earlier token."""
    seq = labels.shape[1]
    mask = extra.get("attention_mask")
    if mask is None:
        return [seq] * labels.shape[0]
    keep = (labels != -100) | (mask.expand_as(labels) != 0)
    index = torch.arange(1, seq + 1, device = labels.device).expand_as(labels)
    return (index * keep).amax(dim = 1).clamp_(min = 1).tolist()


def _fold_plan(
    lengths,
    rows_per_mb,
    num_stages,
    floor,
    cap,
    launch = 0,
):
    """Minimises sum of (m + p - 1) x (padded length + launch) over steps of m micro-batches; `lengths` descending."""
    rows = len(lengths)
    units = -(-rows // rows_per_mb)
    best = [(0.0, 0)] + [(float("inf"), 0)] * units
    cut = [0] * (units + 1)
    for end in range(1, units + 1):
        for start in range(end - 1, -1, -1):
            m = end - start
            if cap is not None and m > max(cap, floor):
                break
            turn = lengths[start * rows_per_mb] + launch / rows_per_mb
            cost = best[start][0] + (max(m, floor) + num_stages - 1) * turn
            key = (cost, best[start][1] + 1)
            if key < best[end]:
                best[end], cut[end] = key, start
    plan, end = [], units
    while end:
        start = cut[end]
        plan.append((start * rows_per_mb, min(end * rows_per_mb, rows), max(end - start, floor)))
        end = start
    return plan[::-1]


def _fit(t, length, fill):
    have = t.shape[1]
    if have >= length:
        return t[:, :length]
    if callable(fill):
        tail = fill(t, length - have)
    else:
        tail = t.new_full((t.shape[0], length - have), fill)
    return torch.cat([t, tail], dim = 1)


def _next_positions(t, width):
    return t[:, -1:] + torch.arange(1, width + 1, device = t.device, dtype = t.dtype)


_FILL = {"attention_mask": 0, "position_ids": _next_positions}


def _window_rows(
    stage,
    window,
    train = True,
    one_step = False,
    pack = True,
    alone = False,
):
    """Every dp replica must run the same schedule steps, so the plan is shared."""
    import torch.distributed as dist

    rows = []
    documents = 0
    for entry in window:
        if isinstance(entry, list):
            documents = documents or len(entry)
            rows.extend(entry)
            continue
        input_ids, labels, extra = entry
        count = input_ids.shape[0]
        extra = {k: v.expand(count, -1) if v.shape[0] != count else v for k, v in extra.items()}
        for i, length in enumerate(_row_lengths(labels, extra)):
            rows.append(
                (
                    length,
                    input_ids[i : i + 1, :length],
                    labels[i : i + 1, :length],
                    {k: v[i : i + 1, :length] for k, v in extra.items()},
                )
            )
    rows.sort(key = lambda r: -r[0])  # stable: equal lengths keep the window's order
    lengths = [r[0] for r in rows]
    width, over = None, False
    dp, _, mesh = _dp_info(stage)
    if documents:
        # Replicas pack different numbers of documents: all plan with the largest.
        if dp > 1:
            most = torch.tensor([documents], dtype = torch.int64, device = _comm_device(stage))
            dist.all_reduce(most, op = dist.ReduceOp.MAX, group = mesh.get_group())
            documents = int(most[0])
        layout = getattr(stage, "env_layout", None)
        default = int((layout.microbatches if layout is not None else None) or stage.n_microbatches)
        m0 = planned_pieces(stage, None, default)
        per_mb = -(-documents // m0)
        held = planned_tokens(stage)
        if held:  # documents that cannot be packed are all padded to the longest
            width = min(per_mb * lengths[0], held)
            per_mb = max(min(per_mb, held // lengths[0]), -(-documents // default))
            over = per_mb * lengths[0] > held
    else:
        first = window[0][0].shape[0]
        m0, pad0 = resolve_microbatches(stage, first)
        per_mb = (first + pad0) // m0
    p = stage.num_stages
    launch = launch_tokens(stage)
    auto = getattr(stage, "schedule_auto", False)
    floor = (
        p if (stage.schedule == "1f1b" and train and not auto) or _gpipe_needs_stage_count() else 1
    )
    # Explicit GPipe holds every micro-batch's activations until its backward, so their number is capped.
    cap = max(m0, p) if stage.schedule == "gpipe" else None
    if getattr(getattr(stage, "spec", None), "multi", False):
        floor = cap = (
            stage.n_microbatches
        )  # a multi-stage schedule was validated for this count only
        per_mb = max(per_mb, -(-_dp_most(stage, len(lengths)) // cap)) if one_step else per_mb
    if dp > 1:
        device = _comm_device(stage)
        count = torch.tensor([len(lengths)], dtype = torch.int64, device = device)
        dist.all_reduce(count, op = dist.ReduceOp.MAX, group = mesh.get_group())
        shared = torch.zeros(int(count[0]), dtype = torch.int64, device = device)
        shared[: len(lengths)] = torch.tensor(lengths, dtype = torch.int64)
        dist.all_reduce(shared, op = dist.ReduceOp.MAX, group = mesh.get_group())
        plan_lengths = [max(int(x), 1) for x in shared.tolist()]
    else:
        plan_lengths = lengths
    seq = _dp_most(stage, window[0][0].shape[1]) if alone else None
    one_step = one_step or (alone and plan_lengths[0] <= _ONE_FORM_TOKENS)
    if one_step:
        units = -(-len(plan_lengths) // per_mb)
        if cap is not None and units > max(cap, floor):
            per_mb = -(-len(plan_lengths) // max(cap, floor))
            units = -(-len(plan_lengths) // per_mb)
        plan = [(0, len(plan_lengths), max(units, floor))]
    else:
        plan = _fold_plan(plan_lengths, per_mb, p, floor, cap, launch)
    packed = None
    if (
        pack
        and _pack_requested()
        and _packs_documents(stage)
        and _dp_agree(stage, _plain_rows(rows), 0)
    ):
        # Planned from dp-shared lengths: a replica's i-th longest row is at most the shared i-th, so its rows fit.
        best = _pack_plan(plan_lengths, per_mb, p, floor, cap, launch, width)
        if best is not None and (
            over or _pack_pays(stage, best, floor, plan_lengths, per_mb, plan, one_step, m0, seq)
        ):
            packed = (best[1], best[2], best[3][: len(rows)], floor)
    return rows, per_mb, plan, packed


def _pack_pays(stage, best, floor, lengths, per_mb, plan, one_step, m0, seq):
    """Short rows also pack on a tie: a run with two forms compiles its layers twice."""
    p, launch = stage.num_stages, launch_tokens(stage)
    cost = _fold_cost(plan, lengths, per_mb, p, launch)
    # Batches without padding count as one form only once the run has packed one.
    started = stage.__dict__.get("_unsloth_fold_stats", {}).get("packed")
    one_form = (
        (one_step or launch > 0)
        and lengths[0] <= _ONE_FORM_TOKENS
        and bool(started or lengths[-1] < (seq or lengths[0]))
    )
    packed = best[0]
    if one_form and lengths[0] < _ONE_FORM_TOKENS:  # rounding up to a bucket does not count
        packed -= (max(best[1], floor) + p - 1) * (_PACK_BUCKET - 1)
    if packed > cost or (packed == cost and not one_form):
        return False
    if seq is None:
        return True
    return packed * (1 if one_form else 1.1) <= (m0 + p - 1) * (per_mb * seq + launch)


def _dp_most(stage, value):
    dp, _, mesh = _dp_info(stage)
    if dp == 1:
        return int(value)
    import torch.distributed as dist

    most = torch.tensor([int(value)], dtype = torch.int64, device = _comm_device(stage))
    dist.all_reduce(most, op = dist.ReduceOp.MAX, group = mesh.get_group())
    return int(most[0])


def _pack_requested():
    return os.environ.get("UNSLOTH_PP_PACK", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


# RoPE kinds whose rotation depends on each token's own position only.
_POSITION_ONLY_ROPE = ("default", "linear", "llama3", "yarn")
_HF_MASK_BUILDERS = ("create_causal_mask", "create_sliding_window_causal_mask")


def _rope_dicts(config, depth = 0):
    if config is None or depth > 3:
        return []
    get = config.get if isinstance(config, dict) else lambda key: getattr(config, key, None)
    found = []
    for name in ("rope_scaling", "rope_parameters"):
        value = get(name)
        if isinstance(value, dict):
            found.append(value)
            found.extend(v for v in value.values() if isinstance(v, dict))
    for sub in ("text_config", "language_config", "llm_config"):
        found.extend(_rope_dicts(get(sub), depth + 1))
    return found


def _code_names(fn):
    names = set()
    for _ in range(8):
        fn = getattr(fn, "__func__", fn)
        if fn is None:
            break
        names |= set(getattr(getattr(fn, "__code__", None), "co_names", ()))
        fn = getattr(fn, "__wrapped__", None)
    return names


def _attention_keeps_documents(stage):
    """True if packed rows (positions restart at 0, no mask) attend only within each document on this stage."""
    from .pp_native import _MEDIA_CONFIG_KEYS

    ctx, parts = getattr(stage, "ctx", None), getattr(stage, "parts", None)
    if ctx is None or parts is None:
        return False
    if ctx.stage_forward is not None or ctx.carry is not None or ctx.ple is not None:
        return False
    if getattr(parts, "ple", None) is not None or getattr(parts, "adapter", None) is not None:
        return False
    if getattr(parts, "towers", None):
        return False
    inner, decoder = parts.inner, parts.decoder
    config = getattr(inner, "config", None)
    if config is None or any(getattr(config, k, None) is not None for k in _MEDIA_CONFIG_KEYS):
        return False
    for rope in _rope_dicts(config):
        kind = str(rope.get("rope_type", rope.get("type", "default"))).lower()
        if kind not in _POSITION_ONLY_ROPE or "mrope_section" in rope:
            return False
    try:
        from ..utils.packing import _iter_stateful_mixers, packing_boundary_blocker
        if packing_boundary_blocker(inner) is not None or _iter_stateful_mixers(decoder):
            return False
    except Exception:
        return False
    from .llama import LlamaModel_fast_forward, running_forward, runs_fast_forward

    if runs_fast_forward(decoder, LlamaModel_fast_forward):
        # Every owned attention reads the packed lengths LlamaModel_fast_forward infers.
        for i in range(stage.start, stage.end):
            attn = getattr(parts.layers[i], "self_attn", None)
            if attn is None:
                return False
            if "get_packed_info_from_kwargs" not in _code_names(running_forward(attn)):
                return False
        return True
    implementation = getattr(config, "_attn_implementation", None)
    if implementation not in ("eager", "sdpa", "flex_attention"):
        return False
    return bool(_code_names(running_forward(decoder)) & set(_HF_MASK_BUILDERS))


def _packs_documents(stage):
    """Each pp rank sees its own layers, but all must run the same schedule steps."""
    cached = stage.__dict__.get("_unsloth_pp_packs")
    if cached is None:
        try:
            # Under cp documents stay rows of their own: the schedule does not carry the lengths to split packed rows.
            cached = stage.cp is None and bool(_attention_keeps_documents(stage))
        except Exception:
            cached = False
        import torch.distributed as dist

        if stage.num_stages > 1 and dist.is_initialized():
            flag = torch.tensor([int(cached)], dtype = torch.int64, device = _comm_device(stage))
            dist.all_reduce(flag, op = dist.ReduceOp.MIN, group = stage.group)
            cached = bool(flag[0])
        stage.__dict__["_unsloth_pp_packs"] = cached
    return cached


def _plain_rows(rows):
    """Every row is one document: right padding only, positions 0, 1, ..."""
    for length, _, _, extra in rows:
        mask = extra.get("attention_mask")
        if mask is not None and not bool((mask != 0).all()):
            return False
        positions = extra.get("position_ids")
        if positions is not None:
            want = torch.arange(length, device = positions.device, dtype = positions.dtype)
            if positions.dim() != 2 or not torch.equal(positions[0], want):
                return False
    return True


_PACK_BUCKET = 32
# Packed attention costs more on longer rows (6.7% of a step at 4 x 2048), more than one compile saves.
_ONE_FORM_TOKENS = 1024


def _bins_fit(lengths, m, capacity):
    """Best-fit decreasing; `lengths` must be descending. Returns the bin of each length, or None."""
    import bisect

    loads = [(0, b) for b in range(m)]  # (load, bin), ascending
    where = []
    for length in lengths:
        k = bisect.bisect_right(loads, (capacity - length, m)) - 1  # the fullest bin it still fits
        if k < 0:
            return None
        load, b = loads.pop(k)
        bisect.insort(loads, (load + length, b))
        where.append(b)
    return where


def _pack_plan(
    lengths,
    per_mb,
    num_stages,
    floor,
    cap,
    launch = 0,
    limit = None,
):
    """(cost, m, width, bin of each length) or None. limit: largest width (default: per_mb x longest length)."""
    if not lengths:
        return None
    total, longest = sum(lengths), lengths[0]
    limit = max(limit or per_mb * longest, longest)
    best = None
    for m in range(1, len(lengths) + 1):
        if cap is not None and m > max(cap, floor):
            break
        steps = max(m, floor) + num_stages - 1
        if best is not None and steps * (longest + launch) >= best[0]:
            break  # the width is at least the longest document: no larger m can be cheaper either
        width = max(longest, -(-total // m))
        width = min(-(-width // _PACK_BUCKET) * _PACK_BUCKET, limit)
        if width * m < total or (best is not None and steps * (width + launch) >= best[0]):
            continue
        where = _bins_fit(lengths, m, width)
        if where is None:
            top = limit
            if best is not None:  # widths stay whole buckets (or the limit): fewer step shapes
                most = (best[0] - 1) // steps - launch
                top = min(top, most // _PACK_BUCKET * _PACK_BUCKET)
            if top <= width or _bins_fit(lengths, m, top) is None:
                continue
            low, high = width, top  # fits at high, not at low
            while high - low > _PACK_BUCKET:
                mid = low + (high - low) // (2 * _PACK_BUCKET) * _PACK_BUCKET
                mid = mid if mid > low else low + _PACK_BUCKET
                if _bins_fit(lengths, m, mid) is None:
                    low = mid
                else:
                    high = mid
            width, where = high, _bins_fit(lengths, m, high)
        cost = steps * (width + launch)
        if best is None or cost < best[0]:
            best = (cost, m, width, where)
    return best


def _fold_cost(
    plan,
    lengths,
    per_mb,
    num_stages,
    launch = 0,
):
    """_fold_plan's cost in tokens: its micro-batches hold per_mb rows each, packed ones hold one."""
    return sum((m + num_stages - 1) * (per_mb * lengths[start] + launch) for start, _, m in plan)


def _stack_packed(
    rows,
    m,
    width,
    where,
    floor,
    real_tokens = False,
):
    """Positions restart at 0 per document and for the padding tail; each document's first label is ignored."""
    device = rows[0][1].device if rows else None
    ids_dtype, label_dtype = rows[0][1].dtype, rows[0][2].dtype
    bins = [[] for _ in range(m)]
    for row, b in zip(rows, where):
        bins[b].append(row)
    ids, labels, positions, real = [], [], [], []
    for docs in bins:
        pieces_i, pieces_l, pieces_p = [], [], []
        for length, input_ids, row_labels, _ in docs:
            pieces_i.append(input_ids[0])
            first = row_labels[0].clone()
            first[0] = -100
            pieces_l.append(first)
            pieces_p.append(torch.arange(length, device = device))
        used = sum(d[0] for d in docs)
        tail = width - used
        if tail:
            pieces_i.append(torch.zeros(tail, dtype = ids_dtype, device = device))
            pieces_l.append(torch.full((tail,), -100, dtype = label_dtype, device = device))
            pieces_p.append(torch.arange(tail, device = device))
        ids.append(torch.cat(pieces_i))
        labels.append(torch.cat(pieces_l))
        positions.append(torch.cat(pieces_p))
        real.append(torch.arange(width, device = device) < used)
    input_ids, labels = torch.stack(ids), torch.stack(labels)
    extra = {"position_ids": torch.stack(positions)}
    if real_tokens:
        extra[_REAL_TOKENS] = torch.stack(real).to(torch.int64)
    pad = max(m, floor) - m
    return _pad_rows(input_ids, labels, extra, pad) if pad > 0 else (input_ids, labels, extra)


def _stack_group(
    rows,
    start,
    end,
    m,
    per_mb,
    real_tokens = False,
):
    """`real_tokens` adds a mask that leaves filler rows out of the router auxiliary loss."""
    group = rows[start:end]
    if group:
        length = max(r[0] for r in group)
        input_ids = torch.cat([_fit(r[1], length, 0) for r in group])
        labels = torch.cat([_fit(r[2], length, -100) for r in group])
        extra = {
            k: torch.cat([_fit(r[3][k], length, _FILL.get(k, 0)) for r in group])
            for k in group[0][3]
        }
    else:
        # Filler for a replica out of rows: always attended, since a fully masked row would give NaN.
        input_ids, labels, extra = (
            rows[0][1][:, :1],
            torch.full_like(rows[0][2][:, :1], -100),
            {
                k: torch.ones_like(v[:, :1]) if k == "attention_mask" else v[:, :1]
                for k, v in rows[0][3].items()
            },
        )
    if real_tokens and "attention_mask" in extra:
        extra[_REAL_TOKENS] = extra["attention_mask"].to(torch.int64)
    pad = m * per_mb - input_ids.shape[0]
    return _pad_rows(input_ids, labels, extra, pad) if pad > 0 else (input_ids, labels, extra)


def _to_graph_length(trainer, stage, input_ids, labels, extra, m):
    length = input_ids.shape[1]
    target = pipeline_row_length(length) if m == 1 else length
    if target <= length:
        return input_ids, labels, extra
    limit = getattr(stage.model, "max_seq_length", None)
    if (
        (isinstance(limit, int) and 0 < limit < target)
        or any(v.dim() != 2 or v.shape[1] != length for v in extra.values())
        or _batch_length_matters(trainer, stage)
    ):
        return input_ids, labels, extra
    if getattr(getattr(stage, "ctx", None), "moe", None) is not None and not (
        {"attention_mask", _REAL_TOKENS} & set(extra)
    ):
        extra = {**extra, _REAL_TOKENS: torch.ones_like(input_ids)}  # no pad in the router loss
    extra = {k: _fit(v, target, _FILL.get(k, 0)) for k, v in extra.items()}
    return _fit(input_ids, target, 0), _fit(labels, target, -100), extra


def _pp_window_step(
    self,
    model,
    stage,
    window,
    n,
    scaler,
    scale = 1.0,
    plan = None,
):
    """Runs an accumulation window in few schedule steps, or a single packed batch with its documents as the rows."""
    aux = _router_aux_on(self, stage)
    if plan is None:
        plan = _window_rows(stage, window, **_document_plan(self, stage, aux))
    rows, per_mb, plan, packed = plan
    window = window or [rows]
    moe = getattr(getattr(stage, "ctx", None), "moe", None) is not None
    stats = stage.__dict__.setdefault(
        "_unsloth_fold_stats",
        {"windows": 0, "schedule_steps": 0, "batches": 0, "plans": [], "packed": 0},
    )
    stats["windows"] += 1
    stats["batches"] += len(window)
    if packed is not None:
        m, width, where, floor = packed
        stats["packed"] = stats.get("packed", 0) + 1
        stats["schedule_steps"] += 1
        stats["plans"] = (stats["plans"] + [[max(m, floor), width]])[-8:]
        if not stage.__dict__.get("_unsloth_pack_note"):
            stage.__dict__["_unsloth_pack_note"] = True
            what = (
                "a batch"
                if len(window) == 1
                else f"a gradient accumulation window of {len(window)} batch(es)"
            )
            _print_rank0(
                f"Unsloth: pipeline parallel: {what} runs as one schedule step of {max(m, floor)} micro-batch(es), its documents packed into rows of {width} "
                "tokens with positions restarting per document (UNSLOTH_PP_PACK=0 groups rows by length)."
            )
        with (
            _pp_step_context(self, model, stage, n, scale) as run,
            _whole_batch_router_aux(stage, m if aux else None),
        ):
            if aux:
                _refuse_split_router_aux(stage, max(m, floor))
            if max(m, floor) == 1:
                width = pipeline_row_length(width)
            input_ids, labels, extra = _stack_packed(rows, m, width, where, floor, moe)
            return run(input_ids, labels, extra, max(m, floor), scaler, scale)
    stats["schedule_steps"] += len(plan)
    stats["plans"] = (stats["plans"] + [[m for _, _, m in plan]])[-8:]
    if len(window) > 1 and not stage.__dict__.get("_unsloth_fold_note"):
        stage.__dict__["_unsloth_fold_note"] = True
        _print_rank0(
            f"Unsloth: pipeline parallel: each gradient accumulation window of {len(window)} batch(es) runs as "
            f"{len(plan)} schedule step(s) of {[m for _, _, m in plan]} micro-batch(es) of {per_mb} row(s), "
            "rows grouped by length (UNSLOTH_PP_FOLD_GA=0 runs one schedule step per batch)."
        )
    total = None
    with (
        _pp_step_context(self, model, stage, n, scale) as run,
        _whole_batch_router_aux(stage, len(rows) if aux else None),
    ):
        for start, end, m in plan:
            if aux:
                _refuse_split_router_aux(stage, m)
            input_ids, labels, extra = _stack_group(rows, start, end, m, per_mb, aux)
            input_ids, labels, extra = _to_graph_length(self, stage, input_ids, labels, extra, m)
            loss = run(input_ids, labels, extra, m, scaler, scale)
            total = loss if total is None else total + loss
    return total


def _batch_length_matters(trainer, stage):
    """Length dependent RoPE and NEFTune's noise both scale with the batch's longest document."""
    noise = getattr(getattr(trainer, "args", None), "neftune_noise_alpha", None)
    return bool(noise) or _length_dependent_rope(stage)


def _document_plan(trainer, stage, aux):
    """The router aux loss is formed over all rows of one schedule step, so it needs a single step."""
    whole = _batch_length_matters(trainer, stage)
    return {"one_step": bool(aux or whole), "pack": not whole}


class _pp_step_context:
    def __init__(
        self,
        trainer,
        model,
        stage,
        n,
        scale = 1.0,
    ):
        self.trainer, self.model, self.stage, self.n = trainer, model, stage, n
        # `scale` other than 1 already divides by the accumulation steps.
        self.window_n = n if scale == 1.0 else None

    def __enter__(self):
        trainer, stage = self.trainer, self.stage
        self.chunked = None
        _set_router_aux_request(stage, _router_aux_request(trainer))
        self.applied = _apply_trainer_aux_coef(trainer, stage)
        try:
            self.chunked = _cpu_chunked_ce_model(trainer, self.model)
            if self.chunked is not None:
                self.chunked._unsloth_cpu_chunked_ce_active = True
            _set_trainer_aux(
                stage, _trainer_router_aux(trainer, stage, self.window_n, self.chunked)
            )
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self.run

    def run(self, input_ids, labels, extra, m, scaler, scale):
        return self.stage.step(
            input_ids,
            labels,
            num_items_in_batch = self.n,
            scaler = scaler,
            n_microbatches = m,
            loss_scale = scale,
            **extra,
        )

    def __exit__(self, *exc):
        _restore_trainer_aux_coef(self.applied)
        _set_trainer_aux(self.stage, None)
        _set_router_aux_request(self.stage, None)
        if self.chunked is not None:
            self.chunked._unsloth_cpu_chunked_ce_active = False
        return False


def _dp_agree(stage, flag, shape):
    """Replicas must run the same schedule steps: `flag` and `shape` must agree on all of them."""
    dp, _, mesh = _dp_info(stage)
    if dp == 1:
        return bool(flag)
    import torch.distributed as dist

    value = torch.tensor(
        [int(bool(flag)), shape, -shape], dtype = torch.int64, device = _comm_device(stage)
    )
    dist.all_reduce(value, op = dist.ReduceOp.MIN, group = mesh.get_group())
    return bool(value[0]) and int(value[1]) == -int(value[2])


def _add_fold_reset(trainer):
    """Drops rows an interrupted train() left buffered."""
    from transformers import TrainerCallback

    class _UnslothPPFoldReset(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            trainer.__dict__.pop(_FOLD, None)

    if not any(
        type(c).__name__ == "_UnslothPPFoldReset" for c in trainer.callback_handler.callbacks
    ):
        trainer.add_callback(_UnslothPPFoldReset())


def _compile_long_runs(trainer, stage, state):
    """Compiles the layers paused by settle_pipeline_moe_defaults when the steps ahead pay for it, on all ranks or none."""
    least = trainer.__dict__["_unsloth_compile_from_steps"]
    ahead = steps_left(state)
    pays = torch.tensor(int(ahead is None or ahead >= least), device = _comm_device(stage))
    _dist().all_reduce(pays, op = _dist().ReduceOp.MIN)
    if pays:
        from ._block_compile import pause_block_compile

        pause_block_compile(stage.model, False)
        trainer.__dict__["_unsloth_compile_from_steps"] = (
            0  # compiled now: a later train() keeps it
        )
        return
    _print_rank0(
        f"Unsloth: pipeline parallel trains these mixture-of-experts layers without torch.compile: compiling pays "
        f"back after about {least} steps and this run has {ahead} ahead. UNSLOTH_BLOCK_COMPILE=1 compiles them anyway."
    )


def _add_compile_long_runs(trainer, stage):
    from transformers import TrainerCallback
    class _UnslothPPCompileLongRuns(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            if trainer.__dict__.get("_unsloth_compile_from_steps"):
                _compile_long_runs(trainer, stage, state)

    if trainer.__dict__.get("_unsloth_compile_from_steps"):
        trainer.add_callback(_UnslothPPCompileLongRuns())


def _add_tied_exchange(trainer, stage):
    from transformers import TrainerCallback
    class _UnslothPPTiedExchange(TrainerCallback):
        # Not optimizer hooks: stochastic rounding runs those once per weight, and stages hold different numbers.
        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            stage.send_tied_grad()

        def on_optimizer_step(self, args, state, control, **kwargs):
            stage.send_tied_weight()

    trainer.add_callback(_UnslothPPTiedExchange())


def _pp_training_step(
    self,
    model,
    inputs,
    num_items_in_batch = None,
    *args,
    **kwargs,
):
    stage = self.__dict__["_unsloth_pipeline_parallel"]
    from .int8_lora_stage import settle

    settle(self, stage, inputs)
    pipeline_step_begins(stage, self)
    _note_trained(stage)
    driver = stage.__dict__.get("_unsloth_pp_driver")
    if driver is not None and driver.keeper is not None:
        driver.keeper.pp_pass = (
            None  # an earlier DPO / GRPO trainer sized its own passes on this model
        )
    model.train()
    if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
        self.optimizer.train()
    inputs = self._prepare_inputs(inputs)
    input_ids, labels, extra = _batch(stage, inputs)
    n = _global_items(self, stage, num_items_in_batch)
    input_ids, labels, extra, n = _first_stage_batch(stage, input_ids, labels, extra, n)
    documents = _batch_documents(self, stage, input_ids, labels, extra)
    del inputs
    scaler = getattr(self.accelerator, "scaler", None)
    scaler = scaler if scaler is not None and scaler.is_enabled() else None
    window = self.__dict__.get(_FOLD)
    # All dp replicas start a window or none does: a buffering replica runs no collective until the last batch.
    ga = int(getattr(self.args, "gradient_accumulation_steps", 1) or 1)
    start = window is None and ga > 1 and _fold_requested()
    plan_pieces(self, stage, input_ids.shape[1], ga if start else 1, padded = documents is None)
    side = {} if documents is not None else extra
    if window is not None or (
        start and _dp_agree(stage, _foldable(self, stage, input_ids, side, n), 0)
    ):
        # Batches wait with loss 0; the window's last batch runs them all as micro-batches.
        window = self.__dict__.setdefault(_FOLD, [])
        window.append((input_ids, labels, side, n, documents))
        if not self.accelerator.sync_gradients:
            return torch.zeros((), device = self.args.device)
        self.__dict__.pop(_FOLD, None)
        fold = len(window) > 1 and len({entry[3] for entry in window}) == 1
        # Rows of different batches are stacked, so every batch must carry the same side inputs.
        fold = fold and len({tuple(sorted(entry[2])) for entry in window}) == 1
        fold = fold and all(_foldable(self, stage, e[0], e[2], e[3]) for e in window)
        fold = fold and len({entry[4] is None for entry in window}) == 1
        packed = window[0][4] is not None
        if _dp_agree(stage, fold, 0 if packed else window[0][0].shape[0]):
            loss = _pp_window_step(
                self, model, stage, [e[4] if packed else e[:3] for e in window], n, scaler
            )
        else:  # mixed batches: one schedule step per batch, as without folding
            loss = sum(_pp_batch_step(self, model, stage, *entry, scaler) for entry in window)
        return loss.detach().to(self.args.device)
    if ga <= 1 and documents is None and _packs_alone(self, stage, input_ids, side, n):
        plan = _window_rows(stage, [(input_ids, labels, side)], alone = True)
        if plan[3] is not None:
            return (
                _pp_window_step(self, model, stage, None, n, scaler, plan = plan)
                .detach()
                .to(self.args.device)
            )
    return (
        _pp_batch_step(self, model, stage, input_ids, labels, side, n, documents, scaler)
        .detach()
        .to(self.args.device)
    )


def _packs_alone(trainer, stage, input_ids, extra, n):
    """An explicitly requested UNSLOTH_PP_MICROBATCHES keeps its micro-batches."""
    layout = getattr(stage, "env_layout", None)
    if (layout is not None and layout.microbatches) or not _pack_requested():
        return False
    may = input_ids.shape[0] > 1 and _foldable(trainer, stage, input_ids, extra, n, alone = True)
    return _dp_agree(stage, may and _packs_documents(stage), input_ids.shape[0])


def _batch_documents(trainer, stage, input_ids, labels, extra):
    """When one dp replica's rows hold several documents, the others' rows count as documents too."""
    found = _packed_documents(input_ids, extra)
    positions = extra.get("position_ids")
    if "packed_seq_lengths" not in extra and _dp_info(stage)[0] > 1 and positions is not None:
        if _dp_most(stage, found is not None) and found is None:
            mask = extra.get("attention_mask")
            found = _document_starts(positions)
            if found is None or (mask is not None and not bool((mask != 0).all())):
                raise RuntimeError(
                    f"Unsloth: {_env_vars(stage)} (pipeline parallel): one data parallel replica has packed rows "
                    f"and another has padded ones in the same step.{_hint()}"
                )
    if found is None:
        return None
    return _document_rows(
        input_ids,
        labels,
        found,
        keep_unlabelled = _router_aux_on(trainer, stage) or _batch_length_matters(trainer, stage),
        real = extra.get(_REAL_TOKENS),
    )


def _pp_batch_step(self, model, stage, input_ids, labels, extra, n, documents, scaler):
    scale = 1.0
    if n is None:
        # No window token count: each step averages its own tokens, the window averages the steps.
        scale = 1.0 / max(
            int(
                getattr(self, "current_gradient_accumulation_steps", 0)
                or self.args.gradient_accumulation_steps
            ),
            1,
        )
    if documents is not None:
        if n is None:
            # This batch's own targets over every dp replica: it may run as several schedule steps.
            n = sum(int((row[2][:, 1:] != -100).sum()) for row in documents)
            dp, _, mesh = _dp_info(stage)
            if dp > 1:
                import torch.distributed as dist

                count = torch.tensor([n], dtype = torch.int64, device = _comm_device(stage))
                dist.all_reduce(count, group = mesh.get_group())
                n = int(count[0])
        return _pp_window_step(self, model, stage, [documents], n, scaler, scale)
    m, pad = resolve_microbatches(stage, input_ids.shape[0])
    with (
        _pp_step_context(self, model, stage, n) as run,
        _whole_batch_router_aux(stage, input_ids.shape[0]),
    ):
        _refuse_split_router_aux(stage, m)
        input_ids, labels, extra = _pad_rows(input_ids, labels, extra, pad)
        input_ids, labels, extra = _to_graph_length(self, stage, input_ids, labels, extra, m)
        return run(input_ids, labels, extra, m, scaler, scale)


class _whole_batch_router_aux:
    """A split batch's router aux loss is formed once over the whole batch, not per micro-batch."""

    def __init__(self, stage, rows):
        self.ctx = getattr(stage, "ctx", None)
        self.rows = None if rows is None else int(rows)

    def __enter__(self):
        if self.ctx is not None:
            self.ctx.aux_batch_rows = self.rows
        return self

    def __exit__(self, *exc):
        if self.ctx is not None:
            self.ctx.aux_batch_rows = None
        return False


def _eval_items(trainer, inputs, labels):
    """One-process evaluation token count, local to the data parallel replica."""
    if getattr(getattr(type(trainer), "compute_loss", None), "_unsloth_cpu", False):
        import trl
        from packaging.version import Version

        # TRL 1.15 evaluates its fused head without num_items_in_batch, even with CPU chunked CE installed.
        if Version(trl.__version__) >= Version("1.15.0"):
            return int((labels[:, 1:] != -100).sum())
    getter = getattr(trainer, "_get_num_items_in_batch", None)
    if callable(getter):
        args = trainer.args
        flag = getattr(args, "average_tokens_across_devices", None)
        try:
            if flag:
                args.average_tokens_across_devices = False
            from ._utils import eval_count_batch
            value = getter([eval_count_batch(trainer, inputs)], args.device)
        except Exception:
            value = None
        finally:
            if flag:
                args.average_tokens_across_devices = flag
        if value is not None:
            return int(value.reshape(-1)[0]) if torch.is_tensor(value) else int(value)
    return int((labels[:, 1:] != -100).sum())


def _pp_eval_documents(trainer, stage, documents, count):
    aux = _router_aux_on(trainer, stage)
    rows, per_mb, plan, packed = _window_rows(
        stage, [documents], train = False, **_document_plan(trainer, stage, aux)
    )
    moe = getattr(getattr(stage, "ctx", None), "moe", None) is not None
    _set_trainer_aux(stage, _trainer_router_aux(trainer, stage, None, None, train = False))
    if packed is not None:
        m, width, where, floor = packed
        batches = [(_stack_packed(rows, m, width, where, floor, moe), max(m, floor), m)]
    else:
        batches = [
            (_stack_group(rows, start, end, m, per_mb, aux), m, end - start)
            for start, end, m in plan
        ]
    total = 0
    for (input_ids, labels, extra), m, real in batches:
        with _whole_batch_router_aux(stage, real if aux else None):
            total = total + stage.eval_loss(
                input_ids, labels, num_items_in_batch = count, n_microbatches = m, **extra
            )
    return total


def _pp_prediction_step(
    self,
    model,
    inputs,
    prediction_loss_only,
    ignore_keys = None,
):
    stage = self.__dict__["_unsloth_pipeline_parallel"]
    if not prediction_loss_only:
        raise NotImplementedError(
            f"Unsloth: {_env_vars(stage)} (pipeline parallel): evaluation returns the loss only (the last stage "
            "does not send logits); remove compute_metrics / set prediction_loss_only = True, or evaluate on one "
            f"GPU.{_hint()}"
        )
    from ..utils.packing import cut_batch_to_rows

    inputs = cut_batch_to_rows(self._prepare_inputs(inputs), self)
    input_ids, labels, extra = _batch(stage, inputs)
    count = _eval_items(self, inputs, labels)
    input_ids, labels, extra, count = _first_stage_batch(stage, input_ids, labels, extra, count)
    _set_router_aux_request(stage, _router_aux_request(self))
    applied_coef = _apply_trainer_aux_coef(self, stage)
    try:
        documents = _batch_documents(self, stage, input_ids, labels, extra)
        if documents is not None:
            loss = _pp_eval_documents(self, stage, documents, count)
            return (loss.detach().to(self.args.device), None, None)
        # Forward only: a split batch's router aux loss is formed over the whole batch on any schedule.
        m, pad = resolve_microbatches(stage, input_ids.shape[0], train = False)
        rows = input_ids.shape[0]
        input_ids, labels, extra = _pad_rows(input_ids, labels, extra, pad)
        # TRL's prediction step passes no num_items_in_batch: the aux term is added once per batch.
        _set_trainer_aux(stage, _trainer_router_aux(self, stage, None, None, train = False))
        with _whole_batch_router_aux(stage, rows):
            loss = stage.eval_loss(
                input_ids, labels, num_items_in_batch = count, n_microbatches = m, **extra
            )
    finally:
        _restore_trainer_aux_coef(applied_coef)
        _set_trainer_aux(stage, None)
        _set_router_aux_request(stage, None)
    return (loss.detach().to(self.args.device), None, None)


def _pp_save_model(
    self,
    output_dir = None,
    _internal_call = False,
):
    stage = self.__dict__["_unsloth_pipeline_parallel"]
    output_dir = output_dir if output_dir is not None else self.args.output_dir
    model = stage.model
    if not hasattr(model, "peft_config"):
        stage.save_model(output_dir)
    else:
        stage.save_adapter(output_dir)
    processing = getattr(self, "processing_class", None) or getattr(self, "tokenizer", None)
    if processing is not None and self.args.should_save:
        processing.save_pretrained(output_dir)
    if self.args.should_save:
        from transformers.trainer import TRAINING_ARGS_NAME
        torch.save(self.args, os.path.join(output_dir, TRAINING_ARGS_NAME))


def _dp_gather(accelerator, stage):
    """The pp / tp ranks of a replica hold the same batch, so a world gather would count it pp x tp times."""
    from accelerate.utils import recursively_apply

    dp, _, mesh = _dp_info(stage)

    def one(tensor):
        if tensor.dim() == 0:
            tensor = tensor.clone()[None]
        if dp == 1:
            return tensor
        from .tp_native import _dp_gather_rows

        return _dp_gather_rows(tensor, dp, mesh.get_group())

    def gather(tensor):
        return recursively_apply(one, tensor, error_on_other_type = True)

    return gather


def _unwrap_optimizer(opt):
    try:
        from accelerate.optimizer import AcceleratedOptimizer
    except Exception:
        AcceleratedOptimizer = ()
    seen = 0
    while isinstance(opt, AcceleratedOptimizer) and seen < 8:
        opt = opt.optimizer
        seen += 1
    return opt


def _pp_clip(accelerator, stage):
    from .ep_native import ep_sync_expert_grads
    from .tp_native import _DP_SYNC, _dp_average

    def clip_grad_norm_(
        parameters,
        max_norm,
        norm_type = 2,
    ):
        if float(norm_type) != 2.0:
            raise RuntimeError(
                "Unsloth: pipeline parallel gradient clipping supports the 2-norm only."
            )
        params = [p for p in parameters if p.requires_grad]
        stage.send_tied_grad()
        sync = accelerator.__dict__.get(_DP_SYNC)
        if sync is not None:
            _dp_average(params, sync["mesh"])
            ep_sync_expert_grads(stage.model)
            sync["synced"] = True
        scaler = getattr(accelerator, "scaler", None)
        if scaler is not None and scaler.is_enabled():
            from torch.amp.grad_scaler import OptState
            for opt in getattr(accelerator, "_optimizers", []):
                # The scaler keys unscaled state by optimizer: unscaling the wrapper would divide the gradients again.
                opt = _unwrap_optimizer(opt)
                state = scaler._per_optimizer_states[id(opt)]
                if state["stage"] is OptState.READY:
                    stage.unscale_(scaler, opt)
        return stage.clip_grad_norm_(max_norm, params)

    return clip_grad_norm_


def _pp_save_optimizer_and_scheduler(self, output_dir):
    """A checkpoint records this rank's stage only, so drop a generate / for_inference replica first."""
    from .tp_native import _tp_save_optimizer_and_scheduler

    release_replica(self.model)
    return _tp_save_optimizer_and_scheduler(self, output_dir)


def _pp_load_from_checkpoint(self, *args, **kwargs):
    """Checkpoint holds this rank's stage only: drop a generate / for_inference replica first."""
    from .tp_native import _tp_load_from_checkpoint

    release_replica(self.model)
    out = _tp_load_from_checkpoint(self, *args, **kwargs)
    stage = self.__dict__.get("_unsloth_pipeline_parallel")
    checkpoint = args[0] if args else kwargs.get("resume_from_checkpoint")
    if stage is not None and checkpoint is not None and stage._tower_trainables:
        stage.restore_tower_adapter(checkpoint)
    if stage is not None:
        stage.send_tied_weight()  # the checkpoint holds the first stage's copy only
    return out


def _one_card_note(stage, args):
    import torch

    device = _comm_device(stage)
    layout = getattr(stage, "env_layout", None)
    if device.type != "cuda" or stage.num_stages < 2 or getattr(layout, "tp", 1) > 1:
        return None
    from ..parallel_auto import training_state_bytes

    need = torch.cuda.memory_allocated(device)
    for p in stage.parameters():
        if p.requires_grad:
            need += training_state_bytes(
                p.numel(), p.element_size(), getattr(args, "optim", None), bucket_copy = False
            )
    parts = [None] * stage.num_stages
    card = torch.cuda.get_device_properties(device).total_memory
    _dist().all_gather_object(parts, (need, card), group = stage.group)
    need, card = sum(part[0] for part in parts), min(part[1] for part in parts)
    if need * 2 > card:  # the other half is for activations
        return None
    return (
        f"Unsloth: the weights and training state of all {stage.num_stages} stages take about {_gib(need)} and one "
        f"card has {_gib(card)}. If your batches fit there too, one card or DDP (without {_env_vars(stage)}) trains "
        "faster: a pipeline is for models that do not fit one card."
    )


def pp_trainer_setup(trainer):
    """Call after Trainer.__init__ on a model split under UNSLOTH_PP_SIZE."""
    from .tp_native import (
        _DP_SYNC,
        _TP_DATA,
        _add_dp_sync,
        _install_tp_accelerate_hooks,
        _tp_load_best_model,
        _tp_load_optimizer_and_scheduler,
        _tp_save_optimizer_and_scheduler,
        _tp_train_sampler,
    )

    stage = _stage_of(trainer.model)
    forget_pieces(stage)
    dp, dp_rank, _ = _dp_info(stage)
    accelerator = trainer.accelerator
    if not trainer.__dict__.get("_unsloth_tensor_parallel"):
        # Every stage must draw the same rows: seed the train sampler per dp replica, not from the global RNG.
        _tp_train_sampler(trainer, dp, dp_rank)
    _install_tp_accelerate_hooks()  # map-style data sharded over dp only, no DDP / device move of the model
    accelerator.__dict__[_TP_DATA] = (dp, dp_rank)
    accelerator.__dict__["_unsloth_pp_stage"] = stage
    accelerator.__dict__["gather"] = _dp_gather(accelerator, stage)
    accelerator.__dict__["clip_grad_norm_"] = _pp_clip(accelerator, stage)
    sync_mesh = stage.ddp_mesh if stage.sync_mesh is None else stage.sync_mesh
    if sync_mesh is not None and accelerator.__dict__.get(_DP_SYNC) is None:
        accelerator.__dict__[_DP_SYNC] = {"mesh": sync_mesh, "synced": False}
        if stage.expert_parallel > 1:
            from .ep_native import _reset_keep_state

            # Its experts' gradients are summed over the stages' replicas.
            accelerator.__dict__[_DP_SYNC].update(
                model = stage.model, keep_state = _reset_keep_state(stage.model)
            )
    sync = accelerator.__dict__.get(_DP_SYNC)
    # The generated TRL trainers skip their post-init for_inference() (it would gather the whole model).
    trainer.__dict__["_unsloth_tensor_parallel"] = True
    trainer.__dict__["_unsloth_pipeline_parallel"] = stage
    for name, method in (
        ("training_step", _pp_training_step),
        ("prediction_step", _pp_prediction_step),
        ("save_model", _pp_save_model),
        ("_save_optimizer_and_scheduler", _pp_save_optimizer_and_scheduler),
        ("_load_optimizer_and_scheduler", _tp_load_optimizer_and_scheduler),
        ("_load_from_checkpoint", _pp_load_from_checkpoint),
        ("_load_best_model", _tp_load_best_model),
    ):
        trainer.__dict__[name] = types.MethodType(method, trainer)
    trainer.__dict__["_has_mixed_mesh_grads"] = lambda model: False
    _add_fold_reset(trainer)
    _add_compile_long_runs(trainer, stage)
    from .fsdp2_native import _scaler_for_native
    from .tp_native import _SCALE_DIVISOR

    # Read by _utils._parallel_forced_scaler.
    divisor = dp if stage.sync_mesh is None else stage.sync_mesh.size()
    accelerator.__dict__[_SCALE_DIVISOR] = divisor
    try:
        scaled = _scaler_for_native(trainer)
    except Exception:
        scaled = False
    if scaled is not False and getattr(accelerator, "scaler", None) is not None:
        handler = getattr(accelerator, "scaler_handler", None)
        user = handler.to_kwargs() if handler is not None and hasattr(handler, "to_kwargs") else {}
        if "init_scale" not in user:
            accelerator.scaler._init_scale = (
                2.0**16 / divisor
            )  # the loss scale grows with dp and cp, never with pp
    if stage.parts.tied and not trainer.__dict__.get("_unsloth_pp_tied_hooked"):
        make_optimizer = trainer.create_optimizer

        def create_optimizer_tied(*args, **kwargs):
            from .fsdp2_native import _inner_optimizer

            optimizer = make_optimizer(*args, **kwargs)
            inner = _inner_optimizer(trainer.optimizer if optimizer is None else optimizer)
            if not getattr(inner, "_unsloth_pp_tied_split", False):
                copy = stage.tied_copy()
                for group in inner.param_groups if copy is not None else ():
                    keep = [p is not copy for p in group["params"]]
                    for key in {"params", "param_names"} & set(group):
                        group[key] = list(itertools.compress(group[key], keep))
                inner._unsloth_pp_tied_split = True
            return optimizer

        trainer.__dict__["create_optimizer"] = create_optimizer_tied
        _add_tied_exchange(trainer, stage)
        trainer.__dict__["_unsloth_pp_tied_hooked"] = True
    if sync is not None:
        _add_dp_sync(trainer, sync)
    needs = driver_reason(type(trainer), trainer.args, getattr(trainer, "compute_loss_func", None))
    if needs is None and getattr(trainer, "model_accepts_loss_kwargs", True) is False:
        # The model's forward takes no token count; the last stage does, so count accumulated batches by tokens.
        trainer.model_accepts_loss_kwargs = True
    if needs is not None:
        from .pp_driver import install

        driver = install(trainer, stage)
        trainer.__dict__["_unsloth_stages_share_batch"] = driver.replays
        how = f"{needs}: the last stage runs the trainer's step over all stages"
    else:
        how = "every step runs through the pipeline schedule"
    _print_rank0(f"Unsloth: Trainer under {_env_vars(stage)}: {stage}; {how}.")
    note = _one_card_note(stage, trainer.args)
    if note is not None:
        _print_rank0(note)
    return True
