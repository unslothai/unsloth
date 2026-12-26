# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The automatic int8 LoRA base under DDP (torchrun without FSDP, DeepSpeed or a parallel layout) and context parallel.

float8_training decides on one GPU from its card, free memory and first batch. Under DDP these differ per rank, so
nothing converts at load: at the first training step the ranks vote and all train on the same base. A checkpoint
keeps the decision, so a resumed run does not decide again from another first batch."""

import os

import torch

INT8_LORA_DDP_PENDING = "pending"
INT8_LORA_DDP_ON = "int8"
INT8_LORA_DDP_OFF = "off"
# In TrainerState.stateful_callbacks: the only free-form field trainer_state.json saves and loads.
RECORD_KEY = "UnslothInt8LoRABase"


def local_ranks():
    """Processes that share this host's RAM."""
    for key in ("LOCAL_WORLD_SIZE", "WORLD_SIZE"):
        try:
            count = int(os.environ.get(key, "0") or 0)
        except ValueError:
            continue
        if count > 0:
            return count
    return 1


def plain_ddp_launch():
    """Several ranks were launched and no environment variable asks for FSDP or DeepSpeed. TrainingArguments can
    still ask for one: the first step only decides on a DDP model."""
    try:
        if int(os.environ.get("WORLD_SIZE", "1")) <= 1 or "LOCAL_RANK" not in os.environ:
            return False
    except ValueError:
        return False
    for key in ("ACCELERATE_USE_FSDP", "ACCELERATE_USE_DEEPSPEED"):
        if os.environ.get(key, "").strip().lower() in ("1", "true", "yes", "on"):
            return False
    try:
        from .fsdp2_native import native_fsdp2_requested
        return not native_fsdp2_requested()
    except Exception:
        return False


def ddp_module(wrapped, trainer = None):
    """The DistributedDataParallel around the model the trainer steps, else None."""
    from torch.nn.parallel import DistributedDataParallel

    manager = getattr(trainer, "_context_parallel_manager", None)
    if manager is not None and manager.backend != "ulysses":
        return None
    wrapped = getattr(wrapped, "_orig_mod", wrapped)
    if not isinstance(wrapped, DistributedDataParallel):
        return None
    return wrapped if torch.distributed.get_world_size(wrapped.process_group) > 1 else None


def mode(model):
    from .float8_training import _model_attr
    return _model_attr(model, "_unsloth_int8_lora_ddp", str)


def held(model):
    """Not decided yet, or decided against: enable_fp8_lora converts nothing."""
    return mode(model) in (INT8_LORA_DDP_PENDING, INT8_LORA_DDP_OFF)


def _mark(model, value):
    from .float8_training import _fp8_lora_owner
    for target in (model, _fp8_lora_owner(model)):
        try:
            target._unsloth_int8_lora_ddp = value
        except Exception:
            pass


def stay(
    model,
    why = None,
    everywhere = False,
):
    """Train on the base as it was loaded. `everywhere`: every rank knows `why`, so only the first one prints it."""
    from . import float8_training as f8t

    owner = f8t._fp8_lora_owner(model)
    nf4 = f8t._model_attr(model, "_unsloth_int8_lora_nf4", str) is not None
    _mark(model, INT8_LORA_DDP_OFF)
    if nf4:
        f8t._mark_int8_lora_nf4(model, owner, f8t.INT8_LORA_NF4_OFF)
    for target in (model, owner):
        try:
            target._unsloth_int8_lora_auto = False
        except Exception:
            pass
    if why and (not everywhere or _rank() == 0):
        base = "the 4-bit base keeps its 4-bit kernels" if nf4 else "the LoRA base stays in 16 bit"
        print(f"Unsloth: {base} on every GPU ({why}).")
    f8t._record_engagement(model, f8t.INT8_LORA_RECIPE, 0, detail = {"skipped": "DDP vote"})
    return INT8_LORA_DDP_OFF


def _rank():
    try:
        return int(os.environ.get("RANK", "0") or 0)
    except ValueError:
        return 0


def _reduce(ddp, values, op):
    device = getattr(ddp, "device", None) or next(p.device for p in ddp.parameters())
    votes = torch.tensor(values, dtype = torch.int64, device = device)
    torch.distributed.all_reduce(votes, op = op, group = ddp.process_group)
    return votes.tolist()


def _highest(ddp, values):
    return _reduce(ddp, values, torch.distributed.ReduceOp.MAX)


def _lowest(ddp, values):
    return _reduce(ddp, values, torch.distributed.ReduceOp.MIN)


def _recorded_layers(
    trainer,
    stage = 0,
    stages = 1,
):
    """Layers in int8 when the resumed checkpoint was saved (0: none), else -1. Of this pipeline stage alone when the
    run has as many stages as then."""
    record = getattr(getattr(trainer, "state", None), "stateful_callbacks", None)
    record = record.get(RECORD_KEY) if isinstance(record, dict) else None
    layers = record.get("int8_layers") if isinstance(record, dict) else None
    counts = record.get("stages") if isinstance(record, dict) else None
    if isinstance(counts, list) and len(counts) == stages:
        layers = counts[stage]
    return layers if isinstance(layers, int) and layers >= 0 else -1


def keep_record(trainer):
    """The decision goes into every checkpoint: train() makes a new TrainerState on each call."""
    layers = trainer.__dict__.get("_unsloth_int8_lora_ddp_layers")
    if layers is None:
        return
    record = getattr(getattr(trainer, "state", None), "stateful_callbacks", None)
    if isinstance(record, dict) and RECORD_KEY not in record:
        record[RECORD_KEY] = {"int8_layers": layers}
        counts = trainer.__dict__.get("_unsloth_int8_lora_stage_layers")
        if counts is not None:
            record[RECORD_KEY]["stages"] = counts


def _lora_bases(model):
    return [
        module.base_layer
        for module in model.modules()
        if hasattr(module, "lora_A")
        and isinstance(getattr(module, "base_layer", None), torch.nn.Module)
    ]


def _parts_per_row(trainer):
    """(GPUs that share a row, into how many parts `inputs` still has to be cut): SFT cuts before this step."""
    manager = getattr(trainer, "_context_parallel_manager", None)
    if manager is None:
        return 1, 1
    return manager.size, 1 if manager.in_training_step else manager.size


def _facts(trainer, model, inputs):
    """[not pending, 4-bit, bases, tokens in this rank's batch (-1: unknown), this GPU's token floor]"""
    from . import float8_training as f8t

    if mode(model) != INT8_LORA_DDP_PENDING:
        return [1, 0, 0, -1, 0]
    sharing, parts = _parts_per_row(trainer)
    nf4 = f8t._model_attr(model, "_unsloth_int8_lora_nf4", str) == f8t.INT8_LORA_NF4_PENDING
    if nf4:
        f8t.note_longest_int8_batch(trainer)
        owner = f8t._fp8_lora_owner(model).__dict__
        longest = owner.get("_unsloth_int8_lora_longest")
        if longest is not None:
            owner["_unsloth_int8_lora_longest"] = (longest[0], -(-longest[1] // sharing))
    bases = f8t._nf4_int8_candidates(model, exact = ()) if nf4 else _lora_bases(model)
    if not bases:
        return [1, 0, 0, -1, 0]
    tokens = f8t._micro_batch_tokens(inputs)
    if tokens is not None:
        tokens = -(-tokens // parts)
    device = bases[0].weight.device
    floor = f8t.int8_lora_auto_min_tokens(
        f8t._model_hidden_size(model), f8t._multiprocessor_count(device), None if nf4 else device
    )
    return [0, int(nf4), len(bases), -1 if tokens is None else tokens, floor]


def _agree_on_exact_linears(model, ddp):
    """Each rank measures on its own card which layers rounding would hurt: what one keeps out of int8, all do."""
    from . import float8_training as f8t

    bases = _lora_bases(model)
    try:
        exact = () if f8t._block_swapped_modules(model) else f8t.int8_exact_linears(model)
    except Exception:
        exact = ()
    votes = _highest(ddp, [int(id(base) in exact) for base in bases])
    kept = {id(base) for base, vote in zip(bases, votes) if vote}
    if kept:
        names = {id(module): name for name, module in model.named_modules()}
        f8t._fp8_lora_owner(model).__dict__[f8t._INT8_EXACT] = {i: names[i] for i in kept}


def _shape_of(inputs, tokens):
    """This rank's batch at the longest rank's token count: rows and lengths change from step to step."""
    ids = inputs.get("input_ids") if hasattr(inputs, "get") else None
    rows = int(ids.shape[0]) if isinstance(ids, torch.Tensor) and ids.dim() >= 2 else 1
    rows = max(rows, 1)
    return {"input_ids": torch.empty(rows, -(-tokens // rows), device = "meta")}


def _plan(model, ddp, inputs, nf4, tokens):
    """(ordered bases, how many of them this GPU can hold in int8, memory the step needs, why not all)."""
    from . import float8_training as f8t

    bases = f8t._nf4_int8_candidates(model) if nf4 else _lora_bases(model)
    if f8t._block_swapped_modules(model):
        return bases, 0, None, "layers are offloaded to host RAM"
    wanted = {id(base.weight) for base in bases}
    names = {name for name, p in ddp.module.named_parameters() if id(p) in wanted}
    if not names <= set(getattr(ddp, "parameters_to_ignore", None) or ()):
        # A second train() wraps the model again: DDP takes no weights that wait in host RAM.
        return bases, 0, None, "DDP synchronizes the frozen weights"
    device = bases[0].weight.device
    index = device.index
    if index is None and device.type == "cuda":
        index = torch.cuda.current_device()
    why = f8t._int8_lora_auto_no_room(model, index, from_nf4 = nf4, ranks = local_ranks())
    if why is not None:
        return bases, 0, None, why
    if not nf4:
        return bases, len(bases), None, None
    bases = [base for layer in f8t._nf4_int8_layers(model, bases).values() for base in layer]
    part, reserve, why = f8t._plan_int8_lora_nf4(model, bases, _shape_of(inputs, tokens))
    return bases, len(part), reserve, why


def _same_graph_votes(ddp):
    """Converting compiles the blocks again, which forgets that DDP owns them: block CUDA graphs would stay off. Every
    rank starts the graph votes again, also one that failed to convert, so their schedules stay the same."""
    from . import _block_compile
    if _block_compile._AUTO_DDP:
        _block_compile._auto_ddp_enroll(ddp)


def settle(trainer, ddp, inputs):
    """At the first training step, on every rank of a DDP LoRA run: one decision for all. Every rank reaches each vote,
    whatever failed on it before, so none waits for another."""
    from . import float8_training as f8t

    model = getattr(trainer, "model", None)
    if model is None or not getattr(model, "peft_config", None):
        return None
    recorded = _recorded_layers(trainer)
    try:
        facts = _facts(trainer, model, inputs)
    except Exception:
        facts = [1, 0, 0, -1, 0]
    low = [-value for value in (*facts[1:3], recorded)]
    votes = _highest(ddp, [*facts, recorded, *low])
    not_pending, nf4, count, tokens, floor, saved = votes[:6]
    alike = [nf4, count, saved] == [-value for value in votes[6:]]
    pending = mode(model) == INT8_LORA_DDP_PENDING
    if not_pending or not alike:
        if pending:
            stay(model, "it is not possible on every GPU of this run", everywhere = True)
        return INT8_LORA_DDP_OFF if pending else None

    def _stay(why, everywhere = False):
        trainer.__dict__["_unsloth_int8_lora_ddp_layers"] = 0
        keep_record(trainer)
        return stay(model, why, everywhere)

    if saved == 0:
        return _stay("as in the checkpoint this run resumes", everywhere = True)
    if saved < 0:
        if tokens < 0 and nf4:
            return _stay("the micro-batch size is unknown", everywhere = True)
        # The slowest rank sets the pace of a DDP step, so its batch is the one int8 has to win on.
        if 0 <= tokens < floor:
            return _stay(
                f"{tokens} tokens in the longest micro-batch, below the int8 floor {floor}",
                everywhere = True,
            )
    _agree_on_exact_linears(model, ddp)
    if nf4:
        count = len(f8t._nf4_int8_candidates(model))
        if not count:
            return _stay(None)
    try:
        bases, layers, reserve, why = _plan(model, ddp, inputs, nf4, max(tokens, 1))
    except Exception as error:
        bases, layers, reserve, why = [], 0, None, f"{type(error).__name__}: {error}"
    agreed = _lowest(ddp, [layers])[0]
    if agreed <= 0:
        return _stay(why if layers <= 0 else None)
    if not nf4:
        agreed = count
    elif saved > 0:
        agreed = min(agreed, saved)
    owner = f8t._fp8_lora_owner(model)
    if agreed < count:
        if saved < 0 and f8t._nf4_int8_part_too_short(owner, agreed, count):
            return _stay(
                f"only {agreed} of {count} layers fit in int8, too few for this many steps",
                everywhere = True,
            )
        owner.__dict__["_unsloth_int8_lora_nf4_part"] = frozenset(id(b) for b in bases[:agreed])
        if _rank() == 0:
            print(
                f"Unsloth: {count - agreed} of the {count} 4-bit Linear layers stay 4-bit on every GPU: the one "
                "with the least free memory has no room for more int8 weights."
            )
    if nf4:
        if agreed < layers:
            reserve = max(reserve, f8t._longest_int8_reserve(model, inputs) or 0)
        owner.__dict__["_unsloth_int8_lora_nf4_reserve"] = int(reserve)
        f8t._mark_int8_lora_nf4(model, owner, f8t.INT8_LORA_NF4_ON)
    _mark(model, INT8_LORA_DDP_ON)
    failure, converted = None, ()
    try:
        converted = f8t.enable_fp8_lora(model, f8t.INT8_LORA_RECIPE)
    except Exception as error:
        failure = f"converting failed: {type(error).__name__}: {error}"
    _same_graph_votes(ddp)
    done, least, most = _lowest(ddp, [int(failure is None), len(converted), -len(converted)])
    if done and least == -most:
        if not converted:
            return _stay(None)
        trainer.__dict__["_unsloth_int8_lora_ddp_layers"] = agreed
        keep_record(trainer)
        return INT8_LORA_DDP_ON
    f8t._undo_int8_lora_conversion(model, owner, failure or "another GPU could not convert")
    return _stay(failure)
