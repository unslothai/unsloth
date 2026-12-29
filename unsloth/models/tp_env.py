# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Applies tensor / pipeline parallelism from the environment: split, then tp, then native FSDP2 or DDP-style dp."""

from __future__ import annotations

import functools
import inspect
import os

import torch

__all__ = [
    "TPEnvLayout",
    "env_layout",
    "env_hint",
    "install_tensor_parallel_env_trainer_init",
    "tensor_parallel_env_load",
    "tensor_parallel_env_peft",
    "tensor_parallel_env_trainer_pre",
]

_UNSET = object()
_LAYOUT = _UNSET
_LAYOUT_SIGNATURE = None  # parallel_env.layout_signature() when _LAYOUT was read
_DEPTH = {"load": 0, "peft": 0, "swap": 0}
_DDP_MESH = "_unsloth_tp_ddp_mesh"


from ..parallel_env import PP_SCHEDULES as _PP_SCHEDULES  # noqa: F401  (old import path)
from ..parallel_env import ParallelLayout as TPEnvLayout
from ..parallel_env import _int_env  # noqa: F401
from ..parallel_env import layout_signature as _layout_signature
from ..parallel_env import read_layout as _read_layout


def env_layout():
    global _LAYOUT, _LAYOUT_SIGNATURE
    if _LAYOUT is _UNSET:
        layout = _read_layout()
        _LAYOUT_SIGNATURE = _layout_signature()
        _LAYOUT = layout
    return _LAYOUT


def _reset_env_layout():
    global _LAYOUT, _LAYOUT_SIGNATURE
    _LAYOUT = _UNSET
    _LAYOUT_SIGNATURE = None


def env_hint():
    try:
        layout = _LAYOUT if _LAYOUT is not _UNSET else None
    except Exception:
        layout = None
    if layout is None:
        return ""
    if layout.pp > 1:
        what = "Pipeline parallelism" + (" x tensor parallelism" if layout.tp > 1 else "")
        return (
            f" ({what} came from {layout.env_vars}: unset {'them' if layout.tp > 1 else 'it'} to run this "
            "script with DDP or UNSLOTH_FSDP2=1.)"
        )
    return (
        f" (Tensor parallelism came from UNSLOTH_TP_SIZE={layout.tp}: unset it to run this script with "
        "DDP or UNSLOTH_FSDP2=1.)"
    )


def _reraise_with_hint(exc):
    hint = env_hint()
    if hint and hint not in str(exc):
        try:
            new = type(exc)(f"{exc}{hint}")
        except Exception:
            raise exc
        raise new from exc
    raise exc


def _rank0():
    import torch.distributed as dist
    return not dist.is_initialized() or dist.get_rank() == 0


_REFUSED_LOAD_FLAGS = (
    ("fast_inference", "vLLM (fast_inference = True)"),
    (
        "load_in_8bit",
        "8-bit weights from bitsandbytes (load_in_8bit = True; load in 4-bit or 16-bit)",
    ),
)
# load_in_8bit = "int8" arrives as float8_training = "int8_lora" (onthefly_quant), not as load_in_8bit.
_USE_INT8 = '8-bit weights from bitsandbytes (load_in_8bit = True; use load_in_8bit = "int8", 4-bit or 16-bit)'
# Tensor parallel cannot cut torchao's Float8Tensor; pipeline stages keep each one whole.
_REFUSED_TP_LOAD_FLAGS = (
    (
        "load_in_fp8",
        "fp8 weights made while loading (load_in_fp8; use a model stored in FP8, without load_in_fp8)",
    ),
)
_REFUSED_EP_LOAD_FLAGS = (
    ("load_in_8bit", _USE_INT8),
    ("float8_training", "fp8 training (float8_training; UNSLOTH_FSDP2=1 trains it data parallel)"),
)
_REFUSED_PIPELINE_LOAD_FLAGS = (
    # Refused again at Trainer init ("pp x precision"); here before any shard is read.
    ("float8_training", "fp8 training (float8_training; UNSLOTH_FSDP2=1 trains it data parallel)"),
    ("qat_scheme", "QAT (qat_scheme)"),
)
_REFUSED_SHARDED_PIPELINE_LOAD_FLAGS = (
    (
        "full_finetuning",
        "full finetuning over FSDP2 replicas of a stage (full_finetuning = True; run pp alone, with tp or with DDP "
        "replicas, or UNSLOTH_FSDP2=1 without pp)",
    ),
)


def _int8_training(values):
    from .float8_training import INT8_TRAINING_NAMES
    asked = values.get("float8_training")
    return isinstance(asked, str) and asked.strip().lower() in INT8_TRAINING_NAMES


def _int8_lora(values):
    from .float8_training import is_int8_lora_recipe
    asked = values.get("float8_training")
    return isinstance(asked, str) and is_int8_lora_recipe(asked)


_INT8_LORA = 'the int8 base (load_in_8bit = "int8"; load in 4-bit or 16-bit)'


def _refused_flags(flags, values):
    return [
        _INT8_LORA if key == "float8_training" and _int8_lora(values) else what
        for key, what in flags
        if values.get(key)
    ]


def _refused_under_ep(values):
    """Expert parallel without tensor parallel: the int8 base converts the linear layers around the experts."""
    flags = _REFUSED_EP_LOAD_FLAGS[:1] if _int8_lora(values) else _REFUSED_EP_LOAD_FLAGS
    return _refused_flags(flags, values)


def _bound(fn, args, kwargs):
    try:
        signature = inspect.signature(fn)
        bound = signature.bind_partial(*args, **kwargs)
    except (TypeError, ValueError):
        return dict(kwargs)
    values = dict(bound.arguments)
    for name, param in signature.parameters.items():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            values.update(values.pop(name, None) or {})
    return values


def _four_bit(values, fn):
    if values.get("quantization_config") is not None:
        return True
    if "load_in_4bit" in values:
        return bool(values["load_in_4bit"])
    if values.get("load_in_16bit"):
        return False
    try:
        default = inspect.signature(fn).parameters["load_in_4bit"].default
    except (KeyError, TypeError, ValueError):
        return False
    return default is True


def tensor_parallel_env_load(fn):
    @functools.wraps(fn)
    def from_pretrained(*args, **kwargs):
        if not _DEPTH["load"] and os.environ.get("UNSLOTH_PARALLEL", "").strip().lower() == "auto":
            # Before UNSLOTH_EP_SIZE is read below: auto may pick expert parallel.
            from ..parallel_auto import resolve_for_load
            resolve_for_load(fn, args, kwargs)
        if not _DEPTH["load"]:
            from . import layout_offload

            values = _bound(fn, args, kwargs)
            # Under vLLM the loader itself refuses a count and turns "auto" off, as on one GPU.
            request = None if values.get("fast_inference") else layout_offload.take(kwargs)
            if values.get("full_finetuning"):
                request = layout_offload.refuse_trained_layers(request)
            if request is not None:
                # The layout cuts the model first; the layers it leaves on this rank are swapped after that.
                seq_len = values.get("max_seq_length")
                with layout_offload.stage_loading(request, seq_len) as entry:
                    out = from_pretrained(*args, **kwargs)
                if entry[2] is not None:
                    entry[2].install(_model_of(out))
                else:
                    layout_offload.note(_model_of(out), request)
                return out
        layout = env_layout()
        if layout is None and not _DEPTH["load"]:
            from .ep_native import ep_env_size
            if ep_env_size() > 1:
                from .ep_native import (
                    ep_env_load,
                    ep_refuse_fast_inference,
                    ep_refuse_per_expert_lists,
                )

                from .tp_native import refuse_hf_distributed_kwargs

                values = _bound(fn, args, kwargs)
                ep_refuse_fast_inference(values, _four_bit(values, fn))
                refused = _refused_under_ep(values)
                if refused:
                    raise NotImplementedError(
                        f"Unsloth: UNSLOTH_EP_SIZE={ep_env_size()} (expert parallel) does not support "
                        + "; ".join(refused)
                        + ". Unset UNSLOTH_EP_SIZE (or ep in UNSLOTH_PARALLEL) to run this script with DDP "
                        "or UNSLOTH_FSDP2=1."
                    )
                # Checked for every branch, whole QAT loads included: apply_expert_parallel shards the model later.
                refuse_hf_distributed_kwargs(values, "expert parallel", "apply_expert_parallel")
                sharded = values.get("qat_scheme") is None and not values.get("fast_inference")
                _DEPTH["load"] += 1
                try:
                    loaded = ep_env_load(fn, args, kwargs, sharded)
                finally:
                    _DEPTH["load"] -= 1
                # Refuse now, not at get_peft_model: a load_in_4bit gpt-oss has per-expert Linear4bit lists.
                ep_refuse_per_expert_lists(loaded[0] if isinstance(loaded, tuple) else loaded)
                model = _model_of(loaded)
                if model is not None and _is_adapter(values) and _holds_unapplied_shards(model):
                    # No get_peft_model follows an adapter reload: shard now, or its first forward is refused.
                    from .ep_native import ep_env_apply
                    ep_env_apply(model)
                return loaded
        if layout is None or _DEPTH["load"]:
            return fn(*args, **kwargs)
        values = _bound(fn, args, kwargs)
        int8_stages = False
        other = ("full_finetuning", "qat_scheme", "fast_inference")
        if layout.pp > 1 and _int8_lora(values) and not any(values.get(k) for k in other):
            from . import int8_lora_stage
            int8_stages = int8_lora_stage.plain_pipeline_launch()
            if int8_stages:  # a 16-bit load; each stage converts its own layers at the first step
                from .float8_training import refuse_int8_lora_of_quantized

                refuse_int8_lora_of_quantized(
                    _four_bit(values, fn), values.get("load_in_8bit"), values.get("load_in_fp8")
                )
                kwargs = {**kwargs, "float8_training": None}
                values = _bound(fn, args, kwargs)
        what = (
            "tensor parallel"
            if layout.pp == 1
            else ("pipeline parallel" + (" x tensor parallel" if layout.tp > 1 else ""))
        )
        unset = " / ".join(var.split("=")[0] for var in layout.env_vars.split())
        vllm_tp = bool(values.get("fast_inference")) and layout.tp > 1
        if vllm_tp:
            from .tp_vllm import vllm_tp_fast_inference_problem
            vllm_problem = vllm_tp_fast_inference_problem(layout, values, _four_bit(values, fn))
            vllm_tp = vllm_problem is None
        refused = [
            _USE_INT8 if key == "load_in_8bit" and layout.pp == 1 else what_
            for key, what_ in _REFUSED_LOAD_FLAGS
            + (_REFUSED_TP_LOAD_FLAGS if layout.tp > 1 else ())
            if values.get(key) and not (key == "fast_inference" and vllm_tp)
        ]
        if values.get("fast_inference") and not vllm_tp and layout.tp > 1:
            refused = [
                vllm_problem if what_ == "vLLM (fast_inference = True)" else what_
                for what_ in refused
            ]
        if layout.tp > 1 and values.get("full_finetuning") and _int8_training(values):
            refused.append(
                "INT8 full finetuning (float8_training = 'int8'; use float8_training = True, or INT8 with LoRA)"
            )
        if layout.pp > 1:
            flags = _REFUSED_PIPELINE_LOAD_FLAGS
            if layout.fsdp2 and layout.dp > 1:
                flags += _REFUSED_SHARDED_PIPELINE_LOAD_FLAGS
            refused += _refused_flags(flags, values)
        if refused:
            raise NotImplementedError(
                f"Unsloth: {layout.env_vars} ({what}) does not support "
                + "; ".join(refused)
                + f". Unset {unset} to run this script with DDP or UNSLOTH_FSDP2=1."
            )
        from .tp_native import refuse_hf_distributed_kwargs

        # Every branch below (whole load included): Unsloth splits / shards the model after the load.
        refuse_hf_distributed_kwargs(
            values, what, "apply_tensor_parallel" if layout.tp > 1 else "apply_pipeline_parallel"
        )
        from .fsdp2_load import fsdp2_sharded_load_requested

        if fsdp2_sharded_load_requested():
            # Its per-rank shard reads know nothing of the tp / pp mesh.
            raise NotImplementedError(
                f"Unsloth: {layout.env_vars} ({what}) does not support "
                "UNSLOTH_FSDP2_SHARDED_LOAD=1. Unset UNSLOTH_FSDP2_SHARDED_LOAD"
                + (
                    "; tensor parallel already loads 16-bit weights sharded."
                    if layout.pp == 1
                    else "."
                )
            )
        if layout.tp == 1:
            # Pipeline parallel alone splits at the Trainer; a model larger than the GPU reads only this rank's stages.
            layout.mesh()
            _DEPTH["load"] += 1
            try:
                if _is_adapter(values) or values.get("qat_scheme") is not None:
                    out = fn(*args, **kwargs)
                else:
                    from .pp_load import _pipeline_loading
                    from .pp_native import PPConfig

                    v = getattr(layout, "stages_per_rank", None)
                    with _pipeline_loading(
                        lambda: layout.pp_mesh,
                        layout.schedule,
                        None if v is None else PPConfig(stages_per_rank = v),
                        auto = True,
                    ):
                        out = fn(*args, **kwargs)
            finally:
                _DEPTH["load"] -= 1
            if int8_stages:
                int8_lora_stage.ask(out[0] if isinstance(out, tuple) else out)
            return _check_pipeline_model(out, layout)
        mesh = layout.tp_mesh
        from .ep_native import ep_env_size

        if ep_env_size() > 1 and layout.pp == 1:
            return _ep_tp_load(fn, args, kwargs, values, layout)
        _DEPTH["load"] += 1
        try:
            # QAT swaps the loaded Linears for torchao FakeQuantizedLinear copies: load in full, shard later.
            qat = values.get("qat_scheme") is not None
            # vLLM's shards back the training model, so it loads in full.
            if not layout.sharded_loading or _is_adapter(values) or qat or vllm_tp:
                out = fn(*args, **kwargs)
                return _check_pipeline_model(out, layout) if layout.pp > 1 else out
            from .tp_native import (
                HFDistributedKwargsError,
                _load_gguf_slices,
                _sharded_from_pretrained,
                _tp_load_quantizing,
            )

            try:
                # Quantizing on load keeps the full load unless its 4-bit form does not fit the GPU.
                four_bit = _four_bit(values, fn)
                # Full finetuning trains the embedding, so it must stay on the GPU.
                host_embed = not values.get("full_finetuning")
                with _sharded_from_pretrained(
                    {
                        "mesh": mesh,
                        "plan": None,
                        "gguf_chunks": _load_gguf_slices,
                        "prequantized_only": four_bit,
                        "quantize_on_load": _tp_load_quantizing,
                        "quantize_on_load_auto": True,
                        "materialize_kwargs": {"host_embed": host_embed},
                    }
                ) as state:
                    out = fn(*args, **kwargs)
            except HFDistributedKwargsError:
                raise  # a whole load would forward the same kwarg to transformers
            except ValueError as exc:
                if not str(exc).startswith("Unsloth:") or "sharded loading" not in str(exc):
                    raise
                if _rank0():
                    print(f"{exc} Loading in full on every rank instead; get_peft_model shards it.")
                out = fn(*args, **kwargs)
                return _check_pipeline_model(out, layout) if layout.pp > 1 else out
            if not state["models"] and not four_bit and _rank0():
                print(
                    "Unsloth: UNSLOTH_TP_SIZE: this loader did not go through transformers from_pretrained; "
                    "the model loaded in full and is sharded at get_peft_model."
                )
            return out
        finally:
            _DEPTH["load"] -= 1

    from_pretrained._unsloth_tp_env = True
    return _marks_world_save(from_pretrained)


def _ep_tp_load(fn, args, kwargs, values, layout):
    """from_pretrained under ep=N,tp=M: each rank reads its 1 / (N x M) of the routed experts; the rest loads whole."""
    from .ep_native import (
        ep_env_load,
        ep_refuse_fast_inference,
        ep_refuse_per_expert_lists,
    )

    ep_refuse_fast_inference(values, _four_bit(values, fn))
    refused = _refused_flags(_REFUSED_EP_LOAD_FLAGS, values)
    if refused:
        raise NotImplementedError(
            f"Unsloth: {layout.env_vars} with expert parallel (ep) does not support "
            + "; ".join(refused)
            + "."
        )
    _DEPTH["load"] += 1
    try:
        out = ep_env_load(fn, args, kwargs, values.get("qat_scheme") is None)
    finally:
        _DEPTH["load"] -= 1
    ep_refuse_per_expert_lists(out[0] if isinstance(out, tuple) else out)
    model = _model_of(out)
    if model is not None and _is_adapter(values) and _holds_unapplied_shards(model):
        _apply(model, layout)  # no get_peft_model follows a reload
    return out


def _check_pipeline_model(out, layout):
    model = _model_of(out)
    if model is None or layout.pp == 1 or _is_peft_adapter_model(model):
        return out
    from .pp_native import check_pipeline_model

    try:
        check_pipeline_model(model)
    except (ValueError, RuntimeError, NotImplementedError) as exc:
        _reraise_with_hint(exc)
    return out


def _is_peft_adapter_model(model):
    return hasattr(model, "peft_config") and bool(getattr(model, "peft_config", None))


def _marks_world_save(from_pretrained):
    @functools.wraps(from_pretrained)
    def wrapper(*args, **kwargs):
        out = from_pretrained(*args, **kwargs)
        return out if env_layout() is None else _mark_world_save(out)

    return wrapper


def _mark_world_save(out):
    """The tokenizer / processor of a tensor parallel run saves once per world (rank 0 writes)."""
    if isinstance(out, (tuple, list)) and len(out) > 1 and hasattr(out[1], "__dict__"):
        from .tp_replica import mark_world_save
        try:
            mark_world_save(out[1])
        except Exception:
            pass
    return out


def _is_adapter(values):
    name = values.get("model_name", values.get("pretrained_model_name_or_path"))
    if not isinstance(name, str):
        return False
    if os.path.isdir(name):
        return os.path.isfile(os.path.join(name, "adapter_config.json"))
    if os.path.exists(name) or name.count("/") != 1:
        return False
    try:
        from huggingface_hub import file_exists
        return bool(file_exists(name, "adapter_config.json", token = values.get("token")))
    except Exception:
        return False


def _holds_unapplied_shards(model):
    from .tp_native import _holds_unapplied_shards as holds
    return holds(model)


def _model_of(out):
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.nn.Module):
        return out[0]
    return out if isinstance(out, torch.nn.Module) else None


def _tensor_parallel_model(model):
    from .tp_native import is_tensor_parallel
    return is_tensor_parallel(model)


def _enable_shard_kernels(model):
    """The fp8 / int8 LoRA base a load asked for, and the int8 codes of packed GGUF blocks, on each rank's shards."""
    from .float8_training import _fp8_lora_request, enable_fp8_lora
    from .tp_native import _is_gguf_linear

    if _fp8_lora_request(model) is not None or any(_is_gguf_linear(m) for m in model.modules()):
        enable_fp8_lora(model)


def _apply(model, layout):
    from .tp_native import apply_tensor_parallel, is_tensor_parallel

    if is_tensor_parallel(model):
        return model
    from .ep_native import ep_env_apply, ep_env_group, ep_env_size

    ep = ep_env_group() if ep_env_size() > 1 and layout.pp == 1 else 0
    try:
        if not ep:
            out = apply_tensor_parallel(model, layout.tp_mesh)
            if not _DEPTH["swap"]:  # else once offload_layers took its layers, which get no codes
                _enable_shard_kernels(model)
            return out
        from .tp_native import TPConfig

        apply_tensor_parallel(model, layout.tp_mesh, config = TPConfig(expert_parallel = ep))
        return ep_env_apply(model)
    except (ValueError, RuntimeError, NotImplementedError) as exc:
        _reraise_with_hint(exc)


def tensor_parallel_env_peft(fn):
    @functools.wraps(fn)
    def get_peft_model(*args, **kwargs):
        if not _DEPTH["peft"]:
            from . import layout_offload

            base = _bound(fn, args, kwargs).get("model")
            request = layout_offload.take(kwargs) or layout_offload.asked(base)
            if request is not None:
                layout_offload.forget(base)
                _DEPTH["swap"] += 1
                try:
                    out = get_peft_model(*args, **kwargs)
                finally:
                    _DEPTH["swap"] -= 1
                model = _model_of(out)
                layout_offload.note(model, request)
                if layout_offload.layout_cuts() in ("tp", "ep"):
                    layout_offload.install(model)
                if model is not None and _tensor_parallel_model(model):
                    _enable_shard_kernels(model)
                return out
        layout = env_layout()
        if layout is None and not _DEPTH["peft"]:
            from .ep_native import ep_env_apply, ep_env_size
            if ep_env_size() > 1:
                _DEPTH["peft"] += 1
                try:
                    out = fn(*args, **kwargs)
                finally:
                    _DEPTH["peft"] -= 1
                model = _model_of(out)
                if model is not None:
                    ep_env_apply(model)
                return out
        if layout is None or _DEPTH["peft"] or layout.tp == 1 or layout.pp > 1:
            # Under UNSLOTH_PP_SIZE tensor parallel comes after the split, at the Trainer.
            return fn(*args, **kwargs)
        _DEPTH["peft"] += 1
        try:
            out = fn(*args, **kwargs)
        finally:
            _DEPTH["peft"] -= 1
        model = _model_of(out)
        if model is not None:
            _apply(model, layout)
        return out

    get_peft_model._unsloth_tp_env = True
    return get_peft_model


def _levels(model):
    from .tp_native import _tp_chain
    try:
        return _tp_chain(model)
    except Exception:
        return [model]


def parallel_env_requested():
    return any(
        str(os.environ.get(name, "")).strip() not in ("", "1")
        for name in ("UNSLOTH_TP_SIZE", "UNSLOTH_PP_SIZE", "UNSLOTH_CP_SIZE", "UNSLOTH_EP_SIZE")
    )


def install_tensor_parallel_env_trainer_init():
    """Installed at import: loads inside model_init would otherwise train without tensor / pipeline parallel."""
    if not parallel_env_requested():
        return False
    from transformers import Trainer

    from ._utils import patch_gradient_accumulation_fix

    patch_gradient_accumulation_fix(Trainer)
    return True


def tensor_parallel_env_trainer_pre(model):
    """Must run in Trainer.__init__ before anything else touches the model."""
    layout = env_layout()
    if layout is None or not isinstance(model, torch.nn.Module):
        return layout
    if layout.pp > 1:
        from .pp_env import pipeline_parallel_env_apply

        pipeline_parallel_env_apply(
            model, layout
        )  # also the DDP-style dp start (broadcast, stage.ddp_mesh)
        if layout.tp > 1:
            _apply(model, layout)
            if layout.grad_size > 1 and not layout.fsdp2:
                for level in _levels(model):
                    level.__dict__[_DDP_MESH] = layout.dp_mesh
        return layout
    _apply(model, layout)
    if layout.grad_size > 1 and not layout.fsdp2:
        levels = _levels(model)
        if not any(level.__dict__.get(_DDP_MESH) is not None for level in levels):
            dp_mesh = layout.dp_mesh
            _broadcast_trainable(model, dp_mesh)
            for level in levels:
                level.__dict__[_DDP_MESH] = dp_mesh
    return layout


def split_before_forward(model, arguments):
    """Collective: all ranks call it. Skips a brought LoRA or optimizer: they hold or replace the weights as loaded."""
    if (
        not isinstance(model, torch.nn.Module)
        or arguments.get("peft_config") is not None
        or arguments.get("optimizer_cls_and_kwargs") is not None
        or any(x is not None for x in arguments.get("optimizers") or ())
        or not _holds_unapplied_shards(model)
    ):
        return
    layout = env_layout()
    if layout is None:
        from .ep_native import ep_env_apply
        ep_env_apply(model)
    elif layout.tp > 1 and layout.pp == 1:
        _apply(model, layout)


def _broadcast_trainable(model, dp_mesh):
    """As DDP does at start: every dp replica begins from dp rank 0's trainable weights."""
    import torch.distributed as dist

    from .tp_native import _collective

    group = dp_mesh.get_group()
    src = dist.get_global_rank(group, 0)
    with torch.no_grad():
        for p in model.parameters():
            if (
                p.requires_grad and getattr(p, "_unsloth_ep", None) is None
            ):  # ep_native synced those
                local = getattr(p, "_local_tensor", p.data)
                work = (
                    local if local.is_contiguous() else local.contiguous()
                )  # NCCL takes dense tensors
                _collective(work, group, lambda t: dist.broadcast(t, src = src, group = group))
                if work is not local:
                    local.copy_(work)


def fsdp2_dp_mesh(model):
    """The dp mesh native FSDP2 shards a tensor parallel model over under UNSLOTH_TP_SIZE + UNSLOTH_FSDP2=1."""
    layout = _LAYOUT if _LAYOUT is not _UNSET else None
    if (
        layout is None
        or layout.grad_size == 1
        or not layout.fsdp2
        or not isinstance(model, torch.nn.Module)
    ):
        return None
    from .pp_native import is_pipeline_parallel
    from .tp_native import is_tensor_parallel

    return layout.dp_mesh if is_tensor_parallel(model) or is_pipeline_parallel(model) else None


def fsdp2_has_no_dp_dimension():
    layout = _LAYOUT if _LAYOUT is not _UNSET else None
    return layout is not None and layout.grad_size == 1
