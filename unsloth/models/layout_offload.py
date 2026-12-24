# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""offload_layers (block swap) under the layouts that cut the model: tensor, pipeline and expert parallel, native FSDP2.

The swapper keeps a layer's frozen weights in host RAM behind empty placeholders. A layout cuts those same weights, so
it goes first and the swap second: from_pretrained / get_peft_model under such a launch only note what was asked
(`take`, `note`), and `install` runs after the last cut:
- tensor / expert parallel: at the end of get_peft_model; each rank swaps its own shard or its own experts;
- pipeline parallel: in Trainer.__init__ after the split; offload_layers = N names the same N layers one process
  would swap, and each stage swaps those it owns ("auto": each stage plans for itself);
- native FSDP2: `fsdp2_config` hands the count to FSDP2's own CPU offload, which keeps one copy of the frozen weights
  over all ranks in host RAM; composed with tensor / pipeline parallel (frozen weights not sharded by FSDP2) the
  swapper runs after shard_model.
Data and context parallel do not cut the model: they swap at load as one process does (models/_utils.py)."""

from __future__ import annotations

import dataclasses
import os

import torch

__all__ = [
    "asked",
    "forget",
    "fsdp2_config",
    "install",
    "installed",
    "layout_cuts",
    "note",
    "refuse_swapped",
    "take",
]

_ASKED = "_unsloth_offload_layers_asked"  # on the model until installed: (count or "auto", prefetch depth)
# On the model once this module installed the swap: shard_model and the Trainer checks accept that swap.
INSTALLED = "_unsloth_offload_layers_layout"
_KEYS = ("offload_layers", "block_swap_layers")


def _native_fsdp2():
    from ..fsdp2_launch import unsloth_fsdp2_native_requested
    return unsloth_fsdp2_native_requested()


def layout_cuts():
    """ "tp", "pp", "ep" or "fsdp2": what cuts the model last under this launch; None when nothing does."""
    from .ep_native import ep_env_size
    from .tp_env import env_layout

    layout = env_layout()
    if _native_fsdp2():
        return "fsdp2"
    if layout is not None and layout.pp > 1:
        return "pp"
    if layout is not None and layout.tp > 1:
        return "tp"
    return "ep" if ep_env_size() > 1 else None


def take(kwargs):
    """Removes offload_layers (or its old name) from a from_pretrained / get_peft_model call's `kwargs` when the
    launch's layout cuts the model. Returns (count or "auto", prefetch depth), or None when nothing was asked."""
    if not any(kwargs.get(key) for key in _KEYS) or not torch.cuda.is_available():
        return (
            None  # on the CPU every layer is in host RAM already: the load says so and ignores it
        )
    if layout_cuts() is None:
        return None
    from ._utils import legacy_offload_layers, planned_prefetch_depth, prefetch_depth_arg

    count = legacy_offload_layers(kwargs, kwargs.pop("offload_layers", None))
    if "prefetch_depth" in kwargs:
        depth = prefetch_depth_arg(kwargs)
    else:
        depth = planned_prefetch_depth(kwargs.get("device_map_planner_kwargs"))
    return (count, depth) if count else None


def note(model, request):
    if request is not None and isinstance(model, torch.nn.Module):
        model.__dict__[_ASKED] = request


def asked(model):
    """The noted request that no swap serves yet."""
    if not isinstance(model, torch.nn.Module):
        return None
    return next((m.__dict__[_ASKED] for m in model.modules() if m.__dict__.get(_ASKED)), None)


def forget(model):
    for m in model.modules() if isinstance(model, torch.nn.Module) else ():
        m.__dict__.pop(_ASKED, None)


def _rank0():
    import torch.distributed as dist
    return not dist.is_initialized() or dist.get_rank() == 0


def fsdp2_config(model, config):
    """`config` with the noted request as FSDP2's CPU offload: the same number of decoder blocks, or its own "auto".
    An UNSLOTH_FSDP2_CPU_OFFLOAD* setting wins. Models tensor / pipeline parallel cut keep the note for `install`."""
    request = asked(model)
    if request is None:
        return config
    from .pp_native import pipeline_stage_of
    from .tp_native import is_tensor_parallel

    if (
        pipeline_stage_of(model) is not None
        or is_tensor_parallel(model)
        or os.environ.get("UNSLOTH_FSDP2_OFFLOAD_LAYERS", "").strip().lower() == "swap"
    ):
        # The swapper needs whole frozen weights on this rank, which FSDP2 then leaves alone.
        return dataclasses.replace(config, shard_frozen = False)
    forget(model)
    if config.cpu_offload:
        return config
    return dataclasses.replace(config, cpu_offload = True, cpu_offload_units = request[0])


def _own_layers(layers, count):
    """The layers `count` names in the whole model that this pipeline stage owns."""
    from unsloth_zoo.block_swap import swap_indices

    from ._utils import _pipeline_stand_in

    return [
        i for i in swap_indices(len(layers), count, "spread") if not _pipeline_stand_in(layers[i])
    ]


def install(model):
    """Swaps this rank's part of the noted request; no collective, so ranks may plan different counts."""
    request = asked(model)
    if request is None:
        return None
    forget(model)
    from . import _utils
    from .pp_native import _gradient_checkpointing_on

    count, depth = request
    if _utils.BlockSwap is None:
        _utils._check_block_swap(model)
    if not _gradient_checkpointing_on(model):
        raise ValueError(
            "Unsloth: offload_layers needs use_gradient_checkpointing. Without it every swapped block stays on the "
            "card until backward, so there is nothing to save."
        )
    if count == "auto":
        # The Trainer grows an automatic plan for its real batch on each rank alone, as under DDP.
        _utils.mark_auto_offload_for_ddp(model, True)
    else:
        count = _own_layers(_utils.find_decoder_layers(model), count)
        if not count:
            return None
        _utils._check_block_swap(model)
        swapper = _utils._attach_block_swap(model, count, depth)
        model.__dict__[INSTALLED] = True
        return _report(model, swapper)
    swapper = _utils.install_block_swap(model, "auto", prefetch_depth = depth)
    model.__dict__[INSTALLED] = True
    return _report(model, swapper)


def _report(model, swapper):
    if swapper is not None and getattr(swapper, "indices", None) and _rank0():
        print(
            f"Unsloth: offload_layers keeps {len(swapper.indices)} decoder layers of this rank's part of the model "
            f"in host RAM ({swapper.host_bytes() / 2**30:.2f} GiB per rank)."
        )
    return swapper


def refuse_swapped(model, what):
    """Before `what` cuts a model whose layers a call that did not know of it already swapped. An "auto" plan counts
    even where it swapped nothing, so every rank refuses alike."""
    from ..parallel_capabilities import _block_swap
    if _block_swap(model) and not installed(model) and asked(model) is None:
        raise NotImplementedError(
            f"Unsloth: {what} cannot cut a model whose layers offload_layers (block swap) already moved to host RAM: "
            "a swapped layer is an empty placeholder. Set UNSLOTH_PARALLEL before from_pretrained, which then swaps "
            "after the cut, or load with offload_layers = 0."
        )


def installed(model):
    return isinstance(model, torch.nn.Module) and any(
        m.__dict__.get(INSTALLED) for m in model.modules()
    )
