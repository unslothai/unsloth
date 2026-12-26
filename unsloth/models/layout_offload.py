# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""offload_layers (block swap) under the layouts that cut the model: tensor, pipeline and expert parallel, native FSDP2.

The swapper keeps a layer's frozen weights in host RAM behind empty placeholders. A layout cuts those same weights, so
it goes first and the swap second: from_pretrained / get_peft_model under such a launch only note what was asked
(`take`, `note`), and `install` runs after the last cut:
- tensor / expert parallel: at the end of get_peft_model; each rank swaps its own shard or its own experts;
- pipeline parallel: in Trainer.__init__ after the split; offload_layers = N names the same N layers one process
  would swap, and each stage swaps those it owns ("auto": each stage plans for itself). A checkpoint larger than the
  GPU is read per stage (models/pp_load.py), and then `StageHost` puts those layers in host RAM as they are read, so a
  stage may be larger than its GPU too (not with FSDP2, which shards the loaded stage before the swap);
- native FSDP2: it shards the trained weights only, and each rank swaps its whole frozen layers after shard_model. On
  2x RTX 3090 (2.6B parameters, 16 of 32 layers) that took 0.87 s per step and 3.5 GB, FSDP2's own CPU offload 2.06 s
  and 6.4 GB. Its own offload, which also moves trained weights and keeps one host copy over all ranks, still takes the
  count when nothing is frozen, when a rank does not hold the frozen weights or when host RAM is short (`fsdp2_config`).
Data and context parallel do not cut the model: they swap at load as one process does (models/_utils.py)."""

from __future__ import annotations

import contextlib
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
    if not count:
        return None
    _check_zoo_keeps_shards()
    return count, depth


def refuse_trained_layers(request):
    """full_finetuning = True: only FSDP2's own CPU offload moves trained weights, the swap would freeze them. Raises
    for a count; "auto" keeps every layer on the GPU, as on one GPU."""
    if request is None:
        return None
    from ._utils import refuse_block_swap_load
    from .tp_env import env_layout

    layout = env_layout()
    if layout_cuts() == "fsdp2" and (layout is None or layout.tp * layout.pp == 1):
        return request
    refuse_block_swap_load(
        request[0], "streams frozen layers only, and full_finetuning = True trains them all."
    )
    return None


def _check_zoo_keeps_shards():
    """unsloth_zoo 2026.12.13 and older lose a tensor parallel shard when Trainer.train() moves the model."""
    from .tp_env import env_layout

    layout = env_layout()
    if layout is None or layout.tp <= 1:
        return
    from unsloth_zoo import block_swap

    if not hasattr(block_swap, "_KeepShards"):
        raise ImportError(
            "Unsloth: offload_layers with tensor parallel needs a newer unsloth_zoo. Run "
            "`pip install --upgrade unsloth_zoo`, or load with offload_layers = 0."
        )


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


def _can_swap_frozen(model, count, config):
    """Whether this rank can swap `count` layers itself: whole frozen weights on its GPU, room for them in RAM, and a
    dtype FSDP2 leaves unsharded."""
    from . import _utils
    from . import fsdp2_native as native
    from .fsdp2_load import has_preloaded_shards

    layers = list(_utils.find_decoder_layers(model) or ())
    frozen = [
        [p for n, p in layer.named_parameters() if not p.requires_grad and "lora_" not in n]
        for layer in layers
    ]
    if not layers or not all(frozen) or has_preloaded_shards(model):
        return False
    if not native._supports_ignored_params(native._fsdp_api()[2]):
        return False
    dtype = native._resolve_param_dtype(model, config)
    if native._frozen_dtype_mismatch(model, dtype) and not native._fit_gathers_as_stored(
        model, config, dtype
    ):
        return False
    if any(p.device.type != "cuda" for ps in frozen for p in ps):
        return False
    budget = StageHost._budget()
    if count == "auto" or budget is None:
        return True
    return max(sum(p.nbytes for p in ps) for ps in frozen) * min(int(count), len(layers)) <= budget


def fsdp2_config(model, config, agree):
    """`config` for the noted request: frozen weights stay out of FSDP2 and `install` swaps them, or (see the top of
    this file) FSDP2's own CPU offload takes the same number of decoder blocks, or its own "auto". An
    UNSLOTH_FSDP2_CPU_OFFLOAD* setting wins. agree(flag): True when it holds on every rank."""
    request = asked(model)
    if request is None:
        return config
    from .pp_native import pipeline_stage_of
    from .tp_native import is_tensor_parallel

    if pipeline_stage_of(model) is not None or is_tensor_parallel(model):
        return dataclasses.replace(config, shard_frozen = False)
    if config.cpu_offload:
        forget(model)
        return config
    swap = config.shard_frozen is not True and _can_swap_frozen(model, request[0], config)
    if agree(swap):
        return dataclasses.replace(config, shard_frozen = False)
    forget(model)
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
    if getattr(model, "vllm_engine", None) is not None:
        raise ValueError(
            "Unsloth: offload_layers cannot be combined with fast_inference = True: vLLM holds the same weights on "
            "the GPU, so moving them to host RAM frees nothing."
        )
    if _utils.BlockSwap is None:
        _utils._check_block_swap(model)
    if not _gradient_checkpointing_on(model):
        raise ValueError(
            "Unsloth: offload_layers needs use_gradient_checkpointing. Without it every swapped block stays on the "
            "card until backward, so there is nothing to save."
        )
    existing = _swapper(model)
    if existing is not None and existing.indices:
        return existing  # a stage read into host RAM; get_peft_model asking again keeps it, as on one GPU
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
        _keep_unswapped_layers(model)
        return _report(model, swapper)
    swapper = _utils.install_block_swap(model, "auto", prefetch_depth = depth)
    model.__dict__[INSTALLED] = True
    _keep_unswapped_layers(model)
    return _report(model, swapper)


def _keep_unswapped_layers(model):
    """checkpoint_skip_layers = K chose its layers before the swap. A swapped layer must recompute in backward, else
    its weights stay on the card: choose as many again among the layers that stay."""
    from . import _utils

    kept = getattr(model, "_unsloth_kept_layers", None)
    if not kept:
        return
    layers = _utils.find_decoder_layers(model)
    mine = [i for i in kept if not _utils._pipeline_stand_in(layers[i])]
    for i in mine:
        layers[i].__dict__.pop("_unsloth_skip_checkpoint", None)
    model._unsloth_kept_layers = list(_utils._mark_checkpoint_skips(model, len(mine)))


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


_BACK = "_unsloth_offload_layers_back"  # (indices, prefetch depth) of a swap `bring_back` took out


def _swapper(model):
    return next((s for m in model.modules() if (s := m.__dict__.get("_unsloth_block_swap"))), None)


def _point_at(model, swapper):
    from ._utils import _wrapper_chain, find_decoder_layers
    find_decoder_layers(model)._unsloth_block_swap = swapper
    for m in _wrapper_chain(model):
        if "_unsloth_block_swap" in m.__dict__:
            m._unsloth_block_swap = swapper


def swap_tensor_parallel_shards(model, layers, indices):
    """The swapped layers' stand-ins of tensor parallel (tp_native) follow the shards into host RAM."""
    import sys

    tp_native = sys.modules.get(f"{__package__}.tp_native")
    if tp_native is None:
        return
    left = {id(m) for i in indices for m in tp_native.follow_swapped_shards(layers[i])}
    if left:
        from .float8_training import _fp8_lora_owner

        owner = _fp8_lora_owner(model).__dict__
        bases = owner.get("_unsloth_fp8_lora_bases")
        if bases:
            owner["_unsloth_fp8_lora_bases"] = tuple(m for m in bases if id(m) not in left)


def bring_back(model, group, what):
    """Collective over `group`, before tensor parallel gathers whole weights for a generate or an export: every swapped
    layer returns to its GPU, or every rank refuses. `put_back` swaps them again."""
    if not installed(model):
        return  # the same answer on every rank
    import torch.distributed as dist

    from ._utils import usable_cuda_bytes

    swapper = _swapper(model)
    held = swapper is not None and bool(swapper.indices)
    device = torch.device("cuda", torch.cuda.current_device())
    need = swapper.host_bytes() - swapper.pool_bytes() if held else 0
    short = torch.tensor([max(0, need - usable_cuda_bytes(device))], device = device)
    dist.all_reduce(short, op = dist.ReduceOp.MAX, group = group)
    if short.item() > 0:
        raise RuntimeError(
            f"Unsloth: `{what}` on a tensor parallel model needs every layer on the GPUs, and the layers offload_layers "
            f"keeps in host RAM are {short.item() / 2**30:.1f} GiB too large for the free memory. Save the adapter "
            f"(model.save_pretrained, on every rank) and run `{what}` in one process with offload_layers."
        )
    if held:
        model.__dict__[_BACK] = (list(swapper.indices), swapper.depth)
        swapper.remove()
        _point_at(model, None)


def put_back(model):
    back = model.__dict__.pop(_BACK, None)
    if back is not None:
        from ._utils import _attach_block_swap
        _point_at(model, _attach_block_swap(model, *back))


class StageHost:
    """The layers of a pipeline stage that go to host RAM while the stage is read: `ids` / `take_in` for the reader,
    `install` once the model is loaded. "auto" keeps what a training step needs free, from the checkpoint's size: the
    adapters do not exist yet, and the Trainer moves more layers out when its batch needs it."""

    def __init__(
        self,
        request,
        layers,
        owned,
        layer_bytes,
        device,
        config,
        seq_len = None,
    ):
        count, self.depth = request
        self.auto = count == "auto"
        owned = sorted(owned)
        if self.auto:
            count = self._auto_count(layers, owned, layer_bytes, device, config, seq_len)
            from unsloth_zoo.block_swap import swap_indices
            self.indices = [owned[i] for i in swap_indices(len(owned), count, "spread")]
        else:
            self.indices = [i for i in _own_layers(layers, count) if i in owned]
        self.layers, self.device, self.bytes = layers, device, 0
        self.budget = self._budget()
        self.check(int(layer_bytes) * len(self.indices))

    def _auto_count(self, layers, owned, layer_bytes, device, config, seq_len):
        from unsloth_zoo.block_swap import lora_param_count

        from . import _utils

        mine = [layers[i] for i in owned]
        # A float32 adapter, its gradient and two 8-bit moments; every plan leaves room for two rows.
        extra = lora_param_count(mine) * 10
        reserve = _utils.estimate_training_reserve_bytes(
            config, seq_len or 2048, batch_size = _utils._AUTO_OFFLOAD_BATCH_SIZE, extra_bytes = extra
        )
        short = layer_bytes * len(owned) + reserve - _utils.usable_cuda_bytes(device)
        if short <= 0:
            return 0
        slots = _utils.auto_plan_depth(self.depth) + 1
        return min(len(owned) - 1, -(-int(short) // int(layer_bytes)) + slots)

    @staticmethod
    def _budget():
        from ._utils import host_offload_budget_bytes
        return None if host_offload_budget_bytes is None else host_offload_budget_bytes()

    def check(self, nbytes):
        if self.budget is not None and nbytes > self.budget:
            raise ValueError(
                f"Unsloth: offload_layers would keep {nbytes / 2**30:.1f} GiB of this pipeline stage in host RAM, but "
                f"this rank's share of the free memory is {self.budget / 2**30:.1f} GiB. Lower offload_layers, or use "
                "more pipeline stages."
            )

    def ids(self):
        return {id(p) for i in self.indices for p in self.layers[i].parameters()}

    def take_in(self, p):
        """A weight of a swapped layer, just read onto the GPU."""
        if p.device.type in ("cpu", "meta"):
            return
        with torch.no_grad():
            p.data = p.data.to("cpu")
        self.bytes += p.data.nbytes
        self.check(self.bytes)

    def install(self, model):
        from . import _utils

        if not self.indices:
            if self.auto:
                note(
                    model, ("auto", self.depth)
                )  # the Trainer still plans for its real batch, after the split
            return None
        for i in self.indices:
            self.layers[i].requires_grad_(False)
        swapper = _utils._new_block_swap(
            self.layers, self.indices, self.depth, device = self.device, placement = "spread"
        )
        self.layers._unsloth_block_swap = swapper
        model._unsloth_block_swap = swapper
        model.__dict__[INSTALLED] = True
        if self.auto:
            _utils.mark_auto_offload_for_ddp(model, True)
        return _report(model, swapper)


# from_pretrained's request while a pipeline stage loads: [request, max_seq_length, StageHost or None].
_LOADING = []


@contextlib.contextmanager
def stage_loading(request, seq_len = None):
    """Around a pipeline parallel from_pretrained; yields the entry whose last item is the StageHost that took the
    request, or None when the model was read whole."""
    entry = [request, seq_len, None]
    _LOADING.append(entry)
    try:
        yield entry
    finally:
        _LOADING.remove(entry)


def stage_host(layers, owned, load_bytes, device, config):
    """The StageHost of the load in progress, or None. load_bytes: a callable with the whole checkpoint's size."""
    if not _LOADING or _LOADING[-1][0] is None or device.type != "cuda":
        return None
    if layout_cuts() == "fsdp2":
        return None  # FSDP2 shards the stage first and refuses swapped layers: `install` follows it
    entry = _LOADING[-1]
    entry[2] = StageHost(
        entry[0], layers, owned, max(1, load_bytes() // len(layers)), device, config, entry[1]
    )
    return entry[2]


@contextlib.contextmanager
def shaped(model):
    """Swapped layers show their weights' shapes, for code that counts them (the pipeline split)."""
    swapper = _swapper(model)
    with swapper.shaped() if swapper is not None and swapper.indices else contextlib.nullcontext():
        yield


def installed(model):
    return isinstance(model, torch.nn.Module) and any(
        m.__dict__.get(INSTALLED) for m in model.modules()
    )
