# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""All-gather float32 decoder Linear shards as float16 under float16 autocast, and widen them on arrival.

Native FSDP2 full fine-tuning on float16 GPUs (T4, V100) keeps float32 masters and gathers them in float32
(param_dtype None: a float16 gather would make float16 gradients that overflow under the loss scale), so every
forward and backward all-gather moves 4 bytes per element. A decoder `nn.Linear` weight is only read by its own
`F.linear`, which float16 autocast rounds to float16 before the matmul. This sends that float16 rounding instead
(2 bytes per element over NCCL; with CPU offload also over PCIe, from a pinned float16 host copy) and widens it
back to float32 before FSDP2 copies the gather out, so the unsharded parameter is float32 as before and holds
values that autocast rounds to the same float16 the float32 master gives. Forward, the float32 gradients, the
float32 reduce-scatter and the optimizer step are bitwise unchanged.

Used only where that holds, else the shard takes FSDP2's own path:
- a float32 shard gathered in float32 (param_dtype None), on an accelerator;
- the weight of a plain `nn.Linear` (stock forward) inside a decoder layer, not shared with another module and
  not inside a PEFT tuner layer (embeddings, norms, lm_head, router / gate / score heads and LoRA / DoRA
  adapters never qualify);
- a forward gather under float16 autocast for that device (also under no_grad: reentrant checkpointing runs the
  block forward that way); a backward re-gather follows the forward gather it repeats (gradient checkpointing
  recomputes under the saved autocast state). Every rank takes the same decision (same module, same autocast /
  backward state), so the collective sizes match.
A unit kept gathered after a float16-autocast forward (reshard_after_forward False, or a forward with no backward)
holds float16-rounded float32 weights; a later unshard outside float16 autocast (a float32 forward, generate)
reshards it first, so it re-gathers the float32 masters.
With CPU offload the float16 host copy is made on the first such gather (2 bytes per element of those shards),
re-rounded after every optimizer step (a global post-step hook installed here, so a custom loop too; unconditionally: a fused step moves no
version counter) and lazily before a gather whenever the float32 shard moved since (a version counter or its
storage: load_state_dict, DCP resume, in-place writes). Without offload the shard is cast on the gather stream.
UNSLOTH_FSDP2_HALF_GATHER=0 (read when the model is sharded, agreed over the ranks) turns it off.
"""

from __future__ import annotations

import os
import re
import weakref
from itertools import chain

import torch

__all__ = [
    "half_gather_enabled",
    "install_half_gather",
    "refresh_offload_half_shadows",
    "half_gather_stats",
]

_ENV = "UNSLOTH_FSDP2_HALF_GATHER"
_DECODER_LAYER = re.compile(r"(^|\.)(layers|h|blocks|layer)\.\d+\.")
_EXCLUDED_NAMES = ("lm_head", "embed", "wte", "wpe")
# Leaf names of Linear heads that some models read in float32 outside autocast (MoE routers, scores).
_EXCLUDED_LEAVES = ("gate", "router", "score", "classifier", "shared_expert_gate")

# id(sharded nn.Parameter) -> weakref(FSDPParam), for the post-step refresh (tensors compare by value, so
# they cannot key a WeakKeyDictionary).
_REGISTRY = {}
_STATS = {
    "half_gathers": 0,  # candidate shards sent as float16
    "fp32_gathers": 0,  # candidate shards sent as float32 (outside float16 autocast)
    "widened_groups": 0,  # all-gather outputs widened before the copy-out
    "rounded_resharded": 0,  # gathered units resharded before a float32 unshard
    "saved_bytes": 0,  # bytes this rank did not send (2 per element of each float16 shard)
    "post_step_calls": 0,
    "refreshes": 0,
    "lazy_refreshes": 0,
    "shadow_bytes": 0,
}
_PATCH = {"inputs": None, "copy_out": None, "unshard": None, "step_hook": None}
# Shards whose compute device is one of these keep FSDP2's path; tests clear it to run on a gloo CPU mesh.
_SKIP_DEVICE_TYPES = ("cpu",)


def half_gather_enabled():
    value = os.environ.get(_ENV, "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def half_gather_stats():
    return dict(_STATS)


def _autocast_fp16(device_type):
    try:
        if not torch.is_autocast_enabled(device_type):
            return False
        return torch.get_autocast_dtype(device_type) == torch.float16
    except TypeError:  # torch < 2.4: no device_type argument
        if device_type == "cuda":
            return torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() == torch.float16
        return False
    except Exception:
        return False


def _in_backward():
    try:
        return torch._C._current_graph_task_id() != -1
    except Exception:
        return False


def _shard_data(fsdp_param):
    return getattr(fsdp_param, "_sharded_param_data", None)


def _key(fsdp_param):
    # What a write to the float32 shard moves: the sharded DTensor's version (optimizer steps, load_state_dict,
    # DCP), its local tensor's and the padded buffer's (direct local writes), and their storage.
    data = _shard_data(fsdp_param)
    param = getattr(fsdp_param, "sharded_param", None)
    local = getattr(param, "_local_tensor", None)
    return (
        data.data_ptr(),
        data._version,
        getattr(param, "_version", None),
        None if local is None else (local.data_ptr(), local._version),
    )


def _refresh(fsdp_param):
    with torch.no_grad():
        fsdp_param._unsloth_half_shadow.copy_(_shard_data(fsdp_param))
    fsdp_param._unsloth_half_key = _key(fsdp_param)


def _fresh(fsdp_param):
    return getattr(fsdp_param, "_unsloth_half_key", None) == _key(fsdp_param)


def refresh_offload_half_shadows(params = None):
    """Re-round the float16 host copies of `params` (an optimizer's sharded parameters; default every
    registered one) from their float32 shards. Called after every optimizer step: unconditional, since a fused
    step writes the shards without moving any version counter. Returns the count."""
    _STATS["post_step_calls"] += 1
    if params is None:
        targets = [ref() for ref in list(_REGISTRY.values())]
    else:
        targets = []
        for p in params:
            ref = _REGISTRY.get(id(p))
            fp = ref() if ref is not None else None
            if fp is not None and getattr(fp, "sharded_param", None) is p:
                targets.append(fp)
    n = 0
    for fp in targets:
        if fp is None or getattr(fp, "_unsloth_half_shadow", None) is None:
            continue
        _refresh(fp)
        n += 1
    _STATS["refreshes"] += n
    return n


def _refresh_after_step(optimizer, args, kwargs):
    if _REGISTRY:
        refresh_offload_half_shadows(
            p for group in getattr(optimizer, "param_groups", None) or () for p in group["params"]
        )


def _install_step_hook():
    """One global optimizer post-step hook re-rounds the float16 host copies after every step of any
    optimizer (Trainer or a custom loop): a fused step moves no version counter, so nothing else would."""
    if _PATCH["step_hook"] is None:
        from torch.optim.optimizer import register_optimizer_step_post_hook
        _PATCH["step_hook"] = register_optimizer_step_post_hook(_refresh_after_step)


def _eligible_modules(model):
    """id(module) of each plain nn.Linear inside a decoder layer whose weight no other module holds, outside
    any PEFT tuner layer (adapter weights are read raw: merges, DoRA norms, full-precision eval paths)."""
    owners = {}
    tuners = []
    for name, module in model.named_modules():
        for pname, p in module.named_parameters(recurse = False):
            owners.setdefault(id(p), set()).add(id(module))
        if hasattr(module, "base_layer") or any(
            hasattr(module, x) for x in ("lora_A", "lora_B", "lora_embedding_A", "modules_to_save")
        ):
            tuners.append(name + ".")
    out = set()
    for name, module in model.named_modules():
        if type(module) is not torch.nn.Linear or "forward" in module.__dict__:
            continue
        if not _DECODER_LAYER.search(name + "."):
            continue
        if any(name.startswith(prefix) for prefix in tuners) or ".lora_" in name:
            continue
        lowered = name.lower()
        if any(x in lowered for x in _EXCLUDED_NAMES):
            continue
        if lowered.rsplit(".", 1)[-1] in _EXCLUDED_LEAVES:
            continue
        weight = getattr(module, "weight", None)
        if weight is None or len(owners.get(id(weight), ())) != 1:
            continue
        out.add(id(module))
    return out


def _fsdp_params_of(model):
    seen = set()
    for module in model.modules():
        state = getattr(module, "_get_fsdp_state", None)
        if state is None:
            continue
        try:
            group = state()._fsdp_param_group
        except Exception:
            continue
        if group is None or id(group) in seen:
            continue
        seen.add(id(group))
        yield from group.fsdp_params


def _use_half(fsdp_param):
    if not getattr(fsdp_param, "_unsloth_half_candidate", False):
        return False
    if getattr(getattr(fsdp_param, "sharded_state", None), "name", None) != "SHARDED":
        return False
    if _in_backward():
        return getattr(fsdp_param, "_unsloth_half_fwd", False)
    use = _autocast_fp16(fsdp_param.device.type)
    fsdp_param._unsloth_half_fwd = use
    return use


def _half_input(fsdp_param):
    data = _shard_data(fsdp_param)
    _STATS["half_gathers"] += 1
    _STATS["saved_bytes"] += data.numel() * 2
    if not getattr(fsdp_param, "offload_to_cpu", False):
        # On the all-gather copy-in stream (foreach_all_gather's context), like FSDP2's own copy-in.
        return [data.to(torch.float16)]
    if getattr(fsdp_param, "_unsloth_half_shadow", None) is None:
        # Allocated on the first float16-autocast gather: a model never trained that way pays no host RAM.
        fsdp_param._unsloth_half_shadow = torch.empty(
            data.shape, dtype = torch.float16, pin_memory = torch.cuda.is_available()
        )
        _STATS["shadow_bytes"] += data.numel() * 2
        _refresh(fsdp_param)
    elif not _fresh(fsdp_param):
        _refresh(fsdp_param)
        _STATS["lazy_refreshes"] += 1
    return [fsdp_param._unsloth_half_shadow.to(fsdp_param.device, non_blocking = True)]


def _typed(t, dtype):
    if t.dtype == dtype:
        return t
    try:
        return t.view(dtype)
    except RuntimeError:  # unaligned slice of a byte buffer
        return t.contiguous().view(dtype)


def _widen(result, fsdp_params, group):
    """`result` with every float16-gathered candidate widened to float32, laid out as FSDP2's float32 gather
    would have left it (per rank, each input's elements in order), and which parameters were sent as float16;
    (None, None) when none was."""
    dtypes = result.param_all_gather_input_dtypes
    half = [
        getattr(fp, "_unsloth_half_candidate", False)
        and list(dts) == [torch.float16]
        and _shard_data(fp) is not None
        and _shard_data(fp).dtype == torch.float32
        for fp, dts in zip(fsdp_params, dtypes)
    ]
    if not any(half):
        return None, None
    output = result.all_gather_output
    device = output.device
    event = result.all_gather_event
    import torch.distributed as dist

    if event is not None:
        from torch.distributed.device_mesh import _get_device_handle
        _get_device_handle(device.type).current_stream().wait_event(event)

    work = result.all_gather_work
    if isinstance(work, dist.distributed_c10d.Work):
        work.wait()
    world = group.size()
    new_dtypes = [[torch.float32] if h else list(dts) for h, dts in zip(half, dtypes)]
    numels = [n for ns in result.param_all_gather_input_numels for n in ns]
    flat_half = [h for h, ns in zip(half, result.param_all_gather_input_numels) for _ in ns]
    flat_new = list(chain.from_iterable(new_dtypes))
    common = flat_new[0] if all(d == flat_new[0] for d in flat_new) else torch.uint8
    if common == torch.uint8:
        splits = [n * torch.empty((), dtype = d).element_size() for n, d in zip(numels, flat_new)]
    else:
        splits = list(numels)
    wide = torch.empty((world, sum(splits)), dtype = common, device = device)
    src_chunks = torch.split(
        output.view(world, -1), list(result.all_gather_input_split_sizes), dim = 1
    )
    dst_chunks = torch.split(wide, splits, dim = 1)
    for src, dst, h, d in zip(src_chunks, dst_chunks, flat_half, flat_new):
        if h:
            if dst.dtype == torch.float32:
                dst.copy_(_typed(src, torch.float16))
            else:
                # A byte buffer (another input of the unit is neither float32 nor a candidate): the slice may sit
                # at an offset no float32 view can take, so widen first and copy the bytes into place.
                dst.copy_(_typed(src, torch.float16).to(torch.float32).view(torch.uint8))
        elif src.dtype == dst.dtype:
            dst.copy_(src)
        else:
            _typed(dst, torch.uint8).copy_(_typed(src, torch.uint8))
    _STATS["widened_groups"] += 1
    return (
        result._replace(
            all_gather_output = wide.view(-1),
            all_gather_event = None,
            all_gather_work = None,
            param_all_gather_input_dtypes = new_dtypes,
            all_gather_input_split_sizes = splits,
        ),
        half,
    )


def _patch_collectives():
    if _PATCH["inputs"] is not None:
        return True
    try:
        from torch.distributed.fsdp._fully_shard import _fsdp_collectives, _fsdp_param_group
    except Exception:
        return False
    get_inputs = getattr(_fsdp_collectives, "_get_param_all_gather_inputs", None)
    copy_out = getattr(_fsdp_collectives, "foreach_all_gather_copy_out", None)
    result_type = getattr(_fsdp_collectives, "AllGatherResult", None)
    if not (callable(get_inputs) and callable(copy_out)) or result_type is None:
        return False
    if (
        not {"all_gather_output", "all_gather_event", "all_gather_work"}.issubset(
            getattr(result_type, "_fields", ())
        )
        or getattr(_fsdp_param_group, "foreach_all_gather_copy_out", None) is not copy_out
    ):
        return False
    group_cls = getattr(_fsdp_param_group, "FSDPParamGroup", None)
    group_unshard = getattr(group_cls, "unshard", None)
    if not callable(group_unshard) or not callable(getattr(group_cls, "_to_sharded", None)):
        return False

    def _get_param_all_gather_inputs(fsdp_params, *args, **kwargs):
        picks = [_use_half(p) for p in fsdp_params]
        if not any(picks):
            _STATS["fp32_gathers"] += sum(
                1 for p in fsdp_params if getattr(p, "_unsloth_half_candidate", False)
            )
            return get_inputs(fsdp_params, *args, **kwargs)
        rest = [p for p, use in zip(fsdp_params, picks) if not use]
        rest_inputs = iter(get_inputs(rest, *args, **kwargs) if rest else [])
        out = []
        for p, use in zip(fsdp_params, picks):
            if use:
                out.append(_half_input(p))
            else:
                if getattr(p, "_unsloth_half_candidate", False):
                    _STATS["fp32_gathers"] += 1
                out.append(next(rest_inputs))
        return out

    def foreach_all_gather_copy_out(all_gather_result, fsdp_params, group, *args, **kwargs):
        half = None
        if all_gather_result is not None:
            wide, half = _widen(all_gather_result, fsdp_params, group)
            if wide is not None:
                all_gather_result = wide
        out = copy_out(all_gather_result, fsdp_params, group, *args, **kwargs)
        for i, fp in enumerate(fsdp_params):
            if getattr(fp, "_unsloth_half_candidate", False):
                fp._unsloth_half_rounded = bool(half and half[i])
        return out

    def unshard(self, *args, **kwargs):
        # A unit still gathered from a float16-autocast forward holds float16-rounded weights: outside float16
        # autocast (and outside backward) reshard it so this unshard gathers the float32 masters.
        if (
            getattr(self, "_all_gather_result", None) is None
            and getattr(self, "is_unsharded", False)
            and not _in_backward()
            and any(
                getattr(fp, "_unsloth_half_rounded", False) and not _autocast_fp16(fp.device.type)
                for fp in getattr(self, "fsdp_params", ())
            )
        ):
            self._to_sharded()
            _STATS["rounded_resharded"] += 1
        return group_unshard(self, *args, **kwargs)

    _get_param_all_gather_inputs.__name__ = get_inputs.__name__
    _get_param_all_gather_inputs.__qualname__ = getattr(
        get_inputs, "__qualname__", get_inputs.__name__
    )
    _get_param_all_gather_inputs.__doc__ = get_inputs.__doc__
    _get_param_all_gather_inputs._unsloth_original = get_inputs
    foreach_all_gather_copy_out.__name__ = copy_out.__name__
    foreach_all_gather_copy_out.__qualname__ = getattr(copy_out, "__qualname__", copy_out.__name__)
    foreach_all_gather_copy_out.__doc__ = copy_out.__doc__
    foreach_all_gather_copy_out._unsloth_original = copy_out
    _fsdp_collectives._get_param_all_gather_inputs = _get_param_all_gather_inputs
    unshard.__name__ = group_unshard.__name__
    unshard.__qualname__ = getattr(group_unshard, "__qualname__", group_unshard.__name__)
    unshard.__doc__ = group_unshard.__doc__
    unshard._unsloth_original = group_unshard
    group_cls.unshard = unshard
    _fsdp_collectives.foreach_all_gather_copy_out = foreach_all_gather_copy_out
    _fsdp_param_group.foreach_all_gather_copy_out = foreach_all_gather_copy_out
    _PATCH["inputs"] = get_inputs
    _PATCH["copy_out"] = copy_out
    _PATCH["unshard"] = group_unshard
    return True


def install_half_gather(
    model,
    param_dtype,
    agree = None,
):
    """Mark every qualifying float32 decoder Linear shard for the float16 all-gather (CPU-offloaded ones get
    their pinned float16 host copy on their first float16-autocast gather). `agree(flag) -> flag` ANDs the
    switch over the ranks (every rank must send the same dtype). Returns the number of shards marked (0:
    nothing qualifies, switched off on some rank, or this torch lacks the hooks)."""
    enabled = half_gather_enabled() and param_dtype is None
    chosen = []
    if enabled:
        eligible = _eligible_modules(model)
        for fp in _fsdp_params_of(model) if eligible else ():
            data = _shard_data(fp)
            info = getattr(fp, "_module_info", None)
            module = getattr(info, "module", None)
            if (
                data is None
                or info is None
                or getattr(fp, "param_dtype", None) is not None
                or data.dtype != torch.float32
                or getattr(fp, "device", torch.device("cpu")).type in _SKIP_DEVICE_TYPES
                or id(module) not in eligible
                or getattr(info, "param_name", None) != "weight"
                or hasattr(getattr(fp, "_sharded_local_tensor", None), "fsdp_pre_all_gather")
                or not getattr(fp.sharded_param, "requires_grad", False)
                # An int reshard_after_forward keeps the rounded weights as post-forward shards, which a
                # float32 forward would then gather: those units keep the float32 gather.
                or getattr(fp, "post_forward_mesh_info", None)
                not in (None, getattr(fp, "mesh_info", None))
            ):
                continue
            chosen.append(fp)
    ok = bool(chosen)
    if agree is not None:
        ok = bool(agree(ok))
    if not ok or not _patch_collectives():
        return 0
    for fp in chosen:
        fp._unsloth_half_candidate = True
        if getattr(fp, "offload_to_cpu", False):
            _REGISTRY[id(fp.sharded_param)] = weakref.ref(fp)
    if _REGISTRY:
        _install_step_hook()
    return len(chosen)
