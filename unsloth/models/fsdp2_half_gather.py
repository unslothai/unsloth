# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""All-gather float32 decoder Linear shards as float16 under float16 autocast, widened to float32 on arrival.

Bitwise equal to a float32 gather under that autocast; otherwise it falls back to float32.
Ranks and backward re-gathers repeat the forward choice so collective sizes match. Needs param_dtype None:
a float16 gather would make float16 gradients overflow under the loss scale."""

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
    "invalidate_offload_half_shadows",
    "half_gather_stats",
]

_ENV = "UNSLOTH_FSDP2_HALF_GATHER"
_DECODER_LAYER = re.compile(r"(^|\.)(layers|h|blocks|layer)\.\d+\.")
_EXCLUDED_NAMES = ("lm_head", "embed", "wte", "wpe")
# Heads that some models read in float32 outside autocast (MoE routers, scores).
_EXCLUDED_LEAVES = ("gate", "router", "score", "classifier", "shared_expert_gate")

# id(sharded nn.Parameter) -> weakref(FSDPParam): tensor __eq__ is elementwise, so no WeakKeyDictionary.
_REGISTRY = {}
_STATS = {
    "half_gathers": 0,
    "fp32_gathers": 0,
    "widened_groups": 0,
    "direct_widened_groups": 0,
    "rounded_resharded": 0,
    "saved_bytes": 0,
    "post_step_calls": 0,
    "refreshes": 0,
    "lazy_refreshes": 0,
    "shadow_bytes": 0,
    "precision_fallbacks": 0,
}
_PATCH = {"inputs": None, "copy_out": None, "unshard": None, "step_hook": None, "warned": False}
# Devices that keep FSDP2's gather; tests clear this to run on a gloo CPU mesh.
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


_EPOCH = [0]


def invalidate_offload_half_shadows(*args, **kwargs):
    _EPOCH[0] += 1


def _refresh(fsdp_param):
    with torch.no_grad():
        fsdp_param._unsloth_half_shadow.copy_(_shard_data(fsdp_param))
    fsdp_param._unsloth_half_key = _EPOCH[0]


def _fresh(fsdp_param):
    return getattr(fsdp_param, "_unsloth_half_key", None) == _EPOCH[0]


def refresh_offload_half_shadows(params = None):
    """Re-round float16 host copies of `params` (default: all registered) from the float32 shards."""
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
    """Post-step hook: re-round float16 host copies after each step, unconditionally (fused steps bump no version)."""
    if _PATCH["step_hook"] is None:
        from torch.optim.optimizer import register_optimizer_step_post_hook
        _PATCH["step_hook"] = register_optimizer_step_post_hook(_refresh_after_step)


def _eligible_modules(model):
    """ids of plain decoder Linears with unshared weights, outside PEFT tuner layers (adapters are read raw)."""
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


def _check_precision(module, args):
    for fp in module.__dict__.get("_unsloth_half_params", ()):
        if (
            getattr(fp, "_unsloth_half_rounded", False)
            and getattr(fp, "_unsloth_half_candidate", False)
            and not _autocast_fp16(fp.device.type)
        ):
            fp._unsloth_half_candidate = False
            _STATS["precision_fallbacks"] += 1


def _warn_fallback():
    # dynamo cannot trace warnings.warn inside a compiled block.
    if (
        _STATS["precision_fallbacks"]
        and not _PATCH.get("warned")
        and not torch.compiler.is_compiling()
    ):
        _PATCH["warned"] = True
        import warnings
        warnings.warn(
            "Unsloth: an FSDP2 decoder Linear ran outside float16 autocast with a float16 all-gathered "
            "weight; it is all-gathered in float32 from now on. UNSLOTH_FSDP2_HALF_GATHER=0 keeps "
            "every gather float32 from the first step.",
            stacklevel = 3,
        )


def _half_input(fsdp_param):
    data = _shard_data(fsdp_param)
    _STATS["half_gathers"] += 1
    _STATS["saved_bytes"] += data.numel() * 2
    if not getattr(fsdp_param, "offload_to_cpu", False):
        return [data.to(torch.float16)]
    if getattr(fsdp_param, "_unsloth_half_shadow", None) is None:
        pin = bool(getattr(fsdp_param, "pin_memory", True)) and torch.cuda.is_available()
        fsdp_param._unsloth_half_shadow = torch.empty(
            data.shape, dtype = torch.float16, pin_memory = pin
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
    except RuntimeError:
        return t.contiguous().view(dtype)


def _half_flags(result, fsdp_params):
    """Per parameter: gathered as float16 here, to be widened back to its float32 layout."""
    return [
        getattr(fp, "_unsloth_half_candidate", False)
        and list(dts) == [torch.float16]
        and _shard_data(fp) is not None
        and _shard_data(fp).dtype == torch.float32
        for fp, dts in zip(fsdp_params, result.param_all_gather_input_dtypes)
    ]


def _wait_gather(result):
    import torch.distributed as dist

    event = result.all_gather_event
    if event is not None:
        from torch.distributed.device_mesh import _get_device_handle
        _get_device_handle(result.all_gather_output.device.type).current_stream().wait_event(event)
    work = result.all_gather_work
    if isinstance(work, dist.distributed_c10d.Work):
        work.wait()


def _compiled_autograd():
    try:
        from torch.distributed.fsdp._fully_shard._fsdp_common import compiled_autograd_enabled
    except Exception:
        return False
    try:
        return bool(compiled_autograd_enabled())
    except Exception:
        return True


def _direct_ok(result, fsdp_params):
    """FSDP2's dim-0, one-input-per-parameter copy-out, outside compile: widen straight into its buffers."""
    if torch.compiler.is_compiling() or _compiled_autograd():
        return False
    for fp, ns in zip(fsdp_params, result.param_all_gather_input_numels):
        if len(ns) != 1 or getattr(getattr(fp, "fsdp_placement", None), "dim", None) != 0:
            return False
        if not (
            callable(getattr(fp, "init_all_gather_outputs", None))
            and callable(getattr(fp, "alloc_all_gather_outputs", None))
        ):
            return False
    return True


def _widen_into_params(result, fsdp_params, group, half):
    """FSDP2's copy-out with the float16 slices widened as they land in the float32 parameter buffers: no
    group-sized float32 temporary and no second copy. Version counters are kept, as FSDP2 does."""
    _wait_gather(result)
    output = result.all_gather_output
    world, device = group.size(), output.device
    new_dtypes = [
        [torch.float32] if h else list(dts)
        for h, dts in zip(half, result.param_all_gather_input_dtypes)
    ]
    src_chunks = torch.split(
        output.view(world, -1), list(result.all_gather_input_split_sizes), dim = 1
    )
    for fp, ns, dts, src, h in zip(
        fsdp_params, result.param_all_gather_input_numels, new_dtypes, src_chunks, half
    ):
        fp.init_all_gather_outputs(ns, dts, world, device)
        fp.alloc_all_gather_outputs()
        dst = fp.all_gather_outputs[0].view(world, -1)
        if h:
            src = _typed(src, torch.float16)
        elif src.dtype != dst.dtype:
            dst, src = dst.view(torch.uint8), _typed(src, torch.uint8)
        if dst.is_inference():
            dst.copy_(src)
        else:
            with torch.autograd._unsafe_preserve_version_counter(dst):
                dst.copy_(src)
    _STATS["widened_groups"] += 1
    _STATS["direct_widened_groups"] += 1


def _widen(result, fsdp_params, group, half):
    """Widen float16-gathered candidates to float32 in FSDP2's float32 layout, for FSDP2's own copy-out."""
    dtypes = result.param_all_gather_input_dtypes
    output = result.all_gather_output
    device = output.device
    _wait_gather(result)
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
                # Byte-buffer dst with no float32 view at this offset: widen first, then copy the bytes.
                dst.copy_(_typed(src, torch.float16).to(torch.float32).view(torch.uint8))
        elif src.dtype == dst.dtype:
            dst.copy_(src)
        else:
            _typed(dst, torch.uint8).copy_(_typed(src, torch.uint8))
    _STATS["widened_groups"] += 1
    return result._replace(
        all_gather_output = wide.view(-1),
        all_gather_event = None,
        all_gather_work = None,
        param_all_gather_input_dtypes = new_dtypes,
        all_gather_input_split_sizes = splits,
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
        _warn_fallback()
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

    default_output_fn = getattr(_fsdp_collectives, "_default_all_gather_output_fn", None)

    def _stock_copy_out_kwargs(kwargs):
        # torch >= 2.15 passes its default all_gather_output_fn; a custom one keeps FSDP2's own copy-out.
        return all(
            k == "all_gather_output_fn" and v is not None and v is default_output_fn
            for k, v in kwargs.items()
        )

    def foreach_all_gather_copy_out(all_gather_result, fsdp_params, group, *args, **kwargs):
        half = None
        if all_gather_result is not None:
            half = _half_flags(all_gather_result, fsdp_params)
            if not any(half):
                half = None
        if (
            half is not None
            and not args
            and _stock_copy_out_kwargs(kwargs)
            and _direct_ok(all_gather_result, fsdp_params)
        ):
            out = _widen_into_params(all_gather_result, fsdp_params, group, half)
        else:
            if half is not None:
                all_gather_result = _widen(all_gather_result, fsdp_params, group, half)
            out = copy_out(all_gather_result, fsdp_params, group, *args, **kwargs)
        for i, fp in enumerate(fsdp_params):
            if getattr(fp, "_unsloth_half_candidate", False) or getattr(
                fp, "_unsloth_half_rounded", False
            ):
                fp._unsloth_half_rounded = bool(half and half[i])
        return out

    def unshard(self, *args, **kwargs):
        # A unit still gathered from a float16 forward holds rounded weights: reshard it before a float32 unshard.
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
    """Mark qualifying float32 decoder Linear shards. `agree` ANDs the switch over ranks (dtypes must match)."""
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
                # Int reshard_after_forward keeps post-forward shards a float32 forward would gather: skip.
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
        module = fp._module_info.module
        marked = module.__dict__.get("_unsloth_half_params")
        if marked is None:
            marked = module.__dict__["_unsloth_half_params"] = []
            module.register_forward_pre_hook(_check_precision)
        if not any(x is fp for x in marked):
            marked.append(fp)
        if getattr(fp, "offload_to_cpu", False):
            _REGISTRY[id(fp.sharded_param)] = weakref.ref(fp)
    if _REGISTRY:
        _install_step_hook()
        if not getattr(model, "_unsloth_half_gather_load_hook", False):
            model.register_load_state_dict_post_hook(invalidate_offload_half_shadows)
            model._unsloth_half_gather_load_hook = True
    return len(chosen)
