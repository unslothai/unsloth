# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Kept out of modeling.py: unsloth_zoo's compiler wraps that module's free functions in torch.compile."""

import json
import os

from transformers.modeling_utils import PreTrainedModel

__all__ = [
    "converted_experts_format",
    "pop_experts_format",
    "zoo_saves_mxfp4_dense",
    "packed_stacks_by_parameter_name",
    "packed_experts_state_dict_hook",
    "packed_experts_load_pre_hook",
]


def converted_experts_format(path):
    try:
        with open(os.path.join(str(path), "config.json"), encoding = "utf-8") as f:
            return json.load(f).get("unsloth_experts_format")
    except Exception:
        return None


def pop_experts_format(config):
    # Own value only: the top config reads through to its text config. A stored None stays.
    if vars(config).get("unsloth_experts_format") is None:
        return None
    return vars(config).pop("unsloth_experts_format", None)


def zoo_saves_mxfp4_dense():
    fn, seen = PreTrainedModel.save_pretrained, set()
    while fn is not None and id(fn) not in seen:
        seen.add(id(fn))
        if getattr(fn, "_unsloth_mxfp4_patched", False):
            return True
        fn = getattr(fn, "__wrapped__", None)
    return False


def stack_put_on_disk(blocks, scales):
    """(DiskRef of the blocks or None, the scales): offload_layers may have spilled either while loading."""
    if all(getattr(p, "_unsloth_disk", None) is None for p in (blocks, scales)):
        return None, scales.data
    from unsloth_zoo import block_swap_disk as disk

    blocks_ref, ref = disk.disk_ref(blocks), disk.disk_ref(scales)
    if ref is None:
        return blocks_ref, scales.data
    # Block swap reads only the blocks from disk and keeps the scales on the card.
    data, _owner = disk.read_bytes(ref.store, ref.offset, ref.nbytes)
    return blocks_ref, data.view(ref.dtype).view(ref.shape).to(scales.device, copy = True)


def packed_experts_state_dict_hook(module, state_dict, prefix, local_metadata):
    # Saves a packed stack as blocks + scales, what convert.py writes.
    for name in ("gate_up", "down"):
        param = module._parameters.get(f"{name}_proj")
        if getattr(param, "mxfp4_scales", None) is None:
            continue
        state_dict.pop(prefix + f"{name}_proj", None)
        state_dict[prefix + f"{name}_blocks"] = param.data
        state_dict[prefix + f"{name}_scales"] = param.mxfp4_scales
    return state_dict


def _packed_param(blocks, scales, dtype):
    from unsloth_zoo.mxfp4_dequant import Mxfp4ExpertParam

    param = Mxfp4ExpertParam(blocks, mxfp4_scales = scales, mxfp4_transposed = False, mxfp4_dtype = dtype)
    param.ds_shape = param._original_shape
    return param


def _same_memory(a, b):
    return b is not None and (a.device, a.shape, a.data_ptr()) == (b.device, b.shape, b.data_ptr())


def packed_stacks_by_parameter_name(model, state_dict, swapped):
    """unsloth_zoo's save patch decodes the module's stack under the parameter's name, not supplied blocks + scales.

    A stack that is not the live one takes its place; the caller puts back the (module, name, param) in `swapped`."""
    out = state_dict  # copied only for a rename: transformers 5 frees a supplied dict as it writes
    for module_name, module in model.named_modules():
        for name in ("gate_up", "down"):
            stack = f"{module_name}.{name}" if module_name else name
            param = module._parameters.get(f"{name}_proj")
            if param is None or f"{stack}_blocks" not in out:
                continue
            if out is state_dict:
                out = dict(state_dict)
            blocks, scales = out.pop(f"{stack}_blocks"), out.pop(f"{stack}_scales", None)
            live = _same_memory(blocks, param) and (
                scales is None or _same_memory(scales, getattr(param, "mxfp4_scales", None))
            )
            # Fewer than 3 dimensions: the placeholder of a stack that offload_layers had moved out.
            if not live and scales is not None and blocks.dim() > 2:
                swapped.append((module, f"{name}_proj", param))
                param = _packed_param(blocks, scales, getattr(param, "mxfp4_dtype", param.dtype))
                module._parameters[f"{name}_proj"] = param
            out[f"{stack}_proj"] = param
    return out


def packed_experts_load_pre_hook(module, state_dict, prefix, *args):
    # load_state_dict into a finalized stack needs one Mxfp4ExpertParam source.
    for name in ("gate_up", "down"):
        param = module._parameters.get(f"{name}_proj")
        blocks, scales = prefix + f"{name}_blocks", prefix + f"{name}_scales"
        if (
            getattr(param, "mxfp4_scales", None) is None
            or blocks not in state_dict
            or scales not in state_dict
        ):
            continue
        loaded = _packed_param(state_dict.pop(blocks), state_dict.pop(scales), param.mxfp4_dtype)
        state_dict[prefix + f"{name}_proj"] = loaded
