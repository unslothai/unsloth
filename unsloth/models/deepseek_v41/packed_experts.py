# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Kept out of modeling.py: unsloth_zoo's compiler wraps that module's free functions in torch.compile."""

import json
import os

from transformers.modeling_utils import PreTrainedModel

__all__ = [
    "converted_experts_format",
    "zoo_saves_mxfp4_dense",
    "packed_experts_state_dict_hook",
    "packed_experts_load_pre_hook",
]


def converted_experts_format(path):
    try:
        with open(os.path.join(str(path), "config.json"), encoding = "utf-8") as f:
            return json.load(f).get("unsloth_experts_format")
    except Exception:
        return None


def zoo_saves_mxfp4_dense():
    fn, seen = PreTrainedModel.save_pretrained, set()
    while fn is not None and id(fn) not in seen:
        seen.add(id(fn))
        if getattr(fn, "_unsloth_mxfp4_patched", False):
            return True
        fn = getattr(fn, "__wrapped__", None)
    return False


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
        from unsloth_zoo.mxfp4_dequant import Mxfp4ExpertParam

        loaded = Mxfp4ExpertParam(
            state_dict.pop(blocks),
            mxfp4_scales = state_dict.pop(scales),
            mxfp4_transposed = False,
            mxfp4_dtype = param.mxfp4_dtype,
        )
        loaded.ds_shape = loaded._original_shape
        state_dict[prefix + f"{name}_proj"] = loaded
