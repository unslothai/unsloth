# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""NVIDIA's DeepSeek-V4-Flash and V4.1-Flash NVFP4 repos load like DeepSeek's own FP8 + MXFP4 files.

Their config says ``fp8`` with ``fp4`` experts, like the original, but each expert is stored as NVFP4: ``weight``,
``weight_scale`` (e4m3, 16 values) and ``weight_scale_2``, where transformers looks for ``weight`` and ``scale``
(e8m0, 32 values). NVIDIA converted the MXFP4 experts without loss: every scale is a power of two and equal for
both halves of 32 values. So the checkpoint is shown to transformers in the original's names and formats, and
kernels, memory and LoRA are those of the original. A scale that MXFP4 cannot hold stops the load.

V4.1 also stores its n-gram (engram) tables in MXFP4. unsloth_zoo reads them from the file; a table that loads as
a normal embedding gets e4m3 rows, which hold every e2m1 value exactly.
"""

import functools
import re

import torch

__all__ = ["install_nvfp4_experts_as_mxfp4"]

_EXPERT = re.compile(r"^(.+\.experts\.\d+\.\w+)\.weight_scale_2$")
_ENGRAM = re.compile(r"^(?:.+\.)?engram\.embed\.weight$")
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _stored(t):
    return t.get_dtype() if hasattr(t, "get_dtype") else str(t.dtype)


def _shape(t):
    return list(t.get_shape()) if hasattr(t, "get_shape") else list(t.shape)


class _View:
    """What transformers reads of a safetensors slice: its dtype, its shape, and the values on demand."""

    def __init__(self, dtype, shape, read):
        self._dtype, self._shape, self._read = dtype, shape, read

    def get_dtype(self):
        return self._dtype

    def get_shape(self):
        return list(self._shape)

    def __getitem__(self, index):
        return self._read()[index]


def _codes(weight):
    return weight[...].view(torch.int8)


def _mxfp4_scales(name, scale, scale_2):
    """e8m0 bytes of ``scale`` x ``scale_2``, one per 32 values."""
    product = scale[...].float() * scale_2[...].float()
    mantissa, exponent = torch.frexp(product)
    left, right = product[..., 0::2], product[..., 1::2]
    if left.shape != right.shape or not bool(
        ((mantissa == 0.5) | (product == 0)).all() and (left == right).all()
    ):
        raise RuntimeError(
            f"Unsloth: the NVFP4 scales of `{name}` do not fit MXFP4 (one power of two for 32 values), the only "
            "4-bit format this model's experts run in. Load the original FP8 repo of this model instead."
        )
    # exponent - 1 is the power of two; e8m0 stores it plus 127. It has no 0: a scale of 0 becomes 2^-64.
    out = (exponent[..., 0::2] + 126).clamp_(0, 254).masked_fill_(left == 0, 63).to(torch.uint8)
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    return out if e8m0 is None else out.view(e8m0)


def _e4m3_rows(weight):
    """Two e2m1 values per byte -> one e4m3 byte per value."""
    e4m3 = torch.float8_e4m3fn
    values = torch.tensor(_E2M1 + tuple(-v for v in _E2M1), dtype = torch.float32)
    values = values.to(e4m3).view(torch.uint8)
    # one lookup per byte: both values at once
    byte = torch.arange(256)
    pairs = torch.stack([values[byte & 15], values[byte >> 4]], -1)
    packed = weight[...]
    out = torch.empty(packed.shape[0], 2 * packed.shape[1], dtype = torch.uint8)
    step = max(1, (64 << 20) // max(1, packed.shape[1]))
    for start in range(0, packed.shape[0], step):
        rows = packed[start : start + step]
        out[start : start + step] = pairs[rows.reshape(-1).long()].reshape(rows.shape[0], -1)
    return out.view(e4m3)


def as_mxfp4_experts(state_dict):
    """``state_dict`` with NVFP4 experts and FP4 engram rows under the original's names and formats. The same object
    when it holds none. Nothing is read before transformers asks for it."""
    names = [m.group(1) for m in map(_EXPERT.match, state_dict) if m]
    if not names:
        return state_dict
    out = dict(state_dict)
    for name in names:
        weight, scale = out.pop(name + ".weight"), out.pop(name + ".weight_scale")
        scale_2 = out.pop(name + ".weight_scale_2")
        out.pop(name + ".input_scale", None)
        rows, columns = _shape(scale)
        out[name + ".weight"] = _View("I8", _shape(weight), functools.partial(_codes, weight))
        out[name + ".scale"] = _View(
            "F8_E8M0",
            [rows, columns // 2],
            functools.partial(_mxfp4_scales, name, scale, scale_2),
        )
    for key in [k for k in out if _ENGRAM.match(k)]:
        weight = out[key]
        if _stored(weight) in ("U8", "torch.uint8") and hasattr(torch, "float8_e4m3fn"):
            rows, columns = _shape(weight)
            out[key] = _View("F8_E4M3", [rows, 2 * columns], functools.partial(_e4m3_rows, weight))
    return out


def _fp4_experts(model, load_config):
    quantizer = getattr(load_config, "hf_quantizer", None)
    quant = getattr(quantizer, "quantization_config", None)
    method = getattr(quant, "quant_method", None)
    if str(getattr(method, "value", method)).lower() != "fp8":
        return False
    config = getattr(model, "config", None)
    return "fp4" in (getattr(quant, "expert_dtype", None), getattr(config, "expert_dtype", None))


def install_nvfp4_experts_as_mxfp4() -> bool:
    """Wrap the function through which transformers 5 reads a checkpoint into a model; idempotent."""
    try:
        from transformers import modeling_utils
    except Exception:
        return False
    load = getattr(modeling_utils, "convert_and_load_state_dict_in_model", None)
    if not callable(load):
        return False
    if getattr(load, "_unsloth_nvfp4_experts", False):
        return True

    @functools.wraps(load)
    def convert_and_load_state_dict_in_model(model, state_dict, load_config, *args, **kwargs):
        if _fp4_experts(model, load_config):
            state_dict = as_mxfp4_experts(state_dict)
        return load(model, state_dict, load_config, *args, **kwargs)

    convert_and_load_state_dict_in_model._unsloth_nvfp4_experts = True
    modeling_utils.convert_and_load_state_dict_in_model = convert_and_load_state_dict_in_model
    return True
