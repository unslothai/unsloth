# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""fp8-int4 exports in torchao's plain int4 format, quantized exactly as QAT trained them.

torchao packs fp8-int4 weights as Int4PreshuffledTensor by default. transformers 5 only writes safetensors, and
torchao's safetensors support knows Int4Tensor but not the preshuffled one, so save_pretrained_torchao trained for
hours and then raised `Unsupported tensor type`. The plain format is saved and loaded by both, can be sliced, and is
packed for the GPU by the server that loads it.

torchao's own plain quantizer skips the rowwise fp8 stage that the preshuffled one and the QAT fake quantizer run,
which moves a few percent of the codes. So the weight is quantized here with the fake quantizer's steps: the codes
times their scale are the trained weight bit for bit. This needs no MSLK, but torchao 0.17: before it, Int4Tensor
had no fp8 activations, so no savable form of these weights exists."""

import dataclasses
import functools
import importlib.util
import inspect
import warnings

import torch

__all__ = ["fp8_int4_plain_tensor", "savable_torchao_config", "warn_if_fp8_int4_is_not_savable"]

_GROUP_SIZE = 128


def _pack_int4(codes):
    """Two int4 values per byte, the even column in the low bits (MSLK's layout)."""
    return ((codes[:, ::2] & 0xF) | (codes[:, 1::2] << 4)).contiguous()


@torch.no_grad()
def fp8_int4_plain_tensor(weight, group_size = _GROUP_SIZE):
    """`weight` as an Int4Tensor for fp8 activations, equal to Int4WeightFakeQuantizer's fp8-int4 output."""
    from torchao.quantization import Int4Tensor
    from torchao.quantization.quant_primitives import _quantize_affine

    from ._qat_fp8_ste import fp8_int4_weight_qparams

    columns = weight.shape[-1]
    flat = weight.detach().reshape(-1, columns)
    w_fp8, scale = fp8_int4_weight_qparams(flat, group_size)
    codes = _quantize_affine(
        w_fp8,
        (1, group_size),
        scale,
        torch.zeros_like(scale),
        torch.int8,
        quant_min = -8,
        quant_max = 7,
    )
    lead = weight.shape[:-1]
    scale = scale.reshape(*lead, -1).transpose(-2, -1).contiguous()
    return Int4Tensor(
        qdata = _pack_int4(codes).reshape(*lead, columns // 2),
        scale = scale,
        zero_point = torch.zeros_like(scale),
        block_size = [1] * (weight.dim() - 1) + [group_size],
        shape = weight.shape,
        activation_dtype = torch.float8_e4m3fn,
    )


def _quantize_module(
    module,
    config,
    *,
    parameter_name = "weight",
):
    weight = getattr(module, parameter_name)
    if weight.shape[-1] % _GROUP_SIZE != 0:
        warnings.warn(
            f"Unsloth: fp8-int4 needs in_features divisible by {_GROUP_SIZE}; a weight of shape "
            f"{tuple(weight.shape)} stays in full precision.",
            stacklevel = 2,
        )
        return module
    quantized = fp8_int4_plain_tensor(weight)
    setattr(module, parameter_name, torch.nn.Parameter(quantized, requires_grad = False))
    return module


@functools.lru_cache(maxsize = 1)
def _plain_config_class():
    """torchao's fp8-int4 config with our quantizer. It keeps torchao's class name: config.json stores that name and
    every reader rebuilds torchao's own class from it."""
    from torchao.quantization import Float8DynamicActivationInt4WeightConfig
    from torchao.quantization.transform_module import register_quantize_module_handler

    cls = type(
        "Float8DynamicActivationInt4WeightConfig", (Float8DynamicActivationInt4WeightConfig,), {}
    )
    register_quantize_module_handler(cls)(_quantize_module)
    return cls


def _preshuffled_is_savable():
    """transformers 4 pickles any tensor class; packing one still needs MSLK."""
    import transformers
    from packaging.version import Version

    return Version(transformers.__version__) < Version("5.0.0") and (
        importlib.util.find_spec("mslk") is not None
    )


def _plain_fp8_int4_problem():
    """Why this torchao cannot hold fp8-int4 weights in the plain format, or None when it can."""
    from torchao.quantization import Int4Tensor

    if "activation_dtype" in inspect.signature(Int4Tensor.__new__).parameters:
        return None
    from importlib.metadata import version

    return (
        f"saving fp8-int4 weights with transformers {version('transformers')} needs torchao 0.17 or newer, but "
        f"torchao {version('torchao')} is installed: pip install --upgrade torchao"
    )


def warn_if_fp8_int4_is_not_savable():
    """Said before training, not after it: the run itself works on an older torchao."""
    problem = None if _preshuffled_is_savable() else _plain_fp8_int4_problem()
    if problem is not None:
        warnings.warn(
            f"Unsloth: this model can train, but {problem} before save_pretrained_torchao.",
            stacklevel = 3,
        )


def savable_torchao_config(config):
    """`config` with preshuffled int4 weights switched to the plain format, where a save could not write them.
    Takes a torchao config, a per-module dict of them (FqnToConfig) or a transformers TorchAoConfig."""
    if _preshuffled_is_savable():
        return config
    return _savable(config)


def _savable(config):
    quant_type = getattr(config, "quant_type", None)
    if quant_type is not None and hasattr(config, "get_apply_tensor_subclass"):
        savable = _savable(quant_type)
        if savable is not quant_type:
            import copy
            config = copy.copy(config)
            config.quant_type = savable
        return config
    for field in ("fqn_to_config", "module_fqn_to_config"):
        configs = getattr(config, field, None)
        if isinstance(configs, dict):
            savable = {name: _savable(c) for name, c in configs.items()}
            if all(savable[name] is c for name, c in configs.items()):
                return config
            return type(config)(**{field: savable})
    packing = getattr(config, "int4_packing_format", None)
    if packing != "preshuffled":
        return config
    if type(config).__name__ == "Float8DynamicActivationInt4WeightConfig":
        problem = _plain_fp8_int4_problem()
        if problem is not None:
            raise ImportError(f"Unsloth: {problem}")
        return _plain_config_class()(int4_packing_format = type(packing)("plain"))
    return dataclasses.replace(config, int4_packing_format = type(packing)("plain"))
