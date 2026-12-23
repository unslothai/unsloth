# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""16-bit exports of a model without a LoRA adapter whose base is an NVFP4 / FP8 checkpoint.

`save_pretrained` keeps such a base quantized: packed layers stay packed, and a dense layer (full finetuning, or an
FP8 base decompressed at load) is written beside its old `weight_scale` under a config that still says quantized.
"""

import contextlib
import inspect
import os
import re

import torch

__all__ = [
    "quantized_base_format",
    "write_base_checkpoint_16bit",
    "dense_state_dict",
    "saved_as_dense",
    "refuse_merged_4bit",
]

_PACKED = ".weight_packed"
_COMPANIONS = (
    "weight_scale", "weight_scale_inv", "weight_global_scale", "weight_zero_point", "weight_shape", "weight_g_idx",
    "input_global_scale", "input_scale", "input_scale_ub", "input_zero_point", "output_scale", "output_zero_point",
    "activation_scale",
)  # fmt: skip
_KV_CACHE_SCALE = re.compile(r"\.[qkv]_(?:scale|zero_point)$")


def _quantization_config(model):
    config = getattr(model, "config", None)
    for owner in (config, getattr(config, "text_config", None)):
        quant = getattr(owner, "quantization_config", None)
        if quant is not None:
            return quant
    return None


def _export_dtype(model):
    return model.dtype if model.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16


def _method(quant):
    method = (
        quant.get("quant_method")
        if isinstance(quant, dict)
        else getattr(quant, "quant_method", None)
    )
    return str(getattr(method, "value", method)).lower().replace("_", "-")


def quantized_base_format(model):
    """`"fp8"` or the compressed-tensors format of a base that a 16-bit export has to decode, else None."""
    quant = _quantization_config(model)
    if quant is None:
        return None
    method = _method(quant)
    if method == "fp8":
        return "fp8"
    if method != "compressed-tensors":
        return None
    from .loader_utils import _compressed_tensors_format

    fmt = _compressed_tensors_format(quant)
    # unsloth_zoo's save_pretrained already writes MXFP4 layers dense.
    return None if fmt == "mxfp4-pack-quantized" else fmt


def refuse_merged_4bit(model):
    quant = _quantization_config(model)
    if quant is None or _method(quant) not in ("compressed-tensors", "fp8"):
        return
    name = getattr(model.config, "_name_or_path", "") or "this model"
    raise RuntimeError(
        f"Unsloth: merged_4bit writes a bitsandbytes 4-bit model, but `{name}` was loaded from an FP8 / NVFP4 "
        'checkpoint. Nothing was written. Use `save_method = "merged_16bit"`, or `save_method = "lora"` for the adapter.'
    )


def _unchanged_checkpoint_folder(model, token = None):
    """Local folder with the loaded checkpoint's config.json, or None if the export would not read the model's own
    weights from it: trained in place, merged, pruned, resized, or loaded from another revision, subfolder or variant."""
    from ..save import _attached_mtp_head, _vocab_resized_since_load

    if getattr(model, "_unsloth_full_finetuning", False) or getattr(
        model, "_unsloth_peft_unloaded", False
    ):
        return None
    if getattr(model, "_unsloth_reap_report", None) or _attached_mtp_head(model) is not None:
        return None
    if getattr(model, "_unsloth_hub_subfolder", None) or getattr(
        model, "_unsloth_hub_variant", None
    ):
        return None
    name = getattr(model.config, "_name_or_path", None)
    if not name:
        return None
    try:
        if os.path.isdir(name):
            folder = name
        else:
            from huggingface_hub import hf_hub_download

            cache_dir = getattr(model, "_unsloth_hub_cache_dir", None)
            folder = os.path.dirname(
                hf_hub_download(name, "config.json", token = token, cache_dir = cache_dir)
            )
            # unsloth_zoo reads the default branch.
            if os.path.basename(folder) != getattr(model.config, "_commit_hash", None):
                return None
    except Exception:
        return None
    return None if _vocab_resized_since_load(model, folder) else folder


def _zoo_decodes(folder):
    """False if unsloth_zoo refuses this checkpoint's layout; the weights in memory may still be dense."""
    from unsloth_zoo import saving_utils

    fmt = saving_utils._compressed_packed_format(folder)
    if fmt is None:
        return True
    if fmt != "pack-quantized":
        return saving_utils._inspect_compressed_nvfp4(folder)[0] is None
    try:
        saving_utils._compressed_int_pack_schemes(folder)
    except RuntimeError:
        return False
    return True


def write_base_checkpoint_16bit(
    model,
    tokenizer,
    save_directory,
    token = None,
    dtype = None,
):
    """Stream the loaded checkpoint to 16-bit shard by shard, as a LoRA merge does. False if this model or the
    installed unsloth_zoo cannot: the caller then writes the weights held in memory."""
    if dtype is not None:
        return False
    from unsloth_zoo.saving_utils import merge_and_overwrite_lora

    if "without_adapter" not in inspect.signature(merge_and_overwrite_lora).parameters:
        return False
    folder = _unchanged_checkpoint_folder(model, token)
    if folder is None or not _zoo_decodes(folder):
        return False
    from ..save import _merge_base_resolver
    from .modelopt_nvfp4 import _source_is_modelopt_nvfp4

    if _source_is_modelopt_nvfp4(model.config._name_or_path, token):
        return False  # unsloth_zoo has no ModelOpt decode
    merge_and_overwrite_lora(
        _merge_base_resolver(False),
        model = model,
        tokenizer = tokenizer,
        save_directory = save_directory,
        token = token,
        save_method = "merged_16bit",
        output_dtype = _export_dtype(model),
        low_disk_space_usage = True,
        without_adapter = True,
    )
    return True


class _Tensors:
    """The two reads unsloth_zoo's FP8 decoder makes of a safetensors file, over a state dict."""

    def __init__(self, tensors):
        self.get_tensor = tensors.__getitem__


def _dense_state_dict(state_dict, quant, dtype):
    from unsloth_zoo import saving_utils

    if not isinstance(quant, dict):
        quant = quant.to_dict()
    block_size = saving_utils._fp8_block_size_of(quant)
    out = {}
    for key, value in state_dict.items():
        base, _, leaf = key.rpartition(".")
        quantized = base + ".weight" in state_dict or base + _PACKED in state_dict
        if (leaf in _COMPANIONS and quantized) or (
            quant.get("kv_cache_scheme") and _KV_CACHE_SCALE.search(key)
        ):
            continue
        packed = leaf == "weight_packed"
        if (packed and (value.dtype != torch.uint8 or f"{base}.weight_g_idx" in state_dict)) or (
            leaf == "weight"
            and f"{base}.weight_scale" in state_dict
            and not value.is_floating_point()
        ):
            raise RuntimeError(
                f"Unsloth: `{key}` is still quantized as {value.dtype}, which this export cannot decode. Nothing was "
                "written. Export with the LoRA adapter attached, before `merge_and_unload()`."
            )
        if packed:
            parts = [
                state_dict[f"{base}.{s}"].cpu() for s in ("weight_scale", "weight_global_scale")
            ]
            key, value = (
                base + ".weight",
                saving_utils._nvfp4_dequantize(value.cpu(), *parts).to(dtype),
            )
        elif value.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            tensors = {
                k: state_dict[k].cpu()
                for k in (key, *(f"{base}.{s}" for s in _COMPANIONS))
                if k in state_dict
            }
            value, _ = saving_utils._fp8_dequantize_weight(
                _Tensors(tensors), tensors, key, block_size
            )
            value = value.to(dtype)
        out[key] = value
    return out


def dense_state_dict(
    model,
    state_dict = None,
    dtype = None,
):
    """`state_dict` (default: the model's own) with NVFP4 / FP8 weights decoded on the CPU and their scales dropped."""
    dtype = dtype or _export_dtype(model)
    state_dict = model.state_dict() if state_dict is None else state_dict
    return _dense_state_dict(state_dict, _quantization_config(model), dtype)


@contextlib.contextmanager
def saved_as_dense(model):
    """Inside, save_pretrained writes `model` as an unquantized one."""
    from ..save import _detach_hf_quantizers

    detached = _detach_hf_quantizers(model)
    popped = []
    for config in (model.config, getattr(model.config, "text_config", None)):
        # transformers 4 drops the dtype, which is not JSON, only beside a quantization_config.
        for name in ("quantization_config", "_pre_quantization_dtype"):
            if config is not None and name in vars(config):
                popped.append((config, name, vars(config).pop(name)))
    try:
        yield
    finally:
        for config, name, value in popped:
            setattr(config, name, value)
        for owner, quantizer in detached:
            owner.hf_quantizer = quantizer
