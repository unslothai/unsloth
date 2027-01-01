# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""16-bit export of an NVFP4 / FP8 base without a LoRA adapter; save_pretrained would otherwise keep it quantized."""

import contextlib
import functools
import inspect
import os
import re
import threading
import weakref

import torch

__all__ = [
    "quantized_base_format",
    "has_bnb_weights",
    "has_torchao_weights",
    "write_base_checkpoint_16bit",
    "dense_state_dict",
    "saved_as_dense",
    "patch_packed_experts_save",
    "refuse_merged_4bit",
    "refuse_packed_merge",
]

_PACKED = ".weight_packed"
_COMPANIONS = (
    "weight_scale", "weight_scale_inv", "weight_global_scale", "weight_zero_point", "weight_shape", "weight_g_idx",
    "input_global_scale", "input_scale", "input_scale_ub", "input_zero_point", "output_scale", "output_zero_point",
    "activation_scale",
)  # fmt: skip
_EXPERT_STACKS = (".experts.gate_up_proj", ".experts.up_proj", ".experts.down_proj")
# transformers 5.14 to 5.20 call the compressed-tensors decode DecompressExperts; its reverse_op does nothing.
_DECODE_OPS = ("Dequantize", "DecompressExperts", "TorchAoDeserialize")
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


def _bnb_weights(model):
    """The first forward moves an 8-bit weight's SCB to the module's state."""
    if _method(_quantization_config(model)) != "bitsandbytes":
        return
    # Every alias: the state dict names each of them.
    for prefix, module in model.named_modules(remove_duplicate = False):
        for name, param in module.named_parameters(recurse = False, remove_duplicate = False):
            if param.is_floating_point():
                continue
            scale = getattr(param, "SCB", None)
            if scale is None and param.dtype == torch.int8:
                scale = getattr(getattr(module, "state", None), "SCB", None)
            if scale is not None or getattr(param, "quant_state", None) is not None:
                yield f"{prefix}.{name}" if prefix else name, param, scale


def has_bnb_weights(model):
    return next(_bnb_weights(model), None) is not None


def _dense_bnb_state_dict(model, dtype):
    print(
        "Unsloth: this model's weights are in bitsandbytes 4-bit or 8-bit, so they are written as the 16-bit values "
        "they decode to. To merge a LoRA into the original 16-bit weights instead, call save_pretrained_merged or "
        "save_pretrained_gguf on the LoRA model, without merge_and_unload()."
    )
    return dict(_dense_base_items(model, dtype, _bnb_weights(model)))


def _dense_base_items(
    model,
    dtype,
    packed,
    *,
    merged = None,
):
    from ..save import _planned_save_dtypes, _unmerged_copy

    state = model.state_dict()
    planned = _planned_save_dtypes(model, state, dtype) if merged is not None else {}
    weights = {name: (param, scale) for name, param, scale in packed if name in state}
    if weights:
        import bitsandbytes.functional as bnb_F
    for name in weights:
        base = name.rpartition(".")[0]
        state.pop(f"{base}.SCB", None)
        state.pop(f"{base}.weight_format", None)
    previous, layer = None, None
    for name, value in state.items():
        prefix, _, leaf = name.rpartition(".")
        if prefix in weights or prefix.rpartition(".")[0] in weights:
            continue
        if merged and prefix != previous:
            previous, layer = prefix, None
            if prefix in merged:
                layer = _unmerged_copy(merged[prefix])
        if layer is not None:
            value = getattr(layer, leaf)
        if name not in weights:
            yield name, value.to(planned[name]) if name in planned else value
            continue
        param, scale = weights[name]
        if layer is not None:
            param, scale = value, getattr(value, "SCB", None)
        if scale is None:
            dense = bnb_F.dequantize_4bit(param.data, param.quant_state)
            # A fused expert stack keeps its 3D shape beside the quant state.
            dense = dense.reshape(getattr(param, "_original_shape", None) or dense.shape)
        else:
            dense = param.data.float() * (scale.to(param.device).view(-1, 1) / 127.0)
        yield name, dense.to(device = "cpu", dtype = dtype)
        del dense, param


def write_streamed_merge_base(model, directory, dtype, merged):
    packed = list(_bnb_weights(model))
    if not packed and not merged:
        return False
    from .gguf_packed import _decoded_tables_beside, _dense_shard_bytes, _write_gguf_dense_base

    dtype = dtype or _export_dtype(model)
    items = _dense_base_items(model, dtype, packed, merged = merged)
    with saved_as_dense(model), _decoded_tables_beside(directory):
        _write_gguf_dense_base(model, directory, dtype, _dense_shard_bytes(), state_items = items)
    return True


def _is_torchao(value):
    return type(value).__module__.startswith("torchao.") and hasattr(value, "dequantize")


def _torchao_weights(model):
    """(name, weight) of every torchao quantized weight under every name, also after merge_and_unload()."""
    for prefix, module in model.named_modules(remove_duplicate = False):
        for name, param in module.named_parameters(recurse = False, remove_duplicate = False):
            if _is_torchao(param):
                yield f"{prefix}.{name}" if prefix else name, param


def has_torchao_weights(model):
    return isinstance(model, torch.nn.Module) and next(_torchao_weights(model), None) is not None


def _dense_torchao_state_dict(model, dtype):
    print(
        "Unsloth: this model's weights are in torchao's quantized format (load_in_fp8), so they are written as the "
        "16-bit values they decode to. To merge a LoRA into the original 16-bit weights instead, call "
        "save_pretrained_merged or save_pretrained_gguf on the LoRA model, without merge_and_unload()."
    )
    # The save functions run in inference mode, where detaching a torchao tensor raises.
    with torch.inference_mode(False), torch.no_grad():
        out = model.state_dict()
        for name, weight in _torchao_weights(model):
            if name in out:
                # One weight at a time: the GPU never holds a second copy of the model.
                out[name] = weight.dequantize().to(device = "cpu", dtype = dtype)
    return out


def quantized_base_format(model):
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


def refuse_packed_merge(
    model,
    save_method,
    token = None,
):
    """unsloth_zoo's refusal to merge into a GPTQ, AWQ or otherwise packed checkpoint, before a Hub repository exists."""
    from peft import PeftModel
    from unsloth_zoo import saving_utils
    from ..save import _is_adapter_save_method, _merge_base_resolver, _subfolder_merge_base

    subfolder = None
    if (
        isinstance(model, PeftModel)
        and not _is_adapter_save_method(save_method)
        and "merged_4bit" not in save_method
    ):
        subfolder = _subfolder_merge_base(model, token)
    refuse = getattr(saving_utils, "_refuse_packed_quant_base", None)
    quant = _quantization_config(model)
    if refuse is None or quant is None or not isinstance(model, PeftModel):
        return
    if _is_adapter_save_method(save_method):
        return
    name = getattr(model.config, "_name_or_path", "")
    if "merged_4bit" in save_method:
        refuse(quant, name, "merged_4bit")
        return
    try:
        refuse(quant, name, save_method)
        return
    except RuntimeError:
        pass
    # The merge reads this checkpoint, which is not packed when the model was quantized while loading.
    name = (subfolder or _merge_base_resolver(False))(name, load_in_4bit = False)
    name = saving_utils._merge_source_name(name, save_method)
    source = saving_utils._source_config_dict(name, token)
    refuse(saving_utils._find_quantization_config(source), name, save_method)


def _unchanged_checkpoint_folder(model, token = None):
    from unsloth._loaded_weights import names_other_weights
    from ..save import _attached_mtp_head, _vocab_resized_since_load

    if getattr(model, "_unsloth_full_finetuning", False) or getattr(
        model, "_unsloth_peft_unloaded", False
    ):
        return None
    if getattr(model, "_unsloth_reap_report", None) or _attached_mtp_head(model) is not None:
        return None
    if getattr(model, "_unsloth_hub_subfolder", None) or names_other_weights(model):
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
    if _vocab_resized_since_load(model, folder):
        return None
    from unsloth._loaded_weights import trained_since_load, weights_the_merge_leaves_out

    try:
        only = weights_the_merge_leaves_out(model)
    except ImportError:
        only = None
    return None if trained_since_load(model, folder, only) else folder


def _zoo_decodes(folder):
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


def _bnb_source_is_missing(model, folder, local_only):
    """The merge reads safetensors only, and downloads what is missing; weights in memory can be decoded instead."""
    from unsloth_zoo.saving_utils import _local_snapshot_is_complete

    if not has_bnb_weights(model) or _local_snapshot_is_complete(folder):
        return False
    return local_only or not any(name.endswith(".safetensors") for name in os.listdir(folder))


def write_base_checkpoint_16bit(
    model,
    tokenizer,
    save_directory,
    token = None,
    dtype = None,
    local_only = False,
):
    if dtype is not None:
        return False
    from unsloth_zoo.saving_utils import merge_and_overwrite_lora

    if "without_adapter" not in inspect.signature(merge_and_overwrite_lora).parameters:
        return False
    folder = _unchanged_checkpoint_folder(model, token)
    if folder is None or not _zoo_decodes(folder):
        return False
    if _bnb_source_is_missing(model, folder, local_only):
        return False
    from .loader_utils import checkpoint_folder_quant_method, fp8_source_checkpoint

    method = checkpoint_folder_quant_method(folder)
    if method == "bitsandbytes" or (
        method == "torchao" and not fp8_source_checkpoint(folder, token)
    ):
        return False  # already quantized on disk: decoded from the loaded weights instead
    from .._no_network import cache_with_the_base_of
    from ..save import _merge_base_resolver
    from .modelopt_nvfp4 import _source_is_modelopt_nvfp4

    with cache_with_the_base_of(model):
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
    def __init__(self, tensors):
        self.get_tensor = lambda key: tensors[key].cpu()


def _dense_state_dict(state_dict, quant, dtype):
    from unsloth_zoo import saving_utils
    from unsloth_zoo.packed_experts import is_packed_expert_param

    if not isinstance(quant, dict):
        quant = quant.to_dict()
    block_size = saving_utils._fp8_block_size_of(quant)
    out, scales = {}, []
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
        elif is_packed_expert_param(value):
            value = value.dequantize(dtype = dtype).cpu()
        elif value.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            value, companions = saving_utils._fp8_dequantize_weight(
                _Tensors(state_dict), state_dict, key, block_size
            )
            scales.extend(companions)
            value = value.to(dtype)
        out[key] = value
    for key in scales:
        out.pop(key, None)
    return out


def _with_readable_experts(model, state_dict):
    """`clone()` turns packed experts into plain codes without their scales; those of the model itself can stand in."""
    from unsloth_zoo.packed_experts import is_packed_expert_param

    readable = {}
    for name, live in model.named_parameters(remove_duplicate = False):
        given, packed = state_dict.get(name), is_packed_expert_param(live)
        if not isinstance(given, torch.Tensor) or not (packed or name.endswith(_EXPERT_STACKS)):
            continue
        if given.is_meta:  # as in Transformers, it only names the weight
            if packed:
                readable[name] = live
            continue
        if is_packed_expert_param(given) or given.is_floating_point():
            continue
        if not packed and not live.is_floating_point():
            continue
        if (
            not packed
            or live.is_meta
            or (given.dtype, given.shape) != (live.dtype, live.shape)
            or not torch.equal(given, live.data.to(given.device))
        ):
            raise ValueError(
                f"Unsloth: `{name}` in the given state dict holds packed values without what is needed to read them, "
                "and they are not those of the model, so they cannot be saved. Copy a state dict with "
                "`copy.deepcopy(model.state_dict())`."
            )
        readable[name] = live
    return {**state_dict, **readable} if readable else state_dict


def dense_state_dict(
    model,
    state_dict = None,
    dtype = None,
):
    dtype = dtype or _export_dtype(model)
    if state_dict is not None:
        state_dict = _with_readable_experts(model, state_dict)
    if state_dict is None and has_bnb_weights(model):
        return _dense_bnb_state_dict(model, dtype)
    if state_dict is None and has_torchao_weights(model):
        return _dense_torchao_state_dict(model, dtype)
    if state_dict is None:
        state_dict = model.state_dict()
    elif any(map(_is_torchao, state_dict.values())):
        with torch.inference_mode(False), torch.no_grad():
            state_dict = {
                k: v.dequantize().to(device = "cpu", dtype = dtype) if _is_torchao(v) else v
                for k, v in state_dict.items()
            }
    return _dense_state_dict(state_dict, _quantization_config(model), dtype)


def _targets(conversion):
    patterns = getattr(conversion, "_original_target_patterns", None)
    patterns = patterns or getattr(conversion, "target_patterns", None)
    return tuple(str(p).rstrip("$") for p in patterns or ())


def with_expert_merges(model, conversions):
    return _with_released(model, conversions, set(), True)


def _with_released(model, conversions, wanted, merges):
    from transformers.conversion_mapping import get_model_conversion_mapping

    kept = list(conversions or ())
    present = {_targets(c) for c in kept}
    for conversion in get_model_conversion_mapping(model, None, None):
        names = _targets(conversion)
        merge = merges and any(n.endswith(_EXPERT_STACKS) for n in names)
        if names and names not in present and (merge or names in wanted):
            kept.append(conversion)
    return kept


def _decodes(conversion):
    ops = getattr(conversion, "operations", None) or ()
    return any(type(op).__name__.endswith(_DECODE_OPS) for op in ops)


def _experts_were_decoded(model):
    return quantized_base_format(model) != "fp8" and any(
        _decodes(c) and any(f".{name}".endswith(_EXPERT_STACKS) for name in _targets(c))
        for c in vars(model).get("_weight_conversions") or ()
    )


def _release_conversions(model):
    """Load conversions without the quantizer's decode, which save_pretrained cannot undo."""
    conversions = vars(model).get("_weight_conversions")
    wanted = {_targets(c) for c in conversions or () if _decodes(c)}
    per_expert = getattr(model, "_unsloth_per_expert_checkpoint", False)
    if not wanted and not per_expert:
        return conversions
    kept = [c for c in conversions or () if not _decodes(c)]
    return _with_released(model, kept, wanted, per_expert)


def _nested_configs(config):
    """Transformers 4 sets _pre_quantization_dtype, which is not JSON, on vision and audio configs too."""
    yield config
    for value in list(vars(config).values()):
        if hasattr(value, "to_diff_dict"):
            yield from _nested_configs(value)


@contextlib.contextmanager
def saved_as_dense(
    model,
    state_dict = None,
    save_directory = None,
):
    """state_dict: what dense_state_dict decoded, so unsloth_zoo's save does not decode the packed experts again."""
    from unsloth_zoo.packed_experts import is_packed_expert_param

    from ..save import _detach_hf_quantizers
    from .modelopt_nvfp4 import FP8_TABLES_SAVED_ATTR

    conversions = vars(model).get("_weight_conversions")
    release = _release_conversions(model) if conversions is not None else None
    detached, popped, swapped = [], [], []
    try:
        detached = _detach_hf_quantizers(model)
        for config in _nested_configs(model.config):
            for name in ("quantization_config", "_pre_quantization_dtype", FP8_TABLES_SAVED_ATTR):
                if name in vars(config):
                    popped.append((config, name, vars(config).pop(name)))
        for name, param in model.named_parameters() if state_dict is not None else ():
            if is_packed_expert_param(param) and name in state_dict:
                owner, _, leaf = name.rpartition(".")
                swapped.append((model.get_submodule(owner), leaf, param, state_dict[name]))
        if release is not None:
            model._weight_conversions = release
        for owner, leaf, _, dense in swapped:
            owner._parameters[leaf] = torch.nn.Parameter(dense, requires_grad = False)
        yield
        if save_directory is not None:
            # An earlier quantized export's: it would mark the 16-bit weights as FP8 / NVFP4.
            with contextlib.suppress(FileNotFoundError):
                os.remove(os.path.join(save_directory, "hf_quant_config.json"))
    finally:
        for owner, leaf, param, _ in swapped:
            owner._parameters[leaf] = param
        if conversions is not None:
            model._weight_conversions = conversions
        for config, name, value in popped:
            setattr(config, name, value)
        for owner, quantizer in detached:
            owner.hf_quantizer = quantizer


def _reloaded_torchao(model):
    """A model from a torchao folder, as load_in_fp8 loads it: transformers 5 cannot turn its weights back into one."""
    return any(
        type(op).__name__ == "TorchAoDeserialize"
        for conversion in vars(model).get("_weight_conversions") or ()
        for op in getattr(conversion, "operations", None) or ()
    ) and has_torchao_weights(model)


_SAVE_LOCKS, _SAVE_LOCKS_GUARD = weakref.WeakKeyDictionary(), threading.Lock()


def _one_save_of(model):
    """`saved_as_dense` changes the model until the save ends, which a save in another thread must not see."""
    with _SAVE_LOCKS_GUARD:
        return _SAVE_LOCKS.setdefault(model, threading.RLock())


def patch_packed_experts_save():
    """Save packed experts (load_in_fp8 too) in 16 bit, no quantization config: loaders find experts by its names."""
    from transformers import PreTrainedModel

    original = PreTrainedModel.save_pretrained
    if getattr(original, "_unsloth_packed_experts_save", False):
        return

    @functools.wraps(original)
    def save_pretrained(self, save_directory, *args, **kwargs):
        with _one_save_of(self):
            return save_alone(self, save_directory, *args, **kwargs)

    def save_alone(self, save_directory, *args, **kwargs):
        torchao = _reloaded_torchao(self)
        if getattr(self, "_hf_peft_config_loaded", False) or not (
            torchao
            or (
                getattr(self, "_unsloth_per_expert_checkpoint", False)
                or _experts_were_decoded(self)
            )
            and quantized_base_format(self) is not None  # else the caller is in saved_as_dense
        ):
            return original(self, save_directory, *args, **kwargs)
        bound = inspect.signature(original).bind(self, save_directory, *args, **kwargs)
        try:
            dense = dense_state_dict(self, bound.arguments.get("state_dict"))
        except RuntimeError as error:
            print(
                f"Unsloth: the experts are saved in 16 bit next to quantized layers; vLLM may not read this. {error}"
            )
            return original(self, save_directory, *args, **kwargs)
        if not torchao:
            print("Unsloth: experts are saved in 16 bit, so the saved model has no quantization.")
        with saved_as_dense(self, dense, save_directory):
            bound.arguments["state_dict"] = dense
            return original(*bound.args, **bound.kwargs)

    save_pretrained._unsloth_packed_experts_save = True
    PreTrainedModel.save_pretrained = save_pretrained
