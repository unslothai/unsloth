# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

# Defensive imports: added in unsloth-zoo PR #526 and may not exist on older versions.
from unsloth_zoo.utils import Version
from importlib.metadata import version as importlib_version
from unsloth_zoo.hf_utils import dtype_from_config, HAS_TORCH_DTYPE
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from unsloth_zoo.llama_cpp import (
    convert_to_gguf,
    quantize_gguf,
    use_local_gguf,
    install_llama_cpp,
    check_llama_cpp,
    _download_convert_hf_to_gguf,
)

try:
    from unsloth_zoo.llama_cpp import LLAMA_CPP_DEFAULT_DIR, IS_WINDOWS
except ImportError:
    import sys
    IS_WINDOWS = sys.platform == "win32"
    LLAMA_CPP_DEFAULT_DIR = "llama.cpp"
# Without bnb, peft does not export its Linear4bit either; these stand-ins only feed isinstance checks.
try:
    from bitsandbytes.nn import Linear4bit as Bnb_Linear4bit
    from peft.tuners.lora import Linear4bit as Peft_Linear4bit
except Exception:

    class Bnb_Linear4bit:
        pass

    class Peft_Linear4bit:
        pass


from peft.tuners.lora import Linear as Peft_Linear
from typing import Optional, Callable, Union, List
import sys
import threading
import math
import requests
import torch
import os
import json
import shutil
import tempfile
import gc
import time
import contextvars
import copy
import functools
from transformers.models.llama.modeling_llama import logger

try:
    from .kernels import fast_dequantize, QUANT_STATE, get_lora_master_parameters_bias
except ImportError:
    # No Triton (macOS CPU): only merging LoRA into 4-bit weights needs these, so a LoRA-only export must not.
    def _lazy_kernel(name):
        def call(*args, **kwargs):
            from . import kernels
            return getattr(kernels, name)(*args, **kwargs)

        call.__name__ = name
        return call

    fast_dequantize = _lazy_kernel("fast_dequantize")
    QUANT_STATE = _lazy_kernel("QUANT_STATE")
    get_lora_master_parameters_bias = _lazy_kernel("get_lora_master_parameters_bias")
import subprocess
import traceback
import psutil
import collections
import contextlib
import re
from .models.loader_utils import (
    get_model_name,
    checkpoint_folder_quant_method,
    get_16bit_model_name,
    prequantized_snapshot_original,
    keep_compile_settings,
    sync_load_when_quantizing,
    _LOADED_CACHE_DIR_ATTR,
    _resolve_hub_repo_cached_file,
    _tokenizer_cache_dir,
    _tokenizer_revision,
    _tokenizer_wants_local_only,
)
from .models._decode_promote import whole_layers_for_export
from .models._fp8_int4_export import savable_torchao_config
from .models._utils import (
    _ROOT_AUX_PREFETCH_PATTERNS,
    _is_unsloth_pipeline_parallel,
    _is_unsloth_tensor_parallel,
    _refuse_model_parallel_export,
    _convert_torchao_model,
    _merged_torchao_config_for_peft_qat,
    _finite_float8_zero_scales,
    _peft_merged_module_name,
    _peft_untied_lm_head,
    _strip_torchao_fake_quantization,
    RESIDUAL_INIT_LORA_WEIGHTS,
    lora_relative_to_original_base,
    lora_saved_relative_to_original_base,
    map_through_disk,
    is_bfloat16_supported,
)
from ._saved_layouts import _WEIGHTS_BEFORE, _replaces_the_other_layout
from ._lora_gguf_converter import LORA_CONVERTER_RUNNER as _LORA_CONVERTER_RUNNER
from .lora_server import is_lora_server, save_lora_server, warn_expert_lora_servers
from .models.mistral_format import raise_if_merging_mistral_format_view
from .models.inkling2 import (
    inkling2_lora_gguf_adapter,
    inkling2_release_dtype,
    is_inkling2_config,
    raise_if_merging_inkling2,
    save_inkling2_merged_16bit,
)
from .models.nemochonk import is_nemochonk, nemochonk_merge_base, raise_if_merging_nemochonk
from .ollama_template_mappers import (
    OLLAMA_TEMPLATES,
    MODEL_TO_OLLAMA_TEMPLATE_MAPPER,
    _format_ollama_system_line,
)
from .device_type import DEVICE_TYPE, clean_gpu_cache
from transformers import ProcessorMixin, PreTrainedTokenizerBase
from huggingface_hub import HfApi

try:
    from huggingface_hub import get_token
except:
    try:
        from huggingface_hub.utils import get_token
    except:
        from huggingface_hub.utils._token import get_token
from pathlib import Path
from peft import PeftModelForCausalLM, PeftModel
from peft.tuners.tuners_utils import BaseTuner, BaseTunerLayer
from peft.utils.other import AuxiliaryTrainingWrapper
from ._adapter_side_files import (
    MTP_HEAD_FILES,
    install as _install_adapter_side_files,
    loaded_from as _loaded_from,
)

_install_adapter_side_files()


def _unload_changes_base(tuner):
    for config in tuner.peft_config.values():
        if getattr(config, "modules_to_save", None) or getattr(config, "bias", "none") != "none":
            return True
        init = getattr(config, "init_lora_weights", None)
        # Residual initializers such as PiSSA subtract from the base even without a merge.
        if isinstance(init, str) and init.lower() not in ("gaussian", "eva", "orthogonal"):
            return True
    return any(isinstance(m, BaseTunerLayer) and m.merged for m in tuner.modules())


def _whole_q_galore_weights(model):
    q_galore = sys.modules.get("unsloth.optimizers.q_galore_adamw")
    if q_galore is not None and isinstance(model, torch.nn.Module):
        q_galore.restore_whole_weights(model)


def _mark_peft_unloads():
    for name in ("merge_and_unload", "unload"):
        original = getattr(BaseTuner, name)
        if getattr(original, "_unsloth_marks_unload", False):
            continue

        @functools.wraps(original)
        def marking(
            self,
            *args,
            _original = original,
            _merges = name == "merge_and_unload",
            **kwargs,
        ):
            _whole_q_galore_weights(self)
            merged = _merges or _unload_changes_base(self)
            model = _original(self, *args, **kwargs)
            model._unsloth_peft_unloaded = True
            if merged:
                model._unsloth_peft_merged = True
            return model

        marking._unsloth_marks_unload = True
        setattr(BaseTuner, name, marking)


_mark_peft_unloads()


def _collect_garbage(
    passes = 3,
    before = None,
    after = None,
):
    """Up to `passes` gc.collect() passes; stops after one that ran and found nothing (it ran no finalizer, so
    the next finds nothing either). gc.callbacks, a non-zero result, or a pass skipped while another thread
    collects (returns 0, stats unmoved) keep every pass."""
    for _ in range(passes):
        if before is not None:
            before()
        seen = gc.get_stats()[2]
        found = gc.collect()
        ran = gc.get_stats()[2]
        if after is not None:
            after()
        if (
            found == 0
            and not gc.callbacks
            and ran["collections"] == seen["collections"] + 1
            and ran["collected"] == seen["collected"]
            and ran["uncollectable"] == seen["uncollectable"]
        ):
            break


__all__ = [
    "print_quantization_methods",
    "unsloth_save_model",
    "save_to_gguf",
    "patch_saving_functions",
    "create_huggingface_repo",
    "unsloth_save_pretrained_openvino",
    "unsloth_push_to_hub_openvino",
]

LLAMA_CPP_TARGETS = [
    "llama-quantize",
    "llama-cli",
    "llama-server",
]

# is_kaggle_environment needs a real kernel: the Kaggle CLI reads KAGGLE_* variables on ordinary laptops.
from .disk_utils import (
    KAGGLE_TMP,
    is_colab_environment,
    is_kaggle_environment,
    estimate_gguf_export_bytes,
    free_bytes,
    gguf_folder_name,
    kaggle_tmp_redirect,
    logical_numel,
    model_16bit_bytes,
)
from .out_of_memory import out_of_memory_errors

IS_COLAB_ENVIRONMENT = is_colab_environment()
IS_KAGGLE_ENVIRONMENT = is_kaggle_environment()

LLAMA_WEIGHTS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
LLAMA_LAYERNORMS = (
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
    "self_attn.q_norm",
    "self_attn.k_norm",
)

# See llama.cpp examples/quantize/quantize.cpp#L19 and mlabonne.github.io Quantize_Llama_2_models_using_ggml.
ALLOWED_QUANTS = {
    "not_quantized": "Recommended. Fast conversion. Slow inference, big files.",
    "fast_quantized": "Recommended. Fast conversion. OK inference, OK file size.",
    "quantized": "Recommended. Slow conversion. Fast inference, small files.",
    "f32": "Not recommended. Retains 100% accuracy, but super slow and memory hungry.",
    "bf16": "Bfloat16 - Fastest conversion + retains 100% accuracy. Slow and memory hungry.",
    "f16": "Float16  - Fastest conversion + retains 100% accuracy. Slow and memory hungry.",
    "q8_0": "Fast conversion. High resource use, but generally acceptable.",
    "q4_k_m": "Recommended. Uses Q6_K for half of the attention.wv and feed_forward.w2 tensors, else Q4_K",
    "q5_k_m": "Recommended. Uses Q6_K for half of the attention.wv and feed_forward.w2 tensors, else Q5_K",
    "q2_k": "Uses Q4_K for the attention.vw and feed_forward.w2 tensors, Q2_K for the other tensors.",
    "q2_k_l": "Unsloth preset from unsloth_zoo: Q2_K with higher precision token embeddings, output and feed_forward.w2 tensors.",
    "q3_k_l": "Uses Q5_K for the attention.wv, attention.wo, and feed_forward.w2 tensors, else Q3_K",
    "q3_k_m": "Uses Q4_K for the attention.wv, attention.wo, and feed_forward.w2 tensors, else Q3_K",
    "q3_k_s": "Uses Q3_K for all tensors",
    "q4_0": "Original quant method, 4-bit.",
    "q4_1": "Higher accuracy than q4_0 but not as high as q5_0. However has quicker inference than q5 models.",
    "q4_k_s": "Uses Q4_K for all tensors",
    "q4_k": "alias for q4_k_m",
    "q5_k": "alias for q5_k_m",
    "q5_0": "Higher accuracy, higher resource usage and slower inference.",
    "q5_1": "Even higher accuracy, resource usage and slower inference.",
    "q5_k_s": "Uses Q5_K for all tensors",
    "q6_k": "Uses Q6_K for all tensors",
    "q3_k_xs": "3-bit extra small quantization",
}

# IQ quants need an importance matrix; llama.cpp refuses them without one, so they are only accepted when imatrix_file=... is supplied.
IMATRIX_QUANTS = {
    "iq1_s": "1.56 bpw. Smallest, lowest quality. Needs an imatrix.",
    "iq1_m": "1.75 bpw. Very small. Needs an imatrix.",
    "iq2_xxs": "2.06 bpw. Needs an imatrix.",
    "iq2_xs": "2.31 bpw. Needs an imatrix.",
    "iq2_s": "2.5 bpw. Needs an imatrix.",
    "iq2_m": "2.7 bpw. Needs an imatrix.",
    "iq3_xxs": "3.06 bpw. Needs an imatrix.",
    "iq3_s": "3.44 bpw. Needs an imatrix.",
    "iq3_m": "3.66 bpw. Needs an imatrix.",
    "iq4_nl": "4.5 bpw non-linear. Benefits from an imatrix.",
    "iq4_xs": "4.25 bpw. Benefits from an imatrix.",
}


def _check_quant_method(quant_method, has_imatrix):
    """quant_method must already be lowercased with aliases resolved."""
    if quant_method in IMATRIX_QUANTS:
        if not has_imatrix:
            raise RuntimeError(
                f"Unsloth: quant method '{quant_method}' is an IQ low-bit quant that requires an "
                "importance matrix. Pass imatrix_file=True (to fetch the upstream Unsloth imatrix) "
                "or imatrix_file='/path/to/imatrix' to save_pretrained_gguf / push_to_hub_gguf."
            )
    elif quant_method not in ALLOWED_QUANTS.keys():
        error = f"Unsloth: Quant method = [{quant_method}] not supported. Choose from below:\n"
        for key, value in ALLOWED_QUANTS.items():
            error += f"[{key}] => {value}\n"
        for key, value in IMATRIX_QUANTS.items():
            error += f"[{key}] => {value} (needs imatrix_file)\n"
        raise RuntimeError(error)


def _describe_exception(exc) -> str:
    """str(exc) is empty for an exception without args, so lead with the type."""
    text = str(exc).strip()
    name = type(exc).__name__
    return f"{name}: {text}" if text else name


def has_curl():
    return shutil.which("curl") is not None


CURL_FLAG = "-DLLAMA_CURL=ON" if has_curl() else "-DLLAMA_CURL=OFF"


# alias -> (scheme, needs_calibration, dir suffix); only static activation scales need calibration.
COMPRESSED_EXPORT_SCHEMES = {
    "fp8": ("FP8_DYNAMIC", False, "fp8"),
    "fp8_dynamic": ("FP8_DYNAMIC", False, "fp8"),
    "dynamic_fp8": ("FP8_DYNAMIC", False, "fp8"),
    "w8a8_fp8": ("FP8_DYNAMIC", False, "fp8"),
    "fp8_static": ("FP8", True, "fp8-static"),
    "static_fp8": ("FP8", True, "fp8-static"),
    "fp8_block": ("FP8_BLOCK", False, "fp8-block"),
    "block_fp8": ("FP8_BLOCK", False, "fp8-block"),
    "int8": ("INT8", False, "int8"),
    "w8a8": ("W8A8", False, "w8a8"),
    "w8a8_int8": ("W8A8", False, "w8a8"),
    "w8a16": ("W8A16", False, "w8a16"),
    "int8_weight": ("W8A16", False, "w8a16"),
    "w4a16": ("W4A16", False, "w4a16"),
    "int4": ("W4A16", False, "w4a16"),
    "int4_weight": ("W4A16", False, "w4a16"),
    "w4a16_asym": ("W4A16_ASYM", False, "w4a16-asym"),
    "w4a8": ("W4A8", False, "w4a8"),
    "w4afp8": ("W4AFP8", False, "w4afp8"),
    "mxfp8": ("MXFP8", False, "mxfp8"),
    "w8a8_mxfp8": ("MXFP8", False, "mxfp8"),
    "mxfp4": ("MXFP4", False, "mxfp4"),
    "w4a4_mxfp4": ("MXFP4", False, "mxfp4"),
    "mxfp4a16": ("MXFP4A16", False, "mxfp4a16"),
    "w4a16_mxfp4": ("MXFP4A16", False, "mxfp4a16"),
    "nvfp4": ("NVFP4", True, "nvfp4"),
    "w4a4_nvfp4": ("NVFP4", True, "nvfp4"),
    "nvfp4a16": ("NVFP4A16", False, "nvfp4a16"),
    "w4a16_nvfp4": ("NVFP4A16", False, "nvfp4a16"),
}


# alias -> (kind, sibling suffix); FP8 writes safetensors, INT8 writes .bin.
TORCHAO_EXPORT_SCHEMES = {
    "torchao_fp8": ("fp8", "torchao-fp8"),
    "torchao_int8": ("int8", "torchao-int8"),
    "portable_fp8": ("fp8", "torchao-fp8"),
    "portable_int8": ("int8", "torchao-int8"),
}


def _normalize_safe_serialization(safe_serialization):
    """None is falsy to peft and transformers, which would then write a .bin pickle (unsloth#1792)."""
    return True if safe_serialization is None else safe_serialization


@contextmanager
def _save_bare_params4bit_quant_state(model):
    """Without bitsandbytes quant state entries, saved bare Params4bit bytes cannot be reloaded."""
    try:
        from bitsandbytes.nn import Linear4bit, Params4bit
    except Exception:
        yield
        return
    if not callable(getattr(model, "modules", None)):
        yield
        return
    handles = []
    try:
        for module in model.modules():
            if isinstance(module, Linear4bit):
                continue
            names = [
                name
                for name, param in module.named_parameters(recurse = False)
                if isinstance(param, Params4bit) and getattr(param, "quant_state", None) is not None
            ]
            if not names:
                continue

            def _hook(
                module,
                state_dict,
                prefix,
                local_metadata,
                _names = tuple(names),
                _dense = _saves_params4bit_dequantized(module),
            ):
                for name in _names:
                    if prefix + name not in state_dict:
                        continue
                    if _dense:
                        state_dict[prefix + name] = _dequantized_params4bit(getattr(module, name))
                        continue
                    quant_state = getattr(module, name).quant_state
                    for key, value in quant_state.as_dict(packed = True).items():
                        state_dict[f"{prefix}{name}.{key}"] = value.detach()

            handles.append(module._register_state_dict_hook(_hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


def _saves_params4bit_dequantized(module):
    """Inkling 2 has no bitsandbytes quantization config, so saved NF4 expert bytes could not be reloaded."""
    try:
        from .models.inkling2_packed import is_inkling2_nf4_experts
    except Exception:
        return False
    return is_inkling2_nf4_experts(module)


def _dequantized_params4bit(param):
    from .models.inkling2_packed import inkling2_nf4_expert_dense
    return inkling2_nf4_expert_dense(param, device = "cpu")


def _add_bare_params4bit_quant_state(model, state_dict):
    """A caller-supplied state_dict predates the quant state hooks, and transformers writes it as given."""
    if not isinstance(state_dict, dict) or not callable(getattr(model, "named_modules", None)):
        return state_dict
    try:
        from bitsandbytes.nn import Linear4bit, Params4bit
    except Exception:
        return state_dict
    added = {}
    for module_name, module in model.named_modules():
        if isinstance(module, Linear4bit):
            continue
        for name, param in module.named_parameters(recurse = False):
            if not isinstance(param, Params4bit) or getattr(param, "quant_state", None) is None:
                continue
            key = f"{module_name}.{name}" if module_name else name
            if key not in state_dict:
                continue
            supplied = state_dict[key]
            if _saves_params4bit_dequantized(module) and _is_live_params4bit_data(param, supplied):
                added[key] = _dequantized_params4bit(param)
                continue
            quant_state = _supplied_params4bit_quant_state(param, supplied)
            if quant_state is None:
                continue
            missing = {
                f"{key}.{entry}": value
                for entry, value in quant_state.as_dict(packed = True).items()
                if f"{key}.{entry}" not in state_dict
            }
            if not missing:
                continue
            if quant_state is param.quant_state and not _is_live_params4bit_data(param, supplied):
                # Packed bytes from elsewhere: the live parameter's absmax would silently corrupt the save.
                raise ValueError(
                    f"Unsloth: the `state_dict` passed to `save_pretrained` holds 4-bit packed "
                    f"`{key}` that is not this model's parameter, and has no quantization state "
                    f"for it ({', '.join(sorted(missing))}). Include those entries in the "
                    f"`state_dict`, or save without passing one."
                )
            added.update({k: v.detach() for k, v in missing.items()})
    if not added:
        return state_dict
    out = dict(state_dict)
    out.update(added)
    return out


_PARAMS4BIT_COMPARE_CHUNK_BYTES = 64 * 1024 * 1024


def _packed_bytes_equal(a, b):
    # Float quant_storage packs NaN / +-0 byte patterns: torch.equal would misjudge them.
    if a.is_floating_point() or a.is_complex():
        a = a.contiguous().reshape(-1).view(torch.uint8)
        b = b.contiguous().reshape(-1).view(torch.uint8)
    return torch.equal(a, b)


def _is_live_params4bit_data(param, value):
    """Compares bounded slices on value's device: a CPU state_dict never pulls a full tensor onto the GPU."""
    if not isinstance(value, torch.Tensor):
        return False
    if value.shape != param.shape or value.dtype != param.dtype:
        return False
    live = param.data.detach()
    value = value.detach()
    if value.device == live.device and value.data_ptr() == live.data_ptr():
        return True
    if value.device.type == "meta" or live.device.type == "meta":
        return False
    if value.numel() == 0:
        return True
    chunk_bytes = _PARAMS4BIT_COMPARE_CHUNK_BYTES
    if live.is_contiguous() and value.is_contiguous():
        live_flat, value_flat = live.reshape(-1), value.reshape(-1)
        step = max(1, chunk_bytes // max(1, live.element_size()))
        for start in range(0, live_flat.numel(), step):
            live_chunk = live_flat[start : start + step].to(value.device)
            if not _packed_bytes_equal(live_chunk, value_flat[start : start + step]):
                return False
        return True
    if live.dim() == 0:
        return bool(_packed_bytes_equal(live.to(value.device), value))
    row_bytes = max(1, live[0].numel() * live.element_size())
    step = max(1, chunk_bytes // row_bytes)
    for start in range(0, live.shape[0], step):
        live_chunk = live[start : start + step].to(value.device)
        if not _packed_bytes_equal(live_chunk, value[start : start + step]):
            return False
    return True


def _supplied_params4bit_quant_state(param, value):
    """The caller must check that value is the live data before using the live quant_state."""
    own = getattr(value, "quant_state", None)
    if own is not None and hasattr(own, "as_dict"):
        return own
    if not isinstance(value, torch.Tensor):
        return None
    if value.shape != param.shape or value.dtype != param.dtype:
        return None
    return param.quant_state


def _with_bare_params4bit_state_dict(model, original, args, kwargs):
    if "state_dict" in kwargs:
        kwargs = dict(
            kwargs, state_dict = _add_bare_params4bit_quant_state(model, kwargs["state_dict"])
        )
        return args, kwargs
    if not args:
        return args, kwargs
    import inspect

    try:
        bound = inspect.signature(original).bind_partial(*args, **kwargs)
    except (TypeError, ValueError):
        return args, kwargs
    if bound.arguments.get("state_dict") is None:
        return args, kwargs
    bound.arguments["state_dict"] = _add_bare_params4bit_quant_state(
        model, bound.arguments["state_dict"]
    )
    return bound.args, bound.kwargs


def _filter_push_to_hub_kwargs(push_fn, kwargs):
    """transformers 5 push_to_hub rejects use_temp_dir and safe_serialization, so probe the signature."""
    import inspect

    try:
        parameters = inspect.signature(push_fn).parameters
    except (TypeError, ValueError):
        return dict(kwargs)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return dict(kwargs)
    kept = {k: v for k, v in kwargs.items() if k in parameters}
    dropped = [k for k in kwargs if k not in parameters]
    reportable = sorted(
        key
        for key in dropped
        if key != "use_temp_dir" and not (key == "safe_serialization" and kwargs[key])
    )
    if reportable:
        logger.warning_once(
            f"Unsloth: this transformers no longer accepts {reportable} on `push_to_hub`, "
            "so they were not applied to the upload."
        )
    return kept


def _honours_safe_serialization(save_fn):
    """transformers 5 may silently absorb safe_serialization=False in **kwargs; True when it cannot tell."""
    import inspect

    try:
        parameters = inspect.signature(save_fn).parameters
    except (TypeError, ValueError):
        return True
    if "safe_serialization" in parameters:
        return True
    return not any(
        p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        for p in parameters.values()
    )


def _is_adapter_save_method(save_method):
    """Studio passes None for whisper, which is not an adapter save."""
    if not isinstance(save_method, str):
        return False
    save_method = save_method.lower().strip().replace("-", "_").replace(" ", "_")
    return save_method in ("lora", "lora_server")


def _normalize_torchao_method(save_method):
    if not isinstance(save_method, str):
        return None
    key = save_method.lower().strip().replace("-", "_").replace(" ", "_")
    return TORCHAO_EXPORT_SCHEMES.get(key)


def _loaded_via_remote_code(obj):
    """A transformers_modules class proves the load ran approved remote code; a static auto_map does not."""
    seen = set()
    queue = [obj]
    while queue and len(seen) < 16:
        node = queue.pop(0)
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        # __module__ can be None on dynamically created or C-extension classes.
        module = getattr(type(node), "__module__", None)
        if isinstance(module, str) and module.startswith("transformers_modules"):
            return True
        if hasattr(node, "get_base_model"):
            try:
                queue.append(node.get_base_model())
            except Exception:
                pass
        for attr in (
            "base_model",
            "model",
            "tokenizer",
            "image_processor",
            "feature_extractor",
            "video_processor",
        ):
            queue.append(getattr(node, attr, None))
    return False


def _gguf_remote_code_approved(model, tokenizer = None):
    try:
        if getattr(model, "_unsloth_trust_remote_code", False) is True:
            return True
    except Exception:
        pass
    return _loaded_via_remote_code(model) or _loaded_via_remote_code(tokenizer)


@contextmanager
def _gguf_converter_remote_code(approved):
    """Unless approved, an uncreatable HF_MODULES_CACHE stops the converter child importing auto_map code."""
    if approved:
        yield
        return
    existing = os.environ.get("HF_MODULES_CACHE")
    os.environ["HF_MODULES_CACHE"] = os.path.join(os.path.abspath(__file__), "no_remote_code")
    try:
        yield
    finally:
        if existing is None:
            os.environ.pop("HF_MODULES_CACHE", None)
        else:
            os.environ["HF_MODULES_CACHE"] = existing


def _converter_text_only_config(config):
    if config.get("architectures") == ["PhimoeForCausalLM"]:
        # What transformers saves; the published checkpoints say PhiMoE.
        return {**config, "architectures": ["PhiMoEForCausalLM"]}
    if config.get("model_type") == "glm5_next_text":
        from .models.gguf_packed_archs import glm5_next_lora_gguf_base_config
        return glm5_next_lora_gguf_base_config(config)
    if config.get("model_type") == "muse_glimmer_text":
        from .models.muse_glimmer import muse_glimmer_full_config
        return muse_glimmer_full_config(config)
    return None


@contextmanager
def _gguf_converter_text_only_config(directory):
    """convert_hf_to_gguf.py knows only the ForConditionalGeneration class, so swap in its config for the run."""
    path = os.path.join(str(directory), "config.json")
    try:
        with open(path, "rb") as f:
            original = f.read()
        config = json.loads(original)
    except (OSError, ValueError):
        config = {}
    full = _converter_text_only_config(config)
    if full is None:
        yield
        return

    try:
        with open(path, "w", encoding = "utf-8") as f:
            json.dump(full, f, indent = 2)
        yield
    finally:
        # A tight disk may have deleted the merged folder by now.
        if os.path.exists(path):
            with open(path, "wb") as f:
                f.write(original)


def _normalize_compressed_method(save_method):
    if not isinstance(save_method, str):
        return None
    key = save_method.lower().strip().replace("-", "_").replace(" ", "_")
    # torchao aliases route to the torchao path, so skip them before the "fp8" near-miss check.
    if key in TORCHAO_EXPORT_SCHEMES:
        return None
    if key in COMPRESSED_EXPORT_SCHEMES:
        return COMPRESSED_EXPORT_SCHEMES[key]
    if any(tag in key for tag in ("fp8", "fp4", "mxfp", "nvfp", "w4a", "w8a", "int4", "int8")):
        supported = ", ".join(sorted(COMPRESSED_EXPORT_SCHEMES.keys()))
        raise RuntimeError(
            f"Unsloth: save_method='{save_method}' is not a supported compressed export.\n"
            f"Supported compressed-tensors export methods: {supported}"
        )
    return None


def _is_cmake_only_llama_cpp(llama_cpp_dir: str = "llama.cpp") -> bool:
    """A missing or empty checkout returns False, so the caller probes make and fails loudly."""
    makefile_path = os.path.join(llama_cpp_dir, "Makefile")
    if not os.path.exists(makefile_path):
        return os.path.exists(os.path.join(llama_cpp_dir, "CMakeLists.txt"))
    try:
        with open(makefile_path, "r", encoding = "utf-8", errors = "ignore") as f:
            content = f.read(4096).lower()
            if "cmake" in content and "deprecated" in content:
                return True
            if "build system changed" in content:
                return True
    except (IOError, OSError):
        pass
    return False


def print_quantization_methods():
    for key, value in ALLOWED_QUANTS.items():
        print(f'"{key}"  ==> {value}')
    print("\nIQ low-bit quants (save_pretrained_gguf(..., imatrix_file=True or '...path')):")
    for key, value in IMATRIX_QUANTS.items():
        print(f'"{key}"  ==> {value}')
    print("\nCompressed-tensors export (save_pretrained_merged(..., save_method=...), for vLLM):")
    seen = set()
    for key, (scheme, needs_calib, _suffix) in COMPRESSED_EXPORT_SCHEMES.items():
        if scheme in seen:
            continue
        seen.add(scheme)
        note = "needs calibration data" if needs_calib else "data-free"
        print(f'"{key}"  ==> llm-compressor {scheme} ({note})')


def check_if_sentencepiece_model(model, temporary_location = "_unsloth_sentencepiece_temp"):
    if not hasattr(model, "_saved_temp_tokenizer"):
        return False

    temp_tokenizer = model._saved_temp_tokenizer
    sentencepiece_model = False
    file_location = os.path.join(temporary_location, temp_tokenizer.name_or_path)
    created_folder = False
    if not os.path.exists(file_location):
        created_folder = True
        os.makedirs(file_location)
    temp_tokenizer.save_pretrained(file_location)
    if os.path.isfile(f"{file_location}/tokenizer.model"):
        sentencepiece_model = True
    if created_folder:
        shutil.rmtree(file_location, ignore_errors = True)
    return sentencepiece_model


_TOKENIZER_MODEL_CACHE = {}


def _has_tokenizer_model(tokenizer, token = None):
    tokenizer = tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer
    if tokenizer is None:
        return False

    source = getattr(tokenizer, "name_or_path", None)
    if not isinstance(source, str) or not source:
        return False
    if os.path.isdir(source):
        return os.path.isfile(os.path.join(source, "tokenizer.model"))
    # Refs of one repo can differ in whether they ship the asset, so memoize per ref.
    revision = _tokenizer_revision(tokenizer)
    cache_key = (source, revision)
    if cache_key in _TOKENIZER_MODEL_CACHE:
        return _TOKENIZER_MODEL_CACHE[cache_key]

    # Hub repo id: probe the local cache before model_info (#7481).
    cache_dir = _tokenizer_cache_dir(tokenizer) or os.environ.get("HF_HUB_CACHE")
    if not cache_dir:
        hf_home = os.environ.get("HF_HOME")
        if hf_home:
            cache_dir = os.path.join(hf_home, "hub")

    cached_path = _resolve_hub_repo_cached_file(
        source,
        "tokenizer.model",
        token = token,
        local_files_only = True,
        cache_dir = cache_dir,
        revision = revision,
    )
    if cached_path is not None:
        _TOKENIZER_MODEL_CACHE[cache_key] = True
        return True

    if _tokenizer_wants_local_only(tokenizer):
        return False

    try:
        repo_info = HfApi(token = token).model_info(source, revision = revision, files_metadata = False)
    except Exception:
        return False

    has_tokenizer_model = any(
        sibling.rfilename == "tokenizer.model" for sibling in (repo_info.siblings or [])
    )
    _TOKENIZER_MODEL_CACHE[cache_key] = has_tokenizer_model
    return has_tokenizer_model


def _preserve_sentencepiece_tokenizer_assets(
    tokenizer,
    save_directory,
    token = None,
):
    tokenizer = tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer
    if tokenizer is None or not os.path.isdir(save_directory):
        return

    tokenizer_config_path = os.path.join(save_directory, "tokenizer_config.json")
    if os.path.isfile(tokenizer_config_path):
        desired_added_tokens_decoder = {}
        for token_id, added_token in getattr(tokenizer, "added_tokens_decoder", {}).items():
            desired_added_tokens_decoder[str(token_id)] = {
                "content": getattr(added_token, "content", str(added_token)),
                "single_word": getattr(added_token, "single_word", False),
                "lstrip": getattr(added_token, "lstrip", False),
                "rstrip": getattr(added_token, "rstrip", False),
                "normalized": getattr(added_token, "normalized", True),
                "special": getattr(added_token, "special", False),
            }
        if desired_added_tokens_decoder:
            with open(tokenizer_config_path, "r", encoding = "utf-8") as file:
                tokenizer_config = json.load(file)
            if tokenizer_config.get("added_tokens_decoder") != desired_added_tokens_decoder:
                tokenizer_config["added_tokens_decoder"] = desired_added_tokens_decoder
                with open(tokenizer_config_path, "w", encoding = "utf-8") as file:
                    json.dump(tokenizer_config, file, indent = 2, ensure_ascii = False)
                    file.write("\n")
                logger.warning_once(
                    f"Unsloth: Restored added_tokens_decoder metadata in {tokenizer_config_path}."
                )

    tokenizer_model = os.path.join(save_directory, "tokenizer.model")
    downloaded_path = None
    if not os.path.isfile(tokenizer_model) and _has_tokenizer_model(
        tokenizer,
        token = token,
    ):
        source = getattr(tokenizer, "name_or_path", None)
        if isinstance(source, str) and source:
            if os.path.isdir(source):
                local_path = os.path.join(source, "tokenizer.model")
                if os.path.isfile(local_path):
                    downloaded_path = local_path
            else:
                cache_dir = _tokenizer_cache_dir(tokenizer) or os.environ.get("HF_HUB_CACHE")
                if not cache_dir:
                    hf_home = os.environ.get("HF_HOME")
                    if hf_home:
                        cache_dir = os.path.join(hf_home, "hub")

                cached_path = _resolve_hub_repo_cached_file(
                    source,
                    "tokenizer.model",
                    token = token,
                    local_files_only = True,
                    cache_dir = cache_dir,
                    revision = _tokenizer_revision(tokenizer),
                )
                if cached_path is not None:
                    downloaded_path = cached_path
                else:
                    from huggingface_hub import hf_hub_download
                    try:
                        downloaded_path = hf_hub_download(
                            repo_id = source,
                            filename = "tokenizer.model",
                            token = token,
                            local_files_only = _tokenizer_wants_local_only(tokenizer),
                            cache_dir = cache_dir,
                            revision = _tokenizer_revision(tokenizer),
                        )
                    except Exception:
                        downloaded_path = None

    if not os.path.isfile(tokenizer_model) and downloaded_path is not None:
        shutil.copy2(downloaded_path, tokenizer_model)
        logger.warning_once(
            f"Unsloth: Preserved sentencepiece asset `tokenizer.model` in {save_directory}."
        )


def _detach_hf_quantizers(model):
    """Returns (owner, quantizer) pairs to restore."""
    detached = []
    modules = model.modules() if callable(getattr(model, "modules", None)) else (model,)
    for module in modules:
        quantizer = vars(module).get("hf_quantizer")
        if quantizer is not None:
            module.hf_quantizer = None
            detached.append((module, quantizer))
    return detached


@contextmanager
def _gguf_dense_load_saveable(model):
    """save_pretrained refuses a dense GGUF load's quantizer, and the converter does not know its config."""
    from unsloth.models.gguf_packed import is_gguf_dense_load

    if not is_gguf_dense_load(model):
        yield
        return
    from unsloth.models.quantized_base_export import saved_as_dense

    # [] means nothing to undo; None lets save_pretrained write MoE experts as they are released.
    no_conversions = vars(model).get("_weight_conversions") == []
    if no_conversions:
        model._weight_conversions = None
    try:
        with saved_as_dense(model):
            yield
    finally:
        if no_conversions:
            model._weight_conversions = []


_NO_BASE_WEIGHT = re.compile(
    r"\.lora_|\.modules_to_save\.|\.original_module\.|\.trainable_tokens_|\.token_adapter\.|_unsloth_mtp_head\."
)


def _trained_beside_the_lora(model, merge_writes_layers = False):
    """Names of base weights that train together with a LoRA; without those the merge of unsloth_zoo writes, if asked."""
    if not isinstance(model, PeftModel):
        return []
    from ._loaded_weights import is_torchao_weight, weights_the_merge_leaves_out

    if merge_writes_layers:
        try:
            return weights_the_merge_leaves_out(model)
        except ImportError:
            pass

    configs = [model.peft_config.get(a) for a in getattr(model, "active_adapters", None) or ()]
    biases = {getattr(config, "bias", "none") for config in configs} - {"none", None}
    return [
        name
        for name, param in model.get_base_model().named_parameters()
        if param.requires_grad
        and param.is_floating_point()
        and not is_torchao_weight(param)
        and not _NO_BASE_WEIGHT.search(f".{name}")
        and not (biases and name.endswith("bias"))
    ]


def base_changed_since_load(model, merge_writes_layers = True):
    """True when the base's weights differ from its checkpoint: a LoRA was merged in, or it was finetuned."""
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    return (
        getattr(base, "_unsloth_peft_merged", False)
        or getattr(base, "_unsloth_full_finetuning", False)
        or bool(_trained_beside_the_lora(model, merge_writes_layers))
    )


def _unmerged_copy(layer):
    # Unmerging in place would round the live weights a second time.
    layer = copy.deepcopy(layer)
    while isinstance(layer, BaseTunerLayer):
        if layer.merged:
            layer.unmerge()
        layer = layer.base_layer
    return layer


@contextmanager
def _without_adapters(model):
    from .models.quantized_base_export import _method, _quantization_config

    base, swapped, merged = model.get_base_model(), [], {}
    quant = _quantization_config(base)
    stream = quant is None or _method(quant) == "bitsandbytes"
    try:
        for prefix, parent in base.named_modules():
            for name, child in parent._modules.items():
                plain = child
                while isinstance(plain, (AuxiliaryTrainingWrapper, BaseTunerLayer)):
                    if isinstance(plain, AuxiliaryTrainingWrapper):
                        plain = plain.original_module
                        continue
                    if plain.merged:
                        if not stream:
                            plain = _unmerged_copy(plain).cpu()
                            break
                        merged.setdefault(f"{prefix}.{name}" if prefix else name, plain)
                    plain = plain.base_layer
                if plain is not child:
                    parent._modules[name] = plain
                    swapped.append((parent, name, child))
        yield base, merged
    finally:
        for parent, name, child in swapped:
            parent._modules[name] = child


def write_changed_base(
    model,
    directory,
    dtype = None,
):
    from .models.quantized_base_export import write_streamed_merge_base
    with torch.inference_mode(False), torch.no_grad(), _without_adapters(model) as (base, merged):
        if write_streamed_merge_base(base, directory, dtype, merged):
            return
        unsloth_generic_save(base, None, directory, save_method = "merged_16bit", dtype = dtype)


def _merge_needs_cache_purge(model, *directories):
    """The directories may sit on different disks; unmeasurable space means purge."""
    try:
        need = model_16bit_bytes(model)
        frees = [free_bytes(directory) for directory in directories]
    except Exception:
        return True
    if not need or not frees or any(free is None for free in frees):
        return True
    return any(free < 2 * need for free in frees)


@contextlib.contextmanager
def _keep_tokenizer_files(tokenizer, model):
    """Every save of a tokenizer reads its files again, so they outlive the deletion of the model's cache."""
    from huggingface_hub import constants
    from huggingface_hub.file_download import repo_folder_name

    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    repo_id = getattr(tokenizer, "name_or_path", None)
    if not repo_id or repo_id != model.config._name_or_path or _tokenizer_cache_dir(tokenizer):
        yield
        return
    folder = repo_folder_name(repo_id = repo_id, repo_type = "model")
    source = Path(constants.HF_HUB_CACHE, folder)
    cache_dir = os.path.abspath(
        os.path.join(KAGGLE_TMP if IS_KAGGLE_ENVIRONMENT else "", "huggingface_tokenizers_cache")
    )
    patterns = ("refs/**/*", *(f"snapshots/*/{p}" for p in _ROOT_AUX_PREFETCH_PATTERNS))
    # In memory: the disk may only have room for them after the deletion.
    files = {
        path.relative_to(source): path.read_bytes()
        for pattern in patterns
        for path in source.glob(pattern)
        if path.is_file()
    }
    yield
    if not files:
        return
    for name, data in files.items():
        kept = Path(cache_dir, folder, name)
        kept.parent.mkdir(parents = True, exist_ok = True)
        kept.write_bytes(data)
    for values in (tokenizer.__dict__, getattr(tokenizer, "init_kwargs", None) or {}):
        for key, value in list(values.items()):
            if isinstance(value, str) and f"{os.sep}{folder}{os.sep}" in value:
                values[key] = os.path.join(cache_dir, folder, value.split(folder + os.sep, 1)[1])
    setattr(tokenizer, _LOADED_CACHE_DIR_ATTR, cache_dir)


def _free_cached_model(model):
    from huggingface_hub import scan_cache_dir
    cached_repos = list(scan_cache_dir().repos)

    for cached_repo in cached_repos:
        if cached_repo.repo_id == model.config._name_or_path:
            remove_cache_commit = list(cached_repo.revisions)[0].commit_hash
            delete_strategy = scan_cache_dir().delete_revisions(
                remove_cache_commit,
            )

            logger.warning_once(
                "Unsloth: Will remove a cached repo with size "
                + delete_strategy.expected_freed_size_str,
            )

            delete_strategy.execute()


def _merge_dense(W, A, B, s, name):
    W = W.to(torch.float32).t()
    if A is not None:
        W.addmm_(A.t().to(torch.float32), B.t().to(torch.float32), alpha = s)
        maximum_element = torch.max(W.min().abs(), W.max())
        if not torch.isfinite(maximum_element).item():
            raise ValueError(f"Unsloth: Merge failed.\n{name} has some elements = infinity.")
    return W.t()


def _merge_lora(
    layer,
    name,
    dtype = None,
):
    bias = getattr(layer, "bias", None)
    if isinstance(layer, (Bnb_Linear4bit, Peft_Linear4bit, Peft_Linear)):
        # The master, not the int8 proxy a 4-bit base trains on (kernels/int8_lora.py).
        W, quant_state, A, B, s, bias = get_lora_master_parameters_bias(layer)
        stage = None
        if (
            quant_state is not None
            and W.device.type == "cpu"
            and quant_state is getattr(layer, "base_layer", layer).__dict__.get("_unsloth_fp8_lora")
        ):
            # An int8 / fp8 base layer whose 16-bit weight waits in host RAM: that weight is merged, not the codes.
            quant_state = None
        if quant_state is not None and W.dtype == torch.float8_e4m3fn:
            # FP8 quant_state is the fp32 scale, not the model dtype: dequant in fp32, save in model dtype.
            W = fast_dequantize(W, quant_state, dtype = torch.float32)
            dtype = dtype if isinstance(dtype, torch.dtype) else torch.bfloat16
        elif quant_state is not None:
            dtype = quant_state.dtype if type(quant_state) is not list else quant_state[2]
            # CPU-staged tp export replica: merge on its GPU, return the result on the CPU.
            stage = getattr(W, "_unsloth_tp_stage_device", None)
            if stage is not None:
                from .models.tp_native import quant_state_copy

                W, quant_state = W.data.to(stage), quant_state_copy(quant_state, stage)
                A = None if A is None else A.to(stage)
                B = None if B is None else B.to(stage)
            W = fast_dequantize(W, quant_state)
        else:
            dtype = W.dtype
            if A is not None and W.device.type == "cpu" and A.device.type != "cpu":
                try:
                    return _merge_dense(W.to(A.device), A, B, s, name).to(dtype), bias
                except out_of_memory_errors():
                    A, B = A.cpu(), B.cpu()
        W = _merge_dense(W, A, B, s, name).to(dtype)
        if stage is not None:
            W = W.cpu()
    else:
        W = layer.weight
    return W, bias


def fast_save_pickle(shard, name):
    print(f"Unsloth: Saving {name}...")
    torch.save(
        shard,
        name,
        # HIGHEST_PROTOCOL seems not to work with Pytorch.
    )
    return


def _preserve_tokenizer_eos_token(
    tokenizer,
    save_directory,
    filename_prefix = None,
):
    """Restore tokenizer_config.json eos_token from the tokenizer passed to save. Some merge paths re-save or mutate tokenizer metadata after the tokenizer is written, and Gemma 4 instruct models use `<turn|>` as their chat EOS token, so a config reset to the raw base `<eos>` stops vLLM ending generation. Never fails the save. `filename_prefix` mirrors PreTrainedTokenizerBase.save_pretrained's argument of the same name."""
    if tokenizer is None or save_directory is None:
        return

    source_tokenizer = tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer
    eos_token = getattr(source_tokenizer, "eos_token", None)
    if eos_token is None and source_tokenizer is not tokenizer:
        eos_token = getattr(tokenizer, "eos_token", None)
    if eos_token is None:
        return
    eos_token = str(eos_token)

    tokenizer_config_name = (
        f"{filename_prefix}-tokenizer_config.json" if filename_prefix else "tokenizer_config.json"
    )
    tokenizer_config = os.path.join(str(save_directory), tokenizer_config_name)
    if not os.path.isfile(tokenizer_config):
        return

    try:
        with open(tokenizer_config, "r", encoding = "utf-8") as file:
            config = json.load(file)

        if config.get("eos_token") == eos_token:
            return

        config["eos_token"] = eos_token
        with open(tokenizer_config, "w", encoding = "utf-8") as file:
            json.dump(config, file, indent = 2, ensure_ascii = False)
            file.write("\n")
    except Exception as error:
        logger.warning_once(
            f"Unsloth: Could not preserve tokenizer eos_token in {tokenizer_config}: {error}"
        )


@contextmanager
def _without_runtime_truncation(
    tokenizer,
    save_directory = None,
    filename_prefix = None,
):
    source_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    backend = getattr(source_tokenizer, "_tokenizer", None)
    truncation = getattr(backend, "truncation", None)
    padding = getattr(backend, "padding", None)
    init_kwargs = getattr(source_tokenizer, "init_kwargs", {})
    loaded_limit = getattr(source_tokenizer, "_unsloth_loaded_runtime_max_length", None)
    max_length = init_kwargs.get("max_length")
    remove_max_length = loaded_limit is not None and max_length == loaded_limit
    if truncation is None and padding is None and not remove_max_length:
        yield
        return
    if remove_max_length:
        init_kwargs.pop("max_length")
    try:
        try:
            backend.no_truncation()
            backend.no_padding()
        except Exception as error:
            logger.warning_once(
                f"Unsloth: Could not clear tokenizer truncation before saving: {error}"
            )
        yield
    finally:
        if remove_max_length:
            init_kwargs["max_length"] = max_length
        try:
            if truncation is not None:
                backend.enable_truncation(**truncation)
            if padding is not None:
                backend.enable_padding(**padding)
        except Exception as error:
            logger.warning_once(
                f"Unsloth: Could not restore tokenizer truncation after saving: {error}"
            )


def _never_generates(model):
    """Repo-code models may define generate() without GenerationMixin, which can_generate() does not see."""
    if hasattr(model, "get_base_model"):
        model = model.get_base_model()
    if getattr(model, "_unsloth_slow_diffusion", False):
        return False  # Text diffusion samples outside generate(), and LLaDA-MoE has no GenerationMixin.
    can_generate = getattr(model, "can_generate", None)
    return callable(can_generate) and not (can_generate() or hasattr(type(model), "generate"))


@contextmanager
def _left_padding_side(tokenizer, model = None):
    # Restore even when the write raises: a caught save error must not leave training left-padded.
    source_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    from transformers.feature_extraction_utils import FeatureExtractionMixin

    # Left padding is for generate(). A BERT classifier reads the first token, and BART positions are absolute.
    if (
        getattr(source_tokenizer, "_unsloth_keep_padding_side", False)
        or isinstance(source_tokenizer, FeatureExtractionMixin)
    ) or (
        model is not None
        and (
            getattr(getattr(model, "config", None), "is_encoder_decoder", False)
            or _never_generates(model)
        )
    ):
        yield
        return
    old_padding_side = source_tokenizer.padding_side
    source_tokenizer.padding_side = "left"
    try:
        yield
    finally:
        source_tokenizer.padding_side = old_padding_side


def _capture_source_tokenizer_class(
    tokenizer,
    *,
    source = None,
    cache_dir = None,
    revision = None,
    subfolder = "",
):
    source_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    if source_tokenizer is None or hasattr(source_tokenizer, "_unsloth_source_tokenizer_class"):
        return
    init_kwargs = getattr(source_tokenizer, "init_kwargs", {})
    if not isinstance(init_kwargs, dict):
        return
    config_paths = []
    for name in ("tokenizer_file", "vocab_file", "merges_file"):
        path = init_kwargs.get(name) or getattr(source_tokenizer, name, None)
        if isinstance(path, (str, os.PathLike)) and os.path.isfile(path):
            config_paths.append(
                os.path.join(os.path.dirname(os.path.abspath(path)), "tokenizer_config.json")
            )
    if source and hasattr(source_tokenizer, "init_kwargs"):
        filename = "/".join(part for part in (subfolder, "tokenizer_config.json") if part)
        if os.path.isdir(source):
            config_paths.append(os.path.join(source, filename))
        else:
            from huggingface_hub import try_to_load_from_cache
            try:
                path = try_to_load_from_cache(
                    source, filename, cache_dir = cache_dir, revision = revision
                )
            except (OSError, ValueError, TypeError):
                path = None
            if isinstance(path, str):
                config_paths.append(path)
    for config_path in config_paths:
        if not config_path:
            continue
        try:
            with open(config_path, "r", encoding = "utf-8") as file:
                source_class = json.load(file).get("tokenizer_class")
        except (OSError, ValueError, TypeError):
            continue
        source_tokenizer._unsloth_source_tokenizer_class = source_class
        return
    if source is not None:
        source_tokenizer._unsloth_source_tokenizer_class = None


def _source_tokenizer_class(tokenizer, token = None):
    """Never re-resolves the source, which is mutable."""
    source_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    source_class = getattr(source_tokenizer, "_unsloth_source_tokenizer_class", None)
    if not isinstance(source_class, str) or source_class in ("", "TokenizersBackend"):
        return None
    return source_class


def _restore_source_tokenizer_class(
    tokenizer,
    save_directory,
    filename_prefix = None,
    token = None,
    source_class = None,
):
    if tokenizer is None or save_directory is None:
        return
    tokenizer_config_name = (
        f"{filename_prefix}-tokenizer_config.json" if filename_prefix else "tokenizer_config.json"
    )
    tokenizer_config = os.path.join(str(save_directory), tokenizer_config_name)
    if not os.path.isfile(tokenizer_config):
        return
    try:
        with open(tokenizer_config, "r", encoding = "utf-8") as file:
            config = json.load(file)
        if config.get("tokenizer_class") != "TokenizersBackend":
            return
        if source_class is None:
            source_class = _source_tokenizer_class(tokenizer, token = token)
        if source_class is None:
            source_class = "PreTrainedTokenizerFast"
        if source_class in ("LlamaTokenizer", "LlamaTokenizerFast"):
            source_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
            backend = getattr(source_tokenizer, "_tokenizer", None)
            pre_tokenizer = getattr(backend, "pre_tokenizer", None)
            if pre_tokenizer is not None:
                pending = [json.loads(pre_tokenizer.__getstate__())]
                while pending:
                    item = pending.pop()
                    if isinstance(item, dict):
                        if item.get("type") == "ByteLevel":
                            source_class = "PreTrainedTokenizerFast"
                            break
                        pending.extend(item.values())
                    elif isinstance(item, list):
                        pending.extend(item)
        config["tokenizer_class"] = source_class
        with open(tokenizer_config, "w", encoding = "utf-8") as file:
            json.dump(config, file, indent = 2, ensure_ascii = False)
            file.write("\n")
    except Exception as error:
        logger.warning_once(
            f"Unsloth: Could not restore tokenizer_class in {tokenizer_config}: {error}"
        )


def _preserve_repaired_tokenizer_class(
    tokenizer,
    save_directory,
    filename_prefix = None,
):
    """A tokenizer rebuilt from tokenizer.json still saves as LlamaTokenizer, which transformers v5 reloads with Metaspace and loses every space. Save it as PreTrainedTokenizerFast, which v4 and v5 load from tokenizer.json as-is. Never fails the save."""
    if tokenizer is None or save_directory is None:
        return
    source_tokenizer = tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer
    if not getattr(source_tokenizer, "_unsloth_tokenizer_json_repaired", False):
        return
    tokenizer_config_name = (
        f"{filename_prefix}-tokenizer_config.json" if filename_prefix else "tokenizer_config.json"
    )
    tokenizer_config = os.path.join(str(save_directory), tokenizer_config_name)
    if not os.path.isfile(tokenizer_config):
        return
    try:
        with open(tokenizer_config, "r", encoding = "utf-8") as file:
            config = json.load(file)
        if config.get("tokenizer_class") == "PreTrainedTokenizerFast":
            return
        config["tokenizer_class"] = "PreTrainedTokenizerFast"
        with open(tokenizer_config, "w", encoding = "utf-8") as file:
            json.dump(config, file, indent = 2, ensure_ascii = False)
            file.write("\n")
    except Exception as error:
        logger.warning_once(
            f"Unsloth: Could not set tokenizer_class in {tokenizer_config}: {error}"
        )


def _strip_absent_mtp_declaration(config_dict, tensor_names):
    """Uses the zoo's mtp_head_is_present so this and reconcile_mtp_config cannot disagree."""
    # Unknown is not empty: editing a declaration blind is never justified.
    if tensor_names is None:
        return False
    try:
        # Quiet: the zoo upgrades separately, and an older one is not a per-save error.
        from unsloth_zoo.saving_utils import MTP_CONFIG_KEY, mtp_head_is_present
    except ImportError:
        return False
    try:
        if not isinstance(config_dict, dict):
            return False
        holders = [config_dict]
        nested = config_dict.get("text_config")
        if isinstance(nested, dict):
            holders.append(nested)
        holders = [holder for holder in holders if MTP_CONFIG_KEY in holder]
        if not holders:
            return False
        tensor_names = list(tensor_names)
        if any(mtp_head_is_present(tensor_names, config_dict, holder) for holder in holders):
            return False
        for holder in holders:
            holder.pop(MTP_CONFIG_KEY, None)
        logger.warning_once(
            f"Unsloth: This checkpoint declares `{MTP_CONFIG_KEY}` but the "
            f"merged weights carry no `mtp.*` tensors, so the declaration is "
            f"omitted from the exported config. transformers does not load the "
            f"multi-token prediction head, so a merge or re-save cannot "
            f"preserve it. The export is otherwise complete and serves "
            f"normally without speculative decoding."
        )
        return True
    except Exception as error:
        logger.warning_once(
            f"Unsloth: Could not reconcile the multi-token prediction config: {error}"
        )
        return False


def _attached_mtp_head(model):
    """Walks __dict__ / _modules: getattr on a PeftModel forwards misses and would answer for the wrong holder."""
    seen = set()
    stack = [model]
    while stack:
        holder = stack.pop()
        if holder is None or id(holder) in seen:
            continue
        seen.add(id(holder))
        attributes = getattr(holder, "__dict__", {})
        modules = attributes.get("_modules") or {}
        head = attributes.get("_unsloth_mtp_head", modules.get("_unsloth_mtp_head"))
        if head is not None:
            return head
        for name in ("base_model", "model", "language_model"):
            child = modules.get(name, attributes.get(name))
            if child is not None:
                stack.append(child)
    return None


def _mtp_head_state_dict(head):
    """Names are relative to the head; `mtp_state_dict` excludes shared target tensors."""
    getter = getattr(head, "mtp_state_dict", None)
    return dict(getter() if callable(getter) else head.state_dict())


def _mtp_head_info(head):
    info = getattr(head, "_unsloth_mtp_info", None)
    return dict(info) if isinstance(info, dict) else {}


def _mtp_head_tensor_names(model):
    head = _attached_mtp_head(model)
    if head is None:
        return []
    # Qwen3.5 heads use relative names under `mtp.`; NextN heads (prefix "") already use full names.
    prefix = _mtp_head_info(head).get("prefix")
    prefix = "mtp." if prefix is None else prefix
    return [prefix + name for name in _mtp_head_state_dict(head)]


def _is_main_rank():
    import sys

    # this process writes for all, under DDP whichever came first
    if getattr(sys.modules.get("unsloth.models.tp_replica"), "_ACTIVE", None):
        return True
    try:
        import torch.distributed as dist
        return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0
    except Exception:
        return True


def _refuse_mtp_variant(model, variant):
    """Variant filenames (`model.<variant>.safetensors`) are not stitched; refuse before writing anything."""
    if variant is not None and _attached_mtp_head(model) is not None:
        raise NotImplementedError(
            "Unsloth: saving a trained MTP head with `variant=` is not supported; save without `variant`."
        )


def _stitch_mtp_head(model, save_directory):
    head = _attached_mtp_head(model)
    if head is None or not _is_main_rank():
        return None
    from unsloth_zoo.speculative.stitch import write_mtp_tensors

    info = _mtp_head_info(head)
    # NextN families (GLM, DeepSeek, Qwen3-Next, ...) say where their tensors live themselves.
    stitch_kwargs = getattr(head, "stitch_kwargs", None)
    report = write_mtp_tensors(
        save_directory,
        _mtp_head_state_dict(head),
        append_prefix = info.get("prefix") or "mtp.",
        **(stitch_kwargs() if callable(stitch_kwargs) else {}),
    )
    print(
        f"Unsloth: Wrote the trained MTP head ({len(report['tensors_written'])} tensors, "
        f"{report['mode']}) into '{save_directory}'."
    )
    return report


# Set while an Unsloth saver stitches the head itself, so the `save_pretrained` wrapper does not stitch it again.
_INTERNAL_MTP_SAVE = contextvars.ContextVar("unsloth_internal_mtp_save", default = False)


@contextmanager
def _dtensor_state_dict_outside_inference_mode(model):
    """Inference mode breaks state_dict() on DTensor params left by an adapter-only gather and on torchao weights."""
    wrapped = False
    if torch.is_inference_mode_enabled() and isinstance(model, torch.nn.Module):
        try:
            from torch.distributed.tensor import DTensor
        except Exception:
            DTensor = None
        torchao = getattr(sys.modules.get("torchao.utils"), "TorchAOBaseTensor", None)
        kinds = tuple(cls for cls in (DTensor, torchao) if isinstance(cls, type))
        wrapped = bool(kinds) and any(isinstance(p, kinds) for p in model.parameters())
    if not wrapped:
        yield
        return
    with torch.inference_mode(False), torch.no_grad():
        yield


@contextmanager
def _internal_mtp_save():
    token = _INTERNAL_MTP_SAVE.set(True)
    try:
        yield
    finally:
        _INTERNAL_MTP_SAVE.reset(token)


def _save_mtp_head_beside_adapter(model, save_directory):
    """LoRA saves keep the trained head as `mtp_head.safetensors` so a later merge can stitch it."""
    head = _attached_mtp_head(model)
    if not _is_main_rank():
        return None
    if head is None:
        # A reused folder's earlier head would be re-attached to this unrelated adapter on load.
        for name in MTP_HEAD_FILES:
            stale = os.path.join(save_directory, name)
            if os.path.isfile(stale) and not _loaded_from(model, save_directory, name):
                os.remove(stale)
        return None
    from unsloth_zoo.speculative.stitch import save_mtp_head

    path = save_mtp_head(save_directory, _mtp_head_state_dict(head), _mtp_head_info(head))
    print(f"Unsloth: Saved the trained MTP head to '{path}'.")
    return path


def _save_mtp_head_beside_saved_adapters(model, save_directory, started):
    from .models.speculative import _save_head_beside_fresh_adapters
    if _save_head_beside_fresh_adapters(model, save_directory, started) is None:
        _save_mtp_head_beside_adapter(model, save_directory)


def _push_with_mtp_head(save_kwargs):
    """Direct-to-hub writers stream the stock head from the original shards, so stitch a local copy and upload it."""
    import tempfile
    from huggingface_hub.errors import HfHubHTTPError

    if not save_kwargs["is_main_process"]:
        return save_kwargs["save_directory"], None
    token = save_kwargs["token"] if save_kwargs["token"] is not None else get_token()
    repo_id, username = _determine_username(save_kwargs["save_directory"], None, token)
    api = HfApi(token = token)
    api.create_repo(
        repo_id = repo_id,
        repo_type = "model",
        private = save_kwargs["private"],
        exist_ok = True,
    )
    _refuse_private_push_to_public_repo(repo_id, save_kwargs["private"], api = api)
    revision = save_kwargs["revision"]
    if revision is not None and not revision.startswith("refs/pr/"):
        try:
            api.create_branch(repo_id = repo_id, repo_type = "model", branch = revision, exist_ok = True)
        except HfHubHTTPError as error:
            if not save_kwargs["create_pr"] or error.response.status_code != 403:
                raise
    with tempfile.TemporaryDirectory(
        prefix = ".unsloth-mtp-", dir = _temporary_merge_parent()
    ) as directory:
        unsloth_save_model(
            **{**save_kwargs, "save_directory": directory, "push_to_hub": False, "token": token}
        )
        # Staged here so the card lands in this commit on this revision.
        from huggingface_hub import ModelCard, hf_hub_download, metadata_save
        from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

        readme = os.path.join(directory, "README.md")
        if not os.path.isfile(readme):
            try:
                shutil.copyfile(
                    hf_hub_download(repo_id, "README.md", revision = revision, token = token),
                    readme,
                )
            except LocalEntryNotFoundError:
                raise  # offline or unreachable: never replace a card that may exist
            except EntryNotFoundError:  # no card yet; any other failure must not replace one
                config = save_kwargs["model"].config
                ModelCard(
                    MODEL_CARD.format(
                        username = username,
                        base_model = config._name_or_path,
                        model_type = config.model_type,
                        method = "finetuned",
                        extra = "unsloth",
                    )
                ).save(readme)
        tags = ModelCard.load(readme).data.tags or []
        metadata = {
            "tags": list(dict.fromkeys([*tags, *(save_kwargs.get("tags") or []), "unsloth"]))
        }
        if save_kwargs.get("datasets"):
            metadata["datasets"] = save_kwargs["datasets"]
        metadata_save(readme, metadata)
        api.upload_folder(
            folder_path = directory,
            path_in_repo = ".",
            repo_id = repo_id,
            repo_type = "model",
            commit_message = save_kwargs["commit_message"] or "Trained with Unsloth",
            commit_description = save_kwargs.get("commit_description"),
            revision = save_kwargs["revision"],
            create_pr = save_kwargs["create_pr"],
        )
    print(f"Unsloth: Saved model with its trained MTP head to https://huggingface.co/{repo_id}")
    return repo_id, username


def _is_qwen3_5_vlm(model):
    config = getattr(model, "config", None)
    if config is None or not hasattr(config, "vision_config"):
        return False
    architectures = getattr(config, "architectures", None) or ()
    return any(
        architecture
        in (
            "Qwen3_5ForConditionalGeneration",
            "Qwen3_5MoeForConditionalGeneration",
        )
        for architecture in architectures
    ) or getattr(config, "model_type", None) in ("qwen3_5", "qwen3_5_moe")


def _is_gpt_oss(model):
    config = getattr(model, "config", None)
    if config is None:
        return False
    architectures = getattr(config, "architectures", None) or ()
    return "GptOssForCausalLM" in architectures or getattr(config, "model_type", None) in (
        "gpt-oss",
        "gpt_oss",
    )


def _has_expert_lora(model):
    """LoRA on MoE experts: a target_parameters ParamWrapper or per-expert Linear LoRA."""
    try:
        for name, module in model.named_modules():
            if ".experts" in f".{name}" and getattr(module, "lora_A", None):
                return True
    except Exception:
        return False
    return False


def _outside_the_text_decoder(model):
    """Whether a layer is of a vision / audio tower, asked of the model: Granite Speech calls its one `encoder`."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    text = []
    try:
        # A tower is a sub-config besides text_config (Gemma 4's assistant has none); T5's encoder is text.
        config, text_config = base.config, base.config.get_text_config()
        has_tower = text_config is not config and any(
            hasattr(part, "model_type") and part is not text_config
            for part in vars(config).values()
        )
        if has_tower and not getattr(config, "is_encoder_decoder", False):
            names = {id(module): name for name, module in base.named_modules()}
            decoder = names.get(id(base.get_decoder()))
            table, head = (
                names.get(id(base.get_input_embeddings())),
                names.get(id(base.get_output_embeddings())),
            )
            if not decoder and table:
                # Transformers 4 answers with the whole model here: take what holds both the token table and the head.
                parts = [name.split(".")[:-1] for name in (table, head) if name]
                decoder = head = ".".join(os.path.commonprefix(parts))
            if decoder:
                text = [decoder, head or decoder]
    except Exception:
        pass

    def outside(name):
        name = name.removeprefix("base_model.model.")
        if text and not any(name == part or name.startswith(part + ".") for part in text):
            return True
        return bool(
            re.search(r"vision|visual|image|audio|multi_modal_projector|mm_projector", name)
            and not re.search(r"language_model|text_model", name)
        )

    return outside


def _trains_only_projector_parts(model):
    """LoRA on vision / audio layers alone: a GGUF export keeps all of it in the mmproj file."""
    if not isinstance(model, PeftModel) or any(
        getattr(config, "bias", "none") == "all" for config in model.peft_config.values()
    ):
        return False
    trained = [
        name
        for name, module in model.named_modules()
        if any(
            isinstance(part, (torch.nn.ModuleDict, torch.nn.ParameterDict)) and len(part) > 0
            for part in (
                getattr(module, x, None)
                for x in ("lora_A", "lora_embedding_A", "modules_to_save", "trainable_tokens_delta")
            )
        )
    ]
    return bool(trained) and all(map(_outside_the_text_decoder(model), trained))


def _gpt_oss_mxfp4_method(
    model,
    save_method,
    token = None,
):
    """`save_method = "mxfp4"` of a trained GPT-OSS adapter is the model's own format, not llm-compressor's MXFP4: the LoRA
    merged into the packed base, whose experts stay as they are. Returns "mxfp4" for that merge, "merged_16bit" where it
    cannot be (a LoRA on the experts, a base in 16 bits only), and None for every other save."""
    method = str(save_method).lower().strip().replace("-", "_").replace(" ", "_")
    if method != "mxfp4" or not _is_gpt_oss(model) or not isinstance(model, PeftModel):
        return None
    if _has_expert_lora(model):
        why = "it keeps the experts of the base model, and this LoRA changes them"
    elif base_changed_since_load(model):
        why = "it reads the original base model, and this one changed since it was loaded"
    else:
        name = getattr(model.config, "_name_or_path", None)
        try:
            from unsloth_zoo.saving_utils import determine_base_model_source
            from ._no_network import cache_with_the_base_of

            subfolder = _subfolder_merge_base(model, token)
            name = (subfolder or _merge_base_model_name)(name, load_in_4bit = False)
            # The merge finds the packed base beside a "-BF16" one by itself.
            with cache_with_the_base_of(model):
                *_, quantized, kind = determine_base_model_source(name.removesuffix("-BF16"), token)
            if quantized and kind == "mxfp4":
                return "mxfp4"
            why = f"the base model {name} is not in it"
        except Exception as e:
            why = f"the base model {name} could not be read ({type(e).__name__}: {e})"
    logger.warning_once(
        f"Unsloth: GPT-OSS's own MXFP4 format cannot be written: {why}. Saving in 16 bits instead."
    )
    return "merged_16bit"


def _is_vlm(model):
    config = getattr(model, "config", None)
    if config is None:
        return False
    architectures = getattr(config, "architectures", None) or ()
    return hasattr(config, "vision_config") or any(
        x.endswith(("ForConditionalGeneration", "ForVisionText2Text")) for x in architectures
    )


def _qwen3_5_vlm_state_dict_for_save(state_dict):
    remapped_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith("language_model.model."):
            new_key = "model.language_model." + key[len("language_model.model.") :]
        elif key.startswith("visual."):
            new_key = "model.visual." + key[len("visual.") :]
        elif key.startswith("language_model.lm_head."):
            new_key = "lm_head." + key[len("language_model.lm_head.") :]
        else:
            new_key = key
        remapped_state_dict[new_key] = value
    return remapped_state_dict


def _coerce_tied_weights_keys_to_dict(model):
    """transformers >= 5 save_pretrained calls `.keys()` on `_tied_weights_keys`, so a legacy list crashes mid-save."""
    originals = []
    try:
        modules = list(model.modules())
    except Exception:
        return originals
    for module in modules:
        keys = getattr(module, "_tied_weights_keys", None)
        if isinstance(keys, (list, tuple, set)):
            try:
                module._tied_weights_keys = {k: k for k in keys}
                originals.append((module, keys))
            except Exception:
                pass
    return originals


def _restore_tied_weights_keys(originals):
    for module, keys in originals:
        try:
            module._tied_weights_keys = keys
        except Exception:
            pass


_TP_IN_PLACE_MERGES = ("merged_4bit", "merged_4bit_forced", "forced_merged_4bit")


def _is_in_place_merge(fn, args, kwargs):
    import inspect

    try:
        save_method = (
            inspect.signature(fn).bind_partial(*args, **kwargs).arguments.get("save_method")
        )
    except (TypeError, ValueError):
        save_method = kwargs.get("save_method")
    if (
        isinstance(save_method, str)
        and save_method.lower().strip().replace("-", "_").replace(" ", "_") in _TP_IN_PLACE_MERGES
    ):
        return save_method
    return None


def _refuse_tp_in_place_merge(fn, method, args, kwargs):
    """merged_4bit merges the LoRA weights into the loaded 4-bit base (merge_and_unload): under tensor parallel
    only rank 0 would hold that merged model. Refused on every rank (every rank makes the same call)."""
    save_method = _is_in_place_merge(fn, args, kwargs)
    if save_method is not None:
        raise RuntimeError(
            f'Unsloth: `{method}(save_method = "{save_method}")` merges the LoRA weights into the 4-bit base in '
            "place (merge_and_unload). On a tensor parallel model only rank 0 would end up with that merged "
            "model, so it is not supported there. Save the adapter (model.save_pretrained) or use "
            'save_method = "merged_16bit", or load the adapter on one GPU and run merged_4bit there.'
        )


_MOVED_ADAPTERS = contextvars.ContextVar("unsloth_moved_adapters", default = None)


def _weight_files(directory):
    stats = {}
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.name.endswith((".safetensors", ".bin", ".gguf")) and entry.is_file():
                stat = entry.stat()
                stats[entry.name] = (stat.st_size, stat.st_mtime_ns)
    return stats


def _adapter_returns_if_no_weights_were_saved(function):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        calls = []
        reset = _MOVED_ADAPTERS.set(calls)
        try:
            return function(*args, **kwargs)
        except BaseException:
            for directory, target, moved, before in calls:
                try:
                    if _weight_files(directory) != before or any(
                        os.path.lexists(os.path.join(directory, name)) for name in moved
                    ):
                        continue
                    for name in moved:
                        os.replace(os.path.join(target, name), os.path.join(directory, name))
                    os.rmdir(target)
                    print(
                        f"Unsloth: no merged weights were saved, so the LoRA adapter is back in {directory}."
                    )
                except OSError as error:
                    logger.warning_once(f"Unsloth: the LoRA adapter stays in {target} ({error}).")
            raise
        finally:
            _MOVED_ADAPTERS.reset(reset)

    return wrapper


def _model_parallel_refuses_save(method):
    """Pipeline / expert parallel exports may be refused before writing; tensor parallel ones gather to rank 0."""

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            model = args[0] if args else kwargs.get("model", kwargs.get("self"))
            whole_layers_for_export(model)
            _whole_q_galore_weights(model)
            if model is not None and _is_unsloth_pipeline_parallel(model):
                # UNSLOTH_PP_SIZE: the whole model is put back on every rank and rank 0 exports; refused otherwise.
                _refuse_model_parallel_export(model, method)
                from .models.pp_env import pp_collective

                _refuse_tp_in_place_merge(fn, method, args, kwargs)
                return pp_collective(model, method, lambda: fn(*args, **kwargs))
            if model is not None and _is_unsloth_tensor_parallel(model):
                from .models.tp_replica import collective_applies, tp_collective
                if collective_applies(model):
                    _refuse_tp_in_place_merge(fn, method, args, kwargs)
                    # "all" even for LoRA-only writers: under inference_mode state_dict() cannot detach frozen DTensor shards.
                    return tp_collective(model, method, lambda: fn(*args, **kwargs), "all")
            if model is not None:
                _refuse_model_parallel_export(model, method)
            return fn(*args, **kwargs)

        return wrapper

    return decorate


def _normalize_tied_weights_keys_for_save(save_fn):
    """Coerces list-form `_tied_weights_keys` to a dict for the save, then restores it so later re-ties still work."""

    @functools.wraps(save_fn)
    def wrapper(*args, **kwargs):
        model = kwargs.get("model")
        if model is None and args:
            model = args[0]
        if model is None:
            model = kwargs.get("self")
        originals = _coerce_tied_weights_keys_to_dict(model) if model is not None else []
        try:
            return save_fn(*args, **kwargs)
        finally:
            _restore_tied_weights_keys(originals)

    return wrapper


def _release_nf4_dequant_cache():
    """A module-level helper because `unsloth_save_model` forwards its own locals() as keywords."""
    try:
        from .kernels.dequant_cache import clear_dequant_cache
    except Exception:
        return
    clear_dequant_cache()


def _host_memory_bytes():
    try:
        from unsloth_zoo.memory_budget import host_memory_bytes
        total, available = host_memory_bytes()
        if available is not None:
            return (int(total) if total is not None else int(available)), int(available)
    except Exception:
        pass
    vm = psutil.virtual_memory()
    return int(vm.total), int(vm.available)


@_model_parallel_refuses_save("unsloth_save_model")
@_normalize_tied_weights_keys_for_save
@torch.inference_mode
def unsloth_save_model(
    model,
    tokenizer,
    save_directory: Union[str, os.PathLike],
    save_method: str = "lora",
    push_to_hub: bool = False,
    token: Optional[Union[str, bool]] = None,
    is_main_process: bool = True,
    state_dict: Optional[dict] = None,
    save_function: Callable = torch.save,
    max_shard_size: Union[int, str] = "5GB",
    safe_serialization: bool = True,
    variant: Optional[str] = None,
    save_peft_format: bool = True,
    use_temp_dir: Optional[bool] = None,
    commit_message: Optional[str] = "Trained with Unsloth",
    private: Optional[bool] = None,
    create_pr: bool = False,
    revision: str = None,
    commit_description: str = "Upload model trained with Unsloth 2x faster",
    tags: List[str] = None,
    temporary_location: str = "_unsloth_temporary_saved_buffers",
    maximum_memory_usage: float = 0.9,
    datasets: Optional[List[str]] = None,
):
    _refuse_mtp_variant(model, variant)
    _release_nf4_dequant_cache()
    if push_to_hub and _attached_mtp_head(model) is not None:
        return _push_with_mtp_head(dict(locals()))

    if isinstance(tokenizer, (PreTrainedTokenizerBase, ProcessorMixin)):
        tokenizer = patch_saving_functions(tokenizer)

    # Must run before `save_pretrained_settings` is captured; the flag records that the caller passed None.
    _force_safe_serialization = safe_serialization is None
    safe_serialization = _normalize_safe_serialization(safe_serialization)

    if token is None:
        token = get_token()

    if commit_message is None:
        commit_message = ""
    if "Unsloth" not in commit_message:
        commit_message += " (Trained with Unsloth)"
    commit_message = commit_message.lstrip()

    if commit_description is None:
        commit_description = "Upload model trained with Unsloth 2x faster"
    elif "Unsloth 2x faster" not in commit_description:
        commit_description += " (Trained with Unsloth 2x faster)"

    if isinstance(save_method, str):
        save_method = save_method.lower().strip().replace("-", "_").replace(" ", "_")
    if save_method == "merged_4bit":
        raise RuntimeError(
            "Unsloth: Merging into 4bit will cause your model to lose accuracy if you plan\n"
            "to merge to GGUF or others later on. I suggest you to do this as a final step\n"
            "if you're planning to do multiple saves.\n"
            "If you are certain, change `save_method` to `merged_4bit_forced`."
        )
    elif save_method in ("merged_4bit_forced", "forced_merged_4bit"):
        save_method = "merged_4bit"

    save_pretrained_settings = dict(locals())
    for deletion in (
        "model",
        "tokenizer",
        "save_method",
        "temporary_location",
        "maximum_memory_usage",
        "datasets",
        # Not a `save_pretrained` keyword.
        "_force_safe_serialization",
    ):
        del save_pretrained_settings[deletion]

    if push_to_hub:
        from huggingface_hub import whoami
        try:
            username = whoami(token = token)["name"]
        except:
            raise RuntimeError(
                "Unsloth: Please supply a token!\nGo to https://huggingface.co/settings/tokens"
            )

    assert maximum_memory_usage > 0 and maximum_memory_usage <= 0.95

    _collect_garbage(before = clean_gpu_cache)

    raise_if_merging_mistral_format_view(model, save_method)
    raise_if_merging_inkling2(model, save_method)
    raise_if_merging_nemochonk(model, save_method)
    if save_method == "merged_16bit" and (
        is_nemochonk(model) or is_inkling2_config(getattr(model, "config", None))
    ):
        if not _inkling2_writer_saves(model):
            return unsloth_generic_save(
                model,
                tokenizer,
                save_directory,
                save_method = save_method,
                push_to_hub = push_to_hub,
                token = token,
                is_main_process = is_main_process,
                private = private,
            )
        # The Inkling 2 writer has no rank guard and fixed shard names: only the writing rank runs it.
        if not is_main_process:
            return
        return save_inkling2_merged_16bit(
            model, tokenizer, save_directory, push_to_hub = push_to_hub, token = token, private = private
        )
    if save_method != "lora" and save_method != "merged_16bit" and save_method != "merged_4bit":
        raise RuntimeError(
            "Unsloth: You must select one of 3 options when saving models:\n"
            '"lora"         ==> This is the fastest and easiest. Just saves LoRA modules.\n'
            '"merged_16bit" ==> This merges LoRA weights and saves to float16. Needed for llama.cpp / GGUF.\n'
            '"merged_4bit"  ==> This merges LoRA weights and saves to 4bit. Useful for DPO / inference.'
        )

    if save_method == "merged_4bit":
        print(
            "Unsloth: Merging 4bit and LoRA weights to 4bit. This keeps most of the LoRA's effect; "
            'save_method = "lora" keeps all of it.'
        )
        print("This might take 5 minutes...")

        if hasattr(model, "merge_and_unload"):
            mtp_head = _attached_mtp_head(model)
            model = model.merge_and_unload()
            # merge_and_unload returns the inner model; keep the trained head with it.
            if mtp_head is not None:
                object.__setattr__(model, "_unsloth_mtp_head", mtp_head)
        print("Done.")

    if tags is not None:
        assert isinstance(tags, (list, tuple))
        tags = list(tags) + [
            "unsloth",
        ]
    else:
        tags = [
            "unsloth",
        ]
    save_pretrained_settings["tags"] = tags

    if ((save_method == "lora") or (save_method == "merged_4bit")) and push_to_hub:
        if token is None:
            raise RuntimeError(
                "Unsloth: Pushing to HF requires a token. Pass `token = 'hf_....'`\n"
                "Go to https://huggingface.co/settings/tokens."
            )

        if save_method == "lora":
            print("Unsloth: Saving LoRA adapters. Please wait...")
        elif save_method == "merged_4bit":
            print("Unsloth: Saving 4bit Bitsandbytes model. Please wait...")

        _ = upload_to_huggingface(
            model,
            save_directory,
            token,
            "finetuned",
            "trl",
            file_location = None,
            old_username = None,
            private = private,
            datasets = datasets,
        )

        _push_kwargs = dict(
            repo_id = save_directory,
            use_temp_dir = use_temp_dir,
            commit_message = commit_message,
            private = private,
            token = token,
            max_shard_size = max_shard_size,
            create_pr = create_pr,
            safe_serialization = safe_serialization,
            revision = revision,
            commit_description = commit_description,
            tags = tags,
        )
        _model_push = getattr(model, "original_push_to_hub", model.push_to_hub)
        with _dtensor_state_dict_outside_inference_mode(model):
            _model_push(**_filter_push_to_hub_kwargs(_model_push, _push_kwargs))
        if tokenizer is not None:
            with _left_padding_side(tokenizer, model):
                _tokenizer_push = getattr(tokenizer, "original_push_to_hub", tokenizer.push_to_hub)
                _tokenizer_push(**_filter_push_to_hub_kwargs(_tokenizer_push, _push_kwargs))

        if hasattr(model, "config"):
            print(f"Saved {save_method} model to https://huggingface.co/" + save_directory)
        return save_directory, None

    tokenizer_save_settings = {
        "save_directory": save_pretrained_settings["save_directory"],
        "legacy_format": None,
        "filename_prefix": None,
        "push_to_hub": save_pretrained_settings["push_to_hub"],
        "private": save_pretrained_settings["private"],
        "token": save_pretrained_settings["token"],
    }

    from peft import PeftModelForCausalLM

    if isinstance(model, PeftModelForCausalLM):
        internal_model = model.model
    else:
        internal_model = model

    if (
        (save_method == "merged_4bit")
        or (save_method == "lora")
        or (not hasattr(model, "model") or not hasattr(internal_model.model, "layers"))
    ):
        # _create_repo has errors because it accepts **kwargs, and commit_description does not seem to work.
        what_to_delete = (
            (
                "use_temp_dir",
                "commit_message",
                "create_pr",
                "revision",
                "commit_description",
                "tags",
            )
            if save_pretrained_settings["push_to_hub"] is False
            else (
                "use_temp_dir",
                "create_pr",
                "revision",
                "tags",
                "commit_description",
            )
        )
        for deletion in what_to_delete:
            del save_pretrained_settings[deletion]
        if hasattr(model, "add_model_tags"):
            model.add_model_tags(
                [
                    "unsloth",
                ]
            )

        if push_to_hub:
            _ = upload_to_huggingface(
                model,
                save_pretrained_settings["save_directory"],
                token,
                "finetuned",
                "trl",
                file_location = None,
                old_username = None,
                private = private,
                datasets = datasets,
            )

        if tokenizer is not None:
            print("Unsloth: Saving tokenizer...", end = "")

            with _left_padding_side(tokenizer, model):
                with _without_runtime_truncation(
                    tokenizer,
                    tokenizer_save_settings["save_directory"],
                    tokenizer_save_settings.get("filename_prefix"),
                ):
                    tokenizer.save_pretrained(**tokenizer_save_settings)

            print(" Done.")
        else:
            print()

        print("Unsloth: Saving model...", end = "")
        if save_method != "lora":
            print(" This might take 10 minutes for Llama-7b...", end = "")

        if save_method == "lora":
            save_pretrained_settings["selected_adapters"] = None

        started = time.time()
        with _internal_mtp_save(), _dtensor_state_dict_outside_inference_mode(model):
            model.save_pretrained(**save_pretrained_settings)
        if save_method == "lora":
            _save_mtp_head_beside_saved_adapters(
                model, save_pretrained_settings["save_directory"], started
            )
        else:
            # A model with a LoRA was written as a LoRA here, which has to stay.
            has_lora = isinstance(model, PeftModel) or getattr(
                model, "_hf_peft_config_loaded", False
            )
            if not push_to_hub and not has_lora and _is_main_rank():
                _move_aside_lora_adapter(save_pretrained_settings["save_directory"])
            _stitch_mtp_head(model, save_pretrained_settings["save_directory"])

        if push_to_hub and hasattr(model, "config"):
            print("Saved to https://huggingface.co/" + save_pretrained_settings["save_directory"])

        print(" Done.")
        return save_directory, None

    # With push_to_hub the ".../" part of a repo must be removed; the +1 solves absolute path issues.
    username = None
    if push_to_hub and "/" in save_directory:
        new_save_directory = save_directory
        username = new_save_directory[: new_save_directory.find("/")]
        new_save_directory = new_save_directory[new_save_directory.find("/") + 1 :]
        if IS_KAGGLE_ENVIRONMENT:
            new_save_directory = os.path.join(
                KAGGLE_TMP, new_save_directory[new_save_directory.find("/") + 1 :]
            )
            logger.warning_once(
                "Unsloth: You are pushing to hub in Kaggle environment.\n"
                f"To save memory, we shall move {save_directory} to {new_save_directory}"
            )
        else:
            logger.warning_once(
                f"Unsloth: You are pushing to hub, but you passed your HF username = {username}.\n"
                f"We shall truncate {save_directory} to {new_save_directory}"
            )

        save_pretrained_settings["save_directory"] = new_save_directory
        tokenizer_save_settings["save_directory"] = new_save_directory
        save_directory = new_save_directory

    print("Unsloth: Merging 4bit and LoRA weights to 16bit...")

    _host_ram_total, max_ram = _host_memory_bytes()
    sharded_ram_usage = 5 * 1024 * 1024 * 1024
    if type(max_shard_size) is str:
        gb_found = re.match(r"([0-9]{1,})[\s]{0,}GB", max_shard_size, flags = re.IGNORECASE)
        mb_found = re.match(r"([0-9]{1,})[\s]{0,}MB", max_shard_size, flags = re.IGNORECASE)
        if gb_found:
            sharded_ram_usage = int(gb_found.group(1)) * 1024 * 1024 * 1024
        elif mb_found:
            sharded_ram_usage = int(mb_found.group(1)) * 1024 * 1024
    elif type(max_shard_size) is int:
        sharded_ram_usage = max_shard_size

    n_cpus = psutil.cpu_count(logical = False)
    if n_cpus is None:
        n_cpus = psutil.cpu_count()
    if n_cpus is None:
        n_cpus = 1

    _keeps_mtp_head = _attached_mtp_head(model) is not None
    if _keeps_mtp_head and not safe_serialization:
        raise ValueError(
            "Unsloth: a model with a trained MTP head saves as safetensors; drop `safe_serialization = False`."
        )
    # A caller passing None opts out of the low-CPU downgrade below.
    if _force_safe_serialization:
        save_pretrained_settings["safe_serialization"] = safe_serialization

    elif safe_serialization and (n_cpus <= 2) and not _keeps_mtp_head:
        logger.warning_once(
            f"Unsloth: You have {n_cpus} CPUs. Using `safe_serialization` is 10x slower.\n"
            f"We shall switch to Pytorch saving, which might take 3 minutes and not 30 minutes.\n"
            f"Safetensors is the default; to keep it here, pass `safe_serialization = None`.",
        )
        safe_serialization = False
        save_function = fast_save_pickle
        save_pretrained_settings["safe_serialization"] = safe_serialization
        save_pretrained_settings["save_function"] = save_function

    if safe_serialization:
        max_ram -= sharded_ram_usage
    else:
        max_ram -= sharded_ram_usage * 0.25

    max_ram = int(max(0, max_ram) * maximum_memory_usage)
    print(
        f"Unsloth: Will use up to "
        f"{round(max_ram / 1024 / 1024 / 1024, 2)} out of "
        f"{round(_host_ram_total / 1024 / 1024 / 1024, 2)} RAM for saving."
    )

    if IS_KAGGLE_ENVIRONMENT:
        temporary_location = os.path.join(KAGGLE_TMP, temporary_location)

    # Scratch goes inside the folder, not beside it: the folder may be a mount on another disk.
    scratch_parent = os.path.abspath(temporary_location)
    os.makedirs(scratch_parent, exist_ok = True)
    scratch = tempfile.TemporaryDirectory(dir = scratch_parent)
    temporary_location = scratch.name

    source_tokenizer_class = _source_tokenizer_class(tokenizer, token = token)

    # Purge only when disk is short: deleting the cache forces a full re-download on the next load.
    if (IS_KAGGLE_ENVIRONMENT or IS_COLAB_ENVIRONMENT) and _merge_needs_cache_purge(
        internal_model, save_pretrained_settings["save_directory"], temporary_location
    ):
        logger.warning_once(
            "Unsloth: Kaggle/Colab has limited disk space. We need to delete the downloaded\n"
            "model which will save 4-16GB of disk space, allowing you to save on Kaggle/Colab."
        )
        with _keep_tokenizer_files(tokenizer, internal_model):
            _free_cached_model(internal_model)

    from collections import OrderedDict

    state_dict = OrderedDict()

    torch_dtype = dtype_from_config(internal_model.config)
    if type(torch_dtype) is str:
        if torch_dtype == "float16":
            torch_dtype = torch.float16
        elif torch_dtype == "bfloat16":
            torch_dtype = torch.bfloat16

    state_dict["model.embed_tokens.weight"] = internal_model.model.embed_tokens.weight.data.to(
        torch_dtype
    )

    # A merged tensor lives on its source layer's GPU; a GPU0-only budget OOMs GPU1+ on a sharded model.
    _max_vram_by_device = {}

    def _device_vram_budget(dev):
        if dev.type != "cuda":
            return None
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        if idx not in _max_vram_by_device:
            _max_vram_by_device[idx] = int(
                torch.cuda.get_device_properties(idx).total_memory * maximum_memory_usage
            )
        return _max_vram_by_device[idx]

    print("Unsloth: Saving model... This might take 5 minutes ...")

    from tqdm import tqdm as ProgressBar

    for j, layer in enumerate(ProgressBar(internal_model.model.layers)):
        for item in LLAMA_WEIGHTS:
            proj = eval(f"layer.{item}")
            name = f"model.layers.{j}.{item}.weight"
            W, bias = _merge_lora(proj, name, torch_dtype)

            if bias is not None:
                state_dict[f"model.layers.{j}.{item}.bias"] = bias

            _dev_budget = _device_vram_budget(W.device)
            if (
                _dev_budget is not None
                and (torch.cuda.memory_allocated(W.device) + W.nbytes) < _dev_budget
            ):
                state_dict[name] = W
            elif W.device.type != "cuda":
                state_dict[name] = W
            # Saving to RAM seems to leak memory.
            else:
                logger.warning_once("\nWe will save to Disk and not RAM now.")
                filename = os.path.join(temporary_location, f"{name}.pt")
                state_dict[name] = map_through_disk(W, filename)[0]
        for item in LLAMA_LAYERNORMS:
            try:
                state_dict[f"model.layers.{j}.{item}.weight"] = eval(f"layer.{item}.weight.data")
            except:
                continue

    state_dict["model.norm.weight"] = internal_model.model.norm.weight.data

    if (
        internal_model.model.embed_tokens.weight.data_ptr()
        != internal_model.lm_head.weight.data_ptr()
    ):
        state_dict["lm_head.weight"] = internal_model.lm_head.weight.data.to(torch_dtype)

    for key, value in state_dict.items():
        if hasattr(value, "data"):
            state_dict[key] = value = value.data
        if type(value) is not torch.Tensor:
            logger.warning_once(f"Unsloth: {key} is not a Tensor but a {type(value)}.")

    save_pretrained_settings["state_dict"] = state_dict

    what_to_delete = (
        (
            "use_temp_dir",
            "commit_message",
            "create_pr",
            "revision",
            "commit_description",
            "tags",
        )
        if not push_to_hub
        else (
            "use_temp_dir",
            "create_pr",
            "revision",
            "tags",
            "commit_description",
        )
    )
    for deletion in what_to_delete:
        del save_pretrained_settings[deletion]
    if hasattr(model, "add_model_tags"):
        model.add_model_tags(
            [
                "unsloth",
            ]
        )

    if push_to_hub:
        _ = upload_to_huggingface(
            model,
            save_pretrained_settings["save_directory"],
            token,
            "finetuned",
            "trl",
            file_location = None,
            old_username = username,
            private = private,
            datasets = datasets,
        )

    save_directory = save_pretrained_settings["save_directory"]

    if save_pretrained_settings["push_to_hub"]:
        new_save_directory, new_username = _determine_username(save_directory, username, token)

        if token is not None:
            from huggingface_hub import whoami
            actual_username = whoami(token = token)["name"]
        else:
            actual_username = username

    if save_pretrained_settings["push_to_hub"] and (username != actual_username):
        print(f"Unsloth: Saving to organization with address {new_save_directory}")
        tokenizer_save_settings["push_to_hub"] = False
        tokenizer_save_settings["save_directory"] = new_save_directory

    if tokenizer is not None:
        print("Unsloth: Saving tokenizer...", end = "")

        with _left_padding_side(tokenizer, model):
            with _without_runtime_truncation(
                tokenizer,
                tokenizer_save_settings["save_directory"],
                tokenizer_save_settings.get("filename_prefix"),
            ):
                tokenizer.save_pretrained(**tokenizer_save_settings)
            _preserve_tokenizer_eos_token(
                tokenizer,
                tokenizer_save_settings["save_directory"],
                filename_prefix = tokenizer_save_settings.get("filename_prefix"),
            )
            _restore_source_tokenizer_class(
                tokenizer,
                tokenizer_save_settings["save_directory"],
                filename_prefix = tokenizer_save_settings.get("filename_prefix"),
                token = tokenizer_save_settings.get("token"),
                source_class = source_tokenizer_class,
            )
            _preserve_repaired_tokenizer_class(
                tokenizer,
                tokenizer_save_settings["save_directory"],
                filename_prefix = tokenizer_save_settings.get("filename_prefix"),
            )

        print(" Done.")
    else:
        print()

    old_config = model.config
    new_config = model.config.to_dict()
    if "quantization_config" in new_config:
        del new_config["quantization_config"]
    # The written state dict's keys, plus any trained MTP head stitched in after the write, decide MTP presence.
    _strip_absent_mtp_declaration(
        new_config, list(state_dict.keys()) + _mtp_head_tensor_names(model)
    )
    original_model = model
    new_config = type(model.config).from_dict(new_config)
    while hasattr(original_model, "model"):
        original_model = original_model.model
        original_model.config = new_config
    model.config = new_config

    # With an `hf_quantizer`, `save_pretrained` replaces our 16-bit `state_dict`, so detach it for this write.
    _detached_quantizers = _detach_hf_quantizers(internal_model)
    try:
        if save_pretrained_settings["push_to_hub"] and (username != actual_username):
            print(f"Unsloth: Saving to organization with address {new_save_directory}")
            # .save_pretrained cannot push to an organization, so save locally and upload manually.
            save_pretrained_settings["save_directory"] = new_save_directory
            save_pretrained_settings["push_to_hub"] = False
            internal_model.save_pretrained(**save_pretrained_settings)
            if _is_main_rank() and not getattr(internal_model, "_hf_peft_config_loaded", False):
                _move_aside_lora_adapter(new_save_directory)

            filenames = os.listdir(new_save_directory)

            hf_api = HfApi(token = save_pretrained_settings["token"])

            print("Unsloth: Uploading all files... Please wait...")
            hf_api.upload_folder(
                folder_path = new_save_directory,
                path_in_repo = ".",
                repo_id = new_save_directory,
                repo_type = "model",
                commit_message = "(Trained with Unsloth)",
                ignore_patterns = ["*.md", f"{_WEIGHTS_BEFORE}/*"],
            )
        else:
            with _internal_mtp_save():
                internal_model.save_pretrained(**save_pretrained_settings)
            if (
                not save_pretrained_settings["push_to_hub"]
                and is_main_process
                and _is_main_rank()
                and not getattr(internal_model, "_hf_peft_config_loaded", False)
            ):
                _move_aside_lora_adapter(save_pretrained_settings["save_directory"])
    finally:
        for owner, quantizer in _detached_quantizers:
            owner.hf_quantizer = quantizer
        original_model = model
        while hasattr(original_model, "model"):
            original_model = original_model.model
            original_model.config = old_config
        model.config = old_config
    # Pushes with an attached head were rerouted to a local save at the top.
    if not save_pretrained_settings["push_to_hub"]:
        _stitch_mtp_head(model, save_pretrained_settings["save_directory"])
    print("Done.")

    if push_to_hub and hasattr(model, "config"):
        print(
            f"Saved merged model to https://huggingface.co/{username}/{save_directory.lstrip('/').split('/')[-1]}"
        )

    save_pretrained_settings["state_dict"] = None

    for j, (key, value) in enumerate(state_dict.items()):
        state_dict[key] = None
        if j % 10 == 0:
            clean_gpu_cache()
    state_dict = None
    del state_dict
    clean_gpu_cache()
    gc.collect()

    with suppress(OSError):  # `ignore_cleanup_errors` needs Python 3.10
        scratch.cleanup()
    with suppress(OSError):  # not empty: another run uses it
        os.rmdir(scratch_parent)

    _collect_garbage(before = clean_gpu_cache)
    return save_directory, username


def install_llama_cpp_clone_non_blocking():
    full_command = [
        "git",
        "clone",
        "--recursive",
        "https://github.com/ggerganov/llama.cpp",
    ]
    run_installer = subprocess.Popen(
        full_command, stdout = subprocess.DEVNULL, stderr = subprocess.STDOUT
    )
    return run_installer


def install_llama_cpp_make_non_blocking():
    # GPU conversion for GGUF weirdly breaks; see ggerganov/llama.cpp#7062.

    # Skip the make-clean probe on CMake-only checkouts, whose error output is misleading.
    IS_CMAKE = _is_cmake_only_llama_cpp("llama.cpp")

    if not IS_CMAKE:
        try:
            result = subprocess.run(
                ["make", "clean", "-C", "llama.cpp"],
                stdout = subprocess.DEVNULL,
                stderr = subprocess.DEVNULL,
            )
            IS_CMAKE = result.returncode != 0
        except FileNotFoundError:
            IS_CMAKE = True

    if not IS_CMAKE:
        n_jobs = max(int((psutil.cpu_count() or 1) * 1.5), 1)
        full_command = ["make", "all", "-j" + str(n_jobs), "-C", "llama.cpp"]
    else:
        n_jobs = max(int(psutil.cpu_count() or 1), 1)
        check = os.system(
            f"cmake llama.cpp -B llama.cpp/build -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=OFF {CURL_FLAG}"
        )

        if check != 0:
            raise RuntimeError(
                f"*** Unsloth: Failed compiling llama.cpp using os.system(...) with error {check}. Please report this ASAP!"
            )
        full_command = [
            "cmake",
            "--build",
            "llama.cpp/build",
            "--config",
            "Release",
            "-j" + str(n_jobs),
            "--clean-first",
            "--target",
        ] + LLAMA_CPP_TARGETS
    run_installer = subprocess.Popen(
        full_command, stdout = subprocess.DEVNULL, stderr = subprocess.STDOUT
    )
    return run_installer, IS_CMAKE


def install_python_non_blocking(packages = []):
    full_command = ["pip", "install"] + packages
    run_installer = subprocess.Popen(
        full_command, stdout = subprocess.DEVNULL, stderr = subprocess.STDOUT
    )
    return run_installer


# Capped at the vetted patch so a mirror cannot supply an inflated version; 0.7+ needs torch>=2.7.
_LLM_COMPRESSOR_SPEC = "llmcompressor>=0.6.0,<=0.12.0"

# llm-compressor imports TORCH_INIT_FUNCTIONS, removed in transformers 5.x; bump with llm-compressor.
_LLM_COMPRESSOR_MAX_TRANSFORMERS = "4.57.6"


def _transformers_exceeds_llm_compressor_ceiling(transformers_version = None):
    """Returns (exceeds, active_version); a parse failure gives False so a real attempt surfaces the error."""
    if transformers_version is None:
        try:
            import transformers as _tf
            transformers_version = _tf.__version__
        except Exception:
            return False, "unknown"
    try:
        from packaging.version import parse as _parse

        # Drop any local build suffix ("4.57.6+abc") so it does not skew the comparison.
        active = _parse(str(transformers_version).split("+", 1)[0])
        ceiling = _parse(_LLM_COMPRESSOR_MAX_TRANSFORMERS)
        return active > ceiling, str(transformers_version)
    except Exception:
        return False, str(transformers_version)


# What saves the same model without llm-compressor, for the messages that refuse an export.
_WITHOUT_LLM_COMPRESSOR = (
    'This works here instead: model.save_pretrained_merged("model", tokenizer, save_method = "merged_16bit"), '
    'the same call with save_method = "torchao_fp8" for FP8, or '
    'model.save_pretrained_gguf("model", tokenizer, quantization_method = "q8_0").'
)


# A caller (Unsloth Studio) can point this at an llm-compressor-main shadow (transformers>=5.9 over the existing torch); the subprocess then uses it and the ceiling check is bypassed.
_COMPRESSED_QUANTIZE_PYTHONPATH_ENV = "UNSLOTH_COMPRESSED_QUANTIZE_PYTHONPATH"


def _compressed_quantize_pythonpath():
    pp = os.environ.get(_COMPRESSED_QUANTIZE_PYTHONPATH_ENV, "").strip()
    return pp or None


def llm_compressor_manual_install_command() -> str:
    import importlib.util
    if importlib.util.find_spec("pip") is not None:
        return f"{sys.executable} -m pip install '{_LLM_COMPRESSOR_SPEC}'"
    return f"uv pip install --python {sys.executable} '{_LLM_COMPRESSOR_SPEC}'"


def _llm_compressor_missing_error(*, autoinstall_disabled: bool) -> str:
    reason = (
        ", and automatic installation is disabled via UNSLOTH_DISABLE_LLM_COMPRESSOR_AUTOINSTALL"
        if autoinstall_disabled
        else ""
    )
    message = (
        "Unsloth: llm-compressor is required for FP8/FP4 compressed export but is not "
        f"installed{reason}. Install it manually with:\n"
        f"    {llm_compressor_manual_install_command()}\n"
        "(pin torch and transformers to your current versions to avoid upgrading them)."
    )
    if not autoinstall_disabled:
        message += (
            "\nOr drop install_missing_dependencies=False to let Unsloth install the pinned "
            "package into this interpreter."
        )
    return f"{message}\n{_WITHOUT_LLM_COMPRESSOR}"


def _llm_compressor_imports_in_subprocess():
    """True only if a fresh interpreter, launched like the export's quantize runner, imports an llm-compressor inside _LLM_COMPRESSOR_SPEC."""
    # As _compressed_quantize.py, which takes its own folder off sys.path; the caller's cwd is kept so relative PYTHONPATH entries resolve the same way.
    probe = (
        "import sys; sys.path[:1] = [] if sys.path[0] == '' else sys.path[:1]\n"
        "import llmcompressor\n"
        "from llmcompressor import oneshot\n"
        "from llmcompressor.modifiers.quantization import QuantizationModifier\n"
        "print(llmcompressor.__version__)\n"
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-c", probe],
            stdout = subprocess.PIPE,
            stderr = subprocess.DEVNULL,
            text = True,
            encoding = "utf-8",
            timeout = 600,
        )
        if completed.returncode != 0:
            return False
        from packaging.requirements import Requirement

        version = completed.stdout.strip().splitlines()[-1].strip()
        return Requirement(_LLM_COMPRESSOR_SPEC).specifier.contains(version, prereleases = True)
    except Exception:
        return False


def _pillow_version():
    import importlib.metadata
    try:
        importlib.invalidate_caches()
        return importlib.metadata.version("pillow")
    except Exception:
        return None


def _put_pillow_back(before, installer):
    """Restore the Pillow llm-compressor downgraded (pillow<=12.2.0 has known security flaws). Never raises."""
    after = _pillow_version()
    try:
        from packaging.version import Version

        if before is None or after is None or Version(after) >= Version(before):
            return
        print(f"Unsloth: Putting Pillow {before} back (llm-compressor installed {after}).")
        subprocess.check_call([*installer, "--no-deps", f"pillow=={before}"])
    except Exception as e:
        logger.warning(
            f"Unsloth: llm-compressor replaced Pillow {before} with {after}, which has known security flaws, "
            f"and it could not be put back ({e}). Run: {' '.join(installer)} --no-deps pillow=={before}"
        )


def install_llm_compressor(install_missing_dependencies: bool = True):
    """May install a pinned copy, unless the argument is False or UNSLOTH_DISABLE_LLM_COMPRESSOR_AUTOINSTALL=1."""
    try:
        from llmcompressor import oneshot
        from llmcompressor.modifiers.quantization import QuantizationModifier
        return oneshot, QuantizationModifier
    except Exception:
        pass

    # Unsloth's transformers patches can break only the in-process import; reinstalling cannot fix that.
    if _llm_compressor_imports_in_subprocess():
        return None, None

    autoinstall_disabled = os.environ.get(
        "UNSLOTH_DISABLE_LLM_COMPRESSOR_AUTOINSTALL", "0"
    ).lower() not in ("0", "", "false", "no")
    if autoinstall_disabled or not install_missing_dependencies:
        raise RuntimeError(_llm_compressor_missing_error(autoinstall_disabled = autoinstall_disabled))

    print(
        "Unsloth: Installing llm-compressor for FP8/FP4 export "
        f"({_LLM_COMPRESSOR_SPEC}; pinning your torch + transformers so they are not upgraded). "
        "This can take a few minutes..."
    )
    import importlib
    import tempfile

    constraints = ""
    try:
        import torch as _torch
        constraints += f"torch=={_torch.__version__.split('+')[0]}\n"
    except Exception:
        pass
    try:
        import transformers as _tf
        constraints += f"transformers=={_tf.__version__}\n"
    except Exception:
        pass

    # uv-created or relocatable venvs may have no pip, so fall back to uv.
    import importlib.util

    if importlib.util.find_spec("pip") is not None:
        installer = [sys.executable, "-m", "pip", "install"]
    elif shutil.which("uv") is not None:
        installer = ["uv", "pip", "install", "--python", sys.executable]
    else:
        raise RuntimeError(
            "Unsloth: cannot install llm-compressor because this environment has neither pip nor "
            f"uv. Install it manually with:\n    uv pip install --python {sys.executable} '{_LLM_COMPRESSOR_SPEC}'\n"
            "(pin torch and transformers to your current versions to avoid upgrading them).\n"
            f"{_WITHOUT_LLM_COMPRESSOR}"
        )
    cmd = [*installer, _LLM_COMPRESSOR_SPEC]
    pillow = _pillow_version()
    cpath = None
    if constraints:
        with tempfile.NamedTemporaryFile("w", suffix = ".txt", delete = False) as f:
            f.write(constraints)
            cpath = f.name
        cmd += ["-c", cpath]
    try:
        subprocess.check_call(cmd)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            "Unsloth: Failed to install llm-compressor. Install it manually with:\n"
            f"    uv pip install --python {sys.executable} '{_LLM_COMPRESSOR_SPEC}'\n"
            f"or, if pip is available:\n    {sys.executable} -m pip install '{_LLM_COMPRESSOR_SPEC}'\n"
            "(pin torch and transformers to your current versions to avoid upgrading them).\n"
            f"Underlying error: {e}\n{_WITHOUT_LLM_COMPRESSOR}"
        )
    finally:
        if cpath is not None:
            try:
                os.remove(cpath)
            except Exception:
                pass
        _put_pillow_back(pillow, installer)

    importlib.invalidate_caches()
    try:
        from llmcompressor import oneshot
        from llmcompressor.modifiers.quantization import QuantizationModifier
    except Exception as e:
        if _llm_compressor_imports_in_subprocess():
            return None, None
        raise RuntimeError(
            "Unsloth: llm-compressor was installed but could not be imported. "
            "Please restart your Python session and try again.\n"
            f"Underlying error: {repr(e)}"
        )
    return oneshot, QuantizationModifier


def try_execute(commands, force_complete = False):
    for command in commands:
        with subprocess.Popen(
            command,
            shell = True,
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            bufsize = 1,
        ) as sp:
            for line in sp.stdout:
                line = line.decode("utf-8", errors = "replace")
                if "undefined reference" in line:
                    raise RuntimeError(
                        f"*** Unsloth: Failed compiling llama.cpp with {line}. Please report this ASAP!"
                    )
                elif "deprecated" in line:
                    return "CMAKE"
                elif "Unknown argument" in line:
                    raise RuntimeError(
                        f"*** Unsloth: Failed compiling llama.cpp with {line}. Please report this ASAP!"
                    )
                elif "***" in line:
                    raise RuntimeError(
                        f"*** Unsloth: Failed compiling llama.cpp with {line}. Please report this ASAP!"
                    )
                print(line, flush = True, end = "")
            if force_complete and sp.returncode is not None and sp.returncode != 0:
                raise subprocess.CalledProcessError(sp.returncode, sp.args)
    return None


def install_llama_cpp_old(version = -10):
    # Use the 10th latest release since the latest might be broken.
    releases = subprocess.check_output(
        ["git", "ls-remote", "--tags", "https://github.com/ggerganov/llama.cpp.git"]
    )
    releases = releases.decode("utf-8").replace("\t", " ").split("\n")
    for i, x in enumerate(releases):
        if "refs/tags/b" not in x:
            break
    releases = releases[:i]
    latest = releases[-1]
    version = releases[version].split(" ")[0]

    if os.path.exists("llama.cpp"):
        print(
            "**[WARNING]** You have a llama.cpp directory which is broken.\n"
            "Unsloth will DELETE the broken directory and install a new one.\n"
            "Press CTRL + C / cancel this if this is wrong. We shall wait 30 seconds.\n"
        )
        import time

        for i in range(30):
            print(f"**[WARNING]** Deleting llama.cpp directory... {30 - i} seconds left.")
            time.sleep(1)

        shutil.rmtree("llama.cpp", ignore_errors = True)

    commands = [
        "git clone --recursive https://github.com/ggerganov/llama.cpp",
        f"cd llama.cpp && git reset --hard {version} && git clean -df",
    ]
    try_execute(commands)

    use_cmake = _is_cmake_only_llama_cpp("llama.cpp")

    if not use_cmake:
        commands = [
            "make clean -C llama.cpp",
            f"make all -j{(psutil.cpu_count() or 1) * 2} -C llama.cpp",
        ]
        use_cmake = try_execute(commands) == "CMAKE"

    if use_cmake:
        commands = [
            f"cmake llama.cpp -B llama.cpp/build -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=OFF {CURL_FLAG}",
            f"cmake --build llama.cpp/build --config Release -j{(psutil.cpu_count() or 1) * 2} --clean-first --target {' '.join(LLAMA_CPP_TARGETS)}",
            "cp llama.cpp/build/bin/llama-* llama.cpp",
            "rm -rf llama.cpp/build",
        ]
        try_execute(commands)

    if not (
        os.path.exists("llama.cpp/llama-quantize.exe")
        or os.path.exists("llama.cpp/llama-quantize")
        or os.path.exists("llama.cpp/quantize.exe")
        or os.path.exists("llama.cpp/quantize")
        or os.path.exists("llama.cpp/build/bin/llama-quantize")
        or os.path.exists("llama.cpp/build/bin/quantize")
    ):
        raise RuntimeError(
            "Unsloth: The file 'llama.cpp/llama-quantize' or `llama.cpp/quantize` does not exist.\n"
            "We've also double checked the building directory under 'llama.cpp/build/bin/'.\n"
            "But we expect this file to exist! Check if the file exists under llama.cpp and investigate the building process of llama.cpp (make/cmake)!"
        )


def install_llama_cpp_blocking(use_cuda = False):
    # GPU conversion for GGUF weirdly breaks; see ggerganov/llama.cpp#7062.

    commands = [
        "git clone --recursive https://github.com/ggerganov/llama.cpp",
        "pip install gguf protobuf",
    ]
    if os.path.exists("llama.cpp"):
        return
    try_execute(commands)

    use_cmake = _is_cmake_only_llama_cpp("llama.cpp")

    if not use_cmake:
        commands = [
            "make clean -C llama.cpp",
            f"make all -j{(psutil.cpu_count() or 1) * 2} -C llama.cpp",
        ]
        use_cmake = try_execute(commands) == "CMAKE"

    if use_cmake:
        commands = [
            f"cmake llama.cpp -B llama.cpp/build -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=OFF {CURL_FLAG}",
            f"cmake --build llama.cpp/build --config Release -j{(psutil.cpu_count() or 1) * 2} --clean-first --target {' '.join(LLAMA_CPP_TARGETS)}",
            "cp llama.cpp/build/bin/llama-* llama.cpp",
            "rm -rf llama.cpp/build",
        ]
        try_execute(commands)


def get_executable(executables):
    system_directories = os.environ.get("PATH").split(os.pathsep)

    for directory in system_directories:
        for executable in executables:
            path = os.path.join(directory, executable)
            if os.path.exists(path) and os.access(path, os.X_OK):
                return path
    return None


# Output types convert_hf_to_gguf.py can emit directly via --outtype.
_DIRECT_CONVERT_OUTTYPES = ("f32", "f16", "bf16", "q8_0")


def _device_supports_bf16() -> bool:
    # torch.cuda answers False on Intel XPU and Ascend NPU, whatever the card supports.
    if DEVICE_TYPE in ("xpu", "npu"):
        return is_bfloat16_supported()
    return torch.cuda.is_bf16_supported()


def _gguf_drops_bf16() -> bool:
    """Opt-in by env variable: GGUF tools run on CPU, so bf16 needs no bf16 GPU, and f16 overflows |w| > 65504."""
    if os.environ.get("UNSLOTH_GGUF_BF16_HARDWARE_FALLBACK", "0") != "1":
        return False
    try:
        return not _device_supports_bf16()
    except Exception:
        return True


def _choose_first_conversion(
    quantization_methods,
    model_dtype,
    has_imatrix = False,
):
    """An imatrix forces the two-pass route since only llama-quantize can apply one."""
    unique_methods = set(quantization_methods)
    if len(unique_methods) == 1 and not has_imatrix:
        only_method = next(iter(unique_methods))
        if only_method in _DIRECT_CONVERT_OUTTYPES:
            return only_method
    return model_dtype


def _convert_into_gguf_directory(
    model_name,
    model_directory,
    model_dtype,
    first_conversion,
    first_conversion_dtype,
    is_vlm,
    is_gpt_oss,
    print_output,
    gguf_directory,
    conversion_staging,
    intermediate_is_transient = False,
    needs_projector = False,
):
    """A transient intermediate is deleted after quantizing, so it must not replace a file already at its name."""
    print("Unsloth: Preparing converter script...")
    with use_local_gguf():
        converter_path, supported_text_archs, supported_vision_archs = (
            _download_convert_hf_to_gguf()
        )

        print(f"Unsloth: [1] Converting model into {first_conversion_dtype} GGUF format.")
        print(f"This might take 3 minutes...")

        initial_files, is_vlm_update = convert_to_gguf(
            model_name = (
                model_name
                if conversion_staging is None
                else os.path.join(conversion_staging, model_name)
            ),
            input_folder = model_directory,
            model_dtype = model_dtype,
            quantization_type = first_conversion,
            converter_location = converter_path,
            supported_text_archs = supported_text_archs,
            supported_vision_archs = supported_vision_archs,
            is_vlm = is_vlm,
            is_gpt_oss = is_gpt_oss,
            max_shard_size = "50GB",
            print_output = print_output,
        )
    if needs_projector and not is_vlm_update:
        for file in initial_files:
            Path(file).unlink(missing_ok = True)
        raise RuntimeError(
            "This LoRA trained only the vision / audio layers. A GGUF export keeps those in the projector (mmproj) "
            "file, which llama.cpp could not convert (see the message above). The text GGUF alone would be the "
            "base model without your LoRA, so no GGUF was saved.\n"
            "Use `model.save_pretrained_merged(...)` for the merged 16bit model, or `model.save_pretrained(...)` "
            "for the LoRA adapter."
        )
    for file in initial_files:
        if not os.path.exists(file):
            # Disk advice is only right when disk is the problem; an unsupported converter also fails here.
            if IS_KAGGLE_ENVIRONMENT and _gguf_failure_looks_like_disk(
                RuntimeError(f"Conversion produced no output at {file}"),
                os.path.dirname(file) or None,
            ):
                raise RuntimeError(
                    f"Unsloth: Conversion failed for {file}\n"
                    "You are in a Kaggle environment with limited disk space (20GB).\n"
                    "Try saving to /tmp for more space or use a smaller model.\n"
                    "Alternatively, save the 16bit model first, then convert manually."
                )
            else:
                raise RuntimeError(
                    f"Unsloth: Conversion failed for {file}\nPlease check disk space and try again."
                )

    os.makedirs(gguf_directory, exist_ok = True)
    destinations = {
        fpath: os.path.join(gguf_directory, os.path.basename(fpath)) for fpath in initial_files
    }
    if intermediate_is_transient:
        text_files = [f for f in initial_files if "-mmproj" not in os.path.basename(f).lower()]
        if any(os.path.lexists(destinations[f]) for f in text_files):
            destinations.update(_transient_gguf_names(text_files, gguf_directory))
    moved_files = []
    for fpath in initial_files:
        dst = destinations[fpath]
        _place_gguf_output(fpath, dst)
        moved_files.append(dst)
    return moved_files, is_vlm_update


_MMPROJ_SUFFIX = re.compile(r"-mmproj(-\d{5}-of-\d{5})?\.gguf$", re.IGNORECASE)


def _prefix_mmproj_names(files):
    """LM Studio only pairs a projector whose name starts with `mmproj`."""
    renamed = []
    for path in files:
        head, name = os.path.split(path)
        if _MMPROJ_SUFFIX.search(name) and os.path.isfile(path):
            dst = os.path.join(head, "mmproj-" + _MMPROJ_SUFFIX.sub(r"\1.gguf", name))
            _place_gguf_output(path, dst)
            path = dst
        renamed.append(path)
    return renamed


def _transient_gguf_names(text_files, gguf_directory):
    """One marker for every shard, ahead of the `-0000k-of-0000n` suffix llama-quantize finds the rest by."""
    import uuid
    while True:
        marker = f".unsloth-intermediate-{uuid.uuid4().hex[:8]}"
        names = {}
        for fpath in text_files:
            match = re.match(r"^(.*?)(-\d{5}-of-\d{5})?\.gguf$", os.path.basename(fpath))
            stem, split = (
                (match.group(1), match.group(2) or "") if match else (os.path.basename(fpath), "")
            )
            names[fpath] = os.path.join(gguf_directory, f"{stem}{marker}{split}.gguf")
        if not any(os.path.lexists(dst) for dst in names.values()):
            return names


def _gguf_conversion_staging(gguf_directory):
    """Staging inside `gguf_directory` makes placement a rename even when the CWD is on another filesystem."""
    import tempfile

    created = False
    try:
        if not os.path.isdir(gguf_directory):
            os.makedirs(gguf_directory, exist_ok = True)
            created = True
        return tempfile.mkdtemp(prefix = ".unsloth_gguf_convert_", dir = gguf_directory), created
    except Exception:
        if created:
            _remove_empty_directory(gguf_directory)
        return None, False


# MAX_PATH 260 incl. terminator without LongPathsEnabled; the converter appends at most `.BF16-mmproj-00001-of-00002.gguf` (32 chars).
_WINDOWS_MAX_PATH_CHARS = 259
_GGUF_CONVERTER_SUFFIX_CHARS = 40


def _staged_conversion_fits_path_limit(staging, model_name):
    """False on Windows when a converter output inside `staging` could pass MAX_PATH."""
    if not IS_WINDOWS:
        return True
    try:
        staged = os.path.abspath(os.path.join(staging, model_name))
    except Exception:
        return False
    return len(staged) + _GGUF_CONVERTER_SUFFIX_CHARS <= _WINDOWS_MAX_PATH_CHARS


def _remove_empty_directory(directory):
    try:
        os.rmdir(directory)
    except OSError:
        pass


def _partial_gguf_path(final):
    """Uses a short sibling name when appending `.tmp` would pass NAME_MAX or Windows MAX_PATH."""
    head, name = os.path.split(final)
    if len(os.fsencode(name)) + 4 <= 255 and not (
        IS_WINDOWS and len(os.path.abspath(final)) + 4 > _WINDOWS_MAX_PATH_CHARS
    ):
        return final + ".tmp"
    return os.path.join(head, f"~{os.urandom(4).hex()}.tmp")


def _is_new_or_empty_folder(path):
    """Studio makes the output folder before the merge. A link or mount to another disk cannot take moved files."""
    if not os.path.lexists(path):
        return True
    try:
        parent = os.path.dirname(os.path.abspath(path))
        return (
            os.stat(path).st_dev == os.stat(parent).st_dev
            and not os.listdir(path)
            and os.access(path, os.W_OK | os.X_OK)
        )
    except OSError:
        return False


def _place_gguf_output(src, dst):
    """`os.replace` also overwrites on Windows; `shutil.move` covers what it refuses, such as cross-device moves."""
    if os.path.abspath(src) == os.path.abspath(dst):
        return
    try:
        os.replace(src, dst)
    except OSError:
        shutil.move(src, dst)


def _move_merged_model(source, target):
    """config.json goes last and a failure removes what was moved, so half a model never looks complete."""
    names = sorted(os.listdir(source), key = lambda name: name == "config.json")
    placed = []
    try:
        for name in names:
            placed.append(os.path.join(target, name))
            _place_gguf_output(os.path.join(source, name), placed[-1])
    except BaseException:
        for path in placed:
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors = True)
            else:
                with suppress(OSError):
                    os.remove(path)
        raise


def _record_gemma_linear_rope_in_gguf(
    model_directory,
    gguf_files,
    factor = None,
):
    """llama.cpp's Gemma / Gemma 2 converters drop linear RoPE scaling, so add it to the GGUF header."""
    if factor is None:
        try:
            with open(os.path.join(model_directory, "config.json"), "r", encoding = "utf-8") as f:
                config = json.load(f)
        except Exception:
            return
        rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
        if config.get("model_type") not in ("gemma", "gemma2") or not isinstance(rope, dict):
            return
        if (rope.get("rope_type") or rope.get("type")) != "linear":
            return
        factor = rope.get("factor", 1.0)
    factor = float(factor)
    if factor == 1.0:
        return
    _NO_METADATA = object()

    def _plan_insert(gguf, path):
        # _NO_METADATA marks a later shard of a split GGUF: llama.cpp reads hparams from the first shard alone.
        reader = gguf.GGUFReader(path, "r")
        arch = reader.get_field(gguf.Keys.General.ARCHITECTURE)
        if arch is None:
            return _NO_METADATA
        arch = arch.contents()
        if arch not in ("gemma", "gemma2") or f"{arch}.rope.scaling.type" in reader.fields:
            return None
        order = "<" if reader.endianess == gguf.GGUFEndian.LITTLE else ">"
        end = lambda field: int(field.offset) + sum(int(p.nbytes) for p in field.parts)
        kv_end = max(end(field) for field in reader.fields.values())
        info_end = max([kv_end] + [end(tensor.field) for tensor in reader.tensors])
        kv_count = int(reader.fields["GGUF.kv_count"].parts[0][0])
        return dict(
            arch = arch,
            order = order,
            kv_end = kv_end,
            info_end = info_end,
            kv_count = kv_count,
            alignment = int(reader.alignment),
            data_offset = int(reader.data_offset),
        )

    def _insert_linear_rope(gguf, path, plan):
        import struct

        order = plan["order"]

        def _key(name, value_type):
            name = name.encode("utf-8")
            return struct.pack(f"{order}Q", len(name)) + name + struct.pack(f"{order}I", value_type)

        value = gguf.RopeScalingType.LINEAR.value.encode("utf-8")
        added = (
            _key(f"{plan['arch']}.rope.scaling.type", int(gguf.GGUFValueType.STRING))
            + struct.pack(f"{order}Q", len(value))
            + value
            + _key(f"{plan['arch']}.rope.scaling.factor", int(gguf.GGUFValueType.FLOAT32))
            + struct.pack(f"{order}f", factor)
        )
        align = plan["alignment"]
        new_info_end = plan["info_end"] + len(added)
        new_data_offset = -(-new_info_end // align) * align
        shift = new_data_offset - plan["data_offset"]
        chunk = 64 * 1024 * 1024
        with open(path, "r+b") as f:
            f.seek(0, os.SEEK_END)
            position = f.tell()
            # Back to front, so every chunk is read before the shifted data overwrites it.
            while shift and position > plan["data_offset"]:
                start = max(plan["data_offset"], position - chunk)
                f.seek(start)
                block = f.read(position - start)
                f.seek(start + shift)
                f.write(block)
                position = start
            f.seek(0)
            head = bytearray(f.read(plan["info_end"]))
            head[16:24] = struct.pack(f"{order}Q", plan["kv_count"] + 2)
            kv_end = plan["kv_end"]
            header = bytes(head[:kv_end]) + added + bytes(head[kv_end:])
            f.seek(0)
            f.write(header + b"\x00" * (new_data_offset - len(header)))

    try:
        with use_local_gguf():
            import gguf
            plans = [(path, _plan_insert(gguf, path)) for path in gguf_files]
        plans = [(path, plan) for path, plan in plans if plan is not _NO_METADATA]
        if not plans:
            raise ValueError("no GGUF file carries general.architecture")
    except Exception as error:
        if os.environ.get("UNSLOTH_GGUF_ALLOW_UNSCALED_ROPE", "0") == "1":
            logger.warning(
                f"Unsloth: could not record linear RoPE scaling {factor} in the GGUF ({error}); "
                "it will run unscaled, unlike the trained model."
            )
            return
        raise RuntimeError(
            f"Unsloth: this Gemma model uses linear RoPE scaling (factor {factor}), which "
            f"llama.cpp's converter leaves out, and adding it to the GGUF failed: {error}. "
            "The GGUF would run unscaled, unlike the trained model. Set "
            "UNSLOTH_GGUF_ALLOW_UNSCALED_ROPE=1 to keep it anyway."
        ) from error
    gc.collect()  # Windows cannot rename or extend a file that is still mapped.
    for path, plan in plans:
        if plan is None:
            continue
        # Edit under a short temp name (long ones overflow 255 bytes / MAX_PATH) so interruption can't break `path`.
        staged = os.path.join(
            os.path.dirname(os.path.abspath(path)), f".unsloth_rope_{os.getpid()}_{id(plan):x}.tmp"
        )
        os.replace(path, staged)
        try:
            _insert_linear_rope(gguf, staged, plan)
        except BaseException as error:
            try:
                os.remove(staged)
            except OSError:
                pass
            if not isinstance(error, Exception):
                raise
            raise RuntimeError(
                f"Unsloth: adding linear RoPE scaling (factor {factor}) to {path} failed part "
                f"way ({error}), so the half-edited file was removed. Please retry the export."
            ) from error
        os.replace(staged, path)


def save_to_gguf(
    model_name: str,
    model_type: str,
    model_dtype: str,
    is_sentencepiece: bool = False,
    model_directory: str = "unsloth_finetuned_model",
    quantization_method = "fast_quantized",
    first_conversion: str = None,
    is_vlm: bool = False,
    is_gpt_oss: bool = False,
    imatrix = None,
    gguf_directory: Optional[Union[str, os.PathLike]] = None,
    merge_is_disposable: bool = False,
    preexisting_weights = None,
    gemma_linear_rope = None,
    already_made = None,
    needs_projector: bool = False,
):
    """`merge_is_disposable`: this export wrote `model_directory`, so its weights may be reclaimed if disk is short."""
    if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
        print_output = True
    else:
        print_output = False

    assert model_dtype == "float16" or model_dtype == "bfloat16"
    model_dtype = "f16" if model_dtype == "float16" else "bf16"

    if isinstance(quantization_method, list):
        pass
    elif isinstance(quantization_method, str):
        quantization_method = [
            quantization_method,
        ]
    elif isinstance(quantization_method, tuple):
        quantization_method = list(quantization_method)
    else:
        raise TypeError("Unsloth: quantization_method can only be a string or a list of strings")

    if model_dtype == "bf16" and _gguf_drops_bf16():
        logger.warning(
            "Unsloth: Cannot convert to bf16 GGUF since your computer doesn't support it.\n"
            "We shall switch instead to f16."
        )
        model_dtype = "f16"

    has_imatrix = imatrix is not None and str(imatrix) != ""
    if has_imatrix:
        # Older unsloth_zoo lacks the imatrix kwarg; fail before the expensive conversion.
        import inspect
        if "imatrix" not in inspect.signature(quantize_gguf).parameters:
            raise RuntimeError(
                "Unsloth: your installed unsloth_zoo's quantize_gguf does not support imatrix.\n"
                "Please upgrade it:  uv pip install --upgrade unsloth_zoo"
            )

    new_quantization_methods = []
    for quant_method in quantization_method:
        if quant_method == "not_quantized":
            quant_method = model_dtype
        elif quant_method == "fast_quantized":
            quant_method = "q8_0"
        elif quant_method == "quantized":
            quant_method = "q4_k_m"
        elif quant_method is None:
            quant_method = "q8_0"

        _check_quant_method(quant_method, has_imatrix)

        new_quantization_methods.append(quant_method)
    quantization_method = new_quantization_methods

    if is_gpt_oss:
        print("Unsloth: GPT-OSS model detected - using special conversion settings")
        first_conversion = "None"
        # GPT-OSS does not quantize, so keep only one conversion method.
        quantization_method = ["None"]
    elif first_conversion is None:
        first_conversion = _choose_first_conversion(
            quantization_method,
            model_dtype,
            has_imatrix = has_imatrix,
        )

    if first_conversion == "bf16" and _gguf_drops_bf16():
        logger.warning("Unsloth: Switching bf16 to f16 due to hardware limitations")
        first_conversion = "f16"

    first_conversion_dtype = "" if first_conversion == "None" else first_conversion
    needs_quantize_pass = any(m != first_conversion for m in quantization_method)
    if needs_quantize_pass:
        second_step = f"[2] Converting GGUF {first_conversion_dtype} to {quantization_method} might take 10 minutes each."
        total_line = "In total, you will have to wait at least 16 minutes."
    else:
        second_step = f"[2] Single-pass export: converting straight to {quantization_method} - no separate quantize step."
        total_line = "In total, you will have to wait at least 6 minutes."
    print_info = (
        f"==((====))==  Unsloth: Conversion from HF to GGUF information\n"
        f"   {chr(92)}{chr(92)}   /|    [0] Installing llama.cpp might take 3 minutes.\n"
        f"O^O/ {chr(92)}_/ {chr(92)}    [1] Converting HF to GGUF {first_conversion_dtype} might take 3 minutes.\n"
        f"{chr(92)}        /    {second_step}\n"
        f' "-____-"     {total_line}\n'
    )
    print(print_info)

    try:
        quantizer_location, converter_location = check_llama_cpp()
        print("Unsloth: llama.cpp found in the system. Skipping installation.")
    except:
        print("Unsloth: Installing llama.cpp. This might take 3 minutes...")
        # GGUF conversion does not need CUDA, and Kaggle cannot build with it anyway.
        quantizer_location, converter_location = install_llama_cpp(
            gpu_support = False,
            print_output = print_output,
        )

    if gguf_directory is None:
        gguf_directory = f"{model_directory}_gguf"
    else:
        gguf_directory = os.fspath(gguf_directory)
    conversion_staging, created_gguf_directory = _gguf_conversion_staging(gguf_directory)
    if conversion_staging is not None and not _staged_conversion_fits_path_limit(
        conversion_staging, model_name
    ):
        shutil.rmtree(conversion_staging, ignore_errors = True)
        if created_gguf_directory:
            _remove_empty_directory(gguf_directory)
        conversion_staging, created_gguf_directory = None, False
    try:
        initial_files, is_vlm_update = _convert_into_gguf_directory(
            model_name = model_name,
            model_directory = model_directory,
            model_dtype = model_dtype,
            first_conversion = first_conversion,
            first_conversion_dtype = first_conversion_dtype,
            is_vlm = is_vlm,
            is_gpt_oss = is_gpt_oss,
            print_output = print_output,
            gguf_directory = gguf_directory,
            conversion_staging = conversion_staging,
            # Deleted after quantizing, so it must never take a prior export's name.
            intermediate_is_transient = not is_gpt_oss
            and first_conversion not in quantization_method,
            needs_projector = needs_projector,
        )
    except BaseException:
        if conversion_staging is not None:
            shutil.rmtree(conversion_staging, ignore_errors = True)
            if created_gguf_directory:
                _remove_empty_directory(gguf_directory)
        raise
    if conversion_staging is not None:
        shutil.rmtree(conversion_staging, ignore_errors = True)
    is_vlm = is_vlm_update
    _record_gemma_linear_rope_in_gguf(model_directory, initial_files, gemma_linear_rope)

    print(f"Unsloth: Initial conversion completed! Files: {initial_files}")

    all_saved_locations = initial_files.copy()

    n_cpus = psutil.cpu_count()
    if n_cpus is None:
        n_cpus = 1
    n_cpus *= 2
    from ._cpu_thread_limit import cpu_limit

    thread_limit = cpu_limit()
    if thread_limit is not None:
        n_cpus = thread_limit

    if not is_gpt_oss:
        base_gguf = initial_files[0]

        already_made = already_made or {}
        second_pass_methods = [
            m for m in dict.fromkeys(quantization_method) if m != first_conversion
        ]
        methods_to_quantize = [m for m in second_pass_methods if m not in already_made]

        # The merge is not read again, and on a tight disk its bytes are what run the export out. Nemotron-3-Nano-30B-A3B on 132GB: 63GB merge + 60GB GGUF + 18GB Q4_K_M = 141GB, and llama-quantize died mid-write. Only fires when the room is not there.
        _free_merge_if_disk_is_tight(
            model_directory,
            gguf_directory,
            initial_files,
            quant_methods = methods_to_quantize,
            first_conversion = first_conversion,
            merge_is_disposable = merge_is_disposable,
            preexisting_weights = preexisting_weights,
        )

        def _quantize_one(quant_method, n_threads = None):
            output_location = os.path.join(
                gguf_directory, f"{model_name}.{quant_method.upper()}.gguf"
            )
            partial_location = _partial_gguf_path(output_location)
            try:
                # Pass imatrix only when set, so an older unsloth_zoo still handles plain quants.
                quant_kwargs = dict(
                    input_gguf = base_gguf,
                    output_gguf = partial_location,
                    quant_type = quant_method,
                    quantizer_location = quantizer_location,
                    print_output = print_output,
                )
                if has_imatrix:
                    quant_kwargs["imatrix"] = imatrix
                if n_threads is not None:
                    quant_kwargs["n_threads"] = n_threads
                quantize_gguf(**quant_kwargs)
                _place_gguf_output(partial_location, output_location)
                return output_location
            except Exception as e:
                # Judge "no room" against what this pass writes, not a constant. Priced as a lower bound, not the generous reclamation estimate: a high guess calls a disk full that had room.
                try:
                    _ratio = _gguf_output_size_ratio(
                        quant_method,
                        first_conversion,
                        upper_bound = False,
                    )
                    _needed = (
                        None
                        if _ratio is None
                        else int(
                            sum(
                                os.path.getsize(f)
                                for f in initial_files
                                if os.path.isfile(f)
                                and "-mmproj" not in os.path.basename(f).lower()
                            )
                            * _ratio
                        )
                    )
                except OSError:
                    _needed = None
                # A broken quantizer with free space left is not a disk problem.
                if IS_KAGGLE_ENVIRONMENT and _gguf_failure_looks_like_disk(
                    e,
                    gguf_directory,
                    needed_bytes = _needed,
                    partial_output = partial_location,
                ):
                    raise RuntimeError(
                        f"Unsloth: Quantization failed for {output_location}\n"
                        "You are in a Kaggle environment, which might be the reason this is failing.\n"
                        "Kaggle only provides 20GB of disk space in the working directory.\n"
                        "Merging to 16bit for 7b models use 16GB of space.\n"
                        "This means using `model.{save_pretrained/push_to_hub}_merged` works, but\n"
                        "`model.{save_pretrained/push_to_hub}_gguf will use too much disk space.\n"
                        "You can try saving it to the `/tmp` directory for larger disk space.\n"
                        "I suggest you to save the 16bit model first, then use manual llama.cpp conversion.\n"
                        f"Error: {e}"
                    ) from e
                elif _gguf_failure_looks_like_disk(
                    e,
                    gguf_directory,
                    needed_bytes = _needed,
                    partial_output = partial_location,
                ):
                    # The rebuild advice below only fits a broken quantizer; it fixes nothing on a full disk.
                    try:
                        _free_gb = shutil.disk_usage(gguf_directory).free / 1024**3
                        _where = f" ({_free_gb:.1f}GB free at {gguf_directory})"
                    except OSError:
                        _where = ""
                    raise RuntimeError(
                        f"Unsloth: Quantization failed for {output_location}\n"
                        f"This looks like the disk running out, not a problem "
                        f"with llama.cpp{_where}.\n"
                        "The GGUF export needs room for the 16-bit merge, the "
                        "base GGUF and the quantized output at the same time.\n"
                        "Free some space, or save to a larger filesystem, then "
                        "run the quantization again.\n"
                        f"Error: {e}"
                    ) from e
                else:
                    if IS_WINDOWS:
                        build_instructions = (
                            f'cd "{LLAMA_CPP_DEFAULT_DIR}"\n'
                            f"cmake -S . -B build -DBUILD_SHARED_LIBS=OFF\n"
                            f"cmake --build build --config Release"
                        )
                    else:
                        build_instructions = (
                            f'cd "{LLAMA_CPP_DEFAULT_DIR}" && make clean && make all -j'
                        )

                    raise RuntimeError(
                        f"Unsloth: Quantization failed for {output_location}\n"
                        "You might have to compile llama.cpp yourself, then run this again.\n"
                        "You do not need to close this Python program. Run the following commands in a new terminal:\n"
                        f'git clone --recursive https://github.com/ggerganov/llama.cpp "{LLAMA_CPP_DEFAULT_DIR}"\n'
                        f"{build_instructions}\n"
                        "Once that's done, redo the quantization.\n"
                        f"Error: {e}"
                    ) from e  # keep the cause: the OOM check walks it for the returncode
            finally:
                Path(partial_location).unlink(missing_ok = True)

        # Outputs already on disk pre-date this run; never delete them on a failure.
        preexisting_outputs = {
            m
            for m in methods_to_quantize
            if os.path.exists(os.path.join(gguf_directory, f"{model_name}.{m.upper()}.gguf"))
        }
        # Each llama-quantize pass loads the whole base GGUF into RAM, so two at once need headroom for two copies.
        try:
            base_bytes = sum(
                os.path.getsize(f)
                for f in initial_files
                if "-mmproj" not in os.path.basename(f).lower()
            )
            mem_ok = _host_memory_bytes()[1] >= int(2.5 * base_bytes)
        except Exception:
            mem_ok = False
        _parallel_flag = os.environ.get("UNSLOTH_PARALLEL_GGUF_QUANTS", "1").strip().lower()
        parallel_quants = (
            len(methods_to_quantize) > 1
            and not print_output
            and not IS_KAGGLE_ENVIRONMENT
            and not IS_COLAB_ENVIRONMENT
            and mem_ok
            and _parallel_flag not in ("0", "false", "no", "off", "")
        )
        if parallel_quants:
            max_workers = min(2, len(methods_to_quantize))
            per_worker_threads = max(1, n_cpus // max_workers)
            print(
                f"Unsloth: [2] Converting GGUF {first_conversion_dtype} into "
                f"{methods_to_quantize}, {max_workers} at a time. This might take 10 minutes each..."
            )
            from concurrent.futures import ThreadPoolExecutor, wait, FIRST_EXCEPTION

            quantized_files = [None] * len(methods_to_quantize)
            with ThreadPoolExecutor(max_workers = max_workers) as pool:
                future_to_idx = {
                    pool.submit(_quantize_one, method, per_worker_threads): i
                    for i, method in enumerate(methods_to_quantize)
                }
                done, pending = wait(future_to_idx, return_when = FIRST_EXCEPTION)
                # Do not start queued passes after a failure, to avoid filling the disk.
                for fut in pending:
                    fut.cancel()
                first_exc = next((f.exception() for f in done if f.exception() is not None), None)
                if first_exc is not None:
                    # Remove only outputs this run created, so a rerun never deletes a prior artifact.
                    wait(future_to_idx)
                    for method in methods_to_quantize:
                        if method in preexisting_outputs:
                            continue
                        Path(
                            os.path.join(gguf_directory, f"{model_name}.{method.upper()}.gguf")
                        ).unlink(missing_ok = True)
                    raise first_exc
                for fut, i in future_to_idx.items():
                    quantized_files[i] = fut.result()
        else:
            quantized_files = []
            for quant_method in methods_to_quantize:
                print(
                    f"Unsloth: [2] Converting GGUF {first_conversion_dtype} into {quant_method}. This might take 10 minutes..."
                )
                quantized_files.append(_quantize_one(quant_method, thread_limit))

        made = {**already_made, **dict(zip(methods_to_quantize, quantized_files))}
        quantized_files = [made[m] for m in second_pass_methods]
        all_saved_locations.extend(quantized_files)
        quants_created = len(quantized_files) > 0
        print("Unsloth: Model files cleanup...")
        want_full_precision = first_conversion in quantization_method
        if quants_created:
            base_files = [f for f in initial_files if "-mmproj" not in os.path.basename(f).lower()]
            if not want_full_precision:
                for f in base_files:
                    if f in all_saved_locations:
                        all_saved_locations.remove(f)
                    Path(f).unlink(missing_ok = True)

            # Flip the list to get [text_model, mmproj] order.
            all_saved_locations.reverse()

            # Keep base files off the list boundaries: example commands use [0] as the model and [-1] as the mmproj.
            if want_full_precision and len(all_saved_locations) > len(base_files) + 1:
                for f in base_files:
                    if f in all_saved_locations:
                        all_saved_locations.remove(f)
                for i, f in enumerate(base_files):
                    all_saved_locations.insert(1 + i, f)
    else:
        print("Unsloth: GPT-OSS model - skipping additional quantizations")
        want_full_precision = True

    if is_vlm:
        all_saved_locations = _prefix_mmproj_names(all_saved_locations)

    print(f"Unsloth: All GGUF conversions completed successfully!")
    print(f"Generated files: {all_saved_locations}")

    return all_saved_locations, want_full_precision, is_vlm


@_model_parallel_refuses_save("save_pretrained_merged")
def unsloth_save_pretrained_merged(
    self,
    save_directory: Union[str, os.PathLike],
    tokenizer = None,
    save_method: str = "merged_16bit",  # ["lora", "merged_16bit", "merged_4bit"]
    push_to_hub: bool = False,
    token: Optional[Union[str, bool]] = None,
    is_main_process: bool = True,
    state_dict: Optional[dict] = None,
    save_function: Callable = torch.save,
    max_shard_size: Union[int, str] = "5GB",
    safe_serialization: bool = True,
    variant: Optional[str] = None,
    save_peft_format: bool = True,
    tags: List[str] = None,
    temporary_location: str = "_unsloth_temporary_saved_buffers",
    maximum_memory_usage: float = 0.75,
    datasets: Optional[List[str]] = None,
    calibration_dataset = None,
    num_calibration_samples: int = 512,
    max_seq_length: int = 2048,
    install_missing_dependencies: bool = True,
):
    """
    Same as .save_pretrained(...) except 4bit weights are auto
    converted to float16 with as few overhead as possible.

    Choose for `save_method` to be either:
    1. `merged_16bit`: Merge LoRA into float16 weights. Useful for GGUF / llama.cpp.
    2.  `merged_4bit`: Merge LoRA into int4 weights. Useful for DPO / HF inference.
    3.  `lora`: Save the LoRA adapter itself, with no merging: `adapter_config.json`
        plus `adapter_model.safetensors`, and no base-model weights at all (the adapter
        is written as `adapter_model.bin` instead when `safe_serialization = False`).
        Passing `tokenizer` also writes that tokenizer's files, exactly as the merge
        methods do. Useful for HF inference.
        `lora_server`: the same adapter, laid out for vLLM and SGLang. Load the `lora` save in Unsloth, PEFT and GGUF.
    4.  FP8 / FP4 compressed export for vLLM (`fp8`, `mxfp4`, `nvfp4`, `mxfp8`): keeps the
        16bit merge at `save_directory` and writes the quantized checkpoint to
        `save_directory + "-<fmt>"`. A missing llm-compressor is installed on first use; pass
        ``install_missing_dependencies=False`` to raise with the install command instead.

    `safe_serialization` defaults to safetensors. `None` is stronger than the default `True`: on a host
    with at most two physical CPUs the default downgrades to a pickle, since safetensors is
    roughly 10x slower there, while `None` pins safetensors through that fallback. `False`
    asks for a pickle.
    """
    if is_lora_server(save_method):
        return save_lora_server(
            self,
            save_directory,
            tokenizer,
            push_to_hub = push_to_hub,
            token = token,
            is_main_process = is_main_process,
            state_dict = state_dict,
            tags = tags,
            datasets = datasets,
        )
    if tokenizer is None:
        logger.warning_once(
            "Unsloth: You're not saving a tokenizer as well?\n"
            "You can do it separately via `tokenizer.save_pretrained(...)`"
        )

    # On Kaggle, relative paths under /kaggle/working that do not fit move to /tmp.
    _forwards_state_dict, _writes_model_verbatim = _merge_writer_disposition(self, save_method)
    save_directory = _preflight_merge_disk(
        self,
        save_directory,
        save_method,
        push_to_hub = push_to_hub,
        state_dict = state_dict,
        forwards_state_dict = _forwards_state_dict,
        writes_model_verbatim = _writes_model_verbatim,
        # No writer_runs_merge_guard: unsloth_save_model writes plain merges without merge_and_overwrite_lora.
    )

    _compressed = _normalize_compressed_method(save_method)
    if _compressed is not None:
        scheme, needs_calibration, suffix = _compressed
        _unsloth_save_compressed_tensors(
            model = self,
            save_directory = save_directory,
            tokenizer = tokenizer,
            scheme = scheme,
            needs_calibration = needs_calibration,
            suffix = suffix,
            push_to_hub = push_to_hub,
            token = token,
            is_main_process = is_main_process,
            calibration_dataset = calibration_dataset,
            num_calibration_samples = num_calibration_samples,
            max_seq_length = max_seq_length,
            install_missing_dependencies = install_missing_dependencies,
            state_dict = state_dict,
            save_function = save_function,
            max_shard_size = max_shard_size,
            safe_serialization = safe_serialization,
            variant = variant,
            save_peft_format = save_peft_format,
            tags = tags,
            temporary_location = temporary_location,
            maximum_memory_usage = maximum_memory_usage,
            datasets = datasets,
        )
        _collect_garbage()
        return

    _torchao = _normalize_torchao_method(save_method)
    if _torchao is not None:
        kind, suffix = _torchao
        _unsloth_save_torchao(
            model = self,
            save_directory = save_directory,
            tokenizer = tokenizer,
            kind = kind,
            suffix = suffix,
            push_to_hub = push_to_hub,
            token = token,
            is_main_process = is_main_process,
            state_dict = state_dict,
            save_function = save_function,
            max_shard_size = max_shard_size,
            safe_serialization = safe_serialization,
            variant = variant,
            save_peft_format = save_peft_format,
            tags = tags,
            temporary_location = temporary_location,
            maximum_memory_usage = maximum_memory_usage,
            datasets = datasets,
        )
        _collect_garbage()
        return

    arguments = dict(locals())
    arguments["model"] = self
    del arguments["self"]
    del arguments["_compressed"]
    del arguments["_torchao"]
    del arguments["_forwards_state_dict"]
    del arguments["_writes_model_verbatim"]
    del arguments["calibration_dataset"]
    del arguments["num_calibration_samples"]
    del arguments["max_seq_length"]
    del arguments["install_missing_dependencies"]
    unsloth_save_model(**arguments)
    _collect_garbage()


@_model_parallel_refuses_save("push_to_hub_merged")
def unsloth_push_to_hub_merged(
    self,
    repo_id: str,
    tokenizer = None,
    save_method: str = "merged_16bit",  # ["lora", "merged_16bit", "merged_4bit", "fp8", "mxfp4", "nvfp4", "mxfp8"]
    use_temp_dir: Optional[bool] = None,
    commit_message: Optional[str] = "Trained with Unsloth",
    private: Optional[bool] = None,
    token: Union[bool, str, None] = None,
    max_shard_size: Union[int, str, None] = "5GB",
    create_pr: bool = False,
    safe_serialization: bool = True,
    revision: str = None,
    commit_description: str = "Upload model trained with Unsloth 2x faster",
    tags: Optional[List[str]] = None,
    temporary_location: str = "_unsloth_temporary_saved_buffers",
    maximum_memory_usage: float = 0.75,
    datasets: Optional[List[str]] = None,
    calibration_dataset = None,
    num_calibration_samples: int = 512,
    max_seq_length: int = 2048,
    install_missing_dependencies: bool = True,
):
    """
    Same as .push_to_hub(...) except 4bit weights are auto
    converted to float16 with as few overhead as possible.

    Choose for `save_method` to be either:
    1. `merged_16bit`: Merge LoRA into float16 weights. Useful for GGUF / llama.cpp.
    2.  `merged_4bit`: Merge LoRA into int4 weights. Useful for DPO / HF inference.
    3.  `lora`: Save the LoRA adapter itself, with no merging: `adapter_config.json`
        plus `adapter_model.safetensors`, and no base-model weights at all (the adapter
        is written as `adapter_model.bin` instead when `safe_serialization = False`).
        Passing `tokenizer` also writes that tokenizer's files, exactly as the merge
        methods do. Useful for HF inference.
        `lora_server`: the same adapter, laid out for vLLM and SGLang. Load the `lora` save in Unsloth, PEFT and GGUF.
    4.  FP8 / FP4 compressed export for vLLM: `fp8`, `mxfp4`, `nvfp4`, `mxfp8`.
        Pass ``install_missing_dependencies=False`` to never auto-install llm-compressor.

    `safe_serialization` defaults to safetensors. `None` is stronger than the default `True`: on a host
    with at most two physical CPUs the default downgrades to a pickle, since safetensors is
    roughly 10x slower there, while `None` pins safetensors through that fallback. `False`
    asks for a pickle.
    """
    if is_lora_server(save_method):
        return save_lora_server(
            self,
            repo_id,
            tokenizer,
            push_to_hub = True,
            token = token,
            private = private,
            commit_message = commit_message,
            commit_description = commit_description,
            create_pr = create_pr,
            revision = revision,
            tags = tags,
            datasets = datasets,
        )
    if tokenizer is None:
        logger.warning_once(
            "Unsloth: You're not saving a tokenizer as well?\n"
            "You can do it separately via `tokenizer.push_to_hub(...)`"
        )

    _compressed = _normalize_compressed_method(save_method)
    if _compressed is not None:
        scheme, needs_calibration, suffix = _compressed
        _unsloth_save_compressed_tensors(
            model = self,
            save_directory = repo_id,
            tokenizer = tokenizer,
            scheme = scheme,
            needs_calibration = needs_calibration,
            suffix = suffix,
            push_to_hub = True,
            token = token,
            private = private,
            commit_message = commit_message,
            commit_description = commit_description,
            create_pr = create_pr,
            revision = revision,
            calibration_dataset = calibration_dataset,
            num_calibration_samples = num_calibration_samples,
            max_seq_length = max_seq_length,
            install_missing_dependencies = install_missing_dependencies,
            use_temp_dir = use_temp_dir,
            max_shard_size = max_shard_size,
            safe_serialization = safe_serialization,
            tags = tags,
            temporary_location = temporary_location,
            maximum_memory_usage = maximum_memory_usage,
            datasets = datasets,
        )
        _collect_garbage()
        return

    _torchao = _normalize_torchao_method(save_method)
    if _torchao is not None:
        kind, suffix = _torchao
        _unsloth_save_torchao(
            model = self,
            save_directory = repo_id,
            tokenizer = tokenizer,
            kind = kind,
            suffix = suffix,
            push_to_hub = True,
            token = token,
            is_main_process = True,
            private = private,
            commit_message = commit_message,
            commit_description = commit_description,
            create_pr = create_pr,
            revision = revision,
            use_temp_dir = use_temp_dir,
            max_shard_size = max_shard_size,
            safe_serialization = safe_serialization,
            tags = tags,
            temporary_location = temporary_location,
            maximum_memory_usage = maximum_memory_usage,
            datasets = datasets,
        )
        _collect_garbage()
        return

    arguments = dict(locals())
    arguments["model"] = self
    arguments["save_directory"] = repo_id
    arguments["push_to_hub"] = True
    del arguments["self"]
    del arguments["repo_id"]
    del arguments["_compressed"]
    del arguments["_torchao"]
    del arguments["calibration_dataset"]
    del arguments["num_calibration_samples"]
    del arguments["max_seq_length"]
    del arguments["install_missing_dependencies"]
    unsloth_save_model(**arguments)
    _collect_garbage()


MODEL_CARD = """---
base_model: {base_model}
tags:
- text-generation-inference
- transformers
- unsloth
- {model_type}
- {extra}
language:
- en
---

# Uploaded {method} model

- **Developed by:** {username}
- **Finetuned from model :** {base_model}

This {model_type} model was trained 2x faster with [Unsloth](https://github.com/unslothai/unsloth)

[<img src="https://raw.githubusercontent.com/unslothai/unsloth/main/images/unsloth%20made%20with%20love.png" width="200"/>](https://github.com/unslothai/unsloth)
"""


def _refuse_private_push_to_public_repo(
    repo_id,
    private,
    token = None,
    api = None,
):
    """create_repo(private=True) leaves an existing public repo public, so refuse before the first upload."""
    if not private:
        return
    from huggingface_hub.utils import RepositoryNotFoundError

    is_private = error = None
    try:
        if api is None:
            api = HfApi(token = token)
        is_private = getattr(api.repo_info(repo_id = repo_id, repo_type = "model"), "private", None)
    except Exception as exc:
        # A bare name was never resolved to its owner, so its 404 proves nothing.
        if isinstance(exc, RepositoryNotFoundError) and "/" in str(repo_id):
            return
        error = exc
    if is_private is None:
        raise RuntimeError(
            f"Unsloth: private=True was requested, but the Hugging Face Hub did not say whether {repo_id!r} is "
            "private. Stopping the upload so private weights are not published. Check your connection and token, "
            "then try again."
        ) from error
    if not is_private:
        raise RuntimeError(
            f"Unsloth: private=True was requested but the Hugging Face repo {repo_id!r} already exists and is "
            "public. Refusing to upload so private weights are not published. Make the repo private on the Hub, "
            "push to a new repo id, or pass private=False."
        )


def _refuse_private_save_push(model, original, args, kwargs):
    if isinstance(model, PeftModel):
        return  # PEFT ignores push_to_hub in save_pretrained
    import inspect

    try:
        arguments = inspect.signature(original).bind_partial(*args, **kwargs).arguments
    except (TypeError, ValueError):
        arguments = {}
    # An override may take only *args and **kwargs and forward them to transformers (CSM, Granite Speech).
    arguments = {"save_directory": args[0] if args else None, **kwargs, **arguments}
    if not arguments.get("push_to_hub") or arguments["save_directory"] is None:
        return
    from .models.speculative import _push_repo_id

    _refuse_private_push_to_public_repo(
        _push_repo_id(arguments["save_directory"], kwargs), True, token = kwargs.get("token")
    )


def _keep_hub_model_card(
    api,
    repo_id,
    revision = None,
):
    try:
        keep = api.file_exists(repo_id, "README.md", revision = revision)
        if keep:
            print(f"Unsloth: {repo_id} already has a model card, so it is kept.")
        return keep
    except Exception as exc:
        print(f"Unsloth: Could not check {repo_id} for a model card ({exc}), so none is uploaded.")
        return True


# In the order in which Transformers looks for them.
_HUB_WEIGHT_FILES = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
)
_PUSHED = contextvars.ContextVar("unsloth_pushed", default = None)


def _names_in(folder):
    return [path.name for path in Path(folder).glob("*")]


def _note_push(folder, commit):
    pushed = _PUSHED.get()
    if pushed is not None:
        pushed["written"] = _names_in(folder)
        pushed["revision"] = getattr(commit, "pr_revision", None)


def _say_what_stays_on_the_hub(
    repo_id,
    written,
    token = None,
    folder = "",
    revision = None,
):
    """Called after merged weights were uploaded. Files of the user on the Hub are never deleted."""
    try:
        repo_id, _ = _determine_username(os.fspath(repo_id), None, token)
        folder = f"{folder}/" if folder else ""
        new = next((name for name in _HUB_WEIGHT_FILES if name in written), None)
        # Only a file that Transformers looks for first, and that this push did not write, hides the new weights.
        first = _HUB_WEIGHT_FILES[: _HUB_WEIGHT_FILES.index(new)] if new else ()
        names = [folder + name for name in ("adapter_config.json", *first)]
        info = HfApi(token = token).get_paths_info(repo_id, names, revision = revision)
        found = {file.path for file in info}
        if names[0] in found:
            print(
                f"Unsloth: {repo_id} still holds a LoRA adapter ({names[0]}) from an earlier upload. Nothing was "
                "deleted, but loading this repo can apply that LoRA on top of the merged weights, or load the base "
                "model instead of them. Delete that file on the Hub, or push to a new repo."
            )
        loaded = next((name for name in names[1:] if name in found), None)
        if loaded:
            print(
                f"Unsloth: {repo_id} still holds {loaded} from an earlier upload. Nothing was deleted, but "
                f"Transformers loads that file instead of the new {folder}{new}, so this repo still gives the OLD "
                "weights. Delete that file on the Hub, or push to a new repo."
            )
    except Exception:
        pass  # Only a hint: the upload itself is done.


def _checks_the_hub_for_old_files(fn):
    import inspect

    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        pushed = {}
        reset = _PUSHED.set(pushed)
        try:
            result = fn(*args, **kwargs)
        finally:
            _PUSHED.reset(reset)
        given = signature.bind(*args, **kwargs).arguments
        repo_id = given.get("repo_id")
        if repo_id is None and given.get("push_to_hub"):
            repo_id = given["save_directory"]
        if (
            repo_id is not None
            and given.get("is_main_process", True)
            and not _is_adapter_save_method(given.get("save_method"))
        ):
            _say_what_stays_on_the_hub(
                repo_id,
                pushed.get("written", ()),
                given.get("token"),
                revision = pushed.get("revision") or given.get("revision"),
            )
        return result

    return wrapper


def _hub_model_card_with(api, repo_id, revision, tags, datasets):
    # None: nothing to add, or the card cannot be read.
    added = {"tags": tags, "datasets": datasets}
    added = {key: [new] if isinstance(new, str) else new for key, new in added.items() if new}
    if not added:
        return None
    from huggingface_hub import ModelCard

    try:
        # force_download: never fall back to an older cached card.
        card = ModelCard.load(
            api.hf_hub_download(repo_id, "README.md", revision = revision, force_download = True)
        )
        before = str(card)
        for key, new in added.items():
            old = card.data.get(key) or []
            card.data[key] = list(dict.fromkeys([*([old] if isinstance(old, str) else old), *new]))
        return str(card) if str(card) != before else None
    except Exception as exc:
        print(f"Unsloth: Could not add tags or datasets to the model card of {repo_id} ({exc}).")
        return None


def _determine_username(save_directory, old_username, token):
    username = ""
    save_directory = save_directory.lstrip("./")
    if "/" not in save_directory:
        from huggingface_hub import whoami
        try:
            username = whoami(token = token)["name"]
            if type(old_username) is str and username != old_username:
                username = old_username
            save_directory = f"{username}/{save_directory}"
        except:
            raise RuntimeError(f"Unsloth: {save_directory} is not a Huggingface directory.")
    else:
        username = save_directory.split("/")[0]
    return save_directory, username


def create_huggingface_repo(
    model,
    save_directory,
    token = None,
    private = False,
    datasets = None,
):
    if token is None:
        token = get_token()
    save_directory, username = _determine_username(save_directory, None, token)

    from huggingface_hub import create_repo

    try:
        create_repo(
            repo_id = save_directory,
            token = token,
            repo_type = "model",
            exist_ok = False,
            private = private,
        )

        from huggingface_hub import ModelCard

        content = MODEL_CARD.format(
            username = username,
            base_model = model.config._name_or_path,
            model_type = model.config.model_type,
            method = "finetuned",
            extra = "unsloth",
        )
        card = ModelCard(content)
        if datasets:
            card.data.datasets = datasets
        card.push_to_hub(save_directory, token = token)
    except:
        if datasets:
            # The repo already existed: a public one must not receive the (private) dataset names.
            _refuse_private_push_to_public_repo(save_directory, private, token = token)
            try:
                from huggingface_hub import metadata_update
                metadata_update(save_directory, {"datasets": datasets}, overwrite = True, token = token)
            except Exception as e:
                logger.warning_once(
                    f"Unsloth: Could not update datasets metadata for {save_directory}: {e}"
                )
    _refuse_private_push_to_public_repo(save_directory, private, token = token)
    hf_api = HfApi(token = token)
    return save_directory, hf_api


def upload_to_huggingface(
    model,
    save_directory,
    token,
    method,
    extra = "",
    file_location = None,
    old_username = None,
    private = None,
    create_config = True,
    datasets = None,
):
    save_directory, username = _determine_username(save_directory, old_username, token)

    from huggingface_hub import create_repo

    try:
        create_repo(
            repo_id = save_directory,
            token = token,
            repo_type = "model",
            exist_ok = False,
            private = private,
        )

        from huggingface_hub import ModelCard

        content = MODEL_CARD.format(
            username = username,
            base_model = model.config._name_or_path,
            model_type = model.config.model_type,
            method = method,
            extra = extra,
        )
        card = ModelCard(content)
        if datasets:
            card.data.datasets = datasets
        card.push_to_hub(save_directory, token = token)
    except:
        if datasets:
            # The repo already existed: a public one must not receive the (private) dataset names.
            _refuse_private_push_to_public_repo(save_directory, private, token = token)
            try:
                from huggingface_hub import metadata_update
                metadata_update(save_directory, {"datasets": datasets}, overwrite = True, token = token)
            except Exception as e:
                logger.warning_once(
                    f"Unsloth: Could not update datasets metadata for {save_directory}: {e}"
                )
    _refuse_private_push_to_public_repo(save_directory, private, token = token)

    if file_location is not None:
        hf_api = HfApi(token = token)

        uploaded_location = os.path.basename(file_location)

        import glob

        # Only the export file's own folder, never the whole CWD tree.
        tfevents_dir = os.path.dirname(file_location) or "."
        ftevent_files = sorted(
            path
            for path in glob.glob(os.path.join(glob.escape(tfevents_dir), "*out.tfevents*"))
            if os.path.isfile(path)
        )
        if len(ftevent_files) > 0:
            print(
                "Unsloth: Uploading tensorboard files... Please wait...",
                os.path.join(tfevents_dir, "*out.tfevents*"),
            )
            for ftevent_file in ftevent_files:
                hf_api.upload_file(
                    path_or_fileobj = ftevent_file,
                    path_in_repo = os.path.basename(ftevent_file),
                    repo_id = save_directory,
                    repo_type = "model",
                    commit_message = "(Trained with Unsloth)",
                )

        hf_api.upload_file(
            path_or_fileobj = file_location,
            path_in_repo = uploaded_location,
            repo_id = save_directory,
            repo_type = "model",
            commit_message = "(Trained with Unsloth)",
        )

        if create_config:
            import tempfile
            temp_config = tempfile.NamedTemporaryFile(
                mode = "w", encoding = "utf-8", suffix = ".json", delete = False
            )
            try:
                with temp_config as file:
                    json.dump({"model_type": model.config.model_type}, file, indent = 4)
                hf_api.upload_file(
                    path_or_fileobj = temp_config.name,
                    path_in_repo = "config.json",
                    repo_id = save_directory,
                    repo_type = "model",
                    commit_message = "(Trained with Unsloth)",
                )
            finally:
                try:
                    os.remove(temp_config.name)
                except OSError:
                    pass
    return username


def fix_tokenizer_bos_token(tokenizer):
    from .tokenizer_utils import (
        _chat_template_emits_bos,
        _dedupe_bos_chat_template,
        _tokenizer_auto_adds_bos,
    )

    fix_bos_token = False
    chat_template = getattr(tokenizer, "chat_template", None)

    # A processor cannot be called without an image, so ask its inner tokenizer.
    if _tokenizer_auto_adds_bos(getattr(tokenizer, "tokenizer", tokenizer)):
        if _chat_template_emits_bos(tokenizer):
            fix_bos_token = True
            logger.warning(
                "Unsloth: ##### The current model auto adds a BOS token.\n"
                "Unsloth: ##### Your chat template has a BOS token. We shall remove it temporarily."
            )
            _dedupe_bos_chat_template(tokenizer)

    return fix_bos_token, chat_template


_OLLAMA_SYSTEM_RE = re.compile(r'^SYSTEM """.*?"""[ \t]*\n?', flags = re.DOTALL | re.MULTILINE)


def _set_ollama_system_message(modelfile, system_message):
    system_line = _format_ollama_system_line(system_message) + "\n" if system_message != "" else ""
    modelfile, n_found = _OLLAMA_SYSTEM_RE.subn(lambda _: system_line, modelfile, count = 1)
    if n_found == 0 and system_line:
        modelfile = modelfile.rstrip("\n") + "\n" + system_line
    return modelfile


def create_ollama_modelfile(tokenizer, base_model_name, model_location):
    ollama_modelfile = getattr(tokenizer, "_ollama_modelfile", None)
    system_message = getattr(tokenizer, "_ollama_system_message", None)
    if not ollama_modelfile or ollama_modelfile in OLLAMA_TEMPLATES.values():
        ollama_template_name = MODEL_TO_OLLAMA_TEMPLATE_MAPPER.get(base_model_name)
        mapped = OLLAMA_TEMPLATES.get(ollama_template_name)
        if isinstance(getattr(tokenizer, "chat_template", None), str):
            from .chat_templates import _choose_ollama_modelfile, _saved_ollama_format

            saved = None
            if not ollama_modelfile and system_message is None:
                saved, system_message = _saved_ollama_format(tokenizer)
            mapped = saved or _choose_ollama_modelfile(tokenizer, mapped)
        ollama_modelfile = mapped or ollama_modelfile
    if not ollama_modelfile:
        print(
            f"Unsloth: No Ollama template mapping found for model '{base_model_name}'. Skipping Ollama Modelfile"
        )
        return None
    modelfile = ollama_modelfile

    FILE_LOCATION_REPLACER = "⚫@✅#🦥__FILE_LOCATION__⚡@🦥#⛵"
    EOS_TOKEN_REPLACER = "⚫@✅#🦥__EOS_TOKEN__⚡@🦥#⛵"
    LEFT_BRACKET_REPLACER = "⚫@✅#🦥"
    RIGHT_BRACKET_REPLACER = "⚡@🦥#⛵"

    # Convert all {'s and }'s but keep {__FILE_LOCATION__} intact, reverted below (#1087).
    modelfile = (
        modelfile.replace("{__FILE_LOCATION__}", FILE_LOCATION_REPLACER)
        .replace("{__EOS_TOKEN__}", EOS_TOKEN_REPLACER)
        .replace("{", LEFT_BRACKET_REPLACER)
        .replace("}", RIGHT_BRACKET_REPLACER)
    )

    modelfile = modelfile.replace(FILE_LOCATION_REPLACER, "{__FILE_LOCATION__}").replace(
        EOS_TOKEN_REPLACER, "{__EOS_TOKEN__}"
    )

    if "__EOS_TOKEN__" in modelfile:
        if not hasattr(tokenizer, "eos_token"):
            tokenizer = tokenizer.tokenizer
        modelfile = modelfile.format(
            __FILE_LOCATION__ = model_location,
            __EOS_TOKEN__ = tokenizer.eos_token,
        )
    else:
        modelfile = modelfile.format(
            __FILE_LOCATION__ = model_location,
        )

    modelfile = modelfile.replace("⚫@✅#🦥", "{").replace("⚡@🦥#⛵", "}")

    # Applied after formatting, so the message is written verbatim.
    if system_message is not None:
        modelfile = _set_ollama_system_message(modelfile, system_message)

    return modelfile.rstrip()


def _check_ollama_server():
    try:
        init_check = subprocess.run(
            ["curl", "http://localhost:11434"],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 3,
        )
    except FileNotFoundError:
        # No curl (minimal containers): skip the advisory check, `ollama` may still work.
        return
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            "Unsloth: Timed out reaching the Ollama server at http://localhost:11434. "
            "Check that `ollama serve` is running and responsive, then try again."
        ) from None
    if init_check.returncode == 0:
        print(init_check.stdout.strip())
    else:
        print("Ollama Server is not Running")


def _run_ollama_command(args: list, description: str):
    try:
        process = subprocess.Popen(
            args,
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
            bufsize = 1,
            encoding = "utf-8",
            errors = "replace",
        )
    except FileNotFoundError:
        raise RuntimeError(
            f"Unsloth: `ollama` is not installed or not on PATH, so `{description}` cannot run. "
            "Install Ollama and start `ollama serve`, then try again."
        ) from None

    with process:
        for line in iter(process.stdout.readline, ""):
            print(line, end = "")
            sys.stdout.flush()
        return_code = process.wait()

    if return_code != 0:
        raise RuntimeError(
            f"Unsloth: `{description}` failed with exit code {return_code}; "
            "see its output above for the reason."
        )


def create_ollama_model(username: str, model_name: str, tag: str, modelfile_path: str):
    _check_ollama_server()
    _run_ollama_command(
        [
            "ollama",
            "create",
            f"{username}/{model_name}:{tag}",
            "-f",
            f"{modelfile_path}",
        ],
        f"ollama create {username}/{model_name}:{tag}",
    )
    print("\nMODEL CREATED SUCCESSFULLY")


def push_to_ollama_hub(username: str, model_name: str, tag: str):
    _check_ollama_server()
    _run_ollama_command(
        ["ollama", "push", f"{username}/{model_name}:{tag}"],
        f"ollama push {username}/{model_name}:{tag}",
    )
    print("\nMODEL PUBLISHED SUCCESSFULLY")


def push_to_ollama(
    tokenizer, base_model_name, gguf_location, username: str, model_name: str, tag: str
):
    model_file = create_ollama_modelfile(
        tokenizer = tokenizer,
        base_model_name = base_model_name,
        model_location = gguf_location,
    )
    if model_file is None:
        raise RuntimeError(
            f"Unsloth: No Ollama template mapping found for model '{base_model_name}', "
            f"so there is no Modelfile to push."
        )

    with open(f"Modelfile_{model_name}", "w", encoding = "utf-8") as f:
        f.write(model_file)
        f.close()

    create_ollama_model(
        username = username,
        model_name = model_name,
        tag = tag,
        modelfile_path = f"Modelfile_{model_name}",
    )

    push_to_ollama_hub(username = username, model_name = model_name, tag = tag)

    print("Successfully pushed to ollama")


@contextmanager
def _hub_cache_prewarm_disabled(disable):
    """The pre-warm only helps the next export, so this export wins when the disk cannot hold both."""
    if not disable:
        yield
        return
    key = "UNSLOTH_PREWARM_HUB_CACHE"
    previous = os.environ.get(key, None)
    os.environ[key] = "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


# Matches the zoo's merge guard, which compares against int(free * 0.95).
_MERGE_FREE_SPACE_RESERVE = 0.95

_TEMPORARY_MERGE = contextvars.ContextVar("_TEMPORARY_MERGE", default = None)


@contextmanager
def merge_folder_is_temporary(directory):
    """An FP8/FP4 export inside may delete the 16-bit files of `directory`: never name a folder of the user."""
    token = _TEMPORARY_MERGE.set(os.path.realpath(directory))
    try:
        yield
    finally:
        _TEMPORARY_MERGE.reset(token)


def _prewarm_leaves_room_for_sibling(
    model,
    directory,
    weight_bits,
    ignore_patterns = (),
):
    try:
        cache = _hub_cache_directory()
        merge = model_16bit_bytes(model)
        if cache is None or merge <= 0 or not _shares_filesystem(cache, directory):
            return True
        sibling = _quantized_sibling_bytes(model, merge, weight_bits, ignore_patterns)
        free = free_bytes(cache)
        return (
            free is None or free >= merge + math.ceil(merge / _MERGE_FREE_SPACE_RESERVE) + sibling
        )
    except Exception:
        return True


# torchao weight-only fp8 / int8: one byte per quantized weight.
_TORCHAO_SIBLING_WEIGHT_BITS = 8


def _compressed_scheme_weight_bits(scheme):
    """Bits per weight of a compressed-tensors sibling checkpoint: four for every scheme that quantizes weights to 4 bits (`W4*` and any `*FP4` microscaling variant), eight for the rest. Rounded the way unsloth_zoo rounds its GGUF table, since over-estimating costs headroom while under-estimating costs the whole export."""
    scheme = str(scheme).upper()
    return 4 if scheme.startswith("W4") or "FP4" in scheme else 8


def _compressed_ignore_patterns(model, needs_calibration = False):
    """Read from `_compressed_quantize.py` so the sizing cannot drift from the recipe's `ignore` list."""
    try:
        from unsloth._compressed_quantize import compressed_ignore_patterns
        from unsloth._compressed_quantize import layers_text_skips, linears_beside_the_text_model

        config = getattr(model, "config", None)
        patterns = list(compressed_ignore_patterns(config))
        patterns += linears_beside_the_text_model(model)
        if needs_calibration:
            patterns += layers_text_skips(config)
        if getattr(config, "model_type", None) == "gpt_oss":
            # Its expert stacks are no linear layers: the export leaves them in 16 bits.
            patterns.append(r"re:.*\.mlp\.experts(\..*)?$")
            return patterns
    except Exception:
        return []
    try:
        from unsloth._compressed_quantize import _shards
        places = {".".join(name.split(".")[-2:]) for name in _shards().experts_that_stay(model)}
        return patterns + [rf"re:.*\.{re.escape(place)}(\..*)?$" for place in sorted(places)]
    except Exception:
        return patterns


def _matches_ignore_pattern(name, module, patterns):
    """Mirror compressed-tensors' `is_match` for one module against `ignore`. `_match_name` treats a `re:` prefix as `re.match(pattern, name)`, anchored at the start of the fully qualified module name and not required to reach its end, and everything else as `target == name`. `_match_class` additionally matches a plain entry against the module's parent class names, which is why the MRO is walked. An unparseable pattern matches nothing rather than raising."""
    for pattern in patterns:
        try:
            if isinstance(pattern, str) and pattern.startswith("re:"):
                if re.match(pattern.removeprefix("re:"), name) is not None:
                    return True
            elif pattern == name:
                return True
            elif any(cls.__name__ == pattern for cls in type(module).__mro__):
                return True
        except Exception:
            continue
    return False


def _named_parameters(module):
    """`logical_numel` needs the name: MXFP4 packing shows only in the `_blocks` / `_scales` suffix."""
    try:
        return list(module.named_parameters())
    except Exception:
        return [("", parameter) for parameter in module.parameters()]


def _unquantized_parameter_bytes(model, ignore_patterns = ()):
    """Embeddings, untied `lm_head`, ignored modules (a vision tower) stay 16-bit; numel() miscounts packed weights."""
    total = 0
    seen = set()
    for getter in ("get_input_embeddings", "get_output_embeddings"):
        try:
            weight = getattr(getattr(model, getter)(), "weight", None)
            if weight is None or id(weight) in seen:
                continue
            seen.add(id(weight))
            total += logical_numel(weight) * 2
        except Exception:
            continue
    if not ignore_patterns:
        return total
    try:
        named_modules = list(model.named_modules())
    except Exception:
        return total
    for name, module in named_modules:
        try:
            if not _matches_ignore_pattern(name, module, ignore_patterns):
                continue
            for parameter_name, parameter in _named_parameters(module):
                # PEFT's modules_to_save keeps the original beside the trained copy, which alone is written.
                if id(parameter) in seen or "original_module." in f"{name}.{parameter_name}":
                    continue
                seen.add(id(parameter))
                total += logical_numel(parameter, parameter_name) * 2
        except Exception:
            continue
    return total


def _quantized_sibling_bytes(
    model,
    merge_bytes,
    weight_bits,
    ignore_patterns = (),
):
    """`merge_bytes` is the 16-bit checkpoint size; only the quantized weights shrink, the rest stays 16-bit."""
    unquantized = min(_unquantized_parameter_bytes(model, ignore_patterns), merge_bytes)
    return int((merge_bytes - unquantized) * weight_bits / 16) + unquantized


def _full_model_checkpoint_bytes(model, state_dict = None):
    """Real storage bytes, since `save_pretrained` writes this checkpoint uncast; zero when unmeasurable."""
    try:
        # An empty dict still reaches save_pretrained and writes no tensors, so test `is not None`.
        if state_dict is not None:
            total = 0
            for tensor in state_dict.values():
                tensor = getattr(tensor, "data", tensor)
                total += tensor.numel() * tensor.element_size()
            return int(total)
        total = 0
        for parameter in model.parameters():
            total += parameter.numel() * parameter.element_size()
        return int(total)
    except Exception:
        return 0


def _cast_16bit_state_dict_bytes(state_dict):
    """unsloth_generic_save casts floating entries to 16 bits and leaves integer and bool entries alone."""
    total = 0
    for tensor in state_dict.values():
        tensor = getattr(tensor, "data", tensor)
        try:
            floating = bool(tensor.is_floating_point())
        except Exception:
            floating = False
        total += tensor.numel() * (2 if floating else tensor.element_size())
    return int(total)


def _same_filesystem(left, right):
    """Paths need not exist: the nearest existing ancestor answers. Raises when a filesystem is unknown."""
    left_id = _filesystem_id(left)
    right_id = _filesystem_id(right)
    if left_id is None or right_id is None:
        raise OSError(f"Unsloth: cannot identify the filesystem holding `{left}` or `{right}`.")
    return left_id == right_id


def _in_ram(path):
    """Whether `path` is on a RAM filesystem, as /tmp is on some distros. Linux only; False when unknown."""
    try:
        with open("/proc/self/mounts", encoding = "utf-8", errors = "surrogateescape") as f:
            mounts = [line.split()[1:3] for line in f]
        path = os.path.join(os.path.realpath(path), "")
        kinds = {}
        for point, kind in mounts:
            kinds[os.path.join(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), point), "")] = (
                kind
            )
        return kinds[max(filter(path.startswith, kinds), key = len)] in ("tmpfs", "ramfs")
    except Exception:
        return False


def _temporary_merge_parent(beside = None):
    """Temporary 16-bit merge goes beside the export, else in temp, or cwd if temp is RAM. Kaggle: always temp."""
    import tempfile

    temp = tempfile.gettempdir()
    if IS_KAGGLE_ENVIRONMENT:
        return temp
    if beside is not None:
        return os.path.dirname(os.path.abspath(beside))
    if not _in_ram(temp):
        return temp
    here = os.getcwd()
    return here if not _in_ram(here) and os.access(here, os.W_OK) else temp


_KEPT_UPLOAD = "unsloth_kept_upload_"


def _drop_kept_upload(repo_id):
    import glob
    parent = glob.escape(_temporary_merge_parent())
    for kept in glob.glob(os.path.join(parent, f"{_KEPT_UPLOAD}*")):
        with suppress(OSError, ValueError):
            # The note names its own folder, so a copy made by the user stays.
            note = Path(kept, ".repo_id").read_text(encoding = "utf-8")
            if note == f"{repo_id}\n{os.path.basename(kept)}":
                folder = os.path.join(kept, gguf_folder_name(repo_id))
                if os.path.isdir(folder):  # before the note: Windows may refuse an open file
                    shutil.rmtree(folder)
                shutil.rmtree(kept)
                print(f"Unsloth: Removed the files kept from the last failed upload to {repo_id}.")


def _keep_failed_upload(
    repo_id,
    files,
    temporary,
    private = None,
    refused = False,
    **where,
):
    kept, inside = None, os.path.join(os.path.realpath(temporary), "")
    parent = os.path.dirname(os.path.abspath(temporary))
    if _in_ram(parent):
        return (
            f"Unsloth: The finished files were not kept, because {parent} is in RAM. To keep them next time, "
            "set the environment variable TMPDIR to a folder on a disk."
        )
    try:
        kept = tempfile.mkdtemp(prefix = _KEPT_UPLOAD, dir = parent)
        note = f"{repo_id}\n{os.path.basename(kept)}"
        Path(kept, ".repo_id").write_text(note, encoding = "utf-8")
        folder = os.path.join(kept, gguf_folder_name(repo_id))
        os.mkdir(folder)
        for name, source in files.items():
            target = os.path.join(folder, name)
            if isinstance(source, bytes):
                Path(target).write_bytes(source)
                continue
            source = os.path.realpath(source)
            if source.startswith(inside):
                with suppress(OSError):  # Windows cannot move an open file, but can copy it
                    os.replace(source, target)
            if not os.path.exists(target):
                (shutil.copytree if os.path.isdir(source) else shutil.copyfile)(source, target)
    except OSError as error:
        if kept is not None:
            shutil.rmtree(kept, ignore_errors = True)
        return f"Unsloth: The finished files could not be kept ({error})."
    said = f"Unsloth: The export is finished and only the upload is missing. Its files are kept in {folder}\n"
    if not refused:
        options = "".join(f", {name} = {value!r}" for name, value in where.items() if value)
        said += (
            "To upload them without exporting again"
            f"{' (check first that the repo is still private)' if private else ''}:\n"
            "    from huggingface_hub import HfApi\n"
            f"    HfApi(token = ...).upload_folder(repo_id = {repo_id!r}, folder_path = {folder!r}{options})\n"
        )
    return (
        said
        + f"The next export to {repo_id} replaces this folder, so move it if you want to keep it."
    )


def _upload_folder_or_keep(
    api,
    temporary,
    private,
    folder_path,
    repo_id,
    revision = None,
    create_pr = False,
    **kwargs,
):
    where, refused = dict(revision = revision, create_pr = create_pr), bool(private)
    try:
        # Again right before the upload: the repo may have been made public during the export.
        _refuse_private_push_to_public_repo(repo_id, private, api = api)
        refused = False
        return api.upload_folder(folder_path = folder_path, repo_id = repo_id, **where, **kwargs)
    except Exception:
        files = {name: os.path.join(folder_path, name) for name in os.listdir(folder_path)}
        print(_keep_failed_upload(repo_id, files, temporary, private, refused, **where))
        raise


def _destination_holds_torchao_staging(destination, need_bytes, staging_bytes):
    """Torchao staging coexists with the quantized sibling; kept out of need_bytes so fitting exports aren't moved."""
    try:
        if staging_bytes <= 0:
            return True
        if not _same_filesystem(_temporary_merge_parent(destination), destination):
            return True
        free = free_bytes(destination)
        if free is None:
            return True
        return free >= need_bytes + staging_bytes
    except Exception:
        return True


def _warn_if_sibling_filesystem_is_short(save_directory, suffix, sibling_bytes):
    """The quantized sibling goes in the parent, maybe another disk if `save_directory` itself is a symlink or mount."""
    try:
        if sibling_bytes <= 0 or not suffix:
            return
        sibling = f"{save_directory}-{suffix}"
        holder = os.path.dirname(os.path.abspath(sibling)) or "."
        if _same_filesystem(holder, save_directory):
            return
        free = free_bytes(holder)
        if free is None or free >= sibling_bytes:
            return
        print(
            f"Unsloth: `{holder}` has {free / 1024**3:.1f}GB free and the quantized "
            f"`{os.path.basename(sibling)}` needs about {sibling_bytes / 1024**3:.1f}GB there.\n"
            f"`{save_directory}` resolves to a different filesystem, and the sibling is "
            f"written next to the name rather than next to the target, so the room at "
            f"`{save_directory}` does not help.\n"
            f"Save to a path on the roomy filesystem itself rather than through a link."
        )
    except Exception:
        return


def _warn_if_torchao_staging_filesystem_is_short(destination, staging_bytes):
    """Covers a staging directory on another filesystem, which _destination_holds_torchao_staging does not measure."""
    try:
        if staging_bytes <= 0:
            return
        staging_directory = _temporary_merge_parent(destination)
        if _same_filesystem(staging_directory, destination):
            return
        free = free_bytes(staging_directory)
        # merge_and_overwrite_lora refuses the merge unless free * 0.95 covers it.
        needed = math.ceil(staging_bytes / _MERGE_FREE_SPACE_RESERVE)
        if free is None or free >= needed:
            return
        print(
            f"Unsloth: `{staging_directory}` has {free / 1024**3:.1f}GB free and the "
            f"16-bit staging merge needs about {needed / 1024**3:.1f}GB there.\n"
            f"The torchao export merges into a temporary directory before it quantizes, "
            f"and that directory is on a different filesystem from `{destination}`, so "
            f"the room at the destination does not help.\n"
            f"Point TMPDIR at a filesystem with the space if the export runs out."
        )
    except Exception:
        return


def _warn_if_a_cancelled_redirect_leaves_no_room(save_directory, sibling_bytes):
    """Cancelling the torchao redirect returns the sibling to a disk that may be too small, and no later guard checks."""
    try:
        if sibling_bytes <= 0:
            return
        free = free_bytes(save_directory)
        if free is None or free >= sibling_bytes:
            return
        print(
            f"Unsloth: `{save_directory}` has {free / 1024**3:.1f}GB free and the quantized "
            f"checkpoint needs about {sibling_bytes / 1024**3:.1f}GB there.\n"
            f"The export was left here rather than moved to a larger filesystem, because "
            f"that filesystem cannot hold the temporary 16-bit merge as well.\n"
            f"Free space here, or point TMPDIR at a filesystem with room for the merge, "
            f"before the quantization runs: it is written at the end of the export."
        )
    except Exception:
        return


def _merge_writer_disposition(model, save_method):
    """Returns `(forwards, verbatim)`: whether the writer uses a supplied `state_dict`, and whether it writes uncast."""
    method = str(save_method).lower().strip().replace("-", "_").replace(" ", "_")
    try:
        compressed = _normalize_compressed_method(method)
        torchao = _normalize_torchao_method(method)
    except Exception:
        return False, False
    if compressed is not None or torchao is not None:
        return True, False
    if method != "merged_16bit":
        return False, False
    # A PeftModel in the generic fallback writes adapters, not a full checkpoint.
    if isinstance(model, (PeftModel, PeftModelForCausalLM)):
        return False, False
    try:
        # Must stay the same predicate unsloth_save_model dispatches on.
        takes_generic_fallback = not hasattr(model, "model") or not hasattr(
            getattr(model, "model", None), "layers"
        )
    except Exception:
        return False, False
    return (True, True) if takes_generic_fallback else (False, False)


def _requests_float32(dtype):
    if isinstance(dtype, str):
        return dtype.strip().lower().removeprefix("torch.") in ("float32", "fp32", "f32")
    return dtype is torch.float32


def _base_config_dicts(model):
    """config.json of each base the model names, PEFT bases first, read from the cache before the Hub."""
    config = getattr(model, "config", None)
    loaded = getattr(config, "_name_or_path", None)
    names = [
        getattr(peft_config, "base_model_name_or_path", None)
        for peft_config in (getattr(model, "peft_config", None) or {}).values()
    ]
    names.append(loaded)
    subfolder = getattr(model, "_unsloth_hub_subfolder", None)
    for name in dict.fromkeys(n for n in names if isinstance(n, str) and n):
        # The loaded config's _commit_hash pins the snapshot it came from; another repo has no pin.
        revision = getattr(config, "_commit_hash", None) if name == loaded else None
        filename = f"{subfolder}/config.json" if subfolder and name == loaded else "config.json"
        try:
            if os.path.isdir(name):
                path = os.path.join(name, filename)
            else:
                from huggingface_hub import hf_hub_download
                try:
                    path = hf_hub_download(name, filename, revision = revision, local_files_only = True)
                except Exception:
                    path = hf_hub_download(name, filename, revision = revision)
            with open(path, encoding = "utf-8") as f:
                yield json.load(f)
        except Exception:
            continue


def _restore_lfm3_audio_release_config(model, save_directory):
    """Restore the base's release config layout (lfm / encoder), the only one llama.cpp reads."""
    path = os.path.join(save_directory, "config.json")
    try:
        with open(path, encoding = "utf-8") as f:
            saved = json.load(f)
    except (OSError, ValueError):
        return False
    if saved.get("model_type") != "lfm3_audio" or "lfm" in saved:
        return False
    vocab = (saved.get("text_config") or {}).get("vocab_size")
    for release in _base_config_dicts(model):
        if release.get("model_type") != "lfm3_audio" or not isinstance(release.get("lfm"), dict):
            continue
        if vocab is not None and release["lfm"].get("vocab_size") != vocab:
            continue  # resized embeddings: the release config no longer describes these weights
        # Keep the saved dtype, auto_map and text settings: they describe the written weights, not the release's.
        text = {k: v for k, v in (saved.get("text_config") or {}).items() if k != "_name_or_path"}
        release = {
            **release,
            "lfm": {**release["lfm"], **text},
            **{k: saved[k] for k in ("dtype", "torch_dtype", "auto_map") if k in saved},
        }
        with open(path, "w", encoding = "utf-8") as f:
            json.dump(release, f, indent = 2)
        return True
    print(
        "Unsloth: LFM3-Audio config.json is not in its release layout and the base's could not be read; "
        "llama.cpp's converter will not recognize it."
    )
    return False


def _release_layout_for_merged_save(model, save_directory, save_method):
    # A merged folder has no PEFT base to read the release config from later.
    if "16bit" not in str(save_method) or not os.path.isdir(str(save_directory)):
        return False
    try:
        from unsloth_zoo.saving_utils import add_transformers_4_config_keys
        add_transformers_4_config_keys(os.path.join(str(save_directory), "config.json"))
    except ImportError:
        pass
    return _restore_lfm3_audio_release_config(model, save_directory)


def _push_lfm3_audio_release_config(
    model,
    save_directory,
    token = None,
):
    # The PEFT merged push uploads straight from the merge, so the release config follows it.
    if getattr(getattr(model, "config", None), "model_type", None) != "lfm3_audio":
        return False
    # Only now: for other models this whoami could raise after a finished upload.
    repo_id = _determine_username(save_directory, None, token)[0]
    import tempfile

    from huggingface_hub import HfApi, hf_hub_download

    with tempfile.TemporaryDirectory(prefix = "unsloth-lfm3-config-") as directory:
        hf_hub_download(
            repo_id, "config.json", token = token, local_dir = directory, force_download = True
        )
        if not _restore_lfm3_audio_release_config(model, directory):
            return False
        HfApi(token = token).upload_file(
            path_or_fileobj = os.path.join(directory, "config.json"),
            path_in_repo = "config.json",
            repo_id = repo_id,
            commit_message = "Unsloth: LFM3-Audio config in its release layout",
        )
    return True


def _stamp_saved_config_dtype(save_directory, dtype):
    # Make the config name the cast dtype, so dtype = "auto" loads the cast tensors in it.
    path = os.path.join(save_directory, "config.json")
    if not os.path.exists(path):
        return
    with open(path, "r", encoding = "utf-8") as f:
        data = json.load(f)
    dtype = str(dtype).removeprefix("torch.")
    wrong = ("bfloat16", "float16") if dtype == "float32" else ("float32",)
    changed = False

    def _walk(obj):
        nonlocal changed
        if isinstance(obj, dict):
            for key in ("torch_dtype", "dtype"):
                if obj.get(key) in wrong:
                    obj[key] = dtype
                    changed = True
            for key, value in obj.items():
                if key not in ("quantization_config", "compression_config"):
                    _walk(value)
        elif isinstance(obj, list):
            for value in obj:
                _walk(value)

    _walk(data)
    if not changed:
        return
    with open(path, "w", encoding = "utf-8") as f:
        json.dump(data, f, indent = 2, sort_keys = True)
        f.write("\n")


def _dtype_to_load_a_save_in(model, state_dict, dtype):
    if dtype == torch.float16 and (
        getattr(model, "_unsloth_forced_float32", False)
        or getattr(model, "_unsloth_user_float32", False)
    ):
        return None  # it may overflow in float16
    # Transformers keeps these in float32 itself; 4.57 reads only the outer model's lists.
    names = set(getattr(model, "_keep_in_fp32_modules_strict", None) or ())
    if dtype == torch.float16:
        names.update(getattr(model, "_keep_in_fp32_modules", None) or ())
    kept = re.compile("|".join(rf"(^|\.){re.escape(n)}($|\.)" for n in sorted(names)) or "$^")
    planned = _planned_save_dtypes(model, state_dict, dtype)
    if all(written == dtype or kept.search(key) for key, written in planned.items()):
        return dtype
    return None


def _preflight_merge_disk(
    model,
    save_directory,
    save_method,
    push_to_hub = False,
    state_dict = None,
    forwards_state_dict = False,
    writes_model_verbatim = False,
    writer_runs_merge_guard = False,
    widen_to_float32 = False,
):
    """Kaggle only, never raises: an oversized merge goes to /tmp, except on Hub push (the path is a repo id)."""
    if push_to_hub:
        return save_directory
    # unsloth_save_model normalizes spaces too, so "merged 16bit" must be measured as "merged_16bit".
    method = str(save_method).lower().strip().replace("-", "_").replace(" ", "_")
    try:
        # Every compressed export keeps the 16-bit merge and writes a quantized sibling beside it.
        compressed = _normalize_compressed_method(method)
    except Exception:
        # An unsupported near-miss name raises later, where the message is.
        return save_directory
    torchao = _normalize_torchao_method(method)
    # "lora" on a model with no adapter writes the whole model through save_pretrained.
    is_peft = isinstance(model, (PeftModel, PeftModelForCausalLM))
    full_model_lora = method == "lora" and not is_peft
    # A PeftModel goes to merge_and_overwrite_lora, which takes no state dict.
    supplied_dict = state_dict if (forwards_state_dict and not is_peft) else None
    # Same reason the dict is only followed for a non-PEFT model: a PeftModel never reaches the fallback that would copy one verbatim.
    verbatim = bool(writes_model_verbatim) and not is_peft
    if compressed is None and torchao is None and method != "merged_16bit" and not full_model_lora:
        return save_directory
    try:
        # A merge writes no GGUF, so the GGUF estimate would overcount.
        if full_model_lora or verbatim:
            need = _full_model_checkpoint_bytes(model, state_dict)
        elif supplied_dict is not None:
            need = _cast_16bit_state_dict_bytes(supplied_dict)
        else:
            need = model_16bit_bytes(model)
        if widen_to_float32 and method == "merged_16bit":
            need *= 2
        if need <= 0:
            return save_directory
        # Bytes the torchao staging merge needs in its temporary directory; zero for every other export.
        staging = 0
        sibling_suffix = ""
        sibling_bytes = 0
        # Only merge_and_overwrite_lora reserves 5% free space; reserving on the whole estimate would overcount.
        guard_runs_here = is_peft and (compressed is not None or bool(writer_runs_merge_guard))
        merge_here = need if guard_runs_here else 0
        if torchao is not None:
            # _unsloth_save_torchao merges in a temporary staging directory, so only the quantized sibling lands here.
            staging = need
            merge_here = 0
            # No ignore list: _unsloth_save_torchao quantizes with a bare config that excludes nothing.
            need = _quantized_sibling_bytes(model, need, _TORCHAO_SIBLING_WEIGHT_BITS)
            sibling_suffix = torchao[1]
            sibling_bytes = need
        elif compressed is not None:
            sibling_bytes = _quantized_sibling_bytes(
                model,
                need,
                _compressed_scheme_weight_bits(compressed[0]),
                _compressed_ignore_patterns(model, compressed[1]),
            )
            sibling_suffix = compressed[2]
            need += sibling_bytes
        # max, not a sum: `need` already includes the merge, which must also clear its own reserve.
        need = max(need, math.ceil(merge_here / _MERGE_FREE_SPACE_RESERVE))
        new_directory, message = kaggle_tmp_redirect(
            save_directory,
            need_bytes = need,
            what = "model checkpoint" if (full_model_lora or verbatim) else "16-bit merge",
        )
    except Exception:
        return save_directory
    if message is not None:
        if not _destination_holds_torchao_staging(new_directory, need, staging):
            _warn_if_a_cancelled_redirect_leaves_no_room(save_directory, need)
            _warn_if_torchao_staging_filesystem_is_short(save_directory, staging)
            _warn_if_sibling_filesystem_is_short(save_directory, sibling_suffix, sibling_bytes)
            return save_directory
        print(message)
        _warn_if_torchao_staging_filesystem_is_short(new_directory, staging)
        _warn_if_sibling_filesystem_is_short(new_directory, sibling_suffix, sibling_bytes)
        return new_directory
    _warn_if_torchao_staging_filesystem_is_short(save_directory, staging)
    _warn_if_sibling_filesystem_is_short(save_directory, sibling_suffix, sibling_bytes)
    return save_directory


def _normalize_quantization_methods(quantization_method):
    """GGUF types an export will write, for size estimates; does not validate names."""
    if quantization_method is None:
        return []
    if isinstance(quantization_method, str):
        methods = [quantization_method]
    elif isinstance(quantization_method, (list, tuple)):
        methods = list(quantization_method)
    else:
        return []
    out = []
    for method in methods:
        if method is None:
            method = "q8_0"
        method = str(method).lower()
        if method == "not_quantized":
            method = "f16"
        elif method == "fast_quantized":
            method = "q8_0"
        elif method == "quantized":
            method = "q4_k_m"
        out.append(method)
    return out


def _imatrix_is_enabled(imatrix_file):
    """None and False both disable the imatrix, and this must agree with `_resolve_imatrix_file`."""
    return imatrix_file is not None and imatrix_file is not False


def _check_gguf_quantization_methods(quantization_method, imatrix_file):
    """Runs before the 16-bit merge so a bad method fails fast."""
    has_imatrix = _imatrix_is_enabled(imatrix_file)
    for quant_method in _normalize_quantization_methods(quantization_method):
        _check_quant_method(quant_method, has_imatrix)


def _has_meta_parameters(model):
    try:
        return any(
            getattr(getattr(tensor, "device", None), "type", None) == "meta"
            for _name, tensor in model.named_parameters()
        )
    except Exception:
        return False


def _offloaded_hub_snapshot(model, repo_id):
    # Without the load's commit the lookup would fall back to whatever `main` caches.
    revision = getattr(getattr(model, "config", None), "_commit_hash", None)
    if not revision or not _has_meta_parameters(model):
        return None
    try:
        from huggingface_hub import hf_hub_download

        config = hf_hub_download(
            str(repo_id),
            "config.json",
            subfolder = getattr(model, "_unsloth_hub_subfolder", None),
            revision = revision,
            cache_dir = getattr(model, "_unsloth_hub_cache_dir", None),
            local_files_only = True,
        )
        snapshot = os.path.dirname(config)
        variant = getattr(model, "_unsloth_hub_variant", None)
        for single in ("model.safetensors", "pytorch_model.bin"):
            index = os.path.join(
                snapshot, _weights_name_with_variant(single + ".index.json", variant)
            )
            weights = {_weights_name_with_variant(single, variant)}
            if os.path.isfile(index):
                with open(index, "r", encoding = "utf-8") as file:
                    weights = set(json.load(file).get("weight_map", {}).values())
                if not weights or not all(
                    os.path.isfile(os.path.join(snapshot, shard)) for shard in weights
                ):
                    return None
            elif not os.path.isfile(os.path.join(snapshot, next(iter(weights)))):
                continue
            return snapshot if _converter_weight_files(snapshot) == weights else None
        return None
    except Exception:
        return None


def _weights_name_with_variant(name, variant):
    if not variant:
        return name
    stem, extension = name.rsplit(".", 1)
    return f"{stem}.{variant}.{extension}"


def _converter_weight_files(folder):
    names = os.listdir(folder)
    safetensors = {n for n in names if n.startswith("model") and n.endswith(".safetensors")}
    return safetensors or {n for n in names if n.startswith("pytorch_model") and n.endswith(".bin")}


def _gguf_reused_checkpoint_dir(
    model,
    state_dict = None,
    compare = True,
):
    """Folder to convert instead of saving, or None when the model's weights may differ from the loaded ones."""
    if isinstance(model, (PeftModel, PeftModelForCausalLM)):
        return None
    if state_dict is not None or getattr(model, "_unsloth_full_finetuning", False):
        return None
    if getattr(model, "_unsloth_peft_unloaded", False):
        return None
    # REAP pruned in memory: the loaded folder still holds every expert.
    if getattr(model, "_unsloth_reap_report", None) and not getattr(
        model, "_unsloth_reap_saved", None
    ):
        return None
    # The loaded folder holds the stock MTP head; a trained one needs a fresh checkpoint.
    if _attached_mtp_head(model) is not None:
        return None
    from unsloth.models.gguf_packed import is_gguf_dense_load, is_gguf_packed_model

    if is_gguf_packed_model(model) or is_gguf_dense_load(model):
        return None
    # A ModelScope load keeps its snapshot here, since `_name_or_path` holds the repo id (#3726).
    name_or_path = getattr(model, "_unsloth_modelscope_snapshot", None) or getattr(
        getattr(model, "config", None), "_name_or_path", None
    )
    try:
        if not name_or_path:
            return None
        if os.path.isdir(str(name_or_path)):
            folder = os.path.join(
                str(name_or_path), getattr(model, "_unsloth_hub_subfolder", None) or ""
            )
            folder = folder.rstrip(os.sep) if os.path.isdir(folder) else None
        else:
            folder = _offloaded_hub_snapshot(model, name_or_path)
        if folder is None or _vocab_resized_since_load(model, folder):
            return None
        from unsloth.models.loader_utils import checkpoint_folder_quant_method
        from unsloth.models.quantized_base_export import quantized_base_format

        # llama.cpp's converter reads FP8 but not the other quantized formats: write them as 16-bit first.
        if quantized_base_format(model) in (
            "nvfp4-pack-quantized",
            "mxfp8-quantized",
            "mixed-precision",
        ) or checkpoint_folder_quant_method(folder) in ("bitsandbytes", "torchao"):
            return None
        from unsloth._loaded_weights import trained_since_load

        return None if compare and trained_since_load(model, folder) else folder
    except Exception:
        return None


def _vocab_resized_since_load(model, folder):
    try:
        with open(os.path.join(folder, "config.json"), "r", encoding = "utf-8") as file:
            on_disk = json.load(file)
        vocab = on_disk.get("vocab_size") or (on_disk.get("text_config") or {}).get("vocab_size")
        rows = model.get_input_embeddings().weight.shape[0]
    except Exception:
        return False
    return isinstance(vocab, int) and int(rows) != vocab


def _gguf_reuses_loaded_checkpoint(model, state_dict = None):
    return _gguf_reused_checkpoint_dir(model, state_dict) is not None


def _gguf_writes_16bit_checkpoint(model, state_dict = None):
    """Module level: the caller snapshots locals() into kwargs."""
    return not _gguf_reuses_loaded_checkpoint(model, state_dict)


def _fallback_checkpoint_extra_bytes(model, state_dict = None):
    """The fallback save_pretrained does not cast, so a float32 model exceeds the 2 bytes per parameter estimate."""
    if isinstance(model, (PeftModel, PeftModelForCausalLM)):
        return 0
    if not _gguf_writes_16bit_checkpoint(model, state_dict):
        return 0
    try:
        actual = _full_model_checkpoint_bytes(model, state_dict)
        return max(0, actual - model_16bit_bytes(model))
    except Exception:
        return 0


_GGUF_LINKED_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".npz")
# Larger than any tokenizer file: other big artifacts (tf_model.h5, an old .gguf) are linked, not copied.
_GGUF_LINK_MIN_BYTES = 256 * 1024**2
# Always copied: save_pretrained rewrites them, and a slow tokenizer's copyfile raises SameFileError on hard links.
_GGUF_COPIED_PREFIXES = ("tokenizer", "vocab", "spiece", "sentencepiece", "merges")


def _gguf_stage_links(name, size):
    if name.lower().startswith(_GGUF_COPIED_PREFIXES):
        return False
    return name.endswith(_GGUF_LINKED_WEIGHT_SUFFIXES) or size >= _GGUF_LINK_MIN_BYTES


def _staged_checkpoint_copy_bytes(
    model,
    save_directory,
    state_dict = None,
):
    """Bytes that staging must copy because neither a hard link nor a symlink works; zero when unmeasurable."""
    import tempfile
    try:
        source = _gguf_reused_checkpoint_dir(model, state_dict, compare = False)
        if source is None:
            return 0
        source = os.path.abspath(source)
        from unsloth._loaded_weights import loaded_weights

        unused = (loaded_weights(model, source) or ((), None, ()))[2]
        linked = []
        for root, _dirs, files in os.walk(source):
            for name in files:
                if root == source and name in unused:
                    continue
                path = os.path.join(root, name)
                size = os.path.getsize(path)
                if _gguf_stage_links(name, size):
                    linked.append((path, size))
        if not linked:
            return 0
        probe = os.path.abspath(_gguf_output_directory(save_directory))
        while not os.path.isdir(probe):
            parent = os.path.dirname(probe)
            if parent == probe:
                return 0
            probe = parent
        scratch = tempfile.mkdtemp(prefix = ".unsloth_gguf_link_probe_", dir = probe)
        try:
            for link in (os.link, os.symlink):
                try:
                    link(os.path.realpath(linked[0][0]), os.path.join(scratch, link.__name__))
                    return 0
                except OSError:
                    continue
        finally:
            shutil.rmtree(scratch, ignore_errors = True)
        return sum(size for _path, size in linked)
    except Exception:
        return 0


def _stage_reused_checkpoint(
    source,
    gguf_directory,
    name = "model",
    model = None,
):
    """Links weights and very large files, copies the rest: later steps rewrite those, and links would alter the source."""
    import tempfile
    from unsloth._loaded_weights import link_or_copy, loaded_weights, write_plain_index

    # A relative source would make every symlink below resolve against the staging folder.
    source = os.path.abspath(source)
    os.makedirs(gguf_directory, exist_ok = True)
    root = tempfile.mkdtemp(prefix = ".unsloth_gguf_source_", dir = gguf_directory)
    staging_real = os.path.realpath(root)
    # The converter follows an index, which can be of another save than the file that was loaded.
    files, index, others = (loaded_weights(model, source) if model is not None else None) or (
        {},
        None,
        (),
    )

    def _stage(src_dir, dst_dir):
        for name in os.listdir(src_dir):
            if src_dir == source and (name in others or name == index):
                continue
            src = os.path.join(src_dir, name)
            dst = os.path.join(dst_dir, files.get(name, name) if src_dir == source else name)
            if os.path.isdir(src):
                if (staging_real + os.sep).startswith(os.path.realpath(src) + os.sep):
                    continue  # the GGUF output folder sits inside the checkpoint
                os.mkdir(dst)
                _stage(src, dst)
            elif _gguf_stage_links(name, os.path.getsize(src)):
                link_or_copy(src, dst)
            else:
                shutil.copy2(src, dst)

    try:
        staging = os.path.join(root, gguf_folder_name(name))
        os.mkdir(staging)
        _stage(source, staging)
        if index is not None:
            write_plain_index(source, index, files, staging)
    except BaseException:
        shutil.rmtree(root, ignore_errors = True)
        raise
    return staging


_GGUF_ROPE_DICT_KEYS = ("rope_parameters", "rope_scaling")
_GGUF_ROPE_SCALAR_KEYS = ("rope_theta", "max_position_embeddings")


def _sync_rope_section(target, effective, baseline):
    changed = False
    for key in _GGUF_ROPE_SCALAR_KEYS:
        if effective.get(key) is not None and effective.get(key) != baseline.get(key):
            target[key] = effective[key]
            changed = True
    rope = next((effective[key] for key in _GGUF_ROPE_DICT_KEYS if effective.get(key)), None)
    if rope and rope != next(
        (baseline[key] for key in _GGUF_ROPE_DICT_KEYS if baseline.get(key)), None
    ):
        # The converter reads rope_parameters before rope_scaling: neither may keep the stale value.
        for key in _GGUF_ROPE_DICT_KEYS:
            if key in target or effective.get(key):
                target[key] = rope
        # On transformers 4 the base sits beside rope_scaling, not in it.
        for key in ("rope_theta", "partial_rotary_factor"):
            if key not in rope and effective.get(key) is not None:
                target[key] = effective[key]
        changed = True
    return changed


def _sync_staged_rope_config(model, staged_directory):
    """Copies only RoPE overrides to the staged config; v5 folding rope_theta into rope_parameters is not one."""
    path = os.path.join(staged_directory, "config.json")
    try:
        config = model.config
        effective = config.to_dict()
        with open(path, "r", encoding = "utf-8") as file:
            on_disk = json.load(file)
        # Read as the load did, so another transformers' file is no override.
        as_loaded = type(config).get_config_dict(staged_directory)[0]
        baseline = type(config).from_dict(as_loaded).to_dict()
    except Exception:
        return
    changed = _sync_rope_section(on_disk, effective, baseline)
    if isinstance(on_disk.get("text_config"), dict) and isinstance(
        effective.get("text_config"), dict
    ):
        changed |= _sync_rope_section(
            on_disk["text_config"], effective["text_config"], baseline.get("text_config") or {}
        )
    if changed:
        with open(path, "w", encoding = "utf-8") as file:
            json.dump(on_disk, file, indent = 2, sort_keys = True)


def _drop_staged_checkpoint(staged_directory):
    if staged_directory is not None:
        shutil.rmtree(os.path.dirname(staged_directory), ignore_errors = True)


def _gguf_output_directory(save_directory):
    """A sibling of `save_directory`, not a child; the preflight and the export must both use this."""
    return f"{save_directory}_gguf"


def _filesystem_id(path):
    """Device id of the nearest existing ancestor's filesystem, or None; must resolve paths as `free_bytes` does."""
    try:
        probe = os.path.abspath(os.path.expanduser(str(path)))
        while probe and not os.path.exists(probe):
            parent = os.path.dirname(probe)
            if parent == probe:
                break
            probe = parent
        return os.stat(probe).st_dev or None
    except Exception:
        return None


def _on_separate_filesystems(directory, sibling):
    """True only when both paths are identified AND on different filesystems. Unmeasurable is False rather than a guess, so a path nothing can identify leaves the caller charging one filesystem for the whole export, as it did before this existed. Device ids and not "the sibling reports less free space": two `disk_usage` calls on ONE filesystem can disagree when something else writes between them, and reading that as two filesystems would charge a single-filesystem export the larger half instead of their sum. Separate from `_same_filesystem`, which resolves paths the same way but raises on an unidentifiable path, because its callers want that to cancel the probe."""
    left = _filesystem_id(directory)
    right = _filesystem_id(sibling)
    if left is None or right is None:
        return False
    return left != right


def _shares_filesystem(directory, sibling):
    """Not `not _on_separate_filesystems(...)`: an unidentifiable path must be False here, as True adds a charge."""
    left = _filesystem_id(directory)
    right = _filesystem_id(sibling)
    if left is None or right is None:
        return False
    return left == right


def _directory_is_writable(directory):
    import tempfile
    try:
        handle, probe = tempfile.mkstemp(prefix = ".unsloth_write_test_", dir = directory)
        os.close(handle)
        os.remove(probe)
        return True
    except Exception:
        return False


def _gguf_conversion_directory(model_directory):
    """Mirrors `convert_to_gguf`: a bare `--outfile` lands in the CWD, or the input folder if that is unwritable."""
    try:
        cwd = os.getcwd()
    except Exception:
        return None
    return cwd if _directory_is_writable(cwd) else model_directory


def _gguf_conversion_is_staged(gguf_directory):
    """Mirrors `_gguf_conversion_staging`; False on Windows, whose MAX_PATH guard can fall back to the CWD."""
    if IS_WINDOWS:
        return False
    try:
        probe = os.path.abspath(os.fspath(gguf_directory))
        while not os.path.isdir(probe):
            parent = os.path.dirname(probe)
            if parent == probe:
                return False
            probe = parent
    except Exception:
        return False
    return _directory_is_writable(probe)


def _gguf_model_input_directory(
    model,
    save_directory,
    state_dict = None,
):
    """A reused loaded checkpoint is converted from a staged copy inside the GGUF output folder."""
    if _gguf_reuses_loaded_checkpoint(model, state_dict):
        return _gguf_output_directory(save_directory)
    return save_directory


def _merge_reclamation_is_possible(save_directory):
    """`_free_merge_if_disk_is_tight` never touches files that were in `save_directory` before the export."""
    try:
        names = os.listdir(save_directory)
    except FileNotFoundError:
        return True
    except Exception:
        return False
    try:
        return not _merge_weight_files(save_directory, names)
    except Exception:
        return False


def _hub_cache_directory():
    """Resolved from the live environment as the pre-warm does, so a runtime cache redirect is followed."""
    try:
        from unsloth_zoo.hf_cache import _active_caches
        cache = _active_caches()[1]
        if cache is not None:
            return str(cache)
    except Exception:
        pass
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        return str(HF_HUB_CACHE) or None
    except Exception:
        return None


def _gguf_source_dtype(model):
    """Must match the dtype `save_to_gguf` uses, or the estimate undercounts a whole checkpoint."""
    try:
        model_dtype = dtype_from_config(model.config)
        if type(model_dtype) is str:
            dtype = "bf16" if model_dtype == "bfloat16" else "f16"
        elif model_dtype == torch.bfloat16:
            dtype = "bf16"
        else:
            dtype = "f16"
    except Exception:
        return "f16"
    if dtype == "bf16" and _gguf_drops_bf16():
        return "f16"
    return dtype


def _preflight_gguf_disk(
    model,
    save_directory,
    quantization_method,
    first_conversion = None,
    model_dtype = "f16",
    has_imatrix = False,
    needs_merge = True,
    merge_is_disposable = False,
    state_dict = None,
):
    """Returns `(directory, prewarm_ok)`; raises if the export cannot fit. Kaggle may redirect `directory` to /tmp."""
    if os.environ.get("UNSLOTH_DISK_PREFLIGHT", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return save_directory, True

    try:
        methods = _normalize_quantization_methods(quantization_method)
        if first_conversion is None or not isinstance(first_conversion, str):
            first_conversion = _choose_first_conversion(
                methods, model_dtype, has_imatrix = has_imatrix
            )
        # Keep outside the branch: a caller-supplied "bf16" skips _choose_first_conversion.
        if first_conversion == "bf16" and _gguf_drops_bf16():
            first_conversion = "f16"
        need = estimate_gguf_export_bytes(
            model = model,
            quantization_methods = methods,
            first_conversion = first_conversion,
            needs_merge = needs_merge,
        )
        # Kaggle and Colab never pre-warm; pricing a cache copy there could redirect to /tmp needlessly.
        prewarm_possible = (
            needs_merge
            and not IS_KAGGLE_ENVIRONMENT
            and not IS_COLAB_ENVIRONMENT
            and os.environ.get("UNSLOTH_PREWARM_HUB_CACHE", "1").strip().lower()
            not in ("0", "false", "no", "off")
        )
        need_with_cache = (
            estimate_gguf_export_bytes(
                model = model,
                quantization_methods = methods,
                first_conversion = first_conversion,
                needs_merge = needs_merge,
                base_cache_copy = True,
            )
            if prewarm_possible
            else need
        )
        # The estimate assumes 2 bytes per parameter, but the non-PEFT fallback writes the model's own dtype.
        if need > 0 and needs_merge:
            extra = _fallback_checkpoint_extra_bytes(model, state_dict)
            need += extra
            need_with_cache += extra
        # The same estimate without the checkpoint: the `_gguf` sibling's intermediate plus every quant. Used only when that sibling sits on a smaller filesystem. Its own try, so an estimator that cannot answer leaves the main guard standing.
        try:
            need_sibling = estimate_gguf_export_bytes(
                model = model,
                quantization_methods = methods,
                first_conversion = first_conversion,
                needs_merge = False,
            )
        except Exception:
            need_sibling = 0
        # The staged copy lands in the `_gguf` sibling, so it is charged to both figures.
        staged_copy = (
            0 if needs_merge else _staged_checkpoint_copy_bytes(model, save_directory, state_dict)
        )
        need += staged_copy
        need_with_cache += staged_copy
        if need_sibling > 0:
            need_sibling += staged_copy
        # Merge plus intermediate GGUF: quantization_methods = () still prices the intermediate.
        try:
            need_merge_phase = estimate_gguf_export_bytes(
                model = model,
                quantization_methods = (),
                first_conversion = first_conversion,
                needs_merge = needs_merge,
            ) + (extra if need > 0 and needs_merge else 0)
        except Exception:
            need_merge_phase = 0
        # Reclamation only helps before a quantize pass, and save_to_gguf skips a method equal to first_conversion.
        has_quantize_pass = bool([m for m in dict.fromkeys(methods) if m != first_conversion])
        try:
            need_conversion = estimate_gguf_export_bytes(
                model = model,
                quantization_methods = (),
                first_conversion = first_conversion,
                needs_merge = False,
            )
        except Exception:
            need_conversion = 0
    except Exception:
        return save_directory, True
    if need <= 0:
        return save_directory, True

    # A disposable merge is reclaimed before the quants, so asking for the full sum could redirect needlessly.
    phased_need = 0
    # Single filesystem only: merge and conversion are two phases, so the peak is their max, not their sum.
    if (
        merge_is_disposable
        and needs_merge
        and has_quantize_pass
        and need_merge_phase > 0
        and need_sibling > 0
        and not _on_separate_filesystems(save_directory, _gguf_output_directory(save_directory))
    ):
        redirect_peak = max(need_merge_phase, need_sibling)
        if redirect_peak < need:
            phased_need = redirect_peak + max(0, need_with_cache - need)

    redirect_need = need_with_cache
    if phased_need > 0 and _merge_reclamation_is_possible(save_directory):
        redirect_need = phased_need

    new_directory, message = kaggle_tmp_redirect(
        save_directory,
        need_bytes = redirect_need,
        what = "GGUF export",
    )
    # After a move the merge is reclaimable, so re-ask at the phased peak if this disk cannot fit the aggregate.
    if message is None and 0 < phased_need < redirect_need:
        free_before_move = free_bytes(save_directory)
        if free_before_move is not None and free_before_move < need:
            new_directory, message = kaggle_tmp_redirect(
                save_directory,
                need_bytes = phased_need,
                what = "GGUF export",
            )
    if message is not None:
        print(message)
        save_directory = new_directory

    free = free_bytes(save_directory)

    # The `_gguf` sibling can be on another filesystem when save_directory is a mount or symlink.
    gguf_directory = _gguf_output_directory(save_directory)
    gguf_free = free_bytes(gguf_directory)
    separate_storage = (
        free is not None
        and gguf_free is not None
        and _on_separate_filesystems(save_directory, gguf_directory)
    )
    if _gguf_conversion_is_staged(gguf_directory):
        conversion_directory = gguf_directory
    else:
        conversion_directory = _gguf_conversion_directory(
            _gguf_model_input_directory(model, save_directory, state_dict)
        )

    # The message travels with the flag, since more than one filesystem can set it.
    sibling_prewarm_ok = True
    prewarm_drop_message = None
    cache_extra = max(0, need_with_cache - need)
    cache_directory = _hub_cache_directory() if cache_extra > 0 else None
    # With more than one disk, the cache may not be on the filesystem holding `save_directory`.
    cache_here = cache_extra
    if (
        cache_extra > 0
        and cache_directory is not None
        and _on_separate_filesystems(cache_directory, save_directory)
    ):
        cache_here = 0
    need_here = need
    need_here_with_cache = need + cache_here
    if separate_storage:
        # DISK_SLACK_BYTES cancels in this difference, so the merge's free * 0.95 reserve is re-applied below.
        checkpoint_here = max(0, need - need_sibling)
        need_here = checkpoint_here
        # The cache may share the `_gguf` sibling's filesystem when save_directory is mounted elsewhere.
        cache_sibling = 0
        if (
            cache_extra > 0
            and cache_here == 0
            and _shares_filesystem(cache_directory, gguf_directory)
        ):
            cache_sibling = cache_extra
        need_here_with_cache = checkpoint_here + cache_here
        writes_a_lora_merge = isinstance(model, (PeftModel, PeftModelForCausalLM))
        if writes_a_lora_merge and needs_merge and need_sibling > 0 and checkpoint_here > 0:
            # Only a PEFT merge hits the free * 0.95 guard; min(need, ...) keeps this from causing a new refusal.
            reserved = min(need, math.ceil(checkpoint_here / _MERGE_FREE_SPACE_RESERVE))
            need_here = max(need_here, reserved)
            # The cache copy is written before the merge, so it reduces the free space the merge guard sees.
            need_here_with_cache = max(need_here_with_cache, reserved + cache_here)
        # An unstaged intermediate here coexists with the checkpoint; max, not +, because these are two phases.
        if (
            need_conversion > 0
            and conversion_directory is not None
            and _shares_filesystem(conversion_directory, save_directory)
        ):
            need_here = max(need_here, checkpoint_here + need_conversion)
            need_here_with_cache = max(
                need_here_with_cache, checkpoint_here + need_conversion + cache_here
            )
        # Do not gate on the sibling being the tighter disk: nothing else checks need_sibling.
        if gguf_free < need_sibling:
            raise RuntimeError(
                f"Unsloth: Not enough disk space to convert to GGUF.\n"
                f"The GGUF files are written to `{gguf_directory}`, which is on a different "
                f"filesystem from `{save_directory}` and has {gguf_free / 1024**3:.1f}GB free; "
                f"the intermediate `{first_conversion}` conversion and the quants need about "
                f"{need_sibling / 1024**3:.1f}GB there.\n"
                f"Options: free space on that filesystem, export fewer quantization methods, or "
                f"point `save_directory` at a path whose parent directory has the room.\n"
                f"To skip this check set the environment variable UNSLOTH_DISK_PREFLIGHT=0."
            )
        if cache_sibling > 0 and gguf_free < need_sibling + cache_sibling:
            sibling_prewarm_ok = False
            prewarm_drop_message = (
                f"Unsloth: Skipping the Hugging Face cache pre-warm - the Hugging Face "
                f"cache is on the same filesystem as `{gguf_directory}`, which has "
                f"{gguf_free / 1024**3:.1f}GB free: enough for the GGUF files "
                f"(~{need_sibling / 1024**3:.1f}GB) but not for a cached copy of the base "
                f"model as well. The next export will download the base again."
            )
    elif (
        merge_is_disposable
        and needs_merge
        and has_quantize_pass
        and need_merge_phase > 0
        and need_sibling > 0
        and _merge_reclamation_is_possible(save_directory)
    ):
        # On a tight disk the merge is deleted once the intermediate exists, so peak is the larger phase, not the sum.
        peak = max(need_merge_phase, need_sibling)
        if peak < need:
            # The cache copy is not reclaimed, so it rides on top of the peak.
            need_here = peak
            need_here_with_cache = peak + cache_here

    # An unstaged intermediate is written to the CWD first; a CWD on its own filesystem is not measured above.
    if (
        need_conversion > 0
        and conversion_directory is not None
        and _on_separate_filesystems(conversion_directory, gguf_directory)
    ):
        conversion_free = free_bytes(conversion_directory)
        # The pre-warmed base stays cached, so on a shared filesystem it coexists with the intermediate.
        cache_with_conversion = (
            cache_extra
            if cache_directory is not None
            and _shares_filesystem(cache_directory, conversion_directory)
            else 0
        )
        if conversion_free is not None and conversion_free < need_conversion:
            raise RuntimeError(
                f"Unsloth: Not enough disk space to convert to GGUF.\n"
                f"The intermediate `{first_conversion}` conversion is written to the current "
                f"working directory `{conversion_directory}` before it is moved to "
                f"`{gguf_directory}`, and that filesystem has "
                f"{conversion_free / 1024**3:.1f}GB free; the conversion needs about "
                f"{need_conversion / 1024**3:.1f}GB there.\n"
                f"Options: free space on that filesystem, or `os.chdir(...)` to a directory "
                f"on the same filesystem as the export.\n"
                f"`.push_to_hub_gguf(...)` does not avoid this one: it exports through a "
                f"temporary directory but never changes the working directory, so the "
                f"conversion is written here either way.\n"
                f"To skip this check set the environment variable UNSLOTH_DISK_PREFLIGHT=0."
            )
        if (
            conversion_free is not None
            and cache_with_conversion > 0
            and conversion_free < need_conversion + cache_with_conversion
        ):
            sibling_prewarm_ok = False
            prewarm_drop_message = (
                f"Unsloth: Skipping the Hugging Face cache pre-warm - the Hugging Face "
                f"cache is on the same filesystem as the working directory "
                f"`{conversion_directory}`, which has "
                f"{conversion_free / 1024**3:.1f}GB free: enough for the intermediate "
                f"`{first_conversion}` conversion (~{need_conversion / 1024**3:.1f}GB) but "
                f"not for a cached copy of the base model as well. The next export will "
                f"download the base again."
            )

    if free is None or free >= need_here_with_cache:
        if not sibling_prewarm_ok and prewarm_possible and prewarm_drop_message:
            print(prewarm_drop_message)
        return save_directory, sibling_prewarm_ok

    if free >= need_here:
        if prewarm_possible:
            print(
                f"Unsloth: Skipping the Hugging Face cache pre-warm - "
                f"{free / 1024**3:.1f}GB free is enough for this GGUF export "
                f"(~{need_here / 1024**3:.1f}GB) but not for a cached copy of the base "
                f"model as well. The next export will download the base again."
            )
        return save_directory, False

    raise RuntimeError(
        f"Unsloth: Not enough disk space to convert to GGUF.\n"
        f"The export needs about {need_here / 1024**3:.1f}GB on the filesystem holding "
        f"`{save_directory}`, which has {free / 1024**3:.1f}GB free.\n"
        + (
            f"Only the 16-bit merge is charged here; the intermediate "
            f"`{first_conversion}` conversion and the quants go to a sibling directory "
            f"on another filesystem.\n"
            if separate_storage
            else f"It writes a 16-bit merge, then a `{first_conversion}` GGUF, then "
            f"{', '.join(_normalize_quantization_methods(quantization_method)) or 'no'} "
            f"quants, and the merge and the intermediate are both still on disk while "
            f"the quants are written.\n"
        )
        + f"Options: free space, export fewer quantization methods, point "
        f"`save_directory` at a bigger filesystem, or push straight to Hugging Face "
        f"with `.push_to_hub_gguf(...)`.\n"
        f"To skip this check set the environment variable UNSLOTH_DISK_PREFLIGHT=0."
    )


def _offloaded_parameter_hint(model):
    """Sentence to append when a save failed on offloaded (meta) parameters. Accelerate leaves offloaded parameters on the meta device, so saving dies inside accelerate with "'NoneType' object is not subscriptable" or "Cannot copy out of meta tensor", neither of which names the offload. Returns "" when no meta parameter is present, so unrelated failures are not mislabelled."""
    try:
        from .models.fsdp2_save import fsdp2_gather_active

        if fsdp2_gather_active():
            return ""  # weights a merge leaves on their cards, not offloaded ones
        meta = []
        for name, tensor in model.named_parameters():
            if getattr(tensor, "device", None) is not None and tensor.device.type == "meta":
                meta.append(name)
                if len(meta) >= 3:
                    break
        if not meta:
            return ""
        return (
            f" Unsloth: this model has parameters on the meta device "
            f"(offloaded because it did not fit the GPU), for example "
            f"{', '.join(meta)}. Saving needs the real weights, which the "
            f"offload hooks do not expose here. Re-run on a GPU large enough "
            f"to hold the model without offloading, or reload it with "
            f"`device_map` pinned to a single device before saving."
        )
    except Exception:
        # A diagnostic must never replace the real error with its own.
        return ""


def _model_basename(name_or_path, default = "model") -> str:
    """Splits on backslashes too: on Windows, a drive in the stem makes os.path.join drop gguf_directory (#7897)."""
    if name_or_path is None:
        return default
    try:
        text = os.fspath(name_or_path)
    except TypeError:
        text = str(name_or_path)
    if not isinstance(text, str) or not text.strip():
        return default

    # HF cache snapshot (models--org--repo/snapshots/<commit>): name it after the repo.
    parts = text.replace("\\", "/").rstrip("/").split("/")
    if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        commit = parts[-1].lower()
        repo = parts[-3][len("models--") :].split("--", 1)[-1]
        if len(commit) == 40 and all(c in "0123456789abcdef" for c in commit) and repo:
            if repo.lower().endswith("-gguf") and len(repo) > len("-gguf"):
                repo = repo[: -len("-gguf")]
            return repo

    # A real directory wins: a POSIX directory name may legally contain a backslash.
    try:
        if os.path.isdir(text):
            base = os.path.basename(os.path.normpath(text))
            if base and base not in (".", ".."):
                return base
    except (OSError, ValueError):
        pass

    base = text.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    # A bare drive ("D:") or "." would give a drive-relative or hidden output file.
    if not base or base in (".", "..") or (len(base) == 2 and base[1] == ":"):
        return default
    return base


def _assert_export_target_is_not_base_with_lora_layers(self):
    """PEFT's own from_pretrained forwards to the base's export method, which would write the un-merged base."""
    if isinstance(self, PeftModel):
        return

    try:
        from peft.tuners.tuners_utils import BaseTunerLayer
    except ImportError:
        return

    modules = getattr(self, "modules", None)
    if callable(modules) and any(isinstance(m, BaseTunerLayer) for m in modules()):
        raise RuntimeError(
            "Unsloth: This model has LoRA layers, but the save method was called on the "
            "base model. This happens when the adapter is attached with "
            "`peft.PeftModel.from_pretrained`. Load the adapter folder with "
            "`FastModel.from_pretrained(<adapter folder>)` instead. If the adapter was added with "
            "`peft.get_peft_model` (VeRA, LoHa, AdaLoRA, ...), run `model = model.merge_and_unload()` "
            "first, then save."
        )


def _assert_merge_has_adapter_layers(model):
    from peft.tuners.tuners_utils import BaseTuner, BaseTunerLayer

    # Prompt learning has no tuner layers, so only a BaseTuner base can lose them.
    if not isinstance(getattr(model, "base_model", None), BaseTuner):
        return
    if not any(isinstance(m, BaseTunerLayer) for m in model.modules()):
        raise RuntimeError(
            "Unsloth: This PeftModel has no adapter layers left, because `merge_and_unload()` "
            "or `unload()` removed them, so a merge would write the base model. Save the model "
            "that call returned: `model = model.merge_and_unload()`."
        )
    # The merge writes only `.weight` / `.bias` of a modules_to_save copy: trained expert stacks would be lost.
    for name, module in model.named_modules():
        copies = getattr(module, "modules_to_save", None)
        if not isinstance(copies, torch.nn.ModuleDict):
            continue
        kept = dict(module.original_module.named_parameters())
        for adapter in getattr(module, "active_adapters", None) or []:
            if adapter not in copies:
                continue
            for key, param in copies[adapter].named_parameters():
                old = kept.get(key)
                if key.rpartition(".")[2] in ("weight", "bias") or (
                    old is not None and torch.equal(param.detach(), old.to(param))
                ):
                    continue
                raise NotImplementedError(
                    f"Unsloth: `{name}` was trained through `modules_to_save`, and a merged export cannot write "
                    f"its `{key}` yet. Save the adapter with `model.save_pretrained(...)`, or the merged model with "
                    "`model.merge_and_unload().save_pretrained(...)`."
                )


# Calls that differ in any other argument may write different files, so one never stands for the other.
_SAME_FILES = frozenset(
    "self tokenizer save_directory state_dict token private is_main_process temporary_location "
    "maximum_memory_usage".split()
)


def _export_options(arguments):
    """Equal on all processes for one line of a script, so without the addresses a repr may hold."""
    return {
        name: re.sub(r" at 0x[0-9a-fA-F]+", "", repr(value))
        for name, value in sorted(arguments.items())
        if name not in _SAME_FILES
    }


def _ddp_export_once(method):
    """Plain DDP: rank 0 alone uploads and nobody waits; one process writes a local folder for all that ask for it."""

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            # merged_4bit merges into the live model, so every replica must run it.
            if _holds_whole_replica(self) and _is_in_place_merge(fn, (self, *args), kwargs) is None:
                arguments = _fsdp2_save_arguments(fn, self, args, kwargs)
                if method.startswith("push_to_hub") or arguments.get("push_to_hub"):
                    from .models.tp_replica import tp_world_push
                    return tp_world_push(method, lambda: fn(self, *args, **kwargs))
                target = arguments.get("save_directory")
                # is_main_process = False returns without files, so that call must not stand for the others.
                if target is not None and arguments.get("is_main_process", True):
                    from .models.ddp_export import export_once
                    call = functools.partial(fn, self, *args, **kwargs)
                    return export_once(target, method, call, self, _export_options(arguments))
            return fn(self, *args, **kwargs)

        return wrapper

    return decorate


def _fsdp2_export_on_rank0(
    method,
    adapter_only = None,
    gather_options = None,
):
    """Under FSDP2 every rank must make the call: shards gather to rank 0's CPU and rank 0 alone exports."""

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            from .models.fsdp2_save import (
                fsdp2_units,
                fsdp2_gather_active,
                fsdp2_export_on_writer,
                merged_save_gather_options,
                needs_the_whole_base,
                weights_read_from_the_checkpoint,
            )

            if fsdp2_gather_active() or not fsdp2_units(self):
                return fn(self, *args, **kwargs)
            arguments = _fsdp2_save_arguments(fn, self, args, kwargs)
            only = bool(
                adapter_only is not None
                and isinstance(self, PeftModel)
                and adapter_only(self, arguments)
            )
            custom = gather_options(self, arguments) if gather_options is not None else None
            if only:
                options = dict(include = _fsdp2_lora_gguf_frozen(self, arguments))
            elif custom is not None:
                options = custom
            elif isinstance(self, PeftModel):
                options = merged_save_gather_options(self, "merged_16bit")
                options["skip"] = weights_read_from_the_checkpoint(self)
            else:
                # A full model is written as it is, packed 4-bit bytes included.
                options = dict(offload_to_cpu = True, offload_4bit = True)

            def export(**options):
                return fsdp2_export_on_writer(
                    self,
                    lambda: fn(self, *args, **kwargs),
                    method,
                    trainable_only = only,
                    **options,
                )

            if options.get("skip"):
                try:
                    return export(**options)
                except Exception as error:
                    if not needs_the_whole_base(error):
                        raise
                    _say_the_whole_base_is_gathered()
                options["skip"] = None
            return export(**options)

        return wrapper

    return decorate


def _gguf_lora_only(model, arguments):
    return str(arguments.get("save_method") or "").lower() == "lora"


def _torchao_gather_options(model, arguments):
    """A QAT model saved with its own config and no LoRA is quantized in place, on its weights' device."""
    if isinstance(model, PeftModel) or arguments.get("torchao_config") is not None:
        return None
    if getattr(model, "_torchao_config", None) is None:
        return None
    from .models.fsdp2_save import gather_on_accelerator_if_it_fits

    return gather_on_accelerator_if_it_fits(model)


def _shard_bytes(max_shard_size):
    """Bytes of "5GB", "1.5gb", "1TB", "5GiB", "123" or an integer; None and 0 are the default of 5 GB."""
    if isinstance(max_shard_size, str):
        found = re.fullmatch(
            r"(\d+(?:\.\d+)?)\s*(?:([KMGT])(I?)B)?", max_shard_size.strip(), flags = re.IGNORECASE
        )
        if found is None:
            raise ValueError(
                f"Unsloth: `max_shard_size = {max_shard_size!r}` is not a size. Use an integer or e.g. '5GB'."
            )
        number, unit, binary = found.groups()
        power = " KMGT".index(unit.upper()) if unit else 0
        max_shard_size = float(number) * (1024 if binary else 1000) ** power
    return int(max_shard_size or 0) or 5 * 10**9


def _quantized_shard_bytes(merge_kwargs):
    """Read before the merge, so that a typo does not fail after it. The merge streams only if told "5GB"."""
    size = _shard_bytes(merge_kwargs.get("max_shard_size"))
    merge_kwargs["max_shard_size"] = "5GB" if size == 5 * 10**9 else size
    return size


# The dense writer reads the model's own weights, so a supplied state dict would be ignored.
_GGUF_PACKED_STATE_DICT_REFUSAL = (
    "Unsloth: this model still holds GGUF-packed weights, which are saved from the model itself, so a supplied "
    "`state_dict` cannot be used. Load its weights into the model, or call without `state_dict`."
)


@_model_parallel_refuses_save("save_pretrained_gguf")
@_ddp_export_once("save_pretrained_gguf")
@_fsdp2_export_on_rank0("save_pretrained_gguf", adapter_only = _gguf_lora_only)
@_normalize_tied_weights_keys_for_save
@_adapter_returns_if_no_weights_were_saved
def unsloth_save_pretrained_gguf(
    self,
    save_directory: Union[str, os.PathLike],
    tokenizer = None,
    quantization_method = "fast_quantized",
    first_conversion: str = None,
    push_to_hub: bool = False,
    token: Optional[Union[str, bool]] = None,
    private: Optional[bool] = None,
    is_main_process: bool = True,
    state_dict: Optional[dict] = None,
    save_function: Callable = torch.save,
    max_shard_size: Union[int, str] = "5GB",
    safe_serialization: bool = True,
    variant: Optional[str] = None,
    save_peft_format: bool = True,
    tags: List[str] = None,
    temporary_location: str = "_unsloth_temporary_saved_buffers",
    maximum_memory_usage: float = 0.85,
    save_method: str = None,
    imatrix_file = None,
    merge_is_disposable: bool = True,
):
    """Exports to GGUF. merge_is_disposable: the 16-bit merge in save_directory may be deleted to free disk."""
    raise_if_merging_mistral_format_view(self, "gguf")  # the converter would read Mistral names
    raise_if_merging_inkling2(self, "gguf")
    raise_if_merging_nemochonk(self, "lora" if str(save_method).lower() == "lora" else "gguf")
    _assert_export_target_is_not_base_with_lora_layers(self)

    if tokenizer is None:
        raise ValueError("Unsloth: Saving to GGUF must have a tokenizer.")
    if _defer_to_main_process(is_main_process, self):
        return None
    if isinstance(tokenizer, (PreTrainedTokenizerBase, ProcessorMixin)):
        tokenizer = patch_saving_functions(tokenizer)
    # Read before the processor is unwrapped to its tokenizer below.
    remote_code_approved = _gguf_remote_code_approved(self, tokenizer)
    save_directory = os.path.normpath(os.fspath(save_directory))

    if save_method is not None and str(save_method).lower() == "lora":
        if push_to_hub:
            raise ValueError(
                "Unsloth: Please use .push_to_hub_gguf(save_method='lora') instead of "
                ".save_pretrained_gguf(save_method='lora', push_to_hub=True)."
            )
        _outtype = _lora_gguf_outtype(quantization_method)
        return _unsloth_save_lora_gguf(
            self, tokenizer, save_directory, outtype = _outtype, token = token
        )

    # base_model_name keeps the full id for create_ollama_modelfile's mapper lookup.
    base_model_name = getattr(getattr(self, "config", None), "_name_or_path", None)
    try:
        base_model_name = get_16bit_model_name(base_model_name)
    except Exception:
        pass
    model_name = _model_basename(base_model_name)

    if push_to_hub:
        raise ValueError(
            "Unsloth: Please use .push_to_hub_gguf() instead of .save_pretrained_gguf() with push_to_hub=True"
        )

    # Before the move below; a packed GGUF base may still stream its merge.
    _refuse_merged_deepseek_v41(self, unless_packed = True)

    # An adapter left in save_directory would be applied a second time when the merged model is reloaded.
    if is_main_process or not _is_fsdp1(self):
        _move_aside_lora_adapter(save_directory)

    is_vlm = _is_vlm(self)

    is_processor = is_vlm and isinstance(tokenizer, ProcessorMixin)

    is_gpt_oss = _is_gpt_oss(self)
    if is_gpt_oss and (
        _has_expert_lora(self) or (isinstance(self, PeftModel) and base_changed_since_load(self))
    ):
        logger.warning_once(
            "Unsloth: exporting GPT-OSS from a 16-bit merge because MXFP4 would discard "
            "changes to the base weights or the expert adapter."
        )
        is_gpt_oss = False
        if isinstance(quantization_method, (str, list, tuple)):
            quantization_method = list(
                dict.fromkeys(
                    "bf16" if q == "mxfp4" else q
                    for q in _normalize_quantization_methods(quantization_method)
                )
            )

    # With merge_is_disposable=False the caller keeps the 16-bit merge, which streaming never writes.
    if not is_gpt_oss and not is_vlm and merge_is_disposable:
        streamed = _stream_merged_gguf_export(
            self,
            tokenizer,
            save_directory,
            quantization_method = quantization_method,
            imatrix_file = imatrix_file,
            first_conversion = first_conversion,
            model_name = model_name,
            base_model_name = base_model_name,
        )
        if streamed is not None:
            return streamed
        # `arguments` snapshots locals() as save kwargs, so drop `streamed` first.
        del streamed
    _refuse_merged_deepseek_v41(self)

    # Must run before `arguments` snapshots locals(), since save_directory may be redirected here.
    _gguf_prewarm_ok = True
    if not is_gpt_oss:
        _check_gguf_quantization_methods(quantization_method, imatrix_file)
        save_directory, _gguf_prewarm_ok = _preflight_gguf_disk(
            model = self,
            save_directory = save_directory,
            quantization_method = quantization_method,
            first_conversion = first_conversion,
            # The default says "f16", but the export takes the dtype from the config.
            model_dtype = _gguf_source_dtype(self),
            has_imatrix = _imatrix_is_enabled(imatrix_file),
            needs_merge = _gguf_writes_16bit_checkpoint(self, state_dict),
            merge_is_disposable = merge_is_disposable,
            state_dict = state_dict,
        )

    arguments = dict(locals())
    arguments["model"] = self
    arguments["tokenizer"] = tokenizer
    arguments["push_to_hub"] = False
    if is_gpt_oss:
        if quantization_method is not None:
            _qm = (
                quantization_method
                if isinstance(quantization_method, (list, tuple))
                else [quantization_method]
            )
            _ignored = [q for q in _qm if str(q).lower() != "mxfp4"]
            if _ignored:
                logger.warning_once(
                    f"Unsloth: GPT-OSS does not support GGUF quantization "
                    f"(requested: {', '.join(str(q) for q in _ignored)}). "
                    f"Overriding to MXFP4 format. "
                    f"Pass quantization_method=None to suppress this warning."
                )
        arguments["save_method"] = "mxfp4"
    else:
        arguments["save_method"] = "merged_16bit"
    del arguments["self"]
    del arguments["quantization_method"]
    del arguments["first_conversion"]
    del arguments["is_vlm"]
    del arguments["is_gpt_oss"]
    del arguments["model_name"]
    del arguments["base_model_name"]
    del arguments["is_processor"]
    del arguments["imatrix_file"]
    del arguments["_gguf_prewarm_ok"]
    del arguments["merge_is_disposable"]
    del arguments["remote_code_approved"]

    # Computed before save_directory may be replaced by a staged checkpoint; must match the preflight's path.
    gguf_directory = _gguf_output_directory(save_directory)

    already_made = {}
    rounded, exact = _split_requant_methods(self, quantization_method)
    if rounded and (exact or not merge_is_disposable) and not is_gpt_oss:
        # The coarse files first, so the exact merge is what stays. Never both merges on the disk.
        print(_gguf_requant_split_note(rounded, exact))
        before = _checkpoint_files(save_directory)
        try:
            coarse = unsloth_save_pretrained_gguf(
                self,
                save_directory,
                tokenizer = tokenizer,
                quantization_method = rounded,
                token = token,
                state_dict = state_dict,
                max_shard_size = max_shard_size,
                maximum_memory_usage = maximum_memory_usage,
                imatrix_file = imatrix_file,
            )
        finally:
            for path, written in _checkpoint_files(save_directory).items():
                if before.get(path) != written:
                    with suppress(OSError):  # open on Windows: the exact merge replaces it
                        os.remove(path)
        for method in rounded:
            name = f"{model_name}.{method.upper()}.gguf"
            already_made[method] = next(
                f for f in coarse["gguf_files"] if os.path.basename(f) == name
            )

    # save_pretrained writes the processor's own chat_template.jinja, so dedupe and restore both.
    from .tokenizer_utils import _tokenizer_objects

    old_chat_templates = [
        (obj, getattr(obj, "chat_template", None)) for obj in _tokenizer_objects(tokenizer)
    ]

    # The BOS-stripped template is borrowed only for the save; every exit restores the caller's.
    try:
        fix_bos_token, _ = fix_tokenizer_bos_token(tokenizer)

        # Resolve the imatrix first, so a bad path fails before the expensive merge.
        imatrix_path = _resolve_imatrix_file(self, imatrix_file, token, save_directory)

        # List files before writing: reclamation may only delete weights this export made.
        try:
            preexisting_weights = frozenset(os.listdir(save_directory))
        except FileNotFoundError:
            preexisting_weights = frozenset()
        except OSError:
            # Provenance is unreadable, so the reclamation takes nothing.
            preexisting_weights = None

        is_peft_model = isinstance(self, PeftModelForCausalLM) or isinstance(self, PeftModel)
        staged_directory = None

        if is_peft_model:
            print(
                f"Unsloth: Merging model weights to {'mxfp4' if is_gpt_oss else '16-bit'} format..."
            )
            from unsloth.models.gguf_packed import lora_survives_requant
            from unsloth.models.gguf_stream_merge import _normalized_methods

            _methods = _normalized_methods(quantization_method or ())
            _methods = [m for m in _methods if m not in already_made]
            _step = None if is_gpt_oss or already_made else _gguf_requant_step(self, _methods)
            _note = (
                _gguf_requant_kept_note(_methods)
                if _step
                else _packed_gguf_requant_note(self, _methods)
            )
            if _note:
                print(_note)
            try:
                with (
                    _hub_cache_prewarm_disabled(not _gguf_prewarm_ok),
                    lora_survives_requant(_step),
                ):
                    unsloth_generic_save(**arguments)

            except Exception as e:
                raise RuntimeError(
                    f"Failed to save/merge model: {_describe_exception(e)}"
                    f"{_offloaded_parameter_hint(self)}"
                ) from e
        else:
            original_path = _gguf_reused_checkpoint_dir(self, state_dict)
            from unsloth.models.gguf_packed import is_gguf_packed_model, write_gguf_dense_base
            from unsloth.models.quantized_base_export import (
                dense_state_dict,
                has_bnb_weights,
                has_torchao_weights,
                quantized_base_format,
                saved_as_dense,
                write_base_checkpoint_16bit,
            )

            quantized_format = quantized_base_format(self)
            bnb_weights = state_dict is None and has_bnb_weights(self)
            torchao_weights = state_dict is None and has_torchao_weights(self)
            if is_gguf_packed_model(self):
                # save_pretrained would write packed GGUF linears as uint8 blocks, so write dequantized weights.
                if state_dict is not None:
                    raise ValueError(_GGUF_PACKED_STATE_DICT_REFUSAL)
                print("Unsloth: Model is not a PEFT model. Saving its dequantized GGUF weights...")
                try:
                    write_gguf_dense_base(
                        self, save_directory, max_shard_bytes = _shard_bytes(max_shard_size)
                    )
                    if getattr(self, "generation_config", None) is not None:
                        self.generation_config.save_pretrained(save_directory)
                    if tokenizer is not None:
                        tokenizer.save_pretrained(save_directory)
                except Exception as e:
                    raise RuntimeError(
                        f"Failed to save model: {_describe_exception(e)}"
                        f"{_offloaded_parameter_hint(self)}"
                    ) from e
            elif original_path is not None:
                print(
                    f"Unsloth: Model is not a PEFT model. Using existing checkpoint at {original_path}"
                )
                # A staged copy, so the BOS-stripped tokenizer never lands in the user's checkpoint.
                try:
                    staged_directory = _stage_reused_checkpoint(
                        original_path,
                        gguf_directory,
                        os.path.basename(os.path.abspath(save_directory)),
                        model = self,
                    )
                    save_directory = staged_directory
                    _sync_staged_rope_config(self, staged_directory)
                    # The GGUF converter reads the corrected chat template from disk.
                    if tokenizer is not None:
                        tokenizer.save_pretrained(save_directory)
                except BaseException:
                    _drop_staged_checkpoint(staged_directory)
                    raise
                # This is the user's own checkpoint, so it must never be reclaimed to free disk.
                merge_is_disposable = False
            elif (
                (quantized_format is not None or bnb_weights or torchao_weights)
                and state_dict is None
                and write_base_checkpoint_16bit(
                    self, tokenizer, save_directory, token = token, local_only = True
                )
            ):
                print(
                    "Unsloth: Model is not a PEFT model. Wrote its quantized checkpoint as 16-bit."
                )
            else:
                print("Unsloth: Model is not a PEFT model. Saving directly without LoRA merge...")
                os.makedirs(save_directory, exist_ok = True)
                try:
                    if quantized_format is not None or bnb_weights or torchao_weights:
                        state_dict = dense_state_dict(self, state_dict)
                    _dense = (
                        saved_as_dense(self, state_dict, save_directory)
                        if quantized_format is not None or bnb_weights or torchao_weights
                        else nullcontext()
                    )
                    with (
                        _internal_mtp_save(),
                        _gguf_dense_load_saveable(self),
                        _dense,
                        _replaces_the_other_layout(save_directory),
                    ):
                        self.save_pretrained(save_directory, state_dict = state_dict)
                    _stitch_mtp_head(self, save_directory)
                    if tokenizer is not None:
                        tokenizer.save_pretrained(save_directory)
                except Exception as e:
                    raise RuntimeError(
                        f"Failed to save model: {_describe_exception(e)}"
                        f"{_offloaded_parameter_hint(self)}"
                    ) from e
    finally:
        # Not gated on fix_bos_token: the dedupe can raise midway. Unchanged owners may have read-only properties.
        for _template_owner, _old_template in old_chat_templates:
            if getattr(_template_owner, "chat_template", None) != _old_template:
                _template_owner.chat_template = _old_template

    # Until the conversion's own finally, an error here would leave the staged copy in the GGUF folder.
    try:
        if is_processor:
            tokenizer = tokenizer.tokenizer

        _collect_garbage(after = clean_gpu_cache)

        try:
            model_dtype = dtype_from_config(self.config)
            model_type = self.config.model_type
            if type(model_dtype) is str:
                assert model_dtype == "float16" or model_dtype == "bfloat16"
            elif model_dtype == torch.float16:
                model_dtype = "float16"
            elif model_dtype == torch.bfloat16:
                model_dtype = "bfloat16"
            else:
                raise TypeError("Unsloth: Model dtype can only be float16 or bfloat16")
        except Exception as e:
            print(f"Unsloth: Could not determine dtype ({e}), defaulting to float16")
            model_dtype = "float16"

        print("Unsloth: Converting to GGUF format...")

        quantization_methods = []
        if quantization_method is not None:
            if isinstance(quantization_method, list):
                pass
            elif isinstance(quantization_method, str):
                quantization_method = [
                    quantization_method,
                ]
            elif isinstance(quantization_method, tuple):
                quantization_method = list(quantization_method)
            else:
                raise TypeError(
                    "Unsloth: quantization_method can only be a string or a list of strings"
                )
            for i, quant_method in enumerate(quantization_method):
                if quant_method is None:
                    quant_method = "q8_0"
                else:
                    quant_method = quant_method.lower()
                if quant_method == "not_quantized":
                    quant_method = "f16"
                elif quant_method == "fast_quantized":
                    quant_method = "q8_0"
                elif quant_method == "quantized":
                    quant_method = "q4_k_m"
                quantization_methods.append(quant_method.lower())
    except BaseException:
        _drop_staged_checkpoint(staged_directory)
        raise

    try:
        from .tokenizer_utils import fix_sentencepiece_gguf
        fix_sentencepiece_gguf(save_directory)
    except Exception as e:
        logger.warning(f"Unsloth: fix_sentencepiece_gguf skipped ({type(e).__name__}): {e}")
    except BaseException:
        _drop_staged_checkpoint(staged_directory)
        raise

    try:
        _restore_lfm3_audio_release_config(self, save_directory)
    except BaseException:
        _drop_staged_checkpoint(staged_directory)
        raise

    try:
        from .models.gguf_packed import gguf_source_tokenizer_for_export
        with (
            _gguf_converter_remote_code(remote_code_approved),
            _gguf_converter_text_only_config(save_directory),
            gguf_source_tokenizer_for_export(self),
        ):
            all_file_locations, want_full_precision, is_vlm_update = save_to_gguf(
                model_name = model_name,
                model_type = model_type,
                model_dtype = model_dtype,
                is_sentencepiece = False,
                model_directory = save_directory,
                quantization_method = quantization_methods,
                first_conversion = first_conversion,
                is_vlm = is_vlm,
                is_gpt_oss = is_gpt_oss,
                imatrix = imatrix_path,
                gguf_directory = gguf_directory,
                merge_is_disposable = merge_is_disposable,
                preexisting_weights = preexisting_weights,
                # From the live rotary: a reused checkpoint's staged config.json is the base's, unscaled.
                gemma_linear_rope = _gemma_live_linear_rope(self),
                already_made = already_made,
                needs_projector = is_vlm and _trains_only_projector_parts(self),
            )
    except Exception as e:
        if _gguf_child_was_oom_killed(e):
            raise RuntimeError(
                f"Unsloth: GGUF conversion was killed by the operating system "
                f"(SIGKILL), which almost always means the machine ran out of "
                f"host RAM. The converter holds tensors in RAM, so this is "
                f"about system memory rather than GPU memory or disk.\n"
                f"Try a smaller quantization, a machine with more RAM, or "
                f"convert from a saved 16bit checkpoint on a larger host.\n"
                f"Error: {_describe_exception(e)}"
            ) from e
        if IS_KAGGLE_ENVIRONMENT and _gguf_failure_looks_like_disk(e, save_directory):
            raise RuntimeError(
                f"Unsloth: GGUF conversion failed in Kaggle environment.\n"
                f"This is likely due to the 20GB disk space limit.\n"
                f"Try saving to /tmp directory or use a smaller model.\n"
                f"Error: {_describe_exception(e)}"
            ) from e
        else:
            raise RuntimeError(f"Unsloth: GGUF conversion failed: {_describe_exception(e)}") from e
    finally:
        if staged_directory is not None:
            _drop_staged_checkpoint(staged_directory)
            save_directory = original_path

    modelfile_location = None
    ollama_success = False
    if all_file_locations:
        try:
            if is_vlm_update:
                modelfile = create_ollama_modelfile(tokenizer, base_model_name, ".")
            else:
                modelfile = create_ollama_modelfile(
                    tokenizer,
                    base_model_name,
                    os.path.basename(all_file_locations[0]),
                )
            if modelfile is not None:
                modelfile_location = os.path.join(gguf_directory, "Modelfile")
                with open(modelfile_location, "w", encoding = "utf-8") as file:
                    file.write(modelfile)
                ollama_success = True
        except Exception as e:
            print(f"Warning: Could not create Ollama modelfile: {e}")

    if fix_bos_token:
        logger.warning(
            "Unsloth: ##### The current model auto adds a BOS token.\n"
            "Unsloth: ##### We removed it in GGUF's chat template for you."
        )

    _exe = ".exe" if IS_WINDOWS else ""
    if IS_WINDOWS:
        _bin_dir = os.path.join(LLAMA_CPP_DEFAULT_DIR, "build", "bin", "Release")
    else:
        _bin_dir = LLAMA_CPP_DEFAULT_DIR

    if is_vlm_update:
        print("\n")
        print(
            f"Unsloth: example usage for Multimodal LLMs: {os.path.join(_bin_dir, 'llama-mtmd-cli' + _exe)} -m {all_file_locations[0]} --mmproj {all_file_locations[-1]}"
        )
        print("Unsloth: load image inside llama.cpp runner: /image test_image.jpg")
        print("Unsloth: Prompt model to describe the image")
    else:
        print(
            f'Unsloth: example usage for text only LLMs: {os.path.join(_bin_dir, "llama-cli" + _exe)} --model {all_file_locations[0]} -p "why is the sky blue?"'
        )

    if ollama_success:
        print(f"Unsloth: Saved Ollama Modelfile to {modelfile_location}")
        print(
            f"Unsloth: convert model to ollama format by running - ollama create model_name -f {modelfile_location}"
        )

    return {
        "save_directory": save_directory,
        "gguf_directory": gguf_directory,
        "gguf_files": all_file_locations,
        "modelfile_location": modelfile_location,
        "want_full_precision": want_full_precision,
        "is_vlm": is_vlm_update,
        "fix_bos_token": fix_bos_token,
    }


_LORA_ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")


def _move_aside_lora_adapter(save_directory):
    """Moves an adapter aside, never deletes it: a reload would apply it on top of the merged weights."""
    directory = os.fspath(save_directory)
    if not os.path.isfile(os.path.join(directory, "adapter_config.json")):
        return None
    target = os.path.join(directory, "lora_adapter_before_merge")
    suffix = 1
    while os.path.lexists(target):
        suffix += 1
        target = os.path.join(directory, f"lora_adapter_before_merge_{suffix}")
    os.makedirs(target)
    from ._fp8_adapter import ADAPTER_BASE_RECORD
    from ._gguf_load import ADAPTER_GGUF_RECORD

    moved = []
    for name in _LORA_ADAPTER_FILES + (
        ADAPTER_GGUF_RECORD,
        ADAPTER_BASE_RECORD,
        "unsloth_lora_init.json",
        "frozen_tables.json",
        "mtp_head.safetensors",
        "mtp_head.json",
    ):
        source = os.path.join(directory, name)
        if os.path.isfile(source):
            os.replace(source, os.path.join(target, name))
            moved.append(name)
    print(
        f"Unsloth: {directory} held a LoRA adapter ({', '.join(moved)}), which a reload would apply on top of the "
        f"merged weights. Moved it to {target}."
    )
    calls = _MOVED_ADAPTERS.get()
    if calls is not None:
        calls.append((directory, target, moved, _weight_files(directory)))
    return target


def _refuse_merged_deepseek_v41(model, unless_packed = False):
    from .models.deepseek_v41.lora_gguf import (
        is_deepseek_v41_config,
        refuse_merged_deepseek_v41_gguf,
    )

    if not is_deepseek_v41_config(getattr(model, "config", None)):
        return
    if unless_packed:
        from .models.gguf_packed import is_gguf_packed_model
        if is_gguf_packed_model(model):
            return
    refuse_merged_deepseek_v41_gguf(model)


def _stream_merged_gguf_export(
    model,
    tokenizer,
    save_directory,
    quantization_method,
    imatrix_file,
    first_conversion,
    model_name,
    base_model_name,
):
    from unsloth.models.gguf_packed import is_gguf_packed_model

    if not is_gguf_packed_model(model):
        return None
    from unsloth.models.gguf_stream_merge import (
        StreamMergeFallback,
        plan_stream_merge,
        write_stream_merged_gguf,
    )

    try:
        plan, reason = plan_stream_merge(
            model,
            tokenizer,
            quantization_method,
            imatrix_file = imatrix_file,
            first_conversion = first_conversion,
        )
    except StreamMergeFallback as error:
        plan, reason = None, str(error)
    if plan is None:
        print(f"Unsloth: merging the packed GGUF base through a 16-bit copy ({reason}).")
        return None
    gguf_directory = _gguf_output_directory(save_directory)
    os.makedirs(gguf_directory, exist_ok = True)
    output = os.path.join(gguf_directory, f"{model_name}.{plan['method'].upper()}.gguf")
    partial = _partial_gguf_path(output)
    fix_bos_token, chat_template = _gguf_chat_template(tokenizer)
    added = plan["added_bytes"]
    how = (
        "written back in their own types"
        if added is None
        else f"kept in 16 bit so no training is rounded away, {added / 1e9:.1f} GB more"
    )
    print(
        f"Unsloth: merging the LoRA into {os.path.basename(plan['layout']['path'])} GGUF to GGUF "
        f"({len(plan['targets'])} tensors {how}, the rest copied)..."
    )
    try:
        write_stream_merged_gguf(
            plan,
            partial,
            chat_template = chat_template,
        )
    except StreamMergeFallback as error:
        _remove_if_exists(partial)
        print(f"Unsloth: merging the packed GGUF base through a 16-bit copy ({error}).")
        return None
    except BaseException:
        _remove_if_exists(partial)
        raise
    _place_gguf_output(partial, output)
    os.makedirs(save_directory, exist_ok = True)
    # No weights are written here, so an earlier export's checkpoint would disagree with the new GGUF.
    import glob as _glob
    from unsloth.models.gguf_packed import _CHECKPOINT_FILES

    for pattern in _CHECKPOINT_FILES:
        for stale in _glob.glob(os.path.join(_glob.escape(str(save_directory)), pattern)):
            _remove_if_exists(stale)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    config = base.config.to_dict()
    config.pop("quantization_config", None)
    config.pop("unsloth_gguf_packed", None)
    with open(os.path.join(save_directory, "config.json"), "w", encoding = "utf-8") as f:
        json.dump(config, f, indent = 2, default = str)
    if tokenizer is not None:
        tokenizer.save_pretrained(save_directory)
    modelfile_location = None
    try:
        modelfile = create_ollama_modelfile(tokenizer, base_model_name, os.path.basename(output))
        if modelfile is not None:
            modelfile_location = os.path.join(gguf_directory, "Modelfile")
            with open(modelfile_location, "w", encoding = "utf-8") as file:
                file.write(modelfile)
            print(f"Unsloth: Saved Ollama Modelfile to {modelfile_location}")
    except Exception as e:
        print(f"Warning: Could not create Ollama modelfile: {e}")
    print(f"Unsloth: Saved {output}")
    note = _stream_merge_note(model, plan)
    if note:
        print(note)
    return {
        "save_directory": save_directory,
        "gguf_directory": gguf_directory,
        "gguf_files": [output],
        "modelfile_location": modelfile_location,
        "want_full_precision": plan["method"] in ("f16", "bf16", "f32"),
        "is_vlm": False,
        "fix_bos_token": fix_bos_token,
    }


def _gguf_chat_template(tokenizer):
    """Returns (whether a BOS was removed, the converter's template or None); the tokenizer is left unchanged."""
    from .tokenizer_utils import _tokenizer_objects

    old_chat_templates = [
        (obj, getattr(obj, "chat_template", None)) for obj in _tokenizer_objects(tokenizer)
    ]
    try:
        fix_bos_token, _ = fix_tokenizer_bos_token(tokenizer)
        chat_template = getattr(tokenizer, "chat_template", None)
    finally:
        for owner, template in old_chat_templates:
            if getattr(owner, "chat_template", None) != template:
                owner.chat_template = template
    return fix_bos_token, chat_template if isinstance(chat_template, str) else None


def _stream_merge_note(model, plan):
    from unsloth.models.lora_rounding import keep_lora_enabled

    if plan["added_bytes"] is not None:
        return None
    if not keep_lora_enabled():
        return _packed_gguf_requant_note(model, [plan["method"]], same_types = True)
    if not any(info["type"] in (2, 3, 10, 11, 12) for info, *_ in plan["targets"]):
        return None
    return (
        "Unsloth: the LoRA is now part of 4-bit or smaller weights, which keeps most of its effect. For all of it, "
        'export the adapter with save_pretrained_gguf(..., save_method = "lora") and run llama.cpp with your '
        "original GGUF and --lora <that file>."
    )


def _checkpoint_files(directory):
    """path -> identity of the model weights and their index, which every merge into `directory` replaces."""
    import glob
    from unsloth.models.gguf_packed import _CHECKPOINT_FILES

    found = {}
    for pattern in _CHECKPOINT_FILES:
        for path in glob.glob(os.path.join(glob.escape(str(directory)), pattern)):
            with suppress(OSError):
                stat = os.stat(path)
                found[path] = stat.st_ino, stat.st_size, stat.st_mtime_ns
    return found


def _remove_if_exists(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


_GGUF_16BIT = ("bf16", "f16", "f32")
# Quantizations coarse enough to lose a LoRA whatever the type of the base.
_COARSE_GGUF_QUANT = re.compile(r"^(ud-)?(i?q[1-5]|tq|mxfp4|nvfp4|quantized$)")


def _gguf_requant_step(model, quantization_methods):
    if not getattr(model, "peft_config", None):
        return None
    from unsloth.models.gguf_packed import is_gguf_dense_load, is_gguf_packed_model
    from unsloth.models.lora_rounding import keep_lora_enabled

    if not keep_lora_enabled() or not (is_gguf_packed_model(model) or is_gguf_dense_load(model)):
        return None
    if any(_COARSE_GGUF_QUANT.match(m) for m in quantization_methods):
        return math.inf
    if any(m in _GGUF_16BIT for m in quantization_methods):
        return None
    # Mean step as a share of the RMS: Q8_0 0.03, Q6_K 0.07, Q5 0.15, Q4 0.28. Finer formats keep coarser grids.
    return max((0.2 if m == "q6_k" else 0.04 for m in quantization_methods), default = None)


def _split_requant_methods(model, quantization_method):
    from unsloth.models.gguf_stream_merge import _normalized_methods

    methods = _normalized_methods(quantization_method)
    if _gguf_requant_step(model, methods) != math.inf:
        return [], methods
    exact = [m for m in methods if m in _GGUF_16BIT or m == "q8_0"]
    return [m for m in methods if m not in exact], exact


def _gguf_requant_kept_note(quantization_methods):
    coarse = [m for m in quantization_methods if _COARSE_GGUF_QUANT.match(m)]
    if not coarse:
        return None
    return (
        "Unsloth: this model was trained on GGUF weights, and quantizing those again would round the LoRA away. "
        f"Unsloth rounds it by chance onto their grid first, so {', '.join(coarse)} keeps it "
        "(UNSLOTH_MERGE_ROUNDING=nearest turns this off)."
    )


def _gguf_requant_split_note(rounded, exact):
    return (
        f"Unsloth: {', '.join(exact) or 'the 16-bit merge'} comes from the exact merge and {', '.join(rounded)} from "
        "one with the LoRA rounded onto the grid of the GGUF, so this export merges and converts twice. Its peak of "
        f"disk use grows by the size of the {', '.join(rounded)} files."
    )


def _packed_gguf_requant_note(
    model,
    quantization_methods,
    same_types = False,
):
    """Warns when a nearest-rounding export of a packed-GGUF LoRA may round small updates back to the base weight."""
    if not getattr(model, "peft_config", None):
        return None
    from unsloth.models.gguf_packed import is_gguf_dense_load, is_gguf_packed_model

    if not is_gguf_packed_model(model) and not is_gguf_dense_load(model):
        return None
    of_the_base = {"q8_0": 8, "fast_quantized": 8, "q6_k": 14}
    base_types = set()
    for m in model.modules():
        base = (
            m.get_base_layer() if hasattr(m, "get_base_layer") else getattr(m, "base_layer", None)
        )
        if getattr(base, "ggml_type", None) is not None:
            base_types.add(base.ggml_type)
        param = getattr(base, getattr(m, "parameter_name", "") or "", None)
        if getattr(param, "packed_format", None) == "gguf":
            from unsloth.models.gguf_packed import _stack_types
            base_types.update(_stack_types(param.ggml_type))

    def loses(method):
        if same_types:
            return method not in ("f16", "bf16", "f32")
        return bool(_COARSE_GGUF_QUANT.match(method)) or of_the_base.get(method, -1) in base_types

    lossy = [m for m in quantization_methods if loses(m)]
    if not lossy:
        return None
    keeps = '"bf16"' if same_types or loses("q8_0") else '"q8_0" or "bf16"'
    return (
        f"Unsloth: this model was trained on GGUF weights. Quantizing its merge to {', '.join(lossy)} can "
        "round the LoRA away, so test the file before using it. To keep the LoRA, export the adapter with "
        'save_pretrained_gguf(..., save_method = "lora") and run llama.cpp with your original GGUF and '
        f"--lora <that file>, or use quantization_method = {keeps}."
    )


_DISK_FULL_PATTERNS = (
    "no space left on device",
    "not enough free space",
    "disk quota exceeded",
    "errno 28",
    "insufficient disk",
    "write failed: no space",
)

# Below this free space, a failed conversion is plausibly about disk; above it, blaming disk misleads the user.
_DISK_HEADROOM_BYTES = 2 * 1024**3

# A shell reports a SIGKILLed child as exit status 137 (128 + 9), with no signal named.
_OOM_KILL_PATTERNS = (
    "sigkill",
    "exit status 137",
    "exit code 137",
    "exited with code 137",
    "exited with code -9",
)


def _iter_exception_chain(exc, max_links = 10):
    """Layers re-raise as a plain RuntimeError, so `returncode` survives only on the chained exceptions."""
    seen = set()
    queue = [exc]
    while queue and len(seen) < max_links:
        current = queue.pop(0)
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        queue.append(getattr(current, "__cause__", None))
        queue.append(getattr(current, "__context__", None))


def _gguf_child_was_oom_killed(exc):
    """The converter holds tensors in host RAM, so a SIGKILL almost always means the OOM killer."""
    for error in _iter_exception_chain(exc):
        if getattr(error, "returncode", None) in (-9, 137):
            return True
        text = f"{error}".lower()
        if any(pattern in text for pattern in _OOM_KILL_PATTERNS):
            return True
    return False


def _gguf_failure_looks_like_disk(
    exc,
    save_directory = None,
    needed_bytes = None,
    partial_output = None,
):
    text = f"{type(exc).__name__}: {exc}".lower()
    if any(p in text for p in _DISK_FULL_PATTERNS):
        return True
    if getattr(exc, "errno", None) == 28:
        return True
    # The output directory holds the file, so it decides; the working directory is only a fallback.
    threshold = needed_bytes if needed_bytes and needed_bytes > 0 else _DISK_HEADROOM_BYTES
    written, written_device = 0, None
    if partial_output:
        try:
            written = os.stat(partial_output).st_size
            # The folder's: on the overlay disk of a container a file can report another device.
            written_device = os.stat(os.path.dirname(os.path.abspath(partial_output))).st_dev
        except OSError:
            written = 0
    for path in (save_directory, os.getcwd()):
        if not path:
            continue
        try:
            free = shutil.disk_usage(path).free
        except OSError:
            continue
        if written:
            # Only on the filesystem holding the partial file: bytes on one device are not room on another.
            try:
                if os.stat(path).st_dev == written_device:
                    free += written
            except OSError:
                pass
        return free < threshold
    return False


# Full-precision types; quantized type names carry their nominal width as the leading digit.
_GGUF_BITS_PER_WEIGHT = {"f32": 32.0, "f16": 16.0, "bf16": 16.0}

# k- and i-quants also store block scales and mins, so a type is wider than its name says.
_QUANT_OVERHEAD_BITS = 1.5

_QUANT_NOMINAL_BITS = re.compile(r"^i?q(\d+)")


def _gguf_type_bits(dtype):
    name = str(dtype).lower()
    if name in _GGUF_BITS_PER_WEIGHT:
        return _GGUF_BITS_PER_WEIGHT[name]
    nominal = _QUANT_NOMINAL_BITS.match(name)
    return float(nominal.group(1)) if nominal else None


def _gguf_output_size_ratio(
    quant_method,
    first_conversion,
    upper_bound = True,
):
    """Output size / base GGUF size. Disk diagnosis uses upper_bound=False: over-counting would blame a full disk."""
    base = _gguf_type_bits(first_conversion) or 16.0
    target = _gguf_type_bits(quant_method)
    if target is None:
        # Unknown type: charge a whole copy of the base, or return None when no upper bound is wanted.
        return 1.0 if upper_bound else None
    if upper_bound and str(quant_method).lower() not in _GGUF_BITS_PER_WEIGHT:
        target += _QUANT_OVERHEAD_BITS
    return target / base


# Matches are deleted permanently, so list only the safetensors names a merge is written under.
_MERGE_WEIGHT_NAME = re.compile(r"^(model|consolidated)(-\d{5}-of-\d{5})?\.safetensors$")
# Safetensors only: a pytorch_model.bin.index.json belongs to an earlier save and must not be deleted.
_WEIGHT_INDEX_NAMES = ("model.safetensors.index.json",)
# Too wide to use alone: apply it only to names an index already listed.
_INDEX_SHARD_NAME = re.compile(r"^(?P<stem>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})\.safetensors$")


def _merge_weight_files(model_directory, names):
    """Never match by extension alone: the directory may hold the user's optimizer.pt or training_args.bin."""
    indexed, spent_indexes = set(), set()
    for index_name in _WEIGHT_INDEX_NAMES:
        if index_name not in names:
            continue
        try:
            with open(os.path.join(model_directory, index_name), encoding = "utf-8") as index_file:
                weight_map = json.load(index_file).get("weight_map") or {}
            listed = {os.path.split(str(shard))[-1] for shard in weight_map.values()}
        except (OSError, ValueError, AttributeError):
            continue
        if _is_one_whole_shard_set(listed, names):
            indexed.update(listed)
            # A leftover index would point at deleted files and count as preexisting in the next export.
            spent_indexes.add(index_name)
    return sorted(
        n for n in names if n in indexed or n in spent_indexes or _MERGE_WEIGHT_NAME.match(n)
    )


def _is_one_whole_shard_set(listed, names):
    """Guards deletion: a stale index from an earlier save must not hand its files to the cleanup."""
    if not listed:
        return False
    stems, totals = set(), set()
    for name in listed:
        shard = _INDEX_SHARD_NAME.match(name)
        if shard is None:
            return False
        stems.add(shard.group("stem"))
        totals.add(shard.group("total"))
    if len(stems) != 1 or len(totals) != 1:
        return False
    # "of-000NN" states the shard count, so a listing of another length is not a whole set.
    if len(listed) != int(totals.pop()):
        return False
    return listed <= set(names)


def _free_merge_if_disk_is_tight(
    model_directory,
    gguf_directory,
    initial_files,
    quant_methods = (),
    first_conversion = None,
    merge_is_disposable = False,
    preexisting_weights = None,
):
    """Free the 16-bit merge if quants will not fit; merge_is_disposable only if this export wrote it as a throwaway."""
    if not merge_is_disposable:
        return 0
    # Without a snapshot of the preexisting files, delete nothing: a wrong guess is permanent.
    if preexisting_weights is None:
        return 0
    if not model_directory or not os.path.isdir(model_directory):
        return 0
    quant_methods = list(quant_methods)
    if not quant_methods:
        return 0
    try:
        # llama-quantize copies the projector, so exclude it from the size estimate.
        base_bytes = sum(
            os.path.getsize(f)
            for f in initial_files
            if os.path.isfile(f) and "-mmproj" not in os.path.basename(f).lower()
        )
    except OSError:
        return 0
    if base_bytes <= 0:
        return 0

    target_directory = gguf_directory or model_directory
    # Freeing bytes on one filesystem does not help a pass writing to another.
    try:
        if os.stat(model_directory).st_dev != os.stat(target_directory).st_dev:
            return 0
    except OSError:
        return 0

    # Every output stays on disk, so sizes add up; overestimate, since underestimating costs the export.
    needed = (
        base_bytes * sum(_gguf_output_size_ratio(m, first_conversion) for m in quant_methods)
        + _DISK_HEADROOM_BYTES
    )
    try:
        free = shutil.disk_usage(target_directory).free
    except OSError:
        return 0
    if free >= needed:
        return 0

    weights = []
    try:
        names = os.listdir(model_directory)
    except OSError:
        return 0
    # Anything already here is the caller's, whatever its name, and must not be deleted.
    names = [name for name in names if name not in preexisting_weights]
    for name in _merge_weight_files(model_directory, names):
        path = os.path.join(model_directory, name)
        if os.path.isfile(path):
            weights.append(path)
    freed = 0
    for path in weights:
        try:
            size = os.path.getsize(path)
            os.remove(path)
            freed += size
        except OSError:
            continue
    if freed:
        print(
            f"Unsloth: Freed {freed / 1024**3:.1f}GB of intermediate 16-bit "
            f"weights from {model_directory} so the quantization has room "
            f"({free / 1024**3:.1f}GB free, about "
            f"{needed / 1024**3:.1f}GB needed). The GGUF files are already "
            f"written and do not need them."
        )
    return freed


def _is_fsdp1(model):
    try:  # FSDP1 state dict hooks all-gather on every rank
        from torch.distributed.fsdp import FullyShardedDataParallel
        return isinstance(model, torch.nn.Module) and any(
            isinstance(m, FullyShardedDataParallel) for m in model.modules()
        )
    except Exception:
        return False


def _inkling2_writer_saves(model):
    """Whether merged_16bit uses `save_inkling2_merged_16bit`; packed GGUF has no checkpoint to reread."""
    if not is_inkling2_config(getattr(model, "config", None)):
        return False
    from unsloth.models.gguf_packed import is_gguf_packed_model

    if is_gguf_packed_model(model):
        return False
    if base_changed_since_load(model, merge_writes_layers = False):
        raise RuntimeError(
            "Unsloth: this Inkling 2 export reads the original checkpoint, but the base changed since it was loaded. "
            "Nothing was written. Call `model.merge_and_unload()`, then `save_pretrained_merged` on what it returns."
        )
    return True


def _defer_to_main_process(is_main_process, model = None):
    """Non-main ranks skip the export, except inside an FSDP2 gather or for FSDP1, whose state dict all ranks join."""
    if is_main_process or (model is not None and _is_fsdp1(model)):
        return False
    from .models.fsdp2_save import fsdp2_gather_active

    return not fsdp2_gather_active()


def _open_gguf_repo(
    model, repo_id, quantization_method, imatrix_file, private, token, create_pr, revision
):
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError
    from unsloth.models.gguf_packed import is_gguf_packed_model

    # The export checks this too, but a misspelled type should not create a repo first.
    if not _is_gpt_oss(model) and not is_gguf_packed_model(model):
        _check_gguf_quantization_methods(quantization_method, imatrix_file)
    try:
        api = HfApi(token = token)
        if "/" not in repo_id:
            repo_id = f"{api.whoami()['name']}/{repo_id}"
        api.create_repo(
            repo_id = repo_id,
            repo_type = "model",
            private = private,
            exist_ok = True,
        )
        _refuse_private_push_to_public_repo(repo_id, private, api = api)
        if revision is not None and not revision.startswith("refs/pr/"):
            try:
                api.create_branch(
                    repo_id = repo_id, repo_type = "model", branch = revision, exist_ok = True
                )
            except HfHubHTTPError as error:
                if not create_pr or error.response.status_code != 403:
                    raise
    except Exception as e:
        raise RuntimeError(f"Failed to upload to Hugging Face Hub: {_describe_exception(e)}") from e
    _drop_kept_upload(repo_id)
    return api, repo_id


class _AskedOnce:
    def __init__(self, api, revision):
        self.api, self.revision, self.files = api, revision, None

    def repo_info(self, **kwargs):
        try:
            info = self.api.repo_info(revision = self.revision, **kwargs)
        except Exception:
            if self.revision is None:
                raise
            return self.api.repo_info(**kwargs)
        self.files = getattr(info, "siblings", None)
        return info

    def file_exists(self, repo_id, name, **kwargs):
        if self.files is None:
            return self.api.file_exists(repo_id, name, **kwargs)
        return any(file.rfilename == name for file in self.files)


@_model_parallel_refuses_save("push_to_hub_gguf")
@_ddp_export_once("push_to_hub_gguf")
@_fsdp2_export_on_rank0("push_to_hub_gguf", adapter_only = _gguf_lora_only)
def unsloth_push_to_hub_gguf(
    self,
    repo_id: str,
    tokenizer = None,
    quantization_method = "fast_quantized",
    first_conversion: str = None,
    use_temp_dir: Optional[bool] = None,
    commit_message: Optional[str] = "Trained with Unsloth",
    private: Optional[bool] = None,
    token: Union[bool, str, None] = None,
    max_shard_size: Union[int, str, None] = "5GB",
    create_pr: bool = False,
    safe_serialization: bool = True,
    revision: str = None,
    commit_description: str = "Upload model trained with Unsloth 2x faster",
    tags: Optional[List[str]] = None,
    temporary_location: str = "_unsloth_temporary_saved_buffers",
    maximum_memory_usage: float = 0.85,
    datasets: Optional[List[str]] = None,
    save_method: str = None,
    imatrix_file = None,
    is_main_process: bool = True,
):
    """Convert to GGUF and push to the Hub. imatrix_file: None, a path, or True to download; IQ quants require it."""
    raise_if_merging_mistral_format_view(self, "gguf")  # the converter would read Mistral names
    raise_if_merging_inkling2(self, "gguf")
    raise_if_merging_nemochonk(self, "lora" if str(save_method).lower() == "lora" else "gguf")
    _assert_export_target_is_not_base_with_lora_layers(self)
    if tokenizer is None:
        raise ValueError("Unsloth: Saving to GGUF must have a tokenizer.")
    if _defer_to_main_process(is_main_process):
        return None

    if save_method is not None and str(save_method).lower() == "lora":
        _outtype = _lora_gguf_outtype(quantization_method)
        return _unsloth_save_lora_gguf(
            self,
            tokenizer,
            repo_id,
            outtype = _outtype,
            push_to_hub = True,
            token = token,
            private = private,
            commit_message = commit_message,
            commit_description = commit_description,
            create_pr = create_pr,
            revision = revision,
        )

    api, full_repo_id = _open_gguf_repo(
        self, repo_id, quantization_method, imatrix_file, private, token, create_pr, revision
    )
    model_name = repo_id.split("/")[-1] if "/" in repo_id else repo_id

    if use_temp_dir or use_temp_dir is None:
        temp_dir = tempfile.mkdtemp(prefix = "unsloth_gguf_", dir = _temporary_merge_parent())
        save_directory = os.path.join(temp_dir, gguf_folder_name(model_name))
        cleanup_temp = True
    else:
        save_directory = model_name
        cleanup_temp = False

    print(f"Unsloth: Converting model to GGUF format...")

    try:
        if cleanup_temp:
            os.mkdir(save_directory)
        result = unsloth_save_pretrained_gguf(
            self = self,
            save_directory = save_directory,
            tokenizer = tokenizer,
            quantization_method = quantization_method,
            first_conversion = first_conversion,
            push_to_hub = False,
            token = token,  # forwarded so imatrix_file=True can read a gated/private upstream
            is_main_process = is_main_process,
            max_shard_size = max_shard_size,
            safe_serialization = safe_serialization,
            temporary_location = temporary_location,
            maximum_memory_usage = maximum_memory_usage,
            imatrix_file = imatrix_file,
        )

        all_file_locations = result["gguf_files"]
        modelfile_location = result["modelfile_location"]
        want_full_precision = result["want_full_precision"]
        is_vlm = result["is_vlm"]
        fix_bos_token = result["fix_bos_token"]
        actual_save_directory = result["save_directory"]

    except BaseException as e:
        if cleanup_temp:
            shutil.rmtree(temp_dir, ignore_errors = True)
        if not isinstance(e, Exception):
            raise
        raise RuntimeError(f"Failed to convert model to GGUF: {_describe_exception(e)}") from e

    print("Unsloth: Uploading GGUF to Huggingface Hub...")

    operations, refused = [], bool(private)
    try:
        from huggingface_hub import CommitOperationAdd

        for file_location in all_file_locations:
            original_name = os.path.basename(file_location)
            if cleanup_temp:
                proper_name = original_name
            else:
                proper_name = original_name.replace(os.path.basename(save_directory), model_name)
            operations.append(
                CommitOperationAdd(path_in_repo = proper_name, path_or_fileobj = file_location)
            )

        config_path = os.path.join(actual_save_directory, "config.json")
        if os.path.exists(config_path):
            operations.append(
                CommitOperationAdd(path_in_repo = "config.json", path_or_fileobj = config_path)
            )

        if modelfile_location and os.path.exists(modelfile_location):
            operations.append(
                CommitOperationAdd(path_in_repo = "Modelfile", path_or_fileobj = modelfile_location)
            )

        if isinstance(datasets, str):
            datasets = [datasets]
        # In the README so it lands in the same commit, not a second one on main.
        datasets_yaml = "".join(f"- {json.dumps(d)}\n" for d in datasets or [])
        if datasets_yaml:
            datasets_yaml = "datasets:\n" + datasets_yaml
        if isinstance(tags, str):
            tags = [tags]
        # HfApi has no add_tags: tags reach the Hub only through the card.
        card_tags = ["gguf", "llama.cpp", "llama-cpp", "unsloth"]
        if is_vlm:
            card_tags.append("vision-language-model")
        tags_yaml = "".join(
            f"- {json.dumps(t)}\n" for t in dict.fromkeys(card_tags + list(tags or []))
        )
        readme_content = f"""---
tags:
{tags_yaml}{datasets_yaml}---

# {repo_id.split("/")[-1]} : GGUF

This model was finetuned and converted to GGUF format using [Unsloth](https://github.com/unslothai/unsloth).

**Example usage**:
- For text only LLMs:    `llama-cli -hf {repo_id} --jinja`
- For multimodal models: `llama-mtmd-cli -hf {repo_id} --jinja`

## Available Model files:
"""
        for operation in operations[: len(all_file_locations)]:
            readme_content += f"- `{operation.path_in_repo}`\n"

        if is_vlm and modelfile_location:
            readme_content += "\n## ⚠️ Ollama Note for Vision Models\n"
            readme_content += "**Important:** Ollama currently does not support separate mmproj files for vision models.\n\n"
            readme_content += "To create an Ollama model from this vision model:\n"
            readme_content += "1. Place the `Modelfile` in the same directory as the finetuned bf16 merged model\n"
            readme_content += "3. Run: `ollama create model_name -f ./Modelfile`\n"
            readme_content += "   (Replace `model_name` with your desired name)\n\n"
            readme_content += "This will create a unified bf16 model that Ollama can use.\n"
        elif modelfile_location:
            readme_content += "\n## Ollama\n"
            readme_content += "An Ollama Modelfile is included for easy deployment.\n"

        if fix_bos_token:
            readme_content += "\n## Note\n"
            readme_content += (
                "The model's BOS token behavior was adjusted for GGUF compatibility.\n"
            )

        readme_content += (
            "This was trained 2x faster with [Unsloth](https://github.com/unslothai/unsloth)\n"
            '[<img src="https://raw.githubusercontent.com/unslothai/unsloth/main/images/unsloth%20made%20with%20love.png" width="200"/>](https://github.com/unslothai/unsloth)\n'
        )

        asked = _AskedOnce(api, revision) if private else api
        _refuse_private_push_to_public_repo(full_repo_id, private, api = asked)
        refused = False
        if _keep_hub_model_card(asked, full_repo_id, revision):
            readme_content = _hub_model_card_with(api, full_repo_id, revision, tags, datasets)
        # Uploaded from memory: the save directory may be the user's checkpoint, whose README must survive.
        if readme_content is not None:
            operations.append(
                CommitOperationAdd(
                    path_in_repo = "README.md", path_or_fileobj = readme_content.encode("utf-8")
                )
            )

        commit = api.create_commit(
            repo_id = full_repo_id,
            repo_type = "model",
            operations = operations,
            commit_message = (
                commit_message if commit_message is not None else "Trained with Unsloth"
            ),
            commit_description = commit_description,
            create_pr = create_pr,
            revision = revision,
        )

        destination = getattr(commit, "pr_url", None)
        if destination is None:
            from urllib.parse import quote
            destination = f"https://huggingface.co/{full_repo_id}"
            if create_pr:
                destination += "/discussions"
            elif revision is not None:
                destination += (
                    f"/discussions/{revision.rsplit('/', 1)[-1]}"
                    if revision.startswith("refs/pr/")
                    else f"/tree/{quote(revision, safe = '')}"
                )
        print(f"Unsloth: Successfully uploaded GGUF to {destination}")

    except Exception as e:
        if cleanup_temp:
            files = {item.path_in_repo: item.path_or_fileobj for item in operations}
            kept = _keep_failed_upload(
                full_repo_id,
                files,
                temp_dir,
                private,
                refused,
                revision = revision,
                create_pr = create_pr,
            )
        else:
            kept = f"Unsloth: The GGUF files are in {os.path.dirname(all_file_locations[0])}"
        raise RuntimeError(
            f"Failed to upload to Hugging Face Hub: {_describe_exception(e)}\n{kept}"
        ) from e

    finally:
        if cleanup_temp:
            print("Unsloth: Cleaning up temporary files...")
            shutil.rmtree(temp_dir, ignore_errors = True)

    return full_repo_id


@_model_parallel_refuses_save("save_lora_to_custom_dir")
def save_lora_to_custom_dir(model, tokenizer, save_directory):
    os.makedirs(save_directory, exist_ok = True)

    unsloth_save_model(
        model,
        tokenizer,
        save_directory = save_directory,
        save_method = "lora",
        push_to_hub = False,
    )


# Valid output float types for llama.cpp's convert_lora_to_gguf.py.
_LORA_GGUF_OUTTYPES = ("f32", "f16", "bf16", "q8_0", "auto")


def _lora_gguf_outtype(quantization_method):
    outtype = quantization_method
    if isinstance(outtype, (list, tuple)) and len(outtype) == 1:
        outtype = outtype[0]
    if isinstance(outtype, str):
        outtype = outtype.lower()
    if outtype in _LORA_GGUF_OUTTYPES:
        return outtype
    if outtype not in (None, "fast_quantized"):
        logger.warning_once(
            f"Unsloth: LoRA GGUF export does not support "
            f"quantization_method={quantization_method!r}; using outtype 'f16'. "
            f"Valid LoRA outtypes: {_LORA_GGUF_OUTTYPES}."
        )
    return "f16"


# get_token() reads only the first two; HF_OIDC_* mint a token ahead of HF_TOKEN (hub >= 1.19); rest third-party.
_HF_TOKEN_ENV_KEYS = (
    "HF_TOKEN",
    "HF_HUB_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
    "HUGGINGFACEHUB_API_TOKEN",
    "HF_OIDC_RESOURCE",
    "HF_OIDC_ID_TOKEN",
)


def _clean_save_token(token):
    """Blank becomes None, since it would send an empty Bearer header; False stays, as it forces anonymous access."""
    if token is False or token is True:
        return token
    if isinstance(token, str):
        return token.strip() or None
    return token


def _apply_token_to_child_env(env, token, *, explicit):
    """Denying a token means scrubbing the child env; only an explicit one may clear HF_HUB_DISABLE_IMPLICIT_TOKEN."""
    if token is False:
        for key in _HF_TOKEN_ENV_KEYS:
            env.pop(key, None)
        # The flag blocks the header; this blocks the read.
        env["HF_TOKEN_PATH"] = os.devnull
        env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        return
    if not (isinstance(token, str) and token):
        return
    if not explicit:
        env["HF_TOKEN"] = token
        env["HUGGING_FACE_HUB_TOKEN"] = token
        return
    # Scrub first, or an alias keeps our token and the child holds two.
    for key in _HF_TOKEN_ENV_KEYS:
        env.pop(key, None)
    env["HF_TOKEN"] = token
    env["HUGGING_FACE_HUB_TOKEN"] = token
    # An inherited =1 would make the child ignore what we just granted.
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "0"


def _base_config_dir(repo_id, token = None):
    """Temporary dir with only `repo_id`'s config.json (all convert_lora_to_gguf.py --base reads), else None."""
    import tempfile

    try:
        from huggingface_hub import hf_hub_download

        # The live cache, not huggingface_hub's frozen constant, which misses a runtime redirect (#6890).
        try:
            from unsloth_zoo.hf_cache import _active_caches
            cache_dir = _active_caches()[1]
        except Exception:
            cache_dir = None
        config = hf_hub_download(
            repo_id,
            "config.json",
            cache_dir = str(cache_dir) if cache_dir is not None else None,
            token = token,
        )
    except Exception:
        return None
    directory = tempfile.mkdtemp(prefix = "unsloth-lora-gguf-base-")
    shutil.copyfile(config, os.path.join(directory, "config.json"))
    return directory


def _local_base_config_dir(folder):
    """Drops quantization_config: the LoRA applies to the 16-bit weights the checkpoint was quantized from."""
    import json
    import tempfile

    with open(os.path.join(folder, "config.json"), encoding = "utf-8") as f:
        config = json.load(f)
    config.pop("quantization_config", None)
    if isinstance(config.get("text_config"), dict):
        config["text_config"].pop("quantization_config", None)
    directory = tempfile.mkdtemp(prefix = "unsloth-lora-gguf-base-")
    with open(os.path.join(directory, "config.json"), "w", encoding = "utf-8") as f:
        json.dump(config, f, indent = 2, ensure_ascii = False)
    return directory


def _live_base_config_dir(model):
    """Temporary dir with the loaded model's config.json without quantization (for GGUF bases), or None."""
    import json
    import tempfile

    try:
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        config = base.config.to_dict()
    except Exception:
        return None
    config.pop("quantization_config", None)
    if isinstance(config.get("text_config"), dict):
        config["text_config"].pop("quantization_config", None)
    if not config.get("architectures"):
        config["architectures"] = [type(base).__name__]
    for part in (config, config.get("text_config")):
        if (
            isinstance(part, dict)
            and str(part.get("model_type", "")).startswith("inkling2_loop")
            and "loop_config" not in part
            and "loop_layer_index_start" in part
        ):
            # llama.cpp's converter reads `loop_config`; transformers keeps flat loop_* fields and no variable loops.
            part["loop_config"] = {
                "core_start": part["loop_layer_index_start"],
                "core_end": part["loop_layer_index_end"],
                "num_passes": part["loop_num_passes"],
                "gate_rank": part["loop_gate_rank"],
                "is_varloop": False,
            }
    directory = tempfile.mkdtemp(prefix = "unsloth-lora-gguf-base-")
    with open(os.path.join(directory, "config.json"), "w", encoding = "utf-8") as f:
        json.dump(config, f, indent = 2, ensure_ascii = False, default = str)
    return directory


def _converter_base_config(base, temp_dir):
    """Returns (base, temp_dir); a temporary copy if llama.cpp needs another config (text-only, Qwen MTP, Hy4)."""
    import json
    import tempfile

    with open(os.path.join(base, "config.json"), encoding = "utf-8") as f:
        original = json.load(f)
    config = _converter_text_only_config(original) or original
    if config.get("model_type") == "hy_v4":
        # These keys make the converter demand DSA indexer weights; an unknown model_type stops AutoConfig refilling them.
        config = {k: v for k, v in config.items() if k not in ("indexer_types", "layer_types")}
        config["model_type"] = "hy_v4_lora_base"
    text = config.get("text_config")
    text = text if isinstance(text, dict) else config
    needs_mtp = str(text.get("model_type") or config.get("model_type")).startswith(
        ("qwen3_5", "qwen3_next", "qwen4_exp", "qwen4_moe")
    ) and not {**config, **text}.get("mtp_num_hidden_layers")
    if config is original and not needs_mtp:
        return base, temp_dir
    if needs_mtp:
        text["mtp_num_hidden_layers"] = 1
    temp_dir = temp_dir or tempfile.mkdtemp(prefix = "unsloth-lora-gguf-base-")
    with open(os.path.join(temp_dir, "config.json"), "w", encoding = "utf-8") as f:
        json.dump(config, f, indent = 2, ensure_ascii = False)
    return temp_dir, temp_dir


def _lora_base_model_id(model):
    """Prefers the active adapter's recorded base model, the authoritative source, over the model config."""
    base = None
    peft_config = getattr(model, "peft_config", None)
    if isinstance(peft_config, dict) and peft_config:
        adapter = getattr(model, "active_adapter", None)
        if callable(adapter):
            try:
                adapter = adapter()
            except Exception:
                adapter = None
        if isinstance(adapter, (list, tuple)):
            adapter = adapter[0] if adapter else None
        cfg = (
            peft_config.get(adapter) if adapter in peft_config else next(iter(peft_config.values()))
        )
        base = getattr(cfg, "base_model_name_or_path", None)
    if not base:
        base = getattr(getattr(model, "config", None), "_name_or_path", None)
    from ._fp8_adapter import original_model_name

    return os.fspath(original_model_name(model, base)) if base else ""


# The .gguf_file suffix keeps the Hub from listing the imatrix as a model; it is renamed locally.
_IMATRIX_UPSTREAM_NAMES = ("imatrix_unsloth.dat", "imatrix_unsloth.gguf_file")


def _gguf_repo_candidates(model):
    candidates = []
    raw_names = [
        _lora_base_model_id(model),
        getattr(getattr(model, "config", None), "_name_or_path", None),
    ]
    for raw in raw_names:
        if not raw:
            continue
        name = os.fspath(raw)
        if os.path.isdir(name):
            continue  # a local checkpoint has no upstream GGUF repo
        try:
            name = get_16bit_model_name(name)
        except Exception:
            pass
        if not name:
            continue
        # The upstream imatrix lives in unsloth/<base>-GGUF, so any org maps onto unsloth; a -GGUF id is kept as is.
        repo = name if name.endswith("-GGUF") else f"unsloth/{name.split('/')[-1]}-GGUF"
        if repo not in candidates:
            candidates.append(repo)
    return candidates


def _materialize_imatrix(path, dest_dir):
    """Copy the imatrix, since the HF cache must never be mutated."""
    os.makedirs(dest_dir, exist_ok = True)
    base = os.path.basename(path)
    if base.endswith(".gguf_file"):
        base = base[: -len(".gguf_file")] + ".gguf"
    local = os.path.join(dest_dir, base)
    shutil.copyfile(path, local)
    return local


def _resolve_imatrix_file(model, imatrix_file, token, dest_dir):
    """Local imatrix path or None; True downloads the upstream unsloth/<base>-GGUF imatrix."""
    if imatrix_file is None or imatrix_file is False:
        return None

    if imatrix_file is not True and isinstance(imatrix_file, (str, os.PathLike)):
        path = os.path.expanduser(os.fspath(imatrix_file))
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Unsloth: imatrix_file '{path}' does not exist.")
        return _materialize_imatrix(path, dest_dir) if path.endswith(".gguf_file") else path

    if imatrix_file is not True:
        raise TypeError(
            "Unsloth: imatrix_file must be None, a path string, or True "
            f"(got {type(imatrix_file).__name__})."
        )

    from huggingface_hub import hf_hub_download

    # Do not pre-resolve: an ambient token would look explicit and bypass HF_HUB_DISABLE_IMPLICIT_TOKEN.
    token = _clean_save_token(token)
    api = HfApi(token = token)
    repos = _gguf_repo_candidates(model)
    for repo in repos:
        try:
            files = set(api.list_repo_files(repo))
        except Exception:
            continue
        for name in _IMATRIX_UPSTREAM_NAMES:
            if name in files:
                downloaded = hf_hub_download(repo_id = repo, filename = name, token = token)
                local = _materialize_imatrix(downloaded, dest_dir)
                print(f"Unsloth: Using imatrix '{name}' from '{repo}' -> '{local}'")
                return local
    raise RuntimeError(
        "Unsloth: imatrix_file=True but no upstream Unsloth imatrix was found.\n"
        f"  Searched repos: {repos or '(none derived from the base model)'}\n"
        f"  Searched files: {list(_IMATRIX_UPSTREAM_NAMES)}\n"
        "Pass imatrix_file='/path/to/imatrix.(dat|gguf)' to use your own."
    )


def _lora_target_parameters(model) -> list:
    names = set()
    for config in (getattr(model, "peft_config", None) or {}).values():
        names.update(getattr(config, "target_parameters", None) or ())
    return sorted(str(name) for name in names)


def _converter_error_line(lines) -> str:
    # The last exception line, else the errors the converter logs before sys.exit(1).
    lines = [line.strip() for line in lines]
    for line in reversed(lines):
        if re.match(r"^[A-Za-z_][\w.]*(Error|Exception)(: |$)", line):
            return line
    logged = [m.group(1) for m in map(re.compile(r"^ERROR:[^:\s]+:\s*(\S.*)$").match, lines) if m]
    return " ".join(logged[:3])


def _lora_gguf_conversion_error(returncode, cause, expert_targets) -> Exception:
    unmapped = "Can not map tensor" in cause or "Unprocessed experts" in cause
    if expert_targets and unmapped and ".experts" in cause:
        # "Unprocessed experts" lists every layer's tensors.
        cause = cause if len(cause) <= 300 else cause[:300] + "..."
        return NotImplementedError(
            "Unsloth: llama.cpp's LoRA GGUF converter cannot map this adapter's MoE expert weights "
            f"(target_parameters: {', '.join(expert_targets)}) yet: {cause}. Export the merged model as "
            "GGUF instead, save the adapter as safetensors, or train without expert LoRA (target_modules "
            '= ["q_proj", "k_proj", "v_proj", "o_proj"]), which exports.'
        )
    return RuntimeError(
        f"Unsloth: LoRA -> GGUF conversion failed (exit {returncode})"
        + (f": {cause}" if cause else ". See the output above for details.")
    )


def _is_split_kv_b_config(config) -> bool:
    """Models whose llama.cpp converter splits kv_b_proj into 3-D tensors its LoRA path cannot take."""
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    return getattr(text, "model_type", None) in (
        "glm5_next_text",
        "deepseek_v2",
        "deepseek_v3",
        "deepseek_v32",
        "kimi_k2",
        "youtu",
        "glm4_moe_lite",
        "glm_moe_dsa",
        "kimi_linear",
    )


def _lora_gguf_split_kv_b_adapter(adapter_dir, config, out_dir):
    # Not in models/gguf_packed_archs.py: that module needs transformers 5.
    import json
    from safetensors.torch import load_file, save_file

    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    heads, nope, v_dim = text.num_attention_heads, text.qk_nope_head_dim, text.v_head_dim
    path = os.path.join(adapter_dir, "adapter_model.safetensors")
    weights = load_file(path, device = "cpu")
    renames = {".self_attn.forget_gate.f_a_proj.": ".self_attn.f_a_proj.",
               ".self_attn.forget_gate.f_b_proj.": ".self_attn.f_b_proj.",
               ".indexer.selector.": ".indexer."}  # fmt: skip
    if not any(x in k for k in weights for x in (".kv_b_proj.", *renames)):
        return adapter_dir
    out = {}
    for key, value in weights.items():
        for old, new in renames.items():
            key = key.replace(old, new)
        if ".kv_b_proj.lora_B." in key:
            lora_a, lora_b = weights[key.replace(".lora_B.", ".lora_A.")].float(), value.float()
            rank = lora_a.shape[0]
            if lora_b.shape[0] != heads * (nope + v_dim):
                raise ValueError(
                    f"Unsloth: kv_b_proj LoRA {key} has {lora_b.shape[0]} rows, expected "
                    f"{heads} heads x ({nope} + {v_dim})."
                )
            b_k, b_v = lora_b.view(heads, nope + v_dim, rank).split([nope, v_dim], dim = 1)
            shared_a = lora_a.unsqueeze(0).expand(heads, -1, -1)
            pairs = {
                "k_b_proj": (b_k.transpose(1, 2), shared_a.transpose(1, 2)),
                "v_b_proj": (shared_a, b_v),
            }
            for leaf, (new_a, new_b) in pairs.items():
                stem = key.replace(".kv_b_proj.lora_B.", f".{leaf}.lora_X.")
                out[stem.replace(".lora_X.", ".lora_A.")] = new_a.contiguous().to(value.dtype)
                out[stem.replace(".lora_X.", ".lora_B.")] = new_b.contiguous().to(value.dtype)
            continue
        if ".kv_b_proj.lora_A." in key:
            continue
        out[key] = value
    os.makedirs(out_dir, exist_ok = True)
    save_file(out, os.path.join(out_dir, "adapter_model.safetensors"), metadata = {"format": "pt"})
    with open(os.path.join(adapter_dir, "adapter_config.json"), encoding = "utf-8") as f:
        lora_config = json.load(f)
    with open(os.path.join(out_dir, "adapter_config.json"), "w", encoding = "utf-8") as f:
        json.dump(lora_config, f, indent = 2)
    for name in os.listdir(adapter_dir):
        if name.startswith("tokenizer") or name.endswith(".jinja"):
            shutil.copy(os.path.join(adapter_dir, name), os.path.join(out_dir, name))
    return out_dir


def _lora_gguf_adapter_name(model):
    peft_config = getattr(model, "peft_config", None) or {}
    active = getattr(model, "active_adapters", None)
    if callable(active):
        active = active()
    if isinstance(active, str):
        active = [active]
    active = [a for a in (active or []) if a in peft_config]
    if len(active) > 1:
        raise NotImplementedError(
            f"Unsloth: a LoRA GGUF holds one adapter, but {active} are active. Call `model.set_adapter(name)` "
            "to pick one, or export the merged model as GGUF instead."
        )
    if active:
        return active[0]
    return "default" if "default" in peft_config or not peft_config else next(iter(peft_config))


def _lora_gguf_adapter_dir(root, adapter = "default"):
    return root if adapter == "default" else os.path.join(root, adapter)


def _lora_gguf_converter_input(
    model,
    tokenizer,
    lora_dir,
    scratch_dir,
    fold_scale = True,
):
    """Rewrite for llama.cpp (ignores use_rslora, alpha_pattern); lora_dir unchanged. Inkling 2: fold_scale=False."""
    import json
    from peft.utils import load_peft_weights
    from peft.utils.other import get_pattern_key
    from safetensors.torch import save_file

    if not getattr(model, "peft_config", None):
        return lora_dir
    adapter = _lora_gguf_adapter_name(model)
    source = _lora_gguf_adapter_dir(lora_dir, adapter)
    with lora_saved_relative_to_original_base(model) as rewritten_base:
        if rewritten_base:
            save_lora_to_custom_dir(model, tokenizer, scratch_dir)
            source = _lora_gguf_adapter_dir(scratch_dir, adapter)
    with open(os.path.join(source, "adapter_config.json"), encoding = "utf-8") as f:
        config = json.load(f)
    init = config.get("init_lora_weights")
    if isinstance(init, str) and init.split("_niter_")[0] in RESIDUAL_INIT_LORA_WEIGHTS:
        # No initial factors recorded, or a form the conversion skips (DoRA, rsLoRA with patterns).
        raise NotImplementedError(
            f"Unsloth: this `init_lora_weights = {init!r}` adapter trained on a rewritten base and cannot be "
            "written relative to the original one, which a GGUF LoRA needs. Export the merged model as GGUF instead."
        )
    if not fold_scale:
        return source
    from .models._utils import _residual_lora_rows

    rslora, alpha = config.get("use_rslora"), config.get("lora_alpha")
    ranks, alphas = config.get("rank_pattern") or {}, config.get("alpha_pattern") or {}
    gguf_alpha = alpha or 1.0  # llama.cpp reads alpha = 0 as "no scaling"
    # Saved factors need the live scale (set_scale may move it); converted ones carry it already.
    converted_save = rewritten_base or getattr(model, "_unsloth_residual_save", False)
    converted = (
        {n for _, _, n in _residual_lora_rows(model, {adapter})} if converted_save else set()
    )
    live = {
        n: m
        for n, m in model.named_modules()
        if isinstance(getattr(m, "scaling", None), dict) and adapter in m.scaling
    }
    from transformers.pytorch_utils import Conv1D

    # Conv1D stores (in, out), so the converter transposes the pair: store (B.T, A.T) to get (A, B) back.
    conv1d = set()
    for n in live:
        base = model.get_submodule(n).get_base_layer()
        cls = getattr(base, "source_cls", None)
        if isinstance(base, Conv1D) or (isinstance(cls, type) and issubclass(cls, Conv1D)):
            conv1d.add(n + ".lora_B.weight")
    weights = load_peft_weights(source, device = "cpu")
    factors = {}
    for key in weights:
        suffix = next((s for s in (".lora_B.weight", ".lora_embedding_B") if key.endswith(s)), None)
        if suffix is None:
            continue
        prefix = key[: -len(suffix)]
        name = prefix.removeprefix("base_model.model.")
        module = live.get(prefix) if prefix not in converted else None
        # Live rank: rank_pattern may name an expert stack's parameter; converted factors keep the saved config.
        if module is not None and adapter in getattr(module, "r", {}):
            r, scale = module.r[adapter], module.scaling[adapter]
        else:
            r = ranks.get(get_pattern_key(ranks, name), config["r"])
            scale = alphas.get(get_pattern_key(alphas, name), alpha) / (r**0.5 if rslora else r)
        factors[key] = scale * r / gguf_alpha
    # gpt-oss bnb-4bit holds one Linear per expert, which the converter cannot map.
    split_oss = getattr(getattr(model, "config", None), "model_type", None) == "gpt_oss" and any(
        ".experts.gate_up_projs." in k or ".experts.down_projs." in k for k in weights
    )
    # Reuse the saved folder only if llama.cpp applies exactly these factors, even once it reads use_rslora.
    if (
        not (rewritten_base or rslora or alphas or conv1d or split_oss)
        and alpha
        and all(abs(f - 1) < 1e-9 for f in factors.values())
    ):
        return source
    for key, factor in factors.items():
        weights[key] = (weights[key].float() * factor).to(weights[key].dtype)
    for key in conv1d & weights.keys():
        a = key[: -len("B.weight")] + "A.weight"
        weights[a], weights[key] = weights[key].T, weights[a].T
    if split_oss:
        _stack_gpt_oss_linear_lora(weights, model.config.num_local_experts)
    # Write to a fresh folder: `source` may be scratch_dir, and Windows cannot replace a file it just read.
    out = os.path.join(scratch_dir, "gguf")
    os.makedirs(out, exist_ok = True)
    save_file(
        {k: v.contiguous() for k, v in weights.items()},
        os.path.join(out, "adapter_model.safetensors"),
        metadata = {"format": "pt"},
    )
    config.update(lora_alpha = gguf_alpha, use_rslora = False, alpha_pattern = {})
    with open(os.path.join(out, "adapter_config.json"), "w", encoding = "utf-8") as f:
        json.dump(config, f, indent = 2)
    return out


_GGUF_LORA_PER_EXPERT_LEAVES = {
    "qwen3_moe": ("gate_proj", "up_proj", "down_proj"),
    "qwen3_5_moe": ("gate_proj", "up_proj", "down_proj"),
    "qwen3_5_moe_text": ("gate_proj", "up_proj", "down_proj"),
    # Its checkpoint is stacked, but llama.cpp's converter takes one tensor per expert.
    "qwen3_vl_moe": ("gate_proj", "up_proj", "down_proj"),
    "glm5_next_text": ("gate_proj", "up_proj", "down_proj"),
    "qwen4_exp_text": ("gate_proj", "up_proj", "down_proj"),
    "qwen4_moe_text": ("gate_proj", "up_proj", "down_proj"),
    "lfm2_moe": ("w1", "w3", "w2"),
    "glm4_moe": ("gate_proj", "up_proj", "down_proj"),
    "nemotron_h": ("up_proj", "down_proj"),
}
# Converter can't split these LoRA stacks: write (E, r, in)/(E, out, r) pairs. gpt-oss interleaves gate/up.
_GGUF_LORA_STACKED_EXPERT_NAMES = {
    "gpt_oss": (
        "block_sparse_moe.experts.w1",
        "block_sparse_moe.experts.w3",
        "block_sparse_moe.experts.w2",
    ),
    "llama4_text": (
        "feed_forward.experts.gate_proj",
        "feed_forward.experts.up_proj",
        "feed_forward.experts.down_proj",
    ),
    # step3p5 is the text config of Step-3.7.
    **{
        model_type: ("mlp.experts.gate_proj", "mlp.experts.up_proj", "mlp.experts.down_proj")
        for model_type in ("muse_spark_text", "step3p5", "hy_v4")
    },
}
# These stacks are (E, in, out), all others (E, out, in).
_GGUF_LORA_INPUT_FIRST_EXPERTS = ("gpt_oss", "llama4_text")
# The converter knows Granite's original stack names, not transformers 5's `experts.*`.
_GGUF_LORA_ORIGINAL_EXPERT_STACKS = {
    model_type: {"gate_up_proj": "input_linear", "down_proj": "output_linear"}
    for model_type in ("granitemoe", "granitemoehybrid", "granitemoeshared", "granitemoe_swa")
}
# llama.cpp applies ffn_down_exps.scale to the base experts only, so the down pair absorbs it.
_GGUF_LORA_FUSED_EXPERT_STACKS = {
    "gemma4": "router.per_expert_scale",
    "gemma4_text": "router.per_expert_scale",
    # No scale: written by models/deepseek_v41/lora_gguf.py, which splits gate and up.
    "deepseek_v41": "",
    "deepseek_v41_text": "",
}
_LORA_FACTOR_KEY = re.compile(r"^(.*)\.(lora_A|lora_B)\.weight$")


def _gguf_lora_mapped_experts(model_type):
    """Per-expert leaf names (gate first) and whether the checkpoint uses `block_sparse_moe`; else (None, False)."""
    try:
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
    except ImportError:
        return None, False
    leaves, renamed = {}, False
    for transform in get_checkpoint_conversion_mapping(model_type) or ():
        sources = [str(s).replace("\\.", ".") for s in getattr(transform, "source_patterns", ())]
        targets = [str(t).replace("\\.", ".") for t in getattr(transform, "target_patterns", ())]
        # MiniMax-M3 renames `.block_sparse_moe.(experts|gate|shared_experts).` only.
        renamed = renamed or (
            [re.sub(r"\([\w|]*\bexperts\b[\w|]*\)\.$", "", s) for s in sources]
            == [".block_sparse_moe."]
            and [t.removesuffix(r"\1.") for t in targets] == [".mlp."]
        )
        merge = tuple(type(op).__name__ for op in getattr(transform, "operations", ()))
        names = [re.search(r"(?:^|\.)experts\.\*\.(\w+)\.weight$", s) for s in sources]
        for stack, count in (("gate_up_proj", 2), ("down_proj", 1)):
            if (
                len(targets) == 1
                and targets[0].endswith(f"experts.{stack}")
                and merge == ("MergeModulelist", "Concatenate")[:count]
                and len(names) == count
                and all(names)
            ):
                leaves[stack] = tuple(name.group(1) for name in names)
    if len(leaves) != 2:
        return None, False
    return leaves["gate_up_proj"] + leaves["down_proj"], renamed


def _stack_gpt_oss_linear_lora(weights, experts):
    """Stacks gpt-oss bnb-4bit's LoRA, one pair per expert Linear, as llama.cpp reads it (scales already folded in)."""
    stacks = {}
    for key in list(weights):
        match = re.fullmatch(
            r"(.+)\.mlp\.experts\.(gate_up|down)_projs\.(\d+)\.(lora_[AB])\.weight", key
        )
        if match:
            layer, proj, index, side = match.groups()
            pairs = stacks.setdefault((layer, proj), {})
            pairs.setdefault(int(index), {})[side] = weights.pop(key)
    gate, up, down = _GGUF_LORA_STACKED_EXPERT_NAMES["gpt_oss"]
    while stacks:  # Frees each stack's pairs once written.
        (layer, proj), pairs = stacks.popitem()
        first = next(iter(pairs.values()))
        rank = max(pair["lora_A"].shape[0] for pair in pairs.values())
        # Untrained experts stay zero.
        A = first["lora_A"].new_zeros(experts, rank, first["lora_A"].shape[1])
        B = first["lora_B"].new_zeros(experts, first["lora_B"].shape[0], rank)
        for index, pair in pairs.items():
            r = pair["lora_A"].shape[0]
            A[index, :r] = pair["lora_A"]
            # llama.cpp divides by the stack's rank.
            B[index, :, :r] = pair["lora_B"] * (rank / r)
        # The Linear's output alternates gate and up. Safetensors refuses a shared A.
        leaves = (gate, up) if proj == "gate_up" else (down,)
        for i, leaf in enumerate(leaves):
            weights[f"{layer}.{leaf}.lora_A.weight"] = A.clone() if i else A
            weights[f"{layer}.{leaf}.lora_B.weight"] = B[:, i :: len(leaves)].contiguous()


def _lora_gguf_per_expert_adapter(model, adapter_dir, out_dir):
    import contextlib
    import json
    from safetensors.torch import save_file
    from peft.utils import load_peft_weights

    try:
        from peft.tuners.lora.layer import ParamWrapper
    except ImportError:
        return None
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", None) or config
    leaves = stacked = fused_scale = original = None
    block_sparse_moe = False
    for candidate in (config, text_config):
        model_type = getattr(candidate, "model_type", None)
        leaves = leaves or _GGUF_LORA_PER_EXPERT_LEAVES.get(model_type)
        stacked = stacked or _GGUF_LORA_STACKED_EXPERT_NAMES.get(model_type)
        original = original or _GGUF_LORA_ORIGINAL_EXPERT_STACKS.get(model_type)
        fused_scale = fused_scale or _GGUF_LORA_FUSED_EXPERT_STACKS.get(model_type)
    if fused_scale is not None or original is not None:
        leaves = ("gate_proj", "up_proj", "down_proj")
    elif stacked is not None:
        leaves = stacked
    elif leaves is None:
        for candidate in (config, text_config):
            leaves, block_sparse_moe = _gguf_lora_mapped_experts(
                getattr(candidate, "model_type", None)
            )
            if leaves is not None:
                break
        else:
            return None
    # Muse Spark runs its experts in a latent space.
    hidden = int(getattr(text_config, "moe_hidden_size", None) or text_config.hidden_size)
    # gpt-oss, Llama 4, Granite, Mixtral and OLMoE lack moe_intermediate_size; Hunyuan's is a list.
    ffn = None if original else getattr(text_config, "moe_intermediate_size", None)
    if not isinstance(ffn, int) and fused_scale is None:
        ffn = getattr(text_config, "intermediate_size", None)
    if not isinstance(ffn, int):
        # Dense Gemma 4 has no experts: leave its adapter to the converter.
        return None
    ffn = int(ffn)
    if len(leaves) == 2:
        # Nemotron-H may run its experts in a latent space.
        hidden = int(getattr(text_config, "moe_latent_size", None) or hidden)
        stacks = {
            "up_proj": ((ffn, hidden), leaves[:1]),
            "down_proj": ((hidden, ffn), leaves[1:]),
        }
    else:
        stacks = {
            "gate_up_proj": ((2 * ffn, hidden), leaves[:2]),
            "down_proj": ((hidden, ffn), leaves[2:]),
        }
    interleaved = getattr(text_config, "model_type", None) == "gpt_oss"
    input_first = getattr(text_config, "model_type", None) in _GGUF_LORA_INPUT_FIRST_EXPERTS
    wrappers = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, ParamWrapper) and module.parameter_name in stacks
    }
    minimax_m3 = getattr(text_config, "model_type", None) == "minimax_m3_vl_text"
    if not wrappers and not minimax_m3:
        return None
    with open(os.path.join(adapter_dir, "adapter_config.json"), encoding = "utf-8") as f:
        adapter_config = json.load(f)
    record = adapter_config.get("unsloth_fused_expert_lora")
    record = record if isinstance(record, dict) else {}
    if record.get("lora_A_layout", "grouped_by_expert") != "grouped_by_expert":
        raise NotImplementedError(
            f"Unsloth: LoRA GGUF export does not know the expert lora_A layout {record.get('lora_A_layout')!r}; "
            "export the merged model as GGUF instead."
        )
    weights = load_peft_weights(adapter_dir, device = "cpu")
    out, factors = {}, {}
    for key, tensor in weights.items():
        match = _LORA_FACTOR_KEY.match(key)
        module = wrappers.get(match.group(1)) if match else None
        if module is None:
            out[key] = tensor
            continue
        factors.setdefault(match.group(1), {})[match.group(2)] = tensor
    owners = {}
    for prefix, pair in factors.items():
        module = wrappers[prefix]
        parameter = module.parameter_name
        experts = int(module.num_experts)
        A, B = pair["lora_A"], pair["lora_B"]
        rank = A.shape[0] // experts
        A = A.reshape(experts, rank, A.shape[-1])
        layout = (
            ((record.get("parameters") or {}).get(parameter) or {}).get("lora_B_layout")
            or record.get("lora_B_layout")
            or adapter_config.get("lora_B_layout")
            or "rank_major"
        )
        if B.dim() == 3:
            B = B.permute(1, 0, 2)
        elif layout == "grouped_by_expert":
            B = B.reshape(B.shape[0], experts, rank).permute(1, 0, 2)
        elif layout == "rank_major":
            B = B.reshape(B.shape[0], rank, experts).permute(2, 0, 1)
        else:
            raise NotImplementedError(
                f"Unsloth: LoRA GGUF export does not know the expert lora_B layout {layout!r}; "
                "export the merged model as GGUF instead."
            )
        (out_features, in_features), targets = stacks[parameter]
        got = (B.shape[1], A.shape[-1])
        # Square is ambiguous: B @ A fits the stored layout iff PEFT swapped, the reverse for (E, in, out) stacks.
        if out_features == in_features:
            swapped = bool(getattr(module, "_did_swap_in_out_features", False))
            transposed = getattr(module.get_base_layer(), "_unsloth_grouped_mm_format", False)
            oriented = swapped != bool(input_first or transposed)
        else:
            oriented = got == (out_features, in_features)
        if oriented and got == (out_features, in_features):
            pass
        elif got == (in_features, out_features):
            A, B = B.transpose(1, 2), A.transpose(1, 2)
        else:
            raise NotImplementedError(
                f"Unsloth: LoRA GGUF export: the expert LoRA of {prefix} has factors {tuple(pair['lora_A'].shape)} "
                f"/ {tuple(pair['lora_B'].shape)}, which do not fit a ({experts}, {out_features}, {in_features}) "
                "expert stack. Export the merged model as GGUF instead."
            )
        owner = prefix
        while owner.endswith(".base_layer"):
            owner = owner[: -len(".base_layer")]
        if original is not None:
            block, _, experts_name = owner.rpartition(".")
            if experts_name != "experts":
                raise NotImplementedError(
                    f"Unsloth: LoRA GGUF export: unexpected Granite expert module {owner}. "
                    "Export the merged model as GGUF instead."
                )
            for name, factor in (("lora_A", A), ("lora_B", B)):
                out[f"{block}.{original[parameter]}.{name}.weight"] = factor.clone(
                    memory_format = torch.contiguous_format
                )
            continue
        if fused_scale is not None:
            owners.setdefault(owner, {})[parameter] = (A, B)
            continue
        rows = B.shape[1] // len(targets)
        for i, leaf in enumerate(targets):
            # gpt-oss interleaves gate / up (even / odd rows), the others concatenate them gate first.
            part = B[:, i :: len(targets)] if interleaved else B[:, i * rows : (i + 1) * rows]
            owners.setdefault(owner, {})[leaf] = (A, part)
    for owner, adapted in owners.items():
        if fused_scale is not None:
            if not owner.endswith(".experts"):
                raise NotImplementedError(
                    f"Unsloth: LoRA GGUF export: unexpected expert module {owner}. "
                    "Export the merged model as GGUF instead."
                )
            for parameter, (A, B) in adapted.items():
                if fused_scale and parameter == "down_proj":
                    scale_name = owner[: -len("experts")] + fused_scale
                    holder, _, attribute = scale_name.rpartition(".")
                    try:
                        holder_module = model.get_submodule(holder)
                    except AttributeError:
                        holder_module = None
                    scale = None
                    if holder_module is not None:
                        # Offloaded layers hold an empty placeholder scale until fetched back.
                        resident = contextlib.nullcontext()
                        try:
                            from unsloth_zoo.block_swap import (
                                offload_active,
                                swapped_weights_resident,
                            )
                            if offload_active():
                                resident = swapped_weights_resident(holder_module)
                        except Exception:
                            pass
                        with resident:
                            scale = getattr(holder_module, attribute, None)
                            if isinstance(scale, torch.Tensor):
                                scale = scale.detach().to(
                                    device = "cpu", dtype = torch.float32, copy = True
                                )
                    if not isinstance(scale, torch.Tensor) or scale.numel() != A.shape[0]:
                        raise NotImplementedError(
                            f"Unsloth: LoRA GGUF export: no {A.shape[0]}-expert {scale_name} for the expert LoRA "
                            f"of {owner}. Export the merged model as GGUF instead."
                        )
                    scale = scale.reshape(-1, 1, 1)
                    B = (B.float() * scale).to(B.dtype)
                # The converter yields ggml (in, r, E) / (r, out, E), which mul_mat_id reads.
                out[f"{owner}.{parameter}.lora_A.weight"] = A.clone(
                    memory_format = torch.contiguous_format
                )
                out[f"{owner}.{parameter}.lora_B.weight"] = B.clone(
                    memory_format = torch.contiguous_format
                )
            continue
        if stacked:
            layer = re.sub(r"\.(mlp|feed_forward)\.experts$", "", owner)
            if layer == owner:
                raise NotImplementedError(
                    f"Unsloth: LoRA GGUF export: unexpected expert module {owner}. "
                    "Export the merged model as GGUF instead."
                )
            for leaf, (A, B) in adapted.items():
                # gate and up share lora_A: clone, safetensors refuses tensors that share memory.
                out[f"{layer}.{leaf}.lora_A.weight"] = A.clone(
                    memory_format = torch.contiguous_format
                )
                out[f"{layer}.{leaf}.lora_B.weight"] = B.clone(
                    memory_format = torch.contiguous_format
                )
            continue
        experts = next(iter(adapted.values()))[0].shape[0]
        dtype = next(iter(adapted.values()))[0].dtype
        for parameter, ((out_features, in_features), targets) in stacks.items():
            rows = out_features // len(targets)
            for leaf in targets:
                if leaf not in adapted:
                    # The converter stacks a layer only once all leaves of every expert exist.
                    adapted[leaf] = (
                        torch.zeros(experts, 1, in_features, dtype = dtype),
                        torch.zeros(experts, rows, 1, dtype = dtype),
                    )
        for leaf, (A, B) in adapted.items():
            for e in range(experts):
                out[f"{owner}.{e}.{leaf}.lora_A.weight"] = A[e].clone(
                    memory_format = torch.contiguous_format
                )
                out[f"{owner}.{e}.{leaf}.lora_B.weight"] = B[e].clone(
                    memory_format = torch.contiguous_format
                )
    if minimax_m3:
        # The dense and shared MLPs fuse gate and up, gate rows first; the checkpoint has them split.
        for key in [key for key in out if ".gate_up_proj.lora_" in key]:
            factor = out.pop(key)
            parts = factor.chunk(2) if ".lora_B." in key else (factor, factor)
            for leaf, part in zip(("gate_proj", "up_proj"), parts):
                out[key.replace("gate_up_proj", leaf)] = part.clone()
    if block_sparse_moe:
        # Only the MoE blocks were renamed: Kimi-Linear's leading dense layers are `mlp` in the checkpoint too.
        blocks = tuple(owner[: -len("experts")] for owner in owners)
        for key in list(out):
            if key.startswith(blocks):
                block, _, rest = key.partition(".mlp.")
                out[f"{block}.block_sparse_moe.{rest}"] = out.pop(key)
    os.makedirs(out_dir, exist_ok = True)
    save_file(out, os.path.join(out_dir, "adapter_model.safetensors"), metadata = {"format": "pt"})
    with open(os.path.join(out_dir, "adapter_config.json"), "w", encoding = "utf-8") as f:
        json.dump(adapter_config, f, indent = 2)
    return out_dir


def _newer_lora_gguf_converter(converter, base_config_dir, model):
    try:
        from unsloth_zoo.llama_cpp import _newer_converter_for
    except ImportError:
        return converter  # older unsloth_zoo
    config = {}
    if base_config_dir is not None:
        try:
            with open(os.path.join(base_config_dir, "config.json"), encoding = "utf-8") as f:
                config = json.load(f)
        except (OSError, ValueError):
            pass
    live = getattr(model, "config", None)
    architectures = config.get("architectures") or getattr(live, "architectures", None)
    # The converter prefers text_config's own architecture for all but a few models.
    text_config = config.get("text_config") or getattr(live, "text_config", None)
    if not isinstance(text_config, dict):
        text_config = getattr(text_config, "__dict__", {})
    installed = os.path.join(os.path.dirname(converter), "convert_hf_to_gguf.py")
    for names in (text_config.get("architectures"), architectures):
        newer = _newer_converter_for(names[0], installed) if names else None
        if newer is not None:
            newer_converter = os.path.join(os.path.dirname(newer[0]), "convert_lora_to_gguf.py")
            if os.path.isfile(newer_converter):
                return newer_converter
    return converter


@_model_parallel_refuses_save("save_pretrained_gguf")
def _unsloth_save_lora_gguf(
    model,
    tokenizer,
    save_directory,
    outtype = "f16",
    push_to_hub = False,
    token = None,
    private = None,
    commit_message = "Converted LoRA to GGUF with Unsloth",
    commit_description = "Convert LoRA to GGUF format using Unsloth",
    create_pr = False,
    revision = None,
):
    """Export the LoRA adapter as a GGUF LoRA; save_directory is a Hub repo id when push_to_hub=True."""
    import importlib.util
    import tempfile

    if not isinstance(model, (PeftModelForCausalLM, PeftModel)):
        raise RuntimeError(
            "Unsloth: LoRA GGUF export needs a PEFT/LoRA model. "
            "For a full or merged model use save_pretrained_gguf(...) instead."
        )
    if isinstance(outtype, str):
        outtype = outtype.lower()
    if outtype not in _LORA_GGUF_OUTTYPES:
        raise ValueError(
            f"Unsloth: LoRA GGUF outtype must be one of {_LORA_GGUF_OUTTYPES} (got '{outtype}')."
        )
    # Check explicitness before get_token(), whose result is an implicit token.
    token = _clean_save_token(token)
    token_is_explicit = token is not None
    if token is None or token is True:
        token = get_token()

    # Not refused up front: the converter decides, so expert LoRA works once llama.cpp can map it.
    expert_targets = _lora_target_parameters(model)

    # The adapter usually references a 4bit repo, so resolve the dequantized base id.
    base_model_id = _lora_base_model_id(model)
    if not base_model_id:
        raise RuntimeError(
            "Unsloth: could not determine the base model for LoRA GGUF export "
            "(no adapter base_model_name_or_path or model config _name_or_path)."
        )
    try:
        base_model_id = get_16bit_model_name(base_model_id)
    except Exception:
        pass
    model_name = _model_basename(base_model_id)

    base_config_dir = None
    inkling2_dir = None
    lora_root = None
    scratch_root = None
    partial_gguf = None
    if push_to_hub:
        lora_root = tempfile.mkdtemp(prefix = "unsloth-lora-gguf-")
        lora_dir = os.path.join(lora_root, gguf_folder_name(save_directory))
    else:
        lora_dir = save_directory

    try:
        os.makedirs(lora_dir, exist_ok = True)
        save_lora_to_custom_dir(model, tokenizer, lora_dir)

        # DeepSeek-V4.1 and NemoChonk adapters are written without llama.cpp's converter.
        config = getattr(model, "config", None)
        is_nemochonk = getattr(config, "model_type", None) == "nemochonk"
        config = getattr(config, "text_config", None) or config
        is_deepseek = str(getattr(config, "model_type", "")).startswith("deepseek_v41")
        direct = is_deepseek or is_nemochonk
        converter = None
        if not direct or importlib.util.find_spec("gguf") is None:
            # Prebuilt llama.cpp installs carry binaries but not convert_lora_to_gguf.py.
            install_llama_cpp(just_clone_repo = True)
            converter = os.path.join(LLAMA_CPP_DEFAULT_DIR, "convert_lora_to_gguf.py")
            if not os.path.exists(converter):
                source_dir = os.path.join(
                    os.path.dirname(os.path.normpath(LLAMA_CPP_DEFAULT_DIR)), "llama.cpp-source"
                )
                install_llama_cpp(llama_cpp_folder = source_dir, just_clone_repo = True)
                converter = os.path.join(source_dir, "convert_lora_to_gguf.py")
            if not os.path.exists(converter):
                raise RuntimeError(
                    "Unsloth: convert_lora_to_gguf.py not found after installing a llama.cpp source "
                    "checkout. A full llama.cpp source checkout is required for LoRA GGUF export."
                )

        out_gguf = os.path.join(lora_dir, f"{model_name}-lora-{outtype}.gguf")
        partial_gguf = _partial_gguf_path(out_gguf)
        scratch_root = tempfile.mkdtemp(prefix = "unsloth-lora-gguf-adapter-")
        scratch_dir = os.path.join(scratch_root, "adapter")
        inkling2 = is_inkling2_config(getattr(model, "config", None))
        converter_input = _lora_gguf_converter_input(
            model, tokenizer, lora_dir, scratch_dir, fold_scale = not inkling2
        )
        if _is_split_kv_b_config(getattr(model, "config", None)):
            converter_input = _lora_gguf_split_kv_b_adapter(
                converter_input, model.config, os.path.join(scratch_dir, "kv_b")
            )
        if inkling2:
            # The converter maps Inkling 2's original checkpoint names, PEFT saves transformers names.
            active_adapter = _lora_gguf_adapter_name(model)
            unmodified_dir = _lora_gguf_adapter_dir(lora_dir, active_adapter)
            converted = ()
            if os.path.normpath(converter_input) != os.path.normpath(unmodified_dir) or getattr(
                model, "_unsloth_residual_save", False
            ):
                from .models._utils import _residual_lora_rows
                converted = {n for _, _, n in _residual_lora_rows(model, {active_adapter})}
            converter_input = inkling2_dir = inkling2_lora_gguf_adapter(
                model, converter_input, converted = converted, adapter_name = active_adapter
            )
        elif not is_nemochonk and (
            expert_targets or getattr(config, "model_type", None) == "minimax_m3_vl_text"
        ):
            converter_input = (
                _lora_gguf_per_expert_adapter(
                    model, converter_input, os.path.join(scratch_dir, "experts")
                )
                or converter_input
            )
        if direct:
            print(f"Unsloth: Writing the LoRA adapter at '{lora_dir}' as GGUF -> '{out_gguf}'")
            local_gguf = (
                nullcontext()
                if converter is None
                else use_local_gguf(os.path.join(os.path.dirname(converter), "gguf-py"))
            )
            if is_nemochonk:
                from .models.nemochonk.gguf_adapter import adapter_to_gguf
                with local_gguf:
                    adapter_to_gguf(
                        converter_input, partial_gguf, model.config, model = model, outtype = outtype
                    )
            else:
                from .models.deepseek_v41.lora_gguf import write_deepseek_v41_lora_gguf
                with local_gguf:
                    pairs = write_deepseek_v41_lora_gguf(
                        converter_input, model.config, partial_gguf, outtype, name = model_name
                    )
                print(f"Unsloth: {pairs} LoRA pairs written.")
        else:
            own_input = _lora_gguf_adapter_dir(lora_dir, _lora_gguf_adapter_name(model))
            if converter_input != (lora_dir if push_to_hub else own_input):
                # The converter names the GGUF after its input folder; a rewritten adapter needs the save name.
                named = os.path.join(scratch_root, "named")
                os.mkdir(named)
                name = gguf_folder_name(os.path.basename(os.path.abspath(lora_dir)))
                converter_input = shutil.move(converter_input, os.path.join(named, name))
            cmd = [
                sys.executable,
                "-c",
                _LORA_CONVERTER_RUNNER,
                converter,
                converter_input,
                "--outfile",
                partial_gguf,
                "--outtype",
                outtype,
            ]
            # Trust remote code only when the load did; an auto_map entry alone is not approval.
            loaded_via_remote_code = _loaded_via_remote_code(model)
            # --base-model-id uses a strict AutoConfig that rejects some older configs (#13948); --base does not.
            local_base = None
            if getattr(model, "_unsloth_hub_subfolder", None):
                # The converter would read the repo root's config, not the checkpoint's.
                local_base = base_config_dir = _live_base_config_dir(model)
            elif os.path.isdir(base_model_id):
                # The converter indexes every tensor in --base, so a bitsandbytes folder passes only its config.
                if checkpoint_folder_quant_method(base_model_id) == "bitsandbytes":
                    local_base = base_config_dir = _local_base_config_dir(base_model_id)
                elif not os.path.isfile(os.path.join(base_model_id, "config.json")):
                    local_base = base_config_dir = _live_base_config_dir(model)
                else:
                    local_base = base_model_id
            elif not loaded_via_remote_code:
                # A token we resolved ourselves is left to huggingface_hub, which honors HF_HUB_DISABLE_IMPLICIT_TOKEN.
                local_base = base_config_dir = _base_config_dir(
                    base_model_id, token if token is False or token_is_explicit else None
                )
                if local_base is None:
                    local_base = base_config_dir = _live_base_config_dir(model)
            if local_base is not None:
                local_base, base_config_dir = _converter_base_config(local_base, base_config_dir)
                cmd += ["--base", local_base]
            else:
                cmd += ["--base-model-id", base_model_id]
            if loaded_via_remote_code:
                cmd.append("--trust-remote-code")
            slot = cmd.index(converter)
            converter = cmd[slot] = _newer_lora_gguf_converter(converter, local_base, model)

            env = os.environ.copy()
            _apply_token_to_child_env(env, token, explicit = token_is_explicit)
            outside = _outside_the_text_decoder(model)
            env["UNSLOTH_LORA_GGUF_TOWERS"] = os.path.join(scratch_root, "towers.json")
            with open(env["UNSLOTH_LORA_GGUF_TOWERS"], "w", encoding = "utf-8") as f:
                names = [
                    name.removeprefix("base_model.model.") for name, _ in model.named_modules()
                ]
                json.dump([name for name in names if name and outside(name)], f)

            print(f"Unsloth: Converting LoRA adapter at '{lora_dir}' to GGUF -> '{out_gguf}'")
            output_tail = collections.deque(maxlen = 40)
            try:
                with subprocess.Popen(
                    cmd,
                    stdout = subprocess.PIPE,
                    stderr = subprocess.STDOUT,
                    bufsize = 1,
                    universal_newlines = True,
                    encoding = "utf-8",
                    errors = "replace",
                    env = env,
                ) as sp:
                    for line in sp.stdout:
                        print(line, end = "", flush = True)
                        output_tail.append(line.rstrip())
                    sp.wait()
                    if sp.returncode != 0:
                        raise subprocess.CalledProcessError(sp.returncode, sp.args)
            except subprocess.CalledProcessError as e:
                raise _lora_gguf_conversion_error(
                    e.returncode, _converter_error_line(output_tail), expert_targets
                )

        if not os.path.isfile(partial_gguf):
            raise RuntimeError(
                f"Unsloth: LoRA GGUF conversion reported success but wrote no .gguf file to "
                f"{out_gguf}. See the output above for details."
            )
        base_module = model.get_base_model() if hasattr(model, "get_base_model") else model
        base_gguf = getattr(base_module, "__dict__", {}).get("_unsloth_gguf_base")
        if base_gguf:
            from .models.gguf_packed import lora_gguf_base_note, stamp_lora_gguf_base
            stamp_lora_gguf_base(partial_gguf, base_gguf, base_model_id)
        elif not direct:
            # Core installs lack gguf: read with the converter's own gguf-py.
            try:
                from .models.gguf_packed import fuse_hf_lora_gguf_halves
                with use_local_gguf(os.path.join(os.path.dirname(converter), "gguf-py")):
                    fused = fuse_hf_lora_gguf_halves(partial_gguf, model)
            except Exception as error:
                fused = 0
                print(
                    "Unsloth: could not merge the LoRA halves of fused GGUF tensors "
                    f"({type(error).__name__}: {error}); llama.cpp may refuse this LoRA on a fused base GGUF."
                )
            if fused:
                print(
                    f"Unsloth: {fused} LoRA pairs target the fused GGUF tensors (attn_qkv_gate, ssm_beta_alpha, "
                    "hc_*_down_inject) current llama.cpp converters write. UNSLOTH_LORA_GGUF_FUSE=0 keeps them split."
                )
        _place_gguf_output(partial_gguf, out_gguf)
        if base_gguf:
            print(lora_gguf_base_note(base_gguf))
        elif not direct:
            # One file cannot load both split (Hub) and fused (newer llama.cpp) Qwen3.5 GDN names.
            try:
                from .models.gguf_packed import fuse_hf_lora_gguf_halves, fused_lora_gguf_sibling
                with use_local_gguf(os.path.join(os.path.dirname(converter), "gguf-py")):
                    sibling = fuse_hf_lora_gguf_halves(out_gguf, model, sibling = True)
            except Exception as error:
                sibling = 0
                print(
                    "Unsloth: could not write the fused-name LoRA GGUF "
                    f"({type(error).__name__}: {error}); llama.cpp may refuse this LoRA on a fused base GGUF."
                )
            if sibling:
                print(
                    f"Unsloth: '{out_gguf}' targets base GGUFs with split GDN projections (attn_qkv / attn_gate, "
                    f"ssm_beta / ssm_alpha). Newer llama.cpp converters fuse them (attn_qkv_gate, ssm_beta_alpha): for "
                    f"such a base use '{fused_lora_gguf_sibling(out_gguf)}'."
                )

        if not push_to_hub:
            print(f"Unsloth: Done. Saved LoRA GGUF to '{out_gguf}'")
            return out_gguf

        print(f"Unsloth: Uploading LoRA GGUF to '{save_directory}' ...")
        from huggingface_hub import HfApi

        api = HfApi(token = token)
        api.create_repo(
            repo_id = save_directory,
            repo_type = "model",
            private = private,
            exist_ok = True,
        )
        _refuse_private_push_to_public_repo(save_directory, private, api = api)
        # huggingface_hub>=1.20 refuses create_pr with a revision, which would leave a new branch behind.
        if revision is not None and not create_pr and not revision.startswith("refs/pr/"):
            api.create_branch(
                repo_id = save_directory, repo_type = "model", branch = revision, exist_ok = True
            )
        commit = api.upload_folder(
            folder_path = lora_dir,
            repo_id = save_directory,
            repo_type = "model",
            allow_patterns = ["*.gguf"],
            commit_message = commit_message,
            commit_description = commit_description,
            create_pr = create_pr,
            revision = revision,
        )
        destination = getattr(commit, "pr_url", None)
        if destination is None:
            from urllib.parse import quote
            destination = f"https://huggingface.co/{save_directory.lstrip('/')}"
            if revision is not None:
                destination += (
                    f"/discussions/{revision.rsplit('/', 1)[-1]}"
                    if revision.startswith("refs/pr/")
                    else f"/tree/{quote(revision, safe = '')}"
                )
        print(f"Unsloth: Done. Uploaded to {destination}")
        return save_directory
    finally:
        if partial_gguf is not None:
            Path(partial_gguf).unlink(missing_ok = True)
        if lora_root is not None:
            shutil.rmtree(lora_root, ignore_errors = True)
        if base_config_dir is not None:
            shutil.rmtree(base_config_dir, ignore_errors = True)
        if inkling2_dir is not None:
            shutil.rmtree(inkling2_dir, ignore_errors = True)
        if scratch_root is not None:
            shutil.rmtree(scratch_root, ignore_errors = True)


@_model_parallel_refuses_save("push_to_hub_ggml")
@_ddp_export_once("push_to_hub_ggml")
@_fsdp2_export_on_rank0("push_to_hub_ggml", adapter_only = lambda model, arguments: True)
def unsloth_convert_lora_to_ggml_and_push_to_hub(
    self,
    tokenizer,
    repo_id: str,
    use_temp_dir: Optional[bool] = None,
    commit_message: Optional[str] = "Converted LoRA to GGUF with Unsloth",
    private: Optional[bool] = None,
    token: Union[bool, str, None] = None,
    create_pr: bool = False,
    revision: str = None,
    commit_description: str = "Convert LoRA to GGUF format using Unsloth",
    temporary_location: str = "_unsloth_temporary_saved_buffers",
    maximum_memory_usage: float = 0.85,
    outtype: str = "f16",
):
    return _unsloth_save_lora_gguf(
        self,
        tokenizer,
        repo_id,
        outtype = outtype,
        push_to_hub = True,
        token = token,
        private = private,
        commit_message = commit_message,
        commit_description = commit_description,
        create_pr = create_pr,
        revision = revision,
    )


@_model_parallel_refuses_save("save_pretrained_ggml")
@_ddp_export_once("save_pretrained_ggml")
@_fsdp2_export_on_rank0("save_pretrained_ggml", adapter_only = lambda model, arguments: True)
def unsloth_convert_lora_to_ggml_and_save_locally(
    self,
    save_directory: str,
    tokenizer,
    temporary_location: str = "_unsloth_temporary_saved_buffers",
    maximum_memory_usage: float = 0.85,
    outtype: str = "f16",
):
    return _unsloth_save_lora_gguf(self, tokenizer, save_directory, outtype = outtype)


# Imported lazily at the call sites: an older zoo would break `import unsloth` on a host without bnb.
from unsloth_zoo.llama_cpp import (
    convert_to_gguf as _convert_to_gguf,
)


def _merge_base_model_name(model_name, load_in_4bit = True):
    """Maps a pre-quantized bnb snapshot to its 16-bit original: packed 4-bit tensors cannot take LoRA deltas."""
    if not load_in_4bit:
        original = prequantized_snapshot_original(model_name)
        return get_16bit_model_name(model_name if original is None else original)
    return get_model_name(model_name, load_in_4bit = load_in_4bit)


def _merge_reads_live_4bit_base(model, save_method):
    if save_method != "merged_16bit":
        return False
    try:
        from unsloth_zoo.saving_utils import (
            _model_type_needs_dequant_merge_base,
            find_lora_base_model,
        )
    except ImportError:
        return False
    try:
        return bool(_model_type_needs_dequant_merge_base(find_lora_base_model(model)))
    except Exception:
        return True


def _merge_base_resolver(in_place):
    """In-place merges keep the recorded base: remapping a local snapshot would send an offline merge to the Hub."""
    if in_place:
        return get_model_name
    if os.environ.get("UNSLOTH_USE_MODELSCOPE", "0") == "1":
        return _modelscope_base_model_name
    return _merge_base_model_name


def _modelscope_base_model_name(model_name, load_in_4bit = True):
    """Under UNSLOTH_USE_MODELSCOPE=1 the 16bit base comes from ModelScope, not the Hugging Face Hub (#3726)."""
    name = (
        get_model_name(model_name, load_in_4bit = True)
        if load_in_4bit
        else get_16bit_model_name(model_name)
    )
    if not name or os.path.exists(name):
        return name
    try:
        from modelscope import snapshot_download
        return snapshot_download(name)
    except Exception as e:
        logger.warning_once(
            f"Unsloth: Could not download `{name}` from ModelScope ({e}), trying Hugging Face."
        )
        return name


def _links_to_the_loaded_weights(model, folder, save_directory, cleanup):
    """The checkpoint with only the loaded weights, under their usual names, in a folder that `cleanup` removes."""
    import tempfile

    from unsloth._loaded_weights import link_or_copy, loaded_weights, write_plain_index

    folder = os.path.abspath(folder)
    files, index, others = loaded_weights(model, folder)
    beside = _temporary_merge_parent(save_directory)
    while not os.path.isdir(beside) and beside != os.path.dirname(beside):
        beside = os.path.dirname(beside)

    def make(parent):
        temporary = tempfile.mkdtemp(prefix = ".unsloth_loaded_weights_", dir = parent)
        cleanup.callback(shutil.rmtree, temporary, True)
        return temporary

    # Windows without the right to make symbolic links can hard-link, but only on the checkpoint's own drive.
    for parent in (None, beside, os.path.dirname(folder)):
        try:
            temporary = make(parent)
            link_or_copy(
                os.path.join(folder, next(iter(files))),
                os.path.join(temporary, "probe"),
                copy = False,
            )
            os.remove(os.path.join(temporary, "probe"))
            break
        except OSError:
            continue
    else:
        need = sum(os.path.getsize(os.path.join(folder, n)) for n in files)
        free = free_bytes(beside)
        if free is not None and need > free * _MERGE_FREE_SPACE_RESERVE:
            raise RuntimeError(
                f"Unsloth: `{folder}` holds more than one save of the model, and no links to the loaded one can be "
                f"made here. Copying it needs {need / 1e9:.1f} GB in `{beside}`, which has {free / 1e9:.1f} GB free. "
                "Nothing was written. Save to a disk with more room, or to the drive of the checkpoint."
            )
        temporary = make(beside)
    target = os.path.join(temporary, os.path.basename(folder))
    os.mkdir(target)
    for name in os.listdir(folder):
        path = os.path.join(folder, name)
        if name in files:
            link_or_copy(path, os.path.join(target, files[name]))
        elif name in others or name == index or not os.path.isfile(path):
            continue
        elif not _gguf_stage_links(name, os.path.getsize(path)):
            shutil.copy2(path, os.path.join(target, name))
    if index is not None:
        write_plain_index(folder, index, files, target)
    if getattr(model.config, "transformers_weights", None):
        path = os.path.join(target, "config.json")
        with open(path, "r", encoding = "utf-8") as file:
            config = json.load(file)
        config.pop("transformers_weights", None)
        with open(path, "w", encoding = "utf-8") as file:
            json.dump(config, file, indent = 2)
    return target


def _subfolder_merge_base(
    model,
    token = None,
    in_place = False,
    save_directory = None,
    cleanup = None,
):
    """The local folder to merge into, for a load by subfolder, variant or file name; `cleanup` (ExitStack) only for a merge."""
    from unsloth._loaded_weights import (
        loaded_weights,
        names_other_weights,
        older_zoo_mixes_saves,
    )

    subfolder = getattr(model, "_unsloth_hub_subfolder", None)
    picked = names_other_weights(model)
    if in_place or getattr(model, "vllm_engine", None) is not None:
        picked = None
    elif not picked and older_zoo_mixes_saves(model):
        picked = "model.safetensors"
    if not subfolder and not picked:
        return None
    subfolder = subfolder or "."
    from unsloth.models.gguf_packed import is_gguf_dense_load, is_gguf_packed_model

    if not in_place and (
        is_gguf_packed_model(model) or is_gguf_dense_load(model) or base_changed_since_load(model)
    ):
        return None
    name = model.config._name_or_path
    parts = str(subfolder).replace("\\", "/").split("/")
    outside = RuntimeError(
        f"Unsloth: the model was loaded from `{subfolder}`, which leaves {name}, so the LoRA cannot be merged into "
        "it. Nothing was written. Load the model from that folder itself, without `subfolder`."
    )
    if ".." in parts or not parts[0] or os.path.splitdrive(subfolder)[0]:
        raise outside
    path = "/".join(part for part in parts if part not in ("", "."))

    source, root = name, getattr(model, "_unsloth_modelscope_snapshot", None) or name
    if not in_place and _merge_base_model_name(name, load_in_4bit = False) != name:
        picked = None  # the 16-bit original of a prequantized repo has its own files
        if path == "":
            return None
        source = root = _merge_base_resolver(False)(name, load_in_4bit = False)
    from unsloth_zoo.saving_utils import _local_snapshot_is_complete

    variant = picked if picked == getattr(model, "_unsloth_hub_variant", None) else None

    def picks(folder):
        return loaded_weights(model, folder) if picked and os.path.isdir(folder) else None

    def is_complete(folder):
        found = picks(folder)
        if found is not None:
            return all(n.endswith(".safetensors") for n in found[0])
        return not variant and _local_snapshot_is_complete(folder)

    weights = f".{variant}*.safetensors" if variant else ".safetensors"
    folder, download_error = os.path.join(root, path), None
    if not os.path.isdir(root):
        from huggingface_hub import snapshot_download

        def snapshot(**kwargs):
            return snapshot_download(
                source,
                # Transformers 4.57's Qwen2-VL reads _commit_hash from text_config, which has none.
                revision = (
                    vars(model.config).get("_commit_hash")
                    or getattr(model.config, "_commit_hash", None)
                    if source == name
                    else None
                ),
                cache_dir = getattr(model, "_unsloth_hub_cache_dir", None),
                **kwargs,
            )

        try:
            root = snapshot(local_files_only = True)
        except Exception:
            root = None
        if not in_place and (root is None or not is_complete(os.path.join(root, path))):
            try:
                root = snapshot(
                    token = token,
                    allow_patterns = [
                        f"{path}/*{end}" if path else f"*{end}"
                        for end in (".json", weights, ".model", ".txt")
                    ],
                )
            except Exception as error:
                download_error = error
        folder = os.path.join(root, path) if root else None
    if folder and not Path(os.path.realpath(folder)).is_relative_to(os.path.realpath(root)):
        raise outside
    if folder is None or not is_complete(folder):
        if in_place:
            return None
        what = f"with `{picked}`" if picked else f"from `{subfolder}`"
        where = f"`{subfolder}` in {source}" if path else source
        raise RuntimeError(
            f"Unsloth: the model was loaded {what} in {name}, but {where} does not "
            "have all its safetensors files, so the LoRA cannot be merged into it (.bin files are not read). "
            "Nothing was written. Save the LoRA adapter with `model.save_pretrained(...)`."
            + (f" The download failed: {download_error}" if download_error else "")
        ) from download_error

    mixed = picks(folder) is not None
    if picked and not mixed and path == "":
        return None
    if mixed and cleanup is not None:
        if (
            save_directory is not None
            and os.path.isdir(save_directory)
            and os.path.samefile(save_directory, folder)
        ):
            raise RuntimeError(
                f"Unsloth: `{save_directory}` holds more than one save of the model, and a merge into the same "
                "folder would mix them. Nothing was written. Save to another folder."
            )
        folder = _links_to_the_loaded_weights(model, folder, save_directory, cleanup)

    def resolver(*args, **kwargs):
        return folder

    resolver.code_root = root if source == name else None
    return resolver


@contextmanager
def _zoo_merges_a_subfolder(resolver):
    if not hasattr(resolver, "code_root"):
        yield
        return
    from unsloth_zoo import saving_utils

    def copy_code(_, save_directory, token, model):
        name, commit = model.config._name_or_path, saving_utils._trusted_code_commit(model)
        copy = saving_utils._copy_remote_code_files
        if commit and not os.path.isdir(name):
            try:
                return copy(name, save_directory, token = token, revision = commit)
            except Exception:
                pass
        return copy(resolver.code_root, save_directory)

    replaced = {"_resolve_fp8_16bit_sibling": lambda *args, **kwargs: None}
    if resolver.code_root:
        replaced["_copy_export_remote_code"] = copy_code
    originals = {name: getattr(saving_utils, name, None) for name in replaced}
    try:
        for name, function in replaced.items():
            setattr(saving_utils, name, function)
        yield
    finally:
        for name, function in originals.items():
            setattr(saving_utils, name, function)


def _prewarm_base_model_hub_cache(
    model,
    save_method = "merged_16bit",
    token = None,
    save_directory = None,
    float32 = False,
):
    """Pre-warm the hub cache with the 16-bit base: the merge's local_dir downloads never fill it (#6890)."""
    _false = ("0", "false", "no", "off")
    if os.environ.get("UNSLOTH_PREWARM_HUB_CACHE", "1").strip().lower() in _false:
        return
    if IS_KAGGLE_ENVIRONMENT or IS_COLAB_ENVIRONMENT:
        return
    # The merge fetches the base from ModelScope, so a Hub cache copy would go unused.
    if os.environ.get("UNSLOTH_USE_MODELSCOPE", "0") == "1":
        return
    _true = ("1", "true", "yes", "on")
    if (
        os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in _true
        or os.environ.get("TRANSFORMERS_OFFLINE", "").strip().lower() in _true
    ):
        return
    if save_method not in ("merged_16bit", "mxfp4"):
        return
    if not isinstance(model, PeftModel):
        return

    try:
        name_or_path = getattr(getattr(model, "config", None), "_name_or_path", None)
        if not name_or_path:
            return
        try:
            model_name = _merge_base_model_name(name_or_path, load_in_4bit = False)
        except Exception:
            model_name = name_or_path
        if not model_name or os.path.isdir(model_name):
            return

        # The merge may swap a gpt-oss "-BF16" repo for its MXFP4 variant, so skip it.
        if save_method == "mxfp4" and model_name.endswith("-BF16"):
            return

        from unsloth_zoo.saving_utils import determine_base_model_source

        model_name, is_local_path, _, base_is_quantized, quant_type = determine_base_model_source(
            model_name, token
        )
        if not model_name or is_local_path:
            return
        # Mirrors the merge: an FP8 base with a 16bit sibling merges onto the sibling (#6890).
        if base_is_quantized and quant_type == "fp8" and save_method == "merged_16bit":
            try:
                from unsloth_zoo.saving_utils import _resolve_fp8_16bit_sibling
                sibling = _resolve_fp8_16bit_sibling(model_name, token)
            except Exception:
                sibling = None
            if sibling:
                model_name, is_local_path, _, base_is_quantized, quant_type = (
                    determine_base_model_source(sibling, token)
                )
                if not model_name or is_local_path:
                    return
        if base_is_quantized and quant_type in ("nf4", "fp4"):
            return  # the 16bit merge refuses these bases

        from huggingface_hub import HfFileSystem, hf_hub_download, snapshot_download

        # Use the live env like the merge: huggingface_hub's frozen constants miss a runtime cache redirect (#6890).
        try:
            from unsloth_zoo.hf_cache import _active_caches
            _hub_cache = _active_caches()[1]
            hub_cache_dir = str(_hub_cache) if _hub_cache is not None else None
        except Exception:
            hub_cache_dir = None

        # Mirrors the zoo's shard listing, so the cached set covers what the merge looks up.
        shard_names = []
        total_size_in_bytes = 0
        commit = getattr(model.config, "_commit_hash", None) if model_name == name_or_path else None
        for x in HfFileSystem(token = token).ls(model_name, detail = True, revision = commit):
            if x["name"].endswith(".safetensors"):
                shard_names.append((os.path.split(x["name"])[-1], int(x.get("size") or 0)))
        if any(name != "consolidated.safetensors" for name, _ in shard_names):
            shard_names = [x for x in shard_names if x[0] != "consolidated.safetensors"]
        if not shard_names:
            return

        def _all_cached():
            try:
                for filename, _ in shard_names:
                    hf_hub_download(
                        repo_id = model_name,
                        filename = filename,
                        cache_dir = hub_cache_dir,
                        local_files_only = True,
                        token = token,
                        revision = commit,
                    )
                return True
            except Exception:
                return False

        if _all_cached():
            return

        if len(shard_names) > 1:
            _names, _indexed = [name for name, _ in shard_names], set()
            try:
                import json as _json
                _idx = hf_hub_download(
                    repo_id = model_name,
                    filename = "model.safetensors.index.json",
                    cache_dir = hub_cache_dir,
                    token = token,
                    revision = commit,
                )
                with open(_idx, encoding = "utf-8") as _f:
                    _indexed = {
                        os.path.split(v)[-1] for v in _json.load(_f).get("weight_map", {}).values()
                    }
            except Exception:
                pass
            try:
                from unsloth_zoo.saving_utils import _files_of_one_save
            except ImportError:
                # An older unsloth_zoo always merges the files the index names.
                _kept = [name for name in _names if name in _indexed]
            else:
                # Mirrors the merge: these loads do not take model.safetensors before the index.
                _follows_index = (
                    getattr(model.config, "transformers_weights", None)
                    or getattr(model, "vllm_engine", None) is not None
                    or getattr(model, "_unsloth_hub_variant", None)
                )
                _kept = _files_of_one_save(
                    _names, _indexed, None if _follows_index else "model.safetensors"
                )
            if _kept and len(_kept) < len(_names):
                shard_names = [x for x in shard_names if x[0] in _kept]
                if _all_cached():
                    return
        total_size_in_bytes = sum(size for _, size in shard_names)

        # The cache copy is extra disk on top of the merge working copy; there must be room for both.
        from huggingface_hub import constants as _hf_constants

        # abspath so a relative HF_HUB_CACHE walks up to an existing root, not "".
        cache_probe = os.path.abspath(
            os.path.expanduser(str(hub_cache_dir or _hf_constants.HF_HUB_CACHE))
        )
        while cache_probe and not os.path.exists(cache_probe):
            parent = os.path.dirname(cache_probe)
            if parent == cache_probe:
                break
            cache_probe = parent
        free_space = shutil.disk_usage(cache_probe).free if os.path.exists(cache_probe) else 0
        needed = 2 * total_size_in_bytes
        merged = max(total_size_in_bytes, model_16bit_bytes(model)) * (2 if float32 else 1)
        growth = merged / max(1, total_size_in_bytes)
        if (
            save_method == "merged_16bit"
            and save_directory is not None
            and (base_is_quantized or growth > 1.5)
            and _shares_filesystem(cache_probe, save_directory)
        ):
            # The merge may hold one more shard: packed, or merged for float32 and sharded FP8.
            scratch = max(size for _, size in shard_names)
            if float32 or (quant_type == "fp8" and len(shard_names) > 1):
                scratch *= growth
            needed = total_size_in_bytes + math.ceil((merged + scratch) / _MERGE_FREE_SPACE_RESERVE)
        if free_space < needed:
            print(
                f"Unsloth: Not enough free disk to keep `{model_name}` in the Hugging Face "
                f"cache (need ~{round(needed / 1024**3, 1)}GB free, have "
                f"{round(free_space / 1024**3, 1)}GB). Downloading straight to the merge "
                f"directory instead; the next export will re-download it."
            )
            return

        if total_size_in_bytes >= 0.1 * 1024**3:
            size_str = f"{round(total_size_in_bytes / 1024**3, 1)}GB"
        else:
            size_str = f"{max(1, round(total_size_in_bytes / 1024**2))}MB"
        print(
            f"Unsloth: Downloading `{model_name}` into the Hugging Face cache so future "
            f"exports skip the {size_str} download..."
        )
        snapshot_download(
            repo_id = model_name,
            allow_patterns = [name for name, _ in shard_names]
            + ["model.safetensors.index.json", "tokenizer.model"],
            cache_dir = hub_cache_dir,
            token = token,
            revision = commit,
        )
    except Exception as e:
        print(
            f"Unsloth: Could not pre-cache the base model weights ({e}). "
            f"Falling back to downloading into the merge directory."
        )


@_model_parallel_refuses_save("save_pretrained_gguf")
@torch.inference_mode
def save_to_gguf_generic(
    model,
    save_directory,
    tokenizer,
    quantization_method = None,
    quantization_type = "Q8_0",
    repo_id = None,
    token = None,
):
    if token is None and repo_id is not None:
        token = get_token()
    if repo_id is not None and token is None:
        raise RuntimeError("Unsloth: Please specify a token for uploading!")

    if not os.path.exists(os.path.join("llama.cpp", "unsloth_convert_hf_to_gguf.py")):
        install_llama_cpp(just_clone_repo = True)

    new_quantization_methods = []
    if quantization_method is not None:
        if isinstance(quantization_method, list):
            pass
        elif isinstance(quantization_method, str):
            quantization_method = [
                quantization_method,
            ]
        elif isinstance(quantization_method, tuple):
            quantization_method = list(quantization_method)
        else:
            raise TypeError(
                "Unsloth: quantization_method can only be a string or a list of strings"
            )
        for i, quant_method in enumerate(quantization_method):
            if quant_method is None:
                quant_method = "q8_0"
            else:
                quant_method = quant_method.lower()
            if quant_method == "not_quantized":
                quant_method = "f16"
            elif quant_method == "fast_quantized":
                quant_method = "q8_0"
            elif quant_method == "quantized":
                quant_method = "q4_k_m"
            new_quantization_methods.append(quant_method.lower())
    else:
        new_quantization_methods.append(quantization_type.lower())
    for quant_method in new_quantization_methods:
        if quant_method not in ALLOWED_QUANTS.keys():
            error = f"Unsloth: Quant method = [{quant_method}] not supported. Choose from below:\n"
            for key, value in ALLOWED_QUANTS.items():
                error += f"[{key}] => {value}\n"
            raise RuntimeError(error)

    for quantization_type in new_quantization_methods:
        with _gguf_converter_remote_code(_gguf_remote_code_approved(model, tokenizer)):
            metadata = _convert_to_gguf(
                save_directory,
                print_output = True,
                quantization_type = quantization_type,
            )
        if repo_id is not None:
            from unsloth_zoo.saving_utils import prepare_saving

            prepare_saving(
                model,
                repo_id,
                push_to_hub = True,
                max_shard_size = "50GB",
                private = True,
                token = token,
            )

            from huggingface_hub import HfApi

            api = HfApi(token = token)
            api.upload_folder(
                folder_path = save_directory,
                repo_id = repo_id,
                repo_type = "model",
                allow_patterns = ["*.gguf"],
            )
    return metadata


def _push_merged_to_hub_revision(save_kwargs):
    import tempfile
    from huggingface_hub import CommitOperationAdd, ModelCard, hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError, LocalEntryNotFoundError
    from unsloth_zoo.saving_utils import get_original_model_id

    if _defer_to_main_process(save_kwargs["is_main_process"]):
        return
    token = save_kwargs["token"]
    if token is None:
        token = get_token()
    from unsloth.models.quantized_base_export import refuse_packed_merge

    refuse_packed_merge(save_kwargs["model"], save_kwargs["save_method"], token)
    repo_id, username = _determine_username(save_kwargs["save_directory"], None, token)
    api = HfApi(token = token)
    api.create_repo(
        repo_id = repo_id,
        repo_type = "model",
        private = save_kwargs["private"],
        exist_ok = True,
    )
    _refuse_private_push_to_public_repo(repo_id, save_kwargs["private"], api = api)
    revision = save_kwargs["revision"]
    if revision is not None and not revision.startswith("refs/pr/"):
        try:
            api.create_branch(repo_id = repo_id, repo_type = "model", branch = revision, exist_ok = True)
        except HfHubHTTPError as error:
            # PR contributions do not require branch-write permission.
            if not save_kwargs["create_pr"] or error.response.status_code != 403:
                raise
    with tempfile.TemporaryDirectory(
        prefix = ".unsloth-merged-", dir = _temporary_merge_parent()
    ) as root:
        # The Studio mark sits in `root` and must not be uploaded.
        directory = os.path.join(root, "model")
        os.mkdir(directory)
        # Past the gate this rank is the writer: the staged save must not skip itself.
        unsloth_generic_save(
            **{
                **save_kwargs,
                "save_directory": directory,
                "push_to_hub": False,
                "token": token,
                "is_main_process": True,
            }
        )
        card_path = Path(directory) / "README.md"
        try:
            remote_card_path = hf_hub_download(
                repo_id = repo_id,
                filename = "README.md",
                repo_type = "model",
                revision = revision,
                token = token,
            )
            card = ModelCard.load(remote_card_path)
        except LocalEntryNotFoundError:
            raise
        except EntryNotFoundError:
            card = ModelCard.load(card_path) if card_path.is_file() else None
        model = save_kwargs["model"]
        if card is None or isinstance(model, PeftModel):
            base_model = model.config._name_or_path
            if os.path.isdir(base_model):
                original_model_id = get_original_model_id(base_model)
                base_model = (
                    original_model_id
                    if original_model_id is not None and not os.path.exists(original_model_id)
                    else repo_id
                )
        if card is None:
            card = ModelCard(
                MODEL_CARD.format(
                    username = username,
                    base_model = base_model,
                    model_type = model.config.model_type,
                    method = "finetuned",
                    extra = "unsloth",
                )
            )
        if isinstance(model, PeftModel):
            card.data.base_model = base_model
        if save_kwargs["datasets"]:
            card.data.datasets = save_kwargs["datasets"]
        card.data.tags = list(
            dict.fromkeys([*(card.data.tags or []), *(save_kwargs["tags"] or []), "unsloth"])
        )
        card.save(card_path)
        # Name the destination, not the staged temp folder.
        print(f"Unsloth: Uploading the merged model to '{repo_id}' ...")
        commit = api.create_commit(
            repo_id = repo_id,
            repo_type = "model",
            operations = [
                CommitOperationAdd(
                    path_in_repo = path.relative_to(directory).as_posix(), path_or_fileobj = path
                )
                for path in sorted(Path(directory).rglob("*"))
                if path.is_file()
                and not {".cache", ".git"}.intersection(path.relative_to(directory).parts)
            ],
            revision = save_kwargs["revision"],
            create_pr = save_kwargs["create_pr"],
            commit_message = (
                save_kwargs["commit_message"]
                if save_kwargs["commit_message"] is not None
                else "Trained with Unsloth"
            ),
            commit_description = save_kwargs["commit_description"],
        )
        _note_push(directory, commit)
        destination = getattr(commit, "pr_url", None)
        if destination is None:
            destination = f"https://huggingface.co/{repo_id}"
            # With `create_pr` the files are in the PR, not on `revision`.
            if save_kwargs["create_pr"]:
                destination += "/discussions"
            elif revision is not None:
                destination += (
                    f"/discussions/{revision.rsplit('/', 1)[-1]}"
                    if revision.startswith("refs/pr/")
                    else f"/tree/{revision}"
                )
        print(f"Saved model to {destination}")
        return commit


def _refuse_merged_4bit_on_quantized_base(model):
    from unsloth.models.quantized_base_export import refuse_merged_4bit
    refuse_merged_4bit(model)


def _refuse_unsaveable_text_core(model, save_method):
    """A helper, not inline: unsloth_generic_save forwards its own locals() as keywords."""
    get_base_model = (
        getattr(model, "get_base_model", None) if isinstance(model, PeftModel) else None
    )
    core = get_base_model() if callable(get_base_model) else model
    # A str set by _text_trainable_core; mocks answer any attribute with a truthy stand-in.
    parent = getattr(core, "_unsloth_composed_parent", None)
    if isinstance(parent, str) and not _is_adapter_save_method(save_method):
        if isinstance(model, PeftModel):
            # The merge re-reads the repo's shards, which hold the wrapper's layout, not this child's.
            raise NotImplementedError(
                f"Unsloth: this model is the text core of `{parent}` (loaded with text_only = True), "
                f"so `{save_method}` would write the wrapper's weights under the text core's config. "
                'Save the adapter with `save_method = "lora"` and reload it with `text_only = True` instead.'
            )
        if "transformers_modules" in (type(core).__module__ or ""):
            # A remote child class gets no auto_map or code copy, so its checkpoint could not be reloaded.
            raise NotImplementedError(
                f"Unsloth: this model is the text core of `{parent}` (loaded with text_only = True) "
                f"and its class `{type(core).__name__}` exists only in the repo's remote code, so a "
                f"`{save_method}` checkpoint of it could not be reloaded. Load without text_only to save the full model."
            )


def _cast_state_dict_16bit(model, state_dict, target_dtype):
    """Cast to `target_dtype`, except modules transformers keeps in fp32 and the fp32 linear-attention decay."""
    if is_inkling2_config(getattr(model, "config", None)):
        return {
            k: v.to(dtype = inkling2_release_dtype(k, target_dtype)) if v.is_floating_point() else v
            for k, v in state_dict.items()
        }
    # Gated DeltaNet / Mamba decay is computed in fp32; a 16-bit copy would round the learned decay.
    names = {"A_log", "dt_bias"}
    for module in model.modules() if hasattr(model, "modules") else ():
        names.update(getattr(module, "_keep_in_fp32_modules_strict", None) or ())
        if target_dtype == torch.float16:
            names.update(getattr(module, "_keep_in_fp32_modules", None) or ())
    # Whole dotted path components, as transformers matches them: "wo" is not "word_embeddings".
    keep = (
        re.compile("|".join(rf"(^|\.){re.escape(name)}($|\.)" for name in sorted(names)))
        if names
        else None
    )
    return {
        k: v.to(dtype = target_dtype)
        if v.is_floating_point()
        and not (keep is not None and v.dtype == torch.float32 and keep.search(k))
        else v
        for k, v in state_dict.items()
    }


def _planned_save_dtypes(model, tensors, target_dtype):
    """Per key, the dtype the export would write; planned on meta, no copies."""
    meta = {
        k: torch.empty(v.shape, dtype = v.dtype, device = "meta")
        for k, v in tensors.items()
        if torch.is_tensor(v) and v.is_floating_point()
    }
    if target_dtype == torch.float32:
        return {k: torch.float32 for k in meta}
    return {k: v.dtype for k, v in _cast_state_dict_16bit(model, meta, target_dtype).items()}


class _CastShardsOnWrite:
    """Casts each shard as transformers writes it; if `engaged` stays 0 the caller must save again with eager cast."""

    def __init__(self, model, state_dict, target_dtype, max_shard_size):
        self.model = model
        self.target_dtype = target_dtype
        self.engaged = 0
        self.max_shard_size = max_shard_size
        self.state_dict = dict(state_dict)
        planned = _planned_save_dtypes(model, state_dict, target_dtype)
        storages = {}
        for k in planned:
            v = state_dict[k]
            if v.device.type != "meta":
                storages.setdefault((v.device, v.untyped_storage().data_ptr()), []).append(k)
        # Cast all but the first alias of a dtype-changing storage now, so each tied weight is still written.
        for names in storages.values():
            if len(names) > 1 and any(planned[k] != state_dict[k].dtype for k in names):
                for k in names[1:]:
                    self.state_dict[k] = self._cast_to_host(state_dict[k], planned[k])
        seen, ratio = set(), None
        for k, dtype in planned.items():
            v = self.state_dict[k]
            if v.device.type != "meta":
                key = (v.device, v.untyped_storage().data_ptr(), v.storage_offset(), v.shape)
                if key in seen:
                    continue
                seen.add(key)
            if v.numel() == 0:
                continue
            r = torch.empty((), dtype = dtype).element_size() / v.element_size()
            ratio = r if ratio is None else max(ratio, r)
        # transformers plans shards on pre-cast sizes: scale the limit so no written shard passes max_shard_size.
        if ratio is not None and ratio != 1.0:
            try:
                from huggingface_hub.serialization._base import parse_size_to_int
                limit = (
                    parse_size_to_int(max_shard_size)
                    if isinstance(max_shard_size, str)
                    else int(max_shard_size)
                )
                self.max_shard_size = max(1, int(limit / ratio))
            except Exception:
                pass

    @staticmethod
    def _cast_to_host(v, dtype):
        # Narrow on device so fewer bytes cross the bus; widen on the host, as the float32 export wants.
        if (
            v.device.type == "cuda"
            and torch.empty((), dtype = dtype).element_size() < v.element_size()
        ):
            # Device casts may write other NaN payloads: a NaN sum takes the host cast.
            try:
                narrowed = v.to(dtype = dtype)
                keep = not bool(torch.isnan(narrowed.sum()))
            except out_of_memory_errors():
                narrowed, keep = None, False
            if keep:
                return narrowed.to(device = "cpu")
            del narrowed
        return v.to(device = "cpu", dtype = dtype)

    def _write_one(self, original, tensors, filename, *args, **kwargs):
        planned = _planned_save_dtypes(self.model, tensors, self.target_dtype)
        cast = {
            k: self._cast_to_host(v, planned[k]) if k in planned and planned[k] != v.dtype else v
            for k, v in tensors.items()
        }
        self.engaged += 1
        return original(cast, filename, *args, **kwargs)

    def __enter__(self):
        import transformers.modeling_utils as modeling_utils

        with _CAST_HOOK_LOCK:
            if _CAST_HOOK_STATE["users"] == 0:
                original = getattr(modeling_utils, "safe_save_file", None)
                if original is None:
                    self._installed = False
                    return self
                _CAST_HOOK_STATE["original"] = original
                modeling_utils.safe_save_file = _dispatch_cast_save
            _CAST_HOOK_STATE["users"] += 1
        self._installed = True
        _cast_hook_stack().append(self)
        return self

    def __exit__(self, *exc):
        if not getattr(self, "_installed", False):
            return False
        stack = _cast_hook_stack()
        if self in stack:
            stack.remove(self)
        import transformers.modeling_utils as modeling_utils

        with _CAST_HOOK_LOCK:
            _CAST_HOOK_STATE["users"] -= 1
            if _CAST_HOOK_STATE["users"] == 0:
                if getattr(modeling_utils, "safe_save_file", None) is _dispatch_cast_save:
                    modeling_utils.safe_save_file = _CAST_HOOK_STATE["original"]
                _CAST_HOOK_STATE["original"] = None
        return False


# Each thread writes through its own innermost caster, so overlapping saves never cast each other's shards.
_CAST_HOOK_LOCK = threading.Lock()
_CAST_HOOK_STATE = {"users": 0, "original": None}
_CAST_HOOK_LOCAL = threading.local()


def _cast_hook_stack():
    stack = getattr(_CAST_HOOK_LOCAL, "stack", None)
    if stack is None:
        stack = _CAST_HOOK_LOCAL.stack = []
    return stack


def _dispatch_cast_save(tensors, filename, *args, **kwargs):
    original = _CAST_HOOK_STATE["original"]
    stack = getattr(_CAST_HOOK_LOCAL, "stack", None)
    if stack:
        return stack[-1]._write_one(original, tensors, filename, *args, **kwargs)
    return original(tensors, filename, *args, **kwargs)


def _restamp_index_total_size(save_directory, variant = None):
    """The index's total_size is planned on the pre-cast sizes: recount it from the shard headers."""
    import struct

    name = "model.safetensors.index.json"
    if variant:
        name = f"model.safetensors.index.{variant}.json"
    path = os.path.join(save_directory, name)
    if not os.path.isfile(path):
        return
    with open(path, "r", encoding = "utf-8") as f:
        index = json.load(f)
    total = 0
    for shard in sorted(set(index.get("weight_map", {}).values())):
        with open(os.path.join(save_directory, shard), "rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        total += sum(
            v["data_offsets"][1] - v["data_offsets"][0]
            for k, v in header.items()
            if k != "__metadata__"
        )
    metadata = index.setdefault("metadata", {})
    if metadata.get("total_size") != total:
        metadata["total_size"] = total
        with open(path, "w", encoding = "utf-8") as f:
            f.write(json.dumps(index, indent = 2, sort_keys = True) + "\n")


@contextmanager
def _unmerge_flags_on_error(streamed):
    try:
        yield
    except BaseException:
        if streamed:
            from .models.fsdp2_save import unmerge_flags
            unmerge_flags(streamed)
        raise


def _gemma_live_linear_rope(model):
    """The linear RoPE factor a loaded Gemma / Gemma 2 applies (1.0 = none); None when it cannot be found."""
    try:
        if getattr(model.config, "model_type", None) not in ("gemma", "gemma2"):
            return None
        for module in model.modules():
            if type(module).__name__ in (
                "GemmaFixedRotaryEmbedding",
                "GemmaFixedLinearScalingRotaryEmbedding",
            ):
                return float(getattr(module, "scaling_factor", 1.0))
    except Exception:
        return None
    return None


def _gemma_rope_the_zoo_export_drops(model):
    """The trained linear RoPE factor when the installed unsloth_zoo would drop it from a merged export, else None."""
    try:
        import importlib
        if hasattr(importlib.import_module("unsloth_zoo.saving_utils"), "_carry_over_rope_scaling"):
            return None
    except Exception:
        return None
    factor = _gemma_live_linear_rope(model)
    return None if factor in (None, 1.0) else factor


def _write_trained_gemma_rope(model, save_directory, factor):
    """Write the trained linear RoPE and window into a merged config.json, as newer unsloth_zoo does itself."""
    path = os.path.join(save_directory, "config.json")
    if not os.path.exists(path):
        return
    with open(path, "r", encoding = "utf-8") as f:
        data = json.load(f)
    key = "rope_parameters" if isinstance(data.get("rope_parameters"), dict) else "rope_scaling"
    config = model.config
    trained = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None)
    rope = dict(data.get(key) or {})
    rope.update(trained if isinstance(trained, dict) else {})
    rope.update(rope_type = "linear", factor = factor)
    if "type" in rope:
        rope["type"] = "linear"
    data[key] = rope
    if getattr(config, "max_position_embeddings", None):
        data["max_position_embeddings"] = config.max_position_embeddings
    with open(path, "w", encoding = "utf-8") as f:
        json.dump(data, f, indent = 2, sort_keys = True)
        f.write("\n")


@_model_parallel_refuses_save("save_pretrained_merged")
@_normalize_tied_weights_keys_for_save
@torch.inference_mode
@_adapter_returns_if_no_weights_were_saved
def unsloth_generic_save(
    model,
    tokenizer,
    save_directory: Union[str, os.PathLike] = "unsloth_finetuned_merge",
    save_method: str = "lora",
    push_to_hub: bool = False,
    token: Optional[Union[str, bool]] = None,
    is_main_process: bool = True,
    state_dict: Optional[dict] = None,
    save_function: Callable = torch.save,
    max_shard_size: Union[int, str] = "5GB",
    safe_serialization: bool = True,
    variant: Optional[str] = None,
    save_peft_format: bool = True,
    use_temp_dir: Optional[bool] = None,
    commit_message: Optional[str] = "Trained with Unsloth",
    private: Optional[bool] = None,
    create_pr: bool = False,
    revision: str = None,
    commit_description: str = "Upload model trained with Unsloth 2x faster",
    tags: List[str] = None,
    temporary_location: str = "_unsloth_temporary_saved_buffers",
    maximum_memory_usage: float = 0.9,
    datasets: Optional[List[str]] = None,
    dtype = None,
):
    _refuse_mtp_variant(model, variant)
    # merge_and_overwrite_lora compares save_method exactly, so respellings must be canonical here.
    if isinstance(save_method, str):
        save_method = save_method.lower().strip().replace("-", "_").replace(" ", "_")
    if save_method == "merged_4bit":
        raise RuntimeError(
            "Unsloth: Merging into 4bit will cause your model to lose accuracy if you plan\n"
            "to merge to GGUF or others later on. I suggest you to do this as a final step\n"
            "if you're planning to do multiple saves.\n"
            "If you are certain, change `save_method` to `merged_4bit_forced`."
        )
    if save_method not in (
        "lora",
        "merged_16bit",
        "merged_4bit_forced",
        "forced_merged_4bit",
        "mxfp4",
    ):
        raise RuntimeError(
            f"Unsloth: save_method = {save_method!r} is not recognised. You must select one of these options when saving models:\n"
            '"lora"               ==> This is the fastest and easiest. Just saves LoRA modules.\n'
            '"merged_16bit"       ==> This merges LoRA weights and saves to float16. Needed for llama.cpp / GGUF.\n'
            '"merged_4bit_forced" ==> This merges LoRA weights and saves to 4bit. Useful for DPO / inference.\n'
            '"mxfp4"              ==> This merges LoRA weights into the mxfp4 GPT-OSS base.\n'
            "save_pretrained_merged also takes the compressed exports, e.g. fp8, nvfp4, torchao_fp8."
        )
    _refuse_unsaveable_text_core(model, save_method)
    if "merged_4bit" in save_method:
        _refuse_merged_4bit_on_quantized_base(model)

    # Rebound, not a new local: `locals()` below is forwarded as keywords.
    safe_serialization = _normalize_safe_serialization(safe_serialization)

    # Add no new locals (forwarded below); must run before the Hub revision route, which creates the repo.
    if (
        isinstance(model, PeftModel)
        and getattr(model, "_unsloth_reap_report", None)
        and not getattr(model, "_unsloth_reap_saved", None)
    ):
        raise RuntimeError(
            "Unsloth: this model was REAP pruned in memory only, but this save would use the base "
            f"checkpoint `{model.config._name_or_path}`, which still has every expert. Nothing was "
            'written. Call `reap_prune(..., save_directory = "pruned_model")` (or save the pruned '
            "model and load it again) before `get_peft_model`."
        )
    # Pushing an adapter against a local pruned base names a path others cannot load.
    if (
        push_to_hub
        and isinstance(model, PeftModel)
        and _is_adapter_save_method(save_method)
        and (
            getattr(model, "_unsloth_reap_saved", None)
            or any(
                os.path.isfile(
                    os.path.join(
                        str(getattr(c, "base_model_name_or_path", None) or ""), "unsloth_reap.json"
                    )
                )
                for c in (getattr(model, "peft_config", None) or {}).values()
            )
        )
    ):
        raise RuntimeError(
            "Unsloth: this adapter's base is a REAP pruned model saved to a local folder, so a "
            "pushed adapter could not be loaded anywhere else. Nothing was uploaded. Push the pruned base "
            "to the Hub first and load it from there before finetuning, or push a merged model "
            '(`save_method = "merged_16bit"`).'
        )

    # Before the Hub revision route, which creates the repo first. merged_4bit is not refused: it saves live weights.
    if isinstance(model, PeftModel) and save_method in ("merged_16bit", "mxfp4"):
        _assert_merge_has_adapter_layers(model)

    # A trained MTP head can only be stitched into a local copy, which this route makes first.
    if push_to_hub and (
        create_pr
        or revision is not None
        or not isinstance(model, PeftModel)
        or _attached_mtp_head(model) is not None
        # A separately trained lm_head is likewise written into a local copy before the upload.
        or ("16bit" in str(save_method) and _untied_trained_vocab(model) is not None)
    ):
        return _push_merged_to_hub_revision(dict(locals()))

    if isinstance(tokenizer, (PreTrainedTokenizerBase, ProcessorMixin)):
        tokenizer = patch_saving_functions(tokenizer)

    if token is None and push_to_hub:
        token = get_token()

    if save_method in ("merged_4bit_forced", "forced_merged_4bit"):
        save_method = "merged_4bit"

    if (
        not push_to_hub
        and not _is_adapter_save_method(save_method)
        and is_main_process
        and _is_main_rank()
    ):
        _move_aside_lora_adapter(save_directory)

    _is_peft = isinstance(model, PeftModel)
    if not _is_peft:
        if _defer_to_main_process(is_main_process):
            return
        from unsloth.models.gguf_packed import is_gguf_packed_model, write_gguf_dense_base

        if is_gguf_packed_model(model):
            # transformers cannot read GGUF blocks as a checkpoint: write the dequantized weights.
            if state_dict is not None:
                raise ValueError(_GGUF_PACKED_STATE_DICT_REFUSAL)
            if "16bit" not in save_method:
                raise RuntimeError(
                    "Unsloth: this model's base weights stay packed in their GGUF blocks, so it saves as "
                    '`save_method = "merged_16bit"` (dequantized) or, before merging, as a LoRA adapter.'
                )
            print(f"Unsloth: Saving the dequantized GGUF model to '{save_directory}' ...")
            write_gguf_dense_base(
                model,
                save_directory,
                dtype = torch.float32 if _requests_float32(dtype) else None,
                max_shard_bytes = _shard_bytes(max_shard_size),
            )
            _release_layout_for_merged_save(model, save_directory, save_method)
            if getattr(model, "generation_config", None) is not None:
                model.generation_config.save_pretrained(save_directory)
            if tokenizer is not None:
                with _left_padding_side(tokenizer, model):
                    tokenizer.save_pretrained(save_directory)
            print(f"Unsloth: Model saved successfully to '{save_directory}'")
            return

        from unsloth.models.quantized_base_export import (
            dense_state_dict,
            has_bnb_weights,
            has_torchao_weights,
            quantized_base_format,
            saved_as_dense,
            write_base_checkpoint_16bit,
        )

        _dense_base = "16bit" in save_method and quantized_base_format(model) is not None
        _quantized_weights = (
            "16bit" in save_method
            and state_dict is None
            and (has_bnb_weights(model) or has_torchao_weights(model))
        )
        if (
            (_dense_base or _quantized_weights)
            and state_dict is None
            and variant is None
            and safe_serialization is not False
            and max_shard_size == "5GB"  # streaming keeps the source's shards
            and write_base_checkpoint_16bit(
                model, tokenizer, save_directory, token = token, dtype = dtype
            )
        ):
            _release_layout_for_merged_save(model, save_directory, save_method)
            return

        _save_kwargs = dict(
            safe_serialization = safe_serialization,
            max_shard_size = max_shard_size,
            variant = variant,
        )
        # Check the original save_pretrained: the patched one may hide whether it honours safe_serialization.
        _real_save = getattr(model, "original_model_save_pretrained", model.save_pretrained)
        if safe_serialization is False and _attached_mtp_head(model) is not None:
            # The trained head is stitched into safetensors checkpoints only; refuse before writing.
            raise ValueError(
                "Unsloth: a model with a trained MTP head saves as safetensors; drop `safe_serialization = False`."
            )
        if safe_serialization is False and not _honours_safe_serialization(_real_save):
            logger.warning_once(
                "Unsloth: this transformers always writes safetensors, so "
                "`safe_serialization = False` was not applied and the export is not a pickle."
            )
        is_qwen3_5_vlm = _is_qwen3_5_vlm(model)
        if _dense_base or _quantized_weights:
            state_dict = dense_state_dict(
                model, state_dict, dtype = torch.float32 if _requests_float32(dtype) else None
            )
            _dense = saved_as_dense(model, state_dict, save_directory)
        else:
            _dense = nullcontext()
        if ("16bit" in save_method or is_qwen3_5_vlm) and state_dict is None:
            state_dict = model.state_dict()
        if "16bit" in save_method and getattr(model, "_unsloth_onthefly_fp4", 0):
            # Decode before any cast: an FP4 global scale above 65504 is inf in float16, which decodes to zeros.
            from unsloth.models.onthefly_quant import _dense_state_dict
            state_dict = _dense_state_dict(
                model, state_dict, dtype = torch.float32 if _requests_float32(dtype) else None
            )
        _cast_shards = None
        if "16bit" in save_method:
            # Keep the model's own 16-bit dtype: casting between fp16 and bf16 can turn large values into inf.
            _model_dtype = getattr(model, "dtype", None)
            _target_dtype = (
                torch.float32
                if _requests_float32(dtype)
                else _model_dtype
                if _model_dtype in (torch.float16, torch.bfloat16)
                else (torch.bfloat16 if _device_supports_bf16() else torch.float16)
            )
            _config_dtype = (
                _target_dtype
                if _requests_float32(dtype)
                else None
                if _model_dtype == _target_dtype
                else _dtype_to_load_a_save_in(model, state_dict, _target_dtype)
            )
            if (
                os.environ.get("UNSLOTH_SAVE_EAGER_CAST", "0") != "1"
                and (safe_serialization is not False or not _honours_safe_serialization(_real_save))
                and state_dict
                and all(type(v) in (torch.Tensor, torch.nn.Parameter) for v in state_dict.values())
            ):
                _cast_shards = _CastShardsOnWrite(model, state_dict, _target_dtype, max_shard_size)
                state_dict = _cast_shards.state_dict
                _save_kwargs["max_shard_size"] = _cast_shards.max_shard_size
            elif _requests_float32(dtype):
                # On the CPU: a float32 copy of a 16-bit model would double its GPU footprint.
                state_dict = {
                    k: v.to(device = "cpu", dtype = torch.float32) if v.is_floating_point() else v
                    for k, v in state_dict.items()
                }
            else:
                state_dict = _cast_state_dict_16bit(model, state_dict, _target_dtype)
        if is_qwen3_5_vlm:
            state_dict = _qwen3_5_vlm_state_dict_for_save(state_dict)
        if _attached_mtp_head(model) is not None:
            # A head registered as a submodule would be written under its attribute name; it is stitched in after the save.
            if state_dict is None:
                state_dict = model.state_dict()
            state_dict = {k: v for k, v in state_dict.items() if "_unsloth_mtp_head." not in k}
        if state_dict is not None:
            _save_kwargs["state_dict"] = state_dict

        # BEFORE the write: transformers 5 pops tensors out of a supplied state dict as it writes.
        _written_tensor_names = list(state_dict.keys()) if state_dict is not None else None
        # References only: transformers 5 pops the dict it is given, an eager re-save needs it back.
        _uncast_state_dict = dict(state_dict) if _cast_shards is not None else None

        print(f"Unsloth: Saving full fine-tuned model to '{save_directory}' ...")
        with _internal_mtp_save(), _gguf_dense_load_saveable(model), _dense:
            with (
                _cast_shards if _cast_shards is not None else nullcontext(),
                _replaces_the_other_layout(save_directory, variant),
            ):
                model.save_pretrained(save_directory, **_save_kwargs)
            if _cast_shards is not None and not _cast_shards.engaged:
                # This transformers wrote through another function, uncast: write it again eagerly.
                _save_kwargs["max_shard_size"] = max_shard_size
                if _requests_float32(dtype):
                    _save_kwargs["state_dict"] = {
                        k: v.to(device = "cpu", dtype = torch.float32) if v.is_floating_point() else v
                        for k, v in _uncast_state_dict.items()
                    }
                else:
                    _save_kwargs["state_dict"] = _cast_state_dict_16bit(
                        model, _uncast_state_dict, _target_dtype
                    )
                with _replaces_the_other_layout(save_directory, variant):
                    model.save_pretrained(save_directory, **_save_kwargs)
            elif _cast_shards is not None:
                _restamp_index_total_size(save_directory, variant)
        _uncast_state_dict = None
        _release_layout_for_merged_save(model, save_directory, save_method)
        if "16bit" in save_method and _config_dtype is not None:
            _stamp_saved_config_dtype(save_directory, _config_dtype)
        if (
            _stitch_mtp_head(model, save_directory) is not None
            and _written_tensor_names is not None
        ):
            _written_tensor_names = _written_tensor_names + _mtp_head_tensor_names(model)
        # Guarded: an older zoo must not raise once the weights are already on disk.
        try:
            from unsloth_zoo.saving_utils import reconcile_mtp_config

            # `_checkpoint_tensor_names` declines to unpickle an unindexed .bin, so pass the written names.
            reconcile_mtp_config(save_directory, tensor_names = _written_tensor_names)
        except ImportError:
            pass
        if tokenizer is not None:
            with _left_padding_side(tokenizer, model):
                tokenizer.save_pretrained(save_directory)

        print(f"Unsloth: Model saved successfully to '{save_directory}'")
    elif _is_adapter_save_method(save_method):
        unsloth_save_model(
            model,
            tokenizer,
            save_directory = save_directory,
            # Canonical spelling: unsloth_save_model would turn " lora " into "_lora_" and raise.
            save_method = "lora",
            push_to_hub = push_to_hub,
            token = token,
            is_main_process = is_main_process,
            state_dict = state_dict,
            save_function = save_function,
            max_shard_size = max_shard_size,
            safe_serialization = safe_serialization,
            variant = variant,
            save_peft_format = save_peft_format,
            use_temp_dir = use_temp_dir,
            commit_message = commit_message,
            private = private,
            create_pr = create_pr,
            revision = revision,
            commit_description = commit_description,
            tags = tags,
            temporary_location = temporary_location,
            maximum_memory_usage = maximum_memory_usage,
            datasets = datasets,
        )
    elif save_method == "merged_16bit" and _inkling2_writer_saves(model):
        # Generic merge can't place Inkling 2 LoRA. Its writer has no rank guard, fixed shard names: main rank only.
        if is_main_process:
            save_inkling2_merged_16bit(
                model,
                tokenizer,
                save_directory,
                push_to_hub = push_to_hub,
                token = token,
                private = private,
                dtype = dtype,
            )
    else:
        raise_if_merging_mistral_format_view(model, save_method)
        raise_if_merging_inkling2(model, save_method)
        raise_if_merging_nemochonk(model, save_method)
        # merged_4bit merges into the live model (no conversion), so every replica must run it.
        in_place = save_method == "merged_4bit"
        if not in_place and _defer_to_main_process(is_main_process, model):
            return
        from unsloth_zoo.saving_utils import merge_and_overwrite_lora

        # An older unsloth_zoo accepts `output_dtype` but still writes the base dtype.
        if dtype is not None and not hasattr(
            sys.modules.get("unsloth_zoo.saving_utils"), "_upcast_shard_to_float32"
        ):
            raise RuntimeError(
                "Unsloth: `dtype` needs a newer unsloth_zoo. Update via "
                "`pip install --upgrade --no-cache-dir unsloth_zoo`."
            )
        if not in_place:
            from unsloth.models.qat_expert_stacks import raise_if_export_cannot_use_trained_stacks
            raise_if_export_cannot_use_trained_stacks(model)
        _trained_rope_factor = _gemma_rope_the_zoo_export_drops(model)
        if _trained_rope_factor is not None and push_to_hub:
            raise RuntimeError(
                "Unsloth: this Gemma model trained with linear RoPE scaling "
                f"(factor {_trained_rope_factor}), which the installed unsloth_zoo leaves out "
                "of a merged upload, so the uploaded model would not match the trained one. "
                "Update via `pip install --upgrade --no-cache-dir unsloth_zoo`, or save "
                "locally with `save_pretrained_merged` and upload that folder."
            )
        from unsloth.models.gguf_packed import gguf_dense_base_for_merge

        _merge_stack = ExitStack()
        if not in_place:
            from unsloth._no_network import cache_with_the_base_of
            from unsloth.models.qat_expert_stacks import release_export_caches

            _merge_stack.callback(release_export_caches)
            _merge_stack.enter_context(cache_with_the_base_of(model))
        try:
            if not in_place and _merge_reads_live_4bit_base(model, save_method):
                from unsloth.models.float8_training import int8_nf4_masters_resident
                _merge_stack.enter_context(int8_nf4_masters_resident(model))
            _gguf_resolver = (
                None
                if in_place
                else _merge_stack.enter_context(
                    gguf_dense_base_for_merge(
                        model,
                        save_directory,
                        # A float32 merge decodes the GGUF blocks in float32, not via bf16.
                        dtype = torch.float32 if _requests_float32(dtype) else None,
                    )
                )
            )
            _converted_base = None if in_place else nemochonk_merge_base(model, token)
            if _gguf_resolver is None and _converted_base is None:
                _converted_base = _subfolder_merge_base(
                    model, token, in_place, None if push_to_hub else save_directory, _merge_stack
                )
            if _gguf_resolver is None and _converted_base is None:
                _prewarm_base_model_hub_cache(
                    model,
                    save_method = save_method,
                    token = token,
                    save_directory = None if push_to_hub else save_directory,
                    float32 = _requests_float32(dtype),
                )

            # Under FSDP2 the gathered packed 4-bit base waits on the CPU: merge it one layer at a time on its GPU.
            streamed = []
            if in_place and getattr(model.config, "quantization_config", None):
                from .models.fsdp2_save import merge_4bit_lora_layer_by_layer
                streamed = merge_4bit_lora_layer_by_layer(model)
            # A GGUF merge base is the live (residual-init rewritten) base, not the original checkpoint.
            relative = (
                nullcontext()
                if in_place or _gguf_resolver is not None
                else lora_relative_to_original_base(model)
            )
            # Merge into the temporary 16-bit copy itself, then move it: a second full copy needs twice the disk.
            reuse_gguf = (
                _gguf_resolver is not None
                and save_method == "merged_16bit"
                and dtype is None
                and not push_to_hub
                and _is_new_or_empty_folder(save_directory)
                and os.environ.get("UNSLOTH_GGUF_REUSE_MERGE_BASE", "1") != "0"
            )
            merge_directory = _gguf_resolver() if reuse_gguf else save_directory
            # The 16-bit merge keeps the files of the base model. An older unsloth_zoo has no such argument.
            import inspect

            merge_parameters = inspect.signature(merge_and_overwrite_lora).parameters
            shard_size = (
                {"max_shard_size": _shard_bytes(max_shard_size)}
                if in_place and "max_shard_size" in merge_parameters
                else {}
            )
            with (
                relative,
                _unmerge_flags_on_error(streamed),
                _zoo_merges_a_subfolder(_converted_base),
            ):
                merge_and_overwrite_lora(
                    _gguf_resolver or _converted_base or _merge_base_resolver(in_place),
                    model = model,
                    tokenizer = tokenizer,
                    save_directory = merge_directory,
                    push_to_hub = push_to_hub,
                    private = private,
                    token = token,
                    save_method = save_method,
                    output_dtype = dtype,
                    low_disk_space_usage = True,
                    use_temp_file = False,
                    **shard_size,
                )
            if reuse_gguf:
                # A new folder, as the temporary one is readable by its owner only.
                os.makedirs(save_directory, exist_ok = True)
                _move_merged_model(merge_directory, save_directory)
                print(f"Unsloth: Saved the merged model to `{save_directory}`")
        finally:
            _merge_stack.close()
        # Pushes with an attached head were rerouted to a local save above.
        if not push_to_hub:
            if _trained_rope_factor is not None and _is_main_rank():
                _write_trained_gemma_rope(model, save_directory, _trained_rope_factor)
            _untied_vocab = _untied_trained_vocab(model) if "16bit" in save_method else None
            if _untied_vocab is not None and _is_main_rank():
                _untie_merged_checkpoint(save_directory, *_untied_vocab[0], embed = _untied_vocab[1])
            _stitch_mtp_head(model, save_directory)
            _release_layout_for_merged_save(model, save_directory, save_method)
        elif "16bit" in save_method and is_main_process:
            _push_lfm3_audio_release_config(model, save_directory, token = token)

    if push_to_hub and datasets:
        try:
            from huggingface_hub import metadata_update
            save_dir, _ = _determine_username(save_directory, None, token)
            metadata_update(save_dir, {"datasets": datasets}, overwrite = True, token = token)
        except Exception as e:
            logger.warning_once(
                f"Unsloth: Could not update datasets metadata for {save_directory}: {e}"
            )

    return


def _fsdp2_save_arguments(fn, self, args, kwargs):
    """The call's arguments by name; {} when neither `fn` nor the wrapped original save_pretrained binds."""
    import inspect

    targets = [(fn, (self,) + tuple(args))]
    original = getattr(self, "original_model_save_pretrained", None)
    if callable(original):
        targets.append((original, tuple(args)))
    for target, positional in targets:
        try:
            signature = inspect.signature(target)
            bound = signature.bind_partial(*positional, **kwargs)
        except (TypeError, ValueError):
            continue
        if any(p.kind is p.VAR_POSITIONAL for p in signature.parameters.values()):
            continue
        arguments = dict(bound.arguments)
        for p in signature.parameters.values():
            if p.kind is p.VAR_KEYWORD:
                arguments.update(arguments.pop(p.name, {}))
        return arguments
    return dict(kwargs)


def _fsdp2_peft_saved_frozen(model, arguments):
    """Frozen params a PEFT adapter save writes: all adapters, `modules_to_save`, and embeddings unless disabled."""
    adapters = set(getattr(model, "peft_config", None) or {})
    # By module name, not parameter identity: the gather reshards first, which can replace parameter objects.
    embeddings = []
    if arguments.get("save_embedding_layers", "auto") is not False:
        names = {id(m): n for n, m in model.named_modules()}
        for getter in ("get_input_embeddings", "get_output_embeddings"):
            try:
                module = getattr(model, getter)()
            except Exception:
                module = None
            # PEFT copies every entry under the embedding module (a decoder bias too), not just weight.
            if module is not None and id(module) in names:
                embeddings.append(names[id(module)] + ".")

    def include(name, param):
        parts = name.split(".")
        return (
            any(name.startswith(prefix) for prefix in embeddings)
            or "modules_to_save" in parts
            or any(a in parts for a in adapters)
        )

    return include


def _fsdp2_lora_gguf_frozen(model, arguments):
    """Frozen params a LoRA GGUF export reads: the adapter save's, plus per-expert scales."""
    saved = _fsdp2_peft_saved_frozen(model, arguments)
    config = getattr(model, "config", None)
    scales = tuple(
        "." + scale
        for scale in (
            _GGUF_LORA_FUSED_EXPERT_STACKS.get(getattr(c, "model_type", None))
            for c in (config, getattr(config, "text_config", None))
        )
        if scale
    )
    return lambda name, param: saved(name, param) or name.endswith(scales)


def _fsdp2_collective_save(
    trainable_only,
    offload_to_cpu = None,
    offload_4bit = False,
    gather_options = None,
):
    """Under FSDP2 every rank must call the save: shards are gathered, rank 0 writes, the others return None."""

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            from .models.fsdp2_save import fsdp2_units, fsdp2_gathered, fsdp2_gather_active

            if fsdp2_gather_active() or not fsdp2_units(self):
                return fn(self, *args, **kwargs)
            arguments = _fsdp2_save_arguments(fn, self, args, kwargs)
            if arguments.get("state_dict") is not None:
                return fn(self, *args, **kwargs)
            only = trainable_only(self, args, kwargs)
            include = _fsdp2_peft_saved_frozen(self, arguments) if only else None
            if _fsdp2_rank() == 0:
                print(
                    "Unsloth: FSDP2 save: gathering the "
                    + ("trainable" if only else "sharded")
                    + " weights to rank 0, which writes. Every rank must make this call."
                )
            offload = True if offload_to_cpu is None else offload_to_cpu(self, args, kwargs)
            options = dict(offload_to_cpu = offload, offload_4bit = offload_4bit)
            if gather_options is not None and not only:
                options.update(gather_options(self, args, kwargs))
            from .models.fsdp2_save import needs_the_whole_base

            skip = options.pop("skip", None)
            if skip:
                # The weights the merge reads from the checkpoint stay on their cards.
                try:
                    with fsdp2_gathered(self, skip = skip, **options) as writer:
                        return None if writer is False else fn(self, *args, **kwargs)
                except Exception as error:
                    if not needs_the_whole_base(error):
                        raise
                    _say_the_whole_base_is_gathered()
            with fsdp2_gathered(
                self,
                trainable_only = only,
                include = include,
                **options,
            ) as writer:
                if writer is False:
                    return None
                return fn(self, *args, **kwargs)

        return wrapper

    return decorate


def _refuse_offloaded_gguf_experts(model):
    params = model.parameters() if isinstance(model, torch.nn.Module) else ()
    if any(getattr(p, "packed_format", None) == "gguf" and p.numel() == 0 for p in params):
        raise ValueError(
            "Unsloth: save_pretrained and push_to_hub cannot write a GGUF model without a LoRA adapter while "
            "offload_layers keeps its experts outside the GPU. Nothing was saved. Use save_pretrained_merged or "
            "push_to_hub_merged instead: they write the same weights in 16 bit."
        )


def say_lora_is_not_uploaded(save_directory):
    print(
        f"Unsloth: the LoRA is saved in {save_directory}, but NOT uploaded: PEFT ignores push_to_hub in "
        f"save_pretrained. Upload the saved files with: hf upload YOUR_NAME/REPO_NAME {save_directory}"
    )


def _tp_collective_save(method):
    """Tensor parallel: all ranks must call save (rank 0 writes, others wait); own `state_dict` passes through."""

    def decorate(fn):
        def save(self, *args, **kwargs):
            if not isinstance(self, PeftModel):
                whole_layers_for_export(self)  # on every rank, before the shards are gathered
            if isinstance(self, torch.nn.Module) and _is_unsloth_pipeline_parallel(self):
                from .models import tp_replica

                arguments = _fsdp2_save_arguments(fn, self, args, kwargs)
                if method == "save_pretrained" and isinstance(self, PeftModel):
                    from .models.pp_env import pp_copy_saved_adapter
                    if pp_copy_saved_adapter(self, arguments.get("save_directory")):
                        return None
                if not tp_replica._ACTIVE and arguments.get("state_dict") is None:
                    from .models.pp_env import pp_collective, pp_push_adapter, pp_save_adapter

                    if method == "save_pretrained" and isinstance(self, PeftModel):
                        return pp_save_adapter(self, args, kwargs)
                    if method == "push_to_hub" and isinstance(self, PeftModel):
                        safe = arguments.get("safe_serialization")
                        options = {} if safe is None else {"safe_serialization": safe}
                        return pp_push_adapter(self, lambda: fn(self, *args, **kwargs), options)
                    if method == "save_pretrained" and not isinstance(self, PeftModel):
                        from .models.pp_env import pp_saves_whole
                        if pp_saves_whole(self):
                            if arguments.get("safe_serialization", True) is None:
                                del arguments["safe_serialization"]
                            stage = self.__dict__["_unsloth_pp_stage"]
                            return stage.save_model(arguments.pop("save_directory"), **arguments)
                    _refuse_model_parallel_export(self, method)
                    return pp_collective(self, method, lambda: fn(self, *args, **kwargs))
            elif isinstance(self, torch.nn.Module) and _is_unsloth_tensor_parallel(self):
                from .models.tp_replica import collective_applies, tp_collective
                arguments = _fsdp2_save_arguments(fn, self, args, kwargs)
                if arguments.get("state_dict") is None and collective_applies(self):
                    adapter = isinstance(self, PeftModel) and not torch.is_inference_mode_enabled()
                    select = "adapters" if adapter else "all"
                    return tp_collective(self, method, lambda: fn(self, *args, **kwargs), select)
            elif getattr(self, "__dict__", {}).get(
                "_unsloth_tp_world_save"
            ) or _plain_data_parallel_push(self, method, fn, args, kwargs):
                from .models.tp_replica import tp_world_push
                return tp_world_push(method, lambda: fn(self, *args, **kwargs))
            return fn(self, *args, **kwargs)

        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            result = save(self, *args, **kwargs)
            if (
                method == "save_pretrained"
                and kwargs.get("push_to_hub")
                and isinstance(self, PeftModel)
            ):
                if _fsdp2_rank() == 0:
                    say_lora_is_not_uploaded(
                        kwargs.get("save_directory", args[0] if args else None)
                    )
            return result

        return wrapper

    return decorate


def _fsdp2_world():
    import torch.distributed as dist
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def _holds_whole_replica(model):
    """Plain DDP / context parallel: this process holds the whole model, as every other one does."""
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return False
    if not isinstance(model, torch.nn.Module):
        return False
    from .models.fsdp2_save import fsdp2_units

    return not fsdp2_units(model) and not _is_fsdp1(model)


def _plain_data_parallel_push(model, method, fn, args, kwargs):
    """Plain DDP Hub upload: weights are identical on every rank, so rank 0 alone uploads."""
    return _holds_whole_replica(model) and (
        method == "push_to_hub"
        or bool(_fsdp2_save_arguments(fn, model, args, kwargs).get("push_to_hub"))
    )


def _fsdp2_rank():
    import torch.distributed as dist
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def _say_the_whole_base_is_gathered():
    if _fsdp2_rank() == 0:
        print("Unsloth: this model's merge needs the whole base: gathering all of it.")


def _merged_save_method(args, kwargs):
    # Positional order: (save_directory, tokenizer, save_method, ...).
    method = (
        kwargs["save_method"]
        if "save_method" in kwargs
        else (args[2] if len(args) > 2 else "merged_16bit")
    )
    if isinstance(method, str):
        method = method.lower().strip().replace("-", "_").replace(" ", "_")
    return method


def _fsdp2_merged_offload(model, args, kwargs):
    if _merged_save_method(args, kwargs) not in (
        "merged_4bit",
        "merged_4bit_forced",
        "forced_merged_4bit",
    ):
        return True
    from .models.fsdp2_save import offload_all_but_4bit_merge_operands
    return offload_all_but_4bit_merge_operands(model)


def _fsdp2_merged_gather_options(model, args, kwargs):
    from .models.fsdp2_save import merged_save_gather_options, weights_read_from_the_checkpoint

    method = _merged_save_method(args, kwargs)
    options = merged_save_gather_options(model, method)
    if method == "merged_16bit" and isinstance(model, PeftModel):
        options["skip"] = weights_read_from_the_checkpoint(model)
    return options


@_model_parallel_refuses_save("save_pretrained_merged")
@_ddp_export_once("save_pretrained_merged")
@_fsdp2_collective_save(
    lambda self, args, kwargs: isinstance(self, PeftModel)
    and _is_adapter_save_method(_merged_save_method(args, kwargs)),
    # Packed 4-bit weights are staged on CPU; merged_4bit keeps their LoRA weights on GPU; all others go to CPU.
    offload_to_cpu = lambda self, args, kwargs: _fsdp2_merged_offload(self, args, kwargs),
    gather_options = _fsdp2_merged_gather_options,
)
@_checks_the_hub_for_old_files
def unsloth_generic_save_pretrained_merged(
    self,
    save_directory: Union[str, os.PathLike],
    tokenizer = None,
    save_method: str = "merged_16bit",  # ["lora", "merged_16bit", "merged_4bit", "fp8", "mxfp4", "nvfp4", "mxfp8"]
    push_to_hub: bool = False,
    token: Optional[Union[str, bool]] = None,
    is_main_process: bool = True,
    state_dict: Optional[dict] = None,
    save_function: Callable = torch.save,
    max_shard_size: Union[int, str] = "5GB",
    safe_serialization: bool = True,
    variant: Optional[str] = None,
    save_peft_format: bool = True,
    tags: List[str] = None,
    temporary_location: str = "_unsloth_temporary_saved_buffers",
    maximum_memory_usage: float = 0.75,
    datasets: Optional[List[str]] = None,
    calibration_dataset = None,
    num_calibration_samples: int = 512,
    max_seq_length: int = 2048,
    install_missing_dependencies: bool = True,
    dtype = None,
):
    """
    Same as .push_to_hub(...) except 4bit weights are auto
    converted to float16 with as few overhead as possible.

    Choose for `save_method` to be either:
    1. `merged_16bit`: Merge LoRA into float16 weights. Useful for GGUF / llama.cpp.
    2.  `merged_4bit`: Merge LoRA into int4 weights. Useful for DPO / HF inference.
    3.  `lora`: Save the LoRA adapter itself, with no merging: `adapter_config.json`
        plus `adapter_model.safetensors`, and no base-model weights at all (the adapter
        is written as `adapter_model.bin` instead when `safe_serialization = False`).
        Passing `tokenizer` also writes that tokenizer's files, exactly as the merge
        methods do. Useful for HF inference.
        `lora_server`: the same adapter, laid out for vLLM and SGLang. Load the `lora` save in Unsloth, PEFT and GGUF.
    4.  FP8 / FP4 compressed export for vLLM via llm-compressor:
        `fp8` (dynamic W8A8), `mxfp4`, `nvfp4` (W4A4), `mxfp8`. The LoRA is merged to 16bit at
        `save_directory`, then a quantized checkpoint is written to `save_directory + "-<fmt>"`.
        `nvfp4` needs calibration data (defaults to ultrachat; override with `calibration_dataset`).
        For GPT-OSS `mxfp4` is its own format instead: the LoRA merged into the packed base, in `save_directory`.
        Pass ``install_missing_dependencies=False`` to never auto-install llm-compressor.

    `dtype` (merged_16bit only): None keeps the base checkpoint's dtype (bfloat16 / float16).
    `torch.float32` (or "float32") writes float32 safetensors without rounding the merged
    LoRA delta back to 16 bits; shards are streamed, so peak RAM stays about one tensor.

    `safe_serialization` defaults to safetensors, and `None` means the same. `False` asks for a pickle.
    """
    _assert_export_target_is_not_base_with_lora_layers(self)
    # Must precede the compressed / torchao dispatch, whose helpers install runtimes and create the Hub repo.
    if (
        isinstance(self, PeftModel)
        and getattr(self, "_unsloth_reap_report", None)
        and not getattr(self, "_unsloth_reap_saved", None)
    ):
        raise RuntimeError(
            "Unsloth: this model was REAP pruned in memory only, but this save would use the base "
            f"checkpoint `{self.config._name_or_path}`, which still has every expert. Nothing was "
            'written. Call `reap_prune(..., save_directory = "pruned_model")` (or save the pruned '
            "model and load it again) before `get_peft_model`."
        )
    if is_lora_server(save_method):
        return save_lora_server(
            self,
            save_directory,
            tokenizer,
            push_to_hub = push_to_hub,
            token = token,
            is_main_process = is_main_process,
            state_dict = state_dict,
            tags = tags,
            datasets = datasets,
        )
    if tokenizer is None:
        logger.warning_once(
            "Unsloth: You're not saving a tokenizer as well?\n"
            "You can do it separately via `tokenizer.save_pretrained(...)`"
        )

    _gpt_oss_method = _gpt_oss_mxfp4_method(self, save_method, token)
    save_method = _gpt_oss_method or save_method
    if _gpt_oss_method != "mxfp4":
        # Relative paths under /kaggle/working that do not fit its ~20GB disk move to /tmp.
        save_directory = _preflight_merge_disk(
            self,
            save_directory,
            save_method,
            push_to_hub = push_to_hub,
            state_dict = state_dict,
            # Without an adapter, unsloth_generic_save writes a supplied state_dict, not the resident model.
            forwards_state_dict = True,
            # With an adapter, unsloth_generic_save runs merge_and_overwrite_lora.
            writer_runs_merge_guard = True,
            widen_to_float32 = _requests_float32(dtype),
        )

    _compressed = None if _gpt_oss_method else _normalize_compressed_method(save_method)
    if _compressed is not None:
        scheme, needs_calibration, suffix = _compressed
        _unsloth_save_compressed_tensors(
            model = self,
            save_directory = save_directory,
            tokenizer = tokenizer,
            scheme = scheme,
            needs_calibration = needs_calibration,
            suffix = suffix,
            push_to_hub = push_to_hub,
            token = token,
            is_main_process = is_main_process,
            calibration_dataset = calibration_dataset,
            num_calibration_samples = num_calibration_samples,
            max_seq_length = max_seq_length,
            install_missing_dependencies = install_missing_dependencies,
            state_dict = state_dict,
            save_function = save_function,
            max_shard_size = max_shard_size,
            safe_serialization = safe_serialization,
            variant = variant,
            save_peft_format = save_peft_format,
            tags = tags,
            temporary_location = temporary_location,
            maximum_memory_usage = maximum_memory_usage,
            datasets = datasets,
        )
        _collect_garbage()
        return

    _torchao = _normalize_torchao_method(save_method)
    if _torchao is not None:
        kind, suffix = _torchao
        _unsloth_save_torchao(
            model = self,
            save_directory = save_directory,
            tokenizer = tokenizer,
            kind = kind,
            suffix = suffix,
            push_to_hub = push_to_hub,
            token = token,
            is_main_process = is_main_process,
            state_dict = state_dict,
            save_function = save_function,
            max_shard_size = max_shard_size,
            safe_serialization = safe_serialization,
            variant = variant,
            save_peft_format = save_peft_format,
            tags = tags,
            temporary_location = temporary_location,
            maximum_memory_usage = maximum_memory_usage,
            datasets = datasets,
        )
        _collect_garbage()
        return

    arguments = dict(locals())
    arguments["model"] = self
    del arguments["self"]
    del arguments["_compressed"]
    del arguments["_gpt_oss_method"]
    del arguments["_torchao"]
    del arguments["calibration_dataset"]
    del arguments["num_calibration_samples"]
    del arguments["max_seq_length"]
    del arguments["install_missing_dependencies"]
    unsloth_generic_save(**arguments)
    _collect_garbage()


# Every rank must call it; rank 0 gathers, merges and uploads.
@_model_parallel_refuses_save("push_to_hub_merged")
@_ddp_export_once("push_to_hub_merged")
@_fsdp2_collective_save(
    lambda self, args, kwargs: isinstance(self, PeftModel)
    and _is_adapter_save_method(_merged_save_method(args, kwargs)),
    offload_to_cpu = lambda self, args, kwargs: _fsdp2_merged_offload(self, args, kwargs),
    gather_options = _fsdp2_merged_gather_options,
)
@_checks_the_hub_for_old_files
def unsloth_generic_push_to_hub_merged(
    self,
    repo_id: str,
    tokenizer = None,
    save_method: str = "merged_16bit",
    use_temp_dir: Optional[bool] = None,
    commit_message: Optional[str] = "Trained with Unsloth",
    private: Optional[bool] = None,
    token: Union[bool, str, None] = None,
    max_shard_size: Union[int, str, None] = "5GB",
    create_pr: bool = False,
    safe_serialization: bool = True,
    revision: str = None,
    commit_description: str = "Upload model trained with Unsloth 2x faster",
    tags: Optional[List[str]] = None,
    temporary_location: str = "_unsloth_temporary_saved_buffers",
    maximum_memory_usage: float = 0.75,
    datasets: Optional[List[str]] = None,
    calibration_dataset = None,
    num_calibration_samples: int = 512,
    max_seq_length: int = 2048,
    install_missing_dependencies: bool = True,
    dtype = None,
):
    """
    Same as .push_to_hub(...) except 4bit weights are auto
    converted to float16 with as few overhead as possible.

    Choose for `save_method` to be either:
    1. `merged_16bit`: Merge LoRA into float16 weights. Useful for GGUF / llama.cpp.
    2.  `merged_4bit`: Merge LoRA into int4 weights. Useful for DPO / HF inference.
    3.  `lora`: Save the LoRA adapter itself, with no merging: `adapter_config.json`
        plus `adapter_model.safetensors`, and no base-model weights at all (the adapter
        is written as `adapter_model.bin` instead when `safe_serialization = False`).
        Passing `tokenizer` also writes that tokenizer's files, exactly as the merge
        methods do. Useful for HF inference.
        `lora_server`: the same adapter, laid out for vLLM and SGLang. Load the `lora` save in Unsloth, PEFT and GGUF.
    4.  FP8 / FP4 compressed export for vLLM: `fp8`, `mxfp4`, `nvfp4`, `mxfp8`.
        For GPT-OSS `mxfp4` is its own format instead: the LoRA merged into the packed base.
        Pass ``install_missing_dependencies=False`` to never auto-install llm-compressor.

    `dtype` (merged_16bit only): None keeps the base checkpoint's dtype (bfloat16 / float16).
    `torch.float32` (or "float32") writes float32 safetensors without rounding the merged
    LoRA delta back to 16 bits; shards are streamed, so peak RAM stays about one tensor.

    `safe_serialization` defaults to safetensors, and `None` means the same. `False` asks for a pickle.
    """
    _assert_export_target_is_not_base_with_lora_layers(self)
    # Must precede the compressed / torchao dispatch, whose helpers install runtimes and create the Hub repo.
    if (
        isinstance(self, PeftModel)
        and getattr(self, "_unsloth_reap_report", None)
        and not getattr(self, "_unsloth_reap_saved", None)
    ):
        raise RuntimeError(
            "Unsloth: this model was REAP pruned in memory only, but this save would use the base "
            f"checkpoint `{self.config._name_or_path}`, which still has every expert. Nothing was "
            'written. Call `reap_prune(..., save_directory = "pruned_model")` (or save the pruned '
            "model and load it again) before `get_peft_model`."
        )
    if is_lora_server(save_method):
        return save_lora_server(
            self,
            repo_id,
            tokenizer,
            push_to_hub = True,
            token = token,
            private = private,
            commit_message = commit_message,
            commit_description = commit_description,
            create_pr = create_pr,
            revision = revision,
            tags = tags,
            datasets = datasets,
        )
    if tokenizer is None:
        logger.warning_once(
            "Unsloth: You're not saving a tokenizer as well?\n"
            "You can do it separately via `tokenizer.push_to_hub(...)`"
        )

    _gpt_oss_method = _gpt_oss_mxfp4_method(self, save_method, token)
    save_method = _gpt_oss_method or save_method
    _compressed = None if _gpt_oss_method else _normalize_compressed_method(save_method)
    if _compressed is not None:
        scheme, needs_calibration, suffix = _compressed
        _unsloth_save_compressed_tensors(
            model = self,
            save_directory = repo_id,
            tokenizer = tokenizer,
            scheme = scheme,
            needs_calibration = needs_calibration,
            suffix = suffix,
            push_to_hub = True,
            token = token,
            private = private,
            commit_message = commit_message,
            commit_description = commit_description,
            create_pr = create_pr,
            revision = revision,
            calibration_dataset = calibration_dataset,
            num_calibration_samples = num_calibration_samples,
            max_seq_length = max_seq_length,
            install_missing_dependencies = install_missing_dependencies,
            use_temp_dir = use_temp_dir,
            max_shard_size = max_shard_size,
            safe_serialization = safe_serialization,
            tags = tags,
            temporary_location = temporary_location,
            maximum_memory_usage = maximum_memory_usage,
            datasets = datasets,
        )
        _collect_garbage()
        return

    _torchao = _normalize_torchao_method(save_method)
    if _torchao is not None:
        kind, suffix = _torchao
        _unsloth_save_torchao(
            model = self,
            save_directory = repo_id,
            tokenizer = tokenizer,
            kind = kind,
            suffix = suffix,
            push_to_hub = True,
            token = token,
            is_main_process = True,
            private = private,
            commit_message = commit_message,
            commit_description = commit_description,
            create_pr = create_pr,
            revision = revision,
            use_temp_dir = use_temp_dir,
            max_shard_size = max_shard_size,
            safe_serialization = safe_serialization,
            tags = tags,
            temporary_location = temporary_location,
            maximum_memory_usage = maximum_memory_usage,
            datasets = datasets,
        )
        _collect_garbage()
        return

    arguments = dict(locals())
    arguments["model"] = self
    arguments["save_directory"] = repo_id
    arguments["push_to_hub"] = True
    del arguments["self"]
    del arguments["repo_id"]
    del arguments["_compressed"]
    del arguments["_gpt_oss_method"]
    del arguments["_torchao"]
    del arguments["calibration_dataset"]
    del arguments["num_calibration_samples"]
    del arguments["max_seq_length"]
    del arguments["install_missing_dependencies"]
    unsloth_generic_save(**arguments)
    _collect_garbage()


def _refuse_public_torchao_push(repo_id, private, token):
    if private:
        repo_id, _ = _determine_username(os.fspath(repo_id), None, token)
        _refuse_private_push_to_public_repo(repo_id, private, token = token)


@contextmanager
def _notes_saved_files(item, written):
    """`push_to_hub` saves into a temporary folder and uploads it: adds the names of those files to `written`."""
    save, own = item.save_pretrained, vars(item).get("save_pretrained")

    @functools.wraps(save)
    def save_pretrained(folder, *args, **kwargs):
        result = save(folder, *args, **kwargs)
        written.extend(_names_in(folder))
        return result

    item.save_pretrained = save_pretrained
    try:
        yield
    finally:
        if own is None:
            del item.save_pretrained
        else:
            item.save_pretrained = own


def _push_torchao_model(
    model,
    tokenizer,
    repo_id,
    token,
    private = None,
):
    written = []
    for item in (model, tokenizer):
        # Only Transformers 4 takes these, and without use_temp_dir it saves into a local folder named like the repo.
        keywords = (
            {"safe_serialization": False, "use_temp_dir": True}
            if _honours_safe_serialization(item.push_to_hub)
            else {}
        )
        with _notes_saved_files(item, written):
            item.push_to_hub(repo_id, token = token, private = private, **keywords)
    _say_what_stays_on_the_hub(repo_id, written, token)


def _unsloth_save_torchao_with_attached_config(
    model,
    save_directory: Union[str, os.PathLike],
    tokenizer,
    push_to_hub: bool = False,
    token: Optional[Union[str, bool]] = None,
    private: Optional[bool] = None,
):
    if isinstance(model, (PeftModelForCausalLM, PeftModel)):
        # The LoRA merge cannot read in-place quantized int4 layers: merge in 16-bit, then quantize the reload.
        from .models._qat_lora_merged import warn_base_only_qat_export

        warn_base_only_qat_export(model)
        torchao_config = savable_torchao_config(_merged_torchao_config_for_peft_qat(model))
        untied_lm_head = _peft_untied_lm_head(model)
        _strip_torchao_fake_quantization(model)
        _unsloth_save_torchao_with_given_config(
            model = model,
            save_directory = save_directory,
            tokenizer = tokenizer,
            torchao_config = torchao_config,
            push_to_hub = push_to_hub,
            token = token,
            untied_lm_head = untied_lm_head,
            private = private,
        )
        return

    if push_to_hub:
        _refuse_public_torchao_push(save_directory, private, token)

    with keep_compile_settings():
        _convert_torchao_model(model)

    # TorchAO does not support safe_serialization reliably.
    safe_serialization = False

    with _torchao_hf_quantizer_attached(model):
        if push_to_hub:
            _push_torchao_model(model, tokenizer, save_directory, token, private)
        else:
            with _replaces_the_other_layout(save_directory):
                model.save_pretrained(save_directory, safe_serialization = safe_serialization)
            if _is_main_rank() and not getattr(model, "_hf_peft_config_loaded", False):
                _move_aside_lora_adapter(save_directory)
            tokenizer.save_pretrained(save_directory)


@contextmanager
def _torchao_hf_quantizer_attached(model):
    """transformers 5 fails its tied-weight storage check on torchao tensors without an attached HfQuantizer."""
    if getattr(model, "hf_quantizer", None) is not None or Version(
        importlib_version("transformers")
    ) < Version("5.0.0"):
        yield
        return
    from transformers.quantizers.auto import AutoHfQuantizer

    model.hf_quantizer = AutoHfQuantizer.from_config(
        model.config.quantization_config, pre_quantized = False
    )
    try:
        yield
    finally:
        del model.hf_quantizer


def _plain_vocab_weight(module):
    """The weight a vocab module computes with (embedding LoRA merged in), or None when a linear LoRA or DoRA covers it."""
    if hasattr(module, "modules_to_save"):
        if not getattr(module, "disable_adapters", False):
            for adapter in getattr(module, "active_adapters", None) or []:
                if adapter in module.modules_to_save:
                    module = module.modules_to_save[adapter]
                    break
            else:
                module = module.original_module
        else:
            module = module.original_module
    if len(getattr(module, "lora_A", None) or {}):
        return None
    # An embedding LoRA keeps its factors in lora_embedding_A / _B: use the merged weight.
    lora = module if len(getattr(module, "lora_embedding_A", None) or {}) else None
    while hasattr(module, "base_layer"):
        module = module.base_layer
    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor) or not weight.is_floating_point() or weight.is_meta:
        return None
    if (
        lora is not None
        and not getattr(lora, "merged", False)
        and not getattr(lora, "disable_adapters", False)
    ):
        active = [
            a for a in (getattr(lora, "active_adapters", None) or []) if a in lora.lora_embedding_A
        ]
        if any((getattr(lora, "use_dora", None) or {}).get(a) for a in active):
            return None
        try:
            with torch.no_grad():
                for adapter in active:
                    weight = weight + lora.get_delta_weight(adapter).to(
                        device = weight.device, dtype = weight.dtype
                    )
        except Exception:
            return None
    return weight


def _untied_trained_vocab(model):
    """Separately trained lm_head / embed of a tied-config PEFT model, else None: a tied merge loses one."""
    if not isinstance(model, PeftModel):
        return None
    configs = [getattr(model, "config", None)]
    configs.append(getattr(configs[0], "text_config", None))
    if not any(getattr(c, "tie_word_embeddings", False) for c in configs if c is not None):
        return None
    try:
        embed, lm_head = model.get_input_embeddings(), model.get_output_embeddings()
    except Exception:
        return None
    if embed is None or lm_head is None or embed is lm_head:
        return None
    if not any(hasattr(m, "modules_to_save") for m in (embed, lm_head)):
        return None
    w_embed, w_head = _plain_vocab_weight(embed), _plain_vocab_weight(lm_head)
    if w_embed is None or w_head is None or w_embed.shape != w_head.shape:
        return None
    if w_embed.device == w_head.device and w_embed.data_ptr() == w_head.data_ptr():
        return None
    with torch.no_grad():
        if torch.equal(w_embed, w_head.to(device = w_embed.device, dtype = w_embed.dtype)):
            return None
    names = {id(m): _peft_merged_module_name(n) for n, m in model.named_modules()}
    embed_name, head_name = names.get(id(embed)), names.get(id(lm_head))
    if not embed_name or not head_name:
        return None
    return (head_name + ".weight", w_head), (embed_name + ".weight", w_embed)


def _untie_merged_checkpoint(
    save_directory,
    lm_head_key,
    lm_head_weight,
    embed = None,
):
    """Give a tied merged 16-bit checkpoint its own lm_head; `embed` is the model's own embedding (key, weight)."""
    from safetensors.torch import load_file, save_file

    config_path = os.path.join(save_directory, "config.json")
    with open(config_path, encoding = "utf-8") as f:
        config = json.load(f)
    # Only the configs on lm_head's path, not sibling decoders.
    candidates, node = [config, config.get("text_config")], config
    for part in lm_head_key.split(".")[:-2]:
        node = node.get(f"{part}_config") if isinstance(node, dict) else None
        if not isinstance(node, dict):
            break
        candidates += [node, node.get("text_config")]
    # With `embed` the saved model is tied, so a config without the key defaults to True (Gemma 2).
    tied = [
        c
        for c in candidates
        if isinstance(c, dict) and c.get("tie_word_embeddings", embed is not None)
    ]
    if not tied:
        return

    weight = lm_head_weight.detach().to("cpu").contiguous()
    index_path = os.path.join(save_directory, "model.safetensors.index.json")
    if embed is not None:
        if not _write_untied_head_beside_embedding(
            save_directory, index_path, lm_head_key, weight, *embed
        ):
            return
    elif os.path.exists(index_path):
        with open(index_path, encoding = "utf-8") as f:
            index = json.load(f)
        if lm_head_key not in index["weight_map"]:
            used, shard, i = set(index["weight_map"].values()), "model-lm_head.safetensors", 0
            while shard in used:
                i += 1
                shard = f"model-lm_head-{i}.safetensors"
            save_file(
                {lm_head_key: weight},
                os.path.join(save_directory, shard),
                metadata = {"format": "pt"},
            )
            index["weight_map"][lm_head_key] = shard
            with open(index_path, "w", encoding = "utf-8") as f:
                json.dump(index, f, indent = 2)
    else:
        # The merge keeps the base repo's file name (model.safetensors, consolidated.safetensors, ...).
        files = [
            f
            for f in os.listdir(save_directory)
            if f.endswith(".safetensors") and not f.startswith("adapter_model")
        ]
        if "model.safetensors" in files:
            files = ["model.safetensors"]
        if len(files) != 1:
            return
        path = os.path.join(save_directory, files[0])
        tensors = load_file(path)
        if lm_head_key not in tensors:
            tensors[lm_head_key] = weight
            save_file(tensors, path, metadata = {"format": "pt"})
        del tensors

    for c in tied:
        c["tie_word_embeddings"] = False
    with open(config_path, "w", encoding = "utf-8") as f:
        json.dump(config, f, indent = 2)


def _vocab_keys_on_disk(names, embed_key, lm_head_key):
    """The two keys as the checkpoint spells them: Gemma 3, Ministral 3 and Qwen2.5-VL files keep older prefixes."""
    if embed_key in names:
        return embed_key, lm_head_key
    leaf = "." + embed_key.rsplit(".", 2)[-2] + ".weight"
    found = [n for n in names if n.endswith("model" + leaf)]
    if len(found) != 1:
        return embed_key, lm_head_key
    prefix = found[0][: -len("model" + leaf)]
    # A `language_model.model.` checkpoint nests its lm_head under `language_model.`; others keep it top level.
    return found[0], (prefix if prefix.endswith("language_model.") else "") + lm_head_key.rsplit(
        ".", 2
    )[-2] + ".weight"


def _write_untied_head_beside_embedding(
    save_directory, index_path, lm_head_key, weight, embed_key, embed_weight
):
    """Write lm_head into the embedding's file at its dtype; False (nothing written) when no embedding is found."""
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    index = None
    if os.path.exists(index_path):
        with open(index_path, encoding = "utf-8") as f:
            index = json.load(f)
        weight_map = index.get("weight_map", {})
        embed_key, lm_head_key = _vocab_keys_on_disk(weight_map, embed_key, lm_head_key)
        shard = weight_map.get(embed_key)
    else:
        files = [
            f
            for f in os.listdir(save_directory)
            if f.endswith(".safetensors") and not f.startswith("adapter_model")
        ]
        shard = (
            "model.safetensors"
            if "model.safetensors" in files
            else (files[0] if len(files) == 1 else None)
        )
    if index is None and shard is not None:
        with safe_open(os.path.join(save_directory, shard), framework = "pt") as f:
            embed_key, lm_head_key = _vocab_keys_on_disk(f.keys(), embed_key, lm_head_key)
    tensors = load_file(os.path.join(save_directory, shard)) if shard is not None else {}
    if embed_key not in tensors:
        logger.warning_once(
            f"Unsloth: the trained lm_head differs from the embedding, but `{embed_key}` was not found in "
            f"`{save_directory}`, so the merged model stays tied and keeps only the embedding."
        )
        return False
    path = os.path.join(save_directory, shard)
    dtype = tensors[embed_key].dtype
    added = 0 if lm_head_key in tensors else weight.numel() * dtype.itemsize
    tensors[lm_head_key] = weight.to(dtype).contiguous()
    embed_weight = embed_weight.detach().to(device = "cpu", dtype = dtype)
    if not torch.equal(tensors[embed_key], embed_weight):
        tensors[embed_key] = embed_weight.contiguous()
    tmp = path + ".unsloth_untie"
    save_file(tensors, tmp, metadata = {"format": "pt"})
    del tensors
    os.replace(tmp, path)
    if index is not None:
        index["weight_map"][lm_head_key] = shard
        if isinstance(index.get("metadata", {}).get("total_size"), int):
            index["metadata"]["total_size"] += added
        with open(index_path, "w", encoding = "utf-8") as f:
            json.dump(index, f, indent = 2)
    return True


def _classifier_auto_class(model):
    """Auto class that keeps a classifier's trained head, else None. Reads the class: its config can still name the text model."""
    from unsloth._compressed_quantize import TASK_CLASSES

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    name = type(base).__name__
    return next((f"AutoModel{task}" for task in TASK_CLASSES if name.endswith(task)), None)


def _reload_classes(model, tokenizer, auto_model, auto_processor):
    import transformers

    name = _classifier_auto_class(model)
    config, causal = type(getattr(model, "config", None)), transformers.AutoModelForCausalLM
    if name is not None:
        auto_model = getattr(transformers, name)
    # A model only the text class knows although its config has a vision part, as DeepSeek-V4.1's.
    elif (
        auto_model is not causal
        and config not in getattr(auto_model, "_model_mapping", (config,))
        and config in causal._model_mapping
    ):
        auto_model = causal
    else:
        return auto_model, auto_processor
    if not isinstance(tokenizer, ProcessorMixin):
        auto_processor = transformers.AutoTokenizer
    return auto_model, auto_processor


def _torchao_reload_device_map():
    """Without a card, "auto" reads as offloading, so Transformers moves each layer to a card to quantize it."""
    # torch.accelerator last: in torch 2.6 asking it starts CUDA.
    backends = (
        torch.cuda,
        torch.backends.mps,
        *(getattr(torch, x, None) for x in ("xpu", "accelerator")),
    )
    return "auto" if any(x is not None and x.is_available() for x in backends) else "cpu"


def _torchao_reload_config(model, quant_type):
    """A classifier's head stays in 16 bits: Transformers 5 only skips the last parameter, often a bias."""
    from transformers import TorchAoConfig
    from unsloth._compressed_quantize import task_head

    head = task_head(model.get_base_model() if hasattr(model, "get_base_model") else model)
    return TorchAoConfig(
        quant_type = quant_type, **({"modules_to_not_convert": head} if head else {})
    )


def _unsloth_save_torchao_with_given_config(
    model,
    save_directory: Union[str, os.PathLike],
    tokenizer,
    torchao_config,
    push_to_hub: bool = False,
    token: Optional[Union[str, bool]] = None,
    untied_lm_head = None,
    private: Optional[bool] = None,
):
    """`torchao_config`: https://docs.pytorch.org/ao/main/api_ref_quantization.html#inference-apis-for-quantize"""

    if push_to_hub:
        assert token is not None, "Unsloth: Please specify a token for uploading!"

    assert (
        torchao_config is not None
    ), "Unsloth: Please specify a torchao_config for post-training quantization!"

    arguments = dict(locals())
    arguments["push_to_hub"] = False
    arguments["save_method"] = "merged_16bit"
    del arguments["torchao_config"]
    del arguments["untied_lm_head"]
    torchao_save_directory = os.fspath(save_directory) + "-torchao"
    if push_to_hub:
        _refuse_public_torchao_push(torchao_save_directory, private, token)

    # Stage beside the output, not in TMPDIR: a tmpfs /tmp cannot hold the 16-bit merge.
    import tempfile

    staging_parent = (
        os.getcwd() if push_to_hub else os.path.dirname(os.path.abspath(torchao_save_directory))
    )
    os.makedirs(staging_parent, exist_ok = True)
    staging = tempfile.mkdtemp(prefix = ".unsloth-torchao-", dir = staging_parent)
    try:
        arguments["save_directory"] = staging
        from unsloth.models.gguf_packed import is_gguf_dense_load
        from unsloth.models.quantized_base_export import (
            has_bnb_weights,
            has_torchao_weights,
            quantized_base_format,
        )

        # save_pretrained writes already quantized or GGUF weights as they were loaded, which torchao refuses.
        needs_16bit = (
            has_bnb_weights(model)
            or has_torchao_weights(model)
            or quantized_base_format(model) is not None
            or is_gguf_dense_load(model)
        )
        if not isinstance(model, PeftModel) and not needs_16bit:
            model.save_pretrained(staging)
            tokenizer.save_pretrained(staging)
        else:
            from .models._qat_lora_merged import nearest_merge_rounding

            # Merged QAT-LoRA trained on the round-to-nearest merge: the staging copy must hold those weights.
            with nearest_merge_rounding(model):
                unsloth_generic_save(**arguments)

        if untied_lm_head is not None:
            _untie_merged_checkpoint(staging, *untied_lm_head)

        _collect_garbage()

        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            TorchAoConfig,
            AutoModelForImageTextToText,
            AutoProcessor,
        )
        from torchao import quantize_

        if isinstance(torchao_config, TorchAoConfig):
            quantization_config = torchao_config
        else:
            quantization_config = _torchao_reload_config(model, torchao_config)

        is_vlm = _is_vlm(model)
        auto_model = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
        auto_processor = AutoProcessor if is_vlm else AutoTokenizer
        auto_model, auto_processor = _reload_classes(model, tokenizer, auto_model, auto_processor)

        tokenizer = auto_processor.from_pretrained(staging)
        if isinstance(tokenizer, (PreTrainedTokenizerBase, ProcessorMixin)):
            tokenizer = patch_saving_functions(tokenizer)

        # TorchAO must only use bfloat16 for loading; float16 fails.
        if HAS_TORCH_DTYPE:
            kwargs = {"torch_dtype": torch.bfloat16}
        else:
            kwargs = {"dtype": torch.bfloat16}

        # Else the original stays resident on every GPU while device_map="auto" below loads a second copy.
        model_restore = _offload_model_for_quantize_subprocess(model)

        # The original stays offloaded until the quantized copy is released, else both are resident and restore OOMs.
        try:
            _collect_garbage(after = clean_gpu_cache)
            with sync_load_when_quantizing(quantization_config, None):
                quantized_model = auto_model.from_pretrained(
                    staging,
                    device_map = _torchao_reload_device_map(),
                    quantization_config = quantization_config,
                    **kwargs,
                )
            # fp8 weights: an all-zero row would be written as NaN codes (scale amax / 448 = 0).
            _finite_float8_zero_scales(quantized_model)

            # TorchAO does not support safe_serialization right now; 0.14.0 seems broken.
            safe_serialization = Version(importlib_version("torchao")) > Version("0.14.0")
            safe_serialization = False

            if push_to_hub:
                _push_torchao_model(
                    quantized_model, tokenizer, torchao_save_directory, token, private
                )
            else:
                with _replaces_the_other_layout(torchao_save_directory):
                    quantized_model.save_pretrained(
                        torchao_save_directory, safe_serialization = safe_serialization
                    )
                if _is_main_rank():
                    _move_aside_lora_adapter(torchao_save_directory)
                tokenizer.save_pretrained(torchao_save_directory, token = token)

        finally:
            # Release here: if save_pretrained raises, the copy would still be resident while the original is restored.
            quantized_model = None
            del quantized_model
            # A failed save's traceback frames hold the copy, so dropping the local alone does not free its VRAM.
            _exc = sys.exc_info()[1]
            if _exc is not None:
                traceback.clear_frames(_exc.__traceback__)
            _collect_garbage(after = clean_gpu_cache)
            _restore_model_after_quantize_subprocess(model, model_restore)
    finally:
        shutil.rmtree(staging, ignore_errors = True)


def _scheme_is_available(scheme):
    try:
        from compressed_tensors.quantization import quant_scheme as _qs

        presets = getattr(_qs, "PRESET_SCHEMES", None)
        if presets is None:
            return True
        return scheme in presets
    except Exception:
        return True


def _print_compressed_hw_note(scheme, out_dir):
    if scheme in ("FP8_DYNAMIC", "MXFP8"):
        hw = "NVIDIA GPUs with compute capability >= 8.9 (Ada / Hopper) or newer"
    else:
        hw = (
            "NVIDIA Blackwell (SM100+) for full activation quantization "
            "(older GPUs fall back to weight-only in vLLM)"
        )
    print(
        f"Unsloth: Saved {scheme} compressed checkpoint to '{out_dir}'.\n"
        f"Unsloth: Load it with vLLM for accelerated inference. Hardware for full speed: {hw}."
    )


_DISPATCH_SNAPSHOT_ATTR = "_unsloth_dispatch_snapshot"


def _accelerate_move_guards():
    """The instance methods dispatch_model wraps to block moving an offloaded model."""
    try:
        from accelerate.hooks import _accelerate_added_attributes
        return tuple(_accelerate_added_attributes)
    except Exception:
        return ("to", "cuda", "npu", "xpu", "mlu", "sdaa", "musa")


_ACCELERATE_MOVE_GUARDS = _accelerate_move_guards()


def _accelerate_dispatch_root(model):
    """The module that owns the accelerate dispatch; a PEFT wrapper only proxies _hf_hook, so removing hooks fails."""
    node, seen = model, set()
    while id(node) not in seen:
        seen.add(id(node))
        if "hf_device_map" in getattr(node, "__dict__", {}):
            return node
        children = getattr(node, "__dict__", {}).get("_modules") or {}
        nxt = next(
            (
                children[a]
                for a in ("base_model", "model")
                if hasattr(children.get(a), "named_modules")
            ),
            None,
        )
        if nxt is None:
            return model
        node = nxt
    return model


def _snapshot_dispatch_state(root):
    """Snapshot to replay: dispatch_model would also hook modules PEFT added after the dispatch, shifting logits."""
    hooks = [
        (name, mod.__dict__["_hf_hook"])
        for name, mod in root.named_modules()
        if "_hf_hook" in mod.__dict__
    ]
    # remove_duplicate=False: the default hides the half of every tied pair that needs re-tying.
    named = list(root.named_parameters(remove_duplicate = False)) + list(
        root.named_buffers(remove_duplicate = False)
    )
    places = {name: tensor.device for name, tensor in named}
    # Packed GGUF blocks held in host RAM next to their int8 codes belong on their GPU.
    for name, mod in root.named_modules():
        home = mod.__dict__.get("_unsloth_gguf_packed_home")
        if home is not None:
            places[f"{name}.weight_packed" if name else "weight_packed"] = home
    # The CPU round trip breaks weight ties, so record them; meta tensors all have pointer 0 and would look tied.
    groups = {}
    for name, tensor in named:
        if tensor.device.type == "meta":
            continue
        ptr = tensor.untyped_storage().data_ptr()
        if ptr:
            groups.setdefault(ptr, []).append(name)
    ties = [names for names in groups.values() if len(names) > 1]
    # Removing a hook restores the pre-patch forward, dropping fused kernels and move guards, so record them.
    attrs = ("forward", "_old_forward") + tuple(_ACCELERATE_MOVE_GUARDS)
    saved_attrs = {
        name: {a: mod.__dict__[a] for a in attrs if a in mod.__dict__}
        for name, mod in root.named_modules()
        if any(a in mod.__dict__ for a in attrs)
    }
    # Re-adding a hook may build a fresh Parameter and drop .grad, so snapshot the gradients.
    grads = {
        name: getattr(tensor, "grad", None)
        for name, tensor in root.named_parameters(remove_duplicate = False)
        if getattr(tensor, "grad", None) is not None
    }
    return hooks, places, saved_attrs, ties, grads


def _drop_accelerator_tied_param_cache(snapshot) -> None:
    """Hooks' tied_params_map would pin GPU copies across the offload; re-attaching the hooks repopulates it."""
    for _name, hook in snapshot[0]:
        cache = getattr(hook, "tied_params_map", None)
        if not cache:
            continue
        for ptr in list(cache):
            entry = cache[ptr]
            for device in list(entry):
                if str(device) != "cpu":
                    del entry[device]
            if not entry:
                del cache[ptr]


def _split_tensor_path(root, full_name):
    mod_name, _, attr = full_name.rpartition(".")
    try:
        return (root.get_submodule(mod_name) if mod_name else root), attr
    except AttributeError:
        return None, attr


def _lookup_tensor(root, full_name):
    mod, attr = _split_tensor_path(root, full_name)
    if mod is None:
        return None
    for store in ("_parameters", "_buffers"):
        found = (getattr(mod, store, None) or {}).get(attr)
        if found is not None:
            return found
    return None


def _share_tensor(root, full_name, leader) -> None:
    mod, attr = _split_tensor_path(root, full_name)
    if mod is None:
        return
    for store in ("_parameters", "_buffers"):
        target = getattr(mod, store, None)
        if target is None or attr not in target:
            continue
        current = target[attr]
        if current is None or current.device != leader.device or current.shape != leader.shape:
            return  # not actually the same tensor
        target[attr] = leader
        return


def _restore_dispatch_state(root, snapshot) -> None:
    from accelerate.hooks import add_hook_to_module

    hooks, places, saved_attrs, ties, grads = snapshot
    for name, hook in hooks:
        add_hook_to_module(root.get_submodule(name) if name else root, hook)

    # Re-adding a hook rewraps whatever _old_forward holds, so put the exact callables back, _old_forward first.
    for name, values in saved_attrs.items():
        mod = root.get_submodule(name) if name else root
        for attr in ("_old_forward", "forward", *_ACCELERATE_MOVE_GUARDS):
            if attr in values:
                mod.__dict__[attr] = values[attr]

    # init_hook skips tensors added after the dispatch (the LoRA adapters), so they are still on CPU.
    for mod_name, mod in root.named_modules():
        for attr in ("_parameters", "_buffers"):
            store = getattr(mod, attr, None)
            if not store:
                continue
            for tensor_name, tensor in list(store.items()):
                if tensor is None:
                    continue
                full = f"{mod_name}.{tensor_name}" if mod_name else tensor_name
                want = places.get(full)
                if want is None or tensor.device == want:
                    continue
                if getattr(tensor, "quant_state", None) is not None:
                    # Only bitsandbytes' own .to() moves absmax/code/state2 with the data.
                    mod.to(want)
                else:
                    tensor.data = tensor.data.to(want)

    for name, grad in grads.items():
        tensor = _lookup_tensor(root, name)
        if tensor is not None and tensor.grad is None and tensor.shape == grad.shape:
            tensor.grad = grad.to(tensor.device)

    # Re-tie last, once every tensor is back on its own device.
    for names in ties:
        leader = _lookup_tensor(root, names[0])
        if leader is None:
            continue
        for follower in names[1:]:
            _share_tensor(root, follower, leader)
    # init_hook refilled tied_params_map with the pre-retie tensors, which the map would keep pinned.
    if ties:
        _drop_accelerator_tied_param_cache(snapshot)


def _parameter_homes(model):
    """Parameter devices; packed GGUF blocks held in host RAM count as on their GPU."""
    modules = getattr(model, "modules", None)
    homes = {
        id(mod._parameters.get("weight_packed")): mod.__dict__["_unsloth_gguf_packed_home"]
        for mod in (modules() if callable(modules) else ())
        if "_unsloth_gguf_packed_home" in getattr(mod, "__dict__", {})
    }
    return [homes.get(id(p), p.device) for p in model.parameters()]


def _model_to_ram(model):
    try:
        from unsloth_zoo.host_copy import model_to_ram
    except ImportError:  # an older unsloth_zoo
        return model.to("cpu")
    return model_to_ram(model)


def _offload_model_for_quantize_subprocess(model):
    """Best-effort move off the GPU; pass the returned token to _restore_model_after_quantize_subprocess."""
    try:
        _has_xpu = hasattr(torch, "xpu") and torch.xpu.is_available()
        if not ((torch.cuda.is_available() or _has_xpu) and hasattr(model, "parameters")):
            return None
        device_map = getattr(model, "hf_device_map", None)
        if device_map:
            targets = {str(v).lower() for v in device_map.values()}
            # A cpu spill is safe to move; with disk/meta, .to("cpu") would materialize the whole checkpoint.
            if not all(t.isdigit() or t.startswith(("cuda", "xpu")) or t == "cpu" for t in targets):
                return None
            if not any(t.isdigit() or t.startswith(("cuda", "xpu")) for t in targets):
                return None
            from accelerate.hooks import remove_hook_from_submodules

            root = _accelerate_dispatch_root(model)
            try:
                setattr(root, _DISPATCH_SNAPSHOT_ATTR, _snapshot_dispatch_state(root))
            except Exception as snap_exc:
                # Warn, since a silent failure would hide a real bug; restore falls back to the device_map.
                logger.warning_once(
                    f"Unsloth: could not snapshot the accelerate dispatch "
                    f"({type(snap_exc).__name__}: {snap_exc}); re-dispatching on restore."
                )
            remove_hook_from_submodules(root)
            try:
                _model_to_ram(model)
            except Exception:
                # The move failed after the hooks came off, so re-dispatch and leave the model usable rather than hookless and half-moved across CPU/GPUs.
                _restore_model_after_quantize_subprocess(model, ("dispatch", dict(device_map)))
                return None
            snapshot = getattr(root, _DISPATCH_SNAPSHOT_ATTR, None)
            if snapshot is not None:
                _drop_accelerator_tied_param_cache(snapshot)
            return ("dispatch", dict(device_map))
        homes = _parameter_homes(model)
        devices = {str(d) for d in homes}
        if len(devices) == 1 and next(iter(devices)).startswith(("cuda", "xpu")):
            device = homes[0]
            try:
                _model_to_ram(model)
            except Exception:
                _restore_model_after_quantize_subprocess(model, ("device", device))
                return None
            return ("device", device)
    except Exception as exc:
        # A silent `return None` would be indistinguishable from "nothing to move" and hide a real bug.
        logger.warning_once(
            f"Unsloth: could not free the model's accelerator memory before the quantized "
            f"export ({type(exc).__name__}: {exc}); continuing with the model resident."
        )
        return None
    return None


def _restore_model_after_quantize_subprocess(model, restore_token) -> None:
    if restore_token is None:
        return
    kind, value = restore_token
    try:
        if kind == "dispatch":
            root = _accelerate_dispatch_root(model)
            snapshot = root.__dict__.pop(_DISPATCH_SNAPSHOT_ATTR, None)
            if snapshot is not None:
                _restore_dispatch_state(root, snapshot)
            else:
                from accelerate import dispatch_model

                # Without skip_keys accelerate moves every forward kwarg, wrong for device-invariant cache tensors.
                dispatch_model(
                    root,
                    device_map = value,
                    skip_keys = getattr(root, "_skip_keys_device_placement", None),
                )
        else:
            model.to(value)
    except Exception:
        logger.warning_once(
            "Unsloth: could not restore the model to its original device(s) after the "
            "quantized export; it may remain on CPU."
        )


def _lora_factors_for_rounding(model, folder):
    """LoRA factors path for the quantizer; None on failure, no plain LoRA or UNSLOTH_MERGE_ROUNDING = nearest."""
    try:
        from .models._qat_lora_merged import is_qat_lora_merged
        from .models.lora_rounding import keep_lora_enabled
        from .utils.lora_quant_survival import write_lora_factors

        # Merged QAT-LoRA trained on the round-to-nearest merge.
        if not keep_lora_enabled() or any(is_qat_lora_merged(m) for m in model.modules()):
            return None
        path = os.path.join(folder, "lora_factors.safetensors")
        return path if write_lora_factors(model, path) else None
    except Exception as error:
        logger.warning_once(f"Unsloth: exporting with round to nearest ({error!r}).")
        return None


def _report_lora_quant_survival(model, scheme, ignore_patterns):
    """Log how much of a LoRA update the quantized export keeps; a diagnostic that never fails the export."""
    try:
        from .models.lora_rounding import keep_lora_enabled
        from .utils.lora_quant_survival import report_lora_quant_survival
        report_lora_quant_survival(
            model,
            scheme,
            log = print,
            warn = logger.warning,
            skip = lambda name, module: _matches_ignore_pattern(name, module, ignore_patterns),
            keeps_on_grid = keep_lora_enabled(),
        )
    except Exception:
        pass


@_model_parallel_refuses_save("save_pretrained_merged")
def _unsloth_save_compressed_tensors(
    model,
    save_directory: Union[str, os.PathLike],
    tokenizer,
    scheme: str,
    needs_calibration: bool,
    suffix: str,
    push_to_hub: bool = False,
    token: Optional[Union[str, bool]] = None,
    is_main_process: bool = True,
    calibration_dataset = None,
    num_calibration_samples: int = 512,
    max_seq_length: int = 2048,
    install_missing_dependencies: bool = True,
    **merge_kwargs,
):
    """Export an FP8/FP4 compressed-tensors checkpoint; the 16-bit merge in `save_directory` is kept."""
    import tempfile

    raise_if_merging_nemochonk(model, suffix)

    if isinstance(tokenizer, (PreTrainedTokenizerBase, ProcessorMixin)):
        tokenizer = patch_saving_functions(tokenizer)
    token = _clean_save_token(token)
    token_is_explicit = token is not None
    if token is None or token is True:
        token = get_token()

    # Only the main process exports; other ranks return at once rather than race on dirs or run pip installs.
    if not is_main_process:
        return None
    shard_bytes = _quantized_shard_bytes(merge_kwargs)
    if needs_calibration:
        from unsloth._compressed_quantize import refuse_unloadable_experts
        refuse_unloadable_experts(model)
    source_tokenizer_class = _source_tokenizer_class(tokenizer, token = token)
    if _attached_mtp_head(model) is not None:
        # The quantizer reloads through transformers, which drops native MTP tensors.
        print(
            "Unsloth: compressed-tensors exports do not carry the trained MTP head; use merged_16bit "
            "or GGUF to keep it."
        )

    # Check before merging to fail fast; with the llm-compressor-main shadow the subprocess validates itself.
    _shadow_pythonpath = _compressed_quantize_pythonpath()
    _own_pythonpath = None
    _exceeds, _tf_ver = _transformers_exceeds_llm_compressor_ceiling()
    if _shadow_pythonpath is None and _exceeds:
        # Transformers 5: llm-compressor comes from its own folder, so nothing is installed here.
        from .utils.llm_compressor_folder import child_pythonpath, llm_compressor_folder

        _folder, _problem = llm_compressor_folder(_tf_ver, install_missing_dependencies)
        if _problem:
            raise RuntimeError(
                f"Unsloth: this FP8/FP4 export {_problem}. {_WITHOUT_LLM_COMPRESSOR}"
            )
        _own_pythonpath = child_pythonpath(_folder)
    elif _shadow_pythonpath is None:
        install_llm_compressor(install_missing_dependencies = install_missing_dependencies)
        if not _scheme_is_available(scheme):
            try:
                import transformers as _tf
                tf_ver = _tf.__version__
            except Exception:
                tf_ver = "unknown"
            raise RuntimeError(
                f"Unsloth: scheme '{scheme}' is not available in your installed "
                f"compressed-tensors / llm-compressor.\n"
                f"It requires a newer llm-compressor that needs transformers>=5.9 "
                f"(you have transformers {tf_ver}).\n"
                "Use save_method in {fp8, mxfp4, nvfp4}, or upgrade transformers + llm-compressor."
            )

    # On a hub push save_directory is a repo id, so work in a temp dir rather than write ./<repo_id> into the cwd.
    repo_id, work_tmp, calib_tmp, model_restore, lora_tmp = None, None, None, None, None
    if push_to_hub:
        repo_id = os.fspath(save_directory)
        work_tmp = tempfile.mkdtemp(prefix = ".unsloth-compressed-", dir = _temporary_merge_parent())
        local_dir = os.path.join(work_tmp, os.path.basename(repo_id.rstrip("/")) or "model")
    else:
        # Drop trailing separators so the sibling "<dir>-<fmt>" output is not nested inside <dir>.
        local_dir = os.fspath(save_directory)
        local_dir = local_dir.rstrip("/\\") or local_dir

    api = None
    try:
        # Validate Hub access up front, so a bad token or denied repo fails before the expensive merge.
        if push_to_hub:
            from huggingface_hub import HfApi
            from unsloth.models.quantized_base_export import refuse_packed_merge

            refuse_packed_merge(model, "merged_16bit", token)
            api = HfApi(token = token)
            api.create_repo(
                repo_id = repo_id,
                repo_type = "model",
                private = merge_kwargs.get("private", None),
                exist_ok = True,
            )
            _refuse_private_push_to_public_repo(repo_id, merge_kwargs.get("private", None), api = api)
            _drop_kept_upload(repo_id)

        # The subprocess reloads default weight filenames, so never write variant-named shards here.
        variant = merge_kwargs.pop("variant", None)
        ignore_patterns = _compressed_ignore_patterns(model, needs_calibration)
        _report_lora_quant_survival(model, scheme, ignore_patterns)
        print(f"Unsloth: Merging to 16bit before {scheme} quantization...")
        merge_args = dict(merge_kwargs)
        merge_args.update(
            dict(
                model = model,
                tokenizer = tokenizer,
                save_directory = local_dir,
                save_method = "merged_16bit",
                push_to_hub = False,
                token = token,
                is_main_process = is_main_process,
            )
        )
        prewarm_ok = _prewarm_leaves_room_for_sibling(
            model, local_dir, _compressed_scheme_weight_bits(scheme), ignore_patterns
        )
        with _hub_cache_prewarm_disabled(not prewarm_ok):
            unsloth_generic_save(**merge_args)

        # A bare *ForConditionalGeneration also matches text seq2seq (T5/BART/Whisper), so it alone does not mean a VLM.
        is_vlm = False
        if hasattr(model, "config"):
            archs = getattr(model.config, "architectures", None) or []
            is_vlm = hasattr(model.config, "vision_config") or any(
                x.endswith("ForVisionText2Text") for x in archs
            )
        if is_vlm:
            logger.warning(
                "Unsloth: FP8/FP4 compressed export for vision / multimodal models is "
                "experimental; only the text model is quantized."
            )
        # Trust follows the approved load, not the config's auto_map, so the subprocess cannot run unvetted code.
        model_trust = _loaded_via_remote_code(model)
        tok_trust = _loaded_via_remote_code(tokenizer)

        calib_kind, calib_value = "none", ""
        if needs_calibration and calibration_dataset is not None:
            if isinstance(calibration_dataset, (str, os.PathLike)):
                calib_value = os.fspath(calibration_dataset)
                calib_kind = "disk" if os.path.isdir(calib_value) else "hfid"
            elif hasattr(calibration_dataset, "save_to_disk"):
                # Only persist the samples needed, so multi-GB training sets are not fully copied.
                ds_to_save = calibration_dataset
                # A DatasetDict's len() is the split count, not rows, so pick one split first.
                try:
                    from datasets import DatasetDict
                    if isinstance(ds_to_save, DatasetDict):
                        ds_to_save = ds_to_save.get("train", None) or next(
                            iter(ds_to_save.values())
                        )
                except Exception:
                    pass
                try:
                    if (
                        num_calibration_samples
                        and hasattr(ds_to_save, "select")
                        and len(ds_to_save) > num_calibration_samples
                    ):
                        ds_to_save = ds_to_save.shuffle(seed = 42).select(
                            range(num_calibration_samples)
                        )
                except Exception:
                    ds_to_save = calibration_dataset
                calib_tmp = tempfile.mkdtemp(prefix = "unsloth-calib-")
                # Nested in the 0700 mkdtemp dir, which keeps save_to_disk's umask-driven modes private.
                calib_kind, calib_value = "disk", os.path.join(calib_tmp, "dataset")
                ds_to_save.save_to_disk(calib_value)
            else:
                raise TypeError(
                    "Unsloth: calibration_dataset must be None, a Hugging Face dataset id, a "
                    "local path saved with Dataset.save_to_disk(...), or a Dataset with "
                    "save_to_disk()."
                )
        elif not needs_calibration and calibration_dataset is not None:
            logger.warning_once(
                f"Unsloth: scheme '{scheme}' is data-free; ignoring calibration_dataset."
            )

        # Run by file path, not `-m`: importing Unsloth patches attention, which breaks llm-compressor calibration.
        out_dir = local_dir + "-" + suffix
        runner = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_compressed_quantize.py")
        cmd = [
            sys.executable,
            runner,
            "--model",
            local_dir,
            "--scheme",
            scheme,
            "--out",
            out_dir,
            "--calibration-dataset-kind",
            calib_kind,
            "--num-calibration-samples",
            str(num_calibration_samples),
            "--max-seq-length",
            str(max_seq_length),
        ]
        if needs_calibration:
            cmd.append("--needs-calibration")
        if calib_value:
            cmd += ["--calibration-dataset", calib_value]
        classifier = _classifier_auto_class(model)
        if classifier is not None:
            cmd += ["--classifier", classifier]
        if is_vlm and (classifier is None or isinstance(tokenizer, ProcessorMixin)):
            cmd.append("--is-vlm")
        if model_trust:
            cmd.append("--trust-remote-code")
        if tok_trust:
            cmd.append("--trust-remote-code-tokenizer")
        if variant:
            cmd += ["--variant", variant]
        cmd += ["--max-shard-size", str(shard_bytes)]
        free_merge = os.environ.get("UNSLOTH_EXPORT_FREE_MERGE", "1").strip().lower()
        if free_merge not in ("0", "false", "no", "off") and (
            work_tmp is not None or _TEMPORARY_MERGE.get() == os.path.realpath(local_dir)
        ):
            cmd.append("--model-is-temporary")
        lora_tmp = tempfile.mkdtemp(prefix = "unsloth-lora-")
        lora_factors = _lora_factors_for_rounding(model, lora_tmp)
        if lora_factors is not None:
            cmd += ["--lora", lora_factors]

        # Free the model's GPU memory before the subprocess loads its own copy; restored in finally.
        model_restore = _offload_model_for_quantize_subprocess(model)
        _collect_garbage(after = clean_gpu_cache)

        # An explicit token=False scrubs the child's token, it does not merely withhold it.
        env = os.environ.copy()
        _apply_token_to_child_env(env, token, explicit = token_is_explicit)

        # Transformers 5.25+ loads Hub kernels by default; disable unless the model uses them (older versions warn).
        if not getattr(model, "use_kernels", False) and (
            _shadow_pythonpath is not None or Version(_tf_ver) >= Version("5.25.0")
        ):
            env.setdefault("USE_HUB_KERNELS", "0")

        # Set PYTHONPATH to the shadow dir only: dropping the inherited one removes any parent transformers sidecar.
        if _shadow_pythonpath is not None:
            env["PYTHONPATH"] = _shadow_pythonpath
        elif _own_pythonpath:
            env["PYTHONPATH"] = _own_pythonpath

        print(
            f"Unsloth: Quantizing the merged model to {scheme} with llm-compressor "
            f"{'(llm-compressor-main shadow) ' if _shadow_pythonpath is not None else ''}"
            "(in a separate process)..."
        )
        error_file = os.path.join(lora_tmp, "error.txt")
        env["UNSLOTH_EXPORT_ERROR_FILE"] = error_file
        try:
            with _replaces_the_other_layout(out_dir, variant):
                _run_compressed_quantize(cmd, env, local_dir, out_dir, needs_calibration)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(_compressed_quantize_error(scheme, e.returncode, error_file))

        if tokenizer is not None:
            _restore_source_tokenizer_class(
                tokenizer, out_dir, token = token, source_class = source_tokenizer_class
            )
            _preserve_repaired_tokenizer_class(tokenizer, out_dir)

        cfg_path = os.path.join(out_dir, "config.json")
        cfg = {}
        if os.path.exists(cfg_path):
            with open(cfg_path, "r", encoding = "utf-8") as f:
                cfg = json.load(f)
        if "quantization_config" not in cfg:
            raise RuntimeError(
                f"Unsloth: {scheme} export failed - no quantization_config written to {cfg_path}"
            )
        if _is_main_rank():
            _move_aside_lora_adapter(out_dir)

        if push_to_hub:
            print(f"Unsloth: Uploading {scheme} checkpoint to '{repo_id}' ...")
            commit = _upload_folder_or_keep(
                api,
                work_tmp,
                merge_kwargs.get("private", None),
                folder_path = out_dir,
                repo_id = repo_id,
                repo_type = "model",
                commit_message = merge_kwargs.get("commit_message", None),
                commit_description = merge_kwargs.get("commit_description", None),
                create_pr = merge_kwargs.get("create_pr", False),
                revision = merge_kwargs.get("revision", None),
            )
            _note_push(out_dir, commit)
            datasets = merge_kwargs.get("datasets", None)
            if datasets:
                try:
                    from huggingface_hub import metadata_update
                    metadata_update(repo_id, {"datasets": datasets}, overwrite = True, token = token)
                except Exception as meta_err:
                    logger.warning_once(
                        f"Unsloth: could not update datasets metadata for {repo_id}: {meta_err}"
                    )

        result = repo_id if push_to_hub else out_dir
        _print_compressed_hw_note(scheme, result)
        return result
    finally:
        _restore_model_after_quantize_subprocess(model, model_restore)
        if calib_tmp is not None and os.path.isdir(calib_tmp):
            shutil.rmtree(calib_tmp, ignore_errors = True)
        if lora_tmp is not None:
            shutil.rmtree(lora_tmp, ignore_errors = True)
        if work_tmp is not None:
            shutil.rmtree(work_tmp, ignore_errors = True)
        _collect_garbage(after = clean_gpu_cache)


def _enough_ram_to_quantize(folder):
    import glob
    try:
        # `safe_serialization = False` leaves pickles.
        files = glob.glob(os.path.join(folder, "*.safetensors")) or glob.glob(
            os.path.join(folder, "pytorch_model*.bin")
        )
        size = sum(os.path.getsize(path) for path in files)
        return size > 0 and _host_memory_bytes()[1] > 1.5 * size + 2e9
    except Exception:
        return False


def _compressed_quantize_error(scheme, returncode, error_file):
    try:
        with open(error_file, encoding = "utf-8") as file:
            why = file.read().strip()
    except OSError:
        why = ""
    if why:
        return f"Unsloth: the {scheme} export failed: {why.removeprefix('Unsloth: ')}"
    if returncode < 0:
        ram = " The usual reason is too little free RAM." if returncode == -9 else ""
        return (
            f"Unsloth: the {scheme} export was stopped by the system (signal {-returncode}).{ram}"
        )
    return f"Unsloth: the {scheme} export failed (exit code {returncode}). See the output above for details."


def _run_compressed_quantize(cmd, env, local_dir, out_dir, needs_calibration):
    """If the card is too full, retry once on the CPU given enough RAM; never with calibration, too slow there."""
    from unsloth._compressed_quantize import NO_ROOM_ON_THE_CARD

    if needs_calibration or not _enough_ram_to_quantize(local_dir):
        subprocess.check_call(cmd, env = env)
        return
    before = set(os.listdir(out_dir)) if os.path.isdir(out_dir) else None
    try:
        subprocess.check_call([*cmd, "--or-cpu"], env = env)
        return
    except subprocess.CalledProcessError as e:
        if e.returncode != NO_ROOM_ON_THE_CARD:
            raise
    # Only what this run wrote: the folder can hold an earlier export.
    if os.path.isdir(out_dir):
        for name in set(os.listdir(out_dir)) - (before or set()):
            path = os.path.join(out_dir, name)
            shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
    subprocess.check_call([*cmd, "--cpu"], env = env)


@_model_parallel_refuses_save("save_pretrained_torchao")
def _unsloth_save_torchao(
    model,
    save_directory: Union[str, os.PathLike],
    tokenizer,
    kind: str,
    suffix: str,
    push_to_hub: bool = False,
    token: Optional[Union[str, bool]] = None,
    is_main_process: bool = True,
    **merge_kwargs,
):
    """Export a torchao FP8 (safetensors) or INT8 (.bin) checkpoint to `save_directory + "-" + suffix`."""
    import tempfile

    raise_if_merging_nemochonk(model, suffix)

    from .import_fixes import require_torchao

    require_torchao(f'`save_method = "torchao_{kind}"`')

    if isinstance(tokenizer, (PreTrainedTokenizerBase, ProcessorMixin)):
        tokenizer = patch_saving_functions(tokenizer)
    if token is None:
        token = get_token()

    if not is_main_process:
        return None
    shard_bytes = _quantized_shard_bytes(merge_kwargs)
    if _attached_mtp_head(model) is not None:
        # The reload below drops native MTP tensors.
        print(
            f"Unsloth: torchao {kind} exports do not carry the trained MTP head; use merged_16bit or "
            "GGUF to keep it."
        )

    source_tokenizer_class = _source_tokenizer_class(tokenizer, token = token)
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        AutoProcessor,
    )
    from torchao.quantization import Float8WeightOnlyConfig, Int8WeightOnlyConfig

    if kind == "fp8":
        quant_type = Float8WeightOnlyConfig()
        safe_serialization = True
    elif kind == "int8":
        # version 2 (Int8Tensor) is what transformers serializes; torchao 0.16 / 0.17 default to 1.
        _int8_fields = getattr(Int8WeightOnlyConfig, "__dataclass_fields__", {})
        quant_type = (
            Int8WeightOnlyConfig(version = 2) if "version" in _int8_fields else Int8WeightOnlyConfig()
        )
        safe_serialization = False  # torchao only supports safetensors for float8 configs
    else:
        raise RuntimeError(f"Unsloth: unknown torchao export kind '{kind}' (expected fp8/int8).")

    # Never merge into save_directory: a 16-bit export already there would be overwritten.
    repo_id, work_tmp, model_restore = None, None, None
    if push_to_hub:
        work_tmp = tempfile.mkdtemp(prefix = ".unsloth-torchao-", dir = _temporary_merge_parent())
        repo_id = os.fspath(save_directory)
        staging = os.path.join(work_tmp, os.path.basename(repo_id.rstrip("/")) or "model")
        out_dir = staging + "-" + suffix
    else:
        base = os.fspath(save_directory).rstrip("/\\") or os.fspath(save_directory)
        out_dir = base + "-" + suffix
        # Beside the output, not in the temp folder: that is often in RAM.
        parent = _temporary_merge_parent(out_dir)
        os.makedirs(parent, exist_ok = True)
        work_tmp = tempfile.mkdtemp(prefix = ".unsloth-torchao-", dir = parent)
        staging = os.path.join(work_tmp, os.path.basename(base) or "model")

    api = None
    try:
        if push_to_hub:
            from huggingface_hub import HfApi
            from unsloth.models.quantized_base_export import refuse_packed_merge

            refuse_packed_merge(model, "merged_16bit", token)
            api = HfApi(token = token)
            api.create_repo(
                repo_id = repo_id,
                repo_type = "model",
                private = merge_kwargs.get("private", None),
                exist_ok = True,
            )
            _refuse_private_push_to_public_repo(repo_id, merge_kwargs.get("private", None), api = api)
            _drop_kept_upload(repo_id)

        # The reload reads default weight filenames, so never write variant-named shards here.
        merge_kwargs.pop("variant", None)
        if kind == "fp8":
            # torchao quantizes Linear weights only and keeps lm_head 16-bit.
            _report_lora_quant_survival(model, "torchao_fp8", ["lm_head"])
        print(f"Unsloth: Merging to 16bit before torchao {kind} quantization...")
        merge_args = dict(merge_kwargs)
        merge_args.update(
            dict(
                model = model,
                tokenizer = tokenizer,
                save_directory = staging,
                save_method = "merged_16bit",
                push_to_hub = False,
                token = token,
                is_main_process = is_main_process,
            )
        )
        prewarm_ok = _prewarm_leaves_room_for_sibling(model, staging, _TORCHAO_SIBLING_WEIGHT_BITS)
        with _hub_cache_prewarm_disabled(not prewarm_ok):
            unsloth_generic_save(**merge_args)
        lora_factors = _lora_factors_for_rounding(model, work_tmp)

        # A bare *ForConditionalGeneration also matches text seq2seq, so do not test for it.
        is_vlm = False
        if hasattr(model, "config"):
            archs = getattr(model.config, "architectures", None) or []
            is_vlm = hasattr(model.config, "vision_config") or any(
                x.endswith("ForVisionText2Text") for x in archs
            )
        # Security: use the approved load decision, never the staged auto_map, which an attacker can set.
        model_trust = _loaded_via_remote_code(model)
        tok_trust = _loaded_via_remote_code(tokenizer)
        # Transformers may lack AutoModelForImageTextToText, hence the fallback.
        if is_vlm:
            try:
                from transformers import AutoModelForImageTextToText as _reload_model
            except ImportError:
                from transformers import AutoModelForVision2Seq as _reload_model
            auto_model = _reload_model
        elif getattr(getattr(model, "config", None), "is_encoder_decoder", False):
            import transformers as _tf
            auto_model = next(
                (
                    getattr(_tf, _arch)
                    for _arch in (getattr(model.config, "architectures", None) or [])
                    if getattr(_tf, _arch, None) is not None
                ),
                AutoModelForCausalLM,
            )
        else:
            auto_model = AutoModelForCausalLM
        auto_processor = AutoProcessor if is_vlm else AutoTokenizer
        auto_model, auto_processor = _reload_classes(model, tokenizer, auto_model, auto_processor)

        # Free the model before the reload or both copies OOM; .to("cpu") cannot move multi-GPU dispatched shards.
        model_restore = _offload_model_for_quantize_subprocess(model)
        _collect_garbage(after = clean_gpu_cache)

        print(f"Unsloth: Quantizing the merged model to torchao {kind}...")
        dtype_kw = {"torch_dtype": torch.bfloat16} if HAS_TORCH_DTYPE else {"dtype": torch.bfloat16}
        _reload_qconfig = _torchao_reload_config(model, quant_type)
        with sync_load_when_quantizing(_reload_qconfig, None):
            quantized_model = auto_model.from_pretrained(
                staging,
                device_map = _torchao_reload_device_map(),
                quantization_config = _reload_qconfig,
                trust_remote_code = model_trust,
                **dtype_kw,
            )
        # fp8 weights: an all-zero row would be written as NaN codes (scale amax / 448 = 0).
        _finite_float8_zero_scales(quantized_model)
        if lora_factors is not None:
            try:
                from .models.lora_rounding import keep_lora_in_torchao
                kept = keep_lora_in_torchao(quantized_model, staging, lora_factors)
            except Exception as error:
                kept = 0
                logger.warning_once(
                    f"Unsloth: could not round for the LoRA ({error!r}); a small LoRA can be rounded away when the "
                    "model was trained on weights of this same format."
                )
            if kept:
                print(
                    f"Unsloth: {kept} layers already were in this format before training; rounded them so that the "
                    "LoRA is kept."
                )
        staged_tokenizer = auto_processor.from_pretrained(staging, trust_remote_code = tok_trust)

        with _replaces_the_other_layout(out_dir):
            quantized_model.save_pretrained(
                out_dir,
                safe_serialization = safe_serialization,
                max_shard_size = shard_bytes,
            )
        staged_tokenizer.save_pretrained(out_dir)
        if tokenizer is not None:
            _restore_source_tokenizer_class(
                tokenizer, out_dir, token = token, source_class = source_tokenizer_class
            )
            _preserve_repaired_tokenizer_class(tokenizer, out_dir)
        del quantized_model
        _collect_garbage(after = clean_gpu_cache)

        cfg_path = os.path.join(out_dir, "config.json")
        cfg = {}
        if os.path.exists(cfg_path):
            with open(cfg_path, "r", encoding = "utf-8") as f:
                cfg = json.load(f)
        if "quantization_config" not in cfg:
            raise RuntimeError(
                f"Unsloth: torchao {kind} export failed - no quantization_config written to "
                f"{cfg_path}"
            )
        if _is_main_rank():
            _move_aside_lora_adapter(out_dir)

        if push_to_hub:
            print(f"Unsloth: Uploading torchao {kind} checkpoint to '{repo_id}' ...")
            commit = _upload_folder_or_keep(
                api,
                work_tmp,
                merge_kwargs.get("private", None),
                folder_path = out_dir,
                repo_id = repo_id,
                repo_type = "model",
                commit_message = merge_kwargs.get("commit_message", None),
                commit_description = merge_kwargs.get("commit_description", None),
                create_pr = merge_kwargs.get("create_pr", False),
                revision = merge_kwargs.get("revision", None),
            )
            _note_push(out_dir, commit)
            datasets = merge_kwargs.get("datasets", None)
            if datasets:
                try:
                    from huggingface_hub import metadata_update
                    metadata_update(repo_id, {"datasets": datasets}, overwrite = True, token = token)
                except Exception as meta_err:
                    logger.warning_once(
                        f"Unsloth: could not update datasets metadata for {repo_id}: {meta_err}"
                    )

        result = repo_id if push_to_hub else out_dir
        print(
            f"Unsloth: Saved torchao {kind} checkpoint to '{result}'.\n"
            f"Unsloth: This is portable (produced on any device, no NVIDIA GPU required). Load it "
            f"with vLLM or transformers; FP8/INT8 acceleration is available on supported GPUs."
        )
        return result
    finally:
        # A raise pins the copy in the local and the live traceback, so free both or the restore below OOMs.
        quantized_model = None
        del quantized_model
        _exc = sys.exc_info()[1]
        if _exc is not None:
            traceback.clear_frames(_exc.__traceback__)
        _collect_garbage(after = clean_gpu_cache)
        _restore_model_after_quantize_subprocess(model, model_restore)
        if work_tmp is not None:
            shutil.rmtree(work_tmp, ignore_errors = True)
        _collect_garbage(after = clean_gpu_cache)


# Must match qat_scheme="int8-int4"; export_llm defaults (group_size 128, use_hqq true) do not.
EXECUTORCH_PHONE_DEPLOYMENT_CONFIG = """\
# ExecuTorch export_llm config matching Unsloth qat_scheme="phone-deployment" (int8-int4).
# Export from a merged 16-bit checkpoint (model.save_pretrained_merged(dir, tokenizer)), converted to
# ExecuTorch's format, e.g. for Qwen3: python -m examples.models.qwen3.convert_weights <dir> model.pth
# Then: python -m extension.llm.export.export_llm --config this_file.yaml \\
#   +base.model_class=<e.g. qwen3_0_6b> +base.params=<model params json> +base.checkpoint=model.pth
model:
  use_kv_cache: True
  use_sdpa_with_kv_cache: True
  dtype_override: fp32
quantization:
  qmode: 8da4w
  group_size: 32
  use_hqq: False
  embedding_quantize: "8,0"
backend:
  xnnpack:
    enabled: True
    extended_ops: True
"""


# HF model_types whose architecture ExecuTorch's export_llm ModelType covers (llama2/3.x, smollm2, qwen2.5, qwen3,
# qwen3.5, phi-4-mini, lfm2); anything else (Gemma3, ...) goes through optimum-executorch instead.
_EXPORT_LLM_MODEL_TYPES = {"llama", "qwen2", "qwen3", "qwen3_5", "qwen3_5_text", "phi3", "lfm2"}


def _write_executorch_export_config(
    qat_scheme,
    directory,
    model_type = None,
):
    if qat_scheme != "int8-int4":
        return None
    settings = (
        "8da4w linear (dynamic int8 activations, int4 weights, group size 32, affine, not HQQ) and 8-bit "
        "per-channel embeddings"
    )
    if model_type not in _EXPORT_LLM_MODEL_TYPES:
        print(
            f"Unsloth: ExecuTorch's export_llm does not support model type {model_type!r}; export the merged "
            f"16-bit model with optimum-executorch (XNNPACK recipe) using {settings}, to match this QAT recipe."
        )
        return None
    path = None
    if directory is not None and os.path.isdir(directory):
        path = os.path.join(directory, "executorch_export_config.yaml")
        with open(path, "w", encoding = "utf-8") as f:
            f.write(EXECUTORCH_PHONE_DEPLOYMENT_CONFIG)
    print(
        "Unsloth: For ExecuTorch, export the merged 16-bit model with export_llm using "
        "quantization.qmode=8da4w quantization.group_size=32 quantization.use_hqq=false "
        'quantization.embedding_quantize="8,0" (the defaults, group_size 128 with HQQ, do not match '
        "this QAT recipe)." + (f" Config written to {path}" if path else "")
    )
    return path


@_model_parallel_refuses_save("save_pretrained_torchao")
@_ddp_export_once("save_pretrained_torchao")
@_fsdp2_export_on_rank0("save_pretrained_torchao", gather_options = _torchao_gather_options)
def unsloth_save_pretrained_torchao(
    self,
    save_directory: Union[str, os.PathLike],
    tokenizer = None,
    torchao_config = None,
    push_to_hub: bool = False,
    token: Optional[Union[str, bool]] = None,
    private: Optional[bool] = None,
):
    """Save a torchao quantized checkpoint. `torchao_config` is optional only for models trained with `qat_scheme`."""
    from .import_fixes import require_torchao

    require_torchao("`save_pretrained_torchao`")
    _assert_export_target_is_not_base_with_lora_layers(self)
    if isinstance(tokenizer, (PreTrainedTokenizerBase, ProcessorMixin)):
        tokenizer = patch_saving_functions(tokenizer)

    if token is None and push_to_hub:
        token = get_token()

    has_qat_config = hasattr(self, "_torchao_config") and self._torchao_config is not None
    qat_scheme = getattr(self._torchao_config, "qat_scheme", None) if has_qat_config else None
    is_peft = isinstance(self, (PeftModelForCausalLM, PeftModel))

    if torchao_config is not None:
        torchao_config = savable_torchao_config(torchao_config)
        if has_qat_config:
            # The 16-bit save below must see plain modules, not fake-quantized ones.
            _strip_torchao_fake_quantization(self)
        _unsloth_save_torchao_with_given_config(
            model = self,
            save_directory = save_directory,
            tokenizer = tokenizer,
            torchao_config = torchao_config,
            push_to_hub = push_to_hub,
            token = token,
            private = private,
        )
    else:
        assert has_qat_config, (
            "Unsloth: No `torchao_config` provided and model was not trained with `qat_scheme`. "
            "Either train with `qat_scheme` parameter, or provide a `torchao_config` for "
            "post-training quantization."
        )
        _unsloth_save_torchao_with_attached_config(
            model = self,
            save_directory = save_directory,
            tokenizer = tokenizer,
            push_to_hub = push_to_hub,
            token = token,
            private = private,
        )

    if torchao_config is None and getattr(self._torchao_config, "_unsloth_builtin_recipe", False):
        # The PEFT path writes the quantized copy to the "-torchao" sibling; the rest write in place.
        save_directory = str(save_directory)
        _write_executorch_export_config(
            qat_scheme,
            None if push_to_hub else (save_directory + "-torchao" if is_peft else save_directory),
            model_type = getattr(getattr(self, "config", None), "model_type", None),
        )

    _collect_garbage()


# None still maps to fp16: with no weight format, optimum-intel int8-compresses models over 1B parameters.
_OPENVINO_QUANTIZATION_PRESETS = {
    "fp16": {"weight_format": "fp16"},
    "int8": {"weight_format": "int8", "sym": True},
    "int4": {"weight_format": "int4", "sym": True, "group_size": 128},
}
_OPENVINO_QUANTIZATION_ALIASES = {
    "none": "fp16",
    "fp16": "fp16",
    "f16": "fp16",
    "int8": "int8",
    "8bit": "int8",
    "8": "int8",
    "int4": "int4",
    "4bit": "int4",
    "4": "int4",
}


def _openvino_cli_parser():
    """Imports only optimum-intel's argparse definitions; torch and openvino stay out of this process."""
    import argparse
    import importlib.util

    try:
        from optimum.commands.export.openvino import parse_args_openvino
    except ImportError:
        parse_args_openvino = None
    if parse_args_openvino is None or importlib.util.find_spec("openvino") is None:
        raise ImportError(
            "Unsloth: Exporting to OpenVINO requires `optimum-intel` and `openvino`.\n"
            "Please install them via: pip install 'optimum[openvino]'"
        )
    parser = argparse.ArgumentParser(prog = "optimum-cli export openvino")
    parse_args_openvino(parser)
    return parser


def _openvino_export_args(quantization_type, export_kwargs):
    """Preset options overridden by keywords, checked with optimum-intel's parser to fail before the merge."""
    import contextlib
    import io

    key = "none" if quantization_type is None else str(quantization_type).strip().lower()
    if key not in _OPENVINO_QUANTIZATION_ALIASES:
        raise ValueError(
            f"Unsloth: Unknown OpenVINO quantization_type '{quantization_type}'. "
            "Expected 'int4', 'int8', 'fp16', or None."
        )
    if "output" in export_kwargs:
        raise ValueError(
            "Unsloth: `output` is set by save_pretrained_openvino itself and cannot be passed "
            "as an OpenVINO export option."
        )
    options = dict(_OPENVINO_QUANTIZATION_PRESETS[_OPENVINO_QUANTIZATION_ALIASES[key]])
    options.update(export_kwargs)
    args = []
    for name, value in options.items():
        if value is None or value is False:
            continue
        flag = "--" + name.replace("_", "-")
        args += [flag] if value is True else [flag, str(value)]

    parser = _openvino_cli_parser()
    errors = io.StringIO()
    try:
        with contextlib.redirect_stderr(errors):
            parser.parse_args(["output", "--model", "model", *args])
    except SystemExit:
        message = errors.getvalue().strip().splitlines()
        raise ValueError(
            "Unsloth: Invalid OpenVINO export option: "
            + (message[-1] if message else " ".join(args))
        )
    return args


# Prints the [min, max] transformers versions optimum-intel declares for one architecture and task.
_OPENVINO_BOUNDS_PROBE = """
import json, sys
import optimum.exporters.openvino.model_configs
from optimum.exporters.tasks import TasksManager
c = TasksManager.get_exporter_config_constructor(
    exporter = "openvino", model_type = sys.argv[1], task = sys.argv[2], library_name = "transformers"
)
c = getattr(c, "func", c)
bounds = (getattr(c, "MIN_TRANSFORMERS_VERSION", None), getattr(c, "MAX_TRANSFORMERS_VERSION", None))
print(json.dumps([None if v is None else str(getattr(v, "base_version", v)) for v in bounds]))
"""


def _openvino_transformers_mismatch(model_type, task):
    """Ask before the merge: optimum-intel checks its transformers bounds only inside the export."""
    import transformers

    try:
        probe = subprocess.run(
            [sys.executable, "-c", _OPENVINO_BOUNDS_PROBE, model_type, task],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 300,
        )
        low, high = json.loads(probe.stdout.strip().splitlines()[-1])
        installed = Version(transformers.__version__)
        too_old = low is not None and installed < Version(low)
        too_new = high is not None and installed > Version(high)
    except Exception:
        return None
    if not (too_old or too_new):
        return None
    needed = f"transformers >= {low}" if too_old else f"transformers <= {high.replace('99', '*')}"
    return (
        f"Unsloth: optimum-intel cannot export {model_type} under transformers "
        f"{transformers.__version__}; it needs {needed}. Install a supported transformers, or an "
        "optimum-intel that supports this one, before exporting."
    )


@_model_parallel_refuses_save("save_pretrained_openvino")
def _unsloth_save_openvino(
    model,
    save_directory: Union[str, os.PathLike],
    tokenizer = None,
    quantization_type: Optional[str] = None,
    push_to_hub: bool = False,
    token: Optional[Union[str, bool]] = None,
    is_main_process: bool = True,
    private: Optional[bool] = None,
    commit_message: Optional[str] = "Export model to OpenVINO IR with Unsloth",
    commit_description: Optional[str] = None,
    create_pr: bool = False,
    revision: Optional[str] = None,
    **export_kwargs,
):
    """Export in a separate process: tracing fails on the transformers forwards Unsloth patched in this one."""
    import tempfile

    if isinstance(tokenizer, (PreTrainedTokenizerBase, ProcessorMixin)):
        tokenizer = patch_saving_functions(tokenizer)
    token = _clean_save_token(token)
    if token is None or token is True:
        token = get_token()

    if not is_main_process:
        return None

    # One optimum-cli flag covers both model and tokenizer: a custom tokenizer must not allow unvetted model code.
    source_tokenizer_class = _source_tokenizer_class(tokenizer, token = token)
    export_kwargs = dict(export_kwargs)
    if _loaded_via_remote_code(model):
        export_kwargs.setdefault("trust_remote_code", True)
    elif _loaded_via_remote_code(tokenizer) and "trust_remote_code" not in export_kwargs:
        logger.warning_once(
            "Unsloth: the tokenizer was loaded through remote code but the model was not, so the "
            "OpenVINO export runs without trust_remote_code and may skip converting the tokenizer."
        )
    export_kwargs.setdefault("library", "transformers")
    # optimum-cli cannot infer the task from a local directory.
    config = getattr(model, "config", None)
    archs = getattr(config, "architectures", None) or []
    is_vlm = hasattr(config, "vision_config") or any(
        x.endswith("ForVisionText2Text") for x in archs
    )
    task = {
        "AutoModelForSequenceClassification": "text-classification",
        "AutoModelForTokenClassification": "token-classification",
        "AutoModelForQuestionAnswering": "question-answering",
        "AutoModelForMultipleChoice": "multiple-choice",
    }.get(_classifier_auto_class(model))
    if task is not None:
        export_kwargs.setdefault("task", task)
    # T5/BART export as text2text-generation, Whisper as speech recognition: no default fits them all.
    if not is_vlm and getattr(config, "is_encoder_decoder", False) and "task" not in export_kwargs:
        raise ValueError(
            f"Unsloth: {getattr(config, 'model_type', 'this model')} is an encoder-decoder model, so "
            "its OpenVINO export task must be given, e.g. task = 'text2text-generation-with-past'."
        )
    export_kwargs.setdefault(
        "task", "image-text-to-text" if is_vlm else "text-generation-with-past"
    )
    cli_args = _openvino_export_args(quantization_type, export_kwargs)
    model_type = getattr(config, "model_type", None)
    if isinstance(model_type, str):
        mismatch = _openvino_transformers_mismatch(model_type, export_kwargs["task"])
        if mismatch:
            raise RuntimeError(mismatch)

    if push_to_hub:
        repo_id = os.fspath(save_directory)
        work_tmp = tempfile.mkdtemp(prefix = ".unsloth-openvino-", dir = _temporary_merge_parent())
        final_dir = os.path.join(work_tmp, "openvino")
    else:
        repo_id = None
        final_dir = os.path.abspath(os.fspath(save_directory))
        # Stage beside the destination, not in TMPDIR: /tmp is often a RAM-backed tmpfs.
        os.makedirs(os.path.dirname(final_dir), exist_ok = True)
        work_tmp = tempfile.mkdtemp(prefix = ".unsloth-openvino-", dir = os.path.dirname(final_dir))
    staging = os.path.join(work_tmp, "merged_16bit")

    try:
        # Validate Hub access before the merge.
        api = None
        if push_to_hub:
            from unsloth.models.quantized_base_export import refuse_packed_merge

            refuse_packed_merge(model, "merged_16bit", token)
            api = HfApi(token = token)
            api.create_repo(repo_id = repo_id, repo_type = "model", private = private, exist_ok = True)
            _refuse_private_push_to_public_repo(repo_id, private, api = api)
            _drop_kept_upload(repo_id)

        print("Unsloth: Merging to 16bit before OpenVINO export...")
        unsloth_generic_save(
            model = model,
            tokenizer = tokenizer,
            save_directory = staging,
            save_method = "merged_16bit",
            push_to_hub = False,
            token = token,
            is_main_process = is_main_process,
        )

        # The CLI never imports Unsloth, so the trace sees stock transformers. It gets no Hub credential.
        cmd = [
            sys.executable,
            "-m",
            "optimum.commands.optimum_cli",
            "export",
            "openvino",
            "--model",
            staging,
            *cli_args,
            final_dir,
        ]
        env = os.environ.copy()
        _apply_token_to_child_env(env, False, explicit = True)
        print("Unsloth: Exporting to OpenVINO IR in a separate process...")
        try:
            subprocess.check_call(cmd, env = env)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"Unsloth: OpenVINO export failed (optimum-cli exit {e.returncode}). "
                "See the output above for details."
            )
        if tokenizer is not None:
            _restore_source_tokenizer_class(
                tokenizer, final_dir, token = token, source_class = source_tokenizer_class
            )
            _preserve_repaired_tokenizer_class(tokenizer, final_dir)
        exported = os.listdir(final_dir) if os.path.isdir(final_dir) else []
        if not any(f.startswith("openvino_") and f.endswith("model.xml") for f in exported):
            raise RuntimeError(f"Unsloth: OpenVINO export wrote no model to '{final_dir}'.")
        # A LoRA merge copies the base tokenizer even when none is passed, so check the output.
        if "openvino_tokenizer.xml" not in exported:
            logger.warning_once(
                "Unsloth: The OpenVINO export has no openvino_tokenizer.xml, so openvino_genai "
                "cannot load it. Pass `tokenizer = tokenizer` and install openvino-tokenizers."
            )

        if push_to_hub:
            print(f"Unsloth: Uploading OpenVINO model to '{repo_id}' ...")
            _upload_folder_or_keep(
                api,
                work_tmp,
                private,
                folder_path = final_dir,
                repo_id = repo_id,
                repo_type = "model",
                commit_message = commit_message,
                commit_description = commit_description,
                create_pr = create_pr,
                revision = revision,
            )
            print(f"Unsloth: Saved OpenVINO model to https://huggingface.co/{repo_id}")
            return repo_id
        print(f"Unsloth: Saved OpenVINO model to '{final_dir}'.")
        return os.fspath(save_directory)
    finally:
        shutil.rmtree(work_tmp, ignore_errors = True)
        _collect_garbage()


@_model_parallel_refuses_save("save_pretrained_openvino")
@_ddp_export_once("save_pretrained_openvino")
@_fsdp2_export_on_rank0("save_pretrained_openvino")
def unsloth_save_pretrained_openvino(
    self,
    save_directory: Union[str, os.PathLike],
    tokenizer = None,
    quantization_type: Optional[str] = None,
    push_to_hub: bool = False,
    token: Optional[Union[str, bool]] = None,
    is_main_process: bool = True,
    private: Optional[bool] = None,
    **kwargs,
):
    """Save as OpenVINO IR; quantization_type is "int4", "int8", "fp16" or None; kwargs are optimum-cli options."""
    _assert_export_target_is_not_base_with_lora_layers(self)
    return _unsloth_save_openvino(
        model = self,
        save_directory = save_directory,
        tokenizer = tokenizer,
        quantization_type = quantization_type,
        push_to_hub = push_to_hub,
        token = token,
        is_main_process = is_main_process,
        private = private,
        **kwargs,
    )


@_model_parallel_refuses_save("push_to_hub_openvino")
@_ddp_export_once("push_to_hub_openvino")
@_fsdp2_export_on_rank0("push_to_hub_openvino")
def unsloth_push_to_hub_openvino(
    self,
    repo_id: str,
    tokenizer = None,
    quantization_type: Optional[str] = None,
    token: Optional[Union[str, bool]] = None,
    is_main_process: bool = True,
    private: Optional[bool] = None,
    **kwargs,
):
    """Export to OpenVINO IR and push to the Hub, with the options of save_pretrained_openvino."""
    _assert_export_target_is_not_base_with_lora_layers(self)
    return _unsloth_save_openvino(
        model = self,
        save_directory = repo_id,
        tokenizer = tokenizer,
        quantization_type = quantization_type,
        push_to_hub = True,
        token = token,
        is_main_process = is_main_process,
        private = private,
        **kwargs,
    )


def not_implemented_save(*args, **kwargs):
    raise NotImplementedError("Unsloth: Sorry GGUF is currently not supported for vision models!")


class _TokenizerBoundMethod:
    """Picklable `types.MethodType`: unpickles as the class's own method or None, so readers need no Unsloth."""

    def __init__(self, func, obj, name):
        self.__func__ = func
        self.__self__ = obj
        self._unsloth_name = name

    def __call__(self, *args, **kwargs):
        return self.__func__(self.__self__, *args, **kwargs)

    def __getattr__(self, name):
        if name.startswith("_unsloth") or name in ("__func__", "__self__"):
            raise AttributeError(name)
        return getattr(self.__func__, name)

    @property
    def __doc__(self):
        return self.__func__.__doc__

    @property
    def __signature__(self):
        import inspect
        import types
        return inspect.signature(types.MethodType(self.__func__, self.__self__))

    def __reduce__(self):
        # During unpickling __dict__ is still empty, so this resolves the class attribute.
        if hasattr(type(self.__self__), self._unsloth_name):
            return (getattr, (self.__self__, self._unsloth_name))
        return (type(None), ())

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        # Owner from memo: following __self__ would copy the processor; processor.to_dict copies attributes alone.
        owner = memo.get(id(self.__self__), self.__self__)
        return type(self)(self.__func__, owner, self._unsloth_name)


def unsloth_processor_save_pretrained(self, *args, **kwargs):
    original = self.original_save_pretrained
    if kwargs.get("private"):
        _refuse_private_save_push(self, original, args, kwargs)
    return original(*args, **kwargs)


def _bind_saving_method(func, obj, name):
    import types
    if isinstance(obj, (PreTrainedTokenizerBase, ProcessorMixin)):
        return _TokenizerBoundMethod(func, obj, name)
    return types.MethodType(func, obj)


def _original_saving_method(obj, name):
    method = getattr(obj, name)
    if getattr(method, "__self__", None) is not obj or not hasattr(method, "__func__"):
        return method
    return _bind_saving_method(method.__func__, obj, name)


def unsloth_tokenizer_save_pretrained(
    self,
    save_directory,
    legacy_format = None,
    filename_prefix = None,
    push_to_hub = False,
    **kwargs,
):
    if self.__dict__.get("_unsloth_tp_world_save") or _fsdp2_world() > 1:
        from .models.tp_replica import tp_world_push, tp_world_save

        push_kwargs = dict(kwargs)
        repo_id = push_kwargs.pop("repo_id", save_directory)
        result = tp_world_save(
            "tokenizer.save_pretrained",
            lambda path: _unsloth_tokenizer_save_pretrained(
                self, path, legacy_format, filename_prefix, False, **kwargs
            ),
            save_directory,
        )
        if push_to_hub:
            tp_world_push("tokenizer.push_to_hub", lambda: self.push_to_hub(repo_id, **push_kwargs))
        return result
    return _unsloth_tokenizer_save_pretrained(
        self, save_directory, legacy_format, filename_prefix, push_to_hub, **kwargs
    )


def _unsloth_tokenizer_save_pretrained(
    self,
    save_directory,
    legacy_format = None,
    filename_prefix = None,
    push_to_hub = False,
    **kwargs,
):
    # Forward only what the caller set: MistralCommonBackend rejects these even as None.
    save_kwargs = dict(kwargs)
    if legacy_format is not None:
        save_kwargs["legacy_format"] = legacy_format
    if filename_prefix is not None:
        save_kwargs["filename_prefix"] = filename_prefix
    source_tokenizer_class = _source_tokenizer_class(self, token = kwargs.get("token", None))
    with _without_runtime_truncation(self, save_directory, filename_prefix):
        result = self.original_save_pretrained(
            save_directory,
            push_to_hub = False,
            **save_kwargs,
        )
    _preserve_sentencepiece_tokenizer_assets(
        self,
        save_directory,
        token = kwargs.get("token", None),
    )
    _preserve_tokenizer_eos_token(
        self,
        save_directory,
        filename_prefix = filename_prefix,
    )
    _restore_source_tokenizer_class(
        self,
        save_directory,
        filename_prefix = filename_prefix,
        token = kwargs.get("token", None),
        source_class = source_tokenizer_class,
    )
    _preserve_repaired_tokenizer_class(
        self,
        save_directory,
        filename_prefix = filename_prefix,
    )
    if push_to_hub:
        push_kwargs = dict(kwargs)
        repo_id = push_kwargs.pop("repo_id", save_directory)
        self.push_to_hub(repo_id, **push_kwargs)
    return result


def patch_saving_functions(model, vision = False):
    import inspect
    from typing import Callable, Optional, Union, List

    try:  # adapter saves of a model with frozen lookup tables write frozen_tables.json next to the adapter
        from .models.frozen_table_provenance import install as _install_table_provenance
        _install_table_provenance()
    except Exception:
        pass

    if model.push_to_hub.__name__ == "unsloth_push_to_hub":
        original_push_to_hub = model.original_push_to_hub
    else:
        original_push_to_hub = model.push_to_hub

    signature = str(inspect.signature(original_push_to_hub)).replace("NoneType", "None")
    signature = signature[1:]
    signature = re.sub("<function save at .+?>", "torch.save", signature)
    docs = original_push_to_hub.__doc__.encode("utf-8").decode("utf-8")

    push_to_hub_text = f'''def unsloth_push_to_hub(self, {signature}:
    """
    {docs}
    """
    arguments = dict(locals())
    del arguments["self"]
    # `None` is the documented way to force safetensors, and is falsy to peft and
    # transformers, so passing it through uploads a pickle .bin (unsloth#1792).
    if "safe_serialization" in arguments and arguments["safe_serialization"] is None:
        arguments["safe_serialization"] = True
    if "tags" in arguments and arguments["tags"] is not None:
        assert(isinstance(arguments["tags"], (list, tuple)))
        arguments["tags"] = list(arguments["tags"]) + ["unsloth",]
    elif "tags" in arguments:
        arguments["tags"] = ["unsloth",]
    elif hasattr(self, "add_model_tags"):
        self.add_model_tags(["unsloth",])

    if "commit_message" in arguments:
        commit_message = arguments["commit_message"]
        if commit_message is not None:
            if not commit_message.endswith(" "): commit_message += " "
            if "Unsloth" not in commit_message:
                commit_message += "(Trained with Unsloth)"
        else:
            commit_message = "Upload model trained with Unsloth"
        arguments["commit_message"] = commit_message

    if "commit_description" in arguments:
        commit_description = arguments["commit_description"]
        if commit_description is not None:
            if not commit_description.endswith(" "): commit_description += " "
            if "Unsloth" not in commit_description:
                commit_description += "(Trained with Unsloth 2x faster)"
        else:
            commit_description = "Upload model trained with Unsloth 2x faster"
        arguments["commit_description"] = commit_description

    # Update model tag
    if hasattr(self, "config"):
        _ = upload_to_huggingface(
            self, arguments["repo_id"], arguments["token"],
            "finetuned", "trl", file_location = None,
            old_username = None, private = arguments["private"],
        )
    elif arguments.get("private"):
        from unsloth.models.speculative import _push_repo_id
        _refuse_private_push_to_public_repo(
            _push_repo_id("", arguments), True, token = arguments.get("token"),
        )
    pass

    try:
        self.original_push_to_hub(**arguments)
    except:
        del arguments["tags"]
        self.original_push_to_hub(**arguments)
    pass

    if hasattr(self, "config"):
        print("Saved model to https://huggingface.co/" + arguments["repo_id"])
    pass
    '''
    exec(push_to_hub_text, globals())
    # Under FSDP2 every rank must call push_to_hub: the shards are gathered and rank 0 uploads.
    globals()["unsloth_push_to_hub"] = _tp_collective_save("push_to_hub")(
        _fsdp2_collective_save(
            lambda self, args, kwargs: isinstance(self, PeftModel),
            offload_4bit = True,
        )(globals()["unsloth_push_to_hub"])
    )

    @_tp_collective_save("save_pretrained")
    @_fsdp2_collective_save(
        lambda self, args, kwargs: isinstance(self, PeftModel), offload_4bit = True
    )
    def unsloth_model_save_pretrained(self, *args, **kwargs):
        """None means safetensors (PEFT: .bin, unsloth#1792). Bind the real signature: arg 2 differs by library."""
        import inspect

        original = self.original_model_save_pretrained
        if kwargs.get("private"):
            _refuse_private_save_push(self, original, args, kwargs)
        # Adapter saves never write base weights; full saves also need fused 4-bit experts' quant state.
        if isinstance(self, PeftModel):
            quant_state = nullcontext()
            warn_expert_lora_servers(self)
        else:
            _refuse_offloaded_gguf_experts(self)
            quant_state = _save_bare_params4bit_quant_state(self)
            args, kwargs = _with_bare_params4bit_state_dict(self, original, args, kwargs)
        if kwargs.get("safe_serialization", True) is None:
            kwargs["safe_serialization"] = _normalize_safe_serialization(None)
        elif args:
            try:
                bound = inspect.signature(original).bind_partial(*args, **kwargs)
            except (TypeError, ValueError):
                bound = None
            if bound is not None and bound.arguments.get("safe_serialization", True) is None:
                bound.arguments["safe_serialization"] = _normalize_safe_serialization(None)
                with quant_state:
                    return original(*bound.args, **bound.kwargs)
        with quant_state:
            return original(*args, **kwargs)

    if isinstance(model, PreTrainedTokenizerBase):
        if model.save_pretrained.__name__ != "unsloth_tokenizer_save_pretrained":
            model.original_save_pretrained = _original_saving_method(model, "save_pretrained")
            model.save_pretrained = _bind_saving_method(
                unsloth_tokenizer_save_pretrained, model, "save_pretrained"
            )
    elif (
        isinstance(model, ProcessorMixin)
        # tp_replica's wrapper already holds this one: wrapping it again would recurse.
        and getattr(model.save_pretrained, "__name__", "")
        not in ("unsloth_processor_save_pretrained", "unsloth_tp_world_save_pretrained")
    ):
        model.original_save_pretrained = _original_saving_method(model, "save_pretrained")
        model.save_pretrained = _bind_saving_method(
            unsloth_processor_save_pretrained, model, "save_pretrained"
        )

    # Never into a tokenizer's own .tokenizer: MistralCommonBackend's is a raw mistral_common object.
    if (
        not isinstance(model, PreTrainedTokenizerBase)
        and getattr(model, "tokenizer", None) is not None
    ):
        patch_saving_functions(model.tokenizer)

    # A separate attribute name so a tokenizer holder that is also model-like cannot shadow the other.
    if (
        not isinstance(model, (PreTrainedTokenizerBase, ProcessorMixin))
        and hasattr(model, "config")
        and callable(getattr(model, "save_pretrained", None))
        and getattr(model.save_pretrained, "__name__", "") != "unsloth_model_save_pretrained"
    ):
        model.original_model_save_pretrained = model.save_pretrained
        model.save_pretrained = _bind_saving_method(
            unsloth_model_save_pretrained, model, "save_pretrained"
        )

    original_model = model
    while True:
        if (
            hasattr(original_model, "push_to_hub")
            and original_model.push_to_hub.__name__ != "unsloth_push_to_hub"
        ):
            original_model.original_push_to_hub = _original_saving_method(
                original_model, "push_to_hub"
            )
            original_model.push_to_hub = _bind_saving_method(
                unsloth_push_to_hub, original_model, "push_to_hub"
            )
            if hasattr(original_model, "add_model_tags"):
                original_model.add_model_tags(
                    [
                        "unsloth",
                    ]
                )

        if hasattr(original_model, "model"):
            original_model = original_model.model
        else:
            break

    if not vision:
        if hasattr(model, "config"):
            model.push_to_hub_merged = _bind_saving_method(
                unsloth_generic_push_to_hub_merged, model, "push_to_hub_merged"
            )
            model.save_pretrained_merged = _bind_saving_method(
                unsloth_generic_save_pretrained_merged, model, "save_pretrained_merged"
            )
            model.push_to_hub_gguf = _bind_saving_method(
                unsloth_push_to_hub_gguf, model, "push_to_hub_gguf"
            )
            model.save_pretrained_gguf = _bind_saving_method(
                unsloth_save_pretrained_gguf, model, "save_pretrained_gguf"
            )
            model.save_pretrained_torchao = _bind_saving_method(
                unsloth_save_pretrained_torchao, model, "save_pretrained_torchao"
            )
            model.save_pretrained_openvino = _bind_saving_method(
                unsloth_save_pretrained_openvino, model, "save_pretrained_openvino"
            )
            model.push_to_hub_openvino = _bind_saving_method(
                unsloth_push_to_hub_openvino, model, "push_to_hub_openvino"
            )
            model.push_to_hub_ggml = _bind_saving_method(
                unsloth_convert_lora_to_ggml_and_push_to_hub, model, "push_to_hub_ggml"
            )
            model.save_pretrained_ggml = _bind_saving_method(
                unsloth_convert_lora_to_ggml_and_save_locally, model, "save_pretrained_ggml"
            )
    else:
        model.push_to_hub_merged = _bind_saving_method(
            unsloth_generic_push_to_hub_merged, model, "push_to_hub_merged"
        )
        model.save_pretrained_merged = _bind_saving_method(
            unsloth_generic_save_pretrained_merged, model, "save_pretrained_merged"
        )
        model.push_to_hub_gguf = _bind_saving_method(
            unsloth_push_to_hub_gguf, model, "push_to_hub_gguf"
        )
        model.save_pretrained_gguf = _bind_saving_method(
            unsloth_save_pretrained_gguf, model, "save_pretrained_gguf"
        )
        model.save_pretrained_torchao = _bind_saving_method(
            unsloth_save_pretrained_torchao, model, "save_pretrained_torchao"
        )
        model.save_pretrained_openvino = _bind_saving_method(
            unsloth_save_pretrained_openvino, model, "save_pretrained_openvino"
        )
        model.push_to_hub_openvino = _bind_saving_method(
            unsloth_push_to_hub_openvino, model, "push_to_hub_openvino"
        )
    return model


# Hand the real objects back to unsloth.models so the shims regain identity, signature and docstring
_DEFERRED_INTO_MODELS = {
    "unsloth.models.vision": ("patch_saving_functions",),
    "unsloth.models.llama": ("patch_saving_functions",),
    "unsloth.models.sentence_transformer": (
        "unsloth_save_pretrained_torchao",
        "unsloth_save_pretrained_gguf",
    ),
}
for _module_name, _deferred_names in _DEFERRED_INTO_MODELS.items():
    _module = sys.modules.get(_module_name)
    if _module is None:
        continue
    for _deferred_name in _deferred_names:
        if getattr(getattr(_module, _deferred_name, None), "_unsloth_deferred_shim", False):
            setattr(_module, _deferred_name, globals()[_deferred_name])
