# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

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
# Without bnb, peft stops exporting its 4bit LoRA layer too. Both names only feed isinstance checks, so placeholders nothing can match are exact stand-ins.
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
import re
from .models.loader_utils import (
    get_model_name,
    checkpoint_folder_quant_method,
    get_16bit_model_name,
    prequantized_snapshot_original,
    keep_compile_settings,
    sync_load_when_quantizing,
    _resolve_hub_repo_cached_file,
    _tokenizer_cache_dir,
    _tokenizer_revision,
    _tokenizer_wants_local_only,
)
from .models._fp8_int4_export import savable_torchao_config
from .models._utils import (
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
)
from .lora_server import is_lora_server, save_lora_server, warn_expert_lora_servers
from .models.mistral_format import raise_if_merging_mistral_format_view
from .models.inkling2 import (
    inkling2_lora_gguf_adapter,
    inkling2_release_dtype,
    is_inkling2_config,
    raise_if_merging_inkling2,
    save_inkling2_merged_16bit,
)
from .models.nemochonk import raise_if_merging_nemochonk
from .ollama_template_mappers import (
    OLLAMA_TEMPLATES,
    MODEL_TO_OLLAMA_TEMPLATE_MAPPER,
    _format_ollama_system_line,
)
from .device_type import clean_gpu_cache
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
from peft.tuners.tuners_utils import BaseTuner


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
            **kwargs,
        ):
            model = _original(self, *args, **kwargs)
            model._unsloth_peft_unloaded = True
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

# llama.cpp specific targets: all takes 90s, the below 60s.
LLAMA_CPP_TARGETS = [
    "llama-quantize",
    "llama-cli",
    "llama-server",
]

# is_kaggle_environment needs a real kernel, not a KAGGLE_* variable: the Kaggle CLI reads those on an ordinary laptop, and the branches below (/tmp save paths, deleting the cached base model) are all wrong there.
from .disk_utils import (
    KAGGLE_TMP,
    is_colab_environment,
    is_kaggle_environment,
    estimate_gguf_export_bytes,
    free_bytes,
    kaggle_tmp_redirect,
    logical_numel,
    model_16bit_bytes,
)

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
    """`quant_method` is lowercased with aliases resolved; IQ quants need an imatrix."""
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
    """A description that survives an exception with no message: f"{exc}" is the EMPTY STRING when args are empty, so leading with the type keeps the class of failure visible."""
    text = str(exc).strip()
    name = type(exc).__name__
    return f"{name}: {text}" if text else name


def has_curl():
    return shutil.which("curl") is not None


CURL_FLAG = "-DLLAMA_CURL=ON" if has_curl() else "-DLLAMA_CURL=OFF"


# llm-compressor FP8/FP4 export for vLLM: alias -> (scheme, needs_calibration, dir suffix). needs_calibration only for static activation scales (FP8 static, NVFP4); the rest run data-free. Schemes absent from the installed compressed-tensors are gated at runtime.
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


# torchao portable export: device-agnostic FP8 / INT8, no NVIDIA GPU needed. alias -> (kind, sibling suffix); FP8 writes safetensors, INT8 .bin, both load in vLLM.
TORCHAO_EXPORT_SCHEMES = {
    "torchao_fp8": ("fp8", "torchao-fp8"),
    "torchao_int8": ("int8", "torchao-int8"),
    "portable_fp8": ("fp8", "torchao-fp8"),
    "portable_int8": ("int8", "torchao-int8"),
}


def _normalize_safe_serialization(safe_serialization):
    """`None` means the safetensors default, and never a pickle.

    Unsloth's message and docs say to pass `safe_serialization = None` to FORCE
    safetensors, but `None` is falsy to peft and transformers, so forwarding it writes the
    `.bin` that advice exists to avoid (unsloth#1792). `True` and `False` pass through, so
    an explicit `False` still writes a pickle.
    """
    return True if safe_serialization is None else safe_serialization


@contextmanager
def _save_bare_params4bit_quant_state(model):
    """Write the bitsandbytes quant state of bare `Params4bit` parameters (fused MoE experts).

    bitsandbytes only serializes a QuantState from `Linear4bit._save_to_state_dict`, so a
    fused expert stack quantized in place (gpt-oss `experts.gate_up_proj`) is saved as
    packed bytes alone and cannot be reloaded. This adds the same `<name>.absmax`,
    `<name>.quant_map`, `<name>.quant_state.bitsandbytes__nf4`, ... entries Linear4bit
    writes, for the duration of one save. Models without such parameters are untouched.
    """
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
    """Inkling 2's experts-only NF4 stacks: the model has no bitsandbytes quantization config, so a checkpoint
    holding their NF4 bytes and quant state could not be reloaded. Saved as the 16-bit values they decode to."""
    try:
        from .models.inkling2_packed import is_inkling2_nf4_experts
    except Exception:
        return False
    return is_inkling2_nf4_experts(module)


def _dequantized_params4bit(param):
    from .models.inkling2_packed import inkling2_nf4_expert_dense
    return inkling2_nf4_expert_dense(param, device = "cpu")


def _add_bare_params4bit_quant_state(model, state_dict):
    """A caller-supplied `state_dict` (`save_pretrained(path, state_dict = model.state_dict())`, the
    Trainer's saves) was built before `_save_bare_params4bit_quant_state` installed its hooks, and
    transformers writes it as given. Returns a copy with the same quant state entries added next to
    each bare `Params4bit` it holds, or the dict itself when there is nothing to add. The live quant
    state is only attached to the live parameter's own packed bytes; other packed bytes need their
    quant state in the dict (or on a `Params4bit` value), else this raises."""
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
                # Packed bytes from elsewhere (an EMA snapshot, another checkpoint): the live
                # parameter's absmax would describe different codes and silently corrupt the save.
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
    """True when `value` is `param`'s packed data: the same storage, or equal bytes. The byte
    comparison moves bounded slices of the live data to `value`'s device (a CPU-offloaded
    `state_dict` never pulls a full fused expert tensor back onto the GPU) and stops at the first
    differing slice. Errors during the comparison (OOM, device faults) propagate."""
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
    # Non-contiguous: slice along dim 0 (each slice copies at most its own rows).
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
    """The QuantState describing a supplied `value` for the bare `Params4bit` `param`: the value's
    own (a `Params4bit` from another model), else the live one when `value` is packed like `param`
    (whether it is the live data is checked by the caller), else None (not 4-bit packed: leave it)."""
    own = getattr(value, "quant_state", None)
    if own is not None and hasattr(own, "as_dict"):
        return own
    if not isinstance(value, torch.Tensor):
        return None
    if value.shape != param.shape or value.dtype != param.dtype:
        return None
    return param.quant_state


def _with_bare_params4bit_state_dict(model, original, args, kwargs):
    """`args`, `kwargs` of a full save, with a caller-supplied `state_dict` (keyword or positional,
    located by binding `original`'s signature) given its bare `Params4bit` quant state."""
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
    """Keep only the keywords `push_fn` actually accepts.

    transformers 5 dropped `use_temp_dir` and `safe_serialization` from
    `PushToHubMixin.push_to_hub`, which always stages in a temp dir and always writes
    safetensors, so passing them raises `TypeError: push_to_hub() got an unexpected
    keyword argument 'use_temp_dir'`. Probed from the signature, not a version; `**kwargs`
    keeps everything.

    A dropped keyword is reported only when honouring it would have changed the upload, so
    only an explicit `safe_serialization = False`, which asked for a pickle it will not get.
    """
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
    """Does this `save_pretrained` still take `safe_serialization`?

    transformers 5 removed the parameter and always writes safetensors, so an explicit `False`
    is absorbed by `**kwargs` and the export is silently not the pickle that was asked for.
    Probed from the signature, not a version, like `_filter_push_to_hub_kwargs`.

    Answers True whenever it cannot tell, because a wrong warning is worse than none: an
    unreadable signature, and a `(*args, **kwargs)` passthrough, which is the shape of
    `patch_saving_functions`' own wrapper and says nothing about what it forwards to.
    """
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
    """Is `save_method` the adapter-only save, i.e. "do not merge anything"?

    Spelled the way every other reader here spells it, so `"LoRA"` and `"lora "` mean
    `"lora"`. A non-string (Studio passes `None` for whisper) is not an adapter save.
    """
    if not isinstance(save_method, str):
        return False
    save_method = save_method.lower().strip().replace("-", "_").replace(" ", "_")
    return save_method in ("lora", "lora_server")


def _normalize_torchao_method(save_method):
    """Return (kind, suffix) if `save_method` is a torchao portable FP8/INT8 export, else None."""
    if not isinstance(save_method, str):
        return None
    key = save_method.lower().strip().replace("-", "_").replace(" ", "_")
    return TORCHAO_EXPORT_SCHEMES.get(key)


def _loaded_via_remote_code(obj):
    """True if `obj`'s class comes from downloaded custom code (an auto_map module). Transformers loads auto_map code into ``transformers_modules``, so such a class proves the original load really ran that remote code and passed the consent gate. Export paths derive their reload trust_remote_code from that already-approved decision instead of from a checkpoint's static ``auto_map``, so a model that loads with built-in classes never has unvetted remote code run when re-read during quantization export. Walks PEFT / wrapper layers and processor components."""
    seen = set()
    queue = [obj]
    while queue and len(seen) < 16:
        node = queue.pop(0)
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        # __module__ can be None on dynamically created or C-extension classes; treat a non-string as "not remote code" rather than crashing the export.
        module = getattr(type(node), "__module__", None)
        if isinstance(module, str) and module.startswith("transformers_modules"):
            return True
        if hasattr(node, "get_base_model"):
            try:
                queue.append(node.get_base_model())
            except Exception:
                pass
        # PEFT / trainer wrappers hold the real model in base_model / model; a ProcessorMixin holds its (possibly custom-code) components as attributes.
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
    """Did the load consent to remote code? A `trust_remote_code=True` stamp from the loader, or a model / tokenizer class that came from auto_map code (which only runs after consent)."""
    try:
        if getattr(model, "_unsloth_trust_remote_code", False) is True:
            return True
    except Exception:
        pass
    return _loaded_via_remote_code(model) or _loaded_via_remote_code(tokenizer)


@contextmanager
def _gguf_converter_remote_code(approved):
    """Keep convert_hf_to_gguf.py to the load's trust decision, as Studio's export does.

    The converter loads several architectures' tokenizers with trust_remote_code=True, so a
    checkpoint loaded without consent could run its auto_map code there. Transformers imports
    that code only from its HF_MODULES_CACHE copy, which the converter child inherits: a path no
    directory can be created at refuses it. Checkpoints without auto_map never read it."""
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
    """The config llama.cpp's converters need for a class name they do not know, else None."""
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
    """convert_hf_to_gguf.py knows only the ForConditionalGeneration class: swap in its config for the run."""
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
    """(scheme, needs_calibration, suffix) if `save_method` is an FP8/FP4 compressed export, else None. Near-miss unsupported FP8/FP4 names raise a precise error instead of falling through to the generic "unknown save_method"."""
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
    """True if llama.cpp's Makefile is the post-CMake-migration deprecation stub, so `make` cannot build it. A missing or empty checkout returns False so it is not treated as CMake-only: the caller then probes make and fails loudly on a real error."""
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
    """Set every `hf_quantizer` under `model` to None; returns `(owner, quantizer)` pairs to restore."""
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
    """Detach a dense GGUF load's quantizer and config: save_pretrained refuses one, the converter doesn't know the other."""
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


def _merge_needs_cache_purge(model, *directories):
    """True unless every directory (the destination and the spill location, which may sit on
    different disks) measurably holds twice the 16-bit checkpoint. Unmeasurable purges."""
    try:
        need = model_16bit_bytes(model)
        frees = [free_bytes(directory) for directory in directories]
    except Exception:
        return True
    if not need or not frees or any(free is None for free in frees):
        return True
    return any(free < 2 * need for free in frees)


def _free_cached_model(model):
    from huggingface_hub import scan_cache_dir
    cached_repos = list(scan_cache_dir().repos)

    # Delete the cached repo matching the model being saved: saves 4GB of disk, useful on Kaggle.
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
                except torch.cuda.OutOfMemoryError:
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
    """A classifier, masked language model or bare encoder. Repo-code models may define generate() without GenerationMixin, which can_generate() does not see."""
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
    # Left padding is for generate(). A BERT classifier reads the first token, and BART positions are absolute.
    if getattr(source_tokenizer, "_unsloth_keep_padding_side", False) or (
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
    """Return the class retained during loading, never re-resolve a mutable source."""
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
    """Drop `mtp_num_hidden_layers` from a config dict when the tensors carry no MTP weights. Never raises. "Has a head" comes from the zoo's `mtp_head_is_present`, so this and `reconcile_mtp_config` cannot disagree."""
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
    """The trained MTP head attached as `_unsloth_mtp_head` anywhere under PEFT wrappers, else None.

    Walks `__dict__` / `_modules` directly: `getattr` on a PeftModel forwards misses down the
    wrapper chain, so a plain lookup would answer for the wrong holder or recurse.
    """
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
    """Head-relative checkpoint names (`fc.weight`); `mtp_state_dict` excludes shared target tensors."""
    getter = getattr(head, "mtp_state_dict", None)
    return dict(getter() if callable(getter) else head.state_dict())


def _mtp_head_info(head):
    info = getattr(head, "_unsloth_mtp_info", None)
    return dict(info) if isinstance(info, dict) else {}


def _mtp_head_tensor_names(model):
    """Checkpoint names the attached head will occupy, or [] when none is attached."""
    head = _attached_mtp_head(model)
    if head is None:
        return []
    # Qwen3.5 heads use relative names under `mtp.`; NextN heads (prefix "") already use full names.
    prefix = _mtp_head_info(head).get("prefix")
    prefix = "mtp." if prefix is None else prefix
    return [prefix + name for name in _mtp_head_state_dict(head)]


def _is_main_rank():
    """Only one process writes the head when several save the same folder."""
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
    """Write the attached trained MTP head into a saved checkpoint. No-op when none is attached."""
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


# Set while an Unsloth saver writes a checkpoint it stitches the head into itself, so the plain
# `save_pretrained` wrapper (unsloth/models/speculative.py) does not stitch it a second time,
# however the wrappers are stacked (an export reload wraps it again from outside).
_INTERNAL_MTP_SAVE = contextvars.ContextVar("unsloth_internal_mtp_save", default = False)


@contextmanager
def _dtensor_state_dict_outside_inference_mode(model):
    """Inference mode breaks state_dict() on DTensor params left by an adapter-only gather, so save with it off."""
    sharded = False
    if torch.is_inference_mode_enabled() and isinstance(model, torch.nn.Module):
        try:
            from torch.distributed.tensor import DTensor
        except Exception:
            DTensor = None
        sharded = DTensor is not None and any(isinstance(p, DTensor) for p in model.parameters())
    if not sharded:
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
        stale = os.path.join(save_directory, "mtp_head.safetensors")
        if os.path.isfile(stale):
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
    """Push for `unsloth_save_model` with a trained MTP head: save locally, stitch, upload the folder.

    Every direct-to-hub writer streams the stock head from the original shards, so the head can
    only be written into a local copy.
    """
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
        # The card the hub path writes, staged here so it lands in this commit on this revision.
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
    """Coerce each module's legacy list/tuple/set ``_tied_weights_keys`` to dict form, returning ``[(module, original), ...]`` to restore. transformers >= 5 save_pretrained calls ``.keys()`` on it, so a model still declaring a list (NemotronH) crashes mid-save."""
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
    """Undo _coerce_tied_weights_keys_to_dict."""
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
    """Every whole-model export refuses an apply_pipeline_parallel or apply_expert_parallel model (each rank holds
    only its experts) before it writes anything (see _refuse_model_parallel_export). A tensor parallel model (tp, or tp x DDP-style dp) is gathered to rank 0,
    which runs the export; the other ranks wait for it (models/tp_replica.py)."""

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            model = args[0] if args else kwargs.get("model", kwargs.get("self"))
            if model is not None and _is_unsloth_pipeline_parallel(model):
                # UNSLOTH_PP_SIZE: the whole model back on every rank, rank 0 exports (refused otherwise).
                _refuse_model_parallel_export(model, method)
                from .models.pp_env import pp_collective

                _refuse_tp_in_place_merge(fn, method, args, kwargs)
                return pp_collective(model, method, lambda: fn(*args, **kwargs))
            if model is not None and _is_unsloth_tensor_parallel(model):
                from .models.tp_replica import collective_applies, tp_collective
                if collective_applies(model):
                    _refuse_tp_in_place_merge(fn, method, args, kwargs)
                    # The whole model, also for LoRA-only writers: they run under inference_mode, where
                    # state_dict() cannot detach the frozen DTensor shards.
                    return tp_collective(model, method, lambda: fn(*args, **kwargs), "all")
            if model is not None:
                _refuse_model_parallel_export(model, method)
            return fn(*args, **kwargs)

        return wrapper

    return decorate


def _normalize_tied_weights_keys_for_save(save_fn):
    """Coerce legacy list-form ``_tied_weights_keys`` to dict for the duration of a save, then restore: transformers >= 5 re-ties from the dict's VALUES, so a persisted ``{k: k}`` self-map would no-op a later resize/re-tie. ``model`` is the first positional arg (bound-method self) or the ``model=`` keyword."""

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
    """Merging needs the memory the training-time NF4 dequant cache held. A module-level helper rather than a local import, because `unsloth_save_model` forwards its own locals() as keywords."""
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
    save_method: str = "lora",  # ["lora", "merged_16bit", "merged_4bit"]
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

    # Normalised before `save_pretrained_settings` is captured; `_force_safe_serialization` records the
    # caller's None for the low-CPU downgrade below.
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
        # Bookkeeping for the normalisation above, not a `save_pretrained` keyword.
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
    if save_method == "merged_16bit" and is_inkling2_config(getattr(model, "config", None)):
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
        # _create_repo has errors due to **kwargs getting accepted, and commit_description does not seem to work.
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

    # The trained MTP head is stitched into safetensors checkpoints only.
    _keeps_mtp_head = _attached_mtp_head(model) is not None
    if _keeps_mtp_head and not safe_serialization:
        raise ValueError(
            "Unsloth: a model with a trained MTP head saves as safetensors; drop `safe_serialization = False`."
        )
    # Already True above; the caller passing None keeps the downgrade below from undoing it.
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

    # Kaggle and Colab allow only 20GB of disk, so free up 4GB of space, but only when the
    # destination or the spill location is short: the merge reads the loaded weights, so the cache is not needed, yet
    # deleting it forces a full re-download on the next load of the same model.
    if (IS_KAGGLE_ENVIRONMENT or IS_COLAB_ENVIRONMENT) and _merge_needs_cache_purge(
        internal_model, save_pretrained_settings["save_directory"], temporary_location
    ):
        logger.warning_once(
            "Unsloth: Kaggle/Colab has limited disk space. We need to delete the downloaded\n"
            "model which will save 4-16GB of disk space, allowing you to save on Kaggle/Colab."
        )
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

    # A merged tensor lives on the GPU of its source layer, so budget against W's own device: a GPU0-only check OOMs GPU1+ on a sharded model.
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

    # All tensors MUST be torch.Tensor and not torch.nn.parameter.Parameter.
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
    # The merged state dict is what gets written, so its keys decide MTP presence; a trained
    # head attached to the model is stitched in right after the write.
    _strip_absent_mtp_declaration(
        new_config, list(state_dict.keys()) + _mtp_head_tensor_names(model)
    )
    original_model = model
    new_config = type(model.config).from_dict(new_config)
    while hasattr(original_model, "model"):
        original_model = original_model.model
        original_model.config = new_config
    model.config = new_config

    # try/finally: a failed write must not leave the caller holding the scrubbed config.
    # The merged dict is 16-bit, but `save_pretrained` on a model with an `hf_quantizer` replaces a
    # caller-supplied `state_dict` with the quantizer's (`None` for bitsandbytes, so the live 4-bit
    # `state_dict()`), every transformers version: detach the quantizer for this write.
    _detached_quantizers = _detach_hf_quantizers(internal_model)
    try:
        if save_pretrained_settings["push_to_hub"] and (username != actual_username):
            print(f"Unsloth: Saving to organization with address {new_save_directory}")
            # Pushing to an organization: .save_pretrained does not work, so save locally first and upload manually.
            save_pretrained_settings["save_directory"] = new_save_directory
            save_pretrained_settings["push_to_hub"] = False
            internal_model.save_pretrained(**save_pretrained_settings)

            filenames = os.listdir(new_save_directory)

            hf_api = HfApi(token = save_pretrained_settings["token"])

            print("Unsloth: Uploading all files... Please wait...")
            hf_api.upload_folder(
                folder_path = new_save_directory,
                path_in_repo = ".",
                repo_id = new_save_directory,
                repo_type = "model",
                commit_message = "(Trained with Unsloth)",
                ignore_patterns = "*.md",
            )
        else:
            with _internal_mtp_save():
                internal_model.save_pretrained(**save_pretrained_settings)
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

    # No collect per entry: the loop allocates nothing, so the collect below finds the same cycles.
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
    # GPU conversion for GGUF weirdly breaks; see ggerganov/llama.cpp#7062.
    run_installer = subprocess.Popen(
        full_command, stdout = subprocess.DEVNULL, stderr = subprocess.STDOUT
    )
    return run_installer


# Cap the first-use auto-install at the exact vetted patch, so no inflated "0.999.0" or in-range "0.12.999" from a mirror is pulled. Floor 0.6.0 keeps torch>=2.4 resolvable (0.7+ need torch>=2.7).
_LLM_COMPRESSOR_SPEC = "llmcompressor>=0.6.0,<=0.12.0"

# Highest transformers llm-compressor 0.10.x/0.12.x runs against (it pins <=4.57.6). It imports TORCH_INIT_FUNCTIONS, removed in transformers 5.x, so a newer-transformers model dies with a cryptic ImportError AFTER the expensive merge. Bump with llm-compressor.
_LLM_COMPRESSOR_MAX_TRANSFORMERS = "4.57.6"


def _transformers_exceeds_llm_compressor_ceiling(transformers_version = None):
    """(exceeds, active_version) comparing the active transformers to the llm-compressor ceiling. `exceeds` is True only when both versions parse and the active one is strictly newer; any parse failure returns False (fail open) so a real attempt still surfaces the underlying error."""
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
    """Return the llm-compressor-main shadow PYTHONPATH, or None if not set."""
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
    """Import llm-compressor for FP8/FP4 export, installing a version-pinned copy on first use (pinning the current torch + transformers so pip does not upgrade them). install_missing_dependencies=False or UNSLOTH_DISABLE_LLM_COMPRESSOR_AUTOINSTALL=1 forbids the install and raises with the manual install command instead. Returns (oneshot, QuantizationModifier)."""
    try:
        from llmcompressor import oneshot
        from llmcompressor.modifiers.quantization import QuantizationModifier
        return oneshot, QuantizationModifier
    except Exception:
        pass

    # The in-process import can fail under Unsloth's transformers patches while the unpatched quantize subprocess imports fine. Reinstalling cannot fix that, and pip's pinned re-resolve backtracks destructively (numpy<2 from source), so skip it. The caller discards the return value.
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

    # Prefer pip, falling back to uv when the interpreter has no pip seeded (uv-created or relocatable venvs), so the export does not die on "No module named pip".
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
    # Download the 10th latest release since the latest might be broken; this is the fallback mechanism.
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


def _gguf_drops_bf16() -> bool:
    """True only with UNSLOTH_GGUF_BF16_HARDWARE_FALLBACK=1 on hardware without bf16 (or a failing probe). GGUF tools run on CPU, so a bf16 GGUF needs no bf16 GPU; f16 would overflow |w| > 65504."""
    if os.environ.get("UNSLOTH_GGUF_BF16_HARDWARE_FALLBACK", "0") != "1":
        return False
    try:
        return not torch.cuda.is_bf16_supported()
    except Exception:
        return True


def _choose_first_conversion(
    quantization_methods,
    model_dtype,
    has_imatrix = False,
):
    """Pick the dtype of the initial HF to GGUF conversion. Single-pass fast path: one requested output that convert_hf_to_gguf.py can emit directly (f32/f16/bf16/q8_0) is converted straight to it, skipping the llama-quantize pass and the 16-bit intermediate. An imatrix forces the two-pass route since only llama-quantize can apply one. Every other case converts to the source dtype first, so each method is quantized from weights identical to the checkpoint."""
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
):
    """Convert to GGUF and place the files in `gguf_directory`; without a staging folder the converter writes to the CWD. `intermediate_is_transient` says the text GGUF is only the quantizer's input and is deleted afterwards, so it must not replace a file already at its name (a prior BF16 / F16 export)."""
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
    for file in initial_files:
        if not os.path.exists(file):
            # Gated like the outer handler: disk advice is only right when disk is the problem, and a converter with no llama.cpp support fails here with space to spare.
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
    """`X-mmproj.gguf` -> `mmproj-X.gguf`: LM Studio only pairs a projector whose name starts with `mmproj`."""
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
    """Unused names in `gguf_directory` for a throwaway intermediate whose own name is taken. One
    marker for every shard, ahead of the `-0000k-of-0000n` suffix llama-quantize finds the rest by."""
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
    """`(staging, created_gguf_directory)`: a hidden folder inside `gguf_directory` for the converter output, so placing it is a rename even when the CWD is on another filesystem, and a failed conversion is one rmtree. `(None, False)` on failure keeps the CWD placement."""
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
    """False on Windows when a converter output inside `staging` could pass MAX_PATH, so a deep destination keeps the CWD placement that worked before."""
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
    """Sibling to write `final` under before `_place_gguf_output` moves it in; a short name when `.tmp` would pass NAME_MAX or Windows MAX_PATH."""
    head, name = os.path.split(final)
    if len(os.fsencode(name)) + 4 <= 255 and not (
        IS_WINDOWS and len(os.path.abspath(final)) + 4 > _WINDOWS_MAX_PATH_CHARS
    ):
        return final + ".tmp"
    return os.path.join(head, f"~{os.urandom(4).hex()}.tmp")


def _place_gguf_output(src, dst):
    """`os.replace` is a rename that also overwrites on Windows; anything it refuses (cross-device, directory at `dst`, held file) falls back to `shutil.move`."""
    if os.path.abspath(src) == os.path.abspath(dst):
        return
    try:
        os.replace(src, dst)
    except OSError:
        shutil.move(src, dst)


def _record_gemma_linear_rope_in_gguf(
    model_directory,
    gguf_files,
    factor = None,
):
    """llama.cpp's Gemma / Gemma 2 converters write no RoPE scaling, so a GGUF of a model with
    linear scaling ran unscaled. llama.cpp reads `<arch>.rope.scaling.*` for every architecture,
    so add them to the converter's output; llama-quantize copies them into every quant.
    `factor` is the scaling the live model applies (1.0 = none); None reads `config.json`.
    The keys go into each file's header in place: the tensor data moves up by at most a few
    alignment units, so no second copy of the weights is ever on disk."""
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
        # Everything needed to rewrite the header, read before any byte changes; None when
        # there is nothing to add, _NO_METADATA for a later shard of a split GGUF, which
        # carries only split.* keys: llama.cpp reads every hparam (and llama-quantize copies
        # every key) from the first shard alone. The reader's map is released on return.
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
        # Edited under another name, so an interrupted edit never leaves a broken file at `path`.
        # A short sibling name: appending to a near-limit basename (255 bytes, or Windows MAX_PATH) overflows it.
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
    quantization_method = "fast_quantized",  # Can be a list of options! ["q4_k_m", "q8_0", "q5_k_m"]
    first_conversion: str = None,
    is_vlm: bool = False,
    is_gpt_oss: bool = False,
    imatrix = None,
    gguf_directory: Optional[Union[str, os.PathLike]] = None,
    merge_is_disposable: bool = False,
    preexisting_weights = None,
    gemma_linear_rope = None,
):
    """Orchestrate the HF to GGUF conversion: install, convert, quantize. `imatrix` is a resolved local importance-matrix path, forwarded to llama-quantize and required for the IQ types. `gguf_directory` places outputs separately from the model input directory. `merge_is_disposable` says `model_directory` was written by this export purely to feed the converter, so its weights may be reclaimed if the quants would not otherwise fit; off by default. `gemma_linear_rope` is the linear RoPE factor the live Gemma / Gemma 2 applies (1.0 = none), recorded in the GGUF whatever `model_directory`'s config says; None reads that config."""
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
        # quantize_gguf gained the imatrix kwarg in a recent unsloth_zoo; fail fast before the expensive conversion rather than silently dropping it.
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
            # Deleted after quantizing (want_full_precision below), so it must never take a prior export's name.
            intermediate_is_transient = not is_gpt_oss
            and first_conversion not in quantization_method,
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

    if not is_gpt_oss:
        base_gguf = initial_files[0]

        methods_to_quantize = [
            m for m in dict.fromkeys(quantization_method) if m != first_conversion
        ]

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
                # Every quant, the Q2_K_L preset included, goes through unsloth-zoo so its recipe has one source of truth. Pass imatrix only when set, so an older zoo still handles plain quants; an inapplicable imatrix was rejected above.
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
                # Same gate as above: a broken quantizer with 19GB free is not a disk problem, and the outer handler cannot undo an explanation already baked into this message.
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
                    # Kaggle is not the only place a disk fills, and the rebuild advice below only fits a broken quantizer; on a full disk it is a long compile that fixes nothing.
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
        # Each llama-quantize pass loads the whole base GGUF into RAM, so run two at once only with headroom for two copies, else a multi-quant export that fit sequentially OOMs.
        try:
            base_bytes = sum(
                os.path.getsize(f)
                for f in initial_files
                if "-mmproj" not in os.path.basename(f).lower()
            )
            mem_ok = _host_memory_bytes()[1] >= int(2.5 * base_bytes)
        except Exception:
            mem_ok = False
        # Independent llama-quantize runs can overlap, capped at 2 workers. Sequential when streaming logs, on Kaggle/Colab, when RAM is tight, or when the kill switch is set.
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
                    # Remove only outputs this run created: a pre-existing file, or a canceled pass that never wrote, stays, so a rerun never deletes a prior artifact. The base is kept for retry.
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
                quantized_files.append(_quantize_one(quant_method))

        all_saved_locations.extend(quantized_files)
        quants_created = len(quantized_files) > 0
        print("Unsloth: Model files cleanup...")
        want_full_precision = first_conversion in quantization_method
        if quants_created:
            # exclude the projector from the base shards during cleanup.
            base_files = [f for f in initial_files if "-mmproj" not in os.path.basename(f).lower()]
            if not want_full_precision:
                for f in base_files:
                    if f in all_saved_locations:
                        all_saved_locations.remove(f)
                    Path(f).unlink(missing_ok = True)

            # Flip the list to get [text_model, mmproj] order; text models stay the same.
            all_saved_locations.reverse()

            # When the base format is preserved, move base files (and shards) off the list boundaries so example commands ([0]=model, [-1]=mmproj) stay correct.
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

    # Kaggle's working directory is ~20GB while /tmp on the same kernel is terabytes, so relative paths under /kaggle/working that do not fit move there. Absolute paths, hub pushes and non-Kaggle machines are untouched.
    _forwards_state_dict, _writes_model_verbatim = _merge_writer_disposition(self, save_method)
    save_directory = _preflight_merge_disk(
        self,
        save_directory,
        save_method,
        push_to_hub = push_to_hub,
        state_dict = state_dict,
        forwards_state_dict = _forwards_state_dict,
        writes_model_verbatim = _writes_model_verbatim,
        # No writer_runs_merge_guard: a plain merge here is written by unsloth_save_model, which never reaches merge_and_overwrite_lora. A compressed export does go through unsloth_generic_save, which the preflight recognises from the method alone.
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
license: apache-2.0
language:
- en
---

# Uploaded {method} model

- **Developed by:** {username}
- **License:** apache-2.0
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
    """create_repo(private=True) leaves an existing public repo public, so refuse before the first upload.

    No-op when `private` is falsy or the visibility lookup fails. Visibility is never changed here.
    """
    if not private:
        return
    try:
        if api is None:
            api = HfApi(token = token)
        is_private = getattr(api.repo_info(repo_id = repo_id, repo_type = "model"), "private", None)
    except Exception as exc:
        print(f"Unsloth: Could not confirm the visibility of {repo_id} ({exc}); continuing.")
        return
    if is_private is False:
        raise RuntimeError(
            f"Unsloth: private=True was requested but the Hugging Face repo {repo_id!r} already exists and is "
            "public. Refusing to upload so private weights are not published. Make the repo private on the Hub, "
            "push to a new repo id, or pass private=False."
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
            # "finetuned" for the same reason the other call sites say it: Unsloth trained it.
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

    # A processor cannot be called without an image, so ask its inner tokenizer instead.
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
    """
    Creates an Ollama Modelfile.
    Use ollama.create(model = "new_ollama_model", modelfile = modelfile)
    """
    ollama_modelfile = getattr(tokenizer, "_ollama_modelfile", None)
    if not ollama_modelfile or ollama_modelfile in OLLAMA_TEMPLATES.values():
        ollama_template_name = MODEL_TO_OLLAMA_TEMPLATE_MAPPER.get(base_model_name)
        mapped = OLLAMA_TEMPLATES.get(ollama_template_name)
        if isinstance(getattr(tokenizer, "chat_template", None), str):
            from .chat_templates import _choose_ollama_modelfile
            mapped = _choose_ollama_modelfile(tokenizer, mapped)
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
    system_message = getattr(tokenizer, "_ollama_system_message", None)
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
    """Turn the base-model cache pre-warm off for one export, then restore it, including on an exception. The pre-warm only helps the NEXT export, so on a disk that cannot hold the cached base and the export at once, the export wins."""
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


# The zoo's merge guard compares against int(free * 0.95), and model_16bit_bytes counts tensors only, with config, tokenizer and index on top. Ask the redirect for that same effective figure, else a "just big enough" directory is kept and the merge then refuses.
_MERGE_FREE_SPACE_RESERVE = 0.95

# torchao weight-only fp8 / int8: one byte per quantized weight.
_TORCHAO_SIBLING_WEIGHT_BITS = 8


def _compressed_scheme_weight_bits(scheme):
    """Bits per weight of a compressed-tensors sibling checkpoint: four for every scheme that quantizes weights to 4 bits (`W4*` and any `*FP4` microscaling variant), eight for the rest. Rounded the way unsloth_zoo rounds its GGUF table, since over-estimating costs headroom while under-estimating costs the whole export."""
    scheme = str(scheme).upper()
    return 4 if scheme.startswith("W4") or "FP4" in scheme else 8


def _compressed_ignore_patterns(model):
    """The compressed recipe's own `ignore` list for this model, or an empty list. Read out of `_compressed_quantize.py` rather than restated here, so the sizing cannot drift from the recipe the way it already had; that module is otherwise only ever executed by file path, and its module-level imports are stdlib only. Any failure returns nothing, leaving the estimate as it was."""
    try:
        from unsloth._compressed_quantize import compressed_ignore_patterns
        return list(compressed_ignore_patterns(getattr(model, "config", None)))
    except Exception:
        return []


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
    """`(name, parameter)` pairs, named where the module can say. `logical_numel` needs the name to spot MXFP4 packing, which has no `quant_state` and is identifiable only by the `_blocks` / `_scales` suffix. The fall back to `parameters()` keeps any object answering the older call working, just without the MXFP4 case."""
    try:
        return list(module.named_parameters())
    except Exception:
        return [("", parameter) for parameter in module.parameters()]


def _unquantized_parameter_bytes(model, ignore_patterns = ()):
    """Bytes a weight-only export leaves at 16 bits in the sibling checkpoint. compressed-tensors and torchao both quantize `Linear` weights only, so the input embeddings and an untied `lm_head` stay 16-bit and dominate the exclusion (0.5B of a measured 4.5B model). `ignore_patterns` is the recipe's `ignore` list and every module it names stays 16-bit too: a VLM's vision tower, a Qwen3-Next hybrid's linear-attention blocks, an MTP head, MoE router gates. Empty for torchao, which has no ignore list. Every parameter is measured with `logical_numel`, the same helper `model_16bit_bytes` uses, and NOT `numel()`: a 4-bit `Params4bit` reports its packed uint8 count, roughly half the logical one, and MXFP4 blocks are worth twice theirs, so believing `numel()` would price an ignored subtree at half what the export writes while the merge it is subtracted from was priced logically. Tied embeddings are one tensor and counted once, and a module already counted through an embedding getter or an enclosing ignored module is not counted again. Zero when the model does not answer."""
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
                if id(parameter) in seen:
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
    """Bytes of the quantized sibling written to `save_directory + "-<suffix>"`. `merge_bytes` is the 16-bit checkpoint size; only the part a weight-only scheme actually quantizes shrinks, the rest is copied across at 16 bits."""
    unquantized = min(_unquantized_parameter_bytes(model, ignore_patterns), merge_bytes)
    return int((merge_bytes - unquantized) * weight_bits / 16) + unquantized


def _full_model_checkpoint_bytes(model, state_dict = None):
    """Bytes `save_pretrained` writes for a model with no adapter to merge. Measured from the parameters' real storage rather than assumed to be a 16-bit merge, because this checkpoint is written with no cast: an fp32 model costs four bytes per parameter, a 4-bit one its packed storage. Zero when the model cannot be measured. A caller-supplied `state_dict` is measured INSTEAD of the model, because it is what `save_pretrained` writes and the two can disagree by a whole factor: only `"16bit" in save_method` casts the dict, so a `"lora"` save on a model with no adapter forwards an fp32 dict verbatim while the resident parameters are fp16. Undercounting is a missed `/tmp` redirect, which is how the 20GB Kaggle working directory fills."""
    try:
        # `is not None`, matching unsloth_generic_save, which forwards the dict on that test. An empty dict reaches save_pretrained and writes no tensors, so sizing the resident model would price tens of gigabytes for a save that writes none.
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
    """Bytes a `"16bit"` save writes for a caller-supplied `state_dict`. `unsloth_generic_save` casts every FLOATING entry to bf16/fp16 and leaves the rest alone, so floats are two bytes per element whatever they arrived as and integer or bool entries keep their width. `numel()` and not `logical_numel`, because these are the tensors the writer writes: a packed 4-bit entry is stored exactly as it stands, not expanded."""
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
    """True when two paths sit on the same mount. Neither path has to exist: the nearest existing ancestor answers, exactly as `free_bytes` resolves the disk it measures, because that ancestor is the filesystem a write really lands on. A destination is routinely absent here, and stat-ing it directly raised into the callers' broad handlers, so a first export got no TMPDIR warning at all. Raises when either side cannot be identified, which every caller reads as "cannot tell"."""
    left_id = _filesystem_id(left)
    right_id = _filesystem_id(right)
    if left_id is None or right_id is None:
        raise OSError(f"Unsloth: cannot identify the filesystem holding `{left}` or `{right}`.")
    return left_id == right_id


def _in_ram(path):
    """Whether files in `path` are kept in RAM, as in the /tmp of Fedora, Arch and Debian 13. Linux only, False when unknown."""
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
    """Folder in which a temporary 16-bit merge (2 bytes per parameter) is made: that of `beside`, the export itself, or for
    an upload the system's temp folder, unless that is in RAM: then the current folder. On Kaggle always the temp folder,
    the large disk there."""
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


def _destination_holds_torchao_staging(destination, need_bytes, staging_bytes):
    """Can the redirect target hold the torchao staging merge as well? `_unsloth_save_torchao` merges into `tempfile.mkdtemp()` and removes it only after quantization, so where the tempfile default and the redirect target share a filesystem (a Kaggle kernel, where both are /tmp) the staging checkpoint and the quantized sibling coexist on the destination. Checked here rather than added to `need_bytes` because the staging directory never lands in /kaggle/working, and charging it there would relocate exports that fit. So this can only cancel a redirect, never cause one, and only when the destination could not have held the export anyway."""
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
    """Say so when the quantized sibling lands on a disk nobody measured. Compressed and torchao exports build their output lexically as `save_directory + "-<suffix>"`, so the sibling is a child of the PARENT of `save_directory`, the same filesystem the preflight probed, unless `save_directory` is itself a symlink or a mount point. Then the probe answers for the target while the sibling is written on the other side: a `model` symlinked into a roomy /tmp passes while `model-fp8` fills a 20GB working directory. A warning rather than a different redirect: a redirect already moves both, and the uncovered case is the one where none fires."""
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
    """Say so when TMPDIR cannot hold the staging merge either. While `tempfile` resolves onto the destination filesystem, `_destination_holds_torchao_staging` answers the whole question; when it does not, that function returns True and nothing has measured the staging filesystem at all, so a 4GB tmpfs is handed a 60GB merge and `_unsloth_save_torchao` dies inside `tempfile.mkdtemp` without naming TMPDIR. A warning, not a refusal: the staging merge is written to TMPDIR whether or not the export was relocated, so declining the move leaves the identical failure and puts the output on the smaller disk too."""
    try:
        if staging_bytes <= 0:
            return
        staging_directory = _temporary_merge_parent(destination)
        if _same_filesystem(staging_directory, destination):
            return
        free = free_bytes(staging_directory)
        # The staging merge is written by merge_and_overwrite_lora, which refuses it unless free * 0.95 covers it, so the bare size leaves a 5% band where the merge dies silently.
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
    """Say so when the export is handed back a filesystem that cannot hold it. Cancelling the torchao redirect returns the quantized sibling to `save_directory`, and outside `UNSLOTH_KAGGLE_USE_TMP=1` the redirect fired precisely because that filesystem measured too small. Nothing downstream covers the sibling: the torchao merge is staged in TMPDIR, so `merge_and_overwrite_lora`'s `free * 0.95` measures the staging disk and never this one, and the sibling is written at the very end of a long quantization. Cancelling is still right, but it must not be silent for the minutes that takes. A warning, not a refusal: this preflight never raises and the sibling is an estimate."""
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
    """What `save_pretrained_merged`'s writer does with a supplied `state_dict`, as `(forwards, verbatim)` for `_preflight_merge_disk`. Three writers sit behind that one entrypoint and disagree: a compressed-tensors or torchao export hands the dict to `unsloth_generic_save(save_method="merged_16bit")`, which casts every floating entry to two bytes, so it is sized from the dict; `unsloth_save_model` on an architecture that walks `.model.layers` rebuilds the dict from the merged layers and drops what it was handed; and `unsloth_save_model` on any other architecture calls `save_pretrained(**save_pretrained_settings)` with the caller's dict untouched AND uncast, so the bytes written are the dict's own, at its own dtypes. Never raises: an unreadable model or unrecognised method reports the conservative `(False, False)`."""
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
    # A PeftModel in the generic fallback writes ADAPTERS, not a checkpoint, so it keeps its own sizing rather than being priced a full model.
    if isinstance(model, (PeftModel, PeftModelForCausalLM)):
        return False, False
    try:
        # The same predicate unsloth_save_model dispatches on, and no other.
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
    """config.json of each base the model names (PEFT base, then _name_or_path), at the loaded commit, cache first."""
    config = getattr(model, "config", None)
    loaded = getattr(config, "_name_or_path", None)
    names = [
        getattr(peft_config, "base_model_name_or_path", None)
        for peft_config in (getattr(model, "peft_config", None) or {}).values()
    ]
    names.append(loaded)
    for name in dict.fromkeys(n for n in names if isinstance(n, str) and n):
        # The loaded config's _commit_hash pins the snapshot it came from; another repo has no pin.
        revision = getattr(config, "_commit_hash", None) if name == loaded else None
        try:
            if os.path.isdir(name):
                path = os.path.join(name, "config.json")
            else:
                from huggingface_hub import hf_hub_download
                try:
                    path = hf_hub_download(
                        name, "config.json", revision = revision, local_files_only = True
                    )
                except Exception:
                    path = hf_hub_download(name, "config.json", revision = revision)
            with open(path, encoding = "utf-8") as f:
                yield json.load(f)
        except Exception:
            continue


def _restore_lfm3_audio_release_config(model, save_directory):
    """Swap LFM3-Audio's saved text_config layout for the base's release (lfm / encoder) one, the only one llama.cpp reads."""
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
        # The dtype the weights were written in and the code modules the save copied, not the release's.
        # `lfm` takes text_config's schema: the effective text settings (e.g. a user rope_scaling) win over the release's.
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
    # A merged folder has no PEFT base to read the release config from later. 4-bit keeps its quantization_config.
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


def _stamp_saved_config_float32(save_directory):
    # save_pretrained writes the resident model's 16-bit dtype, and dtype = "auto" would then
    # cast the float32 tensors back down on load.
    path = os.path.join(save_directory, "config.json")
    if not os.path.exists(path):
        return
    with open(path, "r", encoding = "utf-8") as f:
        data = json.load(f)

    def _walk(obj):
        if isinstance(obj, dict):
            for key in ("torch_dtype", "dtype"):
                if obj.get(key) in ("bfloat16", "float16"):
                    obj[key] = "float32"
            for value in obj.values():
                _walk(value)
        elif isinstance(obj, list):
            for value in obj:
                _walk(value)

    _walk(data)
    with open(path, "w", encoding = "utf-8") as f:
        json.dump(data, f, indent = 2, sort_keys = True)
        f.write("\n")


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
    """Kaggle only: send a merge that cannot fit in /kaggle/working to /tmp. Never raises. A merge short of space on an ordinary machine is already handled by unsloth_zoo's own guard, which knows about shard streaming and the push_to_hub fallbacks; this exists so the ~20GB Kaggle working directory stops being the ceiling when a terabyte of overlay is mounted beside it. Skipped when pushing to the hub, where `save_directory` is a repo id and rewriting it would push to the wrong repository. `forwards_state_dict`: the writer hands a supplied `state_dict` to `save_pretrained` for a 16-bit save, casting floating entries to two bytes, as `unsloth_generic_save` does; `unsloth_save_model`'s merge path instead rebuilds the dict from the merged layers and drops what it was given. `writes_model_verbatim`: the writer copies what it holds with no cast at all, which is `unsloth_save_model`'s generic architecture fallback, so the checkpoint is the dict's own bytes at its own dtypes, or the resident parameters' bytes when no dict was supplied. `writer_runs_merge_guard`: the writer is `unsloth_generic_save`, whose PEFT branch is the only caller of `merge_and_overwrite_lora` here and so the only writer bringing its `free * 0.95` guard, deliberately separate from the two SIZING flags since a compressed export is cast to two bytes and sized accordingly yet reserves nothing unless there is an adapter to merge. `_merge_writer_disposition` decides the first two for the public entrypoint."""
    if push_to_hub:
        return save_directory
    # unsloth_save_model normalizes spaces before dispatching, so "merged 16bit" is the same full merge as "merged_16bit" and must be measured as one.
    method = str(save_method).lower().strip().replace("-", "_").replace(" ", "_")
    try:
        # Every compressed export keeps the 16-bit merge at save_directory and writes a quantized sibling beside it, so all of them belong here, not just mxfp4.
        compressed = _normalize_compressed_method(method)
    except Exception:
        # An unsupported near-miss name raises later, where the message is.
        return save_directory
    # The torchao portable exports have the same shape: a quantized sibling at save_directory + "-<suffix>".
    torchao = _normalize_torchao_method(method)
    # "lora" on a model with no adapter writes the WHOLE model: both save paths fall back to save_pretrained, so a full fine-tune asked for "lora" fills /kaggle/working like a merge. A real PeftModel writes adapters only and is still skipped.
    is_peft = isinstance(model, (PeftModel, PeftModelForCausalLM))
    full_model_lora = method == "lora" and not is_peft
    # unsloth_generic_save reaches for model.state_dict() only when given none, so a model with no adapter is saved from whatever dict it holds; a PeftModel goes to merge_and_overwrite_lora, which takes no state dict at all.
    supplied_dict = state_dict if (forwards_state_dict and not is_peft) else None
    # Same reason the dict is only followed for a non-PEFT model: a PeftModel never reaches the fallback that would copy one verbatim.
    verbatim = bool(writes_model_verbatim) and not is_peft
    if compressed is None and torchao is None and method != "merged_16bit" and not full_model_lora:
        return save_directory
    try:
        # A merge writes 2 bytes per parameter and no GGUF, so this is model_16bit_bytes, not the GGUF estimate, which always prices an intermediate conversion. The no-adapter save writes the dictionary it was handed, cast, so an empty one writes almost nothing and sizing the model would relocate it off persistent Kaggle storage.
        if full_model_lora or verbatim:
            need = _full_model_checkpoint_bytes(model, state_dict)
        elif supplied_dict is not None:
            need = _cast_16bit_state_dict_bytes(supplied_dict)
        else:
            need = model_16bit_bytes(model)
        # `dtype = float32` on merged_16bit writes four bytes per parameter, not two.
        if widen_to_float32 and method == "merged_16bit":
            need *= 2
        if need <= 0:
            return save_directory
        # What the torchao staging directory costs on whatever filesystem tempfile resolves to; zero for every other export, which stages nothing.
        staging = 0
        # The lexical suffix the quantized sibling is written under, so its filesystem can be measured separately below.
        sibling_suffix = ""
        sibling_bytes = 0
        # What merge_and_overwrite_lora writes HERE, the only part its free * 0.95 guard measures. Split out from `need` because the reserve belongs on this alone: charging it around the whole estimate relocates an export that fits. Every other writer here is a bare save_pretrained and reserves nothing.
        guard_runs_here = is_peft and (compressed is not None or bool(writer_runs_merge_guard))
        merge_here = need if guard_runs_here else 0
        if torchao is not None:
            # _unsloth_save_torchao merges into a tempfile.mkdtemp staging dir, so only the 8-bit sibling lands here and no merge guard runs against this filesystem.
            staging = need
            merge_here = 0
            # No ignore list: _unsloth_save_torchao quantizes with a bare Float8/Int8WeightOnlyConfig(), and charging it the compressed recipe's exclusions would over-count and relocate an export that fits.
            need = _quantized_sibling_bytes(model, need, _TORCHAO_SIBLING_WEIGHT_BITS)
            sibling_suffix = torchao[1]
            sibling_bytes = need
        elif compressed is not None:
            sibling_bytes = _quantized_sibling_bytes(
                model,
                need,
                _compressed_scheme_weight_bits(compressed[0]),
                # Everything the recipe refuses to quantize is copied at 16 bits: vision tower, linear attention, MTP, MoE gates.
                _compressed_ignore_patterns(model),
            )
            sibling_suffix = compressed[2]
            need += sibling_bytes
        # The reserve raises the ask for the merge alone; the rest is added at face value. max, not a sum: the sibling coexists with the merge, so the peak is the whole estimate and it must also clear the merge's reserved figure.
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
    """The list of GGUF types an export will actually write. Mirrors save_to_gguf's normalisation but cheaply and without validating, since this only feeds a size estimate: an unrecognised name is sized as q8_0 rather than rejected (`_check_gguf_quantization_methods` validates)."""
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
    """Whether an imatrix will really be applied, as `_resolve_imatrix_file` reads it. None and False both disable it, and the preflight has to agree: an imatrix forces the two-pass route, so reading False as "enabled" sizes an intermediate GGUF a direct-convertible export never writes and can refuse an export that fits."""
    return imatrix_file is not None and imatrix_file is not False


def _check_gguf_quantization_methods(quantization_method, imatrix_file):
    """save_to_gguf's gate, run before the 16-bit merge so a bad method fails fast."""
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


def _gguf_reused_checkpoint_dir(model, state_dict = None):
    """Folder to convert instead of saving, else None: not after full finetuning (trained in place) or when a `state_dict` replaces the weights."""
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
        return folder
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
    """Whether a GGUF export writes a full 16-bit checkpoint before converting: a PEFT merge, or the `save_pretrained` fallback of a non-PEFT model that cannot reuse its loaded checkpoint. Sizing that fallback at zero is what lets an export pass the preflight and then fill the disk. A module-level helper rather than a local, because the caller snapshots `locals()` into the kwargs of `unsloth_generic_save`."""
    return not _gguf_reuses_loaded_checkpoint(model, state_dict)


def _fallback_checkpoint_extra_bytes(model, state_dict = None):
    """Bytes the non-PEFT fallback checkpoint costs ON TOP of the 16-bit estimate. `estimate_gguf_export_bytes` budgets two bytes per logical parameter, which is what a LoRA merge writes, but the fallback calls `self.save_pretrained` with no cast, so a model loaded with `dtype = torch.float32` writes four. Measured from the supplied `state_dict`, else the parameters' real storage, so a mixed-dtype model is not priced off its largest tensor, and clamped at zero: this can only ask for more room, never less."""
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
# Always copied: save_pretrained rewrites them, and a slow tokenizer's shutil.copyfile raises SameFileError on a hard link.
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
    """Bytes `_stage_reused_checkpoint` will COPY rather than link: every linked file's size when neither a hard link (another filesystem, FAT/exFAT) nor a symlink (Windows without Developer Mode) can be made from the reused checkpoint into the GGUF folder, else zero. Never raises; unmeasurable is zero."""
    import tempfile
    try:
        if not _gguf_reuses_loaded_checkpoint(model, state_dict):
            return 0
        source = os.path.abspath(_gguf_reused_checkpoint_dir(model, state_dict))
        linked = []
        for root, _dirs, files in os.walk(source):
            for name in files:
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


def _stage_reused_checkpoint(source, gguf_directory):
    """A throwaway copy of the user's checkpoint folder for the converter to read. Weights are
    linked; everything else is copied, subfolders included, because the tokenizer save (e.g.
    additional_chat_templates/) and fix_sentencepiece_gguf rewrite files there and a link would
    carry the write back into the user's checkpoint."""
    import tempfile

    # A relative source would make every symlink below resolve against the staging folder.
    source = os.path.abspath(source)
    os.makedirs(gguf_directory, exist_ok = True)
    staging = tempfile.mkdtemp(prefix = ".unsloth_gguf_source_", dir = gguf_directory)
    staging_real = os.path.realpath(staging)

    def _stage(src_dir, dst_dir):
        for name in os.listdir(src_dir):
            src = os.path.join(src_dir, name)
            dst = os.path.join(dst_dir, name)
            if os.path.isdir(src):
                if (staging_real + os.sep).startswith(os.path.realpath(src) + os.sep):
                    continue  # the GGUF output folder sits inside the checkpoint
                os.mkdir(dst)
                _stage(src, dst)
            elif _gguf_stage_links(name, os.path.getsize(src)):
                # Linux os.link hard-links a symlink itself, and a Hub snapshot's relative one breaks once moved.
                target = os.path.realpath(src)
                for link in (os.link, os.symlink):
                    try:
                        link(target, dst)
                        break
                    except OSError:
                        continue
                else:
                    shutil.copy2(src, dst)
            else:
                shutil.copy2(src, dst)

    try:
        _stage(source, staging)
    except BaseException:
        shutil.rmtree(staging, ignore_errors = True)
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
        changed = True
    return changed


def _sync_staged_rope_config(model, staged_directory):
    """Copy only RoPE overrides (set on model.config alone) into the staged config.json; diff against a same-class read-back, so v5's rope_theta folding into rope_parameters is not an override."""
    path = os.path.join(staged_directory, "config.json")
    try:
        config = model.config
        effective = config.to_dict()
        with open(path, "r", encoding = "utf-8") as file:
            on_disk = json.load(file)
        baseline = type(config).from_dict(dict(on_disk)).to_dict()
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
        shutil.rmtree(staged_directory, ignore_errors = True)


def _gguf_output_directory(save_directory):
    """Where the GGUF files land: a SIBLING of `save_directory`, not a child. One definition for the preflight and for the export itself, so the disk measured cannot drift from the disk written."""
    return f"{save_directory}_gguf"


def _filesystem_id(path):
    """Device id of the filesystem `free_bytes(path)` would measure, or None. Mirrors `free_bytes`: lexical `abspath`, so a symlinked directory keeps its own name, then the nearest existing ancestor, because the GGUF sibling does not exist yet. `os.stat` follows symlinks, so this is the device `shutil.disk_usage` reports for the same path. Windows fills `st_dev` from the volume serial number, and a zero is the platform declining to answer."""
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
    """True only when both paths are identified AND on the same filesystem. Not `not _on_separate_filesystems(...)`: that reads an unidentifiable path as "together", which is right where the answer removes a charge and wrong where it adds one. This is the predicate for the adding case, so it says no to anything it cannot see."""
    left = _filesystem_id(directory)
    right = _filesystem_id(sibling)
    if left is None or right is None:
        return False
    return left == right


def _directory_is_writable(directory):
    """Can a file be created here? The same probe `convert_to_gguf` makes. `tempfile.mkstemp` is exclusive, so it never truncates an existing file and never follows a symlink. Anything that goes wrong reads as "no"."""
    import tempfile
    try:
        handle, probe = tempfile.mkstemp(prefix = ".unsloth_write_test_", dir = directory)
        os.close(handle)
        os.remove(probe)
        return True
    except Exception:
        return False


def _gguf_conversion_directory(model_directory):
    """Where an UNSTAGED intermediate GGUF is written: `convert_to_gguf` resolves a bare `--outfile` against the CWD, or the input folder when the CWD is unwritable. None when the CWD cannot be read, and then nothing is charged."""
    try:
        cwd = os.getcwd()
    except Exception:
        return None
    return cwd if _directory_is_writable(cwd) else model_directory


def _gguf_conversion_is_staged(gguf_directory):
    """Mirrors `_gguf_conversion_staging`: True when the intermediate will be written inside `gguf_directory`, so the CWD is never charged for it. Windows stays False because its MAX_PATH guard can still fall back to the CWD."""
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
    """The folder the converter reads, which is not always `save_directory`: a reused loaded checkpoint is converted from a staged copy inside the GGUF output folder. It matters only in the unwritable-CWD fallback, where the intermediate GGUF lands beside the converter's input."""
    if _gguf_reuses_loaded_checkpoint(model, state_dict):
        return _gguf_output_directory(save_directory)
    return save_directory


def _merge_reclamation_is_possible(save_directory):
    """Will `_free_merge_if_disk_is_tight` have a merge to reclaim? It never touches a file that was in `save_directory` before the export started, so a directory already holding a checkpoint under the names a merge writes yields nothing, and sizing that export as though the merge would go would pass one that really peaks at all three artefacts. A directory that does not exist yet is entirely this export's own, so True; one that cannot be listed is False, as the reclamation itself does with unreadable provenance."""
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
    """Where `_prewarm_base_model_hub_cache` downloads the base model. Resolved from the live environment exactly as the pre-warm does, not from huggingface_hub's frozen constants, so a runtime cache redirect is followed. Falls back to the constant, then to None, which leaves every caller charging the cache where it did before."""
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
    """Initial-conversion dtype `save_to_gguf` uses, bf16 drop included. Must match: `estimate_gguf_export_bytes` omits a requested output equal to it, so a mismatch undercounts a whole checkpoint."""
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
    """Refuse a GGUF export that cannot fit, before it writes a single byte. Returns `(directory, prewarm_ok)`. `directory` differs from the input only when a Kaggle kernel's tiny working directory was swapped for the large /tmp overlay, and then it says so once. `prewarm_ok` is False when the export fits only without pre-warming the Hugging Face cache with the base model. A GGUF export peaks at more than "the model, twice": it caches the full-precision base, writes the 16-bit HF merge, then an intermediate GGUF at the source dtype, then each requested quant, with every earlier artefact still on disk. Gemma4 (26B A4B) Vision, Gemma4 (31B) Vision and Qwen3 32B each trained, ran inference and completed `merged_16bit` before dying partway through a GGUF shard, because the check in front of them had sized the job at two copies. Dropping the pre-warm is tried before refusing, because the merge downloads what it needs either way. `merge_is_disposable` says the merge is this export's own throwaway, so `_free_merge_if_disk_is_tight` may delete it once the intermediate GGUF exists and the peak becomes the larger of two phases rather than their sum; defaults off, which is what every caller got before. Never blocks on a guess: an unmeasurable model or disk returns the directory untouched. UNSLOTH_DISK_PREFLIGHT=0 disables."""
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
        # The pre-warm runs only on the merge path and only while enabled. Kaggle and Colab return before it, so pricing a cache copy there sends an export that fits in /kaggle/working to a /tmp that is not kept as notebook output.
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
        # The estimate prices the checkpoint at 2 bytes per parameter, but the non-PEFT fallback writes the model's own dtype, so an fp32 model needs the difference. Zero for a 16-bit model.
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
        # Lands in the `_gguf` sibling with the conversion, so it is charged to both figures.
        staged_copy = _staged_checkpoint_copy_bytes(model, save_directory, state_dict)
        need += staged_copy
        need_with_cache += staged_copy
        if need_sibling > 0:
            need_sibling += staged_copy
        # The first phase a disposable merge peaks at: merge plus intermediate GGUF, before any quant. quantization_methods = () still prices the intermediate, which must exist to be read.
        try:
            need_merge_phase = estimate_gguf_export_bytes(
                model = model,
                quantization_methods = (),
                first_conversion = first_conversion,
                needs_merge = needs_merge,
            ) + (extra if need > 0 and needs_merge else 0)
        except Exception:
            need_merge_phase = 0
        # Reclamation only helps when a quantize pass follows, and save_to_gguf skips a method equal to the initial conversion, whose file is already on disk.
        has_quantize_pass = bool([m for m in dict.fromkeys(methods) if m != first_conversion])
        # The intermediate conversion on its own, for the filesystem it is written to before the move.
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
        # Sizing is best effort: a failure here must not stop an export that would otherwise have worked.
        return save_directory, True
    if need <= 0:
        return save_directory, True

    # Ask the redirect for the same figure the refusal reads. need_with_cache is the aggregate, but a disposable merge is reclaimed before the quants, so a phased peak that fits in /kaggle/working was relocated. Read before any move, and it can only lower the ask.
    phased_need = 0
    # Single filesystem only: the merge and the conversion are two phases, so the peak is their max, not their sum (a 60GB merge and a 60GB conversion clear 122GB free; the sum asks 123.2GB).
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
    # Asked the aggregate and declined, because this directory already holds weights reclamation may not touch. After the move the merge is reclaimable, so re-ask at the phased peak: 141GB aggregate declines a 130GB /tmp, but the real 123GB peak fits. Gated on this directory being too small for the aggregate, else a lower ask could cancel the move for nothing.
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

    # The quants and intermediate GGUF go to a SIBLING of save_directory, on the parent's filesystem, which is the disk just measured unless save_directory is a mount or symlink. When split, charge each filesystem only what it holds. One predicate, computed once, so the two halves cannot disagree.
    gguf_directory = _gguf_output_directory(save_directory)
    gguf_free = free_bytes(gguf_directory)
    separate_storage = (
        free is not None
        and gguf_free is not None
        and _on_separate_filesystems(save_directory, gguf_directory)
    )
    # Resolved before the split is priced, because where the conversion lands decides which filesystem it is charged to.
    if _gguf_conversion_is_staged(gguf_directory):
        conversion_directory = gguf_directory
    else:
        conversion_directory = _gguf_conversion_directory(
            _gguf_model_input_directory(model, save_directory, state_dict)
        )

    # Cleared when the cache shares a filesystem with room for the export but not a cached base too: dropping the optional half beats failing. The message travels with the flag, since more than one filesystem can set it and each has to name the one it measured.
    sibling_prewarm_ok = True
    prewarm_drop_message = None
    # Resolved once, above the split, since the cache need not be on either filesystem. Zero whenever the pre-warm cannot run, which leaves every branch below inert.
    cache_extra = max(0, need_with_cache - need)
    cache_directory = _hub_cache_directory() if cache_extra > 0 else None
    # The cache copy lands wherever the cache is, which need not be the filesystem holding `save_directory`: `HF_HOME` on a data volume is the ordinary layout on a machine with more than one disk. Charging it here drops the pre-warm on a disk that had room, and the next export re-downloads the base. It only LOWERS the figure and only the pre-warm reads it, so nothing that fit before is refused now. Unresolvable leaves it charged here, where it was charged before.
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
        # need_sibling is this estimate without the checkpoint, so the difference is the checkpoint alone; an unsizable sibling leaves it 0, giving the previous behaviour. Both terms carry DISK_SLACK_BYTES and it cancels, so merge_and_overwrite_lora's free * 0.95 reserve must be re-applied or this passes an export the merge kills seconds later.
        checkpoint_here = max(0, need - need_sibling)
        need_here = checkpoint_here
        # The cache copy is not part of the merge and not what the zoo guard measures, so it rides on top of the checkpoint. It need not land HERE either: with save_directory mounted elsewhere, ~/.cache and the _gguf sibling stay on the parent disk.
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
            # Four conditions, each dropping a charge for a guard that will not run: only a PEFT model reaches merge_and_overwrite_lora's free * 0.95, a bare self.save_pretrained reserves nothing, needs_merge = False writes no merge, and an unsizable sibling leaves a fallback figure. min(need, ...) keeps the split's promise: cancel a redirect, never cause a refusal.
            reserved = min(need, math.ceil(checkpoint_here / _MERGE_FREE_SPACE_RESERVE))
            need_here = max(need_here, reserved)
            # The cache copy is written BEFORE the merge and is still there when the guard runs, so it comes off the free space the guard sees. Riding on top of the reserved figure rather than beside it: 16GB checkpoint + 14GB cache on 30.5GB passes a max of 30GB and then the merge refuses under its own 5%. Added instead, this drops the pre-warm, not the export.
            need_here_with_cache = max(need_here_with_cache, reserved + cache_here)
        # An unstaged intermediate on THIS filesystem coexists with the checkpoint. max, not +: they are two phases, and summing them refuses 122GB free that clears both.
        if (
            need_conversion > 0
            and conversion_directory is not None
            and _shares_filesystem(conversion_directory, save_directory)
        ):
            need_here = max(need_here, checkpoint_here + need_conversion)
            need_here_with_cache = max(
                need_here_with_cache, checkpoint_here + need_conversion + cache_here
            )
        # No longer gated on the sibling being the TIGHTER of the two: now that the checkpoint is charged only its own portion, a sibling roomier than save_directory but under need_sibling must be refused here, since the aggregate comparison is gone.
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
        # _free_merge_if_disk_is_tight deletes this export's merge once the intermediate exists, so the three artefacts never coexist and the peak is the larger of the two phases, not their sum: Nemotron-3-Nano-30B-A3B peaks at 123GB where the 141GB aggregate refuses a 132GB disk. Single filesystem only, since reclamation declines across devices.
        peak = max(need_merge_phase, need_sibling)
        if peak < need:
            # Can only lower the figure, so nothing the head allowed is refused here. The cache copy is not reclaimed, so it rides on top of the peak as it did on the sum.
            need_here = peak
            need_here_with_cache = peak + cache_here

    # An unstaged intermediate is written to the CWD and then moved; on its own filesystem (Kaggle's 20GB working directory after a /tmp redirect) nothing above measured it.
    if (
        need_conversion > 0
        and conversion_directory is not None
        and _on_separate_filesystems(conversion_directory, gguf_directory)
    ):
        conversion_free = free_bytes(conversion_directory)
        # The pre-warm leaves the base model cached for the rest of the export, so on a shared filesystem the cached base and the intermediate coexist, which cache_here and cache_sibling never charge. The pre-warmer's own gate asks for two base copies, and an f32 conversion is two copies on its own: 38.1GB free clears both checks and runs out 7.6GB short.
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
            # Only reached once the conversion alone cleared the raise above, so this cannot turn a refusal into a pass: it drops the optional half of an export that otherwise fits.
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
                # A 30B MoE has thousands; listing them would bury the error.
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
    """Leaf name of a model id or path, for use as a GGUF filename stem. Strips `\\` as well as `/` on every host: `os.path.basename` returns the whole `D:\\...` string on POSIX. A directory or drive left in the stem makes `os.path.join(gguf_directory, stem)` discard gguf_directory under ntpath, so the GGUF lands next to the base model (#7897); an empty stem gives a hidden `.Q4_K_M.gguf` that `glob.glob` cannot see."""
    if name_or_path is None:
        return default
    try:
        text = os.fspath(name_or_path)
    except TypeError:
        text = str(name_or_path)
    if not isinstance(text, str) or not text.strip():
        return default

    # HF cache snapshot (models--org--repo/snapshots/<commit>, e.g. a model trained on a cached GGUF): name it after the repo.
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
    """`peft.PeftModel.from_pretrained` forwards to the base's bound export method, which would silently write the un-merged base (unsloth#11698)."""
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
    if isinstance(getattr(model, "base_model", None), BaseTuner) and not any(
        isinstance(m, BaseTunerLayer) for m in model.modules()
    ):
        raise RuntimeError(
            "Unsloth: This PeftModel has no adapter layers left, because `merge_and_unload()` "
            "or `unload()` removed them, so a merge would write the base model. Save the model "
            "that call returned: `model = model.merge_and_unload()`."
        )


def _fsdp2_export_on_rank0(
    method,
    adapter_only = None,
    gather_options = None,
):
    """Exports that rebuild or quantize the whole model in this process (GGUF, torchao, OpenVINO)
    on a model FSDP2 shards: every rank makes the call, the shards are gathered to rank 0's CPU,
    rank 0 alone runs the ordinary single-process export, the other ranks wait for it, and every
    rank returns rank 0's result (fsdp2_export_on_writer). Refused on every rank when the gathered
    weights do not fit rank 0's host RAM. `adapter_only(self, arguments)` says the export only
    reads the LoRA weights (a GGUF LoRA), so only those are gathered. `gather_options(self,
    arguments)`, when it returns a dict, sets the gather's placement instead. Passed through without
    FSDP2, and inside a gather already in progress (push_to_hub_gguf -> save_pretrained_gguf)."""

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
                # The 16-bit merge every one of these exports starts from (save_pretrained_merged's).
                options = merged_save_gather_options(self, "merged_16bit")
                options["skip"] = weights_read_from_the_checkpoint(self)
            else:
                # A full model is written as it is, packed 4-bit bytes included (save_pretrained's).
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
    """A QAT model saved with its own config and no LoRA is quantized in place, on the device its
    weights sit on; every other torchao export quantizes a reload of a 16-bit save."""
    if isinstance(model, PeftModel) or arguments.get("torchao_config") is not None:
        return None
    if getattr(model, "_torchao_config", None) is None:
        return None
    from .models.fsdp2_save import gather_on_accelerator_if_it_fits

    return gather_on_accelerator_if_it_fits(model)


def _shard_bytes(max_shard_size):
    """`max_shard_size` ("5GB", "500MB" or bytes) as bytes for the GGUF dense writer."""
    from transformers.utils.hub import convert_file_size_to_int
    return convert_file_size_to_int(max_shard_size)


# The dense writer reads the model's own (packed or merged) weights; a supplied state dict would be ignored.
_GGUF_PACKED_STATE_DICT_REFUSAL = (
    "Unsloth: this model still holds GGUF-packed weights, which are saved from the model itself, so a supplied "
    "`state_dict` cannot be used. Load its weights into the model, or call without `state_dict`."
)


@_model_parallel_refuses_save("save_pretrained_gguf")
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
    """
    Same as .save_pretrained(...) except 4bit weights are auto
    converted to float16 then converted to GGUF / llama.cpp format.

    imatrix_file: importance matrix for llama-quantize. None = off; a path = use that file
    (a *.gguf_file is renamed to *.gguf); True = download the upstream unsloth/<base>-GGUF
    imatrix. Required for the IQ low-bit quants (iq2_xxs, iq4_xs, ...).

    merge_is_disposable: the 16-bit merge written into `save_directory` exists only to feed
    the converter, so it may be reclaimed if the quants would otherwise not fit. Pass False
    to keep the weights when `save_directory` is part of the caller's own deliverable (the
    SentenceTransformer export writes its module directory there).

    Choose for `quantization_method` to be:
    "not_quantized"  : "Recommended. Fast conversion. Slow inference, big files.",
    "fast_quantized" : "Recommended. Fast conversion. OK inference, OK file size.",
    "quantized"      : "Recommended. Slow conversion. Fast inference, small files.",
    "f32"     : "Not recommended. Retains 100% accuracy, but super slow and memory hungry.",
    "f16"     : "Fastest conversion + retains 100% accuracy. Slow and memory hungry.",
    "q8_0"    : "Fast conversion. High resource use, but generally acceptable.",
    "q4_k_m"  : "Recommended. Uses Q6_K for half of the attention.wv and feed_forward.w2 tensors, else Q4_K",
    "q5_k_m"  : "Recommended. Uses Q6_K for half of the attention.wv and feed_forward.w2 tensors, else Q5_K",
    "q2_k"    : "Uses Q4_K for the attention.vw and feed_forward.w2 tensors, Q2_K for the other tensors.",
    "q2_k_l"  : "Unsloth preset from unsloth_zoo: Q2_K with higher precision token embeddings, output and feed_forward.w2 tensors.",
    "q3_k_l"  : "Uses Q5_K for the attention.wv, attention.wo, and feed_forward.w2 tensors, else Q3_K",
    "q3_k_m"  : "Uses Q4_K for the attention.wv, attention.wo, and feed_forward.w2 tensors, else Q3_K",
    "q3_k_s"  : "Uses Q3_K for all tensors",
    "q4_0"    : "Original quant method, 4-bit.",
    "q4_1"    : "Higher accuracy than q4_0 but not as high as q5_0. However has quicker inference than q5 models.",
    "q4_k_s"  : "Uses Q4_K for all tensors",
    "q4_k"    : "alias for q4_k_m",
    "q5_k"    : "alias for q5_k_m",
    "q5_0"    : "Higher accuracy, higher resource usage and slower inference.",
    "q5_1"    : "Even higher accuracy, resource usage and slower inference.",
    "q5_k_s"  : "Uses Q5_K for all tensors",
    "q6_k"    : "Uses Q6_K for all tensors",
    "iq2_xxs" : "2.06 bpw quantization",
    "iq2_xs"  : "2.31 bpw quantization",
    "iq3_xxs" : "3.06 bpw quantization",
    "q3_k_xs" : "3-bit extra small quantization",
    """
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

    # save_method="lora" exports the adapter itself as a GGUF LoRA, not a merged model.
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

    # base_model_name keeps the full id for create_ollama_modelfile's mapper lookup; only the filename stem is trimmed.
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

    # The merged export writes a full model's config (and any 16-bit merge) into save_directory; before a byte is
    # written, an adapter saved there earlier moves to a subfolder so a reload does not apply it a second time.
    # FSDP1 brings every rank here; only the main one writes, so only it moves the files.
    if is_main_process or not _is_fsdp1(self):
        _move_aside_lora_adapter(save_directory)

    is_vlm = _is_vlm(self)

    is_processor = is_vlm and isinstance(tokenizer, ProcessorMixin)

    is_gpt_oss = _is_gpt_oss(self)
    if is_gpt_oss and _has_expert_lora(self):
        # MXFP4 route keeps downloaded packed experts, silently dropping expert LoRA.
        logger.warning_once(
            "Unsloth: GPT-OSS with LoRA on the MoE experts is exported from a 16-bit merge, "
            "since the MXFP4 GGUF route would drop the expert adapter."
        )
        is_gpt_oss = False

    # merge_is_disposable=False: the caller keeps the 16-bit merge (SentenceTransformer export), which this skips.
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

    # Will this fit? Ask before the merge. Runs here because `arguments` below snapshots locals(), so a redirected save_directory must be in place first. gpt-oss takes the mxfp4 route, not the merge/convert/quantize one this sizes.
    _gguf_prewarm_ok = True
    if not is_gpt_oss:
        _check_gguf_quantization_methods(quantization_method, imatrix_file)
        save_directory, _gguf_prewarm_ok = _preflight_gguf_disk(
            model = self,
            save_directory = save_directory,
            quantization_method = quantization_method,
            first_conversion = first_conversion,
            # Resolved rather than left at the default, which says "f16" while the export asks the config.
            model_dtype = _gguf_source_dtype(self),
            has_imatrix = _imatrix_is_enabled(imatrix_file),
            needs_merge = _gguf_writes_16bit_checkpoint(self, state_dict),
            # The same flag save_to_gguf reclaims on. Where a non-PEFT model reuses its own checkpoint the flag is cleared below on the same condition, so the two cannot disagree.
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
    del arguments["imatrix_file"]  # only used by the gguf quantize step, not the 16bit merge
    del arguments["_gguf_prewarm_ok"]  # a local decision, not a save_pretrained kwarg
    del arguments["merge_is_disposable"]  # decides reclamation, not how the merge is written
    del arguments["remote_code_approved"]  # gates the converter, not a save_pretrained kwarg

    # Preserve the requested output before reusing a non-PEFT checkpoint as input. Same definition the preflight sized, so it measured the disk these files land on.
    gguf_directory = _gguf_output_directory(save_directory)

    # save_pretrained writes the processor's own chat_template.jinja, so dedupe and restore both.
    from .tokenizer_utils import _tokenizer_objects

    old_chat_templates = [
        (obj, getattr(obj, "chat_template", None)) for obj in _tokenizer_objects(tokenizer)
    ]

    # The BOS-stripped template is borrowed only until the save writes it; every exit restores the caller's.
    try:
        fix_bos_token, _ = fix_tokenizer_bos_token(tokenizer)

        # Resolve the imatrix (download, validate, rename *.gguf_file) up front, so a bad path or an unavailable upstream fails before the expensive merge and never reaches the IQ-quant gate.
        imatrix_path = _resolve_imatrix_file(self, imatrix_file, token, save_directory)

        # Settle ownership before a byte is written: reclamation may only take files this export made, and afterwards the directory cannot say, since a reused output directory can already hold a finished sharded save transformers neither removes nor distinguishes from ours.
        try:
            preexisting_weights = frozenset(os.listdir(save_directory))
        except FileNotFoundError:
            # Nothing there yet, so everything that appears is this export's own.
            preexisting_weights = frozenset()
        except OSError:
            # Provenance unreadable. Proving nothing, the reclamation takes nothing.
            preexisting_weights = None

        is_peft_model = isinstance(self, PeftModelForCausalLM) or isinstance(self, PeftModel)
        staged_directory = None

        # The flag holds for both branches that write the weights; the middle branch reuses the user's own checkpoint and clears it, whatever the caller asked for.
        if is_peft_model:
            print(
                f"Unsloth: Merging model weights to {'mxfp4' if is_gpt_oss else '16-bit'} format..."
            )
            try:
                with _hub_cache_prewarm_disabled(not _gguf_prewarm_ok):
                    unsloth_generic_save(**arguments)

            except Exception as e:
                raise RuntimeError(
                    f"Failed to save/merge model: {_describe_exception(e)}"
                    f"{_offloaded_parameter_hint(self)}"
                ) from e
        else:
            # Non-PEFT model: convert the loaded checkpoint in place when it still holds the weights to export.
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
                # Packed GGUF linears are uint8 blocks to save_pretrained: the converter reads the dequantized
                # (and any merged) weights instead.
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
                    staged_directory = _stage_reused_checkpoint(original_path, gguf_directory)
                    save_directory = staged_directory
                    _sync_staged_rope_config(self, staged_directory)
                    # Persist tokenizer fixes (BOS stripping) so the GGUF converter reads the corrected chat template.
                    if tokenizer is not None:
                        tokenizer.save_pretrained(save_directory)
                except BaseException:
                    _drop_staged_checkpoint(staged_directory)
                    raise
                # The user's own checkpoint, not an intermediate: without this a save_pretrained_gguf on a tight disk would delete the model it was handed.
                merge_is_disposable = False
            elif (
                (quantized_format is not None or torchao_weights)
                and state_dict is None
                and write_base_checkpoint_16bit(self, tokenizer, save_directory, token = token)
            ):
                print(
                    "Unsloth: Model is not a PEFT model. Wrote its quantized checkpoint as 16-bit."
                )
            else:
                print("Unsloth: Model is not a PEFT model. Saving directly without LoRA merge...")
                os.makedirs(save_directory, exist_ok = True)
                # `gguf_directory` can point anywhere, and freeing bytes on one filesystem does nothing for a quantize pass writing to another: without this the merge could be deleted for a destination it cannot help, data gone and the export still out of space.
                try:
                    if quantized_format is not None or bnb_weights or torchao_weights:
                        state_dict = dense_state_dict(self, state_dict)
                    _dense = (
                        saved_as_dense(self, state_dict, save_directory)
                        if quantized_format is not None or bnb_weights or torchao_weights
                        else nullcontext()
                    )
                    with _internal_mtp_save(), _gguf_dense_load_saveable(self), _dense:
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
        # Not gated on fix_bos_token (the dedupe can raise midway); unchanged owners are skipped (read-only properties).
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

    note = _packed_gguf_requant_note(self, quantization_methods)
    if note:
        print(note)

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
    """Moves a PEFT adapter out of a directory about to hold a merged model; returns the new folder or None.

    Transformers and PEFT load `adapter_config.json` from a model folder and apply that adapter on top of the
    weights they find, which are already merged here, so the LoRA would count twice. The files are moved, never
    deleted: the adapter may be the user's only copy, and the subfolder still loads as an adapter."""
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
        "mtp_head.safetensors",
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
    # No weights are written here, so an earlier export's checkpoint would disagree with the new GGUF: remove it.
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
    """(whether a BOS was removed, the template the converter would write or None). The tokenizer stays as it was."""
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


def _remove_if_exists(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


# Quantizations coarse enough to lose a LoRA whatever the type of the base.
_COARSE_GGUF_QUANT = re.compile(r"^(ud-)?(i?q[1-5]|tq|mxfp4|nvfp4|quantized$)")


def _packed_gguf_requant_note(
    model,
    quantization_methods,
    same_types = False,
):
    """A warning for a merged export of a packed-GGUF LoRA that rounds to nearest: the base already sits on the grid of
    its types, so an update under half a step goes back to the base weight. Q6_K and Q8_0 lose it only when the base
    has that very type (Q6_K kept 1% of a small LoRA, Q8_0 60%). `same_types`: written in the types of the base."""
    if not getattr(model, "peft_config", None):
        return None
    from unsloth.models.gguf_packed import is_gguf_packed_model

    if not is_gguf_packed_model(model):
        return None
    of_the_base = {"q8_0": 8, "fast_quantized": 8, "q6_k": 14}
    adapted = [getattr(m, "base_layer", None) for m in model.modules()]
    base_types = {getattr(m, "ggml_type", None) for m in adapted}

    def loses(method):
        if same_types:
            return method not in ("f16", "bf16", "f32")
        return bool(_COARSE_GGUF_QUANT.match(method)) or of_the_base.get(method, -1) in base_types

    lossy = [m for m in quantization_methods if loses(m)]
    if not lossy:
        return None
    keeps = '"bf16"' if same_types or loses("q8_0") else '"q8_0" or "bf16"'
    return (
        f"Unsloth: this model was trained on packed GGUF weights. Quantizing its merge to {', '.join(lossy)} can "
        "round the LoRA away, so test the file before using it. To keep the LoRA, export the adapter with "
        'save_pretrained_gguf(..., save_method = "lora") and run llama.cpp with your original GGUF and '
        f"--lora <that file>, or use quantization_method = {keeps}."
    )


# Errno 28 / ENOSPC and the wordings the various layers use for it.
_DISK_FULL_PATTERNS = (
    "no space left on device",
    "not enough free space",
    "disk quota exceeded",
    "errno 28",
    "insufficient disk",
    "write failed: no space",
)

# Kaggle allows 20GB. Below this headroom a failed conversion is plausibly about space; above it, blaming disk sends the user nowhere useful.
_DISK_HEADROOM_BYTES = 2 * 1024**3

# A SIGKILLed child is 128 + 9 to a shell, so llama-quantize under shell = True surfaces as "returned non-zero exit status 137" with no signal named.
_OOM_KILL_PATTERNS = (
    "sigkill",
    "exit status 137",
    "exit code 137",
    "exited with code 137",
    "exited with code -9",
)


def _iter_exception_chain(exc, max_links = 10):
    """The exception plus its explicit causes and implicit contexts: every layer here re-raises as a plain RuntimeError, so `returncode` and the original wording only survive on the chained cause."""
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
    """Was the converter killed by the kernel rather than failing on its own? llama.cpp's converter loads tensors in host RAM and a large model exceeds a free Colab or Kaggle VM, so the OOM-killer takes the process and subprocess reports only "died with <Signals.SIGKILL: 9>", which says nothing about memory. Gemma3N_(4B)-Audio hits this on both the plain and the high-RAM T4 after training, inference and a clean merge. SIGKILL alone is the signal: a converter that fails on its own raises and exits non-zero, so a kill is the OOM-killer or a human, and both are worth naming. llama-quantize runs under a shell, which reports the kill as exit status 137, and every layer re-raises as a plain RuntimeError, so the whole chain is checked."""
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
    """Is this GGUF failure plausibly about running out of disk? Two independent signals, either alone sufficient, since each can be absent for a good reason: the message may name ENOSPC after cleanup, and the disk may be genuinely full while a subprocess surfaced something vaguer. Never raises. `needed_bytes` is what the failed write was going to take, and room is a relation between the two rather than a constant: a 400MB quant with 1.5GB free has all the room it needs, and the fixed floor remains for callers that cannot say. `partial_output` is the file the failed write was filling: llama-quantize opens the ofstream up front and writes each tensor as it finishes, so a pass that dies partway leaves those bytes on disk, out of the free space measured here, while `needed_bytes` still describes the whole output. Crediting them back asks "was there room for this output", not "for a second copy of it": without it a 10GB export that starts with 12GB free and dies on an unsupported tensor after 5GB reads as a full disk and loses the rebuild advice."""
    text = f"{type(exc).__name__}: {exc}".lower()
    if any(p in text for p in _DISK_FULL_PATTERNS):
        return True
    if getattr(exc, "errno", None) == 28:
        return True
    # The output directory holds the file, so it decides and the working directory is only a fallback: calling a roomy output disk full because an unrelated filesystem is short hides the advice that would have fixed the quantizer failure.
    threshold = needed_bytes if needed_bytes and needed_bytes > 0 else _DISK_HEADROOM_BYTES
    written, written_device = 0, None
    if partial_output:
        try:
            _stat = os.stat(partial_output)
            written, written_device = _stat.st_size, _stat.st_dev
        except OSError:
            written = 0
    for path in (save_directory, os.getcwd()):
        if not path:
            continue
        try:
            free = shutil.disk_usage(path).free
        except OSError:
            # Never let the diagnostic be the thing that raises.
            continue
        if written:
            # Only on the filesystem that actually holds the partial file: bytes on one device are not room on another.
            try:
                if os.stat(path).st_dev == written_device:
                    free += written
            except OSError:
                pass
        return free < threshold
    return False


# The full-precision output types; everything else llama-quantize writes is quantized and carries its nominal width as the leading digit of the name.
_GGUF_BITS_PER_WEIGHT = {"f32": 32.0, "f16": 16.0, "bf16": 16.0}

# k- and i-quants store block scales and mins beside the weights, so a type is wider than its name; llama.cpp's 7B sizes keep that under a bit per weight (Q4_K_M near 4.5, Q6_K near 6.6), so 1.5 bounds every type.
_QUANT_OVERHEAD_BITS = 1.5

_QUANT_NOMINAL_BITS = re.compile(r"^i?q(\d+)")


def _gguf_type_bits(dtype):
    """Nominal bits a weight of a GGUF type, or None if the name is unknown."""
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
    """One output's size as a multiple of the base GGUF's, rounded either way. Both directions cost something: charging every quantized pass a whole copy of the base deletes a merge an export with room to spare would have kept (a Q4_K_M off a 60GB base needs about 21GB), while charging `f32` one copy under-counts by half, since f32 off an f16 base writes four bytes a weight against two. So price each pass by its own width, and measure the base the same way rather than assuming it: q8_0 is a direct-convert outtype, so `first_conversion` is not always 16-bit. `upper_bound` picks which way that price is rounded, because the two callers are hurt by opposite errors: reclamation must not under-count, or too small an estimate keeps a merge the quants then have no room for, so it adds each k-quant's block overhead and charges an unrecognised type a whole copy of the base, while diagnosis must not over-count, or it reports a full disk for a failure that was nothing of the sort and swallows the llama.cpp rebuild advice, so it takes each type's nominal width and returns None for a type it cannot measure."""
    base = _gguf_type_bits(first_conversion) or 16.0
    target = _gguf_type_bits(quant_method)
    if target is None:
        # Unrecognised: charge a whole copy of the base, as every method used to, or for a diagnosis admit the size is unknown.
        return 1.0 if upper_bound else None
    if upper_bound and str(quant_method).lower() not in _GGUF_BITS_PER_WEIGHT:
        target += _QUANT_OVERHEAD_BITS
    return target / base


# The names a disposable merge is written under, and only those: both writers emit safetensors. Neither stem nor extension is decoration, since transformers clears stale shards only when both match, so another stem or an older .bin is a file save_pretrained never writes or removes, and this helper deletes permanently.
_MERGE_WEIGHT_NAME = re.compile(r"^(model|consolidated)(-\d{5}-of-\d{5})?\.safetensors$")
# The index save_pretrained writes for a sharded save. Safetensors only, like the matcher: a pytorch_model.bin.index.json belongs to an earlier save transformers leaves in place, and reading it would hand its shards to the deletion.
_WEIGHT_INDEX_NAMES = ("model.safetensors.index.json",)
# One shard of a sharded save, under any stem. Applied only to names an index already listed: alone it is far too wide, and dropping it from the matcher is what stopped a user's backup-00001-of-00002 being read as the merge.
_INDEX_SHARD_NAME = re.compile(r"^(?P<stem>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})\.safetensors$")


def _merge_weight_files(model_directory, names):
    """The weight files a 16-bit merge writes, out of everything in a directory. Deleting by extension alone is what this exists to avoid: the merge lands in a directory the caller named, routinely a training `output_dir` already holding `training_args.bin`, `optimizer.pt` or `rng_state.pth`, which this export did not create and cannot recreate. So match the names `save_pretrained` actually produces: the index names its shards outright when it wrote one, and the naming convention answers when it did not."""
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
            # The index goes with the shards it named, and `names` is already filtered to this export's files. Leaving it behind points at deleted files, and the next export's snapshot calls it preexisting, losing the only way a shard set under a missed stem is found again.
            spent_indexes.add(index_name)
    return sorted(
        n for n in names if n in indexed or n in spent_indexes or _MERGE_WEIGHT_NAME.match(n)
    )


def _is_one_whole_shard_set(listed, names):
    """Does this index describe one complete shard set that is all still here? The index is the one way a name the convention misses still gets reclaimed, which makes it the one way a file the convention PROTECTS gets deleted. An index left behind by an earlier save is the case that matters: transformers writes one only when a save shards, and its stale sweep never removes an index, so an unsharded merge lands beside a previous save's index and inherits whatever that one names. A live index is self-consistent in a way a stale one has no reason to be: it lists `-00001-of-000NN` through `-000NN-of-000NN` under a single stem and every shard is on disk. Requiring that rejects the mixed or partial listing a stale index makes, while still reclaiming a sharded merge written under a stem `_MERGE_WEIGHT_NAME` does not know."""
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
    # "of-000NN" states the count, so a listing missing or adding shards is not the set it claims.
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
    """Reclaim the intermediate 16-bit merge when the quants will not fit. Returns the bytes freed, 0 if nothing was touched. Never raises: it runs to make an export succeed and must not be the thing that fails it. `merge_is_disposable` is the whole safety story and defaults to off: it is true only when this export wrote `model_directory` itself as a throwaway on the way to the GGUF, while a non-PEFT `save_pretrained_gguf` instead points the converter at the checkpoint the model was loaded from, where deleting weights would destroy the user's input model. Only the weight files go: config.json and the tokenizer are small and later steps may still want them."""
    if not merge_is_disposable:
        return 0
    # merge_is_disposable says the export wrote this directory; this says which files it wrote. A caller that cannot say gets no reclamation rather than a guess, since the guess is permanent.
    if preexisting_weights is None:
        return 0
    if not model_directory or not os.path.isdir(model_directory):
        return 0
    quant_methods = list(quant_methods)
    if not quant_methods:
        return 0
    try:
        # llama-quantize copies the projector, so exclude it from the output and memory estimates.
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
    # gguf_directory can point anywhere, and freeing bytes on one filesystem does nothing for a pass writing to another: the merge would be deleted for a destination it cannot help.
    try:
        if os.stat(model_directory).st_dev != os.stat(target_directory).st_dev:
            return 0
    except OSError:
        return 0

    # Every output stays on disk, so the passes add up. Overestimating costs an unnecessary deletion; underestimating costs the export.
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
    # Anything already here is the caller's, whatever it is named: that is what stops a reused directory losing a finished sharded save or a consolidated.safetensors. It also drops a stale index from the reading below, so its shards are never inherited.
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
    """Whether merged_16bit goes through `save_inkling2_merged_16bit`; packed GGUF has no checkpoint to reread."""
    if not is_inkling2_config(getattr(model, "config", None)):
        return False
    from unsloth.models.gguf_packed import is_gguf_packed_model

    return not is_gguf_packed_model(model)


def _defer_to_main_process(is_main_process, model = None):
    """A non-main rank skips the export, except the FSDP2 writer (any rank of its mesh), which
    reaches it inside the gather that chose it, and an FSDP1 `model`, whose state dict every rank
    must join. A function, not an inline import, so callers that snapshot locals() forward no
    extra name."""
    if is_main_process or (model is not None and _is_fsdp1(model)):
        return False
    from .models.fsdp2_save import fsdp2_gather_active

    return not fsdp2_gather_active()


def _ddp_push_on_rank0(method):
    """Plain DDP merged / GGUF Hub upload: rank 0 alone merges, converts and uploads, the others
    return None without waiting (as `_tp_collective_save` does for push_to_hub)."""

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            # merged_4bit merges into the live model: every replica runs it, as before.
            if (
                _plain_data_parallel_push(self, method, fn, args, kwargs)
                and _is_in_place_merge(fn, (self, *args), kwargs) is None
            ):
                from .models.tp_replica import tp_world_push
                return tp_world_push(method, lambda: fn(self, *args, **kwargs))
            return fn(self, *args, **kwargs)

        return wrapper

    return decorate


@_model_parallel_refuses_save("push_to_hub_gguf")
@_ddp_push_on_rank0("push_to_hub")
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
    """Same as .push_to_hub(...) except 4bit weights are auto converted to float16 then converted to GGUF / llama.cpp format.

    imatrix_file: importance matrix for llama-quantize (None = off; a path; or True to download the upstream unsloth/<base>-GGUF imatrix). Required for the IQ low-bit quants.

    `quantization_method` may be an alias -- "not_quantized" (fast conversion, big files), "fast_quantized" (fast conversion, OK size), "quantized" (slow conversion, small files) -- or a llama.cpp ftype: f32, f16, q8_0, q4_0, q4_1, q5_0, q5_1, or a k-quant q2_k / q3_k_s / q3_k_m / q3_k_l / q4_k_s / q4_k_m / q5_k_s / q5_k_m / q6_k. The _m and _l k-quants keep the attention and feed_forward.w2 tensors a level or two above the nominal width; q2_k_l is the Unsloth preset from unsloth_zoo: q2_k with the token embeddings, output and ffn_down tensors kept at higher precision.
    """
    raise_if_merging_mistral_format_view(self, "gguf")  # the converter would read Mistral names
    raise_if_merging_inkling2(self, "gguf")
    raise_if_merging_nemochonk(self, "lora" if str(save_method).lower() == "lora" else "gguf")
    _assert_export_target_is_not_base_with_lora_layers(self)
    if tokenizer is None:
        raise ValueError("Unsloth: Saving to GGUF must have a tokenizer.")
    if _defer_to_main_process(is_main_process):
        return None

    # save_method="lora" exports the adapter itself as a GGUF LoRA, not a merged model.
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

    model_name = repo_id.split("/")[-1] if "/" in repo_id else repo_id

    if use_temp_dir or use_temp_dir is None:
        import tempfile

        temp_dir = tempfile.mkdtemp(prefix = "unsloth_gguf_", dir = _temporary_merge_parent())
        save_directory = temp_dir
        cleanup_temp = True
    else:
        save_directory = model_name
        cleanup_temp = False

    print(f"Unsloth: Converting model to GGUF format...")

    try:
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
            for d in [save_directory, f"{save_directory}_gguf"]:
                try:
                    shutil.rmtree(d)
                except:
                    pass
        if not isinstance(e, Exception):
            raise
        raise RuntimeError(f"Failed to convert model to GGUF: {_describe_exception(e)}") from e

    print("Unsloth: Uploading GGUF to Huggingface Hub...")

    try:
        from huggingface_hub import CommitOperationAdd, HfApi
        from huggingface_hub.errors import HfHubHTTPError

        api = HfApi(token = token)

        if "/" not in repo_id:
            username = api.whoami()["name"]
            full_repo_id = f"{username}/{repo_id}"
        else:
            full_repo_id = repo_id

        api.create_repo(
            repo_id = full_repo_id,
            repo_type = "model",
            private = private,
            exist_ok = True,
        )
        _refuse_private_push_to_public_repo(full_repo_id, private, api = api)
        if revision is not None and not revision.startswith("refs/pr/"):
            try:
                api.create_branch(
                    repo_id = full_repo_id, repo_type = "model", branch = revision, exist_ok = True
                )
            except HfHubHTTPError as error:
                if not create_pr or error.response.status_code != 403:
                    raise

        operations = []
        for file_location in all_file_locations:
            original_name = os.path.basename(file_location)
            if cleanup_temp and "unsloth_gguf_" in original_name:
                quant_suffix = (
                    original_name.split(".", 1)[1] if "." in original_name else original_name
                )
                prefix = "mmproj-" if original_name.startswith("mmproj-") else ""
                proper_name = f"{prefix}{model_name}.{quant_suffix}"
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

        if _keep_hub_model_card(api, full_repo_id, revision):
            readme_content = _hub_model_card_with(api, full_repo_id, revision, tags, datasets)
        # Uploaded from memory: for a non-PEFT model the save directory is the user's own checkpoint, whose README this must not overwrite.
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
        raise RuntimeError(f"Failed to upload to Hugging Face Hub: {_describe_exception(e)}") from e

    finally:
        if cleanup_temp:
            print("Unsloth: Cleaning up temporary files...")
            for d in [save_directory, f"{save_directory}_gguf"]:
                if os.path.exists(d):
                    try:
                        shutil.rmtree(d)
                    except:
                        pass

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


# Runs convert_lora_to_gguf.py as a script, with the `ndim` its LoRA tensors lack (the Muse Glimmer mapping reads it).
_LORA_CONVERTER_RUNNER = """
import os, sys
path = sys.argv[1]
sys.argv, sys.path[0], __file__ = sys.argv[1:], os.path.dirname(path), path
with open(path, encoding = "utf-8") as f:
    source = f.read()
method = "    def dim(self) -> int:\\n"
if "def ndim(self)" not in source:
    ndim = "    @property\\n    def ndim(self) -> int:\\n        return len(self.shape)\\n\\n"
    source = source.replace(method, ndim + method, 1)
exec(compile(source, path, "exec"))
"""

# Valid output float types for llama.cpp's convert_lora_to_gguf.py.
_LORA_GGUF_OUTTYPES = ("f32", "f16", "bf16", "q8_0", "auto")


def _lora_gguf_outtype(quantization_method):
    """--outtype for a save_method="lora" GGUF export; case-insensitive like the merged GGUF path."""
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


# get_token() reads only the first two; the rest are third-party. HF_OIDC_* mint one, ahead of HF_TOKEN, on hub >= 1.19.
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
    """Trim a token, keeping huggingface_hub's forced-anonymous ``False`` out of ``None``. Blank is not a credential: it reaches the Hub as a literal ``Bearer `` header, which 1.x rejects outright, and it means "I passed nothing", which is ``None``."""
    if token is False or token is True:
        return token
    if isinstance(token, str):
        return token.strip() or None
    return token


def _apply_token_to_child_env(env, token, *, explicit):
    """Hand a spawned converter exactly one credential, or none. The child inherits our env, so withholding a token is not denying one and the deny branch has to scrub, token file included. Only an EXPLICIT token may clear the operator's HF_HUB_DISABLE_IMPLICIT_TOKEN, since a token we resolved ourselves is the very implicit one that flag suppresses."""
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
    # Scrub first, or granting HF_TOKEN leaves ours in an alias and the child holds two.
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

        # The live cache, not huggingface_hub's frozen constant: a runtime redirect would else miss (#6890).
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
    """Temporary dir with only the config.json of the local checkpoint `folder`, its quantization_config dropped: the
    LoRA applies to the 16-bit weights that checkpoint was quantized from."""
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
    """A temporary dir holding the loaded model's config.json without quantization (for GGUF bases), or None."""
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
    """(base, temp_dir) for --base, in a temporary copy when llama.cpp's converters need another config: the published
    class for a text-only one, a placeholder MTP layer count on Qwen (they assert one; an adapter has none), and no
    indexer on Hy4."""
    import json
    import tempfile

    with open(os.path.join(base, "config.json"), encoding = "utf-8") as f:
        original = json.load(f)
    config = _converter_text_only_config(original) or original
    if config.get("model_type") == "hy_v4":
        # The converter demands the DSA indexer weights these keys announce. AutoConfig refills them, so it must not
        # know the model_type: the converter then reads config.json itself.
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
    """Base model id for a PEFT model: prefer the active adapter's recorded `base_model_name_or_path`, the authoritative source, else the model config."""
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


# Upstream Unsloth GGUF repos ship a calibration imatrix under one of these names; the GGUF one is suffixed .gguf_file so the Hub does not list it as a model, and renamed locally.
_IMATRIX_UPSTREAM_NAMES = ("imatrix_unsloth.dat", "imatrix_unsloth.gguf_file")


def _gguf_repo_candidates(model):
    """Ordered, de-duplicated unsloth/<base>-GGUF repo ids to search for an upstream imatrix."""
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
        # The upstream imatrix lives in unsloth/<base>-GGUF, so map any org onto unsloth; an already-formed -GGUF id is kept as-is.
        repo = name if name.endswith("-GGUF") else f"unsloth/{name.split('/')[-1]}-GGUF"
        if repo not in candidates:
            candidates.append(repo)
    return candidates


def _materialize_imatrix(path, dest_dir):
    """Copy an imatrix into dest_dir (never mutate the HF cache) and rename *.gguf_file -> *.gguf."""
    os.makedirs(dest_dir, exist_ok = True)
    base = os.path.basename(path)
    if base.endswith(".gguf_file"):
        base = base[: -len(".gguf_file")] + ".gguf"
    local = os.path.join(dest_dir, base)
    shutil.copyfile(path, local)
    return local


def _resolve_imatrix_file(model, imatrix_file, token, dest_dir):
    """Turn the public imatrix_file value into a local imatrix path (or None). None/False gives None; a path gives that file (a *.gguf_file is renamed to *.gguf); True finds and downloads the upstream unsloth/<base>-GGUF imatrix, raising a clear error if none exists."""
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

    # imatrix_file=True auto-resolves from the upstream Unsloth GGUF repo. HfApi is the module-level import; hf_hub_download is imported here since nothing else needs it.
    from huggingface_hub import hf_hub_download

    # As-is: pre-resolving made an ambient token look explicit, and only the header builder honours HF_HUB_DISABLE_IMPLICIT_TOKEN.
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
    # The last exception line, else the reasons the converter logs before sys.exit(1) ("ERROR:lora-to-gguf:...").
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
    """Models whose llama.cpp converter splits kv_b_proj into 3-D tensors its LoRA path cannot take; MiniCPM3 keeps it whole."""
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
               ".self_attn.forget_gate.f_b_proj.": ".self_attn.f_b_proj."}  # fmt: skip
    if not any(".kv_b_proj." in k or ".forget_gate." in k for k in weights):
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
    """The adapter folder the converter reads. llama.cpp adds `alpha / r * B @ A` to the original base, with one alpha
    per file and r read off each tensor, ignoring use_rslora and alpha_pattern. PiSSA, OLoRA, ... train on a rewritten
    base, so they are saved relative to the original one first; then each lora_B absorbs its PEFT scale over
    llama.cpp's (unless `fold_scale` is False: Inkling 2's adapter folds it from the live model). Written to
    `scratch_dir`, so `lora_dir` stays as PEFT reads it."""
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
    # Saved factors run at the live scale (set_scale / scale_layer move it); converted ones carry it already.
    # LoRA-GA saves in the converted form on its own (_unsloth_residual_save).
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

    # Conv1D stores (in, out), so the converter transposes the (A, B) pair: store (B.T, A.T) to get (A, B) back.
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
        # Live rank: an expert stack's rank_pattern key names its parameter, not this prefix. Converted factors are
        # saved at rank 2r with r / alpha doubled, so they keep the saved config.
        if module is not None and adapter in getattr(module, "r", {}):
            r, scale = module.r[adapter], module.scaling[adapter]
        else:
            r = ranks.get(get_pattern_key(ranks, name), config["r"])
            scale = alphas.get(get_pattern_key(alphas, name), alpha) / (r**0.5 if rslora else r)
        factors[key] = scale * r / gguf_alpha
    # As saved only if llama.cpp, now or once it reads use_rslora / alpha_pattern, applies exactly these factors.
    if (
        not (rewritten_base or rslora or alphas or conv1d)
        and alpha
        and all(abs(f - 1) < 1e-9 for f in factors.values())
    ):
        return source
    for key, factor in factors.items():
        weights[key] = (weights[key].float() * factor).to(weights[key].dtype)
    for key in conv1d & weights.keys():
        a = key[: -len("B.weight")] + "A.weight"
        weights[a], weights[key] = weights[key].T, weights[a].T
    # A fresh folder: `source` may be scratch_dir, and Windows cannot replace a file it just read.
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
    # Its checkpoint is stacked already; llama.cpp's converter takes one tensor per expert too.
    "qwen3_vl_moe": ("gate_proj", "up_proj", "down_proj"),
    "glm5_next_text": ("gate_proj", "up_proj", "down_proj"),
    "qwen4_exp_text": ("gate_proj", "up_proj", "down_proj"),
    "qwen4_moe_text": ("gate_proj", "up_proj", "down_proj"),
    "lfm2_moe": ("w1", "w3", "w2"),
    "glm4_moe": ("gate_proj", "up_proj", "down_proj"),
    # No gate: `up_proj` and `down_proj` stacks.
    "nemotron_h": ("up_proj", "down_proj"),
}
# The converter cannot transpose, split or name these stacks as LoRA: write ready (E, r, in) / (E, out, r) pairs under
# names mapping to ffn_*_exps that it passes through. gpt-oss interleaves gate / up, the others concatenate them.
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
# The converter knows Granite's original stacks, not transformers 5's `experts.*`: write (E, r, in) / (E, out, r) pairs
# under those names, which it splits into gate and up itself.
_GGUF_LORA_ORIGINAL_EXPERT_STACKS = {
    model_type: {"gate_up_proj": "input_linear", "down_proj": "output_linear"}
    for model_type in ("granitemoe", "granitemoehybrid", "granitemoeshared", "granitemoe_swa")
}
# llama.cpp applies ffn_down_exps.scale (router.per_expert_scale) to the base experts only, so the down pair absorbs it.
_GGUF_LORA_FUSED_EXPERT_STACKS = {
    "gemma4": "router.per_expert_scale",
    "gemma4_text": "router.per_expert_scale",
    # No scale: written by models/deepseek_v41/lora_gguf.py, which splits gate and up.
    "deepseek_v41": "",
    "deepseek_v41_text": "",
}
_LORA_FACTOR_KEY = re.compile(r"^(.*)\.(lora_A|lora_B)\.weight$")


def _gguf_lora_mapped_experts(model_type):
    """Per-expert leaf names and `block_sparse_moe` flag for transformers-5 stacked experts (gate rows first); else (None, False)."""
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
    # gpt-oss, Llama 4, Granite, Mixtral and OLMoE have no moe_intermediate_size (Hunyuan a list): intermediate_size is their expert width.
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
        # Square: shape is ambiguous. PEFT's B @ A matches the stored layout iff swapped; gpt-oss, Llama 4 and Unsloth's Qwen3-VL-MoE store (E, in, out).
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
                # (E, r, in) / (E, out, r): the converter yields ggml (in, r, E) / (r, out, E), what mul_mat_id reads.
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
        # Its dense and shared MLPs are fused Linears, gate rows first; the checkpoint has gate_proj and up_proj.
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
    """Export a PEFT/LoRA adapter straight to a GGUF LoRA file via llama.cpp's convert_lora_to_gguf.py (loadable with `llama-cli --lora ...`). For a full or merged model use save_pretrained_gguf instead. `save_directory` is a local dir, or a Hub repo id when push_to_hub=True. Returns the local .gguf path, or the repo id when pushing."""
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
    # Resolve a token even for local saves: the converter may fetch a gated or private base config. False must not resolve one. Explicitness BEFORE the fallback: get_token() ignores the flag, so what it returns is the implicit token itself.
    token = _clean_save_token(token)
    token_is_explicit = token is not None
    if token is None or token is True:
        token = get_token()

    # Not refused up front: the converter decides, so expert LoRA works as soon as llama.cpp can map it.
    expert_targets = _lora_target_parameters(model)

    # Resolve the dequantized base id, since the adapter usually references a 4bit repo.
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
    scratch_dir = None
    partial_gguf = None
    # Save the adapter: an isolated temp dir for a hub push, else save_directory itself, wrapped so it is always cleaned up.
    if push_to_hub:
        lora_dir = tempfile.mkdtemp(prefix = "unsloth-lora-gguf-")
    else:
        os.makedirs(save_directory, exist_ok = True)
        lora_dir = save_directory

    try:
        save_lora_to_custom_dir(model, tokenizer, lora_dir)

        # Written without llama.cpp's converter: DeepSeek-V4.1's needs the base's packed experts (lora_gguf.py),
        # NemoChonk's the release's Mistral format base (gguf_adapter.py).
        config = getattr(model, "config", None)
        is_nemochonk = getattr(config, "model_type", None) == "nemochonk"
        config = getattr(config, "text_config", None) or config
        is_deepseek = str(getattr(config, "model_type", "")).startswith("deepseek_v41")
        direct = is_deepseek or is_nemochonk
        converter = None
        if not direct or importlib.util.find_spec("gguf") is None:
            # Ensure a full llama.cpp checkout, which ships convert_lora_to_gguf.py: a prebuilt install or a reused CWD copy carries binaries but not the script.
            install_llama_cpp(just_clone_repo = True)
            converter = os.path.join(LLAMA_CPP_DEFAULT_DIR, "convert_lora_to_gguf.py")
            if not os.path.exists(converter):
                # A prebuilt llama.cpp install (or a reused CWD copy) carries binaries but not the converter script, so force a dedicated source checkout.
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
        scratch_dir = tempfile.mkdtemp(prefix = "unsloth-lora-gguf-adapter-")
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
            # Pass --trust-remote-code only when the model really came from custom code (the approved load decision), not merely because its config carries an auto_map entry.
            loaded_via_remote_code = _loaded_via_remote_code(model)
            # --base-model-id's strict AutoConfig rejects an older config (Ling-3.0-tiny's int kda_lower_bound, #13948); --base falls back to config.json.
            local_base = None
            if os.path.isdir(base_model_id):
                # The converter indexes every tensor in --base; a pre-quantized bitsandbytes folder would hand it the
                # packed 4-bit weights and their quant_state companions. It only needs the config, as for a Hub base.
                if checkpoint_folder_quant_method(base_model_id) == "bitsandbytes":
                    local_base = base_config_dir = _local_base_config_dir(base_model_id)
                elif not os.path.isfile(os.path.join(base_model_id, "config.json")):
                    local_base = base_config_dir = _live_base_config_dir(model)
                else:
                    local_base = base_model_id
            elif not loaded_via_remote_code:
                # False stays anonymous; a token we resolved ourselves is left to huggingface_hub, which honors HF_HUB_DISABLE_IMPLICIT_TOKEN.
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

            print(f"Unsloth: Converting LoRA adapter at '{lora_dir}' to GGUF -> '{out_gguf}'")
            output_tail = collections.deque(maxlen = 40)
            # Resolve the cache from the live env like the merge, not huggingface_hub's frozen constants: a runtime cache redirect (read-only default, Unsloth) would else miss (#6890).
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
        # A LoRA trained on packed GGUF weights names that file in its own metadata (set by the packed loader).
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
            # One file can't load split (Hub) and fused (newer llama.cpp) Qwen3.5 GDN names: write a sibling.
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
        # huggingface_hub>=1.20 refuses create_pr with a revision in upload_folder, so a branch made first would be left behind.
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
        if push_to_hub:
            shutil.rmtree(lora_dir, ignore_errors = True)
        if base_config_dir is not None:
            shutil.rmtree(base_config_dir, ignore_errors = True)
        if inkling2_dir is not None:
            shutil.rmtree(inkling2_dir, ignore_errors = True)
        if scratch_dir is not None:
            shutil.rmtree(scratch_dir, ignore_errors = True)


@_model_parallel_refuses_save("push_to_hub_ggml")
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


# Imported lazily at the two call sites: an older zoo, before its bitsandbytes import became optional, would otherwise break `import unsloth` on a host without bnb.
from unsloth_zoo.llama_cpp import (
    convert_to_gguf as _convert_to_gguf,
)


def _merge_base_model_name(model_name, load_in_4bit = True):
    """`get_model_name` for the base a merge re-reads. A hub cache snapshot of a pre-quantized bitsandbytes repo (what a run started from a cached model records) maps to the 16-bit original, as its repo id does: its packed 4-bit tensors cannot take the LoRA deltas."""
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
    """Base-name resolver for zoo's merge_and_overwrite_lora. An in-place merge (merged_4bit) folds LoRA into the loaded weights and keeps resolving the recorded base as is: zoo calls the resolver with load_in_4bit = False for every method, and remapping a local snapshot there would send an offline 4-bit merge to the Hub."""
    if in_place:
        return get_model_name
    if os.environ.get("UNSLOTH_USE_MODELSCOPE", "0") == "1":
        return _modelscope_base_model_name
    return _merge_base_model_name


def _modelscope_base_model_name(model_name, load_in_4bit = True):
    """`get_model_name` for a merge under UNSLOTH_USE_MODELSCOPE=1: the 16bit base comes from ModelScope, like the model it was trained on, not the Hugging Face Hub (#3726)."""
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


def _prewarm_base_model_hub_cache(
    model,
    save_method = "merged_16bit",
    token = None,
):
    """Download the 16-bit base weights into the persistent HF hub cache before the merge. merge_and_overwrite_lora fetches missing shards with hf_hub_download(local_dir = ...), which never populates the hub cache, so when the merge directory is temporary (GGUF checkpoint exports delete it after conversion) every export re-downloads the full base model (#6890). Pre-warming makes the first export download once and later ones copy from the cache. Best-effort: any failure or skip falls back to the streaming download. UNSLOTH_PREWARM_HUB_CACHE=0 disables."""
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
    # Only the 16bit / mxfp4 merges download the base model; merged_4bit and lora do not.
    if save_method not in ("merged_16bit", "mxfp4"):
        return
    if not isinstance(model, PeftModel):
        return

    try:
        # getattr so a model without a config / _name_or_path skips instead of raising.
        name_or_path = getattr(getattr(model, "config", None), "_name_or_path", None)
        if not name_or_path:
            return
        try:
            model_name = _merge_base_model_name(name_or_path, load_in_4bit = False)
        except Exception:
            model_name = name_or_path
        if not model_name or os.path.isdir(model_name):
            return  # local checkpoints are copied, never downloaded

        # The merge may swap a gpt-oss "-BF16" repo for its MXFP4 variant, so skip it.
        if save_method == "mxfp4" and model_name.endswith("-BF16"):
            return

        from unsloth_zoo.saving_utils import determine_base_model_source

        model_name, is_local_path, _, base_is_quantized, quant_type = determine_base_model_source(
            model_name, token
        )
        if not model_name or is_local_path:
            return
        # Mirror the merge: an FP8 base with a 16bit sibling merges onto the sibling, so pre-warm the sibling rather than the FP8 repo (#6890).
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
            return  # the 16bit merge refuses these bases; nothing worth caching

        from huggingface_hub import HfFileSystem, hf_hub_download, snapshot_download

        # Resolve the cache from the live env like the merge, not huggingface_hub's frozen constants, or a runtime cache redirect misses (#6890).
        try:
            from unsloth_zoo.hf_cache import _active_caches
            _hub_cache = _active_caches()[1]
            hub_cache_dir = str(_hub_cache) if _hub_cache is not None else None
        except Exception:
            hub_cache_dir = None

        # Mirror the zoo's shard listing (drop consolidated.safetensors when real shards coexist) so the cached set is a superset of what the merge looks up.
        shard_names = []
        total_size_in_bytes = 0
        for x in HfFileSystem(token = token).ls(model_name, detail = True):
            if x["name"].endswith(".safetensors"):
                shard_names.append((os.path.split(x["name"])[-1], int(x.get("size") or 0)))
        if any(name != "consolidated.safetensors" for name, _ in shard_names):
            shard_names = [x for x in shard_names if x[0] != "consolidated.safetensors"]
        if not shard_names:
            return

        try:
            for filename, _ in shard_names:
                hf_hub_download(
                    repo_id = model_name,
                    filename = filename,
                    cache_dir = hub_cache_dir,
                    local_files_only = True,
                    token = token,
                )
            return  # already fully cached
        except Exception:
            pass

        # Mirror the merge's index filter on the download path: some repos ship shards the index omits, so keep only indexed ones or the disk gate over-counts.
        if len(shard_names) > 1:
            try:
                import json as _json

                _idx = hf_hub_download(
                    repo_id = model_name,
                    filename = "model.safetensors.index.json",
                    cache_dir = hub_cache_dir,
                    token = token,
                )
                with open(_idx, encoding = "utf-8") as _f:
                    _indexed = {
                        os.path.split(v)[-1] for v in _json.load(_f).get("weight_map", {}).values()
                    }
                if _indexed and not {n for n, _ in shard_names}.issubset(_indexed):
                    _kept = [x for x in shard_names if x[0] in _indexed]
                    if _kept:
                        shard_names = _kept
            except Exception:
                pass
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
        if free_space < 2 * total_size_in_bytes:
            print(
                f"Unsloth: Not enough free disk to keep `{model_name}` in the Hugging Face "
                f"cache (need ~{round(2 * total_size_in_bytes / 1024**3, 1)}GB free, have "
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
    ) as directory:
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
        # Where the files actually landed: a branch or PR, not the repository page.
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
            # A full finetune writes its own weights, but a remote child class gets no auto_map or code copy.
            raise NotImplementedError(
                f"Unsloth: this model is the text core of `{parent}` (loaded with text_only = True) "
                f"and its class `{type(core).__name__}` exists only in the repo's remote code, so a "
                f"`{save_method}` checkpoint of it could not be reloaded. Load without text_only to save the full model."
            )


def _cast_state_dict_16bit(model, state_dict, target_dtype):
    """Cast to `target_dtype`, except what transformers keeps in fp32 there (`_keep_in_fp32_modules[_strict]`)
    and the fp32 linear-attention decay parameters."""
    if is_inkling2_config(getattr(model, "config", None)):
        return {
            k: v.to(dtype = inkling2_release_dtype(k, target_dtype)) if v.is_floating_point() else v
            for k, v in state_dict.items()
        }
    # Gated DeltaNet / Mamba decay: the modeling code computes it in fp32, a float32 (or FSDP2) full finetune
    # trains it in fp32, and Qwen3.5 ships A_log as F32. A 16-bit copy would round the learned decay.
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
    """Per key, the dtype `_cast_state_dict_16bit` (or a float32 export) would write; planned on meta, no copies."""
    meta = {
        k: torch.empty(v.shape, dtype = v.dtype, device = "meta")
        for k, v in tensors.items()
        if torch.is_tensor(v) and v.is_floating_point()
    }
    if target_dtype == torch.float32:
        return {k: torch.float32 for k in meta}
    return {k: v.dtype for k, v in _cast_state_dict_16bit(model, meta, target_dtype).items()}


class _CastShardsOnWrite:
    """Cast to the export dtype one output shard at a time, as transformers writes it.

    Casting the whole state dict first holds a second copy of every weight whose dtype changes
    (on the GPU for an fp32 master saved as 16-bit, on the host for a float32 export). Here
    transformers plans, de-aliases and shards the original tensors, and each shard is cast to
    the host right before its safetensors write. `engaged` stays 0 if this transformers wrote
    through another function: the caller then saves again with the eager cast.
    """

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
        # The eager cast gave every alias (tied embeddings) its own copy, so each was written:
        # keep that by casting all but the first alias of a dtype-changing storage now.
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
        # transformers plans shards on the original sizes. Scale the limit by the largest per-tensor export / original
        # ratio, so no written shard passes max_shard_size even when some tensors keep their dtype (one uniform cast
        # gives the eager layout; a mix plans a little smaller).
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
        # Narrow on device: fewer bytes cross the bus. Widening stays on the host, as the float32 export wants.
        if (
            v.device.type == "cuda"
            and torch.empty((), dtype = dtype).element_size() < v.element_size()
        ):
            # Device casts may write other NaN payloads: a NaN sum (any NaN, or a +inf/-inf pair) takes the host cast.
            try:
                narrowed = v.to(dtype = dtype)
                keep = not bool(torch.isnan(narrowed.sum()))
            except torch.OutOfMemoryError:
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


# One dispatcher stands in for transformers' safe_save_file while any _CastShardsOnWrite is open. Each thread
# writes through its own innermost caster (a thread-local stack), so overlapping saves never cast each other's
# shards, and the original is put back only when the last one closes.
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
    """The linear RoPE factor a loaded Gemma / Gemma 2 applies (1.0 = none), from its Unsloth rotary,
    which records `scaling_factor` only when it applied linear scaling; None when this is not such a
    model or the rotary cannot be found."""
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
    """The linear RoPE factor a Gemma / Gemma 2 rotary trained with, when the installed unsloth_zoo
    writes the base checkpoint's unscaled RoPE into a merged export instead; else None."""
    try:
        import importlib
        if hasattr(importlib.import_module("unsloth_zoo.saving_utils"), "_carry_over_rope_scaling"):
            return None
    except Exception:
        return None
    factor = _gemma_live_linear_rope(model)
    return None if factor in (None, 1.0) else factor


def _write_trained_gemma_rope(model, save_directory, factor):
    """Put the trained linear RoPE and window into a merged config.json, as newer unsloth_zoo does:
    `rope_parameters` on transformers 5, `rope_scaling` on 4.x."""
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
    save_method: str = "lora",  # ["lora", "merged_16bit", "merged_4bit"]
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

    # Inline, builtins only (no new locals: they are forwarded below), and before the Hub revision
    # route, which creates the repo / branch first. After an in-memory REAP prune the base
    # checkpoint on disk still has every expert, and both a merge (which rebuilds from it) and an
    # adapter save (which records it as the base) would use it. get_peft_model refuses this too;
    # raw PEFT does not.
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

    # Full-finetuned models have no adapters to merge, so fall back to save_pretrained, mirroring the torchao and GGUF save paths.
    _is_peft = isinstance(model, PeftModel)
    if not _is_peft:
        if _defer_to_main_process(is_main_process):
            return
        from unsloth.models.gguf_packed import is_gguf_packed_model, write_gguf_dense_base

        if is_gguf_packed_model(model):
            # GGUF blocks are not a checkpoint transformers reads: write the dequantized (and any merged) weights.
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
        # Raise rather than upload a pickle the caller declined (MTP head attached); check the original method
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
            # The model's own 16-bit dtype is what its saved config names: fp16 cast to bf16 rounds
            # 65504 to 65536 (inf when reloaded as fp16), bf16 cast to fp16 writes inf outright.
            # Only a float32 model falls back to what the hardware supports.
            _model_dtype = getattr(model, "dtype", None)
            _target_dtype = (
                torch.float32
                if _requests_float32(dtype)
                else _model_dtype
                if _model_dtype in (torch.float16, torch.bfloat16)
                else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
            )
            if (
                os.environ.get("UNSLOTH_SAVE_EAGER_CAST", "0") != "1"
                and (safe_serialization is not False or not _honours_safe_serialization(_real_save))
                and state_dict
                and all(type(v) in (torch.Tensor, torch.nn.Parameter) for v in state_dict.values())
            ):
                # Cast each output shard as it is written, not a whole second state dict up front.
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
            # A head registered as a submodule would otherwise be written under its attribute
            # name; it is stitched in under its checkpoint names after the save instead.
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
            with _cast_shards if _cast_shards is not None else nullcontext():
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
                model.save_pretrained(save_directory, **_save_kwargs)
            elif _cast_shards is not None:
                _restamp_index_total_size(save_directory, variant)
        _uncast_state_dict = None
        _release_layout_for_merged_save(model, save_directory, save_method)
        if "16bit" in save_method and _requests_float32(dtype):
            _stamp_saved_config_float32(save_directory)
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
        # "lora" must not go to the merge (it fell through to a 16bit merge); route to unsloth_save_model.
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
        # The generic merge cannot place Inkling 2's LoRA weights (own key names, NVFP4 / MXFP8 experts).
        # Its writer has no rank guard and fixed shard names: only the writing rank runs it.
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

        # A packed GGUF base has no 16-bit checkpoint to read: merge onto its dequantized copy.
        _merge_stack = ExitStack()
        if not in_place:
            from unsloth.models.qat_expert_stacks import release_export_caches
            _merge_stack.callback(release_export_caches)  # on success and on failure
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
                        # As the unwrapped export: a float32 merge decodes the blocks in float32, not via bf16.
                        dtype = torch.float32 if _requests_float32(dtype) else None,
                    )
                )
            )
            if _gguf_resolver is None:
                _prewarm_base_model_hub_cache(model, save_method = save_method, token = token)

            # Under FSDP2 the gathered packed 4-bit base waits on the CPU: merge it one layer at a time on
            # its GPU first, so the merge below only unloads those layers.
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
            with relative, _unmerge_flags_on_error(streamed):
                merge_and_overwrite_lora(
                    _gguf_resolver or _merge_base_resolver(in_place),
                    model = model,
                    tokenizer = tokenizer,
                    save_directory = save_directory,
                    push_to_hub = push_to_hub,
                    private = private,
                    token = token,
                    save_method = save_method,
                    output_dtype = dtype,
                    low_disk_space_usage = True,
                    use_temp_file = False,
                )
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
    """The call's arguments by name, bound against `fn`, or against the wrapped original
    save_pretrained when `fn` only forwards *args. {} when neither binds."""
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
    """Frozen parameters a PEFT adapter save still writes: every adapter's (inactive ones are frozen,
    `selected_adapters` defaults to all), `modules_to_save` copies, and the embeddings unless
    `save_embedding_layers = False`."""
    adapters = set(getattr(model, "peft_config", None) or {})
    # By module name, not parameter identity: the gather reshards first, and a parameter an eval
    # forward left unsharded is a different object from the DTensor the gather then sees.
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
    """Frozen params a LoRA GGUF export reads: the adapter save's, plus per-expert scales folded into expert LoRA."""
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
    """Under FSDP2 every rank calls the save: the shards are gathered, rank 0 writes, the others
    return None. `trainable_only(self, args, kwargs)` says whether the adapter alone is enough;
    `offload_to_cpu(self, args, kwargs)` (default True) whether gathered weights go to the CPU.
    `offload_4bit`: the save only writes packed 4-bit weights (never merges them), so they go to
    the CPU too. `gather_options(self, args, kwargs)`, when given, returns the `offload_to_cpu` /
    `offload_4bit` options for `fsdp2_gathered` instead (merged saves).
    A model FSDP2 does not shard, or a call that brings its own `state_dict`, is passed through."""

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


def _tp_collective_save(method):
    """save_pretrained / push_to_hub under tensor parallel: every rank calls, rank 0 writes the one-GPU files
    (the LoRA tensors gathered for an adapter, the whole model otherwise) and the others wait for it. A
    tokenizer of a tensor parallel run is written once, by rank 0. A call that brings its own `state_dict`
    (save_tp_adapter's rank 0 write) is passed through."""

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            if isinstance(self, torch.nn.Module) and _is_unsloth_pipeline_parallel(self):
                from .models import tp_replica
                arguments = _fsdp2_save_arguments(fn, self, args, kwargs)
                if not tp_replica._ACTIVE and arguments.get("state_dict") is None:
                    from .models.pp_env import pp_collective, pp_save_adapter

                    if method == "save_pretrained" and isinstance(self, PeftModel):
                        # The LoRA weights of every stage, the 1-GPU adapter written by rank 0.
                        return pp_save_adapter(self, args, kwargs)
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

        return wrapper

    return decorate


def _fsdp2_world():
    import torch.distributed as dist
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def _plain_data_parallel_push(model, method, fn, args, kwargs):
    """Plain DDP Hub upload: identical weights on every rank, so rank 0 alone uploads (FSDP saves gather)."""
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return False
    if not isinstance(model, torch.nn.Module):
        return False
    from .models.fsdp2_save import fsdp2_units

    if fsdp2_units(model):
        return False
    if _is_fsdp1(model):
        return False
    return method == "push_to_hub" or bool(
        _fsdp2_save_arguments(fn, model, args, kwargs).get("push_to_hub")
    )


def _fsdp2_rank():
    import torch.distributed as dist
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def _say_the_whole_base_is_gathered():
    if _fsdp2_rank() == 0:
        print("Unsloth: this model's merge needs the whole base: gathering all of it.")


def _merged_save_method(args, kwargs):
    # (save_directory, tokenizer, save_method, ...); canonical, as unsloth_generic_save sees it.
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
@_ddp_push_on_rank0("save_pretrained")
@_fsdp2_collective_save(
    lambda self, args, kwargs: isinstance(self, PeftModel)
    and _is_adapter_save_method(_merged_save_method(args, kwargs)),
    # Packed 4-bit weights are staged on CPU as gathered; merged_4bit keeps those layers LoRA
    # weights on the packed weight GPU; every other gathered weight goes to CPU.
    offload_to_cpu = lambda self, args, kwargs: _fsdp2_merged_offload(self, args, kwargs),
    gather_options = _fsdp2_merged_gather_options,
)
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
        Pass ``install_missing_dependencies=False`` to never auto-install llm-compressor.

    `dtype` (merged_16bit only): None keeps the base checkpoint's dtype (bfloat16 / float16).
    `torch.float32` (or "float32") writes float32 safetensors without rounding the merged
    LoRA delta back to 16 bits; shards are streamed, so peak RAM stays about one tensor.

    `safe_serialization` defaults to safetensors. `None` is stronger than the default `True`: on a host
    with at most two physical CPUs the default downgrades to a pickle, since safetensors is
    roughly 10x slower there, while `None` pins safetensors through that fallback. `False`
    asks for a pickle.
    """
    _assert_export_target_is_not_base_with_lora_layers(self)
    # Inline, builtins only, like unsloth_generic_save's REAP guard, but before the compressed /
    # torchao dispatch below, whose helpers install their runtime and create the Hub repo first.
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

    # Kaggle's working directory is ~20GB while /tmp on the same kernel is terabytes, so relative paths under /kaggle/working that do not fit move there. Absolute paths, hub pushes and non-Kaggle machines are untouched.
    save_directory = _preflight_merge_disk(
        self,
        save_directory,
        save_method,
        push_to_hub = push_to_hub,
        state_dict = state_dict,
        # unsloth_generic_save writes a supplied dictionary rather than the resident model when there is no adapter, and it alone runs merge_and_overwrite_lora when there is one.
        forwards_state_dict = True,
        # And it is the writer that runs merge_and_overwrite_lora when there IS one, which no other entrypoint here does.
        writer_runs_merge_guard = True,
        widen_to_float32 = _requests_float32(dtype),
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
    del arguments["calibration_dataset"]
    del arguments["num_calibration_samples"]
    del arguments["max_seq_length"]
    del arguments["install_missing_dependencies"]
    unsloth_generic_save(**arguments)
    _collect_garbage()


# Like save_pretrained_merged: every rank calls it, rank 0 gathers, merges and uploads.
@_model_parallel_refuses_save("push_to_hub_merged")
@_ddp_push_on_rank0("push_to_hub")
@_fsdp2_collective_save(
    lambda self, args, kwargs: isinstance(self, PeftModel)
    and _is_adapter_save_method(_merged_save_method(args, kwargs)),
    offload_to_cpu = lambda self, args, kwargs: _fsdp2_merged_offload(self, args, kwargs),
    gather_options = _fsdp2_merged_gather_options,
)
def unsloth_generic_push_to_hub_merged(
    self,
    repo_id: str,
    tokenizer = None,
    save_method: str = "merged_16bit",  # ["lora", "merged_16bit", "merged_4bit"]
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
        Pass ``install_missing_dependencies=False`` to never auto-install llm-compressor.

    `dtype` (merged_16bit only): None keeps the base checkpoint's dtype (bfloat16 / float16).
    `torch.float32` (or "float32") writes float32 safetensors without rounding the merged
    LoRA delta back to 16 bits; shards are streamed, so peak RAM stays about one tensor.

    `safe_serialization` defaults to safetensors. `None` is stronger than the default `True`: on a host
    with at most two physical CPUs the default downgrades to a pickle, since safetensors is
    roughly 10x slower there, while `None` pins safetensors through that fallback. `False`
    asks for a pickle.
    """
    _assert_export_target_is_not_base_with_lora_layers(self)
    # Inline, builtins only, like unsloth_generic_save's REAP guard, but before the compressed /
    # torchao dispatch below, whose helpers install their runtime and create the Hub repo first.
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
    unsloth_generic_save(**arguments)
    _collect_garbage()


def _unsloth_save_torchao_with_attached_config(
    model,
    save_directory: Union[str, os.PathLike],
    tokenizer,
    push_to_hub: bool = False,
    token: Optional[Union[str, bool]] = None,
):
    """Save a QAT-trained model by converting fake-quantized weights to real quantized weights."""
    if isinstance(model, (PeftModelForCausalLM, PeftModel)):
        # Quantizing in place leaves int4 base layers the LoRA merge cannot read, so merge in 16-bit and quantize the reload with the QAT configs.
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
        )
        return

    with keep_compile_settings():
        _convert_torchao_model(model)

    # TorchAO does not support safe_serialization reliably.
    safe_serialization = False

    with _torchao_hf_quantizer_attached(model):
        if push_to_hub:
            model.push_to_hub(save_directory, safe_serialization = safe_serialization, token = token)
            tokenizer.push_to_hub(save_directory, token = token)
        else:
            model.save_pretrained(save_directory, safe_serialization = safe_serialization)
            tokenizer.save_pretrained(save_directory)


@contextmanager
def _torchao_hf_quantizer_attached(model):
    """Attach a torchao HfQuantizer for the save of a model quantized in place.

    transformers 5 otherwise treats the torchao tensor subclasses as plain tensors and fails its tied-weight
    storage check; 4.x pickles them with safe_serialization = False and needs nothing."""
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
    # An embedding LoRA keeps its factors in lora_embedding_A / _B: compare against (and write) the merged weight.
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
    """((lm_head key, weight), (embed key, weight)) when a tied-config PEFT model trains its embedding and lm_head as
    separate tensors (`ensure_weight_tying = False` with modules_to_save), else None. The merge writes such a model
    tied, keeping one of the two, so the other is lost on reload."""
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
    """Give a tied merged 16-bit checkpoint the model's own lm_head, so its torchao reload quantizes it apart from the embedding as QAT trained them.

    `embed`: (key, weight) of the model's own embedding. The lm_head is then written into the embedding's file at its
    dtype, and the embedding is rewritten too when the tied merge stored the head in its place."""
    from safetensors.torch import load_file, save_file

    config_path = os.path.join(save_directory, "config.json")
    with open(config_path, encoding = "utf-8") as f:
        config = json.load(f)
    # Only the configs on lm_head's path (e.g. thinker_config.text_config for thinker.lm_head), not sibling decoders.
    candidates, node = [config, config.get("text_config")], config
    for part in lm_head_key.split(".")[:-2]:
        node = node.get(f"{part}_config") if isinstance(node, dict) else None
        if not isinstance(node, dict):
            break
        candidates += [node, node.get("text_config")]
    # The model saved by `embed`'s caller is tied, so a config without the key relies on a default of True (Gemma 2).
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
    """The two keys as the checkpoint spells them: Gemma 3, Ministral 3 and Qwen2.5-VL files keep the older
    `language_model.model.` / `model.` prefixes, the live modules are under `model.language_model.`."""
    if embed_key in names:
        return embed_key, lm_head_key
    leaf = "." + embed_key.rsplit(".", 2)[-2] + ".weight"
    found = [n for n in names if n.endswith("model" + leaf)]
    if len(found) != 1:
        return embed_key, lm_head_key
    prefix = found[0][: -len("model" + leaf)]
    # `model.language_model.embed_tokens` sits beside a top level lm_head, `language_model.model.` holds its own.
    return found[0], (prefix if prefix.endswith("language_model.") else "") + lm_head_key.rsplit(
        ".", 2
    )[-2] + ".weight"


def _write_untied_head_beside_embedding(
    save_directory, index_path, lm_head_key, weight, embed_key, embed_weight
):
    """Store lm_head in the merged embedding's file at its dtype, restoring the embedding if the tied merge wrote the head there. False (nothing written) when the embedding is not found under `embed_key`."""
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


def _unsloth_save_torchao_with_given_config(
    model,
    save_directory: Union[str, os.PathLike],
    tokenizer,
    torchao_config,
    push_to_hub: bool = False,
    token: Optional[Union[str, bool]] = None,
    untied_lm_head = None,
):
    """Quantize the model with torchao and save a torchao quantized checkpoint.

    `save_directory`: local folder, or a Hugging Face hub id when `push_to_hub` is True.
    `torchao_config` (TorchAOBaseConfig): https://docs.pytorch.org/ao/main/api_ref_quantization.html#inference-apis-for-quantize
    """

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

    # Stage beside the output, not in the caller's directory, and not in TMPDIR: a tmpfs /tmp cannot hold the 16-bit merge.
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

        # save_pretrained writes these as they were loaded (also after merge_and_unload()), which torchao refuses.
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
            quantization_config = TorchAoConfig(quant_type = torchao_config)

        is_vlm = _is_vlm(model)
        auto_model = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
        auto_processor = AutoProcessor if is_vlm else AutoTokenizer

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

        # The original stays offloaded until the quantized copy is saved AND released, else both are resident at once and the restore OOMs.
        try:
            _collect_garbage(after = clean_gpu_cache)
            with sync_load_when_quantizing(quantization_config, None):
                quantized_model = auto_model.from_pretrained(
                    staging,
                    device_map = "auto",
                    quantization_config = quantization_config,
                    **kwargs,
                )
            # fp8 weights: an all-zero row would be written as NaN codes (scale amax / 448 = 0).
            _finite_float8_zero_scales(quantized_model)

            # TorchAO does not support safe_serialization right now; 0.14.0 seems broken.
            safe_serialization = Version(importlib_version("torchao")) > Version("0.14.0")
            safe_serialization = False

            if push_to_hub:
                quantized_model.push_to_hub(
                    torchao_save_directory, safe_serialization = safe_serialization, token = token
                )
                tokenizer.push_to_hub(torchao_save_directory, token = token)
            else:
                quantized_model.save_pretrained(
                    torchao_save_directory, safe_serialization = safe_serialization
                )
                tokenizer.save_pretrained(torchao_save_directory, token = token)

        finally:
            # del here, not at the end of the try: if save_pretrained raises, the copy would still be resident while the original is restored.
            quantized_model = None
            del quantized_model
            # A failed save leaves a live traceback whose frames hold the copy, so dropping the local alone does not free its VRAM.
            _exc = sys.exc_info()[1]
            if _exc is not None:
                traceback.clear_frames(_exc.__traceback__)
            _collect_garbage(after = clean_gpu_cache)
            _restore_model_after_quantize_subprocess(model, model_restore)
    finally:
        shutil.rmtree(staging, ignore_errors = True)


def _scheme_is_available(scheme):
    """True if `scheme` is a known preset in the installed compressed_tensors."""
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
    """The module that really owns the accelerate dispatch. A PEFT wrapper only proxies ``_hf_hook``, so ``delattr`` fails and ``remove_hook_from_submodules`` raises before removing anything, and ``hf_device_map`` keys are relative to the inner root. Walks real children, never ``__getattr__``."""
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
    """Hooks, tensor placements and instance forwards, so the dispatch can be replayed. Re-deriving it with ``dispatch_model`` is not equivalent: PEFT reparents each targeted ``Linear`` after transformers dispatched, so accelerate hooks modules that never had any (measured: 395 to 1379) and the logits shift enough to reorder top-5."""
    hooks = [
        (name, mod.__dict__["_hf_hook"])
        for name, mod in root.named_modules()
        if "_hf_hook" in mod.__dict__
    ]
    # remove_duplicate=False: the default hides one half of every tied pair, exactly the half that needs re-tying below.
    named = list(root.named_parameters(remove_duplicate = False)) + list(
        root.named_buffers(remove_duplicate = False)
    )
    places = {name: tensor.device for name, tensor in named}
    # Packed GGUF blocks held in host RAM next to their int8 codes belong on their GPU.
    for name, mod in root.named_modules():
        home = mod.__dict__.get("_unsloth_gguf_packed_home")
        if home is not None:
            places[f"{name}.weight_packed" if name else "weight_packed"] = home
    # Tied weights share one storage, but the CPU round trip repoints every tensor while tied_params_map is keyed on the old pointer, so replaying hooks alone yields independent copies: double VRAM and divergent updates. Skip meta tensors, since offloaded parameters all have pointer 0 and would collapse into one fake tied group.
    groups = {}
    for name, tensor in named:
        if tensor.device.type == "meta":
            continue
        ptr = tensor.untyped_storage().data_ptr()
        if ptr:
            groups.setdefault(ptr, []).append(name)
    ties = [names for names in groups.values() if len(names) > 1]
    # Removing a hook restores forward = _old_forward, captured before unsloth patched the module, so a remove/re-add permanently drops every fused kernel installed after the dispatch (measured on all 28 MLPs) and the to/cuda move guards. Record those too.
    attrs = ("forward", "_old_forward") + tuple(_ACCELERATE_MOVE_GUARDS)
    saved_attrs = {
        name: {a: mod.__dict__[a] for a in attrs if a in mod.__dict__}
        for name, mod in root.named_modules()
        if any(a in mod.__dict__ for a in attrs)
    }
    # Re-adding a hook runs init_hook to set_module_tensor_to_device, building a fresh Parameter and dropping .grad, so snapshot the gradients and reattach on restore.
    grads = {
        name: getattr(tensor, "grad", None)
        for name, tensor in root.named_parameters(remove_duplicate = False)
        if getattr(tensor, "grad", None) is not None
    }
    return hooks, places, saved_attrs, ties, grads


def _drop_accelerator_tied_param_cache(snapshot) -> None:
    """Drop the GPU tensors accelerate caches in each hook's ``tied_params_map``. Holding the hooks across the offload pins a GPU copy of the tied embedding (0.31 GB of 1.24 GB here). The entries are keyed on the pre-move ``data_ptr`` so they are stale anyway, and re-attaching repopulates them."""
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
    """``("model.embed_tokens.weight")`` -> ``(the module, "weight")``."""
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
    """Point ``full_name`` back at ``leader``, restoring a tie."""
    mod, attr = _split_tensor_path(root, full_name)
    if mod is None:
        return
    for store in ("_parameters", "_buffers"):
        target = getattr(mod, store, None)
        if target is None or attr not in target:
            continue
        current = target[attr]
        if current is None or current.device != leader.device or current.shape != leader.shape:
            return  # not actually the same tensor; leave it alone
        target[attr] = leader
        return


def _restore_dispatch_state(root, snapshot) -> None:
    """Replay ``_snapshot_dispatch_state``."""
    from accelerate.hooks import add_hook_to_module

    hooks, places, saved_attrs, ties, grads = snapshot
    for name, hook in hooks:
        add_hook_to_module(root.get_submodule(name) if name else root, hook)

    # Re-adding a hook rewraps whatever _old_forward now holds, so put the exact callables back, _old_forward first.
    for name, values in saved_attrs.items():
        mod = root.get_submodule(name) if name else root
        for attr in ("_old_forward", "forward", *_ACCELERATE_MOVE_GUARDS):
            if attr in values:
                mod.__dict__[attr] = values[attr]

    # init_hook only re-places tensors the hooked module owns, so anything added after the dispatch (the LoRA adapters) is still on CPU.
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
    # init_hook refilled tied_params_map with the pre-retie tensors, now unreferenced by the model but still pinned by the map.
    if ties:
        _drop_accelerator_tied_param_cache(snapshot)


def _parameter_homes(model):
    """Devices of the model's parameters; packed GGUF blocks in host RAM next to their int8 codes count as on their
    GPU."""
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
    """Best-effort: move the model's weights off the GPU before the quantized export loads its own copy from disk, so the GPUs need not hold both. Returns an opaque token for ``_restore_model_after_quantize_subprocess`` (None if nothing moved). A single-device CUDA/XPU model goes ``.to("cpu")`` and is restored with ``.to(device)``. An accelerate-dispatched model (a multi-GPU ``device_map`` shard) has its hooks removed and is moved to CPU, restored by replaying the dispatch: a plain ``.to("cpu")`` is invalid there, which is why the old single-device-only move left every GPU holding a full copy. A map spilling to CPU is still released, but disk/meta targets are left alone, since accelerate keeps those parameters off the model and moving would materialize the whole checkpoint. Quantized (bnb) models are attempted too rather than skipped, because Unsloth exports load 4-bit by DEFAULT and skipping them left a shard on every GPU. transformers refuses ``.to()`` for some bitsandbytes builds and that refusal raises before anything moves, so the failure path restores the model and returns None, the old behaviour."""
    try:
        _has_xpu = hasattr(torch, "xpu") and torch.xpu.is_available()
        if not ((torch.cuda.is_available() or _has_xpu) and hasattr(model, "parameters")):
            return None
        device_map = getattr(model, "hf_device_map", None)
        if device_map:
            targets = {str(v).lower() for v in device_map.values()}
            # A cpu spill is safe to move, being in host RAM; disk/meta is not, since those parameters are off the model and .to("cpu") would materialize the whole checkpoint.
            if not all(t.isdigit() or t.startswith(("cuda", "xpu")) or t == "cpu" for t in targets):
                return None
            if not any(t.isdigit() or t.startswith(("cuda", "xpu")) for t in targets):
                return None  # nothing on an accelerator: no GPU memory to reclaim
            from accelerate.hooks import remove_hook_from_submodules

            # A PEFT wrapper only proxies the hooks; they live on the inner root.
            root = _accelerate_dispatch_root(model)
            try:
                setattr(root, _DISPATCH_SNAPSHOT_ATTR, _snapshot_dispatch_state(root))
            except Exception as snap_exc:
                # A silent `return None` is indistinguishable from "nothing to move", which hides a real bug behind a merely slower export. Restore will fall back to re-deriving from the device_map.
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
        # A silent `return None` is indistinguishable from "nothing to move", hiding a real bug behind a merely slower export.
        logger.warning_once(
            f"Unsloth: could not free the model's accelerator memory before the quantized "
            f"export ({type(exc).__name__}: {exc}); continuing with the model resident."
        )
        return None
    return None


def _restore_model_after_quantize_subprocess(model, restore_token) -> None:
    """Undo ``_offload_model_for_quantize_subprocess``; warns instead of raising."""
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

                # skip_keys matters: without it accelerate moves every forward kwarg to the executing device, wrong for device-invariant cache tensors.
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
    """Path of the LoRA's factors, written to `folder` for the quantizer that runs after the 16-bit merge, or None: no
    plain LoRA, or UNSLOTH_MERGE_ROUNDING = nearest. A failure only costs the rounding, never the export."""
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
    """Log how much of a LoRA update the quantized export keeps; a diagnostic that never fails the export.
    `ignore_patterns` are the modules the export leaves 16-bit."""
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
    """Export an FP8/FP4 compressed-tensors checkpoint via llm-compressor. Mirrors the torchao PTQ path: LoRA is first merged into the base model at 16bit and written to `save_directory` (which is kept), then quantized with llm-compressor's `QuantizationModifier(scheme)` in a separate process, so Unsloth's transformers monkey-patches do not interfere, and written to `save_directory + "-" + suffix`. The result is intended for vLLM inference."""
    import tempfile

    if isinstance(tokenizer, (PreTrainedTokenizerBase, ProcessorMixin)):
        tokenizer = patch_saving_functions(tokenizer)
    token = _clean_save_token(token)
    token_is_explicit = token is not None
    if token is None or token is True:
        token = get_token()

    # Only the main process installs deps, merges, quantizes and uploads, mirroring the non-PEFT save path; other ranks return at once rather than race on dirs or run pip installs.
    if not is_main_process:
        return None
    source_tokenizer_class = _source_tokenizer_class(tokenizer, token = token)
    if _attached_mtp_head(model) is not None:
        # The quantizer reloads through transformers, which drops native MTP tensors.
        print(
            "Unsloth: compressed-tensors exports do not carry the trained MTP head; use merged_16bit "
            "or GGUF to keep it."
        )

    # Prepare the quantization runtime BEFORE merging, so an unusable config fails fast instead of writing a full 16bit checkpoint first. Under the llm-compressor-main shadow the subprocess validates itself, so the workspace install / ceiling / scheme checks are skipped.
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

    # Pick the local working dir: on a hub push save_directory is a repo id, so merge and quantize inside a temp dir rather than writing ./<repo_id> into the cwd.
    repo_id, work_tmp, calib_tmp, model_restore, lora_tmp = None, None, None, None, None
    if push_to_hub:
        repo_id = os.fspath(save_directory)
        work_tmp = tempfile.mkdtemp(prefix = ".unsloth-compressed-", dir = _temporary_merge_parent())
        local_dir = os.path.join(work_tmp, os.path.basename(repo_id.rstrip("/")) or "model")
    else:
        # Drop trailing separators so the sibling "<dir>-<fmt>" output is not nested inside <dir>.
        local_dir = os.fspath(save_directory)
        local_dir = local_dir.rstrip("/\\") or local_dir

    # Wrap the body so the isolated temp dirs are always cleaned up, even when the merge, quantization, validation, or hub upload raises.
    api = None
    try:
        # Validate Hub access up front, so a bad token or denied repo fails before the expensive merge and quantization; create_repo is idempotent.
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

        # Merge to 16bit at local_dir via unsloth_generic_save, so adapters are merged and full-finetuned models written in 16bit alike. The subprocess reloads this staging checkpoint with default weight filenames, so never write variant-named shards here; the user's variant goes on the final compressed checkpoint.
        variant = merge_kwargs.pop("variant", None)
        _report_lora_quant_survival(model, scheme, _compressed_ignore_patterns(model))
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
        unsloth_generic_save(**merge_args)

        # Detect a VLM from the in-memory config: a vision_config or a vision-named architecture. A bare *ForConditionalGeneration also matches text seq2seq (T5/BART/Whisper), so it does not count on its own.
        is_vlm = False
        if hasattr(model, "config"):
            archs = getattr(model.config, "architectures", None) or []
            is_vlm = hasattr(model.config, "vision_config") or any(
                x.endswith("ForVisionText2Text") for x in archs
            )
        if is_vlm:
            logger.warning(
                "Unsloth: FP8/FP4 compressed export for vision / multimodal models is "
                "experimental; vision-tower layers may be affected."
            )
        # trust_remote_code must reflect the approved load decision, not the config's static auto_map, so a built-in-loadable model carrying auto_map cannot run unvetted code in the subprocess. Model and tokenizer trust stay separate, as on the torchao path.
        model_trust = _loaded_via_remote_code(model)
        tok_trust = _loaded_via_remote_code(tokenizer)

        # Marshal the calibration dataset for the subprocess: None means the ultrachat default, a str/PathLike is a local save_to_disk dir if it exists else a Hub id, a Dataset goes to temp.
        calib_kind, calib_value = "none", ""
        if needs_calibration and calibration_dataset is not None:
            if isinstance(calibration_dataset, (str, os.PathLike)):
                calib_value = os.fspath(calibration_dataset)
                calib_kind = "disk" if os.path.isdir(calib_value) else "hfid"
            elif hasattr(calibration_dataset, "save_to_disk"):
                # Only persist the samples needed, so multi-GB training sets are not fully copied.
                ds_to_save = calibration_dataset
                # A DatasetDict's len() is the split count, not rows, so pick one split first or the row subsample below misfires and every split is saved to the temp dir.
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
                shutil.rmtree(calib_tmp, ignore_errors = True)  # save_to_disk wants a fresh path
                ds_to_save.save_to_disk(calib_tmp)
                calib_kind, calib_value = "disk", calib_tmp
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

        # Quantize in a separate process: importing Unsloth patches transformers attention, which breaks the forward llm-compressor runs for calibration. Invoke the converter by file path, not `-m`, so the subprocess stays unpatched.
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
        if is_vlm:
            cmd.append("--is-vlm")
        if model_trust:
            cmd.append("--trust-remote-code")
        if tok_trust:
            cmd.append("--trust-remote-code-tokenizer")
        if variant:
            cmd += ["--variant", variant]
        lora_tmp = tempfile.mkdtemp(prefix = "unsloth-lora-")
        lora_factors = _lora_factors_for_rounding(model, lora_tmp)
        if lora_factors is not None:
            cmd += ["--lora", lora_factors]

        # Free the in-memory model's CUDA memory before the subprocess loads its own copy, so the GPUs need not hold both. Best-effort, restored in finally.
        model_restore = _offload_model_for_quantize_subprocess(model)
        _collect_garbage(after = clean_gpu_cache)

        # Same boundary as the LoRA GGUF converter: False scrubs, it does not merely withhold.
        env = os.environ.copy()
        _apply_token_to_child_env(env, token, explicit = token_is_explicit)

        # Clean PYTHONPATH means shadow only: torch still comes from site-packages while transformers 5.x and llm-compressor main come from the shadow, and dropping the inherited PYTHONPATH removes any parent transformers sidecar.
        if _shadow_pythonpath is not None:
            env["PYTHONPATH"] = _shadow_pythonpath
        elif _own_pythonpath:
            env["PYTHONPATH"] = _own_pythonpath

        print(
            f"Unsloth: Quantizing the merged model to {scheme} with llm-compressor "
            f"{'(llm-compressor-main shadow) ' if _shadow_pythonpath is not None else ''}"
            "(in a separate process)..."
        )
        try:
            _run_compressed_quantize(cmd, env, local_dir, out_dir, needs_calibration)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"Unsloth: {scheme} quantization failed (llm-compressor subprocess exit "
                f"{e.returncode}). See the output above for details."
            )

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

        # Optional hub upload of the compressed artifact, not the intermediate 16bit one; the repo was created and validated up front.
        if push_to_hub:
            print(f"Unsloth: Uploading {scheme} checkpoint to '{repo_id}' ...")
            api.upload_folder(
                folder_path = out_dir,
                repo_id = repo_id,
                repo_type = "model",
                commit_message = merge_kwargs.get("commit_message", None),
                commit_description = merge_kwargs.get("commit_description", None),
                create_pr = merge_kwargs.get("create_pr", False),
                revision = merge_kwargs.get("revision", None),
            )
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
    """True if the 16-bit checkpoint in `folder` can be quantized on the CPU: its weights, the result and some room."""
    import glob
    try:
        # Pickles are there after `safe_serialization = False`.
        files = glob.glob(os.path.join(folder, "*.safetensors")) or glob.glob(
            os.path.join(folder, "pytorch_model*.bin")
        )
        size = sum(os.path.getsize(path) for path in files)
        return size > 0 and _host_memory_bytes()[1] > 1.5 * size + 2e9
    except Exception:
        return False


def _run_compressed_quantize(cmd, env, local_dir, out_dir, needs_calibration):
    """Run the export process. When the card is too full for it, at the start or later on, it runs once more on the CPU,
    given enough RAM. Calibration samples would take too long there, so those formats stay on the card."""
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
    """Export a device-agnostic torchao FP8 / INT8 "portable" checkpoint (no NVIDIA GPU needed). Merges LoRA to 16bit in a staging dir, then applies torchao weight-only quantization via `TorchAoConfig` into `save_directory + "-" + suffix`. No calibration, subprocess, or CUDA. `kind` is "fp8" (safetensors) or "int8" (.bin; torchao only whitelists float8 for safetensors)."""
    import tempfile

    from .import_fixes import require_torchao

    require_torchao(f'`save_method = "torchao_{kind}"`')

    if isinstance(tokenizer, (PreTrainedTokenizerBase, ProcessorMixin)):
        tokenizer = patch_saving_functions(tokenizer)
    if token is None:
        token = get_token()

    if not is_main_process:
        return None
    if _attached_mtp_head(model) is not None:
        # The reload below drops native MTP tensors (the reason the head is stitched at all).
        print(
            f"Unsloth: torchao {kind} exports do not carry the trained MTP head; use merged_16bit or "
            "GGUF to keep it."
        )

    source_tokenizer_class = _source_tokenizer_class(tokenizer, token = token)
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        AutoProcessor,
        TorchAoConfig,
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

    # Always merge into an isolated temp staging dir, never save_directory, so a co-selected 16-bit export there is not overwritten. The torchao output is the sibling "<save_directory>-<suffix>", or the repo id on a hub push.
    repo_id, work_tmp, model_restore = None, None, None
    if push_to_hub:
        work_tmp = tempfile.mkdtemp(prefix = ".unsloth-torchao-", dir = _temporary_merge_parent())
        repo_id = os.fspath(save_directory)
        staging = os.path.join(work_tmp, os.path.basename(repo_id.rstrip("/")) or "model")
        out_dir = staging + "-" + suffix
    else:
        base = os.fspath(save_directory).rstrip("/\\") or os.fspath(save_directory)
        out_dir = base + "-" + suffix
        # Beside the output as in the other torchao export, not in the temp folder: that is often in RAM.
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

        # Merge to 16bit at a staging dir, LoRA and base alike. The reload reads default weight filenames, so never write variant-named shards here.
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
        unsloth_generic_save(**merge_args)
        lora_factors = _lora_factors_for_rounding(model, work_tmp)

        # Detect VLM and reload class: a bare *ForConditionalGeneration also matches text seq2seq, so key off vision_config or a vision-named architecture only.
        is_vlm = False
        if hasattr(model, "config"):
            archs = getattr(model.config, "architectures", None) or []
            is_vlm = hasattr(model.config, "vision_config") or any(
                x.endswith("ForVisionText2Text") for x in archs
            )
        # trust_remote_code must reflect the approved load decision, not the staged config's auto_map, which an attacker can set on a built-in-loadable model to run unvetted code past the gate.
        model_trust = _loaded_via_remote_code(model)
        tok_trust = _loaded_via_remote_code(tokenizer)
        # Reload with the class matching the checkpoint: an image-text VLM class (with a fallback for Transformers lacking AutoModelForImageTextToText), the model's own class for encoder-decoder seq2seq, otherwise causal-LM.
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

        # Free the in-memory model's accelerator memory before reloading from disk, else it sits beside the copy and OOMs a device that fit the model once. Covers CUDA, XPU and multi-GPU dispatched shards, which a plain .to("cpu") cannot move.
        model_restore = _offload_model_for_quantize_subprocess(model)
        _collect_garbage(after = clean_gpu_cache)

        # Reload the staged 16bit checkpoint with torchao applied: bfloat16 is required, and device_map="auto" falls back to CPU, so this works on any hardware.
        print(f"Unsloth: Quantizing the merged model to torchao {kind}...")
        dtype_kw = {"torch_dtype": torch.bfloat16} if HAS_TORCH_DTYPE else {"dtype": torch.bfloat16}
        _reload_qconfig = TorchAoConfig(quant_type = quant_type)
        with sync_load_when_quantizing(_reload_qconfig, None):
            quantized_model = auto_model.from_pretrained(
                staging,
                device_map = "auto",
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

        quantized_model.save_pretrained(out_dir, safe_serialization = safe_serialization)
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

        if push_to_hub:
            print(f"Unsloth: Uploading torchao {kind} checkpoint to '{repo_id}' ...")
            api.upload_folder(
                folder_path = out_dir,
                repo_id = repo_id,
                repo_type = "model",
                commit_message = merge_kwargs.get("commit_message", None),
                commit_description = merge_kwargs.get("commit_description", None),
                create_pr = merge_kwargs.get("create_pr", False),
                revision = merge_kwargs.get("revision", None),
            )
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
    """Write and print the ExecuTorch export settings matching a phone-deployment QAT model."""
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
@_fsdp2_export_on_rank0("save_pretrained_torchao", gather_options = _torchao_gather_options)
def unsloth_save_pretrained_torchao(
    self,
    save_directory: Union[str, os.PathLike],
    tokenizer = None,
    torchao_config = None,
    push_to_hub: bool = False,
    token: Optional[Union[str, bool]] = None,
):
    """Save a torchao quantized model checkpoint. A model trained with `qat_scheme` may omit `torchao_config` and is quantized with its QAT scheme; any other model must be given one, and is quantized here.

    `save_directory`: local folder, or a hub id when `push_to_hub` is True.
    `torchao_config` (TorchAOBaseConfig): required for PTQ, optional for QAT. https://docs.pytorch.org/ao/main/api_ref_quantization.html#inference-apis-for-quantize
    """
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
        )

    if torchao_config is None and getattr(self._torchao_config, "_unsloth_builtin_recipe", False):
        # The PEFT path merges and writes the quantized copy to the "-torchao" sibling; the rest write in place.
        # Hub saves get the printed flags only.
        save_directory = str(save_directory)
        _write_executorch_export_config(
            qat_scheme,
            None if push_to_hub else (save_directory + "-torchao" if is_peft else save_directory),
            model_type = getattr(getattr(self, "config", None), "model_type", None),
        )

    _collect_garbage()


# quantization_type -> `optimum-cli export openvino` options. None and "fp16" still name a weight format: with none, optimum-intel int8-compresses every model over 1B parameters.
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
    """optimum-intel's own `export openvino` argument parser, or ImportError when OpenVINO export is not installed. Only argparse definitions are imported; torch and openvino stay out of this process."""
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
    """The `optimum-cli export openvino` options for this export: the quantization_type preset, overridden by any option passed as a keyword (group_size = 64 -> --group-size 64, True -> bare flag, False or None -> omitted). Checked with optimum-intel's parser so a bad option fails before the merge."""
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


# Prints the [min, max] transformers bounds optimum-intel's OpenVINO exporter declares for one architecture and task.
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
    """Why optimum-intel will refuse to export this architecture under the installed transformers, or None. It checks its per-architecture bounds only inside the export, after the 16bit merge is written (qwen2_vl, qwen3_vl and gemma3_text stop at transformers 5.0 in optimum-intel 2.2), so ask first, as the compressed export does for llm-compressor's ceiling. The probe runs in a child process because optimum's export registry loads the OpenVINO runtime; any failure defers to the export."""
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
    """Merge to 16bit in a staging directory, then convert it with `optimum-cli export openvino` in a separate process. Exporting in this process cannot work: optimum-intel traces the reloaded checkpoint through transformers classes whose forwards Unsloth has already patched (Llama's reads `self.max_seq_length`, which only Unsloth-loaded instances carry), so every trace fails. The CLI also converts the tokenizer to openvino_tokenizer.xml, which openvino_genai pipelines need."""
    import tempfile

    if isinstance(tokenizer, (PreTrainedTokenizerBase, ProcessorMixin)):
        tokenizer = patch_saving_functions(tokenizer)
    token = _clean_save_token(token)
    if token is None or token is True:
        token = get_token()

    if not is_main_process:
        return None

    # Everything that can reject the request runs before the merge, which writes a full 16bit checkpoint. optimum-cli takes one --trust-remote-code for the model and tokenizer loads together, so it follows the model's approved load decision, as the GGUF-LoRA converter does: a custom tokenizer alone must not let the reload run a built-in-loaded model's unvetted auto_map code.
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
    # optimum-cli cannot infer the task from a local directory. Same VLM test as the torchao and compressed exports: a bare *ForConditionalGeneration also matches text seq2seq.
    config = getattr(model, "config", None)
    archs = getattr(config, "architectures", None) or []
    is_vlm = hasattr(config, "vision_config") or any(
        x.endswith("ForVisionText2Text") for x in archs
    )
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
        # Stage beside the destination, not in TMPDIR: /tmp is often a RAM-backed tmpfs, and the staging merge holds 2 bytes per parameter.
        os.makedirs(os.path.dirname(final_dir), exist_ok = True)
        work_tmp = tempfile.mkdtemp(prefix = ".unsloth-openvino-", dir = os.path.dirname(final_dir))
    staging = os.path.join(work_tmp, "merged_16bit")

    try:
        # Validate Hub access before the merge; create_repo is idempotent.
        api = None
        if push_to_hub:
            from unsloth.models.quantized_base_export import refuse_packed_merge

            refuse_packed_merge(model, "merged_16bit", token)
            api = HfApi(token = token)
            api.create_repo(repo_id = repo_id, repo_type = "model", private = private, exist_ok = True)
            _refuse_private_push_to_public_repo(repo_id, private, api = api)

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

        # Run the CLI module under this interpreter; it never imports Unsloth, so the trace sees stock transformers. It only reads the local staging checkpoint, so it gets no Hub credential.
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
            api.upload_folder(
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
    """Save the model in OpenVINO IR format for OpenVINO Runtime, optimum-intel and openvino_genai on Intel CPUs, GPUs and NPUs. LoRA adapters are merged into a 16bit copy first, which `optimum-cli export openvino` converts in a separate process. Needs `pip install 'optimum[openvino]'`.

    Parameters:
    - save_directory: Local output directory, or a Hugging Face Hub repo id when push_to_hub=True.
    - tokenizer: Tokenizer or processor to export alongside the model; openvino_genai needs it.
    - quantization_type: "int4" (symmetric, group size 128), "int8" (symmetric), or None / "fp16" for unquantized 16bit weights (a bfloat16 merge stays bfloat16).
    - push_to_hub, token, private: Upload the export to the Hub instead of keeping it locally. commit_message, commit_description, create_pr and revision are also accepted.
    - is_main_process: Only the main process exports under multi-GPU / DDP.
    - **kwargs: Other `optimum-cli export openvino` options, with underscores for dashes, e.g. group_size = 64, ratio = 0.8, sym = False, awq = True, dataset = "wikitext2". They override the quantization_type preset.
    """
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
    """Export the model to OpenVINO IR format and push it to the Hugging Face Hub. Takes the same options as save_pretrained_openvino."""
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
    """Picklable `types.MethodType`: a bound method pickles as getattr(obj, func.__name__), which no
    tokenizer has. Unpickled it becomes the class's own method (or None), so readers need no Unsloth."""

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
        import copy
        return type(self)(self.__func__, copy.deepcopy(self.__self__, memo), self._unsloth_name)


def _bind_saving_method(func, obj, name):
    import types
    if isinstance(obj, (PreTrainedTokenizerBase, ProcessorMixin)):
        return _TokenizerBoundMethod(func, obj, name)
    return types.MethodType(func, obj)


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
    # Forward only what the caller set: MistralCommonBackend (Voxtral, tekken checkpoints) rejects these even as None.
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
    # Under FSDP2 every rank calls push_to_hub: the shards are gathered and rank 0 uploads. Inside,
    # the wrapped save_pretrained sees the gather already active and writes directly.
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
        """`safe_serialization = None` means the safetensors default, not a pickle.

        `model.save_pretrained(..., safe_serialization = None)` is the remedy the
        troubleshooting docs give for a `.bin` checkpoint, and it is the one call Unsloth
        did not wrap, so `None` reached peft, which read it as falsy and wrote
        `adapter_model.bin`: the advice produced the file it exists to avoid
        (unsloth#1792). Only that one value is rewritten, so an explicit
        `safe_serialization = False` still writes a pickle and every other argument is
        forwarded untouched.

        Positional too, because `PeftModel.save_pretrained` takes `safe_serialization` as
        its SECOND positional parameter, so `model.save_pretrained(directory, None)` is a
        supported spelling of the same request. Which position that is cannot be assumed:
        `PreTrainedModel.save_pretrained`'s second parameter is `is_main_process`, and
        rewriting that would be a different bug. So the value is located by binding the
        ORIGINAL callable's own signature, and a signature that cannot be read or bound
        leaves the call exactly as it arrived.
        """
        import inspect

        original = self.original_model_save_pretrained
        # Adapter saves never write base weights; full saves also need fused 4-bit experts' quant state.
        if isinstance(self, PeftModel):
            quant_state = nullcontext()
            warn_expert_lora_servers(self)
        else:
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
            model.original_save_pretrained = model.save_pretrained
            model.save_pretrained = _bind_saving_method(
                unsloth_tokenizer_save_pretrained, model, "save_pretrained"
            )
    # Never into a tokenizer's own .tokenizer: MistralCommonBackend's is a raw mistral_common object.
    elif getattr(model, "tokenizer", None) is not None:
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
            original_model.original_push_to_hub = original_model.push_to_hub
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
        # Only ever replace our own shim; anything else is left exactly as it is.
        if getattr(getattr(_module, _deferred_name, None), "_unsloth_deferred_shim", False):
            setattr(_module, _deferred_name, globals()[_deferred_name])
