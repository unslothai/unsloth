# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""On-the-fly low-bit loads from a 16-bit checkpoint, selected by string load_in_4bit / load_in_8bit flags."""

import contextlib
import contextvars
import copy
import functools
import glob
import hashlib
import inspect
import json
import os
import types
import uuid

import torch

__all__ = [
    "FP4_ONTHEFLY_FORMATS",
    "normalize_lowbit_flags",
    "onthefly_lowbit_load",
    "onthefly_fp4_loading",
    "onthefly_fp4_stats",
    "onthefly_fp4_active",
    "onthefly_fp4_planner_inputs",
    "onthefly_fp4_block_swap_planner",
    "experts_packed_while_loading",
    "no_expert_packing",
]


def _is_rocm_torch():
    # Inlined: this module also loads standalone (tests). Mirrors rocm_build.is_rocm_torch (+rocm tag fallback).
    if getattr(torch.version, "hip", None):
        return True
    version = torch.__version__
    if type(version) is not str:
        version = getattr(torch.version, "__version__", None)
    if type(version) is not str:
        version = str(version or "")
    return "rocm" in version.lower()


FP4_ONTHEFLY_FORMATS = ("nvfp4", "mxfp4")
_NF4_NAMES = ("nf4", "bnb", "bnb_nf4", "bitsandbytes")
_FP8_NAMES = {
    "fp8": True,
    "fp8_row": True,
    "fp8_rowwise": True,
    "fp8_block": "block",
    "fp8_blockwise": "block",
}
_INT8_NAMES = ("int8", "int8_rotated", "rotated_int8", "int8_lora")
_BNB8_NAMES = ("bnb", "bnb_int8", "bnb_8bit", "bitsandbytes", "llm.int8", "llm_int8")
# int8_lora_rotated gate values (precision/recipes.py) for which load_in_8bit = True picks the int8 base.
_INT8_AUTO_GATES = ("explicit", "named")
AUTO_8BIT_ENV = "UNSLOTH_LOAD_IN_8BIT_AUTO"
_CONFIG_OPTIONS = ("cache_dir", "local_files_only", "subfolder", "proxies")
_AUTO_NOTICE = []
_GROUP = {"nvfp4": 16, "mxfp4": 32}
# Kill switch: 0 loads 16 bit and keeps it (no FP4 layers), to bisect a model against the 16-bit run.
ONTHEFLY_ENV = "UNSLOTH_ONTHEFLY_FP4"
EXPERTS_ENV = "UNSLOTH_MOE_EXPERTS_QUANTIZE"
_ASYNC_ENV = "HF_DEACTIVATE_ASYNC_LOAD"  # transformers 5: load parameters on the main thread

# Devices whose weights are quantized (the W4A16 kernels run there); others stay 16 bit.
_QUANT_DEVICES = ("cuda", "xpu")

_ACTIVE = contextvars.ContextVar("unsloth_onthefly_fp4", default = None)
_EXPERTS_LOADING = contextvars.ContextVar("unsloth_experts_packed_while_loading", default = None)
# Set while a load that settled on bitsandbytes 8-bit runs, so nested from_pretrained calls do not re-decide.
_BNB8_KEPT = contextvars.ContextVar("unsloth_bnb8_kept", default = False)
# Set while transformers 5 finalizes a load: weights it has yet to initialize stay dense until _finalize.
_DEFER = contextvars.ContextVar("unsloth_onthefly_fp4_defer", default = False)
_STATS = {
    "linear": 0,
    "experts": 0,
    "skipped": 0,
    "late": 0,
    "cache_hits": 0,
    "cache_misses": 0,
    "cache_writes": 0,
    "cache_stale": 0,
}


def onthefly_fp4_active():
    state = _ACTIVE.get()
    return state.get("fmt") if isinstance(state, dict) else None


def onthefly_fp4_stats(reset = False):
    out = dict(_STATS)
    if reset:
        for k in _STATS:
            _STATS[k] = 0
    return out


@contextlib.contextmanager
def experts_packed_while_loading(load_in_fp8 = False, full_finetuning = False):
    if (load_in_fp8 in (False, None) and not os.environ.get(EXPERTS_ENV, "").strip()) or not (
        _install_hooks()
    ):
        yield None
        return
    state = {"load_in_fp8": load_in_fp8, "full_finetuning": full_finetuning, "count": 0}
    token = _EXPERTS_LOADING.set(state)
    try:
        yield state
    finally:
        _EXPERTS_LOADING.reset(token)


@contextlib.contextmanager
def no_expert_packing():
    token = _EXPERTS_LOADING.set(None)
    try:
        yield
    finally:
        _EXPERTS_LOADING.reset(token)


def packed_experts_of_this_load():
    """(stacks packed by the running load, their format), counted once."""
    state = _EXPERTS_LOADING.get() or {}
    return state.pop("count", 0), state.get("format")


def _experts_format_while_loading(model):
    state = _EXPERTS_LOADING.get()
    if state is None or _ACTIVE.get() is not None:
        return None
    from .packed_expert_loader import experts_format_while_loading

    return experts_format_while_loading(model, state["load_in_fp8"], state["full_finetuning"])


def _norm(value):
    return str(value).strip().lower().replace("-", "_")


def normalize_lowbit_flags(
    load_in_4bit,
    load_in_8bit,
    load_in_fp8 = False,
    full_finetuning = False,
):
    """Resolves string spellings; an unknown string raises instead of turning on bitsandbytes."""
    fmt = None
    if isinstance(load_in_4bit, str):
        name = _norm(load_in_4bit)
        if name in FP4_ONTHEFLY_FORMATS:
            fmt = name
            load_in_4bit = False
        elif name in _NF4_NAMES:
            load_in_4bit = True
        else:
            raise ValueError(
                f"Unsloth: load_in_4bit = {load_in_4bit!r} is not supported. Use True (bitsandbytes NF4), "
                "'nvfp4' or 'mxfp4' (W4A16 quantized on the fly from a 16-bit checkpoint)."
            )
        if fmt is not None and full_finetuning:
            raise ValueError(
                f"Unsloth: load_in_4bit = '{fmt}' is a frozen W4A16 base for LoRA; it cannot be full finetuned. "
                "Use full_finetuning = False, or load_in_16bit = True to full finetune."
            )
    if isinstance(load_in_8bit, str):
        name = _norm(load_in_8bit)
        if name in _BNB8_NAMES:
            return load_in_4bit, True, load_in_fp8, fmt
        if name in _INT8_NAMES:
            # A 16-bit load; from_pretrained's wrapper adds float8_training = "int8_lora" (resolve_int8_8bit).
            return load_in_4bit, False, load_in_fp8, fmt
        if name not in _FP8_NAMES:
            raise ValueError(
                f"Unsloth: load_in_8bit = {load_in_8bit!r} is not supported. Use True, 'bnb' (bitsandbytes "
                "8-bit), 'int8' (rotated int8 LoRA base), 'fp8' (= load_in_fp8 = True) or 'fp8_block' "
                "(= load_in_fp8 = 'block')."
            )
        mode = _FP8_NAMES[name]
        if load_in_fp8 not in (False, None) and load_in_fp8 != mode:
            raise ValueError(
                f"Unsloth: load_in_8bit = {load_in_8bit!r} conflicts with load_in_fp8 = {load_in_fp8!r}."
            )
        load_in_8bit = False
        load_in_fp8 = mode
    return load_in_4bit, load_in_8bit, load_in_fp8, fmt


def _truthy_env(name, default = True):
    raw = os.environ.get(name, None)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() not in ("0", "false", "off", "no", "none")


def _auto_target_device(arguments):
    """device_map's single GPU, resolved as the float8_training recipe check does; else the current device."""
    index = None
    try:
        from .float8_training import _target_cuda_index
        index = _target_cuda_index(arguments.get("device_map", None))
    except Exception:
        index = None
    return torch.device("cuda") if index is None else torch.device("cuda", index)


def _int8_auto_device_reason(device = None):
    if not torch.cuda.is_available() or _is_rocm_torch():
        return "not an NVIDIA GPU"
    device = torch.device("cuda") if device is None else torch.device(device)
    try:
        capability = tuple(torch.cuda.get_device_capability(device))
    except Exception:
        return "no CUDA device"
    try:
        from ..precision import get_recipe
        from ..precision.hardware import gpu_class

        gpu = gpu_class(capability)
        status = get_recipe("int8_lora_rotated").gate(gpu).status
    except Exception as exc:
        return f"the int8 recipe gate could not be read ({type(exc).__name__})"
    if status not in _INT8_AUTO_GATES:
        return f"the int8 LoRA base is {status} on {gpu} (compute capability {capability[0]}.{capability[1]})"
    try:
        from ..kernels import int8_lora
    except Exception as exc:
        return f"the int8 kernels do not import ({type(exc).__name__})"
    return int8_lora.int8_lora_supported(device)


def _text_hidden_size(config):
    for cfg in (getattr(config, "text_config", None), config):
        hidden = getattr(cfg, "hidden_size", None)
        if isinstance(hidden, int):
            return hidden
    return None


def _int8_auto_config_reason(
    arguments,
    extra,
    check_hidden = True,
):
    """Read the checkpoint's config (as from_pretrained will): pre-quantized or narrow models keep bitsandbytes."""
    name = arguments.get("model_name", None)
    if (
        not isinstance(name, str)
        or extra.get("gguf_file")
        or extra.get("quantization_config") is not None
    ):
        return "not a plain 16-bit checkpoint"
    # The loader's offline rule: offline when asked, else online with one offline retry.
    options = {k: extra[k] for k in _CONFIG_OPTIONS if extra.get(k, None) is not None}
    try:
        from transformers import AutoConfig
        from .loader_utils import _force_hf_offline, _get_effective_local_files_only
        offline = bool(_get_effective_local_files_only(dict(extra)))
    except Exception:
        return "its config could not be read"

    def read(force_offline):
        kwargs = dict(options, local_files_only = True) if force_offline else options
        with _force_hf_offline() if force_offline else contextlib.nullcontext():
            return AutoConfig.from_pretrained(
                name,
                token = arguments.get("token", None),
                revision = arguments.get("revision", None),
                trust_remote_code = bool(arguments.get("trust_remote_code", False)),
                **kwargs,
            )

    try:
        config = read(offline)
    except Exception:
        if offline:
            return "its config could not be read"
        try:
            config = read(True)
        except Exception:
            return "its config could not be read"
    from .modelopt_fp8 import attach_hf_quant_config

    if getattr(config, "quantization_config", None) is not None or attach_hf_quant_config(
        config,
        token = arguments.get("token", None),
        model_name = name,
        revision = arguments.get("revision", None),
        hub_kwargs = dict(options, local_files_only = True) if offline else options,
    ):
        return "the checkpoint is pre-quantized"
    try:
        # FastModel routes text-diffusion models to FastDiffusionModel, which has no int8 / fp8 LoRA base.
        from .diffusion import is_diffusion_model_type
        from .diffusion_profiles import resolve_diffusion_profile
        if (
            is_diffusion_model_type(_model_types(config))
            or resolve_diffusion_profile(config) is not None
        ):
            return "a text-diffusion model"
    except Exception:
        return "its model family could not be checked"
    if not check_hidden:
        return None
    hidden = _text_hidden_size(config)
    try:
        from ..kernels.int8_lora import MIN_HIDDEN
    except Exception:
        MIN_HIDDEN = 2048
    if hidden is None or hidden < MIN_HIDDEN:
        return f"hidden size {hidden} is below {MIN_HIDDEN}"
    return None


def _explicit_4bit(arguments):
    """The load_in_4bit = True default is not a request; unknown strings count and are rejected later."""
    if "load_in_4bit" not in arguments:
        return False
    value = arguments["load_in_4bit"]
    return value is True or (isinstance(value, str) and value.strip() != "")


def _int8_auto_reason(arguments, extra):
    """None when load_in_8bit = True should run the rotated int8 base, else why bitsandbytes stays."""
    common = _auto_8bit_common_reason(arguments, extra)
    if common is not None:
        return common
    device = _auto_target_device(arguments)
    return (
        _int8_auto_device_reason(device)
        or _int8_auto_config_reason(arguments, extra)
        or _int8_auto_memory_reason(arguments, extra, device)
    )


def _fp8_fallback_reason(arguments, extra):
    """None when load_in_8bit = True can load fp8 (load_in_fp8 = True, row-wise) in place of a missing bitsandbytes."""
    common = _auto_8bit_common_reason(arguments, extra)
    if common is not None:
        return common
    device = _auto_target_device(arguments)
    return (
        _fp8_fallback_device_reason(device)
        or _int8_auto_config_reason(arguments, extra, check_hidden = False)
        or _int8_auto_memory_reason(arguments, extra, device)
    )


def _fp8_fallback_device_reason(device = None):
    """Checks the frozen_fp8_rowwise gate, the load_in_fp8 loader's requirements and a working row-wise _scaled_mm."""
    if not torch.cuda.is_available() or _is_rocm_torch() or not torch.version.cuda:
        return "not an NVIDIA CUDA GPU"
    device = torch.device("cuda") if device is None else torch.device(device)
    try:
        capability = tuple(torch.cuda.get_device_capability(device))
        from ..precision import get_recipe
        from ..precision.hardware import gpu_class

        gpu = gpu_class(capability)
        status = get_recipe("frozen_fp8_rowwise").gate(gpu).status
    except Exception as exc:
        return f"the fp8 recipe gate could not be read ({type(exc).__name__})"
    if status in ("refused", "planned"):
        return f"fp8 is {status} on {gpu}"
    if capability < (9, 0):
        return "on-the-fly load_in_fp8 needs compute capability 9.0+"
    try:
        import importlib.util
        from unsloth_zoo.utils import Version

        if Version(torch.__version__) < Version("2.9.0"):
            return "on-the-fly load_in_fp8 needs torch 2.9.0+"
        if importlib.util.find_spec("torchao") is None:
            return "on-the-fly load_in_fp8 needs torchao"
        import torchao

        if Version(torchao.__version__) < Version("0.15.0"):
            return "on-the-fly load_in_fp8 needs torchao 0.15.0+"
        from ..kernels.fp8_lora import rowwise_supported

        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if not rowwise_supported(device):
            return "this torch build has no row-wise fp8 _scaled_mm"
    except Exception as exc:
        return f"fp8 support could not be checked ({type(exc).__name__})"
    return None


def _bnb8_unavailable_reason():
    """Uses the same probe as unsloth/bnb_shim."""
    try:
        from .. import bnb_shim
    except Exception:
        return None
    try:
        if bnb_shim.is_shim():
            return bnb_shim._STATE.get("reason") or "Unsloth's bitsandbytes stand-in is active"
        if not bnb_shim._real_installed():
            return "it is not installed"
        if bnb_shim._real_unusable():
            return "its native library cannot load on this GPU"
    except Exception:
        return None
    return None


def _stand_in_int8(question):
    """The stand-in's own LLM.int8 layers load any model on any GPU. question: int8_layers_first or int8_layers_enabled."""
    try:
        from .. import bnb_shim
        return bnb_shim.is_shim() and getattr(bnb_shim, question)()
    except Exception:
        return False


def _auto_8bit_common_reason(arguments, extra):
    """Why load_in_8bit = True must stay bitsandbytes whatever the GPU: not LoRA on a 16-bit load."""
    if not _truthy_env(AUTO_8BIT_ENV):
        return f"{AUTO_8BIT_ENV}=0"
    if arguments.get("full_finetuning", False):
        return "full finetuning"
    if arguments.get("fast_inference", False):
        return "fast_inference"
    if arguments.get("qat_scheme", None) is not None:
        return "qat_scheme"
    if arguments.get("load_in_fp8", False) not in (False, None):
        return "load_in_fp8"
    if _explicit_4bit(arguments):
        return f"load_in_4bit = {arguments['load_in_4bit']!r}"
    if arguments.get("load_in_16bit", False):
        return "load_in_16bit"
    if extra.get("float8_training", None) not in (None, False):
        return "float8_training"
    if extra.get("gguf_packed", False) and extra.get("gguf_file", None):
        return "gguf_packed"
    try:
        from ..precision.hardware import dtype_tag
    except Exception:
        dtype_tag = None
    dtype = arguments.get("dtype", None)
    if dtype is not None and (dtype_tag is None or dtype_tag(dtype) not in ("bf16", "fp16")):
        return f"dtype {dtype}"
    try:
        from .float8_training import _parallel_layout_requested
        if _parallel_layout_requested():
            return "tensor / pipeline / expert parallel"
    except Exception:
        pass
    return None


# The int8 base quantizes at get_peft_model, so the load itself stages the whole model in 16 bit on the GPU.
_AUTO_16BIT_FREE_FRACTION = 0.85


def _checkpoint_16bit_bytes(arguments, extra):
    import glob
    import json

    name = arguments["model_name"]
    revision = arguments.get("revision", None)
    if os.path.isdir(name):
        index = os.path.join(name, "model.safetensors.index.json")
        if os.path.isfile(index):
            with open(index, encoding = "utf-8") as f:
                total = json.load(f).get("metadata", {}).get("total_size")
            return int(total) if total else None
        files = glob.glob(os.path.join(name, "*.safetensors"))
        return sum(os.path.getsize(f) for f in files) or None
    try:
        from .loader_utils import _get_effective_local_files_only
        offline = bool(_get_effective_local_files_only(dict(extra)))
    except Exception:
        offline = True
    if not offline:
        try:
            from huggingface_hub import get_safetensors_metadata
            meta = get_safetensors_metadata(
                name, revision = revision, token = arguments.get("token", None)
            )
            return 2 * sum(meta.parameter_count.values())
        except Exception:
            pass
    try:
        from huggingface_hub import try_to_load_from_cache

        cache_dir = extra.get("cache_dir", None)
        index = try_to_load_from_cache(
            name, "model.safetensors.index.json", cache_dir = cache_dir, revision = revision
        )
        if isinstance(index, str):
            with open(index, encoding = "utf-8") as f:
                total = json.load(f).get("metadata", {}).get("total_size")
            return int(total) if total else None
        single = try_to_load_from_cache(
            name, "model.safetensors", cache_dir = cache_dir, revision = revision
        )
        if isinstance(single, str):
            return os.path.getsize(single)
    except Exception:
        pass
    return None


def _int8_auto_memory_reason(
    arguments,
    extra,
    device = None,
):
    """bitsandbytes quantizes while loading; the int8 base needs the 16-bit model on the target GPU first."""
    size = _checkpoint_16bit_bytes(arguments, extra)
    if size is None:
        return "the checkpoint size is unknown"
    try:
        from ._utils import capped_cuda_free_bytes

        # Card-wide free ignores set_per_process_memory_fraction; the allocator OOMs at the cap.
        free = capped_cuda_free_bytes(device)
    except Exception:
        return "free GPU memory is unknown"
    if size > _AUTO_16BIT_FREE_FRACTION * free:
        return f"the 16-bit load ({size / 2**30:.1f} GB) does not fit in free GPU memory ({free / 2**30:.1f} GB)"
    return None


def resolve_int8_8bit(
    arguments,
    var_keyword = "kwargs",
    auto = True,
):
    """Edits `arguments` in place; returns 'int8', 'fp8' or 'bnb' (True stays bitsandbytes), else None."""
    l8 = arguments.get("load_in_8bit", None)
    if isinstance(l8, str) and _norm(l8) in _INT8_NAMES:
        explicit = True
    elif l8 is True:
        explicit = False
    else:
        return None
    extra = arguments.get(var_keyword, None)
    extra = extra if isinstance(extra, dict) else {}
    if explicit:
        if arguments.get("full_finetuning", False):
            raise ValueError(
                "Unsloth: load_in_8bit = 'int8' is a frozen rotated int8 base for LoRA; it cannot be full "
                "finetuned. Use full_finetuning = False, or load_in_16bit = True to full finetune."
            )
        if arguments.get("fast_inference", False):
            raise NotImplementedError(
                "Unsloth: load_in_8bit = 'int8' does not support fast_inference = True (vLLM) yet."
            )
        if _explicit_4bit(arguments):
            raise ValueError(
                f"Unsloth: load_in_8bit = 'int8' conflicts with load_in_4bit = {arguments['load_in_4bit']!r}."
            )
        if arguments.get("load_in_fp8", False) not in (False, None):
            raise ValueError(
                f"Unsloth: load_in_8bit = 'int8' conflicts with load_in_fp8 = {arguments['load_in_fp8']!r}."
            )
        f8 = extra.get("float8_training", None)
        if f8 not in (None, False) and not (
            isinstance(f8, str) and _norm(f8) in ("int8_lora", "int8_lora_rotated")
        ):
            raise ValueError(
                f"Unsloth: load_in_8bit = 'int8' conflicts with float8_training = {f8!r}."
            )
    else:
        if not auto:
            return "bnb"
        why = _int8_auto_reason(arguments, extra)
        if why is not None:
            missing = _bnb8_unavailable_reason()
            if (
                missing is None
                or _stand_in_int8("int8_layers_first")
                or _auto_8bit_common_reason(arguments, extra) is not None
            ):
                return "bnb"
            return _bnb8_missing_fallback(arguments, extra, missing, why)
    arguments["load_in_8bit"] = False
    arguments["load_in_4bit"] = False
    extra = dict(extra)
    extra["float8_training"] = "int8_lora"
    arguments[var_keyword] = extra
    if not explicit and "int8" not in _AUTO_NOTICE:
        _AUTO_NOTICE.append("int8")
        print(
            "Unsloth: load_in_8bit = True runs the rotated int8 LoRA base on this GPU (faster than bitsandbytes "
            "8-bit, same eval loss; the 16-bit master stays in host RAM). Pass load_in_8bit = 'bnb' for "
            f"bitsandbytes LLM.int8, or set {AUTO_8BIT_ENV}=0."
        )
    return "int8"


def _bnb8_missing_fallback(arguments, extra, missing, int8_why):
    fp8_why = _fp8_fallback_reason(arguments, extra)
    if fp8_why is None:
        arguments["load_in_8bit"] = False
        arguments["load_in_4bit"] = False
        arguments["load_in_fp8"] = True
        message = (
            f"Unsloth: bitsandbytes is unavailable ({missing}), so load_in_8bit = True loads an fp8 base instead "
            f"(load_in_fp8 = True, row-wise; the rotated int8 base is not used here: {int8_why}). Install "
            "bitsandbytes for LLM.int8."
        )
        decision = "fp8"
    elif _stand_in_int8("int8_layers_enabled"):
        return "bnb"
    else:
        message = (
            f"Unsloth: bitsandbytes is unavailable ({missing}), and load_in_8bit = True has no 8-bit fallback "
            f"here: fp8 ({fp8_why}), the rotated int8 base ({int8_why})."
        )
        decision = "bnb"
    if message not in _AUTO_NOTICE:
        _AUTO_NOTICE.append(message)
        print(message)
    return decision


def _note_16bit_experts(loaded, load_in_8bit):
    """8-bit bases convert Linear layers only: say so when a MoE model keeps its fused experts in 16 bit."""
    model = loaded[0] if isinstance(loaded, tuple) and loaded else loaded
    if not isinstance(model, torch.nn.Module):
        return
    from .packed_expert_loader import experts_in_16bit_note

    note = experts_in_16bit_note(model, f"load_in_8bit = {load_in_8bit!r}")
    if note is not None:
        print(note)


def onthefly_lowbit_load(fn):
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn
    var_kw = next(
        (p.name for p in signature.parameters.values() if p.kind is inspect.Parameter.VAR_KEYWORD),
        None,
    )

    var_keyword = next(
        (p.name for p in signature.parameters.values() if p.kind is inspect.Parameter.VAR_KEYWORD),
        None,
    )

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            bound = signature.bind_partial(*args, **kwargs)
        except TypeError:
            return fn(*args, **kwargs)
        arguments = bound.arguments
        l8 = arguments.get("load_in_8bit", None)
        keep_bnb = isinstance(l8, str) and _norm(l8) in _BNB8_NAMES
        decision = None
        if l8 is True and "load_in_4bit" not in arguments:
            # load_in_4bit defaults to True, which the loader refuses next to 8-bit.
            arguments["load_in_4bit"] = False
            args, kwargs = bound.args, bound.kwargs
        if var_keyword is not None:
            # A nested load (FastLanguageModel delegating to FastModel) keeps the outer call's bitsandbytes pick.
            decision = resolve_int8_8bit(arguments, var_keyword, auto = not _BNB8_KEPT.get())
            if decision in ("int8", "fp8"):
                args, kwargs = bound.args, bound.kwargs
        if not (keep_bnb or decision == "bnb"):
            out = _load(args, kwargs, bound, arguments, keep_bnb)
            if decision == "int8":
                _note_16bit_experts(out, l8)
            return out
        nested = _BNB8_KEPT.get()
        token = _BNB8_KEPT.set(True)
        try:
            out = _load(args, kwargs, bound, arguments, keep_bnb)
        finally:
            _BNB8_KEPT.reset(token)
        if not nested and not arguments.get("full_finetuning", False):
            _note_16bit_experts(out, l8)
        return out

    def _pack_experts(args, kwargs, arguments):
        if arguments.get("fast_inference", False):
            return fn(*args, **kwargs)
        with experts_packed_while_loading(
            arguments.get("load_in_fp8", False), bool(arguments.get("full_finetuning", False))
        ):
            return fn(*args, **kwargs)

    def _load(
        args,
        kwargs,
        bound,
        arguments,
        keep_bnb = False,
    ):
        l4 = arguments.get("load_in_4bit", None)
        l8 = arguments.get("load_in_8bit", None)
        if not isinstance(l4, str) and not isinstance(l8, str):
            return _pack_experts(args, kwargs, arguments)
        explicit_4bit = "load_in_4bit" in arguments
        l4, l8, fp8, fmt = normalize_lowbit_flags(
            True if l4 is None else l4,
            False if l8 is None else l8,
            arguments.get("load_in_fp8", False),
            bool(arguments.get("full_finetuning", False)),
        )
        if fmt is not None and arguments.get("fast_inference", False):
            raise NotImplementedError(
                f"Unsloth: load_in_4bit = '{fmt}' does not support fast_inference = True (vLLM) yet."
            )
        if fmt is not None:
            # load_in_4bit is False from here on, so the loader's own conflict checks no longer see the FP4 request.
            extra = arguments.get(var_kw) or {} if var_kw else {}

            def given(name, default):
                return arguments[name] if name in arguments else extra.get(name, default)

            others = [
                name
                for name, on in (
                    ("load_in_8bit", l8),
                    ("load_in_16bit", given("load_in_16bit", False)),
                    ("load_in_fp8", fp8 not in (False, None)),
                    ("float8_training", given("float8_training", None) not in (None, False)),
                )
                if on
            ]
            if others:
                raise ValueError(
                    f"Unsloth: load_in_4bit = '{fmt}' cannot be combined with {', '.join(others)}: pick one "
                    "precision for the base weights."
                )
        arguments["load_in_4bit"] = l4
        arguments["load_in_8bit"] = l8
        if fp8 is not False:
            arguments["load_in_fp8"] = fp8
        if (fp8 is not False or keep_bnb) and not explicit_4bit:
            # load_in_4bit defaults to True: fp8 / bitsandbytes asked through a load_in_8bit string replaces it.
            arguments["load_in_4bit"] = False
        if fmt is None:
            return _pack_experts(bound.args, bound.kwargs, arguments)
        with onthefly_fp4_loading(fmt):
            return fn(*bound.args, **bound.kwargs)

    return wrapper


# ---- the load hook ------------------------------------------------------------------------------------------


def _skip_names():
    try:
        from unsloth_zoo.peft_utils import SKIP_QUANTIZATION_MODULES
        names = list(SKIP_QUANTIZATION_MODULES)
    except Exception:
        names = ["lm_head", "multi_modal_projector", "router", "mlp.gate", "vision_tower", "visual"]
    return names


def _model_types(config):
    seen, out, stack = set(), [], [config]
    while stack:
        c = stack.pop()
        if c is None or id(c) in seen:
            continue
        seen.add(id(c))
        mt = getattr(c, "model_type", None)
        if isinstance(mt, str):
            out.append(mt)
        for key in (
            "text_config",
            "vision_config",
            "audio_config",
            "language_config",
            "llm_config",
        ):
            stack.append(getattr(c, key, None))
    return out


def _architecture_skips(config):
    # The per-architecture extras NF4 keeps 16 bit (layers whose kernels read `.weight` as a dense matrix).
    model_types = _model_types(config)
    skip = ["out_proj"] if "falcon_h1" in model_types else []
    if "falcon_mamba" in model_types:
        # Its forward computes `self.dt_proj.weight @ x`; the layer is small.
        skip.append("dt_proj")
    try:
        from unsloth.models.vision import _architecture_skip_modules
        skip += list(_architecture_skip_modules(model_types))
    except Exception:
        pass
    return skip


def _name_skipped(name, skip):
    # A skip key matches whole dotted components ("mlp.gate" skips `layers.0.mlp.gate`, not `mlp.gate_proj`).
    dotted = "." + name + "."
    return any(("." + key + ".") in dotted for key in skip)


def _structural_skips(model):
    found = set()
    try:
        from unsloth.precision import selectors
    except Exception:
        return found
    for finder in (selectors.find_output_heads, selectors.find_routers, selectors.find_embeddings):
        try:
            found.update(finder(model))
        except Exception:
            pass
    return found


def _experts_format(fmt):
    raw = os.environ.get(EXPERTS_ENV, None)
    if raw is None or raw.strip() == "":
        return fmt
    value = raw.strip().lower()
    if value in ("0", "off", "false", "none", "no"):
        return None
    return value


class _PendingFP4Linear(torch.nn.Linear):
    """Linear whose weight is quantized the moment the loader assigns it (setattr / load_state_dict(assign))."""

    def __setattr__(self, name, value):
        if (
            name == "weight"
            and isinstance(value, torch.Tensor)
            and value.device.type in _QUANT_DEVICES
            and value.is_floating_point()
            and tuple(value.shape) == (self.out_features, self.in_features)
            and "weight_packed" not in self._parameters
            and not _DEFER.get()
        ):
            _quantize_linear_(self, value)
            return
        super().__setattr__(name, value)


def _quantize_linear_(module, weight):
    from unsloth.kernels.fp4_quantize import fp4_quantize_weight

    fmt = module.__dict__["_unsloth_onthefly_fmt"]
    dtype = weight.dtype if weight.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    cache = module.__dict__.get("_unsloth_fp4_cache")
    name = module.__dict__.get("_unsloth_onthefly_name")
    with torch.no_grad():
        hit = cache.get(name, weight) if cache is not None and name is not None else None
        if hit is not None:
            packed, scale, global_scale = hit
        else:
            packed, scale, global_scale = fp4_quantize_weight(weight.detach(), fmt)
            if cache is not None and name is not None:
                cache.put(name, weight, packed, scale, global_scale)
    params = module._parameters
    for key, value in (
        ("weight_packed", packed),
        ("weight_scale", scale),
        ("weight_global_scale", global_scale),
    ):
        p = torch.nn.Parameter(value, requires_grad = False)
        p._is_hf_initialized = True
        params[key] = p
    # The loader still reads `weight` (shape checks, init flags) until the load ends: a 0-element stand-in.
    stand_in = torch.nn.Parameter(
        torch.empty(0, dtype = dtype, device = weight.device), requires_grad = False
    )
    stand_in._is_hf_initialized = True
    params["weight"] = stand_in
    module.__dict__["_unsloth_nvfp4_dtype"] = dtype
    del weight


def _experts_pending_class(cls):
    cached = _EXPERT_CLASSES.get(cls)
    if cached is not None:
        return cached

    def __setattr__(self, name, value):
        object.__getattribute__(self, "_unsloth_fp4_base_setattr")(name, value)
        if name in ("gate_up_proj", "down_proj") and not _DEFER.get():
            _maybe_quantize_experts(self)

    pending = type(
        cls.__name__,
        (cls,),
        {
            "__setattr__": __setattr__,
            "__module__": cls.__module__,
            "__qualname__": getattr(cls, "__qualname__", cls.__name__),
            "_unsloth_fp4_pending_experts": True,
        },
    )
    _EXPERT_CLASSES[cls] = pending
    return pending


_EXPERT_CLASSES = {}


def _maybe_quantize_experts(experts):
    params = experts._parameters
    stacks = [params.get("gate_up_proj"), params.get("down_proj")]
    if not all(
        type(p) is torch.nn.Parameter and p.dim() == 3 and p.device.type in _QUANT_DEVICES
        for p in stacks
    ):
        return
    original = experts.__dict__.pop("_unsloth_fp4_original_class", None)
    if original is None:
        return
    object.__setattr__(experts, "__class__", original)
    experts.__dict__.pop("_unsloth_fp4_base_setattr", None)
    fmt = experts.__dict__.pop("_unsloth_onthefly_experts_fmt", None)
    if fmt is None:
        return
    _count_experts(_quantize_expert_stacks(experts, fmt))


def _count_experts(count):
    state = _EXPERTS_LOADING.get()
    if _ACTIVE.get() is None and state is not None:
        state["count"] = state.get("count", 0) + count
    else:
        _STATS["experts"] += count


def _quantize_expert_stacks(experts, fmt):
    try:
        from unsloth_zoo import packed_experts as pe
        count = pe.quantize_moe_expert_stacks(experts, fmt)
    except Exception as exc:
        print(f"Unsloth: could not quantize an expert stack to {fmt} ({exc}); it stays 16 bit.")
        return 0
    # Loaded values: transformers' init of missing keys must not overwrite the packed stacks.
    for name in ("gate_up_proj", "down_proj"):
        p = experts._parameters.get(name)
        if p is not None:
            p._is_hf_initialized = True
    if _ACTIVE.get() is None:
        return count
    if count and not experts.__dict__.get("_unsloth_onthefly_fp4_experts"):
        experts.__dict__["_unsloth_onthefly_fp4_experts"] = True
        experts._register_state_dict_hook(_dense_state_dict_hook)
    return count


FP4_CACHE_ENV = "UNSLOTH_FP4_CACHE"
FP4_CACHE_DIR_ENV = "UNSLOTH_FP4_CACHE_DIR"
_FP4_CACHE_DEFAULT = "0"
_FP4_CACHE_VERSION = 1
_FP4_CACHE_PART_BYTES = 1 << 30
_FP4_CACHE_WARNED = set()


def _cache_warn(message):
    if message in _FP4_CACHE_WARNED:
        return
    _FP4_CACHE_WARNED.add(message)
    print(f"Unsloth: FP4 conversion cache: {message}; quantizing instead.")


def _fp4_cache_enabled():
    value = os.environ.get(FP4_CACHE_ENV, _FP4_CACHE_DEFAULT).strip().lower()
    return value not in ("0", "off", "false", "no", "")


def _fp4_cache_root():
    root = os.environ.get(FP4_CACHE_DIR_ENV)
    if root:
        return root
    try:
        from huggingface_hub import constants
        home = constants.HF_HOME
    except Exception:
        home = os.environ.get("HF_HOME") or os.path.join(
            os.path.expanduser("~"), ".cache", "huggingface"
        )
    return os.path.join(home, "unsloth_fp4_cache")


def _checkpoint_identity(model, args, kwargs):
    # An explicit state_dict is not the checkpoint the config names: never cache it.
    state_dict = kwargs["state_dict"] if "state_dict" in kwargs else (args[0] if args else None)
    if state_dict is not None:
        return None
    files = kwargs.get("checkpoint_files")
    if files is None and len(args) >= 2:
        files = args[1]
    if isinstance(files, (list, tuple)) and files and all(isinstance(f, str) for f in files):
        out = []
        for f in files:
            st = os.stat(f)
            out.append((os.path.realpath(f), st.st_size, st.st_mtime_ns))
        return sorted(out)
    config = getattr(model, "config", None)
    commit = getattr(config, "_commit_hash", None)
    name = getattr(config, "_name_or_path", None)
    if commit and name:
        return [name, commit]
    return None


def _weight_guard(weight):
    """amax, sum and abs sum in float32, reduced without a float32 copy of the weight."""
    return torch.stack(
        (
            torch.linalg.vector_norm(weight, float("inf"), dtype = torch.float32),
            weight.sum(dtype = torch.float32),
            torch.linalg.vector_norm(weight, 1, dtype = torch.float32),
        )
    ).cpu()


class _FP4CacheParts:
    """Directory keyed by checkpoint identity; every hit is rechecked against the incoming weight (_weight_guard)."""

    def __init__(self, directory):
        self.directory = directory
        self.index = {}
        self.dtypes = {}
        self.new = {}
        self.new_meta = {}
        self.new_bytes = 0
        self.broken = False
        from safetensors import safe_open

        paths = glob.glob(os.path.join(directory, "part-*.safetensors"))
        for path in sorted(paths, key = lambda p: (os.path.getmtime(p), p)):  # newer parts win
            try:
                handle = safe_open(path, framework = "pt", device = "cpu")
                meta = handle.metadata() or {}
                names = json.loads(meta.get("unsloth_fp4_entries", "{}"))
            except Exception as exc:
                _cache_warn(f"could not read {path} ({exc})")
                continue
            for name, dtype in names.items():
                self.index[name] = handle
                self.dtypes[name] = dtype

    @classmethod
    def open(cls, model, fmt, args, kwargs):
        if not _fp4_cache_enabled():
            return None
        try:
            identity = _checkpoint_identity(model, args, kwargs)
            if identity is None:
                return None
            from unsloth.kernels import fp4_quantize as fq

            method = (
                fq.nvfp4_weight_quant_method(None)
                if fmt == "nvfp4"
                else fq.mxfp4_weight_quant_method(None)
            )
            with open(fq.__file__, "rb") as f:
                source = hashlib.sha256(f.read()).hexdigest()
            key = json.dumps([_FP4_CACHE_VERSION, fmt, method, source, identity], default = str)
            directory = os.path.join(
                _fp4_cache_root(), hashlib.sha256(key.encode()).hexdigest()[:32]
            )
            return cls(directory)
        except Exception as exc:
            _cache_warn(f"disabled for this load ({type(exc).__name__}: {exc})")
            return None

    def get(self, name, weight):
        handle = self.index.get(name)
        if handle is None or self.broken:
            _STATS["cache_misses"] += 1
            return None
        try:
            N, K = weight.shape
            guard = handle.get_tensor(f"{name}.guard")
            packed = handle.get_tensor(f"{name}.packed")
            scale = handle.get_tensor(f"{name}.scale")
            global_scale = handle.get_tensor(f"{name}.global_scale")
            mine = _weight_guard(weight)
            if (
                self.dtypes.get(name) != str(weight.dtype)
                or tuple(packed.shape) != (N, K // 2)
                or packed.dtype != torch.uint8
                or scale.shape[0] != N
                or guard[0].item() != mine[0].item()
                or abs(guard[1].item() - mine[1].item()) > 1e-5 * max(mine[2].item(), 1e-30)
                or abs(guard[2].item() - mine[2].item()) > 1e-5 * max(mine[2].item(), 1e-30)
            ):
                _STATS["cache_stale"] += 1
                _STATS["cache_misses"] += 1
                return None
            device = weight.device
            out = (packed.to(device), scale.to(device), global_scale.to(device))
        except Exception as exc:
            _cache_warn(f"could not read the entry for {name} ({type(exc).__name__}: {exc})")
            self.broken = True
            _STATS["cache_misses"] += 1
            return None
        _STATS["cache_hits"] += 1
        return out

    def put(self, name, weight, packed, scale, global_scale):
        try:
            tensors = {
                f"{name}.guard": _weight_guard(weight),
                f"{name}.packed": packed.detach().cpu(),
                f"{name}.scale": scale.detach().cpu(),
                f"{name}.global_scale": global_scale.detach().cpu().reshape(-1),
            }
        except Exception as exc:
            _cache_warn(f"could not stage {name} ({type(exc).__name__}: {exc})")
            return
        self.new.update(tensors)
        self.new_meta[name] = str(weight.dtype)
        self.new_bytes += sum(t.numel() * t.element_size() for t in tensors.values())
        if self.new_bytes >= _FP4_CACHE_PART_BYTES:
            self.flush()

    def flush(self):
        if not self.new:
            return
        tensors, meta = self.new, self.new_meta
        self.new, self.new_meta, self.new_bytes = {}, {}, 0
        tmp = None
        try:
            from safetensors.torch import save_file

            os.makedirs(self.directory, exist_ok = True)
            path = os.path.join(self.directory, f"part-{uuid.uuid4().hex}.safetensors")
            tmp = path + ".tmp"
            save_file(tensors, tmp, metadata = {"unsloth_fp4_entries": json.dumps(meta)})
            os.replace(tmp, path)
            _STATS["cache_writes"] += len(meta)
        except Exception as exc:
            _cache_warn(f"could not write to {self.directory} ({type(exc).__name__}: {exc})")
            if tmp is not None:
                try:
                    os.remove(tmp)
                except OSError:
                    pass


def _prepare(
    model,
    fmt,
    cache = None,
):
    """Before the weights load (model on meta): mark the Linears and expert stacks to quantize."""
    skip = _skip_names() + _architecture_skips(getattr(model, "config", None))
    structural = _structural_skips(model)
    group = _GROUP[fmt]
    experts_fmt = _experts_format(fmt)
    try:
        from unsloth_zoo import packed_experts as pe
        has_expert_quant = hasattr(pe, "quantize_moe_expert_stacks")
    except Exception:
        has_expert_quant = False
    marked = []
    if experts_fmt is not None and has_expert_quant:
        marked += _mark_experts(model, experts_fmt, skip)
    for name, module in model.named_modules():
        if type(module) is torch.nn.Linear:
            if (
                name in structural
                or _name_skipped(name, skip)
                or module.in_features % group
                or module.in_features < group
            ):
                continue
            module.__class__ = _PendingFP4Linear
            module.__dict__["_unsloth_onthefly_fmt"] = fmt
            module.__dict__["_unsloth_onthefly_name"] = name
            if cache is not None:
                module.__dict__["_unsloth_fp4_cache"] = cache
            marked.append(module)
    return marked


def _mark_experts(
    model,
    experts_fmt,
    skip = (),
):
    marked = []
    for name, module in model.named_modules():
        stacks = [module._parameters.get(key) for key in ("gate_up_proj", "down_proj")]
        if not all(type(p) is torch.nn.Parameter and p.dim() == 3 for p in stacks):
            continue
        if _name_skipped(name, skip) or getattr(module, "_unsloth_fp4_pending_experts", False):
            continue
        cls = type(module)
        module.__dict__["_unsloth_fp4_original_class"] = cls
        module.__dict__["_unsloth_fp4_base_setattr"] = functools.partial(cls.__setattr__, module)
        module.__dict__["_unsloth_onthefly_experts_fmt"] = experts_fmt
        module.__class__ = _experts_pending_class(cls)
        marked.append(module)
    return marked


# fp32 copies of one chunk alive at most while quantizing (measured: 7.7 for Linears, 9.9 for experts).
_QUANTIZE_CHUNK_COPIES = 10
# transformers 5 holds the sources, the merged expert stack and allocator holes: the planner's own multiple.
_MERGE_COPIES = 3


def _packed_expert_bytes(experts, experts_fmt):
    clone = object.__new__(experts.__dict__["_unsloth_fp4_original_class"])
    clone.__dict__.update(experts.__dict__)
    count = experts._parameters["gate_up_proj"].shape[0]
    clone.__dict__["_parameters"] = {
        name: torch.nn.Parameter(torch.zeros(1, *p.shape[1:], dtype = p.dtype), requires_grad = False)
        for name, p in experts._parameters.items()
        if name in ("gate_up_proj", "down_proj")
    }
    if not _quantize_expert_stacks(clone, experts_fmt):
        return {}
    out = {}
    for name, p in clone._parameters.items():
        kept = sum(t.nbytes for t in p.__dict__.values() if isinstance(t, torch.Tensor))
        out[name] = ((p.nbytes + kept) * count, kept * count)
    return out


def _planned_parameter(nbytes):
    return torch.nn.Parameter(
        torch.empty(nbytes, dtype = torch.uint8, device = "meta"), requires_grad = False
    )


def _apply_planned_sizes(
    model,
    fmt,
    stacks_in_place = False,
    experts_fmt = None,
):
    from unsloth.kernels import fp4_quantize
    from unsloth_zoo import packed_experts
    from unsloth_zoo.device_map_planner import _PACKED_STACKS_ATTR, _load_transient_by_unit

    peak = _MERGE_COPIES * max(_load_transient_by_unit(model, [("", 0)]).values(), default = 0)
    names = {id(module): name for name, module in model.named_modules()}
    row_bytes, expert_bytes, stacks = {}, {}, {}
    marked = _prepare(model, fmt) if fmt is not None else _mark_experts(model, experts_fmt)
    for module in marked:
        if type(module) is _PendingFP4Linear:
            weight = module._parameters["weight"]
            rows, cols = weight.shape
            if cols not in row_bytes:
                # Rows this far apart make MXFP4 keep 16-bit block scales, its largest layout.
                probe = torch.tensor([[1.0], [1e-30]]).expand(2, cols)
                packed, scale, _ = fp4_quantize.fp4_quantize_weight(probe.contiguous(), fmt)
                row_bytes[cols] = (packed.nbytes + scale.nbytes) // 2
            chunk = min(rows, fp4_quantize.chunk_rows(cols)) * cols * 4
            peak = max(peak, weight.nbytes + _QUANTIZE_CHUNK_COPIES * chunk)
            module._parameters["weight"] = _planned_parameter(rows * row_bytes[cols] + 4)
            continue
        prefix = names[id(module)] + "." if names[id(module)] else ""
        experts_fmt = module.__dict__["_unsloth_onthefly_experts_fmt"]
        shapes = [tuple(module._parameters[name].shape) for name in ("gate_up_proj", "down_proj")]
        key = (type(module), *shapes)
        if key not in expert_bytes:
            expert_bytes[key] = _packed_expert_bytes(module, experts_fmt)
        sizes = expert_bytes[key]
        stacks.update({prefix + name: value for name, value in sizes.items()})
        dense = [module._parameters[name] for name in sizes]
        chunk = max((p[:8].numel() for p in dense), default = 0)
        if experts_fmt in FP4_ONTHEFLY_FORMATS:
            chunk = min(chunk, packed_experts._EXPERT_TILE_ELEMS)
        peak = max(peak, sum(p.nbytes for p in dense) + _QUANTIZE_CHUNK_COPIES * chunk * 4)
        if stacks_in_place:
            for name, (nbytes, _) in sizes.items():
                module._parameters[name] = _planned_parameter(nbytes)
    if stacks and not stacks_in_place:
        model.__dict__[_PACKED_STACKS_ATTR] = stacks
    return peak


def _placed_on(device_map, name):
    while name and name not in device_map:
        name = name.rpartition(".")[0]
    return device_map.get(name)


def _loaded_bytes(model, hf_quantizer, name, tensor):
    try:
        return tensor.numel() * hf_quantizer.param_element_size(model, name, tensor)
    except Exception:
        return tensor.nbytes


def _fp4_device_map(infer):
    @functools.wraps(infer)
    def _get_device_map(
        model,
        device_map,
        max_memory = None,
        *args,
        **kwargs,
    ):
        fmt = onthefly_fp4_active()
        experts_fmt = _experts_format_while_loading(model) if isinstance(device_map, str) else None
        if experts_fmt is None and (
            fmt is None
            or not isinstance(device_map, str)
            or getattr(model.config, "quantization_config", None) is not None
        ):
            return infer(model, device_map, max_memory, *args, **kwargs)
        from accelerate.utils import get_max_memory

        budgets = get_max_memory(max_memory)
        gpus = [d for d in budgets if isinstance(d, int)]
        if not gpus:  # MPS and CPU loads stay 16 bit
            return infer(model, device_map, max_memory, *args, **kwargs)
        try:
            sized = copy.deepcopy(model)
            peak = _apply_planned_sizes(sized, fmt, stacks_in_place = True, experts_fmt = experts_fmt)
        except Exception as error:
            print(f"Unsloth: device_map = '{device_map}' places this load in 16 bit ({error}).")
            return infer(model, device_map, max_memory, *args, **kwargs)
        for index in gpus:
            try:
                from ._utils import usable_cuda_bytes
                free = usable_cuda_bytes(index)
            except Exception:
                free = budgets[index]
            free = max(0, free - peak)
            budgets[index] = free if max_memory is None else min(budgets[index], free)
        cards = [d for d in gpus if budgets[d] > 0]
        quantizer = kwargs.get("hf_quantizer", args[0] if args else None)
        tensors = {
            id(t): _loaded_bytes(sized, quantizer, name, t)
            for name, t in [*sized.named_parameters(), *sized.named_buffers()]
        }
        if (
            cards
            and (len(cards) == 1 or device_map == "sequential")
            and not getattr(model, "_no_placement_params", None)
            and sum(tensors.values()) <= budgets[cards[0]]
        ):
            # accelerate also keeps the largest layer free for offloading, which a model that fits does not need.
            return {"": cards[0]}
        planned = dict(sized.named_parameters())
        host = budgets.get("cpu")
        for _ in range(4):
            placed = infer(sized, device_map, dict(budgets), *args, **kwargs)
            # Layers on the CPU stay 16 bit: shrink its budget until they fit it at that size.
            on_cpu = [
                (p.nbytes, planned[name].nbytes)
                for name, p in model.named_parameters()
                if _placed_on(placed, name) == "cpu"
            ]
            dense = sum(size for size, _ in on_cpu)
            if host is None or dense <= host:
                break
            budgets["cpu"] = min(budgets["cpu"], sum(size for _, size in on_cpu)) * host // dense
        return placed

    return _get_device_map


def onthefly_fp4_planner_inputs(model_name, **load_kwargs):
    fmt = onthefly_fp4_active()
    if fmt is None and _EXPERTS_LOADING.get() is None:
        return None

    def build():
        from unsloth_zoo.device_map_planner import build_meta_model, drop_no_placement_modules

        model, hf_quantizer, _ = build_meta_model(model_name, **load_kwargs)
        experts_fmt = _experts_format_while_loading(model)
        if experts_fmt is not None or (fmt is not None and hf_quantizer is None):
            model.__dict__["_unsloth_load_peak_bytes"] = _apply_planned_sizes(
                model, fmt, experts_fmt = experts_fmt
            )
        return model, hf_quantizer, drop_no_placement_modules(model)

    return build


def onthefly_fp4_block_swap_planner(plan_block_swap):
    if onthefly_fp4_active() is None and _EXPERTS_LOADING.get() is None:
        return plan_block_swap
    accepted = inspect.signature(plan_block_swap).parameters
    inputs = []

    @functools.wraps(plan_block_swap)
    def plan_fp4_block_swap(model_name, **kwargs):
        load = {k: v for k, v in kwargs.items() if k not in accepted or k == "trust_remote_code"}
        options = {k: v for k, v in kwargs.items() if k not in load}
        if not inputs:
            try:
                inputs.append(onthefly_fp4_planner_inputs(model_name, **load)())
            except Exception as error:
                print(f"Unsloth: offload_layers = 'auto' plans this load in 16 bit ({error}).")
                return plan_block_swap(model_name, **kwargs)
        model, hf_quantizer, dropped = inputs[0]
        options.update(model = model, hf_quantizer = hf_quantizer)
        plan = plan_block_swap(model_name, **options)
        peak = model.__dict__.get("_unsloth_load_peak_bytes", 0)
        for _ in range(2):
            # The training reserve is free while loading; an embedding that leaves afterwards still sits in it.
            needed = peak + plan.embedding_bytes
            if plan.reserve_bytes >= needed:
                break
            try:
                plan = plan_block_swap(model_name, **{**options, "reserve_bytes": needed})
            except RuntimeError:
                # DeviceMapInfeasible, by a generous bound: the 16-bit plan offloads the most.
                return plan_block_swap(model_name, **kwargs)
        if plan.device_plan is not None and dropped:
            from unsloth_zoo.device_map_planner import unmap_dropped_modules
            plan.device_plan.device_map = unmap_dropped_modules(
                plan.device_plan.device_map, model, dropped
            )
        return plan

    return plan_fp4_block_swap


def _routed_linear_parts():
    """The packed W4A16 layer of pre-quantized NVFP4 checkpoints, its forward, and the PEFT merge / DoRA patch."""
    from unsloth.models.loader_utils import (
        _UnslothNVFP4Linear,
        _patch_peft_for_routed_compressed_tensors,
        _unsloth_compressed_tensors_nvfp4_forward,
    )
    return (
        _UnslothNVFP4Linear,
        _patch_peft_for_routed_compressed_tensors,
        _unsloth_compressed_tensors_nvfp4_forward,
    )


def _finalize_experts(model):
    for module in model.modules():
        if not getattr(module, "_unsloth_fp4_pending_experts", False):
            continue
        _maybe_quantize_experts(module)
        original = module.__dict__.pop("_unsloth_fp4_original_class", None)
        if original is not None:
            object.__setattr__(module, "__class__", original)
            module.__dict__.pop("_unsloth_fp4_base_setattr", None)
            experts_fmt = module.__dict__.pop("_unsloth_onthefly_experts_fmt", None)
            gu = module._parameters.get("gate_up_proj")
            if experts_fmt is not None and gu is not None and gu.device.type in _QUANT_DEVICES:
                _count_experts(_quantize_expert_stacks(module, experts_fmt))


def _finalize(model, fmt):
    """Linears the loader filled in place (not through setattr) are quantized here; still-meta ones revert."""
    _UnslothNVFP4Linear, _patch_peft, _forward = _routed_linear_parts()
    count = 0
    pending = skipped = 0
    caches = {}
    _finalize_experts(model)
    for module in model.modules():
        if type(module) is not _PendingFP4Linear:
            continue
        pending += 1
        cache = module.__dict__.get("_unsloth_fp4_cache")
        if cache is not None:
            caches[id(cache)] = cache
        params = module._parameters
        if "weight_packed" not in params:
            weight = params.get("weight")
            if (
                isinstance(weight, torch.Tensor)
                and weight.device.type in _QUANT_DEVICES
                and weight.is_floating_point()
                and weight.numel() == module.out_features * module.in_features
            ):
                params.pop("weight")
                _quantize_linear_(module, weight.data)
                del weight
                _STATS["late"] += 1
            else:
                module.__class__ = torch.nn.Linear
                module.__dict__.pop("_unsloth_onthefly_fmt", None)
                module.__dict__.pop("_unsloth_onthefly_name", None)
                module.__dict__.pop("_unsloth_fp4_cache", None)
                _STATS["skipped"] += 1
                skipped += 1
                continue
        params.pop("weight", None)
        module.__dict__.pop("_unsloth_onthefly_fmt", None)
        module.__dict__.pop("_unsloth_onthefly_name", None)
        module.__dict__.pop("_unsloth_fp4_cache", None)
        module.__class__ = _UnslothNVFP4Linear
        module.__dict__.pop("forward", None)
        # No compressed-tensors scheme here: PEFT merges / SVD inits decode with Unsloth's own kernels.
        module.dequantize_ = _dequantize_onthefly_.__get__(module)
        module._unsloth_onthefly_fp4 = True
        module._register_state_dict_hook(_dense_state_dict_hook)
        count += 1
    for cache in caches.values():
        cache.flush()
    if count:
        _patch_peft()
    if skipped:
        import warnings
        warnings.warn(
            f"Unsloth: load_in_4bit = '{fmt}' quantized {count} of {pending} Linear layers; {skipped} were not on "
            f"a GPU when the load finished (meta / CPU / sharded loading) and stay 16 bit.",
            stacklevel = 2,
        )
    _STATS["linear"] += count
    experts = sum(1 for m in model.modules() if m.__dict__.get("_unsloth_onthefly_fp4_experts"))
    # Linears + expert modules quantized here: save_pretrained keys on it.
    model._unsloth_onthefly_fp4 = getattr(model, "_unsloth_onthefly_fp4", 0) + count + experts
    try:
        from unsloth.precision import engage
        engage.record(model, f"onthefly_{fmt}_w4a16", count, detail = {"experts": _STATS["experts"]})
    except Exception:
        pass
    return count


# ---- saving: a full-model save_pretrained writes the dequantized 16-bit weights ------------------------------

_SAVING = contextvars.ContextVar("unsloth_onthefly_fp4_saving", default = False)
_EXPERT_STACKS = (("gate_up_proj", "gate_up"), ("down_proj", "down"))
_PACKED_KEYS = ("weight_packed", "weight_scale", "weight_global_scale")


def _is_packed_stack(p):
    return (
        isinstance(p, torch.Tensor)
        and type(p) not in (torch.Tensor, torch.nn.Parameter)
        and hasattr(p, "dequantize")
    )


def _dense_weight(module):
    from unsloth.kernels.nvfp4 import nvfp4_dequantize
    return nvfp4_dequantize(
        module.weight_packed,
        module.weight_scale,
        module.weight_global_scale,
        getattr(module, "_unsloth_nvfp4_dtype", torch.bfloat16),
    )


def _dequantize_onthefly_(module):
    """For PEFT merges and inits: compressed-tensors' decompressor skips modules without a quantization scheme."""
    if "_unsloth_fp8_lora" in module.__dict__:
        # The int8 base decodes packed codes and may offload weight_packed to host RAM; restore and detach first.
        from unsloth.kernels.fp8_lora import detach_fp8_lora_base
        detach_fp8_lora_base(module)
    with torch.inference_mode(False), torch.no_grad():
        W = _dense_weight(module)
    for name in ("forward", "dequantize_"):
        module.__dict__.pop(name, None)
    for key in _PACKED_KEYS + ("input_global_scale",):
        module._parameters.pop(key, None)
    module.__class__ = torch.nn.Linear
    module._unsloth_onthefly_fp4 = False
    module.weight = torch.nn.Parameter(W, requires_grad = False)
    return module


def _dense_state_dict_hook(module, state_dict, prefix, local_metadata):
    """Inside save_pretrained only: saves dense FP4-rounded weights, since the config has no quantization."""
    if not _SAVING.get():
        return state_dict
    with torch.no_grad():
        if "weight_packed" in module._parameters:
            W = _dense_weight(module)
            for key in _PACKED_KEYS:
                state_dict.pop(prefix + key, None)
            state_dict[prefix + "weight"] = W.to("cpu")
            del W
            return state_dict
        for name, _ in _EXPERT_STACKS:
            p = module._parameters.get(name)
            if _is_packed_stack(p) and prefix + name in state_dict:
                state_dict[prefix + name] = p.dequantize().to("cpu")
    return state_dict


def _dense_state_dict(
    model,
    state_dict,
    dtype = None,
):
    out = dict(state_dict)
    for name, module in model.named_modules():
        prefix = name + "." if name else ""
        if module.__dict__.get("_unsloth_onthefly_fp4") and "weight_packed" in module._parameters:
            if prefix + "weight_packed" not in out:
                continue
            # Decode the caller's tensors, not the live module's: the dict may be a snapshot or a gathered copy.
            given = types.SimpleNamespace(
                _unsloth_nvfp4_dtype = dtype
                or getattr(module, "_unsloth_nvfp4_dtype", torch.bfloat16)
            )
            for key in _PACKED_KEYS:
                value = out.pop(prefix + key, None)
                setattr(given, key, getattr(module, key) if value is None else value)
            with torch.no_grad():
                out[prefix + "weight"] = _dense_weight(given).to("cpu")
        elif module.__dict__.get("_unsloth_onthefly_fp4_experts"):
            for stack, _ in _EXPERT_STACKS:
                value = out.get(prefix + stack)
                if _is_packed_stack(value):
                    with torch.no_grad():
                        out[prefix + stack] = value.dequantize(dtype = dtype).to("cpu")
    return out


def _install_save_hook(PreTrainedModel):
    original = PreTrainedModel.save_pretrained
    if getattr(original, "_unsloth_onthefly_fp4_save", None) is _SAVING:
        return

    @functools.wraps(original)
    def save_pretrained(self, *args, **kwargs):
        if not getattr(self, "_unsloth_onthefly_fp4", 0) or _SAVING.get():
            return original(self, *args, **kwargs)
        print(
            "Unsloth: this base was quantized to FP4 at load, so save_pretrained writes its dequantized 16-bit "
            "weights. Save LoRA adapters with the PEFT model, or merge into the original 16-bit weights with "
            "save_pretrained_merged."
        )
        if kwargs.get("state_dict") is not None:
            # A caller-built state dict never runs the module hooks: convert it here.
            kwargs["state_dict"] = _dense_state_dict(self, kwargs["state_dict"])
        token = _SAVING.set(True)
        try:
            return original(self, *args, **kwargs)
        finally:
            _SAVING.reset(token)

    save_pretrained._unsloth_onthefly_fp4_save = _SAVING
    PreTrainedModel.save_pretrained = save_pretrained


_HOOKS_INSTALLED = [False]
_PENDING = "_unsloth_fp4_finalize_pending"


@contextlib.contextmanager
def _one_tensor_at_a_time(mu):
    warmup = mu.__dict__.get("caching_allocator_warmup")
    # The warmup reserves the whole 16-bit model on the GPU up front, the copy this load avoids.
    if callable(warmup):
        mu.caching_allocator_warmup = lambda *args, **kwargs: None
    # transformers 5 worker threads materialize 16-bit tensors on the GPU faster than they are consumed.
    async_env = os.environ.get(_ASYNC_ENV)
    os.environ[_ASYNC_ENV] = "1"
    try:
        yield
    finally:
        if callable(warmup):
            mu.caching_allocator_warmup = warmup
        if async_env is None:
            os.environ.pop(_ASYNC_ENV, None)
        else:
            os.environ[_ASYNC_ENV] = async_env


def _install_hooks():
    if _HOOKS_INSTALLED[0]:
        return True
    hooks = object()
    try:
        from transformers import modeling_utils as mu
        from transformers.modeling_utils import PreTrainedModel
    except Exception:
        return False
    original = PreTrainedModel.__dict__.get("_load_pretrained_model")
    if original is None:
        return False
    try:
        # Inside the hook below, which replaces the weight names the check looks up.
        from ._missing_weights import install_missing_weight_check
        install_missing_weight_check()
    except ImportError:
        pass
    # transformers 5: staticmethod (model, state_dict, checkpoint_files, load_config); 4.5x: classmethod.
    is_classmethod = isinstance(original, classmethod)
    original_fn = (
        original.__func__ if isinstance(original, (staticmethod, classmethod)) else original
    )
    finalize_raw = PreTrainedModel.__dict__.get("_finalize_model_loading")

    def _around(
        model,
        call,
        args = (),
        kwargs = None,
    ):
        state = _ACTIVE.get()
        if state is None or getattr(model, "config", None) is None:
            experts_fmt = _experts_format_while_loading(model)
            if experts_fmt is None or not _mark_experts(model, experts_fmt):
                return call()
            _EXPERTS_LOADING.get()["format"] = experts_fmt
            with _one_tensor_at_a_time(mu):
                result = call()
            if finalize_raw is None:
                _finalize_experts(model)
            else:
                model.__dict__[_PENDING] = (hooks, None)
            return result
        qc = getattr(model.config, "quantization_config", None)
        if qc is not None or getattr(model, "hf_quantizer", None) is not None:
            if not state.get("warned"):
                print(
                    f"Unsloth: load_in_4bit = '{state['fmt']}' quantizes 16-bit checkpoints; this one is already "
                    "quantized, so it loads as stored."
                )
                state["warned"] = True
            return call()
        cache = _FP4CacheParts.open(model, state["fmt"], args, kwargs or {})
        _prepare(model, state["fmt"], cache)
        state["prepared"] = state.get("prepared", 0) + 1
        with _one_tensor_at_a_time(mu):
            result = call()
        if finalize_raw is None:
            _finalize(model, state["fmt"])
        else:
            model.__dict__[_PENDING] = (hooks, state["fmt"])
        return result

    if is_classmethod:

        @functools.wraps(original_fn)
        def _load_pretrained_model(cls, model, *args, **kwargs):
            return _around(model, lambda: original_fn(cls, model, *args, **kwargs), args, kwargs)

    else:

        @functools.wraps(original_fn)
        def _load_pretrained_model(model, *args, **kwargs):
            return _around(model, lambda: original_fn(model, *args, **kwargs), args, kwargs)

    if callable(mu.__dict__.get("_get_device_map")):
        mu._get_device_map = _fp4_device_map(mu._get_device_map)
    _load_pretrained_model.__wrapped__ = original_fn
    PreTrainedModel._load_pretrained_model = (
        classmethod(_load_pretrained_model)
        if is_classmethod
        else staticmethod(_load_pretrained_model)
    )

    if finalize_raw is not None:
        f_is_classmethod = isinstance(finalize_raw, classmethod)
        finalize_fn = (
            finalize_raw.__func__
            if isinstance(finalize_raw, (staticmethod, classmethod))
            else finalize_raw
        )

        def _after(model, call):
            if model.__dict__.get(_PENDING, (None,))[0] is not hooks:
                return call()
            token = _DEFER.set(True)
            try:
                result = call()
            finally:
                _DEFER.reset(token)
            fmt = model.__dict__.pop(_PENDING)[1]
            if fmt is not None:
                _finalize(model, fmt)
            else:
                _finalize_experts(model)
            return result

        if f_is_classmethod:

            @functools.wraps(finalize_fn)
            def _finalize_model_loading(cls, model, *args, **kwargs):
                return _after(model, lambda: finalize_fn(cls, model, *args, **kwargs))

        else:

            @functools.wraps(finalize_fn)
            def _finalize_model_loading(model, *args, **kwargs):
                return _after(model, lambda: finalize_fn(model, *args, **kwargs))

        _finalize_model_loading.__wrapped__ = finalize_fn
        PreTrainedModel._finalize_model_loading = (
            classmethod(_finalize_model_loading)
            if f_is_classmethod
            else staticmethod(_finalize_model_loading)
        )
    _install_save_hook(PreTrainedModel)
    _HOOKS_INSTALLED[0] = True
    return True


@contextlib.contextmanager
def onthefly_fp4_loading(fmt):
    """Quantize every model loaded by transformers inside this block to `fmt` (W4A16)."""
    fmt = _norm(fmt)
    if fmt not in FP4_ONTHEFLY_FORMATS:
        raise ValueError(f"Unsloth: unknown on-the-fly FP4 format {fmt!r}")
    if os.environ.get(ONTHEFLY_ENV, "1").strip().lower() in ("0", "off", "false", "no"):
        print(f"Unsloth: {ONTHEFLY_ENV}=0, so load_in_4bit = '{fmt}' loads and keeps 16 bit.")
        yield None
        return
    if not _install_hooks():
        raise RuntimeError(
            f"Unsloth: load_in_4bit = '{fmt}' needs transformers' PreTrainedModel._load_pretrained_model."
        )
    state = {"fmt": fmt}
    token = _ACTIVE.set(state)
    try:
        yield state
    finally:
        _ACTIVE.reset(token)
    if not state.get("prepared") and not state.get("warned"):
        print(
            f"Unsloth: load_in_4bit = '{fmt}' found no transformers checkpoint load to quantize "
            "(this load path bypasses it), so the model stays 16 bit."
        )
