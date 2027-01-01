# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Opt-in torchao float8 training; with native FSDP2 convert before sharding."""

from __future__ import annotations

import contextlib
import functools
import gc
import os
import re
import sys
import threading
import types
from typing import Optional
from functools import lru_cache

import torch

try:
    from ..out_of_memory import out_of_memory_errors
except ImportError:  # loaded by its path, without the package

    def out_of_memory_errors():
        return torch.cuda.OutOfMemoryError


try:
    from .._module_walk import walk_modules
except ImportError:  # loaded by its path, without the package

    def walk_modules(model):
        return list(model.modules())


try:
    from ._int8_host_tables import (
        bring_tables_back,
        keep_tables,
        make_room_with_tables,
        needed_tables,
        note_steps_left,
        was_too_short,
    )
except ImportError:  # loaded by its path, without the package

    def _no_tables(*args):
        return False

    bring_tables_back = keep_tables = make_room_with_tables = needed_tables = _no_tables
    note_steps_left = was_too_short = _no_tables


def _is_rocm_torch(torch):
    # Inlined, not imported: gloo test workers load this file standalone.
    if getattr(torch.version, "hip", None):
        return True
    # Never str() a TorchVersion (torch.__version__): Dynamo cannot trace its C str() under fullgraph.
    version = getattr(torch, "__version__", None)
    if type(version) is not str:
        version = getattr(getattr(torch, "version", None), "__version__", None)
    if type(version) is not str:
        version = str(version or "")
    return "rocm" in version.lower()


def _load_precision():
    """Falls back to the sibling directory: gloo test workers import this file by path without the package."""
    try:
        from .. import precision
        return precision
    except ImportError:
        import importlib.util
        import os
        import sys

        name = "_unsloth_precision_standalone"
        if name in sys.modules:
            return sys.modules[name]
        root = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "precision"
        )
        spec = importlib.util.spec_from_file_location(
            name, os.path.join(root, "__init__.py"), submodule_search_locations = [root]
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module


_precision = _load_precision()


def _load_weight_cache():
    """models/_float8_weight_cache.py, also when this file is loaded on its own (see _load_precision)."""
    try:
        from . import _float8_weight_cache
        return _float8_weight_cache
    except ImportError:
        import importlib.util
        import os
        import sys

        name = "_unsloth_float8_weight_cache_standalone"
        if name in sys.modules:
            return sys.modules[name]
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_float8_weight_cache.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module


_PRECISION_NAMES = _precision.FLOAT8_TRAINING_NAMES
_check_precision_recipe = _precision.check_recipe
_find_routers = _precision.find_routers
_precision_measured_faster = _precision.measured_faster
_precision_named_recipes = _precision.named_recipes
_record_engagement = _precision.record
_require_engagement = _precision.require

__all__ = [
    "FLOAT8_TRAINING_RECIPES",
    "resolve_float8_training",
    "float8_training_filter",
    "convert_model_to_float8_training",
    "convert_model_to_int8_training",
    "refuse_int8_training_in_float32",
    "resolve_fp8_lora",
    "mark_fp8_lora",
    "enable_fp8_lora",
    "restore_fp8_lora_for_inference",
    "park_fp8_lora_for_rollout",
]

# Names and gates come from the precision registry (unsloth/precision/recipes.py).
FLOAT8_TRAINING_RECIPES = _precision_named_recipes("float8_training")

# Named recipes run only on GPUs where they were timed faster than bfloat16 at equal loss.
_MEASURED_FASTER = _precision_measured_faster("float8_training")

# Never fp8: output heads (Unsloth's fused CE reads lm_head.weight directly), MoE routers (tiny, precision sensitive).
_SKIP_NAME_PARTS = ("lm_head", "embed_out", "output_projection", "router")
_SKIP_LEAF_NAMES = ("gate", "router", "score", "classifier")


def resolve_float8_training(float8_training, dtype = None):
    """`float8_training` kwarg -> recipe name or Float8LinearConfig, None when off; raises for untrainable formats."""
    if float8_training is None or float8_training is False:
        return None
    if float8_training is True:
        return "tensorwise"
    if isinstance(float8_training, str):
        recipe = float8_training.strip().lower()
        if recipe in INT8_TRAINING_NAMES:
            return INT8_TRAINING_RECIPE
        if recipe == "rowwise":
            raise ValueError(
                "Unsloth: float8_training = 'rowwise' trained slower than bfloat16 on every GPU it was "
                "timed on (L4, RTX PRO 6000). Use float8_training = True (tensorwise), or pass "
                "torchao.float8.Float8LinearConfig.from_recipe_name('rowwise') to force it."
            )
        if recipe not in FLOAT8_TRAINING_RECIPES and recipe in _PRECISION_NAMES:
            # Raises PrecisionRefused (a ValueError) with the format's own reason.
            _check_precision_recipe(
                _PRECISION_NAMES[recipe], gpu = _precision.current_gpu_class(), input_dtype = dtype
            )
            raise ValueError(
                f"Unsloth: float8_training = '{float8_training}' has not been measured faster than bfloat16 "
                "on any GPU, so it is not offered by name. Pass "
                f"torchao.float8.Float8LinearConfig.from_recipe_name({recipe!r}) to force it."
            )
        if recipe not in FLOAT8_TRAINING_RECIPES:
            raise ValueError(
                f"Unsloth: float8_training = '{float8_training}' is not supported. "
                f"Use True or one of {FLOAT8_TRAINING_RECIPES}."
            )
        return recipe
    if type(float8_training).__name__ == "Float8LinearConfig":
        return float8_training
    raise TypeError(
        "Unsloth: float8_training must be True / False, a recipe name "
        f"{FLOAT8_TRAINING_RECIPES} or a torchao Float8LinearConfig, got {type(float8_training)}."
    )


def _size_ok(recipe, out_features, in_features):
    # torchao's H100 thresholds (torchao/float8 README); below them the casts cost more than the fp8 GEMM saves.
    N, K = out_features, in_features
    if recipe == "tensorwise":
        return not (K <= 4096 and N <= 1024)
    if N <= 2048 or K <= 1024:
        return False
    return not (N <= 4096 and K <= 2048)


def float8_training_filter(
    model,
    recipe = "tensorwise",
    size_filter = True,
):
    """Filter for convert_to_float8_training: plain nn.Linear, dims divisible by 16, trainable floating weight, not an output head or router."""
    out_heads = set()
    try:
        out = model.get_output_embeddings()
        if out is not None:
            out_heads.add(id(out))
    except Exception:
        pass
    size_recipe = _recipe_scaling(recipe)
    # Routers found by shape beside an experts container, on top of the name rules below.
    try:
        routers = frozenset(_find_routers(model))
    except Exception:
        routers = frozenset()

    def module_filter_fn(module, fqn):
        # Exact type: bitsandbytes / QAT / fp8 / PEFT linears subclass nn.Linear and must stay as they are.
        if type(module) is not torch.nn.Linear:
            return False
        if id(module) in out_heads or any(p in fqn for p in _SKIP_NAME_PARTS):
            return False
        # A router found structurally can be a gating wrapper: its inner Linear is the router too.
        if fqn.rsplit(".", 1)[-1] in _SKIP_LEAF_NAMES or any(
            fqn == r or fqn.startswith(r + ".") for r in routers
        ):
            return False
        weight = module.weight
        if not weight.is_floating_point() or weight.element_size() < 2 or not weight.requires_grad:
            return False
        if weight.dim() != 2 or weight.is_meta:
            return False
        out_features, in_features = weight.shape
        if out_features % 16 != 0 or in_features % 16 != 0:
            return False
        return not size_filter or _size_ok(size_recipe, out_features, in_features)

    return module_filter_fn


def _probe_gemms(recipe):
    """The fp8 GEMMs torchao runs for this recipe, as ((mat1 dtype, rowwise?), (mat2 dtype, rowwise?))."""
    config = recipe
    if isinstance(recipe, str):
        from torchao.float8 import Float8LinearConfig
        config = Float8LinearConfig.from_recipe_name(recipe)

    def operand(name, fallback, default_dtype):
        cast = getattr(config, name, None)
        if cast is None:
            cast = getattr(config, fallback, None) if fallback else None
        if cast is not None and "DISABLED" in str(getattr(cast, "scaling_type", "")).upper():
            return None
        dtype = getattr(cast, "target_dtype", None)
        dtype = dtype if isinstance(dtype, torch.dtype) else default_dtype
        rowwise = "AXIS" in str(getattr(cast, "scaling_granularity", "")).upper()
        return dtype, rowwise

    e4m3, e5m2 = torch.float8_e4m3fn, torch.float8_e5m2
    x = operand("cast_config_input", None, e4m3)
    w = operand("cast_config_weight", None, e4m3)
    g = operand("cast_config_grad_output", None, e5m2)
    w_gi = operand("cast_config_weight_for_grad_input", "cast_config_weight", e4m3)
    g_gw = operand("cast_config_grad_output_for_grad_weight", "cast_config_grad_output", e5m2)
    x_gw = operand("cast_config_input_for_grad_weight", "cast_config_input", e4m3)
    gemms = []
    for gemm in ((x, w), (g, w_gi), (g_gw, x_gw)):
        if None not in gemm and gemm not in gemms:
            gemms.append(gemm)
    return gemms


def _probe_dtype_pairs(recipe):
    """(mat1, mat2) fp8 dtypes of the GEMMs `_probe_gemms` lists."""
    pairs = []
    for (dtype_a, _), (dtype_b, _) in _probe_gemms(recipe):
        if (dtype_a, dtype_b) not in pairs:
            pairs.append((dtype_a, dtype_b))
    return pairs


def _probe_float8_gemm(
    device,
    recipe,
    dtype = torch.bfloat16,
):
    """Tiny _scaled_mm calls so an unsupported GPU / torch refuses here, not mid-training."""
    M, K, N = 16, 32, 16
    for (dtype_a, rowwise_a), (dtype_b, rowwise_b) in _probe_gemms(recipe):
        a = torch.ones(M, K, device = device).to(dtype_a)
        b = torch.ones(N, K, device = device).to(dtype_b).t()
        # _scaled_mm takes one granularity for both operands; torchao repeats a tensorwise scale if the other is rowwise.
        rowwise = rowwise_a or rowwise_b
        sa = torch.ones(M, 1, device = device) if rowwise else torch.ones((), device = device)
        sb = torch.ones(1, N, device = device) if rowwise else torch.ones((), device = device)
        out_dtype = (
            torch.bfloat16 if rowwise or dtype not in (torch.float16, torch.float32) else dtype
        )
        torch._scaled_mm(a, b, scale_a = sa, scale_b = sb, out_dtype = out_dtype)


def _float8_compute_dtype(model, module_filter_fn):
    """float16 if the converted layers are float16 or Unsloth upcast a float16 load to float32; else bfloat16."""
    if getattr(model, "_unsloth_original_dtype", None) == torch.float16:
        return torch.float16
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and module_filter_fn(module, name):
            if module.weight.dtype == torch.float16:
                return torch.float16
    return torch.bfloat16


def _recipe_scaling(recipe):
    """'tensorwise' or 'rowwise' for a recipe name or a Float8LinearConfig (by its input cast granularity)."""
    if isinstance(recipe, str):
        return recipe
    try:
        granularity = recipe.cast_config_input.scaling_granularity
        return (
            "rowwise"
            if "AXIS" in str(getattr(granularity, "name", granularity)).upper()
            else "tensorwise"
        )
    except Exception:
        return "rowwise"


def _selected_devices(model, module_filter_fn):
    """Devices of the Linear weights that will be converted (an offloaded CPU embedding is not one of them)."""
    devices = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and module_filter_fn(module, name):
            if module.weight.device not in devices:
                devices.append(module.weight.device)
    return devices


_SQUARE_TRANSPOSE = os.environ.get("UNSLOTH_FLOAT8_SQUARE_TRANSPOSE", "1").strip() != "0"


def _square_transpose_available():
    if not _SQUARE_TRANSPOSE:
        return False
    try:
        from ..kernels.fp8_lora import triton
        from torchao.float8 import float8_ops
    except Exception:
        return False
    return (
        triton is not None
        and callable(getattr(float8_ops, "preprocess_addmm", None))
        and _square_transpose_op() is not None
    )


def _square_transpose_op():
    """Raw Triton launches fail on AOTAutograd fake tensors; the registered op does not."""
    try:
        from ..kernels import fp8_lora  # noqa: F401
    except Exception:
        return None
    return getattr(getattr(torch.ops, "unsloth", None), "fp8_transpose_square", None)


def _square_transpose_routable(t):
    return t.is_cuda and t.dim() == 2 and t.shape[0] > 1 and t.shape[1] > 1


def _install_square_transpose():
    if not _square_transpose_available():
        return False
    from torchao.float8 import float8_ops

    original = float8_ops.preprocess_addmm
    if getattr(original, "_unsloth_square_transpose", False):
        return True
    from torchao.float8.float8_utils import is_row_major

    fp8_transpose_opaque = _square_transpose_op()

    @functools.wraps(original)
    def preprocess_addmm(a, b):
        a_data, b_data = a._data, b._data
        try:
            if (
                _square_transpose_routable(a_data)
                and not is_row_major(a_data.stride())
                and is_row_major(a_data.t().stride())
            ):
                a._data = fp8_transpose_opaque(a_data.t())
            if _square_transpose_routable(b_data) and is_row_major(b_data.stride()):
                b._data = fp8_transpose_opaque(b_data).t()
            return original(a, b)
        finally:
            a._data, b._data = a_data, b_data

    preprocess_addmm._unsloth_square_transpose = True
    preprocess_addmm._unsloth_original = original
    float8_ops.preprocess_addmm = preprocess_addmm
    return True


def _check_hardware(
    device,
    recipe,
    dtype = torch.bfloat16,
):
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "Unsloth: float8_training needs the model on an NVIDIA GPU with compute capability 8.9+; "
            f"the model is on {device}."
        )
    major, minor = torch.cuda.get_device_capability(device)
    name = torch.cuda.get_device_name(device)
    if not _is_rocm_torch(torch) and (major, minor) < (8, 9):
        raise RuntimeError(
            "Unsloth: float8_training needs compute capability 8.9+ (fp8 tensor cores); "
            f"{name} is {major}.{minor}. Train in bfloat16 / float16 instead."
        )
    if (
        not _is_rocm_torch(torch)
        and _recipe_scaling(recipe) == "tensorwise"
        and (major, minor) < (9, 0)
        and not _square_transpose_available()
    ):
        raise RuntimeError(
            "Unsloth: float8_training with tensorwise scaling can give NaN weight gradients on compute capability "
            f"8.9 ({name}) once torch.compile autotunes the fused fp8 cast + transpose kernel in torchao's weight "
            "gradient (mode='max-autotune', TORCHINDUCTOR_MAX_AUTOTUNE=1 or triton.autotune_pointwise). Unsloth's "
            "fp8 transpose that avoids it is off (UNSLOTH_FLOAT8_SQUARE_TRANSPOSE=0) or Triton is missing. "
            "Train in bfloat16 instead."
        )
    if isinstance(recipe, str):
        if _is_rocm_torch(torch) or (major, minor) not in _MEASURED_FASTER.get(recipe, ()):
            where = "ROCm" if _is_rocm_torch(torch) else f"compute capability {major}.{minor}"
            raise RuntimeError(
                f"Unsloth: float8_training = {recipe!r} has not been measured faster than bfloat16 on "
                f"{name} ({where}); it is enabled by name only on L4 / RTX 40 (compute capability 8.9) and "
                "RTX PRO 6000 / RTX 50 class GPUs (12.x). To try it here, pass "
                f"torchao.float8.Float8LinearConfig.from_recipe_name({recipe!r}) as float8_training."
            )
    probe_recipe = f"{_recipe_scaling(recipe)} scaling"
    try:
        if dtype == torch.float16:
            # The float16 output GEMM is a different cuBLAS / CUTLASS path from the bfloat16 one.
            probe_recipe += ", float16 output"
            _probe_float8_gemm(device, recipe, torch.float16)
        else:
            _probe_float8_gemm(device, recipe)
    except Exception as e:
        hint = ""
        if _recipe_scaling(recipe) == "rowwise" and (
            _is_rocm_torch(torch) or (major, minor) >= (9, 0)
        ):
            # Some torch builds (e.g. Windows wheels) ship only the tensorwise _scaled_mm kernel.
            if not _is_rocm_torch(torch) and (major, minor) in _MEASURED_FASTER.get(
                "tensorwise", ()
            ):
                fallback = "float8_training = True (the tensorwise recipe)"
            else:
                fallback = "torchao.float8.Float8LinearConfig.from_recipe_name('tensorwise') as float8_training"
            hint = f" This torch build has no row-wise fp8 GEMM here; use {fallback} instead."
        raise RuntimeError(
            f"Unsloth: float8_training ({probe_recipe}) is not supported by torch {torch.__version__} on "
            f"{torch.cuda.get_device_name(device)} ({type(e).__name__}: {str(e)[:200]}).{hint}"
        ) from e


def _reattach_dispatch_hooks(model, names, dispatch_hooks):
    from accelerate.hooks import add_hook_to_module
    modules = dict(model.named_modules())
    for name in names:
        hook = dispatch_hooks.get(name)
        module = modules.get(name)
        if hook is None or module is None or getattr(module, "_hf_hook", None) is not None:
            continue
        # Skip init_hook: re-placing the reused parameters would re-create them and untie shared ones.
        hook.init_hook = lambda module: module
        try:
            add_hook_to_module(module, hook)
        finally:
            del hook.init_hook


INT8_TRAINING_RECIPE = "int8_rotated_full"
INT8_TRAINING_NAMES = ("int8", INT8_TRAINING_RECIPE)


def _int8_training_refusal(device) -> Optional[str]:
    from ..kernels.int8_lora import int8_lora_supported

    if device is None or device.type != "cuda":
        return f"the model is on {device}, not an NVIDIA GPU"
    why = int8_lora_supported(device)
    if why is not None:
        return why
    gpu = _precision.current_gpu_class(device)
    gate = _precision.get_recipe(INT8_TRAINING_RECIPE).gate(gpu)
    return f"{gpu}: {gate.reason}" if gate.status == "refused" else None


def refuse_int8_training_in_float32(
    float8_training,
    *,
    supports_bfloat16,
    user_float32 = False,
    forced_float32 = False,
    model_type = None,
):
    """Float32 training without autocast would run no int8 GEMM, so refuse before any weights load."""
    if float8_training != INT8_TRAINING_RECIPE or supports_bfloat16:
        return
    if forced_float32:
        raise ValueError(
            f"Unsloth: float8_training = 'int8' cannot train {model_type or 'this model'} on this GPU: it "
            "cannot run in float16 and the GPU has no bfloat16, so full finetuning runs in float32 without "
            "autocast and no int8 GEMM would run. Use a GPU with bfloat16, or drop float8_training."
        )
    if user_float32:
        raise ValueError(
            "Unsloth: float8_training = 'int8' needs float16 or bfloat16 activations, but dtype = "
            "torch.float32 on a GPU without bfloat16 trains in float32 without autocast, so no int8 GEMM "
            "would run. Drop dtype (a float16 load keeps float32 master weights and trains under float16 "
            "autocast, which runs the int8 GEMMs), or drop float8_training."
        )


def convert_model_to_int8_training(model, module_filter_fn = None):
    """Convert eligible nn.Linear layers in place to Int8TrainingLinear; returns the converted module names."""
    from ..kernels.int8_training import Int8TrainingLinear, eligible_linear

    if module_filter_fn is None:
        module_filter_fn = float8_training_filter(model, size_filter = False)
    selected = []
    for name, module in model.named_modules():
        if not module_filter_fn(module, name) or eligible_linear(module) is not None:
            continue
        selected.append((name, module))
    for device in {m.weight.device for _, m in selected}:
        why = _int8_training_refusal(device)
        if why is not None:
            raise RuntimeError(f"Unsloth: float8_training = 'int8' cannot run here ({why}).")
    for _, module in selected:
        # An Accelerate dispatch hook calls the bound forward it saved as _old_forward: rebind it to the new class.
        old = module.__dict__.get("_old_forward")
        module.__class__ = Int8TrainingLinear
        if getattr(old, "__func__", None) is torch.nn.Linear.forward:
            module._old_forward = types.MethodType(Int8TrainingLinear.forward, module)
    converted = [name for name, _ in selected]
    _record_engagement(model, "float8_training:" + INT8_TRAINING_RECIPE, len(converted))
    _require_engagement(
        "float8_training",
        len(converted),
        "no eligible Linear layer: 16-bit, in_features a multiple of 128, out_features at least 128",
    )
    if not converted:
        import warnings
        warnings.warn(
            "Unsloth: float8_training = 'int8' found no eligible Linear layer; the model trains in its "
            "original precision.",
            stacklevel = 2,
        )
    try:
        model._unsloth_float8_linears = converted
    except Exception:
        pass
    return converted


def convert_model_to_float8_training(
    model,
    float8_training = True,
    *,
    size_filter = True,
    module_filter_fn = None,
    check_hardware = True,
):
    """Swap eligible nn.Linear layers for torchao Float8Linear in place; returns the converted module names."""
    recipe = resolve_float8_training(float8_training)
    if recipe is None:
        return []
    if recipe == INT8_TRAINING_RECIPE:
        return convert_model_to_int8_training(model, module_filter_fn = module_filter_fn)
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training
        from torchao.float8.float8_linear import Float8Linear
        if isinstance(convert_to_float8_training, type):
            raise ImportError("torchao is a stand-in")
    except Exception as e:
        from ..import_fixes import require_torchao, torchao_install_hint
        require_torchao("`float8_training`")
        raise ImportError(
            "Unsloth: the installed torchao has no working torchao.float8, which float8_training needs "
            f"({type(e).__name__}: {e}). Update it with {torchao_install_hint(upgrade = True)}"
        ) from e
    from dataclasses import replace

    config = Float8LinearConfig.from_recipe_name(recipe) if isinstance(recipe, str) else recipe
    if getattr(config, "enable_fsdp_float8_all_gather", False):
        # Its weight subclass makes AdamW update a tied weight twice, and safetensors cannot save it.
        raise ValueError(
            "Unsloth: float8_training does not support enable_fsdp_float8_all_gather = True (shared weights "
            "would be updated twice and checkpoints cannot be saved). Use a config with it set to False."
        )
    # The fp8 GEMM of the weight gradient needs token counts that are multiples of 16.
    if not getattr(config, "pad_inner_dim", True):
        config = replace(config, pad_inner_dim = True)
    if module_filter_fn is None:
        module_filter_fn = float8_training_filter(model, recipe, size_filter = size_filter)
    if check_hardware and not getattr(config, "emulate", False):
        devices = _selected_devices(model, module_filter_fn)
        dtype = _float8_compute_dtype(model, module_filter_fn)
        for device in devices or [next((p.device for p in model.parameters()), None)]:
            _check_hardware(device, recipe, dtype)
    if (
        _recipe_scaling(recipe) == "tensorwise"
        and not _is_rocm_torch(torch)
        and any(
            d is not None and d.type == "cuda" and torch.cuda.get_device_capability(d) == (8, 9)
            for d in _selected_devices(model, module_filter_fn)
        )
    ):
        _install_square_transpose()
    # torchao's new Float8Linear drops Accelerate dispatch hooks (device_map / offload); re-attach them.
    dispatch_hooks = {
        name: m._hf_hook
        for name, m in model.named_modules()
        if isinstance(m, torch.nn.Linear) and getattr(m, "_hf_hook", None) is not None
    }
    convert_to_float8_training(model, module_filter_fn = module_filter_fn, config = config)
    converted = [name for name, m in model.named_modules() if isinstance(m, Float8Linear)]
    # Accelerate dispatch-hooked layers (offloaded weights move every forward) keep torchao's per call cast.
    _load_weight_cache().install_float8_weight_cache(
        model, [n for n in converted if n not in dispatch_hooks]
    )
    if dispatch_hooks:
        _reattach_dispatch_hooks(model, converted, dispatch_hooks)
    name = (
        recipe if isinstance(recipe, str) else "Float8LinearConfig(" + _recipe_scaling(recipe) + ")"
    )
    _record_engagement(model, "float8_training:" + name, len(converted))
    # UNSLOTH_STRICT_ENGAGE=1 raises here instead of training in the original precision.
    _require_engagement(
        "float8_training",
        len(converted),
        "no eligible Linear layer: dims divisible by 16 and large enough",
    )
    if not converted:
        import warnings
        warnings.warn(
            "Unsloth: float8_training found no eligible Linear layer (dims divisible by 16 and large enough "
            "for fp8 to pay off); the model trains in its original precision.",
            stacklevel = 2,
        )
    try:
        model._unsloth_float8_linears = converted
    except Exception:
        pass
    return converted


FP8_LORA_RECIPE = "fp8_lora_tensorwise"
_FP8_LORA_BY_NAME = ("tensorwise",)
_FP8_LORA_EXPLICIT = ("fp8_lora", FP8_LORA_RECIPE)
INT8_LORA_RECIPE = "int8_lora_rotated"
_INT8_LORA_NAMES = ("int8_lora", INT8_LORA_RECIPE)


def int8_lora_requested() -> bool:
    """UNSLOTH_LORA_BASE_INT8=1: LoRA on a 16-bit base runs the frozen base GEMMs as rotated int8 (opt-in)."""
    import os
    return os.environ.get("UNSLOTH_LORA_BASE_INT8", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def int8_lora_disabled() -> bool:
    import os
    return os.environ.get("UNSLOTH_LORA_BASE_INT8", "").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    )


# Measured GeForce wins (bf16 accumulates fp32 at half rate there, int8 int32 at full rate); the rest of each class stays opt-in.
INT8_LORA_AUTO_CAPABILITIES = {(12, 0): "RTX 5090", (8, 9): "RTX 4090", (8, 6): "RTX 3090"}
INT8_LORA_AUTO_CLASSES = ("sm120", "sm89", "sm80")
_INT8_LORA_AUTO_FP8_MEASURED = "RTX 5060 Ti 1.4x at Qwen3-1.7B"
_INT8_LORA_AUTO_MEASURED = "RTX 5090 1.44-1.71x, RTX 4090 1.60-1.65x, RTX 3090 1.57x"
# Capability -> (card name token, smallest hidden size where int8 was measured faster); dense models only.
INT8_LORA_AUTO_DATACENTER = {
    (8, 0): ("A100", 2560),
    (8, 9): ("L4", 2048),
    (12, 0): ("PRO 6000", 2560),
}
# Measured families only: Gemma-4 activations round worse in int8 (L4 KLD 0.023-0.027 vs Qwen3-4B 0.0036).
INT8_LORA_AUTO_DATACENTER_FAMILIES = ("qwen3",)
_INT8_LORA_AUTO_DATACENTER_MEASURED = (
    "A100 1.24x at Qwen3-8B, L4 1.29x at Qwen3-4B, RTX PRO 6000 1.22x at Qwen3-8B"
)
_INT8_LORA_NF4_DATACENTER = ("L4",)
_INT8_LORA_NF4_MEASURED = "L4 1.28x at Qwen3-4B"
_INT8_LORA_AUTO_HOST_MARGIN = 4 << 30
_INT8_LORA_AUTO_VRAM_MARGIN = 256 << 20


def _is_geforce(index) -> bool:
    try:
        name = torch.cuda.get_device_name(index).upper()
    except Exception:
        return False
    return "GEFORCE" in name


def _datacenter_entry(index, capability):
    """(card, min_hidden) when this device is the measured data-center card of its capability, else None."""
    entry = INT8_LORA_AUTO_DATACENTER.get(capability)
    if entry is None:
        return None
    try:
        name = torch.cuda.get_device_name(index).upper()
    except Exception:
        return None
    # Word match: "L4" must not match "L40S"; a MIG slice has a fraction of the measured card's compute.
    if " MIG " in f" {name} " or not re.search(rf"\b{entry[0]}\b", name):
        return None
    return entry


def _single_cuda_device(model):
    """The one CUDA device holding every Linear and GPU parameter, else None; host-offloaded embeddings may stay."""
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict):
        gpus = {str(v) for v in device_map.values() if str(v) not in ("cpu", "disk", "meta")}
        if len(gpus) > 1:
            return None
    linears = {
        id(m.weight)
        for m in model.modules()
        if isinstance(m, torch.nn.Linear) and m.weight is not None
    }
    device = None
    for param in model.parameters():
        if param.device.type != "cuda":
            if id(param) in linears:
                return None
            continue
        if device is None:
            device = param.device
        elif param.device != device:
            return None
    return device


def _host_ram_bytes():
    """(total, available) host bytes for this process (cgroup limit, Windows commit headroom)."""
    try:
        from unsloth_zoo.memory_budget import host_memory_bytes
        total, available = host_memory_bytes()
    except Exception:
        import psutil
        memory = psutil.virtual_memory()
        total, available = memory.total, memory.available
    return int(total or 0), int(available)


def _host_ram_available():
    """Host bytes this process can still allocate (cgroup limit, Windows commit headroom)."""
    return _host_ram_bytes()[1]


def _cuda_free_bytes(index):
    from ._utils import usable_cuda_bytes

    # Honours torch.cuda.set_per_process_memory_fraction, not just card-wide free memory.
    return usable_cuda_bytes(index)


def _int8_attach_peak_bytes(model, from_fp8 = False):
    """Largest Linear's quantize_weight peak: int8 codes, 4 fp32 chunk temporaries, plus the 16-bit copy when FP8."""
    head = None
    try:
        head = model.get_output_embeddings()
    except Exception:
        pass
    peak = 0
    for module in model.modules():
        if module is head or not isinstance(module, torch.nn.Linear):
            continue
        weight = getattr(module, "weight", None)
        fp8 = from_fp8 and _fp8_block_linear(module)
        if (
            weight is None
            or weight.dim() != 2
            or (weight.dtype not in (torch.bfloat16, torch.float16) and not fp8)
        ):
            continue
        N, K = weight.shape
        peak = max(peak, N * K * (3 if fp8 else 1) + 16 * min(N, 4096) * K)
    return peak


def _pinned_size(nbytes):
    # Each master is pinned on its own: the host allocator rounds it up like an offloaded optimizer state.
    from ..optimizers.state_offload import _pinned_size as pinned_size
    return pinned_size(nbytes)


def _linear_master_bytes(model, from_fp8 = False):
    head = None
    try:
        head = model.get_output_embeddings()
    except Exception:
        pass
    total = 0
    for module in model.modules():
        if module is head or not isinstance(module, torch.nn.Linear):
            continue
        weight = getattr(module, "weight", None)
        if weight is not None and weight.dtype in (torch.bfloat16, torch.float16):
            total += _pinned_size(weight.numel() * weight.element_size())
        elif from_fp8 and _fp8_block_linear(module):
            total += _pinned_size(weight.numel() * 2)
    return total


INT8_LORA_NF4_PENDING = "pending"
INT8_LORA_NF4_ON = "int8"
INT8_LORA_NF4_OFF = "4bit"
_INT8_LORA_NF4_HEADROOM = 1 << 30


# Headroom for the estimate's error and other programs: 1/16 of the card above 8 GB.
_INT8_LORA_NF4_PART_MARGIN = 512 << 20
# Measured (RTX 3070, Llama 3.2 3B, half the layers in int8): 18 s more compiles, won back by ~step 36.
_INT8_LORA_NF4_PART_STEPS = 20
_LAYER_INDEX = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.")


def int8_lora_from_4bit_disabled() -> bool:
    return os.environ.get("UNSLOTH_LORA_BASE_INT8_FROM_4BIT", "").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    )


def _nvfp4_linear(module) -> bool:
    from ..kernels.int8_lora import _nvfp4_base
    return isinstance(module, torch.nn.Linear) and _nvfp4_base(module)


def _nf4_linear(module) -> bool:
    """A packed base the int8 weights are made from: bitsandbytes NF4, NVFP4, or the FP8 layers beside NVFP4 ones."""
    if type(module).__name__ == "_UnslothNVFP4Linear":
        return _nvfp4_linear(module)
    from ..kernels.int8_lora import _fp8_row_base

    if _fp8_row_base(module):
        return isinstance(module, torch.nn.Linear)
    weight = getattr(module, "weight", None)
    return (
        isinstance(module, torch.nn.Linear)
        and type(weight).__name__ == "Params4bit"
        and getattr(weight, "quant_state", None) is not None
        # Measured on NF4 only: an FP4 base keeps its 4-bit kernels.
        and getattr(weight.quant_state, "quant_type", "nf4") == "nf4"
    )


def _nf4_base_convertible(model) -> bool:
    from ..kernels.int8_lora import _fp8_row_base

    seen = False
    for module in model.modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if getattr(type(module), "_unsloth_mxfp4_packed_linear", False):
            return False
        weight = getattr(module, "weight", None)
        if weight is None:
            continue
        if _nf4_linear(module):
            # FP8 layers only follow a 4-bit base: an all-FP8 model keeps its own kernels.
            seen = seen or not _fp8_row_base(module)
        elif (
            type(weight).__name__ == "Int8Params"
            or getattr(weight, "quant_state", None) is not None
            or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        ):
            return False
    return seen


def _nf4_master_bytes(model) -> int:
    return sum(
        _pinned_size(m.weight.numel() * m.weight.element_size())
        for m in model.modules()
        if _nf4_linear(m)
    )


# Here the automatic int8 base fails its first checkpointed step at long sequences, so it stays off.
INT8_LORA_AUTO_PER_BLOCK_SWAP = "offload_layers packed the layers in host RAM one block at a time, where the int8 base is not supported yet"


def int8_lora_auto_reason(
    model,
    full_finetuning = False,
    qat_scheme = None,
    fast_inference = False,
    stage = False,
    asked = False,
):
    """Why LoRA on `model` keeps the base as loaded, None: int8. `stage`: `model` is one pipeline stage, adapter included.
    `asked`: the user named int8, so an unmeasured card is no reason."""
    import os

    if model is None:
        return "no model"
    if int8_lora_disabled():
        return "UNSLOTH_LORA_BASE_INT8=0"
    if _model_attr(model, "_unsloth_block_swap_per_block", bool):
        return INT8_LORA_AUTO_PER_BLOCK_SWAP
    if not torch.cuda.is_available() or _is_rocm_torch(torch):
        return "not an NVIDIA GPU"
    if full_finetuning:
        return "full finetuning trains the base weight"
    if qat_scheme is not None:
        return "QAT fake-quantizes the base weight"
    if fast_inference:
        return "fast_inference shares the weights with vLLM"
    if not stage and getattr(model, "peft_config", None):
        return "an adapter was loaded (inference or resumed training keeps the loaded precision)"
    from .int8_lora_ddp import local_ranks, plain_ddp_launch

    try:
        ddp = stage or int(os.environ.get("WORLD_SIZE", "1")) > 1
    except ValueError:
        return "multi-GPU run"
    if not stage and (_parallel_layout_requested() or (ddp and not plain_ddp_launch())):
        return "multi-GPU run"
    # Before any `weight` read: on packed GGUF/MXFP4 Linears that decodes the matrix.
    from_fp8 = from_nf4 = False
    if _loaded_base_kind(model) is not None:
        from_fp8 = _fp8_base_convertible(model)
        if from_fp8 and ddp:
            return "an FP8 checkpoint keeps its loaded precision on several GPUs"
        if not from_fp8:
            from_nf4 = _nf4_base_convertible(model)
            if not from_nf4:
                return "the base is not a 16-bit model"
            if int8_lora_from_4bit_disabled():
                return "UNSLOTH_LORA_BASE_INT8_FROM_4BIT=0"
    device = _single_cuda_device(model)
    if device is None:
        return "the model is not on one CUDA device"
    index = device.index if device.index is not None else torch.cuda.current_device()
    capability = tuple(torch.cuda.get_device_capability(index))
    gpu = _precision.gpu_class(capability)
    datacenter = None
    if not asked:
        if gpu not in INT8_LORA_AUTO_CLASSES:
            return f"{gpu} is not measured for the automatic int8 base"
        geforce = _is_geforce(index)
        # sm_121 (GB10) is in the sm120 class but unmeasured: offload frees nothing there.
        if geforce and capability not in INT8_LORA_AUTO_CAPABILITIES:
            return f"sm_{capability[0]}{capability[1]} is not measured for the automatic int8 base"
        datacenter = None if geforce else _datacenter_entry(index, capability)
        if not geforce and datacenter is None:
            if capability not in INT8_LORA_AUTO_CAPABILITIES:
                return (
                    f"sm_{capability[0]}{capability[1]} is not measured for the automatic int8 base"
                )
            return "not a GeForce card and not a measured data-center card"
        if from_nf4 and not geforce and datacenter[0] not in _INT8_LORA_NF4_DATACENTER:
            return f"a 4-bit base moves to the int8 kernels only on GeForce cards and {', '.join(_INT8_LORA_NF4_DATACENTER)}"
        if _precision.get_recipe(INT8_LORA_RECIPE).gate(gpu).status not in ("explicit", "named"):
            return f"the int8 LoRA base is not measured on {gpu}"
    why = int8_lora_unavailable(gpu, device = torch.device("cuda", index))
    if why is not None:
        return why
    from ..kernels import int8_lora

    hidden = _model_hidden_size(model)
    if hidden is None or hidden < int8_lora.MIN_HIDDEN:
        return f"hidden size {hidden} is below {int8_lora.MIN_HIDDEN}"
    if datacenter is not None:
        if from_fp8:
            return f"an FP8 checkpoint keeps its loaded precision on {datacenter[0]} (measured on 16-bit bases)"
        why = int8_lora_auto_datacenter_refusal(getattr(model, "config", None), index)
        if why is not None:
            return why
    fp8_kernels = _load_fp8_lora_kernels()
    if fp8_kernels is None or not _masters_may_offload(fp8_kernels, ddp):
        return "the 16-bit masters cannot move to host RAM (the int8 codes would add GPU memory)"
    return _int8_lora_auto_no_room(
        model, index, from_fp8 = from_fp8, from_nf4 = from_nf4, ranks = local_ranks() if ddp else 1
    )


def _masters_may_offload(fp8_kernels, ddp):
    # Under DDP each rank owns whole weights: DDP leaves the frozen ones out (_exclude_frozen_from_ddp).
    return fp8_kernels.offload_supported(ddp = True) if ddp else fp8_kernels.offload_supported()


def _int8_lora_auto_no_room(
    model,
    index,
    from_fp8 = False,
    from_nf4 = False,
    ranks = 1,
):
    """Why the masters of `ranks` processes do not fit in host RAM, or converting a layer in GPU memory, else None."""
    try:
        available = _host_ram_available()
    except Exception:
        return "free host RAM is unknown"
    if from_nf4:
        masters = _nf4_master_bytes(model) + _linear_master_bytes(model)
        need = ranks * masters + _INT8_LORA_AUTO_HOST_MARGIN
        if available < need:
            return f"{available / 2**30:.1f} GiB free host RAM, the 4-bit masters need {need / 2**30:.1f} GiB"
        return None
    need = ranks * _linear_master_bytes(model, from_fp8) + _INT8_LORA_AUTO_HOST_MARGIN
    if available < need:
        return f"{available / 2**30:.1f} GiB free host RAM, the 16-bit masters need {need / 2**30:.1f} GiB"
    # Each Linear quantizes before its master leaves the GPU: setup must not OOM where 16-bit LoRA trains.
    try:
        free_vram = _cuda_free_bytes(index)
    except Exception:
        return "free GPU memory is unknown"
    need = _int8_attach_peak_bytes(model, from_fp8) + _INT8_LORA_AUTO_VRAM_MARGIN
    if free_vram < need:
        return f"{free_vram / 2**20:.0f} MiB free GPU memory, converting a layer needs {need / 2**20:.0f} MiB"
    return None


def int8_lora_auto_datacenter_refusal(config, index):
    """Why the automatic int8 base stays off on a measured data-center card, else None."""
    try:
        capability = tuple(torch.cuda.get_device_capability(index))
        if _is_geforce(index):
            return None
    except Exception:
        return None
    entry = _datacenter_entry(index, capability)
    if entry is None:
        return None
    card, min_hidden = entry
    text = getattr(config, "text_config", None) or config
    hidden = getattr(text, "hidden_size", None)
    if not isinstance(hidden, int) or hidden < min_hidden:
        return f"hidden size {hidden} is below {min_hidden}, where the int8 base was not measured faster on {card}"
    if _precision.num_experts_of(config):
        return (
            f"a mixture-of-experts model (its experts stay 16 bit; not measured faster on {card})"
        )
    family = _int8_auto_family(config)
    if family not in INT8_LORA_AUTO_DATACENTER_FAMILIES:
        return f"model family {family} is not measured for the automatic int8 base on {card}"
    return None


def _int8_auto_family(config):
    family = getattr(config, "model_type", None) or getattr(
        getattr(config, "text_config", None), "model_type", None
    )
    return family if isinstance(family, str) else None


# Each int8 call has a fixed cost that its GEMM only wins back above a token count.
_INT8_LORA_AUTO_MIN_TOKENS_AT_2048 = 1024
_INT8_LORA_AUTO_MIN_TOKENS_EXPONENT = 1.3
_INT8_LORA_AUTO_REFERENCE_SMS = 128  # RTX 4090; wider cards keep its floor
# Full-rate bf16 moves the crossover up on this card.
_INT8_LORA_AUTO_CARD_MIN_TOKENS = {"PRO 6000": 2048}


def _multiprocessor_count(device):
    try:
        return int(torch.cuda.get_device_properties(device).multi_processor_count)
    except Exception:
        return None


def int8_lora_auto_min_tokens(
    hidden,
    sms = None,
    device = None,
):
    """Tokens per micro-batch below which the automatic int8 base is slower than bfloat16."""
    import os

    override = os.environ.get("UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS", "").strip()
    if override:
        try:
            return max(0, int(override))
        except ValueError:
            pass
    if not isinstance(hidden, int) or hidden <= 0:
        hidden = 2048
    floor = (
        _INT8_LORA_AUTO_MIN_TOKENS_AT_2048 * (2048 / hidden) ** _INT8_LORA_AUTO_MIN_TOKENS_EXPONENT
    )
    if isinstance(sms, int) and sms > 0:
        floor *= min(1.0, sms / _INT8_LORA_AUTO_REFERENCE_SMS)
    return max(int(floor), _card_min_tokens(device))


def _card_min_tokens(device):
    if not isinstance(device, torch.device) or device.type != "cuda":
        return 0
    try:
        index = device.index if device.index is not None else torch.cuda.current_device()
        if _is_geforce(index):
            return 0
        entry = _datacenter_entry(index, tuple(torch.cuda.get_device_capability(index)))
    except Exception:
        return 0
    return _INT8_LORA_AUTO_CARD_MIN_TOKENS.get(entry[0], 0) if entry else 0


def _whole_batch(inputs):
    """Shape of the trainer's one batch: ORPO/CPO join chosen + rejected; KTO/BCO use completion_input_ids."""
    from collections.abc import Mapping

    if not isinstance(inputs, Mapping):
        return inputs
    if any(isinstance(inputs.get(k), torch.Tensor) for k in ("input_ids", "inputs_embeds")):
        return inputs
    rows = [inputs.get(k) for k in ("chosen_input_ids", "rejected_input_ids")]
    pair = all(isinstance(x, torch.Tensor) and x.dim() == 2 for x in rows)
    if not pair:
        rows = [inputs.get("completion_input_ids")]
        if not (isinstance(rows[0], torch.Tensor) and rows[0].dim() == 2):
            return inputs
    length = max(x.shape[1] for x in rows)
    prompt = inputs.get("prompt_input_ids")
    # DPO before TRL 1.0 keeps the prompt out of both answers and has no labels.
    if pair and "chosen_labels" not in inputs and isinstance(prompt, torch.Tensor):
        length += prompt.shape[-1]
    return {"input_ids": torch.empty(sum(x.shape[0] for x in rows), length, device = "meta")}


def _micro_batch_tokens(inputs):
    """Rows every frozen-base GEMM sees in this micro-batch (padding included), else None."""
    from collections.abc import Mapping

    if not isinstance(inputs, Mapping):
        return None
    ids = inputs.get("input_ids")
    if isinstance(ids, torch.Tensor) and ids.dim() >= 1:
        return int(ids.numel())
    embeds = inputs.get("inputs_embeds")
    if isinstance(embeds, torch.Tensor) and embeds.dim() >= 2:
        return int(embeds.numel() // max(embeds.shape[-1], 1))
    return None


def _int8_revert_reserve_bytes(model, inputs):
    """The first training step's working memory in bytes, None when it cannot be estimated."""
    from ._utils import _training_reserve_bytes, estimate_training_reserve_bytes

    if estimate_training_reserve_bytes is None:
        return None
    ids = inputs.get("input_ids") if hasattr(inputs, "get") else None
    if isinstance(ids, torch.Tensor) and ids.dim() >= 2:
        rows, seq = int(ids.shape[0]), int(ids.shape[-1])
    else:
        rows, seq = 1, _micro_batch_tokens(inputs)
    try:
        reserve, _ = _training_reserve_bytes(
            model, max(seq or 1, 1), trainable = True, batch_size = max(rows, 1)
        )
        return int(reserve)
    except Exception:
        return None


def _int8_masters_fit_on_device(
    bases,
    device,
    reserve = 0,
    headroom = 512 * 1024 * 1024,
):
    """Whether the 16-bit masters fit on the GPU with the first step's reserve; False (keeps int8) if probing fails."""
    if not isinstance(device, torch.device) or device.type != "cuda":
        return True
    try:
        masters = codes = 0
        for module in bases:
            state = module.__dict__.get("_unsloth_fp8_lora")
            if state is not None:
                sizes = state.resident_bytes(module)
                masters += sizes["master_host"]
                codes += sizes.get("int8", sizes["fp8"])
        usable = _cuda_free_bytes(device)
    except Exception:
        return False
    if masters == 0:
        return True  # nothing to allocate: the switch only frees the int8 codes
    need = masters
    if masters > codes:
        if reserve is None:
            return False
        need = max(masters, masters - codes + int(reserve))
    return need + headroom <= usable


def _int8_masters_to_device(bases):
    """Bring offloaded 16-bit masters back to the GPU; on any error the moved ones return to host RAM."""
    moved = []
    try:
        for module in bases:
            state = module.__dict__.get("_unsloth_fp8_lora")
            if state is None or not getattr(state, "offloaded", False):
                continue
            if getattr(type(state), "_unsloth_int8_streamed", False):
                continue  # its 16-bit copy already has a place on the card
            # Registered before the copy: an interrupt inside restore() still rolls this layer back.
            moved.append((module, state, module.weight.data))
            state.restore(module)
    except BaseException:
        _int8_masters_back_to_host(moved)
        raise
    return moved


def _int8_masters_back_to_host(moved):
    # Reattaches each master's original host tensor without allocating, so the roll back cannot run out of memory.
    with torch.no_grad():
        for module, state, host in reversed(moved):
            if module.__dict__.get("_unsloth_fp8_lora") is not state:
                continue
            module.weight.data = host
            state.offloaded = True
            state._key = state._weight_key(module.weight)
    moved.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


_STREAMED_INT8_OFF = "_unsloth_int8_lora_streamed_off"
_STREAMED_INT8_RUN = "_unsloth_int8_lora_micro_batches"
# Measured (RTX 3060, Qwen4-35B-A3B, 28 of 40 layers offloaded): 11 to 32 s more compiles, 0.07 s a step won at 1,024 tokens, 0.19 s at 2,048.
_STREAMED_INT8_RUN_TOKENS = 1 << 19


def _settle_streamed_int8(owner, bases, tokens, hidden, device):
    streamed = [
        module
        for module in bases
        if getattr(type(module.__dict__.get("_unsloth_fp8_lora")), "_unsloth_int8_streamed", False)
    ]
    left = owner.__dict__.get(_STREAMED_INT8_RUN)
    if not streamed or (
        tokens >= int8_lora_auto_min_tokens(hidden, None, device)
        and (left is None or left * tokens >= _STREAMED_INT8_RUN_TOKENS)
    ):
        return
    kernels = _load_fp8_lora_kernels()
    for module in streamed:
        kernels.detach_fp8_lora_base(module)
        module.__dict__.pop("_unsloth_fused_lora_forward", None)
    gone = {id(module) for module in streamed}
    owner.__dict__["_unsloth_fp8_lora_bases"] = tuple(m for m in bases if id(m) not in gone)
    # enable_fp8_lora must not convert them again.
    owner.__dict__[_STREAMED_INT8_OFF] = True


def settle_int8_lora_auto(model, inputs):
    """At the first training step, put an automatic int8 base back to 16-bit if the micro-batch is too small to win."""
    if model is None or _model_attr(model, "_unsloth_int8_lora_auto", bool) is not True:
        return None
    inputs = _whole_batch(inputs)
    from . import int8_lora_ddp

    if int8_lora_ddp.mode(model) == int8_lora_ddp.INT8_LORA_DDP_PENDING:
        # Launched like DDP, but another backend wraps the model: as loaded.
        return int8_lora_ddp.stay(model)
    if _model_attr(model, "_unsloth_int8_lora_nf4", str) == INT8_LORA_NF4_PENDING:
        return _settle_int8_lora_nf4(model, inputs)
    owner = _fp8_lora_owner(model)
    bases = owner.__dict__.get("_unsloth_fp8_lora_bases")
    if not bases:
        return None
    tokens = _micro_batch_tokens(inputs)
    if tokens is None:
        return None
    hidden = _model_hidden_size(model)
    device = getattr(bases[0].__dict__.get("_unsloth_fp8_lora"), "device", None)
    is_cuda = isinstance(device, torch.device) and device.type == "cuda"
    sms = _multiprocessor_count(device) if is_cuda else None
    floor = int8_lora_auto_min_tokens(hidden, sms, device if is_cuda else None)
    if tokens >= floor:
        _settle_streamed_int8(owner, bases, tokens, hidden, device if is_cuda else None)
        return "int8"
    reserve = _int8_revert_reserve_bytes(model, inputs) if is_cuda else 0
    if not _int8_masters_fit_on_device(bases, device, reserve = reserve):
        print(
            f"Unsloth: {tokens} tokens per micro-batch is below the int8 LoRA floor ({floor}), but the 16-bit "
            "weights plus the first step's memory do not fit on the GPU; keeping the int8 base."
        )
        return "int8"
    dtype = getattr(getattr(bases[0], "weight", None), "dtype", None)
    try:
        moved = _int8_masters_to_device(bases)
    except out_of_memory_errors() as error:
        # Rolled back: every layer is int8 again with its master in host RAM, as before the attempt.
        print(
            f"Unsloth: moving the 16-bit weights back to the GPU ran out of memory ({error}); "
            "keeping the int8 LoRA base."
        )
        return "int8"
    try:
        restore_fp8_lora_for_inference(model)
    except BaseException:
        _int8_masters_back_to_host(moved)
        raise
    for module in model.modules():
        module.__dict__.pop("_unsloth_fused_lora_forward", None)
    # enable_fp8_lora (for_training) must not convert it again.
    owner.__dict__["_unsloth_int8_lora_auto_small_batch"] = tokens
    for target in (model, owner):
        try:
            target._unsloth_int8_lora_auto = False
        except Exception:
            pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _record_engagement(model, INT8_LORA_RECIPE, 0, detail = {"skipped": "small micro-batch"})
    name, short = ("float16", "fp16") if dtype == torch.float16 else ("bfloat16", "bf16")
    print(
        f"Unsloth: {tokens} tokens per micro-batch is below {floor} (hidden size {hidden}), where the int8 LoRA "
        f"base was measured slower than {name}; training this run in {name}. Larger batches (or packing) "
        "keep int8; UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS=0 keeps int8 at any batch."
    )
    return short


def _nf4_int8_candidates(model, exact = None):
    from ..kernels import int8_lora

    out = []
    exact = int8_exact_linears(model) if exact is None else exact
    for module in model.modules():
        base = getattr(module, "base_layer", None)
        if base is None or not hasattr(module, "lora_A") or not _nf4_linear(base):
            continue
        if id(base) in exact:
            continue
        if int8_lora.nf4_eligible_base(base) is None:
            out.append(base)
    return out


_INT8_EXACT = "_unsloth_int8_exact_linears"
_INT8_EXACT_REPORTED = "_unsloth_int8_exact_reported"
_INT8_SPIKE_MIN_BLOCKS = 8
_INT8_SPIKE_RATIO = 30.0


def _int8_spike_blocks(rows):
    """Blocks whose MLP writes the first token's huge activation; the last quarter only takes it out again."""
    import math
    import statistics

    votes = {}
    for peaks in rows:
        if len(peaks) < _INT8_SPIKE_MIN_BLOCKS or not all(math.isfinite(x) for x in peaks):
            return []
        floor = max(statistics.median(peaks) * _INT8_SPIKE_RATIO, max(peaks) / 10)
        for i, x in enumerate(peaks[: len(peaks) - len(peaks) // 4]):
            votes[i] = votes.get(i, 0) + (x > floor)
    return [i for i, n in sorted(votes.items()) if 2 * n > len(rows)]


def _first_token_ids(model, vocab):
    config = getattr(model, "config", None)
    ids = [100, 300, 1000, 3000, 10000, 30000]
    for cfg in (config, getattr(config, "text_config", None)):
        token = getattr(cfg, "bos_token_id", None)
        if isinstance(token, int) and 0 <= token < vocab:
            ids[0] = token
    return [i % vocab for i in ids]


def _mlp_output_linear(module, hidden):
    inp = getattr(module, "in_features", None)
    return (
        isinstance(inp, int)
        and inp > hidden
        and getattr(module, "out_features", None) == hidden
        and not hasattr(module, "lora_A")
    )


def _nothing_compiles():
    # Never import _block_compile here: importing it hooks DDP, and one rank doing so alone hangs the rest.
    blocks = sys.modules.get(f"{__package__}._block_compile")
    if blocks is not None:
        return blocks.graphs_quiet(stock = True)
    return torch.compiler.set_stance("force_eager")


def _probe_first_token(model):
    _, decoder = _precision.selectors._language_roots(model)
    prefix, count = _precision.selectors.decoder_layers(model)
    hidden, embedding = _model_hidden_size(model), model.get_input_embeddings()
    if prefix is None or hidden is None or embedding is None:
        return None
    if getattr(getattr(model, "config", None), "is_encoder_decoder", False):
        return None
    if count < _INT8_SPIKE_MIN_BLOCKS:
        return {}
    sharded = _tensor_parallel_shards(
        model
    )  # its forward runs over the shards, on every rank at once
    if (_parallel_layout_requested() and not (sharded and _tensor_parallel_alone())) or any(
        p.is_meta or (hasattr(p, "placements") and not sharded) for p in model.parameters()
    ):
        return None
    ids = _first_token_ids(model, embedding.weight.shape[0])
    names = {id(module): name for name, module in model.named_modules()}
    blocks, writers, peaks, hooks = model.get_submodule(prefix), {}, {}, []
    # The blocks' device: a tight GPU keeps the embedding in host RAM.
    device = next(blocks.parameters()).device
    dtype = next(
        (p.dtype for p in blocks.parameters() if p.dtype in (torch.bfloat16, torch.float16)),
        torch.bfloat16,
    )
    cards = sorted({p.get_device() for p in model.parameters() if p.is_cuda})
    training = [m for m in model.modules() if m.training]

    def watch(i):
        def hook(module, args, output):
            output = output[0] if isinstance(output, (tuple, list)) else output
            if output.shape[0] == len(ids):
                top = output.detach().abs().reshape(len(ids), -1).amax(1)
                peaks[i] = top if i not in peaks else torch.maximum(peaks[i], top)

        return hook

    try:
        for i, block in enumerate(blocks):
            for child in block.children():
                found = [m for m in child.modules() if _mlp_output_linear(m, hidden)]
                if found and "attn" not in names[id(child)].rsplit(".", 1)[-1]:
                    writers.setdefault(i, []).extend(found)
                    hooks.append(child.register_forward_hook(watch(i)))
        if not writers:
            return {}
        # No gradient checkpointing: its offload buffers expect a backward.
        for module in training:
            module.training = False
        with (
            torch.no_grad(),
            torch.random.fork_rng(devices = cards),
            torch.autocast(device.type, dtype = dtype),
            _nothing_compiles(),
        ):
            rows = torch.tensor(ids, device = device)[:, None]
            decoder(input_ids = rows, use_cache = False)
    finally:
        for module in training:
            module.training = True
        for hook in hooks:
            hook.remove()
    if len(peaks) != len(writers):
        return None
    order = sorted(writers)
    rows = torch.stack([peaks[i].float().cpu() for i in order], 1).tolist()
    return {id(m): names[id(m)] for k in _int8_spike_blocks(rows) for m in writers[order[k]]}


def int8_exact_linears(model):
    """Linears to keep out of int8: MLP outputs writing the first token's huge activation, or all if the probe fails"""
    if os.environ.get("UNSLOTH_INT8_LORA_EXACT", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return frozenset()
    owner = _fp8_lora_owner(model).__dict__
    found = owner.get(_INT8_EXACT)
    if found is None:
        try:
            hidden = _model_hidden_size(model)
            if hidden is None or not any(
                hasattr(m, "lora_A") and _mlp_output_linear(getattr(m, "base_layer", None), hidden)
                for m in model.modules()
            ):
                return frozenset()  # not cached: a later adapter may target them
            try:
                found = _probe_first_token(model)
            except Exception:
                found = None
            if found is None:
                found = _kept_16bit_writers(model)
        except Exception:
            found = {}
        owner[_INT8_EXACT] = found
    return frozenset(found)


def report_int8_exact_linears(model, kept):
    owner = _fp8_lora_owner(model).__dict__
    found = owner.get(_INT8_EXACT) or {}
    short = sorted(
        re.sub(r"^(base_model\.model\.)?|\.base_layer$", "", found[i]) for i in kept if i in found
    )
    if not short or owner.get(_INT8_EXACT_REPORTED):
        return
    owner[_INT8_EXACT_REPORTED] = True
    one = len(short) == 1
    print(
        f"Unsloth: {', '.join(short)} {'stays' if one else 'stay'} out of int8: {'it writes' if one else 'they write'} "
        f"the first token's largest activation, where rounding costs accuracy. UNSLOTH_INT8_LORA_EXACT=0 rounds "
        f"{'it' if one else 'them'} too."
    )


def _kept_16bit_writers(model):
    hidden = _model_hidden_size(model)
    modules = list(model.named_modules())
    if hidden is None or not any(_nf4_linear(m) for _, m in modules):
        return {}
    return {
        id(m): name
        for name, m in modules
        if isinstance(m, torch.nn.Linear)
        and not _nf4_linear(m)
        and m.out_features == hidden
        and m.in_features > hidden
    }


def _nf4_int8_16bit_peak(model):
    peak = 0
    for module in model.modules():
        base = getattr(module, "base_layer", None)
        weight = getattr(base, "weight", None)
        if (
            base is None
            or not hasattr(module, "lora_A")
            or _nf4_linear(base)
            or not isinstance(weight, torch.Tensor)
            or weight.dtype not in (torch.bfloat16, torch.float16)
            or weight.dim() != 2
        ):
            continue
        N, K = weight.shape
        peak = max(peak, N * K + 16 * min(N, 4096) * K)
    return peak


def _nf4_int8_16bit_shrink(model):
    from ..kernels import int8_lora
    from . import int8_lora_ddp

    try:
        if not _masters_may_offload(
            _load_fp8_lora_kernels(), int8_lora_ddp.mode(model) is not None
        ):
            return 0
    except Exception:
        return 0
    try:
        is_hp = _precision.hp_filter(model, _precision.get_recipe(INT8_LORA_RECIPE).hp_layers)
    except Exception:
        is_hp = lambda module, fqn: False
    tower_skips = _int8_tower_skips(model)
    exact = int8_exact_linears(model)
    codes = 2 if int8_lora._CACHE_T else 1
    freed = 0
    for name, module in model.named_modules():
        base = getattr(module, "base_layer", None)
        weight = getattr(base, "weight", None)
        if (
            base is None
            or not hasattr(module, "lora_A")
            or _nf4_linear(base)
            or not isinstance(weight, torch.Tensor)
            or weight.dim() != 2
            or not weight.is_cuda
            or "_unsloth_fp8_lora" in base.__dict__
            or id(base) in exact
            or _has_variant(module)
            or int8_lora.eligible_base(base) is not None
            # The same skips as _enable_fp8_lora: those stay in 16 bit.
            or _name_in(name, tower_skips)
            or is_hp(base, name + ".base_layer")
            or is_hp(module, name)
        ):
            continue
        N, K = weight.shape
        freed += max(0, (weight.element_size() - codes) * N * K - 4 * N)
    return freed


def _nf4_int8_growth(bases):
    from ..kernels import int8_lora

    codes = 2 if int8_lora._CACHE_T else 1
    rows = int8_lora.QUANTIZE_ROWS
    grow = peak = 0
    for base in bases:
        weight, quant_state = base.weight, int8_lora._packed_quant_state(base)
        N, K = (int(x) for x in quant_state.shape)
        grow += codes * N * K + 4 * N - weight.numel() * weight.element_size()
        decoded = min(N, rows) if int8_lora.nf4_row_tiles(weight, quant_state, rows) else N
        peak = max(peak, codes * N * K + 2 * decoded * K + 16 * min(N, rows) * K)
    return grow, peak


def _mark_int8_lora_nf4(model, owner, mode):
    for target in (model, owner):
        try:
            target._unsloth_int8_lora_nf4 = mode
            if mode == INT8_LORA_NF4_OFF:
                target._unsloth_int8_lora_auto = False
        except Exception:
            pass


def _undo_int8_lora_conversion(model, owner, failure):
    try:
        attached = tuple(m for m in model.modules() if "_unsloth_fp8_lora" in m.__dict__)
        for module in attached:
            state = module.__dict__["_unsloth_fp8_lora"]
            for name in ("wq", "ws", "wqt", "_key"):
                if hasattr(state, name):
                    setattr(state, name, None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        owner.__dict__["_unsloth_fp8_lora_bases"] = attached
        restore_fp8_lora_for_inference(model)
    except BaseException as error:
        _mark_int8_lora_nf4(model, owner, INT8_LORA_NF4_OFF)
        raise Int8LoRAConversionError(
            f"Unsloth: undoing a failed int8 LoRA base conversion ({failure}) failed too: {error}. "
            "UNSLOTH_LORA_BASE_INT8_FROM_4BIT=0 keeps the 4-bit kernels."
        ) from error


def _nf4_int8_fits(
    model,
    bases,
    reserve,
    owner = None,
):
    """With `owner`, embedding tables may move to host RAM to make it fit."""
    device = bases[0].weight.device
    grow, peak = _nf4_int8_growth(bases)
    peak = max(peak, _nf4_int8_16bit_peak(model))
    try:
        usable = _cuda_free_bytes(
            device.index if device.index is not None else torch.cuda.current_device()
        )
    except Exception:
        return False, "free GPU memory is unknown"
    need = max(grow, 0) + max(int(reserve), peak) + _INT8_LORA_NF4_HEADROOM
    if (
        usable < need
        and owner is not None
        and make_room_with_tables(model, owner, bases, need - usable)
    ):
        usable = _cuda_free_bytes(
            device.index if device.index is not None else torch.cuda.current_device()
        )
    if usable < need:
        return False, (
            f"the int8 weights add {grow / 2**30:.1f} GiB and this step needs about {reserve / 2**30:.1f} GiB, "
            f"{usable / 2**30:.1f} GiB of GPU memory is free"
        )
    return True, None


def _longest_row_tokens(
    dataset,
    cap,
    truncates = True,
):
    try:
        import pyarrow.compute as pc

        if "input_ids" not in dataset.column_names or dataset.format.get("type") == "custom":
            return cap
        lengths = pc.list_value_length(dataset.data.column("input_ids"))
        if (
            getattr(dataset, "_indices", None) is not None
        ):  # filter() / select() keep the dropped rows
            lengths = lengths.take(dataset._indices.column(0))
        longest = pc.max(lengths).as_py()
        if not longest:
            return cap
        longest = -(-int(longest) // 256) * 256
        return min(cap, longest) if truncates else longest
    except Exception:
        return cap


def note_longest_int8_batch(trainer):
    from ._utils import _trainer_batch, _trainer_generates_or_teaches

    model = getattr(trainer, "model", None)
    if _model_attr(model, "_unsloth_int8_lora_auto", bool) is True:
        state = getattr(trainer, "state", None)
        total, done = getattr(state, "max_steps", None), getattr(state, "global_step", 0)
        if isinstance(total, int) and isinstance(done, int) and total > done:
            per_step = getattr(getattr(trainer, "args", None), "gradient_accumulation_steps", 1)
            left = (total - done) * max(int(per_step or 1), 1)
            _fp8_lora_owner(model).__dict__[_STREAMED_INT8_RUN] = left
    if _model_attr(model, "_unsloth_int8_lora_nf4", str) != INT8_LORA_NF4_PENDING:
        return
    if _trainer_generates_or_teaches(trainer):
        keep_tables(_fp8_lora_owner(model))
        return  # its step also holds a KV cache or a second model
    _, rows, seq_len, _ = _trainer_batch(trainer)
    if isinstance(seq_len, int) and seq_len > 0 and isinstance(rows, int) and rows > 0:
        # A plain Trainer has no length argument: `seq_len` is the model's, and longer rows are not cut.
        args = getattr(trainer, "args", None)
        truncates = any(getattr(args, name, None) for name in ("max_length", "max_seq_length"))
        seq_len = _longest_row_tokens(getattr(trainer, "train_dataset", None), seq_len, truncates)
        owner = _fp8_lora_owner(model).__dict__
        owner["_unsloth_int8_lora_longest"] = (rows, seq_len)
        steps = getattr(getattr(trainer, "state", None), "max_steps", None)
        steps = steps if isinstance(steps, int) and steps > 0 else None
        owner["_unsloth_int8_lora_steps"] = steps
        done = getattr(getattr(trainer, "state", None), "global_step", None) or 0
        note_steps_left(_fp8_lora_owner(model), steps and steps - done)


def _nf4_int8_layers(model, bases):
    wanted = {id(base) for base in bases}
    layers = {}
    for name, module in model.named_modules():
        base = getattr(module, "base_layer", None)
        if id(base) in wanted:
            match = _LAYER_INDEX.search(name + ".")
            layers.setdefault(int(match.group(1)) if match else name, []).append(base)
    return layers


def _nf4_int8_part_too_short(owner, part, count):
    """Whether the run has too few steps to win back the compiles of a base that is only partly in int8."""
    steps = owner.__dict__.get("_unsloth_int8_lora_steps")
    return part < count and steps is not None and steps * part < _INT8_LORA_NF4_PART_STEPS * count


def _nf4_int8_part(model, bases, reserve):
    """Bases of as many whole layers as fit in int8 beside `reserve`; a 16-bit shrink may only come after growth."""
    device = bases[0].weight.device
    index = device.index if device.index is not None else torch.cuda.current_device()
    try:
        room = _cuda_free_bytes(index)
        total = int(torch.cuda.get_device_properties(index).total_memory)
    except Exception:
        return []
    room -= max(_INT8_LORA_NF4_PART_MARGIN, total // 16)
    layers = _nf4_int8_layers(model, bases)
    shrink, peak_16bit = _nf4_int8_16bit_shrink(model), _nf4_int8_16bit_peak(model)
    part, grown = [], 0
    for group in layers.values():
        grow, peak = _nf4_int8_growth(group)
        grown += max(grow, 0)
        step = max(grown - shrink, 0) + max(reserve, peak, peak_16bit)
        if max(step, grown + max(peak, peak_16bit)) > room:
            break
        part += group
    return part


def _int8_recompiles_flex_kernels(model):
    """flex_attention at a large head size on sm86 / sm89 / sm120: a new graph recompiles its backward kernels."""
    from ._utils import _flex_small_smem_device_ok, _flex_small_smem_kernel_options

    config = getattr(model, "config", None)
    text = getattr(config, "text_config", None) or config
    if getattr(text, "_attn_implementation", None) != "flex_attention":
        return False
    hidden, heads = (getattr(text, k, None) for k in ("hidden_size", "num_attention_heads"))
    head_dim = getattr(text, "head_dim", None) or (hidden // heads if hidden and heads else None)
    return _flex_small_smem_kernel_options(head_dim, _flex_small_smem_device_ok()) is not None


def _longest_int8_reserve(model, inputs):
    longest = _fp8_lora_owner(model).__dict__.get("_unsloth_int8_lora_longest")
    if longest is None or os.environ.get("UNSLOTH_INT8_LORA_PART", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return None
    rows, seq = longest
    tokens = max(rows * seq, _micro_batch_tokens(inputs) or 0)
    ids = torch.empty(rows, -(-tokens // rows), device = "meta")
    return _int8_revert_reserve_bytes(model, {"input_ids": ids})


def _plan_int8_lora_nf4(model, bases, inputs):
    """(the bases that go to int8, the memory the step needs, why not all of them); `bases` itself when all fit."""
    reserve = _int8_revert_reserve_bytes(model, inputs)
    if reserve is None:
        return (), None, "this step's memory cannot be estimated"
    fits, why = _nf4_int8_fits(model, bases, reserve, _fp8_lora_owner(model))
    if fits:
        return bases, reserve, None
    if _int8_recompiles_flex_kernels(model):
        return (), reserve, why
    reserve = _longest_int8_reserve(model, inputs)
    part = None if reserve is None else _nf4_int8_part(model, bases, reserve)
    return part or (), reserve, why


def _settle_int8_lora_nf4(
    model,
    inputs,
    floor = None,
    most = None,
):
    """`most`: how many layers the resumed run had in int8 when they did not all fit."""
    owner = _fp8_lora_owner(model)

    def _mark(mode):
        _mark_int8_lora_nf4(model, owner, mode)

    def _stay(why):
        bring_tables_back(model, owner)
        _mark(INT8_LORA_NF4_OFF)
        if why:
            print(f"Unsloth: the 4-bit base keeps its 4-bit kernels ({why}).")
        _record_engagement(model, INT8_LORA_RECIPE, 0, detail = {"skipped": "4-bit base kept"})
        return INT8_LORA_NF4_OFF

    tokens = _micro_batch_tokens(inputs)
    if tokens is None:
        return _stay("the micro-batch size is unknown")
    bases = _nf4_int8_candidates(model, exact = ())
    if not bases:
        return _stay(None)
    if _block_swapped_modules(model):
        return _stay("layers are offloaded to host RAM")
    device = bases[0].weight.device
    hidden = _model_hidden_size(model)
    if floor is None:
        floor = int8_lora_auto_min_tokens(hidden, _multiprocessor_count(device))
    if tokens < floor:
        return _stay(
            f"{tokens} tokens per micro-batch is below the int8 floor {floor} for hidden size {hidden}"
        )
    bases = _nf4_int8_candidates(model)
    if not bases:
        return _stay(None)
    part, reserve, why = _plan_int8_lora_nf4(model, bases, inputs)
    if was_too_short(owner):  # also too short for a base that is only partly in int8
        print(f"Unsloth: the 4-bit base keeps its 4-bit kernels for this short run ({why}).")
        return INT8_LORA_NF4_PENDING
    if not part:
        return _stay(why)
    if most is not None and len(part) > most:
        layers = _nf4_int8_layers(model, bases).values()
        part = [base for layer in layers for base in layer][:most]
        reserve = max(reserve, _longest_int8_reserve(model, inputs) or 0)
    if part is not bases:
        if most is None and _nf4_int8_part_too_short(owner, len(part), len(bases)):
            steps = owner.__dict__.get("_unsloth_int8_lora_steps")
            return _stay(
                f"only {len(part)} of {len(bases)} layers fit in int8, and {steps} steps are too few to win back "
                "the extra compile time"
            )
        owner.__dict__["_unsloth_int8_lora_nf4_part"] = frozenset(id(base) for base in part)
        if len(part) < len(bases):
            print(
                f"Unsloth: {len(bases) - len(part)} of the {len(bases)} 4-bit Linear layers stay 4-bit, GPU memory "
                "has no room for more int8 weights. UNSLOTH_INT8_LORA_PART=0 keeps them all 4-bit."
            )
    owner.__dict__["_unsloth_int8_lora_nf4_reserve"] = int(reserve)
    _mark(INT8_LORA_NF4_ON)
    try:
        converted = enable_fp8_lora(model, INT8_LORA_RECIPE)
    except out_of_memory_errors() as error:
        failure = f"converting ran out of GPU memory: {error}"
    except Exception as error:
        failure = f"converting failed: {type(error).__name__}: {error}"
    else:
        if not converted:
            return _stay(None)
        return INT8_LORA_NF4_ON
    # Outside the except block (the traceback would pin temporaries).
    _undo_int8_lora_conversion(model, owner, failure)
    return _stay(failure)


class Int8LoRAConversionError(RuntimeError):
    """The first-step int8 LoRA base switch left the model half converted: training must stop."""


def int8_lora_auto_expected(
    full_finetuning = False,
    qat_scheme = None,
    fast_inference = False,
    device = None,
    explicit = False,
) -> bool:
    """Pre-load estimate of int8_lora_auto_reason; its model-dependent gates are rechecked after the load."""
    import os
    try:
        if not explicit and int8_lora_disabled():
            return False
        if full_finetuning or qat_scheme is not None or fast_inference:
            return False
        # int8_lora_from_env ignores an explicit request under a parallel layout too, tensor parallel aside.
        if _parallel_layout_requested() and not (explicit and _tensor_parallel_alone()):
            return False
        index = torch.cuda.current_device() if device is None else int(device)
        if explicit or int8_lora_requested():
            gpu = _precision.gpu_class(
                tuple(torch.cuda.get_device_capability(index)), hip = _is_rocm_torch(torch)
            )
            return int8_lora_unavailable(gpu, device = torch.device("cuda", index)) is None
        if not torch.cuda.is_available() or _is_rocm_torch(torch):
            return False
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            return False
        capability = tuple(torch.cuda.get_device_capability(index))
        gpu = _precision.gpu_class(capability)
        if gpu not in INT8_LORA_AUTO_CLASSES:
            return False
        if _is_geforce(index):
            if capability not in INT8_LORA_AUTO_CAPABILITIES:
                return False
        elif _datacenter_entry(index, capability) is None:
            return False
        if _precision.get_recipe(INT8_LORA_RECIPE).gate(gpu).status not in ("explicit", "named"):
            return False
        if int8_lora_unavailable(gpu, device = torch.device("cuda", index)) is not None:
            return False
        fp8_kernels = _load_fp8_lora_kernels()
        return fp8_kernels is not None and bool(fp8_kernels.offload_supported())
    except Exception:
        return False


def _cuda_index(device) -> Optional[int]:
    """An int, 'cuda:1' or torch.device -> its CUDA index (the current one when it names none)."""
    if isinstance(device, int) and not isinstance(device, bool):
        return device
    device = torch.device(device)
    if device.type != "cuda":
        raise _precision.PrecisionRefused(f"Unsloth: {device} is not a CUDA or ROCm GPU.")
    if device.index is not None:
        return device.index
    return torch.cuda.current_device() if torch.cuda.is_available() else None


def _target_cuda_index(device_map):
    """The CUDA index a single-GPU load lands on, else None (unknown, CPU or split: the current GPU decides)."""
    try:
        if not torch.cuda.is_available():
            return None
        from .loader_utils import (
            _infer_distributed_ranks,
            _infer_local_rank,
            _int8_target_cuda_index,
            is_automatic_device_map,
        )

        # Under torchrun an automatic map lands on the local rank's GPU (prepare_device_map, run later).
        if is_automatic_device_map(device_map):
            rank, world_size = _infer_distributed_ranks()
            if (world_size or 1) > 1 or (rank is not None and rank > 0):
                return int(_infer_local_rank(rank))
            # Mixed AMD hosts: max_memory may move an automatic map off the current GPU; check after the load.
            if _is_rocm_torch(torch) and torch.cuda.device_count() > 1:
                return None
        return _int8_target_cuda_index(device_map)
    except Exception:
        return None


def int8_lora_unavailable(gpu = "current", device = None):
    """Why the int8 LoRA base cannot run on this GPU class (registry gate, Triton, device), else None."""
    if gpu == "current":
        gpu = (
            _precision.current_gpu_class(device)
            if device is not None
            else _precision.current_gpu_class()
        )
    if gpu is None:
        return "no CUDA GPU is visible"
    gate = _precision.get_recipe(INT8_LORA_RECIPE).gate(gpu)
    if gate.status == "refused":
        return f"{gpu}: {gate.reason}"
    try:
        from ..kernels import int8_lora
    except ImportError as exc:
        return f"the int8 kernels do not import ({exc})"
    return int8_lora.int8_lora_supported(device if device is not None else torch.device("cuda"))


def _parallel_layout_requested() -> bool:
    try:
        from .tp_env import env_layout
        from .ep_native import ep_env_size
        return env_layout() is not None or ep_env_size() > 1
    except Exception:
        return False


def _tensor_parallel_alone() -> bool:
    """tp (with or without dp / cp): its shards take the int8 base (_enable_tp_fp8_lora)."""
    try:
        from .ep_native import ep_env_size
        from .tp_env import env_layout

        layout = env_layout()
        return layout is not None and layout.tp > 1 and layout.pp == 1 and ep_env_size() <= 1
    except Exception:
        return False


def _loaded_base_kind(model):
    """Reads all Linears: a bnb 4-bit model keeps 16-bit towers / heads, which may come first."""
    seen_16bit = seen_fp32 = False
    for module in model.modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        # Packed GGUF / MXFP4 bases: `weight` would decode the whole matrix only to be read for its dtype.
        if getattr(type(module), "_unsloth_mxfp4_packed_linear", False):
            return "quantized"
        weight = getattr(module, "weight", None)
        if weight is None:
            continue
        if (
            type(weight).__name__ in ("Params4bit", "Int8Params")
            or getattr(weight, "quant_state", None) is not None
        ):
            return "quantized"
        if _is_float8_tensor(weight):
            return "quantized"
        if weight.dtype in (torch.bfloat16, torch.float16):
            seen_16bit = True
        elif weight.dtype == torch.float32:
            seen_fp32 = True
        else:
            return "quantized"
    if seen_16bit:
        return None
    return "float32" if seen_fp32 else None


def _is_float8_tensor(weight) -> bool:
    """A torchao Float8Tensor (load_in_fp8 converted the 16-bit weights): its dtype reads as the 16-bit one."""
    return any(c.__name__ == "Float8Tensor" for c in type(weight).__mro__)


def _fp8_block_linear(module) -> bool:
    # A grouped FP8 linear runs n_groups block-diagonal matmuls; as a dense nn.Linear it would mix the groups.
    if not isinstance(module, torch.nn.Linear) or getattr(module, "n_groups", None) is not None:
        return False
    weight = getattr(module, "weight", None)
    if _is_float8_tensor(weight):
        return type(module) is torch.nn.Linear and weight.dim() == 2
    scale = getattr(module, "weight_scale_inv", None)
    return (
        isinstance(weight, torch.Tensor)
        and weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
        and weight.dim() == 2
        and isinstance(scale, torch.Tensor)
        and scale.dim() == 2
        and scale.numel() > 1
        and getattr(module, "activation_scale", None) is None
    )


def _owns_fp8_tensor(module) -> bool:
    return any(
        tensor is not None
        and (_is_float8_tensor(tensor) or tensor.dtype in (torch.float8_e4m3fn, torch.float8_e5m2))
        for tensor in (*module._parameters.values(), *module._buffers.values())
    )


def _fp8_base_convertible(model) -> bool:
    seen = False
    for module in model.modules():
        if not isinstance(module, torch.nn.Linear):
            # FP8 experts / embeddings would stay FP8 once the quantization config is dropped.
            if _owns_fp8_tensor(module):
                return False
            continue
        # Before any `weight` read: on packed GGUF/MXFP4 Linears that decodes the matrix.
        if getattr(type(module), "_unsloth_mxfp4_packed_linear", False):
            return False
        if _fp8_block_linear(module):
            seen = True
            continue
        weight = getattr(module, "weight", None)
        if weight is None:
            continue
        if (
            type(weight).__name__ in ("Params4bit", "Int8Params")
            or _is_float8_tensor(weight)
            or getattr(weight, "quant_state", None) is not None
            or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        ):
            return False
    if not seen:
        return False
    # A float16 model would round the bf16-ranged dequantized weights; only bf16 is measured.
    return _fp8_compute_dtype(model) == torch.bfloat16


def _fp8_compute_dtype(model):
    config = getattr(model, "config", None)
    for cfg in (getattr(config, "text_config", None), config):
        dtype = getattr(cfg, "dtype", None) or getattr(cfg, "torch_dtype", None)
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype, None)
        if isinstance(dtype, torch.dtype):
            return dtype
    return None


def _fp8_linear_to_16bit(module, dtype):
    from ..kernels.fp8 import _blockwise_weight_dequant_any_shape, weight_dequant
    from .loader_utils import _float8_tensor_linear_forward

    with torch.inference_mode(False), torch.no_grad():
        # weight_dequant assumes 128x128 unless a forward tagged the scale; FP8Linear keeps its own block_size.
        block = getattr(module, "block_size", None)
        if _is_float8_tensor(module.weight):
            dense = module.weight.dequantize().to(dtype)
            forward = module.__dict__.get("forward")
            if getattr(forward, "__func__", None) is _float8_tensor_linear_forward:
                del module.__dict__["forward"]
            hooked = module.__dict__.get("_old_forward")
            if getattr(hooked, "__func__", None) is _float8_tensor_linear_forward:
                module._old_forward = types.MethodType(torch.nn.Linear.forward, module)
        elif block is not None:
            dense = _blockwise_weight_dequant_any_shape(
                module.weight, module.weight_scale_inv, [int(block[0]), int(block[1])], dtype
            )
        else:
            dense = weight_dequant(module.weight, module.weight_scale_inv, dtype)
        for name in ("weight_scale_inv", "activation_scale"):
            module._parameters.pop(name, None)
            module._buffers.pop(name, None)
            module.__dict__.pop(name, None)
        module.weight = torch.nn.Parameter(dense.contiguous(), requires_grad = False)
    module.__dict__.pop("_unsloth_lora_add", None)
    module.__class__ = torch.nn.Linear
    module._unsloth_int8_from_fp8 = True
    return module


def _drop_fp8_quantization_config(model):
    from transformers import PreTrainedModel
    for module in model.modules():
        if not isinstance(module, PreTrainedModel):
            continue
        quantizer = getattr(module, "hf_quantizer", None)
        if quantizer is not None and hasattr(quantizer, "remove_quantization_config"):
            try:
                quantizer.remove_quantization_config(module)
            except Exception:
                pass
        config = getattr(module, "config", None)
        for cfg in (config, getattr(config, "text_config", None)):
            if cfg is not None and getattr(cfg, "quantization_config", None) is not None:
                try:
                    del cfg.quantization_config
                except Exception:
                    cfg.__dict__.pop("quantization_config", None)
        try:
            module.is_quantized = False
        except Exception:
            pass


def _fp8_checkpoint_to_16bit(model):
    """Dequantize an FP8 checkpoint that was loaded for the int8 base when that base stayed off."""
    owner = _model_attr(model, "_unsloth_fp8_kept_for_int8", bool)
    if owner is not True:
        return 0
    layers = [m for m in model.modules() if _fp8_block_linear(m)]
    for module in model.modules():
        if module.__dict__.get("_unsloth_fp8_kept_for_int8"):
            module.__dict__["_unsloth_fp8_kept_for_int8"] = False
    # FP8 outside block Linears (experts, embeddings) cannot go 16 bit here: keep the whole checkpoint FP8.
    if not layers or any(_owns_fp8_tensor(m) and not _fp8_block_linear(m) for m in model.modules()):
        return 0
    dtype = _fp8_compute_dtype(model)
    if dtype not in (torch.bfloat16, torch.float16):
        dtype = torch.bfloat16
    for module in layers:
        _fp8_linear_to_16bit(module, dtype)
    _drop_fp8_quantization_config(model)
    print(
        f"Unsloth: the int8 LoRA base cannot take this run's FP8 layers directly, so the FP8 checkpoint's "
        f"{len(layers)} layers were dequantized to 16 bit. Load the 16-bit repo to train on its original weights."
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return len(layers)


def fp8_checkpoint_kept_for_int8(model, recipe):
    """After a load that kept a block FP8 checkpoint for the int8 base: remember it, or go 16 bit if int8 is off."""
    if model is None:
        return model
    try:
        model.__dict__["_unsloth_fp8_kept_for_int8"] = True
    except Exception:
        return model
    if not is_int8_lora_recipe(recipe):
        _fp8_checkpoint_to_16bit(model)
    return model


def fp8_checkpoint_before_peft(
    model,
    lora_config = None,
    qat_scheme = None,
):
    """Adapters the int8 base refuses (DoRA, QAT, weight-dependent inits) need the 16-bit base before PEFT wraps it."""
    init = getattr(lora_config, "init_lora_weights", True)
    if (
        qat_scheme is not None
        or getattr(lora_config, "use_dora", False)
        or not (init is True or init is False or init == "gaussian")
    ):
        return _fp8_checkpoint_to_16bit(model)
    return 0


def _per_block_swap_line(model, full_finetuning, qat_scheme, fp8_to_16bit):
    """The line about the int8 base staying off, None where UNSLOTH_LORA_BASE_INT8=1 would not turn it on either."""
    try:
        kind = _loaded_base_kind(model)
        is_fp8 = kind == "quantized" and _fp8_base_convertible(model)
        if (
            (kind is not None and not is_fp8)
            or full_finetuning
            or qat_scheme is not None
            or (_parallel_layout_requested() and not _tensor_parallel_alone())
            or int8_lora_unavailable(device = _single_cuda_device(model)) is not None
        ):
            return None
    except Exception:
        return None
    return (
        f"Unsloth: the automatic int8 LoRA base is off: {INT8_LORA_AUTO_PER_BLOCK_SWAP}; training stays in "
        f"{'FP8' if is_fp8 and not fp8_to_16bit else '16 bit'}. UNSLOTH_LORA_BASE_INT8=1 turns it on anyway."
    )


def int8_lora_from_env(
    model,
    full_finetuning = False,
    qat_scheme = None,
    fast_inference = False,
    fp8_to_16bit = False,
):
    """Returns the int8 LoRA recipe or None, decided after loading when the base's precision is known; never raises.
    `fp8_to_16bit`: the loader dequantizes this FP8 base when int8 stays off (text only)."""
    if model is None:
        return None
    requested = int8_lora_requested()
    # The request is for a 16-bit base; a 4-bit one keeps the automatic switch it has without the variable.
    asked_on_4bit = (
        requested
        and _loaded_base_kind(model) is not None
        and not _fp8_base_convertible(model)
        and _nf4_base_convertible(model)
    )
    if not requested or asked_on_4bit:
        from . import int8_lora_stage

        if int8_lora_stage.note_load(model, full_finetuning, qat_scheme, fast_inference):
            return None
        try:
            why = int8_lora_auto_reason(
                model,
                full_finetuning = full_finetuning,
                qat_scheme = qat_scheme,
                fast_inference = fast_inference,
            )
        except Exception:
            why = "probe failed"
        if asked_on_4bit and why is not None:
            if os.environ.get("RANK", "0") == "0":
                print(
                    f"Unsloth: UNSLOTH_LORA_BASE_INT8=1 is ignored here: the base stays 4-bit ({why})."
                )
        elif why == INT8_LORA_AUTO_PER_BLOCK_SWAP and os.environ.get("RANK", "0") == "0":
            line = _per_block_swap_line(model, full_finetuning, qat_scheme, fp8_to_16bit)
            if line is not None:
                print(line)
        if why is not None:
            return None
        try:
            name = torch.cuda.get_device_name(_single_cuda_device(model))
        except Exception:
            name = "this GPU"
        from_nf4 = _loaded_base_kind(model) is not None and _nf4_base_convertible(model)
        from . import int8_lora_ddp

        ddp = int8_lora_ddp.plain_ddp_launch()
        if ddp:
            if os.environ.get("RANK", "0") == "0":
                print(
                    f"Unsloth: {name}: LoRA's frozen {'4-bit' if from_nf4 else '16-bit'} base can run in int8, measured "
                    "faster. It switches at the first training step, on every GPU or on none, when it fits and wins on "
                    f"each of them. {'UNSLOTH_LORA_BASE_INT8_FROM_4BIT=0' if from_nf4 else 'UNSLOTH_LORA_BASE_INT8=0'} "
                    "keeps the base as loaded."
                )
        elif from_nf4:
            print(
                f"Unsloth: {name}: QLoRA's frozen 4-bit base can run in int8 (rotated, int32 accumulation), "
                f"measured faster than 4-bit ({_INT8_LORA_NF4_MEASURED}). It switches at the first training step "
                "only if the int8 weights plus that step's memory fit on the GPU (the 4-bit weights then wait in "
                "host RAM); else training stays 4-bit. UNSLOTH_LORA_BASE_INT8_FROM_4BIT=0 keeps 4-bit."
            )
        elif _fp8_base_convertible(model):
            print(
                f"Unsloth: {name}: this FP8 checkpoint does not stay FP8: LoRA's frozen base trains in int8 "
                f"(rotated, int32 accumulation), measured faster than FP8 ({_INT8_LORA_AUTO_FP8_MEASURED}) and "
                f"than bfloat16 ({_INT8_LORA_AUTO_MEASURED}). A 16-bit copy of its layers, about "
                f"{_linear_master_bytes(model, True) / 2**30:.1f} GB, waits in host RAM and moves to the GPU after training. "
                "UNSLOTH_LORA_BASE_INT8=0 with use_exact_model_name = True keeps FP8."
            )
        else:
            print(
                f"Unsloth: {name}: LoRA's frozen 16-bit base runs in int8 (rotated, int32 accumulation), measured "
                f"faster training than bfloat16 ({_INT8_LORA_AUTO_MEASURED}, {_INT8_LORA_AUTO_DATACENTER_MEASURED}). "
                "UNSLOTH_LORA_BASE_INT8=0 keeps bfloat16."
            )
        try:
            model._unsloth_int8_lora_auto = True
            if from_nf4:
                model._unsloth_int8_lora_nf4 = INT8_LORA_NF4_PENDING
            if ddp:
                model._unsloth_int8_lora_ddp = int8_lora_ddp.INT8_LORA_DDP_PENDING
        except Exception:
            pass
        return INT8_LORA_RECIPE
    why = None
    if full_finetuning:
        why = "full finetuning trains the base weight"
    elif qat_scheme is not None:
        why = f"qat_scheme = {qat_scheme!r} fake-quantizes the base weight"
    elif _parallel_layout_requested() and not _tensor_parallel_alone():
        why = "pipeline / expert parallel runs keep the frozen base in 16 bit"
    else:
        kind = _loaded_base_kind(model)
        if kind == "quantized" and _fp8_base_convertible(model):
            kind = None
        if kind == "quantized":
            why = "the base is loaded quantized (load_in_4bit / 8bit / fp8, or a packed GGUF / MXFP4 base)"
        elif kind == "float32":
            why = "the int8 base needs bf16 / fp16 activations, the model loaded in float32"
    # The GPU the model loaded on, not the current one.
    device = _single_cuda_device(model) if why is None else None
    gpu = (
        _precision.current_gpu_class(device)
        if device is not None
        else _precision.current_gpu_class()
    )
    why = why or int8_lora_unavailable(gpu, device = device)
    if why is not None:
        print(f"Unsloth: UNSLOTH_LORA_BASE_INT8=1 is ignored here ({why}).")
        return None
    if _precision.get_recipe(INT8_LORA_RECIPE).gate(gpu).status == "unprobed":
        print(f"Unsloth: the int8 LoRA base has not been timed on {gpu}; running it as requested.")
    return INT8_LORA_RECIPE


def is_int8_lora_recipe(recipe) -> bool:
    return isinstance(recipe, str) and recipe in _INT8_LORA_NAMES


def resolve_fp8_lora(
    float8_training,
    *,
    dtype = None,
    load_in_4bit = False,
    load_in_8bit = False,
    load_in_fp8 = False,
    qat_scheme = None,
    gpu = "current",
    device = None,
    quiet = False,
):
    """`float8_training` with LoRA / QLoRA -> recipe or None; raises PrecisionRefused before anything loads."""
    if float8_training is None or float8_training is False:
        return None
    deferred = gpu == "current" and device is None
    if device is not None:
        device = _cuda_index(device)
    if gpu == "current" and device is not None:
        gpu = _precision.current_gpu_class(device)
    refused = _precision.PrecisionRefused
    if isinstance(float8_training, str) and float8_training.strip().lower() in _INT8_LORA_NAMES:
        return _resolve_int8_lora(
            dtype = dtype,
            load_in_4bit = load_in_4bit,
            load_in_8bit = load_in_8bit,
            load_in_fp8 = load_in_fp8,
            qat_scheme = qat_scheme,
            gpu = gpu,
            device = device,
            quiet = quiet,
            deferred = deferred,
        )
    if float8_training is True:
        explicit = False
    elif isinstance(float8_training, str) and float8_training.strip().lower() in (
        _FP8_LORA_BY_NAME + _FP8_LORA_EXPLICIT
    ):
        explicit = float8_training.strip().lower() in _FP8_LORA_EXPLICIT
    else:
        raise ValueError(
            f"Unsloth: float8_training = {float8_training!r} is a full finetuning recipe "
            "(`full_finetuning = True`). With LoRA, float8_training = 'fp8_lora' (or True where it is "
            "measured faster) runs the frozen base's forward and input gradient in fp8."
        )
    if load_in_4bit or load_in_8bit or (load_in_fp8 not in (False, None)):
        raise refused(
            "Unsloth: float8_training with LoRA quantizes a 16-bit base to fp8 itself; pass "
            "load_in_4bit = False (and no load_in_8bit / load_in_fp8). QLoRA bases are already 4 / 8 bit."
        )
    if qat_scheme is not None:
        raise refused(
            "Unsloth: float8_training with LoRA and qat_scheme cannot be combined: QAT fake-quantizes the "
            "base weight that fp8 LoRA would quantize."
        )
    if gpu == "current":
        gpu = _precision.current_gpu_class()
    if gpu is None:
        raise refused(
            "Unsloth: float8_training with LoRA needs an NVIDIA GPU with compute capability 8.9+ "
            "(L4, RTX 40 / 50, RTX PRO 6000, H100, B200); no CUDA device is visible."
        )
    recipe = fp8_lora_recipe_for(gpu)
    gate = _check_precision_recipe(recipe, gpu = gpu, input_dtype = dtype, mode = "lora")
    if not explicit and gate.status != "named":
        raise refused(
            f"Unsloth: float8_training = {float8_training!r} with LoRA has not been measured faster than "
            f"bfloat16 LoRA on {gpu} ({gate.status}), so it is not enabled by name there. Pass "
            "float8_training = 'fp8_lora' to run the fp8 frozen base anyway."
        )
    if gate.status == "unprobed" and not quiet:
        print(f"Unsloth: fp8 LoRA has not been tested on {gpu}; running it as requested.")
    return recipe


def refuse_int8_lora_of_quantized(load_in_4bit, load_in_8bit, load_in_fp8):
    if load_in_4bit or load_in_8bit or (load_in_fp8 not in (False, None)):
        raise _precision.PrecisionRefused(
            "Unsloth: the int8 LoRA base (UNSLOTH_LORA_BASE_INT8=1) quantizes a 16-bit base itself; pass "
            "load_in_4bit = False (and no load_in_8bit / load_in_fp8), or unset UNSLOTH_LORA_BASE_INT8."
        )


def _resolve_int8_lora(
    *,
    dtype,
    load_in_4bit,
    load_in_8bit,
    load_in_fp8,
    qat_scheme,
    gpu,
    device = None,
    quiet = False,
    deferred = False,
):
    refused = _precision.PrecisionRefused
    refuse_int8_lora_of_quantized(load_in_4bit, load_in_8bit, load_in_fp8)
    if qat_scheme is not None:
        raise refused(
            "Unsloth: the int8 LoRA base and qat_scheme cannot be combined: QAT fake-quantizes the base weight."
        )
    if gpu == "current":
        gpu = _precision.current_gpu_class()
    if gpu is None:
        raise refused(
            "Unsloth: the int8 LoRA base needs an NVIDIA GPU (RTX 50 / RTX PRO 6000 class); no CUDA device is visible."
        )
    from ..kernels import int8_lora

    if device is None and deferred and _is_rocm_torch(torch) and torch.cuda.device_count() > 1:
        # Target GPU unknown until the map resolves (check_int8_lora_model_gpus): any visible GPU that can run it.
        for index in range(torch.cuda.device_count()):
            if int8_lora._device_refusal(torch.device("cuda", index)) is None:
                device, gpu = index, _precision.current_gpu_class(index)
                break
    why = int8_lora.int8_lora_supported(
        torch.device("cuda", device) if device is not None else torch.device("cuda")
    )
    if why is not None:
        raise refused(f"Unsloth: the int8 LoRA base cannot run here: {why}.")
    gate = _check_precision_recipe(INT8_LORA_RECIPE, gpu = gpu, input_dtype = dtype, mode = "lora")
    if gate.status == "unprobed" and not quiet:
        print(f"Unsloth: the int8 LoRA base has not been timed on {gpu}; running it as requested.")
    return INT8_LORA_RECIPE


def _model_cuda_indices(model):
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict) and device_map:
        indices = set()
        for value in device_map.values():
            if isinstance(value, int) and not isinstance(value, bool):
                indices.add(value)
            elif str(value).startswith("cuda"):
                device = torch.device(str(value))
                indices.add(
                    device.index if device.index is not None else torch.cuda.current_device()
                )
        return indices
    return {p.device.index for p in model.parameters() if p.device.type == "cuda"}


def check_int8_lora_model_gpus(model, recipe):
    """Explicit int8 request on ROCm: refuse once loaded when no GPU the model landed on can run the int8 base."""
    if model is None or not is_int8_lora_recipe(recipe) or not _is_rocm_torch(torch):
        return
    from ..kernels import int8_lora

    indices = _model_cuda_indices(model)
    refusals = [int8_lora._device_refusal(torch.device("cuda", i)) for i in sorted(indices)]
    if refusals and all(why is not None for why in refusals):
        raise _precision.PrecisionRefused(
            f"Unsloth: the int8 LoRA base cannot run on the GPUs the model loaded to: {refusals[0]}."
        )


def fp8_lora_recipe_for(gpu):
    scaling = _load_fp8_lora_kernels().scaling_for_class(gpu)
    return "fp8_lora_rowwise" if scaling == "row" else FP8_LORA_RECIPE


def mark_fp8_lora(model, recipe):
    """get_peft_model converts the LoRA bases later; a model that is already a PeftModel is converted now."""
    if recipe is not None and model is not None:
        try:
            model._unsloth_fp8_lora_recipe = recipe
        except Exception:
            pass
        if getattr(model, "peft_config", None):
            enable_fp8_lora(model, recipe)
    return model


def _model_attr(model, name, kind):
    stack, seen = [model], set()
    while stack and len(seen) < 8:
        m = stack.pop()
        if m is None or id(m) in seen:
            continue
        seen.add(id(m))
        value = getattr(m, name, None)
        if isinstance(value, kind):
            return value
        stack.extend(getattr(m, attr, None) for attr in ("base_model", "model"))
    return None


def _fp8_lora_request(model):
    return _model_attr(model, "_unsloth_fp8_lora_recipe", str)


def _load_fp8_lora_kernels():
    try:
        from ..kernels import fp8_lora
        return fp8_lora
    except ImportError:
        import importlib.util
        import os
        import sys

        name = "_unsloth_fp8_lora_standalone"
        if name in sys.modules:
            return sys.modules[name]
        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kernels", "fp8_lora.py"
        )
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module


def _merge_with_master(
    self,
    *args,
    _unsloth_method = "merge",
    **kwargs,
):
    base = getattr(self, "base_layer", None)
    if base is not None:
        _load_fp8_lora_kernels().restore_fp8_lora_master(base)
    out = getattr(type(self), _unsloth_method)(self, *args, **kwargs)
    state = base.__dict__.get("_unsloth_fp8_lora") if base is not None else None
    if state is not None:
        state._key = None
        state.refresh(base.weight)
    return out


def _unload_fp8_lora(self, *args, **kwargs):
    restore_fp8_lora_for_inference(self.model)
    return type(self)._unload_and_optionally_merge(self, *args, **kwargs)


def _has_variant(lora_module, adapter_name = None) -> bool:
    """Variants may read the master directly or initialize tensors on its device."""
    dora = getattr(lora_module, "use_dora", {}) or {}
    variants = getattr(lora_module, "lora_variant", {}) or {}
    if adapter_name is not None:
        return bool(dora.get(adapter_name, False)) or adapter_name in variants
    return any(dora.values()) or bool(variants)


def _move_adapter_with_master(self, adapter_name, *args, **kwargs):
    """Place adapters on the compute device; variants also need their master there."""
    base = getattr(self, "base_layer", None)
    state = base.__dict__.get("_unsloth_fp8_lora") if base is not None else None
    if state is not None and state.offloaded and _has_variant(self, adapter_name):
        _load_fp8_lora_kernels().restore_fp8_lora_master(base)
    out = type(self)._move_adapter_to_device_of_base_layer(self, adapter_name, *args, **kwargs)
    if state is None:
        return out
    state._key = None
    state.refresh(base.weight)
    if not state.offloaded:
        return out
    for name in tuple(getattr(self, "adapter_layer_names", ())) + tuple(
        getattr(self, "other_param_names", ())
    ):
        layer = getattr(self, name, None)
        if (
            not isinstance(layer, (torch.nn.ModuleDict, torch.nn.ParameterDict))
            or adapter_name not in layer
        ):
            continue
        entry = layer[adapter_name]
        tensors = list(entry.parameters()) if isinstance(entry, torch.nn.Module) else [entry]
        if any(t.device.type == "meta" for t in tensors):
            # low_cpu_mem_usage: PEFT leaves meta parameters for the checkpoint loader to materialize.
            continue
        if isinstance(entry, torch.nn.Module):
            layer[adapter_name] = entry.to(state.device)
        else:
            layer[adapter_name] = torch.nn.Parameter(
                entry.data.to(state.device), requires_grad = entry.requires_grad
            )
    return out


def _restore_master_before_merge(lora_module):
    import functools
    import types

    for method in ("merge", "unmerge"):
        if method in lora_module.__dict__ or not callable(getattr(type(lora_module), method, None)):
            continue
        fn = functools.partial(_merge_with_master, _unsloth_method = method)
        object.__setattr__(lora_module, method, types.MethodType(fn, lora_module))
    move = "_move_adapter_to_device_of_base_layer"
    if move not in lora_module.__dict__ and callable(getattr(type(lora_module), move, None)):
        object.__setattr__(
            lora_module, move, types.MethodType(_move_adapter_with_master, lora_module)
        )


_RAW_READS = {}


def _reads_raw_weight(parent, leaf) -> bool:
    """Direct weight readers bypass the patched forward, so their masters must stay resident."""
    import inspect
    import re

    key = (type(parent), leaf)
    if key not in _RAW_READS:
        try:
            source = inspect.getsource(type(parent))
        except (OSError, TypeError):
            source = ""
        _RAW_READS[key] = re.search(rf"\b{re.escape(leaf)}\.weight\b", source) is not None
    return _RAW_READS[key]


def _mamba_raw_weight_leaf(model, name) -> bool:
    parent_name, _, leaf = name.rpartition(".")
    try:
        parent = model.get_submodule(parent_name) if parent_name else model
    except AttributeError:
        return False
    if _reads_raw_weight(parent, leaf):
        return True
    try:
        from ._mamba_lora import _RAW_WEIGHT_LEAVES, _is_mamba_mixer
    except Exception:
        return False
    # Unsloth's fused Mamba LoRA path builds W + delta from these leaves of any Mamba-style mixer.
    return leaf in _RAW_WEIGHT_LEAVES and _is_mamba_mixer(parent)


def _block_swapped_modules(model, modules = None) -> set:
    out = set()
    for module in modules or walk_modules(model):
        swapper = module.__dict__.get("_unsloth_block_swap")
        if swapper is None or not isinstance(module, torch.nn.ModuleList):
            continue
        from .gguf_packed import _modules_and_shards

        for index in getattr(swapper, "indices", ()) or ():
            if 0 <= index < len(module):
                out.update(id(m) for m in _modules_and_shards(module[index]))
    return out


def _streamed_int8_enabled() -> bool:
    # Off unless asked for: against float32 the LoRA gradients are 1.4 to 3.2 times as far off as with the 16-bit base.
    return os.environ.get("UNSLOTH_INT8_LORA_STREAMED", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _streamed_layers(model) -> dict:
    out = {}
    for module in walk_modules(model):
        swapper = module.__dict__.get("_unsloth_block_swap")
        if not isinstance(module, torch.nn.ModuleList) or not callable(
            getattr(swapper, "host_copy", None)
        ):
            continue
        for block, index in zip(swapper.blocks, swapper.indices):
            if 0 <= index < len(module) and block.home is not None:
                home = torch.device(block.home)
                out.update((id(m), (swapper, index, home)) for m in module[index].modules())
    return out


def _fp8_lora_owner(model):
    getter = getattr(model, "get_base_model", None)
    return getter() if getattr(model, "peft_config", None) and callable(getter) else model


@lru_cache(maxsize = 128)
def _fp8_lora_operator_code(code, names):
    return code.replace(co_varnames = names + code.co_varnames[2:])


@lru_cache(maxsize = 128)
def _fp8_lora_proxy_code(name, receiver, value):
    source = f"def forward({receiver}, {value}):\n    return {name}({receiver}, {value}={value})\n"
    return compile(source, "<Unsloth FP8 forwarding contract>", "exec").co_consts[0]


def _prepare_fp8_lora_operators(model, allow_cpu = False):
    import inspect
    import os
    import types
    from ..kernels.fast_lora import apply_lora_mlp_swiglu, has_silu_activation
    from ..kernels.rms_layernorm import fast_rms_layernorm
    from unsloth_zoo.temporary_patches.common import unwrap_already_compiled

    owner = _fp8_lora_owner(model)
    if os.environ.get("UNSLOTH_FP8_LORA_FUSED_OPS", "1") == "0" or owner.__dict__.get(
        "_unsloth_fp8_lora_kernel_forwards"
    ):
        return

    def fingerprint(function):
        if isinstance(function, types.CodeType):
            code = function
        elif isinstance(function, types.FunctionType):
            code = function.__code__
        else:
            return None
        return (
            code.co_code,
            code.co_consts,
            code.co_names,
            code.co_argcount,
            code.co_kwonlyargcount,
            code.co_posonlyargcount,
            code.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS),
        )

    def fused_mlp(self, X):
        X = X.contiguous()
        if X.ndim == 2:
            return apply_lora_mlp_swiglu(self, X.unsqueeze(0), inplace = False).squeeze(0)
        return apply_lora_mlp_swiglu(self, X, inplace = False)

    def rms_equation(self, x):
        dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim = True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * x.to(dtype)

    def fused_rms(self, X):
        if X.dtype not in (torch.float16, torch.bfloat16) or X.dtype != self.weight.dtype:
            return rms_equation(self, X)
        return fast_rms_layernorm(self, X)

    def mlp_equation(self, x):
        output = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return output

    def mlp_expression(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    templates = (
        (rms_equation, fused_rms),
        (mlp_equation, fused_mlp),
        (mlp_expression, fused_mlp),
    )
    cache = owner.__dict__.setdefault("_unsloth_fp8_lora_kernel_cache", {})
    forwards = []
    for module in model.modules():
        if not type(module).__module__.startswith(
            ("transformers.models.", "unsloth_compiled_module_")
        ):
            continue
        for name in ("forward", "_old_forward"):
            method = getattr(module, name, None)
            function = getattr(method, "__func__", None)
            if function is None or function.__code__.co_argcount != 2:
                continue
            equation = function
            if type(module).__module__.startswith("unsloth_compiled_module_"):
                name_forward = type(module).__name__ + "_forward"
                if function.__code__.co_names != (name_forward,):
                    continue
                proxy = _fp8_lora_proxy_code(name_forward, *function.__code__.co_varnames[:2])
                if fingerprint(function) != fingerprint(proxy):
                    continue
                equation = unwrap_already_compiled(function.__globals__.get(name_forward))
            for template, kernel in templates:
                # Match the installed native equation, including constants, before replacing it.
                if fingerprint(equation) != fingerprint(template):
                    continue
                if function.__code__.co_argcount != 2:
                    continue
                if kernel is fused_mlp:
                    if not has_silu_activation(module):
                        continue
                    projs = [
                        getattr(module, part, None)
                        for part in ("gate_proj", "up_proj", "down_proj")
                    ]
                    if any(
                        getattr(getattr(proj, "base_layer", None), "bias", None) is not None
                        for proj in projs
                    ):
                        continue
                    states = [
                        getattr(getattr(proj, "base_layer", None), "__dict__", {}).get(
                            "_unsloth_fp8_lora"
                        )
                        for proj in projs
                    ]
                    if not all(
                        state is not None and (allow_cpu or state.device.type == "cuda")
                        for state in states
                    ):
                        continue
                else:
                    weight = getattr(module, "weight", None)
                    if equation.__globals__.get("torch") is not torch or weight is None:
                        continue
                    if weight.dtype not in (torch.float16, torch.bfloat16):
                        continue
                    if not allow_cpu and weight.device.type != "cuda":
                        continue
                operator = apply_lora_mlp_swiglu if kernel is fused_mlp else fast_rms_layernorm
                key = (id(module), name, function, operator, kernel.__code__)
                replacement = cache.get(key)
                if replacement is None:
                    # Preserve native keyword names without a Python wrapper in each block.
                    code = _fp8_lora_operator_code(
                        kernel.__code__, function.__code__.co_varnames[:2]
                    )
                    replacement = types.FunctionType(
                        code,
                        kernel.__globals__,
                        function.__name__,
                        kernel.__defaults__,
                        kernel.__closure__,
                    )
                    replacement = types.MethodType(replacement, method.__self__)
                    # Reuse the binding across GRPO inference/training cycles to retain compiled graphs.
                    cache[key] = replacement
                forwards.append((module, name, module.__dict__.get(name)))
                setattr(module, name, replacement)
                break
    owner.__dict__["_unsloth_fp8_lora_kernel_forwards"] = tuple(forwards)


def _prepare_fp8_lora_loss(model):
    import functools
    import types

    owner = _fp8_lora_owner(model)
    if owner.__dict__.get("_unsloth_fp8_lora_loss_forwards"):
        return
    getter = getattr(owner, "get_output_embeddings", None)
    if not callable(getter) or not isinstance(getter(), torch.nn.Module):
        return
    from unsloth_zoo.fused_losses import forward_adapter

    original = forward_adapter.unsloth_fused_lm_head_loss

    @functools.wraps(original)
    def routed(hidden_states, lm_head, labels, *args, **kwargs):
        # HF's fixed_cross_entropy ignores these flags; they must not select another loss.
        kwargs.pop("output_attentions", None)
        kwargs.pop("output_hidden_states", None)
        return original(hidden_states, lm_head, labels, *args, **kwargs)

    memo = {}

    def isolate(function):
        if not isinstance(function, types.FunctionType):
            return function
        if function in memo:
            return memo[function]
        memo[function] = function
        inner = getattr(function, "__wrapped__", None)
        changed_inner = isolate(inner)
        closure = function.__closure__
        # Decorators call their closure; changing __wrapped__ alone does not reroute them.
        if changed_inner is not inner and closure:
            closure = tuple(
                types.CellType(changed_inner) if cell.cell_contents is inner else cell
                for cell in closure
            )
        direct = (
            "unsloth_fused_lm_head_loss" in function.__code__.co_names
            and function.__globals__.get("unsloth_fused_lm_head_loss") is original
        )
        if not direct and closure == function.__closure__:
            return function
        namespace = function.__globals__
        if direct:
            namespace = {**namespace, "unsloth_fused_lm_head_loss": routed}
            # Older Dynamo resolves named scopes through the original module instead of this copy.
            namespace.pop("__name__", None)
        replacement = types.FunctionType(
            function.__code__,
            namespace,
            function.__name__,
            function.__defaults__,
            closure,
        )
        replacement.__dict__.update(function.__dict__)
        for attribute in (
            "__kwdefaults__",
            "__annotations__",
            "__qualname__",
            "__module__",
            "__doc__",
        ):
            setattr(replacement, attribute, getattr(function, attribute))
        if changed_inner is not inner:
            replacement.__wrapped__ = changed_inner
        memo[function] = replacement
        return replacement

    forwards = []
    for module in model.modules():
        for name in ("forward", "_old_forward"):
            method = getattr(module, name, None)
            function = getattr(method, "__func__", method)
            replacement = isolate(function)
            if replacement is function:
                continue
            forwards.append((module, name, module.__dict__.get(name)))
            if isinstance(method, types.MethodType):
                replacement = types.MethodType(replacement, method.__self__)
            setattr(module, name, replacement)
    owner.__dict__["_unsloth_fp8_lora_loss_forwards"] = tuple(forwards)


def _int8_nf4_state(module):
    base = getattr(module, "base_layer", module)
    state = base.__dict__.get("_unsloth_fp8_lora") if hasattr(base, "__dict__") else None
    return (base, state) if getattr(type(state), "_unsloth_int8_nf4", False) else (base, None)


def _master_needs_move(host, state):
    return state.offloaded and host.device != state.device


def _master_to_device(host, state):
    return host.to(state.device)


@contextlib.contextmanager
def _int8_nf4_master_on_device(base, state):
    """The packed 4-bit master on its GPU for one read, then the same host tensor again."""
    weight = base.weight
    host = weight.data
    if not _master_needs_move(host, state):
        yield
        return
    with torch.no_grad():
        weight.data = _master_to_device(host, state)
    try:
        yield
    finally:
        # A merge_and_unload inside detaches the state and keeps its merged weight where it is.
        if base.__dict__.get("_unsloth_fp8_lora") is state:
            weight.data = host
            state._key = state._weight_key(weight)


def _lazy_master_reader(dequantize):
    import functools

    @functools.wraps(dequantize)
    def dequantize_module_weight(module, *args, **kwargs):
        base, state = _int8_nf4_state(module)
        if state is None:
            return dequantize(module, *args, **kwargs)
        with _int8_nf4_master_on_device(base, state):
            return dequantize(module, *args, **kwargs)

    dequantize_module_weight._unsloth_lazy_master = True
    return dequantize_module_weight


_LAZY_READER_LOCK = threading.Lock()
_LAZY_READER_USERS = [0]


@contextlib.contextmanager
def int8_nf4_masters_resident(model):
    """For exports decoding the live 4-bit base: masters visit the GPU per layer, or all at once on an older zoo"""
    try:
        import unsloth_zoo.saving_utils as zoo_saving
    except Exception:
        zoo_saving = None
    reader = (
        getattr(zoo_saving, "dequantize_module_weight", None) if zoo_saving is not None else None
    )
    if callable(reader):
        # Counted: overlapping exports (two threads) share the wrapper; the last one out takes it off.
        with _LAZY_READER_LOCK:
            current = zoo_saving.dequantize_module_weight
            if not getattr(current, "_unsloth_lazy_master", False):
                zoo_saving.dequantize_module_weight = _lazy_master_reader(current)
            _LAZY_READER_USERS[0] += 1
        try:
            yield
        finally:
            with _LAZY_READER_LOCK:
                _LAZY_READER_USERS[0] -= 1
                current = zoo_saving.dequantize_module_weight
                if _LAZY_READER_USERS[0] == 0 and getattr(current, "_unsloth_lazy_master", False):
                    zoo_saving.dequantize_module_weight = current.__wrapped__
        return
    try:
        owner = _fp8_lora_owner(model)
        bases = (
            owner.__dict__.get("_unsloth_fp8_lora_bases", ()) if hasattr(owner, "__dict__") else ()
        )
    except Exception:
        bases = ()
    moved, failure = [], None
    try:
        for module in bases:
            base, state = _int8_nf4_state(module)
            host = base.weight.data if state is not None else None
            if state is None or not _master_needs_move(host, state):
                continue
            with torch.no_grad():
                base.weight.data = _master_to_device(host, state)
            moved.append((base, state, host))
        yield
    except BaseException as error:
        failure = error
        raise
    finally:
        # Best effort over every layer; a cleanup error never replaces the export's own.
        errors = []
        for base, state, host in reversed(moved):
            try:
                if base.__dict__.get("_unsloth_fp8_lora") is state:
                    base.weight.data = host
                    state._key = state._weight_key(base.weight)
            except BaseException as error:
                errors.append(error)
        if errors and failure is None:
            raise errors[0]
        if errors and hasattr(failure, "add_note"):
            failure.add_note(
                f"Unsloth: returning a 4-bit master to host RAM also failed: {errors[0]!r}"
            )


_ROLLOUT_PARK = threading.local()


@contextlib.contextmanager
def park_fp8_lora_for_rollout():
    previous = getattr(_ROLLOUT_PARK, "on", False)
    _ROLLOUT_PARK.on = True
    try:
        yield
    finally:
        _ROLLOUT_PARK.on = previous


def _host_ram_fits(nbytes) -> bool:
    if nbytes <= 0:
        return True
    try:
        total, available = _host_ram_bytes()  # the container's quota, not the host's /proc/meminfo
    except Exception:
        return False
    return nbytes + max(2 << 30, total // 10) <= available


# Left free for the rollout (KV cache, decode graphs, logits) once the masters are back beside the codes.
_ROLLOUT_ROOM_FRACTION = 0.25
_ROLLOUT_ROOM_MIN = 4 << 30


def _rollout_room_for_codes(bases, master_bytes) -> bool:
    """Each GPU keeps room for the rollout once its own layers' masters are back (a split model: every card)."""
    masters = {}
    for module in bases:
        device = getattr(module.__dict__.get("_unsloth_fp8_lora"), "device", None)
        if not isinstance(device, torch.device) or device.type != "cuda":
            return False
        masters[device] = masters.get(device, 0) + master_bytes(module)
    if not masters:
        return False
    for device, nbytes in masters.items():
        try:
            from ._utils import _memory_fraction

            total = torch.cuda.mem_get_info(device)[1]
            fraction = _memory_fraction(device)
            if 0.0 < fraction < 1.0:
                total = int(total * fraction)
            free = _cuda_free_bytes(device)
        except Exception:
            return False
        if free - nbytes < max(_ROLLOUT_ROOM_MIN, int(total * _ROLLOUT_ROOM_FRACTION)):
            return False
    return True


def _in_rollout() -> bool:
    if getattr(_ROLLOUT_PARK, "on", False):
        return True
    try:
        from ._decode_graphs import rl_generating
        return rl_generating()
    except Exception:
        return False


def _int8_rollout_decode(bases) -> bool:
    try:
        from ..kernels import int8_decode, int8_lora
        from ..kernels import utils as kernel_utils
    except Exception:
        return False
    # The dispatch reads UNSLOTH_INT8_ROLLOUT_DECODE at import: with it off, kept codes decode via W8A8.
    if not getattr(kernel_utils, "_INT8_DECODE", False) or int8_decode.triton is None:
        return False
    for module in bases:
        state = module.__dict__.get("_unsloth_fp8_lora")
        if type(state) is not int8_lora.Int8LoRABaseState or not state.offloaded:
            return False
        if not int8_decode.state_supported(state):
            return False
    return bool(bases)


def _free_training_only_gpu_memory():
    try:
        from ..kernels.dequant_cache import clear_dequant_cache
        clear_dequant_cache()
    except Exception:
        pass
    try:
        from ._block_compile import free_graph_pool
        free_graph_pool("the 16-bit weights need its memory after training")
    except Exception:
        pass
    gc.collect()
    torch.cuda.empty_cache()


def _masters_short_of_room(bases, drop_codes):
    """Whether host-RAM base weights are short of GPU room, layer by layer. False if unmeasurable: the OOM path decides."""
    try:
        need = {}
        for module in bases:
            state = module.__dict__.get("_unsloth_fp8_lora")
            if state is None or not state.offloaded:
                continue
            if state.device.type != "cuda":
                return False
            sizes = state.resident_bytes(module)
            grow, peak = need.get(state.device, (0, 0))
            peak = max(peak, grow + sizes["master_host"])
            grow += sizes["master_host"] - (sizes["fp8"] if drop_codes else 0)
            need[state.device] = grow, peak
        return any(_cuda_free_bytes(device) < max(both) for device, both in need.items())
    except Exception:
        return False


_ANSWER_ROOM = 512 << 20


def _leaves_answer_room(module) -> bool:
    """Whether generate still has room for its cache once this layer's 16-bit weight is back."""
    state = module.__dict__.get("_unsloth_fp8_lora")
    if state is None or not state.offloaded:
        return True
    try:
        need = state.resident_bytes(module)["master_host"] + _ANSWER_ROOM
        return _cuda_free_bytes(state.device) >= need
    except Exception:
        return True


def restore_fp8_lora_for_inference(model, keep_if_short = False):
    """keep_if_short (not in rollouts): if not all fit, stay int8/fp8 instead of raising; spare memory for generate."""
    owner = _fp8_lora_owner(model)
    try:
        from .gguf_packed import drop_gguf_int8_codes
        drop_gguf_int8_codes(model)
    except out_of_memory_errors():
        # GGUF blocks left in host RAM: decode must not start half switched (the next call retries).
        raise
    except Exception:
        pass
    for module, name, method in owner.__dict__.pop("_unsloth_fp8_lora_kernel_forwards", ()):
        if method is None:
            module.__dict__.pop(name, None)
        else:
            setattr(module, name, method)
    for module, name, method in owner.__dict__.pop("_unsloth_fp8_lora_loss_forwards", ()):
        if method is None:
            module.__dict__.pop(name, None)
        else:
            setattr(module, name, method)
    bases = owner.__dict__.get("_unsloth_fp8_lora_bases", ())
    if not bases:
        return
    kernels = _load_fp8_lora_kernels()
    if _in_rollout() and _int8_rollout_decode(bases):
        # Rollout decodes from the int8 codes: stay attached, including RL generate()'s nested for_inference().
        return
    mode = kernels.rollout_park_mode() if getattr(_ROLLOUT_PARK, "on", False) else None
    codes_to = None
    if mode is not None:
        codes = sum(kernels.parked_code_bytes(m) for m in bases)
        if mode == "gpu" and _rollout_room_for_codes(bases, kernels.parked_master_bytes):
            codes_to = "gpu"
        elif _host_ram_fits(codes):
            codes_to = "host"
        else:
            codes_to = "drop"
    how = dict(park = codes_to is not None, codes_to = codes_to or "drop")
    rollout = mode is not None or _in_rollout()
    freed = not rollout and _masters_short_of_room(bases, drop_codes = how["codes_to"] != "gpu")
    if freed:
        # Before the first weight returns, not after a failure: nothing is recorded into the pool between steps.
        _free_training_only_gpu_memory()
    left = list(bases)
    while left:
        if freed and keep_if_short and not _leaves_answer_room(left[0]):
            break
        try:
            kernels.detach_fp8_lora_base(left[0], **how)
            left.pop(0)
            continue
        except out_of_memory_errors():
            if rollout or (freed and not keep_if_short):
                raise
        if freed:
            break
        freed = True
        _free_training_only_gpu_memory()
    if left:
        owner.__dict__["_unsloth_fp8_lora_bases"] = tuple(left)
        owner.__dict__[_PARTLY_RESTORED] = True
        torch.cuda.empty_cache()
        print(
            f"Unsloth: {len(left)} of {len(bases)} base layers do not fit back into GPU memory: they stay in int8 / "
            "fp8, with their original weights in host RAM. The training done so far is kept; generate and every save "
            "work. For exact 16-bit generation, delete the trainer and call for_inference(model) again, or save the "
            "adapter and load it in a new process."
        )
        return
    owner.__dict__["_unsloth_fp8_lora_bases"] = ()
    owner.__dict__.pop(_PARTLY_RESTORED, None)
    if not rollout:
        bring_tables_back(model, owner, _ANSWER_ROOM)


_REATTACH_ON_TRAIN = "_unsloth_fp8_lora_reattach_on_train"
_PARTLY_RESTORED = "_unsloth_fp8_lora_partly_restored"


def fp8_lora_attached(model) -> bool:
    """Whether it trains on its int8 / fp8 base. A partly restored one does not: train() must attach the rest again."""
    try:
        owner = _fp8_lora_owner(model).__dict__
        return bool(owner.get("_unsloth_fp8_lora_bases")) and not owner.get(_PARTLY_RESTORED)
    except Exception:
        return False


def _reattach_fp8_lora(model):
    owner = _fp8_lora_owner(model)
    nf4 = _model_attr(model, "_unsloth_int8_lora_nf4", str) == INT8_LORA_NF4_ON
    if nf4:
        bases = _nf4_int8_candidates(model)
        reserve = owner.__dict__.get("_unsloth_int8_lora_nf4_reserve")
        part = owner.__dict__.get("_unsloth_int8_lora_nf4_part")
        if part is not None:
            # `reserve` is the longest batch's, as when the part was chosen: keep as many of its bases as fit.
            bases = [base for base in bases if id(base) in part]
            if bases:
                part = frozenset(id(base) for base in _nf4_int8_part(model, bases, reserve))
                owner.__dict__["_unsloth_int8_lora_nf4_part"] = part
                if not part:
                    _mark_int8_lora_nf4(model, owner, INT8_LORA_NF4_OFF)
                    print(
                        "Unsloth: the 4-bit base keeps its 4-bit kernels for the rest of training."
                    )
                    return
        elif bases and reserve is not None:
            fits, why = _nf4_int8_fits(model, bases, reserve, owner)
            if not fits:
                bring_tables_back(model, owner)
                _mark_int8_lora_nf4(model, owner, INT8_LORA_NF4_OFF)
                print(
                    f"Unsloth: the 4-bit base keeps its 4-bit kernels for the rest of training ({why})."
                )
                return
    try:
        enable_fp8_lora(model)
        return
    except out_of_memory_errors() as error:
        failure = f"reattaching ran out of GPU memory: {error}"
    except Exception as error:
        failure = f"reattaching failed: {type(error).__name__}: {error}"
    _int8_lora_off(model, owner, nf4, failure)


def _int8_lora_off(model, owner, nf4, failure):
    _undo_int8_lora_conversion(model, owner, failure)
    bring_tables_back(model, owner)
    if nf4:
        _mark_int8_lora_nf4(model, owner, INT8_LORA_NF4_OFF)
    print(
        f"Unsloth: the LoRA base stays off the int8 / fp8 kernels for the rest of training ({failure})."
    )


def enable_fp8_lora_for_training(model):
    """for_training's attach. The int8 base of a 4-bit model is optional: out of memory it must not end the run."""
    if _model_attr(model, "_unsloth_int8_lora_nf4", str) != INT8_LORA_NF4_ON:
        enable_fp8_lora(model)
        return
    if needed_tables(_fp8_lora_owner(model)) and not fp8_lora_attached(model):
        _reattach_fp8_lora(model)
        return
    try:
        enable_fp8_lora(model)
        return
    except out_of_memory_errors() as error:
        failure = f"attaching ran out of GPU memory: {error}"
    _int8_lora_off(model, _fp8_lora_owner(model), True, failure)


def reattach_fp8_lora_on_train(model):
    """Re-attach the fp8 / int8 LoRA bases on the next train() after an eval-mode generate() detached them."""
    cls = type(model)
    if not getattr(cls.train, "_unsloth_fp8_lora_reattach", False):
        original = cls.train

        @functools.wraps(original)
        def train(self, mode = True):
            out = original(self, mode)
            # for_training may have attached them already: no second conversion.
            if (
                mode
                and self.__dict__.pop(_REATTACH_ON_TRAIN, False)
                and not fp8_lora_attached(self)
            ):
                _reattach_fp8_lora(self)
            return out

        train._unsloth_fp8_lora_reattach = True
        cls.train = train
    model.__dict__[_REATTACH_ON_TRAIN] = True


def _frozen_base_lora_forward():
    from ..kernels import fast_lora
    return fast_lora.frozen_base_lora_forward if fast_lora.frozen_base_fused_enabled() else None


def _int8_tower_skips(model):
    """Modules left in 16 bit: the int8 base was only measured on text decoder layers."""
    import os

    if os.environ.get("UNSLOTH_INT8_LORA_TOWERS", "0") == "1":
        return ()
    try:
        from .onthefly_quant import _architecture_skips, _skip_names

        config = getattr(model, "config", None)
        inner = getattr(getattr(model, "base_model", None), "model", None)
        config = getattr(inner, "config", None) or config
        return tuple(_skip_names()) + tuple(_architecture_skips(config))
    except Exception:
        return ("vision_tower", "visual", "audio_tower", "multi_modal_projector", "merger", "mamba")


def _name_in(name, keys):
    dotted = "." + name + "."
    return any(("." + key + ".") in dotted for key in keys)


def _model_hidden_size(model):
    seen = set()
    stack = [model]
    while stack and len(seen) < 8:
        m = stack.pop()
        if m is None or id(m) in seen:
            continue
        seen.add(id(m))
        config = getattr(m, "config", None)
        for cfg in (getattr(config, "text_config", None), config):
            hidden = getattr(cfg, "hidden_size", None)
            if isinstance(hidden, int):
                return hidden
        stack.extend(getattr(m, attr, None) for attr in ("base_model", "model"))
    return None


def _int8_fp8_bases(model, kernels, is_hp, tower_skips):
    """dtype per base if every FP8 Linear is an int8 LoRA base, else None: a partial conversion saves neither format."""
    if not _fp8_base_convertible(model):
        return None
    fp8_kernels = _load_fp8_lora_kernels()
    if fp8_kernels is None or not fp8_kernels.offload_supported():
        return None
    dtype = _fp8_compute_dtype(model)
    fp8 = {id(m) for m in model.modules() if _fp8_block_linear(m)}
    swapped = _block_swapped_modules(model)
    bases = {}
    for name, module in model.named_modules():
        base = getattr(module, "base_layer", None)
        if base is None or id(base) not in fp8 or not hasattr(module, "lora_A"):
            continue
        if is_hp(base, name + ".base_layer") or is_hp(module, name):
            return None
        if tower_skips and _name_in(name, tower_skips):
            return None
        if (
            _has_variant(module)
            or _mamba_raw_weight_leaf(model, name)
            or getattr(base.weight, "requires_grad", False)
            or id(base) in swapped
        ):
            return None
        N, K = base.weight.shape
        group = getattr(kernels, "GROUP", 16)
        if K % group or K % 16 or N % 16 or N < group or max(N, K) > kernels._INT32_SAFE_REDUCE:
            return None
        if (
            base.weight.device.type != "cuda"
            or kernels._device_refusal(base.weight.device) is not None
        ):
            return None
        bases[id(base)] = dtype
    if set(bases) != fp8:
        if _model_attr(model, "_unsloth_fp8_kept_for_int8", bool) is not True:
            print(
                "Unsloth: not every FP8 layer of this model is a LoRA base the int8 kernels take; "
                "the base stays in FP8."
            )
        return None
    return bases


def _tensor_parallel_shards(model) -> bool:
    import sys
    tp_native = sys.modules.get("unsloth.models.tp_native")
    return tp_native is not None and tp_native.is_tensor_parallel(model)


def _tensor_parallel_pending() -> bool:
    """UNSLOTH_TP_SIZE cuts this model after get_peft_model (models/tp_env.py)."""
    try:
        from .tp_env import env_layout
        layout = env_layout()
        return layout is not None and layout.tp > 1
    except Exception:
        return False


def _enable_tp_fp8_lora(model, recipe, kernels, is_hp, allow_cpu):
    """Row shards see their part of each token, so its scale is that part's own."""
    from .tp_native import lora_base_stand_in

    int8 = is_int8_lora_recipe(recipe)
    owner = _fp8_lora_owner(model)
    swapped = _block_swapped_modules(model)
    exact = int8_exact_linears(model) if int8 else ()
    converted, skipped, kept = [], {}, []
    bases = []
    for name, module in model.named_modules():
        if not hasattr(module, "lora_A") or "_unsloth_tp_style" not in module.__dict__:
            continue
        if is_hp(module.base_layer, name + ".base_layer") or is_hp(module, name):
            skipped[name] = "high precision layer"
            continue
        if id(module) in swapped:
            skipped[name] = "block-swapped layer"
            continue
        if id(module.base_layer) in exact:
            skipped[name] = "it writes the first token's largest activation"
            kept.append(id(module.base_layer))
            continue
        local = lora_base_stand_in(module)
        why = "its base is not a frozen 16-bit shard" if local is None else None
        if why is None and "_unsloth_fp8_lora" not in local.__dict__:
            why = kernels.eligible_base(local)
            if why is None and not allow_cpu:
                device = local.weight.device
                if device.type != "cuda":
                    why = f"weight on {device}"
                elif int8:
                    why = kernels._device_refusal(device)
                elif _is_rocm_torch(torch) or torch.cuda.get_device_capability(device) < (8, 9):
                    why = "no fp8 GEMM on this GPU"
        if why is not None:
            skipped[name] = why
            continue
        attach = kernels.attach_int8_lora_base if int8 else kernels.attach_fp8_lora_base
        attach(local, offload = False)
        if int8:
            local._unsloth_lora_add = types.MethodType(kernels.int8_lora_add, local)
        bases.append(local)
        converted.append(name)
    owner.__dict__["_unsloth_fp8_lora_bases"] = tuple(bases)
    owner.__dict__.pop(_PARTLY_RESTORED, None)
    _record_engagement(model, recipe, len(converted), detail = {"tensor parallel": True})
    if kept:
        report_int8_exact_linears(model, kept)
    if _require_engagement(recipe, len(converted), "no frozen 16-bit LoRA base shards"):
        print(
            f"Unsloth: {'int8' if int8 else 'fp8'} LoRA base on this rank's shards of {len(converted)} Linear layers."
        )
    else:
        print(
            f"Unsloth: {'the int8 LoRA base' if int8 else 'float8_training with LoRA'} found no eligible shards"
            + (f" ({next(iter(skipped.values()))})" if skipped else "")
            + "; training stays in 16 bit."
        )
    if converted and getattr(model, "_unsloth_block_compile_installed", False):
        from ._block_compile import patch_block_compile
        patch_block_compile(model)
    return converted


_NO_ROOM_FOR_INT8 = "_unsloth_int8_lora_no_room"


def _room_beside_fp8(model, bases) -> bool:
    """Whether the largest FP8 layer of `bases` fits on its GPU a second time in 16 bit, the most a conversion holds."""
    need = {}
    for module in model.modules():
        if id(module) in bases:
            device = module.weight.device
            need[device] = max(need.get(device, 0), module.weight.numel() * 2)
    try:
        return all(_cuda_free_bytes(device) >= nbytes for device, nbytes in need.items())
    except Exception:
        return True


def enable_fp8_lora(
    model,
    recipe = None,
    allow_cpu = False,
):
    try:
        return _enable_fp8_lora(model, recipe = recipe, allow_cpu = allow_cpu)
    finally:
        try:
            _load_fp8_lora_kernels().drop_parked_fp8_lora(model)
        except Exception:
            pass


def _enable_fp8_lora(
    model,
    recipe = None,
    allow_cpu = False,
):
    """Attach the fp8 / int8 frozen-base state to eligible LoRA base Linears; returns the converted names."""
    from . import int8_lora_ddp
    from .gguf_packed import prepare_gguf_int8

    prepare_gguf_int8(model)
    recipe = recipe or _fp8_lora_request(model)
    if recipe is None:
        return []
    int8 = is_int8_lora_recipe(recipe)
    nf4 = _model_attr(model, "_unsloth_int8_lora_nf4", str) if int8 else None
    if (nf4 is not None and nf4 != INT8_LORA_NF4_ON) or (int8 and int8_lora_ddp.held(model)):
        _fp8_lora_owner(model).__dict__.setdefault("_unsloth_fp8_lora_bases", ())
        return []
    small_batch = _fp8_lora_owner(model).__dict__.get("_unsloth_int8_lora_auto_small_batch")
    if int8 and _fp8_lora_owner(model).__dict__.get(_NO_ROOM_FOR_INT8):
        return []
    if int8 and small_batch is not None:
        # settle_int8_lora_auto put this run back on bfloat16.
        return []
    fp8_kernels = _load_fp8_lora_kernels()
    # One batched check of the parked masters (one device sync), not one per layer.
    fp8_kernels.verify_parked_fp8_lora(model.modules())
    if int8:
        from ..kernels import int8_lora as kernels
    else:
        kernels = fp8_kernels
    policy = _precision.get_recipe(recipe).hp_layers
    try:
        is_hp = _precision.hp_filter(model, policy)
    except Exception:
        is_hp = lambda module, fqn: False
    converted, skipped, kept = [], {}, []
    if int8:
        hidden = _model_hidden_size(model)
        device = next((p.device for p in model.parameters() if p.is_cuda), None)
        floor = kernels.min_hidden(device)
        if hidden is not None and hidden < floor:
            knob = (
                "UNSLOTH_INT8_LORA_ROCM_MIN_HIDDEN"
                if device is not None and _is_rocm_torch(torch)
                else "UNSLOTH_INT8_LORA_MIN_HIDDEN"
            )
            print(
                f"Unsloth: the int8 LoRA base is off for hidden size {hidden} (below {floor}, where it "
                f"was measured slower than bfloat16); training stays in 16 bit. {knob}=0 forces it."
            )
            _fp8_checkpoint_to_16bit(model)
            _record_engagement(model, recipe, 0, detail = {"skipped": "hidden size"})
            _require_engagement(recipe, 0, f"hidden size {hidden} below {floor}")
            return []
    if _tensor_parallel_shards(model):
        return _enable_tp_fp8_lora(model, recipe, kernels, is_hp, allow_cpu)
    if _tensor_parallel_pending():
        return []  # called again on the shards, right after tensor parallel cuts the model
    tower_skips = _int8_tower_skips(model) if int8 else ()
    exact = int8_exact_linears(model) if int8 else ()
    from_fp8 = _int8_fp8_bases(model, kernels, is_hp, tower_skips) if int8 else None
    if int8 and from_fp8 is None:
        # Not every FP8 layer converts: a checkpoint kept for the int8 base goes 16 bit like the copy it replaced.
        _fp8_checkpoint_to_16bit(model)
    if from_fp8 and not _room_beside_fp8(model, from_fp8):
        # Decided once: the bases train in FP8 as loaded.
        _fp8_lora_owner(model).__dict__[_NO_ROOM_FOR_INT8] = True
        print(
            "Unsloth: no GPU memory left to turn this model's FP8 layers into int8, so they train in FP8."
        )
        _record_engagement(model, recipe, 0, detail = {"skipped": "GPU memory"})
        if _model_attr(model, "_unsloth_int8_lora_auto", bool) is not True:
            _require_engagement(recipe, 0, "no GPU memory left for the conversion")
        return []
    uses = {}
    for _, p in model.named_parameters(remove_duplicate = False):
        uses[id(p)] = uses.get(id(p), 0) + 1
    swapped = _block_swapped_modules(model)
    streams = {}
    if (
        int8
        and swapped
        and _streamed_int8_enabled()
        and not _fp8_lora_owner(model).__dict__.get(_STREAMED_INT8_OFF)
    ):
        streams = _streamed_layers(model)
    followers = {}
    offload = _masters_may_offload(fp8_kernels, int8 and int8_lora_ddp.mode(model) is not None)
    tracked_bases = _fp8_lora_owner(model).__dict__
    auto = int8 and _model_attr(model, "_unsloth_int8_lora_auto", bool) is True
    nf4_part = tracked_bases.get("_unsloth_int8_lora_nf4_part") if nf4 is not None else None
    offloaded = 0
    for name, module in model.named_modules():
        base = getattr(module, "base_layer", None)
        if base is None or not hasattr(module, "lora_A") or not isinstance(base, torch.nn.Module):
            continue
        if is_hp(base, name + ".base_layer") or is_hp(module, name):
            skipped[name] = "high precision layer"
            continue
        if tower_skips and _name_in(name, tower_skips):
            skipped[name] = "vision / audio tower, projector or a layer NF4 keeps in 16 bit"
            continue
        if from_fp8 and id(base) in from_fp8:
            _fp8_linear_to_16bit(base, from_fp8[id(base)])
        base_nf4 = nf4 is not None and (
            _nf4_linear(base)
            or getattr(type(base.__dict__.get("_unsloth_fp8_lora")), "_unsloth_int8_nf4", False)
        )
        if id(base) in exact:
            skipped[name] = "it writes the first token's largest activation"
            kept.append(id(base))
            continue
        if base_nf4 and nf4_part is not None and id(base) not in nf4_part:
            skipped[name] = "no GPU memory left for its int8 weight"
            continue
        if base_nf4:
            attached = "_unsloth_fp8_lora" in base.__dict__
            why = None if attached else kernels.nf4_eligible_base(base)
        elif id(base) in streams:
            why = kernels.eligible_base(base, streamed = True)
        else:
            why = kernels.eligible_base(base)
        if why is None and not base_nf4 and id(base) in streams:
            swapper, index, card = streams[id(base)]
            if not allow_cpu:
                why = f"weight for {card}" if card.type != "cuda" else kernels._device_refusal(card)
            if why is None and uses.get(id(base.weight), 0) > 1:
                why = "weight shared with another module"
            if why is None and (_has_variant(module) or _mamba_raw_weight_leaf(model, name)):
                why = "its 16-bit weight is read directly"  # and is in host RAM while the codes are there
            if why is not None:
                skipped[name] = why
                continue
            kernels.attach_int8_streamed_base(base, card)
            fused = _frozen_base_lora_forward()
            if fused is not None:
                base.__dict__["_unsloth_fused_lora_forward"] = fused
            else:
                base.__dict__.pop("_unsloth_fused_lora_forward", None)
            followers.setdefault((id(swapper), index), (swapper, []))[1].append(base)
            _restore_master_before_merge(module)
            converted.append(name)
            continue
        if why is None and not allow_cpu:
            state = base.__dict__.get("_unsloth_fp8_lora")
            device = state.device if state is not None and state.offloaded else base.weight.device
            if device.type != "cuda":
                why = f"weight on {device}"
            elif int8:
                # The int8 kernels' own gate: AMD RDNA4 (gfx12) runs them, other AMD GPUs are refused there.
                why = kernels._device_refusal(device)
            elif _is_rocm_torch(torch):
                gpu = _precision.gpu_class(torch.cuda.get_device_capability(device), hip = True)
                if _precision.get_recipe(recipe).gate(gpu).status == "refused":
                    why = f"weight on {device} ({gpu}: fp8 LoRA is refused there)"
            elif torch.cuda.get_device_capability(device) < (8, 9):
                why = "compute capability below 8.9"
        if why is None and id(base) in swapped:
            why = "block-swapped layer"
        if why is None and uses.get(id(base.weight), 0) > 1:
            why = "weight shared with another module"
        if why is not None:
            skipped[name] = why
            continue
        reads_raw = _has_variant(module) or _mamba_raw_weight_leaf(model, name)
        if auto and (reads_raw or not offload):
            # The automatic pick was sized for a host master; int8 codes beside a GPU master only add memory.
            skipped[name] = "its 16-bit master cannot move to host RAM (automatic int8 base)"
            continue
        if base_nf4 and reads_raw:
            skipped[name] = "its 4-bit weight is read directly (automatic int8 base)"
            continue
        if base_nf4:
            attach = kernels.attach_int8_nf4_base
        else:
            attach = kernels.attach_int8_lora_base if int8 else kernels.attach_fp8_lora_base
        try:
            state = attach(base, offload = offload and not reads_raw)
        finally:
            # Track each layer as it attaches, even if attach then raises: the rollback and for_inference find it.
            if "_unsloth_fp8_lora" in base.__dict__:
                tracked = tracked_bases.get("_unsloth_fp8_lora_bases") or ()
                if not any(m is base for m in tracked):
                    tracked_bases["_unsloth_fp8_lora_bases"] = tuple(tracked) + (base,)
        fused = _frozen_base_lora_forward()
        if fused is not None:
            # unsloth_zoo's compiled PEFT forward (FastModel) runs this fused op instead of base_layer(x) + LoRA.
            base.__dict__["_unsloth_fused_lora_forward"] = fused
        else:
            base.__dict__.pop("_unsloth_fused_lora_forward", None)
        offloaded += int(state.offloaded)
        _restore_master_before_merge(module)
        converted.append(name)
    for (_, index), (swapper, bases) in followers.items():
        swapper.follow(index, kernels.StreamedCodes(bases, swapper, index))
    if from_fp8:
        _drop_fp8_quantization_config(model)
    if offloaded and torch.cuda.is_available():
        torch.cuda.empty_cache()
    _fp8_lora_owner(model).__dict__["_unsloth_fp8_lora_bases"] = tuple(
        module for module in model.modules() if "_unsloth_fp8_lora" in module.__dict__
    )
    _fp8_lora_owner(model).__dict__.pop(_PARTLY_RESTORED, None)
    detail = {"skipped": len(skipped)} if skipped else {}
    if offloaded:
        detail["master_offloaded"] = offloaded
    if followers:
        detail["streamed"] = sum(len(bases) for _, bases in followers.values())
    if nf4 is not None:
        nvfp4 = any(
            getattr(type(m.__dict__.get("_unsloth_fp8_lora")), "_unsloth_int8_nvfp4", False)
            for m in model.modules()
        )
        detail["from"] = "nvfp4" if nvfp4 else "bnb 4-bit"
    _record_engagement(model, recipe, len(converted), detail = detail or None)
    # An automatic pick is not a request: converting nothing (DoRA, offload refusals) is not a strict-engage error.
    engaged = (
        bool(converted)
        if auto
        else _require_engagement(recipe, len(converted), "no frozen 16-bit LoRA base Linear layers")
    )
    if not engaged:
        kept_in = "FP8" if any(_fp8_block_linear(m) for m in model.modules()) else "16 bit"
        print(
            ("Unsloth: the int8 LoRA base" if int8 else "Unsloth: float8_training with LoRA")
            + " found no eligible base layers"
            + (f" ({next(iter(skipped.values()))})" if skipped else "")
            + f"; training stays in {kept_in}."
        )
    else:
        print(f"Unsloth: {'int8' if int8 else 'fp8'} LoRA base on {len(converted)} Linear layers.")
    if converted:
        report_int8_exact_linears(model, kept)
        _prepare_fp8_lora_loss(model)
        _prepare_fp8_lora_operators(model)
        import types
        from peft.tuners.tuners_utils import BaseTuner

        tuner = model if isinstance(model, BaseTuner) else getattr(model, "base_model", None)
        unload = "_unload_and_optionally_merge"
        if (
            isinstance(tuner, BaseTuner)
            and unload not in tuner.__dict__
            and callable(getattr(type(tuner), unload, None))
        ):
            object.__setattr__(tuner, unload, types.MethodType(_unload_fp8_lora, tuner))
    if converted and getattr(model, "_unsloth_block_compile_installed", False):
        from ._block_compile import patch_block_compile
        patch_block_compile(model)
    return converted
